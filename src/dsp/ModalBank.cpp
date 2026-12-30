// Register-tiled 4-lane modal stepper (NEON + bit-exact scalar fallback).
// Loop order: mode tiles outer, sub-block samples inner, accumulating 4 lanes per sample and reducing once
// per sub-block so the reduction order is invariant to tile width and sub-block boundaries.
// Coefficient rounding matches ModalCymbal.h / ModalCymbalModel.metal so CPU and GPU match.

#include "ModalBank.h"

// Disable FP contraction so NEON and scalar backends fuse identically.
#pragma STDC FP_CONTRACT OFF

#if defined(__aarch64__)
    #include <arm_neon.h>
#endif
#if defined(__APPLE__)
    #include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <numbers>
#include <type_traits>
#include <utility>

namespace drum {
namespace {

constexpr std::size_t kLanes = 4;
constexpr std::size_t kStride = ModalBank::kSimdStride;
constexpr int kSubBlock = 128;           // the samples a tile runs before it is stored
constexpr double kMutedFade = 1400.0;    // 1/s: a Mode tuned past Nyquist while ringing falls 60 dB in 5 ms
constexpr float kUniformScale = 3.4641016151377544f / 4294967296.0f;  // sqrt(12) / 2^32
constexpr float kUniformOffset = 1.7320508075688772f;                 // sqrt(3)

// Two LCG steps fused: s'' = a^2 s + (a + 1) c.
constexpr std::uint32_t kLcgMul2 = ModalBank::kLcgMul * ModalBank::kLcgMul;
constexpr std::uint32_t kLcgAdd2 = (ModalBank::kLcgMul + 1u) * ModalBank::kLcgAdd;

struct ScalarVec {
    struct F {
        float v[kLanes];
    };
    struct U {
        std::uint32_t v[kLanes];
    };
    static float fused(float a, float b, float c)  // a + b c, rounded once
    {
#if defined(__aarch64__) || defined(__FP_FAST_FMAF)
        return std::fma(b, c, a);
#else
        return a + b * c;  // no fused operation here: close to the NEON backend, not identical
#endif
    }
    template <class Op>
    static F each(Op op)
    {
        F r;
        for (std::size_t j = 0; j < kLanes; ++j)
            r.v[j] = op(j);
        return r;
    }
    static F load(const float* p) { return each([&](std::size_t j) { return p[j]; }); }
    static void store(float* p, F a) { std::copy_n(a.v, kLanes, p); }
    static F set(float x) { return each([&](std::size_t) { return x; }); }
    static F add(F a, F b) { return each([&](std::size_t j) { return a.v[j] + b.v[j]; }); }
    static F mul(F a, F b) { return each([&](std::size_t j) { return a.v[j] * b.v[j]; }); }
    static F madd(F a, F b, F c) { return each([&](std::size_t j) { return fused(a.v[j], b.v[j], c.v[j]); }); }
    static F msub(F a, F b, F c) { return each([&](std::size_t j) { return fused(a.v[j], -b.v[j], c.v[j]); }); }
    static float sum(F a) { return (a.v[0] + a.v[1]) + (a.v[2] + a.v[3]); }

    static U load(const std::uint32_t* p)
    {
        U r;
        std::copy_n(p, kLanes, r.v);
        return r;
    }
    static void store(std::uint32_t* p, U a) { std::copy_n(a.v, kLanes, p); }
    static U set(std::uint32_t x)
    {
        U r;
        std::fill_n(r.v, kLanes, x);
        return r;
    }
    static U madd(U a, U b, U c)
    {
        U r;
        for (std::size_t j = 0; j < kLanes; ++j)
            r.v[j] = a.v[j] + b.v[j] * c.v[j];
        return r;
    }
    static F whiten(U s)  // s ^ (s >> 16), as a float
    {
        return each([&](std::size_t j) { return float(s.v[j] ^ (s.v[j] >> 16)); });
    }
};

#if defined(__aarch64__)
struct NeonVec {
    using F = float32x4_t;
    using U = uint32x4_t;
    static F load(const float* p) { return vld1q_f32(p); }
    static void store(float* p, F a) { vst1q_f32(p, a); }
    static F set(float x) { return vdupq_n_f32(x); }
    static F add(F a, F b) { return vaddq_f32(a, b); }
    static F mul(F a, F b) { return vmulq_f32(a, b); }
    static F madd(F a, F b, F c) { return vfmaq_f32(a, b, c); }
    static F msub(F a, F b, F c) { return vfmsq_f32(a, b, c); }
    static float sum(F a) { return vaddvq_f32(a); }  // pairwise: (0 + 1) + (2 + 3)

    static U load(const std::uint32_t* p) { return vld1q_u32(p); }
    static void store(std::uint32_t* p, U a) { vst1q_u32(p, a); }
    static U set(std::uint32_t x) { return vdupq_n_u32(x); }
    static U madd(U a, U b, U c) { return vmlaq_u32(a, b, c); }
    static F whiten(U s) { return vcvtq_f32_u32(veorq_u32(s, vshrq_n_u32(s, 16))); }
};
using NativeVec = NeonVec;
#else
using NativeVec = ScalarVec;
#endif

// Small-angle rotation (cos d - 1, sin d) via Taylor polynomials:
//   cos d - 1 = -d^2/2 + d^4/24,  sin d = d - d^3/6.
// Norm^2 = 1 - d^6/72 + d^8/576 <= 1 for |d| <= sqrt(8), guaranteeing passivity.
// Storing cos d - 1 avoids catastrophic precision loss near 1 in float32.
template <class V>
inline void smallRotation(typename V::F d, typename V::F& cosLess1, typename V::F& sine)
{
    const auto d2 = V::mul(d, d);
    cosLess1 = V::mul(d2, V::msub(V::set(-0.5f), d2, V::set(-1.0f / 24.0f)));
    sine = V::mul(d, V::msub(V::set(1.0f), d2, V::set(1.0f / 6.0f)));
}

template <class V>
inline void rotate(typename V::F& c, typename V::F& s, typename V::F cosLess1, typename V::F sine)
{
    const auto c0 = c;
    c = V::madd(V::msub(c0, s, sine), c0, cosLess1);
    s = V::madd(V::madd(s, c0, sine), s, cosLess1);
}

enum Option : unsigned {
    kAtt = 1u,
    kPitch = 2u,
    kInput = 4u,
    kNoise = 8u,
    kNoiseEnv = 16u,
    kPickups = 32u,
    kOptionCount = 64u
};

struct Modes {
    float* zr;
    float* zi;
    const float* cr;
    const float* sr;
    const float* omega;
    const float* gate;
    float* qr;
    float* qi;
    const float* rqc;
    const float* rqs;
    const float* beta;
    std::uint32_t* noise;
    float noiseInput;
};

// One sub-block's signals, already offset to its first sample.
struct Signals {
    const float* att;
    const float* shift;  // pitch - 1
    const float* noiseEnv;
    std::span<const ModalBank::Input> inputs;
    std::span<const ModalBank::Pickup> pickups;
    int offset;  // of the sub-block in the inputs' signals
    int len;
};

// Tuned on M2 Pro to hide phasor FMA latency without spilling registers; output is bit-invariant to tile width.
template <class V>
constexpr int tileVectors(unsigned options)
{
    if (std::is_same_v<V, ScalarVec>)
        return 2;
    if ((options & kNoise) != 0)
        return 4;
    return (options & ~unsigned(kAtt)) != 0 ? 6 : 8;
}

// Steps W vectors of Modes from k on through one sub-block. acc is the plain sum's lanes, pickupAcc each pickup's.
template <class V, unsigned Options, int W>
void renderTile(const Modes& m, const Signals& s, std::size_t k, typename V::F* acc, typename V::F* pickupAcc)
{
    using F = typename V::F;
    using U = typename V::U;
    constexpr bool hasAtt = (Options & kAtt) != 0;
    constexpr bool hasPitch = (Options & kPitch) != 0;
    constexpr bool hasInput = (Options & kInput) != 0;
    constexpr bool hasNoise = (Options & kNoise) != 0;
    constexpr bool hasEnv = (Options & kNoiseEnv) != 0;
    constexpr bool hasPickups = (Options & kPickups) != 0;
    const std::size_t len = std::size_t(s.len);

    // What the inputs add to these Modes at each sample, summed ahead so any number of inputs costs the loop two adds.
    F inR[hasInput ? kSubBlock * W : 1];
    F inI[hasInput ? kSubBlock * W : 1];
    if constexpr (hasInput) {
        std::fill_n(inR, len * W, V::set(0.0f));
        std::fill_n(inI, len * W, V::set(0.0f));
        for (const auto& input : s.inputs) {
            const float* x = input.signal + s.offset;
            for (auto [gain, sum] : {std::pair{input.gainR, inR}, std::pair{input.gainI, inI}}) {
                if (gain.empty())
                    continue;
                F g[W];
                for (std::size_t v = 0; v < W; ++v)
                    g[v] = V::mul(V::load(gain.data() + k + v * kLanes), V::load(m.gate + k + v * kLanes));
                for (std::size_t n = 0; n < len; ++n) {
                    const F xn = V::set(x[n]);
                    for (std::size_t v = 0; v < W; ++v)
                        sum[n * W + v] = V::madd(sum[n * W + v], g[v], xn);
                }
            }
        }
    }
    F read[hasPickups ? kSubBlock * W : 1];  // Re z at each sample, for the pickups

    F zr[W], zi[W], cr[W], sr[W], omega[W], qr[W], qi[W], rqc[W], rqs[W], beta[W];
    U noise[W];
    for (std::size_t v = 0; v < W; ++v) {
        const std::size_t i = k + v * kLanes;
        zr[v] = V::load(m.zr + i);
        zi[v] = V::load(m.zi + i);
        cr[v] = V::load(m.cr + i);
        sr[v] = V::load(m.sr + i);
        if constexpr (hasPitch)
            omega[v] = V::load(m.omega + i);
        if constexpr (hasNoise) {
            qr[v] = V::load(m.qr + i);
            qi[v] = V::load(m.qi + i);
            rqc[v] = V::load(m.rqc + i);
            rqs[v] = V::load(m.rqs + i);
            beta[v] = V::mul(V::load(m.beta + i), V::load(m.gate + i));
            noise[v] = V::load(m.noise + i);
        }
    }
    const F input = V::set(hasNoise ? m.noiseInput : 0.0f);
    const F uniformScale = V::set(kUniformScale);
    const F uniformOffset = V::set(-kUniformOffset);

    for (std::size_t n = 0; n < len; ++n) {
        F att = V::set(1.0f), shift = att, env = att;
        if constexpr (hasAtt)
            att = V::set(s.att[n]);
        if constexpr (hasPitch)
            shift = V::set(s.shift[n]);
        if constexpr (hasEnv)
            env = V::set(s.noiseEnv[n]);

        F sum = acc[n];
        for (std::size_t v = 0; v < W; ++v) {
            if constexpr (hasInput) {
                zr[v] = V::add(zr[v], inR[n * W + v]);
                zi[v] = V::add(zi[v], inI[n * W + v]);
            }
            if constexpr (hasPickups)
                read[n * W + v] = zr[v];
            sum = V::add(sum, zr[v]);

            F c = cr[v], sn = sr[v], cosLess1, sine;
            if constexpr (hasPitch) {
                smallRotation<V>(V::mul(omega[v], shift), cosLess1, sine);
                rotate<V>(c, sn, cosLess1, sine);
            }
            F nextR = V::msub(V::mul(c, zr[v]), sn, zi[v]);
            F nextI = V::madd(V::mul(sn, zr[v]), c, zi[v]);
            if constexpr (hasAtt) {
                nextR = V::mul(att, nextR);
                nextI = V::mul(att, nextI);
            }
            if constexpr (hasNoise) {
                // Two fresh draws, both from this sample's state, through the Mode's noise resonator.
                const U first = V::madd(V::set(ModalBank::kLcgAdd), noise[v], V::set(ModalBank::kLcgMul));
                noise[v] = V::madd(V::set(kLcgAdd2), noise[v], V::set(kLcgMul2));
                const F ur = V::madd(uniformOffset, V::whiten(first), uniformScale);
                const F ui = V::madd(uniformOffset, V::whiten(noise[v]), uniformScale);
                F qc = rqc[v], qs = rqs[v];
                if constexpr (hasPitch)
                    rotate<V>(qc, qs, cosLess1, sine);
                const F nextQr = V::madd(V::msub(V::mul(qc, qr[v]), qs, qi[v]), input, ur);
                const F nextQi = V::madd(V::madd(V::mul(qs, qr[v]), qc, qi[v]), input, ui);
                qr[v] = nextQr;
                qi[v] = nextQi;
                F gain = beta[v];
                if constexpr (hasEnv)
                    gain = V::mul(gain, env);
                nextR = V::madd(nextR, gain, nextQr);
                nextI = V::madd(nextI, gain, nextQi);
            }
            zr[v] = nextR;
            zi[v] = nextI;
        }
        acc[n] = sum;
    }

    for (std::size_t v = 0; v < W; ++v) {
        const std::size_t i = k + v * kLanes;
        V::store(m.zr + i, zr[v]);
        V::store(m.zi + i, zi[v]);
        if constexpr (hasNoise) {
            V::store(m.qr + i, qr[v]);
            V::store(m.qi + i, qi[v]);
            V::store(m.noise + i, noise[v]);
        }
    }
    if constexpr (hasPickups) {
        for (std::size_t p = 0; p < s.pickups.size(); ++p) {
            F w[W];
            for (std::size_t v = 0; v < W; ++v)
                w[v] = V::load(s.pickups[p].weights.data() + k + v * kLanes);
            F* lanes = pickupAcc + p * kSubBlock;
            for (std::size_t n = 0; n < len; ++n) {
                F sum = lanes[n];
                for (std::size_t v = 0; v < W; ++v)
                    sum = V::madd(sum, w[v], read[n * W + v]);
                lanes[n] = sum;
            }
        }
    }
}

template <class V>
void reduce(const typename V::F* lanes, float* out, int len, bool accumulate)
{
    if (accumulate)
        for (int n = 0; n < len; ++n)
            out[n] += V::sum(lanes[n]);
    else
        for (int n = 0; n < len; ++n)
            out[n] = V::sum(lanes[n]);
}

// One sub-block of the range [begin, end), a whole number of strides.
template <class V, unsigned Options>
void renderSubBlock(const Modes& m, const Signals& s, std::size_t begin, std::size_t end, float* out, bool accumulate)
{
    using F = typename V::F;
    constexpr bool hasPickups = (Options & kPickups) != 0;
    F acc[kSubBlock];
    F pickupAcc[hasPickups ? kSubBlock * ModalBank::kMaxPickups : 1];
    std::fill_n(acc, s.len, V::set(0.0f));
    if constexpr (hasPickups)
        std::fill_n(pickupAcc, kSubBlock * s.pickups.size(), V::set(0.0f));

    std::size_t k = begin;
    constexpr int wide = tileVectors<V>(Options);
    static_assert(wide * kLanes % kStride == 0);
    for (; k + wide * kLanes <= end; k += wide * kLanes)
        renderTile<V, Options, wide>(m, s, k, acc, pickupAcc);
    for (; k < end; k += kStride)
        renderTile<V, Options, 2>(m, s, k, acc, pickupAcc);

    if (out != nullptr)
        reduce<V>(acc, out + s.offset, s.len, accumulate);
    for (std::size_t p = 0; hasPickups && p < s.pickups.size(); ++p)
        reduce<V>(pickupAcc + p * kSubBlock, s.pickups[p].out + s.offset, s.len, accumulate);
}

using SubBlockKernel = void (*)(const Modes&, const Signals&, std::size_t, std::size_t, float*, bool);

template <class V, unsigned... Options>
constexpr std::array<SubBlockKernel, sizeof...(Options)> kernelTable(std::integer_sequence<unsigned, Options...>)
{
    return {&renderSubBlock<V, Options>...};
}
template <class V>
constexpr auto kKernels = kernelTable<V>(std::make_integer_sequence<unsigned, kOptionCount>{});

// ---- One sample --------------------------------------------------------------------------------------------------

template <class V>
float stepOne(const Modes& m, std::size_t begin, std::size_t end, std::span<const std::span<const float>> shapes,
              const float* forces, float attenuation, float shift)
{
    using F = typename V::F;
    const F att = V::set(attenuation);
    const F shiftV = V::set(shift);
    F acc = V::set(0.0f);
    for (std::size_t k = begin; k < end; k += kLanes) {
        const F a = V::load(m.zr + k);
        F b = V::load(m.zi + k);
        if (forces != nullptr) {
            const F gate = V::load(m.gate + k);
            F push = V::set(0.0f);
            for (std::size_t p = 0; p < shapes.size(); ++p)
                push = V::madd(push, V::mul(V::load(shapes[p].data() + k), gate), V::set(forces[p]));
            b = V::add(b, push);
        }
        acc = V::add(acc, a);
        F c = V::load(m.cr + k), s = V::load(m.sr + k);
        if (shift != 0.0f) {
            F cosLess1, sine;
            smallRotation<V>(V::mul(V::load(m.omega + k), shiftV), cosLess1, sine);
            rotate<V>(c, s, cosLess1, sine);
        }
        V::store(m.zr + k, V::mul(att, V::msub(V::mul(c, a), s, b)));
        V::store(m.zi + k, V::mul(att, V::madd(V::mul(s, a), c, b)));
    }
    return V::sum(acc);
}

// Up to four points a pass, all in registers.
template <class V>
void readPoints(const float* zr, std::size_t begin, std::size_t end, std::span<const std::span<const float>> shapes,
                float* values)
{
    using F = typename V::F;
    constexpr std::size_t kGroup = 4;
    std::size_t p = 0;
    auto group = [&]<std::size_t N>(std::integral_constant<std::size_t, N>) {
        F acc[N];
        for (auto& a : acc)
            a = V::set(0.0f);
        for (std::size_t k = begin; k < end; k += kLanes) {
            const F z = V::load(zr + k);
            for (std::size_t j = 0; j < N; ++j)
                acc[j] = V::madd(acc[j], V::load(shapes[p + j].data() + k), z);
        }
        for (std::size_t j = 0; j < N; ++j)
            values[p + j] = V::sum(acc[j]);
        p += N;
    };
    while (p + kGroup <= shapes.size())
        group(std::integral_constant<std::size_t, kGroup>{});
    while (p + 2 <= shapes.size())
        group(std::integral_constant<std::size_t, 2>{});
    if (p < shapes.size())
        group(std::integral_constant<std::size_t, 1>{});
}

// ---- Strikes and coefficients ------------------------------------------------------------------------------------

template <class V>
void addState(float* z, const float* gain, const float* perMode, const float* gate, float scale, std::size_t begin,
              std::size_t end)
{
    const auto scaleV = V::set(scale);
    for (std::size_t k = begin; k < end; k += kLanes) {
        const auto g = V::mul(V::load(gain + k), V::load(gate + k));
        const auto x = perMode != nullptr ? V::mul(scaleV, V::load(perMode + k)) : scaleV;
        V::store(z + k, V::add(V::load(z + k), V::mul(g, x)));  // two roundings, as an input signal has
    }
}

// exp(-x) for x = weight * rate * dt, as ModalCymbal.h's drainFactor() computes it: a series to 0.05, the library
// beyond, exactly 1 for x <= 0.
template <class V>
void dampingFactors(float* factor, const float* weights, float rate, float dt, std::size_t begin, std::size_t end)
{
    constexpr float kSeriesTop = 0.05f;
    const auto one = V::set(1.0f);
    for (std::size_t k = begin; k < end; k += kLanes) {
        const auto w = weights != nullptr ? V::load(weights + k) : one;
        float x[kLanes];
        V::store(x, V::mul(V::mul(w, V::set(rate)), V::set(dt)));
        for (float& v : x)
            v = v > 0.0f ? v : 0.0f;
        const auto xv = V::load(x);
        auto y = V::msub(V::set(1.0f / 24.0f), xv, V::set(1.0f / 120.0f));
        y = V::msub(V::set(1.0f / 6.0f), xv, y);
        y = V::msub(V::set(0.5f), xv, y);
        y = V::msub(one, xv, y);
        V::store(factor + k, V::msub(one, xv, y));
        for (std::size_t j = 0; j < kLanes; ++j)
            if (x[j] >= kSeriesTop)
                factor[k + j] = std::exp(-x[j]);
    }
}

// The live coefficients of one stride: the bare ones, damped, then turned by the pitch shift.
template <class V>
void liveStride(const float* bareC, const float* bareS, const float* damping, const float* omega, float shift,
                float* c, float* s)
{
    for (std::size_t j = 0; j < kStride; j += kLanes) {
        auto cv = V::load(bareC + j);
        auto sv = V::load(bareS + j);
        if (damping != nullptr) {
            const auto d = V::load(damping + j);
            cv = V::mul(cv, d);
            sv = V::mul(sv, d);
        }
        if (shift != 0.0f) {
            typename V::F cosLess1, sine;
            smallRotation<V>(V::mul(V::load(omega + j), V::set(shift)), cosLess1, sine);
            rotate<V>(cv, sv, cosLess1, sine);
        }
        V::store(c + j, cv);
        V::store(s + j, sv);
    }
}

// Calls fn with the vector type of a backend.
template <class Fn>
decltype(auto) withBackend(ModalBank::Backend backend, Fn&& fn)
{
    if (backend == ModalBank::Backend::Native)
        return fn(std::type_identity<NativeVec>{});
    return fn(std::type_identity<ScalarVec>{});
}

void sinCos(double* s, double* c, const double* x, int count)
{
#if defined(__APPLE__)
    vvsincos(s, c, x, &count);
#else
    for (int i = 0; i < count; ++i) {
        s[i] = std::sin(x[i]);
        c[i] = std::cos(x[i]);
    }
#endif
}

void exponential(double* y, const double* x, int count)
{
#if defined(__APPLE__)
    vvexp(y, x, &count);
#else
    for (int i = 0; i < count; ++i)
        y[i] = std::exp(x[i]);
#endif
}

} // namespace

// ---- Building ----------------------------------------------------------------------------------------------------

void ModalBank::prepare(const Config& config)
{
    assert(config.sampleRate > 0.0 && std::isfinite(config.sampleRate));
    sampleRate_ = config.sampleRate;
    backend_ = config.backend;
    noiseOn_ = config.enableNoise;
    const double bandwidth = config.noiseBandwidthHz;
    noisePole_ = bandwidth > 0.0 ? std::exp(-std::numbers::pi * bandwidth * (1.0 / sampleRate_)) : 0.0;
    noiseInput_ = float(std::sqrt(std::max(0.0, 1.0 - noisePole_ * noisePole_)) / std::numbers::sqrt2);
    for (auto* a : {&zr_, &zi_, &cr_, &sr_, &omega_, &gate_, &bareC_, &bareS_, &cosW_, &sinW_, &damping_,
                    &pitchShift_, &qr_, &qi_, &rqc_, &rqs_, &beta_})
        a->clear();
    for (auto* a : {&freqHz_, &decay_, &tuning_, &decayScale_})
        a->clear();
    noise_.clear();
    seed_.clear();
}

ModeRange ModalBank::addModes(std::span<const ModeDef> modes)
{
    assert(sampleRate_ > 0.0);
    const std::size_t begin = size();
    const std::size_t end = begin + (modes.size() + kStride - 1) / kStride * kStride;
    for (auto* a : {&zr_, &zi_, &cr_, &sr_, &omega_, &gate_, &bareC_, &bareS_})
        a->resize(end, 0.0f);
    cosW_.resize(end, 1.0f);
    sinW_.resize(end, 0.0f);
    damping_.resize(end, 1.0f);
    freqHz_.resize(end, 0.0);
    decay_.resize(end, 0.0);
    pitchShift_.resize(end / kStride, 0.0f);
    tuning_.resize(end / kStride, 1.0);
    decayScale_.resize(end / kStride, 1.0);
    if (noiseOn_) {
        for (auto* a : {&qr_, &qi_, &rqc_, &rqs_, &beta_})
            a->resize(end, 0.0f);
        seed_.resize(end);
        noise_.resize(end);
        for (std::size_t k = begin; k < end; ++k) {
            const std::uint32_t s = 2654435761u ^ (std::uint32_t(k + 1) * 2246822519u);
            seed_[k] = noise_[k] = s != 0 ? s : 123456789u + std::uint32_t(k);
        }
    }
    const ModeRange range{begin, end};
    if (!range.empty())
        setModes(range, modes);
    return range;
}

void ModalBank::reset()
{
    for (auto* a : {&zr_, &zi_, &qr_, &qi_, &beta_, &pitchShift_})
        std::fill(a->begin(), a->end(), 0.0f);
    std::fill(damping_.begin(), damping_.end(), 1.0f);
    std::copy(seed_.begin(), seed_.end(), noise_.begin());
    updateNoisePoles(all());
    updateLive(all());
}

bool ModalBank::usable(ModeRange& range) const
{
    const std::size_t end = (range.end + kStride - 1) / kStride * kStride;
    const bool ok = range.begin % kStride == 0 && range.begin <= range.end && end <= size();
    assert(ok && "a ModeRange must begin on a multiple of kSimdStride and lie inside the bank");
    range.end = end;
    return ok;
}

namespace {

// A per-Mode span that reaches the range's end.
bool covers(std::span<const float> perMode, ModeRange range)
{
    const bool ok = perMode.size() >= range.end;
    assert(ok && "per-Mode spans are indexed by the Mode's index in the bank: make them with modeArray()");
    return ok;
}

} // namespace

// ---- Control rate ------------------------------------------------------------------------------------------------

void ModalBank::updateGeometry(ModeRange range)
{
    constexpr std::size_t kBatch = 64;
    static_assert(kBatch % kStride == 0);
    const double nyquist = 0.5 * sampleRate_;
    for (std::size_t k = range.begin; k < range.end; k += kBatch) {
        const std::size_t count = std::min(kBatch, range.end - k);
        double w[kBatch], s[kBatch], c[kBatch];
        for (std::size_t j = 0; j < count; ++j) {
            const std::size_t i = k + j;
            const double f = freqHz_[i] * tuning_[i / kStride];
            const bool sounds = f > 0.0 && f < nyquist && decay_[i] >= 0.0 && std::isfinite(decay_[i]);
            gate_[i] = sounds ? 1.0f : 0.0f;
            w[j] = sounds ? 2.0 * std::numbers::pi * f / sampleRate_ : 0.0;
        }
        sinCos(s, c, w, int(count));
        for (std::size_t j = 0; j < count; ++j) {
            const std::size_t i = k + j;
            if (gate_[i] == 0.0f)
                continue;  // a muted Mode still ringing fades at the frequency it had
            omega_[i] = float(w[j]);
            cosW_[i] = float(c[j]);
            sinW_[i] = float(s[j]);
        }
    }
    updateNoisePoles(range);
    updateBare(range);
}

void ModalBank::updateBare(ModeRange range)
{
    constexpr std::size_t kBatch = 64;
    const double dt = 1.0 / sampleRate_;
    for (std::size_t k = range.begin; k < range.end; k += kBatch) {
        const std::size_t count = std::min(kBatch, range.end - k);
        double x[kBatch], r[kBatch];
        for (std::size_t j = 0; j < count; ++j) {
            const std::size_t i = k + j;
            const double rate = decay_[i] / decayScale_[i / kStride];
            x[j] = gate_[i] != 0.0f ? -rate * dt : -kMutedFade * dt;
        }
        exponential(r, x, int(count));
        for (std::size_t j = 0; j < count; ++j) {
            bareC_[k + j] = float(r[j] * double(cosW_[k + j]));
            bareS_[k + j] = float(r[j] * double(sinW_[k + j]));
        }
    }
    updateLive(range);
}

void ModalBank::updateLive(ModeRange range)
{
    withBackend(backend_, [&]<class V>(std::type_identity<V>) {
        for (std::size_t k = range.begin; k < range.end; k += kStride)
            liveStride<V>(&bareC_[k], &bareS_[k], &damping_[k], &omega_[k], pitchShift_[k / kStride], &cr_[k],
                          &sr_[k]);
    });
}

void ModalBank::updateNoisePoles(ModeRange range)
{
    if (!noiseOn_)
        return;
    for (std::size_t k = range.begin; k < range.end; ++k) {
        rqc_[k] = float(noisePole_ * double(cosW_[k]));
        rqs_[k] = float(noisePole_ * double(sinW_[k]));
    }
    withBackend(backend_, [&]<class V>(std::type_identity<V>) {
        for (std::size_t k = range.begin; k < range.end; k += kStride)
            if (pitchShift_[k / kStride] != 0.0f)
                liveStride<V>(&rqc_[k], &rqs_[k], nullptr, &omega_[k], pitchShift_[k / kStride], &rqc_[k], &rqs_[k]);
    });
}

void ModalBank::setTuning(ModeRange range, double ratio)
{
    if (!usable(range) || ratio <= 0.0 || !std::isfinite(ratio))
        return;
    const auto first = tuning_.begin() + std::ptrdiff_t(range.begin / kStride);
    const auto last = tuning_.begin() + std::ptrdiff_t(range.end / kStride);
    if (std::all_of(first, last, [ratio](double t) { return t == ratio; }))
        return;
    std::fill(first, last, ratio);
    updateGeometry(range);
}

void ModalBank::setDecayScale(ModeRange range, double scale)
{
    if (!usable(range) || scale <= 0.0 || !std::isfinite(scale))
        return;
    const auto first = decayScale_.begin() + std::ptrdiff_t(range.begin / kStride);
    const auto last = decayScale_.begin() + std::ptrdiff_t(range.end / kStride);
    if (std::all_of(first, last, [scale](double t) { return t == scale; }))
        return;
    std::fill(first, last, scale);
    updateBare(range);
}

void ModalBank::setModes(ModeRange range, std::span<const ModeDef> modes)
{
    if (!usable(range))
        return;
    assert(modes.size() <= range.size());
    for (std::size_t i = 0; i < range.size(); ++i) {
        const ModeDef mode = i < modes.size() ? modes[i] : ModeDef{};
        freqHz_[range.begin + i] = mode.freqHz;
        decay_[range.begin + i] = mode.decayPerSecond;
    }
    updateGeometry(range);
}

void ModalBank::setDamping(ModeRange range, std::span<const float> weights, float rate)
{
    if (!usable(range) || !covers(weights, range))
        return;
    withBackend(backend_, [&]<class V>(std::type_identity<V>) {
        dampingFactors<V>(damping_.data(), weights.data(), rate, float(1.0 / sampleRate_), range.begin, range.end);
    });
    updateLive(range);
}

void ModalBank::setDamping(ModeRange range, float rate)
{
    if (!usable(range))
        return;
    withBackend(backend_, [&]<class V>(std::type_identity<V>) {
        dampingFactors<V>(damping_.data(), nullptr, rate, float(1.0 / sampleRate_), range.begin, range.end);
    });
    updateLive(range);
}

void ModalBank::setPitch(ModeRange range, float ratio)
{
    if (!usable(range))
        return;
    const float shift = ratio - 1.0f;
    const auto first = pitchShift_.begin() + std::ptrdiff_t(range.begin / kStride);
    const auto last = pitchShift_.begin() + std::ptrdiff_t(range.end / kStride);
    if (std::all_of(first, last, [shift](float t) { return t == shift; }))
        return;
    std::fill(first, last, shift);
    updateNoisePoles(range);
    updateLive(range);
}

void ModalBank::setNoiseDrive(ModeRange range, std::span<const float> weights, float gain)
{
    assert(noiseOn_ && "Config::enableNoise is off");
    if (!noiseOn_ || !usable(range) || !covers(weights, range))
        return;
    for (std::size_t k = range.begin; k < range.end; ++k)
        beta_[k] = gain * weights[k];
}

float ModalBank::unitNoiseDrive(std::size_t mode) const
{
    // An AR(1) Mode of radius r driven by AR(1) noise of radius rq at the same frequency has power
    // beta^2 (1 + r rq) / ((1 - r^2)(1 - r rq)) (the Bloom's fd_bare, ModalCymbal.h).
    assert(mode < size());
    const double r = std::exp(-decay_[mode] / decayScale_[mode / kStride] / sampleRate_);
    const double rq = noisePole_;
    return float(std::sqrt(std::max(0.0, (1.0 - r * r) * (1.0 - r * rq) / (1.0 + r * rq))));
}

// ---- Strikes -----------------------------------------------------------------------------------------------------

void ModalBank::exciteModes(std::span<const float> gainR, std::span<const float> gainI, float scale, ModeRange range,
                            std::span<const float> perMode)
{
    if (!usable(range) || (!gainR.empty() && !covers(gainR, range)) || (!gainI.empty() && !covers(gainI, range)) ||
        (!perMode.empty() && !covers(perMode, range)))
        return;
    const float* each = perMode.empty() ? nullptr : perMode.data();
    withBackend(backend_, [&]<class V>(std::type_identity<V>) {
        if (!gainR.empty())
            addState<V>(zr_.data(), gainR.data(), each, gate_.data(), scale, range.begin, range.end);
        if (!gainI.empty())
            addState<V>(zi_.data(), gainI.data(), each, gate_.data(), scale, range.begin, range.end);
    });
}

// ---- Rendering ---------------------------------------------------------------------------------------------------

void ModalBank::render(ModeRange range, int len, const RenderArgs& args)
{
    if (len <= 0)
        return;
    bool ok = usable(range) && args.pickups.size() <= kMaxPickups && (!args.noise || noiseOn_);
    assert(args.pickups.size() <= kMaxPickups);
    assert(!args.noise || noiseOn_);
    for (const Input& input : args.inputs)
        ok = ok && (input.gainR.empty() || covers(input.gainR, range)) &&
             (input.gainI.empty() || covers(input.gainI, range));
    for (const Pickup& pickup : args.pickups)
        ok = ok && covers(pickup.weights, range);
    if (!ok || range.empty()) {
        if (!args.accumulate) {
            if (args.out != nullptr)
                std::fill_n(args.out, len, 0.0f);
            for (const Pickup& pickup : args.pickups)
                std::fill_n(pickup.out, len, 0.0f);
        }
        return;
    }

    const unsigned options = (args.att != nullptr ? kAtt : 0u) | (args.pitch != nullptr ? kPitch : 0u) |
                             (!args.inputs.empty() ? kInput : 0u) | (args.noise ? kNoise : 0u) |
                             (args.noise && args.noiseEnv != nullptr ? kNoiseEnv : 0u) |
                             (!args.pickups.empty() ? kPickups : 0u);
    const SubBlockKernel kernel = backend_ == Backend::Native ? kKernels<NativeVec>[options]
                                                              : kKernels<ScalarVec>[options];
    const Modes modes{zr_.data(),  zi_.data(),  cr_.data(),  sr_.data(),   omega_.data(), gate_.data(), qr_.data(),
                      qi_.data(),  rqc_.data(), rqs_.data(), beta_.data(), noise_.data(), noiseInput_};
    float shift[kSubBlock];
    for (int offset = 0; offset < len; offset += kSubBlock) {
        const int count = std::min(kSubBlock, len - offset);
        if (args.pitch != nullptr)
            for (int n = 0; n < count; ++n)
                shift[n] = args.pitch[offset + n] - 1.0f;
        const Signals signals{args.att != nullptr ? args.att + offset : nullptr,
                              shift,
                              args.noiseEnv != nullptr ? args.noiseEnv + offset : nullptr,
                              args.inputs,
                              args.pickups,
                              offset,
                              count};
        kernel(modes, signals, range.begin, range.end, args.out, args.accumulate);
    }
}

void ModalBank::readPorts(ModeRange range, std::span<const std::span<const float>> shapes, float* values) const
{
    bool ok = usable(range);
    for (const auto& shape : shapes)
        ok = ok && covers(shape, range);
    if (!ok) {
        std::fill_n(values, shapes.size(), 0.0f);
        return;
    }
    withBackend(backend_, [&]<class V>(std::type_identity<V>) {
        readPoints<V>(zr_.data(), range.begin, range.end, shapes, values);
    });
}

float ModalBank::step(ModeRange range, std::span<const std::span<const float>> shapes, const float* forces, float att,
                      float pitch)
{
    bool ok = usable(range);
    if (forces != nullptr)
        for (const auto& shape : shapes)
            ok = ok && covers(shape, range);
    if (!ok)
        return 0.0f;
    const Modes modes{zr_.data(), zi_.data(), cr_.data(), sr_.data(), omega_.data(), gate_.data(), nullptr,
                      nullptr,    nullptr,    nullptr,    nullptr,    nullptr,       0.0f};
    return withBackend(backend_, [&]<class V>(std::type_identity<V>) {
        return stepOne<V>(modes, range.begin, range.end, shapes, forces, att, pitch - 1.0f);
    });
}

// ---- Measuring ---------------------------------------------------------------------------------------------------

double ModalBank::bandEnergy(ModeRange range) const
{
    assert(range.end <= size());
    double lanes[kLanes] = {};
    std::size_t k = range.begin;
    for (; k + kLanes <= range.end; k += kLanes)
        for (std::size_t j = 0; j < kLanes; ++j)
            lanes[j] += double(zr_[k + j]) * double(zr_[k + j]) + double(zi_[k + j]) * double(zi_[k + j]);
    for (; k < range.end; ++k)
        lanes[0] += double(zr_[k]) * double(zr_[k]) + double(zi_[k]) * double(zi_[k]);
    return 0.5 * ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]));
}

float ModalBank::weightedReadout(std::span<const float> weights, ModeRange range) const
{
    float value = 0.0f;
    readPorts(range, {&weights, 1}, &value);
    return value;
}

bool ModalBank::isSilent(ModeRange range, float thresholdSq) const
{
    if (bandEnergy(range) >= double(thresholdSq))
        return false;
    double drive = 0.0;
    if (noiseOn_)
        for (std::size_t k = range.begin; k < range.end; ++k)
            drive += double(beta_[k]) * double(beta_[k]);
    return drive < double(thresholdSq);
}

// ---- Noise -------------------------------------------------------------------------------------------------------

void ModalBank::setNoiseSeed(std::size_t mode, std::uint32_t seed)
{
    assert(noiseOn_ && mode < size());
    if (noiseOn_ && mode < size())
        seed_[mode] = noise_[mode] = seed;
}

void ModalBank::advanceNoise(ModeRange range, std::uint64_t samples)
{
    if (!noiseOn_ || !usable(range))
        return;
    // The LCG's n-step jump s -> A s + C, by squaring the one-step map (F. B. Brown 1994; see docs/BIBLIOGRAPHY.md).
    // Its period divides 2^32, so the draw count may wrap.
    std::uint32_t mul = 1u, add = 0u;
    std::uint32_t stepMul = kLcgMul2, stepAdd = kLcgAdd2;  // two draws per sample
    for (std::uint64_t n = samples; n != 0; n >>= 1) {
        if ((n & 1u) != 0) {
            mul *= stepMul;
            add = add * stepMul + stepAdd;
        }
        stepAdd *= stepMul + 1u;
        stepMul *= stepMul;
    }
    for (std::size_t k = range.begin; k < range.end; ++k)
        noise_[k] = noise_[k] * mul + add;
}

} // namespace drum
