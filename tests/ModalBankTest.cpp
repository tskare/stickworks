// modal_bank_test: ModalBank's checks and timings (.scratch/drum-kit/issues/02-simd-modal-bank.md). Zero JUCE.
//
//   modal_bank_test            the checks: a [PASS] or [FAIL] line each; exits non-zero if any fails
//   modal_bank_test --bench    timings only (run it alone on a quiet machine)
//
// The checks compare ModalBank with four independent things: plain scalar loops written here, exact rotations in
// double, the real 16" crash stepped by the plain loop modal_cymbal_cpu had before the bank, and double-precision
// transcriptions of the shell and hi-hat prototypes' loops. The last three stand in for the Models built on the bank, so
// they also show how each of those loops maps to its calls.

#include "ModalBank.h"

#include "DrumData.h"
#include "DrumModel.h"
#include "Excitation.h"
#include "ModalCymbal.h"
#include "ModelRegistry.h"

#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace {

using drum::ModalBank;
using drum::ModeDef;
using drum::ModeRange;
using Backend = ModalBank::Backend;
using Shape = std::span<const float>;

constexpr double kPi = std::numbers::pi;

int gFailures = 0;

void check(bool ok, const std::string& what)
{
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok)
        ++gFailures;
}

void report(const std::string& what) { std::printf("[INFO] %s\n", what.c_str()); }

template <class... Args>
std::string fmt(const char* format, Args... args)
{
    char text[400];
    std::snprintf(text, sizeof(text), format, args...);
    return text;
}

// A small deterministic generator for test signals and gains.
struct Random {
    std::uint32_t state;
    double uniform()  // [0, 1)
    {
        state = state * 1664525u + 1013904223u;
        return double(state ^ (state >> 16)) / 4294967296.0;
    }
    float bipolar() { return float(2.0 * uniform() - 1.0); }
    int upTo(int n) { return 1 + int(uniform() * n); }
};

double peakOf(const std::vector<float>& x)
{
    double peak = 0.0;
    for (float v : x)
        peak = std::max(peak, std::abs(double(v)));
    return peak;
}

double maxDifference(const std::vector<float>& a, const std::vector<float>& b)
{
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
    return worst;
}

bool sameBits(std::span<const float> a, std::span<const float> b)
{
    return std::equal(a.begin(), a.end(), b.begin(), b.end());
}

// Counts heap allocations on any thread while it exists, through libmalloc's logging hook, so it sees malloc() and
// Accelerate's own as well as operator new. AddressSanitizer replaces libmalloc, so that build skips the check.
#if defined(__APPLE__) && defined(__has_feature)
    #if !__has_feature(address_sanitizer)
        #define DRUM_COUNTS_ALLOCATIONS 1
    #endif
#endif
#if defined(DRUM_COUNTS_ALLOCATIONS)
extern "C" {
typedef void(MallocLogger)(std::uint32_t type, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t result,
                           std::uint32_t skip);
extern MallocLogger* malloc_logger;
}
std::atomic<int> gAllocations{0};
void countAllocation(std::uint32_t type, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uint32_t)
{
    if ((type & 2u) != 0)  // stack_logging_type_alloc
        gAllocations.fetch_add(1);
}
struct AllocationCounter {
    AllocationCounter()
    {
        gAllocations = 0;
        malloc_logger = countAllocation;
    }
    ~AllocationCounter() { malloc_logger = nullptr; }
    int count() const { return gAllocations.load(); }
};
#endif

// ---- Kernels -----------------------------------------------------------------------------------------------------

constexpr int kKernelSamples = 10000;
constexpr double kRate = 48000.0;
constexpr double kNoiseHz = 60.0;
constexpr float kDrive = 0.001f;
constexpr double kTopShift = 0.024;  // 0.057 rad per sample for the 18 kHz Mode: testAccuracy()'s deepest need

// 53 Modes, so there are padding Modes and both tile widths, from 40 Hz to 18 kHz; the last is above Nyquist.
std::vector<ModeDef> kernelModes()
{
    std::vector<ModeDef> modes;
    for (int i = 0; i < 52; ++i)
        modes.push_back({40.0 * std::pow(450.0, i / 51.0), 0.5 + 0.4 * i});
    modes.push_back({30000.0, 1.0});
    return modes;
}

// A bank, per-Mode arrays and signals that exercise every option.
struct KernelCase {
    ModalBank bank;
    ModeRange range;
    std::vector<float> gainR, gainI, forceA, forceB, forceC, drive, weightsA, weightsB, ones;
    std::vector<float> att, pitch, env, signalA, signalB;

    explicit KernelCase(Backend backend, double noiseHz = kNoiseHz)
    {
        bank.prepare({.sampleRate = kRate, .enableNoise = true, .noiseBandwidthHz = noiseHz, .backend = backend});
        range = bank.addModes(kernelModes());
        Random random{12345u};
        for (auto* a : {&gainR, &gainI, &forceA, &forceB, &forceC, &drive, &weightsA, &weightsB, &ones}) {
            *a = bank.modeArray();
            for (float& v : *a)  // muted and padding Modes too: the bank has to ignore those
                v = a == &ones ? 1.0f : 0.1f * random.bipolar();
        }
        bank.exciteModes(gainR, gainI, 1.0f, range);
        bank.setNoiseDrive(range, drive, kDrive);
        for (int n = 0; n < kKernelSamples; ++n) {
            att.push_back(float(std::exp(-0.0002 * std::min(1.0, n / 960.0))));
            pitch.push_back(float(1.0 + kTopShift * std::exp(-n / 3000.0)));
            env.push_back(float(0.5 + 0.5 * std::sin(n * 0.003)));
            signalA.push_back(n < 300 ? float(0.02 * std::pow(std::sin(kPi * n / 300.0), 2.0)) : 0.0f);
            signalB.push_back(0.001f * random.bipolar());
        }
    }
};

enum : unsigned { kAtt = 1, kPitch = 2, kInput = 4, kNoise = 8, kEnv = 16, kPickups = 32, kOptions = 64 };

struct KernelResult {
    std::vector<float> out = std::vector<float>(kKernelSamples), pickA = out, pickB = out;
    std::vector<float> zr, zi;
    bool operator==(const KernelResult&) const = default;
};

// Renders a case with some options on, split into calls of `split(n)` samples.
template <class Split>
KernelResult runKernel(KernelCase& c, unsigned options, Split split)
{
    KernelResult r;
    int n = 0;
    while (n < kKernelSamples) {
        const int len = std::min(split(n), kKernelSamples - n);
        const ModalBank::Input inputs[] = {{.gainR = c.forceC, .gainI = c.forceA, .signal = c.signalA.data() + n},
                                           {.gainI = c.forceB, .signal = c.signalB.data() + n}};
        const ModalBank::Pickup pickups[] = {{c.weightsA, r.pickA.data() + n}, {c.weightsB, r.pickB.data() + n}};
        ModalBank::RenderArgs args{.out = r.out.data() + n};
        if ((options & kAtt) != 0)
            args.att = c.att.data() + n;
        if ((options & kPitch) != 0)
            args.pitch = c.pitch.data() + n;
        if ((options & kInput) != 0)
            args.inputs = inputs;
        args.noise = (options & kNoise) != 0;
        if ((options & kEnv) != 0)
            args.noiseEnv = c.env.data() + n;
        if ((options & kPickups) != 0)
            args.pickups = pickups;
        c.bank.render(c.range, len, args);
        n += len;
    }
    r.zr.assign(c.bank.stateR().begin(), c.bank.stateR().end());
    r.zi.assign(c.bank.stateI().begin(), c.bank.stateI().end());
    return r;
}

// The same, written out as plain loops over samples and then Modes: the reference. In float it is what the Models
// did by hand; in double, with the library's cosine and sine for the pitch shift, it is the exact answer for the
// bank's float coefficients.
template <class Real>
KernelResult plainKernel(const KernelCase& c, unsigned options)
{
    const std::size_t count = c.bank.size();
    std::vector<Real> zr(count), zi(count), qr(count), qi(count);
    std::vector<std::uint32_t> noise(count);
    const double pole = std::exp(-kPi * kNoiseHz / kRate);
    const Real noiseInput = Real(std::sqrt((1.0 - pole * pole) / 2.0));
    std::vector<ModeDef> modes = kernelModes();
    modes.resize(count);
    for (std::size_t k = 0; k < count; ++k) {
        const Real gate = Real(c.bank.gates()[k]);
        zr[k] = gate * Real(c.gainR[k]);
        zi[k] = gate * Real(c.gainI[k]);
        noise[k] = drum::cymbal::modeNoiseSeed(k);
    }
    KernelResult r;
    for (int n = 0; n < kKernelSamples; ++n) {
        const std::size_t t = std::size_t(n);
        Real out = 0, pickA = 0, pickB = 0;
        for (std::size_t k = 0; k < count; ++k) {
            const Real gate = Real(c.bank.gates()[k]);
            if ((options & kInput) != 0) {
                zr[k] += gate * Real(c.forceC[k]) * Real(c.signalA[t]);
                zi[k] += gate * (Real(c.forceA[k]) * Real(c.signalA[t]) + Real(c.forceB[k]) * Real(c.signalB[t]));
            }
            out += zr[k];
            pickA += Real(c.weightsA[k]) * zr[k];
            pickB += Real(c.weightsB[k]) * zr[k];
            const Real w = Real(c.bank.angles()[k]);
            std::complex<Real> turn(Real(c.bank.coefficientR()[k]), Real(c.bank.coefficientI()[k]));
            // The noise resonator's pole, rounded as ModalCymbal.h's Bank::build() rounds it.
            const double angle = 2.0 * kPi * modes[k].freqHz / kRate;
            std::complex<Real> noiseTurn(Real(float(pole * double(float(std::cos(angle))))),
                                         Real(float(pole * double(float(std::sin(angle))))));
            if ((options & kPitch) != 0) {
                const Real d = w * (Real(c.pitch[t]) - Real(1));
                const std::complex<Real> shift(std::cos(d), std::sin(d));
                turn *= shift;
                noiseTurn *= shift;
            }
            std::complex<Real> z = turn * std::complex<Real>(zr[k], zi[k]);
            if ((options & kAtt) != 0)
                z *= Real(c.att[t]);
            if ((options & kNoise) != 0) {
                const Real ur = Real(drum::cymbal::unitUniform(noise[k]));
                const Real ui = Real(drum::cymbal::unitUniform(noise[k]));
                const std::complex<Real> q =
                    noiseTurn * std::complex<Real>(qr[k], qi[k]) + noiseInput * std::complex<Real>(ur, ui);
                qr[k] = q.real();
                qi[k] = q.imag();
                z += gate * Real(kDrive * c.drive[k]) * ((options & kEnv) != 0 ? Real(c.env[t]) : Real(1)) * q;
            }
            zr[k] = z.real();
            zi[k] = z.imag();
        }
        r.out[t] = float(out);
        r.pickA[t] = float(pickA);
        r.pickB[t] = float(pickB);
    }
    return r;
}

const char* backendName(Backend b) { return b == Backend::Native ? "native" : "scalar"; }

void testKernels()
{
    std::printf("\n-- Kernels: %d samples, 53 Modes\n", kKernelSamples);
    const struct {
        const char* name;
        unsigned options;
    } kernels[] = {{"renderLinear", 0},
                   {"renderLinearAttenuated", kAtt},
                   {"renderDriven", kNoise},
                   {"renderDriven, Choke and envelope", kNoise | kAtt | kEnv},
                   {"renderPitchModulated", kPitch},
                   {"renderPitchModulated, Choke", kPitch | kAtt},
                   {"render: 2 inputs, 2 pickups", kInput | kPickups},
                   {"render: everything", kOptions - 1}};
    for (const auto& kernel : kernels) {
        for (Backend backend : {Backend::Native, Backend::Scalar}) {
            KernelCase c(backend);
            const KernelResult plain = plainKernel<float>(c, kernel.options);
            const KernelResult exact = plainKernel<double>(c, kernel.options);
            const KernelResult got = runKernel(c, kernel.options, [](int) { return kKernelSamples; });
            const double peak = peakOf(exact.out);
            double toPlain = maxDifference(got.out, plain.out), toExact = maxDifference(got.out, exact.out);
            if ((kernel.options & kPickups) != 0) {
                for (auto pick : {&KernelResult::pickA, &KernelResult::pickB}) {
                    toPlain = std::max(toPlain, maxDifference(got.*pick, plain.*pick));
                    toExact = std::max(toExact, maxDifference(got.*pick, exact.*pick));
                }
            }
            // A slowly moving pitch holds each float coefficient's rounding error for many samples, so against exact
            // arithmetic any float loop drifts a little further.
            const double exactLimit = (kernel.options & kPitch) != 0 ? 2e-5 : 1e-5;
            check(toPlain <= 1e-5 && toExact <= exactLimit,
                  fmt("%s (%s): within 1e-5 of plain float loops (%.1e) and %.0e of double (%.1e); peak %.2f",
                      kernel.name, backendName(backend), toPlain, exactLimit, toExact, peak));
        }
    }

    // Every combination of options: the backends agree to the bit, however the block is split.
    int backendsDiffer = 0, splitsDiffer = 0;
    Random random{99u};
    for (unsigned options = 0; options < kOptions; ++options) {
        KernelCase native(Backend::Native), scalar(Backend::Scalar), split(Backend::Native);
        const KernelResult whole = runKernel(native, options, [](int) { return kKernelSamples; });
        backendsDiffer += runKernel(scalar, options, [](int) { return kKernelSamples; }) == whole ? 0 : 1;
        splitsDiffer += runKernel(split, options, [&](int) { return random.upTo(300); }) == whole ? 0 : 1;
    }
    check(backendsDiffer == 0, fmt("the native and scalar backends give the same bits, output and state, for all 64 "
                                   "option sets (%d differ)", backendsDiffer));
    check(splitsDiffer == 0, fmt("random splits of 1-300 samples give the same bits for all 64 option sets (%d differ)",
                                 splitsDiffer));
    const int sizes[] = {64, 73, 512};
    for (Backend backend : {Backend::Native, Backend::Scalar}) {
        KernelResult blocks[3];
        for (int i = 0; i < 3; ++i) {
            KernelCase c(backend);
            blocks[i] = runKernel(c, kOptions - 1, [&](int) { return sizes[i]; });
        }
        const double worst =
            std::max(maxDifference(blocks[0].out, blocks[1].out), maxDifference(blocks[0].out, blocks[2].out));
        check(worst <= 1e-6, fmt("%s: blocks of 64, 73 and 512 agree within 1e-6 (%.1e)", backendName(backend), worst));
    }

    // Options at their neutral values change nothing.
    KernelCase plain(Backend::Native), neutral(Backend::Native);
    std::fill(neutral.att.begin(), neutral.att.end(), 1.0f);
    std::fill(neutral.pitch.begin(), neutral.pitch.end(), 1.0f);
    std::fill(neutral.env.begin(), neutral.env.end(), 1.0f);
    std::fill(neutral.signalA.begin(), neutral.signalA.end(), 0.0f);
    std::fill(neutral.signalB.begin(), neutral.signalB.end(), 0.0f);
    neutral.weightsA = neutral.ones;
    const KernelResult a = runKernel(plain, kNoise, [](int) { return kKernelSamples; });
    const KernelResult b = runKernel(neutral, kOptions - 1, [](int) { return kKernelSamples; });
    check(a.out == b.out && a.zr == b.zr && a.zi == b.zi && b.pickA == b.out,
          "att 1, pitch 1, envelope 1 and zero inputs give the same bits as leaving them out; a pickup of ones is the "
          "plain sum");

    // An impulse in an input signal is exciteModes() at that sample, and step() is one sample of render().
    KernelCase byInput(Backend::Native), byStrike(Backend::Native), byStep(Backend::Native);
    constexpr int kAt = 137;
    std::fill(byInput.signalA.begin(), byInput.signalA.end(), 0.0f);
    std::fill(byInput.signalB.begin(), byInput.signalB.end(), 0.0f);
    byInput.signalA[kAt] = 0.7f;
    const KernelResult viaInput = runKernel(byInput, kInput, [](int) { return kKernelSamples; });
    const KernelResult viaStrike = runKernel(byStrike, 0, [&](int n) {
        if (n == kAt)
            byStrike.bank.exciteModes(byStrike.forceC, byStrike.forceA, 0.7f, byStrike.range);
        return n < kAt ? kAt - n : kKernelSamples;
    });
    check(viaInput == viaStrike, "an impulse in an input signal is exciteModes() at that exact sample, to the bit");
    const Shape shapes[] = {byStep.forceA, byStep.forceB};
    KernelCase byRender(Backend::Native);
    std::fill(byRender.forceC.begin(), byRender.forceC.end(), 0.0f);
    const KernelResult viaRender = runKernel(byRender, kInput | kPitch | kAtt, [](int) { return kKernelSamples; });
    std::vector<float> stepped(kKernelSamples);
    for (int n = 0; n < kKernelSamples; ++n) {
        const std::size_t t = std::size_t(n);
        const float forces[] = {byStep.signalA[t], byStep.signalB[t]};
        stepped[t] = byStep.bank.step(byStep.range, shapes, forces, byStep.att[t], byStep.pitch[t]);
    }
    check(stepped == viaRender.out && sameBits(byStep.bank.stateR(), viaRender.zr),
          "step() with forces, Choke and pitch gives the same bits as render()");
}

void testNoise()
{
    std::printf("\n-- Noise\n");
    for (Backend backend : {Backend::Native, Backend::Scalar}) {
        // With no bandwidth the resonator is its input: each draw times noiseInput().
        KernelCase c(backend, 0.0);
        std::array<std::uint32_t, 8> states{};
        for (std::size_t j = 0; j < 8; ++j)
            states[j] = drum::cymbal::modeNoiseSeed(j);
        int wrong = 0;
        float out = 0.0f;
        for (int n = 0; n < 500; ++n) {
            c.bank.renderDriven(&out, nullptr, 1, c.range);
            for (std::size_t j = 0; j < 8; ++j) {
                const float ur = drum::cymbal::unitUniform(states[j]);
                const float ui = drum::cymbal::unitUniform(states[j]);
                wrong += c.bank.noiseR()[j] == c.bank.noiseInput() * ur ? 0 : 1;
                wrong += c.bank.noiseI()[j] == c.bank.noiseInput() * ui ? 0 : 1;
                wrong += c.bank.noiseStates()[j] == states[j] ? 0 : 1;
            }
        }
        check(wrong == 0, fmt("%s: 1,000 draws in each of 8 lanes are ModalCymbal.h's unitUniform(), bit for bit "
                              "(%d differ)", backendName(backend), wrong));
    }
    KernelCase rendered(Backend::Native), jumped(Backend::Native);
    runKernel(rendered, kNoise, [](int) { return kKernelSamples; });
    jumped.bank.advanceNoise(jumped.range, 9999);
    jumped.bank.advanceNoise(jumped.range, 1);
    jumped.bank.advanceNoise(jumped.range, 0);
    check(std::equal(rendered.bank.noiseStates().begin(), rendered.bank.noiseStates().end(),
                     jumped.bank.noiseStates().begin()),
          fmt("advanceNoise() lands where %d rendered samples do", kKernelSamples));

    // unitNoiseDrive() holds a Mode at mean |z|^2 = 1.
    ModalBank bank;
    bank.prepare({.sampleRate = kRate, .enableNoise = true, .noiseBandwidthHz = kNoiseHz});
    const ModeRange range = bank.addModes(std::vector<ModeDef>(256, ModeDef{3000.0, 20.0}));
    std::vector<float> drive = bank.modeArray();
    for (std::size_t k = 0; k < drive.size(); ++k)
        drive[k] = bank.unitNoiseDrive(k);
    bank.setNoiseDrive(range, drive, 1.0f);
    std::vector<float> out(480);
    double power = 0.0;
    for (int b = 0; b < 200; ++b) {
        bank.renderDriven(out.data(), nullptr, 480, range);
        if (b >= 50)
            power += 2.0 * bank.bandEnergy(range) / 256.0 / 150.0;
    }
    check(std::abs(power - 1.0) < 0.05,
          fmt("unitNoiseDrive() holds 256 driven Modes at mean |z|^2 = %.3f (1 +- 0.05)", power));
}

// ---- Control rate, muting and silence ----------------------------------------------------------------------------

void testControl()
{
    std::printf("\n-- Control rate, muting and silence\n");

    // Excite, inputs and noise leave padding and muted Modes alone, whatever their gains hold.
    {
        KernelCase c(Backend::Native);
        const KernelResult r = runKernel(c, kInput | kNoise, [](int) { return 64; });
        bool silent = c.bank.gates()[52] == 0.0f;
        for (std::size_t k = 52; k < c.bank.size(); ++k)
            silent = silent && r.zr[k] == 0.0f && r.zi[k] == 0.0f;
        check(silent && c.bank.size() == 56, "a Mode above Nyquist and the padding Modes never sound");
    }

    // The setters change coefficients, never the ringing state, and agree with exact arithmetic.
    {
        KernelCase c(Backend::Native);
        const std::vector<float> zr(c.bank.stateR().begin(), c.bank.stateR().end());
        std::vector<float> clamp = c.bank.modeArray();
        for (std::size_t k = 0; k < clamp.size(); ++k)
            clamp[k] = float(5.0 + 80.0 * double(k));  // to 4,400/s, past the series' range
        c.bank.setTuning(c.range, 1.1);
        c.bank.setDecayScale(c.range, 0.5);
        c.bank.setDamping(c.range, clamp, 1.0f);
        c.bank.setPitch(c.range, 1.03f);
        double worst = 0.0;
        const auto modes = kernelModes();
        for (std::size_t k = 0; k < 51; ++k) {  // the last two are past Nyquist now
            const double w = 2.0 * kPi * modes[k].freqHz * 1.1 * double(1.03f) / kRate;
            const double r = std::exp(-(modes[k].decayPerSecond / 0.5 + double(clamp[k])) / kRate);
            if (modes[k].freqHz * 1.1 < 0.5 * kRate)
                worst = std::max({worst, std::abs(r * std::cos(w) - double(c.bank.coefficientR()[k])),
                                  std::abs(r * std::sin(w) - double(c.bank.coefficientI()[k]))});
        }
        check(worst < 3e-7, fmt("tuning, decay scale, damping by Mode and pitch combine to the exact coefficients "
                                "(within %.1e)", worst));
        check(std::equal(zr.begin(), zr.end(), c.bank.stateR().begin()), "and none of them touches the ringing state");
        KernelCase scalar(Backend::Scalar);
        scalar.bank.setTuning(scalar.range, 1.1);
        scalar.bank.setDecayScale(scalar.range, 0.5);
        scalar.bank.setDamping(scalar.range, clamp, 1.0f);
        scalar.bank.setPitch(scalar.range, 1.03f);
        check(sameBits(c.bank.coefficientR(), scalar.bank.coefficientR()) &&
                  sameBits(c.bank.coefficientI(), scalar.bank.coefficientI()),
              "the scalar backend's coefficients are the same bits");
        c.bank.setTuning(c.range, 1.0);
        c.bank.setDecayScale(c.range, 1.0);
        c.bank.setDamping(c.range, 0.0f);
        c.bank.setPitch(c.range, 1.0f);
        const KernelCase fresh(Backend::Native);
        check(std::equal(c.bank.coefficientR().begin(), c.bank.coefficientR().begin() + 52,
                         fresh.bank.coefficientR().begin()),
              "and back at their neutral values the coefficients are the original bits");
    }

    // Stepping the damping hard at control rate leaves no click: a 100 Hz Mode, clamped from 1/s to 200/s.
    {
        ModalBank bank;
        bank.prepare({.sampleRate = kRate});
        const ModeRange range = bank.addModes(std::vector<ModeDef>{{100.0, 1.0}});
        std::vector<float> one = bank.modeArray();
        one[0] = 1.0f;
        bank.exciteModes({}, one, -1.0f, range);
        std::vector<float> y(9600);
        bank.renderLinear(y.data(), 4800, range);
        bank.setDamping(range, 200.0f);
        bank.renderLinear(y.data() + 4800, 4800, range);
        double before = 0.0, at = 0.0;  // the largest jump between samples, before and across the change
        for (std::size_t n = 2; n < 4800; ++n)
            before = std::max(before, std::abs(double(y[n]) - double(y[n - 1])));
        for (std::size_t n = 4799; n < 4810; ++n)
            at = std::max(at, std::abs(double(y[n]) - double(y[n - 1])));
        check(at <= before * 1.001, fmt("a damping step from 1/s to 200/s doesn't click: largest sample step %.5f, "
                                        "%.5f before it", at, before));
    }

    // Nyquist: a ringing Mode tuned past it fades where it was, then ignores Strikes; tuned back it sounds again.
    {
        ModalBank bank;
        bank.prepare({.sampleRate = kRate});
        const ModeRange range = bank.addModes(std::vector<ModeDef>{{15000.0, 1.0}});
        std::vector<float> one = bank.modeArray();
        one[0] = 1.0f;
        bank.exciteModes(one, {}, 1.0f, range);
        std::vector<float> y(480);
        bank.renderLinear(y.data(), 480, range);
        bank.setTuning(range, 2.0);
        const double w = double(bank.angles()[0]) * kRate / (2.0 * kPi);
        bank.renderLinear(y.data(), 480, range);
        const double faded = std::sqrt(2.0 * bank.bandEnergy(range));
        bank.exciteModes(one, {}, 1.0f, range);
        const bool ignored = std::sqrt(2.0 * bank.bandEnergy(range)) == faded;
        bank.setTuning(range, 1.2);
        bank.exciteModes(one, {}, 1.0f, range);
        check(faded < 1e-5 && std::abs(w - 15000.0) < 0.1 && ignored && bank.bandEnergy(range) > 0.4,
              fmt("a Mode tuned past Nyquist while ringing fades (to %.1e in 10 ms) at the frequency it had, ignores "
                  "Strikes, and sounds again once tuned back", faded));
    }

    // setModes() swaps the Modes in place.
    {
        ModalBank bank, direct;
        bank.prepare({.sampleRate = kRate});
        direct.prepare({.sampleRate = kRate});
        const ModeRange range = bank.addModes(std::vector<ModeDef>(24, ModeDef{500.0, 3.0}));
        const std::vector<ModeDef> other(10, ModeDef{1234.5, 7.0});
        direct.addModes(other);
        bank.setModes(range, other);
        bool same = bank.gates()[10] == 0.0f && bank.gates()[23] == 0.0f;
        for (std::size_t k = 0; k < 10; ++k)
            same = same && bank.coefficientR()[k] == direct.coefficientR()[k] && bank.gates()[k] == 1.0f;
        check(same, "setModes() replaces a range's Modes and mutes the rest of it");
    }

    // Silence.
    {
        KernelCase c(Backend::Native);
        c.bank.reset();
        const bool silentAtReset = c.bank.isSilent();
        c.bank.exciteModes(c.gainR, c.gainI, 1.0f, c.range);
        const bool awake = !c.bank.isSilent();
        std::vector<float> y(512);
        double heard = 0.0;
        int blocks = 0;
        while (!c.bank.isSilent() && blocks < 5000) {
            c.bank.renderLinear(y.data(), 512, c.range);
            ++blocks;
        }
        c.bank.renderLinear(y.data(), 512, c.range);
        heard = peakOf(y);
        std::vector<float> faint = c.bank.modeArray();
        faint[5] = 1e-6f;
        c.bank.exciteModes(faint, {}, 1.0f, c.range);
        const bool wakes = !c.bank.isSilent();
        c.bank.reset();
        c.bank.setNoiseDrive(c.range, c.drive, 0.01f);
        const bool drivenIsAwake = !c.bank.isSilent();
        check(silentAtReset && awake && blocks < 5000 && heard < 1e-5 && wakes && drivenIsAwake,
              fmt("isSilent(): true after reset and once the ring is gone (%.1e left, after %.1f s), false from the "
                  "sample of a -120 dB Strike and while noise still drives it", heard, blocks * 512 / kRate));
    }

#if defined(DRUM_COUNTS_ALLOCATIONS)
    // Nothing after building allocates.
    {
        KernelCase c(Backend::Native);
        std::vector<float> y(512), a(512), b(512), u(2);
        const std::vector<ModeDef> modes = kernelModes();
        const Shape shapes[] = {c.forceA, c.forceB};
        const float forces[] = {0.1f, 0.2f};
        const ModalBank::Input input{.gainI = c.forceA, .signal = c.signalA.data()};
        const ModalBank::Pickup pickups[] = {{c.weightsA, a.data()}, {c.weightsB, b.data()}};
        int control = 0, rendering = 0;
        {
            AllocationCounter counter;
            void* volatile seen = std::malloc(16);
            std::free(seen);
            control = counter.count();
        }
        {
            AllocationCounter counter;
            c.bank.setTuning(c.range, 1.3);
            c.bank.setDecayScale(c.range, 2.0);
            c.bank.setModes(c.range, modes);
            c.bank.setDamping(c.range, c.ones, 40.0f);
            c.bank.setDamping(c.range, 4000.0f);
            c.bank.setPitch(c.range, 1.02f);
            c.bank.setNoiseDrive(c.range, c.drive, 0.5f);
            c.bank.exciteModes(c.gainR, c.gainI, 0.5f, c.range, c.ones);
            c.bank.render(c.range, 512, {.out = y.data(), .att = c.att.data(), .pitch = c.pitch.data(),
                                         .inputs = {&input, 1}, .pickups = pickups, .noise = true,
                                         .noiseEnv = c.env.data()});
            c.bank.renderLinear(y.data(), 512, c.range);
            c.bank.readPorts(c.range, shapes, u.data());
            c.bank.step(c.range, shapes, forces, 0.99f, 1.01f);
            c.bank.advanceNoise(c.range, 1000);
            c.bank.isSilent();
            c.bank.reset();
            rendering = counter.count();
        }
        check(control == 1 && rendering == 0,
              fmt("nothing after building allocates (%d; the counter sees a malloc()'s %d)", rendering, control));
    }
#endif
}

// ---- Accuracy over a long ring -----------------------------------------------------------------------------------

// One Mode rung for `seconds` at a held pitch ratio through renderPitchModulated (or renderLinear at ratio 1), against
// the exact decay and phase of the coefficients the bank was asked for.
struct Drift {
    double decibels;  // the level's error at the end
    double hertz;     // the frequency's
};
Drift ringDrift(double freqHz, double decay, float ratio, double seconds, double sampleRate)
{
    ModalBank bank;
    bank.prepare({.sampleRate = sampleRate});
    const ModeRange range = bank.addModes(std::vector<ModeDef>{{freqHz, decay}});
    std::vector<float> one = bank.modeArray();
    one[0] = 1.0f;
    bank.exciteModes(one, {}, 1.0f, range);
    const std::vector<float> pitch(480, ratio);
    std::vector<float> y(480);
    const double exactTurn = 2.0 * kPi * freqHz * double(ratio) / sampleRate * 480.0;
    double phase = 0.0, phaseError = 0.0;
    const int blocks = int(seconds * sampleRate / 480.0);
    for (int b = 0; b < blocks; ++b) {
        if (ratio == 1.0f)
            bank.renderLinear(y.data(), 480, range);
        else
            bank.renderPitchModulated(y.data(), pitch.data(), nullptr, 480, range);
        const double now = std::atan2(double(bank.stateI()[0]), double(bank.stateR()[0]));
        phaseError += std::remainder(now - phase - exactTurn, 2.0 * kPi);
        phase = now;
    }
    const double time = blocks * 480.0 / sampleRate;
    const double level = 10.0 * std::log10(2.0 * bank.bandEnergy(range));
    return {level + 20.0 / std::numbers::ln10 * decay * time, phaseError / (2.0 * kPi * time)};
}

void testAccuracy()
{
    std::printf("\n-- Accuracy over a long ring\n");
    // The crash's slowest Mode is 120.1 Hz at 0.0645/s (T60 107 s).
    const Drift slow = ringDrift(120.1, 0.0645, 1.0f, 60.0, kRate);
    const Drift mid = ringDrift(3617.2, 2.35, 1.0f, 20.0, kRate);
    check(std::abs(slow.decibels) < 2.0 && std::abs(mid.decibels) < 0.5,
          fmt("renderLinear: after 60 s a 120 Hz, T60 107 s Mode is %+.3f dB off its exact decay (%+.1e Hz); after 20 s "
              "a 3.6 kHz, T60 2.9 s Mode %+.3f dB (%+.1e Hz)", slow.decibels, slow.hertz, mid.decibels, mid.hertz));

    // The deepest shift each consumer needs: its highest Mode, tuned up an octave, at 44.1 kHz. The shells' dive is
    // the prototype's cents at the top of its energy clamp; the hi-hat's is its clamping stiffening.
    const auto ratioOf = [](double cents) { return std::pow(2.0, cents / 1200.0); };
    const struct {
        const char* name;
        double topHz, ratio;
    } needs[] = {{"kick", 2.0 * 445.5, ratioOf(115.0 * 2.6)},
                 {"high tom", 2.0 * 1795.0, ratioOf(68.0 * 2.6)},
                 {"floor tom", 2.0 * 905.5, ratioOf(82.0 * 2.6)},
                 {"snare", 2.0 * 2764.8, ratioOf(32.0 * 2.5)},
                 {"hi-hat body", 2.0 * 2500.0, 1.032},
                 {"hi-hat top", 20000.0, 1.015}};
    for (const auto& need : needs) {
        const double angle = 2.0 * kPi * need.topHz / 44100.0 * (need.ratio - 1.0);
        const Drift drift = ringDrift(need.topHz, 1.0, float(need.ratio), 5.0, 44100.0);
        const Drift still = ringDrift(need.topHz, 1.0, 1.0f, 5.0, 44100.0);
        const double hertz = drift.hertz + need.topHz * (need.ratio - double(float(need.ratio)));
        const double shiftOnly = drift.decibels - still.decibels;  // the rest is float coefficients' rounding
        check(angle <= 0.5 * double(ModalBank::kPitchAngleAccurate) && std::abs(shiftOnly) < 0.1 &&
                  std::abs(hertz) < 0.01,
              fmt("%s: %.0f Hz up %.1f%% is %.3f rad per sample; held 5 s that costs %+.3f dB and %+.4f Hz (unshifted, "
                  "the Mode is %+.3f dB off its exact decay)", need.name, need.topHz, 100.0 * (need.ratio - 1.0), angle,
                  shiftOnly, hertz, still.decibels));
    }

    // The bound itself, and beyond it.
    const double topHz = 8000.0;
    const double w = 2.0 * kPi * topHz / kRate;
    for (double angle : {0.125, 0.25, 0.5, 1.0}) {
        const float ratio = float(1.0 + angle / w);
        const double seconds = angle > 0.5 ? 0.05 : 1.0;
        const Drift drift = ringDrift(topHz, 1.0, ratio, seconds, kRate);
        const std::string line = fmt("an angle of %.3f rad per sample costs %+.2f dB/s and %+.3f Hz at 48 kHz", angle,
                                     drift.decibels / seconds, drift.hertz);
        if (angle <= double(ModalBank::kPitchAngleAccurate))
            check(std::abs(drift.decibels) < 0.8 && std::abs(drift.hertz) < 0.08, line);
        else
            report(line);
    }
    // Never a gain, up to 2.8 rad: |z| after one sample, against the unshifted Mode's.
    double most = 0.0;
    ModalBank bank;
    bank.prepare({.sampleRate = kRate});
    const ModeRange range = bank.addModes(std::vector<ModeDef>{{12000.0, 0.0}});
    std::vector<float> one = bank.modeArray();
    one[0] = 1.0f;
    for (double angle = -2.8; angle <= 2.8; angle += 0.001) {
        bank.reset();
        bank.exciteModes(one, {}, 1.0f, range);
        bank.step(range, {}, nullptr, 1.0f, float(1.0 + angle / (0.5 * kPi)));
        most = std::max(most, std::sqrt(2.0 * bank.bandEnergy(range)));
    }
    check(most <= 1.0 + 2e-7, fmt("no shift up to 2.8 rad per sample makes a Mode grow (largest gain 1 %+.1e)", most - 1.0));
}

// ---- The real cymbal ---------------------------------------------------------------------------------------------

namespace cymbal = drum::cymbal;
namespace ex = drum::excitation;

// The one place this test makes ModelParams: the registered cymbal's defaults, and what the shared cymbal code makes of
// them. The rest of the test only passes `params` on to the registered Model.
struct CymbalControls {
    drum::ModelParams params;
    cymbal::BloomSettings bloom;
    float decay;
    float tickLevelDb;
};
CymbalControls cymbalDefaults(const drum::DrumData& data)
{
    const cymbal::CymbalMods mods(data);
    drum::ModelParams params;
    for (std::size_t i = 0; i < mods.specs().size(); ++i)
        params.mods[i] = mods.specs()[i].defaultNorm;
    return {params, mods.bloom(params), cymbal::decayScale(params), mods.tickLevelDb(params)};
}

// A cymbal but for its Modes: the Strikes, the Choke, the cascade, the fill and the tick are ModalCymbal.h's own, and
// the Modes are whatever a subclass steps.
class CymbalAround {
public:
    CymbalAround(const drum::DrumData& data, const CymbalControls& controls, double sampleRate, int maxBlock)
        : data_(data), controls_(controls), sampleRate_(sampleRate)
    {
        table_.build(data, sampleRate);
        table_.setSpread(controls.bloom.spread);
        refs_.prepare(data, table_, sampleRate);
        refs_.setDark(controls.bloom.darkDb);
        refs_.setTimes(controls.bloom.tauStage, controls.bloom.tauBath);
        tick_.prepare(data, sampleRate);
        fill_.prepare(table_);
        choke_.prepare(sampleRate);
        gains_.reserve(table_.size());
        att_.resize(std::size_t(maxBlock));
    }
    virtual ~CymbalAround() = default;

    void render(float* out, int numSamples, std::span<const drum::ModelEvent> events)
    {
        const drum::ScopedFlushDenormals flushDenormals;
        std::size_t next = 0;
        int pos = 0;
        while (pos < numSamples) {
            if (controlRemaining_ == 0) {
                controlTick();
                controlRemaining_ = cymbal::kControlBlock;
            }
            while (next < events.size() && events[next].sampleOffset <= pos)
                apply(events[next++]);
            int end = std::min(numSamples, pos + controlRemaining_);
            if (next < events.size())
                end = std::min(end, std::max(events[next].sampleOffset, pos + 1));
            renderSpan(out + pos, end - pos);
            controlRemaining_ -= end - pos;
            pos = end;
        }
    }

    // The Modes' share of a block alone (the benchmark times it). `att` is null without a Choke.
    virtual void renderModes(float* out, const float* att, int len) = 0;

    const cymbal::Bank& table() const { return table_; }
    // Whether the Bloom has really run: it is on, and its cascade has driven the Modes.
    bool bloomed() const { return controls_.bloom.on && controls_.bloom.level > 0.0 && loudestDrive_ > 0.1f; }

protected:
    virtual double stage1Energy() const = 0;
    // The drive of each stage's Modes, and the drain, from here on.
    virtual void drive(const std::array<float, cymbal::kStages>& stageDrive, double gamma) = 0;
    // A Strike's gain for each Mode, in table()'s order.
    virtual void start(const std::vector<float>& gains) = 0;

    const drum::DrumData& data_;
    CymbalControls controls_;
    double sampleRate_;
    cymbal::Bank table_;

private:
    void controlTick()
    {
        const auto rates = cymbal::cascadeRates(refs_.tauStage(), refs_.tauBath(), choke_.rate(),
                                                cymbal::kControlBlock / sampleRate_);
        const double e1 = stage1Energy() / refs_.stage1Reference();
        cymbal::CascadeOutput cascade;
        const double gamma =
            cymbal::cascadeTick(data_.bloom, table_, refs_, controls_.bloom.level, e1, rates, cascade_, cascade);
        fillAmp_ = cascade.fillAmp;
        for (float d : cascade.drive)
            loudestDrive_ = std::max(loudestDrive_, d);
        drive(cascade.drive, gamma);
    }

    void apply(const drum::ModelEvent& event)
    {
        if (event.type == drum::ModelEventType::Choke) {
            choke_.start();
            return;
        }
        if (event.type != drum::ModelEventType::Strike)
            return;
        choke_.end();
        const double strength = ex::strengthForVelocity(data_.excitation, event.velocity);
        const auto gains = ex::strikeGains(data_.excitation, strength, controls_.bloom.darkDb, table_.mainEnergy,
                                           table_.highEnergy);
        const std::size_t spot = cymbal::spotOf(event.articulation);
        const double ringPower = table_.modeGains(gains, spot, gains_);
        start(gains_);
        tick_.strike(data_, strength, ringPower, spot, controls_.tickLevelDb);
    }

    void renderSpan(float* out, int len)
    {
        for (int n = 0; n < len; ++n)
            att_[std::size_t(n)] = choke_.next();
        const bool choking = att_[std::size_t(len - 1)] != 1.0f;
        renderModes(out, choking ? att_.data() : nullptr, len);
        std::array<double, cymbal::kStages> filtered{};
        for (int n = 0; n < len; ++n) {
            fill_.next(filtered);
            double fill = 0.0;
            for (std::size_t s = 0; s < cymbal::kStages; ++s)
                if (table_.fillOn[s])
                    fill += double(fillAmp_[s]) * table_.fillNorm[s] * filtered[s];
            out[n] = (out[n] + float(fill)) + tick_.next();
        }
    }

    cymbal::BloomReferences refs_;
    cymbal::Cascade cascade_;
    cymbal::ChokeRamp choke_;
    cymbal::TickVoice tick_;
    cymbal::FillNoise fill_;
    std::array<float, cymbal::kStages> fillAmp_{};
    float loudestDrive_ = 0.0f;
    std::vector<float> gains_, att_;
    int controlRemaining_ = 0;
};

// Its Modes on ModalBank, as the registered Models have them, on either backend.
class BankCymbal final : public CymbalAround {
public:
    BankCymbal(const drum::DrumData& data, const CymbalControls& controls, double sampleRate, int maxBlock,
               Backend backend = Backend::Native)
        : CymbalAround(data, controls, sampleRate, maxBlock)
    {
        bank_.prepare({.sampleRate = sampleRate, .enableNoise = true, .noiseBandwidthHz = data.bloom.noiseBwHz,
                       .backend = backend});
        bank_.addModes(table_.modes);
        bank_.setDecayScale(bank_.all(), double(controls.decay));
        driveFactor_ = bank_.modeArray();
        for (std::size_t k = 0; k < bank_.size(); ++k) {
            driveFactor_[k] = table_.driveFactor(k, controls.decay);
            if (table_.row[k] != cymbal::Bank::kPadding)
                bank_.setNoiseSeed(k, cymbal::modeNoiseSeed(table_.row[k]));
        }
    }

    void renderModes(float* out, const float* att, int len) override
    {
        bank_.render(table_.stage1, len, {.out = out, .att = att});
        bank_.renderDriven(out, att, len, table_.driven, true);
        bank_.render(table_.wash, len, {.out = out, .accumulate = true, .att = att});
    }

    ModalBank& bank() { return bank_; }
    std::size_t linearModes() const { return table_.stage1.size() + table_.wash.size(); }
    std::size_t drivenModes() const { return table_.driven.size(); }

protected:
    double stage1Energy() const override { return bank_.bandEnergy(table_.stage1); }
    void drive(const std::array<float, cymbal::kStages>& stageDrive, double gamma) override
    {
        for (std::size_t s = 0; s < cymbal::kStages; ++s)
            bank_.setNoiseDrive(table_.stages[s], driveFactor_, stageDrive[s]);
        bank_.setDamping(bank_.all(), table_.drainW, float(gamma));
    }
    void start(const std::vector<float>& gains) override
    {
        bank_.exciteModes(table_.unitR, table_.unitI, 1.0f, bank_.all(), gains);
    }

private:
    ModalBank bank_;
    std::vector<float> driveFactor_;
};

// Its Modes stepped by the plain scalar loop modal_cymbal_cpu had before ModalBank (Phase 2), one after another in the
// tables' order: the reference neither the bank nor the registered Models have any part in. Each Mode's coefficients
// come from its table row here.
class ScalarCymbal final : public CymbalAround {
public:
    ScalarCymbal(const drum::DrumData& data, const CymbalControls& controls, double sampleRate, int maxBlock)
        : CymbalAround(data, controls, sampleRate, maxBlock)
    {
        const double pole = std::exp(-kPi * data.bloom.noiseBwHz / sampleRate);
        input_ = float(std::sqrt(1.0 - pole * pole) / std::sqrt(2.0));
        for (std::size_t i = 0; i < data.modes.size() + data.wash.size(); ++i) {
            const bool wash = i >= data.modes.size();
            const drum::ModeRow& row = wash ? data.wash[i - data.modes.size()] : data.modes[i];
            const double w = 2.0 * kPi * row.freqHz / sampleRate;
            Mode m;
            m.sounds = row.freqHz < 0.5 * sampleRate;
            m.r = std::exp(-row.decayPerSecond / double(controls.decay) / sampleRate);
            m.cosW = float(std::cos(w));
            m.sinW = float(std::sin(w));
            m.startR = float(row.level * std::cos(row.phaseRad));
            m.startI = float(row.level * std::sin(row.phaseRad));
            m.stage = wash ? 0 : cymbal::stageOf(data.bloom, row.freqHz);
            m.drain = cymbal::drainWeight(data.bloom, row.freqHz);
            m.rqc = float(pole * double(m.cosW));
            m.rqs = float(pole * double(m.sinW));
            if (m.stage >= 2)  // the Bloom's spread is 0 by default
                m.driveFactor = float(row.level * std::sqrt((1.0 - m.r * m.r) * (1.0 - m.r * pole) / (1.0 + m.r * pole)));
            m.noise = cymbal::modeNoiseSeed(i);
            modes_.push_back(m);
        }
        damp(0.0);
    }

    void renderModes(float* out, const float* att, int len) override
    {
        for (int n = 0; n < len; ++n) {
            const float attenuation = att != nullptr ? att[n] : 1.0f;
            float acc[8] = {};
            for (std::size_t i = 0; i < modes_.size(); ++i) {
                Mode& m = modes_[i];
                const float a = m.zr;
                const float b = m.zi;
                acc[i % 8] += a;
                m.zr = attenuation * (m.cr * a - m.sr * b);
                m.zi = attenuation * (m.sr * a + m.cr * b);
                if (m.stage < 2)
                    continue;
                const float ur = cymbal::unitUniform(m.noise);
                const float ui = cymbal::unitUniform(m.noise);
                const float qr = (m.rqc * m.qr - m.rqs * m.qi) + input_ * ur;
                const float qi = (m.rqs * m.qr + m.rqc * m.qi) + input_ * ui;
                m.qr = qr;
                m.qi = qi;
                m.zr += m.beta * qr;
                m.zi += m.beta * qi;
            }
            out[n] = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        }
    }

protected:
    double stage1Energy() const override
    {
        double e = 0.0;
        for (const Mode& m : modes_)
            if (m.stage == 1)
                e += 0.5 * (double(m.zr) * double(m.zr) + double(m.zi) * double(m.zi));
        return e;
    }
    void drive(const std::array<float, cymbal::kStages>& stageDrive, double gamma) override
    {
        for (Mode& m : modes_)
            m.beta = m.stage >= 2 && m.sounds ? stageDrive[std::size_t(m.stage - 2)] * m.driveFactor : 0.0f;
        damp(gamma);
    }
    void start(const std::vector<float>& gains) override
    {
        for (std::size_t k = 0; k < gains.size(); ++k) {
            if (table_.row[k] == cymbal::Bank::kPadding)
                continue;
            Mode& m = modes_[table_.row[k]];
            m.zr += m.sounds ? gains[k] * m.startR : 0.0f;
            m.zi += m.sounds ? gains[k] * m.startI : 0.0f;
        }
    }

private:
    struct Mode {
        bool sounds = false;
        double r = 0.0, drain = 0.0;
        float cosW = 1.0f, sinW = 0.0f, startR = 0.0f, startI = 0.0f, rqc = 0.0f, rqs = 0.0f, driveFactor = 0.0f;
        int stage = 0;
        float cr = 0.0f, sr = 0.0f, zr = 0.0f, zi = 0.0f, qr = 0.0f, qi = 0.0f, beta = 0.0f;
        std::uint32_t noise = 0;
    };

    void damp(double gamma)
    {
        for (Mode& m : modes_) {
            const float d = cymbal::drainFactor(float(m.drain) * float(gamma) * float(1.0 / sampleRate_));
            m.cr = float(m.r * double(m.cosW)) * d;
            m.sr = float(m.r * double(m.sinW)) * d;
        }
    }

    float input_ = 0.0f;
    std::vector<Mode> modes_;
};

// Renders `total` samples in blocks, giving each block its events, rebased.
template <class Render>
std::vector<float> inBlocks(int total, int block, const std::vector<drum::ModelEvent>& events, Render render)
{
    std::vector<float> y(std::size_t(total), 0.0f);
    std::vector<drum::ModelEvent> own;
    for (int start = 0; start < total; start += block) {
        const int len = std::min(block, total - start);
        own.clear();
        for (drum::ModelEvent e : events)
            if (e.sampleOffset >= start && e.sampleOffset < start + len) {
                e.sampleOffset -= start;
                own.push_back(e);
            }
        render(y.data() + start, len, std::span<const drum::ModelEvent>(own));
    }
    return y;
}

void testCymbal()
{
    std::printf("\n-- The real 16\" crash, Bloom on, against a plain scalar loop\n");
    const drum::DrumData& data = drum::drums::crash_cc0();
    const CymbalControls controls = cymbalDefaults(data);

    // The coefficients the CPU and GPU cymbals share: the plain formulas', to the bit, drain included.
    {
        BankCymbal c(data, controls, kRate, 512);
        const cymbal::Bank& t = c.table();
        int differ = 0, modes = 0;
        for (float gamma : {0.0f, 0.37f, 9.0f}) {
            c.bank().setDamping(c.bank().all(), t.drainW, gamma);
            for (std::size_t k = 0; k < c.bank().size(); ++k) {
                if (t.row[k] == cymbal::Bank::kPadding || c.bank().gates()[k] == 0.0f)
                    continue;
                const double dt = 1.0 / kRate;
                const double r = std::exp(-t.modes[k].decayPerSecond / double(controls.decay) * dt);
                const double w = 2.0 * kPi * t.modes[k].freqHz / kRate;
                const float d = cymbal::drainFactor(t.drainW[k] * gamma * float(dt));
                ++modes;
                differ += c.bank().coefficientR()[k] == float(r * double(float(std::cos(w)))) * d &&
                                  c.bank().coefficientI()[k] == float(r * double(float(std::sin(w)))) * d
                              ? 0
                              : 1;
            }
        }
        check(differ == 0, fmt("setDamping() gives the plain formula's drained coefficients, bit for bit (%d of %d differ)",
                               differ, modes));
    }

    using Type = drum::ModelEventType;
    const int total = int(6.0 * kRate);
    std::vector<drum::ModelEvent> events(4);
    const struct {
        Type type;
        int at;
        float velocity;
    } script[] = {{Type::Strike, 100, 1.0f},      // a hard Strike, left to ring 3 s
                  {Type::Strike, 144777, 0.6f},   // a re-Strike onto the ring
                  {Type::Choke, 192001, 0.0f},    // a Choke
                  {Type::Strike, 216050, 1.0f}};  // and a Strike after it
    for (std::size_t i = 0; i < events.size(); ++i) {
        events[i].type = script[i].type;
        events[i].sampleOffset = script[i].at;
        events[i].velocity = script[i].velocity;
    }
    auto model = drum::ModelRegistry::create("modal_cymbal_cpu");
    if (!model) {
        check(false, "modal_cymbal_cpu is in the registry");
        return;
    }
    ScalarCymbal scalar(data, controls, kRate, 512);
    const auto reference =
        inBlocks(total, 512, events, [&](float* out, int len, auto own) { scalar.render(out, len, own); });
    const double peak = peakOf(reference);
    check(scalar.bloomed(), "the Bloom was on and drove the Modes");
    // The worst sample in each stretch: the shape of the error says where it comes from.
    const auto compare = [&](const std::vector<float>& got, int block, const char* name) {
        double worst = 0.0;
        std::string where;
        const int edges[] = {0, 4800, 48000, 144777, 192001, 216050, total};
        const char* names[] = {"attack", "to 1 s", "to 3 s", "re-Strike", "Choke", "last Strike"};
        for (int part = 0; part < 6; ++part) {
            double w = 0.0;
            for (int n = edges[part]; n < edges[part + 1]; ++n)
                w = std::max(w, std::abs(double(got[std::size_t(n)]) - double(reference[std::size_t(n)])) / peak);
            worst = std::max(worst, w);
            where += fmt("%s%s %.1e", part == 0 ? "" : ", ", names[part], w);
        }
        check(worst <= 1e-5, fmt("blocks of %d, %s: within 1e-5 of the plain loop's peak (%.2e: %s)", block, name, worst,
                                 where.c_str()));
    };
    std::vector<float> first;
    for (int block : {512, 73}) {
        for (Backend backend : {Backend::Native, Backend::Scalar}) {
            BankCymbal c(data, controls, kRate, block, backend);
            const auto got =
                inBlocks(total, block, events, [&](float* out, int len, auto own) { c.render(out, len, own); });
            check(c.bloomed(), "the Bloom was on and drove the Modes");
            compare(got, block, backendName(backend));
            if (first.empty())
                first = got;
            else
                check(got == first, "and the same bits as blocks of 512, native");
        }
        model->prepare(kRate, block);
        model->reset();
        compare(inBlocks(total, block, events,
                         [&](float* out, int len, auto own) { model->render(out, len, own, controls.params); }),
                block, "the registered modal_cymbal_cpu");
    }
}

// ---- The shell prototype (ticket 06) -----------------------------------------------------------------------------

// render_snare_v3.cpp's two heads, hoop and wires (.scratch/drum-shells/prototypes/06-shells-and-snare): a force pulse
// into the batter head, its energy bending both heads' pitch every sample, the air cavity between their first Modes,
// the delayed blast into the resonant head, six pickups under the wires, and the wires driven by a signal. `Real`
// loops in double are the prototype's; the prototype reads after it advances, so its sample n is the bank's n + 1.
struct ShellSetup {
    static constexpr std::size_t kBatter = 64, kReso = 44, kWires = 80, kUnderWires = 24;
    std::vector<ModeDef> batter, reso, wires;
    std::vector<double> batterForce, resoForce, batterMic, resoMic, wireGain;
    std::array<std::vector<double>, 6> points;
    std::vector<double> pulse, wireSignal;
    static constexpr int kTransit = 20, kSamples = 24000;
    static constexpr double kAir = 0.0028, kChoke = 20.0, kSnaresOn = 8.5;

    ShellSetup()
    {
        Random random{777u};
        auto head = [&](std::vector<ModeDef>& modes, std::vector<double>& force, std::vector<double>& mic, double f1,
                        std::size_t count) {
            for (std::size_t i = 0; i < count; ++i) {
                const double f = f1 * std::pow(7.5, double(i) / double(count - 1)) * (1.0 + 0.01 * random.uniform());
                modes.push_back({f, 21.5 + 0.022 * (f - f1)});
                force.push_back((i == 0 ? 0.1 : 0.03 * double(random.bipolar())) * 200.0 / f);
                mic.push_back(1.15 / (1.0 + 0.1 * double(i)));
            }
        };
        head(batter, batterForce, batterMic, 203.0, kBatter);
        head(reso, resoForce, resoMic, 285.0, kReso);
        for (auto& p : points)
            for (std::size_t i = 0; i < kUnderWires; ++i)
                p.push_back(double(random.bipolar()));
        for (std::size_t i = 0; i < kWires; ++i) {
            wires.push_back({1200.0 * std::pow(11.5, double(i) / 79.0), 155.0 + 4.3 * double(i)});
            wireGain.push_back((i % 2 != 0 ? -1.0 : 1.0) * (0.7 + 0.4 * random.uniform()));
        }
        for (int n = 0; n < kSamples; ++n) {
            const int since = n % 9000 - 200;  // three Strikes
            const double u = double(since) / 50.0;
            pulse.push_back(since >= 0 && since < 50 ? std::sqrt(u) * std::pow(1.0 - u, 1.8) * 3.1 : 0.0);
            wireSignal.push_back(double(random.bipolar()));
        }
    }
};

struct ShellOutput {
    std::vector<float> body = std::vector<float>(ShellSetup::kSamples), wires = body, point = body, dive = body;
};

ShellOutput shellPrototype(const ShellSetup& s)
{
    struct Osc {
        double w, sigma, zr = 0.0, zi = 0.0;
    };
    auto make = [](const std::vector<ModeDef>& modes) {
        std::vector<Osc> v;
        for (const auto& m : modes)
            v.push_back({2.0 * kPi * m.freqHz / kRate, m.decayPerSecond / kRate});
        return v;
    };
    std::vector<Osc> batter = make(s.batter), reso = make(s.reso), wires = make(s.wires);
    auto advance = [](Osc& o, double ratio, double extra) {
        const double r = std::exp(-(o.sigma + extra / kRate));
        const double c = r * std::cos(o.w * ratio), sn = r * std::sin(o.w * ratio);
        const double nr = o.zr * c - o.zi * sn;
        o.zi = o.zr * sn + o.zi * c;
        o.zr = nr;
    };
    std::vector<double> transit(ShellSetup::kTransit, 0.0);
    double envelope = 0.0;
    ShellOutput out;
    for (int n = 0; n < ShellSetup::kSamples; ++n) {
        const std::size_t t = std::size_t(n);
        const double blast = transit[t % ShellSetup::kTransit];
        transit[t % ShellSetup::kTransit] = s.pulse[t];
        double energy = 0.0;
        for (std::size_t i = 0; i < 6; ++i)
            energy += batter[i].zr * batter[i].zr + batter[i].zi * batter[i].zi;
        envelope += 0.02 * (energy - envelope);
        const double dive = std::pow(2.0, (115.0 / 1200.0) * std::min(2.5, envelope * 1.1));
        double body = 0.0;
        for (std::size_t i = 0; i < batter.size(); ++i) {
            batter[i].zi -= s.batterForce[i] * s.pulse[t];
            advance(batter[i], dive, ShellSetup::kChoke);
            body += batter[i].zr * s.batterMic[i];
        }
        const double diff = batter[0].zr - reso[0].zr;
        batter[0].zi += ShellSetup::kAir * diff;
        reso[0].zi -= ShellSetup::kAir * diff;
        std::array<double, 6> point{};
        for (std::size_t i = 0; i < reso.size(); ++i) {
            reso[i].zi -= s.resoForce[i] * blast;
            advance(reso[i], 1.0 + 0.35 * (dive - 1.0), ShellSetup::kSnaresOn);
            body += reso[i].zr * s.resoMic[i];
            if (i < ShellSetup::kUnderWires)
                for (std::size_t p = 0; p < 6; ++p)
                    point[p] += reso[i].zr * s.points[p][i];
        }
        double all = 0.0, wire = 0.0;
        for (double p : point)
            all += std::abs(p);
        const double drive = std::tanh(all) * s.wireSignal[t];
        for (std::size_t i = 0; i < wires.size(); ++i) {
            wires[i].zi += drive * s.wireGain[i];
            advance(wires[i], 1.0, 0.0);
            wire += wires[i].zr;
        }
        out.body[t] = float(body);
        out.wires[t] = float(wire);
        out.point[t] = float(all);
        out.dive[t] = float(dive);
    }
    return out;
}

// The same on ModalBank. The energy-fed dive and the air cavity need the lowest Modes' state every sample, so each
// head's first 8 Modes are stepped one sample at a time; that gives the dive for the block, and everything else
// renders as blocks from it.
ShellOutput shellOnBank(const ShellSetup& s, int blockSize)
{
    ModalBank bank;
    bank.prepare({.sampleRate = kRate});
    const ModeRange batter = bank.addModes(s.batter), reso = bank.addModes(s.reso), wires = bank.addModes(s.wires);
    const ModeRange batterCore{batter.begin, batter.begin + 8}, batterRest{batter.begin + 8, batter.end};
    const ModeRange resoCore{reso.begin, reso.begin + 8}, resoRest{reso.begin + 8, reso.end};
    auto place = [&](const std::vector<double>& v, ModeRange r) {
        std::vector<float> a = bank.modeArray();
        for (std::size_t i = 0; i < v.size(); ++i)
            a[r.begin + i] = float(v[i]);
        return a;
    };
    const auto batterForce = place(s.batterForce, batter), batterMic = place(s.batterMic, batter);
    const auto resoForce = place(s.resoForce, reso), resoMic = place(s.resoMic, reso);
    const auto wireGain = place(s.wireGain, wires);
    std::array<std::vector<float>, 6> points;
    for (std::size_t p = 0; p < 6; ++p)
        points[p] = place(s.points[p], reso);
    bank.setDamping(batter, float(ShellSetup::kChoke));
    bank.setDamping(reso, float(ShellSetup::kSnaresOn));

    const Shape batterPush[] = {batterForce}, resoPush[] = {resoForce};
    const Shape resoReads[] = {resoMic, points[0], points[1], points[2], points[3], points[4], points[5]};
    std::vector<double> transit(ShellSetup::kTransit, 0.0);
    double envelope = 0.0;
    // The bank reads before it advances, so its sample n + 1 is the prototype's n: one sample more, one dropped.
    const int total = ShellSetup::kSamples + 1;
    ShellOutput out;
    std::vector<float> body(std::size_t(total), 0.0f), wire = body;
    std::array<std::vector<float>, 6> read;
    read.fill(body);
    std::vector<float> batterPull(std::size_t(total), 0.0f), resoPull = batterPull, dive = batterPull,
                       resoDive = batterPull, drive = batterPull;
    for (int start = 0; start < total; start += blockSize) {
        const int len = std::min(blockSize, total - start);
        for (int n = start; n < start + len; ++n) {
            const std::size_t t = std::size_t(n);
            const double pulse = n < ShellSetup::kSamples ? s.pulse[t] : 0.0;
            batterPull[t] = float(-pulse);  // a positive force on the head pulls Im z down
            resoPull[t] = float(-transit[t % ShellSetup::kTransit]);
            transit[t % ShellSetup::kTransit] = pulse;
            envelope += 0.02 * (2.0 * bank.bandEnergy({batter.begin, batter.begin + 6}) - envelope);
            const double ratio = std::pow(2.0, (115.0 / 1200.0) * std::min(2.5, envelope * 1.1));
            dive[t] = float(ratio);
            resoDive[t] = float(1.0 + 0.35 * (ratio - 1.0));

            body[t] = bank.weightedReadout(batterMic, batterCore);
            float values[7];
            bank.readPorts(resoCore, resoReads, values);
            body[t] += values[0];
            for (std::size_t p = 0; p < 6; ++p)
                read[p][t] = values[p + 1];

            bank.step(batterCore, batterPush, &batterPull[t], 1.0f, dive[t]);
            // The air cavity: a force on one Mode of each head.
            const float diff = bank.stateR()[batter.begin] - bank.stateR()[reso.begin];
            bank.stateI()[batter.begin] += float(ShellSetup::kAir) * diff;
            bank.stateI()[reso.begin] -= float(ShellSetup::kAir) * diff;
            bank.step(resoCore, resoPush, &resoPull[t], 1.0f, resoDive[t]);
        }
        const ModalBank::Input batterInput{.gainI = batterForce, .signal = batterPull.data() + start};
        const ModalBank::Pickup batterPickup{batterMic, body.data() + start};
        bank.render(batterRest, len, {.accumulate = true, .pitch = dive.data() + start, .inputs = {&batterInput, 1},
                                      .pickups = {&batterPickup, 1}});
        const ModalBank::Input resoInput{.gainI = resoForce, .signal = resoPull.data() + start};
        std::array<ModalBank::Pickup, 7> resoPickups;
        resoPickups[0] = {resoMic, body.data() + start};
        for (std::size_t p = 0; p < 6; ++p)
            resoPickups[p + 1] = {points[p], read[p].data() + start};
        bank.render(resoRest, len, {.accumulate = true, .pitch = resoDive.data() + start, .inputs = {&resoInput, 1},
                                    .pickups = resoPickups});
        // The pickups are the prototype's sample n - 1, and so is the wire signal they shape.
        for (int n = std::max(start, 1); n < start + len; ++n) {
            const std::size_t t = std::size_t(n);
            double all = 0.0;
            for (const auto& r : read)
                all += std::abs(double(r[t]));
            out.point[t - 1] = float(all);
            drive[t] = float(std::tanh(all) * s.wireSignal[t - 1]);
        }
        const ModalBank::Input wireInput{.gainI = wireGain, .signal = drive.data() + start};
        bank.render(wires, len, {.out = wire.data() + start, .inputs = {&wireInput, 1}});
    }
    for (int n = 0; n + 1 < total; ++n) {
        const std::size_t t = std::size_t(n);
        out.body[t] = body[t + 1];
        out.wires[t] = n + 2 < total ? wire[t + 2] : 0.0f;
        out.dive[t] = dive[t];
    }
    return out;
}

void testShell()
{
    std::printf("\n-- Ticket 06's loops: the snare prototype's heads and wires\n");
    const ShellSetup setup;
    const ShellOutput reference = shellPrototype(setup);
    ShellOutput got = shellOnBank(setup, 512);
    got.wires.back() = reference.wires.back();  // the wires run one sample later still
    const auto relative = [](const std::vector<float>& a, const std::vector<float>& b) {
        return maxDifference(a, b) / peakOf(b);
    };
    const double body = relative(got.body, reference.body), wires = relative(got.wires, reference.wires);
    const double point = relative(got.point, reference.point);
    check(body < 1e-4 && wires < 1e-4 && point < 1e-4,
          fmt("two heads with an energy-fed dive (to %+.1f%%), the air cavity, the delayed blast, 7 pickups and 80 "
              "driven wires match the prototype's loops in double: heads %.1e, pickups %.1e, wires %.1e of peak",
              100.0 * (peakOf(reference.dive) - 1.0), body, point, wires));
    const ShellOutput small = shellOnBank(setup, 73);
    check(small.body == got.body && small.dive == got.dive, "and blocks of 73 and 512 give the same bits");
}

// ---- The hi-hat prototype (ticket 08) ----------------------------------------------------------------------------

constexpr std::size_t kCore = 24, kRim = 6;

// render_hihat_v2.cpp's rim contact: four substeps of a Hunt-Crossley law at six rim points between two plates, its
// recoil, from this sample's and the last sample's displacements.
struct RimContact {
    std::array<double, kRim> lastTop{}, lastBottom{};
    double touched = 0.0;
    std::array<double, kRim> solve(const std::array<double, kRim>& top, const std::array<double, kRim>& bottom)
    {
        std::array<double, kRim> impulse{}, recoil{};
        for (int s = 0; s < 4; ++s) {
            const double frac = 0.25 * (s + 1);
            for (std::size_t j = 0; j < kRim; ++j) {
                const double wt = lastTop[j] + frac * (top[j] - lastTop[j]);
                const double wb = lastBottom[j] + frac * (bottom[j] - lastBottom[j]);
                const double speed = ((bottom[j] - lastBottom[j]) - (top[j] - lastTop[j])) * kRate;
                const double gap = 0.4 + 0.85 * (1.0 - std::cos(2.0 * kPi * double(j) / double(kRim)));
                const double depth = (wb - wt) - gap;
                if (depth > 0.0)
                    impulse[j] += 0.25 * 22.0 * depth * std::sqrt(depth) * std::max(0.0, 1.0 + 0.0028 * speed);
            }
        }
        for (std::size_t j = 0; j < kRim; ++j) {
            recoil[j] = std::tanh(impulse[j] * 0.06) * 0.0055;
            touched += recoil[j] > 0.0 ? 1.0 : 0.0;
        }
        lastTop = top;
        lastBottom = bottom;
        return recoil;
    }
};

struct HatSetup {
    static constexpr int kSamples = 24000;
    std::vector<ModeDef> top, bottom;
    std::array<std::vector<double>, kRim> shape;
    HatSetup()
    {
        Random random{2027u};
        for (std::size_t i = 0; i < kCore; ++i) {
            const double f = 210.0 * std::pow(5.0, double(i) / 23.0);
            top.push_back({f, 3.0 + 4.0 * random.uniform()});
            bottom.push_back({f * 1.26, 3.5 + 4.0 * random.uniform()});
        }
        for (std::size_t j = 0; j < kRim; ++j)
            for (std::size_t i = 0; i < kCore; ++i)
                shape[j].push_back(std::cos(double(2 + i % 5) * 2.0 * kPi * double(j) / double(kRim) + 0.7 * double(i)));
    }
    // The pedal's clamping, every 16 samples: extra damping and stiffening.
    static double closure(int n) { return 0.5 - 0.5 * std::cos(2.0 * kPi * double(n) / 12000.0); }
};

void testHiHat()
{
    std::printf("\n-- Ticket 08's loops: the hi-hat prototype's two-plate rim contact\n");
    const HatSetup setup;
    struct Osc {
        double w, sigma, zr, zi, c = 0.0, s = 0.0;
    };
    std::vector<Osc> plates[2];
    for (std::size_t i = 0; i < kCore; ++i) {
        plates[0].push_back({2.0 * kPi * setup.top[i].freqHz / kRate, setup.top[i].decayPerSecond, 0.6, 0.0});
        plates[1].push_back({2.0 * kPi * setup.bottom[i].freqHz / kRate, setup.bottom[i].decayPerSecond, 0.1, 0.0});
    }
    std::vector<float> reference(HatSetup::kSamples), got(HatSetup::kSamples);
    RimContact contact;
    for (int n = 0; n < HatSetup::kSamples; ++n) {
        std::array<double, kRim> u[2] = {};
        for (int p = 0; p < 2; ++p)
            for (std::size_t i = 0; i < kCore; ++i)
                for (std::size_t j = 0; j < kRim; ++j)
                    u[p][j] += plates[p][i].zr * setup.shape[j][i] * (p == 0 ? 2.15 : 1.45);
        const auto recoil = contact.solve(u[0], u[1]);
        double sum = 0.0;
        for (int p = 0; p < 2; ++p)
            for (std::size_t i = 0; i < kCore; ++i) {
                Osc& o = plates[p][i];
                for (std::size_t j = 0; j < kRim; ++j)
                    o.zi += (p == 0 ? -1.0 : 0.65) * recoil[j] * setup.shape[j][i];
                sum += o.zr;
                if (n % 16 == 0) {
                    const double closed = HatSetup::closure(n);
                    const double r = std::exp(-(o.sigma + 54.0 * closed) / kRate);
                    const double w = o.w * double(float(1.0 + 0.032 * closed));
                    o.c = r * std::cos(w);
                    o.s = r * std::sin(w);
                }
                const double nr = o.zr * o.c - o.zi * o.s;
                o.zi = o.zr * o.s + o.zi * o.c;
                o.zr = nr;
            }
        reference[std::size_t(n)] = float(sum);
    }

    ModalBank bank;
    bank.prepare({.sampleRate = kRate});
    const ModeRange top = bank.addModes(setup.top), bottom = bank.addModes(setup.bottom);
    std::array<std::vector<float>, kRim> reads, pushes;  // both plates in one array each: the ranges tell them apart
    std::array<Shape, kRim> readShapes, pushShapes;
    std::vector<float> start = bank.modeArray();
    for (std::size_t j = 0; j < kRim; ++j) {
        reads[j] = pushes[j] = bank.modeArray();
        for (std::size_t i = 0; i < kCore; ++i) {
            reads[j][top.begin + i] = float(2.15 * setup.shape[j][i]);
            reads[j][bottom.begin + i] = float(1.45 * setup.shape[j][i]);
            pushes[j][top.begin + i] = float(-setup.shape[j][i]);
            pushes[j][bottom.begin + i] = float(0.65 * setup.shape[j][i]);
            start[top.begin + i] = 0.6f;
            start[bottom.begin + i] = 0.1f;
        }
        readShapes[j] = reads[j];
        pushShapes[j] = pushes[j];
    }
    bank.exciteModes(start, {}, 1.0f, bank.all());
    RimContact bankContact;
    for (int n = 0; n < HatSetup::kSamples; ++n) {
        if (n % 16 == 0) {
            const double closed = HatSetup::closure(n);
            bank.setDamping(bank.all(), float(54.0 * closed));
            bank.setPitch(bank.all(), float(1.0 + 0.032 * closed));
        }
        std::array<float, kRim> u[2];
        bank.readPorts(top, readShapes, u[0].data());
        bank.readPorts(bottom, readShapes, u[1].data());
        std::array<double, kRim> wide[2];
        for (int p = 0; p < 2; ++p)
            std::copy(u[p].begin(), u[p].end(), wide[p].begin());
        const auto recoil = bankContact.solve(wide[0], wide[1]);
        std::array<float, kRim> force;
        for (std::size_t j = 0; j < kRim; ++j)
            force[j] = float(recoil[j]);
        got[std::size_t(n)] = bank.step(top, pushShapes, force.data()) + bank.step(bottom, pushShapes, force.data());
    }
    const double worst = maxDifference(got, reference) / peakOf(reference);
    check(worst < 1e-4 && contact.touched > 100.0,
          fmt("2 x 24 Modes in contact at 6 rim points (%.0f contacts in 0.5 s), clamped and stiffened every 16 samples, "
              "match the prototype's loop in double within %.1e of peak", contact.touched, worst));
}

// ---- Timings -----------------------------------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;
constexpr int kBlock = 256;
constexpr double kDeadlineUs = 1e6 * kBlock / kRate;
volatile float gSink = 0.0f;  // every timed block's output goes through here

// Times `blocks` calls of block(), calling between(i) untimed before each, and prints the percentiles.
template <class Between, class Block>
double timeBlocks(const char* name, int blocks, Between between, Block block)
{
    constexpr int kWarmup = 50;
    std::vector<double> us;
    us.reserve(std::size_t(blocks));
    std::vector<float> out(kBlock);
    for (int i = -kWarmup; i < blocks; ++i) {
        between(i + kWarmup);
        const auto t0 = Clock::now();
        block(out.data());
        const auto t1 = Clock::now();
        float sum = 0.0f;
        for (float v : out)
            sum += v;
        gSink = gSink + sum;
        if (i >= 0)
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us.begin(), us.end());
    const auto at = [&](double q) { return us[std::size_t(std::ceil(q * double(us.size()))) - 1]; };
    std::printf("%-66s %8.1f %8.1f %8.1f %6.1f%%\n", name, at(0.5), at(0.95), at(0.99), 100.0 * at(0.5) / kDeadlineUs);
    return at(0.5);
}

void bench()
{
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);  // a performance core, as the audio thread gets
    const drum::ScopedFlushDenormals flushDenormals;
    const drum::DrumData& data = drum::drums::crash_cc0();
    const CymbalControls controls = cymbalDefaults(data);
    constexpr int kBlocks = 2000;
    constexpr int kStrikeEvery = 187;  // about 1 s: the ring never fades, and the Strike isn't timed

    std::printf("modal_bank_test --bench: %d samples at %.0f kHz (deadline %.0f us), %d blocks each\n\n", kBlock,
                kRate / 1000.0, kDeadlineUs, kBlocks);
    std::printf("%-66s %8s %8s %8s %7s\n", "", "median", "p95", "p99", "med %dl");

    drum::ModelEvent strike;
    strike.type = drum::ModelEventType::Strike;
    strike.sampleOffset = 0;
    strike.velocity = 1.0f;
    const std::span<const drum::ModelEvent> strikes(&strike, 1), none;
    std::vector<float> scratch(kBlock);

    BankCymbal bankOnly(data, controls, kRate, kBlock);
    double lowest = 1e9;
    const std::string title = fmt("16\" crash, Bloom on: %zu linear + %zu driven Modes", bankOnly.linearModes(),
                                  bankOnly.drivenModes());
    // The bank's own work only: the Strikes, the cascade, the tick and the fill run untimed, between blocks.
    const double target = timeBlocks(title.c_str(), kBlocks,
        [&](int i) {
            bankOnly.render(scratch.data(), kBlock, i % kStrikeEvery == 0 ? strikes : none);
            lowest = std::min(lowest, bankOnly.bank().bandEnergy(bankOnly.bank().all()));
        },
        [&](float* out) { bankOnly.renderModes(out, nullptr, kBlock); });
    std::vector<float> choke(kBlock, 0.99999f);
    timeBlocks("  the same while choked", kBlocks,
        [&](int i) { bankOnly.render(scratch.data(), kBlock, i % kStrikeEvery == 0 ? strikes : none); },
        [&](float* out) { bankOnly.renderModes(out, choke.data(), kBlock); });
    BankCymbal scalarOnly(data, controls, kRate, kBlock, Backend::Scalar);
    timeBlocks("  the same on the scalar backend", kBlocks / 4,
        [&](int i) { scalarOnly.render(scratch.data(), kBlock, i % kStrikeEvery == 0 ? strikes : none); },
        [&](float* out) { scalarOnly.renderModes(out, nullptr, kBlock); });
    int blockIndex = 0;
    BankCymbal whole(data, controls, kRate, kBlock);
    timeBlocks("The whole cymbal on ModalBank (Modes, cascade, fill, tick, Strikes)", kBlocks,
        [&](int i) { blockIndex = i; },
        [&](float* out) { whole.render(out, kBlock, blockIndex % kStrikeEvery == 0 ? strikes : none); });
    if (auto model = drum::ModelRegistry::create("modal_cymbal_cpu")) {
        model->prepare(kRate, kBlock);
        model->reset();
        timeBlocks("The registered modal_cymbal_cpu on the same Strikes", kBlocks / 2,
            [&](int i) { blockIndex = i; },
            [&](float* out) {
                model->render(out, kBlock, blockIndex % kStrikeEvery == 0 ? strikes : none, controls.params);
            });
    }

    // A kit: 10,000 linear and 1,500 driven Modes over 8 banks, from the crash's own Mode table.
    std::vector<ModalBank> kit(8);
    std::vector<ModeRange> linear(8), driven(8);
    std::vector<std::vector<float>> start(8), drive(8);
    std::size_t linearCount = 0, drivenCount = 0;
    for (std::size_t b = 0; b < kit.size(); ++b) {
        kit[b].prepare({.sampleRate = kRate, .enableNoise = true, .noiseBandwidthHz = 60.0});
        std::vector<ModeDef> lin, drv;
        for (std::size_t i = 0; i < 1250; ++i) {
            const auto& row = data.wash[i % data.wash.size()];
            lin.push_back({row.freqHz * (1.0 + 0.01 * double(b)), std::min(row.decayPerSecond, 5.0)});
        }
        for (std::size_t i = 0; i < (b < 4 ? 188u : 187u); ++i) {
            const auto& row = data.modes[120 + i * 3];
            drv.push_back({std::min(row.freqHz * (1.0 + 0.01 * double(b)), 23000.0), std::min(row.decayPerSecond, 5.0)});
        }
        linearCount += lin.size();
        drivenCount += drv.size();
        linear[b] = kit[b].addModes(lin);
        driven[b] = kit[b].addModes(drv);
        start[b] = kit[b].modeArray();
        drive[b] = kit[b].modeArray();
        std::fill(start[b].begin(), start[b].end(), 1e-3f);
        std::fill(drive[b].begin(), drive[b].end(), 1e-5f);
        kit[b].setNoiseDrive(driven[b], drive[b], 1.0f);
    }
    const std::string kitTitle = fmt("A kit: %zu linear + %zu driven Modes in 8 banks", linearCount, drivenCount);
    timeBlocks(kitTitle.c_str(), kBlocks,
        [&](int i) {
            for (std::size_t b = 0; i % kStrikeEvery == 0 && b < kit.size(); ++b)
                kit[b].exciteModes(start[b], start[b], 1.0f, kit[b].all());
        },
        [&](float* out) {
            for (std::size_t b = 0; b < kit.size(); ++b) {
                kit[b].renderLinear(out, kBlock, linear[b], b > 0);
                kit[b].renderDriven(out, nullptr, kBlock, driven[b], true);
            }
        });

    // Contact: two plates of 24 Modes at 6 points, a trivial law fed back every sample.
    ModalBank plates;
    plates.prepare({.sampleRate = kRate});
    const HatSetup hat;
    const ModeRange top = plates.addModes(hat.top), bottom = plates.addModes(hat.bottom);
    std::array<std::vector<float>, kRim> weights;
    std::array<Shape, kRim> shapes;
    for (std::size_t j = 0; j < kRim; ++j) {
        weights[j] = plates.modeArray();
        for (std::size_t i = 0; i < kCore; ++i)
            weights[j][top.begin + i] = weights[j][bottom.begin + i] = float(0.1 * hat.shape[j][i]);
        shapes[j] = weights[j];
    }
    std::vector<float> plateStart = plates.modeArray();
    std::fill(plateStart.begin(), plateStart.end(), 0.1f);
    timeBlocks("Contact: readPorts + step, 2 x 24 Modes, 6 points, every sample", kBlocks,
        [&](int i) {
            if (i % kStrikeEvery == 0)
                plates.exciteModes(plateStart, {}, 1.0f, plates.all());
        },
        [&](float* out) {
            for (int n = 0; n < kBlock; ++n) {
                float a[kRim], b[kRim], push[kRim], pull[kRim];
                plates.readPorts(top, shapes, a);
                plates.readPorts(bottom, shapes, b);
                for (std::size_t j = 0; j < kRim; ++j) {
                    push[j] = 0.001f * (b[j] - a[j]);
                    pull[j] = -push[j];
                }
                out[n] = plates.step(top, shapes, push) + plates.step(bottom, shapes, pull);
            }
        });

    std::printf("\nThe crash bank's energy never fell below %.1e while timed (silence is 1e-14).\n", lowest);
    check(bankOnly.bloomed() && whole.bloomed(), "the Bloom was on and drove the Modes");
    check(target <= 320.0, fmt("the crash's bank renders in at most 320 us (median %.1f us)", target));
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        bench();
        return gFailures == 0 ? 0 : 1;
    }
    if (argc != 1) {
        std::fprintf(stderr, "usage: modal_bank_test [--bench]\n");
        return 2;
    }
    testKernels();
    testNoise();
    testControl();
    testAccuracy();
    testCymbal();
    testShell();
    testHiHat();
    std::printf("\n%s (%d failed)\n", gFailures == 0 ? "All checks passed" : "Checks failed", gFailures);
    return gFailures == 0 ? 0 : 1;
}
