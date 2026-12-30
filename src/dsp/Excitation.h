#pragma once

// Stateless per-Strike excitation laws (velocity -> strength, spectral tilt, low-band wash split,
// and stick tick). Shared by Models and build-time drum_data_gen so peak scaling matches rendering.
// Only TickShaper::prepare() allocates.

#include "DrumData.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <vector>

namespace drum::excitation {

inline double layerForVelocity(const ExcitationLaws& laws, double velocity)
{
    const double v = std::isfinite(velocity) ? std::clamp(velocity, 0.0, 1.0) : 0.0;
    return laws.velocityLayerLo + v * (laws.velocityLayerHi - laws.velocityLayerLo);
}

// Piecewise-linear interpolation through (pairingLayer, pairingStrength), extrapolated at both ends (clamped >= 0).
inline double strengthForLayer(const ExcitationLaws& laws, double layer)
{
    const std::size_t n = laws.pairCount;
    if (n == 0)
        return 1.0;
    if (n == 1)
        return std::max(0.0, laws.pairingStrength[0]);
    std::size_t i = 0;
    while (i + 2 < n && layer > laws.pairingLayer[i + 1])
        ++i;
    const double x0 = laws.pairingLayer[i];
    const double x1 = laws.pairingLayer[i + 1];
    const double y0 = laws.pairingStrength[i];
    const double y1 = laws.pairingStrength[i + 1];
    return std::max(0.0, y0 + (y1 - y0) * (layer - x0) / (x1 - x0));
}

inline double strengthForVelocity(const ExcitationLaws& laws, double velocity)
{
    return strengthForLayer(laws, layerForVelocity(laws, velocity));
}

// Low-band raised-cosine crossover weight w_lo(f) in [0, 1] for the wash split.
inline double washLowWeight(const ExcitationLaws& laws, double freqHz)
{
    if (freqHz <= laws.washCrossoverLoHz)
        return 1.0;
    if (freqHz >= laws.washCrossoverHiHz)
        return 0.0;
    const double x = (freqHz - laws.washCrossoverLoHz) / (laws.washCrossoverHiHz - laws.washCrossoverLoHz);
    return 0.5 * (1.0 + std::cos(std::numbers::pi * x));
}

// The wash's power ratio R(A) = 10^(r1/10) A^(2g) (1 + (1/sat)^(2g)) / (1 + (A/sat)^(2g)).
inline double washRatio(const ExcitationLaws& laws, double strength)
{
    const double g2 = 2.0 * laws.washGamma;
    const double r1 = std::pow(10.0, laws.washR1Db / 10.0);
    const double num = std::pow(std::max(strength, 1e-6), g2);
    const double sat = 1.0 + std::pow(1.0 / laws.washSatA, g2);
    const double den = 1.0 + std::pow(strength / laws.washSatA, g2);
    return r1 * num * sat / den;
}

// Per-Strike scalar gains. Main mode: mainGain * (high ? highGain : 1) * sqrt(1 - w_lo(f) * lowGive) * level * e^{i phi}.
// Wash mode: washGain * level * e^{i phi}.
struct StrikeGains {
    double strength;  // A
    double mainGain;  // A * energy-preserving dark-tilt normalization
    double highGain;  // dark-tilt attenuation at/above darkAboveHz
    double lowGive;   // 1 - rho: low-band power fraction transferred to wash
    double washGain;  // A * sqrt(R * rho)
};

inline StrikeGains strikeGains(const ExcitationLaws& laws, double strength, double darkDbMax, double mainEnergy,
                               double highEnergy)
{
    const double a0Squared = laws.darkA0 * laws.darkA0;
    const double fraction =
        a0Squared < 1.0 ? std::clamp((strength * strength - a0Squared) / (1.0 - a0Squared), 0.0, 1.0) : 0.0;
    const double highGain = std::pow(10.0, -std::max(0.0, darkDbMax) * fraction / 20.0);
    // Renormalize so total main-table energy (sum of level^2) stays constant across tilt depth.
    const double darkEnergy = (mainEnergy - highEnergy) + highEnergy * highGain * highGain;
    const double norm = darkEnergy > 0.0 ? std::sqrt(mainEnergy / darkEnergy) : 1.0;
    const double ratio = washRatio(laws, strength);
    const double rho = 1.0 / (1.0 + ratio);
    return {strength, strength * norm, highGain, 1.0 - rho, strength * std::sqrt(ratio * rho)};
}

inline double mainModeGain(const StrikeGains& gains, bool high, double washLow)
{
    return gains.mainGain * (high ? gains.highGain : 1.0) * std::sqrt(std::max(0.0, 1.0 - washLow * gains.lowGive));
}

// 2nd-order Butterworth (Q = 1/sqrt(2)) low/high-pass biquad (Bristow-Johnson Audio EQ Cookbook), TDF-II.
struct Biquad {
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    static Biquad lowPass(double fc, double fs) { return design(fc, fs, false); }
    static Biquad highPass(double fc, double fs) { return design(fc, fs, true); }
    static Biquad design(double fc, double fs, bool high)
    {
        const double w0 = 2.0 * std::numbers::pi * fc / fs;
        const double cw = std::cos(w0);
        const double alpha = std::sin(w0) / std::sqrt(2.0);
        const double a0 = 1.0 + alpha;
        Biquad q;
        q.b0 = (high ? (1.0 + cw) : (1.0 - cw)) * 0.5 / a0;
        q.b1 = (high ? -(1.0 + cw) : (1.0 - cw)) / a0;
        q.b2 = q.b0;
        q.a1 = -2.0 * cw / a0;
        q.a2 = (1.0 - alpha) / a0;
        return q;
    }
    double process(double x)
    {
        const double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
};

// The band-pass's impulse response energy: its power gain for unit-variance white noise.
inline double bandPassImpulseEnergy(Biquad hp, Biquad lp)
{
    hp.z1 = hp.z2 = lp.z1 = lp.z2 = 0.0;
    double energy = 0.0;
    for (int n = 0; n < 8192; ++n) {
        const double y = lp.process(hp.process(n == 0 ? 1.0 : 0.0));
        energy += y * y;
    }
    return std::max(energy, 1e-30);
}

// Clamps band top corner to 0.45 * fs; returns 0 to drop bands whose lower edge approaches the top.
inline double bandPassTopHz(double lo, double hi, double fs)
{
    const double top = std::min(hi, 0.45 * fs);
    return (lo > 0.0 && lo < 0.8 * top) ? top : 0.0;
}

// Analytic tick reference: mean ring power over [0.25, 1.0] s above 707 Hz, including cross-terms for pairs
// within kTickRingPairHz (beating pairs shift the 16" crash reference by ~1 dB; wider pairs < 0.01 dB).
inline constexpr double kTickRingLoHz = 707.1067811865476;
inline constexpr double kTickRingT0 = 0.25;
inline constexpr double kTickRingT1 = 1.0;
inline constexpr double kTickRingPairHz = 10.0;

// Cross-term contribution to mean power over [kTickRingT0, kTickRingT1) per unit a_j * a_k (drops sum-frequency term).
inline double tickRingPairWeight(double freqJ, double decayJ, double phaseJ, double freqK, double decayK,
                                 double phaseK)
{
    const std::complex<double> s(-(std::max(decayJ, 1e-4) + std::max(decayK, 1e-4)),
                                 2.0 * std::numbers::pi * (freqJ - freqK));
    const std::complex<double> integral = (std::exp(s * kTickRingT1) - std::exp(s * kTickRingT0)) / s;
    return 0.5 * std::real(std::polar(1.0, phaseJ - phaseK) * integral) / (kTickRingT1 - kTickRingT0);
}

// Piecewise-linear tick level (dB re ring power) vs strength A, clamped flat past endpoints.
inline double tickLevelDb(const ExcitationLaws& laws, const TickLaws& tick, double strength)
{
    const std::size_t n = laws.pairCount;
    if (n == 0)
        return 0.0;
    if (strength <= laws.pairingStrength[0])
        return tick.levelDb[0];
    for (std::size_t i = 0; i + 1 < n; ++i) {
        const double x0 = laws.pairingStrength[i];
        const double x1 = laws.pairingStrength[i + 1];
        if (strength <= x1)
            return tick.levelDb[i] + (tick.levelDb[i + 1] - tick.levelDb[i]) * (strength - x0) / (x1 - x0);
    }
    return tick.levelDb[n - 1];
}

// Shapes white noise through octave band-passes and an attack/decay envelope into a unit-RMS stick tick.
class TickShaper {
public:
    void prepare(const TickLaws& laws, double sampleRate)
    {
        bands_.clear();
        for (std::size_t b = 0; b < laws.bandCount; ++b) {
            const double lo = laws.bandEdgesHz[b];
            const double hi = bandPassTopHz(lo, laws.bandEdgesHz[b + 1], sampleRate);
            if (hi <= 0.0)
                continue;
            Band band;
            band.hp = Biquad::highPass(lo, sampleRate);
            band.lp = Biquad::lowPass(hi, sampleRate);
            band.gain = std::pow(10.0, laws.bandDb[b] / 20.0) / std::sqrt(bandPassImpulseEnergy(band.hp, band.lp));
            bands_.push_back(band);
        }
        length_ = std::max(1, int(std::lround(laws.lengthMs * 1e-3 * sampleRate)));
        warmup_ = std::max(1, int(std::lround(5e-3 * sampleRate)));  // let biquad transients settle before sample 0
        envelope_.assign(std::size_t(length_), 0.0);
        const double tau = std::max(1e-6, laws.decayMs * 1e-3);
        const double total = double(length_) / sampleRate;
        for (int n = 0; n < length_; ++n) {
            const double t = double(n) / sampleRate;
            envelope_[std::size_t(n)] =
                std::exp(-t / tau) * 0.5 * (1.0 + std::cos(std::numbers::pi * t / total));
        }
    }

    int length() const { return length_; }

    // Writes length() samples with unit mean power (or zeros if all bands exceed Nyquist). Allocation-free.
    void generate(std::uint32_t seed, float* out) const
    {
        constexpr std::size_t kMax = kMaxTickBands;
        Biquad hp[kMax];
        Biquad lp[kMax];
        const std::size_t count = std::min(bands_.size(), kMax);
        for (std::size_t b = 0; b < count; ++b) {
            hp[b] = bands_[b].hp;
            lp[b] = bands_[b].lp;
        }
        std::uint32_t state = seed * 0x9E3779B9u + 0x7F4A7C15u;
        double power = 0.0;
        for (int n = -warmup_; n < length_; ++n) {
            state = state * 1664525u + 1013904223u;
            const std::uint32_t x = state ^ (state >> 16);
            const double white = double(x) * (3.4641016151377544 / 4294967296.0) - 1.7320508075688772;
            double shaped = 0.0;
            for (std::size_t b = 0; b < count; ++b)
                shaped += bands_[b].gain * lp[b].process(hp[b].process(white));
            if (n >= 0) {
                const double y = shaped * envelope_[std::size_t(n)];
                out[n] = float(y);
                power += y * y;
            }
        }
        power /= double(length_);
        const float scale = power > 0.0 ? float(1.0 / std::sqrt(power)) : 0.0f;
        for (int n = 0; n < length_; ++n)
            out[n] *= scale;
    }

private:
    struct Band {
        Biquad hp, lp;
        double gain = 1.0;
    };

    std::vector<Band> bands_;
    std::vector<double> envelope_;
    int length_ = 1;
    int warmup_ = 1;
};

} // namespace drum::excitation
