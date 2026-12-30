#pragma once

// Stereo room reverb (wet-only): HPF -> early reflections (6 taps/ch) + 3 Schroeder allpasses -> 8-line Hadamard
// FDN (Jot & Chaigne, AES 1991) -> LPF. Only prepare() allocates.
//
// Stability: each tank runs x(z) = D(z)(A L(z) x(z) + b u(z)) with orthogonal Hadamard A (|Av| = |v|) and
// per-line one-pole loss L(z) = g(1-p)/(1-p z^-1) where 0 <= p < 1 and g <= kMaxLineGain < 1, so ||D A L|| < 1
// for |z| >= 1. Size changes crossfade to a second fixed-delay tank so loop lengths never modulate.

#include "Excitation.h"
#include "LinearRamp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numbers>
#include <vector>

namespace drum {

class RoomReverb {
public:
    static constexpr int kLines = 8;
    static constexpr double kShortestDecay = 0.18;  // T60 (s) at size 0
    static constexpr double kLongestDecay = 1.1;    // T60 (s) at size 1
    static constexpr double kHighDecay = 0.5;       // 8 kHz T60 ratio relative to low-frequency T60
    static constexpr float kMaxLineGain = 0.995f;

    static double decaySeconds(float size) noexcept
    {
        return kShortestDecay * std::pow(kLongestDecay / kShortestDecay, double(size));
    }

    void prepare(double sampleRate)
    {
        sampleRate_ = sampleRate;
        input_.setLength(samples(0.008));
        fadeLength_ = samples(0.12);
        for (std::size_t side = 0; side < 2; ++side) {
            early_[side].prepare(samples(1e-3 * kLongestTapMs));
            for (std::size_t a = 0; a < kAllpasses; ++a) {
                allpassLength_[side][a] = std::max(kChunk, samples(1e-3 * kAllpassMs[side][a]));
                allpass_[side][a].prepare(allpassLength_[side][a]);
            }
            highPass_[side] = excitation::Biquad::highPass(kHighPassHz, sampleRate);
            lowPass_[side] = excitation::Biquad::lowPass(std::min(kLowPassHz, 0.4 * sampleRate), sampleRate);
        }
        for (Tank& tank : tanks_) {
            tank.feed.setLength(samples(0.005));
            for (std::size_t i = 0; i < kLines; ++i)
                tank.line[i].prepare(samples(1e-3 * kLineMs[i]) + kPrimeSearch);
        }
        restart(false);
    }

    void restart(bool fadeIn) noexcept
    {
        for (std::size_t side = 0; side < 2; ++side) {
            early_[side].clear();
            for (DelayRing& ring : allpass_[side])
                ring.clear();
            highPass_[side].z1 = highPass_[side].z2 = 0.0;
            lowPass_[side].z1 = lowPass_[side].z2 = 0.0;
        }
        input_.jumpTo(fadeIn ? 0.0f : 1.0f);
        input_.moveTo(1.0f);
        fadeLeft_ = 0;
        start(tanks_[live_], false);
    }

    void setSize(float size) noexcept { size_ = size; }

    // outL/outR must not alias inL/inR.
    void process(const float* inL, const float* inR, float* outL, float* outR, int numSamples) noexcept
    {
        for (int at = 0; at < numSamples;) {
            if (fadeLeft_ == 0 && std::not_equal_to<>{}(tanks_[live_].size, size_)) {
                live_ ^= 1;
                start(tanks_[live_], true);
                fadeLeft_ = fadeLength_;
            }
            const int len = std::min({numSamples - at, kChunk, fadeLeft_ > 0 ? fadeLeft_ : kChunk});
            renderChunk({inL + at, inR + at}, {outL + at, outR + at}, len);
            at += len;
        }
    }

    // For kit_mix_bus_test: the loop that sounds now, whose proof is at the top.
    struct Loop {
        std::array<int, kLines> length{};   // samples
        std::array<float, kLines> gain{};   // g
        std::array<float, kLines> pole{};   // p
    };
    const Loop& loop() const noexcept { return tanks_[live_].loop; }

private:
    static constexpr int kChunk = 32;        // samples at a time; no delay is shorter
    static constexpr int kPrimeSearch = 64;  // no prime under 10^4 is further than this from the next
    static constexpr std::size_t kAllpasses = 3, kTaps = 6;
    static constexpr float kAllpassGain = 0.6f;
    static constexpr double kEarlyShare = 0.35;  // of the room's power
    static constexpr double kHighPassHz = 80.0, kLowPassHz = 9000.0;

    // The delays at size 1; at size 0 they are kSmallest times that. The lines' sum, 0.18 s, is the mode density that a
    // T60 of 1.1 s needs (Smith, "Mode Density Requirement": 0.15 times the T60).
    static constexpr double kSmallest = 0.4;
    static constexpr double kLineMs[kLines] = {13.1, 15.7, 18.1, 20.9, 23.3, 26.3, 29.9, 34.1};
    static constexpr double kAllpassMs[2][kAllpasses] = {{1.31, 3.67, 5.93}, {1.61, 3.13, 6.61}};
    struct Tap {
        double ms, gain;
        int from;  // the side it listens to, 0 = its own
    };
    static constexpr Tap kTapsOf[2][kTaps] = {
        {{6.3, 1.0, 0}, {10.9, 0.78, 1}, {15.1, -0.70, 0}, {21.7, 0.55, 0}, {27.1, -0.45, 1}, {33.7, 0.38, 0}},
        {{7.4, 1.0, 0}, {9.7, 0.80, 1}, {16.9, 0.66, 0}, {20.3, -0.57, 0}, {28.9, 0.43, 1}, {32.3, -0.40, 0}}};
    static constexpr double kLongestTapMs = 33.7;

    // What goes into the lines, and what comes out. Neither output is a row of the matrix, which would undo its mixing,
    // and they are orthogonal, so the two sides have nothing in common.
    static constexpr float kIn[kLines] = {1, 1, -1, 1, 1, -1, 1, -1};  // the even lines from the left
    static constexpr float kOut[2][kLines] = {{1, -1, 1, 1, -1, 1, -1, -1}, {1, 1, -1, 1, 1, 1, 1, -1}};

    // A delay line that forgets in no time: what was written before clear() reads as silence.
    class DelayRing {
    public:
        void prepare(int longest)
        {
            std::size_t size = 1;
            while (size < std::size_t(longest + kChunk))
                size *= 2;
            data_.assign(size, 0.0f);
            clear();
        }
        void clear() noexcept { written_ = 0; }
        // The next n <= delay samples as they were `delay` samples ago. Then comes write().
        void read(int delay, float* out, int n) const noexcept
        {
            const std::int64_t from = written_ - delay;
            const int silent = int(std::clamp<std::int64_t>(-from, 0, n));
            std::fill_n(out, silent, 0.0f);
            const std::size_t at = std::size_t(from + silent) & (data_.size() - 1);
            const std::size_t count = std::size_t(n - silent), first = std::min(count, data_.size() - at);
            std::memcpy(out + silent, data_.data() + at, first * sizeof(float));
            std::memcpy(out + silent + first, data_.data(), (count - first) * sizeof(float));
        }
        void write(const float* in, int n) noexcept
        {
            const std::size_t at = std::size_t(written_) & (data_.size() - 1);
            const std::size_t first = std::min(std::size_t(n), data_.size() - at);
            std::memcpy(data_.data() + at, in, first * sizeof(float));
            std::memcpy(data_.data(), in + first, (std::size_t(n) - first) * sizeof(float));
            written_ += n;
        }

    private:
        std::vector<float> data_;  // a power of two
        std::int64_t written_ = 0;
    };

    using Chunk = std::array<float, std::size_t(kChunk)>;
    using StereoChunk = std::array<Chunk, 2>;

    // One size of the room: its feedback loop, and where its early reflections come from.
    struct Tank {
        float size = -1.0f;
        std::array<DelayRing, kLines> line;
        Loop loop;
        std::array<float, kLines> feedGain{};  // g (1 - p)
        std::array<float, kLines> state{};     // the losses'
        std::array<std::array<int, kTaps>, 2> tap{};
        float lateLevel = 0.0f;
        LinearRamp feed;  // opens when it takes over from another
    };

    int samples(double seconds) const noexcept { return std::max(1, int(std::lround(seconds * sampleRate_))); }

    static int primeNear(int n) noexcept
    {
        const auto isPrime = [](int v) {
            for (int d = 2; d * d <= v; ++d)
                if (v % d == 0)
                    return false;
            return v > 1;
        };
        for (int away = 0;; ++away) {
            if (isPrime(n + away))
                return n + away;
            if (isPrime(n - away))
                return n - away;
        }
    }

    void start(Tank& tank, bool fadeIn) noexcept
    {
        const double size = std::clamp(double(size_), 0.0, 1.0);
        const double scale = std::pow(kSmallest, 1.0 - size);
        const double t60 = decaySeconds(float(size));
        const double refHz = std::min(8000.0, 0.4 * sampleRate_);
        const double cosine = std::cos(2.0 * std::numbers::pi * refHz / sampleRate_);
        double kept = 0.0;
        for (std::size_t i = 0; i < kLines; ++i) {
            const int length = std::max(kChunk + 5, primeNear(samples(1e-3 * kLineMs[i] * scale)));
            const double seconds = length / sampleRate_;
            const double g = std::min(double(kMaxLineGain), std::pow(10.0, -3.0 * seconds / t60));
            // Solve one-pole lowpass pole p so |H(refHz)| / |H(0)| = r: (1 - p)^2 = r^2 (1 - 2p cos + p^2).
            const double r2 = std::pow(10.0, -6.0 * seconds * (1.0 / (kHighDecay * t60) - 1.0 / t60));
            const double a = 1.0 - r2;
            const double b = 1.0 - r2 * cosine;
            const double p = std::clamp((b - std::sqrt(std::max(0.0, b * b - a * a))) / a, 0.0, 0.999);
            tank.loop.length[i] = length;
            tank.loop.gain[i] = float(g);
            tank.loop.pole[i] = float(p);
            tank.feedGain[i] = float(g * (1.0 - p));
            kept += g * g / kLines;
            tank.line[i].clear();
        }
        // With the energy that a pass keeps, `kept`, sounds build up in the lines to 1 / (1 - kept) times what goes in.
        // Taking that out makes the room as loud at every size and sample rate.
        tank.lateLevel = float(std::sqrt((1.0 - kEarlyShare) * (1.0 - kept) / kLines));
        for (std::size_t side = 0; side < 2; ++side)
            for (std::size_t t = 0; t < kTaps; ++t)
                tank.tap[side][t] = std::max(kChunk, samples(1e-3 * kTapsOf[side][t].ms * scale));
        tank.state.fill(0.0f);
        tank.feed.jumpTo(fadeIn ? 0.0f : 1.0f);
        tank.feed.moveTo(1.0f);
        tank.size = size_;
    }

    static float earlyLevel(std::size_t side) noexcept
    {
        double power = 0.0;
        for (const Tap& tap : kTapsOf[side])
            power += tap.gain * tap.gain;
        return float(std::sqrt(kEarlyShare / power));
    }

    // Adds the tank's sound, `weight` a sample, or all of it.
    void renderTank(Tank& tank, const StereoChunk& diffuse, StereoChunk& out, const float* weight, int len) noexcept
    {
        StereoChunk wet{};
        for (std::size_t side = 0; side < 2; ++side) {
            const float level = earlyLevel_[side];
            for (std::size_t t = 0; t < kTaps; ++t) {
                const Tap& tap = kTapsOf[side][t];
                Chunk x;
                early_[tap.from == 0 ? side : 1 - side].read(tank.tap[side][t], x.data(), len);
                const float gain = level * float(tap.gain);
                for (std::size_t n = 0; n < std::size_t(len); ++n)
                    wet[side][n] += gain * x[n];
            }
        }

        std::array<Chunk, kLines> x;
        for (std::size_t i = 0; i < kLines; ++i) {
            tank.line[i].read(tank.loop.length[i], x[i].data(), len);
            for (std::size_t side = 0; side < 2; ++side) {
                const float gain = tank.lateLevel * kOut[side][i];
                for (std::size_t n = 0; n < std::size_t(len); ++n)
                    wet[side][n] += gain * x[i][n];
            }
        }
        // Line-inner loop vectorizes the 8 one-pole damping filters together.
        auto state = tank.state;
        const auto feedGain = tank.feedGain;
        const auto pole = tank.loop.pole;
        for (std::size_t n = 0; n < std::size_t(len); ++n)
            for (std::size_t i = 0; i < kLines; ++i) {
                state[i] = feedGain[i] * x[i][n] + pole[i] * state[i];
                x[i][n] = state[i];
            }
        tank.state = state;
        // 8-point Walsh-Hadamard transform (scaled by 1/sqrt(8) below).
        for (std::size_t half = 1; half < kLines; half *= 2)
            for (std::size_t i = 0; i < kLines; ++i)
                if ((i & half) == 0)
                    for (std::size_t n = 0; n < std::size_t(len); ++n) {
                        const float a = x[i][n];
                        const float b = x[i + half][n];
                        x[i][n] = a + b;
                        x[i + half][n] = a - b;
                    }
        Chunk feed;
        tank.feed.write(feed.data(), len);
        for (std::size_t i = 0; i < kLines; ++i) {
            const Chunk& in = diffuse[i % 2];
            for (std::size_t n = 0; n < std::size_t(len); ++n)
                x[i][n] = kMatrixScale * x[i][n] + kIn[i] * feed[n] * in[n];
            tank.line[i].write(x[i].data(), len);
        }

        for (std::size_t side = 0; side < 2; ++side)
            for (std::size_t n = 0; n < std::size_t(len); ++n)
                out[side][n] += weight != nullptr ? weight[n] * wet[side][n] : wet[side][n];
    }

    void renderChunk(std::array<const float*, 2> in, std::array<float*, 2> out, int len) noexcept
    {
        StereoChunk source, diffuse, wet{};
        Chunk open;
        input_.write(open.data(), len);
        for (std::size_t side = 0; side < 2; ++side) {
            for (std::size_t n = 0; n < std::size_t(len); ++n)
                source[side][n] = float(highPass_[side].process(double(open[n] * in[side][n])));
            diffuse[side] = source[side];
            for (std::size_t a = 0; a < kAllpasses; ++a) {
                Chunk held;
                allpass_[side][a].read(allpassLength_[side][a], held.data(), len);
                Chunk kept;
                for (std::size_t n = 0; n < std::size_t(len); ++n) {
                    kept[n] = diffuse[side][n] + kAllpassGain * held[n];
                    diffuse[side][n] = held[n] - kAllpassGain * kept[n];
                }
                allpass_[side][a].write(kept.data(), len);
            }
        }

        if (fadeLeft_ > 0) {
            // Two sounds with little in common: these weights keep the sum of their squares within 0.6 dB of 1.
            Chunk up, down;
            for (std::size_t n = 0; n < std::size_t(len); ++n) {
                const float left = float(fadeLeft_ - 1 - int(n)) / float(fadeLength_);
                up[n] = 1.0f - left * left;
                down[n] = left * (2.0f - left);
            }
            renderTank(tanks_[live_ ^ 1], diffuse, wet, down.data(), len);
            renderTank(tanks_[live_], diffuse, wet, up.data(), len);
            fadeLeft_ -= len;
        } else {
            renderTank(tanks_[live_], diffuse, wet, nullptr, len);
        }
        for (std::size_t side = 0; side < 2; ++side) {
            early_[side].write(source[side].data(), len);
            for (std::size_t n = 0; n < std::size_t(len); ++n)
                out[side][n] = float(lowPass_[side].process(double(wet[side][n])));
        }
    }

    static constexpr float kMatrixScale = 0.35355339059327376f;  // 1 / sqrt(8)

    double sampleRate_ = 48000.0;
    float size_ = 0.5f;
    std::array<excitation::Biquad, 2> highPass_, lowPass_;
    std::array<DelayRing, 2> early_;
    std::array<std::array<DelayRing, kAllpasses>, 2> allpass_;
    std::array<std::array<int, kAllpasses>, 2> allpassLength_{};
    const std::array<float, 2> earlyLevel_{earlyLevel(0), earlyLevel(1)};
    LinearRamp input_;
    std::array<Tank, 2> tanks_;
    std::size_t live_ = 0;  // the tank that sounds, or is fading in
    int fadeLeft_ = 0, fadeLength_ = 1;
};

} // namespace drum
