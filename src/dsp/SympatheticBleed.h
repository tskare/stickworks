#pragma once

// One-way causal sympathetic bleed from kick and toms into the snare's resonant head (250 Hz LPF).
// Pre-fader/pre-pan/pre-solo so soloing the snare isolates the bleed, while muted sources contribute nothing.

#include "Excitation.h"
#include "KitLayout.h"
#include "LinearRamp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace drum {

inline constexpr float kDefaultSympatheticBleed = 0.3f;  // the app's default for KitBlockSnapshot::sympatheticBleed

class SympatheticBleed {
public:
    static constexpr std::size_t kTargetSlot = std::size_t(kFirstShellSlot) + 1;  // the snare
    static constexpr double kLowPassHz = 250.0;

    void prepare(double sampleRate, int maxBlockSize)
    {
        ready_ = sampleRate > 0.0;
        filter_ = ready_ ? excitation::Biquad::lowPass(kLowPassHz, sampleRate) : excitation::Biquad{};
        feed_.assign(std::size_t(std::max(0, maxBlockSize)), 0.0f);
        ramp_.assign(feed_.size(), 0.0f);
        const int smoothing = int(std::lround(0.008 * sampleRate));
        amount_.setLength(smoothing);
        amount_.jumpTo(0.0f);
        for (LinearRamp& heard : heard_)
            heard.setLength(smoothing);
    }

    void beginBlock(float amount, bool first, int numSamples) noexcept
    {
        amount = std::isfinite(amount) ? std::clamp(amount, 0.0f, 1.0f) : 0.0f;
        first_ = first;
        if (first)
            amount_.jumpTo(amount);
        else
            amount_.moveTo(amount);
        on_ = ready_ && !amount_.isAt(0.0f);
        fed_ = false;
        if (on_)
            std::fill_n(feed_.data(), numSamples, 0.0f);
        else
            filter_.z1 = filter_.z2 = 0.0;  // the next move away from 0 fades in
    }

    void add(std::size_t slot, const float* mono, bool sounded, bool muted, int numSamples) noexcept
    {
        if (slot >= kGain.size() || kGain[slot] == 0.0f)
            return;
        LinearRamp& heard = heard_[slot];
        if (first_)
            heard.jumpTo(muted ? 0.0f : 1.0f);
        else
            heard.moveTo(muted ? 0.0f : 1.0f);
        if (!on_ || !sounded || heard.isAt(0.0f)) {
            heard.skip(numSamples);
            return;
        }
        heard.write(ramp_.data(), numSamples);
        for (std::size_t n = 0; n < std::size_t(numSamples); ++n)
            feed_[n] += kGain[slot] * ramp_[n] * mono[n];
        fed_ = true;
    }

    // Returns the filtered bleed buffer for the snare, or nullptr if silent/disabled.
    const float* feed(int numSamples) noexcept
    {
        if (!on_ || (!fed_ && filter_.z1 == 0.0 && filter_.z2 == 0.0)) {
            amount_.skip(numSamples);
            return nullptr;
        }
        amount_.write(ramp_.data(), numSamples);
        for (std::size_t n = 0; n < std::size_t(numSamples); ++n) {
            const bool silent = feed_[n] == 0.0f;
            feed_[n] = ramp_[n] * float(filter_.process(double(feed_[n])));
            // Zero filter tail per-sample (not per-block) for block-size invariance.
            if (silent && std::fabs(filter_.z1) + std::fabs(filter_.z2) < 1e-9)
                filter_.z1 = filter_.z2 = 0.0;
        }
        if (!std::isfinite(filter_.z1 + filter_.z2))
            filter_.z1 = filter_.z2 = 0.0;
        return feed_.data();
    }

private:
    // Kick gets 3x gain because its low energy sits below the snare head's modes.
    static constexpr std::array<float, 5> kGain{3.0f, 0.0f, 1.0f, 1.0f, 1.0f};

    excitation::Biquad filter_;
    std::vector<float> feed_, ramp_;
    LinearRamp amount_;
    std::array<LinearRamp, kGain.size()> heard_;
    bool ready_ = false, first_ = true, on_ = false, fed_ = false;
};

} // namespace drum
