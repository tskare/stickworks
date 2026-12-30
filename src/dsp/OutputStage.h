#pragma once

// Final output stage shared by Standalone and drum_lab: ramped master gain, NaN/Inf sanitizer, and soft limiter.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace drum {

inline constexpr float kLimiterKnee = 0.9f;

// Unity below kLimiterKnee; C1-continuous tanh soft clip into [-1, 1] above it.
inline float softLimit(float s) noexcept
{
    const float sign = std::copysign(1.0f, s);
    const float over = (s - kLimiterKnee * sign) / (1.0f - kLimiterKnee);
    return std::clamp(kLimiterKnee * sign + (1.0f - kLimiterKnee) * std::tanh(over), -1.0f, 1.0f);
}

struct OutputFaults {
    std::uint64_t sanitized = 0;
    std::uint64_t limited = 0;
};

// Processes one channel with a linear gain ramp from `from` (prior sample) to `to` (last sample).
inline void applyOutputStage(const float* in, float* out, int numSamples, float from, float to,
                             OutputFaults& faults) noexcept
{
    const float gainStep = (to - from) / float(numSamples);
    float gain = from;
    for (int i = 0; i < numSamples; ++i) {
        gain += gainStep;
        float s = in[i] * gain;
        if (!std::isfinite(s)) {
            s = 0.0f;
            ++faults.sanitized;
        } else if (std::fabs(s) > kLimiterKnee) {
            s = softLimit(s);
            ++faults.limited;
        }
        out[i] = s;
    }
}

} // namespace drum
