#pragma once

// Per-sample linear ramp for block-size-invariant parameter smoothing. Reaches target exactly.

#include <algorithm>
#include <functional>

namespace drum {

class LinearRamp {
public:
    void setLength(int samples) noexcept { length_ = std::max(1, samples); }
    void jumpTo(float value) noexcept
    {
        target_ = value;
        left_ = 0;
    }
    void moveTo(float value) noexcept
    {
        if (std::equal_to<>{}(value, target_))
            return;
        step_ = (value - this->value()) / float(length_);
        target_ = value;
        left_ = length_;
    }

    float value() const noexcept { return left_ > 0 ? target_ - step_ * float(left_) : target_; }
    float target() const noexcept { return target_; }
    bool isAt(float value) const noexcept { return left_ == 0 && std::equal_to<>{}(target_, value); }

    float next() noexcept
    {
        if (left_ > 0)
            --left_;
        return value();
    }
    void write(float* out, int numSamples) noexcept
    {
        int i = 0;
        for (; i < numSamples && left_ > 0; ++i)
            out[i] = next();
        std::fill(out + i, out + numSamples, target_);
    }
    void skip(int numSamples) noexcept { left_ = std::max(0, left_ - numSamples); }

private:
    float target_ = 0.0f;
    float step_ = 0.0f;
    int left_ = 0;
    int length_ = 1;
};

} // namespace drum
