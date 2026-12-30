#pragma once

#include "Widgets.h"

#include <array>

namespace ui {

class MasterMeter final : public juce::Component {
public:
    MasterMeter();
    void refresh(float left, float right, bool limited, double now);
    void paint(juce::Graphics&) override;

private:
    struct Channel {
        int level = 0;
        int hold = 0;
        double holdUntil = 0.0;
    };
    std::array<Channel, 2> channels_;
    bool limited_ = false;
};

} // namespace ui
