#pragma once

// The kit's mix bus (src/dsp/KitMixBus.h) in one row: the overheads, the room and its size, the bus compressor, how much
// the kick and toms shake the snare, and the switch that takes all of it away.

#include "PluginProcessor.h"
#include "Widgets.h"

#include <array>
#include <memory>

namespace ui {

class MixBusStrip final : public juce::Component {
public:
    explicit MixBusStrip(StickworksProcessor&);
    void paint(juce::Graphics&) override;
    void resized() override;

private:
    CaptionedSlider overhead_{"Overhead"};
    CaptionedSlider room_{"Room"};
    CaptionedSlider roomSize_{"Size"};
    CaptionedSlider comp_{"Bus Comp"};
    CaptionedSlider bleed_{"Bleed"};
    juce::ToggleButton dry_{"Dry Bypass"};

    // After the widgets, so that these go first.
    std::array<std::unique_ptr<SliderAttachment>, 5> sliders_;
    std::unique_ptr<ButtonAttachment> dryAttachment_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(MixBusStrip)
};

} // namespace ui
