#pragma once

#include "PluginProcessor.h"
#include "Widgets.h"

#include <array>

namespace ui {

void resetSlotModifiers(StickworksProcessor&, int slot);
void resetSlotMix(StickworksProcessor&, int slot);
void resetSlotToDefaults(StickworksProcessor&, int slot);

class DrumPropertiesPopover final : public juce::Component {
public:
    DrumPropertiesPopover(StickworksProcessor&, int slot);
    void refresh();
    void disconnect();

    void paint(juce::Graphics&) override;
    void resized() override;
    bool keyPressed(const juce::KeyPress&) override;

private:
    void dismiss();

    StickworksProcessor& processor_;
    const int slot_;
    const juce::Colour accent_;
    std::uint32_t revision_ = 0;
    juce::String badge_, footer_;
    juce::ComboBox model_;
    juce::TextButton previous_{juce::String::fromUTF8("‹")}, next_{juce::String::fromUTF8("›")};
    juce::TextButton close_{juce::String::fromUTF8("×")};
    juce::TextButton strike_{"Strike"}, choke_{"Choke"}, mute_{"Mute"}, solo_{"Solo"}, learn_{"Learn"}, reset_{"Reset"};
    CaptionedSlider gain_{"Gain"}, pan_{"Pan"}, tune_{"Tune"}, decay_{"Decay"};
    std::array<std::unique_ptr<SliderAttachment>, 4> sliderAttachments_;
    std::unique_ptr<ButtonAttachment> muteAttachment_, soloAttachment_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(DrumPropertiesPopover)
};

} // namespace ui
