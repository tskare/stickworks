#pragma once

// One of the selected slot's modifiers: a slider, a switch or a menu, as its Model's ParamSpec asks for, in the spec's
// own unit.

#include "Widgets.h"

namespace ui {

class ModifierControl final : public juce::Component {
public:
    ModifierControl();
    void setAccentColour(juce::Colour colour) { slider_.setAccentColour(colour); }
    ~ModifierControl() override { unbind(); }

    // Shows the modifier that `spec` describes and ties it to its parameter, which stays as it is. Unbinds first.
    void bind(ParameterState&, const juce::String& parameterId, const drum::ParamSpec& spec);
    // Lets go of the parameter, and hides. Whatever was half typed or half picked is dropped, not written.
    void unbind();

    void resized() override;

private:
    void choicePicked();

    drum::ParamSpec spec_;
    juce::RangedAudioParameter* parameter_ = nullptr;
    CaptionedSlider slider_;
    juce::ToggleButton toggle_;
    CaptionedBox choice_;
    // After the widgets, so that these go first.
    std::unique_ptr<SliderAttachment> sliderAttachment_;
    std::unique_ptr<ButtonAttachment> toggleAttachment_;
    // Not a ComboBoxAttachment: that rounds to an index in its own way, which isn't ParamSpec's at the ties.
    std::unique_ptr<juce::ParameterAttachment> choiceAttachment_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ModifierControl)
};

} // namespace ui
