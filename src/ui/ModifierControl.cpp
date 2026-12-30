#include "ModifierControl.h"

namespace ui {

ModifierControl::ModifierControl()
{
    toggle_.setWantsKeyboardFocus(false);
    choice_.box.onChange = [this] { choicePicked(); };
    for (juce::Component* widget : std::initializer_list<juce::Component*>{&slider_, &toggle_, &choice_})
        addChildComponent(widget);
}

void ModifierControl::bind(ParameterState& state, const juce::String& parameterId, const drum::ParamSpec& spec)
{
    unbind();
    parameter_ = state.getParameter(parameterId);
    if (parameter_ == nullptr) {
        jassertfalse;
        return;
    }
    spec_ = spec;
    const juce::String name(spec.displayName), tooltip(spec.tooltip);
    switch (spec.kind) {
    case drum::ParamKind::Float:
        slider_.setCaption(name);
        slider_.setTooltip(tooltip);
        // The attachment brings the parameter's own text and default, so the spec's have to come after it.
        sliderAttachment_ = std::make_unique<SliderAttachment>(state, parameterId, slider_);
        slider_.textFromValueFunction = [spec](double norm) { return modifierText(spec, float(norm)); };
        slider_.valueFromTextFunction = [spec](const juce::String& text) { return modifierNorm(spec, text); };
        slider_.setDoubleClickReturnValue(true, double(spec.defaultNorm));
        slider_.updateText();
        slider_.setVisible(true);
        break;
    case drum::ParamKind::Bool:
        toggle_.setButtonText(name);
        toggle_.setTooltip(tooltip);
        toggleAttachment_ = std::make_unique<ButtonAttachment>(state, parameterId, toggle_);
        toggle_.setVisible(true);
        break;
    case drum::ParamKind::Choice:
        choice_.setCaption(name);
        choice_.box.setTooltip(tooltip);
        for (int i = 0; i < spec.choiceCount; ++i)
            choice_.box.addItem(spec.choices[i], 1 + i);
        choiceAttachment_ = std::make_unique<juce::ParameterAttachment>(*parameter_, [this](float norm) {
            choice_.box.setSelectedId(1 + int(spec_.fromNorm(norm)), juce::dontSendNotification);
        });
        choiceAttachment_->sendInitialUpdate();
        choice_.setVisible(true);
        break;
    }
    setVisible(true);
}

void ModifierControl::unbind()
{
    slider_.hideTextBox(true);
    choice_.box.hidePopup();
    sliderAttachment_.reset();
    toggleAttachment_.reset();
    choiceAttachment_.reset();
    parameter_ = nullptr;
    choice_.box.clear(juce::dontSendNotification);
    slider_.setVisible(false);
    toggle_.setVisible(false);
    choice_.setVisible(false);
    setVisible(false);
}

// A ComboBox reports a pick later, from the message loop. By then the box may show another slot's modifier, so this
// writes only what differs from what that parameter already says.
void ModifierControl::choicePicked()
{
    const int index = choice_.box.getSelectedId() - 1;
    if (choiceAttachment_ != nullptr && index >= 0 && index != int(spec_.fromNorm(parameter_->getValue())))
        choiceAttachment_->setValueAsCompleteGesture(spec_.toNorm(float(index)));
}

void ModifierControl::resized()
{
    const auto area = getLocalBounds();
    slider_.setBounds(area);
    choice_.setBounds(area);
    toggle_.setBounds(area.withTrimmedTop(std::min(kCaptionHeight, area.getHeight() - kControlHeight)));
}

} // namespace ui
