#include "DrumPropertiesPopover.h"

#include "ModelMenu.h"

#include <optional>

namespace ui {
namespace {

void resetParameter(StickworksProcessor& processor, const juce::String& id, std::optional<float> value = {})
{
    if (auto* parameter = processor.parameters().getParameter(id)) {
        juce::ParameterAttachment attachment(*parameter, {});
        attachment.setValueAsCompleteGesture(value.value_or(parameter->convertFrom0to1(parameter->getDefaultValue())));
    }
}

} // namespace

void resetSlotModifiers(StickworksProcessor& processor, int slot)
{
    const auto specs = processor.activeParamSpecs(slot);
    for (std::size_t i = 0; i < specs.size(); ++i)
        resetParameter(processor, StickworksProcessor::slotModId(slot, int(i)), specs[i].defaultNorm);
}

void resetSlotMix(StickworksProcessor& processor, int slot)
{
    for (const auto* suffix : {"gain", "pan", "tune", "decay"})
        resetParameter(processor, StickworksProcessor::slotParamId(slot, suffix));
}

void resetSlotToDefaults(StickworksProcessor& processor, int slot)
{
    resetSlotMix(processor, slot);
    resetSlotModifiers(processor, slot);
    for (const auto* suffix : {"mute", "solo"})
        resetParameter(processor, StickworksProcessor::slotParamId(slot, suffix));
}

DrumPropertiesPopover::DrumPropertiesPopover(StickworksProcessor& processor, int slot)
    : processor_(processor), slot_(slot), accent_(categoryColour(drum::kKitSlots[std::size_t(slot)].category))
{
    setComponentID("drum_properties");
    setName(slotTitle(slot));
    setWantsKeyboardFocus(true);

    const auto id = [slot](const char* suffix) { return StickworksProcessor::slotParamId(slot, suffix); };
    auto& state = processor_.parameters();
    pan_.setBipolar(true);
    tune_.setBipolar(true);
    const std::pair<CaptionedSlider*, const char*> sliders[] = {
        {&gain_, "gain"}, {&pan_, "pan"}, {&tune_, "tune"}, {&decay_, "decay"},
    };
    for (std::size_t i = 0; i < std::size(sliders); ++i) {
        const auto& [slider, suffix] = sliders[i];
        slider->setAccentColour(accent_);
        slider->setComponentID("quick_" + juce::String(suffix));
        addAndMakeVisible(slider);
        sliderAttachments_[i] = attach(state, id(suffix), *slider);
    }
    for (auto* button : {&mute_, &solo_})
        button->setClickingTogglesState(true);
    mute_.setColour(juce::TextButton::buttonOnColourId, kMuteColour);
    solo_.setColour(juce::TextButton::buttonOnColourId, kSoloColour);
    learn_.setColour(juce::TextButton::buttonOnColourId, kAccentColour);
    muteAttachment_ = std::make_unique<ButtonAttachment>(state, id("mute"), mute_);
    soloAttachment_ = std::make_unique<ButtonAttachment>(state, id("solo"), solo_);

    populateModelComboBox(model_, drum::kKitSlots[std::size_t(slot)].category);
    model_.setComponentID("quick_model");
    close_.setComponentID("quick_close");
    reset_.setComponentID("quick_reset");
    previous_.setTooltip("Previous Model");
    next_.setTooltip("Next Model");
    close_.setTooltip("Close properties");
    learn_.setTooltip("Assign the next MIDI note to this slot");
    reset_.setTooltip("Restore Gain, Pan, Tune, Decay, Mute, Solo, and the Model's modifier defaults");
    model_.onChange = [this] {
        const auto nextId = modelIdForItem(model_.getSelectedId());
        if (!nextId.empty() && nextId != processor_.requestedModelId(slot_))
            processor_.selectModel(slot_, nextId);
        showModelInComboBox(model_, processor_.requestedModelId(slot_));
        refresh();
    };
    previous_.onClick = [this] { stepModel(model_, -1); };
    next_.onClick = [this] { stepModel(model_, 1); };
    close_.onClick = [this] { dismiss(); };
    strike_.onClick = [this] {
        processor_.pushUiEvent(slot_, {.type = drum::ModelEventType::Strike, .velocity = processor_.strikeButtonVelocity()});
    };
    choke_.onClick = [this] { processor_.pushUiEvent(slot_, {.type = drum::ModelEventType::Choke}); };
    learn_.onClick = [this] {
        if (processor_.midiLearnSlot() == slot_)
            processor_.cancelMidiLearn();
        else
            processor_.startMidiLearn(slot_);
        refresh();
    };
    reset_.onClick = [this] { resetSlotToDefaults(processor_, slot_); };
    for (juce::Component* child : std::initializer_list<juce::Component*>{
             &model_, &previous_, &next_, &close_, &strike_, &choke_, &mute_, &solo_, &learn_, &reset_}) {
        child->setWantsKeyboardFocus(false);
        addAndMakeVisible(child);
    }
    setSize(356, 245);
    refresh();
}

void DrumPropertiesPopover::refresh()
{
    const bool learning = processor_.midiLearnSlot() == slot_;
    learn_.setToggleState(learning, juce::dontSendNotification);
    const auto revision = processor_.modelRevision(slot_);
    if (revision == revision_ && footer_.isNotEmpty())
        return;
    revision_ = revision;
    const auto modelId = processor_.requestedModelId(slot_);
    const auto* info = findModel(modelId);
    showModelInComboBox(model_, modelId);
    strike_.setEnabled(info != nullptr);
    choke_.setEnabled(info != nullptr);
    badge_ = info == nullptr ? juce::String() : (info->usesGpu ? "GPU" : "CPU");
    const int count = int(processor_.activeParamSpecs(slot_).size());
    footer_ = info == nullptr ? "Pick a Model to play this slot"
                              : (count == 0 ? juce::String("This Model has no modifiers")
                                            : "Inspector shows " + juce::String(count) + " Model modifiers");
    repaint();
}

void DrumPropertiesPopover::disconnect()
{
    model_.hidePopup();
    model_.onChange = {};
    for (auto* slider : {&gain_, &pan_, &tune_, &decay_})
        slider->hideTextBox(true);
    for (auto& attachment : sliderAttachments_)
        attachment.reset();
    muteAttachment_.reset();
    soloAttachment_.reset();
}

void DrumPropertiesPopover::dismiss()
{
    if (auto* box = findParentComponentOfClass<juce::CallOutBox>())
        box->dismiss();
}

bool DrumPropertiesPopover::keyPressed(const juce::KeyPress& key)
{
    if (!key.isKeyCode(juce::KeyPress::escapeKey))
        return false;
    dismiss();
    return true;
}

void DrumPropertiesPopover::paint(juce::Graphics& g)
{
    drawPanelCard(g, getLocalBounds(), accent_);
    g.setColour(accent_);
    g.fillEllipse(13.0f, 18.0f, 7.0f, 7.0f);
    g.setColour(kTextColour);
    g.setFont(juce::FontOptions(16.0f, juce::Font::bold));
    g.drawText(getName(), juce::Rectangle<int>{28, 10, 226, 24}, juce::Justification::centredLeft);
    if (badge_.isNotEmpty())
        drawPill(g, {float(getWidth() - 82), 14.0f, 38.0f, 16.0f}, badge_, badge_ == "GPU" ? kGpuBadgeColour : kDimTextColour);

    g.setColour(kPanelBorderColour);
    g.drawHorizontalLine(getHeight() - 34, 12.0f, float(getWidth() - 12));
    g.setColour(kDimTextColour);
    g.setFont(juce::FontOptions(12.0f));
    g.drawText(footer_, juce::Rectangle<int>{12, getHeight() - 31, getWidth() - 24, 24}, juce::Justification::centredLeft);
}

void DrumPropertiesPopover::resized()
{
    auto area = getLocalBounds().reduced(12, 10);
    auto title = area.removeFromTop(24);
    close_.setBounds(title.removeFromRight(24));
    area.removeFromTop(8);
    auto model = area.removeFromTop(24);
    previous_.setBounds(model.removeFromLeft(24));
    next_.setBounds(model.removeFromRight(24));
    model_.setBounds(model.reduced(4, 0));
    area.removeFromTop(8);
    auto actions = area.removeFromTop(23);
    int remaining = 6;
    for (auto* button : {&strike_, &choke_, &mute_, &solo_, &learn_, &reset_}) {
        const int width = (actions.getWidth() - 4 * (remaining - 1)) / remaining;
        button->setBounds(actions.removeFromLeft(width));
        actions.removeFromLeft(4);
        --remaining;
    }
    area.removeFromTop(10);
    for (const auto& [left, right] : {std::pair{&gain_, &pan_}, std::pair{&tune_, &decay_}}) {
        auto row = area.removeFromTop(kCaptionedHeight);
        const int width = (row.getWidth() - 12) / 2;
        left->setBounds(row.removeFromLeft(width));
        right->setBounds(row.removeFromRight(width));
        area.removeFromTop(4);
    }
}

} // namespace ui
