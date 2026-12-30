#include "SlotInspectorPanel.h"

#include "ModelMenu.h"

namespace ui {

SlotInspectorPanel::SlotInspectorPanel(StickworksProcessor& processor, int slotIndex) : processor_(processor), slot_(slotIndex)
{
    setUpText(title_, 17.0f);
    setUpText(midiNote_, 13.0f, kDimTextColour);
    midiNote_.setJustificationType(juce::Justification::centredRight);
    setUpText(modifiersHeading_, 13.0f, kDimTextColour);

    modelBox_.setComponentID("model");
    modelBox_.onChange = [this] { pickModel(modelIdForItem(modelBox_.getSelectedId())); };
    modelPrev_.setComponentID("model_prev");
    modelNext_.setComponentID("model_next");
    modelGpu_.setComponentID("model_gpu_toggle");
    modelPrev_.setTooltip("Previous Model");
    modelNext_.setTooltip("Next Model");
    modelPrev_.onClick = [this] { stepModel(modelBox_, -1); };
    modelNext_.onClick = [this] { stepModel(modelBox_, 1); };
    modelGpu_.onClick = [this] { pickModel(pairedGpuCpuModelId(processor_.requestedModelId(slot_)), false); };
    modelGpu_.setColour(juce::TextButton::buttonOnColourId, kGpuBadgeColour);

    // Both act on the press, like a pad.
    strike_.setComponentID("strike");
    strike_.setTooltip("An ordinary Strike, at the Strike Velocity above. The pads have the special ones.");
    strike_.setTriggeredOnMouseDown(true);
    strike_.onClick = [this] {
        processor_.pushUiEvent(slot_, {.type = drum::ModelEventType::Strike,
                                       .velocity = processor_.strikeButtonVelocity()});
    };
    choke_.setComponentID("choke");
    choke_.setTooltip("Damps the ringing Drum, until its next Strike.");
    choke_.setTriggeredOnMouseDown(true);
    choke_.onClick = [this] { processor_.pushUiEvent(slot_, {.type = drum::ModelEventType::Choke}); };
    mute_.setComponentID("mute");
    mute_.setClickingTogglesState(true);
    mute_.setColour(juce::TextButton::buttonOnColourId, kMuteColour);
    mute_.setTooltip("Silences this slot. Its Drum goes on ringing unheard.");
    solo_.setComponentID("solo");
    solo_.setClickingTogglesState(true);
    solo_.setColour(juce::TextButton::buttonOnColourId, kSoloColour);
    solo_.setTooltip("While any slot has Solo on, only those that do are heard.");

    modifiersHeading_.setComponentID("modifiers");
    reload_.setComponentID("reload");
    reload_.onClick = [this] { reloadClicked(); };

    midiNote_.setComponentID("midi_note");
    learn_.setComponentID("learn");
    learn_.setColour(juce::TextButton::buttonOnColourId, kAccentColour);
    learn_.setTooltip("The next MIDI note you play becomes this slot's own, for the loops too. It is taken from the slot "
                      "that it played before. Press again to give up.");
    learn_.onClick = [this] { learnPressed(); };
    learnedCount_ = processor.lastLearnedNote().count;

    gain_.setTooltip("This slot's level in the mix.");
    pan_.setBipolar(true);
    tune_.setBipolar(true);
    pan_.setTooltip("Where this slot sits between left and right, as the drummer hears it.");
    tune_.setTooltip("Shifts the Drum's pitch, in semitones.");
    decay_.setTooltip("Multiplies how long every Mode rings. 1 is the Model's own.");
    gain_.setComponentID("gain");
    pan_.setComponentID("pan");
    tune_.setComponentID("tune");
    decay_.setComponentID("decay");

    for (juce::Component* child : std::initializer_list<juce::Component*>{
             &title_, &modelBox_, &modelPrev_, &modelNext_, &modelGpu_, &strike_, &choke_, &mute_, &solo_, &midiNote_, &learn_, &gain_, &pan_, &tune_, &decay_,
             &modifiersHeading_}) {
        child->setWantsKeyboardFocus(false);  // the keys belong to the pads
        addAndMakeVisible(child);
    }
    for (std::size_t i = 0; i < modifiers_.size(); ++i) {
        modifiers_[i].setComponentID("mod" + juce::String(int(i)));
        addChildComponent(modifiers_[i]);
    }
    reload_.setWantsKeyboardFocus(false);
    addChildComponent(reload_);
    bind();
}

// ---- Binding -------------------------------------------------------------------------------------------------------------

void SlotInspectorPanel::showSlot(int slotIndex)
{
    if (slotIndex == slot_ || slotIndex < 0 || slotIndex >= drum::kTotalKitSlots)
        return;
    unbind();
    processor_.cancelMidiLearn();
    learnMessage_.clear();
    slot_ = slotIndex;
    bind();
}

void SlotInspectorPanel::refresh()
{
    // Not under the user's hand: a drag begun on the old control must end on it.
    if (processor_.modelRevision(slot_) != boundRevision_ && !isMouseButtonDown(true)) {
        unbind();
        bind();
    }
    processor_.applyLearnedNote();
    if (const auto learned = processor_.lastLearnedNote(); learned.count != learnedCount_) {
        learnedCount_ = learned.count;
        if (learned.takenFrom >= 0)
            learnMessage_ = "MIDI note " + juce::String(learned.midiNote) + " now plays " + slotTitle(learned.slotIndex) +
                            ", not " + slotTitle(learned.takenFrom);
    }
    showMidiNote();
    if (pulseLevel_ > 0) {
        const double elapsed = juce::Time::getMillisecondCounterHiRes() - pulseStart_;
        const int level = juce::roundToInt(10.0 * std::max(0.0, 1.0 - elapsed / 350.0));
        if (level != pulseLevel_) {
            pulseLevel_ = level;
            repaint();
        }
    }
}

void SlotInspectorPanel::pulseHighlight()
{
    pulseStart_ = juce::Time::getMillisecondCounterHiRes();
    pulseLevel_ = 10;
    repaint();
}

void SlotInspectorPanel::unbind()
{
    for (CaptionedSlider* slider : {&gain_, &pan_, &tune_, &decay_})
        slider->hideTextBox(true);  // what was half typed was meant for the old slot
    attachments_.reset();
    for (ModifierControl& modifier : modifiers_)
        modifier.unbind();
}

void SlotInspectorPanel::bind()
{
    boundRevision_ = processor_.modelRevision(slot_);
    auto& state = processor_.parameters();
    const auto id = [this](const char* suffix) { return StickworksProcessor::slotParamId(slot_, suffix); };
    attachments_ = std::make_unique<Attachments>();
    attachments_->gain = attach(state, id("gain"), gain_);
    attachments_->pan = attach(state, id("pan"), pan_);
    attachments_->tune = attach(state, id("tune"), tune_);
    attachments_->decay = attach(state, id("decay"), decay_);
    attachments_->mute = std::make_unique<ButtonAttachment>(state, id("mute"), mute_);
    attachments_->solo = std::make_unique<ButtonAttachment>(state, id("solo"), solo_);

    const auto accent = categoryColour(drum::kKitSlots[std::size_t(slot_)].category);
    for (auto* slider : {&gain_, &pan_, &tune_, &decay_})
        slider->setAccentColour(accent);

    const auto specs = processor_.activeParamSpecs(slot_);
    for (std::size_t i = 0; i < std::min(specs.size(), modifiers_.size()); ++i) {
        modifiers_[i].setAccentColour(accent);
        modifiers_[i].bind(state, StickworksProcessor::slotModId(slot_, int(i)), specs[i]);
    }

    title_.setText(slotTitle(slot_), juce::dontSendNotification);
    fillModelBox();
    showModel();
    showMidiNote();
}

// ---- The Model -----------------------------------------------------------------------------------------------------------

// The Models meant for this kind of slot come first, and then all the others: any Model plays in any slot.
void SlotInspectorPanel::fillModelBox()
{
    const auto category = drum::kKitSlots[std::size_t(slot_)].category;
    if (listedFor_ == int(category))
        return;
    listedFor_ = int(category);
    populateModelComboBox(modelBox_, category);
}

void SlotInspectorPanel::showModel()
{
    const auto id = processor_.requestedModelId(slot_);
    const auto* info = findModel(id);
    showModelInComboBox(modelBox_, id);
    const auto description = id == "modal_cymbal_sav"
        ? juce::String("Bilbao Offset-SAV nonlinear modal coupling with Berger tension glide")
        : modelBox_.getTooltip().upToFirstOccurrenceOf(". ", false, false);
    if (description != modelDescription_) {
        modelDescription_ = description;
        repaint(descriptionBounds_);
    }
    const bool gpu = info != nullptr && info->usesGpu;
    const bool paired = !pairedGpuCpuModelId(id).empty();
    modelGpu_.setButtonText(gpu ? "GPU" : "CPU");
    modelGpu_.setToggleState(gpu, juce::dontSendNotification);
    modelGpu_.setTooltip(gpu ? "Switch to CPU and keep modifier values" : "Switch to GPU and keep modifier values");
    if (modelGpu_.isVisible() != paired) {
        modelGpu_.setVisible(paired);
        resized();
    }

    const bool plays = info != nullptr;
    strike_.setEnabled(plays);
    choke_.setEnabled(plays);
    const std::string& reloaded = processor_.drumDataNote(slot_);
    juce::String heading;
    if (!plays)
        heading = "Pick a Model to play this slot";
    else if (processor_.activeParamSpecs(slot_).empty())
        heading = "This Model has no modifiers";
    else if (reloaded.empty())
        heading = "Modifiers";
    else
        heading = "Modifiers (" + juce::String(reloaded) + ")";
    modifiersHeading_.setText(heading, juce::dontSendNotification);
    reload_.setVisible(plays && !info->drumData.empty());
    if (reload_.isVisible())
        reload_.setTooltip("Reads this Drum's data again, for this slot, so that an edit can be heard without a build: "
                           "drum.toml and the Mode tables in " + juce::String(processor_.drumDataFolder(slot_)));
}

void SlotInspectorPanel::pickModel(std::string_view id, bool resetModifiers)
{
    if (id.empty() || id == processor_.requestedModelId(slot_))
        return;
    unbind();
    processor_.selectModel(slot_, id, resetModifiers);
    bind();
}

void SlotInspectorPanel::reloadClicked()
{
    unbind();
    processor_.reloadSlotDrumData(slot_);  // if it fails, the slot plays on, and the status line says why
    bind();
}

void SlotInspectorPanel::showMidiNote()
{
    const bool isLearning = processor_.midiLearnSlot() == slot_;
    const int note = processor_.slotMidiNote(slot_);
    // Another slot may have learned the note that this one has by default.
    const bool hasIt = note >= 0 && processor_.midiNoteSlot(note) == slot_;
    juce::String text;
    if (isLearning)
        text = "Play a note...";
    else if (note < 0)
        text = "No MIDI note";
    else if (hasIt)
        text = "MIDI note " + juce::String(note);
    else
        text = "Note " + juce::String(note) + " taken";
    midiNote_.setText(text, juce::dontSendNotification);
    learn_.setToggleState(isLearning, juce::dontSendNotification);
}

void SlotInspectorPanel::learnPressed()
{
    if (processor_.midiLearnSlot() == slot_)
        processor_.cancelMidiLearn();
    else
        processor_.startMidiLearn(slot_);
    learnMessage_.clear();
    showMidiNote();
}

juce::StringArray SlotInspectorPanel::messages() const
{
    return learnMessage_.isEmpty() ? juce::StringArray() : juce::StringArray(learnMessage_);
}

// ---- Layout ----------------------------------------------------------------------------------------------------------------

void SlotInspectorPanel::paint(juce::Graphics& g)
{
    drawPanelCard(g, getLocalBounds());
    if (pulseLevel_ > 0) {
        g.setColour(kAccentColour.withAlpha(0.085f * float(pulseLevel_)));
        g.drawRoundedRectangle(getLocalBounds().toFloat().reduced(0.8f), 6.0f, 1.6f);
    }
    g.setColour(kDimTextColour);
    g.setFont(juce::FontOptions(11.5f));
    g.drawFittedText(modelDescription_, descriptionBounds_, juce::Justification::centredLeft, 1, 1.0f);
}

void SlotInspectorPanel::resized()
{
    constexpr int gap = 10;
    auto area = getLocalBounds().reduced(gap, 8);
    const int spare = std::max(0, area.getHeight() - 260);
    const int rowGap = 1 + std::min(12, spare / 9);

    auto header = area.removeFromTop(24);
    title_.setBounds(header.removeFromLeft(std::max(130, header.getWidth() / 3)));
    header.removeFromLeft(gap);
    if (modelGpu_.isVisible()) {
        modelGpu_.setBounds(header.removeFromRight(42));
        header.removeFromRight(4);
    }
    modelPrev_.setBounds(header.removeFromLeft(22));
    modelNext_.setBounds(header.removeFromRight(22));
    modelBox_.setBounds(header.reduced(3, 0));
    descriptionBounds_ = area.removeFromTop(15);
    area.removeFromTop(rowGap);

    auto buttons = area.removeFromTop(24);
    learn_.setBounds(buttons.removeFromRight(56));
    buttons.removeFromRight(gap);
    midiNote_.setBounds(buttons.removeFromRight(100));
    const int buttonWidth = std::min(110, (buttons.getWidth() - 4 * gap) / 4);
    for (juce::TextButton* button : {&strike_, &choke_, &mute_, &solo_}) {
        button->setBounds(buttons.removeFromLeft(buttonWidth));
        buttons.removeFromLeft(gap);
    }
    area.removeFromTop(rowGap);

    auto common = area.removeFromTop(kCaptionedHeight);
    const int commonWidth = (common.getWidth() - 3 * gap) / 4;
    for (CaptionedSlider* slider : {&gain_, &pan_, &tune_, &decay_}) {
        slider->setBounds(common.removeFromLeft(commonWidth));
        common.removeFromLeft(gap);
    }
    area.removeFromTop(rowGap);

    auto heading = area.removeFromTop(16);
    reload_.setBounds(heading.removeFromRight(100));
    modifiersHeading_.setBounds(heading.withTrimmedRight(gap));
    // Two columns of four, read across.
    const int rows = int(modifiers_.size() + 1) / 2;
    const int columnWidth = (area.getWidth() - 2 * gap) / 2;
    for (int row = 0; row < rows; ++row) {
        area.removeFromTop(row == 0 ? 1 : std::max(0, rowGap - 3));
        auto line = area.removeFromTop(kCaptionedHeight);
        modifiers_[std::size_t(2 * row)].setBounds(line.removeFromLeft(columnWidth));
        modifiers_[std::size_t(2 * row + 1)].setBounds(line.removeFromRight(columnWidth));
    }
}

} // namespace ui
