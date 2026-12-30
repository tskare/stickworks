#include "TransportBar.h"

#include "MidiFileLoop.h"
#include "StatusLine.h"

#include <cmath>

namespace ui {

using P = StickworksProcessor;

namespace {

juce::String pedalText(double openness)
{
    const int percent = juce::roundToInt(100.0 * openness);
    if (percent <= 0)
        return "closed";
    if (percent >= 100)
        return "open";
    return percentText(openness) + " open";
}

double pedalValue(const juce::String& text)
{
    const juce::String word = text.trim();
    if (word.equalsIgnoreCase("closed"))
        return 0.0;
    if (word.equalsIgnoreCase("open"))
        return 1.0;
    return percentValue(word);
}

} // namespace

TransportBar::TransportBar(StickworksProcessor& processor)
    : processor_(processor),
      pattern_(*processor.parameters().getRawParameterValue(P::kLoopPatternId)),
      playing_(*processor.parameters().getRawParameterValue(P::kLoopPlayingId))
{
    auto& state = processor.parameters();

    // ---- The loop
    play_.setClickingTogglesState(true);
    play_.setTriggeredOnMouseDown(true);
    play_.setTooltip("Starts the loop from its first beat, or stops it. What rings goes on ringing.");
    playAttachment_ = std::make_unique<ButtonAttachment>(state, P::kLoopPlayingId, play_);
    for (const drum::LoopPattern& pattern : drum::builtInLoopPatterns())
        patternBox_.box.addItem(pattern.displayName, patternBox_.box.getNumItems() + 1);
    patternBox_.box.addItem("Custom", drum::kCustomLoopPattern + 1);
    patternBox_.box.setTooltip("Picking a pattern sets its own tempo and swing. While the loop plays, the new pattern "
                               "starts on the next beat.");
    patternBox_.box.onChange = [this] {
        const int index = patternBox_.box.getSelectedId() - 1;
        if (index >= 0 && index != juce::roundToInt(pattern_.load(std::memory_order_relaxed)))
            processor_.pickLoopPattern(index);
    };
    load_.setTooltip("Loops a MIDI file's drums, as the custom pattern. It isn't saved with the kit.");
    load_.onClick = [this] { chooseMidiFile(); };
    bpmAttachment_ = attach(state, P::kLoopBpmId, bpm_);
    bpm_.setTooltip("The loop's tempo.");
    swingAttachment_ = attach(state, P::kLoopSwingId, swing_);
    swing_.textFromValueFunction = percentText;
    swing_.valueFromTextFunction = percentValue;
    swing_.updateText();
    swing_.setTooltip("Delays every second 8th (or 16th): 0 % is straight, 100 % a triplet swing.");

    // ---- The kit
    gainAttachment_ = attach(state, P::kMasterGainId, masterGain_);
    masterGain_.setTooltip("The whole kit's level, ahead of the limiter.");
    velocityAttachment_ = attach(state, P::kVelocityId, velocity_);
    velocity_.setTooltip("Velocity for keyboard keys (A-; / 1-0) and the Inspector's Strike button. Clicking pads uses vertical position (bottom = soft, top = hard). Alt+Click chokes.");
    pedal_.setRange(0.0, 1.0);
    pedal_.setDoubleClickReturnValue(true, 0.0);
    pedal_.textFromValueFunction = [this](double v) { return hasPedal_ ? pedalText(v) : juce::String("no pedal"); };
    pedal_.valueFromTextFunction = pedalValue;
    pedal_.updateText();
    pedal_.setTooltip("Closed on the left, open on the right. It follows a MIDI pedal and the loop's. Without a pedal, "
                      "each Strike says for itself whether the hi-hat is open or closed; moving this brings a pedal in.");
    pedal_.onValueChange = [this] { processor_.setHatPedal(float(pedal_.getValue())); };
    // A press on the spot where the slider already is changes no value, but it does ask for a pedal there.
    pedal_.onDragEnd = [this] { processor_.setHatPedal(float(pedal_.getValue())); };
    noPedal_.setTooltip("Takes the pedal away: from here each Strike says for itself whether the hi-hat is open or closed.");
    noPedal_.onClick = [this] { processor_.removeHatPedal(); };
    dispatchBox_.box.addItem("Step 1: on the audio thread", 1);
    for (int k = BlockDispatcher::kMinLatencyBlocks; k <= BlockDispatcher::kMaxLatencyBlocks; ++k)
        dispatchBox_.box.addItem("Step 2: " + latencyText(k, {}), 1 + k);
    dispatchBox_.box.setTooltip("Step 2 renders on a worker thread and plays each block that much later. Changing this "
                                "restarts the audio device.");
    if (processor.isPlugIn()) {
        dispatchBox_.box.setEnabled(false);
        dispatchBox_.box.setTooltip("In a host, the kit always renders on the host's audio thread, and adds no latency.");
    }
    dispatchBox_.box.onChange = [this] {
        const int id = dispatchBox_.box.getSelectedId();
        if (id <= 0)
            return;
        auto dispatch = processor_.requestedDispatch();
        dispatch.step = id == 1 ? 1 : 2;
        if (id > 1)
            dispatch.latencyBlocks = id - 1;
        processor_.setDispatch(dispatch);  // the window's timer restarts the device
    };
    keepBusy_.setTooltip("Keeps the GPU from clocking down between blocks, at an unmeasured cost in power. Off at every "
                         "launch.");
    keepBusy_.setToggleState(processor.keepBusy(), juce::dontSendNotification);
    keepBusy_.onClick = [this] {
        std::string error;
        const bool ok = processor_.setKeepBusy(keepBusy_.getToggleState(), &error);
        keepBusyError_ = ok ? juce::String() : juce::String(error);
        keepBusy_.setToggleState(processor_.keepBusy(), juce::dontSendNotification);
    };

    const std::pair<juce::Component*, const char*> children[] = {
        {&play_, "play"},         {&patternBox_, "pattern"},     {&load_, "load"},         {&bpm_, "bpm"},
        {&swing_, "swing"},       {&masterGain_, "masterGain"},  {&velocity_, "velocity"}, {&pedal_, "pedal"},
        {&noPedal_, "no_pedal"},  {&dispatchBox_, "dispatch"},   {&keepBusy_, "keep_busy"}};
    for (const auto& [child, id] : children) {
        child->setComponentID(id);
        child->setWantsKeyboardFocus(false);  // the keys belong to the pads
        addAndMakeVisible(child);
    }
    refresh();
}

// ---- What moves without its widget -----------------------------------------------------------------------------------------------

void TransportBar::refresh()
{
    play_.setButtonText(playing_.load(std::memory_order_relaxed) >= 0.5f ? "Stop" : "Play");
    showPattern();
    showPedal();
    showDispatch();
}

void TransportBar::showPattern()
{
    const juce::String& file = processor_.customLoopName();
    const juce::String custom = file.isEmpty() ? juce::String("Custom (no file loaded)") : "Custom: " + file;
    constexpr int customItem = drum::kCustomLoopPattern + 1;
    const bool renamed = patternBox_.box.getItemText(drum::kCustomLoopPattern) != custom;
    if (renamed)
        patternBox_.box.changeItemText(customItem, custom);
    patternBox_.box.setItemEnabled(customItem, file.isNotEmpty());
    // Only when the parameter has moved. A ComboBox reports the user's pick later, from the message loop, and putting
    // the old pattern back into the box before that would lose the pick.
    const int pattern = juce::roundToInt(pattern_.load(std::memory_order_relaxed));
    if (pattern != shownPattern_ || (renamed && pattern == drum::kCustomLoopPattern)) {
        shownPattern_ = pattern;
        patternBox_.box.setSelectedId(1 + pattern, juce::dontSendNotification);
    }
}

void TransportBar::showPedal()
{
    if (pedal_.isMouseButtonDown(true))
        return;  // the user has it
    const float position = processor_.hatPedalPosition();
    const bool hasPedal = position >= 0.0f;
    if (hasPedal)
        pedal_.setValue(double(position), juce::dontSendNotification);
    if (hasPedal != hasPedal_) {
        hasPedal_ = hasPedal;
        if (!hasPedal)
            pedal_.setValue(0.0, juce::dontSendNotification);
        pedal_.updateText();
    }
    pedal_.setAlpha(hasPedal ? 1.0f : 0.6f);
    noPedal_.setEnabled(hasPedal);
}

void TransportBar::showDispatch()
{
    const auto s = processor_.status();
    if (!juce::exactlyEqual(s.sampleRate, shownSampleRate_) || s.blockSize != shownBlockSize_) {
        shownSampleRate_ = s.sampleRate;
        shownBlockSize_ = s.blockSize;
        for (int k = BlockDispatcher::kMinLatencyBlocks; k <= BlockDispatcher::kMaxLatencyBlocks; ++k)
            dispatchBox_.box.changeItemText(1 + k, "Step 2: " + latencyText(k, s));
        shownDispatch_ = {0, 0};  // the box itself has the old text
    }
    // Only when it has moved, as in showPattern().
    if (const auto requested = processor_.requestedDispatch(); requested != shownDispatch_) {
        shownDispatch_ = requested;
        dispatchBox_.box.setSelectedId(requested.step == 1 ? 1 : 1 + requested.latencyBlocks, juce::dontSendNotification);
    }
}

// ---- MIDI files ------------------------------------------------------------------------------------------------------------------

void TransportBar::chooseMidiFile()
{
    chooser_ = std::make_unique<juce::FileChooser>("Pick a MIDI file to loop", juce::File(), "*.mid;*.midi");
    chooser_->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                          [this](const juce::FileChooser& chooser) {
                              if (const juce::File file = chooser.getResult(); file != juce::File())
                                  loadMidiFile(file);
                          });
}

void TransportBar::loadMidiFile(const juce::File& file)
{
    juce::String reason;
    std::optional<MidiFileLoop> loop;
    if (auto stream = file.createInputStream())
        loop = readMidiFileLoop(*stream, reason);
    else
        reason = "it can't be opened";
    if (loop && !processor_.loadCustomLoop(loop->events, loop->lengthBeats, file.getFileNameWithoutExtension())) {
        loop.reset();
        reason = "it can't be looped";
    }
    fileError_ = loop ? juce::String() : "Could not load " + file.getFileName() + ": " + reason;
    if (!loop)
        return;
    processor_.pickLoopPattern(drum::kCustomLoopPattern);
    // The notes already stand where the file has them, so swing would only add to it.
    const auto set = [this](const char* id, double value) {
        auto* parameter = processor_.parameters().getParameter(id);
        parameter->setValueNotifyingHost(parameter->convertTo0to1(float(value)));
    };
    if (loop->bpm > 0.0)
        set(P::kLoopBpmId, loop->bpm);
    set(P::kLoopSwingId, 0.0);
    refresh();
}

juce::StringArray TransportBar::errors() const
{
    juce::StringArray errors;
    if (fileError_.isNotEmpty())
        errors.add(fileError_);
    if (keepBusyError_.isNotEmpty())
        errors.add("GPU keep-busy: " + keepBusyError_);
    return errors;
}

// ---- Layout ------------------------------------------------------------------------------------------------------------------------

void TransportBar::paint(juce::Graphics& g)
{
    drawPanelCard(g, getLocalBounds());
}

void TransportBar::resized()
{
    constexpr int gap = 12;
    auto area = getLocalBounds().reduced(10, 0);
    const int spare = std::max(0, area.getHeight() - 2 * kCaptionedHeight) / 3;
    area.removeFromTop(spare);
    auto loop = area.removeFromTop(kCaptionedHeight);
    area.removeFromTop(spare);
    auto kit = area.removeFromTop(kCaptionedHeight);

    // A button without a name above it stands beside the controls, not their names.
    const auto place = [](juce::Rectangle<int>& row, juce::Component& child, int width, bool hasCaption = true) {
        auto cell = row.removeFromLeft(width);
        row.removeFromLeft(gap);
        child.setBounds(hasCaption ? cell : cell.withTrimmedTop(kCaptionHeight));
    };
    // The menus and buttons grow a little with the window, and the sliders share the rest.
    const int width = area.getWidth();
    auto playCell = loop.removeFromLeft(80);
    loop.removeFromLeft(gap);
    play_.setBounds(playCell.reduced(0, 3));
    place(loop, patternBox_, width / 4);
    place(loop, load_, 90, false);
    const int loopSlider = (loop.getWidth() - gap) / 2;
    place(loop, bpm_, loopSlider);
    swing_.setBounds(loop);

    keepBusy_.setBounds(kit.removeFromRight(112).withTrimmedTop(kCaptionHeight));
    kit.removeFromRight(gap);
    dispatchBox_.setBounds(kit.removeFromRight(210));
    kit.removeFromRight(gap);
    noPedal_.setBounds(kit.removeFromRight(74).withTrimmedTop(kCaptionHeight));
    kit.removeFromRight(gap);
    const int kitSlider = (kit.getWidth() - 2 * gap) / 3;
    place(kit, masterGain_, kitSlider);
    place(kit, velocity_, kitSlider);
    pedal_.setBounds(kit);
}

} // namespace ui
