#include "StatusLine.h"

namespace ui {

juce::String latencyText(int blocks, const StickworksProcessor::Status& s)
{
    juce::String text = juce::String(blocks) + (blocks == 1 ? " block" : " blocks");
    if (s.sampleRate > 0.0 && s.blockSize > 0)
        text << ", " << juce::String(1000.0 * blocks * s.blockSize / s.sampleRate, 1) << " ms";
    return text;
}

StatusLine::StatusLine(StickworksProcessor& processor) : processor_(processor)
{
    setUpText(device_);
    setUpText(counters_, 12.0f, kDimTextColour);
    setUpText(errors_, 13.0f, kErrorColour);
    device_.setComponentID("status_device");
    counters_.setComponentID("status_counters");
    errors_.setComponentID("status_errors");
    for (juce::Label* label : {&device_, &counters_, &errors_})
        addAndMakeVisible(label);
}

void StatusLine::refresh(const StickworksProcessor::Status& s, int overruns, const juce::StringArray& otherErrors, bool limiting)
{
    const auto count = [](std::uint64_t n) { return juce::String(juce::int64(n)); };
    constexpr const char* gap = "    ";

    juce::String device = "No audio device is running";
    if (s.sampleRate > 0.0) {
        device = juce::String(s.sampleRate, 0) + " Hz" + gap + juce::String(s.blockSize) + "-sample blocks" + gap;
        if (s.dispatch.step == 2)
            device << "Step 2: " << latencyText(s.dispatch.latencyBlocks, s) << " added"
                   << (s.inWorkgroup ? "" : " (worker not in the device's workgroup)");
        else
            device << "Step 1: on the audio thread";
    }
    int cpu = 0, gpu = 0;
    for (int slot = 0; slot < drum::kTotalKitSlots; ++slot)
        if (const auto* model = findModel(processor_.activeModelId(slot)))
            ++(model->usesGpu ? gpu : cpu);
    device << gap << "GPU: " << gpu << juce::String::fromUTF8(" · CPU: ") << cpu;
    device_.setText(device, juce::dontSendNotification);

    juce::String counters;
    counters << "NaN/Inf fixed: " << count(s.sanitized) << gap << "Limited: " << count(s.limited) << gap
             << "Callback overruns: " << (overruns >= 0 ? juce::String(overruns) : juce::String("n/a")) << gap
             << "Late blocks: " << count(s.lateBlocks) << gap << "Size mismatches: " << count(s.sizeMismatches) << gap
             << "Dropped events: " << count(s.droppedEvents) << ", requests: " << count(s.droppedRequests);
    counters_.setText(counters, juce::dontSendNotification);

    juce::StringArray errors(otherErrors);
    if (!s.dispatchError.empty())
        errors.add("Dispatch: " + juce::String(s.dispatchError));
    if (s.failedGpuBlocks > 0)
        errors.add("The GPU failed: its slots were silent for " + count(s.failedGpuBlocks) +
                   (s.failedGpuBlocks == 1 ? " block" : " blocks"));
    for (int slot = 0; slot < drum::kTotalKitSlots; ++slot)
        if (const std::string& error = processor_.modelError(slot); !error.empty())
            errors.add(slotTitle(slot) + ": " + juce::String(error));
    // One line has room for one error, without the list of ids that the registry's come with. The tooltip has it all.
    juce::String text = errors[0].upToFirstOccurrenceOf(" (available:", false, false);
    if (errors.size() > 1)
        text << " (and " << errors.size() - 1 << " more)";
    errors_.setText(text, juce::dontSendNotification);
    if (const juce::String all = errors.joinIntoString("\n"); all != getTooltip())
        setTooltip(all);
    auto health = s.sampleRate > 0.0 ? kOkColour : kMutedTextColour;
    if (limiting || (s.dispatch.step == 2 && !s.inWorkgroup))
        health = kWarnColour;
    if (!errors.isEmpty() || overruns > 0 || s.lateBlocks > 0 || s.sanitized > 0 || s.sizeMismatches > 0)
        health = kErrorColour;
    if (health != health_) {
        health_ = health;
        repaint(dot_);
    }
}

void StatusLine::paint(juce::Graphics& g)
{
    drawPanelCard(g, getLocalBounds());
    g.setColour(health_);
    g.fillEllipse(dot_.toFloat());
}

void StatusLine::resized()
{
    auto area = getLocalBounds().reduced(9, 2);
    const int line = area.getHeight() / 3;
    auto first = area.removeFromTop(line);
    const auto mark = first.removeFromLeft(14);
    dot_ = juce::Rectangle<int>(7, 7).withCentre(mark.getCentre());
    device_.setBounds(first);
    counters_.setBounds(area.removeFromTop(line).withTrimmedLeft(14));
    errors_.setBounds(area.withTrimmedLeft(14));
}

} // namespace ui
