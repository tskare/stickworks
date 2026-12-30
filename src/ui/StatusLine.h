#pragma once

// The bottom of the window: how the audio runs, its fault counters (PROJECT_SPEC.md §3 rule 7), and what went wrong.

#include "PluginProcessor.h"
#include "Widgets.h"

namespace ui {

// "2 blocks, 21.3 ms", or without the time while the device's block size isn't known.
juce::String latencyText(int blocks, const StickworksProcessor::Status&);

class StatusLine final : public juce::Component, public juce::SettableTooltipClient {
public:
    explicit StatusLine(StickworksProcessor&);
    // `overruns`: callbacks that took longer than their block, or -1 where that isn't known. `otherErrors`: what the
    // rest of the window has to report. The slots' and the dispatch's errors are added here.
    void refresh(const StickworksProcessor::Status&, int overruns, const juce::StringArray& otherErrors, bool limiting);
    void paint(juce::Graphics&) override;
    void resized() override;

private:
    StickworksProcessor& processor_;
    juce::Colour health_ = kMutedTextColour;
    juce::Rectangle<int> dot_;
    juce::Label device_;
    juce::Label counters_;
    juce::Label errors_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(StatusLine)
};

} // namespace ui
