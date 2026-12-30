#pragma once

// The top of the window. First the loop player: play and stop, the pattern, a MIDI file, tempo and swing. Then what
// belongs to the whole kit: the master gain, the Strike Velocity of the buttons and pads, the hi-hat's pedal, and how
// the audio is dispatched.

#include "PluginProcessor.h"
#include "Widgets.h"

#include <atomic>
#include <memory>

namespace ui {

class TransportBar final : public juce::Component {
public:
    explicit TransportBar(StickworksProcessor&);

    // Makes a MIDI file the custom pattern, and picks it, at the file's own tempo and without swing. If it can't, the
    // pattern stays, and errors() has the reason.
    void loadMidiFile(const juce::File&);
    juce::StringArray errors() const;  // for the status line

    void refresh();  // everything here that may have moved without its widget: the pattern, the pedal, the dispatch

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    void showPattern();
    void showPedal();
    void showDispatch();
    void chooseMidiFile();

    StickworksProcessor& processor_;
    const std::atomic<float>& pattern_;
    const std::atomic<float>& playing_;

    juce::TextButton play_{"Play"};
    CaptionedBox patternBox_{"Pattern"};  // item 1 + i is pattern i; the last one is the custom one
    juce::TextButton load_{"Load .mid..."};
    CaptionedSlider bpm_{"BPM"};
    CaptionedSlider swing_{"Swing"};
    CaptionedSlider masterGain_{"Master Gain"};
    CaptionedSlider velocity_{"Strike Velocity"};
    CaptionedSlider pedal_{"Hi-Hat Pedal"};  // not attached: it shows where the pedal is, whoever moved it
    juce::TextButton noPedal_{"No Pedal"};
    CaptionedBox dispatchBox_{"Dispatch"};  // item 1 is Step 1; item 1 + K is Step 2 at K blocks
    juce::ToggleButton keepBusy_{"GPU keep-busy"};

    int shownPattern_ = -1;
    bool hasPedal_ = false;
    StickworksProcessor::Dispatch shownDispatch_{0, 0};  // none yet
    double shownSampleRate_ = -1.0;  // that the dispatch box's times are for
    int shownBlockSize_ = -1;
    juce::String keepBusyError_;
    juce::String fileError_;
    std::unique_ptr<juce::FileChooser> chooser_;

    // After the widgets, so that these go first.
    std::unique_ptr<ButtonAttachment> playAttachment_;
    std::unique_ptr<SliderAttachment> bpmAttachment_, swingAttachment_, gainAttachment_, velocityAttachment_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(TransportBar)
};

} // namespace ui
