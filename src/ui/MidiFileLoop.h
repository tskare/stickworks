#pragma once

// Reads a MIDI file into a pattern for the loop player (drum::MidiLoopPlayer).

#include "MidiLoopPlayer.h"

#include <juce_audio_basics/juce_audio_basics.h>

#include <optional>
#include <vector>

namespace ui {

struct MidiFileLoop {
    std::vector<drum::LoopEvent> events;
    double lengthBeats = 0.0;  // whole bars
    double bpm = 0.0;          // the file's first tempo; 0 if it has none
};

// The notes of channel 10, General MIDI's drums, or of every channel if that has none, with the hi-hat pedal's CC4.
// The loop is as long as the file, rounded to its bars (of 4/4, unless it says otherwise). Nothing, with the reason in
// `error`, if there is no such pattern in the file.
std::optional<MidiFileLoop> readMidiFileLoop(juce::InputStream&, juce::String& error);

} // namespace ui
