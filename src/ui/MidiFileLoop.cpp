#include "MidiFileLoop.h"

#include "PluginProcessor.h"

#include <algorithm>
#include <cmath>

namespace ui {

std::optional<MidiFileLoop> readMidiFileLoop(juce::InputStream& stream, juce::String& error)
{
    juce::MidiFile file;
    if (!file.readFrom(stream)) {
        error = "it isn't a MIDI file";
        return std::nullopt;
    }
    if (file.getTimeFormat() <= 0) {
        error = "it counts time in SMPTE frames, not in beats";
        return std::nullopt;
    }
    const double ticksPerBeat = file.getTimeFormat();

    constexpr int kDrumChannel = 10;
    MidiFileLoop loop, others;  // the drum channel's events, and every channel's
    double lastNote = 0.0;
    for (int t = 0; t < file.getNumTracks(); ++t)
        for (const auto* held : *file.getTrack(t)) {
            const juce::MidiMessage& message = held->message;
            drum::LoopEvent event;
            event.beatOffset = std::max(0.0, message.getTimeStamp() / ticksPerBeat);
            if (message.isNoteOn()) {
                event.midiNote = std::uint8_t(message.getNoteNumber());
                event.velocity = message.getFloatVelocity();
            } else if (message.isControllerOfType(4)) {
                event.isCc4 = true;
                event.velocity = StickworksProcessor::opennessFromCc4(message.getControllerValue());
            } else {
                continue;
            }
            others.events.push_back(event);
            if (message.getChannel() == kDrumChannel)
                loop.events.push_back(event);
        }
    const auto isNote = [](const drum::LoopEvent& e) { return !e.isCc4; };
    if (std::none_of(loop.events.begin(), loop.events.end(), isNote))
        loop.events = std::move(others.events);
    if (std::none_of(loop.events.begin(), loop.events.end(), isNote)) {
        error = "it has no notes";
        return std::nullopt;
    }
    for (const drum::LoopEvent& event : loop.events)
        lastNote = std::max(lastNote, event.beatOffset);

    double barBeats = 4.0;
    juce::MidiMessageSequence signatures, tempos;
    file.findAllTimeSigEvents(signatures);
    if (signatures.getNumEvents() > 0) {
        int numerator = 4, denominator = 4;
        signatures.getEventPointer(0)->message.getTimeSignatureInfo(numerator, denominator);
        if (numerator > 0 && denominator > 0 && 4 * numerator >= denominator)  // at least a beat
            barBeats = 4.0 * numerator / denominator;
    }
    // Up to the end of the last event's bar, or to the end of the file: to the nearest bar, because a last note that is
    // let go late makes a file a little too long.
    const double bars = std::max(std::floor(lastNote / barBeats) + 1.0,
                                 std::round(file.getLastTimestamp() / ticksPerBeat / barBeats));
    loop.lengthBeats = bars * barBeats;

    file.findAllTempoEvents(tempos);
    if (tempos.getNumEvents() > 0)
        if (const double seconds = tempos.getEventPointer(0)->message.getTempoSecondsPerQuarterNote(); seconds > 0.0)
            loop.bpm = 60.0 / seconds;
    return loop;
}

} // namespace ui
