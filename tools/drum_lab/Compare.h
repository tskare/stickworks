#pragma once

// drum_lab compare: measures one Strike in each of two sounds, a render and a reference, and says how they differ.
// Zero JUCE.
//
// Alignment. Time runs from each sound's own onset, the first sample above 5% (-26 dB) of the peak of the 0.4 s after
// it (test::onsetFrom()). The first onset counts, from `renderAt` or `referenceAt` on. A jump of 10 dB within 5 ms over
// everything in the 50 ms before it, to within 30 dB of the sound's loudest 5 ms, is taken for the next Strike, and
// both sounds are measured only up to the earliest such jump, to the end of the shorter one, or for 3 s.
//
// Rates, channels, levels. Each sound is analysed at its own sample rate, so nothing is resampled: windows are in
// seconds and bands in Hz, and a band that either rate can't hold is not given. Energies are means over the channels, so
// a mono sound and the same sound in both channels of a stereo file measure alike, and nothing cancels as it would in a
// mix to mono. The energies in windows and bands are relative to each sound's own total, so a difference in level alone
// shows in the peak and the RMS and nowhere else.

#include "TestAudioUtils.h"

#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace drum::lab {

struct CompareOptions {
    double renderAt = 0.0;     // where to start looking for the Strike, in seconds
    double referenceAt = 0.0;
    double seconds = 0.0;      // how much to measure from the onset; 0: up to 3 s, and no further than the next Strike
};

// What the comparison found out about one of the sounds.
struct SoundInfo {
    double sampleRate = 0.0;
    int channels = 0;
    double seconds = 0.0;
    double onset = 0.0;                 // in seconds from the file's start
    std::optional<double> nextStrike;   // likewise
    bool clipped = false;               // it reaches full scale for two samples on end, so its peak says little
    std::optional<double> noiseDbfs;    // the noise floor, if the sound ends in one or has 50 ms of it before the onset
};

struct CompareRow {
    enum class Kind { Level, Window, Band, Hz, Ms };
    std::string name;
    Kind kind = Kind::Level;
    std::optional<double> render, reference;  // nothing: can't be measured there
    bool noisy = false;                       // within 6 dB of a sound's noise floor
    std::optional<double> difference() const
    {
        return render && reference ? std::optional<double>(*render - *reference) : std::nullopt;
    }
};

struct Comparison {
    SoundInfo render, reference;
    double seconds = 0.0;                  // measured from each onset
    bool cutByNextStrike = false;
    std::vector<CompareRow> rows;
    std::optional<double> meanWindowMiss;  // mean |difference| in dB over the time windows, without the noisy ones
    std::optional<double> meanBandMiss;    // and over the bands
};

// Nothing on failure (silence, or nothing left to measure), with the reason in *errorOut.
std::optional<Comparison> compareSounds(const test::Wav& render, const test::Wav& reference,
                                        const CompareOptions& options, std::string* errorOut);

// As a Markdown table, with what was measured above it. The names are the files'.
void printComparison(const Comparison& comparison, const std::string& renderName, const std::string& referenceName, FILE* out);

} // namespace drum::lab
