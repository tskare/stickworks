#pragma once

// Stereo kit mix bus: overhead spaced pair, RoomReverb, glue compressor + soft saturation, and dry bypass.
// Zero latency, block-size and sample-rate invariant; sleeps when silent. Only prepare() allocates.

#include "Excitation.h"
#include "LinearRamp.h"
#include "RoomReverb.h"

#include <array>
#include <cstddef>
#include <vector>

namespace drum {

struct MixBusParams {
    float overheadLevel = 0.0f;
    float roomLevel = 0.0f;
    float roomSize = 0.5f;
    float busCompAmount = 0.0f;
    bool dryBypass = false;
};

inline constexpr MixBusParams kDefaultMixBus{
    .overheadLevel = 0.35f, .roomLevel = 0.25f, .roomSize = 0.55f, .busCompAmount = 0.35f, .dryBypass = false};

struct MicPath {
    double seconds = 0.0;
    double gain = 0.0;
    double highGain = 1.0;
};
struct OverheadPaths {
    MicPath left, right;
};
OverheadPaths overheadPaths(int slotIndex) noexcept;

class KitMixBus {
public:
    static constexpr double kSmoothing = 0.008;  // seconds

    void prepare(double sampleRate, int maxBlockSize);

    void beginBlock(const MixBusParams& params, bool first) noexcept;
    void addSlot(std::size_t slot, const float* mono, int numSamples, float gainFrom, float gainTo) noexcept;
    void process(float* left, float* right, int numSamples) noexcept;

    bool asleep() const noexcept { return asleep_; }

private:
    static constexpr int kTaps = 16;  // of the fractional delays
    using Stereo = std::array<std::vector<float>, 2>;

    // A slot's delay to a mic: whole samples, and a filter for the rest, already times the path's gain.
    struct Path {
        int delay = 0;
        std::array<float, kTaps> taps{};
        float highs = 1.0f, lows = 0.0f;  // how much goes past the low-pass, and through it
    };

    void renderOverheads(int numSamples) noexcept;
    void compress(int numSamples) noexcept;
    void forget(bool midSound) noexcept;

    bool ready_ = false;
    int maxBlockSize_ = 0;
    int history_ = 0;  // how far a sample reaches into the blocks to come: the longest delay

    LinearRamp overhead_, room_, comp_, wet_;  // the levels; wet_: 0 = bypassed

    std::vector<std::array<Path, 2>> paths_;
    // What arrives at each mic, from this block's first sample on: all of it, and the part that passes the low-pass.
    Stereo arriving_, arrivingLow_;
    std::array<excitation::Biquad, 2> airLoss_, overheadHighPass_;
    std::vector<float> gained_, delayed_;

    RoomReverb reverb_;
    bool roomOn_ = false;

    // The compressor's gain reduction in dB: as it is now, and its slow average.
    bool compOn_ = false;
    float reduction_ = 0.0f, average_ = 0.0f;
    float attack_ = 0.0f, release_ = 0.0f, averaging_ = 0.0f;

    Stereo overheadOut_, roomOut_, mix_;
    std::vector<float> ramp_;

    bool fed_ = false;     // a slot sounded in this block
    bool asleep_ = true;
    int quiet_ = 0;        // samples since anything was heard or played
    int sleepAfter_ = 0;
};

} // namespace drum
