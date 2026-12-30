#pragma once

// drum_lab groove: the whole kit played into memory, as the Standalone plays it (src/PluginProcessor.h) in dispatch
// Step 1. The slots render and mix in the app's own KitMixer, the loops come from its own MidiLoopPlayer and route
// through its own note map, and its own output stage (OutputStage.h) ends the chain. What the processor does around
// those is repeated here, because it lives among JUCE's parameters and MIDI buffers: which pedal moves reach the hi-hat,
// and how a parameter's value is rounded. dispatch_test ("groove") plays both and compares them bit for bit. Zero JUCE.

#include "DrumModel.h"
#include "KitLayout.h"
#include "KitMixer.h"
#include "KitPresets.h"
#include "MidiLoopPlayer.h"
#include "ModelRegistry.h"
#include "OutputStage.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace drum::lab {

// ---- The app's parameters ----------------------------------------------------------------------------------------------

// One of the app's float parameters: its range, and the value it holds after being set. JUCE keeps a parameter as a
// float from 0 to 1, so a value comes back rounded: a tempo of 98 may be 98.0000076, and an event a sample later for it.
struct AppRange {
    float lo = 0.0f, hi = 1.0f;
    float centre = 0.0f;  // the value at 0.5; 0: a linear range
    float stored(float value) const;
};
// As createParameterLayout() (src/PluginProcessor.cpp) has them.
inline constexpr AppRange kUnitRange{0.0f, 1.0f}, kSlotGainRange{0.0f, 2.0f}, kPanRange{-1.0f, 1.0f},
    kTuneRange{-12.0f, 12.0f}, kDecayRange{0.25f, 4.0f, 1.0f},
    kBpmRange{float(MidiLoopPlayer::kMinBpm), float(MidiLoopPlayer::kMaxBpm)};

// A parameter of the whole kit, by the id it has in the app. (hatPedal isn't here: a score moves the pedal.)
struct KitParameter {
    const char* id;
    float KitBlockSnapshot::* value;
    const char* meaning;
};
inline constexpr KitParameter kKitParameters[] = {
    {"masterGain", &KitBlockSnapshot::masterGain, "the output level, in dB: up to 0, -12 by default"},
    {"overheadLevel", &KitBlockSnapshot::overheadLevel, "0 to 1"},
    {"roomLevel", &KitBlockSnapshot::roomLevel, "0 to 1"},
    {"roomSize", &KitBlockSnapshot::roomSize, "0 to 1"},
    {"busCompAmount", &KitBlockSnapshot::busCompAmount, "0 to 1"},
    {"sympatheticBleed", &KitBlockSnapshot::sympatheticBleed, "0 to 1"},
};

// ---- The kit -----------------------------------------------------------------------------------------------------------

// The sample that the loop player's beat `beats` falls on, `beats` after its start: where a bar ends, and the next one's
// first event is.
std::int64_t sampleOfBeat(double beats, float bpm, double sampleRate);

struct TimedKitEvent {
    std::int64_t sample = 0;  // from the start
    KitEvent event;           // its own sampleOffset is unused
};

struct KitTake {
    std::vector<float> left, right;
    OutputFaults output;                 // the output stage's: samples mended or limited
    std::uint64_t sanitized = 0;         // the Models' NaN and Inf samples
    std::uint64_t droppedEvents = 0;     // more than a block can take
    std::array<int, std::size_t(kTotalKitSlots)> strikes{};
    std::array<float, std::size_t(kTotalKitSlots)> peak{};  // as KitMixer::slotPeak() has it: before the master gain
};

class OfflineKit {
public:
    // Every slot empty, every parameter at the app's default.
    OfflineKit(double sampleRate, int blockSize);

    // Gives the slot this Model at its default sound, built from `data` instead of its own Drum data if there is any.
    // "none" empties the slot. False, changing nothing, with the reason in *errorOut.
    bool setModel(int slotIndex, std::string_view modelId, std::string* errorOut,
                  std::shared_ptr<const DrumData> data = nullptr);
    bool setDefaultKit(std::string* errorOut);
    bool setPreset(const KitPreset& preset, std::string* errorOut);
    const DrumModel* model(int slotIndex) const { return models_[std::size_t(slotIndex)].get(); }
    const std::string& modelId(int slotIndex) const { return ids_[std::size_t(slotIndex)]; }

    // The parameters, constant for the whole take. Values are the caller's to round (AppRange::stored()).
    KitBlockSnapshot& snapshot() { return snapshot_; }
    SlotBlockParams& slot(int slotIndex) { return snapshot_.slots[std::size_t(slotIndex)]; }

    // A built-in pattern from its top, for `loopSamples` (sampleOfBeat()), and then `tailSamples` of what goes on ringing.
    // No event starts at loopSamples or later. The player itself stops with the first block that starts there or later, as it does when
    // the app's user stops it.
    KitTake playLoop(int patternIndex, float bpm, float swing, std::int64_t loopSamples, std::int64_t tailSamples);
    // These events, in order of time.
    KitTake playEvents(std::span<const TimedKitEvent> events, std::int64_t totalSamples);

private:
    void start();
    bool addEvent(int slotIndex, const ModelEvent& event, KitTake& take);  // false, and counted, if there is no room
    void movePedal(int sampleOffset, float openness, KitTake& take);
    void renderBlock(KitTake& take);  // this block's events_, appended to the take

    double sampleRate_;
    int blockSize_;
    std::array<std::unique_ptr<DrumModel>, std::size_t(kTotalKitSlots)> models_;
    std::array<std::string, std::size_t(kTotalKitSlots)> ids_;
    KitBlockSnapshot snapshot_;
    KitMixer mixer_;
    std::vector<KitEvent> events_;
    std::vector<float> left_, right_;
    float pedal_ = -1.0f;  // where the hi-hat's pedal is; below 0: there is none
};

} // namespace drum::lab
