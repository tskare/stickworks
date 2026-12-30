#pragma once

// .drumkit XML serialization for a full kit setup (slots, per-model modifiers by name/unit, and parameters).
// Modifiers are stored both as normalized PARAMs (for exact round-trip) and as named MOD elements (for forward
// compatibility if a Model reorders or rescales its modifiers).

#include "KitLayout.h"

#include <juce_audio_processors/juce_audio_processors.h>

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

struct KitSetup {
    struct Mod {
        int index = 0;  // of the parameter that has it too: slotModId(slot, index)
        std::string id;
        float value = 0.0f;  // in its own unit; a Choice by its index
    };
    struct Slot {
        std::string modelId{drum::ModelRegistry::kEmptyId};
        int midiNote = -1;  // the user's own, or -1
        // One that the Model has and this doesn't list is new since, and goes to its default. None at all: the kit was
        // saved without the Model, and the parameters are all there is.
        std::vector<Mod> mods;
    };
    std::array<Slot, std::size_t(drum::kTotalKitSlots)> slots;
    std::map<juce::String, float> parameters;  // all but "loopPlaying", by id, in their own units
};

namespace KitFile {

inline constexpr int kVersion = 1;
inline constexpr const char* kExtension = ".drumkit";
// A kit file has some 26 kB. Anything longer than this isn't one, and isn't even opened. (How deep its elements nest is
// up to JUCE's parser, which has a limit of its own.)
inline constexpr std::size_t kMaxBytes = 1 << 20;

juce::String write(const KitSetup& setup);

// Everything in the file is checked before anything is made of it: nothing if it isn't a kit, is damaged or incomplete,
// or comes from a newer app, with the reason in `error` ("it is cut short or damaged"). A parameter that it doesn't have,
// or has without a value, is at its default. The Models aren't looked for: a kit may name one that this build lacks.
std::optional<KitSetup> read(const juce::MemoryBlock& file, const juce::AudioProcessorValueTreeState& state,
                             juce::String& error);

} // namespace KitFile
