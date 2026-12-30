#pragma once

// Built-in kit presets (zero JUCE; shared by Standalone and offline tools).
// Presets configure slot Models, slot gain/pan/tune/decay/mods (clearing mute/solo), and mix bus levels;
// they preserve player settings (MIDI notes, master gain, strike velocity, pedal, loop, dry bypass).

#include "DrumModel.h"
#include "KitLayout.h"

#include <optional>
#include <span>
#include <string>
#include <vector>

struct KitPresetMod {
    KitPresetMod(const char* modId, float physicalValue) : id(modId), value(physicalValue) {}
    KitPresetMod(const char* modId, double physicalValue) : KitPresetMod(modId, float(physicalValue)) {}
    KitPresetMod(const char* modId, const char* choiceName) : id(modId), choice(choiceName) {}

    // Normalized for the slot's parameter. Nothing if the spec is of another kind, lacks the choice, or has a range
    // that ends before the value.
    std::optional<float> toNorm(const drum::ParamSpec& spec) const;

    const char* id;
    float value = 0.0f;
    const char* choice = nullptr;  // instead of `value`, for a ParamKind::Choice
};

struct KitPresetSlot {
    const char* slotId;   // KitSlotDef::id
    const char* modelId;  // may name a Model this build doesn't have: the slot then stays empty, and says so
    float gain = 1.0f;    // linear
    std::optional<float> pan = {};  // the slot's default if empty
    float tune = 0.0f;    // semitones
    float decay = 1.0f;
    std::vector<KitPresetMod> mods = {};
};

// The mix bus's parameters (ticket 11), each 0 to 1. One that is empty goes to the parameter's own default.
struct KitPresetBus {
    std::optional<float> overheadLevel, roomLevel, roomSize, busCompAmount, sympatheticBleed;
};

struct KitPreset {
    const char* id;  // CLI-safe
    const char* name;
    const char* description;
    KitPresetBus bus;
    std::vector<KitPresetSlot> slots;
};

// In a fixed order: Acoustic Rock, Jazz Trio, Funk Studio, Physics Lab, and the kit that the app starts with.
std::span<const KitPreset> builtInKitPresets();

// The slot called `slotId`, or -1.
int findKitSlot(std::string_view slotId);

// Everything in the preset that this build can't take as it is written: unknown slots, Models and modifiers, values out
// of range, anything given twice. One line each; empty if there is nothing. Builds each Model, to ask for its specs.
std::vector<std::string> kitPresetProblems(const KitPreset& preset);
