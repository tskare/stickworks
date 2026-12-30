#pragma once

// Fixed 25-slot kit layout (10 shells, 1 hi-hat, 10 cymbals, 4 aux) and default GM MIDI routing.
// Slot counts, order, and IDs are permanent because DAW automation binds to them by name.

#include "DrumModel.h"
#include "ModelRegistry.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace drum {

inline constexpr int kNumShellSlots = 10;
inline constexpr int kNumHatSlots = 1;
inline constexpr int kNumCymbalSlots = 10;
inline constexpr int kNumAuxSlots = 4;
inline constexpr int kTotalKitSlots = kNumShellSlots + kNumHatSlots + kNumCymbalSlots + kNumAuxSlots;

inline constexpr int kFirstShellSlot = 0;
inline constexpr int kFirstHatSlot = kFirstShellSlot + kNumShellSlots;
inline constexpr int kFirstCymbalSlot = kFirstHatSlot + kNumHatSlots;
inline constexpr int kFirstAuxSlot = kFirstCymbalSlot + kNumCymbalSlots;

inline constexpr uint8_t kNoMidiNote = 0xff;

struct KitSlotDef {
    int index;
    const char* id;              // parameter ID prefix, e.g. "shell_0"
    const char* displayName;
    SlotCategory category;
    const char* defaultModelId;  // use defaultModelFor() in case the build omits it
    uint8_t defaultMidiNote;     // primary note; see routeMidiNote() for alternates
    float defaultPan;            // -1 = left, +1 = right
};

// Drummer's perspective panning (hi-hat left, ride/floor tom right).
inline constexpr std::array<KitSlotDef, std::size_t(kTotalKitSlots)> kKitSlots{{
    {0, "shell_0", "Kick", SlotCategory::Shell, "shell_kick", 36, 0.0f},
    {1, "shell_1", "Snare", SlotCategory::Shell, "shell_snare", 38, -0.1f},
    {2, "shell_2", "High Tom", SlotCategory::Shell, "shell_tom_hi", 48, -0.25f},
    {3, "shell_3", "Mid Tom", SlotCategory::Shell, "shell_tom_mid", 45, 0.15f},
    {4, "shell_4", "Floor Tom", SlotCategory::Shell, "shell_tom_floor", 43, 0.45f},
    {5, "shell_5", "Shell 6", SlotCategory::Shell, "none", kNoMidiNote, 0.0f},
    {6, "shell_6", "Shell 7", SlotCategory::Shell, "none", kNoMidiNote, 0.0f},
    {7, "shell_7", "Shell 8", SlotCategory::Shell, "none", kNoMidiNote, 0.0f},
    {8, "shell_8", "Shell 9", SlotCategory::Shell, "none", kNoMidiNote, 0.0f},
    {9, "shell_9", "Shell 10", SlotCategory::Shell, "none", kNoMidiNote, 0.0f},
    {10, "hat_0", "Hi-Hat", SlotCategory::HiHat, "hihat_modal", 42, -0.5f},
    {11, "cym_0", "Crash 1", SlotCategory::Cymbal, "modal_cymbal_cpu", 49, -0.4f},
    {12, "cym_1", "Ride", SlotCategory::Cymbal, "modal_ride_cpu", 51, 0.5f},
    {13, "cym_2", "Crash 2", SlotCategory::Cymbal, "modal_crash18_cpu", 57, 0.35f},
    {14, "cym_3", "Cymbal 4", SlotCategory::Cymbal, "none", 55, 0.0f},
    {15, "cym_4", "Cymbal 5", SlotCategory::Cymbal, "none", kNoMidiNote, 0.0f},
    {16, "cym_5", "Cymbal 6", SlotCategory::Cymbal, "none", kNoMidiNote, 0.0f},
    {17, "cym_6", "Cymbal 7", SlotCategory::Cymbal, "none", kNoMidiNote, 0.0f},
    {18, "cym_7", "Cymbal 8", SlotCategory::Cymbal, "none", kNoMidiNote, 0.0f},
    {19, "cym_8", "Cymbal 9", SlotCategory::Cymbal, "none", kNoMidiNote, 0.0f},
    {20, "cym_9", "Cymbal 10", SlotCategory::Cymbal, "none", kNoMidiNote, 0.0f},
    {21, "aux_0", "Cowbell", SlotCategory::Aux, "cowbell_modal", 56, 0.2f},
    {22, "aux_1", "Aux 2", SlotCategory::Aux, "none", kNoMidiNote, 0.0f},
    {23, "aux_2", "Aux 3", SlotCategory::Aux, "none", kNoMidiNote, 0.0f},
    {24, "aux_3", "Aux 4", SlotCategory::Aux, "none", kNoMidiNote, 0.0f},
}};

struct MidiRoute {
    int slotIndex = -1;
    Articulation articulation = Articulation::Default;
};

constexpr MidiRoute routeMidiNote(uint8_t note) noexcept
{
    constexpr int snare = kFirstShellSlot + 1;
    constexpr int hat = kFirstHatSlot;
    constexpr int ride = kFirstCymbalSlot + 1;
    switch (note) {
    case 35:
    case 36: return {kFirstShellSlot, Articulation::Default};
    case 37: return {snare, Articulation::CrossStick};
    case 38: return {snare, Articulation::Center};
    case 40: return {snare, Articulation::Rimshot};
    case 48:
    case 50: return {kFirstShellSlot + 2, Articulation::Default};
    case 45:
    case 47: return {kFirstShellSlot + 3, Articulation::Default};
    case 41:
    case 43: return {kFirstShellSlot + 4, Articulation::Default};
    case 42: return {hat, Articulation::Closed};
    case 44: return {hat, Articulation::PedalChick};
    case 46: return {hat, Articulation::Open};
    case 49: return {kFirstCymbalSlot, Articulation::Default};
    case 51: return {ride, Articulation::Bow};
    case 53: return {ride, Articulation::Bell};
    case 57: return {kFirstCymbalSlot + 2, Articulation::Default};
    case 55: return {kFirstCymbalSlot + 3, Articulation::Default};
    case 56: return {kFirstAuxSlot, Articulation::Default};
    default: return {};
    }
}

inline std::string_view defaultModelFor(const KitSlotDef& slot)
{
    return ModelRegistry::find(slot.defaultModelId) != nullptr ? std::string_view(slot.defaultModelId)
                                                               : ModelRegistry::kEmptyId;
}

namespace detail {
constexpr SlotCategory categoryForSlot(int index)
{
    if (index < kFirstHatSlot)
        return SlotCategory::Shell;
    if (index < kFirstCymbalSlot)
        return SlotCategory::HiHat;
    if (index < kFirstAuxSlot)
        return SlotCategory::Cymbal;
    return SlotCategory::Aux;
}

constexpr bool kitSlotsAreConsistent()
{
    for (int i = 0; i < kTotalKitSlots; ++i) {
        const KitSlotDef& slot = kKitSlots[std::size_t(i)];
        if (slot.index != i || slot.category != categoryForSlot(i) || !(slot.defaultPan >= -1.0f && slot.defaultPan <= 1.0f))
            return false;
        if (slot.defaultMidiNote != kNoMidiNote && routeMidiNote(slot.defaultMidiNote).slotIndex != i)
            return false;
    }
    return true;
}
} // namespace detail
static_assert(detail::kitSlotsAreConsistent(), "kKitSlots metadata is inconsistent");

} // namespace drum
