#pragma once

// Explicit Model registry (pure C++20; hides Metal types from hosts).

#include "DrumModel.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace drum {

struct DrumData;

enum class SlotCategory : uint8_t { Any, Shell, HiHat, Cymbal, Aux };

struct ModelInfo {
    std::string id;
    std::string displayName;
    bool usesGpu = false;
    SlotCategory category = SlotCategory::Any;
    std::string description;
    std::string drumData;  // assets/mode_tables/<drumData> folder if built from drum.toml, else empty
};

namespace ModelRegistry {

inline constexpr std::string_view kEmptyId = "none";
constexpr bool isEmptyId(std::string_view id) { return id.empty() || id == kEmptyId; }

std::span<const ModelInfo> list();
const ModelInfo* find(std::string_view id);

// Instantiates a Model off the audio thread (may initialize Metal for GPU models).
// Returns nullptr with *errorOut empty for kEmptyId, or *errorOut populated on error.
std::unique_ptr<DrumModel> create(std::string_view id, std::string* errorOut = nullptr);

// Instantiates a drum.toml-backed Model using `data` instead of the compiled-in DrumData.
std::unique_ptr<DrumModel> createWithDrumData(std::string_view id, std::shared_ptr<const DrumData> data,
                                              std::string* errorOut = nullptr);

// Opt-in GPU keep-busy filler (for bench --keep-busy). Off by default.
bool setKeepBusyEnabled(bool enabled, std::string* errorOut = nullptr);

} // namespace ModelRegistry
} // namespace drum
