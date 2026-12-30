#pragma once

// Parses drum.toml + CSV mode tables from assets/mode_tables/<drum>/ (shared by build-time
// drum_data_gen, drum_lab --drum-data, and Standalone Reload TOML). Performs file I/O and a 0.5 s
// peak-normalization render; never call on the audio thread.

#include "DrumData.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace drum {

// Owns the backing buffers referenced by view(); non-copyable and non-movable.
class LoadedDrumData {
public:
    const DrumData& view() const { return data_; }

    struct Report {
        std::size_t fittedModes = 0;
        std::size_t missedLines = 0;
        double tableCutDb = 0.0;
        double rawMainEnergy = 0.0;
        double washMatch = 0.0;
        double peakBeforeScale = 0.0;
    };
    const Report& report() const { return report_; }

    LoadedDrumData(const LoadedDrumData&) = delete;
    LoadedDrumData& operator=(const LoadedDrumData&) = delete;

    explicit LoadedDrumData(const std::string& directory);  // throws std::runtime_error

private:
    std::string name_;
    std::vector<ModeRow> modes_, wash_, bell_;
    DrumData data_{};
    Report report_;
};

// Loads drum.toml + CSVs from `directory`. Returns nullptr and populates *errorOut on error.
std::shared_ptr<const LoadedDrumData> loadDrumData(const std::string& directory, std::string* errorOut = nullptr);

// Aliasing shared_ptr to the DrumData view that keeps `loaded` alive.
std::shared_ptr<const DrumData> drumDataOf(std::shared_ptr<const LoadedDrumData> loaded);

// Reads a mode-table CSV (# comments, named header columns freq_hz/decay_per_s/level/phase_rad).
std::vector<ModeRow> readModeTable(const std::string& path);

} // namespace drum
