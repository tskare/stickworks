#pragma once

// Offline-fitted Drum data (Mode tables, Wash tables, Excitation, and Bloom laws), compiled into the app
// from assets/mode_tables/<drum>/ by tools/drum_data_gen.

#include <array>
#include <cstddef>
#include <span>

namespace drum {

// x(t) = level * exp(-decay * t) * cos(2 pi freq t + phase) after a full-strength Strike (A = 1, untilted).
// Levels are pre-scaled by DrumData::levelScale.
struct ModeRow {
    double freqHz;
    double decayPerSecond;
    double level;
    double phaseRad;
};

inline constexpr std::size_t kMaxPairs = 8;
inline constexpr std::size_t kMaxTickBands = 8;

// Excitation laws parameterized by Strike strength A (drum.toml [excitation], [wash]).
struct ExcitationLaws {
    double darkDbMax;          // max attenuation (dB) above darkAboveHz
    double darkAboveHz;
    double darkA0;             // strength threshold below which no darkening applies
    double washCrossoverLoHz;  // raised-cosine crossover [lo, hi] for low-band wash weight w_lo(f)
    double washCrossoverHiHz;
    double washR1Db;
    double washGamma;
    double washSatA;
    std::size_t pairCount;
    std::array<double, kMaxPairs> pairingStrength;
    std::array<double, kMaxPairs> pairingLayer;
    double velocityLayerLo;
    double velocityLayerHi;
};

struct TickLaws {
    double lengthMs;
    double decayMs;
    std::size_t bandCount;
    std::array<double, kMaxTickBands + 1> bandEdgesHz;
    std::array<double, kMaxTickBands> bandDb;
    std::array<double, kMaxPairs> levelDb;  // aligned with ExcitationLaws::pairingStrength
};

inline constexpr std::size_t kMaxSpotPoints = 8;

// Strike-spot spectral adjustments relative to Articulation::Default (drum.toml [spot.*]).
// pointCount == 0 means the spot falls back to Default.
struct SpotLaw {
    std::size_t pointCount = 0;
    std::array<double, kMaxSpotPoints> hz{};  // piecewise-linear dB over log frequency (flat past ends)
    std::array<double, kMaxSpotPoints> db{};
    double washDb = 0.0;
    double tickDb = 0.0;
    std::array<double, kMaxTickBands> tickBandDb{};  // replaces TickLaws::bandDb
};

inline constexpr std::size_t kBloomStages = 4;  // stages 2-5; index s corresponds to stage s + 2

// Bloom cascade parameters (drum.toml [bloom]).
struct BloomLaws {
    double gammaMax;                    // max drain rate (1/s)
    double eHalf;                       // half-max Stage 1 energy (relative to A = 1 Strike start)
    double hillP;
    std::array<double, 4> drainBandHz;  // raised-cosine drain edges: [0, rise-end, fall-start, 0]
    double tauBathS;
    double tauStageS;
    std::array<double, kBloomStages + 1> octaveEdgesHz;
    std::array<double, kBloomStages> stageM;
    double stageKnee;
    std::array<double, kBloomStages> stageGain;
    double noiseBwHz;
    double driveCompress;               // [0, 1] spreads drive across each stage's modes
    double fillGain;
    double fillQ;
    double fillCap;
};

struct DrumData {
    const char* name;
    std::span<const ModeRow> modes;  // main Mode table (below cut + missed lines)
    std::span<const ModeRow> wash;   // Wash table matched to main 250 Hz - 1 kHz energy
    std::span<const ModeRow> bell;   // bell-only modes (Articulation::Bell)
    ExcitationLaws excitation;
    TickLaws tick;
    BloomLaws bloom;
    SpotLaw bowSpot, bellSpot, edgeSpot;
    double peakTargetDbfs;  // target peak at 48 kHz for full-velocity Strike (no tick/Bloom)
    double levelScale;      // scale factor applied to all mode levels to reach peakTargetDbfs
};

namespace drums {
const DrumData& crash_cc0();
const DrumData& crash_dark_cc0();
const DrumData& ride20();
const DrumData& flat_ride_cc0();
} // namespace drums

} // namespace drum
