#pragma once

// Offline-fitted hi-hat Drum data, generated from assets/mode_tables/<hat>/ by tools/hihat_data_gen.

#include "DrumData.h"  // ModeRow

#include <array>
#include <cstddef>
#include <span>

namespace drum::hihat {

// Band laws interpolate linearly over log frequency across these centers (flat past ends).
inline constexpr std::size_t kBands = 6;
inline constexpr std::array<double, kBands> kBandHz{354.0, 707.0, 1414.0, 2828.0, 5657.0, 11314.0};
using Bands = std::array<double, kBands>;

inline constexpr std::size_t kNoiseBands = 4;
using NoiseLaw = std::array<double, kNoiseBands>;

// X-macro lists matching hihat.toml keys (shared by hihat_data_gen and hihat_lab).
#define DRUM_HIHAT_SCALAR_LAWS(X)                                                                                      \
    X(outputDb)                                                                                                        \
    X(strengthExponent)                                                                                                \
    X(closedExponent)                                                                                                  \
    X(tickExponent)                                                                                                    \
    X(sizzleExponent)                                                                                                  \
    X(bathMs)                                                                                                          \
    X(stageMs)                                                                                                         \
    X(strikeJitter)                                                                                                    \
    X(bottomLeakOpen)                                                                                                  \
    X(bottomLeakClosed)                                                                                                \
    X(proxRate)                                                                                                        \
    X(clampLoose)                                                                                                      \
    X(clampTight)                                                                                                      \
    X(clampLoosen)                                                                                                     \
    X(pressTightness)                                                                                                  \
    X(dualTableDb)                                                                                                     \
    X(microClamp)                                                                                                      \
    X(microLoosen)                                                                                                     \
    X(microStick)                                                                                                      \
    X(microSlip)                                                                                                       \
    X(microReleaseMs)                                                                                                  \
    X(modalSizzle)                                                                                                     \
    X(tickTipMs)                                                                                                       \
    X(tickShankMs)                                                                                                     \
    X(chickLevel)                                                                                                      \
    X(barkReach)                                                                                                       \
    X(thudLevel)                                                                                                       \
    X(airLevel)

#define DRUM_HIHAT_BAND_LAWS(X)                                                                                        \
    X(openStrikeDb)                                                                                                    \
    X(modalStrikeDb)                                                                                                   \
    X(dualStrikeDb)                                                                                                    \
    X(microStrikeDb)                                                                                                   \
    X(shankDb)                                                                                                         \
    X(bellDb)                                                                                                          \
    X(modalClampShape)                                                                                                 \
    X(microClampShape)                                                                                                 \
    X(tightClampShape)                                                                                                 \
    X(impactDb)

#define DRUM_HIHAT_NOISE_LAWS(X)                                                                                       \
    X(bloomDb)                                                                                                         \
    X(sizzleDb)                                                                                                        \
    X(frictionDb)                                                                                                      \
    X(bloomFillDb)                                                                                                     \
    X(sizzleFillDb)                                                                                                    \
    X(frictionFillDb)                                                                                                  \
    X(tickOpenDb)                                                                                                      \
    X(tickClosedDb)                                                                                                    \
    X(tickShankDb)

struct Laws {
#define X(name) double name = 0.0;
    DRUM_HIHAT_SCALAR_LAWS(X)
#undef X
#define X(name) Bands name{};
    DRUM_HIHAT_BAND_LAWS(X)
#undef X
#define X(name) NoiseLaw name{};
    DRUM_HIHAT_NOISE_LAWS(X)
#undef X
};

struct HiHatData {
    const char* name;
    // First kCoreModes rows of top/bottom are rim-contact core modes; scaled so top core has 0.5 * sum(level^2) = 1.
    std::span<const ModeRow> top;
    std::span<const ModeRow> bottom;
    std::span<const ModeRow> closed;  // DualTable strategy
    Laws laws;
};

inline constexpr std::size_t kCoreModes = 24;

const HiHatData& hihat14();

} // namespace drum::hihat
