// 2D digital waveguide mesh membrane Model (32x32 grid via WaveguideMesh + SurfaceModel). Factory: createDwm2dModel().

#include "DrumModel.h"
#include "SurfaceModel.h"
#include "WaveguideMesh.h"

#include <array>
#include <cmath>
#include <memory>
#include <string>

namespace drum::models {
namespace {

struct Dwm2dSetup {
    using Solver = WaveguideMesh<float>;
    static constexpr double kLevel = 0.05;

    enum Mod : std::size_t { kPitch, kReflection, kRimDamping, kLowPass, kStrikeAt, kPickupAt, kHardness, kSecond };

    static std::span<const ParamSpec> specs()
    {
        static const std::array<ParamSpec, 8> list = {
            withDefault({.id = "pitch", .displayName = "Pitch", .minValue = 30.0f, .maxValue = 350.0f, .skewCentre = 120.0f,
                         .unit = "Hz", .tooltip = "The fundamental with a held rim. A free one sounds lower"},
                        110.0f),
            withDefault({.id = "rim_reflection", .displayName = "Rim Reflection", .minValue = -1.0f, .maxValue = 1.0f,
                         .skewCentre = 0.8f,
                         .tooltip = "-1: held, a drumhead. +1: free, a cymbal's edge. In between, held by a spring"},
                        -1.0f),
            withDefault({.id = "rim_damping", .displayName = "Rim Damping", .minValue = 0.0f, .maxValue = 1.0f,
                         .skewCentre = 0.1f, .tooltip = "What the rim swallows: 0 is nothing, 1 all that reaches it"},
                        0.005f),
            withDefault({.id = "mesh_lowpass", .displayName = "Mesh Low-pass", .minValue = 0.002f, .maxValue = 1.5f,
                         .skewCentre = 0.08f, .unit = "R^2/s",
                         .tooltip = "Loss that grows with frequency. It also hides the mesh's own coarse top end"},
                        0.1f),
            withDefault({.id = "strike_position", .displayName = "Strike Position", .minValue = 0.0f, .maxValue = 0.95f,
                         .unit = "R", .tooltip = "Where a Strike lands: 0 is the center, 1 the rim"},
                        0.3f),
            withDefault({.id = "pickup_position", .displayName = "Pickup Position", .minValue = 0.0f, .maxValue = 0.9f,
                         .unit = "R", .tooltip = "Where the surface is heard: 0 is the center, 1 the rim"},
                        0.45f),
            withDefault({.id = "hardness", .displayName = "Hardness", .minValue = 0.0f, .maxValue = 1.0f,
                         .tooltip = "A soft, wide mallet to a hard stick"},
                        0.7f),
            withDefault({.id = "second_pickup", .displayName = "Second Pickup", .minValue = 0.0f, .maxValue = 1.0f,
                         .tooltip = "Mixes in a second pickup, as far out as the first but across the surface"},
                        0.0f)};
        return list;
    }

    static float value(const ModelParams& params, Mod mod) { return specs()[mod].fromNorm(params.mods[mod]); }

    static Solver::Settings settings(const ModelParams& params)
    {
        const double decay = std::isfinite(params.decay) ? std::clamp(double(params.decay), 0.25, 4.0) : 1.0;
        const double tune = std::isfinite(params.tuneSemitones) ? std::clamp(double(params.tuneSemitones), -12.0, 12.0) : 0.0;
        Solver::Settings s;
        s.pitchHz = value(params, kPitch);
        s.tuneRatio = std::exp2(tune / 12.0);
        s.reflection = value(params, kReflection);
        s.rimDamping = double(value(params, kRimDamping)) / decay;
        // A held head gives its sound to the shell; a free sheet has only the air, and rings five times as long.
        s.loss = 4.0 * std::pow(0.2, 0.5 + 0.5 * s.reflection) / decay;
        s.highLoss = double(value(params, kLowPass)) / decay;
        return s;
    }

    static PickupSpec pickup(const ModelParams& params)
    {
        return {.radius = value(params, kPickupAt), .second = value(params, kSecond)};
    }

    static StrikeSpec strike(const ModelEvent& event, const ModelParams& params)
    {
        const double velocity = strikeVelocity(event), hardness = value(params, kHardness);
        return {.radius = strikeRadius(event, value(params, kStrikeAt)),
                .width = 0.25 * std::pow(0.16, hardness),                                        // 0.25 to 0.04 R
                .contactSeconds = 5e-3 * std::pow(0.12, hardness) * (1.35 - 0.5 * velocity),     // 5 to 0.6 ms
                .momentum = std::pow(velocity, 1.4)};
    }
};

} // namespace

std::unique_ptr<DrumModel> createDwm2dModel(std::string* /*errorOut*/)
{
    return std::make_unique<SurfaceModel<Dwm2dSetup>>();
}

} // namespace drum::models
