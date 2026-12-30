// 2D FDTD circular membrane/plate Model (32x32 grid via FdtdSurface + SurfaceModel). Factory: createFdtd2dModel().

#include "DrumModel.h"
#include "FdtdSurface.h"
#include "SurfaceModel.h"

#include <array>
#include <cmath>
#include <memory>
#include <string>

namespace drum::models {
namespace {

constexpr const char* kRims[] = {"Supported", "Clamped", "Free"};

struct Fdtd2dSetup {
    using Solver = FdtdSurface<float>;
    static constexpr double kLevel = 0.05;

    enum Mod : std::size_t { kTension, kStiffness, kStrikeAt, kPickupAt, kDamping, kRim, kWidth, kRise };

    static std::span<const ParamSpec> specs()
    {
        static const std::array<ParamSpec, 8> list = {
            withDefault({.id = "tension", .displayName = "Tension", .minValue = 30.0f, .maxValue = 350.0f,
                         .skewCentre = 120.0f, .unit = "Hz",
                         .tooltip = "Pitch of the fundamental that the tension alone gives a drumhead held at the rim"},
                        140.0f),
            withDefault({.id = "stiffness", .displayName = "Stiffness", .minValue = 0.0f, .maxValue = 1.0f,
                         .skewCentre = 0.25f,
                         .tooltip = "Bending stiffness: 0 is a pure drumhead, 1 a metal plate. Near 1, Tune and Tension soon "
                                    "reach the grid's limit, where the pitch stops rising"},
                        0.04f),
            withDefault({.id = "strike_position", .displayName = "Strike Position", .minValue = 0.0f, .maxValue = 0.95f,
                         .unit = "R", .tooltip = "Where a Strike lands: 0 is the center, 1 the rim"},
                        0.3f),
            withDefault({.id = "pickup_position", .displayName = "Pickup Position", .minValue = 0.0f, .maxValue = 0.9f,
                         .unit = "R", .tooltip = "Where the surface is heard: 0 is the center, 1 the rim"},
                        0.45f),
            withDefault({.id = "high_damping", .displayName = "High Damping", .minValue = 0.002f, .maxValue = 1.5f,
                         .skewCentre = 0.08f, .unit = "R^2/s",
                         .tooltip = "Loss that grows with frequency: a bare surface to a muffled one"},
                        0.12f),
            withDefault({.id = "rim", .displayName = "Rim", .kind = ParamKind::Choice,
                         .tooltip = "Supported: the rim can't move. Clamped: nor tilt. Free: a cymbal's or a gong's",
                         .choices = kRims, .choiceCount = 3},
                        0.0f),
            withDefault({.id = "beater_width", .displayName = "Beater Width", .minValue = 0.03f, .maxValue = 0.4f,
                         .skewCentre = 0.12f, .unit = "R",
                         .tooltip = "A sharp stick to a wide, soft mallet, which also stays on the surface longer"},
                        0.08f),
            withDefault({.id = "tension_rise", .displayName = "Pitch Dive", .minValue = 0.0f, .maxValue = 1.0f,
                         .tooltip = "How far a hard Strike stretches the surface: its pitch starts high and falls"},
                        0.25f)};
        return list;
    }

    static float value(const ModelParams& params, Mod mod) { return specs()[mod].fromNorm(params.mods[mod]); }

    static Solver::Settings settings(const ModelParams& params)
    {
        const double stiffness = value(params, kStiffness);
        const double decay = std::isfinite(params.decay) ? std::clamp(double(params.decay), 0.25, 4.0) : 1.0;
        const double tune = std::isfinite(params.tuneSemitones) ? std::clamp(double(params.tuneSemitones), -12.0, 12.0) : 0.0;
        Solver::Settings s;
        s.tensionHz = value(params, kTension);
        s.stiffness = stiffness;
        s.tuneRatio = std::exp2(tune / 12.0);
        // Mylar on a shell loses a fundamental in about a second (4.5 1/s); a metal plate rings ten times as long.
        s.loss = 4.5 * std::pow(0.1, std::sqrt(stiffness)) / decay;
        s.highLoss = double(value(params, kDamping)) / decay;
        s.tensionRise = value(params, kRise);
        s.rim = Solver::Rim(int(value(params, kRim)));
        return s;
    }

    static PickupSpec pickup(const ModelParams& params) { return {.radius = value(params, kPickupAt)}; }

    static StrikeSpec strike(const ModelEvent& event, const ModelParams& params)
    {
        const double velocity = strikeVelocity(event), width = value(params, kWidth);
        return {.radius = strikeRadius(event, value(params, kStrikeAt)),
                .width = width,
                // 1 ms for a stick, 4 ms for a wide mallet; a harder Strike bounces off sooner.
                .contactSeconds = (0.5e-3 + 9e-3 * width) * (1.35 - 0.5 * velocity),
                .momentum = std::pow(velocity, 1.4)};
    }
};

} // namespace

std::unique_ptr<DrumModel> createFdtd2dModel(std::string* /*errorOut*/)
{
    return std::make_unique<SurfaceModel<Fdtd2dSetup>>();
}

} // namespace drum::models
