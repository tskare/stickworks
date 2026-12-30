#pragma once

// Pure C++20 Model interface (no JUCE, Metal, or Objective-C).
// Model-specific controls live in ParamSpec / ModelParams::mods rather than dedicated fields.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>

namespace drum {

// Models must ignore event types and control IDs they do not handle (check explicitly by name).
enum class ModelEventType : uint8_t { Strike, Choke, Control, Release };

// Models handle the articulations relevant to their Drum and fall back to Default for others.
enum class Articulation : uint8_t {
    Default,
    Center,
    Edge,
    Rimshot,
    CrossStick,
    Bow,
    Bell,
    PedalChick,
    PedalSplash,
    Closed,
    Open,
};

enum class ControlId : uint8_t {
    // 0 = closed, 1 = open. Negative detaches the pedal so Closed/Open/PedalChick notes control state.
    PedalPosition = 0,
    ChokePressure = 1,  // 0 = none, 1 = full choke
};

struct ModelEvent {
    ModelEventType type = ModelEventType::Strike;
    int sampleOffset = 0;                               // [0, numSamples) within the render() block
    float velocity = 1.0f;                              // [0, 1] Strike velocity or Control value
    Articulation articulation = Articulation::Default;  // Strike only
    // Strike only, [0, 1] (0 = center/bell, 1 = edge). 0 with Default uses the Model's own strike position.
    float strikeRadius = 0.0f;
    ControlId controlId = ControlId::PedalPosition;     // Control only
};

inline constexpr std::size_t kMaxModelMods = 8;

// Float: [minValue, maxValue] (linear or skewed); Bool: threshold at 0.5; Choice: index in [0, choiceCount).
enum class ParamKind : uint8_t { Float, Bool, Choice };

// Metadata for one Model modifier. All strings and `choices` must have static storage duration.
struct ParamSpec {
    const char* id = "";
    const char* displayName = "";
    ParamKind kind = ParamKind::Float;
    float minValue = 0.0f;
    float maxValue = 1.0f;
    float skewCentre = -1.0f;  // physical value at norm 0.5; linear if <= 0 or outside (minValue, maxValue)
    float defaultNorm = 0.5f;
    const char* unit = "";
    const char* tooltip = "";
    const char* const* choices = nullptr;
    int choiceCount = 0;

    // Matches JUCE's NormalisableRange::setSkewForCentre() in double precision. Non-finite inputs return default.
    float fromNorm(float norm) const noexcept
    {
        const double n = std::clamp(double(std::isfinite(norm) ? norm : defaultNorm), 0.0, 1.0);
        switch (kind) {
        case ParamKind::Bool:
            return n >= 0.5 ? 1.0f : 0.0f;
        case ParamKind::Choice:
            return choiceCount > 1 ? float(std::floor(n * double(choiceCount - 1) + 0.5)) : 0.0f;
        case ParamKind::Float:
            break;
        }
        const double s = skew();
        const double p = s > 0.0 ? std::pow(n, 1.0 / s) : n;
        return float(double(minValue) + (double(maxValue) - double(minValue)) * p);
    }
    float toNorm(float value) const noexcept
    {
        if (!std::isfinite(value))
            return defaultNorm;
        switch (kind) {
        case ParamKind::Bool:
            return value >= 0.5f ? 1.0f : 0.0f;
        case ParamKind::Choice:
            return choiceCount > 1 ? float(std::clamp(double(value) / double(choiceCount - 1), 0.0, 1.0)) : 0.0f;
        case ParamKind::Float:
            break;
        }
        const double range = double(maxValue) - double(minValue);
        if (!(range > 0.0))
            return 0.0f;
        const double p = std::clamp((double(value) - double(minValue)) / range, 0.0, 1.0);
        const double s = skew();
        return float(s > 0.0 ? std::pow(p, s) : p);
    }

private:
    double skew() const noexcept
    {
        if (!(skewCentre > 0.0f && skewCentre > minValue && skewCentre < maxValue))
            return 0.0;
        return std::log(0.5) /
               std::log((double(skewCentre) - double(minValue)) / (double(maxValue) - double(minValue)));
    }
};

inline ParamSpec withDefault(ParamSpec spec, float physicalValue) noexcept
{
    spec.defaultNorm = spec.toNorm(physicalValue);
    return spec;
}

// Per-block parameters. Note: default-constructed mods are all 0; use defaultParamsFor(model) for a Model's defaults.
struct ModelParams {
    // Applied by the host after render(), not by Models. Default 0.25 (~-12 dB).
    float outputGain = 0.25f;
    float tuneSemitones = 0.0f;  // [-12, +12]
    float decay = 1.0f;          // [0.25, 4] multiplier on all Mode decay times
    std::array<float, kMaxModelMods> mods{};
};

// BlockDispatcher copies these per request, so keep them small and trivially copyable.
static_assert(sizeof(ModelEvent) <= 24 && std::is_trivially_copyable_v<ModelEvent>);
static_assert(sizeof(ModelParams) <= 64 && std::is_trivially_copyable_v<ModelParams>);
static_assert(std::is_trivially_copyable_v<ParamSpec>);

// Threading contract: never called concurrently. prepare() and reset() run off the render thread while stopped;
// render(), lastGpuTimeSeconds(), and isIdle() run only on the single render thread. paramSpecs() is immutable.
// Events in render() are ordered by sampleOffset (ties apply in list order).
class DrumModel {
public:
    virtual ~DrumModel() = default;

    // Must support any sample rate and maxBlockSize (may allocate).
    virtual void prepare(double sampleRate, int maxBlockSize) = 0;

    // Restores post-prepare silence and deterministic RNG state.
    virtual void reset() = 0;

    // Renders mono audio into out[0..numSamples), numSamples <= maxBlockSize. Must not allocate or lock.
    virtual void render(float* out,
                        int numSamples,
                        std::span<const ModelEvent> events,
                        const ModelParams& params) = 0;

    // GPU time (GPUEndTime - GPUStartTime) of the last render(), or 0.0 for CPU models.
    virtual double lastGpuTimeSeconds() const = 0;

    // Up to kMaxModelMods specs mapping to ModelParams::mods. Immutable for the Model's lifetime.
    virtual std::span<const ParamSpec> paramSpecs() const { return {}; }

    // Optional optimization hint: true only if output until the next event is guaranteed silent.
    virtual bool isIdle() const { return false; }
};

inline ModelParams defaultParamsFor(const DrumModel& model)
{
    ModelParams params;
    const auto specs = model.paramSpecs();
    for (std::size_t i = 0; i < std::min(specs.size(), kMaxModelMods); ++i)
        params.mods[i] = specs[i].defaultNorm;
    return params;
}

inline int findParam(std::span<const ParamSpec> specs, std::string_view id) noexcept
{
    for (std::size_t i = 0; i < std::min(specs.size(), kMaxModelMods); ++i)
        if (id == specs[i].id)
            return int(i);
    return -1;
}

[[nodiscard]] inline bool setParamById(const DrumModel& model, ModelParams& params, std::string_view id,
                                       float physicalValue)
{
    const auto specs = model.paramSpecs();
    const int index = findParam(specs, id);
    if (index < 0 || !std::isfinite(physicalValue))
        return false;
    params.mods[std::size_t(index)] = specs[std::size_t(index)].toNorm(physicalValue);
    return true;
}

inline std::optional<float> getParamById(const DrumModel& model, const ModelParams& params, std::string_view id)
{
    const auto specs = model.paramSpecs();
    const int index = findParam(specs, id);
    if (index < 0)
        return std::nullopt;
    return specs[std::size_t(index)].fromNorm(params.mods[std::size_t(index)]);
}

} // namespace drum
