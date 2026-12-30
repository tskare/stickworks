#pragma once

// Shared modal cymbal synthesis helpers (Bank layout, Bloom cascade, Excitation gains, ChokeRamp,
// TickVoice, FillNoise, and Silence detector) used by both ModalCymbalCpuModel and ModalCymbalModel.

#include "DrumData.h"
#include "DrumModel.h"
#include "Excitation.h"
#include "ModalBank.h"
#include "ScopedFlushDenormals.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace drum::cymbal {

namespace ex = drum::excitation;

inline constexpr double kChokeRateMax = 6.907755278982137 / 0.15;  // ln(1000) / 0.15 s: -60 dB in 0.15 s
inline constexpr double kChokeRampSeconds = 0.020;
inline constexpr float kTickOffDb = -120.0f;                // TickVoice::strike(): no tick at or below this level
inline constexpr int kControlBlock = 256;                   // the Bloom's control block, in samples (spec Phase 2)
inline constexpr double kReferenceSeconds = 4.0;            // how far the A = 1 reference runs to find each peak
inline constexpr std::size_t kStages = kBloomStages;        // stages 2-5; index s is stage s + 2

// Whitened 32-bit LCG, zero mean and unit variance. Must stay bit-exact with ModalCymbalModel.metal.
inline constexpr std::uint32_t kLcgMul = 1664525u;
inline constexpr std::uint32_t kLcgAdd = 1013904223u;
inline constexpr float kUniformScale = 3.4641016151377544f / 4294967296.0f;  // sqrt(12) / 2^32
inline constexpr float kUniformOffset = 1.7320508075688772f;                 // sqrt(3)

inline float unitUniform(std::uint32_t& state)
{
    state = state * kLcgMul + kLcgAdd;
    return float(state ^ (state >> 16)) * kUniformScale - kUniformOffset;
}

inline std::uint32_t modeNoiseSeed(std::size_t i)
{
    const std::uint32_t s = 2654435761u ^ (std::uint32_t(i + 1) * 2246822519u);
    return s != 0 ? s : 123456789u + std::uint32_t(i);
}

// Raised-cosine drain band weight over the four edges in BloomLaws::drainBandHz.
double drainWeight(const BloomLaws& laws, double f);

// exp(-x) for x >= 0; 5th-order Taylor series below 0.05 matches ModalCymbalModel.metal bit-for-bit.
inline float drainFactor(float x)
{
    if (x <= 0.0f)
        return 1.0f;
    if (x < 0.05f)
        return 1.0f - x * (1.0f - x * (0.5f - x * (1.0f / 6.0f - x * (1.0f / 24.0f - x * (1.0f / 120.0f)))));
    return std::exp(-x);
}

int stageOf(const BloomLaws& laws, double f);
double stageCurve(double x, double m, double knee);

inline constexpr std::size_t kSpots = 4;
constexpr std::size_t spotOf(Articulation articulation)
{
    switch (articulation) {
    case Articulation::Bow: return 1;
    case Articulation::Bell: return 2;
    case Articulation::Edge: return 3;
    default: return 0;
    }
}
const SpotLaw* spotLaw(const DrumData& data, std::size_t spot);
double spotDb(const SpotLaw& law, double f);

// Per-Mode constants laid out in ModalBank order: [Stage 1 | Stages 2..5 | Wash | Bell], each padded to kSimdStride.
// Ranges, drain, darkening, and spot levels use fitted frequencies so tuning preserves cymbal character.
struct Bank {
    static constexpr std::uint32_t kPadding = 0xffffffffu;

    struct RingPair {
        std::uint32_t j, k;
        double weight;
    };

    double sampleRate = 0.0;
    ModeRange stage1, driven, wash, bell;  // driven spans Stages 2-5
    std::array<ModeRange, kStages> stages;
    std::vector<ModeDef> modes;
    std::vector<std::uint32_t> row;        // original row index across main, wash, then bell tables
    std::vector<float> unitR, unitI;       // level * e^{i * phase}
    std::vector<unsigned char> high;
    std::vector<unsigned char> isWash;
    std::vector<double> washLow;
    std::array<std::vector<float>, kSpots> spotGain;
    std::vector<double> ringWeight;
    std::vector<RingPair> ringPairs;
    double tableMainEnergy = 0.0;
    double tableHighEnergy = 0.0;

    std::vector<float> drainW;
    std::vector<double> stageLevel;
    std::array<double, kStages> stageRms{};
    double noisePole = 0.0;

    double tuning = 1.0;
    std::vector<unsigned char> sounds;  // below Nyquist
    double mainEnergy = 0.0;
    double highEnergy = 0.0;
    std::vector<double> driveLevel;
    std::array<bool, kStages> fillOn{};
    std::array<ex::Biquad, kStages> fillDesignHp{}, fillDesignLp{};
    std::array<double, kStages> fillNorm{};

    std::size_t size() const { return modes.size(); }

    void build(const DrumData& data, double rate);
    void addTo(ModalBank& target, const BloomLaws& bloom) const;
    void setTuning(double ratio, const BloomLaws& bloom);  // allocation-free
    // Compresses driven-mode weights as level^(1 - spread), preserving stage power over the full table.
    void setSpread(double value);                          // allocation-free
    double modeGains(const ex::StrikeGains& gains, std::size_t spot, std::vector<float>& gainsOut) const;
    // Stationary AR(1)-driven noise factor * driveLevel[k] at decayScale (ignoring drain/choke).
    float driveFactor(std::size_t k, float decayScale) const;

private:
    double spread_ = 0.0;
};

// Analytic A = 1 Bloom reference levels (Stage 1 initial energy and per-stage peak outflow).
// Follows Dark Start and Bloom time constants, but not the Decay slider.
class BloomReferences {
public:
    void prepare(const DrumData& data, const Bank& bank, double sampleRate);
    void setDark(double darkDb);
    void setTimes(double tauStage, double tauBath);

    double stage1Reference() const { return stage1Reference_; }
    const std::array<double, kStages>& stagePeak() const { return stagePeak_; }
    double tauStage() const { return appliedTauStage_; }
    double tauBath() const { return appliedTauBath_; }

private:
    const DrumData* data_ = nullptr;
    const Bank* bank_ = nullptr;
    double sampleRate_ = 48000.0;
    std::vector<double> referencePower_;
    double stage1Reference_ = 1.0;
    std::array<double, kStages> stagePeak_{};
    double appliedDarkDb_ = -1.0;
    double appliedTauStage_ = -1.0, appliedTauBath_ = -1.0;
};

inline constexpr std::size_t kModTickLevel = 0;
inline constexpr std::size_t kModDarkStart = 1;
inline constexpr std::size_t kModBloomOn = 2;
inline constexpr std::size_t kModBloomArrival = 3;
inline constexpr std::size_t kModBloomSustain = 4;
inline constexpr std::size_t kModBloomSpeed = 5;
inline constexpr std::size_t kModBloomLevel = 6;
inline constexpr std::size_t kModBloomSpread = 7;

struct BloomSettings {
    bool on = true;
    double tauStage = 0.0;
    double tauBath = 0.0;
    double level = 1.0;
    double spread = 0.0;
    double darkDb = 0.0;
};

// Cymbal modifier ParamSpecs and accessors. At defaultNorm, returns the exact DrumData value (no float round-trip).
class CymbalMods {
public:
    explicit CymbalMods(const DrumData& data);

    std::span<const ParamSpec> specs() const { return specs_; }
    float tickLevelDb(const ModelParams& params) const;
    double darkDb(const ModelParams& params) const;
    BloomSettings bloom(const ModelParams& params) const;

private:
    double value(const ModelParams& params, std::size_t mod, double drumDataValue, double unit = 1.0) const;

    const DrumData& data_;
    std::array<ParamSpec, kMaxModelMods> specs_;
};

inline float decayScale(const ModelParams& params)
{
    return std::isfinite(params.decay) ? std::clamp(params.decay, 0.05f, 20.0f) : 1.0f;
}

// Leaky energy reservoirs for the bath and four octave stages (drained at 2x choke rate during Choke).
struct Cascade {
    double bath = 0.0;
    std::array<double, kStages> held{};
    void clear()
    {
        bath = 0.0;
        held.fill(0.0);
    }
};

struct CascadeRates {
    double bathRate, bathKeep, stageRate, stageKeep;
};
CascadeRates cascadeRates(double tauStage, double tauBath, double chokeRate, double blockSeconds);

struct CascadeOutput {
    std::array<float, kStages> drive{};
    std::array<float, kStages> fillAmp{};
};
double cascadeTick(const BloomLaws& bloom, const Bank& bank, const BloomReferences& refs, double bloomLevel,
                   double e1, const CascadeRates& rates, Cascade& state, CascadeOutput& out);

inline double tuneRatio(const ModelParams& params)
{
    const float st = std::isfinite(params.tuneSemitones) ? params.tuneSemitones : 0.0f;
    return std::exp2(double(std::clamp(st, -12.0f, 12.0f)) / 12.0);
}

// Linearly ramps extra damping from 0 to kChokeRateMax over 20 ms until the next Strike.
class ChokeRamp {
public:
    void prepare(double sampleRate)
    {
        sampleRate_ = sampleRate;
        rampSamples_ = std::max(1.0, kChokeRampSeconds * sampleRate);
    }
    void reset() { end(); }
    void start()
    {
        choking_ = true;
        samples_ = 0;
    }
    void end()
    {
        choking_ = false;
        samples_ = 0;
    }
    double rate() const
    {
        return choking_ ? std::min(1.0, double(samples_) / rampSamples_) * kChokeRateMax : 0.0;
    }
    float next()
    {
        if (!choking_)
            return 1.0f;
        ++samples_;
        const double ramp = std::min(1.0, double(samples_) / rampSamples_);
        return float(std::exp(-ramp * kChokeRateMax / sampleRate_));
    }

private:
    bool choking_ = false;
    long samples_ = 0;
    double rampSamples_ = 1.0;
    double sampleRate_ = 48000.0;
};

// Ring-buffered stick tick supporting overlapping Strikes and block crossings.
class TickVoice {
public:
    void prepare(const DrumData& data, double sampleRate);
    void reset();
    // Always advances the per-Strike seed even when the tick is muted.
    void strike(const DrumData& data, double strength, double ringPower, std::size_t spot, float tickLevelDb);
    float next()
    {
        float& slot = ring_[pos_];
        const float value = slot;
        slot = 0.0f;
        pos_ = (pos_ + 1) & mask_;
        return value;
    }

private:
    std::array<ex::TickShaper, kSpots> shapers_;
    std::vector<float> scratch_;
    std::vector<float> ring_;
    std::size_t mask_ = 0;
    std::size_t pos_ = 0;
    std::uint32_t strikeCount_ = 0;
};

// Per-stage octave-bandpassed white noise for the Bloom fill (unit level; scaled by CascadeOutput::fillAmp).
class FillNoise {
public:
    void prepare(const Bank& bank);
    void reset();
    void retune(const Bank& bank);
    void next(std::array<double, kStages>& filtered)
    {
        for (std::size_t s = 0; s < kStages; ++s) {
            if (!on_[s]) {
                filtered[s] = 0.0;
                continue;
            }
            const double white = unitUniform(state_[s]);
            filtered[s] = lp_[s].process(hp_[s].process(white));
        }
    }

private:
    std::array<bool, kStages> on_{};
    std::array<ex::Biquad, kStages> designHp_{}, designLp_{}, hp_{}, lp_{};
    std::array<std::uint32_t, kStages> state_{};
};

// Detects sustained silence (peak <= kSilence for kSilentSeconds) at control-block boundaries so block size
// doesn't affect when the Model goes idle.
class Silence {
public:
    static constexpr float kSilence = 1e-5f;  // -100 dBFS
    static constexpr double kSilentSeconds = 2.0;

    void prepare(double sampleRate) { needed_ = int(std::ceil(kSilentSeconds * sampleRate / kControlBlock)); }
    void reset()
    {
        silentBlocks_ = 0;
        peak_ = 0.0f;
    }
    void hear(const float* y, int count)
    {
        for (int n = 0; n < count; ++n)
            peak_ = std::max(peak_, std::abs(y[n]));
    }
    bool atControlBlock()
    {
        silentBlocks_ = peak_ <= kSilence ? std::min(silentBlocks_ + 1, needed_) : 0;
        peak_ = 0.0f;
        return silentBlocks_ >= needed_;
    }
    int blocksLeft() const { return needed_ - silentBlocks_; }

private:
    int needed_ = 1;
    int silentBlocks_ = 0;
    float peak_ = 0.0f;
};

// Writes silence from `pos` up to the next Strike (advancing `next` past non-Strikes) and returns that offset.
int sleepUntilStrike(float* out, int pos, int numSamples, std::span<const ModelEvent> events, std::size_t& next);

using drum::ScopedFlushDenormals;

} // namespace drum::cymbal
