#pragma once

// ModalBank: shared CPU modal synthesizer (complex phasor z <- r e^{i w} z; Mathews & Smith, SMAC 2003).
// No JUCE, Metal, Accelerate, or NEON headers leak out of ModalBank.cpp.
//
// Per-sample order for each Mode in a range:
//   1. inject   z += sum_i gain_i * signal_i[n]
//   2. read     out[n] += Re z   (and each pickup: out[n] += weight * Re z)
//   3. advance  z <- att[n] * r e^{i w * pitch[n]} * z + noiseDrive * noise
//
// Splitting a block across render() calls is bit-exact for any option combination.
// Per-Mode spans (gains, weights, shapes) are bank-indexed (allocate with modeArray()) and must cover range.end.
// addModes() pads each range to kSimdStride with muted modes. Only prepare(), addModes(), and modeArray() allocate.
// Callers must hold ScopedFlushDenormals across DrumModel::render().

#include "ScopedFlushDenormals.h"

#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <vector>

namespace drum {

struct ModeRange {
    std::size_t begin = 0;  // multiple of ModalBank::kSimdStride
    std::size_t end = 0;
    constexpr std::size_t size() const { return end > begin ? end - begin : 0; }
    constexpr bool empty() const { return end <= begin; }
};

struct ModeDef {
    double freqHz = 0.0;          // <= 0 leaves the Mode muted
    double decayPerSecond = 0.0;  // amplitude decays as exp(-decayPerSecond * t)
};

class ModalBank {
public:
    static constexpr std::size_t kSimdStride = 8;
    static constexpr std::size_t kMaxPickups = 8;

    // Small-angle pitch rotation accuracy bound: |(pitch - 1) * w| <= 0.25 rad/sample
    // (<= 0.7 dB/s extra loss, -0.06 Hz at 48 kHz; passive up to 2.8 rad).
    static constexpr float kPitchAngleAccurate = 0.25f;

    // Native (NEON on arm64) and Scalar execute identical fused ops and agree bit-for-bit.
    enum class Backend : std::uint8_t { Native, Scalar };

    struct Config {
        double sampleRate = 0.0;
        bool enableNoise = false;
        double noiseBandwidthHz = 0.0;  // per-mode narrowband noise BW (0 = white)
        Backend backend = Backend::Native;
    };

    // Per-sample input: z[k] += (gainR[k] + i * gainI[k]) * signal[n]. Either gain span may be empty.
    struct Input {
        std::span<const float> gainR{};
        std::span<const float> gainI{};
        const float* signal = nullptr;
    };

    struct Pickup {
        std::span<const float> weights{};
        float* out = nullptr;
    };

    struct RenderArgs {
        float* out = nullptr;
        bool accumulate = false;
        const float* att = nullptr;       // [len] per-sample attenuation (e.g. ChokeRamp)
        const float* pitch = nullptr;     // [len] frequency ratio (also rotates noise poles; no Nyquist check)
        std::span<const Input> inputs{};
        std::span<const Pickup> pickups{};
        bool noise = false;
        const float* noiseEnv = nullptr;  // [len] noise-drive envelope when noise == true
    };

    // Building (allocates; call from DrumModel::prepare()).
    void prepare(const Config& config);
    ModeRange addModes(std::span<const ModeDef> modes);
    std::vector<float> modeArray() const { return std::vector<float>(size(), 0.0f); }

    std::size_t size() const { return zr_.size(); }
    ModeRange all() const { return {0, size()}; }
    double sampleRate() const { return sampleRate_; }

    // Clears state and resets RNG seeds, damping, pitch, and noise drive (preserves tuning and decay scale).
    void reset();

    // Control-rate updates (click-free; preserve phasor state z).
    // Modes tuned at/above Nyquist fade out over ~5 ms.
    void setTuning(ModeRange range, double ratio);
    void setDecayScale(ModeRange range, double scale);
    void setModes(ModeRange range, std::span<const ModeDef> modes);
    void setDamping(ModeRange range, std::span<const float> weights, float rate);
    void setDamping(ModeRange range, float rate);
    void setPitch(ModeRange range, float ratio);
    void setNoiseDrive(ModeRange range, std::span<const float> weights, float gain);

    // Noise gain yielding stationary mean |z|^2 = 1 at the current decay scale (ignoring extra damping).
    float unitNoiseDrive(std::size_t mode) const;

    // z[k] += (gainR[k] + i * gainI[k]) * scale * (perMode ? perMode[k] : 1).
    void exciteModes(std::span<const float> gainR, std::span<const float> gainI, float scale, ModeRange range,
                     std::span<const float> perMode = {});

    void render(ModeRange range, int len, const RenderArgs& args);

    void renderLinear(float* out, int len, ModeRange range, bool accumulate = false)
    {
        render(range, len, {.out = out, .accumulate = accumulate});
    }
    void renderLinearAttenuated(float* out, const float* att, int len, ModeRange range, bool accumulate = false)
    {
        render(range, len, {.out = out, .accumulate = accumulate, .att = att});
    }
    void renderDriven(float* out, const float* att, int len, ModeRange range, bool accumulate = false,
                      const float* noiseEnv = nullptr)
    {
        render(range, len, {.out = out, .accumulate = accumulate, .att = att, .noise = true, .noiseEnv = noiseEnv});
    }
    void renderPitchModulated(float* out, const float* freqRatio, const float* att, int len, ModeRange range,
                              bool accumulate = false)
    {
        render(range, len, {.out = out, .accumulate = accumulate, .att = att, .pitch = freqRatio});
    }

    // Per-sample port interface for two-way contact coupling.
    void readPorts(ModeRange range, std::span<const std::span<const float>> shapes, float* values) const;
    float step(ModeRange range, std::span<const std::span<const float>> shapes, const float* forces, float att = 1.0f,
               float pitch = 1.0f);

    double bandEnergy(ModeRange range) const;  // 0.5 * sum |z|^2
    float weightedReadout(std::span<const float> weights, ModeRange range) const;

    // True if band energy and summed noise drive^2 are both below thresholdSq (call on a fixed control grid).
    bool isSilent(ModeRange range, float thresholdSq = 1e-14f) const;
    bool isSilent(float thresholdSq = 1e-14f) const { return isSilent(all(), thresholdSq); }

    // Per-mode whitened 32-bit LCG (bit-exact with ModalCymbal.h::unitUniform; 2 draws/sample when noise is on).
    static constexpr std::uint32_t kLcgMul = 1664525u;
    static constexpr std::uint32_t kLcgAdd = 1013904223u;

    void setNoiseSeed(std::size_t mode, std::uint32_t seed);
    // O(log samples) LCG jump to keep noise phase aligned across skipped silence (leaves resonator state unchanged).
    void advanceNoise(ModeRange range, std::uint64_t samples);

    // Direct state/coefficient inspection for coupling and tests.
    std::span<float> stateR() { return zr_; }
    std::span<float> stateI() { return zi_; }
    std::span<const float> stateR() const { return zr_; }
    std::span<const float> stateI() const { return zi_; }
    std::span<const float> coefficientR() const { return cr_; }
    std::span<const float> coefficientI() const { return sr_; }
    std::span<const float> angles() const { return omega_; }
    std::span<const float> gates() const { return gate_; }
    std::span<const float> noiseR() const { return qr_; }
    std::span<const float> noiseI() const { return qi_; }
    std::span<const std::uint32_t> noiseStates() const { return noise_; }
    float noiseInput() const { return noiseInput_; }

private:
    template <class T>
    struct CacheAligned {
        using value_type = T;
        CacheAligned() = default;
        template <class U>
        CacheAligned(const CacheAligned<U>&) {}
        T* allocate(std::size_t n)
        {
            return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{64}));
        }
        void deallocate(T* p, std::size_t) { ::operator delete(p, std::align_val_t{64}); }
        template <class U>
        bool operator==(const CacheAligned<U>&) const { return true; }
    };
    template <class T>
    using Array = std::vector<T, CacheAligned<T>>;

    bool usable(ModeRange& range) const;
    void updateGeometry(ModeRange range);  // cos w, sin w, the gates, then everything below
    void updateBare(ModeRange range);      // r, then the live coefficients
    void updateLive(ModeRange range);      // the damping and the pitch shift
    void updateNoisePoles(ModeRange range);

    double sampleRate_ = 0.0;
    Backend backend_ = Backend::Native;
    bool noiseOn_ = false;
    double noisePole_ = 0.0;
    float noiseInput_ = 0.0f;

    Array<float> zr_, zi_;                // state
    Array<float> cr_, sr_;                // r cos w, r sin w: the bare ones, damped and shifted
    Array<float> omega_, gate_;
    Array<float> bareC_, bareS_;          // r cos w, r sin w at the tuning and the decay scale
    Array<float> cosW_, sinW_;
    Array<float> damping_;                // exp(-extra damping / sampleRate)
    Array<double> freqHz_, decay_;        // as given
    Array<double> tuning_, decayScale_;   // per stride
    Array<float> pitchShift_;             // per stride: ratio - 1

    Array<float> qr_, qi_, rqc_, rqs_, beta_;  // noise only: resonator state, its pole, the drive
    Array<std::uint32_t> noise_, seed_;
};

} // namespace drum
