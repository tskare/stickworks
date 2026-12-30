// CPU modal cymbal synthesis (crash/ride) with one-way cascade Bloom (ADR 0004).
// Uses ModalBank for damped complex-phasor oscillators and ModalCymbal.h for shared bank/cascade/excitation logic.
// Serves as the correctness reference for the GPU model (ModalCymbalModel.mm). Factory: createModalCymbalCpuModel().

#include "DrumData.h"
#include "DrumModel.h"
#include "Excitation.h"
#include "ModalBank.h"
#include "ModalCymbal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace drum::models {
namespace {

namespace ex = drum::excitation;
using namespace drum::cymbal;

class ModalCymbalCpuModel final : public DrumModel {
public:
    explicit ModalCymbalCpuModel(std::shared_ptr<const DrumData> data)
        : owner_(std::move(data)), data_(*owner_), mods_(data_)
    {
    }

    void prepare(double sampleRate, int maxBlockSize) override
    {
        prepared_ = false;
        if (sampleRate <= 0.0 || !std::isfinite(sampleRate) || maxBlockSize <= 0)
            return;
        sampleRate_ = sampleRate;
        maxBlockSize_ = maxBlockSize;

        table_.build(data_, sampleRate_);
        table_.addTo(bank_, data_.bloom);
        driveFactor_ = bank_.modeArray();
        strikeGain_ = bank_.modeArray();

        tick_.prepare(data_, sampleRate_);
        fill_.prepare(table_);
        choke_.prepare(sampleRate_);
        silence_.prepare(sampleRate_);
        refs_.prepare(data_, table_, sampleRate_);
        refs_.setDark(data_.excitation.darkDbMax);
        refs_.setTimes(data_.bloom.tauStageS, data_.bloom.tauBathS);
        appliedDecayScale_ = -1.0f;  // force coefficient init on first render()
        appliedSpread_ = 0.0;
        prepared_ = true;
        reset();
    }

    void reset() override
    {
        if (!prepared_)
            return;
        bank_.reset();
        fill_.reset();
        clearBloom();
        controlRemaining_ = 0;  // start a control block at sample 0
        tick_.reset();
        choke_.reset();
        silence_.reset();
        bellRings_ = false;
        idle_ = false;
    }

    void render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params) override
    {
        if (numSamples <= 0)
            return;
        if (!prepared_ || numSamples > maxBlockSize_) {
            std::fill_n(out, numSamples, 0.0f);
            return;
        }
        ScopedFlushDenormals flushDenormals;
        setBloomParams(params);
        setTuneDecayAndSpread(params);

        std::size_t next = 0;
        int pos = 0;
        while (pos < numSamples) {
            if (idle_) {
                pos = sleepUntilStrike(out, pos, numSamples, events, next);
                if (pos == numSamples)
                    return;
                idle_ = false;
                silence_.reset();
            }
            // A control block starts here: the Bloom reads the state before any event at this sample.
            if (controlRemaining_ == 0) {
                if (silence_.atControlBlock()) {
                    idle_ = true;
                    continue;
                }
                bellRings_ = !bank_.isSilent(table_.bell);
                if (bloomOn_)
                    controlTick();
                controlRemaining_ = kControlBlock;
            }
            // Events at this sample, in list order. An offset outside the block is clamped into it, and an event
            // listed out of order applies at the current sample rather than being lost.
            while (next < events.size() && std::clamp(events[next].sampleOffset, 0, numSamples - 1) <= pos)
                applyEvent(events[next++], params);
            int end = std::min(numSamples, pos + controlRemaining_);
            if (next < events.size())
                end = std::min(end, std::max(std::clamp(events[next].sampleOffset, 0, numSamples - 1), pos + 1));
            renderSpan(out + pos, end - pos);
            silence_.hear(out + pos, end - pos);
            controlRemaining_ -= end - pos;
            pos = end;
        }
    }

    std::span<const ParamSpec> paramSpecs() const override { return mods_.specs(); }

    double lastGpuTimeSeconds() const override { return 0.0; }

    bool isIdle() const override { return idle_; }

private:
    void setTuneDecayAndSpread(const ModelParams& params)
    {
        const double tuning = tuneRatio(params);
        const float scale = decayScale(params);
        const double spread = mods_.bloom(params).spread;
        const bool tuneMoved = tuning != table_.tuning;
        const bool spreadMoved = spread != appliedSpread_;
        if (!tuneMoved && !spreadMoved && scale == appliedDecayScale_)
            return;
        appliedDecayScale_ = scale;
        appliedSpread_ = spread;
        if (tuneMoved) {
            table_.setTuning(tuning, data_.bloom);
            fill_.retune(table_);
        }
        if (spreadMoved)
            table_.setSpread(spread);
        bank_.setTuning(bank_.all(), tuning);
        bank_.setDecayScale(bank_.all(), double(scale));
        for (std::size_t k = table_.driven.begin; k < table_.driven.end; ++k)
            driveFactor_[k] = table_.driveFactor(k, scale);
    }

    void setBloomParams(const ModelParams& params)
    {
        const BloomSettings settings = mods_.bloom(params);
        if (settings.on != bloomOn_) {
            bloomOn_ = settings.on;
            clearBloom();
        }
        refs_.setTimes(settings.tauStage, settings.tauBath);
        bloomLevel_ = settings.level;
        refs_.setDark(settings.darkDb);
    }

    void clearBloom()
    {
        cascade_.clear();
        bank_.setDamping(bank_.all(), 0.0f);
        bank_.setNoiseDrive(table_.driven, driveFactor_, 0.0f);
        fillAmp_.fill(0.0f);
    }

    void controlTick()
    {
        const double blockSeconds = kControlBlock / sampleRate_;
        const CascadeRates rates = cascadeRates(refs_.tauStage(), refs_.tauBath(), choke_.rate(), blockSeconds);
        const double e1 = bank_.bandEnergy(table_.stage1) / refs_.stage1Reference();
        CascadeOutput cascade;
        const double gamma = cascadeTick(data_.bloom, table_, refs_, bloomLevel_, e1, rates, cascade_, cascade);
        fillAmp_ = cascade.fillAmp;
        for (std::size_t s = 0; s < kStages; ++s)
            bank_.setNoiseDrive(table_.stages[s], driveFactor_, cascade.drive[s]);
        bank_.setDamping(bank_.all(), table_.drainW, float(gamma));
    }

    void applyEvent(const ModelEvent& event, const ModelParams& params)
    {
        if (event.type == ModelEventType::Choke) {
            choke_.start();
            return;
        }
        if (event.type != ModelEventType::Strike)
            return;

        choke_.end();
        const auto& laws = data_.excitation;
        const double strength = ex::strengthForVelocity(laws, event.velocity);
        const auto gains = ex::strikeGains(laws, strength, mods_.darkDb(params), table_.mainEnergy, table_.highEnergy);
        const std::size_t spot = spotOf(event.articulation);
        const double ringPower = table_.modeGains(gains, spot, strikeGain_);
        bank_.exciteModes(table_.unitR, table_.unitI, 1.0f, bank_.all(), strikeGain_);
        bellRings_ = true;
        tick_.strike(data_, strength, ringPower, spot, mods_.tickLevelDb(params));
    }

    // Renders up to one control block with no interior events or control boundaries.
    void renderSpan(float* out, int length)
    {
        for (int n = 0; n < length; ++n)
            attenuation_[std::size_t(n)] = choke_.next();
        // A Choke's ramp starts at its first sample, so the last one tells whether there is one.
        const float* att = attenuation_[std::size_t(length - 1)] != 1.0f ? attenuation_.data() : nullptr;
        bank_.render(table_.stage1, length, {.out = out, .att = att});
        bank_.render(table_.driven, length, {.out = out, .accumulate = true, .att = att, .noise = bloomOn_});
        bank_.render(table_.wash, length, {.out = out, .accumulate = true, .att = att});
        if (bellRings_)
            bank_.render(table_.bell, length, {.out = out, .accumulate = true, .att = att});
        if (!bloomOn_) {
            for (int n = 0; n < length; ++n)
                out[n] += tick_.next();
            return;
        }
        std::array<double, kStages> filtered{};
        for (int n = 0; n < length; ++n) {
            fill_.next(filtered);
            double fill = 0.0;
            for (std::size_t s = 0; s < kStages; ++s)
                if (table_.fillOn[s])
                    fill += double(fillAmp_[s]) * table_.fillNorm[s] * filtered[s];
            out[n] = (out[n] + float(fill)) + tick_.next();
        }
    }

    const std::shared_ptr<const DrumData> owner_;  // declared first so runtime-loaded DrumData outlives data_
    const DrumData& data_;
    const CymbalMods mods_;
    bool prepared_ = false;
    double sampleRate_ = 48000.0;
    int maxBlockSize_ = 0;

    Bank table_;
    ModalBank bank_;
    BloomReferences refs_;
    Cascade cascade_;
    ChokeRamp choke_;
    TickVoice tick_;
    FillNoise fill_;
    Silence silence_;

    std::vector<float> strikeGain_;
    std::array<float, std::size_t(kControlBlock)> attenuation_{};
    float appliedDecayScale_ = -1.0f;
    double appliedSpread_ = 0.0;

    std::vector<float> driveFactor_;
    std::array<float, kStages> fillAmp_{};
    double bloomLevel_ = 1.0;
    bool bloomOn_ = true;
    int controlRemaining_ = 0;
    bool bellRings_ = false;
    bool idle_ = false;
};

} // namespace

std::unique_ptr<DrumModel> createModalCymbalCpuModel(std::shared_ptr<const DrumData> data, std::string* /*errorOut*/)
{
    return std::make_unique<ModalCymbalCpuModel>(std::move(data));
}

} // namespace drum::models
