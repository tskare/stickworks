// GPU modal cymbal synthesis (Metal compute kernels in ModalCymbalModel.metal, batched via GpuBatch).
// Matches ModalCymbalCpuModel to float32 rounding: CPU prepares per-block Strikes/Choke/tick and overlaps
// FillNoise generation with GPU execution; GPU runs the Bloom cascade, Mode stepping, and deterministic sum.
// Splits a block across rounds only when Strikes exceed kStrikeRows or when Silence may trigger at a control boundary.
// Factory: createModalCymbalModel().

#include "DrumData.h"
#include "DrumModel.h"
#include "Excitation.h"
#include "GpuBatch.h"
#include "ModalBank.h"
#include "ModalCymbal.h"
#include "shaders/ModalCymbalShared.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <string>
#include <vector>

namespace drum::models {
namespace {

namespace ex = drum::excitation;
using namespace drum::cymbal;

static_assert(CYMBAL_STAGES == kStages, "ModalCymbalShared.h and DrumData.h disagree on the Bloom's stages");
static_assert(CYMBAL_MAX_SEGMENT == kControlBlock, "a segment must fit the kernel's staging buffer");

constexpr std::size_t kStrikeRows = 128;  // Strikes per command buffer (the Standalone sends at most 128 events)

class ModalCymbalModel final : public GpuBlockModel {
public:
    ModalCymbalModel(std::shared_ptr<const DrumData> data, std::shared_ptr<MetalBridge> bridge,
                     id<MTLComputePipelineState> control, id<MTLComputePipelineState> advance,
                     id<MTLComputePipelineState> sum)
        : GpuBlockModel(std::move(bridge)), owner_(std::move(data)), data_(*owner_), mods_(data_), controlPipeline_(control),
          advancePipeline_(advance), sumPipeline_(sum)
    {
    }

    void prepare(double sampleRate, int maxBlockSize) override
    {
        prepared_ = false;
        releaseBuffers();
        if (sampleRate <= 0.0 || !std::isfinite(sampleRate) || maxBlockSize <= 0)
            return;
        sampleRate_ = sampleRate;
        maxBlockSize_ = maxBlockSize;

        table_.build(data_, sampleRate_);
        table_.addTo(coefficients_, data_.bloom);
        modeCount_ = (table_.size() + CYMBAL_THREADGROUP - 1) / CYMBAL_THREADGROUP * CYMBAL_THREADGROUP;
        simdCount_ = modeCount_ / CYMBAL_SIMD;
        const std::size_t maxSegments = std::size_t(maxBlockSize_) / kControlBlock + 2;
        const std::size_t block = std::size_t(maxBlockSize_);

        consts_ = newBuffer(modeCount_ * sizeof(CymbalModeConst), @"cymbal.consts");
        state_ = newBuffer(modeCount_ * sizeof(CymbalModeState), @"cymbal.state");
        stage1_ = newBuffer(std::max<std::size_t>(1, table_.stage1.size()) * sizeof(cymbal_uint), @"cymbal.stage1");
        control_ = newBuffer(sizeof(CymbalControl), @"cymbal.control");
        segFill_ = newBuffer(maxSegments * CYMBAL_STAGES * sizeof(float), @"cymbal.segFill");
        attenuation_ = newBuffer(block * sizeof(float), @"cymbal.attenuation");
        strikeOffset_ = newBuffer(kStrikeRows * sizeof(cymbal_uint), @"cymbal.strikeOffset");
        strikeGain_ = newBuffer(kStrikeRows * modeCount_ * sizeof(float), @"cymbal.strikeGain");
        partial_ = newBuffer(std::size_t(simdCount_) * block * sizeof(float), @"cymbal.partial");
        out_ = newBuffer(block * sizeof(float), @"cymbal.out");
        for (id<MTLBuffer> buffer : {consts_, state_, stage1_, control_, segFill_, attenuation_, strikeOffset_,
                                     strikeGain_, partial_, out_}) {
            if (buffer == nil) {
                releaseBuffers();  // unprepared: render() outputs silence
                return;
            }
        }

        // The constants that don't move with a slider; the rest are set on the first render().
        auto* consts = static_cast<CymbalModeConst*>(consts_.contents);
        for (std::size_t k = 0; k < modeCount_; ++k) {
            CymbalModeConst& c = consts[k];
            c = CymbalModeConst{};
            c.driveStage = -1;
            if (k >= table_.size())
                continue;  // the GPU's own padding: silent
            c.drainW = table_.drainW[k];
            c.rqc = float(table_.noisePole);  // until the Mode first sounds, its noise runs at angle 0, as in ModalBank
            for (std::size_t s = 0; s < kStages; ++s)
                if (k >= table_.stages[s].begin && k < table_.stages[s].end)
                    c.driveStage = int(s);
        }
        followTuning();  // untuned, as table_.addTo() left coefficients_: a Tune comes with a render()
        auto* stage1 = static_cast<cymbal_uint*>(stage1_.contents);
        for (std::size_t i = 0; i < table_.stage1.size(); ++i)
            stage1[i] = cymbal_uint(table_.stage1.begin + i);
        std::memset(strikeGain_.contents, 0, strikeGain_.length);

        tickSamples_.assign(block, 0.0f);
        filtered_.assign(block, {});
        segments_.reserve(maxSegments);
        stages_.reserve(2 * maxSegments + 1);
        gainScratch_.assign(table_.size(), 0.0f);

        tick_.prepare(data_, sampleRate_);
        fill_.prepare(table_);
        choke_.prepare(sampleRate_);
        silence_.prepare(sampleRate_);
        refs_.prepare(data_, table_, sampleRate_);
        refs_.setDark(data_.excitation.darkDbMax);
        refs_.setTimes(data_.bloom.tauStageS, data_.bloom.tauBathS);
        appliedDecayScale_ = -1.0f;
        appliedSpread_ = 0.0;  // as table_.build() leaves it
        prepared_ = true;
        reset();
    }

    void reset() override
    {
        gpuSeconds_ = 0.0;
        blockSamples_ = 0;
        if (!prepared_)
            return;
        auto* state = static_cast<CymbalModeState*>(state_.contents);
        for (std::size_t k = 0; k < modeCount_; ++k) {
            state[k] = CymbalModeState{};
            if (k < table_.size() && table_.row[k] != Bank::kPadding)
                state[k].noise = modeNoiseSeed(table_.row[k]);  // Prototype 33's reset(seed = 1), as in the CPU Model
        }
        fill_.reset();
        clearBloom();
        controlRemaining_ = 0;  // the first sample starts a control block
        tick_.reset();
        choke_.reset();
        silence_.reset();
        idle_ = false;
    }

    std::span<const ParamSpec> paramSpecs() const override { return mods_.specs(); }

    bool isIdle() const override { return idle_; }

private:
    struct Segment {
        int start = 0;
        int length = 0;
        std::uint32_t strikeBegin = 0, strikeEnd = 0;
        bool controlStart = false;  // a control block starts here
        bool tickAtStart = false;   // and the Bloom is on
        bool choking = false;       // a Choke damps some of its samples
        CymbalTickParams tick{};
    };

    // One stage of the command buffer: a segment's cascade, its Modes, or (last, once) the sum.
    enum class Kernel { Control, Advance, Sum };
    struct Stage {
        Kernel kernel = Kernel::Sum;
        std::size_t segment = 0;
    };

    void beginBlock(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params) override
    {
        blockSamples_ = 0;
        if (numSamples <= 0)
            return;
        if (!prepared_ || numSamples > maxBlockSize_) {
            std::fill_n(out, numSamples, 0.0f);
            return;
        }
        blockOut_ = out;
        blockSamples_ = numSamples;
        blockEvents_ = events;
        blockParams_ = params;
        nextEvent_ = 0;
        from_ = 0;
        setBloomParams(params);
        setTuneDecayAndSpread(params);
    }

    int prepareGpu() override
    {
        while (from_ < blockSamples_) {
            if (idle_) {
                from_ = sleepUntilStrike(blockOut_, from_, blockSamples_, blockEvents_, nextEvent_);
                if (from_ == blockSamples_)
                    break;
                idle_ = false;
                silence_.reset();
            }
            if (controlRemaining_ == 0 && silence_.atControlBlock()) {
                idle_ = true;
                continue;
            }
            to_ = walk(blockEvents_, nextEvent_, from_, blockSamples_, blockParams_);
            stages_.clear();
            for (std::size_t i = 0; i < segments_.size(); ++i) {
                if (segments_[i].tickAtStart)
                    stages_.push_back({Kernel::Control, i});
                stages_.push_back({Kernel::Advance, i});
            }
            stages_.push_back({Kernel::Sum, 0});
            return int(stages_.size());
        }
        return 0;
    }

    void finishGpu(bool ok) override
    {
        if (ok) {
            mix(blockOut_);
        } else {
            std::fill(blockOut_ + from_, blockOut_ + to_, 0.0f);  // never copy stale data out of a failed block
            silence_.reset();                                     // that wasn't the cymbal dying away
        }
        from_ = to_;
    }

    id<MTLBuffer> newBuffer(std::size_t bytes, NSString* label)
    {
        id<MTLBuffer> buffer = [bridge().device() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        buffer.label = label;
        return buffer;
    }

    void releaseBuffers()
    {
        consts_ = state_ = stage1_ = control_ = segFill_ = attenuation_ = strikeOffset_ = strikeGain_ = partial_ =
            out_ = nil;
    }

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
        coefficients_.setTuning(coefficients_.all(), tuning);
        coefficients_.setDecayScale(coefficients_.all(), double(scale));
        if (tuneMoved)
            followTuning();
        auto* consts = static_cast<CymbalModeConst*>(consts_.contents);
        for (std::size_t k = 0; k < table_.size(); ++k) {
            CymbalModeConst& c = consts[k];
            c.crBare = coefficients_.coefficientR()[k];
            c.srBare = coefficients_.coefficientI()[k];
            c.driveFd = c.driveStage >= 0 ? table_.driveFactor(k, scale) : 0.0f;
        }
    }

    // What each Mode takes in at table_'s tuning: its Strikes, and its noise's frequency. A muted Mode takes no Strike
    // and no noise, and what is left of it fades at the frequency it had, its noise running on there, as in ModalBank.
    void followTuning()
    {
        auto* consts = static_cast<CymbalModeConst*>(consts_.contents);
        auto* state = static_cast<CymbalModeState*>(state_.contents);
        for (std::size_t k = 0; k < table_.size(); ++k) {
            CymbalModeConst& c = consts[k];
            const bool sounds = table_.sounds[k] != 0;
            c.unitR = sounds ? table_.unitR[k] : 0.0f;
            c.unitI = sounds ? table_.unitI[k] : 0.0f;
            if (sounds) {
                const double w = 2.0 * std::numbers::pi * (table_.modes[k].freqHz * table_.tuning) / sampleRate_;
                c.rqc = float(table_.noisePole * double(float(std::cos(w))));
                c.rqs = float(table_.noisePole * double(float(std::sin(w))));
            } else {
                state[k].beta = 0.0f;
            }
        }
    }

    void setBloomParams(const ModelParams& params)
    {
        const BloomSettings settings = mods_.bloom(params);
        if (settings.on != bloomOn_) {
            bloomOn_ = settings.on;
            clearBloom();  // either way, the Bloom starts empty
        }
        refs_.setTimes(settings.tauStage, settings.tauBath);
        bloomLevel_ = settings.level;
        refs_.setDark(settings.darkDb);
    }

    // The GPU is idle between blocks, so the CPU clears the cascade and the noise gains directly.
    void clearBloom()
    {
        *static_cast<CymbalControl*>(control_.contents) = CymbalControl{};
        auto* state = static_cast<CymbalModeState*>(state_.contents);
        for (std::size_t k = 0; k < modeCount_; ++k)
            state[k].beta = 0.0f;
        fillAmp_.fill(0.0f);
    }

    // Walks [pos, numSamples) until kStrikeRows fills or a potential Silence boundary is reached.
    int walk(std::span<const ModelEvent> events, std::size_t& next, int pos, int numSamples,
             const ModelParams& params)
    {
        segments_.clear();
        std::uint32_t rows = 0;
        const int first = pos;
        int controlBlocks = 0;  // started since `first`
        auto offsetOf = [numSamples](const ModelEvent& e) { return std::clamp(e.sampleOffset, 0, numSamples - 1); };
        auto* attenuation = static_cast<float*>(attenuation_.contents);
        while (pos < numSamples) {
            // The Strikes due at this sample must fit the rows left; if not, this command buffer ends here.
            std::uint32_t due = 0;
            for (std::size_t j = next; j < events.size() && offsetOf(events[j]) <= pos; ++j)
                due += events[j].type == ModelEventType::Strike ? 1u : 0u;
            if (rows > 0 && rows + due > kStrikeRows)
                break;

            // Nor may it run on into a control block at whose start the cymbal may prove silent: render() asks first.
            if (controlRemaining_ == 0 && pos > first && ++controlBlocks >= silence_.blocksLeft())
                break;

            // A segment starts at each control block's start, Bloom or not, so none is longer than the kernel's
            // staging buffer.
            bool tick = false;
            bool controlStart = false;
            if (controlRemaining_ == 0) {
                tick = bloomOn_;
                controlStart = true;
                controlRemaining_ = kControlBlock;
            }
            if (controlStart || segments_.empty()) {
                Segment segment;
                segment.start = pos;
                segment.strikeBegin = segment.strikeEnd = rows;
                segment.controlStart = controlStart;
                segment.tickAtStart = tick;
                if (tick)
                    segment.tick = tickParams(std::uint32_t(segments_.size()));
                segments_.push_back(segment);
            }
            while (next < events.size() && offsetOf(events[next]) <= pos)
                applyEvent(events[next++], params, pos, rows);

            int end = std::min(numSamples, pos + controlRemaining_);
            if (next < events.size())
                end = std::min(end, std::max(offsetOf(events[next]), pos + 1));
            for (int i = pos; i < end; ++i) {
                attenuation[i] = choke_.next();
                segments_.back().choking |= attenuation[i] != 1.0f;
                tickSamples_[std::size_t(i)] = tick_.next();
            }
            segments_.back().length += end - pos;
            segments_.back().strikeEnd = rows;
            controlRemaining_ -= end - pos;
            pos = end;
        }
        return pos;
    }

    // The cascade's inputs at a control block's start, from the Choke in force before this sample's events.
    CymbalTickParams tickParams(std::uint32_t segment) const
    {
        const auto& bloom = data_.bloom;
        const double blockSeconds = kControlBlock / sampleRate_;
        const CascadeRates rates = cascadeRates(refs_.tauStage(), refs_.tauBath(), choke_.rate(), blockSeconds);
        CymbalTickParams p{};
        p.stage1Reference = float(refs_.stage1Reference());
        p.gammaMax = float(bloom.gammaMax);
        p.hillP = float(bloom.hillP);
        p.halfP = float(std::pow(bloom.eHalf, bloom.hillP));
        p.bathRate = float(rates.bathRate);
        p.bathLeak = float(1.0 - rates.bathKeep);
        p.bathKeep = float(rates.bathKeep);
        p.tauBath = float(refs_.tauBath());
        p.stageRate = float(rates.stageRate);
        p.stageLeak = float(1.0 - rates.stageKeep);
        p.stageKeep = float(rates.stageKeep);
        p.tauStage = float(refs_.tauStage());
        for (std::size_t s = 0; s < kStages; ++s) {
            const double gain = bloom.stageGain[s] * bloomLevel_;
            p.stagePeak[s] = float(refs_.stagePeak()[s]);
            p.stageM[s] = float(bloom.stageM[s]);
            p.gain[s] = float(gain);
            p.fillScale[s] = table_.fillOn[s] ? float(bloom.fillGain * gain * table_.stageRms[s]) : 0.0f;
        }
        p.knee = float(bloom.stageKnee);
        p.fillQ = float(bloom.fillQ);
        p.fillCap = float(bloom.fillCap);
        p.stage1Count = cymbal_uint(table_.stage1.size());
        p.segment = segment;
        return p;
    }

    void applyEvent(const ModelEvent& event, const ModelParams& params, int pos, std::uint32_t& rows)
    {
        if (event.type == ModelEventType::Choke) {
            choke_.start();
            return;
        }
        if (event.type != ModelEventType::Strike)
            return;  // Control, Release, or a type added later: not for this Model

        // A Strike ends any Choke from its own sample, then adds its starting state (a Strike row) and its tick.
        choke_.end();
        const auto& laws = data_.excitation;
        const double strength = ex::strengthForVelocity(laws, event.velocity);
        const auto gains = ex::strikeGains(laws, strength, mods_.darkDb(params), table_.mainEnergy, table_.highEnergy);
        const std::size_t spot = spotOf(event.articulation);
        const double ringPower = table_.modeGains(gains, spot, gainScratch_);

        // More Strikes at one sample than there are rows: the rest add into the last row.
        const bool merge = rows >= kStrikeRows;
        const std::uint32_t row = merge ? std::uint32_t(kStrikeRows - 1) : rows++;
        static_cast<cymbal_uint*>(strikeOffset_.contents)[row] = cymbal_uint(pos);
        float* gain = static_cast<float*>(strikeGain_.contents) + std::size_t(row) * modeCount_;
        for (std::size_t k = 0; k < table_.size(); ++k)
            gain[k] = merge ? gain[k] + gainScratch_[k] : gainScratch_[k];
        tick_.strike(data_, strength, ringPower, spot, mods_.tickLevelDb(params));
    }

    void encodeStage(GpuEncoder& encoder, int stage) override
    {
        const Stage& s = stages_[std::size_t(stage)];
        switch (s.kernel) {
        case Kernel::Control: encodeControl(encoder, segments_[s.segment]); break;
        case Kernel::Advance: encodeAdvance(encoder, segments_[s.segment]); break;
        case Kernel::Sum: encodeSum(encoder); break;
        }
    }

    void encodeControl(GpuEncoder& encoder, const Segment& segment)
    {
        encoder.setPipeline(controlPipeline_);
        encoder.setBuffer(state_, 0);
        encoder.setBuffer(stage1_, 1);
        encoder.setBuffer(control_, 2);
        encoder.setBuffer(segFill_, 3);
        encoder.setConstants(segment.tick, 4);
        encoder.dispatchThreadgroups(1, CYMBAL_SIMD);
    }

    void encodeAdvance(GpuEncoder& encoder, const Segment& segment)
    {
        CymbalSegmentParams p{};
        p.start = cymbal_uint(segment.start);
        p.length = cymbal_uint(segment.length);
        p.strikeBegin = segment.strikeBegin;
        p.strikeEnd = segment.strikeEnd;
        p.modeCount = cymbal_uint(modeCount_);
        p.stride = cymbal_uint(maxBlockSize_);
        p.bloomOn = bloomOn_ ? 1u : 0u;
        p.tickAtStart = segment.tickAtStart ? 1u : 0u;
        p.choking = segment.choking ? 1u : 0u;
        p.dt = float(1.0 / sampleRate_);
        p.noiseInput = coefficients_.noiseInput();
        encoder.setPipeline(advancePipeline_);
        encoder.setBuffer(state_, 0);
        encoder.setBuffer(control_, 2);
        encoder.setBuffer(consts_, 5);
        encoder.setBuffer(attenuation_, 6);
        encoder.setBuffer(strikeOffset_, 7);
        encoder.setBuffer(strikeGain_, 8);
        encoder.setBuffer(partial_, 9);
        encoder.setConstants(p, 10);
        encoder.dispatchThreadgroups(modeCount_ / CYMBAL_THREADGROUP, CYMBAL_THREADGROUP);
    }

    void encodeSum(GpuEncoder& encoder)
    {
        const NSUInteger count = NSUInteger(to_ - from_);
        const CymbalSumParams p{cymbal_uint(from_), cymbal_uint(count), cymbal_uint(simdCount_),
                                cymbal_uint(maxBlockSize_)};
        encoder.setPipeline(sumPipeline_);
        encoder.setBuffer(partial_, 9);
        encoder.setBuffer(out_, 11);
        encoder.setConstants(p, 12);
        encoder.dispatchThreads(count);
    }

    // The fill's noise doesn't depend on the Modes.
    void whileGpuRuns() override
    {
        if (bloomOn_)
            for (int i = from_; i < to_; ++i)
                fill_.next(filtered_[std::size_t(i)]);
    }

    // The Modes' sum plus the fill and the tick, in the CPU Model's expression.
    void mix(float* out)
    {
        const auto* modes = static_cast<const float*>(out_.contents);
        const auto* segFill = static_cast<const float*>(segFill_.contents);
        std::size_t index = 0;
        for (const Segment& segment : segments_) {
            if (segment.controlStart && index > 0)
                silence_.atControlBlock();  // never yet: walk() stopped short of one that could be
            if (segment.tickAtStart)
                for (std::size_t s = 0; s < kStages; ++s)
                    fillAmp_[s] = segFill[index * CYMBAL_STAGES + s];
            for (int i = segment.start; i < segment.start + segment.length; ++i) {
                const std::size_t n = std::size_t(i);
                if (bloomOn_) {
                    double fill = 0.0;
                    for (std::size_t s = 0; s < kStages; ++s) {
                        if (!table_.fillOn[s])
                            continue;
                        fill += double(fillAmp_[s]) * table_.fillNorm[s] * filtered_[n][s];
                    }
                    out[i] = (modes[n] + float(fill)) + tickSamples_[n];
                } else {
                    out[i] = modes[n] + tickSamples_[n];
                }
            }
            silence_.hear(out + segment.start, segment.length);
            ++index;
        }
    }

    const std::shared_ptr<const DrumData> owner_;  // first, so that it goes last: keeps data loaded at run time
    const DrumData& data_;
    const CymbalMods mods_;  // the eight modifiers (ModalCymbal.h)
    id<MTLComputePipelineState> controlPipeline_ = nil;
    id<MTLComputePipelineState> advancePipeline_ = nil;
    id<MTLComputePipelineState> sumPipeline_ = nil;

    bool prepared_ = false;
    double sampleRate_ = 48000.0;
    int maxBlockSize_ = 0;
    std::size_t modeCount_ = 0;   // the bank padded to CYMBAL_THREADGROUP
    std::size_t simdCount_ = 0;   // partial-sum rows

    Bank table_;               // the per-Mode constants (ModalCymbal.h)
    ModalBank coefficients_;   // the CPU Model's bank, for its coefficients only
    BloomReferences refs_;
    ChokeRamp choke_;
    TickVoice tick_;
    FillNoise fill_;
    Silence silence_;

    id<MTLBuffer> consts_ = nil, state_ = nil, stage1_ = nil, control_ = nil, segFill_ = nil;
    id<MTLBuffer> attenuation_ = nil, strikeOffset_ = nil, strikeGain_ = nil, partial_ = nil, out_ = nil;

    // The block in progress. The command buffer in progress renders its samples [from_, to_).
    float* blockOut_ = nullptr;
    int blockSamples_ = 0;
    std::span<const ModelEvent> blockEvents_;
    ModelParams blockParams_;
    std::size_t nextEvent_ = 0;
    int from_ = 0, to_ = 0;

    std::vector<Segment> segments_;                       // this command buffer's segments
    std::vector<Stage> stages_;                           // and its stages, each to run after the one before it
    std::vector<float> tickSamples_;                      // the block's tick, per sample
    std::vector<std::array<double, kStages>> filtered_;   // the block's fill noise, per sample and stage
    std::vector<float> gainScratch_;                      // a Strike's per-Mode gains
    std::array<float, kStages> fillAmp_{};                // the fill levels in force (the last control block's)

    float appliedDecayScale_ = -1.0f;
    double appliedSpread_ = 0.0;
    double bloomLevel_ = 1.0;
    bool bloomOn_ = true;
    int controlRemaining_ = 0;
    bool idle_ = false;           // stopped until the next Strike
};

id<MTLComputePipelineState> makePipeline(MetalBridge& bridge, NSString* name, std::string* error)
{
    id<MTLFunction> function = [bridge.library() newFunctionWithName:name];
    if (function == nil) {
        *error = std::string("Metal: kernel '") + name.UTF8String + "' is missing from the embedded library";
        return nil;
    }
    NSError* nsError = nil;
    id<MTLComputePipelineState> pipeline = [bridge.device() newComputePipelineStateWithFunction:function
                                                                                          error:&nsError];
    if (pipeline == nil) {
        const char* text = nsError != nil ? nsError.localizedDescription.UTF8String : nullptr;
        *error = std::string("Metal: could not build the '") + name.UTF8String +
                 "' pipeline: " + (text != nullptr ? text : "unknown error");
    }
    return pipeline;
}

} // namespace

std::unique_ptr<DrumModel> createModalCymbalModel(std::shared_ptr<const DrumData> data,
                                                  std::shared_ptr<MetalBridge> bridge, std::string* errorOut)
{
    auto fail = [errorOut](std::string message) -> std::unique_ptr<DrumModel> {
        if (errorOut != nullptr)
            *errorOut = std::move(message);
        return nullptr;
    };
    if (!bridge)
        return fail("modal_cymbal: no Metal bridge");

    @autoreleasepool {
        std::string error;
        id<MTLComputePipelineState> control = makePipeline(*bridge, @"cymbal_control", &error);
        if (control == nil)
            return fail(error);
        id<MTLComputePipelineState> advance = makePipeline(*bridge, @"cymbal_advance", &error);
        if (advance == nil)
            return fail(error);
        id<MTLComputePipelineState> sum = makePipeline(*bridge, @"cymbal_sum", &error);
        if (sum == nil)
            return fail(error);
        // The kernels sum per SIMD-group of 32 and run 64 Modes per threadgroup.
        if (advance.threadExecutionWidth != CYMBAL_SIMD || control.threadExecutionWidth != CYMBAL_SIMD ||
            advance.maxTotalThreadsPerThreadgroup < CYMBAL_THREADGROUP)
            return fail("modal_cymbal: this GPU's SIMD-groups are not 32 wide");
        return std::make_unique<ModalCymbalModel>(std::move(data), std::move(bridge), control, advance, sum);
    }
}

} // namespace drum::models
