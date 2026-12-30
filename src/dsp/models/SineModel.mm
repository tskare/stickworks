// 440 Hz GPU test-tone Model (Strike starts at phase 0, Choke ramps linearly to silence over 5 ms).
// Factory: createSineModel().

#include "DrumModel.h"
#include "GpuBatch.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <string>

namespace drum::models {
namespace {

constexpr double kFrequencyHz = 440.0;
constexpr double kTwoPi = 2.0 * std::numbers::pi;
constexpr double kChokeSeconds = 0.005;

class SineModel final : public GpuBlockModel {
public:
    SineModel(std::shared_ptr<MetalBridge> bridge, id<MTLComputePipelineState> pipeline)
        : GpuBlockModel(std::move(bridge)), pipeline_(pipeline)
    {
    }

    void prepare(double sampleRate, int maxBlockSize) override
    {
        phaseBuffer_ = nil;
        ampBuffer_ = nil;
        outBuffer_ = nil;
        maxBlockSize_ = 0;
        sampleRate_ = 0.0;
        reset();

        if (sampleRate <= 0.0 || !std::isfinite(sampleRate) || maxBlockSize <= 0)
            return;

        const NSUInteger bytes = NSUInteger(maxBlockSize) * sizeof(float);
        id<MTLDevice> device = bridge().device();
        phaseBuffer_ = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        ampBuffer_ = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        outBuffer_ = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (phaseBuffer_ == nil || ampBuffer_ == nil || outBuffer_ == nil) {
            phaseBuffer_ = nil;
            ampBuffer_ = nil;
            outBuffer_ = nil;
            return;
        }
        phaseBuffer_.label = @"sine.phase";
        ampBuffer_.label = @"sine.amp";
        outBuffer_.label = @"sine.out";

        sampleRate_ = sampleRate;
        maxBlockSize_ = maxBlockSize;
        phaseIncrement_ = kTwoPi * kFrequencyHz / sampleRate_;
        chokeSamples_ = std::max(1.0f, std::round(float(kChokeSeconds * sampleRate_)));
    }

    void reset() override
    {
        phase_ = 0.0;
        amp_ = 0.0f;
        active_ = false;
        choking_ = false;
        chokeStep_ = 0.0f;
        gpuSeconds_ = 0.0;
    }

private:
    void beginBlock(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams&) override
    {
        blockOut_ = out;
        blockSamples_ = 0;
        if (numSamples <= 0)
            return;
        if (numSamples > maxBlockSize_ || outBuffer_ == nil) {
            std::fill_n(out, numSamples, 0.0f);
            return;
        }

        auto* phases = static_cast<float*>(phaseBuffer_.contents);
        auto* amps = static_cast<float*>(ampBuffer_.contents);

        std::size_t next = 0;
        for (int n = 0; n < numSamples; ++n) {
            while (next < events.size() && std::clamp(events[next].sampleOffset, 0, numSamples - 1) <= n)
                applyEvent(events[next++]);

            phases[n] = static_cast<float>(phase_);
            amps[n] = active_ ? amp_ : 0.0f;

            if (active_) {
                phase_ += phaseIncrement_;
                if (phase_ >= kTwoPi)
                    phase_ -= kTwoPi;
            }
            if (choking_) {
                amp_ = std::max(0.0f, amp_ - chokeStep_);
                if (amp_ <= 0.0f) {
                    active_ = false;
                    choking_ = false;
                }
            }
        }

        blockSamples_ = numSamples;
    }

    int prepareGpu() override { return blockSamples_ > 0 ? 1 : 0; }

    void encodeStage(GpuEncoder& encoder, int /*stage*/) override
    {
        const uint32_t count = static_cast<uint32_t>(blockSamples_);
        encoder.setPipeline(pipeline_);
        encoder.setBuffer(phaseBuffer_, 0);
        encoder.setBuffer(ampBuffer_, 1);
        encoder.setBuffer(outBuffer_, 2);
        encoder.setConstants(count, 3);
        encoder.dispatchThreads(count);
    }

    void finishGpu(bool ok) override
    {
        if (ok)
            std::memcpy(blockOut_, outBuffer_.contents, std::size_t(blockSamples_) * sizeof(float));
        else
            std::fill_n(blockOut_, blockSamples_, 0.0f);  // never copy stale data out of a failed block
        blockSamples_ = 0;
    }

    void applyEvent(const ModelEvent& event)
    {
        switch (event.type) {
        case ModelEventType::Strike:
            // A Strike ends any Choke and starts the sine afresh from phase 0 at its exact sample.
            choking_ = false;
            active_ = true;
            amp_ = std::isfinite(event.velocity) ? std::clamp(event.velocity, 0.0f, 1.0f) : 0.0f;
            phase_ = 0.0;
            break;
        case ModelEventType::Choke:
            // A later Choke ramps in afresh from the current level.
            if (active_) {
                choking_ = true;
                chokeStep_ = amp_ / chokeSamples_;
            }
            break;
        case ModelEventType::Control:
        case ModelEventType::Release:
            break;  // not for this Model
        }
    }

    id<MTLComputePipelineState> pipeline_ = nil;
    id<MTLBuffer> phaseBuffer_ = nil;
    id<MTLBuffer> ampBuffer_ = nil;
    id<MTLBuffer> outBuffer_ = nil;

    double sampleRate_ = 0.0;
    int maxBlockSize_ = 0;
    double phaseIncrement_ = 0.0;
    float chokeSamples_ = 1.0f;

    double phase_ = 0.0;
    float amp_ = 0.0f;
    bool active_ = false;
    bool choking_ = false;
    float chokeStep_ = 0.0f;

    float* blockOut_ = nullptr;
    int blockSamples_ = 0;  // still to be rendered by the GPU
};

} // namespace

std::unique_ptr<DrumModel> createSineModel(std::shared_ptr<MetalBridge> bridge, std::string* errorOut)
{
    auto fail = [errorOut](std::string message) -> std::unique_ptr<DrumModel> {
        if (errorOut != nullptr)
            *errorOut = std::move(message);
        return nullptr;
    };
    if (!bridge)
        return fail("sine: no Metal bridge");

    @autoreleasepool {
        id<MTLFunction> function = [bridge->library() newFunctionWithName:@"sine_render"];
        if (function == nil)
            return fail("Metal: kernel 'sine_render' is missing from the embedded library");
        NSError* error = nil;
        id<MTLComputePipelineState> pipeline = [bridge->device() newComputePipelineStateWithFunction:function
                                                                                               error:&error];
        if (pipeline == nil) {
            const char* text = error != nil ? error.localizedDescription.UTF8String : nullptr;
            return fail(std::string("Metal: could not build the 'sine_render' pipeline: ") +
                        (text != nullptr ? text : "unknown error"));
        }
        return std::make_unique<SineModel>(std::move(bridge), pipeline);
    }
}

} // namespace drum::models
