#pragma once

// Batches multiple GPU Models into one concurrent Metal command buffer per block (one commit, one wait).
// A Model's standalone render() runs a batch of one, so standalone and batched output are bit-identical.
// Stages from all Models run concurrently within each stage index, separated by MTLBarrierScopeBuffers.
// Private to drum_core; hosts go through KitRenderer.h.

#include "DrumModel.h"
#include "MetalBridge.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace drum {

// Thin state-deduplicating wrapper around a shared concurrent MTLComputeCommandEncoder.
class GpuEncoder {
public:
    explicit GpuEncoder(id<MTLComputeCommandEncoder> encoder) : encoder_(encoder) {}

    void setPipeline(id<MTLComputePipelineState> pipeline)
    {
        if (pipeline == pipeline_)
            return;
        pipeline_ = pipeline;
        [encoder_ setComputePipelineState:pipeline];
    }
    void setBuffer(id<MTLBuffer> buffer, NSUInteger index)
    {
        if (buffer == buffers_[index])
            return;
        buffers_[index] = buffer;
        [encoder_ setBuffer:buffer offset:0 atIndex:index];
    }
    template <typename T>
    void setConstants(const T& constants, NSUInteger index)
    {
        buffers_[index] = nil;
        [encoder_ setBytes:&constants length:sizeof(T) atIndex:index];
    }
    void dispatchThreadgroups(NSUInteger groups, NSUInteger threadsPerGroup)
    {
        [encoder_ dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threadsPerGroup, 1, 1)];
    }
    void dispatchThreads(NSUInteger threads)
    {
        const NSUInteger width = std::min<NSUInteger>(pipeline_.maxTotalThreadsPerThreadgroup, threads);
        [encoder_ dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    }

private:
    static constexpr std::size_t kBufferIndices = 31;  // Metal buffer binding table limit
    id<MTLComputeCommandEncoder> encoder_;
    __unsafe_unretained id<MTLComputePipelineState> pipeline_ = nil;
    __unsafe_unretained id<MTLBuffer> buffers_[kBufferIndices] = {};
};

class GpuBlockModel : public DrumModel {
public:
    void render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params) final;
    double lastGpuTimeSeconds() const final { return gpuSeconds_; }

protected:
    explicit GpuBlockModel(std::shared_ptr<MetalBridge> bridge) : bridge_(std::move(bridge)) {}

    MetalBridge& bridge() const { return *bridge_; }

    // Per-block lifecycle called by GpuBatch (must not allocate or lock):
    //   beginBlock -> [prepareGpu -> encodeStage(0..N-1) -> whileGpuRuns -> finishGpu]* until prepareGpu() == 0.
    virtual void beginBlock(float* out, int numSamples, std::span<const ModelEvent> events,
                            const ModelParams& params) = 0;
    virtual int prepareGpu() = 0;
    virtual void encodeStage(GpuEncoder& encoder, int stage) = 0;
    virtual void whileGpuRuns() {}
    virtual void finishGpu(bool ok) = 0;

    double gpuSeconds_ = 0.0;

private:
    friend class GpuBatch;
    std::shared_ptr<MetalBridge> bridge_;
};

class GpuBatch {
public:
    static constexpr std::size_t kMaxModels = 64;

    bool add(GpuBlockModel& model, float* out, int numSamples, std::span<const ModelEvent> events,
             const ModelParams& params);
    void commit();
    bool finish();

    struct Totals {
        std::atomic<std::uint64_t> commits{0}, waits{0}, failures{0}, gpuNanoseconds{0}, waitNanoseconds{0};
    };
    static Totals& totals();

    // Test fault injection counters (simulates command-buffer allocation failure or GPU error status).
    struct Faults {
        std::atomic<int> neverRun{0}, runButFail{0};
    };
    static Faults& faults();

private:
    void submit();
    bool wait();

    std::array<GpuBlockModel*, kMaxModels> models_{};
    std::array<int, kMaxModels> stages_{};
    std::size_t count_ = 0;
    id<MTLCommandBuffer> commandBuffer_ = nil;
};

} // namespace drum
