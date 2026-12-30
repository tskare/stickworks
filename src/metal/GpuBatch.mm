#include "GpuBatch.h"

#include "ScopedFlushDenormals.h"

#include <algorithm>
#include <time.h>

namespace drum {
namespace {

std::uint64_t nanoseconds() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// Takes one of `count` left, if there is any.
bool takeOne(std::atomic<int>& count)
{
    int left = count.load(std::memory_order_relaxed);
    while (left > 0)
        if (count.compare_exchange_weak(left, left - 1, std::memory_order_relaxed))
            return true;
    return false;
}

} // namespace

GpuBatch::Totals& GpuBatch::totals()
{
    static Totals totals;
    return totals;
}

GpuBatch::Faults& GpuBatch::faults()
{
    static Faults faults;
    return faults;
}

void GpuBlockModel::render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params)
{
    GpuBatch alone;
    alone.add(*this, out, numSamples, events, params);
    alone.commit();
    alone.finish();
}

bool GpuBatch::add(GpuBlockModel& model, float* out, int numSamples, std::span<const ModelEvent> events,
                   const ModelParams& params)
{
    if (count_ == kMaxModels)
        return false;
    ScopedFlushDenormals flushDenormals;
    model.gpuSeconds_ = 0.0;
    model.beginBlock(out, numSamples, events, params);
    models_[count_++] = &model;
    return true;
}

void GpuBatch::commit()
{
    ScopedFlushDenormals flushDenormals;
    submit();
}

bool GpuBatch::finish()
{
    ScopedFlushDenormals flushDenormals;
    bool allOk = true;
    while (count_ > 0) {
        for (std::size_t i = 0; i < count_; ++i)
            models_[i]->whileGpuRuns();
        const bool ok = wait();
        for (std::size_t i = 0; i < count_; ++i)
            models_[i]->finishGpu(ok);
        allOk = allOk && ok;
        submit();  // the next round, for the Models that aren't at the block's end yet
    }
    return allOk;
}

// One command buffer for every Model that still needs one; those whose block is over leave the batch.
void GpuBatch::submit()
{
    std::size_t left = 0;
    int stageCount = 0;
    for (std::size_t i = 0; i < count_; ++i) {
        const int stages = models_[i]->prepareGpu();
        if (stages == 0)
            continue;
        models_[left] = models_[i];
        stages_[left++] = stages;
        stageCount = std::max(stageCount, stages);
    }
    count_ = left;
    if (count_ == 0 || takeOne(faults().neverRun))
        return;

    @autoreleasepool {
        id<MTLCommandBuffer> commandBuffer = [models_[0]->bridge().queue() commandBuffer];
        id<MTLComputeCommandEncoder> encoder =
            [commandBuffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (encoder == nil)
            return;  // out of memory: wait() reports the failure
        GpuEncoder shared(encoder);
        for (int stage = 0; stage < stageCount; ++stage) {
            if (stage > 0)
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            for (std::size_t i = 0; i < count_; ++i)
                if (stage < stages_[i])
                    models_[i]->encodeStage(shared, stage);
        }
        [encoder endEncoding];
        [commandBuffer commit];
        commandBuffer_ = commandBuffer;
        totals().commits.fetch_add(1, std::memory_order_relaxed);
    }
}

bool GpuBatch::wait()
{
    Totals& total = totals();
    if (commandBuffer_ == nil) {
        total.failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    @autoreleasepool {
        const std::uint64_t before = nanoseconds();
        [commandBuffer_ waitUntilCompleted];
        total.waitNanoseconds.fetch_add(nanoseconds() - before, std::memory_order_relaxed);
        total.waits.fetch_add(1, std::memory_order_relaxed);

        const bool ok = commandBuffer_.status == MTLCommandBufferStatusCompleted && commandBuffer_.error == nil &&
                        !takeOne(faults().runButFail);
        if (ok) {
            const double seconds = std::max(0.0, commandBuffer_.GPUEndTime - commandBuffer_.GPUStartTime);
            total.gpuNanoseconds.fetch_add(std::uint64_t(seconds * 1e9), std::memory_order_relaxed);
            for (std::size_t i = 0; i < count_; ++i)
                models_[i]->gpuSeconds_ += seconds;
        } else {
            total.failures.fetch_add(1, std::memory_order_relaxed);
        }
        commandBuffer_ = nil;
        return ok;
    }
}

} // namespace drum
