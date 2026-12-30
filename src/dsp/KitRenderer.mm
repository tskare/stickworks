#include "KitRenderer.h"

#include "GpuBatch.h"
#include "KitLayout.h"

namespace drum {

static_assert(GpuBatch::kMaxModels >= 2 * std::size_t(kTotalKitSlots), "every slot's Model, and its outgoing one");

struct KitRenderer::Batch {
    GpuBatch gpu;
};

KitRenderer::KitRenderer() : batch_(std::make_unique<Batch>()) {}
KitRenderer::~KitRenderer() = default;

bool KitRenderer::add(DrumModel& model, float* out, int numSamples, std::span<const ModelEvent> events,
                      const ModelParams& params)
{
    if (!batching_)
        return false;
    // Asked afresh for each block: a remembered answer could outlive its Model and meet another at the same address.
    // The cast neither locks nor allocates.
    auto* gpuModel = dynamic_cast<GpuBlockModel*>(&model);
    return gpuModel != nullptr && batch_->gpu.add(*gpuModel, out, numSamples, events, params);
}

void KitRenderer::commit() { batch_->gpu.commit(); }

void KitRenderer::finish()
{
    if (!batch_->gpu.finish())
        failedBlocks_.fetch_add(1, std::memory_order_relaxed);
}

GpuCounters gpuCounters() noexcept
{
    const GpuBatch::Totals& t = GpuBatch::totals();
    const auto read = [](const std::atomic<std::uint64_t>& v) { return v.load(std::memory_order_relaxed); };
    return {read(t.commits), read(t.waits), read(t.failures), double(read(t.gpuNanoseconds)) * 1e-9,
            double(read(t.waitNanoseconds)) * 1e-9};
}

void injectGpuFaults(GpuFault fault, int count) noexcept
{
    GpuBatch::Faults& f = GpuBatch::faults();
    (fault == GpuFault::NeverRuns ? f.neverRun : f.runButFail).store(count, std::memory_order_relaxed);
}

} // namespace drum
