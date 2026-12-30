#pragma once

// Pure C++20 facade over GpuBatch: renders all GPU Models in a kit with one command buffer per block.
// Outputs are bit-identical to each Model's standalone render().

#include "DrumModel.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <span>

namespace drum {

class KitRenderer {
public:
    KitRenderer();
    ~KitRenderer();
    KitRenderer(const KitRenderer&) = delete;
    KitRenderer& operator=(const KitRenderer&) = delete;

    // Render-thread per-block lifecycle: add() each Model, commit(), run CPU Models, finish().
    // add() returns false for CPU Models (or when batching is disabled); `out` and `events` must outlive finish().
    bool add(DrumModel& model, float* out, int numSamples, std::span<const ModelEvent> events,
             const ModelParams& params);
    void commit();
    void finish();

    void setBatching(bool on) { batching_ = on; }

    std::uint64_t failedBlocks() const noexcept { return failedBlocks_.load(std::memory_order_relaxed); }

private:
    struct Batch;
    std::unique_ptr<Batch> batch_;
    bool batching_ = true;
    std::atomic<std::uint64_t> failedBlocks_{0};
};

// Process-wide GPU dispatch counters (excluding the keep-busy filler). Thread-safe.
struct GpuCounters {
    std::uint64_t commits = 0;
    std::uint64_t waits = 0;
    std::uint64_t failures = 0;
    double gpuSeconds = 0.0;
    double waitSeconds = 0.0;
};
GpuCounters gpuCounters() noexcept;

// Test fault injection: forces the next `count` command buffers to fail.
enum class GpuFault { NeverRuns, RunsButFails };
void injectGpuFaults(GpuFault fault, int count) noexcept;

} // namespace drum
