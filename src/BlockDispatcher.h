#pragma once

// Step 2 worker-thread block dispatcher: renders kit blocks asynchronously on a real-time worker and plays
// each block K callbacks later (using K + 1 ring buffers indexed by block % (K + 1)) so the audio thread
// never waits on Metal. Late blocks output silence and are counted; the worker skips overdue requests and
// carries their events at sample 0 into the next rendered block.

#include "KitMixer.h"

#include <juce_audio_basics/juce_audio_basics.h>

#include <dispatch/dispatch.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <span>
#include <type_traits>
#include <vector>

class BlockDispatcher final : private juce::Thread {
public:
    static constexpr int kMinLatencyBlocks = 1;
    static constexpr int kMaxLatencyBlocks = 4;
    static constexpr int kMaxRequests = 32;               // requests waiting for the worker
    static constexpr std::size_t kMaxEvents = 64;         // per request; as many again can be carried into it

    // Renders one stereo block of `numSamples`. Called on the worker only, one block at a time.
    using RenderFunction = std::function<void(float* outL, float* outR, int numSamples,
                                              std::span<const drum::KitEvent> events,
                                              const drum::KitBlockSnapshot& snapshot)>;

    BlockDispatcher();
    ~BlockDispatcher() override;

    // Control plane (call only while process() is stopped, e.g. prepareToPlay / releaseResources).
    bool start(double sampleRate, int blockSize, int latencyBlocks, RenderFunction render);
    void stop();
    bool isRunning() const noexcept { return running_.load(std::memory_order_acquire); }

    // Audio thread (wait-free, lock-free, allocation-free). Returns false when silence should be output.
    bool process(float* outL, float* outR, int numSamples, std::span<const drum::KitEvent> events,
                 const drum::KitBlockSnapshot& snapshot) noexcept;
    void setWorkgroup(const juce::AudioWorkgroup& workgroup) noexcept;

    // Thread-safe counters (cumulative since construction, except `finished` which resets on start()).
    struct Stats {
        std::uint64_t lateBlocks = 0;       // callbacks that played silence because their block wasn't ready
        std::uint64_t sizeMismatches = 0;   // callbacks of another size than start()'s
        std::uint64_t droppedRequests = 0;  // the worker was kMaxRequests behind
        std::uint64_t droppedEvents = 0;    // more than kMaxEvents, or in a dropped request
        std::uint64_t skippedBlocks = 0;    // requests already late when the worker reached them, so not rendered
        std::uint64_t finished = 0;         // requests rendered or skipped since start()
        bool inWorkgroup = false;           // the worker has joined the device's workgroup
    };
    Stats stats() const noexcept;

private:
    // Copied as bytes, into and out of a fixed array: nothing here may own memory.
    struct Request {
        std::int64_t block = 0;
        drum::KitBlockSnapshot snapshot;
        std::array<drum::KitEvent, kMaxEvents> events{};
        std::size_t eventCount = 0;
    };
    static_assert(std::is_trivially_copyable_v<Request> && std::is_standard_layout_v<Request>);

    void run() override;
    void serve(const Request& request);
    void joinWorkgroup(juce::WorkgroupToken& token);

    RenderFunction render_;
    int blockSize_ = 0;
    int latency_ = 2;
    std::atomic<bool> running_{false};
    dispatch_semaphore_t wake_ = nullptr;  // signalled once per request; Thread::notify() would lock a mutex

    // Requests, audio thread to worker. An AbstractFifo of size n holds n - 1.
    juce::AbstractFifo requestFifo_{kMaxRequests + 1};
    std::array<Request, kMaxRequests + 1> requests_{};

    // The K + 1 block buffers. A tag is stored after its buffer is written and read before it is copied.
    std::array<std::vector<float>, kMaxLatencyBlocks + 1> buffersL_, buffersR_;
    std::array<std::atomic<std::int64_t>, kMaxLatencyBlocks + 1> tags_{};

    // Audio thread.
    std::int64_t nextBlock_ = 0;
    std::array<drum::KitEvent, kMaxEvents> held_{};  // events of mismatched callbacks, for the next request
    std::size_t heldCount_ = 0;
    std::atomic<std::int64_t> currentBlock_{-1};       // the callback in progress, for the worker's lateness check

    // Worker.
    std::array<drum::KitEvent, 2 * kMaxEvents> events_{};  // carried events first, then the request's
    static_assert(2 * kMaxEvents <= drum::kMaxKitEvents);
    std::size_t carriedCount_ = 0;

    // Workgroup changes, audio thread to worker.
    juce::AbstractFifo workgroupFifo_{8};
    std::array<juce::AudioWorkgroup, 8> workgroups_;

    std::atomic<std::uint64_t> lateBlocks_{0}, sizeMismatches_{0}, droppedRequests_{0}, droppedEvents_{0},
        skippedBlocks_{0}, finished_{0};
    std::atomic<bool> inWorkgroup_{false};

    JUCE_DECLARE_NON_COPYABLE(BlockDispatcher)
};
