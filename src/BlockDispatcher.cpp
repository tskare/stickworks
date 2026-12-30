#include "BlockDispatcher.h"

#include <algorithm>

BlockDispatcher::BlockDispatcher() : juce::Thread("Stickworks render"), wake_(dispatch_semaphore_create(0)) {}

BlockDispatcher::~BlockDispatcher()
{
    stop();
    dispatch_release(wake_);
}

bool BlockDispatcher::start(double sampleRate, int blockSize, int latencyBlocks, RenderFunction render)
{
    stop();
    if (sampleRate <= 0.0 || !std::isfinite(sampleRate) || blockSize <= 0 || !render)
        return false;

    render_ = std::move(render);
    blockSize_ = blockSize;
    latency_ = std::clamp(latencyBlocks, kMinLatencyBlocks, kMaxLatencyBlocks);
    for (int i = 0; i <= kMaxLatencyBlocks; ++i) {
        const auto slot = std::size_t(i);
        const std::size_t size = i <= latency_ ? std::size_t(blockSize) : 0;
        buffersL_[slot].assign(size, 0.0f);
        buffersR_[slot].assign(size, 0.0f);
        tags_[slot].store(-1, std::memory_order_relaxed);
    }
    requestFifo_.reset();
    workgroupFifo_.reset();
    for (auto& workgroup : workgroups_)
        workgroup.reset();
    nextBlock_ = 0;
    heldCount_ = 0;
    carriedCount_ = 0;
    currentBlock_.store(-1, std::memory_order_relaxed);
    finished_.store(0, std::memory_order_relaxed);

    // macOS refuses a computation time over 50 ms, and JUCE then fails to start the thread. Blocks that long (2,400
    // samples at 48 kHz) ask for 50 ms of every block.
    const double periodMs = 1000.0 * blockSize / sampleRate;
    if (!startRealtimeThread(RealtimeOptions{}
                                 .withApproximateAudioProcessingTime(blockSize, sampleRate)
                                 .withProcessingTimeMs(std::min(periodMs, 50.0))))
        return false;
    running_.store(true, std::memory_order_release);
    return true;
}

void BlockDispatcher::stop()
{
    running_.store(false, std::memory_order_release);
    // stopThread()'s own notify() doesn't reach the semaphore the worker waits on.
    signalThreadShouldExit();
    dispatch_semaphore_signal(wake_);
    stopThread(-1);  // however long the block takes: killing a thread that holds Metal objects isn't safe
    while (dispatch_semaphore_wait(wake_, DISPATCH_TIME_NOW) == 0) {
        // Leftover signals, so that the next worker starts asleep.
    }
    inWorkgroup_.store(false, std::memory_order_relaxed);
}

bool BlockDispatcher::process(float* outL, float* outR, int numSamples, std::span<const drum::KitEvent> events,
                              const drum::KitBlockSnapshot& snapshot) noexcept
{
    if (!isRunning())
        return false;

    if (numSamples != blockSize_) {
        sizeMismatches_.fetch_add(1, std::memory_order_relaxed);
        for (drum::KitEvent event : events) {
            if (heldCount_ == held_.size()) {
                droppedEvents_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            event.event.sampleOffset = 0;
            held_[heldCount_++] = event;
        }
        return false;
    }

    const std::int64_t block = nextBlock_++;
    currentBlock_.store(block, std::memory_order_release);

    {
        const auto write = requestFifo_.write(1);
        if (write.blockSize1 == 1) {
            Request& request = requests_[std::size_t(write.startIndex1)];
            request.block = block;
            request.snapshot = snapshot;
            std::copy_n(held_.begin(), heldCount_, request.events.begin());
            const std::size_t taken = std::min(events.size(), kMaxEvents - heldCount_);
            std::copy_n(events.begin(), taken, request.events.begin() + std::ptrdiff_t(heldCount_));
            request.eventCount = heldCount_ + taken;
            if (taken < events.size())
                droppedEvents_.fetch_add(events.size() - taken, std::memory_order_relaxed);
        } else {
            droppedRequests_.fetch_add(1, std::memory_order_relaxed);
            droppedEvents_.fetch_add(events.size() + heldCount_, std::memory_order_relaxed);
        }
        heldCount_ = 0;
    }
    dispatch_semaphore_signal(wake_);

    const std::int64_t due = block - latency_;
    if (due < 0)
        return false;  // the first K callbacks: nothing is due yet
    const std::size_t slot = std::size_t(due % (latency_ + 1));
    if (tags_[slot].load(std::memory_order_acquire) != due) {
        lateBlocks_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    std::copy_n(buffersL_[slot].begin(), numSamples, outL);
    std::copy_n(buffersR_[slot].begin(), numSamples, outR);
    return true;
}

void BlockDispatcher::setWorkgroup(const juce::AudioWorkgroup& workgroup) noexcept
{
    if (!isRunning())
        return;
    // Copying only retains the workgroup: the worker has emptied the slot. Full only if the device changes its
    // workgroup seven times during one block; the worker then keeps the last one it was told of.
    const auto write = workgroupFifo_.write(1);
    if (write.blockSize1 == 1)
        workgroups_[std::size_t(write.startIndex1)] = workgroup;
}

void BlockDispatcher::run()
{
    juce::WorkgroupToken token;  // left on this thread, when run() returns
    while (true) {
        dispatch_semaphore_wait(wake_, DISPATCH_TIME_FOREVER);
        while (!threadShouldExit() && requestFifo_.getNumReady() > 0) {
            joinWorkgroup(token);
            const auto read = requestFifo_.read(1);
            serve(requests_[std::size_t(read.startIndex1)]);
        }
        if (threadShouldExit())
            return;
    }
}

void BlockDispatcher::serve(const Request& request)
{
    // Callback block + K plays this block. Once it has begun, the block is late: skip it, so that a backlog costs no
    // more silence than the stall itself (ticket 07). Its events go into the next block rendered, at sample 0; that
    // request's own parameters are newer than these.
    if (currentBlock_.load(std::memory_order_acquire) >= request.block + latency_) {
        for (std::size_t i = 0; i < request.eventCount; ++i) {
            if (carriedCount_ == kMaxEvents) {
                droppedEvents_.fetch_add(request.eventCount - i, std::memory_order_relaxed);
                break;
            }
            events_[carriedCount_] = request.events[i];
            events_[carriedCount_++].event.sampleOffset = 0;
        }
        skippedBlocks_.fetch_add(1, std::memory_order_relaxed);
    } else {
        std::copy_n(request.events.begin(), request.eventCount, events_.begin() + std::ptrdiff_t(carriedCount_));
        const std::size_t count = carriedCount_ + request.eventCount;
        carriedCount_ = 0;
        const std::size_t slot = std::size_t(request.block % (latency_ + 1));
        render_(buffersL_[slot].data(), buffersR_[slot].data(), blockSize_,
                std::span<const drum::KitEvent>(events_.data(), count), request.snapshot);
        tags_[slot].store(request.block, std::memory_order_release);
    }
    finished_.fetch_add(1, std::memory_order_release);
}

void BlockDispatcher::joinWorkgroup(juce::WorkgroupToken& token)
{
    while (workgroupFifo_.getNumReady() > 0) {
        juce::AudioWorkgroup workgroup;
        {
            const auto read = workgroupFifo_.read(1);
            workgroup = std::move(workgroups_[std::size_t(read.startIndex1)]);
            workgroups_[std::size_t(read.startIndex1)].reset();  // so the audio thread never releases one
        }
        workgroup.join(token);  // leaves the old one first; an empty workgroup only leaves
        inWorkgroup_.store(bool(token), std::memory_order_relaxed);
    }
}

BlockDispatcher::Stats BlockDispatcher::stats() const noexcept
{
    Stats s;
    s.lateBlocks = lateBlocks_.load(std::memory_order_relaxed);
    s.sizeMismatches = sizeMismatches_.load(std::memory_order_relaxed);
    s.droppedRequests = droppedRequests_.load(std::memory_order_relaxed);
    s.droppedEvents = droppedEvents_.load(std::memory_order_relaxed);
    s.skippedBlocks = skippedBlocks_.load(std::memory_order_relaxed);
    s.finished = finished_.load(std::memory_order_acquire);
    s.inWorkgroup = inWorkgroup_.load(std::memory_order_relaxed);
    return s;
}
