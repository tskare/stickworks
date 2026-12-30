#pragma once

// Shared Metal infrastructure (device, render queue, embedded shader library, optional keep-busy filler).
// Private to drum_core (.mm files only); hosts never include Metal headers.

#ifndef __OBJC__
#error "MetalBridge.h is Objective-C++: include it only from .mm files inside drum_core"
#endif
#if !__has_feature(objc_arc)
#error "MetalBridge.h needs ARC: compile with -fobjc-arc"
#endif

#import <Metal/Metal.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace drum {

class MetalBridge {
public:
    // Initializes device, queue, and embedded shader library off the audio thread. Returns nullptr on failure.
    static std::shared_ptr<MetalBridge> create(std::string* errorOut);

    ~MetalBridge();
    MetalBridge(const MetalBridge&) = delete;
    MetalBridge& operator=(const MetalBridge&) = delete;

    id<MTLDevice> device() const { return device_; }
    id<MTLLibrary> library() const { return library_; }

    // Enables/disables the opt-in keep-busy filler on a second command queue (off by default).
    bool setKeepBusy(bool enabled, std::string* errorOut = nullptr);

private:
    // Queue is private to GpuBatch so Models cannot submit their own command buffers.
    friend class GpuBatch;
    id<MTLCommandQueue> queue() const { return queue_; }

    MetalBridge() = default;
    void keepBusyLoop();

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;

    std::mutex keepBusyMutex_;  // serializes setKeepBusy(); never touched by a render thread
    std::thread keepBusyThread_;
    std::atomic<bool> keepBusyRunning_{false};
    id<MTLCommandQueue> fillQueue_ = nil;
    id<MTLComputePipelineState> fillPipeline_ = nil;
    id<MTLBuffer> fillBuffer_ = nil;
};

} // namespace drum
