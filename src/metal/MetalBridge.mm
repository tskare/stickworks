#include "MetalBridge.h"

#include <dispatch/dispatch.h>
#include <pthread/qos.h>

#include <cstddef>
#include <cstdint>

namespace drum::metal {
// Defined in the build's generated embedded_metallib.cpp (cmake/embed_binary.cmake).
extern const std::uint8_t kShadersMetallib[];
extern const std::size_t kShadersMetallibSize;
} // namespace drum::metal

namespace drum {
namespace {

// Keep-busy filler shape, from crash-cymbal ticket 07 (prototype 07-step2-stall, `Filler`): 16 threadgroups of 64
// threads per dispatch, 8 dispatches per command buffer, 3 command buffers in flight. Its calibration put a dispatch
// at about 5 us with 29 iterations on the M2 Pro; the fixed count here is close to that, with no calibration.
constexpr NSUInteger kFillThreadgroups = 16;
constexpr NSUInteger kFillThreadsPerGroup = 64;
constexpr int kFillDispatchesPerBuffer = 8;
constexpr long kFillBuffersInFlight = 3;
constexpr uint32_t kFillIterations = 32;

std::string describe(NSError* error)
{
    if (error == nil)
        return "unknown error";
    const char* text = error.localizedDescription.UTF8String;
    return text != nullptr ? std::string(text) : std::string("unknown error");
}

} // namespace

std::shared_ptr<MetalBridge> MetalBridge::create(std::string* errorOut)
{
    auto fail = [errorOut](std::string message) -> std::shared_ptr<MetalBridge> {
        if (errorOut != nullptr)
            *errorOut = std::move(message);
        return nullptr;
    };

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil)
            return fail("Metal: no GPU device is available (MTLCreateSystemDefaultDevice returned nil)");

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil)
            return fail("Metal: could not create a command queue");
        queue.label = @"drum.render";

        if (metal::kShadersMetallibSize == 0)
            return fail("Metal: the embedded shader library is empty");

        // DISPATCH_DATA_DESTRUCTOR_DEFAULT copies the bytes, so the library never points into the static array.
        dispatch_data_t data = dispatch_data_create(metal::kShadersMetallib, metal::kShadersMetallibSize, nullptr,
                                                    DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
        if (library == nil)
            return fail("Metal: could not load the embedded shader library: " + describe(error));

        std::shared_ptr<MetalBridge> bridge(new MetalBridge());
        bridge->device_ = device;
        bridge->queue_ = queue;
        bridge->library_ = library;
        return bridge;
    }
}

MetalBridge::~MetalBridge()
{
    setKeepBusy(false);
}

bool MetalBridge::setKeepBusy(bool enabled, std::string* errorOut)
{
    std::lock_guard<std::mutex> lock(keepBusyMutex_);

    if (!enabled) {
        if (keepBusyThread_.joinable()) {
            keepBusyRunning_.store(false, std::memory_order_release);
            keepBusyThread_.join();
        }
        return true;
    }

    if (keepBusyThread_.joinable())
        return true;

    if (fillPipeline_ == nil) {
        @autoreleasepool {
            id<MTLFunction> function = [library_ newFunctionWithName:@"keep_busy_spin"];
            if (function == nil) {
                if (errorOut != nullptr)
                    *errorOut = "Metal: kernel 'keep_busy_spin' is missing from the embedded library";
                return false;
            }
            NSError* error = nil;
            id<MTLComputePipelineState> pipeline = [device_ newComputePipelineStateWithFunction:function
                                                                                          error:&error];
            id<MTLCommandQueue> fillQueue = [device_ newCommandQueue];
            id<MTLBuffer> buffer = [device_ newBufferWithLength:kFillThreadgroups * kFillThreadsPerGroup * sizeof(float)
                                                        options:MTLResourceStorageModeShared];
            if (pipeline == nil || fillQueue == nil || buffer == nil) {
                if (errorOut != nullptr)
                    *errorOut = "Metal: could not set up the keep-busy filler: " + describe(error);
                return false;
            }
            fillQueue.label = @"drum.keep-busy";
            fillPipeline_ = pipeline;
            fillQueue_ = fillQueue;
            fillBuffer_ = buffer;
        }
    }

    keepBusyRunning_.store(true, std::memory_order_release);
    keepBusyThread_ = std::thread([this] { keepBusyLoop(); });
    return true;
}

void MetalBridge::keepBusyLoop()
{
    pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, 0);

    // Each in-flight command buffer holds one slot; its completion handler gives the slot back.
    dispatch_semaphore_t slots = dispatch_semaphore_create(kFillBuffersInFlight);
    const uint32_t iterations = kFillIterations;

    while (keepBusyRunning_.load(std::memory_order_acquire)) {
        dispatch_semaphore_wait(slots, DISPATCH_TIME_FOREVER);
        @autoreleasepool {
            id<MTLCommandBuffer> commandBuffer = [fillQueue_ commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
            if (commandBuffer == nil || encoder == nil) {
                dispatch_semaphore_signal(slots);
                break;
            }
            [encoder setComputePipelineState:fillPipeline_];
            [encoder setBuffer:fillBuffer_ offset:0 atIndex:0];
            [encoder setBytes:&iterations length:sizeof(iterations) atIndex:1];
            for (int d = 0; d < kFillDispatchesPerBuffer; ++d)
                [encoder dispatchThreadgroups:MTLSizeMake(kFillThreadgroups, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(kFillThreadsPerGroup, 1, 1)];
            [encoder endEncoding];
            [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
                dispatch_semaphore_signal(slots);
            }];
            [commandBuffer commit];
        }
    }

    // Wait for every in-flight buffer, then restore the count: libdispatch traps if a semaphore is released while
    // its value is below the initial value (ticket 07's filler does the same).
    for (long i = 0; i < kFillBuffersInFlight; ++i)
        dispatch_semaphore_wait(slots, DISPATCH_TIME_FOREVER);
    for (long i = 0; i < kFillBuffersInFlight; ++i)
        dispatch_semaphore_signal(slots);
}

} // namespace drum
