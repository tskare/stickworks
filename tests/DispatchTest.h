#pragma once

// What dispatch_test's files share: check(), and a host that drives the Standalone's processor by hand.

#include "BlockDispatcher.h"
#include "PluginProcessor.h"

#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace dispatch_test {

// Prints a [PASS] or [FAIL] line; a failure makes the program exit non-zero.
void check(bool ok, const std::string& what);

// The parts in KitProcessorChecks.cpp.
void checkKit();
void checkLoops();
void checkSwaps();
void checkState();
void checkAllocations();
// Those in KitPresetChecks.cpp.
void checkPresets();
// The one in MixBusChecks.cpp.
void checkMixBus();
// GpuKitChecks.cpp.
void checkGpuKit();
// Those in EditorChecks.cpp, and its pictures of the window.
void checkEditor();
bool writeSnapshots(const std::string& directory);
// Those in DrumLabChecks.cpp.
void checkGroove();
void checkReload();

// Slots, by what they hold in a full kit.
inline constexpr int kKick = 0, kSnare = 1, kHat = drum::kFirstHatSlot, kCrash = drum::kFirstCymbalSlot,
                     kRide = kCrash + 1, kCrash2 = kCrash + 2, kCowbell = drum::kFirstAuxSlot;

// Waits until the worker has finished `count` requests since start(). False after 10 s.
inline bool waitFor(const BlockDispatcher& dispatcher, std::uint64_t count)
{
    const auto giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (dispatcher.stats().finished < count) {
        if (std::chrono::steady_clock::now() > giveUp)
            return false;
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return true;
}

struct Stereo {
    std::vector<float> left, right;
    bool operator==(const Stereo&) const = default;
};

struct Host {
    StickworksProcessor processor;
    int blockSize = 256;
    double sampleRate = 48000.0;
    std::uint64_t callbacks = 0;

    // These Models in these slots and nothing in the others, whatever this build's default kit is.
    bool open(const std::vector<std::pair<int, std::string>>& models, StickworksProcessor::Dispatch dispatch)
    {
        bool ok = true;
        for (int s = 0; s < drum::kTotalKitSlots; ++s)
            ok = processor.selectModel(s, "none") && ok;
        for (const auto& [slot, id] : models)
            ok = processor.selectModel(slot, id) && ok;
        set(StickworksProcessor::kDryBypassId, 1.0f);  // what the slots play and nothing else; MixBusChecks.cpp has the rest
        start(dispatch);
        return ok;
    }

    void start(StickworksProcessor::Dispatch dispatch)
    {
        processor.setDispatch(dispatch);
        processor.setPlayConfigDetails(0, 2, sampleRate, blockSize);
        processor.prepareToPlay(sampleRate, blockSize);
        callbacks = 0;
    }

    // Moves a parameter, in its own units.
    void set(const juce::String& id, float value)
    {
        auto* parameter = processor.parameters().getParameter(id);
        parameter->setValueNotifyingHost(parameter->convertTo0to1(value));
    }
    float get(const juce::String& id) { return processor.parameters().getRawParameterValue(id)->load(); }

    // One callback with MIDI; appends what it played. False if the worker hangs.
    bool run(juce::MidiBuffer midi, Stereo& out)
    {
        juce::AudioBuffer<float> buffer(2, blockSize);
        processor.processBlock(buffer, midi);
        ++callbacks;
        out.left.insert(out.left.end(), buffer.getReadPointer(0), buffer.getReadPointer(0) + blockSize);
        out.right.insert(out.right.end(), buffer.getReadPointer(1), buffer.getReadPointer(1) + blockSize);
        const BlockDispatcher& worker = processor.dispatcher();
        return !worker.isRunning() || waitFor(worker, callbacks);
    }
    bool run(int blocks, Stereo& out)
    {
        bool ok = true;
        for (int b = 0; b < blocks; ++b)
            ok = run(juce::MidiBuffer(), out) && ok;
        return ok;
    }
};

} // namespace dispatch_test
