// dispatch_test: headless checks of Step 2 dispatch (PROJECT_SPEC.md §3 rule 2), without an audio device.
//
//   dispatch_test [--part dispatcher|cpu|gpu|settings|kit|loop|swap|state|alloc|presets|bus|editor|groove|reload] [--paced <seconds>]
//                 [--snapshots <directory>]
//
// Drives the Standalone's BlockDispatcher with a scripted render function that can stall, and its whole
// AudioProcessor with the real Models. "Callbacks" run as fast as the worker keeps up, so nothing here depends on the
// machine's load:
//   - Step 2 plays Step 1's output, sample for sample, K blocks later, for every K and for both cymbal Models;
//   - a stall gives counted silence, the late requests are skipped, their events sound in the next block rendered, and
//     playback is back as soon as a block is rendered in time;
//   - a callback of the wrong size, more than 64 events, and a full request queue are counted and silenced;
//   - restarts, a Model swap, and the choice of dispatch.
// Then the kit (tests/KitProcessorChecks.cpp): events, levels, loops, swaps, saved state and allocations; its mix bus
// (tests/MixBusChecks.cpp); and the window (tests/EditorChecks.cpp), which is never put on the screen.
// Prints a [PASS] or [FAIL] line per check and exits non-zero if any check fails. --part runs one part of the checks
// (cpu and gpu are the processor with that cymbal Model), so that a slow build, such as one with the thread sanitizer,
// can run them side by side.
//
// --paced adds a report, not a check, because it depends on the machine's load: callbacks at the real-time rate on a
// real-time thread, with the GPU cymbal, in Step 1 and in Step 2 at each K. It prints processBlock()'s time on that
// thread and the blocks that came late.
//
// --snapshots draws the window into PNG files in that directory, at three sizes with different slots selected and the
// Bibliography open.

#include "DispatchTest.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace dispatch_test {

int failures = 0;

void check(bool ok, const std::string& what)
{
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok)
        ++failures;
}

} // namespace dispatch_test

namespace {

using namespace dispatch_test;
using namespace std::chrono_literals;
using drum::KitBlockSnapshot;
using drum::KitEvent;
using drum::ModelEvent;
using drum::ModelEventType;

// ---- BlockDispatcher with a scripted render --------------------------------------------------------------------------

constexpr int kSize = 64;
constexpr int kSlot = 7;  // the slot of these events, and the one whose decay tells the snapshots apart

// Renders block r (the r-th render() call, from 1) as the constant r on the left and -r on the right, and records the
// events it was given. Holds each
// render while `gate` is locked; `entered` counts the renders begun.
struct Script {
    std::mutex gate;
    std::atomic<std::uint64_t> entered{0};
    std::mutex logMutex;
    std::vector<std::vector<ModelEvent>> log;
    std::vector<float> decays;
    bool slotsKept = true;  // every event came with the slot it was sent to

    BlockDispatcher::RenderFunction function()
    {
        return [this](float* outL, float* outR, int numSamples, std::span<const KitEvent> events,
                      const KitBlockSnapshot& snapshot) {
            entered.fetch_add(1);
            std::lock_guard<std::mutex> hold(gate);
            std::lock_guard<std::mutex> lock(logMutex);
            log.emplace_back();
            for (const KitEvent& e : events) {
                slotsKept = slotsKept && e.slotIndex == kSlot;
                log.back().push_back(e.event);
            }
            decays.push_back(snapshot.slots[kSlot].decay);
            std::fill_n(outL, numSamples, float(log.size()));
            std::fill_n(outR, numSamples, -float(log.size()));
        };
    }

    // Waits until the worker has begun `count` renders. A stall has to start inside one: a worker that wakes late
    // skips the stale requests instead, as it should. False after 10 s.
    bool waitUntilEntered(std::uint64_t count) const
    {
        const auto giveUp = std::chrono::steady_clock::now() + 10s;
        while (entered.load() < count) {
            if (std::chrono::steady_clock::now() > giveUp)
                return false;
            std::this_thread::sleep_for(20us);
        }
        return true;
    }
};

// One callback: the value played on the left, 0 for silence, -1 if the block isn't constant or the right channel isn't
// its opposite.
float callback(BlockDispatcher& dispatcher, std::span<const ModelEvent> events = {}, float decay = 1.0f,
               int size = kSize)
{
    std::vector<float> left(std::size_t(size), -2.0f), right = left;
    std::vector<KitEvent> kitEvents;
    for (const ModelEvent& event : events)
        kitEvents.push_back({kSlot, event});
    KitBlockSnapshot snapshot;
    snapshot.slots[kSlot].decay = decay;
    if (!dispatcher.process(left.data(), right.data(), size, kitEvents, snapshot))
        return 0.0f;
    const bool whole = std::all_of(left.begin(), left.end(), [&](float v) { return v == left[0]; }) &&
                       std::all_of(right.begin(), right.end(), [&](float v) { return v == -left[0]; });
    return whole ? left[0] : -1.0f;
}

void checkLatency()
{
    for (int k = 1; k <= BlockDispatcher::kMaxLatencyBlocks; ++k) {
        Script script;
        BlockDispatcher dispatcher;
        bool ok = dispatcher.start(48000.0, kSize, k, script.function());
        for (int n = 0; n < 200 && ok; ++n) {
            const float played = callback(dispatcher);
            ok = played == float(n < k ? 0 : n - k + 1) && waitFor(dispatcher, std::uint64_t(n + 1));
        }
        const auto s = dispatcher.stats();
        check(ok && s.lateBlocks == 0 && s.skippedBlocks == 0,
              "K = " + std::to_string(k) + ": callback n plays block n - K, 200 callbacks, the first K silent, none late");
    }
}

void checkStall()
{
    constexpr int k = 2;
    Script script;
    BlockDispatcher dispatcher;
    dispatcher.start(48000.0, kSize, k, script.function());
    bool ok = true;
    std::uint64_t n = 0;
    for (; n < 10; ++n) {
        callback(dispatcher);
        ok = waitFor(dispatcher, n + 1) && ok;
    }

    // The worker stalls in block 10 for 8 callbacks (10-17). Callbacks 10 and 11 still play blocks 8 and 9.
    const ModelEvent strike{ModelEventType::Strike, 17, 0.5f};
    const ModelEvent choke{ModelEventType::Choke, 40, 0.0f};
    const ModelEvent last{ModelEventType::Strike, 5, 0.75f};
    std::vector<float> played;
    script.gate.lock();
    for (; n < 18; ++n) {
        if (n == 11)
            ok = script.waitUntilEntered(11) && ok;  // block 10 is being rendered: it will be late, not skipped
        const float decay = 1.0f + float(n);
        if (n == 12)
            played.push_back(callback(dispatcher, {&strike, 1}, decay));
        else if (n == 14)
            played.push_back(callback(dispatcher, {&choke, 1}, decay));
        else if (n == 16)
            played.push_back(callback(dispatcher, {&last, 1}, decay));
        else
            played.push_back(callback(dispatcher, {}, decay));
    }
    script.gate.unlock();
    ok = waitFor(dispatcher, n) && ok;
    // Block 10 was render 11, and too late to play. 11-15 were late when the worker reached them (callback 17 plays
    // 15). 16 is render 12, in time for callback 18; 17 is render 13.
    check(ok && played == std::vector<float>{9, 10, 0, 0, 0, 0, 0, 0} && dispatcher.stats().lateBlocks == 6,
          "a stall of 8 callbacks at K = 2 plays the 2 blocks in hand, then 6 blocks of silence, each counted late");
    const float next = callback(dispatcher);
    const float after = callback(dispatcher);
    check(next == 12.0f && after == 13.0f && dispatcher.stats().lateBlocks == 6,
          "playback is back at the next callback, in order");
    waitFor(dispatcher, n + 2);
    check(dispatcher.stats().skippedBlocks == 5, "the 5 requests already late were skipped, not rendered");

    std::lock_guard<std::mutex> lock(script.logMutex);
    const auto& events = script.log[11];
    check(script.slotsKept && script.log[10].empty() && events.size() == 3 && events[0].type == ModelEventType::Strike &&
              events[0].velocity == 0.5f && events[0].sampleOffset == 0 && events[1].type == ModelEventType::Choke &&
              events[1].sampleOffset == 0 && events[2].velocity == 0.75f && events[2].sampleOffset == 5 &&
              script.log[12].empty(),
          "the skipped requests' events come first, in order, at sample 0 of the next block; its own keep their sample");
    check(script.decays[11] == 17.0f, "that block uses the newest parameters");
}

void checkFaults()
{
    constexpr int k = 2;
    Script script;
    BlockDispatcher dispatcher;
    dispatcher.start(48000.0, kSize, k, script.function());
    std::uint64_t n = 0;
    bool ok = true;
    for (; n < 4; ++n) {
        callback(dispatcher);
        ok = waitFor(dispatcher, n + 1) && ok;
    }

    const ModelEvent strike{ModelEventType::Strike, 20, 0.5f};
    const float shorter = callback(dispatcher, {&strike, 1}, 1.0f, kSize / 2);
    const float longer = callback(dispatcher, {&strike, 1}, 1.0f, kSize * 2);
    const ModelEvent own{ModelEventType::Strike, 9, 0.9f};
    const float next = callback(dispatcher, {&own, 1});
    ok = waitFor(dispatcher, ++n) && ok;
    {
        std::lock_guard<std::mutex> lock(script.logMutex);
        const auto& events = script.log.back();
        check(ok && shorter == 0.0f && longer == 0.0f && next == 3.0f && script.log.size() == 5 &&
                  dispatcher.stats().sizeMismatches == 2 && dispatcher.stats().lateBlocks == 0,
              "callbacks of another size are silent, counted, and request nothing; playback then goes on in order");
        check(script.slotsKept && events.size() == 3 && events[0].sampleOffset == 0 && events[1].sampleOffset == 0 &&
                  events[2].sampleOffset == 9,
              "their events go into the next request, at sample 0");
    }

    const std::vector<ModelEvent> many(100, strike);
    callback(dispatcher, many);
    ok = waitFor(dispatcher, ++n);
    {
        std::lock_guard<std::mutex> lock(script.logMutex);
        check(ok && script.log.back().size() == 64 && dispatcher.stats().droppedEvents == 36,
              "of 100 events in a block, 64 are kept and 36 counted as dropped");
    }

    // The worker holds one request; 31 more fill the queue of 32. The next 5 are dropped, each with its event.
    script.gate.lock();
    for (int i = 0; i < 32 + 5; ++i) {
        callback(dispatcher, {&strike, 1});
        if (i == 0)
            ok = script.waitUntilEntered(n + 1) && ok;
    }
    const auto full = dispatcher.stats();
    script.gate.unlock();
    ok = waitFor(dispatcher, n + 32) && ok;
    check(ok && full.droppedRequests == 5 && full.droppedEvents == 36 + 5,
          "a full queue of 32 drops the 5 requests after it, and their events, counted");
    // Everything queued was late by then, so the next request carries what fits: 31 skipped Strikes or fewer.
    callback(dispatcher, {&own, 1});
    ok = waitFor(dispatcher, n + 33);
    callback(dispatcher);
    ok = waitFor(dispatcher, n + 34) && ok;
    const float back = callback(dispatcher);
    check(ok && back > 0.0f, "and playback recovers K callbacks later");
}

// Callbacks that never wait for the worker, as in the app: each must play its own block whole, or silence. (The other
// checks wait for the worker between callbacks, which would hide a missing memory barrier from the thread sanitizer.)
void checkFreeRunning()
{
    for (int k = 1; k <= BlockDispatcher::kMaxLatencyBlocks; ++k) {
        BlockDispatcher dispatcher;
        // Each block is a ramp up from its request's own number, passed as the decay. (Not a constant: that would
        // compile to a system fill, which the thread sanitizer doesn't see.)
        const auto sample = [](float block, int i) { return block + float(i) / float(kSize); };
        bool ok = dispatcher.start(48000.0, kSize, k,
                                   [sample](float* outL, float* outR, int numSamples, std::span<const KitEvent>,
                                            const KitBlockSnapshot& snapshot) {
                                       for (int i = 0; i < numSamples; ++i) {
                                           outL[i] = sample(snapshot.slots[kSlot].decay, i);
                                           outR[i] = -outL[i];
                                       }
                                   });
        constexpr int callbacks = 20000;
        int played = 0;
        std::vector<float> left(kSize), right(kSize);
        KitBlockSnapshot snapshot;
        for (int n = 0; n < callbacks && ok; ++n) {
            snapshot.slots[kSlot].decay = float(n);
            if (dispatcher.process(left.data(), right.data(), kSize, {}, snapshot)) {
                ++played;
                for (int i = 0; i < kSize; ++i)
                    ok = ok && left[std::size_t(i)] == sample(float(n - k), i) &&
                         right[std::size_t(i)] == -left[std::size_t(i)];
            }
            const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(n % 16);
            while (std::chrono::steady_clock::now() < until) {
            }
        }
        const auto s = dispatcher.stats();
        check(ok && played > callbacks / 100 && s.lateBlocks == std::uint64_t(callbacks - k - played),
              "K = " + std::to_string(k) + ", callbacks 0-15 us apart that never wait: every block played is the one "
                                           "due, whole, and every silence is counted");
    }
}

void checkRestart()
{
    Script script;
    BlockDispatcher dispatcher;
    bool ok = true;
    for (int round = 0; round < 50; ++round) {
        const int k = 1 + round % 4;
        const int size = 32 << (round % 5);
        ok = dispatcher.start(48000.0, size, k, script.function()) && ok;
        for (int n = 0; n < 3; ++n)
            ok = (callback(dispatcher, {}, 1.0f, size) == 0.0f || n >= k) && ok;  // nothing left from the last run
        if (round % 2 == 0)
            dispatcher.stop();  // with requests perhaps still queued
    }
    dispatcher.stop();
    check(ok && !dispatcher.isRunning() && callback(dispatcher) == 0.0f,
          "50 starts and stops with requests in flight; each start is silent for K callbacks, and a stopped one stays so");
    ok = dispatcher.start(48000.0, 4096, 2, script.function());
    check(ok, "the real-time worker starts at 4096-sample blocks too (85 ms)");
}

// ---- The Standalone's processor ----------------------------------------------------------------------------------------

// 1.5 s of the crash alone, centred, so that both channels are the same: a hard and a soft note, a Choke from the UI,
// another note, the Decay slider moved, a fast roll, a Model swap. Returns the left channel.
std::vector<float> play(Host& host, const std::string& model, StickworksProcessor::Dispatch dispatch, int extraBlocks,
                        bool& ok)
{
    ok = host.open({{kCrash, model}}, dispatch) && ok;
    host.set(StickworksProcessor::slotParamId(kCrash, "pan"), 0.0f);
    host.set(StickworksProcessor::slotParamId(kCrash, "decay"), 1.0f);
    Stereo out;
    const int blocks = int(1.5 * host.sampleRate / host.blockSize);
    auto note = [](juce::MidiBuffer& midi, int sample, int velocity) {
        midi.addEvent(juce::MidiMessage::noteOn(10, 49, juce::uint8(velocity)), sample);
    };
    for (int b = 0; b < blocks + extraBlocks; ++b) {
        juce::MidiBuffer midi;
        if (b == 2)
            note(midi, 100, 127);
        if (b == 60) {
            note(midi, 10, 40);
            note(midi, 10, 41);
            note(midi, 200, 70);
        }
        if (b == 90)
            host.processor.pushUiEvent(kCrash, {.type = ModelEventType::Choke});
        if (b == 120)
            note(midi, host.blockSize - 1, 110);
        if (b == 140)
            host.set(StickworksProcessor::slotParamId(kCrash, "decay"), 0.5f);
        if (b >= 160 && b < 200 && b % 4 == 0)
            note(midi, b % host.blockSize, 90);
        if (b == 230)
            ok = host.processor.selectModel(kCrash, "modal_cymbal_cpu") && ok;
        if (b == 240)
            note(midi, 3, 100);
        ok = host.run(midi, out) && ok;
    }
    ok = ok && out.left == out.right;
    return out.left;
}

void checkProcessor(const std::string& model)
{
    bool ok = true;
    Host reference;
    const std::vector<float> step1 = play(reference, model, {1, 2}, 0, ok);
    const auto s1 = reference.processor.status();
    float peak = 0.0f;
    for (float v : step1)
        peak = std::max(peak, std::fabs(v));
    check(ok && peak > 0.05f && s1.dispatch.step == 1 && reference.processor.getLatencySamples() == 0,
          model + ": Step 1 plays the test part");
    for (int k = 1; k <= 4; ++k) {
        ok = true;
        Host host;
        const std::vector<float> step2 = play(host, model, {2, k}, k, ok);
        const std::size_t delay = std::size_t(k * host.blockSize);
        const bool silent = std::all_of(step2.begin(), step2.begin() + std::ptrdiff_t(delay),
                                        [](float v) { return v == 0.0f; });
        const bool same = step2.size() == step1.size() + delay &&
                          std::equal(step1.begin(), step1.end(), step2.begin() + std::ptrdiff_t(delay));
        const auto s = host.processor.status();
        check(ok && silent && same && s.lateBlocks == 0 && s.droppedEvents == 0 && s.dispatch.step == 2 &&
                  s.dispatch.latencyBlocks == k && host.processor.getLatencySamples() == int(delay),
              model + ": Step 2 at K = " + std::to_string(k) +
                  " is Step 1's output K blocks later, bit for bit, a Model swap included");
    }
}

void checkSettings()
{
    Host host;
    bool ok = host.processor.requestedDispatch() == StickworksProcessor::Dispatch{2, 2};
    check(ok, "the default is Step 2 at 2 blocks");
    ok = host.open({{kCrash, "modal_cymbal_cpu"}}, {2, 2}) && !host.processor.dispatchNeedsRestart();
    host.processor.setDispatch({2, 3});
    ok = ok && host.processor.dispatchNeedsRestart() && host.processor.status().dispatch.latencyBlocks == 2;
    host.processor.prepareToPlay(host.sampleRate, host.blockSize);
    ok = ok && !host.processor.dispatchNeedsRestart() && host.processor.status().dispatch.latencyBlocks == 3;
    host.processor.setDispatch({1, 3});
    ok = ok && host.processor.dispatchNeedsRestart();
    host.processor.releaseResources();
    ok = ok && !host.processor.dispatchNeedsRestart();
    check(ok, "a new dispatch waits for prepareToPlay(), and asks for a restart until then");

    juce::MemoryBlock state;
    host.processor.setDispatch({1, 4});
    host.processor.getStateInformation(state);
    Host other;
    other.processor.setStateInformation(state.getData(), int(state.getSize()));
    check(other.processor.requestedDispatch() == StickworksProcessor::Dispatch{1, 4}, "the dispatch is saved and restored");
}

// ---- --paced -------------------------------------------------------------------------------------------------------------

struct PacedCallbacks final : juce::Thread {
    PacedCallbacks(Host& h, double s) : juce::Thread("paced callbacks"), host(h), seconds(s) {}
    void run() override
    {
        const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(host.blockSize / host.sampleRate));
        const int blocks = int(seconds * host.sampleRate / host.blockSize);
        times.reserve(std::size_t(blocks));
        juce::AudioBuffer<float> buffer(2, host.blockSize);
        const auto start = std::chrono::steady_clock::now();
        for (int b = 0; b < blocks; ++b) {
            std::this_thread::sleep_until(start + b * period);
            juce::MidiBuffer midi;
            if (b % 100 == 5)
                midi.addEvent(juce::MidiMessage::noteOn(10, 49, juce::uint8(127)), 0);
            const auto t0 = std::chrono::steady_clock::now();
            host.processor.processBlock(buffer, midi);
            times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
    }
    Host& host;
    double seconds;
    std::vector<double> times;
};

void reportPaced(double seconds)
{
    std::printf("\nmodal_cymbal, 256 samples at 48 kHz (a callback every 5333 us), %.0f s each:\n", seconds);
    std::printf("%-14s %10s %10s %10s   %s\n", "", "median us", "p99 us", "max us", "late");
    for (int k = 0; k <= 4; ++k) {
        Host host;
        host.open({{kCrash, "modal_cymbal"}}, k == 0 ? StickworksProcessor::Dispatch{1, 2} : StickworksProcessor::Dispatch{2, k});
        PacedCallbacks callbacks(host, seconds);
        callbacks.startRealtimeThread(juce::Thread::RealtimeOptions{}.withApproximateAudioProcessingTime(256, 48000.0));
        callbacks.waitForThreadToExit(-1);
        callbacks.stopThread(-1);
        auto t = callbacks.times;
        std::sort(t.begin(), t.end());
        // In Step 1 a late block is a callback that overran its own period.
        const auto over = std::uint64_t(std::count_if(t.begin(), t.end(), [](double us) { return us > 5333.3; }));
        const auto late = k == 0 ? over : host.processor.status().lateBlocks;
        std::printf("%-14s %10.1f %10.1f %10.1f   %llu of %zu\n",
                    k == 0 ? "Step 1" : ("Step 2, K = " + std::to_string(k)).c_str(), t[t.size() / 2],
                    t[t.size() * 99 / 100], t.back(), static_cast<unsigned long long>(late), t.size());
    }
}

} // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // so that a hang shows where
    double pacedSeconds = 0.0;
    std::string part, snapshots;
    const std::string parts[] = {"dispatcher", "cpu", "gpu", "settings", "kit", "loop", "swap", "state", "alloc",
                                 "presets", "bus", "editor", "groove", "reload"};
    bool usage = false;
    for (int i = 1; i < argc; i += 2) {
        const std::string arg = argv[i];
        const std::string value = i + 1 < argc ? argv[i + 1] : "";
        if (arg == "--paced")
            usage = !((pacedSeconds = std::atof(value.c_str())) > 0.0) || usage;
        else if (arg == "--part" && std::find(std::begin(parts), std::end(parts), value) != std::end(parts))
            part = value;
        else if (arg == "--snapshots" && !value.empty())
            snapshots = value;
        else
            usage = true;
    }
    if (usage) {
        std::fprintf(stderr, "usage: dispatch_test [--part dispatcher|cpu|gpu|settings|kit|loop|swap|state|alloc|presets|bus|editor|groove|reload] "
                             "[--paced <seconds>] [--snapshots <directory>]\n");
        return 2;
    }
    const auto wanted = [&part](const char* name) { return part.empty() || part == name; };

    juce::ScopedJuceInitialiser_GUI juce;  // the parameters need a MessageManager
    if (!snapshots.empty())
        return writeSnapshots(snapshots) ? 0 : 1;
    if (wanted("dispatcher")) {
        checkLatency();
        checkStall();
        checkFaults();
        checkFreeRunning();
        checkRestart();
    }
    if (wanted("cpu"))
        checkProcessor("modal_cymbal_cpu");
    if (wanted("gpu")) {
        checkProcessor("modal_cymbal");
        checkGpuKit();
    }
    if (wanted("settings"))
        checkSettings();
    if (wanted("kit"))
        checkKit();
    if (wanted("loop"))
        checkLoops();
    if (wanted("swap"))
        checkSwaps();
    if (wanted("state"))
        checkState();
    if (wanted("alloc"))
        checkAllocations();
    if (wanted("presets"))
        checkPresets();
    if (wanted("bus"))
        checkMixBus();
    if (wanted("editor"))
        checkEditor();
    if (wanted("groove"))
        checkGroove();
    if (wanted("reload"))
        checkReload();
    if (pacedSeconds > 0.0)
        reportPaced(pacedSeconds);

    std::printf("dispatch_test: %s\n",
                failures == 0 ? "all checks passed" : (std::to_string(failures) + " check(s) FAILED").c_str());
    return failures == 0 ? 0 : 1;
}
