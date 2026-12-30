// kit_render_test: the kit's GPU Models sharing one command buffer per block (KitRenderer.h, KitMixer.h). Zero JUCE.
//
//   kit_render_test [--soak <blocks>]
//
// Checks that a shared command buffer changes nothing but the time taken: every Model gives the samples of its own
// render(), bit for bit, whatever joins, leaves, is swapped or falls idle; that a block costs one commit and one wait;
// that a failed command buffer costs the GPU slots one silent block and nothing else; and that rendering neither
// allocates nor grows. --soak sets how many blocks the check for growth runs for (10,000 by default).

#include "DrumModel.h"
#include "KitLayout.h"
#include "KitMixer.h"
#include "KitRenderer.h"
#include "ModelRegistry.h"
#include "TestAudioUtils.h"

#include <dlfcn.h>
#include <execinfo.h>
#include <mach/mach.h>
#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

// libmalloc calls this, if it is set, for every allocation and free in the process (as in KitProcessorChecks.cpp).
extern "C" {
using MallocLogger = void(std::uint32_t type, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uint32_t);
extern MallocLogger* malloc_logger;
}

namespace drum::test {
namespace {

using ModelPtr = std::unique_ptr<DrumModel>;

ModelPtr make(std::string_view id, double sampleRate, int maxBlockSize)
{
    std::string error;
    ModelPtr model = ModelRegistry::create(id, &error);
    if (!model) {
        std::fprintf(stderr, "kit_render_test: could not create '%s': %s\n", std::string(id).c_str(), error.c_str());
        std::exit(1);
    }
    model->prepare(sampleRate, maxBlockSize);
    return model;
}

// The registry's GPU Models; its cymbals only, or all of them.
std::vector<std::string> gpuModels(bool cymbalsOnly)
{
    std::vector<std::string> ids;
    for (const ModelInfo& info : ModelRegistry::list())
        if (info.usesGpu && (!cymbalsOnly || info.category == SlotCategory::Cymbal))
            ids.push_back(info.id);
    return ids;
}

// What the GPU was asked for since the last call.
struct GpuWork {
    GpuCounters last = gpuCounters();
    std::uint64_t commits = 0, waits = 0, failures = 0;
    void take()
    {
        const GpuCounters now = gpuCounters();
        commits = now.commits - last.commits;
        waits = now.waits - last.waits;
        failures = now.failures - last.failures;
        last = now;
    }
};

std::atomic<pthread_t> watched{nullptr};  // whose allocations are counted (checkAllocations())

// ---- A kit on a KitMixer -----------------------------------------------------------------------------------------------

struct Kit {
    std::array<ModelPtr, std::size_t(kTotalKitSlots)> models;
    KitSlotModels slots;
    std::unique_ptr<KitBlockSnapshot> snapshot = std::make_unique<KitBlockSnapshot>();
    std::unique_ptr<KitMixer> mixer = std::make_unique<KitMixer>();
    std::vector<float> left, right;  // everything played so far
    bool watch = false;              // count what the mixer allocates
    double sampleRate;
    int blockSize;

    Kit(double rate, int block) : sampleRate(rate), blockSize(block) { mixer->prepare(rate, block); }

    // Gives the slot a new Model ("" empties it) from the next block on, as the processor does: the old one plays that
    // block too, fading out.
    void swap(int slot, std::string_view id)
    {
        const auto s = std::size_t(slot);
        retired_.push_back(std::move(models[s]));
        slots[s].outgoing = retired_.back().get();
        outgoingMods_[s] = snapshot->slots[s].mods;
        slots[s].outgoingMods = &outgoingMods_[s];
        models[s] = id.empty() ? nullptr : make(id, sampleRate, blockSize);
        slots[s].model = models[s].get();
        slots[s].sympathetic = dynamic_cast<SympatheticInput*>(models[s].get());
        slots[s].isNew = true;
        if (models[s])
            snapshot->slots[s].mods = defaultParamsFor(*models[s]).mods;
    }

    void block(const std::vector<KitEvent>& events)
    {
        const std::size_t at = left.size();
        left.resize(at + std::size_t(blockSize));
        right.resize(left.size());
        watched.store(watch ? pthread_self() : nullptr);
        mixer->renderKitBlock(slots, left.data() + at, right.data() + at, blockSize, events, *snapshot);
        watched.store(nullptr);
        for (KitSlotModel& slot : slots) {
            slot.isNew = false;
            slot.outgoing = nullptr;
        }
        retired_.clear();
    }

private:
    std::vector<ModelPtr> retired_;
    std::array<std::array<float, kMaxModelMods>, std::size_t(kTotalKitSlots)> outgoingMods_{};
};

KitEvent kitStrike(int slot, int offset, float velocity = 0.9f)
{
    return {slot, {ModelEventType::Strike, offset, velocity}};
}

// ---- One command buffer per block ----------------------------------------------------------------------------------------

void checkCommandBuffers()
{
    std::printf("\n-- command buffers --\n");
    const std::vector<std::string> cymbals = gpuModels(true);
    for (const int count : {0, 1, 4, 10}) {
        Kit kit(48000.0, 256);
        kit.swap(0, "shell_kick");
        kit.swap(kFirstHatSlot, "hihat_modal");
        for (int i = 0; i < count; ++i)
            kit.swap(kFirstCymbalSlot + i, cymbals[std::size_t(i) % cymbals.size()]);
        if (count == 10)
            kit.swap(1, "sine");  // another kind of GPU Model, in the same command buffer
        const auto want = std::uint64_t(count > 0 ? 1 : 0);
        GpuWork work;
        int wrong = 0;
        for (int b = 0; b < 300; ++b) {
            std::vector<KitEvent> events;
            if (b % 40 == 0) {
                for (int s = 0; s < kTotalKitSlots; ++s)
                    if (kit.slots[std::size_t(s)].model != nullptr)
                        events.push_back(kitStrike(s, 11 + s));
            } else if (b % 40 == 30 && count > 0) {
                events.push_back({kFirstCymbalSlot, {ModelEventType::Choke, 100}});
            }
            kit.block(events);
            work.take();
            wrong += work.commits != want || work.waits != want || work.failures != 0;
        }
        check(wrong == 0, fmt("GPU cymbals: %.0f", count) + (count == 10 ? ", and the GPU sine" : "") +
                              ", beside a kick and a hi-hat: " + (want == 1 ? "one commit and one wait" : "no commit and no wait") +
                              fmt(" in each of 300 blocks (%.0f blocks differ)", wrong));
        double loudest = 0.0;
        for (int s = kFirstCymbalSlot; s < kFirstCymbalSlot + count; ++s)
            loudest = std::max(loudest, double(kit.mixer->slotPeak(s)));
        if (count > 0)
            check(loudest > 0.0, "and the cymbals sound");
    }

    // Without batching: one each, as before. (It is what the benchmark compares with.)
    Kit kit(48000.0, 256);
    kit.mixer->setGpuBatching(false);
    for (int i = 0; i < 4; ++i)
        kit.swap(kFirstCymbalSlot + i, cymbals[std::size_t(i) % cymbals.size()]);
    GpuWork work;
    kit.block({kitStrike(kFirstCymbalSlot, 0)});
    work.take();
    check(work.commits == 4 && work.waits == 4, fmt("with batching off, 4 GPU cymbals take %.0f commits and %.0f waits",
                                                    double(work.commits), double(work.waits)));
}

// ---- Each Model as its own render() ---------------------------------------------------------------------------------------

// A Model and its twin: one goes through the KitRenderer, the other renders alone.
struct Pair {
    ModelPtr batched, alone;
    ModelParams params;
    std::vector<ModelEvent> events;
    std::vector<float> a, b;
};

void checkAgainstOwnRender()
{
    std::printf("\n-- each Model against its own render() --\n");
    const std::vector<std::string> ids = gpuModels(false);
    for (const auto& [rate, block] : {std::pair{48000.0, 256}, {44100.0, 64}, {48000.0, 73}, {44100.0, 512}, {96000.0, 1024}}) {
        std::mt19937 rng(static_cast<unsigned>(block));
        const auto pick = [&rng](int n) { return int(rng() % unsigned(n)); };
        const auto unit = [&] { return float(pick(10001)) / 10000.0f; };
        const auto makePair = [&, r = rate, n = block] {
            const std::string& id = ids[std::size_t(pick(int(ids.size())))];
            Pair p{make(id, r, n), make(id, r, n), {}, {}, std::vector<float>(std::size_t(n)), std::vector<float>(std::size_t(n))};
            p.params = defaultParamsFor(*p.batched);
            return p;
        };
        std::vector<Pair> kit;
        for (int i = 0; i < 8; ++i)
            kit.push_back(makePair());

        KitRenderer renderer;
        GpuWork work;
        const std::uint64_t failuresBefore = gpuCounters().failures;
        std::size_t samples = 0, differ = 0, sounding = 0;
        std::uint64_t most = 0;
        int joined = 0, left = 0;
        const int blocks = int(1.5 * rate) / block;
        for (int n = 0; n < blocks; ++n) {
            if (pick(24) == 0 && kit.size() < 14) {
                kit.push_back(makePair());
                ++joined;
            }
            if (pick(24) == 0 && kit.size() > 3) {
                kit.erase(kit.begin() + pick(int(kit.size())));
                ++left;
            }
            for (Pair& p : kit) {
                p.events.clear();
                if (pick(12) == 0) {
                    // Now and then more Strikes than one command buffer has room for.
                    const int count = pick(60) == 0 ? 200 : 1 + pick(4);
                    std::vector<int> offsets;
                    for (int i = 0; i < count; ++i)
                        offsets.push_back(pick(block));
                    std::sort(offsets.begin(), offsets.end());
                    for (int offset : offsets) {
                        ModelEvent e{pick(3) == 0 ? ModelEventType::Choke : ModelEventType::Strike, offset,
                                     count > 4 ? 0.05f : unit()};
                        e.articulation = Articulation(pick(int(Articulation::Open) + 1));
                        p.events.push_back(e);
                    }
                }
                if (pick(40) == 0)
                    p.params.tuneSemitones = 24.0f * unit() - 12.0f;
                if (pick(40) == 0)
                    p.params.decay = 0.25f + 3.0f * unit();
                if (pick(40) == 0)
                    p.params.mods[std::size_t(pick(int(kMaxModelMods)))] = unit();
            }
            work.take();
            for (Pair& p : kit)
                if (!renderer.add(*p.batched, p.a.data(), block, p.events, p.params))
                    check(false, "the renderer takes every GPU Model");
            renderer.commit();
            renderer.finish();
            work.take();
            most = std::max(most, work.commits);
            for (Pair& p : kit) {
                p.alone->render(p.b.data(), block, p.events, p.params);
                samples += p.a.size();
                for (std::size_t i = 0; i < p.a.size(); ++i) {
                    differ += std::memcmp(&p.a[i], &p.b[i], sizeof(float)) != 0;
                    sounding += p.a[i] != 0.0f;
                }
                differ += p.batched->isIdle() != p.alone->isIdle();
            }
        }
        const std::uint64_t failed = gpuCounters().failures - failuresBefore;
        check(differ == 0 && sounding > samples / 4 && failed == 0,
              fmt("%.0f Hz, blocks of %.0f: ", rate, block) + std::to_string(samples) + " samples of 3 to 14 Models at once, " +
                  std::to_string(joined) + " joining and " + std::to_string(left) +
                  fmt(" leaving, with Strikes, Chokes, articulations and moving parameters: %.0f differ in any bit",
                      double(differ)) +
                  fmt(" (at most %.0f command buffers in a block, %.0f failed)", double(most), double(failed)));
    }
}

// ---- Falling idle ------------------------------------------------------------------------------------------------------------

// Choked cymbals die away together. Where one may turn out to be silent, only the GPU's results can tell; a Strike later
// in that very block needs the GPU again.
void checkFallingIdle()
{
    std::printf("\n-- falling idle --\n");
    const std::vector<std::string> ids = gpuModels(true);
    const int block = 1024;  // four control blocks, so the cymbals stop inside it
    const std::vector<KitEvent> none;
    const auto play = [&](bool batched, int restrikeAt, int blocks, std::vector<std::uint64_t>& commits) {
        Kit kit(48000.0, block);
        kit.mixer->setGpuBatching(batched);
        for (int i = 0; i < 3; ++i)
            kit.swap(kFirstCymbalSlot + i, ids[std::size_t(i) % ids.size()]);
        GpuWork work;
        for (int b = 0; b < blocks; ++b) {
            std::vector<KitEvent> events;
            if (b == 0)
                for (int i = 0; i < 3; ++i) {
                    events.push_back(kitStrike(kFirstCymbalSlot + i, 300 + 7 * i));
                    events.push_back({kFirstCymbalSlot + i, {ModelEventType::Choke, 900}});
                }
            if (b == restrikeAt)
                for (int i = 0; i < 3; ++i)
                    events.push_back(kitStrike(kFirstCymbalSlot + i, 1000 - i));
            work.take();
            kit.block(events);
            work.take();
            commits.push_back(work.commits);
        }
        return kit;
    };

    std::vector<std::uint64_t> commits;
    const int blocks = 400;
    play(true, -1, blocks, commits);
    const auto idleFrom = std::find(commits.begin(), commits.end(), 0u) - commits.begin();
    const auto more = std::count_if(commits.begin(), commits.end(), [](std::uint64_t n) { return n > 1; });
    check(idleFrom > 50 && idleFrom < blocks && more == 0 &&
              std::all_of(commits.begin() + idleFrom, commits.end(), [](std::uint64_t n) { return n == 0; }),
          fmt("three choked GPU cymbals stop after %.1f s: one commit in each block until then, the last included, and none "
              "from there on",
              double(idleFrom) * block / 48000.0));

    // Struck again in each of the blocks around that one: the block where a cymbal stops, whichever it is, is among them.
    int differ = 0;
    std::uint64_t most = 0;
    int second = 0;
    for (int at = int(idleFrom) - 4; at <= int(idleFrom) + 1; ++at) {
        std::vector<std::uint64_t> shared, own;
        const Kit a = play(true, at, int(idleFrom) + 20, shared);
        const Kit b = play(false, at, int(idleFrom) + 20, own);
        differ += a.left != b.left || a.right != b.right;
        differ += maxAbs(a.left, at * block, int(a.left.size())) < 0.01;
        most = std::max(most, *std::max_element(shared.begin(), shared.end()));
        second += int(std::count(shared.begin(), shared.end(), 2u));
    }
    check(differ == 0, "a Strike in any block around that one sounds as with a command buffer per cymbal, bit for bit");
    check(most == 2 && second >= 1,
          fmt("struck again in the block where it stops, a cymbal needs a second command buffer: %.0f blocks had two, none "
              "more (at most %.0f)",
              second, double(most)));
}

// ---- Swaps -------------------------------------------------------------------------------------------------------------------

void checkSwaps()
{
    std::printf("\n-- swaps, in the kit --\n");
    const auto play = [](bool batched, int& worstCommits) {
        std::mt19937 rng(7);
        const auto pick = [&rng](int n) { return int(rng() % unsigned(n)); };
        const std::vector<std::string> gpu = gpuModels(false);
        std::vector<std::string> any = gpu;
        for (const char* id : {"modal_cymbal_cpu", "shell_snare", "cowbell_modal", ""})
            any.emplace_back(id);
        Kit kit(48000.0, 256);
        kit.mixer->setGpuBatching(batched);
        kit.snapshot->sympatheticBleed = 0.8f;
        for (int s = 0; s < kTotalKitSlots; ++s) {
            kit.snapshot->slots[std::size_t(s)].pan = 0.08f * float(s) - 1.0f;
            if (s % 3 == 0)
                kit.swap(s, any[std::size_t(s) % any.size()]);
        }
        worstCommits = 0;
        GpuWork work;
        for (int b = 0; b < 500; ++b) {
            std::vector<KitEvent> events;
            for (int i = pick(4); i > 0; --i)
                events.push_back({pick(kTotalKitSlots), {pick(4) == 0 ? ModelEventType::Choke : ModelEventType::Strike,
                                                         pick(256), 0.1f * float(1 + pick(9))}});
            std::sort(events.begin(), events.end(), [](const KitEvent& a, const KitEvent& c) {
                return a.event.sampleOffset < c.event.sampleOffset;
            });
            if (b % 7 == 3)
                kit.swap(pick(kTotalKitSlots), any[std::size_t(pick(int(any.size())))]);
            if (b % 100 == 50)  // a whole kit at once, as a loaded state does
                for (int s = 0; s < kTotalKitSlots; ++s)
                    kit.swap(s, any[std::size_t(pick(int(any.size())))]);
            work.take();
            kit.block(events);
            work.take();
            worstCommits = std::max(worstCommits, int(work.commits));
        }
        return std::pair{kit.left, kit.right};
    };
    int shared = 0, own = 0;
    const auto a = play(true, shared);
    const auto b = play(false, own);
    check(a == b && maxAbs(a.first, 0, int(a.first.size())) > 0.1 && countNonFinite(a.first) == 0,
          "500 blocks with Models swapped among the GPU, the CPU and nothing, one slot or all 25 at a time: the stereo mix "
          "is the same, bit for bit, as with a command buffer per Model");
    check(shared == 1, fmt("one command buffer in each block, the outgoing Models included (at most %.0f, against %.0f)",
                           shared, own));
}

// ---- The order in the slot pass ---------------------------------------------------------------------------------------------

// A CPU Model that notes when it renders: how many Models did before it, and how many waits for the GPU were over.
struct OrderProbe final : DrumModel {
    static inline int rendered = 0;
    int place = -1;
    std::uint64_t waits = 0;
    void prepare(double, int) override {}
    void reset() override {}
    void render(float* out, int numSamples, std::span<const ModelEvent>, const ModelParams&) override
    {
        std::fill_n(out, numSamples, 0.0f);
        place = rendered++;
        waits = gpuCounters().waits;
    }
    double lastGpuTimeSeconds() const override { return 0.0; }
};

// The snare hears the kick and the toms of the same block, so it renders after them, whichever side renders them.
void checkSnareOrder()
{
    std::printf("\n-- the snare last --\n");
    constexpr int kSnare = 1;
    for (const int gpuSource : {-1, 0, 2, 3, 4, kSnare}) {
        Kit kit(48000.0, 256);
        std::array<OrderProbe*, std::size_t(kTotalKitSlots)> probes{};
        for (int s = 0; s < kTotalKitSlots; ++s) {
            if (s == gpuSource || s == kFirstCymbalSlot) {
                kit.swap(s, "sine");
                continue;
            }
            auto probe = std::make_unique<OrderProbe>();
            probes[std::size_t(s)] = probe.get();
            kit.models[std::size_t(s)] = std::move(probe);
            kit.slots[std::size_t(s)].model = kit.models[std::size_t(s)].get();
        }
        OrderProbe::rendered = 0;
        GpuWork work;
        const std::uint64_t waitsBefore = work.last.waits;
        kit.block({kitStrike(kFirstCymbalSlot, 0), kitStrike(std::max(gpuSource, 0), 0)});
        work.take();
        bool ok = work.commits == 1 && work.waits == 1;
        int before = -1;
        for (int s = 0; s < kTotalKitSlots; ++s) {
            const OrderProbe* p = probes[std::size_t(s)];
            if (p == nullptr || s == kSnare)
                continue;
            ok = ok && p->place > before && p->waits == waitsBefore;  // while the GPU runs
            before = p->place;
        }
        if (const OrderProbe* snare = probes[std::size_t(kSnare)])
            ok = ok && snare->place == OrderProbe::rendered - 1 && snare->waits == waitsBefore + (gpuSource >= 0 ? 1 : 0);
        check(ok, gpuSource < 0         ? std::string("the snare renders after every other CPU slot, while the GPU has a cymbal")
                  : gpuSource == kSnare ? std::string("a GPU Model in the snare's slot shares the cymbal's command buffer")
                                        : "a GPU Model in slot " + std::to_string(gpuSource) +
                                              ": it is done before the snare renders, still with one command buffer");
    }
}

// As many events as a block takes, for Models that are all new, and a pedal whose position the hi-hat is told besides.
void checkFullBlock()
{
    std::printf("\n-- a full block --\n");
    const auto play = [](bool batched) {
        Kit kit(48000.0, 256);
        kit.mixer->setGpuBatching(batched);
        kit.snapshot->hatPedal = 0.4f;
        const std::vector<std::string> gpu = gpuModels(false);
        std::vector<KitEvent> events;
        for (int s = 0; s < kTotalKitSlots; ++s)
            kit.swap(s, s == kFirstHatSlot ? "hihat_modal" : s % 2 == 0 ? "shell_snare" : gpu[std::size_t(s) % gpu.size()]);
        for (int i = 0; i < int(kMaxKitEvents) + 5; ++i)
            events.push_back(kitStrike((i * 7) % kTotalKitSlots, i, 0.3f));
        kit.block(events);
        const std::uint64_t dropped = kit.mixer->droppedEvents();
        for (int b = 0; b < 20; ++b)
            kit.block({});
        return std::pair{std::move(kit), dropped};
    };
    const auto a = play(true), b = play(false);
    check(a.second == 5 && a.first.left == b.first.left && a.first.right == b.first.right &&
              maxAbs(a.first.left, 0, int(a.first.left.size())) > 0.1,
          fmt("133 Strikes for 25 new Models, and the pedal's position: %.0f dropped, the rest as with a command buffer per "
              "Model, bit for bit", double(a.second)));
}

// ---- Failures ----------------------------------------------------------------------------------------------------------------

void checkFailures()
{
    std::printf("\n-- a failed command buffer --\n");
    const std::vector<std::string> cymbals = gpuModels(true);
    constexpr int kBlock = 256, kFailAt = 60, kRestrikeAt = 200, kBlocks = 400;
    // The CPU's slots hard left, the GPU's hard right.
    const auto play = [&](GpuFault fault, int count) {
        Kit kit(48000.0, kBlock);
        kit.swap(0, "shell_tom_floor");
        kit.swap(kFirstCymbalSlot, "modal_cymbal_cpu");
        for (int i = 1; i <= 4; ++i)
            kit.swap(kFirstCymbalSlot + i, cymbals[std::size_t(i) % cymbals.size()]);
        for (int s = 0; s < kTotalKitSlots; ++s)
            kit.snapshot->slots[std::size_t(s)].pan = s <= kFirstCymbalSlot ? -1.0f : 1.0f;
        for (int b = 0; b < kBlocks; ++b) {
            std::vector<KitEvent> events;
            if (b == 0 || b == kRestrikeAt)
                for (int s = 0; s < kTotalKitSlots; ++s)
                    if (kit.slots[std::size_t(s)].model != nullptr)
                        events.push_back(kitStrike(s, 40));
            if (b == kFailAt)
                injectGpuFaults(fault, count);
            kit.block(events);
        }
        injectGpuFaults(fault, 0);
        return kit;
    };
    const Kit good = play(GpuFault::NeverRuns, 0);
    const auto level = [&](const Kit& kit, int from, int to) { return rms(kit.right, from * kBlock, to * kBlock); };
    for (const GpuFault fault : {GpuFault::NeverRuns, GpuFault::RunsButFails}) {
        for (const int count : {1, 12}) {
            const Kit kit = play(fault, count);
            const std::string what = std::string(fault == GpuFault::NeverRuns ? "never run" : "run, but failed") +
                                     (count == 1 ? "" : fmt(", %.0f blocks in a row", count)) + ": ";
            const int from = kFailAt * kBlock, to = (kFailAt + count) * kBlock;
            check(std::equal(good.right.begin(), good.right.begin() + from, kit.right.begin()) &&
                      maxAbs(kit.right, from, to) == 0.0 && rms(kit.right, to, to + kBlock) > 0.0,
                  what + "the GPU slots are silent for exactly those samples");
            check(kit.left == good.left, what + "the CPU slots play on, bit for bit");
            check(kit.mixer->failedGpuBlocks() == std::uint64_t(count) && kit.mixer->sanitizedSamples() == 0,
                  what + fmt("counted: %.0f", double(kit.mixer->failedGpuBlocks())));
            const double after = db(std::pow(level(kit, kFailAt + count, kRestrikeAt) /
                                             level(good, kFailAt + count, kRestrikeAt), 2.0));
            const double again = db(std::pow(level(kit, kRestrikeAt, kBlocks) / level(good, kRestrikeAt, kBlocks), 2.0));
            check(countNonFinite(kit.right) == 0 && std::fabs(after) <= 2.0 && std::fabs(again) <= 1.0,
                  what + fmt("the cymbals ring on (%+.2f dB against no failure, within 2), and a new Strike sounds as "
                             "ever (%+.2f dB, within 1)", after, again));
        }
    }

    // At random, in the middle of everything, and in second command buffers too.
    std::mt19937 rng(3);
    std::vector<ModelPtr> models;
    KitRenderer renderer;
    for (int i = 0; i < 6; ++i)
        models.push_back(make(gpuModels(false)[std::size_t(i) % gpuModels(false).size()], 48000.0, kBlock));
    std::vector<std::vector<float>> out(models.size(), std::vector<float>(std::size_t(kBlock)));
    double loudest = 0.0;
    std::size_t bad = 0;
    for (int b = 0; b < 1000; ++b) {
        std::vector<ModelEvent> events;
        for (int i = 0, n = rng() % 50 == 0 ? 150 : int(rng() % 8 == 0); i < n; ++i)
            events.push_back(strike(i, 0.1f));
        if (rng() % 4 == 0)
            injectGpuFaults(rng() % 2 == 0 ? GpuFault::NeverRuns : GpuFault::RunsButFails, 1);
        for (std::size_t i = 0; i < models.size(); ++i)
            renderer.add(*models[i], out[i].data(), kBlock, events, defaultParamsFor(*models[i]));
        renderer.commit();
        renderer.finish();
        for (const auto& y : out) {
            bad += countNonFinite(y);
            loudest = std::max(loudest, maxAbs(y, 0, kBlock));
        }
    }
    injectGpuFaults(GpuFault::NeverRuns, 0);
    injectGpuFaults(GpuFault::RunsButFails, 0);
    check(bad == 0 && loudest < 30.0 && renderer.failedBlocks() > 100,
          fmt("%.0f failures among 1000 blocks of Strikes and crowds of 150 of them: no NaN/Inf, and bounded (peak %.1f)",
              double(renderer.failedBlocks()), loudest));
}

// ---- Allocations and memory --------------------------------------------------------------------------------------------------

std::atomic<int> ownAllocations{0}, otherAllocations{0};

// Whether the code that called malloc(), new or [alloc] is this program's, rather than a system framework's.
bool calledFromHere()
{
    static const void* const here = [] {
        Dl_info info;
        return dladdr(reinterpret_cast<const void*>(&calledFromHere), &info) != 0 ? info.dli_fbase : nullptr;
    }();
    void* frames[24];
    const int count = backtrace(frames, 24);
    bool insideMalloc = false;
    for (int i = 0; i < count; ++i) {
        Dl_info info;
        if (dladdr(frames[i], &info) == 0 || info.dli_fname == nullptr)
            return false;
        const std::string_view image(info.dli_fname);
        const bool runtime = image.find("libsystem_malloc") != image.npos || image.find("libc++") != image.npos ||
                             image.find("libobjc") != image.npos;
        insideMalloc = insideMalloc || runtime;  // the frames before that are this hook's
        if (insideMalloc && !runtime)
            return info.dli_fbase == here;
    }
    return false;
}

void countAllocation(std::uint32_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uint32_t)
{
    if (watched.load(std::memory_order_relaxed) == pthread_self())
        (calledFromHere() ? ownAllocations : otherAllocations).fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t footprint()
{
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS
               ? std::uint64_t(info.phys_footprint)
               : 0;
}

void checkAllocations()
{
    std::printf("\n-- allocations --\n");
    const std::vector<std::string> cymbals = gpuModels(true);
    malloc_logger = &countAllocation;
    watched.store(pthread_self());
    int* volatile one = new int(1);
    delete one;
    watched.store(nullptr);
    check(ownAllocations.exchange(0) == 2 && otherAllocations.exchange(0) == 0,
          "the counter sees this program's own new and delete, and tells them from a framework's");
    for (const bool gpu : {false, true}) {
        Kit kit(48000.0, 256);
        kit.swap(0, "shell_kick");
        kit.swap(1, "shell_snare");
        kit.swap(kFirstCymbalSlot + 9, "modal_cymbal_cpu");
        if (gpu)
            for (int i = 0; i < 6; ++i)
                kit.swap(kFirstCymbalSlot + i, i == 5 ? "sine" : cymbals[std::size_t(i) % cymbals.size()]);
        for (int b = 0; b < 320; ++b) {
            std::vector<KitEvent> events;
            if (b % 5 == 0)
                for (int s = 0; s < kTotalKitSlots; ++s)
                    events.push_back({s, {b % 15 == 10 ? ModelEventType::Choke : ModelEventType::Strike, 3 * s, 0.7f}});
            for (SlotBlockParams& p : kit.snapshot->slots) {
                p.tuneSemitones = float(b % 7) - 3.0f;
                p.decay = 1.0f + 0.1f * float(b % 3);
                p.mods[std::size_t(b) % kMaxModelMods] = 0.1f * float(b % 11);
            }
            if (b == 200)
                kit.swap(gpu ? kFirstCymbalSlot : kFirstCymbalSlot + 9, gpu ? cymbals[0] : "modal_cymbal_cpu");
            // The first blocks meet Metal's own caches, and the runtime's first autorelease page.
            kit.watch = b >= 20;
            kit.block(events);
        }
        const int own = ownAllocations.exchange(0), other = otherAllocations.exchange(0);
        check(own == 0 && (gpu || other == 0),
              std::string(gpu ? "with 5 GPU cymbals and the GPU sine beside three CPU Models" : "a kit of CPU Models") +
                  ", 300 blocks of Strikes, Chokes, a swap and moving parameters allocate and free nothing here (" +
                  std::to_string(own) + ")" + (gpu ? fmt("; Metal itself, %.0f times a block", other / 300.0) : ""));
    }
    malloc_logger = nullptr;
}

void checkMemory(int blocks)
{
    std::printf("\n-- memory --\n");
    const std::vector<std::string> cymbals = gpuModels(true);
    Kit kit(48000.0, 64);
    for (int i = 0; i < 3; ++i)
        kit.swap(kFirstCymbalSlot + i, cymbals[std::size_t(i) % cymbals.size()]);
    kit.swap(0, "sine");
    const auto run = [&](int count) {
        for (int b = 0; b < count; ++b) {
            std::vector<KitEvent> events;
            if (b % 750 == 0)  // once a second
                for (int s : {0, kFirstCymbalSlot, kFirstCymbalSlot + 1, kFirstCymbalSlot + 2})
                    events.push_back(kitStrike(s, 5));
            kit.block(events);
            kit.left.clear();
            kit.right.clear();
        }
    };
    run(2000);
    GpuWork work;
    const std::uint64_t before = footprint();
    run(blocks / 2);
    const std::uint64_t middle = footprint();
    run(blocks - blocks / 2);
    const std::uint64_t after = footprint();
    work.take();
    const auto grownKb = [](std::uint64_t from, std::uint64_t to) { return (double(to) - double(from)) / 1024.0; };
    check(work.commits == std::uint64_t(blocks) && work.failures == 0 && before > 0 && grownKb(before, middle) <= 1024.0 &&
              grownKb(middle, after) <= 1024.0,
          fmt("%.0f blocks of three GPU cymbals and the GPU sine: memory %+.0f KB in the first half and %+.0f in the second "
              "(each <= +1024)", blocks, grownKb(before, middle), grownKb(middle, after)) +
              fmt(", from %.1f MB", double(before) / 1048576.0) + ", with " + std::to_string(work.commits) +
              " command buffers, none failed");
}

} // namespace
} // namespace drum::test

int main(int argc, char** argv)
{
    using namespace drum::test;
    int soak = 10000;
    if (argc == 3 && std::string_view(argv[1]) == "--soak")
        soak = std::atoi(argv[2]);
    if ((argc != 1 && argc != 3) || soak <= 0) {
        std::fprintf(stderr, "usage: kit_render_test [--soak <blocks>]\n");
        return 2;
    }
    checkMemory(soak);  // first, before other checks leave memory for the system to take back
    checkCommandBuffers();
    checkAgainstOwnRender();
    checkFallingIdle();
    checkSwaps();
    checkSnareOrder();
    checkFullBlock();
    checkFailures();
    checkAllocations();
    std::printf("\nkit_render_test: %s\n", failures() == 0 ? "all checks passed" : (std::to_string(failures()) + " check(s) FAILED").c_str());
    return failures() == 0 ? 0 : 1;
}
