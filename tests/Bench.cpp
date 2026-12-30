// bench: zero-JUCE block-timing benchmark (PROJECT_SPEC.md §2 "Benchmarks").
//
//   bench [--model <id>] [--block-size <N>] [--bloom on|off] [--blocks <N>] [--paced] [--keep-busy]
//   bench --kit [--block-size <N>] [--blocks <N>] [--paced] [--keep-busy]
//
// Benchmarks every Model in the registry, or only --model, at its default sound; a Model with a "bloom" modifier twice,
// with the Bloom on and off (spec §2, "Performance Target"), or once with --bloom. For each block size 64, 128, 256, 512 and 1024 (or only
// --block-size) at 48 kHz: prepare, a full-velocity Strike at the first block (no Choke, so every block times the
// active path), 20 warmup blocks, then N timed blocks (default 200). Reports wall-clock time around render() (CPU
// work + GPU + wait) and the GPU's own execution time, as median / p95 / p99 / max and as a share of the block's
// real-time deadline.
//
// The performance target's own case, in 11 s:
//   bench --model modal_cymbal --block-size 256 --bloom on --paced --blocks 2000
//
// --kit times whole kits instead, through KitMixer as the Standalone plays them: the default kit, whose cymbals are CPU
// Models; the same with its cymbals on the GPU, in one command buffer per block and in one each; and a big kit of ten
// cymbals, all three ways. Every Drum is struck again every 0.25 s, a quarter of them at a time, so that nothing falls
// idle (the table says if something did). Besides the wall-clock time around renderKitBlock() it reports what the block
// cost each side: the CPU's own work (all but the wait), the time blocked in the wait, and the GPU's execution time. The
// kit's target, in 20 s for the six kits:
//   bench --kit --block-size 256 --paced --blocks 500
//
//   --paced      dispatch one block per real-time block period instead of back to back, to expose idle-GPU wake-up
//                and clock-scaling costs
//   --keep-busy  run MetalBridge's GPU keep-busy filler during the run (spec §3 rule 6; off by default)
//
// Exits 0 when every reported timing is finite and positive.

#include "DrumModel.h"
#include "KitLayout.h"
#include "KitMixer.h"
#include "KitRenderer.h"
#include "ModelRegistry.h"

#include <pthread.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kSampleRate = 48000.0;
constexpr int kBlockSizes[] = {64, 128, 256, 512, 1024};
constexpr int kWarmupBlocks = 20;

struct Summary {
    double median = 0.0, p95 = 0.0, p99 = 0.0, max = 0.0;
};

// Nearest-rank percentiles.
Summary summarize(std::vector<double> values)
{
    Summary s;
    if (values.empty())
        return s;
    std::sort(values.begin(), values.end());
    auto rank = [&values](double q) {
        const auto n = values.size();
        const auto index = std::size_t(std::ceil(q * double(n)));
        return values[std::min(n - 1, index > 0 ? index - 1 : 0)];
    };
    s.median = rank(0.50);
    s.p95 = rank(0.95);
    s.p99 = rank(0.99);
    s.max = values.back();
    return s;
}

bool allPositiveFinite(const Summary& s)
{
    for (double v : {s.median, s.p95, s.p99, s.max})
        if (!std::isfinite(v) || !(v > 0.0))
            return false;
    return true;
}

// Times one Model at every block size. False if a timing is not finite and positive.
// `bloom` sets the "bloom" modifier, on a Model that has one; `hasBloom` says whether it does.
// `onlyBlockSize` is 0 for every size.
bool benchModel(drum::DrumModel& model, const drum::ModelInfo& info, int onlyBlockSize, int blocks, bool paced,
                bool keepBusy, bool hasBloom, bool bloom)
{
    std::printf("\nbench: model=%s (%s, %s)%s  rate=%.0f Hz  mode=%s  keep-busy=%s  blocks=%d (+%d warmup)\n\n",
                info.id.c_str(), info.displayName.c_str(), info.usesGpu ? "GPU" : "CPU",
                hasBloom ? (bloom ? "  Bloom on" : "  Bloom off") : "", kSampleRate, paced ? "paced" : "burst",
                keepBusy ? "on" : "off", blocks, kWarmupBlocks);
    std::printf("%5s %9s | %-59s | %s\n", "", "", "wall-clock (us)", "GPU (us)");
    std::printf("%5s %9s | %10s %10s %10s %10s %7s %7s | %10s %10s %10s %10s %7s\n", "block", "deadline", "median",
                "p95", "p99", "max", "med %dl", "p99 %dl", "median", "p95", "p99", "max", "p99 %dl");

    bool ok = true;
    drum::ModelParams params = drum::defaultParamsFor(model);
    if (hasBloom && !drum::setParamById(model, params, "bloom", bloom ? 1.0f : 0.0f))
        return false;
    for (int blockSize : kBlockSizes) {
        if (onlyBlockSize != 0 && blockSize != onlyBlockSize)
            continue;
        model.prepare(kSampleRate, blockSize);
        model.reset();
        std::vector<float> out(static_cast<std::size_t>(blockSize));
        std::vector<double> wallUs, gpuUs;
        wallUs.reserve(std::size_t(blocks));
        gpuUs.reserve(std::size_t(blocks));

        const double deadlineUs = 1e6 * double(blockSize) / kSampleRate;
        const auto period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(deadlineUs * 1e-6));
        const drum::ModelEvent strike{drum::ModelEventType::Strike, 0, 1.0f};

        const auto start = Clock::now();
        for (int i = 0; i < kWarmupBlocks + blocks; ++i) {
            if (paced)
                std::this_thread::sleep_until(start + i * period);  // the block's real-time slot
            const std::span<const drum::ModelEvent> events =
                i == 0 ? std::span<const drum::ModelEvent>(&strike, 1) : std::span<const drum::ModelEvent>();
            const auto t0 = Clock::now();
            model.render(out.data(), blockSize, events, params);
            const auto t1 = Clock::now();
            if (i >= kWarmupBlocks) {
                wallUs.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                gpuUs.push_back(model.lastGpuTimeSeconds() * 1e6);
            }
        }

        const Summary wall = summarize(wallUs);
        const Summary gpu = summarize(gpuUs);
        std::printf("%5d %9.1f | %10.1f %10.1f %10.1f %10.1f %6.1f%% %6.1f%% | ", blockSize, deadlineUs, wall.median,
                    wall.p95, wall.p99, wall.max, 100.0 * wall.median / deadlineUs, 100.0 * wall.p99 / deadlineUs);
        if (info.usesGpu)
            std::printf("%10.1f %10.1f %10.1f %10.1f %6.1f%%\n", gpu.median, gpu.p95, gpu.p99, gpu.max,
                        100.0 * gpu.p99 / deadlineUs);
        else
            std::printf("%10s %10s %10s %10s %7s\n", "n/a", "n/a", "n/a", "n/a", "n/a");

        if (!allPositiveFinite(wall)) {
            std::fprintf(stderr, "bench: %s block %d: a wall-clock timing is not finite and positive\n",
                         info.id.c_str(), blockSize);
            ok = false;
        }
        if (info.usesGpu && !allPositiveFinite(gpu)) {
            std::fprintf(stderr, "bench: %s block %d: a GPU timing is not finite and positive\n", info.id.c_str(),
                         blockSize);
            ok = false;
        }
    }
    return ok;
}

// ---- Whole kits --------------------------------------------------------------------------------------------------------

struct KitSetup {
    const char* name;
    bool allCymbalSlots;  // ten cymbals, the default kit's three over and over; otherwise just those three
    bool gpuCymbals;
    bool batched;         // the GPU cymbals share one command buffer per block
};

constexpr KitSetup kKits[] = {
    {"default kit, all on the CPU", false, false, true},
    {"  its cymbals on the GPU", false, true, true},
    {"  the same, a buffer each", false, true, false},
    {"10 cymbals, all on the CPU", true, false, true},
    {"  the cymbals on the GPU", true, true, true},
    {"  the same, a buffer each", true, true, false},
};

constexpr double kKitStrikeSeconds = 0.25;
constexpr int kKitStrikeGroups = 4;
constexpr double kKitWarmupSeconds = 0.5;
constexpr double kKitTargetShare = 0.5;  // of the deadline, for p99 (PROJECT_SPEC.md §2, "Performance Target")

// The GPU's version of a CPU Model, by the registry's naming: "modal_cymbal" for "modal_cymbal_cpu". Empty if none.
std::string gpuTwin(std::string_view id)
{
    constexpr std::string_view suffix = "_cpu";
    if (!id.ends_with(suffix))
        return {};
    const auto* info = drum::ModelRegistry::find(id.substr(0, id.size() - suffix.size()));
    return info != nullptr && info->usesGpu ? info->id : std::string();
}

// The Model that `setup` has in this slot; empty for none.
std::string kitModelId(const KitSetup& setup, const drum::KitSlotDef& def)
{
    std::string id(drum::defaultModelFor(def));
    if (def.category != drum::SlotCategory::Cymbal)
        return drum::ModelRegistry::isEmptyId(id) ? std::string() : id;
    if (setup.allCymbalSlots) {
        std::vector<std::string> defaults;
        for (const auto& other : drum::kKitSlots)
            if (other.category == drum::SlotCategory::Cymbal && !drum::ModelRegistry::isEmptyId(drum::defaultModelFor(other)))
                defaults.emplace_back(drum::defaultModelFor(other));
        id = defaults[std::size_t(def.index - drum::kFirstCymbalSlot) % defaults.size()];
    }
    if (drum::ModelRegistry::isEmptyId(id))
        return {};
    return setup.gpuCymbals ? gpuTwin(id) : id;
}

// Times one kit at one block size and prints its line. False if a timing is not finite and positive.
bool benchKit(const KitSetup& setup, int blockSize, int blocks, bool paced)
{
    std::array<std::unique_ptr<drum::DrumModel>, std::size_t(drum::kTotalKitSlots)> models;
    drum::KitSlotModels kit;
    const auto snapshot = std::make_unique<drum::KitBlockSnapshot>();
    std::vector<int> playing;  // slots
    for (const drum::KitSlotDef& def : drum::kKitSlots) {
        const auto s = std::size_t(def.index);
        const std::string id = kitModelId(setup, def);
        if (id.empty())
            continue;
        std::string error;
        models[s] = drum::ModelRegistry::create(id, &error);
        if (!models[s]) {
            std::fprintf(stderr, "bench: could not create '%s': %s\n", id.c_str(), error.c_str());
            return false;
        }
        models[s]->prepare(kSampleRate, blockSize);
        kit[s].model = models[s].get();
        kit[s].sympathetic = dynamic_cast<drum::SympatheticInput*>(models[s].get());
        snapshot->slots[s].mods = drum::defaultParamsFor(*models[s]).mods;
        snapshot->slots[s].pan = def.defaultPan;
        playing.push_back(def.index);
    }
    constexpr drum::MixBusParams bus = drum::kDefaultMixBus;
    snapshot->overheadLevel = bus.overheadLevel;
    snapshot->roomLevel = bus.roomLevel;
    snapshot->roomSize = bus.roomSize;
    snapshot->busCompAmount = bus.busCompAmount;
    snapshot->sympatheticBleed = drum::kDefaultSympatheticBleed;
    const auto mixer = std::make_unique<drum::KitMixer>();
    mixer->prepare(kSampleRate, blockSize);
    mixer->setGpuBatching(setup.batched);

    std::vector<float> left(static_cast<std::size_t>(blockSize)), right(left.size());
    std::vector<double> wall, cpu, wait, gpu, idle;
    for (auto* values : {&wall, &cpu, &wait, &gpu, &idle})
        values->reserve(std::size_t(blocks));
    std::vector<drum::KitEvent> events;
    events.reserve(playing.size());

    const double deadlineUs = 1e6 * double(blockSize) / kSampleRate;
    const auto period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(deadlineUs * 1e-6));
    const int warmup = int(std::ceil(kKitWarmupSeconds * kSampleRate / blockSize));
    const auto groupSamples = std::int64_t(kKitStrikeSeconds * kSampleRate) / kKitStrikeGroups;
    const auto strikeGroup = [&](std::int64_t blockStart) {  // the group struck within this block, if one is
        events.clear();
        const std::int64_t n = (blockStart + groupSamples - 1) / groupSamples;
        if (n * groupSamples >= blockStart + blockSize)
            return;
        for (std::size_t i = std::size_t(n % kKitStrikeGroups); i < playing.size(); i += kKitStrikeGroups) {
            drum::KitEvent e;
            e.slotIndex = playing[i];
            e.event.sampleOffset = int(n * groupSamples - blockStart);
            e.event.velocity = 0.9f;
            if (playing[i] == drum::kFirstHatSlot)
                e.event.articulation = drum::Articulation::Open;
            events.push_back(e);
        }
    };

    std::uint64_t fewest = ~std::uint64_t(0), most = 0;  // command buffers per block
    const std::uint64_t failuresBefore = drum::gpuCounters().failures;
    const auto start = Clock::now();
    for (int b = 0; b < warmup + blocks; ++b) {
        strikeGroup(std::int64_t(b) * blockSize);
        if (paced)
            std::this_thread::sleep_until(start + b * period);  // the block's real-time slot
        const drum::GpuCounters before = drum::gpuCounters();
        const auto t0 = Clock::now();
        mixer->renderKitBlock(kit, left.data(), right.data(), blockSize, events, *snapshot);
        const auto t1 = Clock::now();
        const drum::GpuCounters after = drum::gpuCounters();
        if (b < warmup)
            continue;
        const double wallUs = std::chrono::duration<double, std::micro>(t1 - t0).count();
        const double waitUs = 1e6 * (after.waitSeconds - before.waitSeconds);
        wall.push_back(wallUs);
        wait.push_back(waitUs);
        cpu.push_back(wallUs - waitUs);
        gpu.push_back(1e6 * (after.gpuSeconds - before.gpuSeconds));
        idle.push_back(double(std::count_if(models.begin(), models.end(),
                                            [](const auto& model) { return model && model->isIdle(); })));
        fewest = std::min(fewest, after.commits - before.commits);
        most = std::max(most, after.commits - before.commits);
    }

    const Summary w = summarize(wall), c = summarize(cpu), q = summarize(wait), g = summarize(gpu), i = summarize(idle);
    std::printf("%-28s %6zu %5.0f/%-3.0f ", setup.name, playing.size(), i.median, i.max);
    const std::string buffers = fewest == most ? std::to_string(most) : std::to_string(fewest) + "-" + std::to_string(most);
    std::printf("%7s | %8.0f %8.0f %8.0f %8.0f %6.1f%% %-6s | %8.0f %8.0f | ", buffers.c_str(), w.median, w.p95, w.p99,
                w.max, 100.0 * w.p99 / deadlineUs, w.p99 <= kKitTargetShare * deadlineUs ? "met" : "MISSED", c.median, c.p99);
    if (setup.gpuCymbals)
        std::printf("%8.0f %8.0f | %8.0f %8.0f\n", q.median, q.p99, g.median, g.p99);
    else
        std::printf("%8s %8s | %8s %8s\n", "-", "-", "-", "-");

    const std::uint64_t failed = drum::gpuCounters().failures - failuresBefore;
    const bool ok = allPositiveFinite(w) && allPositiveFinite(c) &&
                    (!setup.gpuCymbals || (allPositiveFinite(g) && failed == 0));
    if (!ok)
        std::fprintf(stderr, "bench: %s: a timing is not finite and positive, or a command buffer failed (%llu)\n",
                     setup.name, static_cast<unsigned long long>(failed));
    return ok;
}

bool benchKits(int onlyBlockSize, int blocks, bool paced, bool keepBusy)
{
    bool ok = true;
    for (int blockSize : kBlockSizes) {
        if (onlyBlockSize != 0 && blockSize != onlyBlockSize)
            continue;
        const double deadlineUs = 1e6 * double(blockSize) / kSampleRate;
        std::printf("\nbench: kits  block=%d  rate=%.0f Hz  deadline=%.1f us  mode=%s  keep-busy=%s  blocks=%d (+%.1f s "
                    "warmup)\nEvery Drum is struck every %.2f s, a quarter of them at a time. Times in us; target: "
                    "wall-clock p99 <= %.0f.\n\n",
                    blockSize, kSampleRate, deadlineUs, paced ? "paced" : "burst", keepBusy ? "on" : "off", blocks,
                    kKitWarmupSeconds, kKitStrikeSeconds, kKitTargetShare * deadlineUs);
        std::printf("%-28s %6s %9s %7s | %-49s | %-17s | %-17s | %s\n", "", "", "idle", "buffers", "wall-clock",
                    "CPU work", "waiting", "GPU");
        std::printf("%-28s %6s %9s %7s | %8s %8s %8s %8s %7s %-6s | %8s %8s | %8s %8s | %8s %8s\n", "kit", "Drums",
                    "med/max", "/block", "median", "p95", "p99", "max", "p99 %dl", "target", "median", "p99", "median",
                    "p99", "median", "p99");
        for (const KitSetup& setup : kKits)
            ok = benchKit(setup, blockSize, blocks, paced) && ok;
    }
    return ok;
}

void usage()
{
    std::fprintf(stderr, "usage: bench [--kit | --model <id>] [--block-size 64|128|256|512|1024] [--bloom on|off] "
                         "[--blocks <N>] [--paced] [--keep-busy]\n");
}

} // namespace

int main(int argc, char** argv)
{
    // Time the Models the way an audio callback runs: on a thread the OS keeps on fast cores at full clock. At the
    // default QoS, paced runs (which sleep between blocks) measured the CPU Model at anywhere from 6% to 37% of the
    // deadline from one run to the next.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    std::string onlyModel;
    int onlyBlockSize = 0;  // every size
    std::string onlyBloom;  // both
    int blocks = 200;
    bool kit = false;
    bool paced = false;
    bool keepBusy = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            onlyModel = argv[++i];
        } else if (arg == "--blocks" && i + 1 < argc) {
            blocks = std::atoi(argv[++i]);
            if (blocks <= 0) {
                std::fprintf(stderr, "bench: --blocks must be a positive integer\n");
                return 2;
            }
        } else if (arg == "--block-size" && i + 1 < argc) {
            onlyBlockSize = std::atoi(argv[++i]);
            if (std::find(std::begin(kBlockSizes), std::end(kBlockSizes), onlyBlockSize) == std::end(kBlockSizes)) {
                usage();
                return 2;
            }
        } else if (arg == "--bloom" && i + 1 < argc) {
            onlyBloom = argv[++i];
            if (onlyBloom != "on" && onlyBloom != "off") {
                usage();
                return 2;
            }
        } else if (arg == "--kit") {
            kit = true;
        } else if (arg == "--paced") {
            paced = true;
        } else if (arg == "--keep-busy") {
            keepBusy = true;
        } else {
            usage();
            return 2;
        }
    }

    if (kit && (!onlyModel.empty() || !onlyBloom.empty())) {
        usage();
        return 2;
    }

    std::vector<const drum::ModelInfo*> selected;
    std::printf("models:");
    for (const drum::ModelInfo& m : drum::ModelRegistry::list()) {
        std::printf(" %s", m.id.c_str());
        if (onlyModel.empty() || m.id == onlyModel)
            selected.push_back(&m);
    }
    std::printf("\n");
    if (selected.empty()) {
        std::fprintf(stderr, "bench: unknown model '%s'\n", onlyModel.c_str());
        return 1;
    }

    if (keepBusy) {
        std::string error;
        if (!drum::ModelRegistry::setKeepBusyEnabled(true, &error)) {
            std::fprintf(stderr, "bench: could not start the keep-busy filler: %s\n", error.c_str());
            return 1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));  // let the filler bring the GPU up
    }

    bool ok = true;
    if (kit) {
        ok = benchKits(onlyBlockSize, blocks, paced, keepBusy);
        selected.clear();
    }
    for (const drum::ModelInfo* info : selected) {
        std::string error;
        const auto model = drum::ModelRegistry::create(info->id, &error);
        if (!model) {
            std::fprintf(stderr, "bench: could not create '%s': %s\n", info->id.c_str(), error.c_str());
            ok = false;
            continue;
        }
        const bool hasBloom = drum::findParam(model->paramSpecs(), "bloom") >= 0;
        for (const bool bloom : {true, false}) {
            if (!hasBloom && !bloom)
                continue;  // no Bloom to switch off: one run
            if (hasBloom && !onlyBloom.empty() && bloom != (onlyBloom == "on"))
                continue;
            ok = benchModel(*model, *info, onlyBlockSize, blocks, paced, keepBusy, hasBloom, bloom) && ok;
        }
    }

    if (keepBusy)
        drum::ModelRegistry::setKeepBusyEnabled(false);

    std::printf("\nbench: %s\n", ok ? "all timings finite and positive" : "FAILED");
    return ok ? 0 : 1;
}
