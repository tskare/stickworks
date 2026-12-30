// The second half of dispatch_test's part "gpu": the Standalone's processor puts all of a kit's GPU Models into one
// command buffer per callback, in both dispatch steps, and says when one fails. (kit_render_test has the renderer's own
// checks.)

#include "DispatchTest.h"

#include "KitRenderer.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace dispatch_test {
namespace {

// Six GPU cymbals and the GPU sine on the right, a CPU cymbal on the left.
bool openGpuKit(Host& host, StickworksProcessor::Dispatch dispatch)
{
    std::vector<std::pair<int, std::string>> models = {{kKick, "sine"}, {kCowbell, "modal_cymbal_cpu"}};
    std::vector<std::string> gpu;
    for (const drum::ModelInfo& info : drum::ModelRegistry::list())
        if (info.usesGpu && info.category == drum::SlotCategory::Cymbal)
            gpu.push_back(info.id);
    for (int i = 0; i < 6; ++i)
        models.push_back({kCrash + i, gpu[std::size_t(i) % gpu.size()]});
    const bool ok = host.open(models, dispatch);
    for (const auto& [slot, id] : models)
        host.set(StickworksProcessor::slotParamId(slot, "pan"), slot == kCowbell ? -1.0f : 1.0f);
    return ok;
}

bool strikeAll(Host& host)
{
    bool ok = true;
    for (int s : {int(kKick), int(kCowbell), kCrash, kCrash + 1, kCrash + 2, kCrash + 3, kCrash + 4, kCrash + 5})
        ok = host.processor.pushUiEvent(s, {.type = drum::ModelEventType::Strike, .velocity = 0.5f}) && ok;
    return ok;
}

} // namespace

void checkGpuKit()
{
    for (const StickworksProcessor::Dispatch dispatch : {StickworksProcessor::Dispatch{1, 2}, {2, 2}}) {
        const std::string name = "Step " + std::to_string(dispatch.step) + ": ";
        constexpr int kBefore = 20, kAfter = 180;
        Stereo out[2];
        std::uint64_t failed[2] = {};
        bool ok = true;
        for (int faulty = 0; faulty < 2; ++faulty) {
            Host host;
            ok = openGpuKit(host, dispatch) && strikeAll(host) && ok;
            const drum::GpuCounters before = drum::gpuCounters();
            ok = host.run(kBefore, out[faulty]) && ok;
            if (faulty == 1)
                drum::injectGpuFaults(drum::GpuFault::RunsButFails, 1);
            ok = host.run(kAfter, out[faulty]) && ok;
            const drum::GpuCounters after = drum::gpuCounters();
            failed[faulty] = host.processor.status().failedGpuBlocks;
            if (faulty == 0)
                check(ok && after.commits - before.commits == kBefore + kAfter &&
                          after.waits - before.waits == kBefore + kAfter,
                      name + "seven GPU Models and a CPU one take " + std::to_string(after.commits - before.commits) +
                          " commits and " + std::to_string(after.waits - before.waits) + " waits in " +
                          std::to_string(kBefore + kAfter) + " callbacks");
        }
        // Step 2 plays the faulty block latencyBlocks later. The left channel has only the CPU's cymbal.
        const std::size_t block = 256, bad = (kBefore + std::size_t(dispatch.step == 2 ? dispatch.latencyBlocks : 0)) * block;
        bool silent = true, others = true;
        for (std::size_t i = 0; i < out[0].right.size(); ++i) {
            if (i >= bad && i < bad + block)
                silent = silent && out[1].right[i] == 0.0f;
            else
                others = others && out[1].right[i] == out[0].right[i];
        }
        check(ok && failed[0] == 0 && failed[1] == 1 && silent && others && out[0].left == out[1].left,
              name + "a failed command buffer silences the GPU's slots for one block, counted, and nothing else");
    }
}

} // namespace dispatch_test
