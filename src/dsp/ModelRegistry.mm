#include "ModelRegistry.h"

#include "DrumData.h"
#include "HiHatData.h"
#include "MetalBridge.h"
#include "ModelRegistryExt.h"
#include "ShellModel.h"

#include <mutex>
#include <vector>

namespace drum::models {
// Model factories (no public headers; CPU models do not touch Metal).
std::unique_ptr<DrumModel> createSineModel(std::shared_ptr<MetalBridge> bridge, std::string* errorOut);
std::unique_ptr<DrumModel> createFdtd2dModel(std::string* errorOut);
std::unique_ptr<DrumModel> createDwm2dModel(std::string* errorOut);
std::unique_ptr<DrumModel> createParametricModalModel(std::string* errorOut);
// Shells
std::unique_ptr<DrumModel> createUnifiedShellModel(ShellKind kind, std::string* errorOut);
// Hi-hats
std::unique_ptr<DrumModel> createHiHatModel(const hihat::HiHatData& data, std::string* errorOut);
// Aux percussion
std::unique_ptr<DrumModel> createCowbellModel(std::string* errorOut);
std::unique_ptr<DrumModel> createWg1dPercModel(std::string* errorOut);
} // namespace drum::models

namespace drum::ModelRegistry {
namespace {

using detail::Bridge;
using detail::cpu;
using detail::cymbalCpu;
using detail::cymbalGpu;
using detail::DataPtr;
using detail::Entry;
using detail::Error;
using detail::gpu;

// Explicit list (avoids static-initializer stripping from static library drum_core).
// clang-format off
constexpr Entry kEntries[] = {
    // Any slot
    gpu("sine", "Sine", SlotCategory::Any, "A 440 Hz test tone, rendered on the GPU.", &models::createSineModel),
    cpu("fdtd2d_surface", "2D FDTD Membrane / Plate", SlotCategory::Any, "A round drumhead or metal plate, stepped by finite differences.", &models::createFdtd2dModel),
    cpu("dwm2d_mesh", "2D Waveguide Mesh", SlotCategory::Any, "A round membrane of scattering waves, its rim held, sprung or free.", &models::createDwm2dModel),
    cpu("modal_parametric", "Parametric Mode Lab", SlotCategory::Any, "Up to 256 Modes placed by a law picked live: membrane, plate, bar, power law, clusters.", &models::createParametricModalModel),
    // Shells
    cpu("shell_kick", "Shell: Kick", SlotCategory::Shell, "22-inch ported kick: two heads, the port and a choice of beaters.", [](Error e) { return models::createUnifiedShellModel(ShellKind::Kick, e); }),
    cpu("shell_snare", "Shell: Snare", SlotCategory::Shell, "14-inch snare with its wires, rimshot and cross-stick.", [](Error e) { return models::createUnifiedShellModel(ShellKind::Snare, e); }),
    cpu("shell_tom_hi", "Shell: High Tom", SlotCategory::Shell, "12-inch rack tom.", [](Error e) { return models::createUnifiedShellModel(ShellKind::TomHigh, e); }),
    cpu("shell_tom_mid", "Shell: Mid Tom", SlotCategory::Shell, "14-inch tom, halfway between the high and the floor tom.", [](Error e) { return models::createUnifiedShellModel(ShellKind::TomMid, e); }),
    cpu("shell_tom_floor", "Shell: Floor Tom", SlotCategory::Shell, "16-inch floor tom.", [](Error e) { return models::createUnifiedShellModel(ShellKind::TomFloor, e); }),
    // Hi-hats
    cpu("hihat_modal", "Playable Hi-Hat", SlotCategory::HiHat, "14-inch hi-hat pair with a pedal: bark, chick, splash and three closed strategies.", [](Error e) { return models::createHiHatModel(hihat::hihat14(), e); }),
    // Cymbals (fitted from CC0 Virtuosity Drums recordings)
    cpu("modal_cymbal_cpu", "Crash (CPU)", SlotCategory::Cymbal, "Crash cymbal with the Bloom, on the CPU, fitted from CC0 Virtuosity Drums recordings. The bow and the bell are provisional.", &cymbalCpu<&drums::crash_cc0>),
    gpu("modal_cymbal", "Crash (GPU)", SlotCategory::Cymbal, "Crash cymbal with the Bloom, on the GPU, fitted from CC0 Virtuosity Drums recordings. The bow and the bell are provisional.", &cymbalGpu<&drums::crash_cc0>),
    cpu("modal_cymbal_sav", "Crash (Bilbao SAV)", SlotCategory::Cymbal, "Experimental crash with Bilbao Offset-SAV nonlinear modal coupling and Berger tension glide, on the CPU.", &cymbalCpu<&drums::crash_cc0, &models::createModalCymbalSavModel>),
    cpu("modal_ride_cpu", "Ride (CPU)", SlotCategory::Cymbal, "Ride, bow and bell, on the CPU, fitted from CC0 Virtuosity Drums recordings. The edge is provisional.", &cymbalCpu<&drums::ride20>),
    gpu("modal_ride", "Ride (GPU)", SlotCategory::Cymbal, "Ride, bow and bell, on the GPU, fitted from CC0 Virtuosity Drums recordings. The edge is provisional.", &cymbalGpu<&drums::ride20>),
    cpu("modal_flat_ride_cpu", "Flat Ride (CPU)", SlotCategory::Cymbal, "Flat ride, on the CPU, fitted from CC0 Virtuosity Drums recordings. The bell and the edge are provisional.", &cymbalCpu<&drums::flat_ride_cc0>),
    gpu("modal_flat_ride", "Flat Ride (GPU)", SlotCategory::Cymbal, "Flat ride, on the GPU, fitted from CC0 Virtuosity Drums recordings. The bell and the edge are provisional.", &cymbalGpu<&drums::flat_ride_cc0>),
    cpu("modal_crash18_cpu", "Dark Crash (CPU)", SlotCategory::Cymbal, "Dark crash with the Bloom, on the CPU, fitted from CC0 Virtuosity Drums recordings. The bow and the bell are provisional.", &cymbalCpu<&drums::crash_dark_cc0>),
    gpu("modal_crash18", "Dark Crash (GPU)", SlotCategory::Cymbal, "Dark crash with the Bloom, on the GPU, fitted from CC0 Virtuosity Drums recordings. The bow and the bell are provisional.", &cymbalGpu<&drums::crash_dark_cc0>),
    // Aux percussion
    cpu("cowbell_modal", "Cowbell", SlotCategory::Aux, "Three designed cowbells, struck from mouth to crown, open or taped.", &models::createCowbellModel),
    cpu("wg1d_perc", "1D Waveguide Aux", SlotCategory::Aux, "Woodblock, clave, agogo and tubular bell from 1D waveguides.", &models::createWg1dPercModel),
};
// clang-format on

std::span<const Entry> allEntries()
{
    static const std::vector<Entry> entries = [] {
        std::vector<Entry> result(std::begin(kEntries), std::end(kEntries));
#ifdef STICKWORKS_HAS_INTERNAL_MODELS
        const auto extras = detail::internalModelEntries();
        result.insert(result.end(), extras.begin(), extras.end());
#endif
        return result;
    }();
    return entries;
}

// Weak pointer + intentional leak avoid destroying Metal objects during static teardown.
struct BridgeState {
    std::mutex mutex;
    std::weak_ptr<MetalBridge> bridge;
    bool keepBusy = false;
};

BridgeState& bridgeState()
{
    static BridgeState* state = new BridgeState();
    return *state;
}

std::shared_ptr<MetalBridge> sharedBridge(std::string* errorOut)
{
    BridgeState& state = bridgeState();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (auto bridge = state.bridge.lock())
        return bridge;

    auto bridge = MetalBridge::create(errorOut);
    if (!bridge)
        return nullptr;
    if (state.keepBusy && !bridge->setKeepBusy(true, errorOut))
        return nullptr;
    state.bridge = bridge;
    return bridge;
}

std::string availableIds()
{
    std::string ids;
    for (const Entry& entry : allEntries()) {
        if (!ids.empty())
            ids += ", ";
        ids += entry.id;
    }
    return ids;
}

std::unique_ptr<DrumModel> build(const Entry& entry, std::shared_ptr<const DrumData> data, std::string* errorOut)
{
    std::string error;
    std::unique_ptr<DrumModel> model;
    if (entry.createCpu != nullptr) {
        model = data ? entry.createCpuWithData(std::move(data), &error) : entry.createCpu(&error);
    } else {
        auto bridge = sharedBridge(&error);
        if (!bridge) {
            if (errorOut != nullptr)
                *errorOut = error.empty() ? "Metal: initialization failed" : error;
            return nullptr;
        }
        model = data ? entry.createGpuWithData(std::move(data), std::move(bridge), &error)
                     : entry.createGpu(std::move(bridge), &error);
    }
    if (!model && errorOut != nullptr)
        *errorOut = error.empty() ? "could not create model '" + std::string(entry.id) + "'" : error;
    return model;
}

} // namespace

std::span<const ModelInfo> list()
{
    static const std::vector<ModelInfo> infos = [] {
        std::vector<ModelInfo> result;
        for (const Entry& entry : allEntries())
            result.push_back({entry.id, entry.displayName, entry.createGpu != nullptr, entry.category, entry.description,
                              entry.drumData != nullptr ? entry.drumData().name : ""});
        return result;
    }();
    return infos;
}

const ModelInfo* find(std::string_view id)
{
    for (const ModelInfo& info : list())
        if (id == info.id)
            return &info;
    return nullptr;
}

std::unique_ptr<DrumModel> create(std::string_view id, std::string* errorOut)
{
    if (isEmptyId(id)) {
        if (errorOut != nullptr)
            errorOut->clear();
        return nullptr;
    }
    for (const Entry& entry : allEntries())
        if (id == entry.id)
            return build(entry, nullptr, errorOut);
    if (errorOut != nullptr)
        *errorOut = "unknown model id '" + std::string(id) + "' (available: " + availableIds() + ")";
    return nullptr;
}

std::unique_ptr<DrumModel> createWithDrumData(std::string_view id, std::shared_ptr<const DrumData> data,
                                              std::string* errorOut)
{
    for (const Entry& entry : allEntries())
        if (id == entry.id && entry.drumData != nullptr && data)
            return build(entry, std::move(data), errorOut);
    if (errorOut != nullptr)
        *errorOut = data ? "'" + std::string(id) + "' is not a Model built from Drum data" : "no Drum data";
    return nullptr;
}

bool setKeepBusyEnabled(bool enabled, std::string* errorOut)
{
    BridgeState& state = bridgeState();
    std::shared_ptr<MetalBridge> bridge;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.keepBusy = enabled;
        bridge = state.bridge.lock();
    }
    return !bridge || bridge->setKeepBusy(enabled, errorOut);
}

} // namespace drum::ModelRegistry
