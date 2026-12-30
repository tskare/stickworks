#pragma once

// Internal extension hook for ModelRegistry.mm: allows optional local-only models to register
// alongside the built-in list when STICKWORKS_HAS_INTERNAL_MODELS is defined by an optional CMake module.

#include "DrumData.h"
#include "DrumModel.h"
#include "ModelRegistry.h"

#include <memory>
#include <span>
#include <string>

namespace drum {
class MetalBridge;
}

namespace drum::models {
std::unique_ptr<DrumModel> createModalCymbalCpuModel(std::shared_ptr<const DrumData> data, std::string* errorOut);
std::unique_ptr<DrumModel> createModalCymbalSavModel(std::shared_ptr<const DrumData> data, std::string* errorOut);
std::unique_ptr<DrumModel> createModalCymbalModel(std::shared_ptr<const DrumData> data,
                                                  std::shared_ptr<MetalBridge> bridge, std::string* errorOut);
} // namespace drum::models

namespace drum::ModelRegistry::detail {

using Bridge = std::shared_ptr<MetalBridge>;
using DataPtr = std::shared_ptr<const DrumData>;
using Error = std::string*;
using GpuFactory = std::unique_ptr<DrumModel> (*)(Bridge, Error);
using CpuFactory = std::unique_ptr<DrumModel> (*)(Error);
using CpuDataFactory = std::unique_ptr<DrumModel> (*)(DataPtr, Error);
using GpuDataFactory = std::unique_ptr<DrumModel> (*)(DataPtr, Bridge, Error);

struct Entry {
    const char* id;
    const char* displayName;
    SlotCategory category;
    const char* description;
    GpuFactory createGpu;  // exactly one of the two is set
    CpuFactory createCpu;
    const DrumData& (*drumData)() = nullptr;  // a cymbal's: what it is built from unless createWithDrumData() says so
    GpuDataFactory createGpuWithData = nullptr;
    CpuDataFactory createCpuWithData = nullptr;
};

constexpr Entry gpu(const char* id, const char* name, SlotCategory category, const char* description, GpuFactory create)
{
    return {id, name, category, description, create, nullptr};
}
constexpr Entry cpu(const char* id, const char* name, SlotCategory category, const char* description, CpuFactory create)
{
    return {id, name, category, description, nullptr, create};
}

// Non-owning shared_ptr for static compiled-in DrumData.
inline std::shared_ptr<const DrumData> builtIn(const DrumData& data) { return {std::shared_ptr<const DrumData>(), &data}; }

struct CymbalCpu {
    const DrumData& (*drumData)();
    CpuFactory create;
    CpuDataFactory createWithData;
};
struct CymbalGpu {
    const DrumData& (*drumData)();
    GpuFactory create;
    GpuDataFactory createWithData;
};
template <const DrumData& (*Data)(), CpuDataFactory Factory = &models::createModalCymbalCpuModel>
inline constexpr CymbalCpu cymbalCpu{Data, [](Error e) { return Factory(builtIn(Data()), e); }, Factory};
template <const DrumData& (*Data)(), GpuDataFactory Factory = &models::createModalCymbalModel>
inline constexpr CymbalGpu cymbalGpu{Data, [](Bridge bridge, Error e) { return Factory(builtIn(Data()), std::move(bridge), e); },
                                     Factory};

constexpr Entry gpu(const char* id, const char* name, SlotCategory category, const char* description, const CymbalGpu* cymbal)
{
    return {id, name, category, description, cymbal->create, nullptr, cymbal->drumData, cymbal->createWithData, nullptr};
}
constexpr Entry cpu(const char* id, const char* name, SlotCategory category, const char* description, const CymbalCpu* cymbal)
{
    return {id, name, category, description, nullptr, cymbal->create, cymbal->drumData, nullptr, cymbal->createWithData};
}

#ifdef STICKWORKS_HAS_INTERNAL_MODELS
std::span<const Entry> internalModelEntries();
#endif

} // namespace drum::ModelRegistry::detail
