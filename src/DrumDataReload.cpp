// Message-thread hot-reload of a slot's drum.toml + CSVs from disk (developer convenience).
// Builds and prepares the new Model off-thread before publishing via the normal atomic swap; errors leave the slot intact.

#include "PluginProcessor.h"

#include "DrumDataLoader.h"

#include <cstdlib>

#ifndef STICKWORKS_ASSETS_DIR
#define STICKWORKS_ASSETS_DIR ""  // CMake gives the source tree's
#endif

std::string StickworksProcessor::drumDataFolder(int slotIndex) const
{
    const drum::ModelInfo* const info = drum::ModelRegistry::find(requestedModelId(slotIndex));
    if (info == nullptr || info->drumData.empty())
        return {};
    const char* const chosen = std::getenv("STICKWORKS_ASSETS_DIR");
    const std::string assets = chosen != nullptr && *chosen != '\0' ? chosen : STICKWORKS_ASSETS_DIR;
    return assets.empty() ? std::string() : assets + "/mode_tables/" + info->drumData;
}

bool StickworksProcessor::reloadSlotDrumData(int slotIndex)
{
    Slot* slot = slotAt(slotIndex);
    if (slot == nullptr)
        return false;
    const std::string folder = drumDataFolder(slotIndex);
    const auto fail = [&](std::string error) {
        // The folder is in the button's tooltip; the status line has no room for it.
        if (error.starts_with(folder + "/"))
            error.erase(0, folder.size() + 1);
        slot->reloadError = "not reloaded: " + error;
        return false;
    };
    if (folder.empty())
        return fail("no folder with this Model's drum.toml is known (STICKWORKS_ASSETS_DIR can give it)");
    std::string error;
    const auto loaded = drum::loadDrumData(folder, &error);
    if (!loaded)
        return fail(error);
    const std::string modelId = slot->requestedId;
    auto model = drum::ModelRegistry::createWithDrumData(modelId, drum::drumDataOf(loaded), &error);
    if (!model)
        return fail(error);

    // A modifier at its default stands for the Drum data's own value, so it goes to the new default. One that the user
    // has moved stays where it is.
    std::array<bool, drum::kMaxModelMods> atDefault{};
    for (std::size_t i = 0; i < slot->specCount; ++i)
        atDefault[i] = juce::exactlyEqual(slot->mods[i]->load(std::memory_order_relaxed), slot->specs[i].defaultNorm);
    auto next = makeSlotModel(*slot, modelId, std::move(model));
    slot->drumDataNote = "drum.toml read at " + juce::Time::getCurrentTime().toString(false, true, true, true).toStdString();
    beginSwap(*slot);
    for (std::size_t i = 0; i < slot->specCount; ++i)
        if (atDefault[i])
            setParameterValue(slotModId(slotIndex, int(i)), slot->specs[i].defaultNorm);
    publish(*slot, std::move(next));
    return true;
}

const std::string& StickworksProcessor::drumDataNote(int slotIndex) const
{
    static const std::string none;
    const Slot* slot = slotAt(slotIndex);
    return slot != nullptr ? slot->drumDataNote : none;
}
