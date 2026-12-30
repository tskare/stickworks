#include "ModelMenu.h"

#include <utility>

namespace ui {
namespace {

using drum::SlotCategory;

juce::String physicsTag(std::string_view id)
{
    if (id == "modal_cymbal_sav") return "SAV";
    if (id == "fdtd2d_surface") return "FDTD";
    if (id == "dwm2d_mesh") return "DWM";
    if (id == "modal_parametric") return "LAB";
    return {};
}

class ModelMenuItem final : public juce::PopupMenu::CustomComponent, public juce::SettableTooltipClient {
public:
    explicit ModelMenuItem(const drum::ModelInfo& info)
        : name_(info.displayName), physics_(physicsTag(info.id)), gpu_(info.usesGpu)
    {
        setTooltip(juce::String(info.description));
    }

    void getIdealSize(int& width, int& height) override
    {
        getLookAndFeel().getIdealPopupMenuItemSize(name_, false, 24, width, height);
        width += physics_.isEmpty() ? 44 : 86;
    }

    void paint(juce::Graphics& g) override
    {
        if (const auto* item = getItem()) {
            auto area = getLocalBounds();
            const auto badgeArea = area.removeFromRight(physics_.isEmpty() ? 44 : 86);
            getLookAndFeel().drawPopupMenuItem(g, getLocalBounds(), false, item->isEnabled, isItemHighlighted(),
                                               item->isTicked, false, {}, {}, nullptr, nullptr);
            g.setColour(kTextColour);
            g.setFont(getLookAndFeel().getPopupMenuFont());
            g.drawText(name_, area.withTrimmedLeft(26), juce::Justification::centredLeft, true);

            auto badges = badgeArea.reduced(5, 0);
            const auto device = badges.removeFromRight(34).toFloat();
            drawPill(g, device.withSizeKeepingCentre(34.0f, 15.0f), gpu_ ? "GPU" : "CPU",
                     gpu_ ? kGpuBadgeColour : kDimTextColour);
            if (physics_.isNotEmpty()) {
                const auto tag = badges.removeFromLeft(36).toFloat();
                drawPill(g, tag.withSizeKeepingCentre(36.0f, 15.0f), physics_, kWarmAccentColour);
            }
        }
    }

private:
    const juce::String name_, physics_;
    const bool gpu_;
};

const char* categoryName(SlotCategory category)
{
    switch (category) {
    case SlotCategory::Shell: return "Shells";
    case SlotCategory::HiHat: return "Hi-Hat";
    case SlotCategory::Cymbal: return "Cymbals";
    case SlotCategory::Aux: return "Aux Percussion";
    case SlotCategory::Any: return "Physics Lab & Experimental";
    }
    return "";
}

void fillMenu(juce::PopupMenu& menu, SlotCategory category, std::string_view currentId,
              const std::function<void(std::string_view)>& onPick)
{
    const auto add = [&](juce::PopupMenu::Item item, std::string_view id) {
        item.isTicked = id == currentId || (id == drum::ModelRegistry::kEmptyId && drum::ModelRegistry::isEmptyId(currentId));
        if (onPick)
            item.action = [onPick, id] { onPick(id); };
        menu.addItem(std::move(item));
    };

    juce::PopupMenu::Item empty{"Empty (none)"};
    empty.itemID = 1;
    add(std::move(empty), drum::ModelRegistry::kEmptyId);
    const auto models = drum::ModelRegistry::list();
    const auto group = [&](SlotCategory section, const juce::String& heading) {
        menu.addSectionHeader(heading);
        for (std::size_t i = 0; i < models.size(); ++i) {
            if (models[i].category != section)
                continue;
            juce::PopupMenu::Item item{juce::String(models[i].displayName)};
            item.itemID = 2 + int(i);
            item.customComponent = new ModelMenuItem(models[i]);
            add(std::move(item), models[i].id);
        }
    };
    group(category, "Recommended (" + juce::String(categoryName(category)) + ")");
    if (category != SlotCategory::Any)
        group(SlotCategory::Any, categoryName(SlotCategory::Any));
    for (const auto other : {SlotCategory::Shell, SlotCategory::HiHat, SlotCategory::Cymbal, SlotCategory::Aux})
        if (other != category)
            group(other, categoryName(other));
}

} // namespace

void populateModelComboBox(juce::ComboBox& box, SlotCategory category)
{
    box.clear(juce::dontSendNotification);
    fillMenu(*box.getRootMenu(), category, {}, {});
}

juce::PopupMenu buildModelSubMenu(SlotCategory category, std::string_view currentId,
                                std::function<void(std::string_view)> onPick)
{
    juce::PopupMenu menu;
    fillMenu(menu, category, currentId, onPick);
    return menu;
}

void showModelInComboBox(juce::ComboBox& box, std::string_view id)
{
    if (const auto* info = findModel(id)) {
        box.setSelectedId(2 + int(info - drum::ModelRegistry::list().data()), juce::dontSendNotification);
        box.setTooltip(juce::String(info->description));
    } else if (drum::ModelRegistry::isEmptyId(id)) {
        box.setSelectedId(1, juce::dontSendNotification);
        box.setTooltip("No Model. This slot is silent.");
    } else {
        box.setText("Missing: " + juce::String(std::string(id)), juce::dontSendNotification);
        box.setTooltip("This Model is missing from this build.");
    }
}

std::string_view modelIdForItem(int itemId)
{
    if (itemId == 1)
        return drum::ModelRegistry::kEmptyId;
    const auto models = drum::ModelRegistry::list();
    return itemId >= 2 && itemId - 2 < int(models.size()) ? models[std::size_t(itemId - 2)].id : std::string_view{};
}

void stepModel(juce::ComboBox& box, int direction)
{
    const int count = box.getNumItems();
    if (count == 0)
        return;
    const int current = box.getSelectedItemIndex();
    const int start = current >= 0 ? current : (direction > 0 ? count - 1 : 0);
    box.setSelectedItemIndex((start + direction + count) % count, juce::sendNotificationSync);
}

std::string_view pairedGpuCpuModelId(std::string_view id)
{
    // Generic convention: "<base>_cpu" pairs with "<base>" when both exist in ModelRegistry.
    constexpr std::string_view kCpuSuffix = "_cpu";
    if (id.ends_with(kCpuSuffix)) {
        const std::string_view gpuId = id.substr(0, id.size() - kCpuSuffix.size());
        if (const auto* info = drum::ModelRegistry::find(gpuId); info != nullptr && info->usesGpu)
            return info->id;
        return {};
    }
    const std::string cpuId = std::string(id) + std::string(kCpuSuffix);
    if (const auto* info = drum::ModelRegistry::find(cpuId); info != nullptr && !info->usesGpu)
        return info->id;
    return {};
}

} // namespace ui
