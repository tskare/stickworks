#pragma once

#include "Widgets.h"

#include <functional>

namespace ui {

void populateModelComboBox(juce::ComboBox&, drum::SlotCategory);
juce::PopupMenu buildModelSubMenu(drum::SlotCategory, std::string_view currentId,
                                std::function<void(std::string_view)> onPick);
void showModelInComboBox(juce::ComboBox&, std::string_view modelId);
std::string_view modelIdForItem(int itemId);
void stepModel(juce::ComboBox&, int direction);
std::string_view pairedGpuCpuModelId(std::string_view id);

} // namespace ui
