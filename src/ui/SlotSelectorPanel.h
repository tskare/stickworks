#pragma once

// All 25 slots of the kit, by kind: what each one plays, its level, and its Mute and Solo. Clicking one selects it.

#include "PluginProcessor.h"
#include "Widgets.h"

#include <array>
#include <functional>
#include <memory>

namespace ui {

class SlotSelectorPanel final : public juce::Component {
public:
    explicit SlotSelectorPanel(StickworksProcessor&);
    ~SlotSelectorPanel() override;

    std::function<void(int slotIndex)> onSelect;
    // Anchor in this panel's coordinates.
    std::function<void(int slotIndex, juce::Rectangle<int> anchor)> onOpenProperties;
    void setSelected(int slotIndex);
    void refresh();  // the levels, and any Model that has changed

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    class Row;

    std::array<juce::Label, 4> headings_;
    std::array<std::unique_ptr<Row>, std::size_t(drum::kTotalKitSlots)> rows_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(SlotSelectorPanel)
};

} // namespace ui
