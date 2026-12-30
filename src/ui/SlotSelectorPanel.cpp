#include "SlotSelectorPanel.h"

#include "DrumPropertiesPopover.h"
#include "ModelMenu.h"

namespace ui {

namespace {

constexpr int kColumnGap = 8;
constexpr int kMeterWidth = 4;

struct Group {
    const char* heading;
    int firstSlot;
    int count;
};
// The first two make the left column, the others the right one.
constexpr Group kGroups[] = {
    {"Shells", drum::kFirstShellSlot, drum::kNumShellSlots},
    {"Hi-Hat", drum::kFirstHatSlot, drum::kNumHatSlots},
    {"Cymbals", drum::kFirstCymbalSlot, drum::kNumCymbalSlots},
    {"Aux Percussion", drum::kFirstAuxSlot, drum::kNumAuxSlots},
};
constexpr int kLinesInTallestColumn = 2 + drum::kNumCymbalSlots + drum::kNumAuxSlots;

} // namespace

// ---- One slot ----------------------------------------------------------------------------------------------------------------

class SlotSelectorPanel::Row final : public juce::Button {
public:
    Row(SlotSelectorPanel& panel, StickworksProcessor& processor, int slotIndex)
        : juce::Button(slotTitle(slotIndex)),
          panel_(panel),
          processor_(processor),
          slot_(slotIndex),
          muteAttachment_(processor.parameters(), StickworksProcessor::slotParamId(slotIndex, "mute"), mute_),
          soloAttachment_(processor.parameters(), StickworksProcessor::slotParamId(slotIndex, "solo"), solo_)
    {
        const drum::KitSlotDef& def = drum::kKitSlots[std::size_t(slotIndex)];
        setComponentID(juce::String("slot_") + def.id);
        setTriggeredOnMouseDown(true);
        setUpText(name_);
        name_.setText(def.displayName, juce::dontSendNotification);
        setUpText(model_, 12.0f);
        mute_.setClickingTogglesState(true);
        mute_.setColour(juce::TextButton::buttonOnColourId, kMuteColour);
        mute_.setTooltip("Mute");
        solo_.setClickingTogglesState(true);
        solo_.setColour(juce::TextButton::buttonOnColourId, kSoloColour);
        solo_.setTooltip("Solo");
        for (juce::Component* child : std::initializer_list<juce::Component*>{&name_, &model_, &mute_, &solo_}) {
            child->setWantsKeyboardFocus(false);
            addAndMakeVisible(child);
        }
        setWantsKeyboardFocus(false);
        showModel();
    }

    void refresh()
    {
        if (processor_.modelRevision(slot_) != shownRevision_)
            showModel();
        const int level = meterSteps(processor_.slotPeak(slot_));
        if (level != level_) {
            level_ = level;
            repaint(getLocalBounds().withWidth(kMeterWidth));
        }
    }

    void mouseDown(const juce::MouseEvent& event) override
    {
        if (!event.mods.isPopupMenu()) {
            juce::Button::mouseDown(event);
            return;
        }
        if (panel_.onSelect)
            panel_.onSelect(slot_);
        const auto id = processor_.requestedModelId(slot_);
        const auto* info = findModel(id);
        const auto category = drum::kKitSlots[std::size_t(slot_)].category;
        const auto safe = juce::Component::SafePointer<Row>(this);

        juce::PopupMenu menu;
        const auto modelName = info != nullptr ? juce::String(info->displayName) : model_.getText();
        menu.addSectionHeader(slotTitle(slot_) + juce::String::fromUTF8(" — ") + modelName);
        menu.addSubMenu("Change Model", buildModelSubMenu(category, id, [safe](std::string_view picked) {
            if (safe != nullptr && picked != safe->processor_.requestedModelId(safe->slot_))
                safe->processor_.selectModel(safe->slot_, picked);
        }));
        menu.addItem("Open Quick Properties...", [safe] {
            if (safe != nullptr && safe->panel_.onOpenProperties)
                safe->panel_.onOpenProperties(safe->slot_, safe->getBounds());
        });
        menu.addSeparator();
        menu.addItem("Mute", true, mute_.getToggleState(), [safe] {
            if (safe != nullptr) safe->mute_.triggerClick();
        });
        menu.addItem("Solo", true, solo_.getToggleState(), [safe] {
            if (safe != nullptr) safe->solo_.triggerClick();
        });
        menu.addItem("Choke", info != nullptr, false, [safe] {
            if (safe != nullptr) safe->processor_.pushUiEvent(safe->slot_, {.type = drum::ModelEventType::Choke});
        });
        menu.addItem("MIDI Learn Note...", [safe] {
            if (safe != nullptr) safe->processor_.startMidiLearn(safe->slot_);
        });
        menu.addSeparator();
        menu.addItem("Reset Modifiers to Model Defaults", info != nullptr, false, [safe] {
            if (safe != nullptr) resetSlotModifiers(safe->processor_, safe->slot_);
        });
        menu.addItem("Reset Gain / Pan / Tune / Decay", [safe] {
            if (safe != nullptr) resetSlotMix(safe->processor_, safe->slot_);
        });
        menu.addItem("Clear Slot (Empty)", !drum::ModelRegistry::isEmptyId(id), false, [safe] {
            if (safe != nullptr) safe->processor_.selectModel(safe->slot_, drum::ModelRegistry::kEmptyId);
        });
        showKitPopup(menu, *this);
    }

    void paintButton(juce::Graphics& g, bool highlighted, bool) override
    {
        const auto area = getLocalBounds();
        if (getToggleState())
            g.fillAll(kSelectedColour);
        else if (highlighted)
            g.fillAll(kWidgetColour);
        const auto meter = area.withWidth(kMeterWidth);
        g.setColour(kWidgetColour);
        g.fillRect(meter);
        g.setColour(categoryColour(drum::kKitSlots[std::size_t(slot_)].category));
        g.fillRect(meter.toFloat().removeFromBottom(float(meter.getHeight()) * float(level_) / float(kMeterSteps)));
    }

    void resized() override
    {
        auto area = getLocalBounds();
        area.removeFromLeft(kMeterWidth + 5);
        const int buttonHeight = std::min(20, area.getHeight() - 2);
        for (auto* button : {&solo_, &mute_}) {
            button->setBounds(area.removeFromRight(18).withSizeKeepingCentre(18, buttonHeight));
            area.removeFromRight(2);
        }
        name_.setBounds(area.removeFromLeft(std::max(58, area.getWidth() * 36 / 100)));
        model_.setBounds(area.withTrimmedLeft(2));
    }

private:
    void showModel()
    {
        shownRevision_ = processor_.modelRevision(slot_);
        const std::string_view id = processor_.requestedModelId(slot_);
        const drum::ModelInfo* const info = findModel(id);
        const bool empty = info == nullptr && drum::ModelRegistry::isEmptyId(id);
        if (info != nullptr) {
            model_.setText(shortModelName(*info), juce::dontSendNotification);
            model_.setColour(juce::Label::textColourId, kTextColour);
            name_.setColour(juce::Label::textColourId, kTextColour);
            setTooltip(juce::String(info->displayName) + ". " + juce::String(info->description));
        } else if (empty) {
            model_.setText("Empty", juce::dontSendNotification);
            model_.setColour(juce::Label::textColourId, kDimTextColour);
            name_.setColour(juce::Label::textColourId, kDimTextColour);
            setTooltip("No Model: this slot is silent.");
        } else {
            model_.setText("Missing", juce::dontSendNotification);
            model_.setColour(juce::Label::textColourId, kErrorColour);
            name_.setColour(juce::Label::textColourId, kDimTextColour);
            setTooltip("This build has no Model called " + juce::String(std::string(id)) + ".");
        }
    }

    SlotSelectorPanel& panel_;
    StickworksProcessor& processor_;
    const int slot_;
    std::uint32_t shownRevision_ = 0;
    int level_ = 0;
    juce::Label name_;
    juce::Label model_;
    juce::TextButton mute_{"M"};
    juce::TextButton solo_{"S"};
    // After the buttons, so that these go first.
    ButtonAttachment muteAttachment_;
    ButtonAttachment soloAttachment_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(Row)
};

// ---- All of them -------------------------------------------------------------------------------------------------------------

SlotSelectorPanel::SlotSelectorPanel(StickworksProcessor& processor)
{
    for (std::size_t g = 0; g < headings_.size(); ++g) {
        setUpText(headings_[g], 13.0f, categoryColour(drum::kKitSlots[std::size_t(kGroups[g].firstSlot)].category));
        headings_[g].setText(kGroups[g].heading, juce::dontSendNotification);
        addAndMakeVisible(headings_[g]);
    }
    for (int slot = 0; slot < drum::kTotalKitSlots; ++slot) {
        auto& row = rows_[std::size_t(slot)];
        row = std::make_unique<Row>(*this, processor, slot);
        row->onClick = [this, slot] {
            if (onSelect != nullptr)
                onSelect(slot);
        };
        addAndMakeVisible(*row);
    }
}

SlotSelectorPanel::~SlotSelectorPanel() = default;

void SlotSelectorPanel::setSelected(int slotIndex)
{
    for (int slot = 0; slot < drum::kTotalKitSlots; ++slot)
        rows_[std::size_t(slot)]->setToggleState(slot == slotIndex, juce::dontSendNotification);
}

void SlotSelectorPanel::refresh()
{
    for (auto& row : rows_)
        row->refresh();
}

void SlotSelectorPanel::paint(juce::Graphics& g)
{
    drawPanelCard(g, getLocalBounds());
}

void SlotSelectorPanel::resized()
{
    auto area = getLocalBounds().reduced(6, 6);
    const int line = std::min(30, area.getHeight() / kLinesInTallestColumn);
    const int columnWidth = (area.getWidth() - kColumnGap) / 2;
    auto left = area.removeFromLeft(columnWidth);
    auto right = area.removeFromRight(columnWidth);
    for (std::size_t g = 0; g < headings_.size(); ++g) {
        auto& column = g < 2 ? left : right;
        headings_[g].setBounds(column.removeFromTop(line));
        for (int i = 0; i < kGroups[g].count; ++i)
            rows_[std::size_t(kGroups[g].firstSlot + i)]->setBounds(column.removeFromTop(line).withTrimmedBottom(1));
    }
}

} // namespace ui
