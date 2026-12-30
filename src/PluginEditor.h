#pragma once

// The kit editor lays out the playing surface, controls and overlays, and refreshes at 30 Hz.

#include "PluginProcessor.h"
#include "ui/BibliographyOverlay.h"
#include "ui/DrumPropertiesPopover.h"
#include "ui/HeaderBar.h"
#include "ui/MixBusStrip.h"
#include "ui/PadStrip.h"
#include "ui/SlotInspectorPanel.h"
#include "ui/SlotSelectorPanel.h"
#include "ui/StatusLine.h"
#include "ui/TransportBar.h"
#include "ui/Widgets.h"

#include <juce_audio_processors/juce_audio_processors.h>

class StickworksEditor final : public juce::AudioProcessorEditor, private juce::Timer {
public:
    static constexpr int kMinWidth = 960, kMinHeight = 600;
    static constexpr int kMaxWidth = 1600, kMaxHeight = 1000;

    explicit StickworksEditor(StickworksProcessor& owner);
    ~StickworksEditor() override;

    void selectSlot(int slotIndex);
    int selectedSlot() const { return inspector_.slot(); }
    void refresh();

    void paint(juce::Graphics&) override;
    void resized() override;
    bool keyPressed(const juce::KeyPress&) override;
    bool keyStateChanged(bool isKeyDown) override;
    void focusOfChildComponentChanged(FocusChangeType) override;

private:
    void openDrumProperties(int slot, juce::Rectangle<int> anchor);
    void closeDrumProperties();
    void openInformation(ui::AppMenuAction);
    void timerCallback() override { refresh(); }

    StickworksProcessor& processor_;
    ui::KitLookAndFeel lookAndFeel_;  // before everything that uses it
    ui::TransportBar transport_;
    ui::PadStrip pads_;
    ui::SlotSelectorPanel selector_;
    ui::SlotInspectorPanel inspector_;
    ui::HeaderBar header_;
    ui::MixBusStrip mixBus_;
    ui::StatusLine status_;
    // In a window of its own, not in this one, so that it can explain the lines of an open menu too.
    juce::TooltipWindow tooltips_;
    std::unique_ptr<ui::BibliographyOverlay> information_;
    juce::Component::SafePointer<juce::CallOutBox> propertiesBox_;
    juce::Component::SafePointer<ui::DrumPropertiesPopover> properties_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(StickworksEditor)
};
