#pragma once

// Whole kits: the built-in presets, and saving and loading .drumkit files.

#include "PluginProcessor.h"
#include "Widgets.h"

#include <memory>

namespace ui {

class KitFileStrip final : public juce::Component {
public:
    explicit KitFileStrip(StickworksProcessor&);

    // Both without asking. If one can't, errors() has the reason, and the kit stays.
    void saveFile(const juce::File&);
    void loadFile(const juce::File&);
    juce::StringArray errors() const;  // for the status line

    void refresh();  // which kit it is, and whether it has been edited since

    void resized() override;

private:
    void kitPicked();
    void showName();
    void chooseFile(bool toSave);

    StickworksProcessor& processor_;
    juce::ComboBox kits_;  // item 1 + i is builtInKitPresets()[i]
    juce::TextButton save_{"Save"};
    juce::TextButton load_{"Load"};

    juce::String shownName_;
    juce::String error_;
    juce::File lastFile_;
    std::unique_ptr<juce::FileChooser> chooser_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(KitFileStrip)
};

} // namespace ui
