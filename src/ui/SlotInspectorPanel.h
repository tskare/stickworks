#pragma once

// The selected slot: its Model, its Strike and Choke, its gain, pan, tune and decay, and its Model's own modifiers.

#include "ModifierControl.h"
#include "PluginProcessor.h"

#include <array>
#include <memory>

namespace ui {

class SlotInspectorPanel final : public juce::Component {
public:
    SlotInspectorPanel(StickworksProcessor&, int slotIndex);
    ~SlotInspectorPanel() override
    {
        processor_.cancelMidiLearn();  // nobody would see it wait
        unbind();
    }

    void showSlot(int slotIndex);
    int slot() const { return slot_; }
    // Shows the slot's Model again if something else has changed it, such as a loaded state.
    void refresh();
    void pulseHighlight();
    // What the last MIDI Learn did to another slot, until this one is left. For the status line.
    juce::StringArray messages() const;

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    // Everything that ties a widget here to one of the slot's parameters, apart from the modifiers.
    struct Attachments {
        std::unique_ptr<SliderAttachment> gain, pan, tune, decay;
        std::unique_ptr<ButtonAttachment> mute, solo;
    };
    // Every change of the slot or of its Model goes unbind(), change, bind(). So no widget is ever tied to the old
    // slot's parameters while it shows the new one, or to modifiers whose Model has gone.
    void unbind();
    void bind();
    void fillModelBox();
    void showModel();
    void showMidiNote();
    void learnPressed();
    void pickModel(std::string_view id, bool resetModifiers = true);
    void reloadClicked();

    StickworksProcessor& processor_;
    int slot_ = 0;
    std::uint32_t boundRevision_ = 0;  // the StickworksProcessor::modelRevision() shown
    int listedFor_ = -1;               // the drum::SlotCategory the Model box is sorted for
    juce::String learnMessage_;
    int learnedCount_ = 0;             // the StickworksProcessor::LearnedNote::count seen

    juce::Label title_;
    juce::ComboBox modelBox_;  // item 1 is the empty slot; item 2 + i is ModelRegistry::list()[i]
    juce::TextButton modelPrev_{juce::String::fromUTF8("‹")}, modelNext_{juce::String::fromUTF8("›")}, modelGpu_{"CPU"};
    juce::String modelDescription_;
    juce::Rectangle<int> descriptionBounds_;
    double pulseStart_ = 0.0;
    int pulseLevel_ = 0;
    juce::TextButton strike_{"Strike"};
    juce::TextButton choke_{"Choke"};
    juce::TextButton mute_{"Mute"};
    juce::TextButton solo_{"Solo"};
    juce::Label midiNote_;
    juce::TextButton learn_{"Learn"};
    CaptionedSlider gain_{"Gain"};
    CaptionedSlider pan_{"Pan"};
    CaptionedSlider tune_{"Tune"};
    CaptionedSlider decay_{"Decay"};
    juce::Label modifiersHeading_;
    juce::TextButton reload_{"Reload TOML"};  // only for a Model built from Drum data
    std::array<ModifierControl, drum::kMaxModelMods> modifiers_;
    std::unique_ptr<Attachments> attachments_;  // after the widgets, so that it goes first

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(SlotInspectorPanel)
};

} // namespace ui
