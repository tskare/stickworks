#pragma once

#include "KitFileStrip.h"
#include "MasterMeter.h"

namespace ui {

enum class AppMenuAction { bibliography = 1, shortcuts, audioSettings, about };

class HeaderBar final : public juce::Component {
public:
    explicit HeaderBar(StickworksProcessor&);

    std::function<void(AppMenuAction)> onMenu;
    void setAudioSettingsAvailable(bool available) { audioSettingsAvailable_ = available; }
    void refresh(std::uint64_t limitedSamples);
    bool limiterActive() const { return limiterActive_; }
    juce::StringArray errors() const { return kits_.errors(); }

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    class MidiLight final : public juce::Component {
    public:
        void setActive(bool);
        void paint(juce::Graphics&) override;
    private:
        bool active_ = false;
    };

    void switchTo(std::size_t target);
    void copyToOther();
    void showComparison();
    void showMenu();

    StickworksProcessor& processor_;
    KitFileStrip kits_;
    juce::TextButton a_{"A"}, b_{"B"}, copy_{"Copy"}, menu_{juce::String::fromUTF8("Menu ▾")};
    MasterMeter meter_;
    MidiLight midi_;
    std::array<juce::MemoryBlock, 2> states_;
    std::size_t active_ = 0;
    std::uint32_t midiCount_ = 0;
    std::uint64_t limitedSamples_ = 0;
    double midiUntil_ = 0.0;
    double limiterUntil_ = 0.0;
    double copyUntil_ = 0.0;
    bool limiterActive_ = false;
    bool audioSettingsAvailable_ = false;
};

} // namespace ui
