#include "PluginEditor.h"

// JucePlugin_Build_Standalone is 1 here even when this goes into the AU and the VST3: all formats link the same shared
// code. What tells them apart is at run time: a plug-in has no StandalonePluginHolder, so getInstance() is null.
#if JucePlugin_Build_Standalone
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>
#endif

#include <algorithm>
#include <utility>

namespace {

// Callbacks that took longer than their block, as JUCE's device manager times them, or -1 where they can't be read.
// (AudioIODevice::getXRunCount() would add CoreAudio's own overload count, but in JUCE 9.0.6 it always returns -1 on
// macOS: AudioDeviceProcessor::running is never set to true.)
int overrunCount()
{
#if JucePlugin_Build_Standalone
    if (auto* holder = juce::StandalonePluginHolder::getInstance())
        if (holder->deviceManager.getCurrentAudioDevice() != nullptr)
            return holder->deviceManager.getXRunCount();
#endif
    return -1;
}

// Closes and reopens the Standalone's audio device, which calls prepareToPlay(). Without a running device there is
// nothing to do: opening one calls it anyway.
void restartAudioDevice()
{
#if JucePlugin_Build_Standalone
    if (auto* holder = juce::StandalonePluginHolder::getInstance())
        if (holder->deviceManager.getCurrentAudioDevice() != nullptr) {
            holder->deviceManager.closeAudioDevice();
            holder->deviceManager.restartLastAudioDevice();
        }
#endif
}

} // namespace

StickworksEditor::StickworksEditor(StickworksProcessor& owner)
    : AudioProcessorEditor(owner),
      processor_(owner),
      transport_(owner),
      pads_(owner),
      selector_(owner),
      inspector_(owner, drum::kFirstShellSlot),
      header_(owner),
      mixBus_(owner),
      status_(owner)
{
    const std::pair<juce::Component*, const char*> parts[] = {
        {&transport_, "transport"}, {&pads_, "pads"},           {&selector_, "slots"},
        {&inspector_, "inspector"}, {&header_, "header"},       {&mixBus_, "mix_bus"},
        {&status_, "status"},
    };
    for (const auto& [part, id] : parts) {
        part->setComponentID(id);
        addAndMakeVisible(part);
    }
    setLookAndFeel(&lookAndFeel_);  // apply after children are added so JUCE propagates it
    selector_.onSelect = [this](int slot) { selectSlot(slot); };
#if JucePlugin_Build_Standalone
    header_.setAudioSettingsAvailable(!processor_.isPlugIn() && juce::StandalonePluginHolder::getInstance() != nullptr);
#endif
    header_.onMenu = [this](ui::AppMenuAction action) { openInformation(action); };
    selector_.onOpenProperties = [this](int slot, auto anchor) {
        openDrumProperties(slot, getLocalArea(&selector_, anchor));
    };
    pads_.onInspectSlot = [this](int slot, auto anchor) {
        openDrumProperties(slot, getLocalArea(&pads_, anchor));
    };
    selector_.setSelected(inspector_.slot());
    pads_.setSelectedSlot(inspector_.slot());

    // Keyboard playing uses the editor focus. Text inputs and open overlays can take focus while they are in use.
    setWantsKeyboardFocus(true);

    setResizable(true, false);
    setResizeLimits(kMinWidth, kMinHeight, kMaxWidth, kMaxHeight);
    setSize(1140, 700);
    refresh();
    startTimerHz(30);
}

StickworksEditor::~StickworksEditor()
{
    stopTimer();
    closeDrumProperties();
    setLookAndFeel(nullptr);
}

void StickworksEditor::selectSlot(int slotIndex)
{
    inspector_.showSlot(slotIndex);
    selector_.setSelected(inspector_.slot());
    pads_.setSelectedSlot(inspector_.slot());
}

void StickworksEditor::openDrumProperties(int slot, juce::Rectangle<int> anchor)
{
    if (!isShowing())
        return;
    closeDrumProperties();
    selectSlot(slot);
    inspector_.pulseHighlight();
    auto content = std::make_unique<ui::DrumPropertiesPopover>(processor_, slot);
    properties_ = content.get();
    propertiesBox_ = &juce::CallOutBox::launchAsynchronously(std::move(content), anchor, this);
    propertiesBox_->setComponentID("drum_properties_callout");
    properties_->grabKeyboardFocus();
}

void StickworksEditor::closeDrumProperties()
{
    if (properties_ != nullptr)
        properties_->disconnect();
    if (propertiesBox_ != nullptr) {
        propertiesBox_->exitModalState(0);
        propertiesBox_->setVisible(false);
    }
    properties_ = nullptr;
    propertiesBox_ = nullptr;
}

void StickworksEditor::openInformation(ui::AppMenuAction action)
{
    if (action == ui::AppMenuAction::audioSettings) {
#if JucePlugin_Build_Standalone
        if (auto* holder = juce::StandalonePluginHolder::getInstance())
            holder->showAudioSettingsDialog();
#endif
        return;
    }
    closeDrumProperties();
    pads_.forgetKeys();
    information_ = std::make_unique<ui::BibliographyOverlay>(action, processor_.status());
    information_->onDismiss = [this] {
        if (isShowing())
            grabKeyboardFocus();
    };
    information_->setBounds(getLocalBounds());
    addChildComponent(*information_);
    information_->open();
}

void StickworksEditor::refresh()
{
    // A new dispatch, from the menu or a loaded state, is applied by prepareToPlay().
    if (processor_.dispatchNeedsRestart())
        restartAudioDevice();
    transport_.refresh();
    pads_.refresh();
    selector_.refresh();
    inspector_.refresh();
    if (properties_ != nullptr && propertiesBox_ != nullptr && propertiesBox_->isVisible())
        properties_->refresh();
    const auto status = processor_.status();
    header_.refresh(status.limited);
    juce::StringArray errors = transport_.errors();
    errors.addArray(header_.errors());
    errors.addArray(inspector_.messages());
    status_.refresh(status, overrunCount(), errors, header_.limiterActive());
}

// Text inputs consume their own keys first; this guard catches unhandled keys while typing.
bool StickworksEditor::keyPressed(const juce::KeyPress& key)
{
    if (information_ != nullptr && information_->isVisible())
        return information_->keyPressed(key);
    if (dynamic_cast<juce::TextInputTarget*>(juce::Component::getCurrentlyFocusedComponent()) != nullptr)
        return false;
    return pads_.playKey(key);
}

bool StickworksEditor::keyStateChanged(bool isKeyDown)
{
    if (!isKeyDown)
        pads_.keyReleased();
    return false;
}

void StickworksEditor::focusOfChildComponentChanged(FocusChangeType)
{
    if (!hasKeyboardFocus(true))
        pads_.forgetKeys();
}

void StickworksEditor::paint(juce::Graphics& g)
{
    g.fillAll(ui::kWindowColour);
}

void StickworksEditor::resized()
{
    constexpr int gap = 5;
    auto area = getLocalBounds().reduced(12, 8);
    const int height = area.getHeight();

    header_.setBounds(area.removeFromTop(36));
    area.removeFromTop(gap);
    status_.setBounds(area.removeFromBottom(46));
    area.removeFromBottom(gap);
    mixBus_.setBounds(area.removeFromBottom(44));
    area.removeFromBottom(gap);

    transport_.setBounds(area.removeFromTop(std::clamp(height * 14 / 100, 82, 100)));
    area.removeFromTop(gap);
    pads_.setBounds(area.removeFromTop(std::clamp(height * 10 / 100, 60, 92)));
    area.removeFromTop(gap);
    selector_.setBounds(area.removeFromLeft(area.getWidth() * 48 / 100));
    area.removeFromLeft(gap);
    inspector_.setBounds(area);
    if (information_ != nullptr)
        information_->setBounds(getLocalBounds());
}
