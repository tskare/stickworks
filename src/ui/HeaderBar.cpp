#include "HeaderBar.h"

namespace ui {

HeaderBar::HeaderBar(StickworksProcessor& processor)
    : processor_(processor), kits_(processor), midiCount_(processor.midiActivityCount()),
      limitedSamples_(processor.status().limited)
{
    setComponentID("header");
    const std::pair<juce::Component*, const char*> children[] = {
        {&kits_, "kit_files"}, {&a_, "ab_a"}, {&b_, "ab_b"}, {&copy_, "ab_copy"}, {&midi_, "midi_led"},
        {&meter_, "master_meter"}, {&menu_, "app_menu"},
    };
    for (const auto& [child, id] : children) {
        child->setComponentID(id);
        child->setWantsKeyboardFocus(false);
        addAndMakeVisible(*child);
    }
    midi_.setName("Incoming MIDI activity");
    midi_.setInterceptsMouseClicks(false, false);
    a_.setTooltip("Compare kit setting A");
    b_.setTooltip("Compare kit setting B");
    a_.onClick = [this] { switchTo(0); };
    b_.onClick = [this] { switchTo(1); };
    copy_.onClick = [this] { copyToOther(); };
    menu_.onClick = [this] { showMenu(); };
    for (auto* button : {&a_, &b_, &copy_})
        button->setColour(juce::TextButton::buttonOnColourId, kAccentColour);
    showComparison();
}

void HeaderBar::switchTo(std::size_t target)
{
    if (target == active_)
        return;

    processor_.getStateInformation(states_[active_]);
    auto& incoming = states_[target];
    if (incoming.isEmpty())
        incoming = states_[active_];
    else
        processor_.setStateInformation(incoming.getData(), int(incoming.getSize()));
    active_ = target;
    copy_.setToggleState(false, juce::dontSendNotification);
    showComparison();
}

void HeaderBar::copyToOther()
{
    processor_.getStateInformation(states_[1 - active_]);
    copyUntil_ = juce::Time::getMillisecondCounterHiRes() + 450.0;
    copy_.setToggleState(true, juce::dontSendNotification);
}

void HeaderBar::showComparison()
{
    a_.setToggleState(active_ == 0, juce::dontSendNotification);
    b_.setToggleState(active_ == 1, juce::dontSendNotification);
    copy_.setTooltip(juce::String::fromUTF8(active_ == 0 ? "Copy A → B" : "Copy B → A"));
}

void HeaderBar::showMenu()
{
    juce::PopupMenu menu;
    menu.addItem(int(AppMenuAction::bibliography), "Bibliography & References...");
    menu.addItem(int(AppMenuAction::shortcuts), "Keyboard & Mouse Shortcuts...");
    menu.addSeparator();
    if (audioSettingsAvailable_) {
        menu.addItem(int(AppMenuAction::audioSettings), "Audio & MIDI Settings...");
        menu.addSeparator();
    }
    menu.addItem(int(AppMenuAction::about), "About Stickworks...");
    showKitPopup(menu, menu_,
        [safe = juce::Component::SafePointer<HeaderBar>(this)](int picked) {
            if (safe != nullptr && picked != 0 && safe->onMenu)
                safe->onMenu(static_cast<AppMenuAction>(picked));
        });
}

void HeaderBar::refresh(std::uint64_t limitedSamples)
{
    kits_.refresh();
    const double now = juce::Time::getMillisecondCounterHiRes();
    const auto midiCount = processor_.midiActivityCount();
    if (midiCount_ != midiCount) {
        midiCount_ = midiCount;
        midiUntil_ = now + 150.0;
    }
    if (limitedSamples > limitedSamples_)
        limiterUntil_ = now + 500.0;
    limitedSamples_ = limitedSamples;

    midi_.setActive(now < midiUntil_);
    limiterActive_ = now < limiterUntil_;
    meter_.refresh(processor_.masterPeakLeft(), processor_.masterPeakRight(), limiterActive_, now);
    if (copy_.getToggleState() && now >= copyUntil_)
        copy_.setToggleState(false, juce::dontSendNotification);
}

void HeaderBar::MidiLight::setActive(bool active)
{
    if (active_ != active) {
        active_ = active;
        repaint();
    }
}

void HeaderBar::MidiLight::paint(juce::Graphics& g)
{
    const auto area = getLocalBounds().toFloat().reduced(0.5f);
    g.setColour(kWellColour);
    g.fillRoundedRectangle(area, 4.0f);
    g.setColour(kPanelBorderColour);
    g.drawRoundedRectangle(area, 4.0f, 1.0f);
    if (active_) {
        g.setColour(kAccentColour.withAlpha(0.18f));
        g.fillEllipse(5.0f, area.getCentreY() - 5.0f, 10.0f, 10.0f);
    }
    g.setColour(active_ ? kAccentColour : kMutedTextColour);
    g.fillEllipse(7.0f, area.getCentreY() - 3.0f, 6.0f, 6.0f);
    g.setColour(active_ ? kTextColour : kDimTextColour);
    g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
    g.drawText("MIDI", area.withTrimmedLeft(18.0f), juce::Justification::centredLeft);
}

void HeaderBar::paint(juce::Graphics& g)
{
    const auto area = getLocalBounds().toFloat().reduced(0.5f);
    g.setColour(kHeaderColour);
    g.fillRoundedRectangle(area, 6.0f);
    g.setColour(kPanelBorderColour);
    g.drawRoundedRectangle(area, 6.0f, 1.0f);
    g.setColour(kTextColour);
    g.setFont(juce::FontOptions(16.0f, juce::Font::bold));
    g.drawText("STICKWORKS", juce::Rectangle<int>{10, 0, 110, getHeight()}, juce::Justification::centredLeft);
    drawPill(g, {123.0f, area.getCentreY() - 8.0f, 56.0f, 16.0f}, "PRE-BETA", kAccentColour);
}

void HeaderBar::resized()
{
    auto row = getLocalBounds().reduced(8, 5);
    row.removeFromLeft(178);
    menu_.setBounds(row.removeFromRight(68));
    row.removeFromRight(8);
    meter_.setBounds(row.removeFromRight(std::clamp(getWidth() / 5, 146, 285)));
    row.removeFromRight(8);
    midi_.setBounds(row.removeFromRight(51));
    row.removeFromRight(8);
    auto kit = row.removeFromLeft(std::min(382, row.getWidth() - 124));
    kits_.setBounds(kit);
    row.removeFromLeft(8);
    a_.setBounds(row.removeFromLeft(27));
    row.removeFromLeft(4);
    b_.setBounds(row.removeFromLeft(27));
    row.removeFromLeft(4);
    copy_.setBounds(row.removeFromLeft(51));
}

} // namespace ui
