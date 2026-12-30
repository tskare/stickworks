#include "PadStrip.h"

#include <algorithm>

namespace ui {

using drum::Articulation;

namespace {

constexpr int kSnare = drum::kFirstShellSlot + 1, kHat = drum::kFirstHatSlot, kRide = drum::kFirstCymbalSlot + 1;

// The hi-hat's pads only say which Strike it is. Where the pedal is they leave alone: while there is one, the hi-hat
// follows it, and not the pads (ControlId::PedalPosition in DrumModel.h).
constexpr const char* kHatTooltip = "While the hi-hat has a pedal, the pedal says how open it is, whichever pad is played.";
constexpr PadTarget kPads[] = {
    {"kick", "Kick", 'A', drum::kFirstShellSlot, Articulation::Default, "The kick."},
    {"snare", "Snare", 'S', kSnare, Articulation::Center, "The snare, struck in the center."},
    {"rim", "Rimshot", 'W', kSnare, Articulation::Rimshot, "The snare's head and hoop at once."},
    {"xstick", "X-Stick", 'E', kSnare, Articulation::CrossStick, "The snare's cross-stick."},
    {"tom_hi", "Hi Tom", 'D', drum::kFirstShellSlot + 2, Articulation::Default, "The high tom."},
    {"tom_mid", "Mid Tom", 'F', drum::kFirstShellSlot + 3, Articulation::Default, "The mid tom."},
    {"tom_floor", "Flr Tom", 'G', drum::kFirstShellSlot + 4, Articulation::Default, "The floor tom."},
    {"hat_closed", "Hat Cls", 'H', kHat, Articulation::Closed, "A Strike on the closed hi-hat."},
    {"hat_open", "Hat Opn", 'U', kHat, Articulation::Open, "A Strike on the open hi-hat."},
    {"hat_chick", "Hat Chk", 'J', kHat, Articulation::PedalChick, "The foot closing the hi-hat."},
    {"crash_1", "Crash 1", 'K', drum::kFirstCymbalSlot, Articulation::Default, "The first crash."},
    {"crash_2", "Crash 2", 'I', drum::kFirstCymbalSlot + 2, Articulation::Default, "The second crash."},
    {"ride", "Ride", 'L', kRide, Articulation::Bow, "The ride, on its bow."},
    {"bell", "Bell", 'O', kRide, Articulation::Bell, "The ride, on its bell."},
    {"cowbell", "Cowbell", ';', drum::kFirstAuxSlot, Articulation::Default, "The cowbell."},
};
constexpr const char* kExtraKeys = "1234567890";

constexpr int kGap = 4;
constexpr float kEdgeMargin = 4.0f;
constexpr auto kPadHelp = " Click top for hard, bottom for soft. Right-click for properties. Alt+Click to Choke.";
constexpr int kLitTicks = 4;  // refresh() calls that a pad stays lit for after a Strike, about 0.13 s

bool hasOwnPad(int slot)
{
    return std::any_of(std::begin(kPads), std::end(kPads), [slot](const PadTarget& pad) { return pad.slot == slot; });
}

} // namespace

float velocityFromVerticalPosition(float y, float height) noexcept
{
    if (!(height > 0.0f))
        return 0.8f;
    const float usable = std::max(1.0f, height - 2.0f * kEdgeMargin);
    const float position = std::clamp(1.0f - (y - kEdgeMargin) / usable, 0.0f, 1.0f);
    return kMinPadVelocity + position * (1.0f - kMinPadVelocity);
}

// ---- One pad -------------------------------------------------------------------------------------------------------------------

class PadStrip::Pad final : public juce::Button {
public:
    Pad(PadStrip& surface, StickworksProcessor& processor, const juce::String& id, const juce::String& name, int slot, Articulation articulation)
        : juce::Button(name), surface_(surface), processor_(processor), slot_(slot), articulation_(articulation),
          accent_(categoryColour(drum::kKitSlots[std::size_t(slot)].category))
    {
        setComponentID("pad_" + id);
        setWantsKeyboardFocus(false);
        setUpText(name_, 13.0f);
        name_.setText(name, juce::dontSendNotification);
        setUpText(keyName_, 11.0f, kTextColour.withAlpha(0.75f));  // it has to read on the lit meter too
        for (juce::Label* label : {&name_, &keyName_}) {
            label->setJustificationType(juce::Justification::centred);
            addAndMakeVisible(label);
        }
    }

    void setKey(char key)
    {
        key_ = key;
        showKeyOrVelocity();
    }

    char key() const { return key_; }
    int slot() const { return slot_; }

    void setSelected(bool selected)
    {
        if (selected_ != selected) {
            selected_ = selected;
            repaint();
        }
    }

    void strike() { strike(processor_.strikeButtonVelocity()); }

    void strike(float velocity)
    {
        if (!isEnabled())
            return;
        processor_.pushUiEvent(slot_, {.type = drum::ModelEventType::Strike,
                                       .velocity = velocity,
                                       .articulation = articulation_});
        lastStrikeVelocity_ = velocity;
        flash(false);
    }

    void clicked() override { strike(); }

    // Empty pads stay disabled. Their hit area belongs to the surface, which can still open properties.
    bool hitTest(int x, int y) override { return isEnabled() && Component::hitTest(x, y); }
    void mouseDown(const juce::MouseEvent& event) override
    {
        if (event.mods.isPopupMenu()) {
            surface_.inspect(*this);
            return;
        }
        if (!isEnabled() || !event.mods.isLeftButtonDown())
            return;
        if (event.mods.isAltDown()) {
            processor_.pushUiEvent(slot_, {.type = drum::ModelEventType::Choke});
            flash(true);
        } else {
            strike(velocityFromVerticalPosition(event.position.y, float(getHeight())));
        }
    }

    void mouseEnter(const juce::MouseEvent& event) override { setHoverY(event.getPosition().y); }
    void mouseMove(const juce::MouseEvent& event) override { setHoverY(event.getPosition().y); }
    void mouseExit(const juce::MouseEvent&) override { setHoverY(-1); }
    void mouseDrag(const juce::MouseEvent&) override {}
    void mouseUp(const juce::MouseEvent&) override {}

    void refresh()
    {
        const int level = meterSteps(processor_.slotPeak(slot_));
        const bool goesOut = litTicks_ == 1;
        litTicks_ = std::max(0, litTicks_ - 1);
        if (level != level_ || goesOut) {
            level_ = level;
            repaint();
        }
    }

    void paintButton(juce::Graphics& g, bool, bool) override
    {
        const auto area = getLocalBounds().toFloat().reduced(0.5f);
        const auto accent = accent_.withAlpha(isEnabled() ? 1.0f : 0.32f);
        const auto body = hoverY_ >= 0 ? kWidgetHoverColour : kWidgetColour;
        g.setGradientFill(juce::ColourGradient(body.interpolatedWith(accent_, isEnabled() ? 0.12f : 0.035f),
                                              area.getX(), area.getY(), body.darker(0.18f),
                                              area.getX(), area.getBottom(), false));
        g.fillRoundedRectangle(area, 5.0f);
        g.setColour(kPanelBorderColour);
        g.drawRoundedRectangle(area, 5.0f, 1.0f);
        g.setColour(accent);
        g.fillRoundedRectangle(area.reduced(4.0f, 0.0f).withY(area.getY() + 1.0f).withHeight(2.5f), 1.25f);

        const auto well = area.reduced(3.0f);
        if (level_ > 0) {
            const float height = well.getHeight() * float(level_) / float(kMeterSteps);
            const auto level = well.withTop(well.getBottom() - height);
            g.setColour(accent.withAlpha(0.32f));
            g.fillRoundedRectangle(level, 2.0f);
            g.setColour(accent.withAlpha(0.85f));
            g.fillRect(level.withHeight(1.5f));
        }

        if (litTicks_ > 0) {
            const auto flashColour = choked_ ? kDimTextColour
                : (lastStrikeVelocity_ >= 0.85f ? accent_.interpolatedWith(kWarmAccentColour.brighter(), 0.6f) : accent_);
            g.setColour(flashColour.withAlpha(choked_ ? 0.23f : 0.28f + 0.43f * lastStrikeVelocity_));
            g.fillRoundedRectangle(well, 4.0f);
            if (!choked_) {
                const float amount = (lastStrikeVelocity_ - kMinPadVelocity) / (1.0f - kMinPadVelocity);
                const float y = well.getY() + (1.0f - amount) * (well.getHeight() - 1.5f);
                g.setColour(kTextColour.withAlpha(0.75f));
                g.fillRect(well.withY(y).withHeight(1.5f));
            }
        }

        if (hoverY_ >= 0) {
            const float y = std::clamp(float(hoverY_), well.getY(), well.getBottom() - 1.0f);
            g.setColour(accent.withAlpha(0.11f));
            g.fillRect(well.withTop(y));
            g.setColour(accent.withAlpha(0.65f));
            g.fillRect(well.withY(y).withHeight(1.0f));
            for (const float tick : {0.25f, 0.5f, 0.75f})
                g.fillRect(well.getRight() - 3.0f, well.getY() + tick * well.getHeight(), 3.0f, 1.0f);
        }
        if (selected_) {
            g.setColour(accent.withMultipliedAlpha(0.75f));
            g.drawRoundedRectangle(area.reduced(0.4f), 5.0f, 1.5f);
        }
    }

    void resized() override
    {
        auto area = getLocalBounds().withTrimmedTop(4);
        constexpr int keyLine = 11, nameLine = 13;
        const int labelHeight = std::min(area.getHeight(), nameLine + keyLine + area.getHeight() / 10);
        area = area.withSizeKeepingCentre(area.getWidth(), labelHeight);
        name_.setBounds(area.removeFromTop(nameLine));
        keyName_.setBounds(area.removeFromBottom(keyLine));
    }

    void enablementChanged() override
    {
        name_.setAlpha(isEnabled() ? 1.0f : 0.5f);
        keyName_.setAlpha(isEnabled() ? 1.0f : 0.5f);
        if (!isEnabled())
            setHoverY(-1);
        repaint();
    }

private:
    void flash(bool choke)
    {
        choked_ = choke;
        litTicks_ = kLitTicks;
        repaint();
    }

    void setHoverY(int y)
    {
        if (hoverY_ != y) {
            hoverY_ = y;
            showKeyOrVelocity();
            repaint();
        }
    }

    void showKeyOrVelocity()
    {
        juce::String text;
        if (hoverY_ >= 0)
            text = "v" + juce::String(juce::roundToInt(127.0f * velocityFromVerticalPosition(float(hoverY_), float(getHeight()))));
        else if (key_ != 0)
            text = juce::String::charToString(juce::juce_wchar(key_));
        keyName_.setText(text, juce::dontSendNotification);
    }

    PadStrip& surface_;
    StickworksProcessor& processor_;
    const int slot_;
    const Articulation articulation_;
    const juce::Colour accent_;
    bool selected_ = false;
    bool choked_ = false;
    int hoverY_ = -1;
    float lastStrikeVelocity_ = 0.0f;
    char key_ = 0;
    int level_ = 0;
    int litTicks_ = 0;
    juce::Label name_;
    juce::Label keyName_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(Pad)
};

// ---- All of them -----------------------------------------------------------------------------------------------------------------

PadStrip::PadStrip(StickworksProcessor& processor) : processor_(processor)
{
    for (const PadTarget& def : kPads) {
        auto pad = std::make_unique<Pad>(*this, processor, def.id, def.name, def.slot, def.articulation);
        pad->setKey(def.key);
        auto tooltip = juce::String(def.tooltip);
        if (def.slot == kHat)
            tooltip << " " << kHatTooltip;
        pad->setTooltip(tooltip + kPadHelp);
        addAndMakeVisible(*pad);
        pads_.push_back(std::move(pad));
    }
    for (const drum::KitSlotDef& slot : drum::kKitSlots) {
        if (hasOwnPad(slot.index))
            continue;
        auto pad = std::make_unique<Pad>(*this, processor, slot.id, juce::String(slot.displayName).replace("Cymbal", "Cym"),
                                         slot.index, Articulation::Default);
        pad->setTooltip(slotTitle(slot.index) + "." + kPadHelp);
        addChildComponent(*pad);
        extras_.push_back(std::move(pad));
    }
    showPopulatedSlots();
}

PadStrip::~PadStrip() = default;

void PadStrip::inspect(const Pad& pad)
{
    if (onInspectSlot)
        onInspectSlot(pad.slot(), pad.getBounds());
}

void PadStrip::mouseDown(const juce::MouseEvent& event)
{
    if (!event.mods.isPopupMenu())
        return;
    for (const auto& pad : pads_)
        if (!pad->isEnabled() && pad->getBounds().contains(event.getPosition())) {
            inspect(*pad);
            return;
        }
}

void PadStrip::setSelectedSlot(int slotIndex)
{
    for (const auto* group : {&pads_, &extras_})
        for (auto& pad : *group)
            pad->setSelected(pad->slot() == slotIndex);
}

void PadStrip::refresh()
{
    showPopulatedSlots();
    for (auto& pad : pads_)
        pad->refresh();
    for (auto& pad : extras_)
        pad->refresh();
}

void PadStrip::showPopulatedSlots()
{
    std::uint32_t revisions = 0;
    for (int slot = 0; slot < drum::kTotalKitSlots; ++slot)
        revisions += processor_.modelRevision(slot);
    if (revisions == shownRevisions_)
        return;
    shownRevisions_ = revisions;

    const auto populated = [this](const Pad& pad) { return findModel(processor_.requestedModelId(pad.slot())) != nullptr; };
    for (auto& pad : pads_)
        pad->setEnabled(populated(*pad));
    const char* key = kExtraKeys;
    for (auto& pad : extras_) {
        pad->setVisible(populated(*pad));
        pad->setKey(pad->isVisible() && *key != 0 ? *key++ : '\0');
    }
    resized();
}

// ---- The keyboard ------------------------------------------------------------------------------------------------------------------

PadStrip::Pad* PadStrip::padFor(int keyCode) const
{
    const auto findIn = [keyCode](const std::vector<std::unique_ptr<Pad>>& list) -> Pad* {
        for (const auto& pad : list)
            if (pad->key() != 0 && int(pad->key()) == keyCode)
                return pad.get();
        return nullptr;
    };
    if (Pad* pad = findIn(pads_))
        return pad;
    return findIn(extras_);
}

bool PadStrip::playKey(const juce::KeyPress& key)
{
    const auto modifiers = key.getModifiers();
    if (modifiers.isCommandDown() || modifiers.isCtrlDown() || modifiers.isAltDown())
        return false;
    const int code = int(juce::CharacterFunctions::toUpperCase(juce::juce_wchar(key.getKeyCode())));
    Pad* const pad = padFor(code);
    if (pad == nullptr)
        return false;
    if (std::find(heldKeys_.begin(), heldKeys_.end(), code) == heldKeys_.end()) {
        heldKeys_.push_back(code);
        pad->strike();
    }
    return true;
}

void PadStrip::keyReleased()
{
    std::erase_if(heldKeys_, [](int code) { return !juce::KeyPress::isKeyCurrentlyDown(code); });
}

// ---- Layout ------------------------------------------------------------------------------------------------------------------------

void PadStrip::resized()
{
    std::vector<Pad*> second;
    for (auto& pad : extras_)
        if (pad->isVisible())
            second.push_back(pad.get());

    const auto layOut = [](juce::Rectangle<int> row, const auto& pads, std::size_t columns) {
        // From the exact positions, so that the widths' roundings don't add up.
        const float pitch = float(row.getWidth() + kGap) / float(columns);
        for (std::size_t i = 0; i < pads.size(); ++i) {
            const int left = juce::roundToInt(pitch * float(i)), right = juce::roundToInt(pitch * float(i + 1)) - kGap;
            pads[i]->setBounds(row.getX() + left, row.getY(), right - left, row.getHeight());
        }
    };
    auto area = getLocalBounds();
    const std::size_t columns = std::max(pads_.size(), second.size());
    if (!second.empty())
        layOut(area.removeFromBottom((getHeight() - kGap) / 2), second, columns);
    layOut(second.empty() ? area : area.withTrimmedBottom(kGap), pads_, columns);
}

} // namespace ui
