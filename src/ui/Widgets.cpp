#include "Widgets.h"

#include "KitLayout.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ui {

// ---- The look ----------------------------------------------------------------------------------------------------------

juce::Colour categoryColour(drum::SlotCategory category)
{
    switch (category) {
    case drum::SlotCategory::Shell: return kAccentColour;
    case drum::SlotCategory::HiHat: return juce::Colour{0xff2dd4bf};
    case drum::SlotCategory::Cymbal: return kWarmAccentColour;
    case drum::SlotCategory::Aux: return juce::Colour{0xffc084fc};
    case drum::SlotCategory::Any: return juce::Colour{0xff94a3b8};
    }
    return kAccentColour;
}

void drawPanelCard(juce::Graphics& g, juce::Rectangle<int> bounds, juce::Colour accent)
{
    const auto area = bounds.toFloat().reduced(0.5f);
    g.setColour(kPanelColour);
    g.fillRoundedRectangle(area, 6.0f);
    g.setColour(kPanelBorderColour);
    g.drawRoundedRectangle(area, 6.0f, 1.0f);
    g.setColour(accent.isTransparent() ? juce::Colour{0x0affffff} : accent);
    g.drawHorizontalLine(bounds.getY() + 1, area.getX() + 6.0f, area.getRight() - 6.0f);
}

void drawPill(juce::Graphics& g, juce::Rectangle<float> area, const juce::String& text, juce::Colour colour)
{
    g.setColour(colour.withAlpha(0.15f));
    g.fillRoundedRectangle(area, 4.0f);
    g.setColour(colour);
    g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
    g.drawText(text, area, juce::Justification::centred);
}

void showKitPopup(juce::PopupMenu& menu, juce::Component& target, std::function<void(int)> onPick)
{
    // JUCE may keep the native menu open briefly after its editor is gone.
    auto appearance = std::make_shared<KitLookAndFeel>();
    menu.setLookAndFeel(appearance.get());
    menu.showMenuAsync(juce::PopupMenu::Options{}.withTargetComponent(target),
                       [appearance, completion = std::move(onPick)](int picked) mutable {
                           appearance.reset();
                           if (completion)
                               completion(picked);
                       });
    menu.setLookAndFeel(nullptr);
}

KitLookAndFeel::KitLookAndFeel()
    : LookAndFeel_V4(ColourScheme(kWindowColour, kWidgetColour, kPanelColour, kPanelBorderColour, kTextColour,
                                  kSelectedColour, juce::Colours::white, kAccentColour, kTextColour))
{
    setColour(juce::Slider::thumbColourId, kTextColour);
    setColour(juce::Slider::trackColourId, kAccentColour);
    setColour(juce::Slider::backgroundColourId, kPanelBorderColour);
    setColour(juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
    setColour(juce::Slider::textBoxBackgroundColourId, kWellColour);
    setColour(juce::TextButton::textColourOnId, juce::Colours::white);
}

juce::Slider::SliderLayout KitLookAndFeel::getSliderLayout(juce::Slider& slider)
{
    auto layout = LookAndFeel_V4::getSliderLayout(slider);
    if (const auto* captioned = dynamic_cast<const CaptionedSlider*>(&slider)) {
        const int width = std::clamp(slider.getWidth() - captioned->captionWidth() - 4, 0, slider.getTextBoxWidth());
        layout.textBoxBounds = {slider.getWidth() - width, 0, width, kCaptionHeight};
    }
    return layout;
}

juce::Label* KitLookAndFeel::createSliderTextBox(juce::Slider& slider)
{
    auto* label = LookAndFeel_V4::createSliderTextBox(slider);
    label->setFont(juce::FontOptions(13.0f));
    label->setJustificationType(juce::Justification::centredRight);
    label->setBorderSize({0, 3, 0, 3});
    return label;
}

juce::Font KitLookAndFeel::getTextButtonFont(juce::TextButton&, int buttonHeight)
{
    return juce::FontOptions(std::min(14.0f, float(buttonHeight) * 0.65f));
}

juce::Font KitLookAndFeel::getComboBoxFont(juce::ComboBox&)
{
    return juce::FontOptions(14.0f);
}

juce::Font KitLookAndFeel::getPopupMenuFont()
{
    return juce::FontOptions(14.0f);
}

juce::Font KitLookAndFeel::toggleFont()
{
    return juce::FontOptions(13.0f);
}

juce::Rectangle<int> KitLookAndFeel::textArea(const juce::ToggleButton& button)
{
    return button.getLocalBounds().withTrimmedLeft(22);
}

// JUCE's own keeps so far away from the rounded ends that a small button has no room for its letter.
juce::Rectangle<int> KitLookAndFeel::textArea(const juce::TextButton& button)
{
    return button.getLocalBounds().reduced(std::min(8, button.getWidth() / 8), 1);
}

void KitLookAndFeel::drawLinearSlider(juce::Graphics& g, int x, int y, int width, int height, float position,
                                      float minPos, float maxPos, juce::Slider::SliderStyle style, juce::Slider& slider)
{
    if (style != juce::Slider::LinearHorizontal) {
        LookAndFeel_V4::drawLinearSlider(g, x, y, width, height, position, minPos, maxPos, style, slider);
        return;
    }
    const float centreY = float(y) + float(height) * 0.5f;
    const auto track = juce::Rectangle<float>(float(x), centreY - 2.0f, float(width), 4.0f);
    g.setColour(kWellColour);
    g.fillRoundedRectangle(track, 2.0f);
    g.setColour(kPanelBorderColour);
    g.drawRoundedRectangle(track, 2.0f, 0.5f);

    const auto* captioned = dynamic_cast<const CaptionedSlider*>(&slider);
    const bool bipolar = captioned != nullptr && captioned->isBipolar();
    const float origin = bipolar ? track.getCentreX() : track.getX();
    const auto accent = slider.findColour(juce::Slider::trackColourId).withMultipliedAlpha(slider.isEnabled() ? 1.0f : 0.4f);
    g.setColour(accent);
    g.fillRoundedRectangle(track.withX(std::min(origin, position)).withWidth(std::abs(position - origin)), 2.0f);
    if (bipolar) {
        g.setColour(kDimTextColour.withAlpha(0.65f));
        g.drawVerticalLine(juce::roundToInt(origin), centreY - 5.0f, centreY + 5.0f);
    }
    const auto thumb = juce::Rectangle<float>(11.0f, 11.0f).withCentre({position, centreY});
    g.setColour(kWindowColour);
    g.fillEllipse(thumb.expanded(1.5f));
    g.setColour(kTextColour.withMultipliedAlpha(slider.isEnabled() ? 1.0f : 0.5f));
    g.fillEllipse(thumb);
    if (slider.isMouseOverOrDragging()) {
        g.setColour(accent);
        g.drawEllipse(thumb, 1.5f);
    }
}

void KitLookAndFeel::drawButtonBackground(juce::Graphics& g, juce::Button& button, const juce::Colour& colour,
                                         bool hover, bool down)
{
    const bool on = button.getToggleState();
    const auto area = button.getLocalBounds().toFloat().reduced(0.5f);
    const auto body = on ? kWidgetColour.interpolatedWith(colour, hover ? 0.34f : 0.24f)
                         : (hover ? kWidgetHoverColour : kWidgetColour);
    g.setColour(down ? body.darker(0.25f) : body);
    g.fillRoundedRectangle(area, 4.0f);
    g.setColour(on ? colour : (hover ? kDimTextColour.withAlpha(0.55f) : kPanelBorderColour));
    g.drawRoundedRectangle(area, 4.0f, on ? 1.2f : 1.0f);
}

void KitLookAndFeel::drawComboBox(juce::Graphics& g, int width, int height, bool down, int, int, int, int,
                                 juce::ComboBox& box)
{
    const auto area = juce::Rectangle<float>(float(width), float(height)).reduced(0.5f);
    g.setColour(kWellColour);
    g.fillRoundedRectangle(area, 4.0f);
    g.setColour(down || box.isMouseOver(true) ? kAccentColour.withAlpha(0.65f) : kPanelBorderColour);
    g.drawRoundedRectangle(area, 4.0f, 1.0f);
    const float x = float(width) - 14.0f, y = float(height) * 0.5f;
    juce::Path arrow;
    arrow.startNewSubPath(x - 4.0f, y - 2.0f);
    arrow.lineTo(x, y + 2.0f);
    arrow.lineTo(x + 4.0f, y - 2.0f);
    g.setColour(kDimTextColour);
    g.strokePath(arrow, juce::PathStrokeType(1.4f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
}

void KitLookAndFeel::drawPopupMenuBackground(juce::Graphics& g, int width, int height)
{
    g.fillAll(juce::Colour{0xff161b23});
    g.setColour(juce::Colour{0xff343f50});
    g.drawRect(0, 0, width, height);
}

void KitLookAndFeel::drawPopupMenuItem(juce::Graphics& g, const juce::Rectangle<int>& area, bool separator, bool active,
                                     bool highlighted, bool ticked, bool submenu, const juce::String& text,
                                     const juce::String& shortcut, const juce::Drawable* icon, const juce::Colour* colour)
{
    if (separator) {
        g.setColour(kPanelBorderColour);
        g.drawHorizontalLine(area.getCentreY(), float(area.getX() + 8), float(area.getRight() - 8));
        return;
    }
    if (highlighted && active) {
        g.setColour(kAccentColour.withAlpha(0.16f));
        g.fillRect(area);
        g.setColour(kAccentColour);
        g.fillRect(area.toFloat().withWidth(2.5f));
    }

    auto line = area.reduced(8, 0);
    const auto marker = line.removeFromLeft(18);
    g.setColour((colour != nullptr ? *colour : kTextColour).withMultipliedAlpha(active ? 1.0f : 0.5f));
    g.setFont(getPopupMenuFont());
    if (icon != nullptr)
        icon->drawWithin(g, marker.toFloat().reduced(1.0f), juce::RectanglePlacement::centred, active ? 1.0f : 0.5f);
    else if (ticked)
        g.drawText(juce::String::fromUTF8("✓"), marker, juce::Justification::centredLeft);
    if (submenu)
        g.drawText(juce::String::fromUTF8("›"), line.removeFromRight(14), juce::Justification::centredRight);
    if (shortcut.isNotEmpty()) {
        const int width = juce::GlyphArrangement::getStringWidthInt(getPopupMenuFont(), shortcut);
        g.drawText(shortcut, line.removeFromRight(width + 8), juce::Justification::centredRight);
    }
    g.drawText(text, line, juce::Justification::centredLeft, true);
}

void KitLookAndFeel::drawPopupMenuSectionHeader(juce::Graphics& g, const juce::Rectangle<int>& area, const juce::String& text)
{
    g.setColour(kDimTextColour);
    g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
    g.drawText(text.toUpperCase(), area.reduced(8, 0), juce::Justification::centredLeft);
    g.setColour(kPanelBorderColour);
    g.drawHorizontalLine(area.getBottom() - 1, float(area.getX() + 8), float(area.getRight() - 8));
}

void KitLookAndFeel::drawTickBox(juce::Graphics& g, juce::Component&, float x, float y, float w, float h,
                                bool ticked, bool enabled, bool highlighted, bool)
{
    const auto area = juce::Rectangle<float>(x, y, w, h).withSizeKeepingCentre(14.0f, 14.0f);
    g.setColour((ticked ? kAccentColour : kWellColour).withMultipliedAlpha(enabled ? 1.0f : 0.5f));
    g.fillRoundedRectangle(area, 3.5f);
    g.setColour(highlighted ? kAccentColour : kPanelBorderColour);
    g.drawRoundedRectangle(area.reduced(0.5f), 3.5f, 1.0f);
    if (ticked) {
        juce::Path check;
        check.startNewSubPath(area.getX() + 3.5f, area.getY() + 7.0f);
        check.lineTo(area.getX() + 6.0f, area.getY() + 9.5f);
        check.lineTo(area.getRight() - 3.0f, area.getY() + 4.5f);
        g.setColour(kWindowColour);
        g.strokePath(check, juce::PathStrokeType(1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }
}

void KitLookAndFeel::drawButtonText(juce::Graphics& g, juce::TextButton& button, bool, bool)
{
    g.setFont(getTextButtonFont(button, button.getHeight()));
    g.setColour(button.findColour(button.getToggleState() ? juce::TextButton::textColourOnId
                                                          : juce::TextButton::textColourOffId)
                    .withMultipliedAlpha(button.isEnabled() ? 1.0f : 0.5f));
    g.drawText(button.getButtonText(), textArea(button), juce::Justification::centred);
}

void KitLookAndFeel::drawToggleButton(juce::Graphics& g, juce::ToggleButton& button, bool highlighted, bool down)
{
    constexpr float box = 16.0f;
    drawTickBox(g, button, 1.0f, (float(button.getHeight()) - box) * 0.5f, box, box, button.getToggleState(),
                button.isEnabled(), highlighted, down);
    g.setColour(button.findColour(juce::ToggleButton::textColourId).withMultipliedAlpha(button.isEnabled() ? 1.0f : 0.5f));
    g.setFont(toggleFont());
    g.drawText(button.getButtonText(), textArea(button), juce::Justification::centredLeft);
}

// ---- Widgets -------------------------------------------------------------------------------------------------------------

void setUpText(juce::Label& label, float fontHeight, juce::Colour colour)
{
    label.setFont(juce::FontOptions(fontHeight));
    label.setBorderSize({});
    label.setColour(juce::Label::textColourId, colour);
    label.setInterceptsMouseClicks(false, false);
}

CaptionedSlider::CaptionedSlider(const juce::String& caption)
    : juce::Slider(juce::Slider::LinearHorizontal, juce::Slider::TextBoxAbove)
{
    setVelocityModeParameters(0.25, 1, 0.0, false);
    setTextBoxStyle(juce::Slider::TextBoxAbove, false, 84, kCaptionHeight);
    setUpText(caption_, 13.0f, kDimTextColour);
    addAndMakeVisible(caption_);
    setCaption(caption);
}

void CaptionedSlider::setCaption(const juce::String& text)
{
    caption_.setText(text, juce::dontSendNotification);
    setName(text);  // for screen readers
    resized();
}

int CaptionedSlider::captionWidth() const
{
    return juce::GlyphArrangement::getStringWidthInt(caption_.getFont(), caption_.getText()) + 1;
}

void CaptionedSlider::setTooltip(const juce::String& text)
{
    juce::Slider::setTooltip(text);
    for (auto* child : getChildren())
        if (auto* label = dynamic_cast<juce::Label*>(child))
            label->setTooltip(text);
}

void CaptionedSlider::mouseDown(const juce::MouseEvent& event)
{
    setVelocityBasedMode(event.mods.isShiftDown() || event.mods.isCommandDown());
    juce::Slider::mouseDown(event);
}

void CaptionedSlider::resized()
{
    juce::Slider::resized();
    caption_.setBounds(0, 0, std::min(getWidth(), captionWidth()), kCaptionHeight);
}

double CaptionedSlider::getValueFromText(const juce::String& text)
{
    const double value = juce::Slider::getValueFromText(text);
    return std::isfinite(value) ? value : getValue();
}

CaptionedBox::CaptionedBox(const juce::String& caption)
{
    setUpText(caption_, 13.0f, kDimTextColour);
    addAndMakeVisible(caption_);
    addAndMakeVisible(box);
    box.setWantsKeyboardFocus(false);
    setCaption(caption);
}

void CaptionedBox::resized()
{
    auto area = getLocalBounds();
    caption_.setBounds(area.removeFromTop(kCaptionHeight));
    box.setBounds(area.removeFromTop(kControlHeight));
}

std::unique_ptr<SliderAttachment> attach(ParameterState& state, const juce::String& parameterId, CaptionedSlider& slider)
{
    auto attachment = std::make_unique<SliderAttachment>(state, parameterId, slider);
    // The parameters read text without a number as 0. That is right only where they write 0 that way ("C", "-inf dB").
    slider.valueFromTextFunction = [&slider, read = slider.valueFromTextFunction](const juce::String& text) {
        const double value = read(text);
        const bool makesSense = text.containsAnyOf("0123456789") ||
                                (text.trim().isNotEmpty() &&
                                 slider.textFromValueFunction(value).startsWithIgnoreCase(text.trim()));
        return makesSense ? value : std::numeric_limits<double>::quiet_NaN();
    };
    return attachment;
}

juce::String percentText(double value)
{
    return juce::String(juce::roundToInt(100.0 * value)) + " %";
}

double percentValue(const juce::String& text)
{
    return text.containsAnyOf("0123456789") ? text.getDoubleValue() / 100.0 : std::numeric_limits<double>::quiet_NaN();
}

namespace {
bool isOffAtTheBottom(const drum::ParamSpec& spec)
{
    return std::string_view(spec.id) == "tickLevelDb";
}

int decimalPlacesFor(float magnitude, std::string_view unit, float maxValue)
{
    if (unit == "dB")
        return 1;
    if (unit.empty() && maxValue > 100.0f)
        return 0;
    if (magnitude >= 100.0f)
        return 0;
    if (magnitude >= 10.0f)
        return 1;
    if (magnitude >= 0.1f)
        return 2;
    if (magnitude >= 0.01f)
        return 3;
    return 4;
}
} // namespace

juce::String modifierText(const drum::ParamSpec& spec, float norm)
{
    const float value = spec.fromNorm(norm);
    if (isOffAtTheBottom(spec) && value <= spec.minValue)
        return "off";
    const std::string_view unit = spec.unit;
    int decimals = decimalPlacesFor(std::abs(value), unit, spec.maxValue);
    // Round first and add 0.0 to strip negative zero ("-0.0").
    const double scale = std::pow(10.0, decimals);
    juce::String number(std::round(double(value) * scale) / scale + 0.0, decimals);
    for (; decimals > 2 && number.endsWithChar('0'); --decimals)
        number = number.dropLastCharacters(1);
    return unit.empty() ? number : number + " " + spec.unit;
}

double modifierNorm(const drum::ParamSpec& spec, const juce::String& text)
{
    if (isOffAtTheBottom(spec) && text.trim().equalsIgnoreCase("off"))
        return 0.0;
    if (!text.containsAnyOf("0123456789"))
        return std::numeric_limits<double>::quiet_NaN();
    return double(spec.toNorm(text.getFloatValue()));
}

// ---- Slots and Models --------------------------------------------------------------------------------------------------------

juce::String slotTitle(int slotIndex)
{
    const drum::KitSlotDef& slot = drum::kKitSlots[std::size_t(slotIndex)];
    juce::String place;
    switch (slot.category) {
    case drum::SlotCategory::Shell: place << "Shell " << slotIndex - drum::kFirstShellSlot + 1; break;
    case drum::SlotCategory::Cymbal: place << "Cymbal " << slotIndex - drum::kFirstCymbalSlot + 1; break;
    case drum::SlotCategory::Aux: place << "Aux " << slotIndex - drum::kFirstAuxSlot + 1; break;
    case drum::SlotCategory::HiHat:
    case drum::SlotCategory::Any: return slot.displayName;
    }
    return place == slot.displayName ? place : place + ": " + slot.displayName;
}

juce::String shortModelName(const drum::ModelInfo& info)
{
    juce::String name(info.displayName);
    if (name.contains(" (Bilbao SAV)"))
        name = name.replace(" (Bilbao SAV)", " SAV");
    if (name.length() > 17)
        name = name.replace(" (CPU)", " C").replace(" (GPU)", " G").replace(" (SAV)", " S");
    return name.fromFirstOccurrenceOf(": ", false, false).isNotEmpty()
               ? name.fromFirstOccurrenceOf(": ", false, false)
               : name.upToFirstOccurrenceOf(" / ", false, false);
}

const drum::ModelInfo* findModel(std::string_view modelId)
{
    return drum::ModelRegistry::isEmptyId(modelId) ? nullptr : drum::ModelRegistry::find(modelId);
}

int meterSteps(float peak)
{
    if (!(peak > 0.0f))
        return 0;
    const float fraction = 1.0f + 20.0f * std::log10(peak) / kMeterRangeDb;
    return juce::roundToInt(std::clamp(fraction, 0.0f, 1.0f) * float(kMeterSteps));
}

} // namespace ui
