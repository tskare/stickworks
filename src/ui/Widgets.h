#pragma once

// What the window's parts share: the look, the widgets that carry their name above them, and the text of Models, slots
// and modifiers.

#include "DrumModel.h"
#include "ModelRegistry.h"

#include <juce_audio_processors/juce_audio_processors.h>

#include <functional>
#include <memory>
#include <string_view>

namespace ui {

using ParameterState = juce::AudioProcessorValueTreeState;
using SliderAttachment = ParameterState::SliderAttachment;
using ButtonAttachment = ParameterState::ButtonAttachment;

// A CaptionedSlider's or CaptionedBox's two lines: the name (and a slider's value), and the control under it.
inline constexpr int kCaptionHeight = 16;
inline constexpr int kControlHeight = 22;
inline constexpr int kCaptionedHeight = kCaptionHeight + kControlHeight;

inline const juce::Colour kWindowColour{0xff101318};
inline const juce::Colour kHeaderColour{0xff151921};
inline const juce::Colour kPanelColour{0xff181d25};
inline const juce::Colour kPanelBorderColour{0xff28303d};
inline const juce::Colour kWellColour{0xff11151b};
inline const juce::Colour kWidgetColour{0xff232a36};
inline const juce::Colour kWidgetHoverColour{0xff2d3646};
inline const juce::Colour kSelectedColour{0xff1e3a52};
inline const juce::Colour kTextColour{0xffe8edf4};
inline const juce::Colour kDimTextColour{0xff8a96a8};
inline const juce::Colour kMutedTextColour{0xff556070};
inline const juce::Colour kAccentColour{0xff38b6ff};
inline const juce::Colour kWarmAccentColour{0xfff5a623};
inline const juce::Colour kMuteColour{0xffd94f4f};
inline const juce::Colour kSoloColour{0xffeab308};
inline const juce::Colour kOkColour{0xff22c55e};
inline const juce::Colour kWarnColour{0xfff59e0b};
inline const juce::Colour kErrorColour{0xffef4444};
inline const juce::Colour kGpuBadgeColour{0xff22d3ee};

juce::Colour categoryColour(drum::SlotCategory);
void drawPanelCard(juce::Graphics&, juce::Rectangle<int>, juce::Colour accent = {});
void drawPill(juce::Graphics&, juce::Rectangle<float>, const juce::String&, juce::Colour);
void showKitPopup(juce::PopupMenu&, juce::Component& target, std::function<void(int)> onPick = {});

class KitLookAndFeel final : public juce::LookAndFeel_V4 {
public:
    KitLookAndFeel();
    // A CaptionedSlider's value stands on the line of its name, at the right.
    juce::Slider::SliderLayout getSliderLayout(juce::Slider&) override;
    juce::Label* createSliderTextBox(juce::Slider&) override;
    int getSliderThumbRadius(juce::Slider&) override { return 7; }
    juce::Font getTextButtonFont(juce::TextButton&, int buttonHeight) override;
    juce::Font getComboBoxFont(juce::ComboBox&) override;
    juce::Font getPopupMenuFont() override;
    void drawLinearSlider(juce::Graphics&, int x, int y, int width, int height, float sliderPos,
                          float minPos, float maxPos, juce::Slider::SliderStyle, juce::Slider&) override;
    void drawButtonBackground(juce::Graphics&, juce::Button&, const juce::Colour&, bool hover, bool down) override;
    void drawComboBox(juce::Graphics&, int width, int height, bool down, int, int, int, int, juce::ComboBox&) override;
    void drawPopupMenuBackground(juce::Graphics&, int width, int height) override;
    void drawPopupMenuItem(juce::Graphics&, const juce::Rectangle<int>&, bool separator, bool active, bool highlighted,
                           bool ticked, bool submenu, const juce::String&, const juce::String& shortcut,
                           const juce::Drawable*, const juce::Colour*) override;
    void drawPopupMenuSectionHeader(juce::Graphics&, const juce::Rectangle<int>&, const juce::String&) override;
    void drawTickBox(juce::Graphics&, juce::Component&, float x, float y, float w, float h,
                     bool ticked, bool enabled, bool highlighted, bool down) override;
    void drawButtonText(juce::Graphics&, juce::TextButton&, bool highlighted, bool down) override;
    void drawToggleButton(juce::Graphics&, juce::ToggleButton&, bool highlighted, bool down) override;
    // The room that a button's text has, for drawing it and for checking that it fits.
    static juce::Rectangle<int> textArea(const juce::TextButton&);
    static juce::Rectangle<int> textArea(const juce::ToggleButton&);
    static juce::Font toggleFont();
};

// A Label that only shows text: no border, and clicks go to what is under it.
void setUpText(juce::Label&, float fontHeight = 13.0f, juce::Colour = kTextColour);

// A horizontal slider under its name and its value. The value can be typed, and text that makes no sense changes nothing.
class CaptionedSlider final : public juce::Slider {
public:
    explicit CaptionedSlider(const juce::String& caption = {});
    void setCaption(const juce::String&);
    int captionWidth() const;
    void setBipolar(bool enabled) { bipolar_ = enabled; repaint(); }
    bool isBipolar() const { return bipolar_; }
    void setAccentColour(juce::Colour colour) { setColour(juce::Slider::trackColourId, colour); }
    void mouseDown(const juce::MouseEvent&) override;
    void setTooltip(const juce::String&) override;  // the text box's too, which JUCE leaves with the old one
    void resized() override;
    // valueFromTextFunction may return NaN for "that is no value".
    double getValueFromText(const juce::String&) override;

private:
    juce::Label caption_;
    bool bipolar_ = false;
};

// A ComboBox under its name.
class CaptionedBox final : public juce::Component {
public:
    explicit CaptionedBox(const juce::String& caption = {});
    void setCaption(const juce::String& text) { caption_.setText(text, juce::dontSendNotification); }
    void resized() override;
    juce::ComboBox box;

private:
    juce::Label caption_;
};

// Ties a slider to a parameter, whose own text it shows. Never writes the parameter.
std::unique_ptr<SliderAttachment> attach(ParameterState&, const juce::String& parameterId, CaptionedSlider&);

// Formats a [0, 1] value as "35 %" and parses percentage text back to [0, 1] (NaN if no digits).
juce::String percentText(double value);
double percentValue(const juce::String& text);

// Formats/parses a normalized ParamKind::Float value in its physical unit (NaN if unparseable).
juce::String modifierText(const drum::ParamSpec&, float norm);
double modifierNorm(const drum::ParamSpec&, const juce::String& text);

juce::String slotTitle(int slotIndex);
juce::String shortModelName(const drum::ModelInfo&);
const drum::ModelInfo* findModel(std::string_view modelId);

inline constexpr int kMeterSteps = 24;
inline constexpr float kMeterRangeDb = 60.0f;
int meterSteps(float peak);

} // namespace ui
