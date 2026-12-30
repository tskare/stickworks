#include "MasterMeter.h"

namespace ui {
namespace {
constexpr int kUnity = 60;
constexpr double kHoldMs = 450.0;

int peakLevel(float peak)
{
    if (!(peak > 0.0f))
        return 0;
    return juce::roundToInt(std::clamp(float(kUnity) + juce::Decibels::gainToDecibels(peak), 0.0f, float(kUnity)));
}

void drawChannel(juce::Graphics& g, juce::Rectangle<float> row, const juce::String& label, int level, int hold)
{
    g.setColour(kDimTextColour);
    g.setFont(juce::FontOptions(10.0f, juce::Font::bold));
    g.drawText(label, row.removeFromLeft(12.0f), juce::Justification::centredLeft);
    const auto track = row.withSizeKeepingCentre(row.getWidth(), 5.0f);
    g.setColour(kWellColour);
    g.fillRoundedRectangle(track, 2.5f);
    g.setColour(kPanelBorderColour);
    g.drawRoundedRectangle(track.reduced(0.25f), 2.5f, 0.5f);
    if (level > 0) {
        const auto colour = level > 57 ? kErrorColour : (level >= 48 ? kAccentColour : kOkColour);
        g.setColour(colour.withAlpha(0.85f));
        g.fillRoundedRectangle(track.withWidth(track.getWidth() * float(level) / float(kUnity)), 2.5f);
    }
    if (hold > 0) {
        const float x = track.getX() + (track.getWidth() - 2.0f) * float(hold) / float(kUnity);
        g.setColour(kTextColour);
        g.fillRect(x, track.getY() - 1.0f, 2.0f, track.getHeight() + 2.0f);
    }
}
} // namespace

MasterMeter::MasterMeter()
{
    setComponentID("master_meter");
    setName("Stereo master peak meter");
    setInterceptsMouseClicks(false, false);
}

void MasterMeter::refresh(float left, float right, bool limited, double now)
{
    bool changed = limited != limited_;
    limited_ = limited;
    const float peaks[] = {left, right};
    for (std::size_t i = 0; i < channels_.size(); ++i) {
        auto& channel = channels_[i];
        const int level = peakLevel(peaks[i]);
        int hold = channel.hold;
        if (level >= hold) {
            hold = level;
            channel.holdUntil = now + kHoldMs;
        } else if (now > channel.holdUntil) {
            const int fall = std::min(hold, int((now - channel.holdUntil) * 0.060));
            hold = std::max(level, hold - fall);
            if (fall > 0)
                channel.holdUntil += double(fall) / 0.060;
        }
        changed = changed || level != channel.level || hold != channel.hold;
        channel.level = level;
        channel.hold = hold;
    }
    if (changed)
        repaint();
}

void MasterMeter::paint(juce::Graphics& g)
{
    auto area = getLocalBounds().toFloat().reduced(1.0f, 2.0f);
    const auto limiter = area.removeFromRight(31.0f);
    drawPill(g, limiter.withSizeKeepingCentre(31.0f, 17.0f), "LIM", limited_ ? kWarnColour : kMutedTextColour);
    area.removeFromRight(7.0f);
    const auto left = area.removeFromTop(area.getHeight() * 0.5f);
    drawChannel(g, left, "L", channels_[0].level, channels_[0].hold);
    drawChannel(g, area, "R", channels_[1].level, channels_[1].hold);
}

} // namespace ui
