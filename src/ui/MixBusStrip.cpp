#include "MixBusStrip.h"

namespace ui {

using P = StickworksProcessor;

MixBusStrip::MixBusStrip(StickworksProcessor& processor)
{
    auto& state = processor.parameters();
    const struct {
        CaptionedSlider& slider;
        const char* parameter;
        const char* id;
        const char* tooltip;
    } sliders[] = {
        {overhead_, P::kOverheadLevelId, "overhead",
         "A pair of mics over the kit, for all the Drums together. At 100 % they are about as loud as the close mics. A "
         "slot's Pan moves its close mic only."},
        {room_, P::kRoomLevelId, "room", "The room's reverberation. At 100 % it is about as loud as the close mics."},
        {roomSize_, P::kRoomSizeId, "room_size",
         "Room Size: from a tight studio (0.18 s of reverberation) to a live drum room (1.1 s). It doesn't change how loud "
         "the room is."},
        {comp_, P::kBusCompAmountId, "bus_comp",
         "Glues the kit together: a 3:1 compressor that lets the sticks' attacks through, with a little tape warmth. It "
         "makes up for the level it takes."},
        {bleed_, P::kSympatheticBleedId, "bleed",
         "Sympathetic Bleed: how much the kick and the toms make the snare's wires rattle. Solo the snare to hear it "
         "alone."},
    };
    for (std::size_t i = 0; i < sliders_.size(); ++i) {
        const auto& [slider, parameter, id, tooltip] = sliders[i];
        sliders_[i] = attach(state, parameter, slider);
        slider.textFromValueFunction = percentText;
        slider.valueFromTextFunction = percentValue;
        slider.updateText();
        slider.setTooltip(tooltip);
        slider.setComponentID(id);
        slider.setWantsKeyboardFocus(false);  // the keys belong to the pads
        addAndMakeVisible(slider);
    }
    dryAttachment_ = std::make_unique<ButtonAttachment>(state, P::kDryBypassId, dry_);
    dry_.setTooltip("The close mics alone, exactly as the Models play them: no overheads, room, compressor or bleed. For "
                    "comparing and measuring.");
    dry_.setComponentID("dry_bypass");
    dry_.setWantsKeyboardFocus(false);
    addAndMakeVisible(dry_);
}

void MixBusStrip::paint(juce::Graphics& g)
{
    drawPanelCard(g, getLocalBounds());
}

void MixBusStrip::resized()
{
    constexpr int gap = 12;
    auto area = getLocalBounds().reduced(10, 0).withSizeKeepingCentre(getWidth() - 20, kCaptionedHeight);
    dry_.setBounds(area.removeFromRight(92).withTrimmedTop(kCaptionHeight));
    const std::array<CaptionedSlider*, 5> sliders{&overhead_, &room_, &roomSize_, &comp_, &bleed_};
    // Each gets the room its name needs, and an equal share of the rest.
    int spare = area.getWidth() - gap * int(sliders.size());
    for (const auto* slider : sliders)
        spare -= slider->captionWidth();
    for (std::size_t i = 0; i < sliders.size(); ++i) {
        const int share = spare / int(sliders.size() - i);
        spare -= share;
        sliders[i]->setBounds(area.removeFromLeft(sliders[i]->captionWidth() + share));
        area.removeFromLeft(gap);
    }
}

} // namespace ui
