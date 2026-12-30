#pragma once

#include "DrumModel.h"

#include <juce_gui_basics/juce_gui_basics.h>

#include <functional>

namespace ui {

struct PadTarget {
    const char* id;
    const char* name;
    char key;
    int slot;
    drum::Articulation articulation;
    const char* tooltip;
};

inline constexpr float kMinPadVelocity = 0.10f;
float velocityFromVerticalPosition(float y, float height) noexcept;

class KitSurface : public juce::Component {
public:
    ~KitSurface() override = default;

    // The anchor is in this surface's coordinates.
    std::function<void(int slotIndex, juce::Rectangle<int> anchor)> onInspectSlot;

    virtual bool playKey(const juce::KeyPress&) = 0;
    virtual void keyReleased() = 0;
    virtual void forgetKeys() = 0;
    virtual void setSelectedSlot(int slotIndex) = 0;
    virtual void refresh() = 0;
};

} // namespace ui
