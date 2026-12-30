#pragma once

// A row of pads that Strike the kit, by mouse or from the computer's keyboard. The usual Drums have their own pads, some
// of them two or three for their articulations. A second row appears when other slots get a Model.

#include "KitSurface.h"
#include "PluginProcessor.h"
#include "Widgets.h"

#include <memory>
#include <vector>

namespace ui {

class PadStrip final : public KitSurface {
public:
    explicit PadStrip(StickworksProcessor&);
    ~PadStrip() override;

    // ---- The keyboard: the window passes on what no text box took ----------------------------------------------------
    // True if the key is a pad's. A key held down repeats itself: it plays its pad once, until it has been let go.
    bool playKey(const juce::KeyPress&) override;
    // A key has gone up.
    void keyReleased() override;
    // The window has lost the keyboard, and won't hear about the keys that go up.
    void forgetKeys() override { heldKeys_.clear(); }

    void setSelectedSlot(int slotIndex) override;
    void refresh() override;  // the levels, and which slots have a Model

    void resized() override;
    void mouseDown(const juce::MouseEvent&) override;

private:
    class Pad;

    void showPopulatedSlots();
    void inspect(const Pad&);
    Pad* padFor(int keyCode) const;

    StickworksProcessor& processor_;
    std::vector<std::unique_ptr<Pad>> pads_;    // the usual ones
    std::vector<std::unique_ptr<Pad>> extras_;  // one per remaining slot, shown while it has a Model
    std::vector<int> heldKeys_;
    std::uint32_t shownRevisions_ = 0;  // the sum of the slots' modelRevision(): each of them only ever grows

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(PadStrip)
};

} // namespace ui
