#pragma once

// The research prototype .scratch/hi-hat/prototypes/04-playable-hihat/render_hihat_v2.cpp, compiled into hihat_lab as
// it is, so that it can play the lab's own gestures beside the Model.

#include <vector>

namespace hihat_lab {

struct Gesture {
    double seconds = 0.0;
    double pedal = -1.0;     // from here on: 0 = wide open to 1 = pressed hard; below 0, no change
    double velocity = -1.0;  // a stick's Strike; below 0, none
    bool shank = false;      // with the shank on the edge, not the tip on the bow
};

// 48 kHz. Empty if the prototype isn't in this checkout.
std::vector<float> renderPrototypeV2(const std::vector<Gesture>& gestures, double seconds);

} // namespace hihat_lab
