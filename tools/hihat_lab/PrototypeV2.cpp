#include "PrototypeV2.h"

#include <algorithm>
#include <string>

#if __has_include("../../.scratch/hi-hat/prototypes/04-playable-hihat/render_hihat_v2.cpp")
#define HIHAT_LAB_HAS_PROTOTYPE 1
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#define main renderHihatV2Main  // its own demo renders; not called
#include "../../.scratch/hi-hat/prototypes/04-playable-hihat/render_hihat_v2.cpp"
#undef main
#pragma clang diagnostic pop
#endif

namespace hihat_lab {

std::vector<float> renderPrototypeV2([[maybe_unused]] const std::vector<Gesture>& gestures,
                                     [[maybe_unused]] double seconds)
{
#ifdef HIHAT_LAB_HAS_PROTOTYPE
    const std::string here = __FILE__;
    const std::string root = here.substr(0, here.rfind("tools/hihat_lab/"));
    HiHatV2 hat;
    hat.init(root + ".scratch/hi-hat/prototypes/02-extract-and-targets/hihat_top_modes.csv");
    if (hat.topModes.empty())
        return {};
    std::vector<float> y(static_cast<std::size_t>(seconds * kFs));
    std::size_t next = 0;
    for (std::size_t n = 0; n < y.size(); ++n) {
        for (; next < gestures.size() && std::size_t(gestures[next].seconds * kFs + 0.5) <= n; ++next) {
            const Gesture& g = gestures[next];
            if (g.pedal >= 0.0)
                hat.pedal.uTarget = float(g.pedal);
            if (g.velocity >= 0.0)
                hat.strike(float(g.velocity), g.shank ? StrikeZone::ShankEdge : StrikeZone::TipBow);
        }
        y[n] = hat.step();
    }
    return y;
#else
    return {};
#endif
}

} // namespace hihat_lab
