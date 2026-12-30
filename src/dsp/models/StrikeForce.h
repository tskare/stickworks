#pragma once

// Shared Strike helpers and raised-cosine ForcePulse for fdtd2d_surface, dwm2d_mesh, and modal_parametric.

#include "DrumModel.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace drum::models {

// Where a Strike lands, from 0 (center) to 1 (rim). `usual` is the Model's own strike-position modifier: a Strike with
// no position of its own lands there (DrumModel.h, ModelEvent::strikeRadius).
inline double strikeRadius(const ModelEvent& event, double usual)
{
    const double given = std::isfinite(event.strikeRadius) ? std::clamp(double(event.strikeRadius), 0.0, 1.0) : 0.0;
    switch (event.articulation) {
    case Articulation::Center:
    case Articulation::Bell:
        return given;
    case Articulation::Edge:
        return given > 0.0 ? given : 0.9;
    default:
        return given > 0.0 ? given : usual;
    }
}

inline double strikeVelocity(const ModelEvent& event)
{
    return std::isfinite(event.velocity) ? std::clamp(double(event.velocity), 0.0, 1.0) : 0.0;
}

// A Strike's force: one raised cosine as long as the stick or mallet stays in contact. The samples add up to `momentum`
// at every sample rate, so the Drum gets the same momentum, and a contact that isn't a whole number of samples long
// keeps its length, so the sound doesn't step with the rate either.
class ForcePulse {
public:
    void start(double contactSeconds, double sampleRate, double momentum)
    {
        const double length = std::max(2.0, contactSeconds * sampleRate);
        count_ = int(std::ceil(length - 0.5));
        step_ = 2.0 * std::numbers::pi / length;
        // The sum of 1 - cos(step (n + 1/2)) over the samples, in closed form.
        const double sum = double(count_) - std::sin(step_ * count_) / (2.0 * std::sin(0.5 * step_));
        scale_ = momentum / sum;
        at_ = 0;
    }
    void stop() { at_ = count_ = 0; }
    bool active() const { return at_ < count_; }
    int remaining() const { return count_ - at_; }
    float next()
    {
        if (!active())
            return 0.0f;
        return float(scale_ * (1.0 - std::cos(step_ * (double(at_++) + 0.5))));
    }

private:
    int count_ = 0;
    int at_ = 0;
    double step_ = 0.0;
    double scale_ = 0.0;
};

} // namespace drum::models
