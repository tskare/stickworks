#pragma once

// Explicit 2D FDTD damped stiff membrane/plate on a 32x32 circular disc (Bilbao 2009; Berger 1955 tension rise):
//   u_tt = c^2 lap(u) - kappa^2 lap^2(u) - 2 sigma0 u_t + 2 sigma1 lap(u_t)
// Velocity-form update (stores u/k and v) avoids float32 cancellation at low frequencies / high sample rates.
//
// Stability: energy H = 0.5|v|^2 + 0.5 u[n].A u[n-1] - 0.5 sigma1 k v.T v decays monotonically whenever
//   S = 2 c^2 k^2 / h^2 + (b/4) kappa^2 k^2 / h^4 + 8 sigma1 k / h^2 < 1  (b = 64 + 4*kClampWeight = 72).
// tick() enforces S <= kStabilityLimit (evaluated at min(sampleRate, 44.1 kHz) for rate-invariant pitch ceiling)
// and linearly ramps coefficients per sample between ticks (convexity preserves S < 1).

#include "SurfaceGrid.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace drum::models {

// T is float in the Model. The checks also run it in double, to measure what float costs.
template <class T>
class FdtdSurface {
public:
    enum class Rim { Supported, Clamped, Free };

    struct Settings {
        double tensionHz = 140.0;  // the fundamental the tension alone gives a held drumhead
        double stiffness = 0.0;    // [0, 1]: kappa over kKappaMax
        double tuneRatio = 1.0;    // multiplies every Mode's frequency
        double loss = 2.0;         // sigma0, 1/s
        double highLoss = 0.05;    // sigma1, in radius^2 / s
        double tensionRise = 0.0;  // how far a hard Strike's energy lifts the fundamental's frequency squared
        Rim rim = Rim::Supported;
    };

    static constexpr double kReferenceRate = 44100.0;
    static constexpr double kStabilityLimit = 0.97;  // of 1: room for float rounding, and for H to bound the motion
    static constexpr double kLossLimit = 0.2;
    static constexpr double kClampWeight = 2.0;
    static constexpr double kBendingBound = 64.0 + 4.0 * kClampWeight;  // b
    static constexpr double kPoisson = 0.3;
    // Full stiffness takes 0.55 of the bound at 44.1 kHz: a free plate's lowest Mode at 25 Hz and its highest at 10 kHz.
    static constexpr double kStiffnessShare = 0.55;
    // About the energy of a full-velocity Strike on the default Model: where the tension has risen halfway.
    static constexpr double kReferenceEnergy = 8000.0;

    FdtdSurface()
    {
        for (std::size_t n = 0; n < std::size_t(kGridCells); ++n) {
            inside_[n] = T(grid_.inside[n]);
            heldDiagonal_[n] = T(-(grid_.neighbours[n] + grid_.rimTies[n]));
        }
        const auto moves = [this](std::size_t n) { return grid_.inside[n] != 0.0; };
        for (const GridSpan& row : grid_.innerRows)
            for (std::size_t n = std::size_t(row.begin); n < std::size_t(row.end); ++n) {
                twist_[n] = moves(n) && moves(n + 1) && moves(n + kRow) && moves(n + kRow + 1)
                                ? T(2.0 * (1.0 - kPoisson))
                                : T(0);
                if (!moves(n))
                    continue;
                const bool x = moves(n - 1) && moves(n + 1);
                const bool y = moves(n - kRow) && moves(n + kRow);
                // When only one axis has both neighbors, the free transverse curvature reduces stiffness by (1 - nu^2).
                const T freeAxis = T(1.0 - kPoisson * kPoisson);
                bendX_[n] = x ? (y ? T(1) : freeAxis) : T(0);
                bendY_[n] = y ? (x ? T(1) : freeAxis) : T(0);
                bendXY_[n] = x && y ? T(kPoisson) : T(0);
            }
    }

    void prepare(double sampleRate, double tickSeconds)
    {
        k_ = 1.0 / sampleRate;
        perSample_ = 1.0 / std::max(1.0, std::round(tickSeconds * sampleRate));
        boundK_ = 1.0 / std::min(sampleRate, kReferenceRate);
        smoothing_ = 1.0 - std::exp(-tickSeconds / 0.015);
        heldStep_ = std::exp(std::log(1.0 / kHeldFloor) * tickSeconds / 0.15);
        clampStep_ = std::exp(std::log(1.0 / kClampFloor) * tickSeconds / 0.08);
        riseSmoothing_ = 1.0 - std::exp(-tickSeconds / 0.003);
        settleShare_ = 1.0 - std::exp(-tickSeconds / 0.03);
        silence();
        snap();
    }

    void silence()
    {
        u_.fill(T(0));
        v_.fill(T(0));
        rise_ = 0.0;
    }

    void setTargets(const Settings& settings) { target_ = settings; }

    // Straight to the targets, for a surface at rest.
    void snap()
    {
        now_ = target_;
        held_ = target_.rim == Rim::Free ? 0.0 : 1.0;
        clamped_ = target_.rim == Rim::Clamped ? 1.0 : 0.0;
        updateRim();
        inForce_ = next_ = coefficients();
        ramping_ = false;
    }

    // One control step, every tickSeconds: moves the settings in force towards the targets, and the tension with the
    // energy. Returns the energy: H, without the loss's own small and negative term.
    double tick()
    {
        inForce_ = next_;  // where the line ends, without its rounding
        if (held_ == 0.0)
            settle();
        const double h = motionEnergy();
        const auto approach = [this](double& value, double to) {
            value += smoothing_ * (to - value);
            if (std::fabs(to - value) <= 1e-6 * std::fabs(to))
                value = to;
        };
        approach(now_.tensionHz, target_.tensionHz);
        approach(now_.stiffness, target_.stiffness);
        approach(now_.tuneRatio, target_.tuneRatio);
        approach(now_.loss, target_.loss);
        approach(now_.highLoss, target_.highLoss);
        approach(now_.tensionRise, target_.tensionRise);

        // The rim takes hold, and lets go, in even steps of its stiffness's logarithm: a millionth of it already shapes the
        // lowest Modes, so most of a linear ramp would come too late, and its start would be a blow.
        const double heldBefore = held_, clampedBefore = clamped_;
        glide(held_, target_.rim != Rim::Free, heldStep_, kHeldFloor);
        glide(clamped_, target_.rim == Rim::Clamped, clampStep_, kClampFloor);
        if (held_ != heldBefore || clamped_ != clampedBefore)
            updateRim();

        const double e = std::max(0.0, h) / kReferenceEnergy;
        rise_ += riseSmoothing_ * (now_.tensionRise * e / (1.0 + e) - rise_);
        next_ = coefficients();
        const auto slope = [this](T from, T to) { return T((double(to) - double(from)) * perSample_); };
        slope_ = {slope(inForce_.alpha, next_.alpha), slope(inForce_.beta, next_.beta), slope(inForce_.gamma, next_.gamma),
                  slope(inForce_.drag, next_.drag), slope(inForce_.gain, next_.gain)};
        ramping_ = next_ != inForce_;
        return h;
    }

    // A Strike's footprint before the first push(): with a free rim, the stand keeps the surface from flying off.
    void hold(GridField<float>& shape) const
    {
        if (held_ < 1.0)
            grid_.hold(shape, 1.0 - held_);
    }

    // Adds speed * shape to the surface's velocity, just before the next step().
    void push(const GridField<float>& shape, float speed)
    {
        T* __restrict v = v_.data();
        const float* __restrict to = shape.data();
        const T amount = T(speed);
        forNodes(grid_.innerRows, [=](std::ptrdiff_t n) { v[n] += amount * T(to[n]); });
    }

    // One sample. `att` is the Choke's factor on the whole state: in a linear scheme that is exactly extra damping, and it
    // scales H by att^2.
    void step(float att)
    {
        if (ramping_)
            inForce_.advance(slope_);
        const T a = T(att), drag = inForce_.drag, gain = inForce_.gain;
        T* __restrict u = u_.data();
        T* __restrict v = v_.data();
        const T* __restrict inside = inside_.data();
        const auto move = [=](std::ptrdiff_t n, T force) {
            const T speed = a * inside[n] * (v[n] + (gain * force - drag * v[n]));
            v[n] = speed;
            u[n] = a * u[n] + speed;
        };
        applyForces(inForce_.alpha, inForce_.gamma, inForce_.beta, move);
    }

    // The surface's velocity at a point.
    float read(const Taps& taps) const { return taps.read(v_); }
    const SurfaceGrid& grid() const { return grid_; }

    // H, but for its last term.
    double motionEnergy()
    {
        const T* u = u_.data();
        const T* v = v_.data();
        T* f = force_.data();
        applyForces(inForce_.alpha, T(0), inForce_.beta, [=](std::ptrdiff_t n, T force) { f[n] = force; });  // -k A u[n]
        // u[n-1] is u[n] - v.
        return 0.5 * sumNodes<T>(grid_.innerRows, [=](std::ptrdiff_t n) { return v[n] * v[n] - (u[n] - v[n]) * f[n]; });
    }

    // H: see above.
    double energy()
    {
        const double motion = motionEnergy();
        const T* v = v_.data();
        T* f = force_.data();
        applyForces(T(0), inForce_.gamma, T(0), [=](std::ptrdiff_t n, T force) { f[n] = force; });  // -2 sigma1 k T v
        return motion + 0.25 * sumNodes<T>(grid_.innerRows, [=](std::ptrdiff_t n) { return v[n] * f[n]; });
    }

    // S as the coefficients in force give it at this rate: under kStabilityLimit, always.
    double stability() const
    {
        return 2.0 * double(inForce_.alpha) + 0.25 * kBendingBound * double(inForce_.beta) + 4.0 * double(inForce_.gamma);
    }

private:
    static constexpr int kRow = kGridStride;
    static constexpr double kHeldFloor = 1e-6;
    static constexpr double kClampFloor = 1e-3;

    static void glide(double& value, bool up, double ratio, double floor)
    {
        if (up)
            value = std::min(1.0, std::max(value, floor) * ratio);
        else
            value = value / ratio < floor ? 0.0 : value / ratio;
    }

    static T laplacian(const T* z, const T* diagonal, std::ptrdiff_t n)
    {
        return (z[n - 1] + z[n + 1]) + (z[n - kRow] + z[n + kRow]) + diagonal[n] * z[n];
    }

    // Calls take(n, force) for every node, force being -(alpha T + beta B) u - gamma T v there, in grid units (u is the
    // displacement over k). take() may move node n's own u and v: by then everything has been read into the stresses.
    template <class Take>
    void applyForces(T alpha, T gamma, T beta, Take take)
    {
        const T* __restrict u = u_.data();
        const T* __restrict v = v_.data();
        T* __restrict z = work_.data();
        const T* __restrict curve = curveWeight_.data();
        const T* __restrict heldDiagonal = heldDiagonal_.data();

        // A held rim: tension, loss and bending are all Laplacians, so the force is the Laplacian of one sum.
        if (held_ == 1.0) {
            forNodes(grid_.outerRows, [=](std::ptrdiff_t n) {
                z[n] = alpha * u[n] + gamma * v[n] - beta * curve[n] * laplacian(u, heldDiagonal, n);
            });
            forNodes(grid_.innerRows, [=](std::ptrdiff_t n) { take(n, laplacian(z, heldDiagonal, n)); });
            return;
        }

        // A free rim: the plate's bending and twisting moments, and the tension beside them.
        const T* __restrict diagonal = looseDiagonal_.data();
        const T* __restrict bx = bendX_.data();
        const T* __restrict by = bendY_.data();
        const T* __restrict bxy = bendXY_.data();
        const T* __restrict twist = twist_.data();
        T* __restrict mx = momentX_.data();
        T* __restrict my = momentY_.data();
        T* __restrict mt = momentT_.data();
        const T loose = beta * T(1.0 - held_);
        forNodes(grid_.innerRows, [=](std::ptrdiff_t n) {
            const T twice = u[n] + u[n];
            const T xx = loose * (u[n - 1] + u[n + 1] - twice), yy = loose * (u[n - kRow] + u[n + kRow] - twice);
            z[n] = alpha * u[n] + gamma * v[n];
            mx[n] = bx[n] * xx + bxy[n] * yy;
            my[n] = by[n] * yy + bxy[n] * xx;
            mt[n] = loose * twist[n] * ((u[n + kRow + 1] - u[n + kRow]) - (u[n + 1] - u[n]));
        });
        const auto force = [=](std::ptrdiff_t n) {
            const T bending = (mx[n - 1] + mx[n + 1]) + (my[n - kRow] + my[n + kRow]) - T(2) * (mx[n] + my[n]);
            const T twisting = (mt[n] - mt[n - 1]) - (mt[n - kRow] - mt[n - kRow - 1]);
            return laplacian(z, diagonal, n) - (bending + twisting);
        };
        if (held_ == 0.0) {
            forNodes(grid_.innerRows, [=](std::ptrdiff_t n) { take(n, force(n)); });
            return;
        }

        // On its way between the two: the held rim's bending as well, by its share.
        T* __restrict m = momentHeld_.data();
        const T share = beta * T(held_);
        forNodes(grid_.outerRows, [=](std::ptrdiff_t n) { m[n] = share * curve[n] * laplacian(u, heldDiagonal, n); });
        forNodes(grid_.innerRows, [=](std::ptrdiff_t n) { take(n, force(n) - laplacian(m, heldDiagonal, n)); });
    }

    void updateRim()
    {
        for (std::size_t n = 0; n < std::size_t(kGridCells); ++n) {
            looseDiagonal_[n] = T(-(grid_.neighbours[n] + held_ * grid_.rimTies[n]));
            curveWeight_[n] = grid_.inside[n] != 0.0 ? T(1) : T(kClampWeight * clamped_);
        }
        work_.fill(T(0));  // a loose rim's tension reads still nodes that only a held one writes
    }

    struct Coefficients {
        T alpha{}, beta{}, gamma{}, drag{}, gain{};

        bool operator==(const Coefficients&) const = default;
        void advance(const Coefficients& by)
        {
            alpha += by.alpha;
            beta += by.beta;
            gamma += by.gamma;
            drag += by.drag;
            gain += by.gain;
        }
    };

    // As the settings of now ask, within the bound.
    Coefficients coefficients() const
    {
        constexpr double h2 = kSpacing * kSpacing;
        constexpr double root2 = kFundamentalRoot * kFundamentalRoot;
        const double bound2 = boundK_ * boundK_ / h2;  // S / (2 c^2)
        // Everything the bound holds, at the bound's rate.
        const double sigma1 = std::min(now_.highLoss, kLossLimit * h2 / (8.0 * boundK_));
        const double room = kStabilityLimit - 8.0 * sigma1 * boundK_ / h2;
        const double fundamental = 2.0 * std::numbers::pi * now_.tensionHz * now_.tuneRatio;
        double c2 = fundamental * fundamental / root2;
        const double full = 4.0 * kStiffnessShare / kBendingBound * h2 * h2 * kReferenceRate * kReferenceRate;
        double kappa2 = full * std::pow(now_.stiffness * now_.tuneRatio, 2.0);
        const double asked = 2.0 * c2 * bound2 + 0.25 * kBendingBound * kappa2 * bound2 / h2;
        if (asked > room) {
            c2 *= room / asked;
            kappa2 *= room / asked;
        }
        // The energy's extra tension lifts the fundamental alike whether tension or stiffness makes it.
        const double left = std::max(0.0, (room - asked) / (2.0 * bound2));
        c2 += std::min(left, rise_ * (c2 + kappa2 * root2));

        const double s = now_.loss * k_;
        return {.alpha = T(c2 * k_ * k_ / h2),
                .beta = T(kappa2 * k_ * k_ / (h2 * h2)),
                .gamma = T(2.0 * sigma1 * k_ / h2),
                .drag = T(2.0 * s / (1.0 + s)),  // 1 - (1 - s) / (1 + s), which float couldn't hold: s is about 1e-5
                .gain = T(1.0 / (1.0 + s))};
    }

    // With a free rim nothing brings the surface as a whole back, and nothing depends on where it is. So whatever drift a
    // rim that just let go left behind is taken away, bit by bit; that can only lower H.
    void settle()
    {
        double u = 0.0, v = 0.0;
        for (std::size_t n = 0; n < std::size_t(kGridCells); ++n) {
            u += double(u_[n]);
            v += double(v_[n]);
        }
        const T du = T(settleShare_ * u / grid_.nodes), dv = T(settleShare_ * v / grid_.nodes);
        for (std::size_t n = 0; n < std::size_t(kGridCells); ++n) {
            u_[n] -= du * inside_[n];
            v_[n] -= dv * inside_[n];
        }
    }

    const SurfaceGrid grid_;
    alignas(64) GridField<T> u_{};  // displacement over k
    alignas(64) GridField<T> v_{};  // velocity, half a sample back
    alignas(64) GridField<T> force_{};
    alignas(64) GridField<T> work_{};
    alignas(64) GridField<T> momentX_{}, momentY_{}, momentT_{}, momentHeld_{};
    alignas(64) GridField<T> inside_{}, heldDiagonal_{}, looseDiagonal_{}, curveWeight_{};
    alignas(64) GridField<T> bendX_{}, bendY_{}, bendXY_{}, twist_{};

    double k_ = 0.0;       // the sample period
    double boundK_ = 0.0;  // the one S is counted at
    double smoothing_ = 1.0, heldStep_ = 2.0, clampStep_ = 2.0, riseSmoothing_ = 1.0, settleShare_ = 0.0;
    Settings target_{}, now_{};
    double held_ = 1.0;     // 1: the rim is tied. 0: free
    double clamped_ = 0.0;  // 1: it can't tilt either
    double rise_ = 0.0;     // the energy's lift of the fundamental's frequency squared
    Coefficients inForce_{}, next_{}, slope_{};  // now, at the next tick(), and the way there per sample
    double perSample_ = 1.0;                     // one over the samples from tick() to tick()
    bool ramping_ = false;
};

} // namespace drum::models
