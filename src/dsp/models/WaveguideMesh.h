#pragma once

// Power-normalized 2D rectilinear digital waveguide mesh on a circular disc (Van Duyne & Smith, ICMC 1993;
// Bilbao 2001). Per-junction self-loops (Y = 4 + Ys, (ck/h)^2 = 2/Y) tune pitch without resizing the 32x32 grid.
// Rim lines split into held/free branches for lossless intermediate reflection r in [-1, +1] plus dashpot damping.
// Passivity: power-normalized Householder scattering out = (2qq' - I)in is norm-preserving even under time-varying
// admittances; rim returns <= 1, uniform loss <= 1, and Laplacian lowpass e <= 1/8 keep eigenvalues in [-1, 1].

#include "SurfaceGrid.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

namespace drum::models {

// T is float in the Model. The checks also run it in double.
template <class T>
class WaveguideMesh {
public:
    struct Settings {
        double pitchHz = 120.0;     // the fundamental with a held rim
        double tuneRatio = 1.0;
        double loss = 2.0;          // 1/s, the same for every Mode
        double highLoss = 0.05;     // in radius^2 / s, times a Mode's (2 pi f / c)^2: FdtdSurface's sigma1
        double reflection = -1.0;   // -1 held, +1 free
        double rimDamping = 0.0;    // [0, 1]: 0 none, 1 swallows what arrives
    };

    static constexpr double kReferenceRate = 44100.0;

    WaveguideMesh()
    {
        for (std::size_t n = 0; n < std::size_t(kGridCells); ++n)
            neighbours_[n] = T(grid_.neighbours[n]);
        for (int node : grid_.rimNodes)
            rim_.push_back({std::size_t(node), 0.5 * grid_.rimTies[std::size_t(node)], T(0), T(0), T(0), T(0), T(0), T(0)});
        // The waves sent to where no junction is. They never come back: the lines to the rim carry what would.
        for (std::size_t n = 0; n < std::size_t(kGridCells); ++n) {
            if (grid_.inside[n] == 0.0)
                continue;
            if (grid_.inside[n - 1] == 0.0)
                strays_.push_back({kFromEast, n - 1});
            if (grid_.inside[n + 1] == 0.0)
                strays_.push_back({kFromWest, n + 1});
            if (grid_.inside[n - kRow] == 0.0)
                strays_.push_back({kFromSouth, n - kRow});
            if (grid_.inside[n + kRow] == 0.0)
                strays_.push_back({kFromNorth, n + kRow});
        }
    }

    void prepare(double sampleRate, double tickSeconds)
    {
        k_ = 1.0 / sampleRate;
        boundK_ = 1.0 / std::min(sampleRate, kReferenceRate);
        smoothing_ = 1.0 - std::exp(-tickSeconds / 0.015);
        silence();
        snap();
    }

    void silence()
    {
        for (auto& set : waves_)
            for (auto& direction : set)
                direction.fill(T(0));
        loop_.fill(T(0));
        velocity_.fill(T(0));
        force_.fill(T(0));
        pushed_ = false;
        for (RimLine& line : rim_)
            line.held = line.free = T(0);
    }

    void setTargets(const Settings& settings) { target_ = settings; }

    void snap()
    {
        now_ = target_;
        updateCoefficients();
    }

    // One control step: moves the settings in force towards the targets. Returns the energy.
    double tick()
    {
        const Settings before = now_;
        const auto approach = [this](double& value, double to) {
            value += smoothing_ * (to - value);
            if (std::fabs(to - value) <= 1e-6 * std::fabs(to) + 1e-9)
                value = to;
        };
        approach(now_.pitchHz, target_.pitchHz);
        approach(now_.tuneRatio, target_.tuneRatio);
        approach(now_.loss, target_.loss);
        approach(now_.highLoss, target_.highLoss);
        approach(now_.reflection, target_.reflection);
        approach(now_.rimDamping, target_.rimDamping);
        if (now_.pitchHz != before.pitchHz || now_.tuneRatio != before.tuneRatio || now_.loss != before.loss ||
            now_.highLoss != before.highLoss || now_.reflection != before.reflection || now_.rimDamping != before.rimDamping)
            updateCoefficients();
        return energy();
    }

    // With a free rim, the stand keeps the surface from flying off.
    void hold(GridField<float>& shape) const
    {
        if (now_.reflection > -1.0)
            grid_.hold(shape, std::clamp(0.5 + 0.5 * now_.reflection, 0.0, 1.0));
    }

    // A force at the next step() that alone would add speed * shape to the surface's velocity. (A junction takes it up over
    // two samples, half in each.)
    void push(const GridField<float>& shape, float speed)
    {
        T* __restrict force = force_.data();
        const float* __restrict to = shape.data();
        const T amount = T(0.5 * double(speed) / rootY_);
        forNodes(grid_.innerRows, [=](std::ptrdiff_t n) { force[n] += amount * T(to[n]); });
        pushed_ = true;
    }

    // One sample. `att` is the Choke's factor on every wave.
    void step(float att)
    {
        const auto& in = waves_[side_];
        auto& out = waves_[1 - side_];
        const T* __restrict east = in[kFromEast].data();
        const T* __restrict west = in[kFromWest].data();
        const T* __restrict north = in[kFromNorth].data();
        const T* __restrict south = in[kFromSouth].data();
        const T* __restrict neighbours = neighbours_.data();
        const T* __restrict loopRoot = loopRoot_.data();
        const T* __restrict force = force_.data();
        T* __restrict loop = loop_.data();
        T* __restrict rimSum = rimSum_.data();
        T* __restrict sum = sum_.data();
        T* __restrict velocity = velocity_.data();

        // Each junction's velocity from what arrives, over sqrt(Y).
        for (const RimLine& line : rim_)
            rimSum[line.node] = line.heldRoot * line.held + line.freeRoot * line.free;
        const T share = twoOverY_;
        forNodes(grid_.innerRows, [=](std::ptrdiff_t n) {
            sum[n] = share * ((east[n] + west[n]) + (north[n] + south[n]) + (loopRoot[n] * loop[n] + rimSum[n])) + force[n];
        });

        // The low-pass, then what goes out along each line. A wave going west arrives at the western neighbour from the east.
        const T* __restrict soften = lowPass_.data();
        const T a = T(att) * loss_;
        T* __restrict toWest = out[kFromEast].data();
        T* __restrict toEast = out[kFromWest].data();
        T* __restrict toNorth = out[kFromSouth].data();
        T* __restrict toSouth = out[kFromNorth].data();
        forNodes(grid_.innerRows, [=](std::ptrdiff_t n) {
            const T v =
                sum[n] + soften[n] * ((sum[n - 1] + sum[n + 1]) + (sum[n - kRow] + sum[n + kRow]) - neighbours[n] * sum[n]);
            velocity[n] = v;
            toWest[n - 1] = a * (v - west[n]);
            toEast[n + 1] = a * (v - east[n]);
            toNorth[n - kRow] = a * (v - north[n]);
            toSouth[n + kRow] = a * (v - south[n]);
            loop[n] = a * (loopRoot[n] * v - loop[n]);
        });
        for (RimLine& line : rim_) {
            const T v = velocity[line.node];
            line.held = a * line.heldReturn * (line.heldRoot * v - line.held);
            line.free = a * line.freeReturn * (line.freeRoot * v - line.free);
        }
        for (const Stray& stray : strays_)
            out[stray.direction][stray.node] = T(0);
        side_ = 1 - side_;
        if (pushed_) {
            force_.fill(T(0));
            pushed_ = false;
        }
    }

    // The surface's velocity at a point.
    float read(const Taps& taps) const { return float(rootY_) * taps.read(velocity_); }
    const SurfaceGrid& grid() const { return grid_; }

    // The sum of the squares of every wave there is: what cannot grow. Scaled to 1/2 v^2 for each node moving at v.
    double energy() const
    {
        double sum = 0.0;
        for (const auto& direction : waves_[side_]) {
            const T* w = direction.data();
            sum += sumNodes<T>(grid_.innerRows, [=](std::ptrdiff_t n) { return w[n] * w[n]; });
        }
        const T* s = loop_.data();
        sum += sumNodes<T>(grid_.innerRows, [=](std::ptrdiff_t n) { return s[n] * s[n]; });
        for (const RimLine& line : rim_)
            sum += double(line.held * line.held + line.free * line.free);
        return 2.0 * sum;
    }

private:
    static constexpr std::size_t kRow = std::size_t(kGridStride);
    enum Direction : std::size_t { kFromEast, kFromWest, kFromNorth, kFromSouth };

    // The lines from one junction to the rim, as one: its two halves' admittance roots, waves and end reflections.
    struct RimLine {
        std::size_t node;
        double admittance;
        T heldRoot, freeRoot;
        T held, free;
        T heldReturn, freeReturn;
    };
    struct Stray {
        std::size_t direction, node;
    };

    void updateCoefficients()
    {
        const double c = 2.0 * std::numbers::pi * now_.pitchHz * now_.tuneRatio / kFundamentalRoot;
        // Y = 4 is a mesh without self-loops: the fastest there is.
        const double courant = std::min(c, std::sqrt(0.5) * kSpacing / boundK_) * k_ / kSpacing;
        const double y = std::max(4.0, 2.0 / (courant * courant));
        double most = 0.0;  // the largest total admittance once the roots are rounded
        for (const GridSpan& row : grid_.innerRows)
            for (std::size_t n = std::size_t(row.begin); n < std::size_t(row.end); ++n) {
                loopRoot_[n] =
                    T(grid_.inside[n] * std::sqrt(std::max(0.0, y - grid_.neighbours[n] - 0.5 * grid_.rimTies[n])));
                if (grid_.rimTies[n] == 0.0)
                    most = std::max(most, grid_.neighbours[n] + double(loopRoot_[n]) * double(loopRoot_[n]));
            }

        const double held = std::clamp(0.5 - 0.5 * now_.reflection, 0.0, 1.0);
        const double damping = std::clamp(now_.rimDamping, 0.0, 1.0);
        for (RimLine& line : rim_) {
            line.heldRoot = T(std::sqrt(line.admittance * held));
            line.freeRoot = T(std::sqrt(line.admittance * (1.0 - held)));
            most = std::max(most, grid_.neighbours[line.node] + double(loopRoot_[line.node]) * double(loopRoot_[line.node]) +
                                      double(line.heldRoot) * double(line.heldRoot) +
                                      double(line.freeRoot) * double(line.freeRoot));
            // The dashpots. The line's impedance is Yr rho c^2 k, the membrane's own, over one spacing, rho c h: their
            // ratio is Yr times the Courant number. A held rim gives way through a dashpot of that over the damping, a
            // free one drags on a dashpot of that times the damping. Both per second, not per sample.
            const double match = line.admittance * courant;
            line.heldReturn = T(-(1.0 - damping * match) / (1.0 + damping * match));
            line.freeReturn = T((match - damping) / (match + damping));
        }
        // Rounded so that no junction gives back more than it got: q would be longer than 1, by parts in 10^8 a sample, which
        // at 192 kHz adds up to a ring that grows when nothing else damps it.
        rootY_ = std::sqrt(y);
        twoOverY_ = T(2.0 / most);
        while (double(twoOverY_) * most > 2.0)
            twoOverY_ = std::nextafter(twoOverY_, T(0));
        loss_ = T(std::exp(-now_.loss * k_));
        // Nothing at the still nodes: they neighbour junctions that move, and must not send a wave of their own.
        const double e = std::min(0.125, now_.highLoss * k_ / (kSpacing * kSpacing));
        for (std::size_t n = 0; n < std::size_t(kGridCells); ++n)
            lowPass_[n] = T(e * grid_.inside[n]);
    }

    const SurfaceGrid grid_;
    std::vector<RimLine> rim_;
    std::vector<Stray> strays_;
    alignas(64) std::array<std::array<GridField<T>, 4>, 2> waves_{};  // by where they come from: arriving, and next sample's
    std::size_t side_ = 0;  // which of the two is arriving
    alignas(64) GridField<T> loop_{};
    alignas(64) GridField<T> sum_{}, velocity_{}, force_{}, rimSum_{};
    alignas(64) GridField<T> loopRoot_{}, neighbours_{}, lowPass_{};
    bool pushed_ = false;

    double k_ = 0.0;       // the sample period
    double boundK_ = 0.0;  // the one the pitch's cap is worked out at
    double smoothing_ = 1.0;
    Settings target_{}, now_{};
    double rootY_ = 2.0;  // a junction's velocity is this times what velocity_ holds
    T twoOverY_{}, loss_{};
};

} // namespace drum::models
