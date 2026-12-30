#pragma once

// Shared DrumModel wrapper for 2D grid solvers (FdtdSurface, WaveguideMesh): Gaussian Strike pulses,
// ChokeRamp, 25 Hz output HPF, crossfaded pickup movement, fixed-rate control ticks, and silence sleep.

#include "DrumModel.h"
#include "Excitation.h"
#include "ModalCymbal.h"
#include "ScopedFlushDenormals.h"
#include "StrikeForce.h"
#include "SurfaceGrid.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>

namespace drum::models {

struct StrikeSpec {
    double radius = 0.0;          // 0 center, 1 rim
    double width = 0.1;           // of the footprint, in radii
    double contactSeconds = 1e-3;
    double momentum = 1.0;        // the speed the whole surface would move at, had it nothing to hold it
};

struct PickupSpec {
    double radius = 0.5;
    double second = 0.0;  // share of a second pickup, at the same radius elsewhere
};

template <class Setup>
class SurfaceModel final : public DrumModel {
public:
    void prepare(double sampleRate, int maxBlockSize) override
    {
        prepared_ = false;
        if (sampleRate <= 0.0 || !std::isfinite(sampleRate) || maxBlockSize <= 0)
            return;
        sampleRate_ = sampleRate;
        maxBlockSize_ = maxBlockSize;
        tickSamples_ = std::max(8, int(std::lround(sampleRate / 1500.0)));
        const double tickSeconds = tickSamples_ / sampleRate;
        smoothing_ = 1.0 - std::exp(-tickSeconds / 0.010);
        Setup::specs();  // built here, not on the audio thread
        solver_.prepare(sampleRate, tickSeconds);
        choke_.prepare(sampleRate);
        highPass_ = excitation::Biquad::highPass(25.0, sampleRate);
        prepared_ = true;
        reset();
    }

    void reset() override
    {
        for (Contact& contact : contacts_)
            contact.pulse.stop();
        choke_.reset();
        ticksLeft_ = 0;  // the first sample is a control step
        fresh_ = true;   // the first block's settings hold at once
        rest();
    }

    void render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params) override
    {
        if (numSamples <= 0)
            return;
        if (!prepared_ || numSamples > maxBlockSize_) {
            std::fill_n(out, numSamples, 0.0f);  // unprepared, or over the prepared maximum
            return;
        }
        ScopedFlushDenormals flushDenormals;
        solver_.setTargets(Setup::settings(params));
        pickupTarget_ = Setup::pickup(params);
        if (fresh_) {
            fresh_ = false;
            snap();
        }

        std::size_t next = 0;
        int pos = 0;
        while (pos < numSamples) {
            if (ticksLeft_ == 0) {
                tick();
                ticksLeft_ = tickSamples_;
            }
            // An offset outside the block is clamped into it, and an event listed out of order applies at the current sample.
            while (next < events.size() && std::clamp(events[next].sampleOffset, 0, numSamples - 1) <= pos)
                applyEvent(events[next++], params);
            int end = std::min(numSamples, pos + ticksLeft_);
            if (next < events.size())
                end = std::min(end, std::max(std::clamp(events[next].sampleOffset, 0, numSamples - 1), pos + 1));
            if (idle_)
                std::fill(out + pos, out + end, 0.0f);
            else
                renderSpan(out + pos, end - pos);
            ticksLeft_ -= end - pos;
            pos = end;
        }
    }

    std::span<const ParamSpec> paramSpecs() const override { return Setup::specs(); }
    double lastGpuTimeSeconds() const override { return 0.0; }
    bool isIdle() const override { return idle_; }

private:
    static constexpr std::size_t kPulses = 8;
    // Off the grid's axes, and not opposite each other, so that no family of Modes is left out.
    static constexpr double kStrikeAngle = 0.35;
    static constexpr double kPickupAngle = 2.3;
    static constexpr double kSecondAngle = -1.2;
    // Under this energy nothing on the disc moves faster than 1e-6 / kLevel (the solvers' H is at least 0.015 v^2 for
    // every node).
    static constexpr double kSilentEnergy = 0.015 * 1e-12 / (Setup::kLevel * Setup::kLevel);

    struct Contact {
        ForcePulse pulse;
        GridField<float> shape{};
    };
    struct Pickup {
        double radius = -1.0, second = -1.0;
        Taps a{}, b{};
        float gainA = 0.0f, gainB = 0.0f;

        void place(const PickupSpec& at)
        {
            if (at.radius == radius && at.second == second)
                return;
            radius = at.radius;
            second = at.second;
            a = Taps::at(radius, kPickupAngle);
            b = Taps::at(radius, kSecondAngle);
            const double norm = Setup::kLevel / std::hypot(1.0, second);
            gainA = float(norm);
            gainB = float(norm * second);
        }
        float read(const typename Setup::Solver& solver) const
        {
            const float first = gainA * solver.read(a);
            return gainB != 0.0f ? first + gainB * solver.read(b) : first;
        }
    };

    void rest()
    {
        solver_.silence();
        highPass_.z1 = highPass_.z2 = 0.0;
        idle_ = true;
    }

    void snap()
    {
        solver_.snap();
        pickupNow_ = pickupBetween_ = pickupTarget_;
        from_.place(pickupNow_);
        to_.place(pickupNow_);
        moving_ = false;
    }

    void tick()
    {
        if (idle_) {
            snap();
            return;
        }
        const double energy = solver_.tick();
        const bool pushed = std::any_of(contacts_.begin(), contacts_.end(), [](const Contact& c) { return c.pulse.active(); });
        if (!pushed && energy < kSilentEnergy && std::fabs(highPass_.z1) + std::fabs(highPass_.z2) < 1e-6) {
            rest();
            snap();
            return;
        }
        from_ = to_;
        // Two poles, so that it also sets off gently.
        const auto approach = [this](double& value, double& between, double to) {
            between += smoothing_ * (to - between);
            value += smoothing_ * (between - value);
            if (std::fabs(to - value) + std::fabs(to - between) < 1e-5)
                value = between = to;
        };
        approach(pickupNow_.radius, pickupBetween_.radius, pickupTarget_.radius);
        approach(pickupNow_.second, pickupBetween_.second, pickupTarget_.second);
        to_.place(pickupNow_);
        moving_ = from_.radius != to_.radius || from_.second != to_.second;
    }

    void applyEvent(const ModelEvent& event, const ModelParams& params)
    {
        if (event.type == ModelEventType::Choke) {
            choke_.start();
            return;
        }
        if (event.type != ModelEventType::Strike)
            return;  // Control, Release, or a type added later: not for this Model
        choke_.end();
        const StrikeSpec spec = Setup::strike(event, params);
        if (!(spec.momentum > 0.0))
            return;
        if (idle_) {  // nothing glides from here, and the control steps start over
            snap();
            ticksLeft_ = tickSamples_;
        }
        // A free contact, or else the one that is nearest its end.
        Contact& contact = *std::min_element(contacts_.begin(), contacts_.end(), [](const Contact& a, const Contact& b) {
            return a.pulse.remaining() < b.pulse.remaining();
        });
        contact.pulse.start(spec.contactSeconds, sampleRate_, spec.momentum);
        solver_.grid().footprint(std::min(spec.radius, 0.95), kStrikeAngle, spec.width, contact.shape);
        solver_.hold(contact.shape);
        idle_ = false;
    }

    void renderSpan(float* out, int length)
    {
        for (int n = 0; n < length; ++n) {
            for (Contact& contact : contacts_)
                if (contact.pulse.active())
                    solver_.push(contact.shape, contact.pulse.next());
            solver_.step(choke_.next());
            float y = to_.read(solver_);
            if (moving_) {
                const float old = from_.read(solver_);
                y = old + (y - old) * (float(tickSamples_ - ticksLeft_ + n + 1) / float(tickSamples_));
            }
            out[n] = float(highPass_.process(double(y)));
        }
    }

    typename Setup::Solver solver_;
    std::array<Contact, kPulses> contacts_{};
    cymbal::ChokeRamp choke_;
    excitation::Biquad highPass_;
    Pickup from_{}, to_{};
    PickupSpec pickupNow_{}, pickupBetween_{}, pickupTarget_{};
    double sampleRate_ = 0.0;
    double smoothing_ = 1.0;
    int maxBlockSize_ = 0;
    int tickSamples_ = 32;
    int ticksLeft_ = 0;
    bool prepared_ = false;
    bool fresh_ = true;
    bool moving_ = false;
    bool idle_ = true;
};

} // namespace drum::models
