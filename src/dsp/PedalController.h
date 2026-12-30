#pragma once

// Hi-hat pedal tracker and virtual-pedal state machine (allocation-free).
// Internally uses depression u in [0, 1] (0 = wide open, kContact = rims touch, 1 = pressed hard),
// the inverse of ModelEvent PedalPosition openness. Both physical CC4 and note-driven gestures drive
// the same critically damped PedalObserver target.

#include "DrumModel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace drum::hihat {

// Critically damped 2nd-order follower (exact per-sample discretization; zero overshoot, sample-rate invariant).
class PedalObserver {
public:
    static constexpr double kTauSeconds = 0.002;  // research 07, section 2.2: 3 ms of lag, and 1-LSB jitter stays quiet

    void prepare(double sampleRate)
    {
        const double dt = 1.0 / sampleRate, w = 1.0 / kTauSeconds;
        decay_ = std::exp(-w * dt);
        w_ = w;
        dt_ = dt;
    }
    void snap(double u)
    {
        u_ = u;
        speed_ = 0.0;
    }
    void step(double target)
    {
        const double error = u_ - target;
        const double slope = speed_ + w_ * error;
        u_ = target + decay_ * (error + slope * dt_);
        speed_ = decay_ * (speed_ - w_ * slope * dt_);
    }
    double position() const { return u_; }
    double speed() const { return speed_; }  // 1/s, positive when closing

private:
    double u_ = 0.0, speed_ = 0.0;
    double decay_ = 0.0, w_ = 0.0, dt_ = 0.0;
};

// Virtual pedal state machine + physical CC4 pedal tracking with single-clap lockout.
// Until a non-negative PedalPosition arrives, Closed/Open/PedalChick/PedalSplash notes move the pedal;
// once a physical pedal is attached, foot notes are ignored so hardware/loop CC4+note pairs don't double-trigger.
// A negative PedalPosition detaches the physical pedal.
class PedalController {
public:
    static constexpr double kContact = 0.71;    // where Roland's CC4 meets the rim (90 / 127)
    static constexpr double kNoteClosed = 0.80;  // how far a Closed note presses
    static constexpr double kRestingFoot =
        0.92;  // where a real or a loop's pedal rests when closed (PedalPosition 0.08)
    static constexpr double kChickPress = 0.96;   // a stamp, as far down as render_hihat_v2.cpp's barks go
    static constexpr double kSplashPress = 0.73;  // the rims only just meet, and part again
    static constexpr double kGapMm = 12.0;       // the rims' distance when wide open
    static constexpr double kGapCurve = 1.35;    // widens the pedal's travel in the last few millimetres

    struct Sample {
        float gapMm = 0.0f;      // between the rims; 0 once they touch
        float closingMmPerS = 0.0f;
        float pressure = 0.0f;   // 0 at first contact to 1 at full press
        float chick = 0.0f;      // above 0 at the one sample the cymbals clap together: how hard, 1 a hard stamp
    };

    void prepare(double sampleRate)
    {
        sampleRate_ = sampleRate;
        observer_.prepare(sampleRate);
        reset();
    }

    // The hat starts closed, as a player's foot rests, with no real pedal heard from.
    void reset()
    {
        physical_ = false;
        rest(kNoteClosed);
    }

    bool physical() const { return physical_; }
    double position() const { return observer_.position(); }
    // Where the pedal is going: position() follows some milliseconds behind it. A Strike goes by this, since a loop or
    // a note moves the pedal at the very sample it strikes.
    double heading() const { return count_ > 0 ? queue_[std::size_t(count_ - 1)].to : target_; }
    // True when the pedal stands still: next() then keeps giving the same sample.
    bool settled() const { return settled_; }

    // A PedalPosition Control: 0 = tight closed, 1 = wide open, below 0 = no pedal any more.
    void control(float openness)
    {
        if (!std::isfinite(openness))
            return;
        physical_ = openness >= 0.0f;
        if (!physical_)
            return;
        count_ = 0;
        owed_ = 0.0;
        noteSpeed_ = 0.0;
        target_ = 1.0 - std::clamp(double(openness), 0.0, 1.0);
        settled_ = false;
    }

    enum class Note {
        None,
        Struck,
        Foot
    };  // what a note is to the Model: nothing, a stick's Strike, or only the foot's

    // A Strike event's articulation, at its velocity. `silent`: nothing is ringing, so the pedal may take its new place
    // at once instead of travelling there under the Strike.
    Note note(Articulation articulation, float velocity, bool silent)
    {
        const double v = std::clamp(double(velocity), 0.0, 1.0);
        switch (articulation) {
        case Articulation::PedalChick:
            if (physical_)
                return Note::None;
            if (lockout_ > 0)
                return Note::Foot;  // they have just clapped
            if (armed_ && heading() > kContact) {
                owed_ = stampSpeed(v);  // they are about to: this note only makes sure of it
                return Note::Foot;
            }
            stamp(kChickPress, v);
            return Note::Foot;
        case Articulation::PedalSplash:
            if (physical_)
                return Note::None;
            stamp(kSplashPress, v);
            owed_ = stampSpeed(v);  // the ramp ends at the rims, where the pedal would already be slowing
            hold(0.008);
            ramp(0.0, 0.020);
            return Note::Foot;
        case Articulation::Default:
        case Articulation::Closed:
            if (!physical_) {
                if (silent)
                    rest(kNoteClosed);
                else if (heading() != kNoteClosed) {
                    // Quickly, for the Strike is a closed one already, but no harder than the note.
                    press(kNoteClosed, 0.025 - 0.017 * v);
                    noteSpeed_ = stampSpeed(v);
                }
            }
            return Note::Struck;
        case Articulation::Open:
            if (!physical_) {
                if (silent)
                    rest(0.0);
                else if (heading() != 0.0)
                    press(0.0, 0.0);
            }
            return Note::Struck;
        default:
            return Note::Struck;  // a place on the cymbal: the pedal stays where it is
        }
    }

    const Sample& last() const { return sample_; }

    Sample next()
    {
        if (settled_)
            return sample_;
        if (count_ > 0)
            follow();
        observer_.step(target_);
        const double u = observer_.position();
        const double speed = std::min(observer_.speed(), footSpeed(u));
        if (count_ == 0 && std::fabs(u - target_) < 1e-6 && std::fabs(speed) < 1e-3) {
            observer_.snap(target_);
            from_ = target_;
            settled_ = true;
        }
        if (lockout_ > 0)
            --lockout_;
        if (u <= kContact - kRearm)
            armed_ = true;
        sample_ = at(u, speed);
        Sample now = sample_;
        const double clap = std::max(speed, owed_);
        if (armed_ && lockout_ == 0 && u >= kContact && clap >= kChickSpeed) {
            now.chick = float(std::clamp((clap - kChickSpeed) / (kStampSpeed - kChickSpeed), 0.15, 1.0));
            armed_ = false;
            owed_ = 0.0;
            lockout_ = int(std::lround(kLockoutSeconds * sampleRate_));
        }
        return now;
    }

private:
    static constexpr double kRearm = 0.06;      // the pedal must lift this far past contact before it can clap again
    static constexpr double kLockoutSeconds = 0.030;
    static constexpr double kChickSpeed = 4.5;  // 1/s: slower closings are silent, and sensor jitter is slower still
    static constexpr double kStampSpeed = 0.55 / 0.015;  // 1/s: the hardest PedalChick's (research 07, section 4)

    struct Segment {
        double to = 0.0;
        int samples = 0;
    };

    // A PedalChick's closing speed: 15 to 45 ms of travel (research 07, section 4).
    static double stampSpeed(double velocity) { return 0.55 / (0.045 - 0.030 * velocity); }

    // The most speed the foot has as it passes u. A Control only says where the pedal is, so a jump from open to closed
    // in one message has no speed of its own. A foot gathers speed over the way it has come, as v^2 = 2 a x, and
    // reaches the hardest PedalChick's at the rims from wide open: the further it comes down, the harder it claps.
    double footSpeed(double u)
    {
        still_ = observer_.speed() >= kChickSpeed ? 0 : still_ + 1;
        if (observer_.speed() < 0.0 ||
            still_ > int(0.015 * sampleRate_))  // more than the gap between a pedal's messages
            from_ = u;
        const double room = std::clamp((std::min(std::max(u, target_), kContact) - from_) / kContact, 0.0, 1.0);
        return noteSpeed_ > 0.0 ? noteSpeed_ : kStampSpeed * std::sqrt(room);
    }

    static Sample at(double u, double speed)
    {
        const double open = std::clamp(1.0 - u / kContact, 0.0, 1.0);
        Sample s;
        s.gapMm = open > 0.0 ? float(kGapMm * std::pow(open, kGapCurve)) : 0.0f;
        s.closingMmPerS = float(kGapMm / kContact * speed);
        s.pressure = float(std::clamp((u - kContact) / (1.0 - kContact), 0.0, 1.0));
        return s;
    }

    void rest(double u)
    {
        observer_.snap(u);
        target_ = from_ = u;
        still_ = 0;
        count_ = 0;
        owed_ = 0.0;
        noteSpeed_ = 0.0;
        armed_ = u <= kContact - kRearm;
        lockout_ = 0;
        sample_ = at(u, 0.0);
        settled_ = true;
    }

    void push(double to, double seconds)
    {
        if (count_ < int(queue_.size()))
            queue_[std::size_t(count_++)] = {to, std::max(1, int(std::lround(seconds * sampleRate_)))};
        settled_ = false;
    }
    void hold(double seconds) { push(heading(), seconds); }
    void ramp(double to, double seconds) { push(to, seconds); }

    // From wherever the pedal is straight to `to`, dropping any gesture in hand.
    void press(double to, double seconds)
    {
        count_ = 0;
        noteSpeed_ = 0.0;
        target_ = observer_.position();
        push(to, seconds);
    }

    // A stamp's speed follows its velocity. It starts just above contact, whatever the pedal was doing: a foot that
    // means to clap the cymbals has already lifted by the time the note comes, and the note is the clap, not the lift.
    void stamp(double to, double velocity)
    {
        const double from = 0.50;
        if (observer_.position() > from) {
            observer_.snap(from);
            armed_ = true;
            lockout_ = 0;
        }
        count_ = 0;
        target_ = std::max(observer_.position(), from);
        push(to, (to - from) / stampSpeed(velocity));
        noteSpeed_ = stampSpeed(velocity);
    }

    void follow()
    {
        Segment& s = queue_[0];
        target_ += (s.to - target_) / double(s.samples);
        if (--s.samples > 0)
            return;
        target_ = s.to;
        for (int i = 1; i < count_; ++i)
            queue_[std::size_t(i - 1)] = queue_[std::size_t(i)];
        --count_;
    }

    PedalObserver observer_;
    double sampleRate_ = 48000.0;
    double target_ = kNoteClosed;
    std::array<Segment, 4> queue_{};
    int count_ = 0;
    int lockout_ = 0;
    int still_ = 0;       // samples since the pedal last closed at any speed
    double from_ = 0.0;   // where the closing in hand began
    double owed_ = 0.0;   // the speed a PedalChick asked of a clap that was already coming
    double noteSpeed_ = 0.0;  // the most speed of a closing that a note began, by its velocity; 0 for a pedal's
    bool armed_ = false;
    bool physical_ = false;
    bool settled_ = true;
    Sample sample_;
};

} // namespace drum::hihat
