// 1D banded digital waveguide percussion (Essl & Cook, ICMC 1999): Woodblock, Clave, Agogo, Tubular Bell.
// Each band has a delay line, fractional-delay and dispersion allpasses, lowpass loss, and bandpass filter,
// tuned by exact phase lag at its band frequency (loop gain < 1 at all frequencies for unconditional stability).
// Parameter changes crossfade smoothly from old to new loop filters over 5 ms. Factory: createWg1dPercModel().

#include "ContactForce.h"
#include "DrumModel.h"
#include "Excitation.h"
#include "ModalCymbal.h"
#include "ScopedFlushDenormals.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace drum::models {
namespace {

using Biquad = drum::excitation::Biquad;

constexpr std::size_t kBands = 8;
constexpr double kLowestHz = 30.0;     // the delay lines' length; a band below it is left out
constexpr double kHighestShare = 0.36; // of the sample rate; a band above it is left out: a loop needs a few samples
constexpr int kGrid = 64;              // samples between looks at whether the Drum has fallen silent
constexpr float kSilence = 1e-7f;
constexpr double kMoveSeconds = 0.005;  // from the old filters to the new ones after a change
constexpr double kRestSeconds = 0.020;  // then the old ones ring out

// One band of an instrument, as it sounds at the default modifiers.
struct Band {
    double ratio;    // its frequency, over the instrument's pitch
    double t60;      // seconds to fall by 60 dB, before the lowpass's share
    double levelDb;  // before the contact, which is weaker the higher the band, and the comb
    double q;        // the band-pass's: low lets in more of the loop's own overtones, for a woodier attack
};

struct Instrument {
    double pitchHz;
    double levelDb;
    double contactSeconds;  // a full-strength Strike at hardness 0.5
    double lossHz;          // the lowpass's corner at brightness 0.5
    std::array<Band, kBands> bands;  // unused ones have t60 = 0
};

// Pitches, decays, levels and Q are designed, not measured. The frequency ratios:
//   - Woodblock: the "Wood2" bar of the Synthesis ToolKit (P. R. Cook and G. P. Scavone, ICMC 1999; ModalBar.cpp),
//     1 : 1.777 : 2.378 : 3.377, and two designed bands above.
//   - Clave: a solid uniform bar with free ends, 1 : 2.756 : 5.404 : 8.933 (as in STK's BandedWG.cpp). A real stick
//     isn't quite round, so its two lowest are pairs: one for each plane it bends in.
//   - Agogo: STK's, 1 : 4.08 : 6.669 and one at 3725 Hz, with a slightly split fundamental and a designed band above.
//   - TubularBell: a thin tube with free ends, whose modes go as 3.011^2 : 5^2 : 7^2 : 9^2 : 11^2 : 13^2 ... The ear
//     hears its strike note an octave under the fourth, for the fourth to sixth are nearly 2 : 3 : 4. That note is the
//     pitch here.
constexpr double tubeMode(double odd) { return 2.0 * odd * odd / 81.0; }
constexpr std::array<Instrument, 4> kInstruments{{
    {900.0, -8.0, 0.00036, 11000.0,
     {{{1.0, 0.110, 0.0, 2.5}, {1.777, 0.080, -4.0, 2.5}, {2.378, 0.060, -4.0, 2.5}, {3.377, 0.045, 7.0, 2.5},
       {5.1, 0.030, 4.0, 2.5}, {7.4, 0.022, 7.0, 2.5}, {}, {}}}},
    {2350.0, -4.0, 0.00018, 16000.0,
     {{{1.0, 0.150, 0.0, 3.0}, {1.013, 0.120, -14.0, 3.0}, {2.756, 0.050, 0.0, 3.0}, {2.80, 0.045, -6.0, 3.0},
       {5.404, 0.025, 6.0, 3.0}, {8.933, 0.015, 6.0, 3.0}, {}, {}}}},
    {930.0, -6.0, 0.00028, 16000.0,
     {{{1.0, 0.90, 0.0, 5.0}, {1.0045, 0.70, -12.0, 5.0}, {4.005, 0.45, -1.0, 5.0}, {4.08, 0.50, 5.0, 5.0},
       {6.669, 0.32, 11.0, 5.0}, {9.3, 0.20, 10.0, 5.0}, {}, {}}}},
    {440.0, -11.0, 0.00055, 11000.0,
     {{{tubeMode(3.0112), 3.5, -14.0, 5.0}, {tubeMode(5.0), 3.5, -12.0, 5.0}, {tubeMode(7.0), 3.2, -9.0, 5.0},
       {tubeMode(9.0), 2.8, 0.0, 5.0}, {tubeMode(11.0), 2.3, 6.0, 5.0}, {tubeMode(13.0), 1.8, 6.0, 5.0},
       {tubeMode(15.0), 1.3, 5.0, 5.0}, {tubeMode(17.0), 0.9, 7.0, 5.0}}}},
}};

constexpr const char* kInstrumentNames[] = {"Woodblock", "Clave", "Agogo", "Tubular Bell"};

enum Mod : std::size_t { kInstrument, kBrightness, kStiffness, kPosition, kHardness, kModCount };

const std::array<ParamSpec, kModCount>& specs()
{
    static const std::array<ParamSpec, kModCount> list{{
        withDefault({.id = "instrument", .displayName = "Instrument", .kind = ParamKind::Choice,
                     .tooltip = "What is struck", .choices = kInstrumentNames, .choiceCount = 4}, 0.0f),
        withDefault({.id = "brightness", .displayName = "Brightness",
                     .tooltip = "Corner of the lowpass in each loop: how long the high bands ring"}, 0.5f),
        withDefault({.id = "stiffness", .displayName = "Stiffness",
                     .tooltip = "Dispersion: stretches the overtones apart. The pitch stays"}, 0.5f),
        withDefault({.id = "position", .displayName = "Strike Position",
                     .tooltip = "Where the stick lands: 0 = the end, thin and bright, 1 = the middle"}, 0.5f),
        withDefault({.id = "hardness", .displayName = "Stick Hardness",
                     .tooltip = "From a soft mallet's long contact to a hard stick's short one"}, 0.5f),
    }};
    return list;
}

// The settings that shape the loops. The rest belong to the next Strike.
struct LoopSettings {
    int instrument = 0;
    double brightness = 0.5, stiffness = 0.5, tune = 1.0, decay = 1.0;
    bool operator==(const LoopSettings&) const = default;
};

std::complex<double> unitDelay(double w) { return std::polar(1.0, -w); }

std::complex<double> response(const Biquad& q, double w)
{
    const std::complex<double> d = unitDelay(w);
    return (q.b0 + d * (q.b1 + d * q.b2)) / (1.0 + d * (q.a1 + d * q.a2));
}

// -d(phase)/dw, in samples.
double groupDelay(const Biquad& q, double w)
{
    const std::complex<double> d = unitDelay(w);
    const std::complex<double> top = q.b0 + d * (q.b1 + d * q.b2), bottom = 1.0 + d * (q.a1 + d * q.a2);
    return std::real(d * (q.b1 + 2.0 * d * q.b2) / top) - std::real(d * (q.a1 + 2.0 * d * q.a2) / bottom);
}

// The first-order allpass (a + z^-1) / (1 + a z^-1): its phase lag at w, in radians, and its group delay in samples.
double allpassLag(double a, double w) { return w - 2.0 * std::atan2(a * std::sin(w), 1.0 + a * std::cos(w)); }
double allpassGroupDelay(double a, double w) { return (1.0 - a * a) / (1.0 + 2.0 * a * std::cos(w) + a * a); }

// R. Bristow-Johnson's band-pass with a peak gain of 1 (docs/BIBLIOGRAPHY.md), as coefficients for the shared Biquad:
// exactly 1, at zero phase, at `w`.
Biquad bandPass(double w, double q)
{
    const double alpha = std::sin(w) / (2.0 * q), a0 = 1.0 + alpha;
    Biquad f;
    f.b0 = alpha / a0;
    f.b1 = 0.0;
    f.b2 = -alpha / a0;
    f.a1 = -2.0 * std::cos(w) / a0;
    f.a2 = (1.0 - alpha) / a0;
    return f;
}

// The way once round a loop, but for the delay line, whose length it holds. A default one is silent.
struct Path {
    std::size_t delay = 1;
    double fraction = 0.0, fractionState = 0.0;      // the allpass that sets the fraction of a sample
    double stiffness = 0.0, stiffnessState = 0.0;    // the dispersion allpass
    Biquad loss, band;
    double gain = 0.0;   // under 1; 0 = this band doesn't sound
    double drive = 0.0;  // the force's gain into this loop

    // `wave` comes out of the delay line; the result goes back in, and out to the listener.
    double process(double wave, double force)
    {
        double y = fraction * wave + fractionState;
        fractionState = wave - fraction * y;
        const double x = y;
        y = stiffness * x + stiffnessState;
        stiffnessState = x - stiffness * y;
        return gain * band.process(loss.process(y + drive * force));
    }
    void scale(double factor)
    {
        for (double* state : {&fractionState, &stiffnessState, &loss.z1, &loss.z2, &band.z1, &band.z2})
            *state *= factor;
    }
};

// Tunes a loop to ring at f: the phase lags of the delay line and of everything else in the loop must add up to a whole
// number of turns at f. All but the fractional allpass are designed first, and the length and that allpass make up
// exactly what is left. A band above kHighestShare of the sample rate, or under kLowestHz, stays silent.
Path tuneLoop(const Band& band, double f, double lossHz, double stiffness, double decay, double fs)
{
    Path p;
    if (!(band.t60 > 0.0) || f < kLowestHz || f > kHighestShare * fs)
        return p;
    const double w = 2.0 * std::numbers::pi * f / fs;
    p.band = bandPass(w, band.q);
    p.loss = Biquad::lowPass(std::min(lossHz, 0.45 * fs), fs);
    // Dispersion: an analogue allpass (c - s) / (c + s) by the bilinear transform, its corner from 12 down to 1.5 times
    // the band's frequency, so that it bends the loop's overtones alike at every sample rate.
    const double corner = std::min(f * 12.0 * std::pow(1.5 / 12.0, stiffness), 0.45 * fs);
    const double t = std::tan(std::numbers::pi * corner / fs);
    p.stiffness = (t - 1.0) / (t + 1.0);

    const std::complex<double> loss = response(p.loss, w);
    const double lag = allpassLag(p.stiffness, w) - std::arg(loss);  // the band-pass has none at w
    // The fewest turns that leave the delay line a whole sample and the fractional allpass 0.3 to 1.3.
    double turns = 1.0;
    double left = turns * fs / f - lag / w;
    while (left < 1.3)
        left = ++turns * fs / f - lag / w;
    p.delay = std::size_t(left - 0.3);
    const double fraction = left - double(p.delay);
    // The allpass whose phase delay at w, not at DC, is `fraction` samples (from allpassLag(a, w) = fraction * w).
    p.fraction = std::sin(0.5 * (1.0 - fraction) * w) / std::sin(0.5 * (1.0 + fraction) * w);

    // The gain per trip that gives the band its decay. The time a trip takes is the loop's group delay. The lowpass
    // takes its own share on top, the same as its analogue prototype's: near Nyquist the digital one passes a little
    // more.
    const double trip = double(p.delay) + allpassGroupDelay(p.fraction, w) + allpassGroupDelay(p.stiffness, w) +
                        groupDelay(p.loss, w) + groupDelay(p.band, w);
    const double analogue = 1.0 / std::sqrt(1.0 + std::pow(f / lossHz, 4.0));
    p.gain = std::exp(-std::log(1000.0) / (band.t60 * decay) * trip / fs) * std::min(1.0, analogue / std::abs(loss));
    // A unit impulse leaves the loop ringing at 2 / trip.
    p.drive = 0.5 * trip * std::pow(10.0, band.levelDb / 20.0);
    return p;
}

class Wg1dPercModel final : public DrumModel {
public:
    Wg1dPercModel() { specs(); }

    std::span<const ParamSpec> paramSpecs() const override { return specs(); }
    double lastGpuTimeSeconds() const override { return 0.0; }
    bool isIdle() const override { return silent_; }

    void prepare(double sampleRate, int maxBlockSize) override
    {
        prepared_ = false;
        if (sampleRate <= 0.0 || !std::isfinite(sampleRate) || maxBlockSize <= 0)
            return;
        sampleRate_ = sampleRate;
        maxBlockSize_ = maxBlockSize;
        std::size_t size = 1;
        while (size < std::size_t(std::ceil(sampleRate / kLowestHz)) + 8)
            size <<= 1;
        for (Loop& loop : loops_)
            loop.line.assign(size, 0.0f);
        contact_.prepare(sampleRate);
        force_.prepare(sampleRate, 0.5 / kLowestHz);
        choke_.prepare(sampleRate);
        moveSamples_ = std::max(1, int(std::lround(kMoveSeconds * sampleRate)));
        restSamples_ = std::max(1, int(std::lround(kRestSeconds * sampleRate)));
        tuned_ = false;  // the filters are designed at the first render()
        prepared_ = true;
        reset();
    }

    void reset() override
    {
        clear();
        force_.reset();
        gridLeft_ = 0;
        strikes_ = 0;
    }

    void render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params) override
    {
        if (numSamples <= 0)
            return;
        if (!prepared_ || numSamples > maxBlockSize_) {
            std::fill_n(out, numSamples, 0.0f);
            return;
        }
        ScopedFlushDenormals flushDenormals;
        applySettings(params);

        std::size_t next = 0;
        int pos = 0;
        while (pos < numSamples) {
            if (gridLeft_ == 0) {
                lookForSilence();
                gridLeft_ = kGrid;
            }
            while (next < events.size() && std::clamp(events[next].sampleOffset, 0, numSamples - 1) <= pos)
                applyEvent(events[next++], params);
            int end = std::min(numSamples, pos + gridLeft_);
            if (next < events.size())
                end = std::min(end, std::max(std::clamp(events[next].sampleOffset, 0, numSamples - 1), pos + 1));
            if (moving_ >= 0)  // a change of filters ends on its own sample
                end = std::min(end, pos + moveSamples_ + restSamples_ - moving_);
            renderSpan(out + pos, end - pos);
            gridLeft_ -= end - pos;
            pos = end;
        }
    }

private:
    struct Loop {
        std::vector<float> line;
        std::size_t at = 0;
        Path path, old;  // `old` runs only while the filters change
    };

    static double mod(const ModelParams& params, Mod m) { return double(specs()[m].fromNorm(params.mods[m])); }

    void applySettings(const ModelParams& params)
    {
        LoopSettings wanted;
        wanted.instrument = int(mod(params, kInstrument));
        wanted.brightness = mod(params, kBrightness);
        wanted.stiffness = mod(params, kStiffness);
        wanted.tune = std::isfinite(params.tuneSemitones)
                          ? std::exp2(std::clamp(double(params.tuneSemitones), -12.0, 12.0) / 12.0) : 1.0;
        wanted.decay = std::isfinite(params.decay) ? std::clamp(double(params.decay), 0.25, 4.0) : 1.0;
        // One change at a time: a change during another waits for it to end.
        if (tuned_ && (wanted == settings_ || moving_ >= 0))
            return;
        const bool ringing = tuned_ && !silent_;
        settings_ = wanted;
        tuned_ = true;

        const Instrument& instrument = kInstruments[std::size_t(settings_.instrument)];
        pitch_ = instrument.pitchHz * settings_.tune;
        // Three octaves of corner frequency. Per trip the lowpass takes about (f / corner)^4 / 2, so decay^(1/4) on the
        // corner scales its share of the decay as the Decay slider scales the rest.
        const double lossHz =
            instrument.lossHz * std::exp2(3.0 * (settings_.brightness - 0.5)) * std::pow(settings_.decay, 0.25);
        const double stretch = 1.0 + 0.3 * (settings_.stiffness - 0.5);
        for (std::size_t b = 0; b < kBands; ++b) {
            Loop& loop = loops_[b];
            const Band& band = instrument.bands[b];
            const double f = pitch_ * (band.ratio > 0.0 ? std::pow(band.ratio, stretch) : 0.0);
            loop.old = loop.path;
            loop.path = tuneLoop(band, f, lossHz, settings_.stiffness, settings_.decay, sampleRate_);
        }
        moving_ = ringing ? 0 : -1;
    }

    void applyEvent(const ModelEvent& event, const ModelParams& params)
    {
        switch (event.type) {
        case ModelEventType::Strike:
            endChoke();
            strike(event, params);
            break;
        case ModelEventType::Choke:
            choke_.start();
            choking_ = true;
            break;
        case ModelEventType::Control:
        case ModelEventType::Release:
        default:
            break;
        }
    }

    void strike(const ModelEvent& event, const ModelParams& params)
    {
        const std::uint32_t seed = strikes_++;
        const double velocity = std::isfinite(event.velocity) ? std::clamp(double(event.velocity), 0.0, 1.0) : 0.0;
        if (velocity <= 0.0)
            return;
        const Instrument& instrument = kInstruments[std::size_t(settings_.instrument)];
        const double strength = std::pow(velocity, 1.5);
        const double hardness = mod(params, kHardness);
        const auto contact = contact_.makeContact(strength, instrument.contactSeconds * std::exp2(1.5 - 3.0 * hardness),
                                                  0.05 + 0.25 * hardness, seed);
        // The event's own position counts from the middle; without one, the modifier says where.
        const float radius = event.strikeRadius;
        const double position = radius > 0.0f ? 1.0 - double(std::min(radius, 1.0f)) : mod(params, kPosition);
        const double share = 0.06 + 0.44 * position;  // of the round trip at the instrument's pitch
        const double defaultShare = 0.06 + 0.44 * double(specs()[kPosition].defaultNorm);
        // A short contact reaches the high bands and a long one doesn't, which makes hard sticks much the louder: give
        // half of that back.
        const double levelDb = instrument.levelDb - 9.0 * (hardness - 0.5);
        const double gain = strength * std::pow(10.0, levelDb / 20.0) /
                            (2.0 * std::sin(std::numbers::pi * defaultShare));
        force_.add(contact, gain);
        force_.add(contact, -gain, share * sampleRate_ / pitch_);
        silent_ = false;
        quietGrids_ = 0;
    }

    // The Choke is a gain on the output while it lasts. The next Strike makes it the Drum's real state, at that sample:
    // the loops are linear, so scaling all they hold scales the ring, and nothing jumps.
    void endChoke()
    {
        if (!choking_)
            return;
        const float gain = float(chokeGain_);
        for (Loop& loop : loops_) {
            for (float& x : loop.line)
                x *= gain;
            loop.path.scale(chokeGain_);
            loop.old.scale(chokeGain_);
        }
        force_.scale(gain);
        choke_.end();
        choking_ = false;
        chokeGain_ = 1.0;
    }

    // Once per grid step. Silent once nothing has come out for as long as the longest loop holds a wave.
    void lookForSilence()
    {
        const float loudest = gridPeak_ * float(chokeGain_);
        gridPeak_ = 0.0f;
        if (silent_)
            return;
        quietGrids_ = (loudest < kSilence && !force_.pending()) ? quietGrids_ + 1 : 0;
        if (std::size_t(quietGrids_) * std::size_t(kGrid) > loops_[0].line.size())
            clear();
    }

    void clear()
    {
        for (Loop& loop : loops_) {
            std::fill(loop.line.begin(), loop.line.end(), 0.0f);
            loop.at = 0;
            loop.path.scale(0.0);
            loop.old = Path{};
        }
        moving_ = -1;
        gridPeak_ = 0.0f;
        quietGrids_ = 0;
        silent_ = true;
        choke_.reset();
        choking_ = false;
        chokeGain_ = 1.0;
    }

    void renderSpan(float* out, int len)
    {
        std::fill_n(out, len, 0.0f);
        if (silent_)
            return;
        float force[kGrid];
        force_.read(force, len);
        for (Loop& loop : loops_)
            if (moving_ >= 0)
                runLoop<true>(loop, force, out, len);
            else if (loop.path.gain > 0.0)
                runLoop<false>(loop, force, out, len);
        if (moving_ >= 0) {
            moving_ += len;
            if (moving_ >= moveSamples_ + restSamples_) {
                moving_ = -1;
                for (Loop& loop : loops_)
                    if (loop.path.gain <= 0.0)  // it stands still now, and must be empty when next needed
                        std::fill(loop.line.begin(), loop.line.end(), 0.0f);
            }
        }
        if (choking_)
            for (int n = 0; n < len; ++n) {
                chokeGain_ *= double(choke_.next());
                out[n] *= float(chokeGain_);
            }
    }

    // One band's loop for `len` samples, added to `out`. While the filters change, the wave that leaves the delay line
    // goes over from the old ones to the new ones; a Strike goes to the new ones alone.
    template <bool Moving>
    void runLoop(Loop& loop, const float* force, float* out, int len)
    {
        float* line = loop.line.data();
        const std::size_t mask = loop.line.size() - 1;
        std::size_t at = loop.at;
        Path path = loop.path;
        Path old = Moving ? loop.old : Path{};
        float peak = 0.0f;
        for (int n = 0; n < len; ++n) {
            double wave = double(line[(at - path.delay) & mask]);
            double y = 0.0;
            if constexpr (Moving) {
                const double moved = std::min(1.0, double(moving_ + n + 1) / double(moveSamples_));
                y = old.process((1.0 - moved) * double(line[(at - old.delay) & mask]), 0.0);
                wave *= moved;
            }
            y += path.process(wave, double(force[n]));
            const float sample = float(y);
            line[at] = sample;
            at = (at + 1) & mask;
            out[n] += sample;
            peak = std::max(peak, std::fabs(sample));
        }
        loop.at = at;
        loop.path = path;
        if constexpr (Moving)
            loop.old = old;
        gridPeak_ = std::max(gridPeak_, peak);
    }

    double sampleRate_ = 0.0;
    int maxBlockSize_ = 0;
    bool prepared_ = false;

    std::array<Loop, kBands> loops_;
    LoopSettings settings_;
    bool tuned_ = false;
    double pitch_ = 1.0;
    int moving_ = -1;  // samples since the filters began to change; -1 = they aren't changing
    int moveSamples_ = 1, restSamples_ = 1;

    ContactForce contact_;
    ForceQueue force_;
    std::uint32_t strikes_ = 0;

    drum::cymbal::ChokeRamp choke_;
    bool choking_ = false;
    double chokeGain_ = 1.0;

    int gridLeft_ = 0;
    int quietGrids_ = 0;
    float gridPeak_ = 0.0f;
    bool silent_ = true;
};

} // namespace

std::unique_ptr<DrumModel> createWg1dPercModel(std::string* /*errorOut*/)
{
    return std::make_unique<Wg1dPercModel>();
}

} // namespace drum::models
