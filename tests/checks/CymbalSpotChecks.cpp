// What every modal cymbal is asked, whichever Drum it plays and on the CPU as on the GPU (drum-kit ticket 07): Strikes
// on the bow, the bell and the edge; Tune; and going idle. Its audition plays each spot from soft to hard.

#include "ModelRegistry.h"
#include "TestAudioUtils.h"
#include "checks/ModelChecks.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace drum::test {
namespace {

constexpr double kRate = 48000.0;
constexpr int kAt = 480;

ModelEvent strikeOn(Articulation spot, int sample, float velocity)
{
    ModelEvent e = strike(sample, velocity);
    e.articulation = spot;
    return e;
}

// A Strike's ring from 0.05 to 1 s after it: past the tick, and with the Bloom in it.
struct Ring {
    double below1k = 0.0, from1500To5k = 0.0, all = 0.0;
};
Ring ringOf(DrumModel& model, Articulation spot, float velocity, const ModelParams& params)
{
    const std::vector<float> y = render(model, kRate, 512, 512, kAt + seconds(1.0, kRate),
                                        {strikeOn(spot, kAt, velocity)}, params);
    const Spectrum s = powerSpectrum(y, kAt + seconds(0.05, kRate), int(y.size()), kRate);
    return {bandEnergy(s, 20.0, 1000.0), bandEnergy(s, 1500.0, 5000.0), bandEnergy(s, 20.0, 20000.0)};
}

void checkSpots(DrumModel& model, const ModelInfo& info)
{
    std::printf("\n-- bow, bell and edge --\n");
    const bool ride = info.id.find("ride") != std::string::npos;
    const ModelParams standard = defaultParamsFor(model);
    ModelParams linear = standard;
    set(model, linear, "bloom", 0.0f);
    for (float velocity : {0.4f, 1.0f}) {
        const Ring bow = ringOf(model, Articulation::Bow, velocity, standard);
        const Ring bell = ringOf(model, Articulation::Bell, velocity, standard);
        const Ring edge = ringOf(model, Articulation::Edge, velocity, standard);
        // A crash's edge fills this very band with its Bloom, which a bell mustn't. So there it is what the Strikes
        // themselves put in that tells them apart: the Bloom off.
        const Ring bellStrike = ride ? bell : ringOf(model, Articulation::Bell, velocity, linear);
        const Ring edgeStrike = ride ? edge : ringOf(model, Articulation::Edge, velocity, linear);
        const double bellShare = bellStrike.from1500To5k / bellStrike.all;
        const double edgeShare = edgeStrike.from1500To5k / edgeStrike.all;
        check(bellShare >= 1.25 * edgeShare,
              fmt("velocity %.1f: 1.5-5 kHz holds %.0f%% of the bell's ring", double(velocity), 100.0 * bellShare) +
                  fmt(" and %.0f%% of the edge's (at least 1.25 times as much)", 100.0 * edgeShare) +
                  (ride ? "" : ", the Bloom off"));
        check(db(bell.below1k / edge.below1k) <= -3.0,
              fmt("velocity %.1f: under 1 kHz the bell is %.1f dB below the edge (<= -3)", double(velocity),
                  db(bell.below1k / edge.below1k)) +
                  fmt(", with %.0f%% of its own ring there against %.0f%%", 100.0 * bell.below1k / bell.all,
                      100.0 * edge.below1k / edge.all));
        check(db(bow.below1k / edge.below1k) <= -2.0 && db(bell.below1k / bow.below1k) <= -1.0,
              fmt("velocity %.1f: the bow is between them: %.1f dB below the edge (<= -2), the bell %.1f dB below the bow "
                  "(<= -1)", double(velocity), db(bow.below1k / edge.below1k), db(bell.below1k / bow.below1k)));
    }

    // The Bloom: what turning it on adds to a hard Strike's ring above 4 kHz.
    const auto lift = [&](Articulation spot) {
        double e[2];
        for (int on = 0; on < 2; ++on) {
            const auto y = render(model, kRate, 512, 512, kAt + seconds(1.5, kRate), {strikeOn(spot, kAt, 1.0f)},
                                  on == 1 ? standard : linear);
            e[on] = bandEnergy(powerSpectrum(y, kAt + seconds(0.25, kRate), int(y.size()), kRate), 4000.0, 16000.0);
        }
        return db(e[1] / e[0]);
    };
    const double bow = lift(Articulation::Bow), bell = lift(Articulation::Bell), edge = lift(Articulation::Edge);
    check(bell < bow && bow < edge, fmt("the Bloom's lift of 4-16 kHz at 0.25-1.5 s: bell %+.1f, bow %+.1f, edge %+.1f dB "
                                        "(in that order)", bell, bow, edge));

    // Default is the Strike the tables hold: the edge of a crash, the bow of a ride. An Articulation cymbals don't have
    // plays it too.
    const auto play = [&](Articulation spot) {
        return render(model, kRate, 512, 512, seconds(0.5, kRate), {strikeOn(spot, kAt, 0.8f)}, standard);
    };
    const std::vector<float> usual = play(Articulation::Default);
    check(play(ride ? Articulation::Bow : Articulation::Edge) == usual && play(Articulation::Rimshot) == usual,
          std::string("Default is ") + (ride ? "the bow" : "the edge") + ", bit for bit, and so is a Rimshot");
}

void checkTune(DrumModel& model)
{
    std::printf("\n-- Tune --\n");
    const ModelParams standard = defaultParamsFor(model);
    ModelParams modesOnly = standard;
    set(model, modesOnly, "bloom", 0.0f);
    set(model, modesOnly, "tickLevelDb", -40.0f);
    const auto tuned = [](ModelParams p, float semitones) {
        p.tuneSemitones = semitones;
        return p;
    };
    const auto struck = [&](double rate, const ModelParams& params) {
        return render(model, rate, 512, 512, seconds(1.0, rate), {strike(kAt, 0.8f)}, params);
    };

    std::vector<double> hz;
    std::size_t bad = 0;
    for (float st : {-12.0f, -5.0f, 0.0f, 5.0f, 12.0f}) {
        const std::vector<float> y = struck(kRate, tuned(standard, st));
        bad += countNonFinite(y);
        hz.push_back(centroidHz(powerSpectrum(y, kAt + seconds(0.05, kRate), int(y.size()), kRate), 20.0, 20000.0));
    }
    check(bad == 0 && std::is_sorted(hz.begin(), hz.end(), [](double a, double b) { return a <= b; }),
          fmt("the ring's centroid rises with Tune: %.0f Hz at -5, %.0f at 0, %.0f at +5", hz[1], hz[2], hz[3]) +
              fmt(" (%.0f at -12, %.0f at +12), all finite", hz[0], hz[4]));

    // The Modes move by the ratio itself: the ring's strongest line, looked for within 3% of where it should go.
    const auto line = [&](float st, double loHz, double hiHz) {
        const std::vector<float> y = struck(kRate, tuned(modesOnly, st));
        return peakHz(powerSpectrum(y, kAt + seconds(0.05, kRate), int(y.size()), kRate), loHz, hiHz);
    };
    const double at0 = line(0.0f, 300.0, 1000.0);
    for (float st : {-5.0f, 5.0f}) {
        const double expected = at0 * std::exp2(double(st) / 12.0);
        const double hzNow = line(st, 0.97 * expected, 1.03 * expected);
        check(std::fabs(hzNow / expected - 1.0) <= 0.005,
              fmt("Tune %+.0f moves the ring's %.1f Hz line to %.1f Hz", double(st), at0, hzNow) +
                  fmt(" (%.1f, within 0.5%%)", expected));
    }

    // Aliasing: a Mode tuned past Nyquist and not muted would fold back. Every octave below 16 kHz must hold what it
    // holds at 96 kHz, where the same Modes have room. The Modes alone: the tick and the Bloom are noise. And no darker
    // Strike, which shares its energy out among the sounding Modes, so that muting some raises the rest a little.
    ModelParams plain = modesOnly;
    set(model, plain, "darkStartDb", 0.0f);
    for (const auto& [st, low] : {std::pair{5.0f, 32000.0}, std::pair{12.0f, 32000.0}, std::pair{12.0f, 48000.0}}) {
        const ModelParams p = tuned(plain, st);
        const auto power = [&](double rate) {
            const std::vector<float> y = struck(rate, p);
            return powerSpectrum(y, kAt + seconds(0.05, rate), kAt + seconds(0.9, rate), rate);
        };
        const Spectrum narrow = power(low), wide = power(96000.0);
        double worst = 0.0;
        // The spectra's windows hold different numbers of samples: energies compare as power per second squared.
        const double scale = std::pow(96000.0 / low, 2.0) * (double(narrow.fftSize) * narrow.binHz / low) *
                             (narrow.binHz / wide.binHz);
        for (double lo = 250.0; lo < 0.45 * low; lo *= 2.0) {
            const double hi = std::min(2.0 * lo, 0.45 * low);
            worst = std::max(worst, std::fabs(db(scale * bandEnergy(narrow, lo, hi) / bandEnergy(wide, lo, hi))));
        }
        check(worst <= 0.5, fmt("Tune %+.0f at %.0f Hz: no octave up to 0.45 of the rate is more than %.2f dB off its level "
                                "at 96 kHz (<= 0.5)", double(st), low, worst));
    }

    // Up an octave and back while it rings, past Nyquist for the top Modes: no click, nothing grows.
    const int up12 = seconds(0.5, kRate) / 96 * 96, back = seconds(0.8, kRate) / 96 * 96, total = seconds(1.2, kRate);
    model.prepare(kRate, 96);
    model.reset();
    const std::vector<float> y = renderBlocks(model, 96, total, {strike(kAt, 1.0f)}, [&](int start) {
        return tuned(modesOnly, start >= up12 && start < back ? 12.0f : 0.0f);
    });
    const double before = maxAbs(y, up12 - 2400, up12), after = maxAbs(y, up12, total);
    const double step = maxStep(y, up12 - 2400, up12);  // an octave up may double it
    check(countNonFinite(y) == 0 && after <= 1.5 * before && maxStep(y, up12 - 1, total) <= 3.0 * step,
          fmt("Tune to +12 and back while it rings: peak x%.2f of the 50 ms before (<= 1.5), largest step x%.2f (<= 3)",
              after / before, maxStep(y, up12 - 1, total) / step));
}

void checkIdle(DrumModel& model)
{
    std::printf("\n-- idle --\n");
    const ModelParams standard = defaultParamsFor(model);
    const int chokeAt = seconds(0.5, kRate) + 77, again = seconds(4.0, kRate) + 133, total = seconds(5.0, kRate);
    const std::vector<ModelEvent> events = {strike(kAt, 1.0f), choke(chokeAt), choke(seconds(3.6, kRate) + 5),
                                            strike(again, 0.8f)};

    // `skip`: the host leaves out render() while the Model is idle and has no events.
    struct Run {
        std::vector<float> y;
        int idleFrom = -1, idleTo = -1;
        bool idleTooSoon = false;
    };
    const auto run = [&](int block, bool skip) {
        Run r;
        r.y.assign(std::size_t(total), 0.0f);
        model.prepare(kRate, block);
        model.reset();
        for (int start = 0; start < total; start += block) {
            const int n = std::min(block, total - start);
            std::vector<ModelEvent> own;
            for (ModelEvent e : events)
                if (e.sampleOffset >= start && e.sampleOffset < start + n) {
                    e.sampleOffset -= start;
                    own.push_back(e);
                }
            const bool idle = model.isIdle();
            if (idle && r.idleFrom < 0)
                r.idleFrom = start;
            if (idle)
                r.idleTo = start;
            r.idleTooSoon = r.idleTooSoon || (idle && start < chokeAt + seconds(2.0, kRate));
            if (!(skip && idle && own.empty()))
                model.render(r.y.data() + start, n, own, standard);
        }
        return r;
    };
    const Run plain = run(512, false);
    check(plain.idleFrom > 0 && !plain.idleTooSoon && plain.idleFrom <= seconds(3.0, kRate) && plain.idleTo > again - 512,
          fmt("choked at 0.5 s, idle from %.2f s (2.5 to 3), and until the next Strike whatever the Choke in between",
              plain.idleFrom / kRate));
    check(plain.idleFrom > 0 && maxAbs(plain.y, plain.idleFrom, again) == 0.0 &&
              maxAbs(plain.y, plain.idleFrom - seconds(2.0, kRate) + 512, plain.idleFrom) <= 1e-5,
          "idle output is exact silence, after 2 s that never passed -100 dBFS");
    check(plain.y[std::size_t(again)] != 0.0f && !model.isIdle(), "the Strike that wakes it sounds from its own sample");
    check(run(512, true).y == plain.y, "a host that skips render() while the Model is idle hears the same, bit for bit");
    for (int block : {64, 73, 1000}) {
        const double d = maxAbsDiff(run(block, block == 73).y, plain.y, 0, total);
        check(d <= 1e-6, fmt("blocks of %.0f against 512, stopping and waking: max|diff| = %g (<= 1e-6)", double(block), d));
    }
    model.reset();
    check(!model.isIdle(), "reset() leaves it ready, not idle");
}

// Bow, bell and edge, each from soft to hard; then a swung pattern on the bow, whose last two bars have the bell on the
// backbeat.
void writeSpotsAudition(DrumModel& model, const std::string& wavPath)
{
    std::vector<ModelEvent> events;
    double t = 0.05;
    for (Articulation spot : {Articulation::Bow, Articulation::Bell, Articulation::Edge}) {
        for (float velocity : {0.2f, 0.45f, 0.7f, 1.0f}) {
            events.push_back(strikeOn(spot, seconds(t, kRate), velocity));
            t += 1.2;
        }
        t += 1.0;
        events.push_back(choke(seconds(t, kRate)));
        t += 0.6;
    }
    const double beat = 60.0 / 150.0;
    for (int bar = 0; bar < 4; ++bar)
        for (const auto& [at, velocity] : {std::pair{0.0, 0.5f}, {1.0, 0.7f}, {1.667, 0.35f}, {2.0, 0.5f}, {3.0, 0.7f},
                                           {3.667, 0.35f}}) {
            const bool bell = bar >= 2 && (at == 1.0 || at == 3.0);
            events.push_back(strikeOn(bell ? Articulation::Bell : Articulation::Bow,
                                      seconds(t + (4.0 * bar + at) * beat, kRate), velocity));
        }
    t += 16.0 * beat;
    events.push_back(strikeOn(Articulation::Edge, seconds(t, kRate), 1.0f));
    std::vector<float> y = render(model, kRate, 512, 512, seconds(t + 4.0, kRate), events);
    // At the host's default Output Gain: hard Strikes on a crash pass full scale without it, and would clip in the file.
    for (float& v : y)
        v *= ModelParams{}.outputGain;
    if (writeWav24(wavPath, y, int(kRate)))
        std::printf("wrote %s: the bow, the bell and the edge at velocities 0.2, 0.45, 0.7 and 1, a swung ride pattern, and a "
                    "hard edge Strike\n", wavPath.c_str());
    else
        check(false, "write " + wavPath);
}

} // namespace

void runCymbalSpotChecks(DrumModel& model, const ModelInfo& info, const std::string& wavPath)
{
    checkSpots(model, info);
    checkTune(model);
    checkIdle(model);
    const std::size_t dot = wavPath.rfind(".wav");
    writeSpotsAudition(model, wavPath.substr(0, dot) + "_spots.wav");
}

} // namespace drum::test
