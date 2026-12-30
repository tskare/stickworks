// The aux percussion Models' own checks: cowbell_modal and wg1d_perc. The universal checks play a Model at its default
// sound, and both of these hold several Drums behind their first modifier, so what the ticket asks is checked here for
// each: its pitches at three sample rates and three tunings, its brightness at 44.1 against 48 kHz, block sizes, the
// Choke and silence, and changes of every modifier while it rings.

#include "ModelRegistry.h"
#include "TestAudioUtils.h"
#include "checks/ModelChecks.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace drum::test {
namespace {

constexpr double kRate = 48000.0;

// One Drum of the Model: a choice of its first modifier.
struct Variant {
    int choice;
    std::vector<double> hz;  // its designed frequencies, those strong enough to measure, at Tune 0
};

ModelParams paramsOf(const DrumModel& model, const Variant& variant)
{
    ModelParams p = defaultParamsFor(model);
    p.mods[0] = model.paramSpecs()[0].toNorm(float(variant.choice));
    return p;
}

const char* nameOf(const DrumModel& model, const Variant& variant)
{
    return model.paramSpecs()[0].choices[variant.choice];
}

double cents(double hz, double reference) { return 1200.0 * std::log2(hz / reference); }

// The frequency of the peak within `reach` cents of `hz` in y[begin, end), Hann-windowed, to a hundredth of a cent.
double peakNear(const std::vector<float>& y, int begin, int end, double rate, double hz, double reach)
{
    const int length = end - begin;
    auto power = [&](double c) {
        const std::complex<double> step = std::polar(1.0, -2.0 * std::numbers::pi * hz * std::exp2(c / 1200.0) / rate);
        std::complex<double> turn = 1.0, sum = 0.0;
        for (int i = 0; i < length; ++i) {
            const double w = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * (i + 0.5) / length);
            sum += w * double(y[std::size_t(begin + i)]) * turn;
            turn *= step;
        }
        return std::norm(sum);
    };
    double best = 0.0, bestPower = -1.0;
    for (double step = reach / 8.0, from = -reach, to = reach; step > 0.005; from = best - step, to = best + step, step /= 8.0)
        for (double c = from; c <= to + 0.5 * step; c += step)
            if (const double p = power(c); p > bestPower) {
                bestPower = p;
                best = c;
            }
    return hz * std::exp2(best / 1200.0);
}

// Every designed frequency, from 32 to 192 kHz and at Tune -12, 0 and +12. Decay x4, for a peak sharp enough to place.
void checkPitches(DrumModel& model, const Variant& variant)
{
    double worst = 0.0;
    std::string where;
    int count = 0;
    for (double rate : {32000.0, 44100.0, 48000.0, 96000.0, 192000.0})
        for (float tune : {-12.0f, 0.0f, 12.0f}) {
            ModelParams p = paramsOf(model, variant);
            p.tuneSemitones = tune;
            p.decay = 4.0f;
            const int from = seconds(0.01, rate), to = seconds(0.31, rate);
            const std::vector<float> y = render(model, rate, 512, 512, to, {strike(0, 0.8f)}, p);
            for (double hz : variant.hz) {
                const double f = hz * std::exp2(double(tune) / 12.0);
                if (f > 0.35 * rate)
                    continue;  // too near Nyquist: a Model may leave it out
                const double off = cents(peakNear(y, from, to, rate, f, 40.0), f);
                ++count;
                if (std::fabs(off) >= std::fabs(worst)) {
                    worst = off;
                    where = fmt("%.1f Hz, at %.1f kHz and Tune %+.0f", f, rate / 1000.0, double(tune));
                }
            }
        }
    check(std::fabs(worst) <= 5.0, fmt("%.0f pitches at 32, 44.1, 48, 96 and 192 kHz and Tune -12, 0 and +12: at worst "
                                       "%+.2f cents off (within 5), ", double(count), worst) + where);
}

// The same Strikes at both rates, many of them, since each has its own grain of noise.
void checkCentroid(DrumModel& model, const Variant& variant)
{
    constexpr int kStrikes = 60;
    constexpr double kEvery = 0.2;
    double hz[2] = {};
    for (int i = 0; i < 2; ++i) {
        const double rate = i == 0 ? 44100.0 : 48000.0;
        std::vector<ModelEvent> events;
        for (int s = 0; s < kStrikes; ++s)
            events.push_back(strike(seconds(kEvery * s, rate), 0.8f));
        const int total = seconds(kEvery * kStrikes, rate);
        const std::vector<float> y = render(model, rate, 512, 512, total, events, paramsOf(model, variant));
        hz[i] = centroidHz(powerSpectrum(y, 0, total, rate, false), 20.0, 20000.0);
    }
    const double moved = 100.0 * (hz[0] / hz[1] - 1.0);
    check(std::fabs(moved) <= 2.0,
          fmt("spectral centroid: %.0f Hz at 44.1 kHz, %.0f Hz at 48 kHz, %+.2f%% (within 2%%)", hz[0], hz[1], moved));
}

void checkBlocksChokeAndSilence(DrumModel& model, const Variant& variant)
{
    // Away from the default sound, in every modifier but the choice.
    ModelParams p = paramsOf(model, variant);
    for (std::size_t i = 1; i < model.paramSpecs().size(); ++i)
        p.mods[i] = i % 2 == 0 ? 0.8f : 0.3f;
    p.tuneSemitones = 3.7f;
    p.decay = 1.6f;
    const std::vector<ModelEvent> busy = {strike(137, 0.8f), strike(3333, 0.4f), choke(5003), strike(9001, 1.0f),
                                          strike(20100, 0.7f), choke(20403), strike(30013, 0.6f)};
    const int total = seconds(0.9, kRate);
    const std::vector<float> y512 = render(model, kRate, 512, 512, total, busy, p);
    const double d64 = maxAbsDiff(render(model, kRate, 512, 64, total, busy, p), y512, 0, total);
    const double d73 = maxAbsDiff(render(model, kRate, 512, 73, total, busy, p), y512, 0, total);
    check(d64 <= 1e-4 && d73 <= 1e-4,
          fmt("blocks of 64 and 73 against 512, off the default sound: max|diff| = %g and %g (<= 1e-4)", d64, d73));

    // A Choke at the ring's largest swing within 10 ms of 30 ms.
    const ModelParams standard = paramsOf(model, variant);
    const int length = seconds(0.6, kRate);
    const std::vector<float> open = render(model, kRate, 512, 512, length, {strike(0, 0.8f)}, standard);
    int at = seconds(0.03, kRate);
    for (int n = at; n < seconds(0.04, kRate); ++n)
        if (std::fabs(open[std::size_t(n)]) > std::fabs(open[std::size_t(at)]))
            at = n;
    const std::vector<float> choked = render(model, kRate, 512, 512, length, {strike(0, 0.8f), choke(at)}, standard);
    const double steps = maxStep(choked, at, length) / maxStep(open, at - seconds(0.01, kRate), length);
    const double left = 2.0 * db(rms(choked, at + seconds(0.25, kRate), at + seconds(0.35, kRate)) /
                                 rms(open, at - seconds(0.01, kRate), at));
    check(steps <= 1.05 && left <= -40.0,
          fmt("a Choke at the ring's largest swing: its largest step is %.2f of the open ring's (<= 1.05), and %.0f dB is "
              "left 0.3 s later (<= -40)", steps, std::max(left, -200.0)));

    // A soft Strike 40 ms into that Choke ends it, and takes the ring up where the Choke has left it. Without the
    // Strike's own sound (the same Strike alone: a Strike of no velocity stands in for the first, to keep the noise in
    // step), what is left is that ring.
    const int again = at + seconds(0.04, kRate), window = seconds(0.01, kRate);
    std::vector<float> ring =
        render(model, kRate, 512, 512, length, {strike(0, 0.8f), choke(at), strike(again, 0.1f)}, standard);
    const std::vector<float> alone = render(model, kRate, 512, 512, length, {strike(0, 0.0f), strike(again, 0.1f)}, standard);
    for (std::size_t n = 0; n < ring.size(); ++n)
        ring[n] -= alone[n];
    const double held = 2.0 * db(rms(ring, again, again + window) / rms(ring, again - window, again));
    const double ends = 2.0 * db(rms(ring, again + 2 * window, again + 3 * window) /
                                 rms(choked, again + 2 * window, again + 3 * window));
    check(held <= 0.5 && ends >= 3.0,
          fmt("a Strike 40 ms into the Choke ends it with no jump: the old ring goes on at %+.1f dB (<= +0.5), and 25 ms "
              "later is %.1f dB over a Choke that goes on (>= 3)", held, ends));

    // isIdle() comes, nothing sounds after it, and the next Strike does.
    model.prepare(kRate, 256);
    model.reset();
    std::vector<float> out(256);
    const ModelEvent hit = strike(77, 1.0f);
    int idleAt = -1;
    double after = 0.0;
    const bool before = model.isIdle();
    const int blocks = seconds(30.0, kRate) / 256;
    for (int b = 0; b < blocks && (idleAt < 0 || b < idleAt + 400); ++b) {
        model.render(out.data(), 256, b == 0 ? std::span<const ModelEvent>(&hit, 1) : std::span<const ModelEvent>(), standard);
        if (idleAt >= 0)
            after = std::max(after, maxAbs(out, 0, 256));
        else if (model.isIdle())
            idleAt = b;
    }
    model.render(out.data(), 256, std::span<const ModelEvent>(&hit, 1), standard);
    check(before && idleAt > 0 && after == 0.0 && !model.isIdle() && maxAbs(out, 77, 256) > 1e-3,
          fmt("idle before a Strike and %.2f s after it, silent from then on (max|y| = %g), and awake at the next",
              double(idleAt) * 256.0 / kRate, after));
}

// Moves a setting from one block to the next while the Drum rings. The step that makes must be no larger than those the
// ring makes by itself: before the change, with the new setting all along, or, if the change raises the pitch, as the
// old ring at the new pitch, whose steps are larger by the same ratio.
struct Change {
    std::string name;
    ModelParams from, to;
    double pitchRatio = 1.0;
};

void checkLiveChanges(DrumModel& model, const std::vector<Change>& changes)
{
    const int at = 2048, total = 9600, ms = seconds(0.001, kRate);  // 43 ms after the Strike
    double worst = 0.0;
    std::string which;
    for (const Change& change : changes) {
        const std::vector<ModelEvent> events = {strike(5, 1.0f)};
        const std::vector<float> y = renderSwitching(model, kRate, 64, total, events, change.from, at, change.to);
        const std::vector<float> before = render(model, kRate, 64, 64, total, events, change.from);
        const std::vector<float> after = render(model, kRate, 64, 64, total, events, change.to);
        const double natural = std::max(maxStep(before, at - 8 * ms, at + 8 * ms) * std::max(1.0, change.pitchRatio),
                                        maxStep(after, at - 8 * ms, at + 8 * ms));
        const double ratio = maxStep(y, at, at + 50 * ms) / std::max(natural, 1e-5);
        if (ratio > worst) {
            worst = ratio;
            which = change.name;
        }
    }
    check(worst <= 1.5, fmt("%.0f changes while the Drum rings don't click: the largest step is %.2f of the ring's own "
                            "(<= 1.5), with ", double(changes.size()), worst) + which);
}

std::vector<Change> allChanges(const DrumModel& model, const std::vector<Variant>& variants)
{
    std::vector<Change> changes;
    const auto specs = model.paramSpecs();
    for (const Variant& a : variants) {
        for (const Variant& b : variants)
            if (a.choice != b.choice)
                changes.push_back({std::string(nameOf(model, a)) + " to " + nameOf(model, b), paramsOf(model, a),
                                   paramsOf(model, b), b.hz[0] / a.hz[0]});
        for (int up = 0; up < 2; ++up) {
            const std::string way = up != 0 ? " up on " : " down on ";
            for (std::size_t i = 1; i < specs.size(); ++i) {
                Change c{specs[i].id + way + nameOf(model, a), paramsOf(model, a), paramsOf(model, a), 1.0};
                c.from.mods[i] = up != 0 ? 0.0f : 1.0f;
                c.to.mods[i] = up != 0 ? 1.0f : 0.0f;
                changes.push_back(c);
            }
            for (float semitones : {1.0f, 12.0f}) {
                Change c{fmt("Tune by %.0f", double(semitones)) + way + nameOf(model, a), paramsOf(model, a),
                         paramsOf(model, a), 1.0};
                c.to.tuneSemitones = up != 0 ? semitones : -semitones;
                c.pitchRatio = std::exp2(double(c.to.tuneSemitones) / 12.0);
                changes.push_back(c);
            }
            Change c{"Decay" + way + nameOf(model, a), paramsOf(model, a), paramsOf(model, a), 1.0};
            c.to.decay = up != 0 ? 4.0f : 0.25f;
            changes.push_back(c);
        }
    }
    return changes;
}

// Every corner of the modifiers, with Decay x4 and Tune at both ends: the ring only ever falls. And every setting at
// random in every block, with Strikes, for the changes themselves.
void checkStability(DrumModel& model)
{
    const auto specs = model.paramSpecs();
    double loudest = 0.0, slowest = 0.0;
    std::size_t bad = 0;
    int renders = 0;
    for (int choice = 0; choice < specs[0].choiceCount; ++choice)
        for (int corner = 0; corner < (1 << specs.size()); ++corner) {
            ModelParams p = defaultParamsFor(model);
            p.mods[0] = specs[0].toNorm(float(choice));
            for (std::size_t i = 1; i < specs.size(); ++i)
                p.mods[i] = float((corner >> (i - 1)) & 1);
            p.tuneSemitones = (corner >> (specs.size() - 1)) != 0 ? 12.0f : -12.0f;
            p.decay = 4.0f;
            const std::vector<float> y = render(model, kRate, 512, 512, seconds(1.2, kRate), {strike(0, 1.0f)}, p);
            bad += countNonFinite(y);
            loudest = std::max(loudest, maxAbs(y, 0, int(y.size())));
            slowest = std::max(slowest, rms(y, seconds(0.8, kRate), seconds(1.2, kRate)) /
                                            std::max(rms(y, seconds(0.1, kRate), seconds(0.5, kRate)), 1e-9));
            ++renders;
        }
    check(bad == 0 && loudest <= 8.0 && slowest < 1.0,
          fmt("%.0f corners of the modifiers and Tune, Decay x4: peaks up to %.2f, and the ring always falls: 0.7 s on, "
              "at most %.3f of it is left (< 1)", double(renders), loudest, slowest));

    std::uint32_t state = 1;
    auto random = [&state] {
        state = state * 1664525u + 1013904223u;
        return float(state >> 8) / float(1u << 24);
    };
    std::vector<ModelEvent> events;
    for (int i = 0; i < 80; ++i)
        events.push_back(strike(i * 4801, 0.3f + 0.7f * random()));
    model.prepare(kRate, 512);
    model.reset();
    const std::vector<float> y = renderBlocks(model, 64, seconds(8.0, kRate), events, [&](int) {
        ModelParams p = defaultParamsFor(model);
        for (std::size_t i = 0; i < specs.size(); ++i)
            p.mods[i] = random();
        p.tuneSemitones = 24.0f * random() - 12.0f;
        p.decay = 0.25f + 3.75f * random();
        return p;
    });
    check(countNonFinite(y) == 0 && maxAbs(y, 0, int(y.size())) <= 8.0,
          fmt("every setting at random in every block of 64 for 8 s: finite, peak %.2f (<= 8)", maxAbs(y, 0, int(y.size()))));
}

void checkVariants(DrumModel& model, const std::vector<Variant>& variants)
{
    for (const Variant& variant : variants) {
        std::printf("\n-- %s --\n", nameOf(model, variant));
        checkPitches(model, variant);
        checkCentroid(model, variant);
        checkBlocksChokeAndSilence(model, variant);
    }
    std::printf("\n-- changes and stability --\n");
    checkLiveChanges(model, allChanges(model, variants));
    checkStability(model);
}

// The first Strike's power in a band, dB.
double bandDb(const std::vector<float>& y, double loHz, double hiHz, double from = 0.0, double to = 0.5)
{
    return db(bandEnergy(powerSpectrum(y, seconds(from, kRate), seconds(to, kRate), kRate, from > 0.0), loHz, hiHz));
}

std::vector<float> one(DrumModel& model, const ModelParams& p, float velocity = 0.8f)
{
    return render(model, kRate, 512, 512, seconds(0.6, kRate), {strike(0, velocity)}, p);
}

double centroid(const std::vector<float>& y) { return centroidHz(powerSpectrum(y, 0, int(y.size()), kRate, false), 20.0, 20000.0); }

} // namespace

void runCowbellChecks(DrumModel& model, const ModelInfo& /*info*/, const std::string& /*wavPath*/)
{
    const std::vector<Variant> variants = {{0, {540.0, 812.0, 1253.0}}, {1, {860.0, 1235.0}}, {2, {540.0, 812.0}}};
    checkVariants(model, variants);

    std::printf("\n-- the cowbell's modifiers --\n");
    for (const Variant& variant : variants) {
        const std::string name = std::string(nameOf(model, variant)) + ": ";
        const double lowTop = 1.1 * variant.hz[1];
        auto with = [&](const char* id, float value) {
            ModelParams p = paramsOf(model, variant);
            set(model, p, id, value);
            return p;
        };
        const std::vector<float> mouth = one(model, with("position", 0.0f)), crown = one(model, with("position", 1.0f));
        const double low = bandDb(mouth, 300.0, lowTop) - bandDb(crown, 300.0, lowTop);
        const double ping = (bandDb(crown, lowTop, 2e4) - bandDb(crown, 300.0, lowTop)) -
                            (bandDb(mouth, lowTop, 2e4) - bandDb(mouth, 300.0, lowTop));
        auto fall = [](const std::vector<float>& y) {
            return 2.0 * db(rms(y, 0, seconds(0.05, kRate)) / rms(y, seconds(0.15, kRate), seconds(0.3, kRate)));
        };
        check(low >= 6.0 && ping >= 6.0 && fall(crown) > fall(mouth),
              name + fmt("the crown's two pitches are %.1f dB under the mouth's (>= 6), its overtones %.1f dB stronger against "
                         "them (>= 6), and it falls faster", low, ping));

        const std::vector<float> taped = one(model, with("tape", 1.0f)), bare = one(model, with("tape", 0.0f));
        const double lowLoss = bandDb(bare, 300.0, lowTop, 0.1, 0.3) - bandDb(taped, 300.0, lowTop, 0.1, 0.3);
        const double highLoss = bandDb(bare, 2500.0, 6000.0, 0.1, 0.3) - bandDb(taped, 2500.0, 6000.0, 0.1, 0.3);
        check(lowLoss >= 10.0 && highLoss >= lowLoss + 10.0,
              name + fmt("tape takes %.0f dB off the two pitches at 0.1-0.3 s (>= 10) and %.0f dB at 2.5-6 kHz (10 more)",
                         lowLoss, highLoss));

        const std::vector<float> soft = one(model, with("hardness", 0.0f)), hard = one(model, with("hardness", 1.0f));
        const double brighter = (bandDb(hard, 2000.0, 2e4) - bandDb(hard, 300.0, lowTop)) -
                                (bandDb(soft, 2000.0, 2e4) - bandDb(soft, 300.0, lowTop));
        check(brighter >= 6.0, name + fmt("a hard stick is brighter than a mallet, by %.1f dB above 2 kHz (>= 6)", brighter));

        // The clang: what it changes, against the sound without it.
        auto bite = [&](float velocity) {
            const std::vector<float> a = one(model, with("clang", 1.0f), velocity), b = one(model, with("clang", 0.0f), velocity);
            std::vector<float> d(a.size());
            for (std::size_t i = 0; i < a.size(); ++i)
                d[i] = a[i] - b[i];
            return 2.0 * db(rms(d, 0, int(d.size())) / rms(b, 0, int(b.size())));
        };
        const double loud = bite(1.0f), quiet = bite(0.3f);
        check(loud >= -14.0 && quiet <= loud - 15.0,
              name + fmt("the clang changes a hard Strike by %.1f dB of its level (>= -14) and a soft one by %.1f (15 less)",
                         loud, quiet));

        // Narrow or wide, the two pitches stay, and the overtones move.
        const std::vector<float> tight = one(model, with("inharmonicity", 0.0f)), wide = one(model, with("inharmonicity", 1.0f));
        const int from = seconds(0.02, kRate), to = seconds(0.4, kRate);
        double moved = 0.0;
        for (int i = 0; i < 2; ++i)
            moved = std::max(moved, std::fabs(cents(peakNear(wide, from, to, kRate, variant.hz[std::size_t(i)], 30.0),
                                                    peakNear(tight, from, to, kRate, variant.hz[std::size_t(i)], 30.0))));
        const double spread = centroidHz(powerSpectrum(wide, 0, to, kRate, false), lowTop, 2e4) /
                              centroidHz(powerSpectrum(tight, 0, to, kRate, false), lowTop, 2e4);
        check(moved <= 5.0 && spread >= 1.1,
              name + fmt("inharmonicity raises the overtones' centroid by a factor %.2f (>= 1.1) and leaves the two pitches "
                         "within %.2f cents", spread, moved));
    }
}

void runWg1dPercChecks(DrumModel& model, const ModelInfo& /*info*/, const std::string& /*wavPath*/)
{
    // The tubular bell's strike note is 440 Hz: its fourth to sixth modes are near 2, 3 and 4 times that.
    auto tube = [](double odd) { return 440.0 * 2.0 * odd * odd / 81.0; };
    const std::vector<Variant> variants = {{0, {900.0, 900.0 * 1.777, 900.0 * 2.378}},
                                           {1, {2350.0, 2350.0 * 2.756}},
                                           {2, {930.0, 930.0 * 4.08}},
                                           {3, {tube(5.0), tube(7.0), tube(9.0), tube(11.0), tube(13.0), tube(15.0)}}};
    checkVariants(model, variants);

    std::printf("\n-- the waveguides' modifiers --\n");
    for (const Variant& variant : variants) {
        const std::string name = std::string(nameOf(model, variant)) + ": ";
        auto with = [&](const char* id, float value) {
            ModelParams p = paramsOf(model, variant);
            set(model, p, id, value);
            return p;
        };
        const std::vector<float> dark = one(model, with("brightness", 0.0f)), bright = one(model, with("brightness", 1.0f));
        const std::vector<float> soft = one(model, with("hardness", 0.0f)), hard = one(model, with("hardness", 1.0f));
        const std::vector<float> end = one(model, with("position", 0.0f)), middle = one(model, with("position", 1.0f));
        const double a = centroid(bright) / centroid(dark), b = centroid(hard) / centroid(soft), c = centroid(end) / centroid(middle);
        check(a > 1.02 && b > 1.05 && c > 1.05,
              name + fmt("the centroid rises with brightness (x%.2f), with hardness (x%.2f) and towards the end (x%.2f)", a, b, c));

        // Stiffness stretches the overtones and leaves the pitch, also in tune at both ends of the filters it moves.
        const double pitch = variant.choice == 3 ? 440.0 : variant.hz[0], top = variant.hz.back();
        double worst = 0.0;
        for (float stiffness : {0.0f, 1.0f})
            for (float brightness : {0.0f, 1.0f}) {
                ModelParams p = with("stiffness", stiffness);
                set(model, p, "brightness", brightness);
                p.decay = 4.0f;
                const std::vector<float> y = one(model, p);
                const double expected = pitch * std::pow(top / pitch, 1.0 + 0.3 * (double(stiffness) - 0.5));
                const int from = seconds(0.005, kRate), to = seconds(brightness < 0.5f ? 0.1 : 0.3, kRate);
                worst = std::max(worst, std::fabs(cents(peakNear(y, from, to, kRate, expected, 60.0), expected)));
                if (variant.choice != 3)
                    worst = std::max(worst, std::fabs(cents(peakNear(y, from, to, kRate, pitch, 60.0), pitch)));
            }
        check(worst <= 5.0, name + fmt("stiffness stretches %.0f Hz by its law and leaves %.0f Hz, dark or bright: within "
                                       "%.2f cents (<= 5)", top, pitch, worst));
    }
}

} // namespace drum::test
