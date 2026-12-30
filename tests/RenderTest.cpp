// render_test: zero-JUCE offline renderer and assertions (PROJECT_SPEC.md §2 "Build & Test").
//
//   render_test [--model <id> [--out <path.wav>]]
//   render_test --list
//
// Checks the interfaces the Models share, then every Model in the registry, or only --model:
//   - runUniversalModelChecks() below, which asks of every Model what the Model interface promises;
//   - the Model's own checks, if tests/checks/ModelChecks.inc lists any (it also says how to add them).
// Each Model leaves a 48 kHz, 24-bit mono WAV to listen to: render_test_<id>.wav unless --out names one. Prints a [PASS]
// or [FAIL] line per check and exits non-zero if any check fails.
//
// --list prints the ids and nothing else, to split a full run over several processes, each in its own directory because
// of the WAVs:
//   render_test --list | xargs -P 3 -I{} sh -c 'mkdir -p out/{} && cd out/{} && render_test --model {} > log.txt'

#include "DrumModel.h"
#include "ModelRegistry.h"
#include "TestAudioUtils.h"
#include "checks/ModelChecks.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace drum::test {
namespace {

struct ModelChecksEntry {
    const char* id;
    void (*run)(DrumModel& model, const ModelInfo& info, const std::string& wavPath);
};

constexpr ModelChecksEntry kModelChecks[] = {
#define MODEL_CHECKS(id, function) {id, &function},
#include "checks/ModelChecks.inc"
#undef MODEL_CHECKS
};

double toDb(double amplitudeRatio) { return db(amplitudeRatio * amplitudeRatio); }

// A Model may be a kick that is gone in 0.3 s, a closed hi-hat gone in 0.05, a cymbal that rings for ten seconds or a
// tone that never decays; it may be made of noise, and it may be quiet. So each check below measures against the
// Model's own Strike: this one, 137 samples into a 3 s render at 48 kHz.
struct Reference {
    static constexpr double kRate = 48000.0;
    static constexpr int kStrikeAt = 137;
    static constexpr float kVelocity = 0.8f;
    static constexpr double kSeconds = 3.0;

    std::vector<float> y;
    double peak = 0.0;
    double ringSeconds = 0.0;  // from the Strike to the last 10 ms within 40 dB of the loudest 10 ms
    int idleFrom = -1;         // the first block's start with isIdle() true after the Strike; -1 if none
};

Reference renderReference(DrumModel& model)
{
    Reference r;
    const int total = seconds(Reference::kSeconds, Reference::kRate);
    const ModelParams params = defaultParamsFor(model);
    model.prepare(Reference::kRate, 512);
    model.reset();
    r.y = renderBlocks(model, 512, total, {strike(Reference::kStrikeAt, Reference::kVelocity)}, [&](int start) {
        if (start > Reference::kStrikeAt && r.idleFrom < 0 && model.isIdle())
            r.idleFrom = start;
        return params;
    });
    r.peak = maxAbs(r.y, 0, total);

    const int window = seconds(0.01, Reference::kRate);
    std::vector<double> level;
    for (int at = Reference::kStrikeAt; at + window <= total; at += window)
        level.push_back(rms(r.y, at, at + window));
    const double loudest = *std::max_element(level.begin(), level.end());
    for (std::size_t i = 0; i < level.size(); ++i)
        if (level[i] > 0.01 * loudest)
            r.ringSeconds = double(i + 1) * 0.01;
    return r;
}

// Strikes a whole number of 10 ms apart, so that they fall at the same instants at 44.1 and 48 kHz.
struct RateTimeline {
    static constexpr double kFirst = 0.01;
    double spacing = 0.0;
    int strikes = 0;

    RateTimeline(double about, int count) : spacing(0.01 * std::round(100.0 * about)), strikes(count) {}
    double at(int i) const { return kFirst + spacing * i; }
    std::vector<ModelEvent> events(double rate) const
    {
        std::vector<ModelEvent> result;
        for (int i = 0; i < strikes; ++i)
            result.push_back(strike(seconds(at(i), rate), Reference::kVelocity));
        return result;
    }
};

// How far the ring falls, in dB, from the first quarter of each Strike's spacing to the last.
double decayDb(const std::vector<float>& y, const RateTimeline& timeline, double rate)
{
    const double quarter = 0.25 * timeline.spacing;
    double early = 0.0, late = 0.0;
    for (int i = 0; i < timeline.strikes; ++i) {
        const double t = timeline.at(i);
        early += std::pow(rms(y, seconds(t, rate), seconds(t + quarter, rate)), 2.0);
        late += std::pow(rms(y, seconds(t + 3.0 * quarter, rate), seconds(t + 4.0 * quarter, rate)), 2.0);
    }
    return db(early / std::max(late, 1e-30));
}

// The centroid of the power of all the Strikes, 20 Hz-20 kHz, and its relative standard error, from how much the Strikes
// differ from one another: nothing for a Model without noise.
struct Centroid {
    double hz = 0.0;
    double error = 0.0;
};

Centroid strikesCentroid(const std::vector<float>& y, const RateTimeline& timeline, double rate)
{
    std::vector<std::pair<double, double>> parts;  // each Strike's power, times its centroid and alone
    double weighted = 0.0, power = 0.0;
    for (int i = 0; i < timeline.strikes; ++i) {
        const int begin = seconds(timeline.at(i), rate), end = seconds(timeline.at(i + 1), rate);
        // Up to the next Strike, faded out over the last tenth, so that cutting a ringing Drum off isn't its sound.
        std::vector<float> one(y.begin() + begin, y.begin() + end);
        const int fade = (end - begin) / 10;
        for (int n = 0; n < fade; ++n)
            one[one.size() - 1 - std::size_t(n)] *= float(0.5 - 0.5 * std::cos(std::numbers::pi * n / fade));
        const Spectrum s = powerSpectrum(one, 0, end - begin, rate, false);
        const double e = bandEnergy(s, 20.0, 20000.0);
        parts.push_back({e * centroidHz(s, 20.0, 20000.0), e});
        weighted += parts.back().first;
        power += e;
    }
    Centroid c;
    c.hz = weighted / std::max(power, 1e-300);
    double variance = 0.0;
    for (const auto& [w, e] : parts)
        variance += std::pow(w - c.hz * e, 2.0);
    c.error = std::sqrt(variance) / std::max(weighted, 1e-300);
    return c;
}

void checkParamSpecs(const DrumModel& model)
{
    const auto specs = model.paramSpecs();
    std::string bad;
    std::string ids;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const ParamSpec& s = specs[i];
        ids += std::string(i > 0 ? ", " : "") + s.id;
        bool ok = *s.id != '\0' && *s.displayName != '\0' && s.defaultNorm >= 0.0f && s.defaultNorm <= 1.0f;
        ok = ok && findParam(specs, s.id) == int(i);  // no two alike
        if (s.kind == ParamKind::Float)
            ok = ok && s.maxValue > s.minValue;
        if (s.kind == ParamKind::Choice) {
            ok = ok && s.choices != nullptr && s.choiceCount > 0;
            for (int c = 0; ok && c < s.choiceCount; ++c)
                ok = s.choices[c] != nullptr && int(s.fromNorm(s.toNorm(float(c)))) == c;
        }
        if (!ok)
            bad += std::string(" ") + s.id;
    }
    check(specs.size() <= kMaxModelMods && bad.empty(),
          fmt("%.0f modifiers (at most 8), each with an id of its own, a name, a range and a default in it",
              double(specs.size())) +
              (specs.empty() ? "" : ": " + ids) + (bad.empty() ? "" : "; wrong:" + bad));
}

} // namespace

// What the Model interface promises of every Model, whatever it sounds like (DrumModel.h; PROJECT_SPEC.md §2 and §3).
// Passing this is enough for a new Model.
void runUniversalModelChecks(DrumModel& model, const ModelInfo& info)
{
    std::printf("\n-- universal checks --\n");
    const double sr = Reference::kRate;
    const int struck = Reference::kStrikeAt;
    const ModelParams standard = defaultParamsFor(model);

    std::size_t rendered = 0, nonFinite = 0;
    auto count = [&](std::vector<float> y) {
        rendered += y.size();
        nonFinite += countNonFinite(y);
        return y;
    };
    // At 48 kHz with the default sound, in blocks of 512.
    auto play = [&](const std::vector<ModelEvent>& events, int total) {
        return count(render(model, sr, 512, 512, total, events, standard));
    };

    checkParamSpecs(model);

    // ---- One Strike ----------------------------------------------------------------------------------------------
    const Reference ref = renderReference(model);
    count(ref.y);
    const std::vector<float>& one = ref.y;
    const int total = int(one.size());
    check(maxAbs(one, 0, struck) <= 1e-6 * ref.peak,
          fmt("silence before the Strike at sample %.0f: max|y| = %g", double(struck), maxAbs(one, 0, struck)));
    const double soonPeak = maxAbs(one, struck, struck + seconds(0.1, sr));
    const bool sounds = toDb(soonPeak) >= -60.0 && toDb(ref.peak) <= 12.0;
    check(sounds, fmt("sound after it: peak %.1f dBFS within 0.1 s, %.1f dBFS overall (-60 to +12), ringing for %.2f s",
                      toDb(soonPeak), toDb(ref.peak), ref.ringSeconds) +
                      (ref.ringSeconds > 0.99 * (Reference::kSeconds - 0.01) ? " or longer" : ""));
    check(ref.idleFrom < 0 || maxAbs(one, ref.idleFrom, total) <= 1e-5,
          ref.idleFrom < 0 ? std::string("isIdle() stays false while the Drum rings")
                           : fmt("isIdle() from %.2f s on, and only silence after that: max|y| = %g (<= 1e-5)",
                                 ref.idleFrom / sr, maxAbs(one, ref.idleFrom, total)));
    if (!sounds) {
        check(false, "the other universal checks need a Strike that sounds: not run");
        return;
    }

    // ---- The Choke -----------------------------------------------------------------------------------------------
    // While the Drum still rings well, and at the wave's largest swing within 20 ms: there a cut makes its full step,
    // where at a zero crossing it would hide.
    const int from = struck + seconds(std::clamp(0.25 * ref.ringSeconds, 0.008, 0.5), sr);
    int chokeAt = from;
    for (int n = from; n < from + seconds(0.02, sr); ++n)
        if (std::fabs(one[std::size_t(n)]) > std::fabs(one[std::size_t(chokeAt)]))
            chokeAt = n;
    const int again = chokeAt + seconds(0.4, sr) + 11;
    const int length = seconds(std::clamp(ref.ringSeconds, 0.03, 0.5), sr);  // how much of a Strike to compare
    const std::vector<float> choked =
        play({strike(struck, Reference::kVelocity), choke(chokeAt), strike(again, Reference::kVelocity)}, again + length);

    const double early = maxAbsDiff(choked, one, 0, chokeAt);
    check(early <= 1e-4, fmt("the Choke changes nothing before its own sample, %.0f: max|diff| = %g (<= 1e-4)",
                             double(chokeAt), early));
    const int ms = seconds(0.001, sr);
    const double kept = rms(choked, chokeAt, chokeAt + ms) / rms(one, chokeAt, chokeAt + ms);
    check(kept >= 0.8, fmt("the Choke ramps rather than cuts: its first ms keeps %.2f of the level (>= 0.8)", kept));
    const int stepFrom = std::max(chokeAt - 10 * ms, (struck + chokeAt) / 2);
    const double naturalStep = maxStep(one, stepFrom, chokeAt + 10 * ms);
    const double chokeStep = maxStep(choked, chokeAt, chokeAt + 20 * ms);
    check(chokeStep <= 1.5 * naturalStep,
          fmt("the Choke doesn't click: its largest step is %.2f of the unchoked ring's (<= 1.5)",
              chokeStep / naturalStep));
    const double chokedShare = rms(choked, chokeAt, chokeAt + 300 * ms) / rms(one, chokeAt, chokeAt + 300 * ms);
    check(chokedShare * chokedShare <= 0.995,
          fmt("the Choke quiets the Drum: %.2f dB over the 0.3 s after it, against no Choke (<= -0.02)",
              toDb(chokedShare)));
    const double before = rms(one, std::max(struck, chokeAt - 10 * ms), chokeAt);
    const double left = toDb(rms(choked, chokeAt + 250 * ms, chokeAt + 350 * ms) / before);
    check(left <= -40.0, fmt("the Choke silences the Drum: %.0f dB under the level at the Choke, 0.25-0.35 s later "
                             "(<= -40)", std::max(left, -200.0)));
    // By level, not by sample: noise has moved on since the first Strike. A Choke that outlasts the Strike shows most in
    // the second half of the ring.
    const int half = length / 2;
    auto recovery = [&](int begin, int end) {
        return toDb(rms(choked, again + begin, again + end) / rms(one, struck + begin, struck + end));
    };
    const double firstHalf = recovery(0, half), secondHalf = recovery(half, length);
    check(std::fabs(firstHalf) <= 3.0 && std::fabs(secondHalf) <= 3.0,
          fmt("a Strike after the Choke sounds as on an unchoked Drum: %+.2f dB over the first %.3f s", firstHalf, half / sr) +
              fmt(", %+.2f dB over the next (each within 3 dB)", secondHalf));

    // ---- Block sizes, reset() -------------------------------------------------------------------------------------
    // Every event lies inside a block at each size, and the blocks of 64 and of 512 that hold it start at different
    // samples, so an event moved to its block's start shows. The Choke comes 6 ms after a Strike, while even the
    // shortest Drum still rings. Each run is prepared for its own block size, as a host would.
    const std::vector<ModelEvent> busy = {strike(137, 0.8f), strike(5333, 0.5f), strike(9001, 1.0f),
                                          strike(20100, 0.7f), choke(20403), strike(30013, 0.6f)};
    const int busyTotal = seconds(1.0, sr);
    const std::vector<float> y512 = play(busy, busyTotal);
    // Straight after that render, so that whatever reset() forgets is still there: no prepare() in between.
    model.reset();
    const std::vector<float> yReset = count(renderBlocks(model, 512, busyTotal, busy, [&](int) { return standard; }));
    check(maxAbsDiff(yReset, y512, 0, busyTotal) == 0.0,
          fmt("reset() alone gives the same render again, sample for sample: max|diff| = %g",
              maxAbsDiff(yReset, y512, 0, busyTotal)));
    for (int block : {64, 73}) {
        const std::vector<float> yb = count(render(model, sr, block, block, busyTotal, busy, standard));
        const double d = maxAbsDiff(yb, y512, 0, busyTotal);
        check(d <= 1e-4, fmt("blocks of %.0f against 512, Strikes and a Choke off the boundaries: max|diff| = %g "
                             "(<= 1e-4)", double(block), d));
    }

    // ---- Sample rates ---------------------------------------------------------------------------------------------
    auto atRate = [&](const RateTimeline& timeline, double rate) {
        return count(render(model, rate, 512, 512, seconds(timeline.at(timeline.strikes), rate), timeline.events(rate),
                            standard));
    };
    // One Strike of a Model made of noise is only one draw of it, so average over enough of them that chance stays far
    // inside the 3%: 24, and if those differ much, as many as they say it takes. (A Model that plays the same noise at
    // every Strike gives this nothing to average.)
    constexpr double kChance = 0.0075;
    Centroid centroid48, centroid44;
    int draws = 24;
    for (bool enough = false; !enough;) {
        const RateTimeline many(std::clamp(ref.ringSeconds, 0.06, 0.15), draws);
        centroid48 = strikesCentroid(atRate(many, 48000.0), many, 48000.0);
        centroid44 = strikesCentroid(atRate(many, 44100.0), many, 44100.0);
        const double chance = std::hypot(centroid48.error, centroid44.error);
        enough = draws > 24 || chance <= kChance;
        if (!enough)
            draws = int(std::min(384.0, std::ceil(24.0 * std::pow(chance / kChance, 2.0)))) + 1;
    }
    const double moved = centroid44.hz / centroid48.hz - 1.0;
    check(std::fabs(moved) <= 0.03,
          fmt("spectral centroid: %.1f Hz at 44.1 kHz, %.1f Hz at 48 kHz, %+.2f%% (within 3%%)", centroid44.hz,
              centroid48.hz, 100.0 * moved) + fmt(", over %.0f Strikes", double(draws)));
    // A decay counted in samples of the wrong rate changes the fall in dB by 8.8%.
    const double ring = std::clamp(ref.ringSeconds, 0.02, 1.8);
    const RateTimeline whole(ring, std::clamp(int(std::lround(2.4 / ring)), 2, 24));
    const double decay48 = decayDb(atRate(whole, 48000.0), whole, 48000.0);
    const double decay44 = decayDb(atRate(whole, 44100.0), whole, 44100.0);
    const double tolerance = std::max(0.5, 0.06 * std::fabs(decay48));
    check(std::fabs(decay44 - decay48) <= tolerance,
          fmt("decay: the ring falls %.2f dB at 44.1 kHz, %.2f dB at 48 kHz (within %.2f dB)", decay44, decay48,
              tolerance));

    // ---- A roll ---------------------------------------------------------------------------------------------------
    // Ten Strikes can add up to ten times one, +20 dB, only if every one lands in phase. A stable Model stays under
    // that, and is quieter once the roll is over.
    const int gap = seconds(std::clamp(0.25 * ref.ringSeconds, 0.04, 0.25), sr) + 17;
    std::vector<ModelEvent> roll;
    for (int i = 0; i < 10; ++i)
        roll.push_back(strike(struck + i * gap, 1.0f));
    const int last = roll.back().sampleOffset;
    const std::vector<float> ten = play(roll, last + seconds(0.6, sr));
    const std::vector<float> hard = play({strike(struck, 1.0f)}, struck + seconds(0.6, sr));
    const double rollDb = toDb(maxAbs(ten, 0, int(ten.size())) / maxAbs(hard, 0, int(hard.size())));
    const double tailStart = rms(ten, last, last + 100 * ms), tailEnd = rms(ten, last + 500 * ms, last + 600 * ms);
    check(rollDb <= 20.0 && tailEnd <= 1.05 * tailStart,
          fmt("ten full-velocity Strikes %.3f s apart peak %+.1f dB over one (<= +20), and don't grow afterwards", gap / sr,
              rollDb));

    // ---- Events the Model has no use for --------------------------------------------------------------------------
    // Before the Strike and while it rings: a type from the future, a control from the future, no hand on the Drum, and
    // a hand let go that wasn't there. A pedal means something to a hi-hat, so only the others must ignore it.
    const int span = std::min(total, struck + length);
    const int middle = struck + length / 3;
    auto differs = [&](std::vector<ModelEvent> extra) {
        std::vector<ModelEvent> events;
        for (ModelEvent e : extra) {
            e.sampleOffset = 41;
            events.push_back(e);
        }
        events.push_back(strike(struck, Reference::kVelocity));
        for (ModelEvent e : extra) {
            e.sampleOffset = middle;
            events.push_back(e);
        }
        return maxAbsDiff(play(events, span), one, 0, span);
    };
    auto control = [](ControlId id, float value) {
        ModelEvent e;
        e.type = ModelEventType::Control;
        e.velocity = value;
        e.controlId = id;
        return e;
    };
    ModelEvent unknown;
    unknown.type = static_cast<ModelEventType>(200);
    ModelEvent release;
    release.type = ModelEventType::Release;
    std::vector<std::pair<const char*, ModelEvent>> idle = {
        {"an unknown type", unknown},
        {"an unknown Control", control(static_cast<ControlId>(200), 1.0f)},
        {"a Choke pressure of 0", control(ControlId::ChokePressure, 0.0f)},
        {"a Release with no Choke held", release}};
    if (info.category != SlotCategory::HiHat) {
        idle.push_back({"a pedal pressed", control(ControlId::PedalPosition, 0.0f)});
        idle.push_back({"a pedal let up", control(ControlId::PedalPosition, 1.0f)});
    }
    std::string heeded, ignored;
    double worstIgnored = 0.0;
    for (const auto& [name, event] : idle) {
        const double d = differs({event});
        worstIgnored = std::max(worstIgnored, d);
        ignored += std::string(ignored.empty() ? "" : ", ") + name;
        if (d > 1e-4)
            heeded += std::string(heeded.empty() ? "" : ", ") + name;
    }
    check(heeded.empty(), "ignored before the Strike and during the ring: " + ignored +
                              fmt("; max|diff| = %g (<= 1e-4)", worstIgnored) +
                              (heeded.empty() ? "" : "; NOT ignored: " + heeded));
    // Full hand pressure may damp the Drum, or do nothing in a Model without it. It is no Strike.
    ModelEvent press = control(ControlId::ChokePressure, 1.0f);
    press.sampleOffset = middle;
    const std::vector<float> pressed = play({strike(struck, Reference::kVelocity), press}, span);
    const double pressedDb = toDb(rms(pressed, middle, span) / rms(one, middle, span));
    check(pressedDb <= 0.1, fmt("full Choke pressure adds nothing to the ring: %+.2f dB (<= +0.1)", pressedDb));

    // ---- Every modifier at its ends ---------------------------------------------------------------------------------
    std::vector<std::pair<std::string, ModelParams>> extremes;
    const auto specs = model.paramSpecs();
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const int steps = specs[i].kind == ParamKind::Choice ? std::max(1, specs[i].choiceCount - 1) : 1;
        for (int step = 0; step <= steps; ++step) {
            ModelParams p = standard;
            p.mods[i] = float(step) / float(steps);
            extremes.push_back({std::string(specs[i].id) + fmt(" at %.3g", double(specs[i].fromNorm(p.mods[i]))), p});
        }
    }
    for (float end : {0.0f, 1.0f}) {
        ModelParams p = standard;
        p.mods.fill(end);
        extremes.push_back({fmt("every modifier at normalized %.0f", double(end)), p});
        p = standard;
        p.tuneSemitones = end > 0.0f ? 12.0f : -12.0f;
        extremes.push_back({fmt("Tune %+.0f", double(p.tuneSemitones)), p});
        p = standard;
        p.decay = end > 0.0f ? 4.0f : 0.25f;
        extremes.push_back({fmt("Decay x%.2f", double(p.decay)), p});
    }
    const std::vector<ModelEvent> brief = {strike(137, 1.0f), strike(4801, 1.0f), choke(9600), release};
    double loudest = 0.0;
    std::string loudestName;
    for (const auto& [name, p] : extremes) {
        const std::vector<float> y = count(render(model, sr, 512, 512, seconds(0.25, sr), brief, p));
        const double peak = maxAbs(y, 0, int(y.size())) / maxAbs(hard, 0, int(hard.size()));
        if (peak > loudest) {
            loudest = peak;
            loudestName = name;
        }
    }
    check(toDb(loudest) <= 40.0,
          fmt("bounded at both ends of every modifier, of Tune and of Decay (%.0f renders): at most %+.1f dB over the "
              "default sound (<= +40), with ", double(extremes.size()), toDb(loudest)) + loudestName);

    check(nonFinite == 0, fmt("no NaN/Inf in any of these renders (%.0f samples, %.0f bad)", double(rendered),
                              double(nonFinite)));
}

namespace {

// Something to listen to from any Model: a soft, a medium and a hard Strike, a short roll, and a hard Strike choked.
void writeAudition(DrumModel& model, const std::string& wavPath)
{
    const double sr = 48000.0;
    std::vector<ModelEvent> events = {strike(seconds(0.05, sr), 0.3f), strike(seconds(0.80, sr), 0.6f),
                                      strike(seconds(1.55, sr), 1.0f)};
    for (int i = 0; i < 8; ++i)
        events.push_back(strike(seconds(2.55 + 0.11 * i, sr), i % 4 == 0 ? 0.7f : 0.4f));
    events.push_back(strike(seconds(3.70, sr), 1.0f));
    events.push_back(choke(seconds(3.95, sr)));
    const std::vector<float> y = render(model, sr, 512, 512, seconds(4.5, sr), events);
    if (writeWav24(wavPath, y, int(sr)))
        std::printf("wrote %s: Strikes at velocity 0.3, 0.6 and 1, a roll, and a choked Strike\n", wavPath.c_str());
    else
        check(false, "write " + wavPath);
}

void checkModel(const std::string& modelId, const std::string& outPath)
{
    std::printf("\n==== %s ====\n", modelId.c_str());
    std::string error;
    const auto model = ModelRegistry::create(modelId, &error);
    check(model != nullptr, "create(\"" + modelId + "\")" + (model ? "" : ": " + error));
    const ModelInfo* info = ModelRegistry::find(modelId);
    if (!model || info == nullptr)
        return;
    const std::string wav = outPath.empty() ? "render_test_" + modelId + ".wav" : outPath;
    runUniversalModelChecks(*model, *info);
    writeAudition(*model, wav);
    for (const ModelChecksEntry& entry : kModelChecks)
        if (modelId == entry.id)
            entry.run(*model, *info, wav);
}

int run(const std::string& onlyModel, const std::string& outPath)
{
    std::printf("-- registry --\n");
    std::vector<std::string> ids;
    for (const ModelInfo& info : ModelRegistry::list()) {
        std::printf("  %-18s %-20s %s\n", info.id.c_str(), info.displayName.c_str(), info.usesGpu ? "GPU" : "CPU");
        ids.push_back(info.id);
    }
    const auto listed = [&ids](const std::string& id) { return std::find(ids.begin(), ids.end(), id) != ids.end(); };
    for (const char* expected : {"sine", "modal_cymbal_cpu", "modal_cymbal"})
        check(listed(expected), std::string("registry lists \"") + expected + "\"");
    std::string orphans;
    for (const ModelChecksEntry& entry : kModelChecks)
        if (!listed(entry.id))
            orphans += std::string(" ") + entry.id;
    check(orphans.empty(), "every Model that ModelChecks.inc names is registered" + (orphans.empty() ? "" : ":" + orphans));
    if (!onlyModel.empty()) {
        if (onlyModel != "sine" && onlyModel != "modal_cymbal_cpu" && onlyModel != "modal_cymbal")
            check(listed(onlyModel), "registry lists \"" + onlyModel + "\"");
        ids = {onlyModel};
    }

    std::string unknownError;
    const auto unknown = ModelRegistry::create("nonexistent_model", &unknownError);
    check(unknown == nullptr && !unknownError.empty(),
          "create(\"nonexistent_model\") fails cleanly: " + (unknownError.empty() ? "<no message>" : unknownError));
    runInterfaceChecks();

    for (const std::string& modelId : ids)
        checkModel(modelId, outPath);

    if (failures() > 0) {
        std::printf("\nrender_test: %d check(s) FAILED\n", failures());
        return 1;
    }
    std::printf("\nrender_test: all checks passed\n");
    return 0;
}

} // namespace
} // namespace drum::test

int main(int argc, char** argv)
{
    std::string onlyModel;
    std::string outPath;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc)
            onlyModel = argv[++i];
        else if (arg == "--out" && i + 1 < argc)
            outPath = argv[++i];
        else if (arg == "--list" && argc == 2) {
            for (const drum::ModelInfo& info : drum::ModelRegistry::list())
                std::printf("%s\n", info.id.c_str());
            return 0;
        } else {
            std::fprintf(stderr, "usage: render_test [--model <id> [--out <path.wav>]]\n       render_test --list\n");
            return 2;
        }
    }
    if (!outPath.empty() && onlyModel.empty()) {
        std::fprintf(stderr, "render_test: --out needs --model\n");
        return 2;
    }
    return drum::test::run(onlyModel, outPath);
}
