// The drum shells' own checks (drum-kit ticket 06): level at full velocity, what every modifier does and that no setting
// of them blows up, the pitch dive, Strike positions and articulations, the cross-stick against the recording, the snare
// wires, the sympathetic input, and any sample rate or block size.

#include "Excitation.h"
#include "ModelRegistry.h"
#include "ShellData.h"
#include "ShellModel.h"
#include "TestAudioUtils.h"
#include "checks/ModelChecks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <string>
#include <vector>

namespace drum::test {
namespace {

constexpr double kRate = 48000.0;
constexpr int kAt = 480;  // the Strike's sample, unless a check says otherwise

ModelEvent strikeAs(int sample, float velocity, Articulation articulation, float radius = 0.0f)
{
    ModelEvent e = strike(sample, velocity);
    e.articulation = articulation;
    e.strikeRadius = radius;
    return e;
}

std::vector<float> play(DrumModel& model, const ModelEvent& event, const ModelParams& params, double length = 0.5,
                        double rate = kRate)
{
    return render(model, rate, 512, 512, event.sampleOffset + seconds(length, rate), {event}, params);
}

double rmsDb(const std::vector<float>& y, int begin, int end) { return 2.0 * db(rms(y, begin, end)); }

// Octave bands from 31.25 Hz up, in dB, over the whole render.
constexpr std::size_t kOctaves = 9;
std::array<double, kOctaves> octaves(const std::vector<float>& y, double rate = kRate)
{
    const Spectrum s = powerSpectrum(y, 0, int(y.size()), rate, false);
    std::array<double, kOctaves> bands;
    for (std::size_t b = 0; b < kOctaves; ++b)
        bands[b] = db(bandEnergy(s, 31.25 * std::exp2(double(b)), 31.25 * std::exp2(double(b + 1))) /
                      (double(s.fftSize) * rate));
    return bands;
}

// The furthest apart two renders are in an octave that is within `floorDb` of the louder one's total.
double furthestOctave(const std::array<double, kOctaves>& a, const std::array<double, kOctaves>& b, double floorDb,
                      std::size_t count = kOctaves)
{
    const double loudest = std::max(*std::max_element(a.begin(), a.end()), *std::max_element(b.begin(), b.end()));
    double most = 0.0;
    for (std::size_t i = 0; i < count; ++i)
        if (std::max(a[i], b[i]) > loudest - floorDb)
            most = std::max(most, std::fabs(a[i] - b[i]));
    return most;
}

// ---- Modifiers ----------------------------------------------------------------------------------------------------------

void checkModifiers(DrumModel& model, const std::string& id)
{
    const auto specs = model.paramSpecs();
    // Fixed meanings: hosts and saved kits go by these names and this order.
    constexpr const char* kNames[3][8] = {
        {"beater", "muffling", "position", "pitch_dive", "mic_blend", "snare_wires", "wire_tension", "crack"},
        {"beater", "muffling", "position", "pitch_dive", "resonant_body", "snare_wires", "wire_tension", "crack"},
        {"beater", "muffling", "position", "pitch_dive", "resonant_body", "bottom_head", "evenness", "crack"}};
    const auto& names = kNames[id == "shell_kick" ? 0 : id == "shell_snare" ? 1 : 2];
    bool named = specs.size() == 8;
    for (std::size_t i = 0; named && i < 8; ++i)
        named = std::string(specs[i].id) == names[i];
    check(named, "its 8 modifiers, in their order");
    if (!named)
        return;

    std::string text;
    double least = 1e9;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        ModelParams low = defaultParamsFor(model);
        if (std::string(specs[i].id) == "wire_tension")
            set(model, low, "snare_wires", 0.75f);
        ModelParams high = low;
        low.mods[i] = 0.0f;   // Stick, for the beater
        high.mods[i] = 1.0f;  // Mallet
        const ModelEvent hard = strike(kAt, 1.0f);
        const auto a = play(model, hard, low), b = play(model, hard, high);
        // The dive moves the pitch, not the balance.
        double change;
        const char* unit = " dB";
        if (std::string(specs[i].id) == "pitch_dive") {
            const int end = kAt + seconds(0.12, kRate);
            change = 0.05 * 1200.0 * std::log2(dominantFrequency(b, kAt, end, kRate, 40.0, 320.0, 0.1) /
                                               dominantFrequency(a, kAt, end, kRate, 40.0, 320.0, 0.1));
            unit = " (x20 cents)";
        } else if (std::string(specs[i].id) == "evenness") {
            // Nor does this: it pulls the overtones' pairs apart, over and under where they were.
            std::vector<float> off(a);
            for (std::size_t n = 0; n < off.size(); ++n)
                off[n] -= b[n];
            const int end = int(a.size());
            change = 10.0 * rms(off, kAt, end) / rms(b, kAt, end);
            unit = " (x10 % of the sound)";
        } else {
            change = furthestOctave(octaves(a), octaves(b), 50.0);
        }
        least = std::min(least, change);
        text += std::string(i == 0 ? "" : ", ") + specs[i].id + fmt(" %.1f", change) + unit;
    }
    check(least >= 1.0, "each modifier, from one end to the other, moves some octave by 1 dB or more: " + text);
}

// Every corner of the modifiers' cube, with Tune and Decay at an end too, under hard Strikes of every kind, a roll, and
// sound from the kit.
void checkCorners(DrumModel& model)
{
    std::vector<ModelEvent> events;
    for (int i = 0; i < 6; ++i)
        events.push_back(strike(480 + 1200 * i, 1.0f));
    events.push_back(strikeAs(8400, 1.0f, Articulation::Rimshot));
    events.push_back(strikeAs(10800, 1.0f, Articulation::Edge));
    events.push_back(strikeAs(13200, 1.0f, Articulation::CrossStick));
    std::vector<float> kit(512);
    for (std::size_t n = 0; n < kit.size(); ++n)
        kit[n] = float(std::sin(2.0 * std::numbers::pi * 187.5 * double(n) / kRate));  // two whole cycles a block
    auto* sympathetic = dynamic_cast<SympatheticInput*>(&model);

    constexpr int kLength = 16896;  // 33 blocks
    double loudest = 0.0;
    std::size_t bad = 0;
    int worst = 0;
    for (int corner = 0; corner < 256; ++corner) {
        ModelParams p = defaultParamsFor(model);
        for (int i = 0; i < 8; ++i)
            p.mods[std::size_t(i)] = (corner >> i & 1) != 0 ? 1.0f : 0.0f;
        p.tuneSemitones = corner % 3 == 0 ? -24.0f : corner % 3 == 1 ? 24.0f : 0.0f;
        p.decay = corner % 5 < 2 ? 4.0f : 0.25f;
        model.prepare(kRate, 512);
        model.reset();
        const auto y = renderBlocks(model, 512, kLength, events, [&](int) {
            sympathetic->setSympatheticInput(kit.data());
            return p;
        });
        bad += countNonFinite(y);
        const double peak = maxAbs(y, 0, kLength);
        if (peak > loudest) {
            loudest = peak;
            worst = corner;
        }
    }
    const auto normal = render(model, kRate, 512, 512, kLength, events);
    const double over = 2.0 * db(loudest / maxAbs(normal, 0, kLength));
    check(bad == 0 && over <= 30.0,
          "bounded at all 256 corners of the modifiers, with Tune, Decay and a full-scale kit: at most" +
              fmt(" %+.1f dB over the default sound (<= +30), at corner %.0f", over, double(worst)));
}

// ---- The heads -----------------------------------------------------------------------------------------------------------

void checkDive(DrumModel& model, bool kick)
{
    ModelParams p = defaultParamsFor(model);
    if (drum::findParam(model.paramSpecs(), "snare_wires") >= 0)
        set(model, p, "snare_wires", 0.0f);
    // In cents over the same Strike without the dive, from `begin` to `end` seconds after it.
    const auto sharp = [&](float dive, float velocity, double begin, double end) {
        const auto pitch = [&](float amount) {
            set(model, p, "pitch_dive", amount);
            const auto y = play(model, strike(kAt, velocity), p, 0.6);
            return dominantFrequency(y, kAt + seconds(begin, kRate), kAt + seconds(end, kRate), kRate, 40.0, 320.0, 0.05);
        };
        return 1200.0 * std::log2(pitch(dive) / pitch(0.0f));
    };
    const double real = sharp(0.5f, 1.0f, 0.0, 0.12), twice = sharp(1.0f, 1.0f, 0.0, 0.12);
    check(real >= 5.0 && twice > 1.5 * real,
          fmt("the pitch dive: a full Strike starts %.1f cents sharp (>= 5), %.1f with the modifier at 1 (> 1.5x)", real, twice));
    // The kick is loud enough for even a soft Strike to stretch its head, but not for long.
    const double from = kick ? 0.12 : 0.0, soft = sharp(0.5f, 0.3f, from, from + 0.12), hard = sharp(0.5f, 1.0f, from, from + 0.12);
    const double late = sharp(0.5f, 1.0f, 0.4, 0.6);
    check(soft < 0.5 * hard && std::fabs(late) < 0.25 * real,
          fmt("a soft one %.1f where a full one is %.1f (< half), and by 0.4 s that has come down to %.1f (< a quarter of the start)", soft, hard, late));
}

void checkPositions(DrumModel& model)
{
    ModelParams p = defaultParamsFor(model);
    const auto center = play(model, strikeAs(kAt, 0.8f, Articulation::Center), p);
    const auto standard = play(model, strike(kAt, 0.8f), p);
    const auto edge = play(model, strikeAs(kAt, 0.8f, Articulation::Edge), p);
    const auto far = play(model, strikeAs(kAt, 0.8f, Articulation::Center, 0.85f), p);
    set(model, p, "position", 0.85f);
    const auto moved = play(model, strikeAs(kAt, 0.8f, Articulation::Center), p);
    const auto told = play(model, strikeAs(kAt, 0.8f, Articulation::Center, 0.05f), p);
    check(center == standard && edge == far && edge == moved && told == center,
          "Default is Center, Edge is radius 0.85, the modifier moves a Strike that names no radius, and a named one wins: "
          "bit for bit");
    set(model, p, "position", 0.9f);
    const auto outer = play(model, strikeAs(kAt, 0.8f, Articulation::Center), p);
    check(outer != moved, "the modifier still moves the stick between 0.85 and 0.9");
    const int end = int(center.size());
    // The lowest Mode has no node but the hoop, and is weakest there.
    const double centerDb = rmsDb(center, kAt, end), edgeDb = rmsDb(edge, kAt, end);
    const double change = furthestOctave(octaves(center), octaves(edge), 45.0);
    check(edgeDb < centerDb - 3.0 && change > 3.0,
          fmt("an Edge Strike is %.1f dB under a Center one (> 3) and another sound: up to %.1f dB in an octave", centerDb - edgeDb, change));
}

void checkArticulations(DrumModel& model, bool kick)
{
    const ModelParams p = defaultParamsFor(model);
    const auto center = play(model, strikeAs(kAt, 0.9f, Articulation::Center), p);
    const auto rimshot = play(model, strikeAs(kAt, 0.9f, Articulation::Rimshot), p);
    const auto crossStick = play(model, strikeAs(kAt, 0.9f, Articulation::CrossStick), p);
    if (kick) {
        check(rimshot == center && crossStick == center, "a kick has no hoop to strike: Rimshot and CrossStick are Center");
        return;
    }
    const auto band = [](const std::vector<float>& y) { return db(bandEnergy(powerSpectrum(y, 0, int(y.size()), kRate, false), 400.0, 2500.0)); };
    check(band(rimshot) > band(center) + 3.0,
          fmt("a Rimshot has %.1f dB more between 400 Hz and 2.5 kHz than a Center Strike (> 3)", band(rimshot) - band(center)));
    const double peak = 2.0 * db(maxAbs(crossStick, 0, int(crossStick.size())) / maxAbs(center, 0, int(center.size())));
    check(std::fabs(peak) < 8.0, fmt("a cross-stick peaks within 8 dB of a Center Strike: %+.1f dB", peak));
}

// ---- The snare -----------------------------------------------------------------------------------------------------------

void checkCrossStick(DrumModel& model)
{
    ModelParams p = defaultParamsFor(model);
    const auto center = play(model, strikeAs(kAt, 0.9f, Articulation::Center), p);
    const auto stick = play(model, strikeAs(kAt, 0.9f, Articulation::CrossStick), p);
    const int begin = kAt - 96, end = begin + seconds(0.3, kRate);  // from 2 ms before the Strike
    const double under = rmsDb(center, begin, end) - rmsDb(stick, begin, end);
    // The user's choice by ear, 7.5 dB under the level that it had. The recorded one is further down, by 14.5 dB.
    check(std::fabs(under - 7.7) <= 1.0,
          fmt("a cross-stick is %.2f dB under a Center Strike in 300 ms RMS at velocity 0.9 (7.7 +- 1)", under));

    const Spectrum s = powerSpectrum(stick, begin, end, kRate, false);
    const double high = db(bandEnergy(s, 5000.0, 24000.0) / bandEnergy(s, 0.0, 24000.0));
    check(high >= -12.0, fmt("and has its knock: %.1f dB of its energy is above 5 kHz (>= -12; the recording -10.0)", high));
    double loudest = 0.0;
    const int window = seconds(0.01, kRate);
    for (int n = begin; n + window <= end; n += 12)
        loudest = std::max(loudest, rms(stick, n, n + window));
    const double crest = 2.0 * db(maxAbs(stick, begin, end) / loudest);
    check(crest >= 10.0 && crest <= 14.0,
          fmt("and its snap: the peak is %.1f dB over the loudest 10 ms (10 to 14; the recording 11.6)", crest));

    // The hoop's Modes start at their recorded phases. The first 5 ms against the table, resynthesized with them and
    // without.
    set(model, p, "snare_wires", 0.0f);
    const auto dry = play(model, strikeAs(kAt, 1.0f, Articulation::CrossStick), p);
    double withPhase = 0.0, withoutPhase = 0.0, own = 0.0, ofWith = 0.0, ofWithout = 0.0;
    for (int n = 0; n < seconds(0.005, kRate); ++n) {
        double a = 0.0, b = 0.0;
        for (const auto& m : shells::snareHoop()) {
            const double t = double(n) / kRate, level = m.level * std::exp(-m.decayPerSecond * t);
            a += level * std::cos(2.0 * std::numbers::pi * m.freqHz * t + m.phaseRad);
            b += level * std::cos(2.0 * std::numbers::pi * m.freqHz * t);
        }
        const double y = double(dry[std::size_t(kAt + n)]);
        withPhase += a * y;
        withoutPhase += b * y;
        own += y * y;
        ofWith += a * a;
        ofWithout += b * b;
    }
    withPhase /= std::sqrt(own * ofWith);
    withoutPhase /= std::sqrt(own * ofWithout);
    check(withPhase >= 0.8 && std::fabs(withoutPhase) <= 0.5,
          fmt("phase_rad is honoured: its first 5 ms correlate %.2f with the Mode table (>= 0.8), %.2f with the phases left out (<= 0.5)",
              withPhase, withoutPhase));
}

// What the recorded drum does and a plain product of velocity and Modes doesn't (Virtuosity Drums' 36 center layers at their
// real levels; .scratch/drum-kit/prototypes/snare-v3/).
void checkRecordedSnare(DrumModel& model)
{
    const ModelParams p = defaultParamsFor(model);
    const auto level = [&](float velocity) { return rmsDb(play(model, strike(kAt, velocity), p), kAt, kAt + seconds(0.4, kRate)); };
    const double full = level(1.0f), half = full - level(0.5f), ghost = full - level(0.1f);
    check(half >= 11.0 && half <= 15.0 && ghost >= 25.0 && ghost <= 32.0,
          fmt("half velocity is %.1f dB under full (11 to 15; recorded 13), a ghost note at 0.1 %.1f dB (25 to 32)", half, ghost));

    // The stick drives the head away from the mic.
    const auto y = play(model, strike(kAt, 0.7f), p);
    const double peak = maxAbs(y, 0, int(y.size()));
    int first = kAt;
    while (first < int(y.size()) && std::fabs(double(y[std::size_t(first)])) < 0.05 * peak)
        ++first;
    double early = 0.0;
    for (int n = first; n < first + seconds(0.4e-3, kRate); ++n)
        early += double(y[std::size_t(n)]);
    check(early < 0.0, "a Strike starts with the head going away from the mic, as recorded");

    // The wires land after they were thrown: later than the crack, and gone long before the head. Above 3 kHz, where they
    // are all that differs: below it, the head itself rings otherwise with the wires on it.
    ModelParams off = p;
    set(model, off, "snare_wires", 0.0f);
    const auto dry = play(model, strike(kAt, 0.7f), off);
    std::vector<float> wires(y.size());
    for (std::size_t n = 0; n < y.size(); ++n)
        wires[n] = y[n] - dry[n];
    const auto during = [&](double a, double b) {
        const int from = kAt + seconds(a, kRate), to = kAt + seconds(b, kRate);
        return db(bandEnergy(powerSpectrum(wires, from, to, kRate, false), 3000.0, 20000.0) / double(to - from));
    };
    const double rise = during(0.012, 0.03) - during(0.0, 0.003), fall = during(0.012, 0.03) - during(0.15, 0.2);
    check(rise >= 3.0 && fall >= 10.0,
          fmt("the wires build up: %.1f dB louder at 12 to 30 ms than in the first 3 (>= 3), and %.1f dB down after 150 (>= 10)", rise, fall));

    // Wires all the way up and loose still come to rest.
    ModelParams most = p;
    set(model, most, "snare_wires", 1.0f);
    set(model, most, "wire_tension", 0.0f);
    model.prepare(kRate, 512);
    model.reset();
    std::vector<float> block(512);
    const ModelEvent event = strike(0, 1.0f);
    int blocks = 0;
    model.render(block.data(), 512, {&event, 1}, most);
    while (!model.isIdle() && ++blocks < int(12.0 * kRate / 512.0))
        model.render(block.data(), 512, {}, most);
    check(model.isIdle(), fmt("wires all the way up and loose come to rest: idle after %.1f s", double(blocks) * 512.0 / kRate));
}

// Where the energy of a recorded Strike is: five bands by four windows, against the whole of its first 250 ms, and how much
// louder 3 to 15 ms are than the first 3. An average over the hit hides all of this (snare-v4). 120 Hz to 16 kHz.
struct RecordedCourse {
    float velocity;
    double swell;
    double cells[5][4];
};
constexpr double kCourseBands[6] = {120.0, 350.0, 1000.0, 3000.0, 8000.0, 16000.0};
constexpr double kCourseTimes[5] = {0.0, 0.003, 0.015, 0.06, 0.25};
constexpr RecordedCourse kRecordedCourses[] = {
    {0.25f, 1.3, {{5.9, 8.0, -2.5, -24.7}, {2.4, 1.8, -7.9, -29.1}, {-8.2, -8.4, -12.0, -29.6}, {-16.1, -12.3, -10.5, -30.4}, {-27.1, -20.8, -17.9, -38.5}}},
    {0.50f, 1.9, {{5.0, 7.8, -2.5, -24.0}, {2.2, 2.4, -6.3, -25.5}, {-7.6, -9.1, -11.5, -27.2}, {-15.8, -15.2, -11.8, -28.5}, {-27.3, -26.0, -19.2, -36.0}}},
    {0.88f, 1.2, {{5.0, 7.6, -2.4, -25.2}, {3.1, 2.8, -5.7, -26.1}, {-5.2, -9.5, -13.4, -27.0}, {-13.6, -16.3, -13.3, -27.7}, {-25.4, -31.9, -20.8, -35.2}}},
};

void checkCourse(DrumModel& model)
{
    const ModelParams p = defaultParamsFor(model);
    for (const RecordedCourse& recorded : kRecordedCourses) {
        const auto y = play(model, strike(kAt, recorded.velocity), p);
        const double threshold = 0.12 * maxAbs(y, 0, int(y.size()));
        int first = 0;
        while (std::fabs(double(y[std::size_t(first)])) <= threshold)
            ++first;
        const auto during = [&](const std::vector<float>& z, double a, double b) { return rmsDb(z, first + seconds(a, kRate), first + seconds(b, kRate)); };
        const double whole = during(y, 0.0, 0.25), swell = during(y, 0.003, 0.015) - during(y, 0.0, 0.003);
        double sum = 0.0, worst = 0.0;
        int counted = 0;
        for (std::size_t b = 0; b < 5; ++b) {
            std::vector<float> z = y;
            for (int pass = 0; pass < 2; ++pass) {  // there and back: no delay
                excitation::Biquad high = excitation::Biquad::highPass(kCourseBands[b], kRate), low = excitation::Biquad::lowPass(kCourseBands[b + 1], kRate);
                for (float& x : z)
                    x = float(low.process(high.process(double(x))));
                std::reverse(z.begin(), z.end());
            }
            for (std::size_t w = 0; w < 4; ++w) {
                if (recorded.cells[b][w] < -32.0)
                    continue;  // too quiet to hear under the rest
                const double miss = std::fabs(during(z, kCourseTimes[w], kCourseTimes[w + 1]) - whole - recorded.cells[b][w]);
                sum += miss;
                worst = std::max(worst, miss);
                ++counted;
            }
        }
        check(std::fabs(swell - recorded.swell) <= 1.2,
              fmt("at velocity %.2f a Strike swells by %.1f dB from its first 3 ms to the next 12", double(recorded.velocity), swell) +
                  fmt(" (recorded %.1f, +- 1.2)", recorded.swell));
        check(sum / double(counted) <= 1.7 && worst <= 5.0,
              fmt("and its bands follow the recording's course: %.1f dB off on average (<= 1.7), %.1f at worst (<= 5)", sum / double(counted), worst));
    }
}

void checkWires(DrumModel& model)
{
    ModelParams on = defaultParamsFor(model), off = on;
    set(model, off, "snare_wires", 0.0f);
    const ModelEvent event = strike(kAt, 0.8f);
    const auto with = play(model, event, on), without = play(model, event, off);
    const int end = int(with.size());
    const auto high = [](const std::vector<float>& y, int a, int b) { return db(bandEnergy(powerSpectrum(y, a, b, kRate, false), 3000.0, 20000.0)); };
    const double more = high(with, kAt, end) - high(without, kAt, end);
    check(more >= 8.0 && more <= 17.0, fmt("the wires add %.1f dB above 3 kHz (8 to 17, as from the loudest to the softest recorded Strike)", more));

    const int transit = seconds(0.41e-3, kRate);
    const double before = maxAbsDiff(with, without, 0, kAt + transit), after = maxAbsDiff(with, without, kAt + transit, end);
    check(before <= 1e-3 * after,
          fmt("and wait for the pressure to cross the shell: %.1e of their peak in the first 0.41 ms (<= 1e-3)", before / after));

    ModelParams loose = on, tight = on;
    set(model, loose, "wire_tension", 0.0f);
    set(model, tight, "wire_tension", 1.0f);
    const auto tail = [&](const ModelParams& p) {
        const auto y = play(model, event, p);
        return high(y, kAt + seconds(0.08, kRate), kAt + seconds(0.25, kRate)) - high(y, kAt, kAt + seconds(0.08, kRate));
    };
    const double longer = tail(loose) - tail(tight);
    check(longer >= 3.0, fmt("loose wires rattle on longer than tight ones: %.1f dB more after 80 ms (>= 3)", longer));
}

// ---- Sound from the rest of the kit -----------------------------------------------------------------------------------

void checkSympathetic(DrumModel& model, bool snare)
{
    auto* input = dynamic_cast<SympatheticInput*>(&model);
    check(input != nullptr, "every shell takes sound from the rest of the kit");
    if (input == nullptr)
        return;
    const ModelParams p = defaultParamsFor(model);
    const int total = seconds(0.6, kRate), from = 4111;
    std::vector<float> kit(std::size_t(total), 0.0f), silence = kit;
    for (int n = from; n < total; ++n) {  // a tom's note
        const double t = double(n - from) / kRate;
        kit[std::size_t(n)] = float(0.5 * std::exp(-9.0 * t) * std::cos(2.0 * std::numbers::pi * 170.0 * t));
    }
    // `feed` per block; an empty one is never handed over.
    const auto heard = [&](const std::vector<float>& feed, int blockSize, const std::vector<ModelEvent>& events) {
        model.prepare(kRate, 512);
        model.reset();
        return renderBlocks(model, blockSize, total, events, [&](int start) {
            if (!feed.empty())
                input->setSympatheticInput(feed.data() + start);
            return p;
        });
    };
    const std::vector<ModelEvent> struck = {strike(kAt, 0.8f)};
    check(heard({}, 512, struck) == heard(silence, 512, struck), "no input and a silent one are the same, bit for bit");
    heard(silence, 512, {});
    check(model.isIdle(), "a silent one doesn't wake it");

    const auto y = heard(kit, 512, {});
    const int first = firstNonZero(y);
    check(first >= from && first <= from + 2 && countNonFinite(y) == 0 && !model.isIdle(),
          "sound that starts at sample " + std::to_string(from) + " wakes it, and is heard from sample " + std::to_string(first));
    const auto small = heard(kit, 64, {}), odd = heard(kit, 73, {});
    const double worst = std::max(maxAbsDiff(small, y, 0, total), maxAbsDiff(odd, y, 0, total)) / maxAbs(y, 0, total);
    check(worst <= 1e-4, fmt("whatever the block size: 64 and 73 against 512 within %.1e of the peak (<= 1e-4)", worst));

    // It lasts one block: after the last one handed over, the Drum rings down and falls asleep.
    model.prepare(kRate, 512);
    model.reset();
    input->setSympatheticInput(kit.data() + from);
    std::vector<float> ring(std::size_t(seconds(8.0, kRate)));
    int asleepAt = -1;
    for (int start = 0; start + 512 <= int(ring.size()); start += 512) {
        model.render(ring.data() + start, 512, {}, p);
        if (asleepAt < 0 && model.isIdle())
            asleepAt = start + 512;
    }
    check(asleepAt > 512 && maxAbs(ring, asleepAt, int(ring.size())) == 0.0,
          fmt("it lasts one block, then the Drum rings down and is idle after %.2f s", double(asleepAt) / kRate));

    if (snare) {
        const auto full = heard({}, 512, {strike(from, 1.0f)});
        const double level = rmsDb(y, from, from + seconds(0.3, kRate)) - rmsDb(full, from, from + seconds(0.3, kRate));
        const auto hiss = [&](const std::vector<float>& x) { return bandEnergy(powerSpectrum(x, from, total, kRate), 3000.0, 20000.0); };
        const double wires = db(hiss(y) / hiss(full));
        // At a bleed of 1, and a long note: at the app's 0.3 a full tom is 21 to 24 dB under a full Strike's own hiss.
        check(level >= -30.0 && level <= -6.0 && std::fabs(wires) <= 6.0,
              fmt("a loud tom's note sets off the wires: %.1f dB re a full Strike (-30 to -6), and above 3 kHz %+.1f dB re its own (within 6)", level, wires));
    }
}

// ---- Any host --------------------------------------------------------------------------------------------------------------

std::vector<ModelEvent> busyTimeline(double rate)
{
    const auto at = [rate](double t) { return seconds(t, rate) + 7; };
    std::vector<ModelEvent> events = {
        strike(at(0.0), 0.3f),
        strikeAs(at(0.12), 1.0f, Articulation::Center, 0.4f),
        strikeAs(at(0.26), 0.9f, Articulation::Rimshot),
        choke(at(0.33)),
        strikeAs(at(0.36), 0.5f, Articulation::Edge),
        strikeAs(at(0.50), 0.9f, Articulation::CrossStick)};
    for (int i = 0; i < 8; ++i)
        events.push_back(strike(at(0.62 + 0.03 * i), 0.4f + 0.05f * float(i)));
    events.push_back(choke(at(0.95)));
    return events;
}

void checkHosts(DrumModel& model)
{
    ModelParams p = defaultParamsFor(model);
    if (drum::findParam(model.paramSpecs(), "snare_wires") >= 0)
        set(model, p, "snare_wires", 0.75f);  // all of it running
    const int total = seconds(1.3, kRate);
    const auto events = busyTimeline(kRate);
    const auto whole = render(model, kRate, 1024, 512, total, events, p);
    double worst = 0.0;
    for (int blockSize : {1, 64, 73, 1024})
        worst = std::max(worst, maxAbsDiff(render(model, kRate, 1024, blockSize, total, events, p), whole, 0, total));
    worst /= maxAbs(whole, 0, total);
    check(worst <= 1e-4, fmt("every articulation, a roll and Chokes, in blocks of 1, 64, 73 and 1024 against 512: within %.1e of the peak (<= 1e-4)", worst));

    // The noise differs between rates, so average the octaves over Strikes.
    constexpr Articulation kKinds[] = {Articulation::Center, Articulation::Rimshot, Articulation::CrossStick};
    constexpr const char* kKindNames[] = {"Center", "Rimshot", "CrossStick"};
    std::string text;
    double most = 0.0;
    for (std::size_t k = 0; k < 3; ++k) {
        const auto average = [&](double rate) {
            constexpr int kStrikes = 12;
            std::vector<ModelEvent> strikes;
            for (int i = 0; i < kStrikes; ++i)
                strikes.push_back(strikeAs(seconds(0.4 * i, rate) + 100, 0.9f, kKinds[k]));
            return octaves(render(model, rate, 512, 512, seconds(0.4 * kStrikes, rate), strikes, p), rate);
        };
        const auto at48 = average(kRate);
        for (double rate : {44100.0, 96000.0}) {
            const double apart = furthestOctave(average(rate), at48, 40.0, 8);  // up to 8 kHz
            most = std::max(most, apart);
            text += std::string(text.empty() ? "" : ", ") + kKindNames[k] + fmt(" %.1f dB at %.1f kHz", apart, rate / 1000.0);
        }
    }
    check(most <= 2.0, "the same sound at any rate: the furthest octave up to 8 kHz from 48 kHz is " + text + " (<= 2)");
}

// Soft to hard, center to edge, rimshots, cross-sticks, ghost notes and a roll, 6 dB down: a roll adds up past full scale.
void writeAudition(DrumModel& model, const std::string& path)
{
    std::vector<ModelEvent> events;
    double t = 0.1;
    const auto add = [&](double gap, float velocity, Articulation a = Articulation::Default, float radius = 0.0f) {
        events.push_back(strikeAs(seconds(t, kRate), velocity, a, radius));
        t += gap;
    };
    for (float v : {0.25f, 0.55f, 1.0f})
        add(0.8, v);
    t += 0.3;
    for (float r : {0.05f, 0.25f, 0.45f, 0.65f, 0.85f})
        add(0.45, 0.75f, Articulation::Center, r);
    t += 0.3;
    for (float v : {0.5f, 0.9f})
        add(0.7, v, Articulation::Rimshot);
    for (float v : {0.4f, 0.7f, 0.95f})
        add(0.5, v, Articulation::CrossStick);
    t += 0.3;
    for (int i = 0; i < 16; ++i)  // a backbeat among ghost notes
        add(0.125, i % 8 == 4 ? 0.95f : i % 2 == 0 ? 0.18f : 0.10f);
    t += 0.5;
    for (int i = 0; i < 24; ++i)
        add(0.06, 0.25f + 0.03f * float(i));
    add(1.6, 1.0f);
    auto y = render(model, kRate, 512, 512, seconds(t, kRate), events);
    for (float& x : y)
        x *= 0.5f;
    check(maxAbs(y, 0, int(y.size())) <= 1.0 && writeWav24(path, y, int(kRate)), "wrote " + path + ", without clipping");
}

} // namespace

void runShellChecks(DrumModel& model, const ModelInfo& info, const std::string& wavPath)
{
    const std::string id = info.id;
    const bool kick = id == "shell_kick", snare = id == "shell_snare";
    const auto full = play(model, strike(kAt, 1.0f), defaultParamsFor(model));
    const double peak = 2.0 * db(maxAbs(full, 0, int(full.size())));
    check(std::fabs(peak + 6.0) <= 0.5, fmt("a full-velocity Strike peaks at %.2f dBFS (-6 +- 0.5)", peak));
    checkModifiers(model, id);
    checkCorners(model);
    checkDive(model, kick);
    checkPositions(model);
    checkArticulations(model, kick);
    if (snare) {
        checkCrossStick(model);
        checkWires(model);
        checkRecordedSnare(model);
        checkCourse(model);
    }
    checkSympathetic(model, snare);
    checkHosts(model);
    writeAudition(model, wavPath);
}

} // namespace drum::test
