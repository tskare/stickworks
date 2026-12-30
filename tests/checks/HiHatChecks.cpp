// The playable hi-hat's own checks (.scratch/drum-kit/issues/08-hihat-and-closed-strategies.md): the closed strategies,
// the pedal from notes and from a real one, the change-over between them, the bark, the chick and the splash.

#include "PedalController.h"
#include "TestAudioUtils.h"
#include "checks/ModelChecks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <string>
#include <vector>

namespace drum::test {
namespace {

constexpr const char* kStrategies[] = {"ClampModal", "DualTable", "MicroContact"};
constexpr double kRate = 48000.0;

ModelEvent note(int sample, float velocity, Articulation articulation)
{
    ModelEvent e = strike(sample, velocity);
    e.articulation = articulation;
    return e;
}

// A PedalPosition: 0 = tight closed, 1 = wide open, below 0 = no pedal any more.
ModelEvent pedal(int sample, float openness)
{
    ModelEvent e;
    e.type = ModelEventType::Control;
    e.controlId = ControlId::PedalPosition;
    e.sampleOffset = sample;
    e.velocity = openness;
    return e;
}

int at(double t) { return seconds(t, kRate); }

struct Hat {
    DrumModel& model;
    ModelParams params = defaultParamsFor(model);

    Hat with(const char* id, float value) const
    {
        Hat h = *this;
        set(model, h.params, id, value);
        return h;
    }
    std::vector<float> play(const std::vector<ModelEvent>& events, double length, int block = 256,
                            double rate = kRate) const
    {
        return render(model, rate, block, block, seconds(length, rate), events, params);
    }
};

double levelDb(const std::vector<float>& y, double from, double to)
{
    return 2.0 * db(rms(y, at(from), at(to)));
}

// How much the largest step of a stretch stands out: against the largest within 5 ms of it, itself (and 0.2 ms around)
// left out. Noise and ringing Modes have many steps nearly as large; a click has none.
double lonelyStep(const std::vector<float>& y, double from, double to)
{
    int where = at(from);
    double most = 0.0;
    for (int n = at(from); n < at(to); ++n)
        if (const double step = maxStep(y, n, n + 1); step > most) {
            most = step;
            where = n;
        }
    return most / std::max({maxStep(y, where - at(0.005), where - at(0.0002)),
                            maxStep(y, where + at(0.0002), where + at(0.005)), 1e-9});
}

// Energy in each octave from 250 Hz to 16 kHz, as shares of their sum, dB.
std::array<double, 6> shares(const std::vector<float>& y, double from, double to)
{
    const Spectrum s = powerSpectrum(y, at(from), at(to), kRate);
    std::array<double, 6> e{};
    const double total = bandEnergy(s, 250.0, 16000.0);
    for (std::size_t b = 0; b < e.size(); ++b)
        e[b] = db(bandEnergy(s, 250.0 * std::exp2(double(b)), 500.0 * std::exp2(double(b))) / total);
    return e;
}

double farthest(const std::array<double, 6>& a, const std::array<double, 6>& b)
{
    double most = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        most = std::max(most, std::fabs(a[i] - b[i]));
    return most;
}

// The time a band of a decay takes to fall 60 dB, from its fall between two moments.
double t60(const std::vector<float>& y, double from, double to, double lo, double hi)
{
    const double window = 0.012;
    const auto energy = [&](double t) { return bandEnergy(powerSpectrum(y, at(t), at(t + window), kRate), lo, hi); };
    return 60.0 * (to - from) / std::max(1e-3, db(energy(from) / energy(to)));
}

void closedStrategies(const Hat& hat)
{
    const std::vector<float> open = hat.play({note(at(0.02), 0.8f, Articulation::Open)}, 0.6);
    const double openFall = levelDb(open, 0.05, 0.08) - levelDb(open, 0.15, 0.18);
    std::array<std::array<double, 6>, 3> early{}, late{};
    std::array<double, 3> falls{};
    for (std::size_t s = 0; s < 3; ++s) {
        const Hat one = hat.with("closedStrategy", float(s));
        std::vector<ModelEvent> events;
        for (int i = 0; i < 6; ++i)
            events.push_back(note(at(0.02 + 0.5 * i), 0.8f, Articulation::Closed));
        const std::vector<float> y = one.play(events, 3.0);
        falls[s] = levelDb(y, 0.05, 0.08) - levelDb(y, 0.15, 0.18);
        check(falls[s] >= 3.0 * std::max(openFall, 0.5),
              std::string(kStrategies[s]) +
                  fmt(": closed, the ring falls %.1f dB in 0.1 s; open, %.1f dB (>= 3 times)", falls[s], openFall));
        for (int i = 0; i < 6; ++i)
            for (std::size_t b = 0; b < 6; ++b) {
                early[s][b] += shares(y, 0.02 + 0.5 * i, 0.045 + 0.5 * i)[b] / 6.0;
                late[s][b] += shares(y, 0.08 + 0.5 * i, 0.14 + 0.5 * i)[b] / 6.0;
            }
        // Held tight, the low Modes die first and what is left is the "tsst".
        const std::vector<float> tight =
            one.with("tightness", 1.0f).play({note(at(0.02), 1.0f, Articulation::Closed)}, 0.5);
        const double low = t60(tight, 0.022, 0.037, 250.0, 1500.0), high = t60(tight, 0.022, 0.050, 4000.0, 14000.0);
        const std::string what =
            std::string(kStrategies[s]) +
            fmt(", held tight: 60 dB in %.0f ms under 1.5 kHz, %.0f ms from 4 to 14 kHz", 1e3 * low, 1e3 * high);
        if (s == 0)
            check(low <= 0.035 && high >= 0.040 && high <= 0.090 && low < high, what + " (<= 35, and 40 to 90)");
        else
            report(what);
    }
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = a + 1; b < 3; ++b) {
            const double apart =
                std::max({farthest(early[a], early[b]), farthest(late[a], late[b]), std::fabs(falls[a] - falls[b])});
            check(apart >= 2.0,
                  std::string(kStrategies[a]) + " and " + kStrategies[b] +
                      fmt(" differ: by %.1f dB in some octave at the Strike, %.1f dB later (or in the fall, by %.1f "
                          "dB; one >= 2)",
                          farthest(early[a], early[b]), farthest(late[a], late[b]), std::fabs(falls[a] - falls[b])));
        }

    // Switched while it rings: no step larger than either strategy makes there by itself.
    double worst = 0.0;
    for (const Articulation articulation : {Articulation::Closed, Articulation::Open})
        for (int from = 0; from < 3; ++from)
            for (int to = 0; to < 3; ++to) {
                if (from == to)
                    continue;
                const std::vector<ModelEvent> events = {note(at(0.01), 0.9f, articulation)};
                const Hat before = hat.with("closedStrategy", float(from)),
                          after = hat.with("closedStrategy", float(to));
                const int when = 256 * 9;  // 38 ms into the ring
                const std::vector<float> y =
                    renderSwitching(hat.model, kRate, 256, at(0.2), events, before.params, when, after.params);
                const double own = std::max(maxStep(before.play(events, 0.2), when - at(0.005), when + at(0.03)),
                                            maxStep(after.play(events, 0.2), when - at(0.005), when + at(0.03)));
                worst = std::max(worst, maxStep(y, when, when + at(0.03)) / own);
            }
    check(worst <= 1.5, fmt("the strategy switched while the hat rings, all 12 ways: the largest step is %.2f of the "
                            "ring's own (<= 1.5)",
                            worst));
}

void notesMoveThePedal(const Hat& hat)
{
    const std::vector<float> alone = hat.play({note(at(0.05), 0.9f, Articulation::Open)}, 1.0);
    const std::vector<float> shut =
        hat.play({note(at(0.05), 0.9f, Articulation::Open), note(at(0.25), 0.1f, Articulation::Closed)}, 1.0);
    check(levelDb(shut, 0.6, 0.8) <= levelDb(alone, 0.6, 0.8) - 20.0,
          fmt("note 42 shuts a ringing open hat: %.0f dB under the hat left open, 0.35 s later (<= -20)",
              std::max(-200.0, levelDb(shut, 0.6, 0.8) - levelDb(alone, 0.6, 0.8))));
    const std::vector<float> again =
        hat.play({note(at(0.02), 0.9f, Articulation::Closed), note(at(0.10), 0.9f, Articulation::Open)}, 1.0);
    check(levelDb(again, 0.6, 0.8) >= levelDb(alone, 0.6, 0.8) - 6.0,
          fmt("note 46 on a closed, ringing hat rings open: %.1f dB against one from silence (>= -6)",
              levelDb(again, 0.6, 0.8) - levelDb(alone, 0.6, 0.8)));

    // The foot's three sounds, and the open hat's for scale.
    const std::vector<float> chick = hat.play({note(at(0.05), 0.8f, Articulation::PedalChick)}, 1.0);
    const std::vector<float> splash = hat.play({note(at(0.05), 0.8f, Articulation::PedalSplash)}, 1.0);
    const std::vector<float> bark =
        hat.play({note(at(0.05), 0.9f, Articulation::Open), note(at(0.25), 0.8f, Articulation::PedalChick)}, 1.0);
    const double chickLevel = levelDb(chick, 0.05, 0.13), barkLevel = levelDb(bark, 0.25, 0.33),
                 ring = levelDb(alone, 0.25, 0.33);
    check(chickLevel >= -60.0 && chickLevel - levelDb(chick, 0.25, 0.35) >= 15.0,
          fmt("note 44 is a chick: %.0f dBFS over 80 ms, %.0f dB less 0.2 s later (>= 15)", chickLevel,
              chickLevel - std::max(-200.0, levelDb(chick, 0.25, 0.35))));
    const auto chickShares = shares(chick, 0.05, 0.13), barkShares = shares(bark, 0.25, 0.33);
    check(barkLevel >= chickLevel + 1.0 && barkLevel >= ring + 1.0 && farthest(chickShares, barkShares) >= 1.0,
          fmt("a bark is neither the chick nor the ring: %+.1f dB over the chick, %+.1f dB over the open ring, and its "
              "octaves are up to %.1f dB from the chick's (each >= 1)",
              barkLevel - chickLevel, barkLevel - ring, farthest(chickShares, barkShares)));
    check(levelDb(splash, 0.3, 0.5) >= levelDb(chick, 0.3, 0.5) + 15.0,
          fmt("a splash rings on where a chick is over: %+.0f dB, 0.25 to 0.45 s after (>= 15)",
              levelDb(splash, 0.3, 0.5) - std::max(-200.0, levelDb(chick, 0.3, 0.5))));
    const std::vector<float> soft = hat.play({note(at(0.05), 0.3f, Articulation::PedalChick)}, 1.0);
    check(levelDb(soft, 0.05, 0.13) <= chickLevel - 3.0,
          fmt("a soft foot is softer: %.1f dB at velocity 0.3 against 0.8 (<= -3)",
              levelDb(soft, 0.05, 0.13) - chickLevel));
}

void aRealPedalWins(const Hat& hat)
{
    // Open under the foot: a Closed note rings on, and a foot note changes nothing.
    const std::vector<float> open = hat.play({pedal(at(0.0), 1.0f), note(at(0.1), 0.9f, Articulation::Closed)}, 1.0);
    const std::vector<float> closed = hat.play({pedal(at(0.0), 0.0f), note(at(0.1), 0.9f, Articulation::Open)}, 1.0);
    check(levelDb(open, 0.5, 0.7) >= levelDb(closed, 0.5, 0.7) + 25.0,
          fmt("with a pedal, its position decides and not the note: a 42 on an open pedal rings %.0f dB over a 46 on a "
              "closed one (>= 25)",
              levelDb(open, 0.5, 0.7) - std::max(-200.0, levelDb(closed, 0.5, 0.7))));
    const std::vector<ModelEvent> strikeOnly = {pedal(at(0.0), 1.0f), note(at(0.1), 0.9f, Articulation::Bow)};
    std::vector<ModelEvent> withFeet = strikeOnly;
    withFeet.push_back(note(at(0.2), 0.9f, Articulation::PedalChick));
    withFeet.push_back(note(at(0.3), 0.9f, Articulation::PedalSplash));
    check(maxAbsDiff(hat.play(strikeOnly, 0.6), hat.play(withFeet, 0.6), 0, at(0.6)) == 0.0,
          "with a pedal that stays open, notes 44 and the splash's do nothing at all");

    // The change-over: a pedal turns up while a note's own gesture is under way.
    const std::vector<ModelEvent> splash = {note(at(0.05), 0.9f, Articulation::Open),
                                            note(at(0.15), 0.9f, Articulation::PedalSplash)};
    double worst = 0.0;
    // A pedal pulled shut there is a stamp of its own, so that counts as the hat's own too.
    const double own = std::max(
        maxStep(hat.play(splash, 0.5), at(0.04), at(0.3)),
        maxStep(hat.play({pedal(at(0.0), 1.0f), note(at(0.05), 0.9f, Articulation::Bow), pedal(at(0.15), 0.0f)}, 0.5),
                at(0.15), at(0.3)));
    for (const double after : {0.001, 0.006, 0.012, 0.020, 0.030})
        for (const float to : {0.0f, 0.4f, 1.0f}) {
            std::vector<ModelEvent> events = splash;
            events.push_back(pedal(at(0.15 + after), to));
            worst = std::max(worst, maxStep(hat.play(events, 0.5), at(0.15), at(0.3)) / own);
        }
    check(worst <= 1.5, fmt("a pedal heard for the first time in the middle of a splash takes over: its largest step "
                            "is %.2f of a splash's or a stamp's (<= 1.5)",
                            worst));

    // A pedal's clamp stays for every Strike; a Choke ends with the next one.
    const std::vector<float> held = hat.play({pedal(at(0.0), 0.0f), note(at(0.05), 0.8f, Articulation::Bow),
                                              choke(at(0.10)), note(at(0.5), 0.8f, Articulation::Bow)},
                                             1.0);
    const std::vector<float> free = hat.play({pedal(at(0.0), 1.0f), note(at(0.05), 0.8f, Articulation::Bow),
                                              choke(at(0.10)), note(at(0.5), 0.8f, Articulation::Bow)},
                                             1.0);
    const double heldFall = levelDb(held, 0.52, 0.56) - std::max(-200.0, levelDb(held, 0.8, 0.9));
    const double freeFall = levelDb(free, 0.52, 0.56) - levelDb(free, 0.8, 0.9);
    check(heldFall >= 25.0 && freeFall <= 15.0,
          fmt("the foot's clamp outlasts the Strike after a Choke and the hand doesn't: %.0f dB down 0.3 s after it "
              "with the pedal closed (>= 25), %.1f dB with it open (<= 15)",
              heldFall, freeFall));
}

// The host's three rules for a loop's pedal, or one that goes away.
void thePedalLeaves(const Hat& hat)
{
    // 1. A negative position gives the hat back to the notes, from that sample, and is itself inaudible.
    const std::vector<ModelEvent> ringing = {pedal(at(0.0), 1.0f), note(at(0.05), 0.9f, Articulation::Bow)};
    std::vector<ModelEvent> left = ringing;
    left.push_back(pedal(at(0.20) + 77, -1.0f));
    check(maxAbsDiff(hat.play(ringing, 0.8), hat.play(left, 0.8), 0, at(0.8)) == 0.0,
          "a negative position alone changes nothing: the open hat rings on, sample for sample");
    std::vector<ModelEvent> moving = ringing;
    moving.push_back(pedal(at(0.20), 0.0f));
    std::vector<ModelEvent> movingLeft = moving;
    movingLeft.push_back(pedal(at(0.20), -1.0f));
    check(maxAbsDiff(hat.play(moving, 0.8), hat.play(movingLeft, 0.8), 0, at(0.8)) == 0.0,
          "nor on the very sample the pedal closes: the foot still comes all the way down");
    std::vector<ModelEvent> stillThere = ringing;
    for (std::vector<ModelEvent>* events : {&left, &stillThere})
        events->push_back(note(at(0.30), 0.1f, Articulation::Closed));
    const std::vector<float> back = hat.play(left, 1.0), kept = hat.play(stillThere, 1.0);
    check(
        levelDb(back, 0.6, 0.8) <= levelDb(kept, 0.6, 0.8) - 15.0,
        fmt("after it, note 42 shuts the hat again: %.0f dB against the same notes with the pedal still there (<= -15)",
            std::max(-200.0, levelDb(back, 0.6, 0.8)) - levelDb(kept, 0.6, 0.8)));
    check(lonelyStep(back, 0.295, 0.40) <= 1.5,
          fmt("and without a click: its largest step is %.2f of the next largest near it (<= 1.5)",
              lonelyStep(back, 0.295, 0.40)));

    // 2. The pedal closing and note 44 for the same foot: one chick. As the loops send them (up at 0.55, down to 0.08),
    // together or the note a little later, with the pedal there and after it has gone, on a silent hat and a ringing
    // one.
    double worstPair = 0.0, worstNote = 0.0;
    for (const bool ring : {false, true})
        for (const bool gone : {false, true})
            for (const double later : {0.0, 0.002, 0.006, 0.015, 0.025}) {
                std::vector<ModelEvent> events = {pedal(at(0.0), ring ? 1.0f : 0.55f)};
                if (ring)
                    events.push_back(note(at(0.05), 0.8f, Articulation::Bow));
                events.push_back(pedal(at(0.25), 0.08f));
                const double single = levelDb(hat.play(events, 0.6), 0.25, 0.35);
                if (gone)
                    events.push_back(pedal(at(0.25), -1.0f));
                events.push_back(note(at(0.25 + later), 0.74f, Articulation::PedalChick));
                worstPair = std::max(worstPair, std::fabs(levelDb(hat.play(events, 0.6), 0.25, 0.35) - single));
            }
    const std::vector<float> byPedal = hat.play({pedal(at(0.0), 0.55f), pedal(at(0.25), 0.08f)}, 0.6);
    const std::vector<float> byNote = hat.play({note(at(0.25), 0.74f, Articulation::PedalChick)}, 0.6);
    worstNote = levelDb(byPedal, 0.25, 0.35) - levelDb(byNote, 0.25, 0.35);
    check(worstPair <= 1.5, fmt("a pedal closing with note 44 on it, or up to 25 ms after, sounds once: %.2f dB from "
                                "the pedal alone at worst, 20 ways (<= 1.5)",
                                worstPair));
    check(std::fabs(worstNote) <= 1.5, fmt("and as loud as the note's own chick: the loops' foot is %+.2f dB from note "
                                           "44 at their velocity, 0.74 (within 1.5)",
                                           worstNote));

    // 3. A loop that stops with the hat open: the pedal jumps shut in one message.
    std::vector<float> stop = hat.play(moving, 0.8);
    const std::vector<float> going = hat.play(ringing, 0.8);
    // For scale, the loudest the hat gets under a stick.
    const std::vector<float> hard = hat.play({pedal(at(0.0), 1.0f), note(at(0.05), 1.0f, Articulation::Edge)}, 0.3);
    const double strikePeak = maxAbs(hard, at(0.05), at(0.15));
    const double first = maxStep(stop, at(0.20), at(0.203)) / maxStep(going, at(0.19), at(0.21));
    check(first <= 1.5, fmt("a pedal that jumps shut on a ringing hat: in the 3 ms before the rims meet the largest "
                            "step is %.2f of the ring's (<= 1.5)",
                            first));
    check(lonelyStep(stop, 0.20, 0.30) <= 1.5 && maxAbs(stop, at(0.20), at(0.30)) <= 1.2 * strikePeak,
          fmt("then a foot coming down and no more: its peak is %.2f of a hard Strike's on the open edge (<= 1.2), and "
              "its largest step %.2f of the next largest near it (<= 1.5)",
              maxAbs(stop, at(0.20), at(0.30)) / strikePeak, lonelyStep(stop, 0.20, 0.30)));
    check(levelDb(stop, 0.5, 0.7) <= levelDb(going, 0.5, 0.7) - 20.0,
          fmt("and the hat is shut: %.0f dB under the open one (<= -20)",
              std::max(-200.0, levelDb(stop, 0.5, 0.7)) - levelDb(going, 0.5, 0.7)));

    // The loops' pedal and Strikes on one sample: the Strike goes by where the pedal is going.
    const std::vector<float> together =
        hat.play({pedal(at(0.0), 0.08f), pedal(at(0.1), 1.0f), note(at(0.1), 0.8f, Articulation::Open)}, 1.0);
    const std::vector<float> before =
        hat.play({pedal(at(0.0), 0.08f), pedal(at(0.05), 1.0f), note(at(0.1), 0.8f, Articulation::Open)}, 1.0);
    check(std::fabs(levelDb(together, 0.1, 0.3) - levelDb(before, 0.1, 0.3)) <= 3.0,
          fmt("a pedal that opens on the Strike's own sample gives the open hat: %+.2f dB from one opened 50 ms before "
              "(within 3)",
              levelDb(together, 0.1, 0.3) - levelDb(before, 0.1, 0.3)));
}

void sameAtEveryBlockAndRate(const Hat& hat)
{
    // A busy second of both kinds of pedal: events at odd samples, several to a block, the pedal leaving and coming
    // back.
    std::vector<ModelEvent> events = {note(137, 0.9f, Articulation::Open), note(3001, 0.7f, Articulation::PedalChick),
                                      note(6007, 0.8f, Articulation::Open), note(9013, 0.9f, Articulation::Closed),
                                      note(11003, 0.6f, Articulation::PedalSplash)};
    for (int i = 0; i < 40; ++i)
        events.push_back(pedal(14001 + 97 * i, float(0.5 - 0.5 * std::cos(0.7 * i))));
    for (const ModelEvent& e :
         {note(15013, 0.9f, Articulation::Bow), note(16411, 0.8f, Articulation::Edge), pedal(18501, 0.08f),
          note(18501, 0.7f, Articulation::PedalChick), pedal(20011, 1.0f), note(20011, 0.9f, Articulation::Open),
          choke(23003), note(25001, 0.9f, Articulation::Open), pedal(28657, 0.0f), pedal(28657, -1.0f),
          note(29009, 0.8f, Articulation::Open), note(33013, 0.9f, Articulation::PedalChick)})
        events.push_back(e);
    std::stable_sort(events.begin(), events.end(),
                     [](const ModelEvent& a, const ModelEvent& b) { return a.sampleOffset < b.sampleOffset; });
    for (int s = 0; s < 3; ++s) {
        const Hat one = hat.with("closedStrategy", float(s));
        const std::vector<float> y512 = one.play(events, 1.0, 512);
        double worst = 0.0;
        for (const int block : {1, 64, 73})
            worst = std::max(worst, maxAbsDiff(one.play(events, 1.0, block), y512, 0, at(1.0)));
        check(worst <= 1e-4 && countNonFinite(y512) == 0,
              std::string(kStrategies[s]) + fmt(": pedal moves, notes and their change-overs at odd samples, blocks of "
                                                "1, 64 and 73 against 512: max|diff| = %g (<= 1e-4)",
                                                worst));
    }

    // The pedal itself, at two rates: the same motion and the same clap.
    const auto stamp = [](double rate) {
        hihat::PedalController foot;
        foot.prepare(rate);
        std::array<double, 3> out{};  // the clap's time, its speed, the position 6 ms in
        foot.control(1.0f);
        for (int n = 0; n < seconds(0.1, rate); ++n)
            foot.next();
        foot.control(0.1f);
        for (int n = 1; n <= seconds(0.1, rate); ++n) {
            const auto sample = foot.next();
            if (sample.chick > 0.0f && out[0] == 0.0)
                out = {double(n) / rate, double(sample.chick), out[2]};
            if (n == seconds(0.003, rate))
                out[2] = foot.position();
        }
        return out;
    };
    const auto a = stamp(44100.0), b = stamp(48000.0), c = stamp(96000.0);
    check(std::fabs(a[0] - b[0]) <= 5e-5 && std::fabs(b[0] - c[0]) <= 5e-5 && std::fabs(a[1] - b[1]) <= 0.02 &&
              std::fabs(b[1] - c[1]) <= 0.02,
          fmt("a stamp claps after %.2f ms at 44.1 kHz, %.2f at 48 and %.2f at 96 (within 0.05), equally fast",
              1e3 * a[0], 1e3 * b[0], 1e3 * c[0]));

    // The whole hat, by its level, its fall and its colour: every strategy closed and half open, and the bark.
    struct Sound {
        const char* name;
        int strategy;
        std::vector<std::pair<double, ModelEvent>> events;  // seconds into each of six repeats
        double from, to, apart;
    };
    std::vector<Sound> sounds;
    for (int s = 0; s < 3; ++s) {
        sounds.push_back({"closed", s, {{0.05, note(0, 0.8f, Articulation::Closed)}}, 0.05, 0.17, 0.5});
        sounds.push_back(
            {"half open", s, {{0.0, pedal(0, 0.34f)}, {0.05, note(0, 0.8f, Articulation::Edge)}}, 0.05, 0.35, 1.5});
    }
    sounds.push_back({"a bark",
                      1,
                      {{0.05, note(0, 0.9f, Articulation::Open)}, {0.20, note(0, 0.8f, Articulation::PedalChick)}},
                      0.20,
                      0.32,
                      0.6});
    for (const Sound& sound : sounds) {
        const auto measure = [&](double rate) {
            std::vector<ModelEvent> events;
            for (int i = 0; i < 6; ++i)
                for (const auto& [t, event] : sound.events) {
                    events.push_back(event);
                    events.back().sampleOffset = seconds(t + sound.apart * i, rate);
                }
            const std::vector<float> y =
                hat.with("closedStrategy", float(sound.strategy)).play(events, 6.0 * sound.apart, 256, rate);
            std::array<double, 3> out{};
            for (int i = 0; i < 6; ++i) {
                const auto t = [&](double x) {
                    return seconds(sound.from + sound.apart * i + x * (sound.to - sound.from), rate);
                };
                out[0] += 2.0 * db(rms(y, t(0.0), t(1.0))) / 6.0;
                out[1] += centroidHz(powerSpectrum(y, t(0.0), t(1.0), rate), 250.0, 18000.0) / 6.0;
                out[2] += 2.0 * db(rms(y, t(0.2), t(0.4)) / rms(y, t(0.8), t(1.0))) / 6.0;
            }
            return out;
        };
        const auto low = measure(44100.0), high = measure(48000.0);
        check(std::fabs(low[0] - high[0]) <= 1.0 && std::fabs(low[1] / high[1] - 1.0) <= 0.03 &&
                  std::fabs(low[2] - high[2]) <= 1.8,
              std::string(kStrategies[sound.strategy]) + ", " + sound.name +
                  fmt(", 44.1 kHz against 48: level %+.2f dB (within 1), centroid %+.2f%% (within 3), fall %+.2f dB "
                      "(within 1.8)",
                      low[0] - high[0], 100.0 * (low[1] / high[1] - 1.0), low[2] - high[2]));
    }
}

void silenceIsFree(const Hat& hat)
{
    hat.model.prepare(kRate, 256);
    hat.model.reset();
    std::vector<float> y(256);
    int busy = 0;
    std::vector<ModelEvent> hit = {note(0, 1.0f, Articulation::Closed)};
    for (int b = 0; b < 750; ++b) {
        hat.model.render(y.data(), 256, b == 0 ? std::span<const ModelEvent>(hit) : std::span<const ModelEvent>(),
                         hat.params);
        busy += hat.model.isIdle() ? 0 : 1;
    }
    check(busy * 256 <= at(1.5),
          fmt("a hard closed Strike is over and idle after %.2f s (<= 1.5)", busy * 256 / kRate));
    std::vector<ModelEvent> move = {pedal(100, 1.0f)};
    hat.model.render(y.data(), 256, move, hat.params);
    const bool woke = !hat.model.isIdle();
    for (int b = 0; b < 100; ++b)
        hat.model.render(y.data(), 256, {}, hat.params);
    check(woke && hat.model.isIdle(), "a silent pedal wakes it, and it is idle again once the pedal stands still");
}

// Each modifier does what its name says. (The strategy has its own checks.)
void modifiers(const Hat& hat)
{
    const auto brightShare = [](const std::vector<float>& y, double from, double to) {
        const Spectrum s = powerSpectrum(y, at(from), at(to), kRate);
        return db(bandEnergy(s, 5000.0, 16000.0) / bandEnergy(s, 250.0, 2500.0));
    };
    const std::vector<ModelEvent> closed = {note(at(0.02), 0.9f, Articulation::Closed)};
    const auto tail = [&](const Hat& h) {
        const std::vector<float> y = h.play(closed, 0.4);
        return levelDb(y, 0.10, 0.15) - levelDb(y, 0.02, 0.05);
    };
    const double loose = tail(hat.with("tightness", 0.0f)), tight = tail(hat.with("tightness", 1.0f));
    check(tight <= loose - 10.0,
          fmt("Pedal Tightness: the closed ring 0.1 s in is %.0f dB lower tight than loose (<= -10)", tight - loose));
    const std::vector<ModelEvent> half = {pedal(0, 0.34f), note(at(0.05), 0.9f, Articulation::Edge)};
    const auto slosh = [&](const Hat& h) { return levelDb(h.play(half, 0.5), 0.10, 0.30); };
    const double dry = slosh(hat.with("sizzle", 0.0f)), wet = slosh(hat.with("sizzle", 1.0f));
    check(wet >= dry + 2.0,
          fmt("Sizzle / Wash: a half-open hat is %+.1f dB louder at full than at none (>= 2)", wet - dry));
    const std::vector<float> flat = hat.with("tilt", 0.0f).play(half, 0.5),
                             leaning = hat.with("tilt", 1.0f).play(half, 0.5);
    check(std::fabs(levelDb(flat, 0.10, 0.30) - levelDb(leaning, 0.10, 0.30)) >= 1.0 ||
              farthest(shares(flat, 0.10, 0.30), shares(leaning, 0.10, 0.30)) >= 1.0,
          fmt("Bottom Tilt: a half-open hat is %+.1f dB leaning against flat, %.1f dB apart in some octave (one >= 1)",
              levelDb(leaning, 0.10, 0.30) - levelDb(flat, 0.10, 0.30),
              farthest(shares(flat, 0.10, 0.30), shares(leaning, 0.10, 0.30))));
    const double tip = brightShare(hat.with("stick", 0.0f).play(closed, 0.3), 0.02, 0.1);
    const double shank = brightShare(hat.with("stick", 1.0f).play(closed, 0.3), 0.02, 0.1);
    check(shank <= tip - 2.0,
          fmt("Stick Tip / Shank: the shank is fatter, its highs %.1f dB lower against its lows (<= -2)", shank - tip));
    const double dark = brightShare(hat.with("brightness", 0.0f).play(closed, 0.3), 0.02, 0.1);
    const double bright = brightShare(hat.with("brightness", 1.0f).play(closed, 0.3), 0.02, 0.1);
    check(bright >= dark + 10.0, fmt("Brightness: %+.1f dB of highs from end to end (>= 10)", bright - dark));
    const std::vector<ModelEvent> foot = {note(at(0.02), 0.8f, Articulation::PedalChick)};
    const auto puff = [&](const Hat& h) { return levelDb(h.play(foot, 0.3), 0.02, 0.06); };
    check(puff(hat.with("air", 1.0f)) >= puff(hat.with("air", 0.0f)) + 1.0,
          fmt("Chick Air Puff: %+.1f dB on a chick (>= 1)", puff(hat.with("air", 1.0f)) - puff(hat.with("air", 0.0f))));
    const std::vector<ModelEvent> bark = {note(at(0.02), 1.0f, Articulation::Open),
                                          note(at(0.15), 0.9f, Articulation::PedalChick)};
    const auto bite = [&](const Hat& h) { return levelDb(h.play(bark, 0.4), 0.15, 0.20); };
    check(bite(hat.with("bark", 1.0f)) >= bite(hat.with("bark", 0.0f)) + 1.5,
          fmt("Bark Sensitivity: %+.1f dB on a bark (>= 1.5)",
              bite(hat.with("bark", 1.0f)) - bite(hat.with("bark", 0.0f))));
}

} // namespace

void runHiHatChecks(DrumModel& model, const ModelInfo&, const std::string&)
{
    const Hat hat{model};
    closedStrategies(hat);
    notesMoveThePedal(hat);
    aRealPedalWins(hat);
    thePedalLeaves(hat);
    sameAtEveryBlockAndRate(hat);
    silenceIsFree(hat);
    modifiers(hat);
}

} // namespace drum::test
