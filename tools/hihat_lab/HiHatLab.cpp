// hihat_lab: the hi-hat's science bench (drum-kit ticket 08). Zero JUCE, zero Metal headers.
//
//   hihat_lab score <recordings dir> [--set law=value]...
//       The three closed strategies, DualTable again on a table that hasn't heard the scored recording, and the
//       research prototype v2, each measured the same way as the recorded closed hat: octave bands, the first 5 ms, the
//       fall over 30-120 ms, and one distance over the whole band-by-time picture. Then the open and half-open hat, and
//       the foot.
//   hihat_lab show <recordings dir> [--set law=value]...
//       The same comparison opened out: every band and moment of every recorded Strike.
//   hihat_lab render <out dir> [--recordings <dir>] [--set law=value]...
//       The labelled A/B and the pedal sweep as WAVs, with a text file of what plays when.
//   hihat_lab fit <recordings dir> <open|half|modal|dual|micro|foot> <law,law[2],...> [--rounds N] [--set law=value]...
//       A pattern search over those laws (all of a list, or one of its bands), from hihat.toml's values. Prints the
//       lines to put back into hihat.toml.
//   hihat_lab bench
//       render()'s time per 256-sample block at 48 kHz with the hat kept busy, which one Strike (bench) doesn't.
//
// The recordings (Virtuosity Drums, CC0) stay out of git. The files are oh_hh_<what>_vl<layer>_rr1.wav.

#include "Excitation.h"
#include "HiHatData.h"
#include "PrototypeV2.h"
#include "TestAudioUtils.h"

#include <pthread.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace drum::models {
std::unique_ptr<DrumModel> createHiHatModel(const hihat::HiHatData& data, std::string* errorOut);
}
namespace drum::hihat {
const HiHatData& hihat14HeldOut();  // DualTable's table fitted on the soft closed layer (hihat_data.cmake)
}

namespace {

using namespace drum;
using drum::hihat::HiHatData;
using drum::hihat::Laws;
using hihat_lab::Gesture;

constexpr double kRate = 48000.0;
// The library's own level to the Model's: its hardest open Strike peaks at 0.305 of full scale, the Model's at -6 dBFS.
constexpr double kLibraryGain = 0.5 / 0.305;
constexpr const char* kStrategies[] = {"ClampModal", "DualTable", "MicroContact"};

// ---- Laws by name ---------------------------------------------------------------------------------------------------

// A law, or one band of one: "tickTipMs", "sizzleDb[2]". Null if there is none.
double* findLaw(Laws& laws, const std::string& name)
{
    const auto bracket = name.find('[');
    const std::string base = name.substr(0, bracket);
    const std::size_t index = bracket == std::string::npos ? 0 : std::size_t(std::atoi(name.c_str() + bracket + 1));
#define X(law)                                                                                                         \
    if (base == #law)                                                                                                  \
        return bracket == std::string::npos ? &laws.law : nullptr;
    DRUM_HIHAT_SCALAR_LAWS(X)
#undef X
#define X(law)                                                                                                         \
    if (base == #law)                                                                                                  \
        return bracket != std::string::npos && index < laws.law.size() ? &laws.law[index] : nullptr;
    DRUM_HIHAT_BAND_LAWS(X)
    DRUM_HIHAT_NOISE_LAWS(X)
#undef X
    return nullptr;
}

// "sizzleDb" as its four bands; a scalar as itself.
std::vector<std::string> expandLaw(Laws& laws, const std::string& name)
{
    if (findLaw(laws, name) != nullptr)
        return {name};
    std::vector<std::string> all;
    for (int i = 0; findLaw(laws, name + "[" + std::to_string(i) + "]") != nullptr; ++i)
        all.push_back(name + "[" + std::to_string(i) + "]");
    return all;
}

void printLaws(const Laws& laws, const std::vector<std::string>& names)
{
    const auto wanted = [&](const char* law) {
        return std::any_of(names.begin(), names.end(),
                           [&](const std::string& n) { return n.substr(0, n.find('[')) == law; });
    };
#define X(law)                                                                                                         \
    if (wanted(#law))                                                                                                  \
        std::printf("%s = %.4g\n", #law, laws.law);
    DRUM_HIHAT_SCALAR_LAWS(X)
#undef X
#define X(law)                                                                                                         \
    if (wanted(#law)) {                                                                                                \
        std::printf("%s = [", #law);                                                                                   \
        for (std::size_t i = 0; i < laws.law.size(); ++i)                                                              \
            std::printf("%s%.4g", i > 0 ? ", " : "", laws.law[i]);                                                     \
        std::printf("]\n");                                                                                            \
    }
    DRUM_HIHAT_BAND_LAWS(X)
    DRUM_HIHAT_NOISE_LAWS(X)
#undef X
}

// ---- Sound in -------------------------------------------------------------------------------------------------------

struct Clip {
    std::vector<float> y;
    int onset = 0;
    bool empty() const { return y.empty(); }
};

// A recording at the Model's level, its offset removed.
Clip recording(const std::string& dir, const std::string& name)
{
    const std::string path = dir + "/oh_hh_" + name + "_rr1.wav";
    const auto wav = test::readWav(path);
    if (!wav || wav->frames() < 4800 || wav->sampleRate != kRate) {
        std::fprintf(stderr, "hihat_lab: no 48 kHz recording at %s\n", path.c_str());
        return {};
    }
    std::vector<float> y(wav->frames());  // mixed to mono
    for (std::size_t n = 0; n < y.size(); ++n) {
        double sum = 0.0;
        for (const auto& channel : wav->channels)
            sum += double(channel[n]);
        y[n] = float(sum / double(wav->channels.size()));
    }
    std::vector<float> tail(y.end() - 2400, y.end());
    std::nth_element(tail.begin(), tail.begin() + 1200, tail.end());
    const float offset = tail[1200];
    for (float& s : y)
        s = float(kLibraryGain * double(s - offset));
    const int peak =
        int(std::max_element(y.begin(), y.end(), [](float a, float b) { return std::fabs(a) < std::fabs(b); }) -
            y.begin());
    Clip clip{std::move(y), 0};
    clip.onset = test::onsetFrom(clip.y, std::max(0, peak - test::seconds(0.15, kRate)), kRate);
    return clip;
}

// ---- Sound out ------------------------------------------------------------------------------------------------------

ModelEvent pedalEvent(double seconds, double pressed)
{
    ModelEvent e;
    e.type = ModelEventType::Control;
    e.controlId = ControlId::PedalPosition;
    e.sampleOffset = test::seconds(seconds, kRate);
    e.velocity = float(1.0 - pressed);
    return e;
}

ModelEvent noteEvent(double seconds, double velocity, Articulation articulation)
{
    ModelEvent e = test::strike(test::seconds(seconds, kRate), float(velocity));
    e.articulation = articulation;
    return e;
}

struct Player {
    std::unique_ptr<DrumModel> model;
    ModelParams params;

    explicit Player(const HiHatData& data, int strategy = -1) : model(models::createHiHatModel(data, nullptr))
    {
        params = defaultParamsFor(*model);
        if (strategy >= 0)
            set("closedStrategy", float(strategy));
    }
    void set(const char* id, float value) { test::set(*model, params, id, value); }
    std::vector<float> play(const std::vector<ModelEvent>& events, double seconds)
    {
        return test::render(*model, kRate, 256, 256, test::seconds(seconds, kRate), events, params);
    }
    std::vector<float> play(const std::vector<Gesture>& gestures, double seconds)
    {
        std::vector<ModelEvent> events;
        for (const Gesture& g : gestures) {
            if (g.pedal >= 0.0)
                events.push_back(pedalEvent(g.seconds, g.pedal));
            if (g.velocity >= 0.0) {
                events.push_back(noteEvent(g.seconds, g.velocity, Articulation::Bow));
                events.back().strikeRadius = g.shank ? 1.0f : 0.0f;
            }
        }
        return play(events, seconds);
    }
};

// ---- Measures -------------------------------------------------------------------------------------------------------

constexpr std::array<std::array<double, 2>, 5> kOctaves{{{250.0, 1000.0}, {1000.0, 2000.0}, {2000.0, 4000.0},
                                                         {4000.0, 8000.0}, {8000.0, 16000.0}}};
constexpr std::array<std::array<double, 2>, 8> kPictureBands{{{180.0, 400.0}, {400.0, 800.0}, {800.0, 1600.0},
    {1600.0, 3000.0}, {3000.0, 5000.0}, {5000.0, 8000.0}, {8000.0, 12000.0}, {12000.0, 18000.0}}};
constexpr double kPictureTimes[] = {0.0,  0.001, 0.002, 0.005, 0.010, 0.020, 0.030, 0.050, 0.070, 0.090,
                                    0.12, 0.15,  0.20,  0.25,  0.30,  0.40,  0.55,  0.75,  1.0};
constexpr std::size_t kTimes = std::size(kPictureTimes) - 1;

// One band of a clip: two Butterworth sections at each end.
std::vector<double> bandOf(const std::vector<float>& y, double lo, double hi)
{
    using excitation::Biquad;
    std::array<Biquad, 4> chain{Biquad::highPass(lo, kRate), Biquad::highPass(lo, kRate), Biquad::lowPass(hi, kRate),
                                Biquad::lowPass(hi, kRate)};
    std::vector<double> out(y.size());
    for (std::size_t n = 0; n < y.size(); ++n) {
        double v = double(y[n]);
        for (Biquad& q : chain)
            v = q.process(v);
        out[n] = v;
    }
    return out;
}

double meanPower(const std::vector<double>& y, int begin, int end)
{
    double sum = 0.0;
    for (int n = std::max(0, begin); n < std::min(end, int(y.size())); ++n)
        sum += y[std::size_t(n)] * y[std::size_t(n)];
    return sum / std::max(1, end - begin);
}

// Mean power per band and time cell after an onset.
struct Picture {
    std::array<std::array<double, kTimes>, kPictureBands.size()> power{};
    std::array<double, kPictureBands.size()> floor{};  // the band's noise, from before the onset or the end of the file
    double seconds = 0.0;
};

Picture pictureOf(const std::vector<float>& y, const std::vector<int>& onsets, double seconds)
{
    Picture p;
    p.seconds = seconds;
    for (std::size_t b = 0; b < kPictureBands.size(); ++b) {
        const std::vector<double> band = bandOf(y, kPictureBands[b][0], kPictureBands[b][1]);
        for (std::size_t t = 0; t < kTimes && kPictureTimes[t + 1] <= seconds; ++t)
            for (const int onset : onsets)
                p.power[b][t] += meanPower(band, onset + test::seconds(kPictureTimes[t], kRate),
                                           onset + test::seconds(kPictureTimes[t + 1], kRate)) / double(onsets.size());
        p.floor[b] = meanPower(band, int(band.size()) - 2400, int(band.size()));
    }
    return p;
}

// How far apart two pictures are, in dB: the mean over the cells, weighted by how loud the recording is there (nothing
// from 50 dB under its loudest cell, or near its noise). `matchLevel` first gives both the same overall level.
struct Distance {
    double db = 1e9;     // mean |difference|
    double level = 0.0;  // the mean signed difference: above 0, `got` is louder
};
Distance distance(const Picture& got, const Picture& want, bool matchLevel)
{
    double loudest = 0.0;
    for (const auto& band : want.power)
        loudest = std::max(loudest, *std::max_element(band.begin(), band.end()));
    std::vector<std::pair<double, double>> cells;  // weight, difference
    for (std::size_t b = 0; b < kPictureBands.size(); ++b)
        for (std::size_t t = 0; t < kTimes && kPictureTimes[t + 1] <= std::min(got.seconds, want.seconds); ++t) {
            if (want.power[b][t] < 4.0 * want.floor[b])
                continue;
            const double weight = 1.0 + test::db(want.power[b][t] / loudest) / 50.0;
            if (weight > 0.0)
                cells.push_back(
                    {weight, std::clamp(test::db((got.power[b][t] + 1e-14) / want.power[b][t]), -40.0, 40.0)});
        }
    double sum = 0.0, total = 0.0, level = 0.0;
    for (const auto& [w, d] : cells) {
        level += w * d;
        total += w;
    }
    if (total <= 0.0)
        return {};
    level /= total;
    for (const auto& [w, d] : cells)
        sum += w * std::fabs(d - (matchLevel ? level : 0.0));
    return {sum / total, level};
}

// The ticket's measures of one closed hat.
struct Measures {
    std::array<double, 5> octaves{};  // each octave's share of 0-200 ms, dB
    double attack = 0.0;              // the first 5 ms' share of the first 200, dB
    std::array<double, 5> fall{};     // over 30-120 ms, dB/s
};

Measures measure(const std::vector<float>& y, const std::vector<int>& onsets)
{
    Measures m;
    std::array<double, 5> energy{};
    double early = 0.0, whole = 0.0;
    std::array<std::vector<double>, 5> bands;
    for (std::size_t b = 0; b < 5; ++b)
        bands[b] = bandOf(y, kOctaves[b][0], kOctaves[b][1]);
    std::array<std::array<double, 9>, 5> frames{};
    for (const int onset : onsets) {
        const auto s = test::powerSpectrum(y, onset, onset + test::seconds(0.2, kRate), kRate, false);
        for (std::size_t b = 0; b < 5; ++b) {
            energy[b] += test::bandEnergy(s, kOctaves[b][0], kOctaves[b][1]);
            for (std::size_t f = 0; f < 9; ++f)
                frames[b][f] += meanPower(bands[b], onset + test::seconds(0.03 + 0.01 * double(f), kRate),
                                          onset + test::seconds(0.04 + 0.01 * double(f), kRate));
        }
        early += std::pow(test::rms(y, onset, onset + test::seconds(0.005, kRate)), 2.0) * 0.005;
        whole += std::pow(test::rms(y, onset, onset + test::seconds(0.2, kRate)), 2.0) * 0.2;
    }
    double total = 0.0;
    for (const double e : energy)
        total += e;
    for (std::size_t b = 0; b < 5; ++b) {
        m.octaves[b] = test::db(energy[b] / total);
        double slope = 0.0;
        for (std::size_t f = 0; f < 9; ++f)
            slope += (double(f) - 4.0) * test::db(frames[b][f]);
        m.fall[b] = slope / 60.0 / 0.01;  // the sum of (f - 4)^2 is 60
    }
    m.attack = test::db(early / whole);
    return m;
}

double meanMiss(const std::array<double, 5>& a, const std::array<double, 5>& b)
{
    double sum = 0.0;
    for (std::size_t i = 0; i < 5; ++i)
        sum += std::fabs(a[i] - b[i]);
    return sum / 5.0;
}

// ---- The scored Strikes ---------------------------------------------------------------------------------------------

struct Target {
    const char* name;   // the recording
    double velocity;    // the Strike that stands for its Velocity layer
    double pedal;       // below 0: the Closed note
    double seconds;     // how much of it to compare
};
constexpr Target kClosedTargets[] = {{"closed_vl1", 0.2, -1.0, 0.25}, {"closed_vl4", 1.0, -1.0, 0.40}};
constexpr Target kOpenTargets[] = {
    {"open_vl1", 0.2, 0.0, 1.0}, {"open_vl2", 0.45, 0.0, 1.0}, {"open_vl4", 1.0, 0.0, 1.0}};
constexpr Target kHalfTargets[] = {
    {"half_vl1", 0.2, 0.66, 0.75}, {"half_vl3", 0.72, 0.66, 0.75}, {"half_vl4", 1.0, 0.66, 0.75}};

constexpr double kLoopRest = 0.92;  // where MidiLoopPlayer's patterns rest the pedal: PedalPosition 0.08
constexpr int kTakes = 6;  // Strikes averaged: the Model's noise is new at each

// Four Strikes far enough apart to leave each other alone.
std::pair<std::vector<float>, std::vector<int>> strikes(Player& player, const Target& target)
{
    const double apart = target.seconds + (target.pedal < 0.0 ? 0.35 : 1.5);
    std::vector<ModelEvent> events;
    std::vector<int> onsets;
    if (target.pedal >= 0.0)
        events.push_back(pedalEvent(0.0, target.pedal));
    const int takes = target.pedal < 0.0 ? kTakes : 3;
    for (int i = 0; i < takes; ++i) {
        const double t = 0.05 + apart * i;
        events.push_back(noteEvent(t, target.velocity, target.pedal < 0.0 ? Articulation::Closed : Articulation::Bow));
        if (target.pedal >= 0.0 && i + 1 < takes) {  // the ring of an open hat would run into the next take
            ModelEvent quiet = test::choke(test::seconds(t + target.seconds + 0.02, kRate));
            events.push_back(quiet);
        }
    }
    std::vector<float> y = player.play(events, 0.05 + apart * takes);
    for (const ModelEvent& e : events)
        if (e.type == ModelEventType::Strike)
            onsets.push_back(test::onsetFrom(y, e.sampleOffset, kRate));
    return {std::move(y), std::move(onsets)};
}

std::pair<std::vector<float>, std::vector<int>> prototypeStrikes(const Target& target)
{
    std::vector<Gesture> gestures{{0.0, target.pedal < 0.0 ? 0.80 : target.pedal}};
    std::vector<int> onsets;
    for (int i = 0; i < kTakes; ++i)
        gestures.push_back({0.3 + 1.5 * i, -1.0, target.velocity});
    std::vector<float> y = hihat_lab::renderPrototypeV2(gestures, 0.3 + 1.5 * kTakes);
    if (y.empty())
        return {};
    for (std::size_t i = 1; i < gestures.size(); ++i)
        onsets.push_back(test::onsetFrom(y, test::seconds(gestures[i].seconds, kRate), kRate));
    return {std::move(y), std::move(onsets)};
}

void printRow(const char* name, const Measures& m, const Measures* want, const Distance& d)
{
    std::printf("%-34s", name);
    for (const double v : m.octaves)
        std::printf(" %6.1f", v);
    std::printf(" | %6.1f |", m.attack);
    for (const double v : m.fall)
        std::printf(" %5.0f", v);
    if (want != nullptr)
        std::printf(" | %5.1f %6.1f %6.0f %8.1f %+6.1f", meanMiss(m.octaves, want->octaves),
                    std::fabs(m.attack - want->attack), meanMiss(m.fall, want->fall), d.db, d.level);
    std::printf("\n");
}

// ---- The foot -------------------------------------------------------------------------------------------------------

double levelDb(const std::vector<float>& y, double from, double to)
{
    return 2.0 * test::db(test::rms(y, test::seconds(from, kRate), test::seconds(to, kRate)));
}

struct FootMove {
    const char* name;
    std::vector<Gesture> gestures;
    double at;  // when the foot comes down
};

const std::vector<FootMove>& footMoves()
{
    static const std::vector<FootMove> moves = {
        {"chick, u to 0.85", {{0.0, 0.0}, {0.3, 0.85}}, 0.3},
        {"chick, u to 0.96", {{0.0, 0.0}, {0.3, 0.96}}, 0.3},
        {"splash (22 ms)", {{0.0, 0.0}, {0.3, 0.88}, {0.322, 0.0}}, 0.3},
        {"bark after 95 ms", {{0.0, 0.0}, {0.3, -1.0, 1.0, true}, {0.395, 0.96}}, 0.395},
        {"bark after 180 ms", {{0.0, 0.0}, {0.3, -1.0, 1.0, true}, {0.48, 0.96}}, 0.48},
        {"bark after 280 ms", {{0.0, 0.0}, {0.3, -1.0, 1.0, true}, {0.58, 0.96}}, 0.58},
        {"half bark after 150 ms", {{0.0, 0.0}, {0.3, -1.0, 1.0, true}, {0.45, 0.65}}, 0.45},
    };
    return moves;
}

struct FootMeasures {
    double peak = 0.0;                // dB re the peak of the same hat's open Strike
    std::array<double, 3> level{};    // 0-20, 20-60 and 60-150 ms, dB re the same hat's open Strike
    std::array<double, 5> octaves{};  // each octave's share of 0-150 ms, dB
};

// One per move; empty if `play` gives nothing.
std::vector<FootMeasures> measureFeet(const std::function<std::vector<float>(const std::vector<Gesture>&)>& play)
{
    const std::vector<float> open = play({{0.0, 0.0}, {0.3, -1.0, 1.0, true}});
    if (open.empty())
        return {};
    const auto peakDb = [](const std::vector<float>& y, double from) {
        return 2.0 * test::db(test::maxAbs(y, test::seconds(from, kRate), test::seconds(from + 0.1, kRate)));
    };
    const double re = levelDb(open, 0.3, 0.4);
    std::vector<FootMeasures> all;
    for (const FootMove& move : footMoves()) {
        const std::vector<float> y = play(move.gestures);
        FootMeasures m;
        m.peak = peakDb(y, move.at) - peakDb(open, 0.3);
        m.level = {levelDb(y, move.at, move.at + 0.02) - re, levelDb(y, move.at + 0.02, move.at + 0.06) - re,
                   levelDb(y, move.at + 0.06, move.at + 0.15) - re};
        const auto s =
            test::powerSpectrum(y, test::seconds(move.at, kRate), test::seconds(move.at + 0.15, kRate), kRate);
        const double total = test::bandEnergy(s, 250.0, 16000.0);
        for (std::size_t b = 0; b < 5; ++b)
            m.octaves[b] = test::db(test::bandEnergy(s, kOctaves[b][0], kOctaves[b][1]) / total);
        all.push_back(m);
    }
    return all;
}

// How far two hats' feet are apart, dB: half on the levels, half on the three octaves from 2 kHz up that carry them.
double footDistance(const std::vector<FootMeasures>& a, const std::vector<FootMeasures>& b)
{
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t k = 0; k < 3; ++k)
            sum +=
                (std::fabs(a[i].level[k] - b[i].level[k]) + std::fabs(a[i].octaves[k + 2] - b[i].octaves[k + 2])) / 6.0;
    return sum / double(a.size());
}

int score(const std::string& dir, const HiHatData& data, const HiHatData& heldOut)
{
    for (const Target& target : kClosedTargets) {
        const Clip rec = recording(dir, target.name);
        if (rec.empty())
            return 1;
        const bool hard = target.velocity == 1.0;
        std::printf("\nClosed hat against oh_hh_%s_rr1.wav (Strikes at velocity %.1f; the Model's rows average %d)\n",
                    target.name, target.velocity, kTakes);
        std::printf("%-34s %34s | %6s | %29s | %s\n", "", "share of 0-200 ms, dB", "attack",
                    "fall over 30-120 ms, dB/s", "distance from the recording");
        std::printf("%-34s %6s %6s %6s %6s %6s | %6s | %5s %5s %5s %5s %5s | %5s %6s %6s %8s %6s\n", "", "250-1k",
                    "1-2k", "2-4k", "4-8k", "8-16k", "0-5ms", "250", "1k", "2k", "4k", "8k", "oct", "attack", "fall",
                    "picture", "level");
        const std::vector<int> at{rec.onset};
        const Measures want = measure(rec.y, at);
        const Picture picture = pictureOf(rec.y, at, target.seconds);
        printRow("recording", want, nullptr, {});
        const auto row = [&](const std::string& name, const std::pair<std::vector<float>, std::vector<int>>& take) {
            if (take.first.empty()) {
                std::printf("%-34s not in this checkout\n", name.c_str());
                return;
            }
            const Measures m = measure(take.first, take.second);
            printRow(name.c_str(), m, &want,
                     distance(pictureOf(take.first, take.second, target.seconds), picture, true));
        };
        for (int s = 0; s < 3; ++s) {
            Player player(data, s);
            row(std::string(kStrategies[s]) + (s == 1 ? (hard ? " (table fitted on this)" : " (table: vl4)") : ""),
                strikes(player, target));
        }
        // The same Strike under a loop's pedal instead of by its note.
        const Target loop{target.name, target.velocity, kLoopRest, target.seconds};
        for (int s = 0; s < 3; ++s) {
            Player player(data, s);
            row(std::string(kStrategies[s]) + ", a loop's pedal", strikes(player, loop));
        }
        Player other(heldOut, 1);
        row(std::string("DualTable, table from vl1") + (hard ? " (held out)" : ""), strikes(other, target));
        row("prototype v2", prototypeStrikes(target));
    }
    std::printf("\n  oct, attack, fall: mean |difference| in dB, dB and dB/s. picture: mean |difference| over 8 bands "
                "x 0-%.0f ms,\n"
                "  weighted by the recording's level, overall level matched (level: what that took). Lower is closer. "
                "Every row's laws (hihat.toml)\n"
                "  were fitted on both recordings, so only the table is held out in the held-out row.\n",
                400.0);

    std::printf("\nOpen and half-open hat: picture distance, dB, and in brackets the level it was matched by\n");
    for (const auto& targets : {std::vector<Target>(std::begin(kOpenTargets), std::end(kOpenTargets)),
                                std::vector<Target>(std::begin(kHalfTargets), std::end(kHalfTargets))})
        for (const Target& target : targets) {
            const Clip rec = recording(dir, target.name);
            if (rec.empty())
                return 1;
            const Picture picture = pictureOf(rec.y, {rec.onset}, target.seconds);
            Player player(data);
            const auto got = strikes(player, target);
            const auto old = prototypeStrikes(target);
            const Distance now = distance(pictureOf(got.first, got.second, target.seconds), picture, true);
            std::printf("  %-12s velocity %.2f, pedal %.2f: Model %4.1f (%+5.1f)", target.name, target.velocity,
                        target.pedal, now.db, now.level);
            if (!old.first.empty()) {
                const Distance then = distance(pictureOf(old.first, old.second, target.seconds), picture, true);
                std::printf(", prototype v2 %4.1f (%+5.1f)", then.db, then.level);
            }
            std::printf("\n");
        }

    // The foot and the bark, against the prototype judged by ear: the same pedal moves for both.
    std::printf("\nThe foot, Model against prototype v2 on the same moves: dB re the same hat's hard open Strike (its "
                "peak, and its\n0-100 ms level)\n");
    std::printf("%-26s %28s   %28s   %33s   %33s\n", "", "peak, 0-20/20-60/60-150 ms", "v2",
                "250-1k .. 8-16k share, 0-150 ms", "v2");
    Player player(data);
    const std::vector<FootMeasures> now = measureFeet([&](const auto& g) { return player.play(g, 1.2); });
    const std::vector<FootMeasures> then =
        measureFeet([](const auto& g) { return hihat_lab::renderPrototypeV2(g, 1.2); });
    for (std::size_t i = 0; i < now.size(); ++i) {
        std::printf("%-26s", footMoves()[i].name);
        for (const auto* list : {&now, &then})
            if (!list->empty())
                std::printf(" %6.1f %6.1f %6.1f %6.1f  ", (*list)[i].peak, (*list)[i].level[0], (*list)[i].level[1],
                            (*list)[i].level[2]);
        for (const auto* list : {&now, &then}) {
            if (!list->empty())
                for (const double share : (*list)[i].octaves)
                    std::printf(" %5.1f", share);
            std::printf("   ");
        }
        std::printf("\n");
    }
    const auto level = levelDb;
    for (const char* name : {"pedal_vl1", "pedal_vl3", "splash"}) {
        const Clip rec = recording(dir, name), openRec = recording(dir, "open_vl4");
        if (rec.empty() || openRec.empty())
            continue;
        const double re = level(openRec.y, openRec.onset / kRate, openRec.onset / kRate + 0.1),
                     t = rec.onset / kRate + 0.02;
        const auto s = test::powerSpectrum(rec.y, test::seconds(t, kRate), test::seconds(t + 0.15, kRate), kRate);
        const double total = test::bandEnergy(s, 250.0, 16000.0);
        std::printf("%-26s %6.1f %6.1f %6.1f %6.1f  %32s", (std::string("recorded ") + name).c_str(),
                    2.0 * test::db(test::maxAbs(rec.y, 0, int(rec.y.size())) /
                                   test::maxAbs(openRec.y, 0, int(openRec.y.size()))),
                    level(rec.y, t, t + 0.02) - re, level(rec.y, t + 0.02, t + 0.06) - re,
                    level(rec.y, t + 0.06, t + 0.15) - re, "");
        for (const auto& octave : kOctaves)
            std::printf(" %5.1f", test::db(test::bandEnergy(s, octave[0], octave[1]) / total));
        std::printf("\n");
    }
    return test::failures() == 0 ? 0 : 1;
}

// Where the Model and a recording part: one picture minus the other, band by band and moment by moment.
int show(const std::string& dir, const HiHatData& data)
{
    std::vector<std::pair<Target, int>> rows;
    for (const Target& t : kOpenTargets)
        rows.push_back({t, -1});
    for (const Target& t : kHalfTargets)
        rows.push_back({t, -1});
    for (int s = 0; s < 3; ++s)
        for (const Target& t : kClosedTargets)
            rows.push_back({t, s});
    for (const auto& [target, strategy] : rows) {
        const Clip rec = recording(dir, target.name);
        if (rec.empty())
            return 1;
        const Picture want = pictureOf(rec.y, {rec.onset}, target.seconds);
        Player player(data, strategy);
        const auto take = strikes(player, target);
        const Picture got = pictureOf(take.first, take.second, target.seconds);
        std::printf(
            "\n%s%s%s: Model minus recording, dB (the recording's own level in brackets, dB re its loudest cell)\n%14s",
            target.name, strategy >= 0 ? ", " : "", strategy >= 0 ? kStrategies[strategy] : "", "from, ms");
        double loudest = 0.0;
        for (const auto& band : want.power)
            loudest = std::max(loudest, *std::max_element(band.begin(), band.end()));
        for (std::size_t t = 0; t < kTimes && kPictureTimes[t + 1] <= target.seconds; ++t)
            std::printf("%10.0f", 1e3 * kPictureTimes[t]);
        std::printf("\n");
        for (std::size_t b = 0; b < kPictureBands.size(); ++b) {
            std::printf("%5.0f-%5.0f Hz", kPictureBands[b][0], kPictureBands[b][1]);
            for (std::size_t t = 0; t < kTimes && kPictureTimes[t + 1] <= target.seconds; ++t)
                if (want.power[b][t] < 4.0 * want.floor[b])
                    std::printf("%10s", "noise");
                else
                    std::printf(" %+4.0f(%3.0f)",
                                std::clamp(test::db((got.power[b][t] + 1e-14) / want.power[b][t]), -99.0, 99.0),
                                test::db(want.power[b][t] / loudest));
            std::printf("\n");
        }
    }
    return 0;
}

// ---- Fitting --------------------------------------------------------------------------------------------------------

int fit(const std::string& dir, HiHatData data, const std::string& what, const std::string& list, int rounds)
{
    int strategy = -1;
    std::vector<Target> targets;
    if (what == "open")
        targets.assign(std::begin(kOpenTargets), std::end(kOpenTargets));
    else if (what == "half")
        targets.assign(std::begin(kHalfTargets), std::end(kHalfTargets));
    else {
        targets.assign(std::begin(kClosedTargets), std::end(kClosedTargets));
        strategy = what == "modal" ? 0 : what == "dual" ? 1 : what == "micro" ? 2 : -1;
        if (strategy < 0 && what != "foot") {
            std::fprintf(stderr, "hihat_lab: fit open, half, modal, dual, micro or foot\n");
            return 2;
        }
    }
    std::vector<Picture> pictures;
    for (const Target& target : targets) {
        const Clip rec = recording(dir, target.name);
        if (rec.empty())
            return 1;
        pictures.push_back(pictureOf(rec.y, {rec.onset}, target.seconds));
    }
    std::vector<std::string> names;
    std::stringstream cells(list);
    for (std::string cell; std::getline(cells, cell, ',');) {
        const auto found = expandLaw(data.laws, cell);
        if (found.empty()) {
            std::fprintf(stderr, "hihat_lab: no law called %s\n", cell.c_str());
            return 2;
        }
        names.insert(names.end(), found.begin(), found.end());
    }
    // The foot has no recordings loud enough to fit on; the prototype's was judged by ear.
    const std::vector<FootMeasures> prototype =
        measureFeet([](const auto& g) { return hihat_lab::renderPrototypeV2(g, 1.2); });
    if (what == "foot" && prototype.empty()) {
        std::fprintf(stderr, "hihat_lab: the prototype isn't in this checkout\n");
        return 1;
    }
    const auto cost = [&] {
        Player player(data, strategy);
        if (what == "foot")
            return footDistance(measureFeet([&](const auto& g) { return player.play(g, 1.2); }), prototype);
        double sum = 0.0;
        for (std::size_t i = 0; i < targets.size(); ++i) {
            const auto take = strikes(player, targets[i]);
            sum += distance(pictureOf(take.first, take.second, targets[i].seconds), pictures[i], false).db;
        }
        return sum / double(targets.size());
    };
    double best = cost();
    std::printf("start: %.3f dB\n", best);
    double db = 4.0, ratio = 1.5;
    for (int round = 0; round < rounds; ++round) {
        const double before = best;
        for (const std::string& name : names) {
            double& law = *findLaw(data.laws, name);
            const bool isDb = name.find("Db") != std::string::npos;
            for (const int way : {1, -1}) {
                bool moved = false;
                for (int k = 0; k < 4; ++k) {  // on while it helps
                    const double old = law;
                    law = isDb ? std::clamp(law + way * db, -60.0, 12.0) : way > 0 ? law * ratio : law / ratio;
                    if (name.find("Ms") != std::string::npos && name != "bathMs")
                        law = std::clamp(law, 0.4, 20.0);  // above the tick's own rise
                    if (name.find("Shape") != std::string::npos)
                        law = std::clamp(law, 0.5, 2.0);  // a clamp is a clamp: no band runs free
                    const double now = cost();
                    if (now < best - 0.005) {
                        best = now;
                        moved = true;
                    } else {
                        law = old;
                        break;
                    }
                }
                if (moved)
                    break;
            }
        }
        std::printf("round %d (steps %.2f dB, x%.2f): %.3f dB\n", round + 1, db, ratio, best);
        std::fflush(stdout);
        if (best < 1e8 && (before - best < 0.02 * best || round % 2 == 1)) {
            db *= 0.5;
            ratio = std::sqrt(ratio);
        }
    }
    printLaws(data.laws, names);
    return 0;
}

// ---- Listening ------------------------------------------------------------------------------------------------------

// One gesture of the A/B, as the notes a keyboard sends and as the pedal moves and Strikes the prototype takes.
struct Audition {
    const char* name;
    double seconds;
    std::vector<ModelEvent> notes;
    std::vector<Gesture> prototype;
    const char* recording = nullptr;  // the same Strike, recorded
};

std::vector<Audition> auditions()
{
    constexpr double kShut = 0.80, kAt = 0.05;
    const auto one = [&](const char* name, double velocity, const char* recorded) {
        return Audition{name,
                        0.9,
                        {noteEvent(kAt, velocity, Articulation::Closed)},
                        {{0.0, kShut}, {kAt, -1.0, velocity}},
                        recorded};
    };
    std::vector<Audition> list{one("closed, soft (velocity 0.2)", 0.2, "closed_vl1"),
                               one("closed, medium (0.55)", 0.55, nullptr),
                               one("closed, hard (1.0)", 1.0, "closed_vl4")};
    // Two bars of 16ths at 100 bpm, the last 8th of each open.
    Audition groove{"16th groove, 100 bpm, open on the last 8th", 5.4, {}, {{0.0, kShut}}};
    constexpr double kLevels[4] = {0.90, 0.35, 0.60, 0.40};
    for (int i = 0; i < 32; ++i) {
        const double t = kAt + 0.15 * i;
        if (i % 16 == 15)
            continue;
        const bool open = i % 16 == 14;
        const double velocity = open ? 0.85 : kLevels[i % 4];
        groove.notes.push_back(noteEvent(t, velocity, open ? Articulation::Open : Articulation::Closed));
        if (open)
            groove.prototype.push_back({t - 0.002, 0.0});
        if (i % 16 == 0 && i > 0)
            groove.prototype.push_back({t, kShut});
        groove.prototype.push_back({t, -1.0, velocity});
    }
    groove.notes.push_back(noteEvent(kAt + 4.8, 0.9, Articulation::Closed));
    groove.prototype.push_back({kAt + 4.8, kShut, 0.9});
    list.push_back(std::move(groove));
    list.push_back({"bark (open, the foot down after 180 ms)", 1.3,
                    {noteEvent(kAt, 0.95, Articulation::Open), noteEvent(kAt + 0.18, 0.9, Articulation::PedalChick)},
                    {{0.0, 0.0}, {kAt, -1.0, 0.95}, {kAt + 0.18, 0.96}}});
    list.push_back(
        {"chick", 0.8, {noteEvent(kAt, 0.8, Articulation::PedalChick)}, {{0.0, 0.0}, {kAt, 0.90}}, "pedal_vl3"});
    list.push_back({"splash", 1.8, {noteEvent(kAt, 0.8, Articulation::PedalSplash)},
                    {{0.0, 0.0}, {kAt, 0.88}, {kAt + 0.022, 0.0}}, "splash"});
    return list;
}

void append(std::vector<float>& to, const std::vector<float>& clip, double gain)
{
    for (std::size_t n = 0; n < clip.size(); ++n) {
        const std::size_t left = clip.size() - n;
        to.push_back(float(gain * double(clip[n]) * std::min(1.0, double(left) / 480.0)));  // no click at the cut
    }
}

int renderAuditions(const std::string& out, const std::string& recordings, const HiHatData& data)
{
    std::filesystem::create_directories(out);
    std::vector<float> all;
    std::ofstream list(out + "/hihat_closed_ab.txt");
    const auto note = [&](const std::string& name) {
        char line[200];
        std::snprintf(line, sizeof line, "%7.2f s  %s\n", double(all.size()) / kRate, name.c_str());
        list << line;
        std::printf("%s", line);
    };
    const auto gap = [&](double seconds) { all.resize(all.size() + std::size_t(seconds * kRate), 0.0f); };

    // The prototype's level is its own: bring its hard closed Strike to the Model's.
    double prototypeGain = 1.0;
    {
        const Audition hard = auditions()[2];
        Player player(data);
        const std::vector<float> now = player.play(hard.notes, hard.seconds);
        const std::vector<float> then = hihat_lab::renderPrototypeV2(hard.prototype, hard.seconds);
        if (!then.empty())
            prototypeGain =
                test::rms(now, 0, test::seconds(0.25, kRate)) / test::rms(then, 0, test::seconds(0.25, kRate));
    }
    for (const Audition& a : auditions()) {
        if (a.recording != nullptr && !recordings.empty()) {
            const Clip rec = recording(recordings, a.recording);
            if (!rec.empty()) {
                note(std::string(a.name) + ": recording");
                const auto from = rec.y.begin() + std::max(0, rec.onset - test::seconds(0.05, kRate));
                const auto to = from + std::min<std::ptrdiff_t>(rec.y.end() - from, test::seconds(a.seconds, kRate));
                append(all, std::vector<float>(from, to), 1.0);
                gap(0.25);
            }
        }
        for (int s = 0; s < 3; ++s) {
            Player player(data, s);
            note(std::string(a.name) + ": " + kStrategies[s]);
            append(all, player.play(a.notes, a.seconds), 1.0);
            gap(0.25);
        }
        const std::vector<float> then = hihat_lab::renderPrototypeV2(a.prototype, a.seconds);
        if (!then.empty()) {
            note(std::string(a.name) + ": prototype v2, at the Model's level");
            append(all, then, prototypeGain);
        }
        gap(0.75);
    }
    note("end");
    bool ok = test::writeWav24(out + "/hihat_closed_ab.wav", all, int(kRate));

    // The pedal from wide open to pressed hard over 7 s, under steady 8ths at 100 bpm.
    std::ofstream sweepList(out + "/hihat_sweep.txt");
    std::vector<float> sweep;
    for (int s = 0; s < 3; ++s) {
        std::vector<ModelEvent> events;
        for (int i = 0; i <= 1400; ++i)
            events.push_back(pedalEvent(0.005 * i, std::clamp((0.005 * i - 0.3) / 6.7, 0.0, 1.0)));
        for (int i = 0; i < 25; ++i)
            events.push_back(noteEvent(0.05 + 0.3 * i, i % 2 == 0 ? 0.8 : 0.5, Articulation::Bow));
        std::stable_sort(events.begin(), events.end(),
                         [](const ModelEvent& a, const ModelEvent& b) { return a.sampleOffset < b.sampleOffset; });
        Player player(data, s);
        char line[160];
        std::snprintf(line, sizeof line,
                      "%7.2f s  %s: open at %.2f s, the rims meet at about %.2f s, pressed hard at %.2f s\n",
                      double(sweep.size()) / kRate, kStrategies[s], double(sweep.size()) / kRate + 0.3,
                      double(sweep.size()) / kRate + 0.3 + 0.71 * 6.7, double(sweep.size()) / kRate + 7.0);
        sweepList << line;
        std::printf("%s", line);
        append(sweep, player.play(events, 8.0), 1.0);
        sweep.resize(sweep.size() + std::size_t(0.5 * kRate), 0.0f);
    }
    ok = test::writeWav24(out + "/hihat_sweep.wav", sweep, int(kRate)) && ok;
    std::printf(
        "%s %s/hihat_closed_ab.wav (peak %.1f dBFS) and hihat_sweep.wav (peak %.1f dBFS), with their .txt lists\n",
        ok ? "wrote" : "could not write", out.c_str(), 2.0 * test::db(test::maxAbs(all, 0, int(all.size()))),
        2.0 * test::db(test::maxAbs(sweep, 0, int(sweep.size()))));
    return ok ? 0 : 1;
}

// ---- Timing ---------------------------------------------------------------------------------------------------------

int benchmark(const HiHatData& data)
{
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    constexpr int kBlock = 256, kBlocks = 1500, kWarmup = 100;
    std::printf("render() per block of %d at 48 kHz, us (budget: 280 median). A full-velocity Strike every 0.1 s.\n",
                kBlock);
    std::printf("%-46s %7s %7s %7s %7s\n", "", "median", "p95", "p99", "max");
    struct Case {
        const char* name;
        int strategy;
        double pedal;  // below 0: Closed notes
        bool strikes;
    };
    const Case cases[] = {
        {"closed, ClampModal", 0, -1.0, true},          {"closed, DualTable", 1, -1.0, true},
        {"closed, MicroContact", 2, -1.0, true},        {"half open (sizzle), ClampModal", 0, 0.66, true},
        {"half open (sizzle), DualTable", 1, 0.66, true}, {"half open (sizzle), MicroContact", 2, 0.66, true},
        {"wide open, MicroContact", 2, 0.0, true},      {"the pedal pumping, 0.1 s a stroke, DualTable", 1, 2.0, true},
        {"idle", 2, -1.0, false},
    };
    for (const Case& c : cases) {
        Player player(data, c.strategy);
        player.model->prepare(kRate, kBlock);
        player.model->reset();
        std::vector<float> y(kBlock);
        std::vector<double> times;
        for (int b = 0; b < kBlocks; ++b) {
            std::vector<ModelEvent> events;
            if (b == 0 && c.pedal >= 0.0)
                events.push_back(pedalEvent(0.0, std::min(c.pedal, 1.0)));
            if (c.pedal > 1.0 && b % 19 == 9)
                events.push_back(pedalEvent(0.0, b / 19 % 2 == 0 ? 1.0 : 0.0));
            if (c.strikes && b % 19 == 0)
                events.push_back(noteEvent(0.0, 1.0, c.pedal < 0.0 ? Articulation::Closed : Articulation::Bow));
            const auto start = std::chrono::steady_clock::now();
            player.model->render(y.data(), kBlock, events, player.params);
            const std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - start;
            if (b >= kWarmup)
                times.push_back(took.count());
        }
        std::sort(times.begin(), times.end());
        const auto at = [&](double q) { return times[std::size_t(q * double(times.size() - 1))]; };
        std::printf("%-46s %7.1f %7.1f %7.1f %7.1f\n", c.name, at(0.5), at(0.95), at(0.99), times.back());
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    std::vector<std::string> words;
    std::string recordings;
    int rounds = 6;
    HiHatData data = hihat::hihat14(), heldOut = hihat::hihat14HeldOut();
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--set" && i + 1 < argc) {
            const std::string pair = argv[++i];
            const auto eq = pair.find('=');
            double* const law = eq == std::string::npos ? nullptr : findLaw(data.laws, pair.substr(0, eq));
            if (law == nullptr) {
                std::fprintf(stderr, "hihat_lab: --set %s: no such law (a list needs its band: sizzleDb[2]=-3)\n",
                             pair.c_str());
                return 2;
            }
            *law = std::atof(pair.c_str() + eq + 1);
        } else if (arg == "--rounds" && i + 1 < argc) {
            rounds = std::atoi(argv[++i]);
        } else if (arg == "--recordings" && i + 1 < argc) {
            recordings = argv[++i];
        } else {
            words.push_back(arg);
        }
    }
    heldOut.laws = data.laws;
    if (words.size() == 2 && words[0] == "score")
        return score(words[1], data, heldOut);
    if (words.size() == 2 && words[0] == "show")
        return show(words[1], data);
    if (words.size() == 2 && words[0] == "render")
        return renderAuditions(words[1], recordings, data);
    if (words.size() == 4 && words[0] == "fit")
        return fit(words[1], data, words[2], words[3], rounds);
    if (words.size() == 1 && words[0] == "bench")
        return benchmark(data);
    std::fprintf(
        stderr,
        "usage: hihat_lab score <recordings dir> | show <recordings dir> | render <out dir> [--recordings <dir>] |\n"
        "       fit <recordings dir> <open|half|modal|dual|micro|foot> <law,law[2],...> [--rounds N] | bench\n"
        "       each with any number of --set law=value\n");
    return 2;
}
