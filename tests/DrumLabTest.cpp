// The checks of drum_lab (tools/drum_lab/) and of the Drum data loader it shares with the build and the app
// (src/dsp/DrumDataLoader.h). Zero JUCE. That drum_lab's groove is what the app plays is dispatch_test's to check, with
// its Reload TOML: both need the app.
//
//   drum_lab_test   writes its files into a folder of its own, which it removes

#include "Compare.h"
#include "DrumDataLoader.h"
#include "ModelRegistry.h"
#include "OfflineKit.h"
#include "TestAudioUtils.h"
#include "Text.h"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace drum;
using namespace drum::lab;
using test::check;
using test::fmt;
using test::Wav;

fs::path scratch;  // this run's own folder

std::string readFile(const fs::path& path)
{
    std::ostringstream text;
    text << std::ifstream(path).rdbuf();
    return text.str();
}

void writeFile(const fs::path& path, const std::string& text) { std::ofstream(path) << text; }

std::string replaced(std::string text, const std::string& from, const std::string& to)
{
    const auto at = text.find(from);
    if (at == std::string::npos)
        throw std::runtime_error("the test wants to edit '" + from + "', which isn't there");
    return text.replace(at, from.size(), to);
}

// ---- The loader ------------------------------------------------------------------------------------------------------

// To the last bit. (These structs hold nothing but doubles and std::size_t, so there is no padding between.)
template <typename T>
bool same(const T& a, const T& b)
{
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}
bool same(std::span<const ModeRow> a, std::span<const ModeRow> b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

void checkLoader()
{
    std::printf("\nThe Drum data loader:\n");
    for (const DrumData* built : {&drums::crash_cc0(), &drums::crash_dark_cc0(), &drums::ride20(), &drums::flat_ride_cc0()}) {
        std::string error;
        const auto loaded = loadDrumData(std::string(MODE_TABLES) + "/" + built->name, &error);
        if (!loaded) {
            check(false, std::string(built->name) + ": " + error);
            continue;
        }
        const DrumData& read = loaded->view();
        const bool rows = same(read.modes, built->modes) && same(read.wash, built->wash) && same(read.bell, built->bell);
        const bool laws = same(read.excitation, built->excitation) && same(read.tick, built->tick) &&
                          same(read.bloom, built->bloom) && same(read.bowSpot, built->bowSpot) &&
                          same(read.bellSpot, built->bellSpot) && same(read.edgeSpot, built->edgeSpot) &&
                          same(read.peakTargetDbfs, built->peakTargetDbfs);
        char text[200];
        std::snprintf(text, sizeof text, "%s read from its files is what the app is built with, to the last bit: %zu + %zu + %zu Mode rows, "
                      "levelScale %.17g, and every law", built->name, read.modes.size(), read.wash.size(), read.bell.size(), read.levelScale);
        check(rows && laws && same(read.levelScale, built->levelScale) && std::strcmp(read.name, built->name) == 0, text);
    }

    // Every Model that is built from Drum data, on loaded data that nothing else holds any more.
    std::string error;
    bool ok = true;
    int models = 0;
    for (const ModelInfo& info : ModelRegistry::list()) {
        if (info.drumData.empty())
            continue;
        std::unique_ptr<DrumModel> model;
        {
            const auto loaded = loadDrumData(std::string(MODE_TABLES) + "/" + info.drumData, &error);
            model = ModelRegistry::createWithDrumData(info.id, drumDataOf(loaded), &error);
        }
        const std::vector<std::string> litter(1000, std::string(5000, 'x'));  // over what a dangling pointer would point to
        const auto original = ModelRegistry::create(info.id, &error);
        const std::vector<ModelEvent> strikes{test::strike(100, 0.9f), test::strike(9000, 0.4f)};
        const bool same = model && original && litter.size() == 1000 &&
                          test::render(*model, 48000.0, 256, 256, 24000, strikes, defaultParamsFor(*model)) ==
                              test::render(*original, 48000.0, 256, 256, 24000, strikes, defaultParamsFor(*original));
        if (!same)
            std::printf("       %s: %s\n", info.id.c_str(), error.c_str());
        ok = ok && same;
        ++models;
    }
    check(ok && models >= 6, "all " + std::to_string(models) + " Models built from Drum data keep the data they are given alive, and play it as "
                             "they play the built-in one");
    const auto ride = loadDrumData(std::string(MODE_TABLES) + "/ride20");
    std::string noData, noKind;
    ok = !ModelRegistry::createWithDrumData("modal_ride_cpu", nullptr, &noData) &&
         !ModelRegistry::createWithDrumData("shell_kick", drumDataOf(ride), &noKind);
    check(ok && !noData.empty() && !noKind.empty(), "no Drum data, or a Model that isn't built from any, is an error: '" + noKind + "'");

    // Mistakes in the files.
    const fs::path good = fs::path(MODE_TABLES) / "crash_cc0", bad = scratch / "bad_drum";
    fs::copy(good, bad);
    const std::string toml = readFile(good / "drum.toml"), wash = readFile(good / "wash_table.csv");
    const struct {
        const char* what;
        const char* from;
        const char* to;
        const char* says;
    } mistakes[] = {
        {"a word for a number", "tau_stage_s = 0.042", "tau_stage_s = fast", "drum.toml:40: tau_stage_s: 'fast' is neither a number"},
        {"no value", "tau_stage_s = 0.042", "tau_stage_s =", "drum.toml:40: tau_stage_s has no value"},
        {"a missing key", "tau_stage_s = 0.042", "", "bloom.tau_stage_s is missing"},
        {"a negative time", "tau_stage_s = 0.042", "tau_stage_s = -1", "drum.toml:40: bloom.tau_stage_s must be above 0"},
        {"a key given twice", "tau_stage_s = 0.042", "tau_stage_s = 0.042\ntau_stage_s = 0.05", "drum.toml:41: bloom.tau_stage_s was already given on line 40"},
        {"a broken table header", "\n[bloom]", "\n[bloom", "unsupported table header"},
        {"an open string", "name = \"crash_cc0\"", "name = \"crash_cc0", "unterminated string"},
        {"an array of the wrong length", "velocity_layer_range = [1.0, 4.35]", "velocity_layer_range = [1.0]", "excitation.velocity_layer_range must be [lo, hi]"},
        {"a cut that leaves no Mode", "mode_table_cut_db = 6.0", "mode_table_cut_db = -1000", "mode_table.csv: no Mode"},
        {"nan", "peak_target_dbfs = -6.0", "peak_target_dbfs = nan", "is neither a number"},
    };
    int right = 0;
    for (const auto& m : mistakes) {
        writeFile(bad / "drum.toml", replaced(toml, m.from, m.to));
        error.clear();
        const bool said = loadDrumData(bad.string(), &error) == nullptr && error.find(m.says) != std::string::npos;
        if (!said)
            std::printf("       %s: '%s'\n", m.what, error.c_str());
        right += said ? 1 : 0;
    }
    writeFile(bad / "drum.toml", toml);
    const auto broken = [&](const std::string& text, const char* says) {
        writeFile(bad / "wash_table.csv", text);
        error.clear();
        const bool said = loadDrumData(bad.string(), &error) == nullptr && error.find(says) != std::string::npos;
        if (!said)
            std::printf("       expected '%s': '%s'\n", says, error.c_str());
        right += said ? 1 : 0;
    };
    const auto lastRow = wash.rfind('\n', wash.size() - 2) + 1;
    broken(wash.substr(0, lastRow) + "100,oops,1,0\n", "wash_table.csv:");
    broken(wash.substr(0, lastRow) + "100\n", "bad or missing");
    broken(wash.substr(0, lastRow) + "-5,1,1,0\n", "frequency must be positive");
    broken(replaced(wash, "freq_hz", "hertz"), "header lacks freq_hz");
    broken("", "no header row");
    fs::remove(bad / "wash_table.csv");
    error.clear();
    right += loadDrumData(bad.string(), &error) == nullptr && error.find("cannot open") != std::string::npos ? 1 : 0;
    const int all = int(std::size(mistakes)) + 6;
    check(right == all, std::to_string(right) + " of " + std::to_string(all) + " mistakes in drum.toml and the CSVs are caught, and named with "
                        "their file, and their line where there is one");
}

// ---- compare ---------------------------------------------------------------------------------------------------------

constexpr double kPi = std::numbers::pi;

// `seconds` of y(t) from `start` on, with silence before it.
std::vector<float> sound(double rate, double start, double seconds, const std::function<double(double)>& y)
{
    std::vector<float> out(std::size_t(std::lround((start + seconds) * rate)), 0.0f);
    for (std::size_t n = 0; n < out.size(); ++n)
        if (const double t = double(n) / rate - start; t >= 0.0)
            out[n] = float(y(t));
    return out;
}
Wav mono(double rate, std::vector<float> y) { return {rate, {std::move(y)}}; }

std::vector<float> noise(std::size_t count, double level, unsigned seed)
{
    std::mt19937 random(seed);
    std::normal_distribution<double> normal(0.0, level);
    std::vector<float> y(count);
    for (float& s : y)
        s = float(normal(random));
    return y;
}

const CompareRow& row(const Comparison& c, const std::string& start)
{
    for (const CompareRow& r : c.rows)
        if (r.name.starts_with(start))
            return r;
    throw std::runtime_error("no row " + start);
}

std::optional<Comparison> compared(const Wav& a, const Wav& b, const CompareOptions& options = {})
{
    std::string error;
    auto result = compareSounds(a, b, options, &error);
    if (!result)
        std::printf("       %s\n", error.c_str());
    return result;
}

std::string printed(const Comparison& c)
{
    char* text = nullptr;
    std::size_t size = 0;
    FILE* const out = open_memstream(&text, &size);
    printComparison(c, "a.wav", "b.wav", out);
    std::fclose(out);
    std::string result(text, size);
    std::free(text);
    return result;
}

// Whether every difference in a printed table is exactly "0.0", "0 (0%)" or "n/a", and how many there are.
bool allZero(const Comparison& c, int& count)
{
    std::istringstream lines(printed(c));
    bool ok = true;
    count = 0;
    for (std::string line; std::getline(lines, line);) {
        if (!line.starts_with("| ") || line.starts_with("| Measure"))
            continue;
        const auto end = line.rfind(" |"), begin = line.rfind("| ", end - 1) + 2;
        std::string cell = line.substr(begin, end - begin);
        cell.erase(0, cell.find_first_not_of(' '));
        if (cell.ends_with(" ~"))
            cell.resize(cell.size() - 2);
        ok = ok && (cell == "0.0" || cell == "0 (0%)" || cell == "n/a");
        ++count;
    }
    return ok;
}

// Largest |difference| over the rows that have one, by kind of row.
double largest(const Comparison& c, CompareRow::Kind kind)
{
    double most = 0.0;
    for (const CompareRow& r : c.rows)
        if (const auto d = r.difference(); d && r.kind == kind)
            most = std::max(most, std::fabs(*d));
    return most;
}

// A drum-like sound: 40 decaying sines from 150 Hz to `topHz`, with T60s from 2.5 s down to 0.4 s. It rises within
// 0.3 ms, so that it has next to nothing above them, which would come out differently at every sample rate.
double drumTo(double topHz, double t)
{
    double y = 0.0;
    for (int k = 0; k < 40; ++k) {
        const double hz = 150.0 * std::pow(topHz / 150.0, k / 39.0) * (1.0 + 0.003 * ((k * 7) % 5));
        const double decay = 6.91 / (2.5 - 2.1 * k / 39.0);
        y += 0.02 * std::exp(-decay * t) * std::sin(2.0 * kPi * hz * t + k);
    }
    return y * t * t / (t * t + 9e-8);
}
double drumLike(double t) { return drumTo(14000.0, t); }
double darkDrum(double t) { return drumTo(7000.0, t); }

void checkMeasures()
{
    std::printf("\ncompare, on sounds whose measures are known:\n");
    using Kind = CompareRow::Kind;

    // A steady sine: its crest is 10 log10(2) dB.
    const auto sine = [](double hz, double level) {
        return [=](double t) { return level * std::sin(2.0 * kPi * hz * t); };
    };
    const Wav steady = mono(48000.0, sound(48000.0, 0.1, 3.0, sine(1500.0, 0.5)));
    const auto one = compared(steady, steady);
    check(one && std::fabs(*row(*one, "Peak").render + 6.02) < 0.01 && std::fabs(*row(*one, "RMS").render + 9.03) < 0.01 &&
              std::fabs(*row(*one, "Crest (dB)").render - 3.01) < 0.01 && std::fabs(*row(*one, "Spectral").render - 1500.0) < 3.0 &&
              std::fabs(*row(*one, "Band 1 - 2").render) < 0.01 && *row(*one, "Band 4 - 8").render < -40.0 && !row(*one, "T60").render,
          one ? fmt("a sine at half of full scale, 1500 Hz: peak %.2f dBFS, RMS %.2f, crest %.2f dB", *row(*one, "Peak").render,
                    *row(*one, "RMS").render, *row(*one, "Crest (dB)").render) +
                    fmt(", centroid %.0f Hz, all of it in its own band (%.3f dB; the next but one has %.0f dB), and no T60",
                        *row(*one, "Spectral").render, *row(*one, "Band 1 - 2").render, *row(*one, "Band 4 - 8").render)
              : "a sine");

    // Two sines, 4 to 1 in energy.
    const Wav two = mono(48000.0, sound(48000.0, 0.02, 3.0, [&](double t) { return sine(300.0, 0.4)(t) + sine(3000.0, 0.2)(t); }));
    const auto split = compared(two, two);
    check(split && std::fabs(*row(*split, "Band 250").render + 0.97) < 0.05 && std::fabs(*row(*split, "Band 2 - 4").render + 6.99) < 0.05 &&
              std::fabs(*row(*split, "Spectral").render - 840.0) < 5.0,
          split ? fmt("300 Hz and 3 kHz, 4 to 1 in energy: %.2f dB (-0.97) and %.2f dB (-6.99), centroid %.0f Hz (840)",
                      *row(*split, "Band 250").render, *row(*split, "Band 2 - 4").render, *row(*split, "Spectral").render)
                : "two sines");

    // Decaying noise, a random sign on an exact exponential, so that its energy in any window is an integral: each
    // window's share, and T60s from short to longer than the file.
    double worstWindow = 0.0, worstT60 = 0.0, worstNoisy = 0.0, worstCut = 0.0;
    std::string t60s;
    for (const double t60 : {0.15, 0.6, 2.0, 7.0, 12.0}) {
        const double decay = 3.0 * std::log(10.0) / t60;
        std::vector<float> y(std::size_t(48000 * 5), 0.0f);
        const std::vector<float> n = noise(y.size(), 1.0, 7);
        for (std::size_t i = 2400; i < y.size(); ++i)
            y[i] = float(std::copysign(0.1, double(n[i])) * std::exp(-decay * double(i - 2400) / 48000.0));
        const auto c = compared(mono(48000.0, y), mono(48000.0, y));
        const double whole = 1.0 - std::exp(-2.0 * decay * 3.0);
        for (const auto& [name, from, to] : {std::tuple{"Energy 10 -", 0.01, 0.05}, std::tuple{"Energy 50 -", 0.05, 0.25},
                                             std::tuple{"Energy 0.25 -", 0.25, 1.0}})
            if (const double share = (std::exp(-2.0 * decay * from) - std::exp(-2.0 * decay * to)) / whole; c && share > 1e-4)
                worstWindow = std::max(worstWindow, std::fabs(*row(*c, name).render - 10.0 * std::log10(share)));
        const double measured = c && row(*c, "T60").render ? *row(*c, "T60").render : 0.0;
        worstT60 = std::max(worstT60, std::fabs(measured / (1000.0 * t60) - 1.0));
        t60s += fmt(" %.0f (%.0f)", measured, 1000.0 * t60);
        // The same with a noise floor 45 dB down; and cut off where it has fallen by 21 dB.
        std::vector<float> floor = noise(y.size(), 0.1 * std::pow(10.0, -45.0 / 20.0), 8);
        for (std::size_t i = 0; i < y.size(); ++i)
            floor[i] += y[i];
        if (t60 <= 2.0) {
            const auto noisy = compared(mono(48000.0, floor), mono(48000.0, floor));
            const double t = noisy && row(*noisy, "T60").render ? *row(*noisy, "T60").render : 0.0;
            worstNoisy = std::max(worstNoisy, std::fabs(t / (1000.0 * t60) - 1.0));
        }
        if (const std::size_t end = 2400 + std::size_t(48000 * 0.35 * t60); end < y.size()) {
            const std::vector<float> cut(y.begin(), y.begin() + std::ptrdiff_t(end));
            const auto cutShort = compared(mono(48000.0, cut), mono(48000.0, cut));
            const double t = cutShort && row(*cutShort, "T60").render ? *row(*cutShort, "T60").render : 0.0;
            worstCut = std::max(worstCut, std::fabs(t / (1000.0 * t60) - 1.0));
        }
    }
    check(worstWindow < 0.01, fmt("decaying noise: every window's share within %.4f dB of its integral", worstWindow));
    check(worstT60 < 0.01, "T60 of decaying noise, in ms:" + t60s + fmt("; within %.1f%%", 100.0 * worstT60));
    check(worstNoisy < 0.1 && worstCut < 0.12, fmt("with a noise floor 45 dB down, within %.1f%%; cut off after 21 dB of its fall, within %.1f%%",
                                                    100.0 * worstNoisy, 100.0 * worstCut));

    // 20 s, of which a file of 5 s has only 15 dB: too little to say.
    const Wav slow = mono(48000.0, sound(48000.0, 0.05, 5.0, [&](double t) { return sine(1500.0, 0.5)(t) * std::pow(10.0, -3.0 * t / 20.0); }));
    const auto tooSlow = compared(slow, slow);
    check(tooSlow && !row(*tooSlow, "T60").render, "a T60 of 20 s in a file of 5 s is n/a, rather than a guess");

    // The attack's crest: one full-scale sample, and then a tenth of it.
    const Wav click = mono(48000.0, sound(48000.0, 0.01, 0.5, [](double t) { return t < 0.5 / 48000.0 ? 1.0 : (std::lround(t * 48000.0) % 2 ? 0.1 : -0.1); }));
    const auto attack = compared(click, click);
    const double crest = 10.0 * std::log10(240.0 / (1.0 + 239.0 * 0.01));
    check(attack && std::fabs(*row(*attack, "Crest, 0-5").render - crest) < 0.05 && std::fabs(*row(*attack, "Crest, 5-20").render) < 0.05,
          attack ? fmt("a click over a steady tenth of it: crest %.2f dB in the first 5 ms (%.2f), %.2f dB after (0)",
                       *row(*attack, "Crest, 0-5").render, crest, *row(*attack, "Crest, 5-20").render)
                 : "a click");

    // ---- One sound against another version of itself.
    const Wav drum = mono(48000.0, sound(48000.0, 0.05, 3.5, drumLike));
    int count = 0;
    const auto self = compared(drum, drum);
    bool ok = self && allZero(*self, count) && self->meanWindowMiss == 0.0 && self->meanBandMiss == 0.0;
    const auto hiss = mono(48000.0, noise(30000, 0.1, 3));
    int noisyCount = 0;
    const auto selfHiss = compared(hiss, hiss);
    ok = ok && selfHiss && allZero(*selfHiss, noisyCount);
    check(ok && count == 20, "a sound against itself: 0.0 in all " + std::to_string(count) + " rows");

    const Wav moved = mono(48000.0, sound(48000.0, 0.05 + 8229.0 / 48000.0, 3.5, [](double t) { return 0.5 * drumLike(t); }));
    const auto shifted = compared(moved, drum);
    check(shifted && std::fabs(*row(*shifted, "Peak").difference() + 6.02) < 0.01 && std::fabs(*row(*shifted, "RMS").difference() + 6.02) < 0.01 &&
              std::fabs(*row(*shifted, "Crest (dB)").difference()) < 0.01 && largest(*shifted, Kind::Window) < 0.01 &&
              largest(*shifted, Kind::Band) < 0.01 && largest(*shifted, Kind::Hz) < 0.5 && largest(*shifted, Kind::Ms) < 1.0,
          shifted ? fmt("171.4 ms later and at half the level: %.2f dB in the peak and %.2f dB in the RMS, and nothing anywhere else",
                        *row(*shifted, "Peak").difference(), *row(*shifted, "RMS").difference())
                  : "later and quieter");

    // A peak falls between two samples, at other places for every rate, and the onset is a whole sample.
    double worstCrest = 0.0, worst = 0.0, worstMs = 0.0;
    for (const double rate : {44100.0, 88200.0, 96000.0}) {
        const auto other = compared(mono(rate, sound(rate, 0.02, 3.2, drumLike)), drum);
        ok = other.has_value();
        if (other) {
            worstCrest = std::max(worstCrest, largest(*other, Kind::Level));
            for (const Kind kind : {Kind::Window, Kind::Band})
                worst = std::max(worst, largest(*other, kind));
            worstMs = std::max(worstMs, std::fabs(*row(*other, "T60").difference() / *row(*other, "T60").reference));
        }
    }
    check(ok && worst < 0.25 && worstCrest < 0.5 && worstMs < 0.005,
          fmt("the same sound at 44.1, 88.2 and 96 kHz against 48 kHz: energies within %.2f dB, peak and crests within %.2f dB, T60 within %.2f%%",
              worst, worstCrest, 100.0 * worstMs));
    const Wav dark = mono(48000.0, sound(48000.0, 0.05, 3.5, darkDrum));
    const auto narrow = compared(mono(22050.0, sound(22050.0, 0.02, 3.2, darkDrum)), dark);
    check(narrow && !row(*narrow, "Band 8 - 16").difference() && row(*narrow, "Band 4 - 8").difference() &&
              largest(*narrow, Kind::Band) < 0.3 && printed(*narrow).find("| Band 8 - 16 kHz              |       n/a |       n/a |") != std::string::npos,
          "at 22.05 kHz the top band is n/a, and the others still compare");

    const std::vector<float>& y = drum.channels[0];
    std::vector<float> flipped(y), silent(y.size(), 0.0f);
    for (float& s : flipped)
        s = -s;
    const auto both = compared({48000.0, {y, y}}, drum), opposite = compared({48000.0, {y, flipped}}, drum), left = compared({48000.0, {y, silent}}, drum);
    int bothRows = 0, oppositeRows = 0;
    check(both && opposite && left && allZero(*both, bothRows) && allZero(*opposite, oppositeRows) &&
              std::fabs(*row(*left, "RMS").difference() + 3.01) < 0.01 && std::fabs(*row(*left, "Peak").difference()) < 0.01 &&
              largest(*left, Kind::Window) < 0.01 && largest(*left, Kind::Band) < 0.01,
          "stereo: the same in both channels is the mono sound, in opposite phase too; in one channel only, it has 3 dB less RMS");

    // Offsets, lengths, noise and more than one Strike.
    std::vector<float> offset(y);
    for (float& s : offset)
        s += 0.1f;
    const auto lifted = compared(mono(48000.0, offset), drum);
    check(lifted && largest(*lifted, Kind::Level) < 0.2 && largest(*lifted, Kind::Band) < 0.1 && std::fabs(lifted->render.onset - 0.05) < 0.001,
          "a constant offset is taken out first");
    const auto brief = compared(mono(48000.0, std::vector<float>(y.begin(), y.begin() + 2400 + 24000)), drum);
    check(brief && std::fabs(brief->seconds - 0.5) < 0.001 && largest(*brief, Kind::Window) < 0.01 && !brief->cutByNextStrike &&
              row(*brief, "Energy 0.25 - 0.5 s").difference() && !row(*brief, "Energy 1 - 3 s").render,
          "half a second against 3.5 s: both are measured for half a second");

    std::vector<float> twice(48000 * 5, 0.0f);
    for (std::size_t n = 0; n < y.size(); ++n) {
        twice[n] += 0.4f * y[n];
        if (n + 57600 < twice.size())
            twice[n + 57600] += y[n];
    }
    const auto first = compared(mono(48000.0, twice), drum);
    const auto second = compared(mono(48000.0, twice), drum, {.renderAt = 1.2});
    check(first && first->cutByNextStrike && std::fabs(first->seconds - 1.2) < 0.012 && std::fabs(*row(*first, "Peak").difference() + 7.96) < 0.02 &&
              second && std::fabs(second->render.onset - 1.25) < 0.001 && !second->cutByNextStrike && std::fabs(*row(*second, "Peak").difference()) < 0.5,
          first ? fmt("two Strikes 1.2 s apart: the first is measured for %.3f s, up to the next; --render-at picks the second", first->seconds)
                : "two Strikes");

    std::vector<float> hissy(dark.channels[0]);
    const std::vector<float> floor = noise(y.size(), 1e-4, 5);
    for (std::size_t n = 0; n < hissy.size(); ++n)
        hissy[n] += floor[n];
    const auto noted = compared(mono(48000.0, hissy), dark);
    check(noted && noted->render.noiseDbfs && std::fabs(*noted->render.noiseDbfs + 80.0) < 1.0 && !noted->reference.noiseDbfs &&
              row(*noted, "Band 8 - 16").noisy && !row(*noted, "Band 1 - 2").noisy && printed(*noted).find("~") != std::string::npos,
          noted && noted->render.noiseDbfs ? fmt("a noise floor of -80 dBFS is found (%.1f), and marks the band that has little else in it", *noted->render.noiseDbfs)
                                           : "a noise floor is found");

    std::vector<float> loud(y);
    const float over = 1.3f / float(test::maxAbs(y, 0, int(y.size())));
    for (float& s : loud)
        s = std::clamp(over * s, -1.0f, 1.0f);
    const auto clipped = compared(mono(48000.0, loud), drum);
    check(clipped && clipped->render.clipped && !clipped->reference.clipped && printed(*clipped).find("CLIPPED") != std::string::npos,
          "a clipped file is said to be one");

    // What can't be compared says why.
    const auto refuses = [&](const Wav& a, const CompareOptions& options, const char* says) {
        std::string error;
        const bool said = !compareSounds(a, drum, options, &error) && error.find(says) != std::string::npos;
        if (!said)
            std::printf("       expected '%s': '%s'\n", says, error.c_str());
        return said;
    };
    std::vector<float> broken(y);
    broken[5000] = std::nanf("");
    ok = refuses(mono(48000.0, std::vector<float>(48000, 0.0f)), {}, "the render is silent");
    ok = refuses(mono(48000.0, {}), {}, "the render is empty") && ok;
    ok = refuses(mono(48000.0, broken), {}, "not a number") && ok;
    ok = refuses(drum, {.renderAt = 9.0}, "only 3.550 s long") && ok;
    ok = refuses(mono(48000.0, std::vector<float>(y.begin(), y.begin() + 2500)), {}, "less than 10 ms") && ok;
    check(ok, "silence, an empty file, a NaN, a start past the end and a sound of 2 ms are refused, each with its reason");
}

// ---- The program itself ------------------------------------------------------------------------------------------------

struct Outcome {
    int exitCode = -1;
    std::string out, err;
};

Outcome run(const std::vector<std::string>& arguments)
{
    std::string command = std::string("cd '") + scratch.string() + "' && '" + DRUM_LAB_PROGRAM + "'";
    for (const std::string& a : arguments)
        command += " '" + a + "'";
    command += " > out.txt 2> err.txt";
    const int status = std::system(command.c_str());
    Outcome outcome;
    outcome.exitCode = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    outcome.out = readFile(scratch / "out.txt");
    outcome.err = readFile(scratch / "err.txt");
    // Under MTL_DEBUG_LAYER=1 Metal says so there itself, in a line of its own.
    if (const auto banner = outcome.err.find("Metal API Validation Enabled"); banner != std::string::npos) {
        const auto line = outcome.err.rfind('\n', banner);
        const auto from = line == std::string::npos ? 0 : line + 1;
        outcome.err.erase(from, outcome.err.find('\n', banner) + 1 - from);
    }
    return outcome;
}

std::string joined(const std::vector<std::string>& arguments)
{
    std::string text = "drum_lab";
    for (const std::string& a : arguments)
        text += " " + a;
    return text;
}

// The samples that a WAV holds of `y`.
bool holds(const std::string& name, const std::vector<std::vector<float>>& y, double sampleRate)
{
    const auto wav = test::readWav((scratch / name).string());
    if (!wav || wav->sampleRate != sampleRate || wav->channels.size() != y.size() || wav->frames() != y[0].size())
        return false;
    for (std::size_t c = 0; c < y.size(); ++c)
        if (test::maxAbsDiff(wav->channels[c], y[c], 0, int(y[c].size())) > 2e-7)
            return false;
    return true;
}

void checkProgram()
{
    std::printf("\nThe program:\n");
    bool ok = true;
    const auto works = [&](const std::vector<std::string>& arguments, const char* says) {
        const Outcome o = run(arguments);
        const bool good = o.exitCode == 0 && o.err.empty() && o.out.find(says) != std::string::npos;
        if (!good)
            std::printf("       %s: exit %d, '%s'\n", joined(arguments).c_str(), o.exitCode, o.err.c_str());
        ok = ok && good;
        return o;
    };

    // Help and lists.
    works({"help"}, "Try:");
    works({"--help"}, "Try:");
    works({"help", "render"}, "--model MODEL");
    works({"render", "--help"}, "--model MODEL");
    works({"help", "groove"}, "--pattern PATTERN");
    works({"help", "compare"}, "--ref FILE.wav");
    works({"help", "score"}, "0.05:vel=0.3");
    const Outcome models = works({"list-models"}, "hihat_modal");
    for (const ModelInfo& info : ModelRegistry::list())
        ok = ok && models.out.find(info.id + "  -  " + info.displayName) != std::string::npos;
    works({"list-models", "hihat_modal"}, "ClampModal | DualTable | MicroContact, default DualTable");
    works({"list-slots"}, "cym_1     Ride        modal_ride_cpu");
    works({"list-patterns"}, "jazz_comping");
    check(ok, "help, the help of every command, list-models with every Model in it, list-slots and list-patterns");

    // The ticket's command lines.
    ok = true;
    works({"render", "--model", "hihat_modal", "--param", "closed_strategy=DualTable", "--param", "pedal_tightness=0.85", "--score",
           "0.05:vel=0.3,0.6:vel=0.7,1.2:vel=1.0", "--out", "hat_test.wav"}, "3 Strikes");
    {
        const auto model = ModelRegistry::create("hihat_modal");
        ModelParams params = defaultParamsFor(*model);
        test::set(*model, params, "tightness", 0.85f);
        const std::vector<ModelEvent> strikes{test::strike(2400, 0.3f), test::strike(28800, 0.7f), test::strike(57600, 1.0f)};
        ok = holds("hat_test.wav", {test::render(*model, 48000.0, 256, 256, 249600, strikes, params)}, 48000.0) && ok;
    }
    check(ok, "render: the ticket's hi-hat, sample for sample what the Model gives");

    ok = true;
    works({"groove", "--pattern", "jazz_comping", "--bpm", "142", "--bars", "4", "--slot", "cym_1=modal_ride_cpu", "--slot",
           "hat_0=hihat_modal", "--out", "jazz_groove.wav"}, "Jazz Comping, 4 bars at 142 bpm");
    {
        OfflineKit kit(48000.0, 256);
        std::string error;
        ok = kit.setDefaultKit(&error) && ok;
        const KitTake take = kit.playLoop(2, kBpmRange.stored(142.0f), kUnitRange.stored(0.65f), sampleOfBeat(16.0, 142.0f, 48000.0), 144000);
        ok = holds("jazz_groove.wav", {take.left, take.right}, 48000.0) && ok;
    }
    check(ok, "groove: the ticket's jazz groove, sample for sample what the kit gives");

    // Its bars end inside a block, and the pattern's next pass starts right there: none of that may be heard.
    ok = true;
    int played = 0, inside = 0, tempos = 0;
    std::mt19937 random(4);
    const auto patterns = builtInLoopPatterns();
    for (std::size_t p = 0; p < patterns.size(); ++p)
        for (const int passes : {1, 2})
            for (int tempo = 0; tempo < 60; ++tempo, ++tempos) {
                // Any at all, and those whose bars end on a sample or a rounding error away from one.
                const float bpm = kBpmRange.stored(tempo % 3 == 0 ? float(40 + 4 * tempo / 3 * 2)
                                                                  : std::uniform_real_distribution<float>(40.0f, 240.0f)(random));
                const double rate = tempo % 2 == 0 ? 48000.0 : 44100.0;
                std::array<int, std::size_t(kTotalKitSlots)> expected{};
                for (const LoopEvent& e : patterns[p].events)
                    if (const MidiRoute route = routeMidiNote(e.midiNote); !e.isCc4 && route.slotIndex >= 0)
                        expected[std::size_t(route.slotIndex)] += passes;
                OfflineKit empty(rate, 256);  // the player and its events, without the Models
                const auto end = sampleOfBeat(passes * patterns[p].lengthBeats, bpm, rate);
                const KitTake take = empty.playLoop(int(p), bpm, 0.0f, end, 4800);
                ok = ok && take.strikes == expected && take.left.size() == std::size_t(end + 4800);
                inside += end % 256 != 0 ? 1 : 0;
                for (const int count : take.strikes)
                    played += count;
            }
    check(ok, "groove: once or twice through every pattern plays each of its notes that often, and not the first of the next pass (" +
                  std::to_string(played) + " Strikes; " + std::to_string(inside) + " of " + std::to_string(tempos) + " ends inside a block)");

    ok = true;
    works({"compare", "--render", "hat_test.wav", "--ref", "jazz_groove.wav"}, "| Spectral centroid (Hz)");
    const Outcome itself = works({"compare", "--render", "jazz_groove.wav", "--ref", "jazz_groove.wav"}, "Mean |difference|: 0.0 dB over the time windows, 0.0 dB over the bands.");
    check(ok, "compare: a render against another one, and a file against itself");

    // Everything else that can be asked for.
    ok = true;
    writeFile(scratch / "score.txt", "# a bark\n0: pedal=1\n0.05: vel=1 : art=open   # let it ring\n\n0.4: pedal=0\n");
    works({"render", "--model", "hihat_modal", "--score", "@score.txt", "--tail", "0.5", "--rate", "44100", "--block", "64", "--out", "bark.wav"}, "44100 Hz");
    works({"render", "--model=hihat_modal", "--score=0:pedal=1;0.05:vel=1:art=open;0.4:pedal=0", "--tail=0.5", "--rate=44100", "--block=64", "--out=bark2.wav"}, "Wrote bark2.wav");
    ok = ok && readFile(scratch / "bark.wav") == readFile(scratch / "bark2.wav");
    works({"render", "--model", "modal_cymbal_cpu", "--param", "bloomArrivalMs=42ms", "--param", "bloom=on", "--param", "gain=-6", "--param", "tune=-1.5",
           "--param", "decay=1.5", "--out", "crash.wav"}, "bloomArrivalMs   42 ms");
    works({"render", "--model", "modal_cymbal_cpu", "--out", "built_in.wav"}, "Wrote");
    works({"render", "--model", "modal_cymbal_cpu", "--drum-data", std::string(MODE_TABLES) + "/crash_cc0", "--out", "loaded.wav"}, "526 Modes");
    ok = ok && readFile(scratch / "built_in.wav") == readFile(scratch / "loaded.wav");
    check(ok, "render: a score from a file, --name=value, units, and --drum-data on unedited files, which changes nothing");
    ok = true;
    works({"groove", "--score", "0:slot=kick,0.5:note=38:vel=0.6,1:slot=ride:art=bell,1.2:slot=ride:choke,1.5:pedal=1,1.5:note=46", "--param", "kick.gain=-3dB",
           "--param", "RIDE.pan=-0.5", "--param", "masterGain=-20", "--param", "snare.mute=on", "--tail", "1", "--out", "own.wav"}, "A score of 6 events");
    works({"groove", "--pattern", "funk_groove", "--slot", "crash_1=none", "--swing", "0", "--drum-data", std::string("ride=") + MODE_TABLES + "/ride20", "--out",
           "funk.wav"}, "2 bars at 98 bpm");
    check(ok, "groove: a score of its own, slots by name and by note, and the slots' and the kit's parameters");

    // Mistakes.
    writeFile(scratch / "empty_score.txt", "# nothing\n");
    writeFile(scratch / "text.wav", "this is no WAV");
    test::writeWav24((scratch / "silent.wav").string(), std::vector<float>(48000, 0.0f), 48000);
    fs::create_directories(scratch / "broken_drum");
    writeFile(scratch / "broken_drum" / "drum.toml", "[drum]\nname = crash\n");
    using Arguments = std::vector<std::string>;
    const struct {
        Arguments arguments;
        int exitCode;
        const char* says;
    } mistakes[] = {
        {{}, 2, "drum_lab render"},
        {{"rendr"}, 2, "no command 'rendr' (there are: render, groove"},
        {{"help", "me"}, 2, "no help on 'me'"},
        {{"list-models", "gong"}, 2, "no Model 'gong' (there are: "},
        {{"render", "--out", "x.wav"}, 2, "render needs --model"},
        {{"render", "--model", "sine"}, 2, "render needs --out"},
        {{"render", "--model", "gong", "--out", "x.wav"}, 2, "no Model 'gong'"},
        {{"render", "--modle", "sine"}, 2, "render has no option '--modle' (it has: --model"},
        {{"render", "--model"}, 2, "--model needs a value"},
        {{"render", "--model", "sine", "--model", "sine"}, 2, "--model is given twice"},
        {{"render", "--model", "hihat_modal", "--param", "sizle=1", "--out", "x.wav"}, 2, "hihat_modal has no parameter 'sizle' (it has: closedStrategy, tightness"},
        {{"render", "--model", "hihat_modal", "--param", "sizzle", "--out", "x.wav"}, 2, "it has the form ID=VALUE"},
        {{"render", "--model", "hihat_modal", "--param", "sizzle=loud", "--out", "x.wav"}, 2, "hihat_modal.sizzle: 'loud' is not a number"},
        {{"render", "--model", "hihat_modal", "--param", "sizzle=1.5", "--out", "x.wav"}, 2, "hihat_modal.sizzle: 1.5 is out of range (0 to 1)"},
        {{"render", "--model", "hihat_modal", "--param", "closedStrategy=Tight", "--out", "x.wav"}, 2, "no choice 'Tight' (it has: ClampModal | DualTable | MicroContact)"},
        {{"render", "--model", "modal_cymbal_cpu", "--param", "bloom=maybe", "--out", "x.wav"}, 2, "'maybe' is neither on nor off"},
        {{"render", "--model", "modal_cymbal_cpu", "--param", "decay=9", "--out", "x.wav"}, 2, "decay: 9 is out of range (0.25 to 4)"},
        {{"render", "--model", "hihat_modal", "--score", "soon", "--out", "x.wav"}, 2, "score event 'soon': it must start with a time"},
        {{"render", "--model", "hihat_modal", "--score", "0.1:vel=2", "--out", "x.wav"}, 2, "2 is out of range (0 to 1)"},
        {{"render", "--model", "hihat_modal", "--score", "0.1:vel", "--out", "x.wav"}, 2, "'vel' is neither strike, choke nor release"},
        {{"render", "--model", "hihat_modal", "--score", "0.1:art=slap", "--out", "x.wav"}, 2, "no articulation 'slap' (there are: default, center"},
        {{"render", "--model", "hihat_modal", "--score", "0.1:choke:vel=1", "--out", "x.wav"}, 2, "vel belongs to a Strike"},
        {{"render", "--model", "hihat_modal", "--score", "0.1:slot=kick", "--out", "x.wav"}, 2, "no key 'slot' here"},
        {{"render", "--model", "hihat_modal", "--score", ",", "--out", "x.wav"}, 2, "the score has no events"},
        {{"render", "--model", "hihat_modal", "--score", "@empty_score.txt", "--out", "x.wav"}, 2, "the score has no events"},
        {{"render", "--model", "hihat_modal", "--score", "@nowhere.txt", "--out", "x.wav"}, 2, "cannot open the score nowhere.txt"},
        {{"render", "--model", "hihat_modal", "--rate", "48000.5", "--out", "x.wav"}, 2, "--rate: 48000.5 is not a whole number"},
        {{"render", "--model", "hihat_modal", "--rate", "1", "--out", "x.wav"}, 2, "--rate: 1 is out of range (8000 to 384000)"},
        {{"render", "--model", "hihat_modal", "--score", "1e9", "--out", "x.wav"}, 2, "20 minutes are the most"},
        {{"render", "--model", "hihat_modal", "--tail", "0.1", "--out", "no/such/folder/x.wav"}, 1, "cannot write no/such/folder/x.wav: No such file"},
        {{"render", "--model", "shell_kick", "--drum-data", "broken_drum", "--out", "x.wav"}, 2, "shell_kick isn't built from a drum.toml"},
        {{"render", "--model", "modal_ride_cpu", "--drum-data", "nowhere", "--out", "x.wav"}, 1, "cannot open nowhere/drum.toml"},
        {{"render", "--model", "modal_ride_cpu", "--drum-data", "broken_drum", "--out", "x.wav"}, 1, "broken_drum/drum.toml:2: name: 'crash' is neither"},
        {{"groove", "--out", "x.wav"}, 2, "either a --pattern or a --score"},
        {{"groove", "--pattern", "polka", "--out", "x.wav"}, 2, "no pattern 'polka' (there are: basic_rock"},
        {{"groove", "--pattern", "basic_rock", "--bpm", "20", "--out", "x.wav"}, 2, "--bpm: 20 is out of range (40 to 240)"},
        {{"groove", "--pattern", "basic_rock", "--bars", "0", "--out", "x.wav"}, 2, "--bars: 0 is out of range"},
        {{"groove", "--pattern", "basic_rock", "--slot", "cym_99=sine", "--out", "x.wav"}, 2, "no slot 'cym_99' (list-slots shows them: shell_0"},
        {{"groove", "--pattern", "basic_rock", "--slot", "ride=gong", "--out", "x.wav"}, 2, "no Model 'gong'"},
        {{"groove", "--pattern", "basic_rock", "--param", "loudness=1", "--out", "x.wav"}, 2, "the whole kit has masterGain"},
        {{"groove", "--pattern", "basic_rock", "--param", "aux_3.sizzle=1", "--out", "x.wav"}, 2, "that slot is empty"},
        {{"groove", "--pattern", "basic_rock", "--param", "ride.gain=20", "--out", "x.wav"}, 2, "cym_1.gain: 20 is out of range (-200 to 6.02 dB)"},
        {{"groove", "--score", "0.1", "--out", "x.wav"}, 2, "say what plays it: slot=SLOT or note=NUMBER"},
        {{"groove", "--score", "0.1:note=3", "--out", "x.wav"}, 2, "MIDI note 3 plays nothing"},
        {{"groove", "--score", "0.1:note=38", "--bars", "2", "--out", "x.wav"}, 2, "--bars goes with a --pattern"},
        {{"compare", "--render", "hat_test.wav"}, 2, "compare needs --ref"},
        {{"compare", "--render", "hat_test.wav", "--ref", "nowhere.wav"}, 1, "nowhere.wav: cannot open"},
        {{"compare", "--render", "text.wav", "--ref", "hat_test.wav"}, 1, "text.wav: not a WAV file"},
        {{"compare", "--render", "silent.wav", "--ref", "hat_test.wav"}, 1, "the render is silent"},
        {{"compare", "--render", "hat_test.wav", "--ref", "hat_test.wav", "--ref-at", "60"}, 1, "the reference is only 5.200 s long"},
    };
    int right = 0;
    for (const auto& m : mistakes) {
        const Outcome o = run(m.arguments);
        const bool said = o.exitCode == m.exitCode && o.err.find(m.says) != std::string::npos && (m.arguments.empty() || o.err.starts_with("drum_lab: "));
        if (!said)
            std::printf("       %s: exit %d, expected '%s': '%s'\n", joined(m.arguments).c_str(), o.exitCode, m.says, o.err.c_str());
        right += said ? 1 : 0;
    }
    const int all = int(std::size(mistakes));
    check(right == all && !fs::exists(scratch / "x.wav"),
          std::to_string(right) + " of " + std::to_string(all) + " mistakes stop it with a message on stderr that names them, exit code 2 for the command "
          "line and 1 for a file, and nothing written");
}

} // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    scratch = fs::temp_directory_path() / ("drum_lab_test_" + std::to_string(getpid()));
    fs::create_directories(scratch);
    try {
        checkLoader();
        checkMeasures();
        checkProgram();
    } catch (const std::exception& e) {
        check(false, std::string("stopped by an exception: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(scratch, ignored);
    std::printf("\ndrum_lab_test: %s\n",
                test::failures() == 0 ? "all checks passed" : (std::to_string(test::failures()) + " check(s) FAILED").c_str());
    return test::failures() == 0 ? 0 : 1;
}
