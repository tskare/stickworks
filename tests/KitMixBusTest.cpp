// kit_mix_bus_test: the kit's mix bus (src/dsp/KitMixBus.h), its room (RoomReverb.h) and the snare's sympathetic bleed
// (SympatheticBleed.h), without JUCE or an audio device.
//
//   kit_mix_bus_test [--bench] [--wav <directory>]
//
// First the bus by itself, on signals that show one thing at a time; then the default kit with its real Models, through
// KitMixer, on the built-in loops. Prints a [PASS] or [FAIL] line per check and exits non-zero if any check fails.
//
// --bench prints the bus's time per block instead, which depends on the machine and its load. --wav writes loops played
// dry, with the app's defaults and with each part by itself, all at the same gain, and checks nothing.

#include "KitLayout.h"
#include "KitMixBus.h"
#include "KitMixer.h"
#include "MidiLoopPlayer.h"
#include "ModelRegistry.h"
#include "RoomReverb.h"
#include "ScopedFlushDenormals.h"
#include "TestAudioUtils.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace drum;
using test::check;
using test::fmt;

using Signal = std::vector<float>;
struct Stereo {
    Signal left, right;
};

constexpr double kTwoPi = 2.0 * std::numbers::pi;
constexpr std::size_t kSnare = SympatheticBleed::kTargetSlot;
const double kRates[] = {32000.0, 44100.0, 48000.0, 88200.0, 96000.0, 192000.0};

// To the bit: unlike ==, this tells -0 from 0 and takes a NaN for itself.
bool sameBits(const Signal& a, const Signal& b, std::size_t from = 0)
{
    return a.size() == b.size() && from < a.size() &&
           std::memcmp(a.data() + from, b.data() + from, (a.size() - from) * sizeof(float)) == 0;
}
bool sameBits(const Stereo& a, const Stereo& b, std::size_t from = 0)
{
    return sameBits(a.left, b.left, from) && sameBits(a.right, b.right, from);
}
double largestDifference(const Stereo& a, const Stereo& b)
{
    const int n = int(a.left.size());
    return std::max(test::maxAbsDiff(a.left, b.left, 0, n), test::maxAbsDiff(a.right, b.right, 0, n));
}
double peakOf(const Stereo& x, int from = 0, int to = -1)
{
    const int end = to < 0 ? int(x.left.size()) : to;
    return std::max(test::maxAbs(x.left, from, end), test::maxAbs(x.right, from, end));
}
double largestStep(const Stereo& x, int from, int to)
{
    return std::max(test::maxStep(x.left, from, to), test::maxStep(x.right, from, to));
}
bool allFinite(const Stereo& x) { return test::countNonFinite(x.left) + test::countNonFinite(x.right) == 0; }

Signal noise(int length, float level, unsigned seed)
{
    std::mt19937 random(seed);
    std::normal_distribution<float> draw(0.0f, level);
    Signal x(std::size_t(length), 0.0f);
    for (float& v : x)
        v = draw(random);
    return x;
}

// ---- The bus by itself -------------------------------------------------------------------------------------------------------

// What goes into the bus: a direct sum, and slots for the overheads.
struct Input {
    Stereo direct;
    std::vector<std::pair<std::size_t, Signal>> slots;
};

// Blocks of blockSize, cut short at `cuts`, so that a parameter can change at the same sample whatever the block size.
template <typename Block>
void inBlocks(int total, int blockSize, const std::vector<int>& cuts, Block&& block)
{
    for (int at = 0; at < total;) {
        int end = std::min(total, at + blockSize);
        for (const int cut : cuts)
            if (cut > at && cut < end)
                end = cut;
        block(at, end - at);
        at = end;
    }
}

Stereo throughBus(KitMixBus& bus, const Input& in, double sampleRate, int blockSize,
                  const std::function<MixBusParams(int)>& paramsAt, const std::vector<int>& cuts = {})
{
    ScopedFlushDenormals flush;
    Stereo out = in.direct;
    bus.prepare(sampleRate, blockSize);
    inBlocks(int(out.left.size()), blockSize, cuts, [&](int at, int n) {
        bus.beginBlock(paramsAt(at), at == 0);
        for (const auto& [slot, x] : in.slots)
            bus.addSlot(slot, x.data() + at, n, 1.0f, 1.0f);
        bus.process(out.left.data() + at, out.right.data() + at, n);
    });
    return out;
}
Stereo throughBus(const Input& in, double sampleRate, int blockSize, const MixBusParams& params)
{
    KitMixBus bus;
    return throughBus(bus, in, sampleRate, blockSize, [&](int) { return params; });
}

// Bursts of full-scale noise on eight slots, and the direct sum of them.
Input burstsOn(int length, double sampleRate, float level = 0.3f)
{
    Input in;
    in.direct = {Signal(std::size_t(length), 0.0f), Signal(std::size_t(length), 0.0f)};
    const std::size_t slots[] = {0, 1, 2, 4, 10, 11, 12, 13};
    for (std::size_t i = 0; i < std::size(slots); ++i) {
        Signal x = noise(length, level, unsigned(i + 1));
        for (int n = 0; n < length; ++n) {
            const double t = std::fmod(double(n) / sampleRate + 0.07 * double(i), 0.5);
            x[std::size_t(n)] *= float(std::exp(-25.0 * t));
            in.direct.left[std::size_t(n)] += x[std::size_t(n)] * (i % 2 == 0 ? 1.0f : 0.5f);
            in.direct.right[std::size_t(n)] += x[std::size_t(n)] * (i % 3 == 0 ? 1.0f : 0.4f);
        }
        in.slots.push_back({slots[i], std::move(x)});
    }
    return in;
}

constexpr MixBusParams kEverything{
    .overheadLevel = 1.0f, .roomLevel = 1.0f, .roomSize = 1.0f, .busCompAmount = 1.0f, .dryBypass = false};

MixBusParams bypassed(MixBusParams p)
{
    p.dryBypass = true;
    return p;
}

void checkBypass()
{
    // Sustained noise far over full scale, impulses, silence, and negative zeros and denormals, which a sum would lose.
    Input in = burstsOn(48000, 48000.0, 3.0f);
    in.direct.left[100] = 1.0f;
    in.direct.right[200] = -20.0f;
    for (std::size_t n = 24000; n < 25000; ++n) {
        in.direct.left[n] = -0.0f;
        in.direct.right[n] = n % 2 == 0 ? 1e-40f : -1e-42f;
    }
    bool ok = true;
    for (const int blockSize : {1, 64, 73, 512})
        ok = ok && sameBits(throughBus(in, 48000.0, blockSize, bypassed(kEverything)), in.direct);
    check(ok, "Dry Bypass: the output is the direct sum, bit for bit (impulses, loud bursts, -0, denormals)");
    check(sameBits(throughBus(in, 48000.0, 256, {.roomSize = 0.9f}), in.direct),
          "with every level at 0 it is too, without the bypass");

    // Switched on and off, and on and off again before the first move is over.
    const std::vector<int> cuts{9001, 20011, 30011, 30100, 30200, 36000};
    const auto toggled = [&](int at) {
        const bool dry = (at >= 9001 && at < 20011) || (at >= 30011 && at < 30100) || (at >= 30200 && at < 36000);
        return dry ? bypassed(kDefaultMixBus) : kDefaultMixBus;
    };
    KitMixBus bus;
    // Cut into the same blocks, or the last bits of the overheads' sums differ.
    const Stereo wet = throughBus(bus, in, 48000.0, 256, [](int) { return kDefaultMixBus; }, cuts);
    const Stereo out = throughBus(bus, in, 48000.0, 256, toggled, cuts);
    const auto equal = [&](const Stereo& reference, int from, int to) {
        const auto bytes = std::size_t(to - from) * sizeof(float);
        return std::memcmp(out.left.data() + from, reference.left.data() + from, bytes) == 0 &&
               std::memcmp(out.right.data() + from, reference.right.data() + from, bytes) == 0;
    };
    const int ramp = int(std::lround(KitMixBus::kSmoothing * 48000.0));
    check(equal(wet, 0, 9001) && equal(in.direct, 9001 + ramp, 20011) && equal(in.direct, 30200 + ramp, 36000),
          "switched on in the middle of a sound, it is exact from 8 ms later on");
    check(equal(wet, 20011 + ramp, 30011) && equal(wet, 36000 + ramp, 48000) && peakOf(wet) > 0.1,
          "switched off again, the sound is what it would have been without: the room's tail is neither old nor cut");
}

// Steady low tones, in which a click would stand out: every parameter jumps, one at a time.
void checkClicks()
{
    constexpr double fs = 48000.0;
    constexpr int length = 48000;
    Input in;
    in.direct = {Signal(std::size_t(length), 0.0f), Signal(std::size_t(length), 0.0f)};
    in.slots.push_back({1, Signal(std::size_t(length), 0.0f)});
    for (std::size_t n = 0; n < std::size_t(length); ++n) {
        in.direct.left[n] = float(0.3 * std::sin(kTwoPi * 400.0 * double(n) / fs));
        in.direct.right[n] = float(0.3 * std::sin(kTwoPi * 330.0 * double(n) / fs));
        in.slots[0].second[n] = in.direct.left[n];
    }
    const struct {
        const char* name;
        MixBusParams from, to;
    } moves[] = {
        {"bypass on", kEverything, bypassed(kEverything)},
        {"bypass off", bypassed(kEverything), kEverything},
        {"overheads off", {.overheadLevel = 1.0f}, {}},
        {"overheads on", {}, {.overheadLevel = 1.0f}},
        {"room off", {.roomLevel = 1.0f}, {}},
        {"room on", {}, {.roomLevel = 1.0f}},
        {"room size up", {.roomLevel = 1.0f, .roomSize = 0.0f}, {.roomLevel = 1.0f, .roomSize = 1.0f}},
        {"room size down", {.roomLevel = 1.0f, .roomSize = 1.0f}, {.roomLevel = 1.0f, .roomSize = 0.0f}},
        {"compressor off", {.busCompAmount = 1.0f}, {}},
        {"compressor on", {}, {.busCompAmount = 1.0f}},
    };
    double worst = 0.0;
    std::string worstName;
    for (const auto& move : moves) {
        KitMixBus bus;
        const Stereo out = throughBus(bus, in, fs, 256, [&](int at) { return at < 24007 ? move.from : move.to; }, {24007});
        // The steady tones before it and long after it. The reverberation of the first moment is over by 18000.
        const double steady = std::max(largestStep(out, 18000, 24000), largestStep(out, 42000, length));
        const double ratio = largestStep(out, 23990, 42000) / steady;
        if (ratio > worst) {
            worst = ratio;
            worstName = move.name;
        }
    }
    check(worst <= 1.35, "no click when a control jumps from one end to the other under steady tones: the largest step is" +
                             fmt(" %.2f times the tones' own (<= 1.35), at \"", worst) + worstName + "\"");
}

void checkBlockSizes()
{
    for (const double fs : {44100.0, 48000.0}) {
        const Input in = burstsOn(int(3.0 * fs), fs);
        // Everything moves, now and then in the middle of the move before.
        std::vector<int> cuts;
        std::mt19937 random(8);
        for (int at = 3001; at < int(2.8 * fs); at += 200 + int(random() % 9000))
            cuts.push_back(at);
        std::vector<MixBusParams> settings;
        const auto unit = [&random] { return float(random() % 1001) / 1000.0f; };
        for (std::size_t i = 0; i <= cuts.size(); ++i)
            settings.push_back({.overheadLevel = i % 4 == 1 ? 0.0f : unit(), .roomLevel = i % 5 == 2 ? 0.0f : unit(),
                                .roomSize = unit(), .busCompAmount = i % 3 == 1 ? 0.0f : unit(), .dryBypass = i % 6 == 4});
        const auto at = [&](int sample) {
            return settings[std::size_t(std::upper_bound(cuts.begin(), cuts.end(), sample) - cuts.begin())];
        };
        KitMixBus bus;
        const Stereo reference = throughBus(bus, in, fs, 512, at, cuts);
        double worst = 0.0;
        for (const int blockSize : {1, 64, 73, 2048})
            worst = std::max(worst, largestDifference(throughBus(bus, in, fs, blockSize, at, cuts), reference));
        check(worst <= 1e-5 && peakOf(reference) > 0.3,
              fmt("blocks of 1, 64, 73 and 2048 samples against 512 at %.0f Hz, with everything moving %.0f times: within "
                  "%.1e (<= 1e-5)", fs, double(cuts.size()), worst));
    }
}

void checkFaults()
{
    const double fs = 48000.0;
    for (const float fault : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        Input in = burstsOn(int(4 * fs), fs);
        in.direct.left[48000] = fault;
        in.slots[2].second[48000] = fault;
        const Stereo out = throughBus(in, fs, 256, kDefaultMixBus);
        const Stereo clean = throughBus(burstsOn(int(4 * fs), fs), fs, 256, kDefaultMixBus);
        const std::size_t bad = test::countNonFinite(out.left) + test::countNonFinite(out.right);
        const int last = int(out.left.size());
        const Stereo tail{Signal(out.left.end() - 48000, out.left.end()), Signal(out.right.end() - 48000, out.right.end())};
        const Stereo cleanTail{Signal(clean.left.end() - 48000, clean.left.end()),
                               Signal(clean.right.end() - 48000, clean.right.end())};
        bool early = true;  // nothing bad before it, or after its own block and what is on its way to the overheads
        for (int n = 0; n < last; ++n)
            if (!(std::isfinite(out.left[std::size_t(n)]) && std::isfinite(out.right[std::size_t(n)])))
                early = early && n >= 48000 && n < 48000 + 512;
        check(bad > 0 && early && largestDifference(tail, cleanTail) < 1e-3,
              fmt("a sample that is %.0f comes out as a fault for the host to count (%.0f samples), and the bus is over it "
                  "in the next blocks", double(fault), double(bad)));
    }
}

void checkSleep()
{
    const double fs = 48000.0;
    // A burst, 20 s of nothing, and the burst again: as the first time.
    const Input burst = burstsOn(9600, fs);
    const int total = int(24 * fs), again = int(21 * fs) + 77;
    Stereo out{Signal(std::size_t(total), 0.0f), Signal(std::size_t(total), 0.0f)};
    KitMixBus bus;
    bus.prepare(fs, 256);
    int asleepAt = -1;
    ScopedFlushDenormals flush;
    inBlocks(total, 256, {9600, again, again + 9600}, [&](int at, int n) {
        bus.beginBlock(kDefaultMixBus, at == 0);
        const int start = at < 9600 ? 0 : again;
        if (at < 9600 || (at >= again && at < again + 9600)) {
            for (const auto& [slot, x] : burst.slots)
                bus.addSlot(slot, x.data() + at - start, n, 1.0f, 1.0f);
            std::copy_n(burst.direct.left.data() + at - start, n, out.left.data() + at);
            std::copy_n(burst.direct.right.data() + at - start, n, out.right.data() + at);
        }
        bus.process(out.left.data() + at, out.right.data() + at, n);
        if (asleepAt < 0 && bus.asleep())
            asleepAt = at;
    });
    const auto part = [&](const Signal& x, int from) { return Signal(x.begin() + from, x.begin() + from + int(2 * fs)); };
    const Stereo first{part(out.left, 0), part(out.right, 0)}, second{part(out.left, again), part(out.right, again)};
    check(asleepAt > 9600 && asleepAt < int(20 * fs) && peakOf(out, asleepAt + 256, again) == 0.0 &&
              largestDifference(first, second) < 1e-5,
          fmt("the bus falls asleep %.1f s after the last sound, and wakes up as new", double(asleepAt - 9600) / fs));
}

// It falls asleep at the end of a block, so sooner or later by its size. A Strike in between must not tell.
void checkSleepAndBlockSizes()
{
    const double fs = 48000.0;
    MixBusParams params = kDefaultMixBus;
    params.busCompAmount = 1.0f;
    const Input burst = burstsOn(9600, fs, 1.0f);
    int asleepAt = -1;
    // As in the kit: a Drum plays from the start of the block in which it is struck, silent until the Strike.
    const auto play = [&](int blockSize, int again) {
        ScopedFlushDenormals flush;
        const auto total = std::size_t(again + 9600);
        const auto twice = [&](const Signal& x) {
            Signal y(total, 0.0f);
            std::copy(x.begin(), x.end(), y.begin());
            std::copy(x.begin(), x.end(), y.begin() + again);
            return y;
        };
        Stereo out{twice(burst.direct.left), twice(burst.direct.right)};
        std::vector<std::pair<std::size_t, Signal>> slots;
        for (const auto& [slot, x] : burst.slots)
            slots.push_back({slot, twice(x)});
        KitMixBus bus;
        bus.prepare(fs, blockSize);
        asleepAt = -1;
        inBlocks(int(total), blockSize, {}, [&](int at, int n) {
            bus.beginBlock(params, at == 0);
            if (at < 9600 || at + n > again)
                for (const auto& [slot, x] : slots)
                    bus.addSlot(slot, x.data() + at, n, 1.0f, 1.0f);
            bus.process(out.left.data() + at, out.right.data() + at, n);
            if (asleepAt < 0 && bus.asleep())
                asleepAt = at + n;
        });
        return out;
    };
    play(64, int(20 * fs));
    const int asleep = asleepAt;
    double worst = 0.0;
    bool both = false;  // whether one size slept and another didn't
    for (int offset = -1000; offset <= 1000; offset += 125) {
        const Stereo reference = play(512, asleep + offset);
        const bool slept = asleepAt >= 0 && asleepAt <= asleep + offset;
        for (const int blockSize : {64, 73}) {
            worst = std::max(worst, largestDifference(play(blockSize, asleep + offset), reference));
            both = both || (asleepAt >= 0 && asleepAt <= asleep + offset) != slept;
        }
    }
    check(both && asleep > 0 && worst <= 1e-4,
          fmt("a Strike round the moment at which the bus falls asleep, which depends on the block size, sounds the same in "
              "blocks of 64, 73 and 512: within %.1e (<= 1e-4)", worst));
}

// ---- The overheads ---------------------------------------------------------------------------------------------------------------

// The delay of `x` at `hz`, near `expected`, from its phase there. Seconds.
double phaseDelay(const Signal& x, double hz, double fs, double expected, double* gain = nullptr)
{
    std::complex<double> sum = 0.0;
    for (std::size_t n = 0; n < x.size(); ++n)
        sum += double(x[n]) * std::polar(1.0, -kTwoPi * hz * (double(n) / fs - expected));
    if (gain != nullptr)
        *gain = std::abs(sum);
    return expected - std::arg(sum) / (kTwoPi * hz);
}

void checkOverheads()
{
    double shortest = 1.0, longest = 0.0, between = 0.0, image = 0.0, level = 0.0, offset = 0.0;
    for (int s = 0; s < kTotalKitSlots; ++s) {
        const OverheadPaths ways = overheadPaths(s);
        for (const double hz : {1500.0, 3000.0, 6000.0, 12000.0}) {
            std::array<double, 2> difference{};
            std::array<std::array<double, 2>, 2> at{};
            for (std::size_t r = 0; r < 2; ++r) {
                const double fs = r == 0 ? 44100.0 : 48000.0;
                Input in;
                in.direct = {Signal(4096, 0.0f), Signal(4096, 0.0f)};
                in.slots.push_back({std::size_t(s), Signal(4096, 0.0f)});
                in.slots[0].second[0] = 1.0f;
                const Stereo out = throughBus(in, fs, 256, {.overheadLevel = 1.0f});
                double left = 0.0, right = 0.0;
                at[r][0] = phaseDelay(out.left, hz, fs, ways.left.seconds, &left);
                at[r][1] = phaseDelay(out.right, hz, fs, ways.right.seconds, &right);
                difference[r] = at[r][0] - at[r][1];
                image = std::max(image, std::fabs(difference[r] - (ways.left.seconds - ways.right.seconds)));
                if (hz == 12000.0)
                    offset = std::max({offset, std::fabs(at[r][0] - ways.left.seconds), std::fabs(at[r][1] - ways.right.seconds)});
                if (hz == 1500.0)
                    level = std::max(level, std::fabs(20.0 * std::log10(left / right * ways.right.gain / ways.left.gain)));
            }
            for (std::size_t mic = 0; mic < 2; ++mic)
                between = std::max(between, std::fabs(at[0][mic] - at[1][mic]));
        }
        for (const double t : {ways.left.seconds, ways.right.seconds}) {
            shortest = std::min(shortest, t);
            longest = std::max(longest, t);
        }
    }
    check(shortest >= 0.8e-3 && longest <= 3.5e-3,
          fmt("the Drums' sound takes %.2f to %.2f ms to the overheads (0.8 to 3.5)", 1e3 * shortest, 1e3 * longest));
    check(between <= 0.5e-6 && offset <= 5e-6,
          fmt("every slot's delay to both mics is the same at 44.1 and 48 kHz within %.2f us from 1.5 to 12 kHz (<= 0.5; a "
              "sample is 21), and it is the geometry's within %.1f us at 12 kHz, where the filters have little of their own (<= 5)",
              1e6 * between, 1e6 * offset));
    check(image <= 4e-6 && level <= 0.2,
          fmt("so is the difference between the mics, which places the Drum: within %.2f us of the geometry (<= 4), and in "
              "level within %.2f dB (<= 0.2)", 1e6 * image, level));
    const auto side = [](int s) { return overheadPaths(s).right.gain - overheadPaths(s).left.gain; };
    bool agrees = true;
    for (const KitSlotDef& def : kKitSlots)
        agrees = agrees && (std::fabs(def.defaultPan) < 0.05f || (side(def.index) > 0.0) == (def.defaultPan > 0.0f));
    check(agrees, "the overheads hear every Drum on the side that its default pan puts it on");
}

// ---- The room --------------------------------------------------------------------------------------------------------------------

Stereo roomResponse(RoomReverb& room, float size, double fs, double seconds, const Stereo* input = nullptr)
{
    ScopedFlushDenormals flush;
    const int n = int(seconds * fs);
    Stereo in{Signal(std::size_t(n), 0.0f), Signal(std::size_t(n), 0.0f)}, out = in;
    in.left[0] = 1.0f;
    room.setSize(size);
    room.prepare(fs);
    const Stereo& source = input != nullptr ? *input : in;
    room.process(source.left.data(), source.right.data(), out.left.data(), out.right.data(), n);
    return out;
}

// The energy that is still to come, in dB re all of it (M. R. Schroeder, "New Method of Measuring Reverberation Time",
// J. Acoust. Soc. Am. 37 (1965)), in the two octaves round 1 kHz. The T60 is from -5 to -35 dB.
double measuredT60(const Signal& response, double fs)
{
    auto low = excitation::Biquad::lowPass(2000.0, fs), high = excitation::Biquad::highPass(500.0, fs);
    std::vector<double> left(response.size() + 1, 0.0);
    for (std::size_t n = 0; n < response.size(); ++n) {
        const double y = low.process(high.process(double(response[n])));
        left[n] = y * y;
    }
    for (std::size_t n = response.size(); n-- > 0;)
        left[n] += left[n + 1];
    const auto fallsTo = [&](double dB) {
        const double level = left[0] * std::pow(10.0, dB / 10.0);
        return double(std::find_if(left.begin(), left.end(), [&](double e) { return e < level; }) - left.begin()) / fs;
    };
    return 2.0 * (fallsTo(-35.0) - fallsTo(-5.0));
}

void checkRoomIsStable()
{
    // What the proof in RoomReverb.h rests on, for every size the control has.
    RoomReverb room;
    float largestGain = 0.0f, largestPole = 0.0f;
    double largestResponse = 0.0;
    bool ok = true;
    int loops = 0;
    for (const double fs : kRates)
        for (int i = 0; i <= 100; ++i, ++loops) {
            room.setSize(float(i) / 100.0f);
            room.prepare(fs);
            const RoomReverb::Loop& loop = room.loop();
            std::set<int> lengths;
            for (std::size_t k = 0; k < std::size_t(RoomReverb::kLines); ++k) {
                const double g = double(loop.gain[k]), p = double(loop.pole[k]);
                ok = ok && g > 0.0 && g < 1.0 && g <= double(RoomReverb::kMaxLineGain) && p >= 0.0 && p < 1.0;
                largestGain = std::max(largestGain, loop.gain[k]);
                largestPole = std::max(largestPole, loop.pole[k]);
                for (int w = 0; w <= 64; ++w)
                    largestResponse = std::max(largestResponse, g * (1.0 - p) / std::abs(1.0 - std::polar(p, std::numbers::pi * w / 64.0)));
                const int m = loop.length[k];
                for (int d = 2; d * d <= m; ++d)
                    ok = ok && m % d != 0;
                lengths.insert(m);
            }
            ok = ok && lengths.size() == std::size_t(RoomReverb::kLines);
        }
    check(ok && largestResponse < 1.0,
          fmt("in %.0f rooms (101 sizes at 6 rates, 32-192 kHz) every line's loss is below 1 at every frequency, at most %.3f, "
              "its pole at most %.2f", double(loops), largestResponse, double(largestPole)) +
              ", and the 8 lengths are different primes");

    double worst = 0.0, loudest = -300.0, late = -300.0, meanWorst = 0.0;
    for (const double fs : kRates)
        for (int i = 0; i <= 10; ++i) {
            const float size = float(i) / 10.0f;
            const double t60 = RoomReverb::decaySeconds(size);
            const Stereo out = roomResponse(room, size, fs, 0.3 + 3.5 * t60);
            const int n = int(out.left.size());
            for (const Signal* side : {&out.left, &out.right}) {
                worst = std::max(worst, std::fabs(measuredT60(*side, fs) / t60 - 1.0));
                // The last tenth against the first: 3 T60 further down.
                late = std::max(late, 20.0 * std::log10(test::maxAbs(*side, n * 9 / 10, n) / test::maxAbs(*side, 0, n / 10) + 1e-30));
                double mean = 0.0;
                for (const float v : *side)
                    mean += double(v);
                meanWorst = std::max(meanWorst, std::fabs(mean));
            }
            loudest = std::max(loudest, 20.0 * std::log10(peakOf(out)));
        }
    check(worst <= 0.15, fmt("it decays as fast as its size says, 0.18 s to 1.1 s, at every size and rate: the T60 round 1 kHz "
                             "is within %.0f %% (<= 15)", 100.0 * worst));
    check(late <= -120.0 && meanWorst < 1e-3,
          fmt("its tail runs down to silence, %.0f dB or more under its start after 3 T60 (<= -120), with no DC in it (%.0e)",
              late, meanWorst));
}

void checkRoomStaysBounded()
{
    // A minute at the largest size: loud noise, with full-scale DC on top for a while.
    const double fs = 48000.0;
    const int n = int(60 * fs);
    Stereo in{noise(n, 1.0f, 5), noise(n, 1.0f, 6)};
    for (int k = int(20 * fs); k < int(30 * fs); ++k)
        in.left[std::size_t(k)] += 1.0f;
    RoomReverb room;
    const Stereo out = roomResponse(room, 1.0f, fs, 60.0, &in);
    double lowest = 1e9, highest = 0.0, dc = 0.0;
    for (int s = 2; s < 60; s += 2) {
        const double level = test::rms(out.left, int(s * fs), int((s + 2) * fs));
        lowest = std::min(lowest, level);
        highest = std::max(highest, level);
        double mean = 0.0;
        for (int k = int(s * fs); k < int((s + 2) * fs); ++k)
            mean += double(out.left[std::size_t(k)]) / (2.0 * fs);
        dc = std::max(dc, std::fabs(mean));
    }
    check(allFinite(out) && 20.0 * std::log10(highest / lowest) < 0.5 && dc < 0.01,
          fmt("a minute of loud noise in the largest room, ten seconds of it with full-scale DC: the level stays within %.2f dB "
              "(< 0.5) and no DC builds up (%.4f)", 20.0 * std::log10(highest / lowest), dc));

    // Its size never at rest, which no single room's proof covers.
    ScopedFlushDenormals flush;
    std::mt19937 random(9);
    Stereo moved{Signal(std::size_t(n), 0.0f), Signal(std::size_t(n), 0.0f)};
    room.prepare(fs);
    for (int at = 0; at < n; at += 480) {
        room.setSize(float(random() % 1001) / 1000.0f);
        room.process(in.left.data() + at, in.right.data() + at, moved.left.data() + at, moved.right.data() + at, 480);
    }
    double loudest = 0.0;
    for (int s = 1; s < 60; ++s)
        loudest = std::max(loudest, test::rms(moved.left, int(s * fs), int((s + 1) * fs)));
    check(allFinite(moved) && 20.0 * std::log10(loudest / highest) < 1.0,
          fmt("and another with its size moved every 10 ms: never louder than %+.2f dB re the room at rest (< +1)",
              20.0 * std::log10(loudest / highest)));
}

void checkRoomLevel()
{
    // Band-limited noise, so that every rate gets the same sound.
    double lowest = 1e9, highest = -1e9;
    RoomReverb room;
    for (const double fs : kRates)
        for (const float size : {0.0f, 0.3f, 0.55f, 0.8f, 1.0f}) {
            const int n = int(6 * fs);
            Stereo in{noise(n, 1.0f, 11), noise(n, 1.0f, 12)};
            for (Signal* side : {&in.left, &in.right}) {
                auto low = excitation::Biquad::lowPass(2000.0, fs), high = excitation::Biquad::highPass(250.0, fs);
                for (float& v : *side)
                    v = float(low.process(high.process(double(v))));
            }
            const Stereo out = roomResponse(room, size, fs, 6.0, &in);
            for (const auto& [wet, dry] : {std::pair{&out.left, &in.left}, std::pair{&out.right, &in.right}}) {
                const double level = 20.0 * std::log10(test::rms(*wet, int(2 * fs), n) / test::rms(*dry, int(2 * fs), n));
                lowest = std::min(lowest, level);
                highest = std::max(highest, level);
            }
        }
    check(lowest > -1.5 && highest < 1.5,
          fmt("it is as loud as what goes in, whatever its size and the sample rate: %+.1f to %+.1f dB, 250 Hz-2 kHz (within 1.5)",
              lowest, highest));
}

// ---- The compressor ----------------------------------------------------------------------------------------------------------------

// Square waves, whose level doesn't move, so what comes out is the gain. The saturation is taken back off.
void checkCompressor()
{
    const auto gainDb = [](float out, double in) {
        constexpr double saturation = 0.4;
        return 20.0 * std::log10(std::atanh(saturation * double(std::fabs(out))) / saturation / in);
    };
    const auto square = [](double fs, const std::function<double(double)>& levelAt, double seconds) {
        Input in;
        const auto n = std::size_t(seconds * fs);
        in.direct = {Signal(n, 0.0f), Signal(n, 0.0f)};
        for (std::size_t k = 0; k < n; ++k) {
            const double t = double(k) / fs;
            in.direct.left[k] = float(levelAt(t) * (std::fmod(t * 1000.0, 1.0) < 0.5 ? 1.0 : -1.0));
            in.direct.right[k] = 0.1f * in.direct.left[k];
        }
        in.slots.push_back({0, in.direct.left});  // something plays, or the bus sleeps
        return in;
    };
    const auto settled = [&](double dB) {
        const double level = std::pow(10.0, dB / 20.0);
        const Stereo out = throughBus(square(48000.0, [&](double) { return level; }, 1.0), 48000.0, 256, {.busCompAmount = 1.0f});
        return dB + gainDb(out.left.back(), level);
    };
    const double slope = (settled(0.0) - settled(-6.0)) / 6.0, below = (settled(-24.0) - settled(-36.0)) / 12.0;
    check(std::fabs(slope - 1.0 / 3.0) < 0.01 && std::fabs(below - 1.0) < 0.01,
          fmt("the compressor: 6 dB more in is %.2f dB more out above the threshold (3:1), and 12 dB is %.2f below it", 6.0 * slope,
              12.0 * below));

    double attack[2], release[2];
    double linked = 0.0;
    for (int r = 0; r < 2; ++r) {
        const double fs = r == 0 ? 44100.0 : 48000.0;
        const double soft = 0.01;
        const Input in = square(fs, [&](double t) { return t >= 0.1 && t < 0.25 ? 1.0 : soft; }, 1.5);
        const Stereo out = throughBus(in, fs, 256, {.busCompAmount = 1.0f});
        const auto gainAt = [&](double t) {
            const auto k = std::size_t(t * fs);
            return gainDb(out.left[k], double(std::fabs(in.direct.left[k])));
        };
        const double before = gainAt(0.099), full = gainAt(0.249);
        for (std::size_t k = 0; k < out.left.size(); ++k)
            if (in.direct.right[k] != 0.0f)
                linked = std::max(linked, std::fabs(gainDb(out.left[k], std::fabs(double(in.direct.left[k]))) -
                                                    gainDb(out.right[k], std::fabs(double(in.direct.right[k])))));
        const auto when = [&](double from, double target, bool falling) {
            for (double t = from; t < 1.49; t += 1.0 / fs)
                if (falling ? gainAt(t) <= target : gainAt(t) >= target)
                    return t - from;
            return -1.0;
        };
        attack[r] = 1e3 * when(0.1, before + 0.632 * (full - before), true);
        release[r] = 1e3 * when(0.25, full - 0.5 * (full - before), false);
    }
    check(attack[0] > 7.0 && attack[0] < 13.0 && std::fabs(attack[0] - attack[1]) < 0.2 && release[0] > 40.0 &&
              release[0] < 160.0 && std::fabs(release[0] - release[1]) < 1.0,
          fmt("its attack takes %.1f ms, its release %.0f ms to half way after a 150 ms burst", attack[0], release[0]) +
              fmt(", and at 48 kHz %.1f and %.0f", attack[1], release[1]));
    check(linked < 0.05, fmt("both channels get one gain, so the image stays put (within %.3f dB)", linked));
}

// ---- The kit ---------------------------------------------------------------------------------------------------------------------------

// Two stand-ins that leave the Models' own sleeping and waking out of a check, so that it shows what the bus and the bleed
// do. checkRealKitBlockSizes() has the Models as they are.

// Any Model, never idle, so that the mixer renders it in every block.
struct NeverIdle final : DrumModel {
    std::unique_ptr<DrumModel> model;
    explicit NeverIdle(std::unique_ptr<DrumModel> m) : model(std::move(m)) {}
    void prepare(double sampleRate, int maxBlockSize) override { model->prepare(sampleRate, maxBlockSize); }
    void reset() override { model->reset(); }
    void render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params) override
    {
        model->render(out, numSamples, events, params);
    }
    double lastGpuTimeSeconds() const override { return model->lastGpuTimeSeconds(); }
    std::span<const ParamSpec> paramSpecs() const override { return model->paramSpecs(); }
};

// A recording of a Drum, from prepare() on. In the snare's slot it also plays whatever the kit sends the snare.
struct Tape final : DrumModel, SympatheticInput {
    Signal recorded;
    std::size_t at = 0;
    const float* kit = nullptr;
    explicit Tape(Signal x) : recorded(std::move(x)) {}
    void setSympatheticInput(const float* mono) noexcept override { kit = mono; }
    void prepare(double, int) override { at = 0; }
    void reset() override { at = 0; }
    void render(float* out, int numSamples, std::span<const ModelEvent>, const ModelParams&) override
    {
        for (int i = 0; i < numSamples; ++i, ++at)
            out[i] = (at < recorded.size() ? recorded[at] : 0.0f) + (kit != nullptr ? kit[i] : 0.0f);
        kit = nullptr;
    }
    double lastGpuTimeSeconds() const override { return 0.0; }
};

// The app's default kit, or some of it, through KitMixer.
struct Kit {
    std::array<std::unique_ptr<DrumModel>, std::size_t(kTotalKitSlots)> models;
    KitSlotModels slots;
    KitMixer mixer;
    double sampleRate;

    explicit Kit(double fs, const std::vector<int>& only = {}, bool neverIdle = false) : sampleRate(fs)
    {
        for (const KitSlotDef& def : kKitSlots)
            if (only.empty() || std::find(only.begin(), only.end(), def.index) != only.end())
                put(std::size_t(def.index), ModelRegistry::create(defaultModelFor(def)));
        for (std::size_t s = 0; neverIdle && s < models.size(); ++s)
            if (models[s]) {
                models[s] = std::make_unique<NeverIdle>(std::move(models[s]));
                slots[s].model = models[s].get();
            }
    }
    void put(std::size_t slot, std::unique_ptr<DrumModel> model)
    {
        models[slot] = std::move(model);
        slots[slot].model = models[slot].get();
        slots[slot].sympathetic = dynamic_cast<SympatheticInput*>(models[slot].get());
    }
    KitBlockSnapshot snapshot() const
    {
        KitBlockSnapshot s;
        s.masterGain = 1.0f;
        for (const KitSlotDef& def : kKitSlots) {
            const auto i = std::size_t(def.index);
            s.slots[i].pan = def.defaultPan;
            if (models[i])
                s.slots[i].mods = defaultParamsFor(*models[i]).mods;
        }
        return s;
    }
    // Whether every Model is idle after playing the first `total` samples.
    bool sleptAt(int total, const std::vector<KitEvent>& events, int blockSize,
                 const std::function<void(int, KitBlockSnapshot&)>& settings)
    {
        play(events, total, blockSize, settings);
        return std::all_of(models.begin(), models.end(), [](const auto& m) { return !m || m->isIdle(); });
    }
    // `events` at their samples in the whole play, in order.
    Stereo play(const std::vector<KitEvent>& events, int total, int blockSize,
                const std::function<void(int, KitBlockSnapshot&)>& settings, const std::vector<int>& cuts = {})
    {
        for (auto& model : models)
            if (model)
                model->prepare(sampleRate, blockSize);
        mixer.prepare(sampleRate, blockSize);
        Stereo out{Signal(std::size_t(total), 0.0f), Signal(std::size_t(total), 0.0f)};
        KitBlockSnapshot s = snapshot();
        std::vector<KitEvent> now;
        std::size_t next = 0;
        inBlocks(total, blockSize, cuts, [&](int at, int n) {
            now.clear();
            for (; next < events.size() && events[next].event.sampleOffset < at + n; ++next) {
                now.push_back(events[next]);
                now.back().event.sampleOffset -= at;
            }
            settings(at, s);
            mixer.renderKitBlock(slots, out.left.data() + at, out.right.data() + at, n, now, s);
        });
        return out;
    }
};

KitEvent hit(int slot, int sample, float velocity = 1.0f)
{
    return {slot, test::strike(sample, velocity)};
}

// A built-in loop's notes and pedal, once through.
std::vector<KitEvent> loopEvents(int pattern, double fs, int& length)
{
    const LoopPattern& p = builtInLoopPatterns()[std::size_t(pattern)];
    MidiLoopPlayer player;
    player.prepare(fs);
    player.setPattern(pattern);
    player.setBpm(p.defaultBpm);
    player.setSwing(p.defaultSwing);
    player.setPlaying(true);
    length = int(p.lengthBeats * 60.0 / p.defaultBpm * fs);
    std::vector<KitEvent> events;
    std::array<LoopOutEvent, 128> out;
    for (int at = 0; at < length; at += 256) {
        const int count = player.generateBlock(std::min(256, length - at), out);
        for (int i = 0; i < count; ++i) {
            const LoopOutEvent& e = out[std::size_t(i)];
            KitEvent k = hit(0, at + e.sampleOffset, e.velocity);
            if (e.isCc4) {
                k.slotIndex = kFirstHatSlot;
                k.event.type = ModelEventType::Control;
                k.event.controlId = ControlId::PedalPosition;
            } else {
                const MidiRoute route = routeMidiNote(e.midiNote);
                if (route.slotIndex < 0)
                    continue;
                k.slotIndex = route.slotIndex;
                k.event.articulation = route.articulation;
            }
            events.push_back(k);
        }
    }
    return events;
}

void setBus(KitBlockSnapshot& s, const MixBusParams& p, float bleed)
{
    s.overheadLevel = p.overheadLevel;
    s.roomLevel = p.roomLevel;
    s.roomSize = p.roomSize;
    s.busCompAmount = p.busCompAmount;
    s.dryBypass = p.dryBypass;
    s.sympatheticBleed = bleed;
}

// Any hit on the kit's shells, and what the snare makes of it.
void checkBleed()
{
    const double fs = 48000.0;
    const std::vector<int> shells{0, 1, 2, 3, 4};
    Kit kit(fs, shells);
    const int total = int(1.5 * fs);
    const auto bleedAt = [](float amount) { return [amount](int, KitBlockSnapshot& s) { s.sympatheticBleed = amount; }; };
    // Soloed, a slot is alone in the output, and goes on hearing the others.
    const auto soloed = [](int slot, float amount) {
        return [slot, amount](int, KitBlockSnapshot& s) {
            s.sympatheticBleed = amount;
            s.slots[std::size_t(slot)].solo = true;
        };
    };
    const std::vector<KitEvent> part{hit(0, 1000), hit(1, 9000, 0.7f), hit(2, 20000), hit(4, 30000, 0.8f), hit(0, 30001),
                                     hit(1, 41111, 0.4f), hit(3, 50000)};

    // At 0, and bypassed, the snare is as it was before there was any bleed: without the pointer there can be none.
    const Stereo none = [&] {
        Kit deaf(fs, shells);
        deaf.slots[kSnare].sympathetic = nullptr;
        return deaf.play(part, total, 256, bleedAt(1.0f));
    }();
    const Stereo zero = kit.play(part, total, 256, bleedAt(0.0f));
    const Stereo dry = kit.play(part, total, 256, [](int, KitBlockSnapshot& s) { setBus(s, bypassed(kEverything), 1.0f); });
    const Stereo some = kit.play(part, total, 256, bleedAt(0.3f));
    check(sameBits(none, zero) && sameBits(none, dry) && !sameBits(none, some),
          "bleed at 0, and Dry Bypass on, leave the kit as it is without any, bit for bit");

    bool ok = true;
    for (const int slot : {0, 2, 3, 4})
        ok = ok && sameBits(kit.play(part, total, 256, soloed(slot, 0.0f)), kit.play(part, total, 256, soloed(slot, 1.0f)));
    check(ok, "it goes one way: the kick and the toms sound the same with it and without, bit for bit, whatever the snare plays");

    // No lag, whatever the block size: the kick's first sample is in the snare's input at that very sample.
    double worst = 0.0;
    int latest = 0, earliest = total;
    const std::vector<KitEvent> kick{hit(0, 4111)};
    const Signal kickAlone = kit.play(kick, total, 512, soloed(0, 0.0f)).left;
    const int begins = test::firstNonZero(kickAlone);
    Kit awake(fs, shells, true);
    const Stereo reference = awake.play(kick, total, 512, soloed(1, 1.0f));
    for (const int blockSize : {1, 16, 64, 73, 512, 2048}) {
        const Stereo y = awake.play(kick, total, blockSize, soloed(1, 1.0f));
        const int first = test::firstNonZero(y.left);
        earliest = std::min(earliest, first);
        latest = std::max(latest, first);
        worst = std::max(worst, largestDifference(y, reference) / peakOf(reference));
    }
    check(earliest >= begins && latest - begins <= 48 && latest - earliest <= 1 && worst <= 1e-4,
          fmt("it is causal and has no lag: the kick starts at sample %.0f and the snare answers from sample %.0f", double(begins),
              double(latest)) +
              fmt(" in blocks of 1 to 2048, the same within %.1e of its peak (<= 1e-4)", worst));

    // And to the sample: one full-scale sample from each Drum, and what reaches the snare.
    bool causal = true;
    for (const std::size_t slot : {0u, 2u, 3u, 4u})
        for (const int blockSize : {1, 64, 73, 512}) {
            Kit tapes(fs, {99});
            Signal click(4096, 0.0f);
            click[1234] = 1.0f;
            tapes.put(slot, std::make_unique<Tape>(click));
            tapes.put(kSnare, std::make_unique<Tape>(Signal{}));
            causal = causal && test::firstNonZero(tapes.play({}, 4096, blockSize, soloed(1, 1.0f)).left) == 1234;
        }
    check(causal, "sample 1234 of the kick or a tom is in sample 1234 of what the snare hears, and nothing before it, in blocks "
                  "of 1 to 512");

    for (const double rate : {48000.0, 44100.0}) {
        const auto energyDb = [&](const Stereo& y, int from) {
            const int to = from + int(0.3 * rate);
            return 20.0 * std::log10(std::hypot(test::rms(y.left, from, to), test::rms(y.right, from, to)) + 1e-30);
        };
        Kit struck(rate, shells);
        const double full = energyDb(struck.play({hit(1, 1000)}, total, 256, soloed(1, 0.0f)), 1000);
        std::string levels;
        bool heard = true;
        for (const auto& [slot, name] : {std::pair{0, "kick"}, std::pair{2, "high tom"}, std::pair{3, "mid tom"}, std::pair{4, "floor tom"}}) {
            std::array<double, 3> dB{};
            for (std::size_t i = 0; i < 3; ++i)
                dB[i] = energyDb(struck.play({hit(slot, 1000)}, total, 256, soloed(1, i == 0 ? 0.0f : i == 1 ? 0.3f : 1.0f)), 1000) - full;
            heard = heard && dB[0] < -200.0 && dB[1] > -40.0 && dB[1] < -20.0 && dB[2] > dB[1] + 6.0 && dB[2] < -10.0;
            levels += (levels.empty() ? "" : ", ") + std::string(name) + fmt(" %.0f and %.0f", dB[1], dB[2]);
        }
        check(heard, fmt("at %.0f Hz a full Strike on another Drum rattles the snare, re a full Strike of its own, at bleed 0.3 (-40 "
                         "to -20 dB) and 1 (< -10): ", rate) + levels);
    }

    const Stereo muted = kit.play(kick, total, 256, [](int, KitBlockSnapshot& s) {
        s.sympatheticBleed = 1.0f;
        s.slots[0].mute = true;
    });
    check(peakOf(muted) == 0.0, "a muted kick shakes nothing");
    kit.play({hit(0, 1000)}, int(20 * fs), 512, bleedAt(1.0f));
    check(kit.models[0]->isIdle() && kit.models[kSnare]->isIdle(), "once the kick has rung out, the snare falls asleep again");

    // Whatever holds the snare's slot.
    Kit other(fs, {0});
    other.put(kSnare, ModelRegistry::create("sine"));
    check(allFinite(other.play(kick, total, 256, bleedAt(1.0f))), "a Model that hears nothing can sit in the snare's slot");
}

void checkKitBlockSizes()
{
    for (const double fs : {44100.0, 48000.0}) {
        int length = 0;
        const auto events = loopEvents(0, fs, length);
        const std::vector<int> cuts{int(0.8 * fs) + 5, int(1.7 * fs) + 1, int(3.1 * fs) + 3, int(4.4 * fs)};
        const auto settings = [&](int at, KitBlockSnapshot& s) {
            const MixBusParams steps[] = {kDefaultMixBus, bypassed(kDefaultMixBus),
                                          {.overheadLevel = 0.8f, .roomLevel = 0.7f, .roomSize = 0.9f, .busCompAmount = 1.0f},
                                          {.overheadLevel = 0.0f, .roomLevel = 0.4f, .roomSize = 0.1f, .busCompAmount = 0.6f},
                                          kDefaultMixBus};
            const auto step = std::size_t(std::upper_bound(cuts.begin(), cuts.end(), at) - cuts.begin());
            setBus(s, steps[step], step == 3 ? 0.0f : 0.3f);
        };
        const int total = int(6.0 * fs);
        Kit kit(fs);
        for (const KitSlotDef& def : kKitSlots) {
            const auto s = std::size_t(def.index);
            if (std::none_of(events.begin(), events.end(), [&](const KitEvent& e) { return e.slotIndex == def.index; })) {
                kit.models[s].reset();
                kit.slots[s] = {};
                continue;
            }
            Kit one(fs, {def.index});
            kit.put(s, std::make_unique<Tape>(one.play(events, total, 512, [&](int, KitBlockSnapshot& b) {
                b.dryBypass = true;
                b.slots[s].pan = 0.0f;
            }).left));
        }
        const Stereo reference = kit.play(events, total, 512, settings, cuts);
        double worst = 0.0;
        for (const int blockSize : {1, 64, 73, 2048})
            worst = std::max(worst, largestDifference(kit.play(events, total, blockSize, settings, cuts), reference));
        check(worst <= 1e-4 && peakOf(reference) > 0.5 && kit.mixer.sanitizedSamples() == 0,
              fmt("the whole kit on a loop at %.0f Hz, recorded, with the bus and the bleed moving: blocks of 1, 64, 73 and "
                  "2048 against 512 within %.1e (<= 1e-4; peak %.1f)", fs, worst, peakOf(reference)));
    }
}

// The app's own kit, every Model as it is, falling asleep and waking up as it goes: on two loops, dry and as the app has
// it, and on a part so sparse that the snare sleeps until the toms shake it.
void checkRealKitBlockSizes()
{
    struct Part {
        const char* name;
        double fs;
        bool sparse, dry;
        int pattern;  // -1: Strikes in the slots of `models`
        std::vector<const char*> models = {};  // instead of the default kit
        double worst = 0.0, peak = 0.0;
        bool slept = false;
    };
    constexpr std::size_t kCym = std::size_t(kFirstCymbalSlot);
    std::vector<Part> parts;
    for (const double fs : {44100.0, 48000.0}) {
        for (const bool dry : {true, false})
            for (const int pattern : {0, 4})
                parts.push_back({dry ? "a loop, dry" : "a loop, with the bus and the bleed", fs, false, dry, pattern});
        parts.push_back({"a few Strikes, far apart, with the bleed at 1", fs, true, false, 0});
        // The other kinds of Model by themselves, asleep between two Strikes.
        for (const char* model : {"hihat_modal", "cowbell_modal", "wg1d_perc", "modal_flat_ride_cpu", "modal_crash18",
                                  "modal_parametric", "fdtd2d_surface", "dwm2d_mesh"})
            parts.push_back({model, fs, false, true, -1, {model}});
    }
    std::vector<std::future<void>> plays;
    for (Part& part : parts)
        plays.push_back(std::async(std::launch::async, [&part] {
            // The second Strike of a Model by itself. Even at a quarter of its Decay the crash needs some 15 s to fall asleep.
            const double again = part.name == std::string("modal_crash18") ? 22.0 : 11.0;
            int length = int((part.pattern < 0 ? again + 5.0 : 16.0) * part.fs);
            std::vector<KitEvent> events;
            if (part.pattern < 0)
                events = {hit(kCym, 1001, 0.7f), hit(kCym, int(again * part.fs) + 77, 0.9f)};
            else if (part.sparse)
                events = {hit(kSnare, 1001, 0.6f), hit(2, int(6.0 * part.fs) + 333, 0.9f), hit(0, int(11.0 * part.fs) + 77, 1.0f),
                          hit(kSnare, int(15.0 * part.fs) + 5, 0.8f)};
            else
                events = loopEvents(part.pattern, part.fs, length);
            const auto settings = [&part](int, KitBlockSnapshot& s) {
                setBus(s, part.dry ? bypassed(kDefaultMixBus) : kDefaultMixBus, part.sparse ? 1.0f : kDefaultSympatheticBleed);
                if (!part.models.empty())
                    s.slots[kCym].decay = 0.25f;  // or a cymbal rings for longer than this lasts
            };
            const std::vector<int> cuts{int(0.7 * part.fs) + 5, int(3.1 * part.fs) + 3, int(9.0 * part.fs) + 1};
            Kit kit(part.fs, part.models.empty() ? std::vector<int>{} : std::vector<int>{kCym});
            for (const char* model : part.models)
                kit.put(kCym, ModelRegistry::create(model));
            const Stereo reference = kit.play(events, length, 512, settings);
            part.slept = !part.models.empty() && kit.sleptAt(int((again - 1.0) * part.fs), events, 512, settings);
            part.peak = peakOf(reference);
            for (const int blockSize : {64, 73})
                part.worst = std::max(part.worst, largestDifference(kit.play(events, length, blockSize, settings), reference));
            part.worst = std::max(part.worst, largestDifference(kit.play(events, length, 1000, settings, cuts), reference));
        }));
    for (auto& play : plays)
        play.get();
    for (const Part& part : parts)
        check(part.worst <= 1e-4 && part.peak > 0.02 && part.slept == !part.models.empty(),
              fmt("the app's kit at %.0f Hz, ", part.fs) + part.name + (part.slept ? ", which sleeps in between" : "") +
                  fmt(": blocks of 64 and 73, and of 1000 cut at odd samples, against 512 within %.1e (<= 1e-4; peak %.1f)",
                      part.worst, part.peak));
}

// Not a number, or infinite, on every third sample.
struct Broken final : DrumModel {
    void prepare(double, int) override {}
    void reset() override {}
    void render(float* out, int numSamples, std::span<const ModelEvent>, const ModelParams&) override
    {
        for (int i = 0; i < numSamples; ++i)
            out[i] = i % 3 != 0 ? 0.0f
                                : (i % 2 == 0 ? std::numeric_limits<float>::quiet_NaN() : -std::numeric_limits<float>::infinity());
    }
    double lastGpuTimeSeconds() const override { return 0.0; }
};

void checkBrokenModel()
{
    const double fs = 48000.0;
    const std::vector<KitEvent> events{hit(1, 500), hit(2, 9000)};
    const auto settings = [](int, KitBlockSnapshot& s) { setBus(s, kDefaultMixBus, 0.3f); };
    Kit whole(fs, {1, 2}), broken(fs, {1, 2});
    broken.put(0, std::make_unique<Broken>());
    const Stereo a = whole.play(events, 25600, 256, settings), b = broken.play(events, 25600, 256, settings);
    check(allFinite(b) && largestDifference(a, b) < 1e-6 && broken.mixer.sanitizedSamples() == 100 * 86,
          "a kick that returns NaN and Inf is still counted, sample by sample, and reaches neither the room nor the snare");
}

// The integrated loudness of ITU-R BS.1770: K-weighted, over 400 ms windows, gated at -70 LUFS and 10 LU under the mean.
double loudness(const Stereo& x, double fs)
{
    using excitation::Biquad;
    Biquad shelf, high;
    {
        const double k = std::tan(std::numbers::pi * 1681.974450955533 / fs), q = 0.7071752369554196;
        const double top = std::pow(10.0, 3.999843853973347 / 20.0), middle = std::pow(top, 0.4996667741545416);
        const double a0 = 1.0 + k / q + k * k;
        shelf.b0 = (top + middle * k / q + k * k) / a0;
        shelf.b1 = 2.0 * (k * k - top) / a0;
        shelf.b2 = (top - middle * k / q + k * k) / a0;
        shelf.a1 = 2.0 * (k * k - 1.0) / a0;
        shelf.a2 = (1.0 - k / q + k * k) / a0;
    }
    {
        const double k = std::tan(std::numbers::pi * 38.13547087602444 / fs), q = 0.5003270373238773;
        const double a0 = 1.0 + k / q + k * k;
        high.b0 = high.b2 = 1.0;
        high.b1 = -2.0;
        high.a1 = 2.0 * (k * k - 1.0) / a0;
        high.a2 = (1.0 - k / q + k * k) / a0;
    }
    std::vector<double> power(x.left.size() + 1, 0.0);
    for (const Signal* side : {&x.left, &x.right}) {
        Biquad a = shelf, b = high;
        double sum = 0.0;
        for (std::size_t n = 0; n < side->size(); ++n) {
            const double y = b.process(a.process(double((*side)[n])));
            power[n + 1] += sum += y * y;
        }
    }
    const auto window = std::size_t(0.4 * fs), hop = window / 4;
    const auto gatedMean = [&](double gate) {
        double sum = 0.0;
        int count = 0;
        for (std::size_t n = 0; n + window < power.size(); n += hop)
            if (const double p = (power[n + window] - power[n]) / double(window); -0.691 + test::db(p) > gate) {
                sum += p;
                ++count;
            }
        return -0.691 + test::db(count > 0 ? sum / count : 0.0);
    };
    return gatedMean(gatedMean(-70.0) - 10.0);
}

void checkLoudness()
{
    for (const double fs : {48000.0, 44100.0}) {
        double sum = 0.0, furthest = 0.0, over = 0.0;
        std::string each;
        const auto patterns = builtInLoopPatterns();
        Kit kit(fs);
        for (int p = 0; p < int(patterns.size()); ++p) {
            int length = 0;
            const auto events = loopEvents(p, fs, length);
            const Stereo dry = kit.play(events, length, 512, [](int, KitBlockSnapshot&) {});
            const Stereo wet = kit.play(events, length, 512, [](int, KitBlockSnapshot& s) { setBus(s, kDefaultMixBus, kDefaultSympatheticBleed); });
            const double change = loudness(wet, fs) - loudness(dry, fs);
            const double peak = 20.0 * std::log10(peakOf(wet) / peakOf(dry));
            sum += change;
            furthest = std::max(furthest, std::fabs(change));
            over = std::max(over, peakOf(wet) * 0.25);
            each += (p == 0 ? "" : "; ") + std::string(patterns[std::size_t(p)].id) + fmt(" %+.2f LU, peak %+.1f dB", change, peak);
        }
        check(furthest <= 1.0 && std::fabs(sum / double(patterns.size())) <= 0.6 && over < 0.9,
              fmt("at %.0f Hz the defaults don't make the kit jump: %+.2f LU on average over the built-in loops, once through "
                  "(within 0.6), none more than %.2f (<= 1)", fs, sum / double(patterns.size()), furthest) +
                  fmt(", and the limiter stays out of it (peak %.2f at the default master gain)", over));
        test::report("against Dry Bypass: " + each);
    }
}

// ---- --bench -----------------------------------------------------------------------------------------------------------------------------

void bench()
{
    constexpr int block = 256;
    const Signal x = noise(65536, 0.1f, 1);
    const struct {
        const char* name;
        MixBusParams params;
        int slots;
        bool sizeMoves;
    } cases[] = {
        {"defaults, 4 slots sounding", kDefaultMixBus, 4, false},
        {"defaults, 10 slots", kDefaultMixBus, 10, false},
        {"defaults, all 25 slots", kDefaultMixBus, 25, false},
        {"25 slots, Room Size moving", kDefaultMixBus, 25, true},
        {"bypassed, 10 slots", bypassed(kDefaultMixBus), 10, false},
        {"overheads only, 10 slots", {.overheadLevel = 0.35f}, 10, false},
        {"room only, 10 slots", {.roomLevel = 0.25f}, 10, false},
        {"compressor only, 10 slots", {.busCompAmount = 0.35f}, 10, false},
    };
    std::printf("KitMixBus, %d samples at 48 kHz, best of 5 runs of 4000 blocks:\n%-30s %10s %10s\n", block, "", "median us", "p99 us");
    ScopedFlushDenormals flush;
    for (const auto& c : cases) {
        double median = 1e9, p99 = 1e9;
        for (int run = 0; run < 5; ++run) {
            KitMixBus bus;
            bus.prepare(48000.0, block);
            std::vector<double> us;
            Signal left(block), right(block);
            for (int b = 0; b < 4000; ++b) {
                const float* in = x.data() + (b * 37) % 60000;
                std::copy_n(in, block, left.data());
                std::copy_n(in + 5, block, right.data());
                MixBusParams params = c.params;
                if (c.sizeMoves)
                    params.roomSize = float(b % 100) / 100.0f;
                const auto t0 = std::chrono::steady_clock::now();
                bus.beginBlock(params, b == 0);
                for (int s = 0; s < c.slots; ++s)
                    bus.addSlot(std::size_t(s), in + s, block, 0.5f, 0.5f);
                bus.process(left.data(), right.data(), block);
                us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(us.begin(), us.end());
            median = std::min(median, us[us.size() / 2]);
            p99 = std::min(p99, us[us.size() * 99 / 100]);
        }
        std::printf("%-30s %10.1f %10.1f\n", c.name, median, p99);
    }

    // What the snare's bleed costs: the snare, which renders for as long as the kick or a tom rings.
    int length = 0;
    const auto events = loopEvents(0, 48000.0, length);
    Kit kit(48000.0);
    std::printf("\nThe default kit on a built-in loop, once through, no bus, best of 5:\n");
    for (const float amount : {0.0f, kDefaultSympatheticBleed}) {
        double best = 1e9;
        for (int run = 0; run < 5; ++run) {
            const auto t0 = std::chrono::steady_clock::now();
            kit.play(events, length, block, [&](int, KitBlockSnapshot& s) { s.sympatheticBleed = amount; });
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            best = std::min(best, us * block / length);
        }
        std::printf("bleed %.1f: %.0f us a block on average\n", double(amount), best);
    }
}

// ---- --wav ---------------------------------------------------------------------------------------------------------------------------------

bool writeStereo24(const std::string& path, const Stereo& x, int sampleRate)
{
    FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr)
        return false;
    const auto put = [file](std::uint32_t value, int bytes) {
        for (int i = 0; i < bytes; ++i)
            std::fputc(int((value >> (8 * i)) & 0xffu), file);
    };
    const auto bytes = std::uint32_t(x.left.size() * 6);
    std::fwrite("RIFF", 1, 4, file);
    put(36 + bytes, 4);
    std::fwrite("WAVEfmt ", 1, 8, file);
    put(16, 4);
    put(1, 2);
    put(2, 2);
    put(std::uint32_t(sampleRate), 4);
    put(std::uint32_t(sampleRate) * 6, 4);
    put(6, 2);
    put(24, 2);
    std::fwrite("data", 1, 4, file);
    put(bytes, 4);
    for (std::size_t n = 0; n < x.left.size(); ++n)
        for (const float v : {x.left[n], x.right[n]})
            put(std::uint32_t(std::int32_t(std::lround(std::clamp(double(v), -1.0, 1.0) * 8388607.0))), 3);
    const bool ok = std::ferror(file) == 0;
    return std::fclose(file) == 0 && ok;
}

bool writeWavs(const std::string& directory)
{
    const double fs = 48000.0;
    constexpr double gain = 0.5;  // for every file: the loops peak at about +5 dB with everything on
    const MixBusParams d = kDefaultMixBus;
    const struct {
        const char* name;
        MixBusParams params;
        float bleed;
    } versions[] = {
        {"1_dry", bypassed(d), kDefaultSympatheticBleed},
        {"2_defaults", d, kDefaultSympatheticBleed},
        {"3_dry_plus_overheads", {.overheadLevel = d.overheadLevel}, 0.0f},
        {"4_dry_plus_room", {.roomLevel = d.roomLevel, .roomSize = d.roomSize}, 0.0f},
        {"5_dry_plus_bus_comp", {.busCompAmount = d.busCompAmount}, 0.0f},
        {"6_dry_plus_bleed", {}, kDefaultSympatheticBleed},
    };
    Kit kit(fs);
    bool ok = true;
    for (const int pattern : {0, 2, 3, 4}) {
        int length = 0;
        const auto events = loopEvents(pattern, fs, length);
        const int total = length + int(2.5 * fs);
        const auto write = [&](const std::string& name, Stereo x) {
            for (Signal* side : {&x.left, &x.right})
                for (float& v : *side)
                    v *= float(gain);
            const std::string path = directory + "/" + std::string(builtInLoopPatterns()[std::size_t(pattern)].id) + "_" + name + ".wav";
            ok = writeStereo24(path, x, int(fs)) && ok;
            std::printf("%s  %.1f LUFS, peak %.1f dB\n", path.c_str(), loudness(x, fs), 20.0 * std::log10(peakOf(x) + 1e-30));
        };
        Stereo dry;
        for (const auto& v : versions) {
            const Stereo y = kit.play(events, total, 256, [&](int, KitBlockSnapshot& s) { setBus(s, v.params, v.bleed); });
            write(v.name, y);
            if (&v == &versions[0])
                dry = y;
            // What the overheads and the room add, without the close mics.
            if (&v == &versions[2] || &v == &versions[3]) {
                Stereo part = y;
                for (std::size_t n = 0; n < part.left.size(); ++n) {
                    part.left[n] -= dry.left[n];
                    part.right[n] -= dry.right[n];
                }
                write(&v == &versions[2] ? "7_only_overheads" : "8_only_room", part);
            }
        }
        // The snare that nobody strikes. (Not a difference: shaken, the wires rattle otherwise under the next Strike too.)
        auto others = events;
        std::erase_if(others, [](const KitEvent& e) { return e.slotIndex == int(kSnare); });
        Stereo bleed = kit.play(others, total, 256, [](int, KitBlockSnapshot& s) {
            setBus(s, {}, kDefaultSympatheticBleed);
            s.slots[kSnare].solo = true;
        });
        write("9_only_bleed", bleed);
        for (Signal* side : {&bleed.left, &bleed.right})
            for (float& v : *side)
                v *= 15.849f;
        write("9b_only_bleed_24_dB_louder_than_it_is", bleed);
    }
    return ok;
}

} // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--bench") {
            bench();
            return 0;
        }
        if (arg == "--wav" && i + 1 < argc)
            return writeWavs(argv[i + 1]) ? 0 : 1;
        std::fprintf(stderr, "usage: kit_mix_bus_test [--bench] [--wav <directory>]\n");
        return 2;
    }
    checkBypass();
    checkClicks();
    checkBlockSizes();
    checkFaults();
    checkSleep();
    checkSleepAndBlockSizes();
    checkOverheads();
    checkRoomIsStable();
    checkRoomStaysBounded();
    checkRoomLevel();
    checkCompressor();
    checkBleed();
    checkKitBlockSizes();
    checkRealKitBlockSizes();
    checkBrokenModel();
    checkLoudness();
    std::printf("kit_mix_bus_test: %s\n", test::failures() == 0
                                              ? "all checks passed"
                                              : (std::to_string(test::failures()) + " check(s) FAILED").c_str());
    return test::failures() == 0 ? 0 : 1;
}
