// midi_loop_player_test: MidiLoopPlayer's checks (.scratch/drum-kit/issues/05-midi-loop-player.md). Zero JUCE.
//
//   midi_loop_player_test           the checks, then every built-in pattern as a grid; exits non-zero if any fails
//   midi_loop_player_test --grids   the grids only
//
// Where an event must fall is worked out here in whole numbers (ticks, samples and beats per minute), so the player's
// arithmetic in double is compared with an exact answer, not with a copy of itself.

#include "MidiLoopPlayer.h"

#include "KitLayout.h"
#include "TestAudioUtils.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using drum::LoopEvent;
using drum::LoopOutEvent;
using drum::LoopPattern;
using drum::MidiLoopPlayer;
using drum::test::check;
using drum::test::report;

template <class... Args>
std::string fmt(const char* format, Args... args)
{
    char text[400];
    std::snprintf(text, sizeof(text), format, args...);
    return text;
}

// ---- Playing and the exact answer ------------------------------------------------------------------------------------------

struct Played {
    std::int64_t sample = 0;
    int note = 0;  // 0 for a pedal move
    float value = 0.0f;
    bool isCc4 = false;
    bool operator==(const Played&) const = default;
};
using Playing = std::vector<Played>;

std::string describe(const Played& p)
{
    return fmt("%s %d at %lld (%.2f)", p.isCc4 ? "pedal" : "note", p.note, static_cast<long long>(p.sample), double(p.value));
}

bool same(const Playing& got, const Playing& expected, const std::string& what)
{
    for (std::size_t i = 0; i < std::max(got.size(), expected.size()); ++i) {
        if (i < got.size() && i < expected.size() && got[i] == expected[i])
            continue;
        std::printf("       %s: event %zu of %zu is %s, not %s\n", what.c_str(), i, expected.size(),
                    i < got.size() ? describe(got[i]).c_str() : "missing",
                    i < expected.size() ? describe(expected[i]).c_str() : "nothing");
        return false;
    }
    return true;
}

// Runs a player and keeps count of the samples. Notes any block whose events are out of order or out of range.
struct Runner {
    MidiLoopPlayer& player;
    std::int64_t now = 0;
    bool orderly = true;
    std::vector<LoopOutEvent> out = std::vector<LoopOutEvent>(20000);

    void block(int numSamples, Playing& heard)
    {
        const int count = player.generateBlock(numSamples, out);
        for (int i = 0; i < count; ++i) {
            const LoopOutEvent& e = out[std::size_t(i)];
            orderly = orderly && e.sampleOffset >= (i > 0 ? out[std::size_t(i - 1)].sampleOffset : 0) &&
                      e.sampleOffset < numSamples;
            heard.push_back({now + e.sampleOffset, e.midiNote, e.velocity, e.isCc4});
        }
        now += numSamples;
    }
    void play(std::int64_t total, const std::function<int()>& nextBlockSize, Playing& heard)
    {
        for (const std::int64_t end = now + total; now < end;)
            block(int(std::min<std::int64_t>(nextBlockSize(), end - now)), heard);
    }
};

std::function<int()> blocksOf(int size)
{
    return [size] { return size; };
}

std::function<int()> randomBlocks(std::uint32_t seed, int largest)
{
    return [state = seed, largest]() mutable {
        state = state * 1664525u + 1013904223u;
        return 1 + int((state >> 8) % std::uint32_t(largest));
    };
}

constexpr std::int64_t kTicksPerBeat = 288000;  // 300 per 1/960 beat, so that a swing in whole percent stays whole

struct Settings {
    int bpm;
    int swingPercent;
    int sampleRate;
};

std::int64_t ticksOf(double beat)
{
    const std::int64_t ticks = 300 * std::llround(beat * 960.0);
    if (std::abs(beat * double(kTicksPerBeat) - double(ticks)) > 1e-3) {
        std::printf("this test can't place beat %.9f exactly\n", beat);
        std::exit(2);
    }
    return ticks;
}

std::int64_t swungTicks(const LoopEvent& e, std::int64_t unitTicks, int percent)
{
    const std::int64_t t = ticksOf(e.beatOffset), pair = 2 * unitTicks, x = t % pair;
    if (!e.swingable)
        return t;
    return t - x + (x < unitTicks ? x * (300 + percent) / 300
                                  : pair * (300 + percent) / 600 + (x - unitTicks) * (300 - percent) / 300);
}

std::int64_t sampleOfTicks(std::int64_t ticks, const Settings& s)
{
    return ticks * 60 * s.sampleRate / (kTicksPerBeat * s.bpm);
}

// The first `beats` beats of a pattern that starts at sample `start`.
Playing expectedFrom(const LoopPattern& pattern, const Settings& s, double beats, std::int64_t start = 0)
{
    const std::int64_t length = ticksOf(pattern.lengthBeats), end = ticksOf(beats);
    std::vector<std::pair<std::int64_t, const LoopEvent*>> timeline;
    for (std::int64_t loop = 0; loop * length < end; ++loop)
        for (const LoopEvent& e : pattern.events)
            if (const auto t = loop * length + swungTicks(e, ticksOf(pattern.swingUnitBeats), s.swingPercent); t < end)
                timeline.emplace_back(t, &e);
    std::stable_sort(timeline.begin(), timeline.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    Playing expected;
    for (const auto& [t, e] : timeline)
        expected.push_back({start + sampleOfTicks(t, s), e->isCc4 ? 0 : e->midiNote, e->velocity, e->isCc4});
    return expected;
}

std::unique_ptr<MidiLoopPlayer> playing(int pattern, const Settings& s)
{
    auto player = std::make_unique<MidiLoopPlayer>();
    player->prepare(s.sampleRate);
    player->setPattern(pattern);
    player->setBpm(s.bpm);
    player->setSwing(s.swingPercent / 100.0);
    player->setPlaying(true);
    return player;
}

LoopEvent note(double beat, int midiNote, bool swingable = true) { return {beat, uint8_t(midiNote), 0.8f, false, swingable}; }
LoopEvent pedal(double beat, float openness) { return {beat, 0, openness, true, true}; }

LoopPattern customPattern(std::span<const LoopEvent> events, double lengthBeats)
{
    return {"custom", "Custom", 120.0, 0.0, 0.5, lengthBeats, events};
}

const LoopPattern& builtIn(const char* id)
{
    return drum::builtInLoopPatterns()[std::size_t(drum::findLoopPattern(id))];
}

constexpr std::array<int, 3> kRates{44100, 48000, 96000};

// ---- Timing ----------------------------------------------------------------------------------------------------------------

void testBeatToSample()
{
    // Binary fractions, a triplet, a foot's lead, and the very ends of the loop.
    const std::vector<LoopEvent> events{note(0.0, 36),        note(0.25, 37),       note(1.0 / 3.0, 38, false),
                                        note(0.5, 39),        note(2.0 / 3.0, 40, false), note(0.95, 41),
                                        note(1.0, 42),        note(2.75, 43),       note(3.0 + 959.0 / 960.0, 44)};
    int runs = 0, wrong = 0;
    for (const int rate : kRates)
        for (const int bpm : {40, 97, 110, 120, 124, 142, 240})
            for (const int swing : {0, 37, 100}) {
                const Settings s{bpm, swing, rate};
                auto player = playing(drum::kCustomLoopPattern, s);
                wrong += player->loadCustomEvents(events, 4.0) ? 0 : 1;
                Runner runner{*player};
                Playing heard;
                runner.play(sampleOfTicks(ticksOf(32.0), s), blocksOf(512), heard);
                // The custom pattern was loaded after the start, so it takes over at the first beat: beat 0.
                wrong += same(heard, expectedFrom(customPattern(events, 4.0), s, 32.0), fmt("%d BPM at %d Hz", bpm, rate)) &&
                                 runner.orderly
                             ? 0
                             : 1;
                ++runs;
            }
    check(wrong == 0, fmt("every event is on its exact sample: %d runs of 8 loops, 40 to 240 BPM, at 44.1, 48 and 96 kHz",
                          runs));

    // Days of a loop: no error adds up.
    constexpr std::int64_t kLoops = 40000;
    const Settings s{124, 0, 48000};
    const LoopPattern& pattern = builtIn("four_on_floor");
    const std::int64_t length = ticksOf(pattern.lengthBeats), start = sampleOfTicks(kLoops * length, s);
    auto player = playing(drum::findLoopPattern("four_on_floor"), s);
    Runner runner{*player};
    Playing early, late, expected;
    runner.play(start, blocksOf(40'000'000), early);
    runner.play(sampleOfTicks((kLoops + 2) * length, s) - start, blocksOf(512), late);
    for (std::int64_t loop = kLoops; loop < kLoops + 2; ++loop)
        for (const LoopEvent& e : pattern.events)
            expected.push_back({sampleOfTicks(loop * length + ticksOf(e.beatOffset), s), e.isCc4 ? 0 : e.midiNote, e.velocity,
                                e.isCc4});
    check(early.size() == std::size_t(kLoops) * pattern.events.size() && same(late, expected, "late loops"),
          fmt("still exact, and complete, after %.1f days of looping", double(start) / s.sampleRate / 86400.0));
}

void testBlockSizes()
{
    for (std::size_t p = 0; p < drum::builtInLoopPatterns().size(); ++p) {
        const LoopPattern& pattern = drum::builtInLoopPatterns()[p];
        bool ok = true;
        std::size_t count = 0;
        for (const int rate : {44100, 48000}) {
            const Settings s{int(pattern.defaultBpm), int(std::lround(100.0 * pattern.defaultSwing)), rate};
            const double beats = 8.0 * pattern.lengthBeats;
            const Playing expected = expectedFrom(pattern, s, beats);
            const std::int64_t total = sampleOfTicks(ticksOf(beats), s);
            const int loop = int(sampleOfTicks(ticksOf(pattern.lengthBeats), s));
            ok = ok && expected.size() == 8 * pattern.events.size();
            count = expected.size();
            const std::array<std::pair<const char*, std::function<int()>>, 9> cuts{{{"1", blocksOf(1)},
                                                                                    {"64", blocksOf(64)},
                                                                                    {"73", blocksOf(73)},
                                                                                    {"256", blocksOf(256)},
                                                                                    {"512", blocksOf(512)},
                                                                                    {"a loop", blocksOf(loop)},
                                                                                    {"a loop + 1000", blocksOf(loop + 1000)},
                                                                                    {"8 loops", blocksOf(int(total))},
                                                                                    {"random", randomBlocks(7u, 3000)}}};
            for (const auto& [name, size] : cuts) {
                auto player = playing(int(p), s);
                Runner runner{*player};
                Playing heard;
                runner.play(total, size, heard);
                ok = same(heard, expected, fmt("%s, blocks of %s at %d Hz", pattern.id, name, rate)) && runner.orderly &&
                     player->droppedEvents() == 0 && ok;
            }
        }
        check(ok, fmt("%s: 8 loops are the same %zu events on the same samples in blocks of 1, 64, 73, 256, 512, a loop, "
                      "more than a loop, 8 loops and random sizes, at 44.1 and 48 kHz",
                      pattern.id, count));
    }
}

void testWraparound()
{
    // Events right at the seam, with block edges at every sample around it.
    const std::vector<LoopEvent> seam{note(0.0, 36), note(1.0 - 1.0 / 960.0, 37)};
    const Settings s{240, 0, 48000};
    const Playing expected = expectedFrom(customPattern(seam, 1.0), s, 4.0);
    bool ok = expected.size() == 8;
    for (int first = 11980; first <= 12020; ++first) {
        auto player = playing(drum::kCustomLoopPattern, s);
        ok = player->loadCustomEvents(seam, 1.0) && ok;
        Runner runner{*player};
        Playing heard;
        runner.block(first, heard);
        runner.play(48000 - first, blocksOf(first), heard);
        ok = same(heard, expected, fmt("first block of %d", first)) && ok;
    }
    check(ok, "the wrap neither drops nor doubles an event at beat 0 or just before the end, wherever a block ends");

    // The shortest loop, hundreds of times in one block; and lengths that cut a swung pair short.
    auto player = playing(drum::kCustomLoopPattern, s);
    const std::vector<LoopEvent> one{note(0.0, 36)};
    ok = player->loadCustomEvents(one, MidiLoopPlayer::kMinLoopBeats);
    Runner runner{*player};
    Playing heard;
    runner.block(480000, heard);
    check(ok && heard.size() == 160 && same(heard, expectedFrom(customPattern(one, 0.25), s, 40.0), "short loop"),
          "a quarter-beat loop wraps 160 times in one 10 s block");
}

// ---- Swing -----------------------------------------------------------------------------------------------------------------

void testSwing()
{
    const std::vector<LoopEvent> events{note(0.0, 36),  note(0.25, 37), note(0.5, 38),
                                        note(0.5, 39, false), note(0.75, 40), note(1.0, 41)};
    std::array<std::int64_t, 42> before{};
    bool monotonic = true, fixed = true, between = true;
    double first = 0.0, last = 0.0;
    for (int percent = 0; percent <= 100; percent += 5) {
        const Settings s{60, percent, 48000};  // 48,000 samples per beat
        auto player = playing(drum::kCustomLoopPattern, s);
        monotonic = player->loadCustomEvents(events, 2.0) && monotonic;
        Runner runner{*player};
        Playing heard;
        runner.block(96000, heard);
        monotonic = heard.size() == events.size() && monotonic;
        std::array<std::int64_t, 42> at{};
        for (const Played& p : heard)
            at[std::size_t(p.note)] = p.sample;
        fixed = fixed && at[36] == 0 && at[39] == 24000 && at[41] == 48000;
        monotonic = monotonic && (percent == 0 || (at[37] > before[37] && at[38] > before[38] && at[40] > before[40]));
        between = between && at[36] < at[37] && at[37] < at[38] && at[38] < at[40] && at[40] < at[41];
        before = at;
        last = double(at[38]) / 48000.0;
        if (percent == 0)
            first = last;
    }
    check(monotonic && first == 0.5 && std::abs(last - 2.0 / 3.0) < 1e-4,
          fmt("swing moves the offbeat 8th steadily from %.4f to %.4f of a beat", first, last));
    check(fixed, "whatever the swing, downbeats and events marked straight stay put");
    check(between, "16ths stay in order between the swung 8ths");

    // The funk pattern swings its 16ths: the 8ths stay, the "e" moves to two thirds of its pair.
    const auto sampleOf = [](double beat, int percent) {
        auto player = playing(drum::findLoopPattern("funk_groove"), {60, percent, 48000});
        Runner runner{*player};
        Playing heard;
        runner.block(8 * 48000, heard);
        // One of its events by its place in the pattern (within a stream of swung events the order never changes).
        const auto& events = builtIn("funk_groove").events;
        const auto it = std::find_if(events.begin(), events.end(), [&](const LoopEvent& e) { return e.beatOffset == beat; });
        return double(heard[std::size_t(it - events.begin())].sample) / 48000.0;
    };
    check(sampleOf(0.25, 0) == 0.25 && std::abs(sampleOf(0.25, 100) - 1.0 / 3.0) < 1e-4 && sampleOf(0.5, 100) == 0.5,
          "funk_groove swings 16ths: 0.25 moves to 0.3333, and the 8th at 0.5 stays");
}

// ---- Changes while playing ---------------------------------------------------------------------------------------------------

void testTempoChange()
{
    // The change lands on every sample around an event, and what follows is on the new tempo's exact samples.
    const std::vector<LoopEvent> events{note(0.0, 36), note(0.5, 37), note(1.0, 38), note(1.5, 39)};
    int runs = 0;
    bool ok = true;
    for (const auto& [before, after] : std::vector<std::pair<int, int>>{{120, 60}, {60, 240}, {110, 97}, {97, 110}, {240, 40}})
        for (const int rate : {44100, 48000}) {
            const std::int64_t scale = 60LL * rate;  // samples = beats * scale / bpm
            const std::int64_t eventAt = scale / before;
            for (std::int64_t change = eventAt - 4; change <= eventAt + 4; ++change) {
                auto player = playing(drum::kCustomLoopPattern, {before, 0, rate});
                ok = player->loadCustomEvents(events, 2.0) && ok;
                Runner runner{*player};
                Playing heard, expected;
                runner.play(change, blocksOf(512), heard);
                player->setBpm(after);
                runner.play(8 * scale / after, blocksOf(73), heard);
                for (int half = 0;; ++half) {
                    std::int64_t at = half * scale / (2 * before);
                    if (at >= change)
                        at = change + (half * scale - 2 * change * before) / (2 * after);
                    if (at >= runner.now)
                        break;
                    expected.push_back({at, 36 + half % 4, 0.8f, false});
                }
                ok = same(heard, expected, fmt("%d to %d BPM at sample %lld", before, after, static_cast<long long>(change))) && ok;
                ++runs;
            }
        }
    check(ok, fmt("a tempo change on any sample around an event loses and doubles nothing, and is exact after (%d runs)", runs));

    // Tempo and swing automated on every block, over odd loops with swung and straight events interleaved. Each event
    // has its own note, so any lost, doubled or misordered one shows.
    bool complete = true, onTime = true, orderly = true;
    std::size_t total = 0;
    for (std::uint32_t seed = 1; seed <= 40; ++seed) {
        auto random = randomBlocks(seed, 1 << 20);
        const auto uniform = [&] { return double(random() - 1) / double(1 << 20); };
        const double length = 0.5 + 7.0 * uniform();
        std::vector<LoopEvent> mixed{note(0.0, 0, false)};
        for (int i = 1; i < 40; ++i)
            mixed.push_back(note(length * uniform(), i, uniform() < 0.4));
        auto player = playing(drum::kCustomLoopPattern, {120, 0, 44100});
        complete = player->loadCustomEvents(mixed, length) && complete;
        std::stable_sort(mixed.begin(), mixed.end(), [](const auto& a, const auto& b) { return a.beatOffset < b.beatOffset; });

        Runner runner{*player};
        Playing heard;
        std::vector<std::pair<std::int64_t, double>> tempo;  // (block start, beat there)
        double beat = 0.0;
        for (int i = 0; i < 2000; ++i) {
            const double bpm = 40.0 + 200.0 * uniform();
            player->setBpm(bpm);
            player->setSwing(uniform());
            tempo.emplace_back(runner.now, beat);
            const int n = 1 + int(uniform() * (seed % 2 == 0 ? 600.0 : 9000.0));
            runner.block(n, heard);
            beat += n * bpm / (60.0 * 44100.0);
        }
        tempo.emplace_back(runner.now, beat);
        orderly = orderly && runner.orderly;
        total += heard.size();

        for (const bool swingable : {false, true}) {
            std::vector<int> cycle;
            std::vector<double> beats;
            for (const LoopEvent& e : mixed)
                if (e.swingable == swingable) {
                    cycle.push_back(e.midiNote);
                    beats.push_back(e.beatOffset);
                }
            const auto due = [&](std::size_t i) { return double(i / cycle.size()) * length + beats[i % cycle.size()]; };
            constexpr double kSample = 1.01 * 240.0 / (60.0 * 44100.0);  // in beats, at the fastest tempo
            std::size_t k = 0, block = 0;
            for (const Played& p : heard) {
                if (std::find(cycle.begin(), cycle.end(), p.note) == cycle.end())
                    continue;
                complete = complete && p.note == cycle[k % cycle.size()];
                if (!swingable) {  // a straight event is due at a known beat
                    while (tempo[block + 1].first <= p.sample)
                        ++block;
                    const auto& [start, from] = tempo[block];
                    const auto& [end, to] = tempo[block + 1];
                    const double at = from + (to - from) * double(p.sample - start) / double(end - start);
                    onTime = onTime && std::abs(due(k) - at) <= kSample;
                }
                ++k;
            }
            // Swing only ever delays an event, by a sixth of a beat at most. So the last one played was due, and the next
            // one isn't overdue.
            const double latest = swingable ? 1.0 / 6.0 : 0.0;
            complete = complete && k > 0 && due(k - 1) <= beat + kSample && due(k) + latest >= beat - kSample;
        }
    }
    check(complete, fmt("tempo and swing changed on each of 2,000 blocks, 40 random loops: all %zu events play once, in order",
                        total));
    check(onTime, "and the straight ones fall within a sample of the beat the tempo has reached");
    check(orderly, "and every block's events are sorted and inside it");
}

void testSetters()
{
    const Settings s{142, 65, 48000};
    const int jazz = drum::findLoopPattern("jazz_comping");
    const Playing expected = expectedFrom(builtIn("jazz_comping"), s, 16.0);
    auto player = playing(jazz, s);
    Runner runner{*player};
    Playing heard;
    while (runner.now + 256 < sampleOfTicks(ticksOf(16.0), s)) {
        player->setPattern(jazz);
        player->setBpm(s.bpm);
        player->setSwing(0.65);
        player->setPlaying(true);
        runner.block(256, heard);
    }
    runner.play(sampleOfTicks(ticksOf(16.0), s) - runner.now, blocksOf(256), heard);
    check(same(heard, expected, "setters"), "setters called with the same values on every block change nothing");

    // Values from a broken host or an old session.
    player->setBpm(std::numeric_limits<double>::quiet_NaN());
    player->setSwing(std::numeric_limits<double>::infinity());
    player->setPattern(-1);
    player->setPattern(drum::kCustomLoopPattern + 1);
    Playing next, again = expectedFrom(builtIn("jazz_comping"), s, 32.0);
    runner.play(sampleOfTicks(ticksOf(32.0), s) - runner.now, blocksOf(256), next);
    again.erase(again.begin(), again.begin() + std::ptrdiff_t(expected.size()));
    check(same(next, again, "bad values"), "NaN, infinity and pattern numbers out of range are ignored");

    bool clamped = true;
    for (const auto& [asked, given] : std::vector<std::pair<double, int>>{{10.0, 40}, {1000.0, 240}}) {
        auto quick = playing(0, {120, 0, 48000});
        quick->setBpm(asked);
        Runner r{*quick};
        Playing all;
        r.block(48000 * 60 * 16 / given, all);
        clamped = same(all, expectedFrom(builtIn("basic_rock"), {given, 0, 48000}, 16.0), "clamped") && clamped;
    }
    check(clamped, "the tempo is clamped to 40 .. 240 BPM");
}

float pedalAfter(const Playing& heard)
{
    float openness = 0.0f;
    for (const Played& p : heard)
        if (p.isCc4)
            openness = p.value;
    return openness;
}

void testPatternChange()
{
    const Settings s{120, 0, 48000};  // 24,000 samples per beat
    const int from = drum::findLoopPattern("four_on_floor"), to = drum::findLoopPattern("funk_groove");
    bool ok = true, closed = false;
    // In the middle of a beat (its hat open), on a beat's own sample, one sample to either side, and before anything.
    for (const std::int64_t change : {std::int64_t(0), std::int64_t(40000), std::int64_t(47999), std::int64_t(48000), std::int64_t(48001)}) {
        const std::int64_t beat = (change + 23999) / 24000, start = beat * 24000;
        Playing expected = beat > 0 ? expectedFrom(builtIn("four_on_floor"), s, double(beat)) : Playing{};
        if (const float openness = pedalAfter(expected); openness > 0.0f) {
            expected.push_back({start, 0, 0.0f, true});
            closed = closed || openness > 0.3f;
        }
        for (const Played& p : expectedFrom(builtIn("funk_groove"), s, 12.0, start))
            expected.push_back(p);
        for (const int size : {1, 64, 73, 512, 1 << 20}) {
            auto player = playing(from, s);
            Runner runner{*player};
            Playing heard;
            runner.play(change, blocksOf(size), heard);
            player->setPattern(to);
            runner.play(start + 12 * 24000 - change, blocksOf(size), heard);
            ok = same(heard, expected, fmt("change at %lld, blocks of %d", static_cast<long long>(change), size)) && ok;
        }
    }
    check(ok, "a new pattern starts from its top on the next beat's exact sample, whatever the block size");
    check(ok && closed, "and an open hat is closed as the pattern changes");

    // A change of mind before the beat.
    auto player = playing(from, s);
    Runner runner{*player};
    Playing heard;
    runner.play(30000, blocksOf(256), heard);
    player->setPattern(to);
    runner.play(1000, blocksOf(256), heard);
    player->setPattern(from);
    runner.play(16 * 24000 - 31000, blocksOf(256), heard);
    check(same(heard, expectedFrom(builtIn("four_on_floor"), s, 16.0), "change of mind"),
          "a pattern chosen and unchosen within one beat leaves no trace");
}

void testStopAndStart()
{
    const Settings s{124, 0, 48000};
    const int pattern = drum::findLoopPattern("four_on_floor");
    const Playing fromTop = expectedFrom(builtIn("four_on_floor"), s, 16.0);
    const std::int64_t whole = sampleOfTicks(ticksOf(16.0), s);

    auto player = playing(pattern, s);
    Runner runner{*player};
    Playing heard, after;
    runner.play(sampleOfTicks(ticksOf(1.6), s), blocksOf(512), heard);
    const float open = pedalAfter(heard);
    player->setPlaying(false);
    const std::int64_t stopped = runner.now;
    runner.play(48000, blocksOf(512), after);
    check(open > 0.5f && after == Playing{{stopped, 0, 0.0f, true}},
          fmt("stopping with the hat open (%.2f) sends one thing: the pedal closing, on the next block's first sample",
              double(open)));

    player->setPlaying(true);
    Playing again;
    runner.now = 0;
    runner.play(whole, blocksOf(512), again);
    check(same(again, fromTop, "restart"), "starting again plays from beat 0");

    // Stopped and started between two blocks, and reset() while playing: back to the top at once, the hat closed first.
    for (const bool useReset : {false, true}) {
        auto p = playing(pattern, s);
        Runner r{*p};
        Playing ignored, top;
        r.play(sampleOfTicks(ticksOf(1.6), s), blocksOf(512), ignored);
        if (useReset) {
            p->reset();
        } else {
            p->setPlaying(false);
            p->setPlaying(true);
        }
        r.now = 0;
        r.play(whole, blocksOf(512), top);
        Playing expected = fromTop;
        expected.insert(expected.begin(), Played{0, 0, 0.0f, true});
        check(same(top, expected, "from the top"),
              useReset ? "reset() while playing goes back to beat 0" : "a stop and a start between two blocks restart the loop");
    }

    MidiLoopPlayer silent;
    std::array<LoopOutEvent, 64> out;
    silent.setPlaying(true);
    silent.setBpm(150.0);
    bool quiet = silent.generateBlock(512, out) == 0;
    silent.prepare(std::numeric_limits<double>::quiet_NaN());
    quiet = quiet && silent.generateBlock(512, out) == 0;
    silent.prepare(48000.0);
    quiet = quiet && silent.generateBlock(0, out) == 0 && silent.generateBlock(-5, out) == 0;
    const bool plays = silent.generateBlock(512, out) > 0;
    check(quiet && plays, "silent until prepared, and for an empty block; then it plays");
}

void testFullOutput()
{
    // Ten events on one beat into room for four. The last one, lost, opens the hat.
    std::vector<LoopEvent> crowd;
    for (int i = 0; i < 9; ++i)
        crowd.push_back(note(0.0, 36 + i));
    crowd.push_back(pedal(0.0, 0.9f));
    auto player = playing(drum::kCustomLoopPattern, {120, 0, 48000});
    bool ok = player->loadCustomEvents(crowd, 4.0);
    std::array<LoopOutEvent, 4> small;
    ok = ok && player->generateBlock(256, small) == 4 && small[3].midiNote == 39 && player->droppedEvents() == 6;
    check(ok, "events that don't fit are dropped, and counted (4 kept, 6 dropped)");
    const int next = player->generateBlock(256, small);
    check(next == 1 && small[0].isCc4 && small[0].sampleOffset == 0 && small[0].velocity == 0.9f,
          "a pedal move that was dropped arrives at the start of the next block");
    ok = player->generateBlock(96000, {}) == 0 && player->droppedEvents() == 16;
    player->prepare(48000.0);
    check(ok && player->droppedEvents() == 0, "no room at all drops and counts them all; prepare() clears the count");
}

// ---- The custom pattern --------------------------------------------------------------------------------------------------------

void testCustomPattern()
{
    const Settings s{120, 0, 48000};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<LoopEvent> good{note(0.0, 36), note(1.0, 38)};
    auto player = playing(drum::kCustomLoopPattern, s);
    Runner runner{*player};
    Playing heard;
    runner.play(100000, blocksOf(512), heard);
    check(heard.empty(), "the custom pattern is silent until something is loaded");

    const auto refuses = [&](const LoopEvent& e, double length = 4.0) { return !player->loadCustomEvents({&e, 1}, length); };
    bool refused = refuses(note(4.0, 36)) && refuses(note(-0.1, 36)) && refuses(note(double(nan), 36)) &&
                   refuses(note(0.0, 128)) && refuses({0.0, 36, 1.1f}) && refuses({0.0, 36, nan}) &&
                   refuses({0.0, 36, -0.1f}) && refuses(note(0.0, 36), 0.1) && refuses(note(0.0, 36), -4.0) &&
                   refuses(note(0.0, 36), double(nan)) && refuses(note(0.0, 36), HUGE_VAL);
    runner.play(100000, blocksOf(512), heard);
    check(refused && heard.empty(), "events and lengths out of range are refused, and change nothing");

    // In any order; at one beat, in the order given.
    player = playing(drum::kCustomLoopPattern, s);
    const std::vector<LoopEvent> shuffled{note(3.0, 40), note(1.0, 45), pedal(1.0, 0.5f), note(1.0, 41), note(0.0, 36)};
    bool ok = player->loadCustomEvents(shuffled, 4.0);
    Runner sorting{*player};
    heard.clear();
    sorting.play(4 * 24000, blocksOf(512), heard);
    check(ok && same(heard, {{0, 36, 0.8f, false}, {24000, 45, 0.8f, false}, {24000, 0, 0.5f, true}, {24000, 41, 0.8f, false},
                             {72000, 40, 0.8f, false}}, "shuffled"),
          "custom events may come in any order, and those at one beat play in the order given");

    // Replaced while it plays: on the next beat, from the top. Loading while another pattern plays disturbs nothing.
    player = playing(drum::kCustomLoopPattern, s);
    ok = player->loadCustomEvents(good, 4.0);
    Runner swapping{*player};
    heard.clear();
    swapping.play(30000, blocksOf(512), heard);
    const std::vector<LoopEvent> other{note(0.0, 50), note(0.5, 51)};
    ok = player->loadCustomEvents(other, 1.0) && ok;
    swapping.play(66000, blocksOf(512), heard);
    Playing expected{{0, 36, 0.8f, false}, {24000, 38, 0.8f, false}};
    for (const Played& p : expectedFrom(customPattern(other, 1.0), s, 2.0, 48000))
        expected.push_back(p);
    check(ok && same(heard, expected, "swap"), "a custom pattern loaded while one plays takes over on the next beat");

    player = playing(0, s);
    Runner rock{*player};
    heard.clear();
    rock.play(30000, blocksOf(512), heard);
    ok = player->loadCustomEvents(good, 4.0);
    rock.play(16 * 24000 - 30000, blocksOf(512), heard);
    check(ok && same(heard, expectedFrom(builtIn("basic_rock"), s, 16.0), "rock"),
          "loading while a built-in pattern plays leaves it alone");
}

// One thread plays while another loads. Every pattern is one beat of notes 36 to 39 that all carry the pattern's own
// number, so a half-swapped, freed or skipped pattern shows as a mixed or broken bar.
void testLoadingWhilePlaying()
{
    constexpr int kLoads = 20000, kNotes = 4;
    const auto number = [](int load) { return float(load % 9973) / 9973.0f; };
    auto player = playing(drum::kCustomLoopPattern, {240, 0, 48000});
    std::atomic<int> changes{0};
    std::atomic<bool> loading{true};
    bool intact = true;
    float last = -1.0f;
    std::thread audio([&] {
        std::array<LoopOutEvent, 64> out;
        int due = 0;
        const auto run = [&](int blocks) {
            for (int b = 0; b < blocks; ++b) {
                const int count = player->generateBlock(512, out);
                for (int i = 0; i < count; ++i) {
                    const LoopOutEvent& e = out[std::size_t(i)];
                    intact = intact && e.midiNote == 36 + due && (due == 0 || e.velocity == last);
                    if (e.velocity != last)
                        changes.fetch_add(1);
                    last = e.velocity;
                    due = (due + 1) % kNotes;
                }
            }
        };
        while (loading.load())
            run(1);
        run(100);  // a few beats more: the last one loaded must be playing
    });
    bool loaded = true;
    for (int load = 1; load <= kLoads; ++load) {
        std::array<LoopEvent, kNotes> events;
        for (int i = 0; i < kNotes; ++i)
            events[std::size_t(i)] = {i * 0.25, uint8_t(36 + i), number(load), false, true};
        const int before = changes.load();
        loaded = player->loadCustomEvents(events, 1.0) && loaded;
        if (load % 8 == 0)  // let the audio thread take one now and then
            while (changes.load() == before)
                std::this_thread::yield();
    }
    loading.store(false);
    audio.join();
    check(loaded && intact && last == number(kLoads),
          fmt("%d patterns loaded while another thread plays: it took up %d, each whole, and ended on the last", kLoads,
              changes.load()));
}

// ---- The audio thread's rules -----------------------------------------------------------------------------------------------------

// Counts heap allocations and frees on any thread while it exists, through libmalloc's logging hook, as modal_bank_test
// does. AddressSanitizer and ThreadSanitizer replace libmalloc, so those builds skip the check.
#if defined(__APPLE__) && defined(__has_feature)
    #if !__has_feature(address_sanitizer) && !__has_feature(thread_sanitizer)
        #define DRUM_COUNTS_ALLOCATIONS 1
    #endif
#endif
#if defined(DRUM_COUNTS_ALLOCATIONS)
extern "C" {
typedef void(MallocLogger)(std::uint32_t type, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t result,
                           std::uint32_t skip);
extern MallocLogger* malloc_logger;
}
std::atomic<int> gHeapCalls{0};
void countHeapCall(std::uint32_t type, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uint32_t)
{
    if ((type & 6u) != 0)  // stack_logging_type_alloc and _dealloc
        gHeapCalls.fetch_add(1);
}
template <class Work>
int heapCallsIn(Work&& work)
{
    gHeapCalls = 0;
    malloc_logger = countHeapCall;
    work();
    malloc_logger = nullptr;
    return gHeapCalls.load();
}

void testRealTime()
{
    auto player = playing(0, {120, 0, 48000});
    const std::vector<LoopEvent> events{note(0.0, 36), note(0.5, 38)};
    std::array<LoopOutEvent, 64> out;
    int calls = 0, played = 0;
    for (int round = 0; round < 50; ++round) {
        const bool loaded = player->loadCustomEvents(events, 1.0);  // off the audio thread, so not counted
        calls += heapCallsIn([&] {
            for (int i = 0; i < 400; ++i) {
                player->setPattern(loaded && i >= 200 ? drum::kCustomLoopPattern : i % (100 * drum::kNumBuiltInLoopPatterns) / 100);
                player->setBpm(60.0 + i % 170);
                player->setSwing(0.01 * (i % 100));
                player->setPlaying(i % 150 != 149);
                if (i == 350)
                    player->reset();
                played += player->generateBlock(1 + 7 * i, out);
            }
        });
    }
    const int seen = heapCallsIn([] {
        void* volatile p = std::malloc(16);
        std::free(p);
    });
    check(calls == 0 && seen == 2 && played > 1000,
          fmt("generateBlock() and the setters never allocate or free, taking up new custom patterns included (%d calls in "
              "20,000 blocks; the counter sees a malloc and a free as %d)",
              calls, seen));
}
#else
void testRealTime() { report("a sanitizer build doesn't count allocations"); }
#endif

void reportCost()
{
    using Clock = std::chrono::steady_clock;
    auto player = playing(drum::findLoopPattern("funk_groove"), {98, 20, 48000});
    std::array<LoopOutEvent, 64> out;
    std::vector<double> ns;
    for (int i = 0; i < 20000; ++i) {
        const auto start = Clock::now();
        for (int j = 0; j < 10; ++j)
            player->generateBlock(256, out);
        ns.push_back(std::chrono::duration<double, std::nano>(Clock::now() - start).count() / 10.0);
    }
    std::nth_element(ns.begin(), ns.begin() + std::ptrdiff_t(ns.size() / 2), ns.end());
    report(fmt("generateBlock(256) takes %.0f ns (median) of the block's 5,333,333", ns[ns.size() / 2]));
}

// ---- The patterns ------------------------------------------------------------------------------------------------------------------

struct Row {
    int note;
    const char* name;
};
constexpr std::array<Row, 16> kRows{{{49, "Crash 1"},
                                     {57, "Crash 2"},
                                     {53, "Ride bell"},
                                     {51, "Ride bow"},
                                     {46, "Hat open"},
                                     {42, "Hat closed"},
                                     {56, "Cowbell"},
                                     {48, "High tom"},
                                     {45, "Mid tom"},
                                     {43, "Floor tom"},
                                     {40, "Rimshot"},
                                     {38, "Snare"},
                                     {37, "Cross-stick"},
                                     {36, "Kick"},
                                     {44, "Foot chick"},
                                     {0, "Pedal"}}};

void printGrid(const LoopPattern& pattern)
{
    std::printf("\n%s (%s): %g BPM, swing %g on %s, %g bars\n", pattern.displayName, pattern.id, pattern.defaultBpm,
                pattern.defaultSwing, pattern.swingUnitBeats > 0.3 ? "8ths" : "16ths", pattern.lengthBeats / 4.0);
    const int bars = int(pattern.lengthBeats / 4.0);
    for (int first = 0; first < bars; first += 4) {
        const int until = std::min(first + 4, bars);
        std::printf("  %-12s", fmt("bar %d", first + 1).c_str());
        for (int bar = first; bar < until; ++bar)
            std::printf("|1e&a2e&a3e&a4e&a");
        std::printf("|\n");
        for (const Row& row : kRows) {
            const bool isPedal = row.note == 0;
            std::string cells(std::size_t(pattern.lengthBeats * 4.0), '.');
            for (const LoopEvent& e : pattern.events) {
                if (e.isCc4 != isPedal || (!isPedal && e.midiNote != row.note))
                    continue;
                const char digit = char('0' + std::min(9, int(e.velocity * 10.0f + 0.001f)));
                // The pedal's row shows where it is on each 16th; a foot that leads the stick counts from the stick's.
                const auto cell = std::size_t(isPedal ? std::ceil(e.beatOffset * 4.0) : std::floor(e.beatOffset * 4.0));
                if (isPedal)
                    std::fill(cells.begin() + std::ptrdiff_t(std::min(cell, cells.size())), cells.end(), e.velocity < 0.2f ? '_' : digit);
                else
                    cells[cell] = digit;
            }
            const std::string shown = cells.substr(std::size_t(first) * 16, std::size_t(until - first) * 16);
            if (!isPedal && shown.find_first_not_of('.') == std::string::npos)
                continue;
            std::printf("  %-12s", row.name);
            for (std::size_t bar = 0; bar * 16 < shown.size(); ++bar)
                std::printf("|%s", shown.substr(bar * 16, 16).c_str());
            std::printf("|\n");
        }
    }
}

void printGrids()
{
    std::printf("\nThe patterns in 16ths. A digit is a velocity in tenths, 9 the hardest; on the pedal's row it is how far the\n"
                "hat is open, and _ is closed.\n");
    for (const LoopPattern& pattern : drum::builtInLoopPatterns())
        printGrid(pattern);
}

// The velocity of `note` at bar and beat, both from 1; 0 if it isn't there.
float velocityAt(const LoopPattern& pattern, int note, int bar, double beat)
{
    for (const LoopEvent& e : pattern.events)
        if (!e.isCc4 && e.midiNote == note && std::abs(e.beatOffset - (4.0 * (bar - 1) + beat - 1.0)) < 1e-9)
            return e.velocity;
    return 0.0f;
}
bool within(float v, double low, double high) { return double(v) >= low - 1e-6 && double(v) <= high + 1e-6; }

void testPatterns()
{
    const auto patterns = drum::builtInLoopPatterns();
    std::set<int> used;
    for (std::size_t p = 0; p < patterns.size(); ++p) {
        const LoopPattern& pattern = patterns[p];
        bool routed = true, valid = drum::findLoopPattern(pattern.id) == int(p), hands = true, foot = true;
        float openness = 0.0f;
        for (std::size_t i = 0; i < pattern.events.size(); ++i) {
            const LoopEvent& e = pattern.events[i];
            valid = valid && e.beatOffset >= (i > 0 ? pattern.events[i - 1].beatOffset : 0.0) &&
                    e.beatOffset < pattern.lengthBeats && e.velocity > 0.0f && e.velocity <= 1.0f;
            if (e.isCc4) {
                openness = e.velocity;
                continue;
            }
            used.insert(e.midiNote);
            const drum::MidiRoute route = drum::routeMidiNote(e.midiNote);
            routed = routed && route.slotIndex >= 0 &&
                     !drum::ModelRegistry::isEmptyId(drum::kKitSlots[std::size_t(route.slotIndex)].defaultModelId);
            const auto together = std::count_if(pattern.events.begin(), pattern.events.end(), [&](const LoopEvent& o) {
                return !o.isCc4 && o.midiNote != 36 && o.midiNote != 44 && std::abs(o.beatOffset - e.beatOffset) < 1e-9;
            });
            hands = hands && together <= 2;
            foot = foot && (e.midiNote == 46 ? openness >= 0.3f : e.midiNote != 42 && e.midiNote != 44 ? true : openness <= 0.2f);
        }
        const LoopEvent& first = pattern.events.front();
        check(valid && routed, fmt("%s: %zu valid, sorted events, and every note reaches a Drum the kit has by default",
                                   pattern.id, pattern.events.size()));
        check(first.isCc4 && first.beatOffset == 0.0 && foot,
              fmt("%s: sets the pedal at beat 0, and has it open for every open-hat note, closed for every closed one and chick",
                  pattern.id));
        check(hands, fmt("%s: never more than two sticks at once", pattern.id));
    }
    check(used == std::set<int>{36, 37, 38, 40, 42, 43, 44, 45, 46, 48, 49, 51, 53, 56, 57},
          "between them the patterns play every articulation: kick, snare center, rimshot and cross-stick, three toms, hat "
          "closed, open and chick, both crashes, ride bow and bell, cowbell");
    check(drum::findLoopPattern("custom") == -1 && drum::findLoopPattern("") == -1, "an unknown pattern id is -1");

    // What the ticket asks of each groove.
    const LoopPattern& rock = builtIn("basic_rock");
    bool ok = rock.lengthBeats == 16.0 && rock.defaultBpm == 110.0 && velocityAt(rock, 49, 1, 1) > 0.0f && velocityAt(rock, 46, 2, 4.5) > 0.0f;
    for (int bar = 1; bar <= 4; ++bar)
        ok = ok && velocityAt(rock, 36, bar, 1) > 0.0f && velocityAt(rock, 36, bar, 3) > 0.0f &&
             (velocityAt(rock, 36, bar, 3.5) > 0.0f) == (bar % 2 == 0) && velocityAt(rock, 38, bar, 2) > 0.0f &&
             (velocityAt(rock, 38, bar, 4) > 0.0f) == (bar < 4) && velocityAt(rock, 42, bar, 2) == 0.78f &&
             velocityAt(rock, 42, bar, 2.5) == 0.52f;
    ok = ok && velocityAt(rock, 48, 4, 3) > 0.0f && velocityAt(rock, 45, 4, 3.5) > 0.0f && velocityAt(rock, 43, 4, 4) > 0.0f;
    check(ok, "basic_rock: kick on 1 and 3, backbeat, 8th hats at 0.78 and 0.52, bark, crash, and a fill down the toms");

    const LoopPattern& four = builtIn("four_on_floor");
    ok = four.lengthBeats == 16.0 && four.defaultBpm == 124.0;
    for (int bar = 1; bar <= 4; ++bar) {
        for (int beat = 1; beat <= 4; ++beat)
            ok = ok && velocityAt(four, 36, bar, beat) >= 0.9f && velocityAt(four, 46, bar, beat + 0.5) >= 0.8f;
        ok = ok && velocityAt(four, 38, bar, 2) > 0.0f && velocityAt(four, 40, bar, 4) > 0.0f &&
             (velocityAt(four, 56, bar, 2.5) > 0.0f) == (bar >= 3);
    }
    check(ok, "four_on_floor: kick on every beat, an open hat on every \"and\", center and rimshot backbeats, cowbell in bars 3-4");

    const LoopPattern& jazz = builtIn("jazz_comping");
    ok = jazz.lengthBeats == 16.0 && jazz.defaultBpm == 142.0 && jazz.defaultSwing == 0.65;
    for (int bar = 1; bar <= 4; ++bar) {
        for (const double beat : {1.0, 2.0, 2.5, 3.0, 4.0, 4.5})
            ok = ok && velocityAt(jazz, 51, bar, beat) + velocityAt(jazz, 53, bar, beat) > 0.0f;
        for (int beat = 1; beat <= 4; ++beat)
            ok = ok && within(velocityAt(jazz, 36, bar, beat), 0.28, 0.38);
        ok = ok && velocityAt(jazz, 44, bar, 2) > 0.7f && velocityAt(jazz, 44, bar, 4) > 0.7f;
    }
    for (const LoopEvent& e : jazz.events)
        ok = ok && (e.isCc4 || e.midiNote != 38 || within(e.velocity, 0.35, 0.70));
    check(ok, "jazz_comping: the ride pattern, chicks on 2 and 4, a feathered kick (0.28-0.38) and soft comping (0.35-0.70)");

    const LoopPattern& funk = builtIn("funk_groove");
    ok = funk.lengthBeats == 8.0 && funk.defaultBpm == 98.0 && funk.swingUnitBeats == 0.25;
    int ghosts = 0;
    for (const LoopEvent& e : funk.events) {
        if (e.isCc4 || e.midiNote != 38)
            continue;
        const bool backbeat = std::fmod(e.beatOffset, 2.0) == 1.0;
        ok = ok && (backbeat ? e.velocity == 0.97f : within(e.velocity, 0.30, 0.40));
        ghosts += backbeat ? 0 : 1;
    }
    check(ok && ghosts == 9, fmt("funk_groove: backbeats at 0.97 and %d ghost notes at 0.30-0.40", ghosts));

    // The audition: each sound three times, louder each time, in the ticket's order.
    const LoopPattern& audition = builtIn("kit_audition");
    constexpr std::array<int, 16> kOrder{36, 38, 40, 37, 48, 45, 43, 42, 46, 46, 44, 46, 49, 51, 53, 56};
    ok = audition.lengthBeats == 32.0 && audition.defaultBpm == 100.0;
    std::vector<float> levels;
    std::vector<int> order;
    for (const LoopEvent& e : audition.events)
        if (!e.isCc4) {
            levels.push_back(e.velocity);
            order.push_back(e.midiNote);
        }
    ok = ok && levels.size() == 48;
    for (std::size_t i = 0; ok && i < levels.size(); ++i)
        ok = order[i] == kOrder[i / 3] && (i % 3 == 0 || levels[i] > levels[i - 1]);
    check(ok, "kit_audition: 16 sounds, each soft, medium, hard");
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::strcmp(argv[1], "--grids") == 0) {
        printGrids();
        return 0;
    }
    if (argc != 1) {
        std::fprintf(stderr, "usage: midi_loop_player_test [--grids]\n");
        return 2;
    }
    testBeatToSample();
    testBlockSizes();
    testWraparound();
    testSwing();
    testTempoChange();
    testSetters();
    testPatternChange();
    testStopAndStart();
    testFullOutput();
    testCustomPattern();
    testLoadingWhilePlaying();
    testRealTime();
    reportCost();
    testPatterns();
    printGrids();
    const int failed = drum::test::failures();
    std::printf("\n%s (%d failed)\n", failed == 0 ? "All checks passed" : "Checks failed", failed);
    return failed == 0 ? 0 : 1;
}
