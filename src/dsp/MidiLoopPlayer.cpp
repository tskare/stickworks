#include "MidiLoopPlayer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

namespace drum {
namespace {

// ---- The built-in patterns ---------------------------------------------------------------------------------------------
//
// Written in a drummer's counting: bars and beats from 1, so (2, 4.5) is the "and" of 4 in bar 2 and (1, 1.75) the "a"
// of 1. midi_loop_player_test prints each one as a grid.

constexpr uint8_t kKick = 36, kCrossStick = 37, kSnare = 38, kRimshot = 40, kHatClosed = 42, kFloorTom = 43,
                  kHatChick = 44, kMidTom = 45, kHatOpen = 46, kHighTom = 48, kCrash1 = 49, kRide = 51, kRideBell = 53,
                  kCowbell = 56, kCrash2 = 57;

// How far the pedal is open. The hi-hat's plates start to touch at about 0.3 (.scratch/hi-hat/research/07).
constexpr double kClosed = 0.08;
constexpr double kHalfOpen = 0.33;

// To open the hat, the foot moves this much ahead of the stick.
constexpr double kFootLeadBeats = 0.05;

struct Score {
    static constexpr double kBeatsPerBar = 4.0;

    std::array<LoopEvent, 160> events{};
    std::size_t count = 0;

    constexpr void add(int bar, double beat, uint8_t note, double value, bool isPedal)
    {
        events[count++] = {(bar - 1) * kBeatsPerBar + (beat - 1.0), note, float(value), isPedal, true};
    }
    constexpr void strike(uint8_t note, int bar, double beat, double velocity) { add(bar, beat, note, velocity, false); }
    constexpr void pedal(int bar, double beat, double openness) { add(bar, beat, 0, openness, true); }
    constexpr void openHat(int bar, double beat, double velocity, double openness)
    {
        pedal(bar, beat - kFootLeadBeats, openness);
        strike(kHatOpen, bar, beat, velocity);
    }
    // The foot alone. A Model that follows the pedal hears how hard from how far it closes.
    constexpr void chick(int bar, double beat, double velocity)
    {
        pedal(bar, beat, kClosed);
        strike(kHatChick, bar, beat, velocity);
    }

    // In playing order. At one beat the foot comes before the stick, so a Strike meets the hat as the foot has left it.
    constexpr Score sorted() const
    {
        Score s = *this;
        const auto before = [](const LoopEvent& a, const LoopEvent& b) {
            return a.beatOffset < b.beatOffset || (a.beatOffset <= b.beatOffset && a.isCc4 && !b.isCc4);
        };
        for (std::size_t i = 1; i < s.count; ++i)
            for (std::size_t j = i; j > 0 && before(s.events[j], s.events[j - 1]); --j)
                std::swap(s.events[j], s.events[j - 1]);
        return s;
    }
    constexpr std::span<const LoopEvent> span() const { return {events.data(), count}; }
};

constexpr Score basicRock()
{
    Score s;
    s.pedal(1, 1, kClosed);
    for (int bar = 1; bar <= 4; ++bar) {
        const bool fill = bar == 4;
        s.strike(kKick, bar, 1, 0.88);
        s.strike(kKick, bar, 3, 0.82);
        if (bar % 2 == 0)
            s.strike(kKick, bar, 3.5, 0.70);
        s.strike(kSnare, bar, 2, 0.94);
        if (!fill)
            s.strike(kSnare, bar, 4, 0.95);
        for (int eighth = 0; eighth < (fill ? 4 : 8); ++eighth) {
            const double beat = 1 + 0.5 * eighth;
            if (bar == 1 && eighth == 0)
                s.strike(kCrash1, bar, beat, 1.0);
            else if (bar == 2 && eighth == 7)
                s.openHat(bar, beat, 0.60, 0.60);  // barks as bar 3 closes it
            else
                s.strike(kHatClosed, bar, beat, eighth % 2 == 0 ? 0.78 : 0.52);
        }
    }
    s.pedal(3, 1, kClosed);

    s.strike(kHighTom, 4, 3, 0.76);
    s.strike(kHighTom, 4, 3.25, 0.60);
    s.strike(kMidTom, 4, 3.5, 0.80);
    s.strike(kMidTom, 4, 3.75, 0.64);
    s.strike(kFloorTom, 4, 4, 0.86);
    s.strike(kFloorTom, 4, 4.25, 0.68);
    s.strike(kFloorTom, 4, 4.5, 0.90);
    s.strike(kFloorTom, 4, 4.75, 0.78);
    return s.sorted();
}

constexpr Score fourOnTheFloor()
{
    Score s;
    for (int bar = 1; bar <= 4; ++bar) {
        for (int beat = 1; beat <= 4; ++beat) {
            s.strike(kKick, bar, beat, beat % 2 == 1 ? 0.94 : 0.90);
            s.pedal(bar, beat, kClosed);  // barks on every beat
            if (bar == 1 && beat == 1)
                s.strike(kCrash2, bar, beat, 0.95);
            else
                s.strike(kHatClosed, bar, beat, 0.50);
            s.openHat(bar, beat + 0.5, beat % 2 == 1 ? 0.80 : 0.84, 0.70);
        }
        s.strike(kSnare, bar, 2, 0.95);
        s.strike(kRimshot, bar, 4, 0.97);
        if (bar >= 3) {  // the left hand, between the backbeats
            s.strike(kCowbell, bar, 1, 0.74);
            s.strike(kCowbell, bar, 1.75, 0.58);
            s.strike(kCowbell, bar, 2.5, 0.72);
            s.strike(kCowbell, bar, 3.5, 0.76);
        }
    }
    s.strike(kSnare, 4, 4.75, 0.60);  // the pickup into the crash
    return s.sorted();
}

constexpr Score jazzComping()
{
    constexpr double kFootUp = 0.55;
    Score s;
    s.pedal(1, 1, kFootUp);
    for (int bar = 1; bar <= 4; ++bar) {
        // Spang-a-lang, leaning on 2 and 4.
        s.strike(bar == 4 ? kRideBell : kRide, bar, 1, bar == 4 ? 0.66 : 0.58);
        s.strike(kRide, bar, 2, 0.70);
        s.strike(kRide, bar, 2.5, 0.46);
        s.strike(kRide, bar, 3, 0.60);
        s.strike(kRide, bar, 4, 0.72);
        s.strike(bar == 2 ? kRideBell : kRide, bar, 4.5, bar == 2 ? 0.62 : 0.48);
        for (int beat = 2; beat <= 4; beat += 2) {
            s.chick(bar, beat, beat == 2 ? 0.72 : 0.76);
            s.pedal(bar, beat + 0.6, kFootUp);  // once the chick has died away
        }
        // The feathered kick is felt more than heard.
        s.strike(kKick, bar, 1, 0.36);
        s.strike(kKick, bar, 2, 0.28);
        s.strike(kKick, bar, 3, 0.34);
        s.strike(kKick, bar, 4, 0.30);
    }
    // The left hand, talking to the ride.
    s.strike(kSnare, 1, 2.5, 0.36);
    s.strike(kCrossStick, 1, 4, 0.78);
    s.strike(kSnare, 2, 1.5, 0.40);
    s.strike(kSnare, 2, 4.5, 0.60);
    s.strike(kSnare, 3, 2.5, 0.47);
    s.strike(kCrossStick, 3, 4, 0.82);
    // The turnaround.
    s.strike(kSnare, 4, 2.5, 0.54);
    s.strike(kSnare, 4, 3, 0.40);
    s.strike(kHighTom, 4, 3.5, 0.48);
    s.strike(kMidTom, 4, 4, 0.46);
    s.strike(kSnare, 4, 4.5, 0.68);
    return s.sorted();
}

constexpr Score funkGroove()
{
    constexpr double kBarkOpen = 0.75;
    Score s;
    // Bar 1: 16ths on a closed hat, with a one-16th bark on the "and" of 3.
    s.pedal(1, 1, kClosed);
    s.strike(kHatClosed, 1, 1, 0.76);
    s.strike(kHatClosed, 1, 1.25, 0.36);
    s.strike(kCowbell, 1, 1.5, 0.64);
    s.strike(kHatClosed, 1, 1.75, 0.38);
    s.strike(kHatClosed, 1, 2, 0.66);
    s.strike(kHatClosed, 1, 2.25, 0.34);
    s.strike(kHatClosed, 1, 2.5, 0.58);
    s.strike(kHatClosed, 1, 2.75, 0.36);
    s.strike(kHatClosed, 1, 3, 0.74);
    s.strike(kHatClosed, 1, 3.25, 0.36);
    s.openHat(1, 3.5, 0.80, kBarkOpen);
    s.pedal(1, 3.75, kClosed);
    s.strike(kHatClosed, 1, 3.75, 0.42);
    s.strike(kHatClosed, 1, 4, 0.66);
    s.strike(kHatClosed, 1, 4.25, 0.34);
    s.strike(kHatClosed, 1, 4.5, 0.58);
    s.strike(kHatClosed, 1, 4.75, 0.38);
    // Bar 2: two beats of half-open slosh in 8ths, then tight 16ths and a longer bark into the top.
    s.pedal(2, 1 - kFootLeadBeats, kHalfOpen);
    s.strike(kHatOpen, 2, 1, 0.78);
    s.strike(kHatOpen, 2, 1.5, 0.58);
    s.strike(kHatOpen, 2, 2, 0.70);
    s.strike(kHatOpen, 2, 2.5, 0.56);
    s.pedal(2, 3, kClosed);
    s.strike(kHatClosed, 2, 3, 0.74);
    s.strike(kHatClosed, 2, 3.25, 0.36);
    s.strike(kCowbell, 2, 3.5, 0.68);
    s.strike(kHatClosed, 2, 3.75, 0.38);
    s.strike(kHatClosed, 2, 4, 0.66);
    s.strike(kHatClosed, 2, 4.25, 0.34);
    s.openHat(2, 4.5, 0.82, kBarkOpen);

    // The kick, in doubles.
    s.strike(kKick, 1, 1, 0.92);
    s.strike(kKick, 1, 2.75, 0.68);
    s.strike(kKick, 1, 3, 0.86);
    s.strike(kKick, 2, 1, 0.90);
    s.strike(kKick, 2, 1.25, 0.68);
    s.strike(kKick, 2, 2.75, 0.70);
    s.strike(kKick, 2, 3.5, 0.86);
    s.strike(kKick, 2, 3.75, 0.66);

    // The snare: backbeats, and ghost notes around them.
    for (int bar = 1; bar <= 2; ++bar) {
        s.strike(kSnare, bar, 2, 0.97);
        s.strike(kSnare, bar, 4, 0.97);
    }
    s.strike(kSnare, 1, 1.75, 0.32);
    s.strike(kSnare, 1, 2.25, 0.38);
    s.strike(kSnare, 1, 3.25, 0.34);
    s.strike(kSnare, 1, 4.25, 0.32);
    s.strike(kSnare, 1, 4.75, 0.40);
    s.strike(kSnare, 2, 1.75, 0.34);
    s.strike(kSnare, 2, 2.25, 0.36);
    s.strike(kSnare, 2, 3.25, 0.38);
    s.strike(kSnare, 2, 4.25, 0.34);
    return s.sorted();
}

constexpr Score kitAudition()
{
    // 16 sounds of two beats each: soft, medium and hard in 8ths, then half a beat of rest.
    constexpr std::array<double, 3> kLevels{0.30, 0.60, 0.95};
    Score s;
    s.pedal(1, 1, kClosed);
    const auto barOf = [](int sound) { return sound / 2 + 1; };
    const auto beatOf = [](int sound, std::size_t level) { return 1.0 + 2.0 * (sound % 2) + 0.5 * double(level); };
    const auto threeStrikes = [&](int sound, uint8_t note) {
        for (std::size_t i = 0; i < kLevels.size(); ++i)
            s.strike(note, barOf(sound), beatOf(sound, i), kLevels[i]);
    };

    constexpr std::array<uint8_t, 8> kFirst{kKick, kSnare, kRimshot, kCrossStick, kHighTom, kMidTom, kFloorTom, kHatClosed};
    for (std::size_t i = 0; i < kFirst.size(); ++i)
        threeStrikes(int(i), kFirst[i]);

    s.pedal(barOf(8), beatOf(8, 0) - kFootLeadBeats, kHalfOpen);
    threeStrikes(8, kHatOpen);
    s.pedal(barOf(9), beatOf(9, 0) - kFootLeadBeats, 1.0);
    threeStrikes(9, kHatOpen);
    for (std::size_t i = 0; i < kLevels.size(); ++i) {
        // Chicks: the harder, the further the foot comes down.
        s.pedal(barOf(10), beatOf(10, i) - 0.25, 0.4 + 0.6 * kLevels[i]);
        s.chick(barOf(10), beatOf(10, i), kLevels[i]);
    }
    for (std::size_t i = 0; i < kLevels.size(); ++i) {
        // Barks: open, and shut again a 16th later.
        s.openHat(barOf(11), beatOf(11, i), kLevels[i], 1.0);
        s.pedal(barOf(11), beatOf(11, i) + 0.25, kClosed);
    }

    constexpr std::array<uint8_t, 4> kLast{kCrash1, kRide, kRideBell, kCowbell};
    for (std::size_t i = 0; i < kLast.size(); ++i)
        threeStrikes(12 + int(i), kLast[i]);
    return s.sorted();
}

constexpr Score kBasicRock = basicRock();
constexpr Score kFourOnTheFloor = fourOnTheFloor();
constexpr Score kJazzComping = jazzComping();
constexpr Score kFunkGroove = funkGroove();
constexpr Score kKitAudition = kitAudition();

constexpr std::array<LoopPattern, std::size_t(kNumBuiltInLoopPatterns)> kPatterns{{
    {"basic_rock", "Basic Rock Beat", 110.0, 0.0, 0.5, 16.0, kBasicRock.span()},
    {"four_on_floor", "Four on the Floor", 124.0, 0.0, 0.5, 16.0, kFourOnTheFloor.span()},
    {"jazz_comping", "Jazz Comping", 142.0, 0.65, 0.5, 16.0, kJazzComping.span()},
    {"funk_groove", "Funk / Ghost-Note Groove", 98.0, 0.2, 0.25, 8.0, kFunkGroove.span()},
    {"kit_audition", "Kit Audition / Soundcheck", 100.0, 0.0, 0.5, 32.0, kKitAudition.span()},
}};

constexpr LoopPattern kSilence{"custom", "Custom", 120.0, 0.0, 0.5, 4.0, {}};

// Written so that a NaN fails.
constexpr bool isInRange(const LoopEvent& e, double lengthBeats)
{
    return e.beatOffset >= 0.0 && e.beatOffset < lengthBeats && e.velocity >= 0.0f && e.velocity <= 1.0f &&
           (e.isCc4 || e.midiNote <= 127);
}

constexpr bool isPlayable(const LoopPattern& p)
{
    for (std::size_t i = 0; i < p.events.size(); ++i)
        if (!isInRange(p.events[i], p.lengthBeats) || (i > 0 && p.events[i].beatOffset < p.events[i - 1].beatOffset))
            return false;
    return p.lengthBeats >= MidiLoopPlayer::kMinLoopBeats;
}
static_assert(isPlayable(kPatterns[0]) && isPlayable(kPatterns[1]) && isPlayable(kPatterns[2]) &&
              isPlayable(kPatterns[3]) && isPlayable(kPatterns[4]));

// Swing at 1 puts the second of the pair here: two thirds of the way, as in a triplet.
constexpr double kFullSwing = 2.0 / 3.0;

// See "Timing" in the header.
constexpr double kSampleTolerance = 1e-6;

} // namespace

std::span<const LoopPattern> builtInLoopPatterns() noexcept { return kPatterns; }

int findLoopPattern(std::string_view id) noexcept
{
    for (std::size_t i = 0; i < kPatterns.size(); ++i)
        if (id == kPatterns[i].id)
            return int(i);
    return -1;
}

// ---- The player ----------------------------------------------------------------------------------------------------------

struct MidiLoopPlayer::CustomPattern {
    std::vector<LoopEvent> events;
    double lengthBeats = 0.0;
    CustomPattern* next = nullptr;  // in retired_

    static void deleteAll(CustomPattern* list)
    {
        while (list != nullptr) {
            const std::unique_ptr<CustomPattern> first(list);
            list = first->next;
        }
    }
};

MidiLoopPlayer::MidiLoopPlayer()
    : bpm_(kPatterns[0].defaultBpm), swing_(kPatterns[0].defaultSwing), pattern_(kPatterns[0])
{
    startPattern(0, 0);
}

MidiLoopPlayer::~MidiLoopPlayer()
{
    delete custom_;
    delete pending_.load(std::memory_order_acquire);
    CustomPattern::deleteAll(retired_.load(std::memory_order_acquire));
}

void MidiLoopPlayer::prepare(double sampleRate)
{
    framesPerMinute_ = std::isfinite(sampleRate) && sampleRate > 0.0 ? 60.0 * sampleRate : 0.0;
    reset();
    pedalSent_ = 0.0f;
    dropped_.store(0, std::memory_order_relaxed);
}

void MidiLoopPlayer::reset() noexcept
{
    pedalWanted_ = 0.0f;
    startPattern(requestedPattern_, 0);
}

void MidiLoopPlayer::setPlaying(bool playing) noexcept
{
    if (playing == playing_)
        return;
    playing_ = playing;
    reset();
}

void MidiLoopPlayer::setPattern(int patternIndex) noexcept
{
    if (patternIndex >= 0 && patternIndex <= kCustomLoopPattern)
        requestedPattern_ = patternIndex;  // generateBlock() sees the difference
}

void MidiLoopPlayer::setBpm(double bpm) noexcept
{
    if (!std::isfinite(bpm))
        return;
    bpm = std::clamp(bpm, kMinBpm, kMaxBpm);
    if (bpm == bpm_)
        return;
    if (framesSinceAnchor_ != 0) {
        anchorBeat_ = currentBeat();
        framesSinceAnchor_ = 0;
    }
    bpm_ = bpm;
}

void MidiLoopPlayer::setSwing(double swing) noexcept
{
    if (std::isfinite(swing))
        swing_ = std::clamp(swing, 0.0, 1.0);
}

int MidiLoopPlayer::generateBlock(int numSamples, std::span<LoopOutEvent> out) noexcept
{
    if (numSamples <= 0 || framesPerMinute_ <= 0.0)
        return 0;

    std::size_t count = 0;
    const auto send = [&](double offset, const LoopEvent& e) {
        const bool fits = count < out.size();
        if (fits)
            out[count++] = {int(std::max(offset, 0.0)), e.isCc4 ? uint8_t(0) : e.midiNote, e.velocity, e.isCc4};
        else
            dropped_.fetch_add(1, std::memory_order_relaxed);
        if (e.isCc4) {
            pedalWanted_ = e.velocity;
            if (fits)
                pedalSent_ = e.velocity;
        }
    };
    const auto sendPedal = [&](double offset, float openness) { send(offset, {0.0, 0, openness, true, false}); };

    // A pedal value that is owed: the loop stopped or restarted with the hat open, or the last block had no room.
    if (pedalSent_ != pedalWanted_ && !out.empty())
        sendPedal(0.0, pedalWanted_);
    if (!playing_)
        return int(count);

    const bool changeWanted =
        requestedPattern_ != activePattern_ ||
        (activePattern_ == kCustomLoopPattern && pending_.load(std::memory_order_relaxed) != nullptr);
    if (changeWanted && !changeScheduled_) {
        changeBeat_ = std::floor(currentBeat());
        if (offsetOf(changeBeat_) < 0.0)
            changeBeat_ += 1.0;
    }
    changeScheduled_ = changeWanted;

    for (;;) {
        Cursor* next = &swungCursor_;
        double beat = beatOf(swungCursor_);
        const double straightBeat = beatOf(straightCursor_);
        const bool straightFirst = straightBeat < beat ||
                                   (straightBeat == beat && std::tie(straightCursor_.loop, straightCursor_.index) <
                                                                std::tie(swungCursor_.loop, swungCursor_.index));
        if (straightFirst) {
            next = &straightCursor_;
            beat = straightBeat;
        }
        if (changeScheduled_ && !(beat < changeBeat_)) {
            const double offset = offsetOf(changeBeat_);
            if (offset >= numSamples)
                break;
            if (pedalWanted_ != 0.0f)
                sendPedal(offset, 0.0f);
            startPattern(requestedPattern_, int(std::max(offset, 0.0)));
            continue;
        }
        const double offset = offsetOf(beat);
        if (!(offset < numSamples))
            break;
        send(offset, pattern_.events[next->index]);
        advance(*next);
    }
    framesSinceAnchor_ += numSamples;
    return int(count);
}

bool MidiLoopPlayer::loadCustomEvents(std::span<const LoopEvent> events, double lengthBeats)
{
    if (!std::isfinite(lengthBeats) || lengthBeats < kMinLoopBeats ||
        !std::all_of(events.begin(), events.end(), [&](const LoopEvent& e) { return isInRange(e, lengthBeats); }))
        return false;

    auto loaded = std::make_unique<CustomPattern>();
    loaded->events.assign(events.begin(), events.end());
    loaded->lengthBeats = lengthBeats;
    std::stable_sort(loaded->events.begin(), loaded->events.end(),
                     [](const LoopEvent& a, const LoopEvent& b) { return a.beatOffset < b.beatOffset; });

    // One that was still waiting never reached the audio thread, so it can go at once.
    delete pending_.exchange(loaded.release(), std::memory_order_acq_rel);
    CustomPattern::deleteAll(retired_.exchange(nullptr, std::memory_order_acquire));
    return true;
}

// Makes the pattern the active one, with its beat 0 at `sampleOffset` in the current block.
void MidiLoopPlayer::startPattern(int patternIndex, int sampleOffset) noexcept
{
    if (patternIndex == kCustomLoopPattern) {
        if (CustomPattern* fresh = pending_.exchange(nullptr, std::memory_order_acquire)) {
            if (custom_ != nullptr) {
                // The loading thread only ever takes the whole list, so this retries only if it just has.
                CustomPattern* rest = retired_.load(std::memory_order_relaxed);
                do {
                    custom_->next = rest;
                } while (!retired_.compare_exchange_weak(rest, custom_, std::memory_order_release,
                                                         std::memory_order_relaxed));
            }
            custom_ = fresh;
        }
        pattern_ = kSilence;
        if (custom_ != nullptr) {
            pattern_.lengthBeats = custom_->lengthBeats;
            pattern_.events = custom_->events;
        }
    } else {
        pattern_ = kPatterns[std::size_t(patternIndex)];
    }
    activePattern_ = patternIndex;
    changeScheduled_ = false;
    anchorBeat_ = 0.0;
    framesSinceAnchor_ = -sampleOffset;
    swungCursor_.swingable = true;
    straightCursor_.swingable = false;
    rewind(swungCursor_);
    rewind(straightCursor_);
}

void MidiLoopPlayer::rewind(Cursor& cursor) const noexcept
{
    const auto first = std::find_if(pattern_.events.begin(), pattern_.events.end(),
                                    [&](const LoopEvent& e) { return e.swingable == cursor.swingable; });
    cursor.empty = first == pattern_.events.end();
    cursor.loop = 0;
    cursor.index = std::size_t(first - pattern_.events.begin());
}

void MidiLoopPlayer::advance(Cursor& cursor) const noexcept
{
    do {
        if (++cursor.index == pattern_.events.size()) {
            cursor.index = 0;
            ++cursor.loop;
        }
    } while (pattern_.events[cursor.index].swingable != cursor.swingable);
}

double MidiLoopPlayer::beatOf(const Cursor& cursor) const noexcept
{
    if (cursor.empty)
        return HUGE_VAL;
    const LoopEvent& e = pattern_.events[cursor.index];
    return double(cursor.loop) * pattern_.lengthBeats + (e.swingable ? swung(e.beatOffset) : e.beatOffset);
}

// Stretches the first half of each pair of swing units and squeezes the second. The identity, exactly, at swing 0.
double MidiLoopPlayer::swung(double beatOffset) const noexcept
{
    const double pair = 2.0 * pattern_.swingUnitBeats;
    const double pairStart = std::floor(beatOffset / pair) * pair;
    const double x = (beatOffset - pairStart) / pair;
    const double middle = 0.5 + swing_ * (kFullSwing - 0.5);
    const double y = x < 0.5 ? x * (2.0 * middle) : middle + (x - 0.5) * (2.0 * (1.0 - middle));
    // A custom length may cut the last pair short; its notes still belong to this loop.
    return std::min(pairStart + y * pair, pattern_.lengthBeats);
}

// Multiplying first makes the quotient exact wherever the true position is a whole sample and the beat a binary fraction.
double MidiLoopPlayer::offsetOf(double beat) const noexcept
{
    return std::floor((beat - anchorBeat_) * framesPerMinute_ / bpm_ + kSampleTolerance) - double(framesSinceAnchor_);
}

double MidiLoopPlayer::currentBeat() const noexcept
{
    return anchorBeat_ + double(framesSinceAnchor_) * bpm_ / framesPerMinute_;
}

} // namespace drum
