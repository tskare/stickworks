#pragma once

// Sample-accurate drum loop player (zero JUCE; shared by Standalone and offline tools).
// Outputs raw GM note + hi-hat pedal events for host routing. Call generateBlock() every block even when stopped
// so stopping an open-hat loop emits a closing pedal event on the next block.
//
// Timing: beat b after the tempo anchor lands at floor(b * 60 * sampleRate / bpm + 1e-6), so timing is
// block-size-invariant and drift-free. Pattern changes while playing take effect on the next whole beat.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace drum {

// One event of a pattern: a note, or a move of the hi-hat's pedal.
struct LoopEvent {
    double beatOffset = 0.0;  // in quarter-note beats, in [0, lengthBeats)
    uint8_t midiNote = 36;    // a General MIDI drum note; unused for a pedal move
    float velocity = 0.8f;    // [0, 1]; for a pedal move its openness: 0 = closed, 1 = wide open
    bool isCc4 = false;       // true: a pedal move
    bool swingable = true;    // false: stays put whatever the swing, as a triplet should
};

struct LoopPattern {
    const char* id;  // CLI-safe
    const char* displayName;
    double defaultBpm;
    double defaultSwing;     // see MidiLoopPlayer::setSwing()
    double swingUnitBeats;   // the note that swings: 0.5 = 8ths, 0.25 = 16ths
    double lengthBeats;
    std::span<const LoopEvent> events;  // sorted by beatOffset; those at one beat play in this order
};

struct LoopOutEvent {
    int sampleOffset = 0;    // in [0, numSamples) of the generateBlock() call that returned it
    uint8_t midiNote = 0;    // 0 for a pedal move
    float velocity = 0.0f;   // for a pedal move its openness: 0 = closed, 1 = wide open (a MIDI CC4 runs the other way)
    bool isCc4 = false;
};

inline constexpr int kNumBuiltInLoopPatterns = 5;
inline constexpr int kCustomLoopPattern = kNumBuiltInLoopPatterns;  // setPattern()'s index for loadCustomEvents()

// Fixed order (hosts persist pattern index). Each pattern emits explicit CC4 pedal events.
std::span<const LoopPattern> builtInLoopPatterns() noexcept;

int findLoopPattern(std::string_view id) noexcept;

// Threading: loadCustomEvents() and droppedEvents() are thread-safe off the audio thread; prepare() runs while stopped;
// all other methods are audio-thread-only (allocation- and lock-free).
class MidiLoopPlayer {
public:
    static constexpr double kMinBpm = 40.0;
    static constexpr double kMaxBpm = 240.0;
    static constexpr double kMinLoopBeats = 0.25;  // the shortest custom pattern

    MidiLoopPlayer();  // stopped, on pattern 0 at its own tempo and swing
    ~MidiLoopPlayer();
    MidiLoopPlayer(const MidiLoopPlayer&) = delete;
    MidiLoopPlayer& operator=(const MidiLoopPlayer&) = delete;

    // Back to beat 0 with the hat closed and no drops counted. Keeps the settings, and goes on playing if it was. Until
    // the first prepare() the player is silent.
    void prepare(double sampleRate);

    // Back to beat 0 from the next block, playing or not.
    void reset() noexcept;

    void setPlaying(bool playing) noexcept;

    // 0 .. kNumBuiltInLoopPatterns - 1, or kCustomLoopPattern (silent until something is loaded). Ignores others.
    void setPattern(int patternIndex) noexcept;

    void setBpm(double bpm) noexcept;  // clamped to [kMinBpm, kMaxBpm]

    // [0, 1]: where the second of two 8ths (or 16ths, by the pattern's swing unit) falls, from halfway through the pair
    // (0, straight) to two thirds (1, triplet swing). The rest of the pair stretches with it, so notes keep their order,
    // and the first of the pair never moves.
    void setSwing(double swing) noexcept;

    // Writes the events of the next numSamples samples to `out`, sorted by sampleOffset, and returns how many. Any
    // block size, a different one each time, longer than the whole loop too.
    int generateBlock(int numSamples, std::span<LoopOutEvent> out) noexcept;

    // Replaces the custom pattern, for instance with a MIDI file's notes. Copies `events`, in any order; those at one
    // beat play in the order given. Its 8ths swing. If the custom pattern is playing, the new one starts at the next
    // beat. False, changing nothing, if the length is under kMinLoopBeats or not finite, or an event is out of range.
    // Allocates, and frees the patterns the audio thread has finished with.
    [[nodiscard]] bool loadCustomEvents(std::span<const LoopEvent> events, double lengthBeats);

    // Events lost because `out` was full, since prepare().
    std::uint32_t droppedEvents() const noexcept { return dropped_.load(std::memory_order_relaxed); }

private:
    struct CustomPattern;

    // The next event to play among the pattern's swingable events, or among its others. Swing keeps the order within
    // each of the two, but not between them, so each has a cursor. Cursors only move forward, one event at a time:
    // that is what makes every event play exactly once, whatever happens to the tempo and the swing.
    struct Cursor {
        bool swingable = false;
        bool empty = true;  // the pattern has no such event
        std::int64_t loop = 0;
        std::size_t index = 0;
    };

    void startPattern(int patternIndex, int sampleOffset) noexcept;
    void rewind(Cursor& cursor) const noexcept;
    void advance(Cursor& cursor) const noexcept;
    double beatOf(const Cursor& cursor) const noexcept;  // from the pattern's start, loops and swing included
    double swung(double beatOffset) const noexcept;
    double offsetOf(double beat) const noexcept;  // whole samples from the block's start; negative if passed
    double currentBeat() const noexcept;

    double framesPerMinute_ = 0.0;  // 0: not prepared
    double bpm_ = 0.0;
    double swing_ = 0.0;
    bool playing_ = false;
    int requestedPattern_ = 0;

    int activePattern_ = 0;
    LoopPattern pattern_;  // the active one
    Cursor swungCursor_;
    Cursor straightCursor_;
    double anchorBeat_ = 0.0;
    std::int64_t framesSinceAnchor_ = 0;  // at the block's start
    bool changeScheduled_ = false;
    double changeBeat_ = 0.0;

    float pedalWanted_ = 0.0f;  // where the loop has put the pedal
    float pedalSent_ = 0.0f;    // the last value that reached the host

    // Custom patterns pass from the loading thread through pending_ to custom_, which is the audio thread's own, and
    // back through the list retired_, which only the loading thread frees.
    std::atomic<CustomPattern*> pending_{nullptr};
    std::atomic<CustomPattern*> retired_{nullptr};
    CustomPattern* custom_ = nullptr;

    std::atomic<std::uint32_t> dropped_{0};

    static_assert(std::atomic<CustomPattern*>::is_always_lock_free && std::atomic<std::uint32_t>::is_always_lock_free);
};

} // namespace drum
