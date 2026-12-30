#pragma once

// Main JUCE AudioProcessor hosting the 25-slot kit (delegates synthesis/mixing to drum::KitMixer).
// Supports Step 2 worker-thread dispatch (default in Standalone) and Step 1 synchronous dispatch (forced in AU/VST3).
// Audio-thread handoffs are lock-free: UI events via AbstractFifo, Model swaps via atomic pointers + sequence locks,
// and output safety via NaN/Inf sanitizer + soft limiter.
//
// Hi-hat pedal precedence: last move between the hatPedal parameter and MIDI CC4 wins (neither overwrites the other);
// an active loop temporarily owns the pedal until it stops; before any user move (or after removeHatPedal()),
// no pedal is attached so notes 42/44/46 control hat state directly.

#include "BlockDispatcher.h"
#include "DrumModel.h"
#include "KitLayout.h"
#include "KitMixer.h"
#include "MidiLoopPlayer.h"
#include "ModelRegistry.h"

#include <juce_audio_processors/juce_audio_processors.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct KitPreset;  // KitPresets.h
struct KitSetup;   // KitFile.h

class StickworksProcessor final : public juce::AudioProcessor, private juce::Timer {
public:
    // ---- Parameter ids -----------------------------------------------------------------------------------------------
    static constexpr const char* kMasterGainId = "masterGain";
    static constexpr const char* kVelocityId = "strikeVelocity";
    static constexpr const char* kHatPedalId = "hatPedal";  // 0 = closed, 1 = open
    static constexpr const char* kOverheadLevelId = "overheadLevel";
    static constexpr const char* kRoomLevelId = "roomLevel";
    static constexpr const char* kRoomSizeId = "roomSize";
    static constexpr const char* kBusCompAmountId = "busCompAmount";
    static constexpr const char* kDryBypassId = "dryBypass";
    static constexpr const char* kSympatheticBleedId = "sympatheticBleed";
    static constexpr const char* kLoopPlayingId = "loopPlaying";
    static constexpr const char* kLoopPatternId = "loopPattern";  // MidiLoopPlayer's index; the last is the custom one
    static constexpr const char* kLoopBpmId = "loopBpm";
    static constexpr const char* kLoopSwingId = "loopSwing";
    // A slot's own: slotParamId(11, "gain") is "cym_0_gain". The suffixes are gain, pan, tune, decay, mute, solo and
    // mod0 .. mod7. Empty for a slot that doesn't exist.
    static juce::String slotParamId(int slotIndex, const char* suffix);
    static juce::String slotModId(int slotIndex, int mod) { return slotParamId(slotIndex, "mod") + juce::String(mod); }

    StickworksProcessor();
    ~StickworksProcessor() override;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    void audioWorkgroupContextChanged(const juce::AudioWorkgroup& workgroup) override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    using AudioProcessor::processBlock;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Stickworks"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 10.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    // The parameters, each slot's Model and MIDI note, and the dispatch. Both on the message thread.
    void getStateInformation(juce::MemoryBlock&) override;
    void setStateInformation(const void*, int) override;

    juce::AudioProcessorValueTreeState& parameters() { return parameters_; }

    // ---- The slots' Models: message thread only ----------------------------------------------------------------------
    // Builds the Model called `modelId` (ModelRegistry) here, off the audio thread, and gives it to the slot. The
    // render caller takes it over at the first block that starts after this. "none" or "" empties the slot. False on
    // failure, with the reason in modelError(slotIndex); the slot then keeps the Model it has.
    // With resetModsToDefaults, the slot's mod parameters go to the new Model's defaults, together with the swap: no
    // Model ever plays modifiers that were set for another.
    bool selectModel(int slotIndex, std::string_view modelId, bool resetModsToDefaults = true);
    // The same with a Model built elsewhere (null empties the slot). `modelId` is what the slot is shown and saved as:
    // an id in the registry, or "none".
    bool installModel(int slotIndex, std::string_view modelId, std::unique_ptr<drum::DrumModel> model,
                      bool resetModsToDefaults = true);

    // "Reload TOML" (src/DrumDataReload.cpp): the slot's Model again, built from its drum.toml and CSVs as they are on
    // disk now. Modifiers at their default go to the new default; the others stay. False on a mistake in the files,
    // with the reason in modelError(); the slot then plays on, and nothing else changes.
    bool reloadSlotDrumData(int slotIndex);
    // The folder those files are in: under $STICKWORKS_ASSETS_DIR, or else the source tree this was built from. Empty for a
    // Model that has none.
    std::string drumDataFolder(int slotIndex) const;
    // "drum.toml read at 14:03:22", or empty while the slot plays the Drum data compiled into the app.
    const std::string& drumDataNote(int slotIndex) const;

    // The Model the slot was last given, which the UI should show: it is playing, or about to. A slot left empty
    // because this build lacks the Model of a loaded state keeps that id, so that saving again doesn't lose it.
    std::string_view requestedModelId(int slotIndex) const;
    // Why the slot's last selectModel() or reload, or its part of the last loaded state, failed. Empty if it didn't.
    const std::string& modelError(int slotIndex) const;
    // The requested Model's modifiers: spec i describes the parameter slotModId(slotIndex, i). A copy of the
    // processor's own, valid until the slot's next Model.
    std::span<const drum::ParamSpec> activeParamSpecs(int slotIndex) const;
    // Changes whenever the slot gets another Model, by the UI or by a loaded state: time to read the specs again.
    std::uint32_t modelRevision(int slotIndex) const;

    // ---- Whole kits: message thread only (PluginProcessorKits.cpp) -----------------------------------------------------
    // A whole kit goes in at one block's start, its Models and all its parameters together: no block plays some of the
    // old kit and some of the new one. A slot whose Model stays keeps it, and what is ringing in it. None of these
    // starts or stops the loop, or changes the dispatch.
    //
    // Puts in a built-in kit (KitPresets.h, which says what a preset sets and what it leaves alone). False if there is no
    // such preset. A Model that this build lacks leaves its slot empty, with the reason in modelError().
    bool loadKitPreset(int presetIndex);
    void loadKitPreset(const KitPreset& preset);
    // A .drumkit file (KitFile.h) has every slot's Model and MIDI note and every parameter but "loopPlaying". False, with
    // the reason in `error`, if it can't be written or read. A file that can't be read has then changed nothing, and an
    // older one that can't be replaced is still there.
    bool saveKitToFile(const juce::File& file, juce::String& error);
    bool loadKitFromFile(const juce::File& file, juce::String& error);
    // The preset that was loaded last, or the file (with its extension) that was loaded or saved last. Empty if a state
    // has been loaded since.
    const juce::String& kitName() const { return kitName_; }
    // Whether a slot or the mix bus has changed since.
    bool kitEdited() const;

    // ---- MIDI Learn: message thread only -----------------------------------------------------------------------------
    // The next MIDI note-on becomes this slot's MIDI note, as with setSlotMidiNote(), and Strikes it at once. (Only a
    // played one: the loop's notes teach nothing.) One slot learns at a time: starting on another gives up the first.
    void startMidiLearn(int slotIndex);
    void cancelMidiLearn();
    int midiLearnSlot() const;  // the slot that is learning, or -1
    // Gives the slot the note that the audio thread has caught, if it has. The timer calls it, and the window's.
    void applyLearnedNote();
    struct LearnedNote {
        int slotIndex = -1;  // -1: none has been learned yet
        int midiNote = -1;
        int takenFrom = -1;  // the slot that the note played before, or -1
        int count = 0;       // how many have been learned, this one included
    };
    const LearnedNote& lastLearnedNote() const { return lastLearned_; }

    // ---- Playing: message thread only --------------------------------------------------------------------------------
    // Queues an event for the slot, at sample 0 of the next block. Lock-free. False if there is no such slot, or if the
    // FIFO is full (counted in Status::droppedEvents).
    bool pushUiEvent(int slotIndex, drum::ModelEvent event);
    // The velocity for the UI's own Strikes (MIDI Strikes have their notes').
    float strikeButtonVelocity() const;
    // Moves the pedal to `openness`, and the "hatPedal" parameter with it. Use this for a pedal slider, rather than
    // the parameter alone: that wouldn't notice being set to the value it already has after a CC4 moved the pedal away.
    void setHatPedal(float openness);
    // Takes the user's pedal away again, and puts the "hatPedal" parameter back to its default: from here the notes
    // alone say how the hi-hat stands. A loop that has the pedal keeps it until it stops.
    void removeHatPedal();

    // The user's pick of a loop: the pattern, with its own tempo and swing. Use this for a pattern menu, rather than the
    // parameter alone, which leaves the tempo and swing as they are (as a loaded state and automation must). The custom
    // pattern has no tempo of its own, so it keeps the last one. "loopPlaying" starts and stops the loop.
    void pickLoopPattern(int patternIndex);
    // Fills the custom pattern, for instance from a MIDI file (MidiLoopPlayer::loadCustomEvents()). Not saved.
    bool loadCustomLoop(std::span<const drum::LoopEvent> events, double lengthBeats, const juce::String& name = "unnamed")
    {
        if (!loopPlayer_.loadCustomEvents(events, lengthBeats))
            return false;
        customLoopName_ = name;
        return true;
    }
    // What the custom pattern was loaded as; empty while there is none, and picking it plays nothing.
    const juce::String& customLoopName() const { return customLoopName_; }

    // The MIDI note that plays a slot, or -1 if none does. Setting one makes it play what the slot's main General MIDI
    // note (KitSlotDef::defaultMidiNote) did, instead of that note, and takes it from any other slot. The slot's other
    // General MIDI notes, such as the snare's rimshot, stay. -1 goes back to the default.
    // Another slot that had chosen the same note goes back to its default. One whose default it is keeps it as
    // slotMidiNote(), but midiNoteSlot() says who plays it. Loops go by the same notes.
    void setSlotMidiNote(int slotIndex, int midiNote);
    int slotMidiNote(int slotIndex) const;
    int midiNoteSlot(int midiNote) const;  // the slot that this note plays, or -1

    // ---- Dispatch (PROJECT_SPEC.md §3 rule 2): saved with the state --------------------------------------------------
    struct Dispatch {
        int step = 2;           // 1: on the audio thread; 2: on the worker, `latencyBlocks` later
        int latencyBlocks = 2;  // K, 1-4; Step 2 only
        bool operator==(const Dispatch&) const = default;
    };
    // Requests a dispatch, which the next prepareToPlay() applies.
    // An AU or VST3 always runs Step 1, whatever is requested. Step 2 needs what only the Standalone's own device gives:
    // blocks that all have prepareToPlay()'s size (hosts split theirs at loop points and automation) and that come in
    // real time (a bounce doesn't wait for the worker). Either would cost silent blocks. So a plug-in adds no latency,
    // and reports 0. Step 2's, here, goes to setLatencySamples() in prepareToPlay().
    void setDispatch(Dispatch dispatch);
    // Whether this runs in somebody else's host. (In dispatch_test it doesn't: that counts as the Standalone.)
    bool isPlugIn() const { return wrapperType != wrapperType_Standalone && wrapperType != wrapperType_Undefined; }
    Dispatch requestedDispatch() const;
    // True while the audio device runs with another dispatch than the one requested: the host has to restart it.
    bool dispatchNeedsRestart() const;

    // The GPU keep-busy filler (ModelRegistry::setKeepBusyEnabled()): off at every launch, and not saved. False if it
    // couldn't start, with the reason in *errorOut; it is off then. Message thread only.
    bool setKeepBusy(bool on, std::string* errorOut = nullptr);
    bool keepBusy() const { return keepBusy_; }

    // ---- For the UI to show: any thread --------------------------------------------------------------------------------
    // The Model the slot is playing: "none" while it is empty, or until its first Model has been taken over.
    std::string_view activeModelId(int slotIndex) const;
    // The slot's meter (KitMixer::slotPeak()): linear, after gain, mute and solo and before the master gain.
    float slotPeak(int slotIndex) const { return mixer_.slotPeak(slotIndex); }
    float masterPeakLeft() const { return masterPeakL_.load(std::memory_order_relaxed); }
    float masterPeakRight() const { return masterPeakR_.load(std::memory_order_relaxed); }
    std::uint32_t midiActivityCount() const { return midiActivityCount_.load(std::memory_order_relaxed); }
    // Where the hi-hat's pedal is, whoever moved it: 0 = closed, 1 = open, negative while there is no pedal.
    float hatPedalPosition() const { return pedalPosition_.load(std::memory_order_relaxed); }

    struct Status {
        double sampleRate = 0.0;
        int blockSize = 0;
        uint64_t sanitized = 0;       // samples replaced because they were NaN/Inf, in a slot or in an output channel
        uint64_t limited = 0;         // samples the soft limiter touched, counted per channel
        uint64_t droppedEvents = 0;   // UI FIFO full, or too many events in one block, the loop's included
        Dispatch dispatch;            // the one running
        std::string dispatchError;    // why Step 1 is running although Step 2 was requested; empty otherwise
        bool inWorkgroup = false;     // Step 2: the worker has joined the audio device's workgroup
        uint64_t lateBlocks = 0;      // Step 2: blocks that weren't ready in time (silenced)
        uint64_t droppedRequests = 0; // Step 2: blocks never requested, the worker being too far behind
        // Callbacks of a size the dispatch can't play (silenced): in Step 1 longer than prepareToPlay's block size,
        // in Step 2 any other size.
        uint64_t sizeMismatches = 0;
        uint64_t failedGpuBlocks = 0;  // blocks in which the GPU failed, and the slots it renders were silent
    };
    Status status() const;

    // ---- For dispatch_test ---------------------------------------------------------------------------------------------
    const BlockDispatcher& dispatcher() const { return dispatcher_; }
    // Deletes the Models that swaps have retired. The timer calls it; message thread only.
    void deleteRetiredModels();

    // A MIDI CC4's pedal position. An e-drum's hi-hat controller sends 0 with the foot up (open) and 127 with it down.
    static constexpr float opennessFromCc4(int value) noexcept
    {
        return 1.0f - float(std::clamp(value, 0, 127)) / 127.0f;
    }
    // The same from CC4 with its fine half, CC36: 0 = open, 16383 = closed.
    static constexpr float opennessFromCc4(int value, int fine) noexcept
    {
        return 1.0f - float(std::clamp(value, 0, 127) * 128 + std::clamp(fine, 0, 127)) / 16383.0f;
    }

private:
    static constexpr std::size_t kSlots = std::size_t(drum::kTotalKitSlots);
    static constexpr int kUiFifoCapacity = 64;
    // The same in both steps, so that both drop the same events.
    static constexpr std::size_t kMaxEventsPerBlock = BlockDispatcher::kMaxEvents;
    static constexpr float kNoPedal = -1.0f;

    // What a slot plays: a Model, or nothing (an empty slot has one of these too, without a Model).
    struct SlotModel {
        std::unique_ptr<drum::DrumModel> model;
        drum::SympatheticInput* sympathetic = nullptr;  // the same Model, if it is one
        int registryIndex = -1;
        std::uint32_t generation = 0;                 // the slot's generation from the moment this was published
        std::array<float, drum::kMaxModelMods> mods{};  // the last ones set for this Model; the render caller's
        SlotModel* nextRetired = nullptr;
        double preparedRate = 0.0;                    // what changeKit() has prepared it for already, if it has
        int preparedBlock = 0;
    };

    struct Slot {
        // The parameters' values.
        std::atomic<float>* gain = nullptr;
        std::atomic<float>* pan = nullptr;
        std::atomic<float>* tune = nullptr;
        std::atomic<float>* decay = nullptr;
        std::atomic<float>* mute = nullptr;
        std::atomic<float>* solo = nullptr;
        std::array<std::atomic<float>*, drum::kMaxModelMods> mods{};

        // Model handoff (§3 rule 5). The message thread publishes into `pending`; the render caller moves it into
        // `active` at a block boundary, and the old one onto retired_, which the message thread's timer empties.
        std::atomic<SlotModel*> active{nullptr};
        std::atomic<SlotModel*> pending{nullptr};
        // A sequence lock over the mod parameters (H.-J. Boehm, MSPC 2012; docs/BIBLIOGRAPHY.md): odd while the
        // message thread changes them along with the Model. The audio thread never waits for it: a Model just doesn't
        // take modifiers that weren't read under its own generation (takeSnapshot(), renderKitBlock()).
        std::atomic<std::uint32_t> generation{0};
        std::atomic<int> activeIndex{-1};     // the playing Model's index in ModelRegistry::list(); -1: none
        std::atomic<bool> populated{false};   // whether the requested Model is one, rather than none

        // Message thread.
        std::string requestedId{drum::ModelRegistry::kEmptyId};
        std::string error;
        std::string reloadError;  // apart, because the Model is the requested one all the same
        std::string drumDataNote;
        std::array<drum::ParamSpec, drum::kMaxModelMods> specs{};
        std::size_t specCount = 0;
        int midiNote = -1;  // the user's choice; -1: the default

        bool chokeHeld = false;  // audio thread: a hand is on the pad, and its Choke has been sent
    };

    void timerCallback() override
    {
        deleteRetiredModels();
        applyLearnedNote();
    }

    // ---- Message thread
    Slot* slotAt(int slotIndex);
    const Slot* slotAt(int slotIndex) const;
    void setParameterValue(const juce::String& id, float value);  // in the parameter's own units
    std::unique_ptr<SlotModel> makeSlotModel(Slot& slot, std::string_view modelId,
                                             std::unique_ptr<drum::DrumModel> model);
    // Every publish() comes after a beginSwap() of the same slot; the mod parameters may change in between.
    void beginSwap(Slot& slot);
    void publish(Slot& slot, std::unique_ptr<SlotModel> next);
    void setModsToDefaults(int slotIndex);
    void loadLegacyState(const juce::XmlElement& xml);
    static void forgetMixBus(juce::XmlElement& state);
    static void forgetTomWires(juce::XmlElement& state, const std::array<std::string, kSlots>& modelIds);
    void rebuildNoteMap();
    // Puts a whole kit in: these Models by id, `setParameters` for the parameters, and these MIDI notes if there are any.
    void changeKit(const std::array<std::string, kSlots>& modelIds, const std::array<int, kSlots>* midiNotes,
                   const std::function<void()>& setParameters);
    void setValues(const std::map<juce::String, float>& values);  // by id, in the parameters' own units
    KitSetup currentKit() const;
    void rememberKit(const juce::String& name);
    std::vector<float> kitValues() const;  // what kitEdited() compares

    // ---- The render caller: the audio thread in Step 1, the worker in Step 2
    // The only place where slots are rendered and mixed. Adopts new Models first.
    void renderKitBlock(float* outL, float* outR, int numSamples, std::span<const drum::KitEvent> events,
                        const drum::KitBlockSnapshot& snapshot);
    void retire(SlotModel* model) noexcept;

    // ---- Audio thread
    bool learnNote(int sampleOffset, juce::uint8 midiNote, float velocity) noexcept;
    // Every event of a block goes through these, whatever its source.
    void routeNote(int sampleOffset, juce::uint8 midiNote, float velocity) noexcept;
    void routePedal(int sampleOffset, float openness) noexcept;  // kNoPedal too
    void moveUserPedal(int sampleOffset, float openness) noexcept;
    void readPedalParameter() noexcept;
    void playLoop(int numSamples) noexcept;
    void routePressure(int slotIndex, int sampleOffset, int pressure) noexcept;
    void routeMidi(int sampleOffset, const juce::uint8* data, int numBytes) noexcept;
    bool addEvent(int slotIndex, const drum::ModelEvent& event) noexcept;  // false, and counted, if there is no room
    void sortEvents() noexcept;
    void takeSnapshot() noexcept;
    void playMix(juce::AudioBuffer<float>& buffer, int numSamples);
    void updateMasterPeaks(float left, float right, int numSamples) noexcept;

    juce::AudioProcessorValueTreeState parameters_;
    std::array<Slot, kSlots> slots_;
    std::atomic<float>* masterGain_ = nullptr;
    std::atomic<float>* velocity_ = nullptr;
    std::atomic<float>* hatPedal_ = nullptr;
    std::atomic<float>* overheadLevel_ = nullptr;
    std::atomic<float>* roomLevel_ = nullptr;
    std::atomic<float>* roomSize_ = nullptr;
    std::atomic<float>* busCompAmount_ = nullptr;
    std::atomic<float>* dryBypass_ = nullptr;
    std::atomic<float>* sympatheticBleed_ = nullptr;
    std::atomic<float>* loopPlaying_ = nullptr;
    std::atomic<float>* loopPattern_ = nullptr;
    std::atomic<float>* loopBpm_ = nullptr;
    std::atomic<float>* loopSwing_ = nullptr;

    // Models the render caller has replaced, for the message thread to delete: a list linked by nextRetired.
    std::atomic<SlotModel*> retired_{nullptr};

    // UI events, message thread to audio thread.
    juce::AbstractFifo uiFifo_{kUiFifoCapacity};
    std::array<drum::KitEvent, kUiFifoCapacity> uiEvents_{};

    static constexpr std::uint16_t packNoteRoute(int slotIndex, drum::Articulation art) noexcept
    {
        return std::uint16_t((slotIndex & 0xff) | (int(art) << 8));
    }
    static constexpr int noteRouteSlot(std::uint16_t packed) noexcept { return int(packed & 0xff); }
    static constexpr drum::Articulation noteRouteArticulation(std::uint16_t packed) noexcept
    {
        return drum::Articulation(packed >> 8);
    }

    // Packed note-route table: low byte = slotIndex (0xff = unmapped), high byte = Articulation.
    std::array<std::atomic<std::uint16_t>, 128> noteMap_{};

    // Sequence lock over whole-kit swaps (odd while changeKit() is in progress).
    std::atomic<std::uint32_t> kitRevision_{0};

    // Single-word atomic MIDI Learn state: 0 = idle, kLearnWaiting | slot, or kLearnCaught | (note << 8) | slot.
    static constexpr std::uint32_t kLearnWaiting = 1u << 16;
    static constexpr std::uint32_t kLearnCaught = 1u << 17;
    static constexpr std::uint32_t packLearnCaught(std::uint32_t slotIndex, juce::uint8 midiNote) noexcept
    {
        return kLearnCaught | (std::uint32_t(midiNote & 0x7f) << 8) | (slotIndex & 0xff);
    }
    static constexpr int learnSlot(std::uint32_t word) noexcept { return int(word & 0xff); }
    static constexpr int learnNoteNumber(std::uint32_t word) noexcept { return int((word >> 8) & 0x7f); }
    std::atomic<std::uint32_t> midiLearn_{0};
    LearnedNote lastLearned_;  // message thread

    // What kitName() and kitEdited() go by. Message thread.
    juce::String kitName_;
    std::vector<float> loadedValues_;
    std::array<std::pair<std::string, int>, kSlots> loadedSlots_;  // Models and MIDI notes

    // Audio thread: the block being put together.
    std::array<drum::KitEvent, kMaxEventsPerBlock> events_{};
    std::size_t eventCount_ = 0;
    std::uint64_t droppedNow_ = 0;
    drum::KitBlockSnapshot snapshot_;
    std::vector<float> mixL_, mixR_;  // sized in prepareToPlay()
    float appliedGain_ = 0.25f;       // the master gain the last block ended on, for a click-free ramp
    drum::MidiLoopPlayer loopPlayer_;
    juce::String customLoopName_;     // message thread
    bool keepBusy_ = false;           // message thread

    // The hi-hat's pedal (see the top of this file). All but the two atomics are the audio thread's.
    float pedalParameter_ = 0.0f;      // the "hatPedal" parameter as last seen; it starts at its default
    float userPedal_ = kNoPedal;       // the last move by CC4 or the parameter
    bool loopHasPedal_ = false;
    int pedalCoarse_ = 0;              // the last CC4, for the CC36 that may follow it
    std::atomic<float> pedalPosition_{kNoPedal};  // the last position sent to the hi-hat; the audio thread writes it
    // The message thread has loaded a state, or taken the pedal away: the pedal starts over from its parameter.
    std::atomic<bool> stateLoaded_{false};

    drum::KitMixer mixer_;  // the render caller's

    // Serializes the handoff against prepareToPlay(), so no Model reaches the render caller prepared for an old sample
    // rate or block size. Never taken by processBlock().
    std::mutex configMutex_;
    double preparedSampleRate_ = 0.0;  // guarded by configMutex_
    int preparedBlockSize_ = 0;        // guarded by configMutex_

    // Dispatch. The requested one is written by the message thread. The running one changes only in prepareToPlay(),
    // with processBlock() and the worker both stopped.
    std::atomic<int> requestedStep_{Dispatch{}.step};
    std::atomic<int> requestedLatency_{Dispatch{}.latencyBlocks};
    std::atomic<int> appliedStep_{0};  // the request the last prepareToPlay() read; 0 while not prepared
    std::atomic<int> appliedLatency_{0};
    std::atomic<bool> workerRefused_{false};  // Step 2 was requested, but its worker couldn't start
    BlockDispatcher dispatcher_;              // running in Step 2 only

    std::atomic<double> statusSampleRate_{0.0};
    std::atomic<int> statusBlockSize_{0};
    std::atomic<uint64_t> sanitized_{0};
    std::atomic<uint64_t> limited_{0};
    static_assert(std::atomic<float>::is_always_lock_free && std::atomic<std::uint32_t>::is_always_lock_free);
    std::atomic<float> masterPeakL_{0.0f}, masterPeakR_{0.0f};
    std::atomic<std::uint32_t> midiActivityCount_{0};
    std::atomic<uint64_t> droppedEvents_{0};
    std::atomic<uint64_t> oversizeBlocks_{0};  // Step 1's size mismatches
};
