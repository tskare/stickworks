#include "PluginProcessor.h"

#include "OutputStage.h"
#include "PluginEditor.h"

#include <cmath>
#include <functional>

using drum::ControlId;
using drum::KitEvent;
using drum::kKitSlots;
using drum::ModelEvent;
using drum::ModelEventType;

namespace {

// The saved state: the parameters' tree, with these beside them. A state without a version is the single-cymbal app's.
constexpr const char* kStateVersionKey = "stateVersion";
constexpr int kStateVersion = 4;
constexpr int kFirstMixBusVersion = 3;  // before it, the mix bus's parameters were there but did nothing
constexpr int kFirstTomTuningVersion = 4;  // before it, the toms had the snare's wires where their tuning is now
constexpr const char* kDispatchStepKey = "dispatchStep";
constexpr const char* kLatencyBlocksKey = "dispatchLatencyBlocks";
constexpr const char* kKitTag = "KIT";
constexpr const char* kSlotTag = "SLOT";  // one per slot, by its id (KitSlotDef::id)
constexpr const char* kSlotIdKey = "id";
constexpr const char* kSlotModelKey = "model";
constexpr const char* kSlotNoteKey = "midiNote";  // only if the user chose one

// Aftertouch above this holds the Drum (a pad's edge squeezed, as a hand chokes a cymbal).
constexpr int kChokePressure = 64;

bool isHatSlot(int slotIndex) noexcept
{
    return slotIndex >= drum::kFirstHatSlot && slotIndex < drum::kFirstHatSlot + drum::kNumHatSlots;
}

// ---- Parameters ------------------------------------------------------------------------------------------------------

using Range = juce::NormalisableRange<float>;
using Attributes = juce::AudioParameterFloatAttributes;
using Layout = juce::AudioProcessorValueTreeState::ParameterLayout;

Attributes withText(std::function<juce::String(float)> toText, std::function<float(const juce::String&)> fromText = {})
{
    auto attributes = Attributes().withStringFromValueFunction(
        [fn = std::move(toText)](float value, int) { return fn(value); });
    return fromText ? attributes.withValueFromStringFunction(std::move(fromText)) : attributes;
}

Attributes decimals(int count, const char* unit = "")
{
    return withText([count, unit](float value) { return juce::String(value, count) + unit; });
}

Attributes gainText()
{
    return withText(
        [](float value) {
            return value <= 0.0f ? juce::String("-inf dB")
                                 : juce::String(juce::Decibels::gainToDecibels(value), 1) + " dB";
        },
        [](const juce::String& text) {
            return text.containsIgnoreCase("inf") ? 0.0f : juce::Decibels::decibelsToGain(text.getFloatValue());
        });
}

Attributes panText()
{
    return withText(
        [](float value) {
            const int percent = juce::roundToInt(100.0f * std::abs(value));
            return percent == 0 ? juce::String("C") : juce::String(percent) + (value < 0.0f ? " L" : " R");
        },
        [](const juce::String& text) {
            const float amount = text.getFloatValue() / 100.0f;
            return text.containsIgnoreCase("L") ? -amount : amount;
        });
}

void addFloat(Layout& layout, const juce::String& id, const juce::String& name, Range range, float defaultValue,
              Attributes attributes)
{
    layout.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{id, 1}, name, range, defaultValue,
                                                           attributes));
}

void addBool(Layout& layout, const juce::String& id, const juce::String& name, bool defaultValue)
{
    layout.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{id, 1}, name, defaultValue));
}

// The whole layout, fixed for good: a DAW keeps its automation by these ids and ranges, whatever Models the slots have.
Layout createParameterLayout()
{
    using P = StickworksProcessor;
    Layout layout;
    // 0.25 is about -12 dB: a safe default (spec §3 rule 7).
    addFloat(layout, P::kMasterGainId, "Master Gain", Range(0.0f, 1.0f), 0.25f, gainText());
    // 0.8 is layer 22.6 on the 16" crash, a Strike strength of about 0.84.
    addFloat(layout, P::kVelocityId, "Strike Velocity", Range(0.0f, 1.0f, 0.01f), 0.8f, decimals(2));
    addFloat(layout, P::kHatPedalId, "Hi-Hat Pedal", Range(0.0f, 1.0f), 0.0f, decimals(2));

    // The mix bus (KitMixBus.h) and the snare's bleed (SympatheticBleed.h).
    constexpr drum::MixBusParams bus = drum::kDefaultMixBus;
    addFloat(layout, P::kOverheadLevelId, "Overhead Level", Range(0.0f, 1.0f), bus.overheadLevel, decimals(2));
    addFloat(layout, P::kRoomLevelId, "Room Level", Range(0.0f, 1.0f), bus.roomLevel, decimals(2));
    addFloat(layout, P::kRoomSizeId, "Room Size", Range(0.0f, 1.0f), bus.roomSize, decimals(2));
    addFloat(layout, P::kBusCompAmountId, "Bus Comp", Range(0.0f, 1.0f), bus.busCompAmount, decimals(2));
    addBool(layout, P::kDryBypassId, "Dry Bypass", bus.dryBypass);
    addFloat(layout, P::kSympatheticBleedId, "Sympathetic Bleed", Range(0.0f, 1.0f), drum::kDefaultSympatheticBleed,
             decimals(2));

    // The loop player: its patterns, in its order, and then the custom one. It starts on the first, stopped.
    juce::StringArray patterns;
    for (const drum::LoopPattern& pattern : drum::builtInLoopPatterns())
        patterns.add(pattern.displayName);
    jassert(patterns.size() == drum::kCustomLoopPattern);
    patterns.add("Custom");
    const drum::LoopPattern& first = drum::builtInLoopPatterns().front();
    addBool(layout, P::kLoopPlayingId, "Loop Playing", false);
    layout.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{P::kLoopPatternId, 1}, "Loop Pattern",
                                                            patterns, 0));
    addFloat(layout, P::kLoopBpmId, "Loop BPM",
             Range(float(drum::MidiLoopPlayer::kMinBpm), float(drum::MidiLoopPlayer::kMaxBpm)), float(first.defaultBpm),
             decimals(1));
    addFloat(layout, P::kLoopSwingId, "Loop Swing", Range(0.0f, 1.0f), float(first.defaultSwing), decimals(2));

    // Every Mode's decay time times this; centred on 1 (the Drum data's own).
    Range decayRange(0.25f, 4.0f);
    decayRange.setSkewForCentre(1.0f);
    for (const drum::KitSlotDef& slot : kKitSlots) {
        const auto id = [&slot](const char* suffix) { return P::slotParamId(slot.index, suffix); };
        const juce::String name = juce::String(slot.displayName) + " ";
        addFloat(layout, id("gain"), name + "Gain", Range(0.0f, 2.0f), 1.0f, gainText());
        addFloat(layout, id("pan"), name + "Pan", Range(-1.0f, 1.0f), slot.defaultPan, panText());
        addFloat(layout, id("tune"), name + "Tune", Range(-12.0f, 12.0f), 0.0f, decimals(2, " st"));
        addFloat(layout, id("decay"), name + "Decay", decayRange, 1.0f, decimals(2, " x"));
        addBool(layout, id("mute"), name + "Mute", false);
        addBool(layout, id("solo"), name + "Solo", false);
        // Normalized: what each one means, and its real default, is up to the slot's Model (activeParamSpecs()).
        for (int mod = 0; mod < int(drum::kMaxModelMods); ++mod)
            addFloat(layout, P::slotModId(slot.index, mod), name + "Mod " + juce::String(mod + 1), Range(0.0f, 1.0f),
                     0.5f, decimals(3));
    }
    return layout;
}

} // namespace

juce::String StickworksProcessor::slotParamId(int slotIndex, const char* suffix)
{
    if (slotIndex < 0 || slotIndex >= drum::kTotalKitSlots)
        return {};
    return juce::String(kKitSlots[std::size_t(slotIndex)].id) + "_" + suffix;
}

// ---- Construction ----------------------------------------------------------------------------------------------------

StickworksProcessor::StickworksProcessor()
    : AudioProcessor(BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      parameters_(*this, nullptr, "Stickworks", createParameterLayout())
{
    const auto value = [this](const juce::String& id) {
        auto* raw = parameters_.getRawParameterValue(id);
        jassert(raw != nullptr);
        return raw;
    };
    masterGain_ = value(kMasterGainId);
    velocity_ = value(kVelocityId);
    hatPedal_ = value(kHatPedalId);
    overheadLevel_ = value(kOverheadLevelId);
    roomLevel_ = value(kRoomLevelId);
    roomSize_ = value(kRoomSizeId);
    busCompAmount_ = value(kBusCompAmountId);
    dryBypass_ = value(kDryBypassId);
    sympatheticBleed_ = value(kSympatheticBleedId);
    loopPlaying_ = value(kLoopPlayingId);
    loopPattern_ = value(kLoopPatternId);
    loopBpm_ = value(kLoopBpmId);
    loopSwing_ = value(kLoopSwingId);
    for (int s = 0; s < drum::kTotalKitSlots; ++s) {
        Slot& slot = slots_[std::size_t(s)];
        slot.gain = value(slotParamId(s, "gain"));
        slot.pan = value(slotParamId(s, "pan"));
        slot.tune = value(slotParamId(s, "tune"));
        slot.decay = value(slotParamId(s, "decay"));
        slot.mute = value(slotParamId(s, "mute"));
        slot.solo = value(slotParamId(s, "solo"));
        for (std::size_t i = 0; i < slot.mods.size(); ++i)
            slot.mods[i] = value(slotModId(s, int(i)));
    }
    rebuildNoteMap();
    for (const drum::KitSlotDef& def : kKitSlots)
        selectModel(def.index, drum::defaultModelFor(def));
    setDispatch({});  // the default, or a plug-in's
    startTimerHz(10);
}

StickworksProcessor::~StickworksProcessor()
{
    stopTimer();
    // The audio device has stopped calling processBlock() by now; the worker must stop before its Models go.
    dispatcher_.stop();
    for (Slot& slot : slots_) {
        delete slot.active.exchange(nullptr, std::memory_order_acq_rel);
        delete slot.pending.exchange(nullptr, std::memory_order_acq_rel);
    }
    deleteRetiredModels();
}

bool StickworksProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    const auto& out = layouts.getMainOutputChannelSet();
    return layouts.getMainInputChannelSet().isDisabled() &&
           (out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo());
}

// ---- Dispatch --------------------------------------------------------------------------------------------------------

void StickworksProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    const int maxBlock = std::max(1, samplesPerBlock);
    dispatcher_.stop();  // the worker renders the Models prepared below
    std::lock_guard<std::mutex> lock(configMutex_);
    preparedSampleRate_ = sampleRate;
    preparedBlockSize_ = maxBlock;
    statusSampleRate_.store(sampleRate, std::memory_order_relaxed);
    statusBlockSize_.store(maxBlock, std::memory_order_relaxed);
    masterPeakL_.store(0.0f, std::memory_order_relaxed);
    masterPeakR_.store(0.0f, std::memory_order_relaxed);
    mixL_.assign(std::size_t(maxBlock), 0.0f);
    mixR_.assign(std::size_t(maxBlock), 0.0f);
    mixer_.prepare(sampleRate, maxBlock);
    appliedGain_ = masterGain_->load();
    // The loop starts over at its first beat. The mixer tells the freshly prepared hi-hat where the pedal is.
    loopPlayer_.prepare(sampleRate);
    loopHasPedal_ = false;
    readPedalParameter();
    pedalPosition_.store(userPedal_, std::memory_order_relaxed);

    // Both processBlock() and the worker are stopped here, so live and pending Models can be re-prepared in place.
    const auto prepareHandoff = [sampleRate, maxBlock](std::atomic<SlotModel*>& handoff) {
        if (SlotModel* playing = handoff.load(std::memory_order_acquire); playing != nullptr && playing->model)
            playing->model->prepare(sampleRate, maxBlock);
    };
    for (Slot& slot : slots_) {
        prepareHandoff(slot.active);
        prepareHandoff(slot.pending);
    }

    // Step 2's worker starts last, on Models that are ready. If it can't start, Step 1 still plays.
    const Dispatch dispatch = requestedDispatch();
    bool started = false;
    if (dispatch.step == 2)
        started = dispatcher_.start(sampleRate, maxBlock, dispatch.latencyBlocks,
                                    [this](float* outL, float* outR, int numSamples, std::span<const KitEvent> events,
                                           const drum::KitBlockSnapshot& snapshot) {
                                        renderKitBlock(outL, outR, numSamples, events, snapshot);
                                    });
    workerRefused_.store(dispatch.step == 2 && !started, std::memory_order_relaxed);
    appliedLatency_.store(dispatch.latencyBlocks, std::memory_order_relaxed);
    appliedStep_.store(dispatch.step, std::memory_order_release);
    setLatencySamples(started ? dispatch.latencyBlocks * maxBlock : 0);
}

void StickworksProcessor::releaseResources()
{
    dispatcher_.stop();
    appliedStep_.store(0, std::memory_order_release);
    masterPeakL_.store(0.0f, std::memory_order_relaxed);
    masterPeakR_.store(0.0f, std::memory_order_relaxed);
}

void StickworksProcessor::audioWorkgroupContextChanged(const juce::AudioWorkgroup& workgroup)
{
    // On the audio thread, ahead of the first block after a start and whenever the device's workgroup changes.
    dispatcher_.setWorkgroup(workgroup);
}

void StickworksProcessor::setDispatch(Dispatch dispatch)
{
    requestedLatency_.store(std::clamp(dispatch.latencyBlocks, BlockDispatcher::kMinLatencyBlocks,
                                       BlockDispatcher::kMaxLatencyBlocks),
                            std::memory_order_relaxed);
    requestedStep_.store(dispatch.step == 1 || isPlugIn() ? 1 : 2, std::memory_order_relaxed);
}

StickworksProcessor::Dispatch StickworksProcessor::requestedDispatch() const
{
    return {requestedStep_.load(std::memory_order_relaxed), requestedLatency_.load(std::memory_order_relaxed)};
}

bool StickworksProcessor::dispatchNeedsRestart() const
{
    const int applied = appliedStep_.load(std::memory_order_acquire);
    if (applied == 0)
        return false;  // not prepared: the next prepareToPlay() applies the request
    const Dispatch requested = requestedDispatch();
    // Step 1 has no latency setting to apply.
    return requested.step != applied ||
           (applied == 2 && requested.latencyBlocks != appliedLatency_.load(std::memory_order_relaxed));
}

bool StickworksProcessor::setKeepBusy(bool on, std::string* errorOut)
{
    const bool ok = drum::ModelRegistry::setKeepBusyEnabled(on, errorOut);
    if (!ok)
        drum::ModelRegistry::setKeepBusyEnabled(false);  // or the next bridge would try again
    keepBusy_ = on && ok;
    return ok;
}

// ---- The slots' Models: message thread ---------------------------------------------------------------------------------

StickworksProcessor::Slot* StickworksProcessor::slotAt(int slotIndex)
{
    return slotIndex >= 0 && slotIndex < drum::kTotalKitSlots ? &slots_[std::size_t(slotIndex)] : nullptr;
}

const StickworksProcessor::Slot* StickworksProcessor::slotAt(int slotIndex) const
{
    return slotIndex >= 0 && slotIndex < drum::kTotalKitSlots ? &slots_[std::size_t(slotIndex)] : nullptr;
}

void StickworksProcessor::setParameterValue(const juce::String& id, float value)
{
    if (auto* parameter = parameters_.getParameter(id))
        parameter->setValueNotifyingHost(parameter->convertTo0to1(value));
}

bool StickworksProcessor::selectModel(int slotIndex, std::string_view modelId, bool resetModsToDefaults)
{
    Slot* slot = slotAt(slotIndex);
    if (slot == nullptr)
        return false;
    std::string error;
    auto model = drum::ModelRegistry::create(modelId, &error);
    if (!model && !drum::ModelRegistry::isEmptyId(modelId)) {
        slot->error = error.empty() ? "could not create the Model" : error;
        return false;
    }
    return installModel(slotIndex, modelId, std::move(model), resetModsToDefaults);
}

bool StickworksProcessor::installModel(int slotIndex, std::string_view modelId, std::unique_ptr<drum::DrumModel> model,
                                    bool resetModsToDefaults)
{
    Slot* slot = slotAt(slotIndex);
    if (slot == nullptr)
        return false;
    if (model && drum::ModelRegistry::find(modelId) == nullptr) {
        slot->error = "unknown model id '" + std::string(modelId) + "'";
        return false;
    }
    auto next = makeSlotModel(*slot, modelId, std::move(model));
    beginSwap(*slot);
    if (resetModsToDefaults)
        setModsToDefaults(slotIndex);
    publish(*slot, std::move(next));
    return true;
}

// Notes on the slot what it is about to play. Without a Model that is nothing, whatever the id.
std::unique_ptr<StickworksProcessor::SlotModel> StickworksProcessor::makeSlotModel(Slot& slot, std::string_view modelId,
                                                                             std::unique_ptr<drum::DrumModel> model)
{
    auto next = std::make_unique<SlotModel>();
    slot.requestedId = model ? modelId : drum::ModelRegistry::kEmptyId;
    slot.error.clear();
    slot.reloadError.clear();
    slot.drumDataNote.clear();
    slot.specCount = 0;
    if (model) {
        next->registryIndex = int(drum::ModelRegistry::find(modelId) - drum::ModelRegistry::list().data());
        const auto specs = model->paramSpecs();
        slot.specCount = std::min(specs.size(), slot.specs.size());
        std::copy_n(specs.begin(), slot.specCount, slot.specs.begin());
        next->sympathetic = dynamic_cast<drum::SympatheticInput*>(model.get());
    }
    next->model = std::move(model);
    return next;
}

void StickworksProcessor::beginSwap(Slot& slot)
{
    slot.generation.fetch_add(1, std::memory_order_acq_rel);  // odd: the mod parameters are in motion
}

void StickworksProcessor::publish(Slot& slot, std::unique_ptr<SlotModel> next)
{
    const std::uint32_t generation = slot.generation.load(std::memory_order_relaxed) + 1;
    next->generation = generation;
    for (std::size_t i = 0; i < next->mods.size(); ++i)
        next->mods[i] = slot.mods[i]->load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(configMutex_);
        const bool isReady = juce::exactlyEqual(next->preparedRate, preparedSampleRate_) &&
                             next->preparedBlock == preparedBlockSize_;
        if (next->model && preparedSampleRate_ > 0.0 && !isReady)
            next->model->prepare(preparedSampleRate_, preparedBlockSize_);
        slot.populated.store(next->model != nullptr, std::memory_order_relaxed);
        // Whatever was pending was never adopted, so it is this thread's to delete.
        delete slot.pending.exchange(next.release(), std::memory_order_acq_rel);
    }
    slot.generation.store(generation, std::memory_order_release);
}

void StickworksProcessor::setModsToDefaults(int slotIndex)
{
    const auto specs = activeParamSpecs(slotIndex);
    for (std::size_t i = 0; i < specs.size(); ++i)
        setParameterValue(slotModId(slotIndex, int(i)), specs[i].defaultNorm);
}

void StickworksProcessor::deleteRetiredModels()
{
    for (SlotModel* model = retired_.exchange(nullptr, std::memory_order_acquire); model != nullptr;) {
        SlotModel* const next = model->nextRetired;
        delete model;
        model = next;
    }
}

std::string_view StickworksProcessor::requestedModelId(int slotIndex) const
{
    const Slot* slot = slotAt(slotIndex);
    return slot != nullptr ? std::string_view(slot->requestedId) : drum::ModelRegistry::kEmptyId;
}

const std::string& StickworksProcessor::modelError(int slotIndex) const
{
    static const std::string noSuchSlot = "no such slot";
    const Slot* slot = slotAt(slotIndex);
    if (slot == nullptr)
        return noSuchSlot;
    return slot->error.empty() ? slot->reloadError : slot->error;
}

std::span<const drum::ParamSpec> StickworksProcessor::activeParamSpecs(int slotIndex) const
{
    const Slot* slot = slotAt(slotIndex);
    return slot != nullptr ? std::span<const drum::ParamSpec>(slot->specs.data(), slot->specCount)
                           : std::span<const drum::ParamSpec>();
}

std::uint32_t StickworksProcessor::modelRevision(int slotIndex) const
{
    const Slot* slot = slotAt(slotIndex);
    return slot != nullptr ? slot->generation.load(std::memory_order_relaxed) : 0;
}

std::string_view StickworksProcessor::activeModelId(int slotIndex) const
{
    const Slot* slot = slotAt(slotIndex);
    const int index = slot != nullptr ? slot->activeIndex.load(std::memory_order_relaxed) : -1;
    // The registry's own string, which lives as long as the program.
    return index >= 0 ? std::string_view(drum::ModelRegistry::list()[std::size_t(index)].id)
                      : drum::ModelRegistry::kEmptyId;
}

// ---- Playing: message thread -------------------------------------------------------------------------------------------

float StickworksProcessor::strikeButtonVelocity() const
{
    return velocity_->load(std::memory_order_relaxed);
}

bool StickworksProcessor::pushUiEvent(int slotIndex, ModelEvent event)
{
    if (slotAt(slotIndex) == nullptr)
        return false;
    const auto write = uiFifo_.write(1);
    if (write.blockSize1 + write.blockSize2 == 0) {
        droppedEvents_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    event.sampleOffset = 0;
    write.forEach([&](int index) { uiEvents_[std::size_t(index)] = {slotIndex, event}; });
    return true;
}

void StickworksProcessor::setHatPedal(float openness)
{
    ModelEvent pedal;
    pedal.type = ModelEventType::Control;
    pedal.controlId = ControlId::PedalPosition;
    pedal.velocity = std::clamp(openness, 0.0f, 1.0f);
    pushUiEvent(drum::kFirstHatSlot, pedal);
    setParameterValue(kHatPedalId, pedal.velocity);
}

void StickworksProcessor::removeHatPedal()
{
    // As after loading a state whose pedal nobody had touched: see readPedalParameter(). The parameter goes first.
    setParameterValue(kHatPedalId, 0.0f);
    stateLoaded_.store(true, std::memory_order_release);
}

void StickworksProcessor::pickLoopPattern(int patternIndex)
{
    const auto patterns = drum::builtInLoopPatterns();
    if (patternIndex < 0 || patternIndex > drum::kCustomLoopPattern)
        return;
    if (patternIndex < int(patterns.size())) {
        setParameterValue(kLoopBpmId, float(patterns[std::size_t(patternIndex)].defaultBpm));
        setParameterValue(kLoopSwingId, float(patterns[std::size_t(patternIndex)].defaultSwing));
    }
    setParameterValue(kLoopPatternId, float(patternIndex));
}

void StickworksProcessor::setSlotMidiNote(int slotIndex, int midiNote)
{
    if (Slot* slot = slotAt(slotIndex)) {
        const int note = midiNote >= 0 && midiNote < int(noteMap_.size()) ? midiNote : -1;
        if (note >= 0)
            for (Slot& other : slots_)
                if (other.midiNote == note)
                    other.midiNote = -1;
        slot->midiNote = note;
        rebuildNoteMap();
    }
}

int StickworksProcessor::midiNoteSlot(int midiNote) const
{
    if (midiNote < 0 || midiNote >= int(noteMap_.size()))
        return -1;
    const int slotIndex = noteRouteSlot(noteMap_[std::size_t(midiNote)].load(std::memory_order_relaxed));
    return slotIndex < drum::kTotalKitSlots ? slotIndex : -1;
}

int StickworksProcessor::slotMidiNote(int slotIndex) const
{
    const Slot* slot = slotAt(slotIndex);
    if (slot == nullptr)
        return -1;
    if (slot->midiNote >= 0)
        return slot->midiNote;
    const std::uint8_t note = kKitSlots[std::size_t(slotIndex)].defaultMidiNote;
    return note != drum::kNoMidiNote ? int(note) : -1;
}

void StickworksProcessor::rebuildNoteMap()
{
    std::array<drum::MidiRoute, 128> map;
    for (std::size_t note = 0; note < map.size(); ++note)
        map[note] = drum::routeMidiNote(std::uint8_t(note));
    // A slot with a note of its own gives up its main one, and only then do the new notes go in: two slots may trade.
    std::array<drum::Articulation, kSlots> articulations{};
    for (std::size_t s = 0; s < kSlots; ++s)
        if (const std::uint8_t main = kKitSlots[s].defaultMidiNote;
            slots_[s].midiNote >= 0 && main != drum::kNoMidiNote) {
            articulations[s] = map[main].articulation;
            map[main] = {};
        }
    for (std::size_t s = 0; s < kSlots; ++s)
        if (slots_[s].midiNote >= 0)
            map[std::size_t(slots_[s].midiNote)] = {int(s), articulations[s]};
    for (std::size_t note = 0; note < map.size(); ++note)
        noteMap_[note].store(packNoteRoute(map[note].slotIndex, map[note].articulation), std::memory_order_relaxed);
}

// ---- The render caller -------------------------------------------------------------------------------------------------

void StickworksProcessor::renderKitBlock(float* outL, float* outR, int numSamples, std::span<const KitEvent> events,
                                      const drum::KitBlockSnapshot& snapshot)
{
    drum::KitSlotModels kit;
    std::array<SlotModel*, kSlots> replaced{};
    for (std::size_t s = 0; s < kSlots; ++s) {
        Slot& slot = slots_[s];
        SlotModel* playing = slot.active.load(std::memory_order_relaxed);
        // The snapshot was taken after a swap that this caller hasn't made yet. (Going by the snapshot, and not by
        // what is pending, makes a swap start at the same block in both dispatch steps.)
        const std::uint32_t wanted = snapshot.slots[s].generation;
        if (wanted != (playing != nullptr ? playing->generation : 0)) {
            if (SlotModel* next = slot.pending.exchange(nullptr, std::memory_order_acq_rel)) {
                replaced[s] = playing;
                playing = next;
                slot.active.store(next, std::memory_order_release);
                slot.activeIndex.store(next->registryIndex, std::memory_order_relaxed);
                kit[s].isNew = true;
            }
        }
        if (playing != nullptr) {
            // The snapshot's modifiers are this Model's unless a swap was changing them, or, in Step 2, a second swap
            // has overtaken the requests in the queue. The Model then keeps the last ones that were.
            if (wanted == playing->generation)
                playing->mods = snapshot.slots[s].mods;
            kit[s].model = playing->model.get();
            kit[s].mods = &playing->mods;
            kit[s].sympathetic = playing->sympathetic;
        }
        if (replaced[s] != nullptr) {
            kit[s].outgoing = replaced[s]->model.get();
            kit[s].outgoingMods = &replaced[s]->mods;
        }
    }
    mixer_.renderKitBlock(kit, outL, outR, numSamples, events, snapshot);
    for (SlotModel* model : replaced)
        if (model != nullptr)
            retire(model);
}

void StickworksProcessor::retire(SlotModel* model) noexcept
{
    // Twice at most: the only other thread here takes the whole list, leaving null.
    SlotModel* head = retired_.load(std::memory_order_relaxed);
    do
        model->nextRetired = head;
    while (!retired_.compare_exchange_strong(head, model, std::memory_order_release, std::memory_order_relaxed));
}

// ---- Audio thread: events ----------------------------------------------------------------------------------------------

bool StickworksProcessor::addEvent(int slotIndex, const ModelEvent& event) noexcept
{
    if (eventCount_ == events_.size()) {
        ++droppedNow_;
        return false;
    }
    events_[eventCount_++] = {slotIndex, event};
    // A Strike ends a Choke, so a hand that is still on the pad chokes the Drum again with its next pressure.
    if (event.type == ModelEventType::Strike)
        slots_[std::size_t(slotIndex)].chokeHeld = false;
    return true;
}

void StickworksProcessor::routeNote(int sampleOffset, juce::uint8 midiNote, float velocity) noexcept
{
    const std::uint16_t route = noteMap_[midiNote & 0x7f].load(std::memory_order_relaxed);
    const int slotIndex = noteRouteSlot(route);
    if (slotIndex >= drum::kTotalKitSlots)
        return;
    ModelEvent strike;
    strike.type = ModelEventType::Strike;
    strike.sampleOffset = sampleOffset;
    strike.velocity = velocity;
    strike.articulation = noteRouteArticulation(route);
    addEvent(slotIndex, strike);
}

void StickworksProcessor::routePedal(int sampleOffset, float openness) noexcept
{
    // Between moves the pedal stays where it is, so a position it already has is no event.
    if (juce::exactlyEqual(openness, pedalPosition_.load(std::memory_order_relaxed)))
        return;
    ModelEvent pedal;
    pedal.type = ModelEventType::Control;
    pedal.controlId = ControlId::PedalPosition;
    pedal.sampleOffset = sampleOffset;
    pedal.velocity = openness;
    if (addEvent(drum::kFirstHatSlot, pedal))
        pedalPosition_.store(openness, std::memory_order_relaxed);
}

void StickworksProcessor::moveUserPedal(int sampleOffset, float openness) noexcept
{
    userPedal_ = openness;
    if (!loopHasPedal_)
        routePedal(sampleOffset, openness);
}

// Notices when the "hatPedal" parameter has moved, or a state has set it.
void StickworksProcessor::readPedalParameter() noexcept
{
    // The flag first: it is set after the parameter, so whoever sees it set sees the state's value too.
    const bool loaded = stateLoaded_.load(std::memory_order_relaxed) && stateLoaded_.exchange(false, std::memory_order_acquire);
    const float value = hatPedal_->load(std::memory_order_relaxed);
    if (loaded)
        userPedal_ = value > 0.0f ? value : kNoPedal;  // at its default, 0, nobody had touched it
    else if (!juce::exactlyEqual(value, pedalParameter_))
        userPedal_ = value;
    pedalParameter_ = value;
}

// The loop's events. Called for every block, playing or not: the player shuts the hi-hat in the block after a stop.
void StickworksProcessor::playLoop(int numSamples) noexcept
{
    const bool playing = loopPlaying_->load(std::memory_order_relaxed) >= 0.5f;
    loopPlayer_.setPattern(juce::roundToInt(loopPattern_->load(std::memory_order_relaxed)));
    loopPlayer_.setBpm(double(loopBpm_->load(std::memory_order_relaxed)));
    loopPlayer_.setSwing(double(loopSwing_->load(std::memory_order_relaxed)));
    loopPlayer_.setPlaying(playing);

    std::array<drum::LoopOutEvent, kMaxEventsPerBlock> loop;
    const int count = loopPlayer_.generateBlock(numSamples, loop);
    for (int i = 0; i < count; ++i) {
        const drum::LoopOutEvent& e = loop[std::size_t(i)];
        if (!e.isCc4) {
            routeNote(e.sampleOffset, e.midiNote, e.velocity);
        } else if (playing || userPedal_ < 0.0f) {  // stopped, a pedal of the user's goes straight back to its place
            routePedal(e.sampleOffset, e.velocity);
            loopHasPedal_ = true;
        }
    }
    if (!playing)
        loopHasPedal_ = false;
}

void StickworksProcessor::routePressure(int slotIndex, int sampleOffset, int pressure) noexcept
{
    if (slotIndex < 0 || slotIndex >= drum::kTotalKitSlots)
        return;
    // One Choke per grab, not one per message: each would ramp in afresh, and a hand's pressure comes as a stream.
    bool& held = slots_[std::size_t(slotIndex)].chokeHeld;
    const bool holding = pressure > kChokePressure;
    if (holding == held)
        return;
    ModelEvent event;
    event.type = holding ? ModelEventType::Choke : ModelEventType::Release;
    event.sampleOffset = sampleOffset;
    if (addEvent(slotIndex, event))
        held = holding;
}

void StickworksProcessor::routeMidi(int sampleOffset, const juce::uint8* data, int numBytes) noexcept
{
    const auto type = numBytes > 0 ? data[0] & 0xf0 : 0;
    if (type == 0xd0 && numBytes >= 2) {  // channel pressure: no note, so every cymbal
        for (int s = drum::kFirstCymbalSlot; s < drum::kFirstCymbalSlot + drum::kNumCymbalSlots; ++s)
            if (slots_[std::size_t(s)].populated.load(std::memory_order_relaxed))
                routePressure(s, sampleOffset, data[1]);
        return;
    }
    if (numBytes < 3)
        return;
    switch (type) {
    case 0x90:  // note on; velocity 0 is a note off
        if (data[2] > 0) {
            midiActivityCount_.fetch_add(1, std::memory_order_relaxed);
            if (!learnNote(sampleOffset, data[1], float(data[2]) / 127.0f))
                routeNote(sampleOffset, data[1], float(data[2]) / 127.0f);
        }
        break;
    case 0xa0:  // poly aftertouch
        routePressure(noteRouteSlot(noteMap_[data[1] & 0x7f].load(std::memory_order_relaxed)), sampleOffset, data[2]);
        break;
    case 0xb0:  // controllers: the pedal, and its fine half
        midiActivityCount_.fetch_add(1, std::memory_order_relaxed);
        if (data[1] == 4) {
            pedalCoarse_ = data[2];
            moveUserPedal(sampleOffset, opennessFromCc4(data[2]));
        } else if (data[1] == 36) {
            moveUserPedal(sampleOffset, opennessFromCc4(pedalCoarse_, data[2]));
        }
        break;
    default:
        break;
    }
}

// By sample; events at the same one keep their order. An insertion sort, because std::stable_sort may allocate.
void StickworksProcessor::sortEvents() noexcept
{
    for (std::size_t i = 1; i < eventCount_; ++i) {
        const KitEvent event = events_[i];
        std::size_t j = i;
        for (; j > 0 && events_[j - 1].event.sampleOffset > event.event.sampleOffset; --j)
            events_[j] = events_[j - 1];
        events_[j] = event;
    }
}

void StickworksProcessor::takeSnapshot() noexcept
{
    const std::uint32_t kitRevision = kitRevision_.load(std::memory_order_acquire);
    if (kitRevision % 2 != 0)
        return;  // another whole kit is going in: the last block's values once more
    const drum::KitBlockSnapshot last = snapshot_;
    const auto get = [](const std::atomic<float>* value) { return value->load(std::memory_order_relaxed); };
    snapshot_.masterGain = get(masterGain_);
    snapshot_.overheadLevel = get(overheadLevel_);
    snapshot_.roomLevel = get(roomLevel_);
    snapshot_.roomSize = get(roomSize_);
    snapshot_.busCompAmount = get(busCompAmount_);
    snapshot_.sympatheticBleed = get(sympatheticBleed_);
    snapshot_.dryBypass = get(dryBypass_) >= 0.5f;
    for (std::size_t s = 0; s < kSlots; ++s) {
        const Slot& slot = slots_[s];
        drum::SlotBlockParams& out = snapshot_.slots[s];
        out.gain = get(slot.gain);
        out.pan = get(slot.pan);
        out.tuneSemitones = get(slot.tune);
        out.decay = get(slot.decay);
        out.mute = get(slot.mute) >= 0.5f;
        out.solo = get(slot.solo) >= 0.5f;
        // The modifiers belong to one Model. With the same even generation before and after them, they are all that
        // Model's; else a swap is changing them, and an odd generation, which no Model has, says so.
        const std::uint32_t generation = slot.generation.load(std::memory_order_acquire);
        for (std::size_t i = 0; i < out.mods.size(); ++i)
            out.mods[i] = slot.mods[i]->load(std::memory_order_acquire);
        out.generation = slot.generation.load(std::memory_order_relaxed) == generation ? generation : 1;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    if (kitRevision_.load(std::memory_order_relaxed) != kitRevision)  // it began meanwhile
        snapshot_ = last;
}

// ---- Audio thread: the callback ----------------------------------------------------------------------------------------

void StickworksProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi)
{
    juce::ScopedNoDenormals noDenormals;
    const int numSamples = buffer.getNumSamples();
    if (numSamples <= 0)
        return;

    // This block's events: the loop's (first, because they decide whose the pedal is), the UI's and the pedal
    // parameter's at sample 0, and MIDI's. Each at its own sample; at the same one they apply in this order.
    eventCount_ = 0;
    droppedNow_ = 0;
    snapshot_.hatPedal = pedalPosition_.load(std::memory_order_relaxed);  // where it is before any of them
    playLoop(numSamples);
    {
        const auto read = uiFifo_.read(uiFifo_.getNumReady());
        read.forEach([this](int index) {
            const KitEvent& e = uiEvents_[std::size_t(index)];
            if (isHatSlot(e.slotIndex) && e.event.type == ModelEventType::Control &&
                e.event.controlId == ControlId::PedalPosition)
                moveUserPedal(0, e.event.velocity);
            else
                addEvent(e.slotIndex, e.event);
        });
    }
    // Also gives the pedal back after a loop, and sends again a move that was dropped.
    readPedalParameter();
    if (!loopHasPedal_)
        routePedal(0, userPedal_);
    // The raw bytes: building a juce::MidiMessage could allocate (SysEx).
    for (const auto metadata : midi)
        routeMidi(std::clamp(metadata.samplePosition, 0, numSamples - 1), metadata.data, metadata.numBytes);
    sortEvents();
    takeSnapshot();

    // This block's samples: rendered here (Step 1), or the worker's block that is due (Step 2). JUCE's macOS backend
    // never delivers a size other than prepareToPlay()'s, so a size that can't be played is a fault: it is silenced
    // and counted, rather than overrun the Models' buffers.
    const std::span<const KitEvent> events(events_.data(), eventCount_);
    bool haveBlock = false;
    if (dispatcher_.isRunning()) {
        jassert(numSamples == int(mixL_.size()));
        haveBlock = dispatcher_.process(mixL_.data(), mixR_.data(), numSamples, events, snapshot_);
    } else if (std::size_t(numSamples) <= mixL_.size()) {
        renderKitBlock(mixL_.data(), mixR_.data(), numSamples, events, snapshot_);
        haveBlock = true;
    } else {
        jassertfalse;
        oversizeBlocks_.fetch_add(1, std::memory_order_relaxed);
        droppedNow_ += eventCount_;
    }
    if (droppedNow_ != 0)
        droppedEvents_.fetch_add(droppedNow_, std::memory_order_relaxed);
    if (haveBlock)
        playMix(buffer, numSamples);
    else {
        buffer.clear();
        updateMasterPeaks(0.0f, 0.0f, numSamples);
    }
}

void StickworksProcessor::updateMasterPeaks(float left, float right, int numSamples) noexcept
{
    const float release = std::exp(-6.907755f * float(numSamples) / float(std::max(1.0, preparedSampleRate_)));
    const auto update = [release](std::atomic<float>& meter, float peak) {
        const float next = std::max(peak, meter.load(std::memory_order_relaxed) * release);
        meter.store(next >= 1e-6f ? next : 0.0f, std::memory_order_relaxed);
    };
    update(masterPeakL_, left);
    update(masterPeakR_, right);
}

// The master gain (ramped across the block), then the safety stage (spec §3 rule 7), on each channel.
void StickworksProcessor::playMix(juce::AudioBuffer<float>& buffer, int numSamples)
{
    const int channels = buffer.getNumChannels();
    if (channels == 1)  // a mono output gets the mean, so a centred slot keeps its level
        for (std::size_t i = 0; i < std::size_t(numSamples); ++i)
            mixL_[i] = 0.5f * (mixL_[i] + mixR_[i]);

    const float targetGain = snapshot_.masterGain;
    drum::OutputFaults faults;
    for (int channel = 0; channel < channels; ++channel) {
        if (channel >= 2) {
            buffer.clear(channel, 0, numSamples);
            continue;
        }
        drum::applyOutputStage(channel == 0 ? mixL_.data() : mixR_.data(), buffer.getWritePointer(channel), numSamples,
                               appliedGain_, targetGain, faults);
    }
    appliedGain_ = targetGain;
    updateMasterPeaks(channels > 0 ? buffer.getMagnitude(0, 0, numSamples) : 0.0f,
                      channels > 1 ? buffer.getMagnitude(1, 0, numSamples) : 0.0f, numSamples);

    if (faults.sanitized != 0)
        sanitized_.fetch_add(faults.sanitized, std::memory_order_relaxed);
    if (faults.limited != 0)
        limited_.fetch_add(faults.limited, std::memory_order_relaxed);
}

StickworksProcessor::Status StickworksProcessor::status() const
{
    Status s;
    s.sampleRate = statusSampleRate_.load(std::memory_order_relaxed);
    s.blockSize = statusBlockSize_.load(std::memory_order_relaxed);
    s.sanitized = sanitized_.load(std::memory_order_relaxed) + mixer_.sanitizedSamples();
    s.limited = limited_.load(std::memory_order_relaxed);

    const BlockDispatcher::Stats worker = dispatcher_.stats();
    s.droppedEvents = droppedEvents_.load(std::memory_order_relaxed) + worker.droppedEvents + mixer_.droppedEvents() +
                      loopPlayer_.droppedEvents();
    s.sizeMismatches = oversizeBlocks_.load(std::memory_order_relaxed) + worker.sizeMismatches;
    s.lateBlocks = worker.lateBlocks;
    s.failedGpuBlocks = mixer_.failedGpuBlocks();
    s.droppedRequests = worker.droppedRequests;
    s.inWorkgroup = worker.inWorkgroup;
    s.dispatch.step = dispatcher_.isRunning() ? 2 : 1;
    s.dispatch.latencyBlocks = appliedLatency_.load(std::memory_order_relaxed);
    if (workerRefused_.load(std::memory_order_relaxed))
        s.dispatchError = "Step 2's real-time worker thread could not start; playing in Step 1";
    return s;
}

juce::AudioProcessorEditor* StickworksProcessor::createEditor()
{
    return new StickworksEditor(*this);
}

// ---- Saved state -------------------------------------------------------------------------------------------------------

namespace {

void setSavedParameter(juce::XmlElement& state, const char* id, float value)
{
    auto* saved = state.getChildByAttribute("id", id);
    if (saved == nullptr) {
        saved = state.createNewChildElement("PARAM");
        saved->setAttribute("id", id);
    }
    saved->setAttribute("value", double(value));
}

} // namespace

void StickworksProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    auto xml = parameters_.copyState().createXml();
    if (!xml)
        return;
    // Whether the loop runs isn't part of a kit: the app would start drumming at its next launch.
    setSavedParameter(*xml, kLoopPlayingId, 0.0f);
    const Dispatch dispatch = requestedDispatch();
    xml->setAttribute(kStateVersionKey, kStateVersion);
    xml->setAttribute(kDispatchStepKey, dispatch.step);
    xml->setAttribute(kLatencyBlocksKey, dispatch.latencyBlocks);
    auto* kit = xml->createNewChildElement(kKitTag);
    for (std::size_t s = 0; s < kSlots; ++s) {
        auto* saved = kit->createNewChildElement(kSlotTag);
        saved->setAttribute(kSlotIdKey, kKitSlots[s].id);
        saved->setAttribute(kSlotModelKey, juce::String(slots_[s].requestedId));
        if (slots_[s].midiNote >= 0)
            saved->setAttribute(kSlotNoteKey, slots_[s].midiNote);
    }
    copyXmlToBinary(*xml, destData);
}

void StickworksProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    const auto xml = getXmlFromBinary(data, sizeInBytes);
    if (!xml || !xml->hasTagName(parameters_.state.getType()))
        return;
    kitName_.clear();
    cancelMidiLearn();
    const Dispatch defaults;
    setDispatch({xml->getIntAttribute(kDispatchStepKey, defaults.step),
                 xml->getIntAttribute(kLatencyBlocksKey, defaults.latencyBlocks)});
    juce::XmlElement* kit = xml->getChildByName(kKitTag);
    if (kit == nullptr || xml->getIntAttribute(kStateVersionKey, 1) < 2) {
        loadLegacyState(*xml);
        stateLoaded_.store(true, std::memory_order_release);
        return;
    }
    if (xml->getIntAttribute(kStateVersionKey) < kFirstMixBusVersion)
        forgetMixBus(*xml);

    std::array<std::string, kSlots> modelIds;
    std::array<int, kSlots> midiNotes{};
    for (std::size_t s = 0; s < kSlots; ++s) {
        const auto* saved = kit->getChildByAttribute(kSlotIdKey, kKitSlots[s].id);
        midiNotes[s] = saved != nullptr ? saved->getIntAttribute(kSlotNoteKey, -1) : -1;
        modelIds[s] = saved != nullptr ? saved->getStringAttribute(kSlotModelKey).toStdString()
                                       : std::string(drum::defaultModelFor(kKitSlots[s]));
    }
    xml->removeChildElement(kit, true);  // not the parameters' business
    if (xml->getIntAttribute(kStateVersionKey) < kFirstTomTuningVersion)
        forgetTomWires(*xml, modelIds);
    setSavedParameter(*xml, kLoopPlayingId, loopPlaying_->load(std::memory_order_relaxed));  // goes on as it was
    changeKit(modelIds, &midiNotes, [&] {
        parameters_.replaceState(juce::ValueTree::fromXml(*xml));
        stateLoaded_.store(true, std::memory_order_release);
    });
}

// The APVTS knows a slot's modifiers by their places, and two of the toms' mean something else since. Wires that were off
// would tune the bottom head as low as it goes.
void StickworksProcessor::forgetTomWires(juce::XmlElement& state, const std::array<std::string, kSlots>& modelIds)
{
    for (std::size_t s = 0; s < kSlots; ++s) {
        if (!modelIds[s].starts_with("shell_tom_"))
            continue;
        const auto model = drum::ModelRegistry::create(modelIds[s]);
        if (model == nullptr)
            continue;
        const auto specs = model->paramSpecs();
        for (const char* id : {"bottom_head", "evenness"})
            if (const int mod = drum::findParam(specs, id); mod >= 0)
                setSavedParameter(state, slotModId(int(s), mod).toRawUTF8(), specs[std::size_t(mod)].defaultNorm);
    }
}

// Takes the mix bus out of a state that is older than it. Whatever it says there, nobody chose it by ear: the
// parameters go to their defaults, as with every setting that a state doesn't have.
void StickworksProcessor::forgetMixBus(juce::XmlElement& state)
{
    for (const char* id : {kOverheadLevelId, kRoomLevelId, kRoomSizeId, kBusCompAmountId, kDryBypassId, kSympatheticBleedId})
        if (auto* saved = state.getChildByAttribute("id", id))
            state.removeChildElement(saved, true);
}

// The single-cymbal app's state: its sliders, in physical units. They become the crash's (cym_0) and the master gain;
// everything it didn't have goes to its default, so the whole kit is there to play.
void StickworksProcessor::loadLegacyState(const juce::XmlElement& xml)
{
    for (auto* parameter : getParameters())
        parameter->setValueNotifyingHost(parameter->getDefaultValue());
    for (const drum::KitSlotDef& def : kKitSlots) {
        slots_[std::size_t(def.index)].midiNote = -1;
        selectModel(def.index, drum::defaultModelFor(def));
    }
    rebuildNoteMap();

    constexpr int crash = drum::kFirstCymbalSlot;
    const auto specs = activeParamSpecs(crash);
    for (const auto* saved : xml.getChildWithTagNameIterator("PARAM")) {
        if (!saved->hasAttribute("value"))
            continue;  // JUCE leaves it out of a parameter that is at its default
        const std::string id = saved->getStringAttribute("id").toStdString();
        const auto value = float(saved->getDoubleAttribute("value"));
        if (id == "outputGain")
            setParameterValue(kMasterGainId, value);
        else if (id == "strikeVelocity")
            setParameterValue(kVelocityId, value);
        else if (id == "decay")
            setParameterValue(slotParamId(crash, "decay"), value);
        else if (const int mod = drum::findParam(specs, id); mod >= 0) {
            // As that app had it: a slider this near its default, which JUCE had rounded, is at its default.
            const drum::ParamSpec& spec = specs[std::size_t(mod)];
            const bool atDefault = std::abs(value - spec.fromNorm(spec.defaultNorm)) < 1e-4f;
            setParameterValue(slotModId(crash, mod), atDefault ? spec.defaultNorm : spec.toNorm(value));
        }
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new StickworksProcessor();
}
