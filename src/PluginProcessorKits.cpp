// StickworksProcessor's part that deals with whole kits (built-in presets, .drumkit files, and what a saved state has in
// common with them) and with MIDI Learn. Declared, and explained, in PluginProcessor.h.

#include "KitFile.h"
#include "KitPresets.h"
#include "PluginProcessor.h"

#include <algorithm>
#include <cmath>

using drum::kKitSlots;

namespace {

// So that a DAW knows its session has changed: only parameters tell it by themselves.
void tellHost(juce::AudioProcessor& processor)
{
    processor.updateHostDisplay(juce::AudioProcessor::ChangeDetails().withNonParameterStateChanged(true));
}

// A file's value for one of a Model's modifiers, normalized for the slot's parameter. `raw` gives the slot's parameters
// "mod0" to "mod7" as the file has them.
float modFor(const drum::ParamSpec& spec, int index, const KitSetup::Slot& slot, const std::function<float(int)>& raw)
{
    if (slot.mods.empty())
        return raw(index);
    const auto mod = std::find_if(slot.mods.begin(), slot.mods.end(), [&spec](const auto& m) { return m.id == spec.id; });
    if (mod == slot.mods.end())
        return spec.defaultNorm;
    // The parameter's value is the exact one, as long as it still means the same.
    const float allowed = spec.kind == drum::ParamKind::Float ? 1e-4f * (spec.maxValue - spec.minValue) : 0.0f;
    const float norm = raw(mod->index);
    return std::abs(spec.fromNorm(norm) - mod->value) <= allowed ? norm : spec.toNorm(mod->value);
}

} // namespace

// ---- Whole kits --------------------------------------------------------------------------------------------------------

// The audio thread goes on playing the old kit, Models, parameters and all, until the last line. (Unless this is called
// again within a block or two, when the worker may take a Model of the newer kit that much too early.)
void StickworksProcessor::changeKit(const std::array<std::string, kSlots>& modelIds, const std::array<int, kSlots>* midiNotes,
                                 const std::function<void()>& setParameters)
{
    double sampleRate = 0.0;
    int blockSize = 0;
    {
        std::lock_guard<std::mutex> lock(configMutex_);
        sampleRate = preparedSampleRate_;
        blockSize = preparedBlockSize_;
    }
    // Build and prepare the Models first: that takes the longest. A slot that already has the right one keeps it.
    struct NewModel {
        std::string id, error;
        std::unique_ptr<drum::DrumModel> model;
        bool isNew = false;
    };
    std::array<NewModel, kSlots> built;
    for (std::size_t s = 0; s < kSlots; ++s) {
        Slot& slot = slots_[s];
        const std::string modelId = modelIds[s].empty() ? std::string(drum::ModelRegistry::kEmptyId) : modelIds[s];
        const bool hasIt = slot.populated.load(std::memory_order_relaxed) || drum::ModelRegistry::isEmptyId(modelId);
        if (modelId == slot.requestedId && hasIt) {
            slot.error.clear();
            slot.reloadError.clear();
            continue;
        }
        NewModel& b = built[s];
        b.isNew = true;
        b.id = modelId;
        b.model = drum::ModelRegistry::create(modelId, &b.error);
        if (b.model && sampleRate > 0.0)
            b.model->prepare(sampleRate, blockSize);
    }

    // The fence is Boehm's, for sequence locks (docs/BIBLIOGRAPHY.md): a block that reads anything written from here on
    // also finds the revision odd, or changed.
    kitRevision_.fetch_add(1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    std::array<std::unique_ptr<SlotModel>, kSlots> next;
    for (std::size_t s = 0; s < kSlots; ++s)
        if (NewModel& b = built[s]; b.isNew) {
            Slot& slot = slots_[s];
            beginSwap(slot);
            next[s] = makeSlotModel(slot, b.id, std::move(b.model));
            next[s]->preparedRate = sampleRate;
            next[s]->preparedBlock = blockSize;
            if (!b.error.empty()) {  // the slot is empty, but remembers what it should have been
                slot.requestedId = b.id;
                slot.error = b.error;
            }
        }
    setParameters();
    if (midiNotes != nullptr) {
        cancelMidiLearn();
        for (std::size_t s = 0; s < kSlots; ++s) {
            const int note = (*midiNotes)[s];
            slots_[s].midiNote = note >= 0 && note < int(noteMap_.size()) ? note : -1;
            for (std::size_t other = 0; other < s; ++other)  // no two slots with one note, as in setSlotMidiNote()
                if (slots_[other].midiNote == slots_[s].midiNote)
                    slots_[other].midiNote = -1;
        }
        rebuildNoteMap();
    }
    for (std::size_t s = 0; s < kSlots; ++s)
        if (next[s])
            publish(slots_[s], std::move(next[s]));
    kitRevision_.fetch_add(1, std::memory_order_release);
}

void StickworksProcessor::setValues(const std::map<juce::String, float>& values)
{
    for (const auto& [id, value] : values) {
        auto* parameter = parameters_.getParameter(id);
        if (parameter == nullptr || juce::exactlyEqual(parameters_.getRawParameterValue(id)->load(), value))
            continue;
        // The way to 0..1 and back can cost a value its last bit, and JUCE goes it twice. Then one of the nearest others
        // comes back exactly.
        const float norm = parameter->convertTo0to1(value);
        const auto isExact = [&](float n) {
            const float kept = parameter->convertTo0to1(parameter->convertFrom0to1(n));
            return juce::exactlyEqual(parameter->convertFrom0to1(kept), value);
        };
        float best = norm;
        float below = norm;
        float above = norm;
        for (int i = 0; i < 8 && !isExact(best); ++i) {
            below = std::nextafter(below, 0.0f);
            above = std::nextafter(above, 1.0f);
            if (isExact(below))
                best = below;
            else if (isExact(above))
                best = above;
            else
                best = norm;
        }
        parameter->setValueNotifyingHost(best);
    }
}

// ---- Presets

bool StickworksProcessor::loadKitPreset(int presetIndex)
{
    const auto presets = builtInKitPresets();
    if (presetIndex < 0 || presetIndex >= int(presets.size()))
        return false;
    loadKitPreset(presets[std::size_t(presetIndex)]);
    return true;
}

void StickworksProcessor::loadKitPreset(const KitPreset& preset)
{
    // Everything a preset sets is at its default unless the preset says otherwise.
    std::map<juce::String, float> values;
    const auto set = [&](const juce::String& id, std::optional<float> value) {
        if (const auto* p = parameters_.getParameter(id))
            values[id] = value.value_or(p->convertFrom0to1(p->getDefaultValue()));
    };
    std::array<std::string, kSlots> modelIds;
    std::array<const KitPresetSlot*, kSlots> lines{};
    for (const KitPresetSlot& line : preset.slots)
        if (const int s = findKitSlot(line.slotId); s >= 0)  // kitPresetProblems() reports one that isn't
            lines[std::size_t(s)] = &line;
    for (std::size_t s = 0; s < kSlots; ++s) {
        const KitPresetSlot empty{.slotId = kKitSlots[s].id, .modelId = drum::ModelRegistry::kEmptyId.data()};
        const KitPresetSlot& line = lines[s] != nullptr ? *lines[s] : empty;
        modelIds[s] = line.modelId;
        set(slotParamId(int(s), "gain"), line.gain);
        set(slotParamId(int(s), "pan"), line.pan);
        set(slotParamId(int(s), "tune"), line.tune);
        set(slotParamId(int(s), "decay"), line.decay);
        set(slotParamId(int(s), "mute"), {});
        set(slotParamId(int(s), "solo"), {});
    }
    set(kOverheadLevelId, preset.bus.overheadLevel);
    set(kRoomLevelId, preset.bus.roomLevel);
    set(kRoomSizeId, preset.bus.roomSize);
    set(kBusCompAmountId, preset.bus.busCompAmount);
    set(kSympatheticBleedId, preset.bus.sympatheticBleed);

    changeKit(modelIds, nullptr, [&] {
        for (std::size_t s = 0; s < kSlots; ++s)
            for (std::size_t i = 0; i < slots_[s].specCount; ++i) {
                const drum::ParamSpec& spec = slots_[s].specs[i];
                std::optional<float> norm;
                if (lines[s] != nullptr)
                    for (const KitPresetMod& mod : lines[s]->mods)
                        if (std::string_view(mod.id) == spec.id)
                            norm = mod.toNorm(spec);
                values[slotModId(int(s), int(i))] = norm.value_or(spec.defaultNorm);
            }
        setValues(values);
    });
    rememberKit(preset.name);
    tellHost(*this);
}

// ---- Files

KitSetup StickworksProcessor::currentKit() const
{
    KitSetup setup;
    for (std::size_t s = 0; s < kSlots; ++s) {
        const Slot& slot = slots_[s];
        KitSetup::Slot& saved = setup.slots[s];
        saved.modelId = slot.requestedId;
        saved.midiNote = slot.midiNote;
        for (std::size_t i = 0; i < slot.specCount; ++i)
            saved.mods.push_back({int(i), slot.specs[i].id, slot.specs[i].fromNorm(slot.mods[i]->load())});
    }
    for (const auto* parameter : getParameters())
        if (const auto* p = dynamic_cast<const juce::AudioProcessorParameterWithID*>(parameter))
            setup.parameters[p->paramID] = parameters_.getRawParameterValue(p->paramID)->load();
    setup.parameters.erase(kLoopPlayingId);
    return setup;
}

bool StickworksProcessor::saveKitToFile(const juce::File& file, juce::String& error)
{
    error.clear();
    // Into a new file first, so that a disk that is full, say, doesn't cost the kit that was there.
    juce::TemporaryFile temporary(file);
    const juce::String text = KitFile::write(currentKit());
    if (!temporary.getFile().replaceWithData(text.toRawUTF8(), text.getNumBytesAsUTF8()) ||
        !temporary.overwriteTargetFileWithTemporary()) {
        error = "it can't be written";
        return false;
    }
    rememberKit(file.getFileName());
    return true;
}

bool StickworksProcessor::loadKitFromFile(const juce::File& file, juce::String& error)
{
    error.clear();
    juce::MemoryBlock data;
    if (file.getSize() > juce::int64(KitFile::kMaxBytes)) {
        error = "it is far too big for a kit file";
        return false;
    }
    if (!file.existsAsFile() || !file.loadFileAsData(data)) {
        error = "it can't be opened";
        return false;
    }
    auto setup = KitFile::read(data, parameters_, error);
    if (!setup)
        return false;

    auto& values = setup->parameters;
    // The custom loop itself isn't in the file. Without one here, picking it would silence a loop that plays.
    if (juce::roundToInt(values[kLoopPatternId]) == drum::kCustomLoopPattern && customLoopName_.isEmpty())
        for (const char* id : {kLoopPatternId, kLoopBpmId, kLoopSwingId})
            values.erase(id);
    std::array<std::string, kSlots> modelIds;
    std::array<int, kSlots> midiNotes{};
    for (std::size_t s = 0; s < kSlots; ++s) {
        modelIds[s] = setup->slots[s].modelId;
        midiNotes[s] = setup->slots[s].midiNote;
    }
    changeKit(modelIds, &midiNotes, [&] {
        const auto saved = values;
        for (std::size_t s = 0; s < kSlots; ++s)
            for (std::size_t i = 0; i < slots_[s].specCount; ++i)
                values[slotModId(int(s), int(i))] = modFor(slots_[s].specs[i], int(i), setup->slots[s], [&](int mod) {
                    return saved.at(slotModId(int(s), mod));
                });
        setValues(values);
        stateLoaded_.store(true, std::memory_order_release);  // the pedal starts over, as with a loaded state
    });
    rememberKit(file.getFileName());
    tellHost(*this);
    return true;
}

// ---- What the window shows

std::vector<float> StickworksProcessor::kitValues() const
{
    std::vector<float> values;
    values.reserve(kSlots * (6 + drum::kMaxModelMods) + 5);
    for (const Slot& slot : slots_) {
        for (const auto* value : {slot.gain, slot.pan, slot.tune, slot.decay, slot.mute, slot.solo})
            values.push_back(value->load(std::memory_order_relaxed));
        for (const auto* value : slot.mods)
            values.push_back(value->load(std::memory_order_relaxed));
    }
    for (const auto* value : {overheadLevel_, roomLevel_, roomSize_, busCompAmount_, sympatheticBleed_})
        values.push_back(value->load(std::memory_order_relaxed));
    return values;
}

void StickworksProcessor::rememberKit(const juce::String& name)
{
    kitName_ = name;
    loadedValues_ = kitValues();
    for (std::size_t s = 0; s < kSlots; ++s)
        loadedSlots_[s] = {slots_[s].requestedId, slots_[s].midiNote};
}

bool StickworksProcessor::kitEdited() const
{
    if (kitName_.isEmpty())
        return false;
    for (std::size_t s = 0; s < kSlots; ++s)
        if (loadedSlots_[s].first != slots_[s].requestedId || loadedSlots_[s].second != slots_[s].midiNote)
            return true;
    return loadedValues_ != kitValues();
}

// ---- MIDI Learn ----------------------------------------------------------------------------------------------------------

void StickworksProcessor::startMidiLearn(int slotIndex)
{
    if (slotAt(slotIndex) != nullptr)
        midiLearn_.store(kLearnWaiting | std::uint32_t(slotIndex), std::memory_order_release);
}

void StickworksProcessor::cancelMidiLearn()
{
    midiLearn_.store(0, std::memory_order_release);
}

int StickworksProcessor::midiLearnSlot() const
{
    const std::uint32_t learn = midiLearn_.load(std::memory_order_acquire);
    return learn != 0 ? learnSlot(learn) : -1;
}

bool StickworksProcessor::learnNote(int sampleOffset, juce::uint8 midiNote, float velocity) noexcept
{
    std::uint32_t learn = midiLearn_.load(std::memory_order_acquire);
    if ((learn & kLearnWaiting) == 0)
        return false;
    const std::uint32_t slotIndex = std::uint32_t(learnSlot(learn));
    // Single CAS attempt: if the message thread cancelled or reassigned learn, treat as a normal note.
    if (!midiLearn_.compare_exchange_strong(learn, packLearnCaught(slotIndex, midiNote),
                                            std::memory_order_acq_rel, std::memory_order_relaxed))
        return false;
    drum::ModelEvent strike;
    strike.type = drum::ModelEventType::Strike;
    strike.sampleOffset = sampleOffset;
    strike.velocity = velocity;
    strike.articulation = drum::routeMidiNote(kKitSlots[slotIndex].defaultMidiNote).articulation;
    addEvent(int(slotIndex), strike);
    return true;
}

void StickworksProcessor::applyLearnedNote()
{
    const std::uint32_t learn = midiLearn_.load(std::memory_order_acquire);
    // Audio thread never modifies a caught word, so clearing it here is race-free.
    if ((learn & kLearnCaught) == 0)
        return;
    midiLearn_.store(0, std::memory_order_release);
    const int slotIndex = learnSlot(learn);
    const int midiNote = learnNoteNumber(learn);
    const int before = midiNoteSlot(midiNote);
    setSlotMidiNote(slotIndex, midiNote);
    lastLearned_ = {slotIndex, midiNote, before != slotIndex ? before : -1, lastLearned_.count + 1};
    tellHost(*this);
}
