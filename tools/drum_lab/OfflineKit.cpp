#include "OfflineKit.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace drum::lab {

float AppRange::stored(float value) const
{
    // juce::NormalisableRange<float>, to 0..1 and back, twice: once for the parameter's own value and once for the copy
    // of it that the audio thread reads. In float and in this order, so that it rounds alike.
    const float skew = centre > 0.0f ? std::log(0.5f) / std::log((centre - lo) / (hi - lo)) : 1.0f;
    float v = std::clamp(value, lo, hi);
    for (int pass = 0; pass < 2; ++pass) {
        float proportion = std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
        if (skew != 1.0f) {
            proportion = std::pow(proportion, skew);
            if (proportion > 0.0f)
                proportion = std::exp(std::log(proportion) / skew);
        }
        v = std::clamp(lo + (hi - lo) * proportion, lo, hi);
    }
    return v;
}

std::int64_t sampleOfBeat(double beats, float bpm, double sampleRate)
{
    // As MidiLoopPlayer::offsetOf() has it, tolerance included: rounded to the nearest sample instead, every other end
    // would let the next bar's first Strike in.
    return std::int64_t(std::floor(beats * (60.0 * sampleRate) / double(bpm) + 1e-6));
}

OfflineKit::OfflineKit(double sampleRate, int blockSize) : sampleRate_(sampleRate), blockSize_(blockSize)
{
    ids_.fill(std::string(ModelRegistry::kEmptyId));
    left_.resize(std::size_t(blockSize));
    right_.resize(std::size_t(blockSize));
    snapshot_.overheadLevel = kUnitRange.stored(kDefaultMixBus.overheadLevel);
    snapshot_.roomLevel = kUnitRange.stored(kDefaultMixBus.roomLevel);
    snapshot_.roomSize = kUnitRange.stored(kDefaultMixBus.roomSize);
    snapshot_.busCompAmount = kUnitRange.stored(kDefaultMixBus.busCompAmount);
    snapshot_.dryBypass = kDefaultMixBus.dryBypass;
    snapshot_.sympatheticBleed = kUnitRange.stored(kDefaultSympatheticBleed);
    for (const KitSlotDef& def : kKitSlots) {
        SlotBlockParams& p = slot(def.index);
        p.pan = kPanRange.stored(def.defaultPan);
        p.decay = kDecayRange.stored(1.0f);
    }
}

bool OfflineKit::setModel(int slotIndex, std::string_view modelId, std::string* errorOut,
                          std::shared_ptr<const DrumData> data)
{
    auto model = data ? ModelRegistry::createWithDrumData(modelId, std::move(data), errorOut)
                      : ModelRegistry::create(modelId, errorOut);
    if (!model && !ModelRegistry::isEmptyId(modelId))
        return false;
    if (model)
        slot(slotIndex).mods = defaultParamsFor(*model).mods;
    ids_[std::size_t(slotIndex)] = model ? modelId : ModelRegistry::kEmptyId;
    models_[std::size_t(slotIndex)] = std::move(model);
    return true;
}

bool OfflineKit::setDefaultKit(std::string* errorOut)
{
    for (const KitSlotDef& def : kKitSlots)
        if (!setModel(def.index, defaultModelFor(def), errorOut))
            return false;
    return true;
}

bool OfflineKit::setPreset(const KitPreset& preset, std::string* errorOut)
{
    std::array<const KitPresetSlot*, std::size_t(kTotalKitSlots)> lines{};
    for (const KitPresetSlot& line : preset.slots)
        if (const int s = findKitSlot(line.slotId); s >= 0)
            lines[std::size_t(s)] = &line;

    for (const KitSlotDef& def : kKitSlots) {
        const KitPresetSlot empty{.slotId = def.id, .modelId = ModelRegistry::kEmptyId.data()};
        const KitPresetSlot& line = lines[std::size_t(def.index)] != nullptr ? *lines[std::size_t(def.index)] : empty;
        if (!setModel(def.index, line.modelId, errorOut))
            return false;
        SlotBlockParams& p = slot(def.index);
        p.gain = kSlotGainRange.stored(line.gain);
        p.pan = kPanRange.stored(line.pan.value_or(def.defaultPan));
        p.tuneSemitones = kTuneRange.stored(line.tune);
        p.decay = kDecayRange.stored(line.decay);
        p.mute = false;
        p.solo = false;
        if (const DrumModel* m = model(def.index)) {
            const auto specs = m->paramSpecs();
            for (std::size_t i = 0; i < specs.size() && i < p.mods.size(); ++i) {
                std::optional<float> norm;
                for (const KitPresetMod& mod : line.mods)
                    if (std::string_view(mod.id) == specs[i].id)
                        norm = mod.toNorm(specs[i]);
                p.mods[i] = kUnitRange.stored(norm.value_or(specs[i].defaultNorm));
            }
        }
    }
    snapshot_.overheadLevel = kUnitRange.stored(preset.bus.overheadLevel.value_or(kDefaultMixBus.overheadLevel));
    snapshot_.roomLevel = kUnitRange.stored(preset.bus.roomLevel.value_or(kDefaultMixBus.roomLevel));
    snapshot_.roomSize = kUnitRange.stored(preset.bus.roomSize.value_or(kDefaultMixBus.roomSize));
    snapshot_.busCompAmount = kUnitRange.stored(preset.bus.busCompAmount.value_or(kDefaultMixBus.busCompAmount));
    snapshot_.sympatheticBleed = kUnitRange.stored(preset.bus.sympatheticBleed.value_or(kDefaultSympatheticBleed));
    return true;
}

void OfflineKit::start()
{
    for (const auto& model : models_)
        if (model)
            model->prepare(sampleRate_, blockSize_);
    mixer_.prepare(sampleRate_, blockSize_);
    pedal_ = -1.0f;
}

bool OfflineKit::addEvent(int slotIndex, const ModelEvent& event, KitTake& take)
{
    if (events_.size() == kMaxKitEvents) {
        ++take.droppedEvents;
        return false;
    }
    events_.push_back({slotIndex, event});
    if (event.type == ModelEventType::Strike)
        ++take.strikes[std::size_t(slotIndex)];
    return true;
}

// As StickworksProcessor::routePedal(): a position the pedal already has is no event.
void OfflineKit::movePedal(int sampleOffset, float openness, KitTake& take)
{
    if (openness == pedal_)
        return;
    ModelEvent pedal;
    pedal.type = ModelEventType::Control;
    pedal.controlId = ControlId::PedalPosition;
    pedal.sampleOffset = sampleOffset;
    pedal.velocity = openness;
    if (addEvent(kFirstHatSlot, pedal, take))
        pedal_ = openness;
}

void OfflineKit::renderBlock(KitTake& take)
{
    KitSlotModels kit;
    for (std::size_t s = 0; s < kit.size(); ++s) {
        kit[s].model = models_[s].get();
        kit[s].sympathetic = dynamic_cast<SympatheticInput*>(models_[s].get());
    }
    mixer_.renderKitBlock(kit, left_.data(), right_.data(), blockSize_, events_, snapshot_);
    for (std::size_t s = 0; s < kit.size(); ++s)
        take.peak[s] = std::max(take.peak[s], mixer_.slotPeak(int(s)));
    const float gain = snapshot_.masterGain;
    for (auto [mix, out] : {std::pair{&left_, &take.left}, std::pair{&right_, &take.right}}) {
        applyOutputStage(mix->data(), mix->data(), blockSize_, gain, gain, take.output);
        out->insert(out->end(), mix->begin(), mix->end());
    }
}

KitTake OfflineKit::playLoop(int patternIndex, float bpm, float swing, std::int64_t loopSamples, std::int64_t tailSamples)
{
    start();
    MidiLoopPlayer player;
    player.prepare(sampleRate_);
    player.setPattern(patternIndex);
    player.setBpm(double(bpm));
    player.setSwing(double(swing));

    KitTake take;
    const std::int64_t total = loopSamples + tailSamples;
    std::array<LoopOutEvent, kMaxKitEvents> loop;
    for (std::int64_t start = 0; start < total; start += blockSize_) {
        const bool playing = start < loopSamples;
        player.setPlaying(playing);
        snapshot_.hatPedal = pedal_;  // where it is before this block's events
        events_.clear();
        const int count = player.generateBlock(blockSize_, loop);
        for (int i = 0; i < count; ++i) {
            const LoopOutEvent& e = loop[std::size_t(i)];
            if (playing && start + e.sampleOffset >= loopSamples)
                break;
            if (e.isCc4) {
                movePedal(e.sampleOffset, e.velocity, take);
            } else if (const MidiRoute route = routeMidiNote(e.midiNote); route.slotIndex >= 0) {
                ModelEvent strike;
                strike.sampleOffset = e.sampleOffset;
                strike.velocity = e.velocity;
                strike.articulation = route.articulation;
                addEvent(route.slotIndex, strike, take);
            }
        }
        // A loop that stops leaves no pedal behind: the user has none here.
        if (!playing)
            movePedal(0, -1.0f, take);
        renderBlock(take);
    }
    take.droppedEvents += mixer_.droppedEvents() + player.droppedEvents();
    take.sanitized = mixer_.sanitizedSamples();
    take.left.resize(std::size_t(total));
    take.right.resize(std::size_t(total));
    return take;
}

KitTake OfflineKit::playEvents(std::span<const TimedKitEvent> events, std::int64_t totalSamples)
{
    start();
    KitTake take;
    std::size_t next = 0;
    for (std::int64_t start = 0; start < totalSamples; start += blockSize_) {
        snapshot_.hatPedal = pedal_;
        events_.clear();
        for (; next < events.size() && events[next].sample < start + blockSize_; ++next) {
            const KitEvent& e = events[next].event;
            const int offset = int(events[next].sample - start);
            if (e.slotIndex == kFirstHatSlot && e.event.type == ModelEventType::Control &&
                e.event.controlId == ControlId::PedalPosition) {
                movePedal(offset, e.event.velocity, take);
            } else {
                ModelEvent event = e.event;
                event.sampleOffset = offset;
                addEvent(e.slotIndex, event, take);
            }
        }
        renderBlock(take);
    }
    take.droppedEvents += mixer_.droppedEvents();
    take.sanitized = mixer_.sanitizedSamples();
    take.left.resize(std::size_t(totalSamples));
    take.right.resize(std::size_t(totalSamples));
    return take;
}

} // namespace drum::lab
