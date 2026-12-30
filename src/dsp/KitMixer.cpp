#include "KitMixer.h"

#include "ScopedFlushDenormals.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <utility>

namespace drum {
namespace {

ModelParams paramsFor(const SlotBlockParams& slot, const std::array<float, kMaxModelMods>* mods, float masterGain)
{
    ModelParams params;
    params.outputGain = masterGain;
    params.tuneSemitones = slot.tuneSemitones;
    params.decay = slot.decay;
    params.mods = mods != nullptr ? *mods : slot.mods;
    return params;
}

// Adds `in`, with its gain going from `from` (the sample before the block) to `to` (the block's last sample).
void addRamped(float* __restrict out, const float* __restrict in, int numSamples, float from, float to) noexcept
{
    if (from == to) {
        if (to != 0.0f)
            for (int i = 0; i < numSamples; ++i)
                out[i] += in[i] * to;
        return;
    }
    const float step = (to - from) / float(numSamples);
    for (int i = 0; i < numSamples; ++i)
        out[i] += in[i] * (from + step * float(i + 1));
}

} // namespace

StereoGain panGains(float gain, float pan) noexcept
{
    // The constant-power sine rule, times sqrt(2) for unity at the centre (JUCE's dsp::Panner has it as sin3dB;
    // docs/BIBLIOGRAPHY.md). In double, so that the centre comes out as exactly 1.
    const double position = 0.5 * (double(std::clamp(pan, -1.0f, 1.0f)) + 1.0);  // 0 = left, 1 = right
    constexpr double quarterTurn = 0.5 * std::numbers::pi;
    return {gain * float(std::numbers::sqrt2 * std::sin(quarterTurn * (1.0 - position))),
            gain * float(std::numbers::sqrt2 * std::sin(quarterTurn * position))};
}

void KitMixer::prepare(double sampleRate, int maxBlockSize)
{
    maxBlockSize_ = std::max(0, maxBlockSize);
    mono_.assign(2 * kSlots * std::size_t(maxBlockSize_), 0.0f);
    meterFallPerSample_ = sampleRate > 0.0 ? double(kMeterFallDbPerSecond) * std::numbers::ln10 / 20.0 / sampleRate : 0.0;
    firstBlock_ = true;
    skipped_.fill(0);
    bleed_.prepare(sampleRate, maxBlockSize_);
    bus_.prepare(sampleRate, maxBlockSize_);
    for (auto& peak : peak_)
        peak.store(0.0f, std::memory_order_relaxed);
}

void KitMixer::renderKitBlock(const KitSlotModels& kit, float* outL, float* outR, int numSamples,
                              std::span<const KitEvent> events, const KitBlockSnapshot& snapshot)
{
    if (numSamples <= 0)
        return;
    if (numSamples > maxBlockSize_) {  // unprepared, or over the prepared maximum
        std::fill_n(outL, numSamples, 0.0f);
        std::fill_n(outR, numSamples, 0.0f);
        dropped_.fetch_add(events.size(), std::memory_order_relaxed);
        return;
    }
    ScopedFlushDenormals flushDenormals;
    if (events.size() > kMaxKitEvents) {
        dropped_.fetch_add(events.size() - kMaxKitEvents, std::memory_order_relaxed);
        events = events.first(kMaxKitEvents);
    }
    renderSlots(kit, numSamples, events, snapshot);
    mixSlots(outL, outR, numSamples, snapshot);
    firstBlock_ = false;
}

void KitMixer::renderSlots(const KitSlotModels& kit, int numSamples, std::span<const KitEvent> events,
                           const KitBlockSnapshot& snapshot)
{
    // Every slot's Models are ready before the one command buffer starts, the snare's included, in case they are GPU
    // Models. The snare's CPU Models come last in the list, and render last: the snare hears the kick and the toms.
    bleed_.beginBlock(snapshot.dryBypass ? 0.0f : snapshot.sympatheticBleed, firstBlock_, numSamples);
    cpuCount_ = 0;
    slotEventCount_ = 0;
    bool sourceOnGpu = false;
    for (std::size_t s = 0; s < kSlots; ++s)
        if (s != kSnareSlot)
            sourceOnGpu |= startSlot(s, kit[s], numSamples, events, snapshot) && isSnareSource(s);
    const std::size_t snaresFirst = cpuCount_;
    startSlot(kSnareSlot, kit[kSnareSlot], numSamples, events, snapshot);

    // The GPU's Models render while the CPU's do.
    gpu_.commit();
    renderOnCpu(0, snaresFirst, numSamples);
    if (sourceOnGpu)
        gpu_.finish();
    for (std::size_t s = 0; s < kSlots; ++s)
        if (isSnareSource(s)) {
            endSlot(s, numSamples);
            bleed_.add(s, mono(s), sounding_[s], snapshot.slots[s].mute, numSamples);
        }
    // What the snare hears is complete. (No GPU Model is a SympatheticInput.)
    const KitSlotModel& snare = kit[kSnareSlot];
    const float* bleed = bleed_.feed(numSamples);
    if (bleed != nullptr && snare.model != nullptr && snare.sympathetic != nullptr) {
        if (!sounding_[kSnareSlot]) {  // idle, but shaken
            const ModelParams params = paramsFor(snapshot.slots[kSnareSlot], snare.mods, snapshot.masterGain);
            catchUp(kSnareSlot, snare, params);  // before it gets the bleed, which its next render() uses up
            cpuRenders_[cpuCount_++] = {snare.model, mono(kSnareSlot), {}, params};
            sounding_[kSnareSlot] = true;
        }
        snare.sympathetic->setSympatheticInput(bleed);
    }
    renderOnCpu(snaresFirst, cpuCount_, numSamples);
    gpu_.finish();
    for (std::size_t s = 0; s < kSlots; ++s)
        if (!isSnareSource(s))
            endSlot(s, numSamples);
}

// Hands a slot's Model, and the one it replaces, to the GPU's batch or to the list for renderOnCpu(). True if the GPU
// has either.
bool KitMixer::startSlot(std::size_t s, const KitSlotModel& slot, int numSamples, std::span<const KitEvent> events,
                         const KitBlockSnapshot& snapshot)
{
    bool onGpu = false;
    const auto start = [&](DrumModel* model, float* out, std::span<const ModelEvent> own,
                           const std::array<float, kMaxModelMods>* mods) {
        const ModelParams params = paramsFor(snapshot.slots[s], mods, snapshot.masterGain);
        if (gpu_.add(*model, out, numSamples, own, params))
            onGpu = true;
        else
            cpuRenders_[cpuCount_++] = {model, out, own, params};
    };

    sounding_[s] = false;
    fading_[s] = false;
    if (slot.isNew)
        skipped_[s] = 0;
    if (slot.model != nullptr) {
        // A hi-hat that is new here, or freshly prepared, doesn't know where the pedal is.
        const bool isHat = int(s) >= kFirstHatSlot && int(s) < kFirstHatSlot + kNumHatSlots;
        const bool tellPedal = isHat && snapshot.hatPedal >= 0.0f && (slot.isNew || firstBlock_);
        const auto own = eventsFor(s, tellPedal, events, snapshot);
        if (!own.empty() || !slot.model->isIdle()) {
            catchUp(s, slot, paramsFor(snapshot.slots[s], slot.mods, snapshot.masterGain));
            start(slot.model, mono(s), own, slot.mods);
            sounding_[s] = true;
        }
    }
    if (slot.outgoing != nullptr && !slot.outgoing->isIdle()) {
        start(slot.outgoing, outgoing(s), {}, slot.outgoingMods);
        fading_[s] = true;
    }
    return onGpu;
}

// Gives an idle Model the silent samples back that it wasn't asked for, up to whole control spans. (An idle GPU Model
// renders silence without a command buffer.) Before the slot's outgoing Model starts, whose block it borrows.
void KitMixer::catchUp(std::size_t s, const KitSlotModel& slot, const ModelParams& params)
{
    int missed = std::exchange(skipped_[s], 0);
    while (missed > 0 && slot.model->isIdle()) {
        const int n = std::min(missed, maxBlockSize_);
        slot.model->render(outgoing(s), n, {}, params);
        missed -= n;
    }
}

void KitMixer::renderOnCpu(std::size_t first, std::size_t end, int numSamples)
{
    for (std::size_t i = first; i < end; ++i)
        cpuRenders_[i].model->render(cpuRenders_[i].out, numSamples, cpuRenders_[i].events, cpuRenders_[i].params);
}

// Once its Models have rendered: fades the outgoing one out, and leaves the slot's sound in its mono block.
void KitMixer::endSlot(std::size_t s, int numSamples)
{
    float* out = mono(s);
    skipped_[s] = sounding_[s] ? 0 : (skipped_[s] + numSamples) % kControlSpan;
    if (fading_[s]) {
        if (!sounding_[s])
            std::fill_n(out, numSamples, 0.0f);
        addRamped(out, outgoing(s), numSamples, 1.0f, 0.0f);
        sounding_[s] = true;
    }
    blockPeak_[s] = sounding_[s] ? peakOfSanitized(out, numSamples) : 0.0f;
}

// The slot's own events, kept until the next block.
std::span<const ModelEvent> KitMixer::eventsFor(std::size_t slot, bool tellPedal, std::span<const KitEvent> events,
                                                const KitBlockSnapshot& snapshot)
{
    const std::size_t first = slotEventCount_;
    if (tellPedal) {
        ModelEvent pedal;
        pedal.type = ModelEventType::Control;
        pedal.controlId = ControlId::PedalPosition;
        pedal.velocity = snapshot.hatPedal;
        slotEvents_[slotEventCount_++] = pedal;
    }
    for (const KitEvent& e : events)
        if (e.slotIndex == int(slot))
            slotEvents_[slotEventCount_++] = e.event;
    return {slotEvents_.data() + first, slotEventCount_ - first};
}

// The block's peak, after replacing the samples that aren't finite. As integers, the magnitudes of floats are in order,
// with Inf and NaN above every number, so one pass finds both.
float KitMixer::peakOfSanitized(float* samples, int numSamples)
{
    const auto magnitude = [](float v) { return std::bit_cast<std::uint32_t>(v) & 0x7fffffffu; };
    constexpr std::uint32_t inf = 0x7f800000u;
    std::uint32_t peak = 0;
    for (int i = 0; i < numSamples; ++i)
        peak = std::max(peak, magnitude(samples[i]));
    if (peak >= inf) {
        std::uint64_t replaced = 0;
        peak = 0;
        for (int i = 0; i < numSamples; ++i) {
            if (magnitude(samples[i]) >= inf) {
                samples[i] = 0.0f;
                ++replaced;
            }
            peak = std::max(peak, magnitude(samples[i]));
        }
        sanitized_.fetch_add(replaced, std::memory_order_relaxed);
    }
    return std::bit_cast<float>(peak);
}

void KitMixer::mixSlots(float* outL, float* outR, int numSamples, const KitBlockSnapshot& snapshot)
{
    std::fill_n(outL, numSamples, 0.0f);
    std::fill_n(outR, numSamples, 0.0f);
    const bool anySolo = std::any_of(snapshot.slots.begin(), snapshot.slots.end(),
                                     [](const SlotBlockParams& slot) { return slot.solo; });
    const auto fall = float(std::exp(-meterFallPerSample_ * numSamples));
    bus_.beginBlock({.overheadLevel = snapshot.overheadLevel, .roomLevel = snapshot.roomLevel, .roomSize = snapshot.roomSize,
                     .busCompAmount = snapshot.busCompAmount, .dryBypass = snapshot.dryBypass}, firstBlock_);

    for (std::size_t s = 0; s < kSlots; ++s) {
        const SlotBlockParams& p = snapshot.slots[s];
        const float gain = !p.mute && (!anySolo || p.solo) ? p.gain : 0.0f;
        const StereoGain target = panGains(gain, p.pan);
        // A skipped slot's gains move on too, so skipping it changes nothing later.
        const StereoGain from = firstBlock_ ? target : applied_[s];
        applied_[s] = target;
        const float gainFrom = firstBlock_ ? gain : appliedGain_[s];
        appliedGain_[s] = gain;
        if (sounding_[s]) {
            addRamped(outL, mono(s), numSamples, from.left, target.left);
            addRamped(outR, mono(s), numSamples, from.right, target.right);
            bus_.addSlot(s, mono(s), numSamples, gainFrom, gain);
        }

        const float held = peak_[s].load(std::memory_order_relaxed) * fall;
        const float peak = std::max(blockPeak_[s] * gain, held);
        peak_[s].store(peak > 1e-5f ? peak : 0.0f, std::memory_order_relaxed);
    }
    bus_.process(outL, outR, numSamples);
}

float KitMixer::slotPeak(int slotIndex) const noexcept
{
    return slotIndex >= 0 && slotIndex < kTotalKitSlots
               ? peak_[std::size_t(slotIndex)].load(std::memory_order_relaxed)
               : 0.0f;
}

} // namespace drum
