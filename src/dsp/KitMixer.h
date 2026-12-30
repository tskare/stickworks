#pragma once

// Renders all kit slots into mono buffers (batched GPU + overlapped CPU, snare last for sympathetic bleed),
// then applies ramped gain/pan/mute/solo and the stereo mix bus. Shared by Standalone and offline tools.

#include "DrumModel.h"
#include "KitLayout.h"
#include "KitMixBus.h"
#include "KitRenderer.h"
#include "ShellModel.h"
#include "SympatheticBleed.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace drum {

struct KitEvent {
    int slotIndex = 0;
    ModelEvent event;
};

inline constexpr std::size_t kMaxKitEvents = 128;

struct SlotBlockParams {
    float gain = 1.0f;
    float pan = 0.0f;
    float tuneSemitones = 0.0f;
    float decay = 1.0f;
    std::array<float, kMaxModelMods> mods{};
    std::uint32_t generation = 0;  // host-owned swap sequence number; unused by KitMixer
    bool mute = false;
    bool solo = false;
};

struct KitBlockSnapshot {
    std::array<SlotBlockParams, std::size_t(kTotalKitSlots)> slots{};
    float masterGain = 0.25f;  // passed in ModelParams::outputGain; applied by host after mixing
    float hatPedal = -1.0f;    // initial pedal position at block start (< 0 = no pedal)
    float overheadLevel = 0.0f;
    float roomLevel = 0.0f;
    float roomSize = 0.5f;
    float busCompAmount = 0.0f;
    float sympatheticBleed = 0.0f;
    bool dryBypass = false;
};

static_assert(std::is_trivially_copyable_v<KitEvent> && std::is_trivially_copyable_v<KitBlockSnapshot>);

struct KitSlotModel {
    DrumModel* model = nullptr;
    const std::array<float, kMaxModelMods>* mods = nullptr;  // if null, uses snapshot's mods
    bool isNew = false;
    // Outgoing model on a swap block: rendered with no events and faded out over the block to avoid clicks.
    DrumModel* outgoing = nullptr;
    const std::array<float, kMaxModelMods>* outgoingMods = nullptr;
    SympatheticInput* sympathetic = nullptr;  // snare slot only
};

using KitSlotModels = std::array<KitSlotModel, std::size_t(kTotalKitSlots)>;

struct StereoGain {
    float left = 0.0f;
    float right = 0.0f;
};

// Constant-power sine/cosine pan normalized to unity at center (left^2 + right^2 = 2 * gain^2).
StereoGain panGains(float gain, float pan) noexcept;

class KitMixer {
public:
    void prepare(double sampleRate, int maxBlockSize);
    void setGpuBatching(bool on) { gpu_.setBatching(on); }

    // Renders one stereo block into outL/outR[0..numSamples). Allocation- and lock-free.
    // Skips idle slots with no events; keeps muted slots ringing; sanitizes NaN/Inf per slot before mixing.
    void renderKitBlock(const KitSlotModels& kit, float* outL, float* outR, int numSamples,
                        std::span<const KitEvent> events, const KitBlockSnapshot& snapshot);

    // Post-gain/mute/solo linear slot peak with kMeterFallDbPerSecond decay (thread-safe).
    float slotPeak(int slotIndex) const noexcept;
    std::uint64_t sanitizedSamples() const noexcept { return sanitized_.load(std::memory_order_relaxed); }
    std::uint64_t droppedEvents() const noexcept { return dropped_.load(std::memory_order_relaxed); }
    std::uint64_t failedGpuBlocks() const noexcept { return gpu_.failedBlocks(); }

    static constexpr float kMeterFallDbPerSecond = 60.0f;

private:
    static constexpr std::size_t kSlots = std::size_t(kTotalKitSlots);

    // One Model's render() call.
    struct Render {
        DrumModel* model = nullptr;
        float* out = nullptr;
        std::span<const ModelEvent> events;
        ModelParams params;
    };

    // The snare renders last, because it hears the kick and the toms of the same block (SympatheticBleed.h).
    static constexpr std::size_t kSnareSlot = SympatheticBleed::kTargetSlot;
    static constexpr bool isSnareSource(std::size_t slot) { return slot < 5 && slot != kSnareSlot; }  // kick and toms

    void renderSlots(const KitSlotModels& kit, int numSamples, std::span<const KitEvent> events,
                     const KitBlockSnapshot& snapshot);
    bool startSlot(std::size_t s, const KitSlotModel& slot, int numSamples, std::span<const KitEvent> events,
                   const KitBlockSnapshot& snapshot);
    void catchUp(std::size_t s, const KitSlotModel& slot, const ModelParams& params);
    void renderOnCpu(std::size_t first, std::size_t end, int numSamples);
    void endSlot(std::size_t s, int numSamples);
    void mixSlots(float* outL, float* outR, int numSamples, const KitBlockSnapshot& snapshot);
    std::span<const ModelEvent> eventsFor(std::size_t slot, bool tellPedal, std::span<const KitEvent> events,
                                          const KitBlockSnapshot& snapshot);
    float peakOfSanitized(float* samples, int numSamples);
    float* mono(std::size_t slot) { return mono_.data() + slot * std::size_t(maxBlockSize_); }
    float* outgoing(std::size_t slot) { return mono(kSlots + slot); }

    int maxBlockSize_ = 0;
    double meterFallPerSample_ = 0.0;  // in nepers
    bool firstBlock_ = true;           // since prepare(): no ramp from a gain nobody heard

    KitRenderer gpu_;
    std::vector<float> mono_;  // one block per slot, then one per slot for its outgoing Model
    // All the slots' events, slot by slot; the pedal's position comes on top, for each hi-hat.
    std::array<ModelEvent, kMaxKitEvents + std::size_t(kNumHatSlots)> slotEvents_{};
    std::size_t slotEventCount_ = 0;
    std::array<Render, 2 * kSlots> cpuRenders_{};  // the block's CPU Models: in slot order, but the snare's last
    std::size_t cpuCount_ = 0;
    std::array<bool, kSlots> fading_{};  // whether the slot's outgoing Model renders in this block

    // Models count their control steps in render(). What an idle one missed of them is made up for when it wakes, so that
    // its steps fall on the same samples whatever the block size: catchUp(). Every Model's steps divide kControlSpan, or
    // else start over at the Strike that wakes it.
    static constexpr int kControlSpan = 256;
    std::array<int, kSlots> skipped_{};  // samples since the slot's Model rendered last, modulo kControlSpan

    std::array<bool, kSlots> sounding_{};     // whether the slot rendered anything in this block
    std::array<float, kSlots> blockPeak_{};   // of its mono block
    std::array<StereoGain, kSlots> applied_{};  // where the last block's ramp ended
    std::array<float, kSlots> appliedGain_{};   // the same before the pan
    std::array<std::atomic<float>, kSlots> peak_{};

    SympatheticBleed bleed_;
    KitMixBus bus_;

    std::atomic<std::uint64_t> sanitized_{0};
    std::atomic<std::uint64_t> dropped_{0};
};

} // namespace drum
