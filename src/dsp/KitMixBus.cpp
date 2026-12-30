#include "KitMixBus.h"

#include "KitLayout.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>

namespace drum {
namespace {

constexpr double kSpeedOfSound = 343.0;  // m/s at 20 C

// 3D positions in metres relative to snare center (x right, y forward, z up; drummer's perspective).
struct Place {
    double x, y, z;
};
constexpr Place kMics[2] = {{-0.45, 0.25, 0.84}, {0.45, 0.25, 0.84}};
constexpr std::array<Place, std::size_t(kTotalKitSlots)> kPlaces{{
    {0.00, 0.42, -0.22},                                                   // kick
    {-0.10, 0.00, 0.00},                                                   // snare
    {-0.18, 0.40, 0.18}, {0.15, 0.40, 0.18}, {0.36, 0.02, 0.00},           // high, mid and floor tom
    {0.05, 0.55, 0.10},  {-0.05, 0.60, 0.05}, {0.10, 0.62, 0.15}, {-0.12, 0.58, 0.12}, {0.00, 0.65, 0.00},
    {-0.48, 0.15, 0.15},                                                   // hi-hat
    {-0.42, 0.50, 0.42}, {0.52, 0.32, 0.25}, {0.40, 0.55, 0.45},           // crash 1, ride, crash 2
    {-0.05, 0.55, 0.38}, {0.08, 0.60, 0.42}, {-0.12, 0.62, 0.40}, {0.14, 0.52, 0.40}, {0.00, 0.68, 0.44},
    {-0.08, 0.70, 0.36}, {0.10, 0.70, 0.38},
    {0.15, 0.50, 0.25},                                                    // cowbell
    {0.05, 0.45, 0.25},  {-0.06, 0.48, 0.28}, {0.00, 0.40, 0.30},
}};

constexpr double kAirDbPerMetre = 3.0;
constexpr double kAirHz = 6000.0;
constexpr double kOverheadHighPassHz = 300.0;  // keeps low-end phase coherent with close mics
constexpr double kOverheadGain = 1.0;

// Drum bus compressor (dBFS pre-masterGain).
constexpr float kThresholdDb = -14.0f;
constexpr float kKneeDb = 8.0f;
constexpr float kRatio = 3.0f;
constexpr float kKneeStart = 0.125f;  // -18 dB (bottom of knee)
constexpr double kAttack = 0.010;
constexpr double kRelease = 0.080;
constexpr double kAveraging = 0.4;    // program-dependent auto-release averaging window (s)
constexpr float kHeld = 0.5f;
constexpr float kMakeupDb = 1.3f;
constexpr float kSaturation = 0.4f;   // ~1% 3rd harmonic at 0 dBFS

// Soft-knee gain reduction in dB (Giannoulis, Massberg & Reiss, JAES 2012).
float reductionFor(float levelDb) noexcept
{
    constexpr float slope = 1.0f - 1.0f / kRatio;
    const float over = levelDb - kThresholdDb;
    if (over <= -0.5f * kKneeDb)
        return 0.0f;
    if (over >= 0.5f * kKneeDb)
        return slope * over;
    const float into = over + 0.5f * kKneeDb;
    return slope * into * into / (2.0f * kKneeDb);
}

constexpr float kSilence = 1e-7f;  // -140 dB

float peakOf(const std::vector<float>& x, int numSamples) noexcept
{
    float peak = 0.0f;
    for (std::size_t n = 0; n < std::size_t(numSamples); ++n)
        peak = std::max(peak, std::fabs(x[n]));
    return peak;
}

// 0 if every sample is a number, else NaN.
float faultIn(const std::vector<float>& x, int numSamples) noexcept
{
    float sum = 0.0f;
    for (std::size_t n = 0; n < std::size_t(numSamples); ++n)
        sum += 0.0f * x[n];
    return sum;
}

// A first-order low-pass by the bilinear transform. In a Biquad, whose second order goes unused.
excitation::Biquad onePole(double hz, double sampleRate)
{
    const double k = std::tan(std::numbers::pi * std::min(hz, 0.45 * sampleRate) / sampleRate);
    excitation::Biquad q;
    q.b0 = q.b1 = k / (1.0 + k);
    q.a1 = (k - 1.0) / (k + 1.0);
    return q;
}

// Modified Bessel function I0 for the Kaiser window (libc++ lacks std::cyl_bessel_i).
double besselI0(double x) noexcept
{
    double sum = 1.0;
    double term = 1.0;
    for (int k = 1; term > 1e-12 * sum; ++k) {
        term *= 0.25 * x * x / double(k * k);
        sum += term;
    }
    return sum;
}

float unit(float value) noexcept { return std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : 0.0f; }

} // namespace

OverheadPaths overheadPaths(int slotIndex) noexcept
{
    const auto to = [&](const Place& mic) {
        const Place& drum = kPlaces[std::size_t(slotIndex)];
        const double metres = std::hypot(drum.x - mic.x, drum.y - mic.y, drum.z - mic.z);
        return MicPath{metres / kSpeedOfSound, 1.0 / metres, std::pow(10.0, -kAirDbPerMetre * metres / 20.0)};
    };
    return slotIndex >= 0 && slotIndex < kTotalKitSlots ? OverheadPaths{to(kMics[0]), to(kMics[1])} : OverheadPaths{};
}

void KitMixBus::prepare(double sampleRate, int maxBlockSize)
{
    ready_ = sampleRate > 0.0 && maxBlockSize > 0;
    if (!ready_)
        return;
    maxBlockSize_ = maxBlockSize;
    const auto block = std::size_t(maxBlockSize);
    const int smoothing = std::max(1, int(std::lround(kSmoothing * sampleRate)));
    for (LinearRamp* ramp : {&overhead_, &room_, &comp_, &wet_})
        ramp->setLength(smoothing);

    // The overheads' delays fall between samples, by an amount that depends on the sample rate; rounded, they would shift
    // the stereo image with it. A windowed sinc plays them where they are (T. I. Laakso et al., "Splitting the unit
    // delay", IEEE Signal Process. Mag. 13(1), 1996; docs/BIBLIOGRAPHY.md), and its own delay is part of theirs.
    paths_.resize(std::size_t(kTotalKitSlots));
    history_ = 0;
    for (int s = 0; s < kTotalKitSlots; ++s) {
        const OverheadPaths ways = overheadPaths(s);
        for (std::size_t mic = 0; mic < 2; ++mic) {
            const MicPath& way = mic == 0 ? ways.left : ways.right;
            Path& path = paths_[std::size_t(s)][mic];
            const double samples = way.seconds * sampleRate;
            const int middle = std::max(kTaps / 2 - 1, int(std::floor(samples)));  // the last tap at or before it
            path.delay = middle - (kTaps / 2 - 1);
            double sum = 0.0;
            std::array<double, kTaps> taps{};
            for (int k = 0; k < kTaps; ++k) {
                const double x = double(path.delay + k) - samples;
                const double edge = std::max(0.0, 1.0 - std::pow(x / (0.5 * kTaps), 2));
                const double sinc = std::fabs(x) < 1e-9 ? 1.0 : std::sin(std::numbers::pi * x) / (std::numbers::pi * x);
                taps[std::size_t(k)] = sinc * besselI0(6.0 * std::sqrt(edge));  // Kaiser's, beta = 6
                sum += taps[std::size_t(k)];
            }
            for (std::size_t k = 0; k < std::size_t(kTaps); ++k)
                path.taps[k] = float(kOverheadGain * way.gain * taps[k] / sum);
            path.highs = float(way.highGain);
            path.lows = float(1.0 - way.highGain);
            history_ = std::max(history_, path.delay + kTaps - 1);
        }
    }
    for (std::size_t mic = 0; mic < 2; ++mic) {
        arriving_[mic].assign(block + std::size_t(history_), 0.0f);
        arrivingLow_[mic].assign(block + std::size_t(history_), 0.0f);
        overheadOut_[mic].assign(block, 0.0f);
        roomOut_[mic].assign(block, 0.0f);
        mix_[mic].assign(block, 0.0f);
        airLoss_[mic] = onePole(kAirHz, sampleRate);
        overheadHighPass_[mic] = excitation::Biquad::highPass(kOverheadHighPassHz, sampleRate);
    }
    gained_.assign(block + 6, 0.0f);
    delayed_.assign(block + std::size_t(kTaps) - 1, 0.0f);
    ramp_.assign(block, 0.0f);

    reverb_.prepare(sampleRate);
    attack_ = float(std::exp(-1.0 / (kAttack * sampleRate)));
    release_ = float(std::exp(-1.0 / (kRelease * sampleRate)));
    averaging_ = float(std::exp(-1.0 / (kAveraging * sampleRate)));
    sleepAfter_ = int(std::lround(0.25 * sampleRate));
    roomOn_ = compOn_ = false;
    asleep_ = true;
    quiet_ = 0;
    forget(false);
}

void KitMixBus::forget(bool midSound) noexcept
{
    for (std::size_t mic = 0; mic < 2; ++mic) {
        std::fill(arriving_[mic].begin(), arriving_[mic].end(), 0.0f);
        std::fill(arrivingLow_[mic].begin(), arrivingLow_[mic].end(), 0.0f);
        airLoss_[mic].z1 = airLoss_[mic].z2 = 0.0;
        overheadHighPass_[mic].z1 = overheadHighPass_[mic].z2 = 0.0;
    }
    reverb_.restart(midSound);
    reduction_ = average_ = 0.0f;
}

void KitMixBus::beginBlock(const MixBusParams& params, bool first) noexcept
{
    if (!ready_)
        return;
    // Read before the moves: a level that got to 0 and leaves it here has been out, however long the last block was.
    roomOn_ = roomOn_ && !room_.isAt(0.0f);
    compOn_ = compOn_ && !comp_.isAt(0.0f);
    const std::pair<LinearRamp*, float> moves[] = {{&overhead_, unit(params.overheadLevel)},
                                                   {&room_, unit(params.roomLevel)},
                                                   {&comp_, unit(params.busCompAmount)},
                                                   {&wet_, params.dryBypass ? 0.0f : 1.0f}};
    for (const auto& [ramp, target] : moves) {
        if (first)
            ramp->jumpTo(target);
        else
            ramp->moveTo(target);
    }
    reverb_.setSize(unit(params.roomSize));
    // A part that was left out starts from nothing. The room may start in the middle of a sound, so it fades in.
    if (const bool on = !room_.isAt(0.0f); on != roomOn_) {
        roomOn_ = on;
        if (on)
            reverb_.restart(!first && !asleep_);
    }
    if (const bool on = !comp_.isAt(0.0f); on != compOn_) {
        compOn_ = on;
        reduction_ = average_ = 0.0f;
    }
    fed_ = false;
}

void KitMixBus::addSlot(std::size_t slot, const float* mono, int numSamples, float gainFrom, float gainTo) noexcept
{
    if (!ready_ || slot >= paths_.size())
        return;
    fed_ = true;
    if (gainFrom == 0.0f && gainTo == 0.0f)
        return;
    const auto count = std::size_t(numSamples);
    // Between three zeros and three more, so that four taps at a time run over both ends.
    float* const in = gained_.data() + 3;
    const float step = (gainTo - gainFrom) / float(numSamples);
    for (std::size_t n = 0; n < count; ++n)
        in[n] = mono[n] * (gainFrom + step * float(n + 1));
    std::fill_n(in + count, 3, 0.0f);

    const std::size_t length = count + std::size_t(kTaps) - 1;
    for (std::size_t mic = 0; mic < 2; ++mic) {
        const Path& path = paths_[slot][mic];
        std::fill_n(delayed_.data(), length, 0.0f);
        for (std::size_t k = 0; k < std::size_t(kTaps); k += 4) {
            const float a = path.taps[k], b = path.taps[k + 1], c = path.taps[k + 2], d = path.taps[k + 3];
            float* const out = delayed_.data() + k;
            for (std::ptrdiff_t n = 0; n < std::ptrdiff_t(count) + 3; ++n)
                out[n] += a * in[n] + b * in[n - 1] + c * in[n - 2] + d * in[n - 3];
        }
        float* const all = arriving_[mic].data() + path.delay;
        float* const low = arrivingLow_[mic].data() + path.delay;
        for (std::size_t n = 0; n < length; ++n) {
            all[n] += path.highs * delayed_[n];
            low[n] += path.lows * delayed_[n];
        }
    }
}

void KitMixBus::renderOverheads(int numSamples) noexcept
{
    const auto count = std::size_t(numSamples);
    const auto rest = std::size_t(history_);
    for (std::size_t mic = 0; mic < 2; ++mic) {
        float* const all = arriving_[mic].data();
        float* const low = arrivingLow_[mic].data();
        // Shared air-loss lowpass across all slots (each slot only differs in wet/dry ratio).
        for (std::size_t n = 0; n < count; ++n)
            overheadOut_[mic][n] = float(
                overheadHighPass_[mic].process(double(all[n]) + airLoss_[mic].process(double(low[n]))));
        std::copy(all + count, all + count + rest, all);
        std::fill_n(all + rest, count, 0.0f);
        std::copy(low + count, low + count + rest, low);
        std::fill_n(low + rest, count, 0.0f);
    }
}

void KitMixBus::compress(int numSamples) noexcept
{
    comp_.write(ramp_.data(), numSamples);
    float* const left = mix_[0].data();
    float* const right = mix_[1].data();
    float reduction = reduction_;
    float average = average_;
    for (std::size_t n = 0; n < std::size_t(numSamples); ++n) {
        const float amount = ramp_[n];
        // Stereo-linked detector preserves center image.
        const float peak = std::max(std::fabs(left[n]), std::fabs(right[n]));
        const float wanted = peak > kKneeStart ? reductionFor(20.0f * std::log10(peak)) : 0.0f;
        const float target = std::max(wanted, kHeld * average);
        reduction = target + (reduction - target) * (target > reduction ? attack_ : release_);
        average = reduction + (average - reduction) * averaging_;
        const float gain = std::exp2(amount * (kMakeupDb - reduction) * 0.16609640474436813f);  // dB / 6.0206
        const auto saturate = [amount, gain](float s) {
            const float x = s * gain;
            return x + amount * (std::tanh(kSaturation * x) * (1.0f / kSaturation) - x);
        };
        left[n] = saturate(left[n]);
        right[n] = saturate(right[n]);
    }
    reduction_ = reduction;
    average_ = average;
}

void KitMixBus::process(float* left, float* right, int numSamples) noexcept
{
    if (!ready_ || numSamples <= 0)
        return;
    if (fed_ && asleep_) {
        asleep_ = false;
        quiet_ = 0;
    }
    if (asleep_) {  // and nothing to play: the direct sum is silence, and so is the bus
        for (LinearRamp* ramp : {&overhead_, &room_, &comp_, &wet_})
            ramp->skip(numSamples);
        return;
    }

    const auto count = std::size_t(numSamples);
    const std::array<float*, 2> direct{left, right};
    renderOverheads(numSamples);
    if (roomOn_)
        reverb_.process(left, right, roomOut_[0].data(), roomOut_[1].data(), numSamples);
    for (std::size_t c = 0; c < 2; ++c)
        std::copy_n(direct[c], count, mix_[c].data());
    const auto add = [&](LinearRamp& level, const Stereo& part) {
        if (level.isAt(0.0f))
            return;
        level.write(ramp_.data(), numSamples);
        for (std::size_t c = 0; c < 2; ++c)
            for (std::size_t n = 0; n < count; ++n)
                mix_[c][n] += ramp_[n] * part[c][n];
    };
    add(overhead_, overheadOut_);
    if (roomOn_)
        add(room_, roomOut_);
    if (compOn_)
        compress(numSamples);

    if (wet_.isAt(1.0f)) {
        for (std::size_t c = 0; c < 2; ++c)
            std::copy_n(mix_[c].data(), count, direct[c]);
    } else if (!wet_.isAt(0.0f)) {
        wet_.write(ramp_.data(), numSamples);
        for (std::size_t c = 0; c < 2; ++c)
            for (std::size_t n = 0; n < count; ++n)
                if (ramp_[n] >= 1.0f)
                    direct[c][n] = mix_[c][n];
                else if (ramp_[n] > 0.0f)  // or the direct sum stays as it is, to the bit
                    direct[c][n] += ramp_[n] * (mix_[c][n] - direct[c][n]);
    }

    // What went wrong has been played; it must not go round in the room for ever.
    float fault = 0.0f, loudest = 0.0f;
    for (std::size_t c = 0; c < 2; ++c) {
        fault += faultIn(mix_[c], numSamples) + faultIn(overheadOut_[c], numSamples);
        loudest = std::max({loudest, peakOf(overheadOut_[c], numSamples), peakOf(mix_[c], numSamples)});
        if (roomOn_) {
            fault += faultIn(roomOut_[c], numSamples);
            loudest = std::max(loudest, peakOf(roomOut_[c], numSamples));
        }
    }
    if (!(fault == 0.0f && std::isfinite(reduction_ + average_))) {
        forget(true);
        return;
    }
    quiet_ = fed_ || loudest > kSilence ? 0 : quiet_ + numSamples;
    // It forgets the reduction that is left, at a time that depends on the block size: so little that nobody can tell.
    if (quiet_ > sleepAfter_ && reduction_ < 1e-4f) {
        forget(false);
        asleep_ = true;
    }
}

} // namespace drum
