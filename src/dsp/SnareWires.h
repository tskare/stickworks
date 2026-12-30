#pragma once

// Statistical-energy snare-wire model (Lyon & DeJong, 1995): head motion launches wires into flight;
// delayed landings drive filtered noise hiss and resonant-head knocks. Advances at control rate.

#include "Excitation.h"
#include "ModalBank.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace drum {

class SnareWires {
public:
    static constexpr std::size_t kBands = 3;

    struct Law {
        std::array<double, kBands> hiss{};  // the level of each band
        double hissDecay = 40.0;            // 1/s, at a tension of 0.5
        double aloftSeconds = 0.012;        // how long the wires fly that an energy of 1 threw up,
        double aloftPower = 0.05;           // and with which power of the energy that grows: they are strung, so with a small one
        double landing = 1000.0;            // 1/s: how fast those that come down land
        double throwPower = 1.0;            // what the heads' energy throws up goes with this power of it: at 2, only its peak
        double hissPower = 1.0, knockPower = 1.0;  // how both grow with the energy in flight
    };

    // bands, highPass and lowPass (used twice) shape the hiss. noiseGain: the square root of the noise's draws per
    // the time that the gains are meant for, so that the hiss is as loud at any rate.
    void prepare(double sampleRate, int stepSamples, const Law& law, double noiseGain,
                 const std::array<excitation::Biquad, kBands>& bands, const excitation::Biquad& highPass,
                 const excitation::Biquad& lowPass)
    {
        law_ = law;
        stepSamples_ = double(stepSamples);
        stepSeconds_ = stepSamples_ / sampleRate;
        noiseGain_ = noiseGain;
        coming_.assign(std::size_t(kLongestFlight / stepSeconds_) + 3, 0.0);
        bands_ = bands;
        highPass_ = highPass;
        lowPass_ = {lowPass, lowPass};
        setRing(1.0);
        reset();
    }

    // How long the hiss lasts, a factor: loose wires ring longer.
    void setRing(double factor) { keeps_ = std::exp(-2.0 * law_.hissDecay / factor * stepSeconds_); }

    void reset()
    {
        noise_ = 0x12345678u;
        settle();
    }
    // At rest. The noise runs on.
    void settle()
    {
        std::fill(coming_.begin(), coming_.end(), 0.0);
        aloft_ = 0.0;
        hissing_ = 0.0;
        hiss_ = knock_ = {};
        scaleFilters(0.0);
    }
    void scale(double gain)
    {
        for (double& energy : coming_)
            energy *= gain * gain;
        aloft_ *= gain * gain;
        hissing_ *= gain * gain;
        hiss_.from *= gain;
        hiss_.to *= gain;
        knock_.from *= gain;
        knock_.to *= gain;
        scaleFilters(gain);
    }
    bool still() const
    {
        return std::max({aloft_, hissing_, knock_.to, *std::max_element(coming_.begin(), coming_.end())}) < 1e-12;
    }

    void advance(double shake)
    {
        const double thrown = kFill * stepSeconds_ * std::pow(shake, law_.throwPower);
        const double size = double(coming_.size());
        const double flight = law_.aloftSeconds * std::pow(std::max(shake, 1e-12), law_.aloftPower);
        const double later = std::min(flight, kLongestFlight) / stepSeconds_;
        const double whole = std::floor(later);
        coming_[std::size_t(std::fmod(double(at_) + whole, size))] += thrown * (1.0 - (later - whole));
        coming_[std::size_t(std::fmod(double(at_) + whole + 1.0, size))] += thrown * (later - whole);
        aloft_ += std::exchange(coming_[at_], 0.0);
        at_ = (at_ + 1) % coming_.size();
        const double lands = aloft_ * (1.0 - std::exp(-law_.landing * stepSeconds_));
        const double landing = std::max(aloft_, 1e-9);  // guard negative exponent on 0
        aloft_ -= lands;
        hissing_ = hissing_ * keeps_ + lands * std::pow(landing, law_.hissPower - 1.0);
        hiss_ = {hiss_.to, std::sqrt(hissing_)};
        knock_ = {knock_.to, std::sqrt(lands * std::pow(landing, law_.knockPower - 1.0) / (kKnockRate * stepSeconds_))};
    }

    // The next samples of the step, from its sample `at` on. quiet: a factor on each, the Choke's.
    void render(int at, int count, const double* quiet, float* knocks, float* hiss)
    {
        for (int n = 0; n < count; ++n) {
            const double along = double(at + n) / stepSamples_;
            const double white = draw();
            knocks[n] = float(std::lerp(knock_.from, knock_.to, along) * quiet[n] * draw());
            const double level = std::lerp(hiss_.from, hiss_.to, along) * quiet[n];
            double sum = 0.0;
            for (std::size_t b = 0; b < kBands; ++b)
                sum += law_.hiss[b] * level * bands_[b].process(white);
            hiss[n] = float(lowPass_[1].process(lowPass_[0].process(highPass_.process(sum * noiseGain_))));
        }
    }

private:
    static constexpr double kFill = 100.0;       // 1/s: how fast the heads' energy fills the wires
    static constexpr double kLongestFlight = 0.04; // s
    static constexpr double kKnockRate = 1800.0; // 1/s: the knocks' level is for wires landing at this rate

    struct Glide {
        double from = 0.0, to = 0.0;
    };

    double draw()  // uniform in [-1, 1), from ModalBank's generator
    {
        noise_ = noise_ * ModalBank::kLcgMul + ModalBank::kLcgAdd;
        return double(std::int32_t(noise_ ^ (noise_ >> 16))) / 2147483648.0;
    }
    void scaleFilters(double gain)
    {
        for (excitation::Biquad* filter : {&bands_[0], &bands_[1], &bands_[2], &highPass_, &lowPass_[0], &lowPass_[1]}) {
            filter->z1 *= gain;
            filter->z2 *= gain;
        }
    }

    Law law_{};
    double stepSamples_ = 1.0, stepSeconds_ = 1.0, noiseGain_ = 1.0, keeps_ = 0.0;
    std::vector<double> coming_{0.0, 0.0};  // the wires' energy in flight: what comes down in each of the next steps,
    std::size_t at_ = 0;                    // from this one on,
    double aloft_ = 0.0;                    // what is landing,
    double hissing_ = 0.0;                  // and what is on the head
    Glide hiss_{}, knock_{};
    std::array<excitation::Biquad, kBands> bands_{};
    excitation::Biquad highPass_{};
    std::array<excitation::Biquad, 2> lowPass_{};
    std::uint32_t noise_ = 1;
};

} // namespace drum
