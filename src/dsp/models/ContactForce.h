#pragma once

// Hunt-Crossley nonlinear stick contact force (F = k x^(3/2) (1 + lambda x'); J. Appl. Mech. 42, 1975)
// and ring-buffered ForceQueue shared by CowbellModel and Wg1dPercModel. Only prepare() allocates.

#include "ModalCymbal.h"  // unitUniform()

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace drum::models {

class ContactForce {
public:
    static constexpr double kLongestSeconds = 0.008;
    // `roughness` is the noise's size per sample at this rate; makeContact() scales it to keep the same power per Hz
    // at any other.
    static constexpr double kRoughnessQuotedAtHz = 48000.0;

    void prepare(double sampleRate)
    {
        sampleRate_ = sampleRate;
        pulse_.assign(std::size_t(std::ceil(kLongestSeconds * sampleRate)) + 2, 0.0f);
    }

    // Integrates a unit-sum per-sample impulse for one stick bounce (returns empty span if strength/seconds <= 0).
    // `roughness` adds tip-grain white noise scaled to constant power/Hz across sample rates.
    std::span<const float> makeContact(double strength, double seconds, double roughness, std::uint32_t seed)
    {
        if (!(strength > 0.0) || !(seconds > 0.0) || pulse_.empty())
            return {};
        constexpr double kDamping = 0.6;  // lambda: a full-strength stick leaves at 0.7 of its speed
        const double v0 = std::clamp(strength, 1e-3, 1.0);
        // Undamped, the contact lasts 3.218 k^(-2/5) v0^(-1/5): integrate x'^2 = v0^2 - (4/5) k x^(5/2).
        const double k = std::pow(3.218 / seconds, 2.5);
        const double dt = 1.0 / sampleRate_;
        const int substeps = std::max(1, int(std::ceil(64.0 * dt / seconds)));
        const double h = dt / substeps;
        const auto force = [k](double at, double speed) {
            return at > 0.0 ? k * at * std::sqrt(at) * (1.0 + kDamping * speed) : 0.0;
        };
        double x = 0.0, v = v0, sum = 0.0;
        std::size_t length = 0;
        while (length < pulse_.size() && (length == 0 || x > 0.0)) {
            double impulse = 0.0;
            for (int s = 0; s < substeps; ++s) {  // the midpoint rule
                const double f = force(x + 0.5 * h * v, v - 0.5 * h * force(x, v));
                x += h * (v - 0.5 * h * f);
                v -= h * f;
                impulse += h * f;
            }
            pulse_[length++] = float(impulse);
            sum += impulse;
        }
        if (!(sum > 0.0))
            return {};
        const double noise = roughness * std::sqrt(sampleRate_ / kRoughnessQuotedAtHz);
        std::uint32_t state = seed * 0x9E3779B9u + 0x7F4A7C15u;
        for (std::size_t n = 0; n < length; ++n) {
            const double white = double(cymbal::unitUniform(state));  // zero mean, unit variance
            pulse_[n] = float(double(pulse_[n]) / sum * (1.0 + noise * white));
        }
        return {pulse_.data(), length};
    }

private:
    double sampleRate_ = 48000.0;
    std::vector<float> pulse_;
};

// Forces yet to come, summed: what a Strike adds now carries on into later blocks, and Strikes overlap.
class ForceQueue {
public:
    // Room for a contact that starts up to `longestDelay` seconds from now.
    void prepare(double sampleRate, double longestDelay)
    {
        std::size_t size = 1;
        while (size < std::size_t(std::ceil((longestDelay + ContactForce::kLongestSeconds) * sampleRate)) + 8)
            size <<= 1;
        ring_.assign(size, 0.0f);
        reset();
    }
    void reset()
    {
        std::fill(ring_.begin(), ring_.end(), 0.0f);
        at_ = 0;
        pending_ = 0;
    }

    // Adds gain * contact, starting `delay` samples from the next one read, between samples if need be.
    void add(std::span<const float> contact, double gain, double delay = 0.0)
    {
        if (contact.empty() || ring_.empty())
            return;
        const double whole = std::floor(std::max(0.0, delay));
        const float late = float(gain * (std::max(0.0, delay) - whole)), early = float(gain) - late;
        const std::size_t start = std::size_t(whole);
        if (start + contact.size() + 1 > ring_.size())
            return;
        for (std::size_t n = 0; n < contact.size(); ++n) {
            slot(start + n) += early * contact[n];
            slot(start + n + 1) += late * contact[n];
        }
        pending_ = std::max(pending_, start + contact.size() + 1);
    }

    bool pending() const { return pending_ > 0; }

    void read(float* out, int len)
    {
        for (int n = 0; n < len; ++n) {
            out[n] = ring_[at_];
            ring_[at_] = 0.0f;
            at_ = (at_ + 1) & (ring_.size() - 1);
        }
        pending_ -= std::min(pending_, std::size_t(len));
    }

    void scale(float gain)
    {
        for (std::size_t n = 0; n < pending_; ++n)
            slot(n) *= gain;
    }

private:
    float& slot(std::size_t ahead) { return ring_[(at_ + ahead) & (ring_.size() - 1)]; }

    std::vector<float> ring_;
    std::size_t at_ = 0;
    std::size_t pending_ = 0;
};

} // namespace drum::models
