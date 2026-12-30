// Parametric modal synthesizer on ModalBank (up to 256 Modes; Bessel Membrane, Chladni Plate, Ideal Bar,
// Power Law, and Random Cluster strategies). Continuous parameters glide smoothly; strategy switches crossfade
// via two alternating halves of the bank. Factory: createParametricModalModel().

#include "DrumModel.h"
#include "ModalBank.h"
#include "ModalCymbal.h"
#include "ScopedFlushDenormals.h"
#include "StrikeForce.h"

#include <math.h>  // jn(): Apple's libc++ has no std::cyl_bessel_j

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace drum::models {
namespace {

constexpr std::size_t kMaxModes = 256;
constexpr std::size_t kRadii = 129;  // the shapes are tabled this finely from center to rim
constexpr double kPickupRadius = 0.55;  // on a disc. A bar is heard at its end, where every Mode moves most

enum Strategy : std::size_t { kBessel, kChladni, kBar, kPowerLaw, kCluster, kStrategies };
constexpr const char* kStrategyNames[] = {"Bessel Membrane", "Chladni Plate", "Ideal Bar", "Power Law", "Random Cluster"};
static_assert(std::size(kStrategyNames) == kStrategies);

// Mode k of a strategy: the logarithm of its frequency over the fundamental's, and its shape along a radius, of unit mean square.
struct ModeLaw {
    std::array<double, kMaxModes> logRatio{};
    std::vector<float> shape = std::vector<float>(kMaxModes * kRadii);
    std::array<float, kMaxModes> pickup{};

    double shapeAt(std::size_t mode, double radius) const
    {
        const double x = std::clamp(radius, 0.0, 1.0) * double(kRadii - 1);
        const std::size_t i = std::min(std::size_t(x), kRadii - 2);
        const double f = x - double(i);
        const float* s = shape.data() + mode * kRadii;
        return (1.0 - f) * double(s[i]) + f * double(s[i + 1]);
    }
    template <class Shape>
    void setShape(std::size_t mode, double pickupRadius, Shape&& at)
    {
        for (std::size_t i = 0; i < kRadii; ++i)
            shape[mode * kRadii + i] = float(at(double(i) / double(kRadii - 1)));
        pickup[mode] = float(shapeAt(mode, pickupRadius));
    }
};

// J_m(k r) cos(m angle), over its root mean square on the disc.
auto discShape(int m, double k)
{
    const double value = jn(m, k), slope = m == 0 ? -jn(1, k) : 0.5 * (jn(m - 1, k) - jn(m + 1, k));
    // The mean of J_m(k r)^2 over the disc, times 1/2 for cos^2 when m > 0.
    const double mean = (slope * slope + (1.0 - double(m * m) / (k * k)) * value * value) * (m == 0 ? 1.0 : 0.5);
    return [m, k, scale = 1.0 / std::sqrt(std::max(mean, 1e-12))](double r) { return scale * jn(m, k * r); };
}

// A fixed draw in [-1, 1], from an index: splitmix64's finalizer.
double draw(std::uint64_t index)
{
    std::uint64_t z = (index + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return double(z >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

struct DiscMode {
    int m;
    double k;      // the wave number times the radius
    double ratio;  // over the lowest Mode's frequency
};

// The kMaxModes lowest, in order.
std::vector<DiscMode> lowest(std::vector<DiscMode> modes)
{
    std::sort(modes.begin(), modes.end(), [](const DiscMode& a, const DiscMode& b) { return a.ratio < b.ratio; });
    modes.resize(kMaxModes);
    return modes;
}

std::vector<DiscMode> membraneModes()
{
    constexpr double kTop = 50.0;  // 310 zeros lie below it
    std::vector<DiscMode> modes;
    for (int m = 0; m < int(kTop); ++m) {
        // J_m's first zero lies above m, and its zeros are more than 2.4 apart.
        double before = std::max(0.5, double(m)), valueBefore = jn(m, before);
        for (double x = before + 0.5; x < kTop; x += 0.5) {
            const double value = jn(m, x);
            if (value * valueBefore < 0.0) {
                double lo = before;
                double hi = x;
                for (int i = 0; i < 50; ++i) {
                    const double middle = 0.5 * (lo + hi);
                    if (jn(m, middle) * valueBefore > 0.0)
                        lo = middle;
                    else
                        hi = middle;
                }
                modes.push_back({m, 0.5 * (lo + hi), 0.0});
            }
            before = x;
            valueBefore = value;
        }
    }
    const double first = modes.front().k;  // m = 0's
    for (DiscMode& mode : modes)
        mode.ratio = mode.k / first;
    return lowest(std::move(modes));
}

std::vector<DiscMode> plateModes()
{
    std::vector<DiscMode> modes;
    // m + 2n = 2 is the lowest: (2, 0) and (0, 1). What lies under it is the plate moving as a whole.
    for (int order = 2; order < 40; ++order)
        for (int n = 0; 2 * n <= order; ++n) {
            const double split = order == 2 && n == 0 ? 0.0 : 0.03 * draw(std::uint64_t(order * 64 + n));
            const double law = 0.25 * double(order * order) * (1.0 + (order == 2 ? std::fabs(split) : split));
            modes.push_back({order - 2 * n, 0.5 * std::numbers::pi * order, law});
        }
    return lowest(std::move(modes));
}

std::array<ModeLaw, kStrategies> buildLaws()
{
    std::array<ModeLaw, kStrategies> laws;
    const std::vector<DiscMode> membrane = membraneModes(), plate = plateModes();

    std::array<double, kMaxModes> cluster{};
    for (std::size_t k = 0; k < kMaxModes; ++k) {
        const double center = std::exp((0.5 + 0.5 * draw(5000 + k / 4)) * std::log(60.0));
        cluster[k] = std::max(1.0, center * (1.0 + 0.015 * draw(6000 + k)));
    }
    cluster[0] = 1.0;
    std::sort(cluster.begin(), cluster.end());

    for (std::size_t k = 0; k < kMaxModes; ++k) {
        laws[kBessel].logRatio[k] = std::log(membrane[k].ratio);
        laws[kBessel].setShape(k, kPickupRadius, discShape(membrane[k].m, membrane[k].k));
        laws[kChladni].logRatio[k] = std::log(plate[k].ratio);
        laws[kChladni].setShape(k, kPickupRadius, discShape(plate[k].m, plate[k].k));
        laws[kPowerLaw].logRatio[k] = std::log(double(k + 1) + (k > 0 ? 0.3 * draw(4000 + k) : 0.0));
        laws[kCluster].logRatio[k] = std::log(cluster[k]);
        for (Strategy s : {kPowerLaw, kCluster}) {
            std::copy_n(laws[kBessel].shape.begin() + std::ptrdiff_t(k * kRadii), kRadii,
                        laws[s].shape.begin() + std::ptrdiff_t(k * kRadii));
            laws[s].pickup[k] = laws[kBessel].pickup[k];
        }

        // The free bar: cosh b cos b = 1, so b tends to (k + 3/2) pi, and Newton's method takes it from there.
        const auto root = [](std::size_t mode) {
            double b = (double(mode) + 1.5) * std::numbers::pi;
            for (int i = 0; i < 20; ++i)
                b -= (std::cos(b) - 1.0 / std::cosh(b)) / (-std::sin(b) + std::tanh(b) / std::cosh(b));
            return b;
        };
        const double b = root(k), b1 = root(0);
        laws[kBar].logRatio[k] = 2.0 * std::log(b / b1);
        // cosh bx + cos bx - s (sinh bx + sin bx), s = (cosh b - cos b) / (sinh b - sin b), with the growing exponentials
        // taken together: apart, they overflow. Its mean square is 1.
        const double e = std::exp(-b), den = 1.0 - e * e - 2.0 * e * std::sin(b);
        const double s = (1.0 + e * e - 2.0 * e * std::cos(b)) / den;
        const double grow = (std::cos(b) - std::sin(b) - e) / den;
        laws[kBar].setShape(k, 1.0, [=](double r) {
            const double x = 0.5 + 0.5 * r;
            return grow * std::exp(b * (x - 1.0)) + 0.5 * (1.0 + s) * std::exp(-b * x) + std::cos(b * x) - s * std::sin(b * x);
        });
    }
    return laws;
}

// Built once, by the first Model.
const std::array<ModeLaw, kStrategies>& laws()
{
    static const std::array<ModeLaw, kStrategies> built = buildLaws();
    return built;
}

enum Mod : std::size_t { kStrategy, kCount, kPitch, kStretch, kStrikeAt, kTilt, kHardness, kRing };

const std::array<ParamSpec, 8>& modSpecs()
{
    static const std::array<ParamSpec, 8> list = {
        withDefault({.id = "strategy", .displayName = "Strategy", .kind = ParamKind::Choice,
                     .tooltip = "Where the Modes sit: a drumhead's, a plate's, a bar's, a power law's, or random groups",
                     .choices = kStrategyNames, .choiceCount = int(kStrategies)},
                    0.0f),
        withDefault({.id = "mode_count", .displayName = "Modes", .minValue = 16.0f, .maxValue = float(kMaxModes),
                     .skewCentre = 72.0f, .tooltip = "How many, from the lowest up"},
                    96.0f),
        withDefault({.id = "pitch", .displayName = "Pitch", .minValue = 30.0f, .maxValue = 1000.0f, .skewCentre = 150.0f,
                     .unit = "Hz", .tooltip = "The lowest Mode's frequency"},
                    110.0f),
        withDefault({.id = "stretch", .displayName = "Stretch", .minValue = 0.5f, .maxValue = 1.6f, .skewCentre = 1.0f,
                     .tooltip = "Spreads the Modes: each frequency ratio to this power. 1 is the law as it stands"},
                    1.0f),
        withDefault({.id = "strike_position", .displayName = "Strike Position", .minValue = 0.0f, .maxValue = 1.0f,
                     .unit = "R", .tooltip = "0 is the center, 1 the rim (or a bar's end). A Mode struck on a node stays silent"},
                    0.3f),
        withDefault({.id = "decay_tilt", .displayName = "Decay Tilt", .minValue = 0.0f, .maxValue = 2.0f,
                     .tooltip = "How much faster high Modes die: decay rate goes as frequency to this power"},
                    0.8f),
        withDefault({.id = "hardness", .displayName = "Hardness", .minValue = 0.0f, .maxValue = 1.0f,
                     .tooltip = "A soft mallet to a hard stick: how short the contact is"},
                    0.6f),
        withDefault({.id = "ring_time", .displayName = "Ring Time", .minValue = 0.1f, .maxValue = 12.0f, .skewCentre = 1.2f,
                     .unit = "s", .tooltip = "How long the lowest Mode takes to fall by 60 dB"},
                    1.2f)};
    return list;
}

class ParametricModalModel final : public DrumModel {
public:
    ParametricModalModel() : laws_(laws()) { modSpecs(); }

    void prepare(double sampleRate, int maxBlockSize) override
    {
        prepared_ = false;
        if (sampleRate <= 0.0 || !std::isfinite(sampleRate) || maxBlockSize <= 0)
            return;
        sampleRate_ = sampleRate;
        maxBlockSize_ = maxBlockSize;
        bank_.prepare({.sampleRate = sampleRate});
        for (ModeRange& half : halves_)
            half = bank_.addModes(std::vector<ModeDef>(kMaxModes));
        for (Contact& contact : contacts_)
            contact.gain = bank_.modeArray();
        choke_.prepare(sampleRate);
        smoothing_ = 1.0 - std::exp(-kControlBlock / (0.012 * sampleRate));
        prepared_ = true;
        reset();
    }

    void reset() override
    {
        bank_.reset();
        placed_ = {};  // the next render() places the Modes afresh, in the first half
        half_ = 0;
        fading_ = false;
        for (Contact& contact : contacts_)
            contact.pulse.stop();
        choke_.reset();
        controlLeft_ = 0;
        idle_ = true;
    }

    void render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params) override
    {
        if (numSamples <= 0)
            return;
        if (!prepared_ || numSamples > maxBlockSize_) {
            std::fill_n(out, numSamples, 0.0f);  // unprepared, or over the prepared maximum
            return;
        }
        ScopedFlushDenormals flushDenormals;
        setTargets(params);

        std::size_t next = 0;
        int pos = 0;
        while (pos < numSamples) {
            if (controlLeft_ == 0) {
                controlLeft_ = kControlBlock;
                fading_ = fading_ && !bank_.isSilent(halves_[1 - half_]);
                if (!idle_ && !pushed() && bank_.isSilent()) {
                    idle_ = true;
                    snap();
                } else if (!idle_) {
                    glide();
                }
            }
            // An offset outside the block is clamped into it, and an event listed out of order applies at the current sample.
            while (next < events.size() && std::clamp(events[next].sampleOffset, 0, numSamples - 1) <= pos)
                applyEvent(events[next++], params);
            int end = std::min(numSamples, pos + controlLeft_);
            if (next < events.size())
                end = std::min(end, std::max(std::clamp(events[next].sampleOffset, 0, numSamples - 1), pos + 1));
            if (idle_)
                std::fill(out + pos, out + end, 0.0f);
            else
                renderSpan(out + pos, end - pos);
            controlLeft_ -= end - pos;
            pos = end;
        }
    }

    std::span<const ParamSpec> paramSpecs() const override { return modSpecs(); }
    double lastGpuTimeSeconds() const override { return 0.0; }
    bool isIdle() const override { return idle_; }

private:
    static constexpr int kControlBlock = 32;
    static constexpr double kFade = 200.0;  // 1/s: an old strategy's Modes
    static constexpr std::size_t kContacts = 8;
    static constexpr double kLevel = 0.16;  // about the root of the Modes' summed squares after a full-velocity Strike
    static constexpr double kUsualContact = 0.5e-3;

    struct Contact {
        ForcePulse pulse;
        std::vector<float> gain;
        std::array<float, std::size_t(kControlBlock)> force{};
    };

    // What places the bank's Modes. The logarithms of pitch and ring time, which glide best there.
    struct Placement {
        std::size_t strategy = kStrategies;  // none yet
        std::size_t count = 0;
        double logPitch = 0.0, stretch = 0.0, tilt = 0.0, logRing = 0.0;
        bool operator==(const Placement&) const = default;
    };

    static float value(const ModelParams& params, Mod mod) { return modSpecs()[mod].fromNorm(params.mods[mod]); }

    void setTargets(const ModelParams& params)
    {
        const double tune = std::isfinite(params.tuneSemitones) ? std::clamp(double(params.tuneSemitones), -12.0, 12.0) : 0.0;
        target_ = {.strategy = std::size_t(value(params, kStrategy)),
                   .count = std::size_t(std::lround(value(params, kCount))),
                   .logPitch = std::log(double(value(params, kPitch))) + tune * std::numbers::ln2 / 12.0,
                   .stretch = value(params, kStretch),
                   .tilt = value(params, kTilt),
                   .logRing = std::log(double(value(params, kRing)))};
        bank_.setDecayScale(bank_.all(), std::isfinite(params.decay) ? std::clamp(double(params.decay), 0.25, 4.0) : 1.0);
        if (idle_)
            snap();
    }

    // Nothing rings: the settings hold at once.
    void snap()
    {
        now_ = between_ = target_;
        fade_ = fadeBetween_ = 0.0;
        fading_ = false;
        place();
    }

    // One control step towards the settings: two poles, so that a glide also sets off gently.
    void glide()
    {
        if (fading_) {
            fadeBetween_ += smoothing_ * (kFade - fadeBetween_);
            fade_ += smoothing_ * (fadeBetween_ - fade_);
            bank_.setDamping(halves_[1 - half_], float(fade_));
        } else if (now_.strategy != target_.strategy) {
            // The half that sounded so far fades. A strategy picked meanwhile waits for it.
            fading_ = true;
            fade_ = fadeBetween_ = 0.0;
            half_ = 1 - half_;
            bank_.setDamping(halves_[half_], 0.0f);
            now_.strategy = target_.strategy;
        }
        now_.count = target_.count;
        const auto approach = [this](double& value, double& between, double to) {
            between += smoothing_ * (to - between);
            value += smoothing_ * (between - value);
            if (std::fabs(to - value) + std::fabs(to - between) < 1e-6)
                value = between = to;
        };
        approach(now_.logPitch, between_.logPitch, target_.logPitch);
        approach(now_.stretch, between_.stretch, target_.stretch);
        approach(now_.tilt, between_.tilt, target_.tilt);
        approach(now_.logRing, between_.logRing, target_.logRing);
        place();
    }

    // Moves the bank's Modes to where now_ says.
    void place()
    {
        pitchHz_ = std::exp(now_.logPitch);
        bank_.setTuning(bank_.all(), pitchHz_);  // the Modes' own frequencies are ratios
        Placement placed = now_;
        placed.logPitch = 0.0;
        if (placed == placed_)
            return;
        placed_ = placed;
        const double base = std::log(1000.0) / std::exp(now_.logRing);
        for (std::size_t k = 0; k < now_.count; ++k) {
            const double logRatio = laws_[now_.strategy].logRatio[k] * now_.stretch;
            defs_[k] = {std::exp(logRatio), std::min(base * std::exp(logRatio * now_.tilt), 4000.0)};
        }
        bank_.setModes(halves_[half_], std::span<const ModeDef>(defs_.data(), now_.count));
    }

    // The spectrum of a raised cosine of unit area, at x cycles over its length.
    static double pulseSpectrum(double x)
    {
        if (x < 1e-6)
            return 1.0;
        if (std::fabs(x - 1.0) < 1e-6)
            return 0.5;
        return std::sin(std::numbers::pi * x) / (std::numbers::pi * x * (1.0 - x * x));
    }

    bool pushed() const
    {
        return std::any_of(contacts_.begin(), contacts_.end(), [](const Contact& c) { return c.pulse.active(); });
    }

    void applyEvent(const ModelEvent& event, const ModelParams& params)
    {
        if (event.type == ModelEventType::Choke) {
            choke_.start();
            return;
        }
        if (event.type != ModelEventType::Strike)
            return;  // Control, Release, or a type added later: not for this Model
        choke_.end();
        const double velocity = strikeVelocity(event);
        if (velocity <= 0.0)
            return;
        // A free contact, or else the one that is nearest its end.
        Contact& contact = *std::min_element(contacts_.begin(), contacts_.end(), [](const Contact& a, const Contact& b) {
            return a.pulse.remaining() < b.pulse.remaining();
        });
        const ModeLaw& law = laws_[now_.strategy];
        const double radius = strikeRadius(event, value(params, kStrikeAt));
        // 5 ms for a soft mallet to 0.15 ms for a hard stick; a harder Strike bounces off sooner.
        const double contact08 = 5e-3 * std::pow(0.03, double(value(params, kHardness)));
        // What the Modes get from an average Strike: anywhere (the shapes have unit mean square), 0.5 ms long. So strategies
        // and counts sound about as loud as each other while hardness, position and velocity still tell.
        double heard = 0.0;
        std::fill(contact.gain.begin(), contact.gain.end(), 0.0f);
        for (std::size_t k = 0; k < now_.count; ++k) {
            const double pickup = law.pickup[k];
            contact.gain[halves_[half_].begin + k] = float(pickup * law.shapeAt(k, radius));
            heard += std::pow(pickup * pulseSpectrum(defs_[k].freqHz * pitchHz_ * kUsualContact), 2.0);
        }
        contact.pulse.start(contact08 * (1.4 - 0.5 * velocity), sampleRate_,
                            kLevel * std::pow(velocity, 1.4) / std::sqrt(std::max(heard, 1e-9)));
        idle_ = false;
    }

    void renderSpan(float* out, int length)
    {
        std::array<float, std::size_t(kControlBlock)> att;
        for (int n = 0; n < length; ++n)
            att[std::size_t(n)] = choke_.next();
        std::array<ModalBank::Input, kContacts> inputs;
        std::size_t count = 0;
        for (Contact& contact : contacts_) {
            if (!contact.pulse.active())
                continue;
            for (int n = 0; n < length; ++n)
                contact.force[std::size_t(n)] = contact.pulse.next();
            inputs[count++] = {.gainR = contact.gain, .gainI = {}, .signal = contact.force.data()};
        }
        bank_.render(fading_ ? bank_.all() : halves_[half_], length,
                     {.out = out, .att = att.data(), .inputs = {inputs.data(), count}});
    }

    const std::array<ModeLaw, kStrategies>& laws_;
    ModalBank bank_;
    std::array<ModeRange, 2> halves_{};
    std::size_t half_ = 0;  // the one that sounds; the other fades, or is silent
    bool fading_ = false;
    double fade_ = 0.0, fadeBetween_ = 0.0;  // the fading half's damping
    std::array<ModeDef, kMaxModes> defs_{};
    Placement target_{}, between_{}, now_{};
    Placement placed_{};  // what the sounding half's Modes were last set by; the pitch is the bank's tuning
    double smoothing_ = 1.0;
    double pitchHz_ = 110.0;
    std::array<Contact, kContacts> contacts_{};
    cymbal::ChokeRamp choke_;
    double sampleRate_ = 0.0;
    int maxBlockSize_ = 0;
    int controlLeft_ = 0;
    bool prepared_ = false;
    bool idle_ = true;
};

} // namespace

std::unique_ptr<DrumModel> createParametricModalModel(std::string* /*errorOut*/)
{
    return std::make_unique<ParametricModalModel>();
}

} // namespace drum::models
