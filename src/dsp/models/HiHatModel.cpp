// Playable CPU hi-hat Model on ModalBank (two recording-fitted plates, 6-point Hunt-Crossley rim contact,
// one-way Bloom/sizzle/friction noise drive, PedalController, and 3 crossfadeable closed strategies:
// ClampModal, DualTable, MicroContact). Control steps run every ~1/3 ms on the Model's own sample grid.

#include "Excitation.h"
#include "HiHatData.h"
#include "ModalBank.h"
#include "ModalCymbal.h"
#include "PedalController.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <span>
#include <string>
#include <vector>

namespace drum::models {
namespace {

using excitation::Biquad;
using hihat::Bands;
using hihat::HiHatData;
using hihat::kBands;
using hihat::kCoreModes;
using hihat::PedalController;

constexpr double kPi = std::numbers::pi;
constexpr int kRimPoints = 6;
constexpr int kStrategies = 3;
constexpr int kStages = 4;  // the driven Modes: from each edge to the next, the last with no top
constexpr std::array<double, kStages> kStageHz{1200.0, 2500.0, 5000.0, 10000.0};
constexpr float kModesLevel = 0.30f;        // the Modes' share of the mix, against noise at unit power
constexpr double kRecordedTightness = 0.3;  // the Pedal Tightness at which the recorded closed hat was held
constexpr double kPrototypeQuotedAtHz = 48000.0;  // render_hihat_v2.cpp counts some of its rates per sample at this rate

enum Strategy { kClampModal, kDualTable, kMicroContact };
constexpr const char* kStrategyNames[kStrategies] = {"ClampModal", "DualTable", "MicroContact"};

enum Mod { kModStrategy, kModTightness, kModTilt, kModSizzle, kModStick, kModBrightness, kModAir, kModBark };

const std::array<ParamSpec, kMaxModelMods>& specs()
{
    static const std::array<ParamSpec, kMaxModelMods> list = [] {
        std::array<ParamSpec, kMaxModelMods> s;
        s[kModStrategy] =
            withDefault({.id = "closedStrategy",
                         .displayName = "Closed Strategy",
                         .kind = ParamKind::Choice,
                         .tooltip = "What the closed hat is made of: the open Modes clamped, a Mode table of "
                                    "the closed pair, or the two rims rubbing under the clamp",
                         .choices = kStrategyNames,
                         .choiceCount = kStrategies},
                        float(kDualTable));
        const auto unit = [](const char* id, const char* name, float standard, const char* tooltip) {
            return withDefault({.id = id, .displayName = name, .tooltip = tooltip}, standard);
        };
        s[kModTightness] = unit("tightness", "Pedal Tightness", float(kRecordedTightness),
                                "How firmly the closed hat is held: a loose, sizzling close to a dry, chick-tight one");
        s[kModTilt] = unit("tilt", "Bottom Tilt", 0.5f,
                           "How far the bottom cymbal leans: how wide the pedal's sizzle zone is");
        s[kModSizzle] =
            unit("sizzle", "Sizzle / Wash", 0.5f, "The rims' clatter when half open, and the open hat's wash");
        s[kModStick] =
            unit("stick", "Stick Tip / Shank", 0.25f, "The stick's tip on the bow, to its shank on the edge");
        s[kModBrightness] =
            unit("brightness", "Brightness", 0.5f,
                 "Above 4 kHz: a dark jazz hat to a bright studio one, 9 dB either way of the recorded one");
        s[kModAir] = unit("air", "Chick Air Puff", 0.5f, "The air squeezed out as the cymbals clap together");
        s[kModBark] =
            unit("bark", "Bark Sensitivity", 0.5f, "How hard the rims bite when the pedal closes on a ringing hat");
        return s;
    }();
    return list;
}

double fromDb(double db) { return std::pow(10.0, db / 20.0); }

template <std::size_t N>
std::array<double, N> lawGains(const std::array<double, N>& db)
{
    std::array<double, N> g;
    std::transform(db.begin(), db.end(), g.begin(), fromDb);
    return g;
}

// White noise split into bands, each at unit power whatever the sample rate. One set of filters serves every sound that
// is wide-band noise in those bands.
template <std::size_t N>
class NoiseBands {
public:
    void prepare(const std::array<std::array<double, 2>, N>& edges, double sampleRate, std::uint32_t seed)
    {
        seed_ = seed;
        for (std::size_t b = 0; b < N; ++b) {
            const double top = excitation::bandPassTopHz(edges[b][0], edges[b][1], sampleRate);
            gain_[b] = 0.0;
            if (top <= 0.0)
                continue;  // above Nyquist at this rate
            highPass_[b] = Biquad::highPass(edges[b][0], sampleRate);
            lowPass_[b] = Biquad::lowPass(top, sampleRate);
            gain_[b] = 1.0 / std::sqrt(excitation::bandPassImpulseEnergy(highPass_[b], lowPass_[b]));
        }
        reset();
    }
    void reset()
    {
        state_ = seed_;
        for (std::size_t b = 0; b < N; ++b)
            highPass_[b].z1 = highPass_[b].z2 = lowPass_[b].z1 = lowPass_[b].z2 = 0.0;
    }
    // The next sample of every band.
    void next(std::array<float, N>& out)
    {
        const double white = cymbal::unitUniform(state_);
        for (std::size_t b = 0; b < N; ++b)
            out[b] = float(gain_[b] * lowPass_[b].process(highPass_[b].process(white)));
    }

private:
    std::array<Biquad, N> highPass_{}, lowPass_{};
    std::array<double, N> gain_{};
    std::uint32_t seed_ = 1u, state_ = 1u;
};

// A value set once per control step and heard as a straight line over the step.
struct Ramp {
    float from = 0.0f, to = 0.0f;
    void set(double value)
    {
        from = to;
        to = float(value);
    }
    void hold(double value) { from = to = float(value); }
    float at(float x) const { return from + (to - from) * x; }
    bool zero() const { return from == 0.0f && to == 0.0f; }
};

class HiHatModel final : public DrumModel {
public:
    explicit HiHatModel(const HiHatData& data)
        : data_(data), laws_(data.laws), outputGain_(fromDb(laws_.outputDb)), bloomGain_(lawGains(laws_.bloomDb)),
          sizzleGain_(lawGains(laws_.sizzleDb)), frictionGain_(lawGains(laws_.frictionDb)),
          bloomFill_(lawGains(laws_.bloomFillDb)), sizzleFill_(lawGains(laws_.sizzleFillDb)),
          frictionFill_(lawGains(laws_.frictionFillDb))
    {
    }

    std::span<const ParamSpec> paramSpecs() const override { return specs(); }
    double lastGpuTimeSeconds() const override { return 0.0; }
    bool isIdle() const override { return idle_; }

    void prepare(double sampleRate, int /*maxBlockSize*/) override
    {
        sampleRate_ = sampleRate;
        step_ = std::clamp(int(std::lround(sampleRate / 3000.0)), 1, kMaxStep);
        stepSeconds_ = double(step_) / sampleRate;
        perSample_ = kPrototypeQuotedAtHz / sampleRate;
        buildBank();
        tickNoise_.prepare({{{700.0, 2000.0}, {2000.0, 4000.0}, {4000.0, 8000.0}, {8000.0, 18000.0}}}, sampleRate, 77u);
        fillNoise_.prepare({{{1200.0, 3500.0}, {3500.0, 6500.0}, {6500.0, 11000.0}, {11000.0, 18000.0}}}, sampleRate,
                           2027u);
        airNoise_.prepare({{{3000.0, 9000.0}}}, sampleRate, 911u);
        highPass_ = Biquad::highPass(150.0, sampleRate);
        shelf_ = Biquad::highPass(4000.0, sampleRate);
        const double tickRise = 1e-4;
        tickFastKeep_ = float(std::exp(-1.0 / (tickRise * sampleRate)));
        airKeep_ = float(std::exp(-1.0 / (0.018 * sampleRate)));
        pedal_.prepare(sampleRate);
        choke_.prepare(sampleRate);
        reset();
    }

    void reset() override
    {
        bank_.reset();
        pedal_.reset();
        choke_.reset();
        choking_ = false;
        tickNoise_.reset();
        fillNoise_.reset();
        airNoise_.reset();
        highPass_.z1 = highPass_.z2 = shelf_.z1 = shelf_.z2 = 0.0;
        tickSlow_.fill(0.0f);
        tickFast_.fill(0.0f);
        tickOn_ = false;
        air_ = 0.0f;
        handGain_ = 1.0f;
        bath_ = 0.0;
        stage_.fill(0.0);
        sizzle_ = friction_ = 0.0;
        contact_ = false;
        fluxSum_ = clatterSum_ = slipSum_ = 0.0;
        lastFlux_ = lastClatter_ = 0.0;
        for (Ramp& r : drive_)
            r.hold(0.0);
        for (Ramp& r : fill_)
            r.hold(0.0);
        rimTop_.fill(0.0f);
        rimBottom_.fill(0.0f);
        rimKnown_ = false;
        clutch_ = clutchSpeed_ = 0.0f;
        jitter_ = 0x9E3779B9u;
        phase_ = 0;
        silenceCount_ = 0;
        clampNow_.fill(-1.0f);
        stiffNow_ = -1.0f;
        closedDampNow_ = -1.0f;
        gripNow_ = -1.0;
        closedOn_ = thudOn_ = contact_ = false;
        clapSteps_ = -1;
        lastGap_ = pedal_.last().gapMm;
        driveSet_ = false;  // the bank forgets it
        settleParams_ = true;
        idle_ = true;
        shelfGain_.hold(1.0);
    }

    void render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params) override
    {
        const drum::ScopedFlushDenormals flushDenormals;
        readParams(params);
        std::size_t next = 0;
        for (int n = 0; n < numSamples;) {
            for (; next < events.size() && events[next].sampleOffset <= n; ++next)
                handle(events[next]);
            const int until = next < events.size() ? std::min(events[next].sampleOffset, numSamples) : numSamples;
            if (idle_) {
                // Nothing sounds and nothing moves. The grid restarts at the next event, whether or not the host
                // renders the silence in between.
                std::fill(out + n, out + until, 0.0f);
                n = until;
                continue;
            }
            if (phase_ == 0)
                controlStep();
            if (idle_)
                continue;
            const int length = std::min(step_ - phase_, until - n);
            renderSpan(out + n, length);
            phase_ = (phase_ + length) % step_;
            n += length;
        }
    }

private:
    // ---- Building ---------------------------------------------------------------------------------------------------

    struct Row {
        ModeRow mode;
        bool bottom;
    };

    void buildBank()
    {
        bank_.prepare({.sampleRate = sampleRate_, .enableNoise = true});
        std::vector<Row> rows;  // by index in the bank
        const auto add = [&](std::vector<Row> list) {
            std::vector<ModeDef> defs;
            for (const Row& r : list)
                defs.push_back({r.mode.freqHz, r.mode.decayPerSecond});
            const ModeRange range = bank_.addModes(defs);
            list.resize(range.size(), Row{{0.0, 1.0, 0.0, 0.0}, false});
            rows.insert(rows.end(), list.begin(), list.end());
            return range;
        };
        const auto plateRows = [&](std::span<const ModeRow> table, bool bottom, double lo, double hi) {
            std::vector<Row> list;
            for (const ModeRow& m : table)
                if (m.freqHz >= lo && m.freqHz < hi)
                    list.push_back({m, bottom});
            return list;
        };
        const auto both = [&](double lo, double hi) {
            std::vector<Row> list = plateRows(data_.top.subspan(kCoreModes), false, lo, hi);
            const std::vector<Row> under = plateRows(data_.bottom.subspan(kCoreModes), true, lo, hi);
            list.insert(list.end(), under.begin(), under.end());
            return list;
        };
        coreTop_ = add(plateRows(data_.top.first(kCoreModes), false, 0.0, 1e9));
        coreBottom_ = add(plateRows(data_.bottom.first(kCoreModes), true, 0.0, 1e9));
        low_ = add(both(0.0, kStageHz[0]));
        for (int s = 0; s < kStages; ++s)
            driven_[std::size_t(s)] =
                add(both(kStageHz[std::size_t(s)], s + 1 < kStages ? kStageHz[std::size_t(s + 1)] : 1e9));
        closed_ = add(plateRows(data_.closed, false, 0.0, 1e9));
        // The clap's body: the pair's closed cavity.
        thud_ = add({Row{{265.0, 24.0, 0.0, 0.0}, false}});
        plates_ = {coreTop_.begin, driven_.back().end};
        slow_ = {coreTop_.begin, low_.end};
        fast_ = {driven_.front().begin, driven_.back().end};

        const std::size_t size = bank_.size();
        startR_ = startI_ = clapR_ = clapI_ = driveWeight_ = perMode_ = clampWeight_ = clampTight_ = bank_.modeArray();
        for (auto& w : clampShape_)
            w = bank_.modeArray();
        thudGain_ = bank_.modeArray();
        thudGain_[thud_.begin] = 1.0f;
        band_.assign(size, 0);
        bandShare_.assign(size, 0.0f);
        under_.assign(size, 0.0f);
        const Bands clap = lawGains(laws_.impactDb);
        for (std::size_t k = 0; k < size; ++k) {
            const Row& r = rows[k];
            const double octave = r.mode.freqHz > 0.0 ? std::log2(r.mode.freqHz / hihat::kBandHz[0]) : 0.0;
            const double place = std::clamp(octave, 0.0, double(kBands - 1) - 1e-9);
            band_[k] = std::uint8_t(place);
            bandShare_[k] = float(place - std::floor(place));
            under_[k] = r.bottom ? 1.0f : 0.0f;
            const double level = r.mode.level;
            startR_[k] = float(level * std::cos(r.mode.phaseRad));
            startI_[k] = float(level * std::sin(r.mode.phaseRad));
            const double turn = r.bottom ? 1.3 : 0.7;  // a clap doesn't start the Modes where a stick does
            const double bite = level * lawAt(clap, k) * (r.bottom ? 1.25 : 1.15);
            clapR_[k] = float(bite * std::cos(r.mode.phaseRad + turn));
            clapI_[k] = float(bite * std::sin(r.mode.phaseRad + turn));
            // Per band in log, so that a factor of ten between bands doesn't become a bulge between their centres.
            const auto shape = [&](const Bands& law) {
                const std::size_t b = band_[k];
                return float(std::exp((1.0 - bandShare_[k]) * std::log(law[b]) + bandShare_[k] * std::log(law[b + 1])));
            };
            clampShape_[kClampModal][k] = clampShape_[kDualTable][k] = shape(laws_.modalClampShape);
            clampShape_[kMicroContact][k] = shape(laws_.microClampShape);
            clampTight_[k] = shape(laws_.tightClampShape);
        }
        for (std::size_t k = thud_.begin; k < thud_.end; ++k)
            clapR_[k] = clapI_[k] = 0.0f;

        // Six points around the rim. A Mode with m nodal diameters moves there as cos(m theta), turned by its own
        // angle; no recording gives the real shapes, so m and the angles are drawn (as the prototype does).
        std::uint32_t draw = 101u;
        for (int j = 0; j < kRimPoints; ++j)
            reach_[std::size_t(j)] = push_[std::size_t(j)] = bank_.modeArray();
        for (const ModeRange plate : {coreTop_, coreBottom_}) {
            const bool bottom = plate.begin == coreBottom_.begin;
            for (std::size_t i = 0; i < plate.size(); ++i) {
                const double diameters = double(2 + i % 5);
                const double angle = double(cymbal::unitUniform(draw)) / 1.7320508 * kPi;
                for (int j = 0; j < kRimPoints; ++j) {
                    const double shape = std::cos(diameters * 2.0 * kPi * j / kRimPoints + angle);
                    reach_[std::size_t(j)][plate.begin + i] = float(shape * (bottom ? 1.45 : 2.15));  // mm
                    push_[std::size_t(j)][plate.begin + i] = float(shape * (bottom ? 0.65 : -1.0));
                }
            }
        }
        for (int j = 0; j < kRimPoints; ++j) {
            reachSpans_[std::size_t(j)] = reach_[std::size_t(j)];
            pushSpans_[std::size_t(j)] = push_[std::size_t(j)];
        }
        rows_ = std::move(rows);
        decaySeen_ = 0.0f;
    }

    // A per-band law at Mode k.
    double lawAt(const Bands& law, std::size_t k) const
    {
        const std::size_t b = band_[k];
        return law[b] + double(bandShare_[k]) * (law[b + 1] - law[b]);
    }

    // ---- Parameters -------------------------------------------------------------------------------------------------

    void readParams(const ModelParams& params)
    {
        const auto& list = specs();
        const auto value = [&](Mod m) { return double(list[m].fromNorm(params.mods[m])); };
        strategy_ = int(value(kModStrategy));
        tightness_ = value(kModTightness);
        // The more the bottom cymbal leans, the farther apart the pair can be and still meet on the near side.
        tiltMm_ = 0.3 + 2.8 * value(kModTilt);
        nearGap_ = float(std::exp2(1.0 - 2.0 * value(kModTilt)));
        sizzleAmount_ = std::pow(4.0, 2.0 * value(kModSizzle) - 1.0);
        shank_ = value(kModStick);
        brightness_ = fromDb(18.0 * (value(kModBrightness) - 0.5));
        airAmount_ = 2.0 * value(kModAir);
        barkAmount_ = std::pow(6.0, 2.0 * value(kModBark) - 1.0);
        const double tune =
            std::isfinite(params.tuneSemitones) ? std::clamp(params.tuneSemitones, -24.0f, 24.0f) : 0.0f;
        bank_.setTuning(bank_.all(), std::pow(2.0, tune / 12.0));
        const float decay = std::isfinite(params.decay) ? std::clamp(params.decay, 0.05f, 20.0f) : 1.0f;
        if (decay != decaySeen_) {
            decaySeen_ = decay;
            bank_.setDecayScale(bank_.all(), decay);
            // Noise at gain 1 then rings each Mode at the level a Strike of strength 1 does.
            for (std::size_t k = fast_.begin; k < fast_.end; ++k)
                driveWeight_[k] = float(bank_.unitNoiseDrive(k) * rows_[k].mode.level);
            for (const ModeRange& r : driven_)
                bank_.setNoiseDrive(r, driveWeight_, 1.0f);
            driveSet_ = true;
        } else if (!driveSet_) {
            for (const ModeRange& r : driven_)
                bank_.setNoiseDrive(r, driveWeight_, 1.0f);
            driveSet_ = true;
        }
        if (settleParams_) {
            // Nothing has sounded since reset(): take the modifiers where they are instead of gliding to them.
            settleParams_ = false;
            for (int s = 0; s < kStrategies; ++s)
                blend_[std::size_t(s)] = s == strategy_ ? 1.0f : 0.0f;
            blendMoved_ = true;
            shelfGain_.hold(brightness_);
        }
    }

    // ---- Events -----------------------------------------------------------------------------------------------------

    void handle(const ModelEvent& event)
    {
        switch (event.type) {
        case ModelEventType::Strike: {
            const auto note = pedal_.note(event.articulation, event.velocity, idle_);
            if (note == PedalController::Note::None)
                return;
            wake();
            endChoke();
            if (note == PedalController::Note::Struck)
                strike(event);
            return;
        }
        case ModelEventType::Choke:
            choke_.start();
            choking_ = true;
            return;
        case ModelEventType::Control:
            if (event.controlId == ControlId::PedalPosition) {
                wake();
                pedal_.control(event.velocity);
            }
            return;
        case ModelEventType::Release:
            return;
        }
    }

    void wake()
    {
        if (!idle_)
            return;
        idle_ = false;
        phase_ = 0;
        silenceCount_ = 0;
    }

    // The next Strike ends a Choke. What the hand has taken off the noise stays off.
    void endChoke()
    {
        choke_.end();
        choking_ = false;
        if (handGain_ == 1.0f)
            return;
        const double power = double(handGain_) * double(handGain_);
        sizzle_ *= power;
        friction_ *= handGain_;
        bath_ *= power;
        for (double& s : stage_)
            s *= power;
        for (Ramp& r : drive_) {
            r.from *= handGain_;
            r.to *= handGain_;
        }
        for (Ramp& r : fill_) {
            r.from *= handGain_;
            r.to *= handGain_;
        }
        air_ *= handGain_;
        for (std::size_t b = 0; b < tickSlow_.size(); ++b) {
            tickSlow_[b] *= handGain_;
            tickFast_[b] *= handGain_;
        }
        handGain_ = 1.0f;
    }

    void strike(const ModelEvent& event)
    {
        const double velocity = std::isfinite(event.velocity) ? std::clamp(double(event.velocity), 0.0, 1.0) : 0.0;
        const double closed = closedness(pedal_.heading());
        const bool bell = event.articulation == Articulation::Bell;
        const double radius =
            std::isfinite(event.strikeRadius) ? std::clamp(double(event.strikeRadius), 0.0, 1.0) : 0.0;
        const double shank =
            event.articulation == Articulation::Edge ? 1.0 : std::clamp(shank_ + 0.75 * radius, 0.0, 1.0);
        const double touching = touch(pedal_.heading());
        const double strength =
            std::pow(velocity, laws_.strengthExponent + closed * (laws_.closedExponent - laws_.strengthExponent));

        Bands gain;
        for (std::size_t b = 0; b < kBands; ++b) {
            const double brushing = fromDb(laws_.modalStrikeDb[b]);  // the rims touch and nothing holds them yet
            const double shut = double(blend_[kClampModal]) * brushing +
                                double(blend_[kDualTable]) * fromDb(laws_.dualStrikeDb[b]) +
                                double(blend_[kMicroContact]) * fromDb(laws_.microStrikeDb[b]);
            const double zone = bell ? laws_.bellDb[b] : shank * laws_.shankDb[b];
            gain[b] =
                ((1.0 - touching) * fromDb(laws_.openStrikeDb[b]) + (touching - closed) * brushing + closed * shut) *
                fromDb(zone);
        }
        const double leak = (1.0 - touching) * laws_.bottomLeakOpen + touching * laws_.bottomLeakClosed;
        for (std::size_t k = plates_.begin; k < plates_.end; ++k)
            perMode_[k] = float(lawAt(gain, k) * (1.0 + double(under_[k]) * (leak - 1.0))) * scatter();
        bank_.exciteModes(startR_, startI_, float(strength), plates_, perMode_);

        const double table = closed * double(blend_[kDualTable]);
        if (table > 0.0) {
            Bands zone;
            for (std::size_t b = 0; b < kBands; ++b)
                zone[b] = fromDb(laws_.dualTableDb + (bell ? laws_.bellDb[b] : shank * laws_.shankDb[b]));
            for (std::size_t k = closed_.begin; k < closed_.end; ++k)
                perMode_[k] = float(lawAt(zone, k)) * scatter();
            bank_.exciteModes(startR_, startI_, float(strength * table), closed_, perMode_);
        }

        clutchSpeed_ -= float(strength * (110.0 + 150.0 * shank));
        contact_ = true;  // at once, not from the next control step
        closedOn_ = closedOn_ || table > 0.0;

        // The stick itself, a burst a few milliseconds long.
        const double tick = std::pow(velocity, laws_.tickExponent);
        const double milliseconds = laws_.tickTipMs + shank * (laws_.tickShankMs - laws_.tickTipMs);
        tickSlowKeep_ = float(std::exp(-1.0 / (1e-3 * milliseconds * sampleRate_)));
        for (std::size_t b = 0; b < tickSlow_.size(); ++b) {
            const double db = (1.0 - touching) * laws_.tickOpenDb[b] + touching * laws_.tickClosedDb[b] +
                              (bell ? 0.0 : shank * laws_.tickShankDb[b]);
            const float amount = float(tick * fromDb(db));
            tickSlow_[b] += amount;
            tickFast_[b] += amount;
        }
        tickOn_ = true;
    }

    // Each Mode's own small change from Strike to Strike, so that no two are the same.
    float scatter()
    {
        return 1.0f + float(laws_.strikeJitter) * cymbal::unitUniform(jitter_);
    }

    static double smooth(double x)
    {
        x = std::clamp(x, 0.0, 1.0);
        return x * x * (3.0 - 2.0 * x);
    }
    // How far the rims brush each other under a stick: 0 well apart, 1 just before they meet.
    static double touch(double u) { return smooth((u - 0.50) / (0.68 - 0.50)); }
    // How far they are held together: 0 until they meet, to 1 under a light foot. Never more than touch().
    static double closedness(double u) { return smooth((u - 0.67) / (0.75 - 0.67)); }

    // The cymbals clapping together under the foot, on whatever is already ringing: the harder that rings, the harder
    // the rims bite (after render_hihat_v2.cpp's injectFootClosureImpact).
    void clap(float speed)
    {
        const double ringing = laws_.barkReach * std::sqrt(bank_.bandEnergy(coreTop_));
        const double bite = double(speed) * laws_.chickLevel * (1.0 + 0.55 * barkAmount_ * std::min(2.2, ringing));
        bank_.exciteModes({}, thudGain_, float(bite * laws_.thudLevel), thud_);
        thudOn_ = true;
        air_ = std::min(2.4f, air_ + float(bite));
        sizzle_ = std::min(3.2, sizzle_ + double(speed) * bite * (0.35 + 0.90 * barkAmount_ * std::min(1.6, ringing)));
        bite_ = float(bite);
        clapSteps_ = 0;
        clapPart(0);
    }

    // One cymbal leans, so the rims don't meet all at once: the contact runs around them within some 4 ms. In one
    // instant, every Mode would start together, a spike that no recorded chick has. The parts come at uneven control
    // steps, so that no pitch comes of their spacing, and add up to a clap of 1.
    static constexpr std::array<int, 6> kClapSteps{0, 1, 3, 5, 8, 12};
    static constexpr std::array<float, 6> kClapParts{0.25f, 0.46f, 0.51f, 0.46f, 0.41f, 0.30f};
    void clapPart(std::size_t part) { bank_.exciteModes(clapR_, clapI_, bite_ * kClapParts[part], plates_); }
    void goOnClapping()
    {
        if (clapSteps_ < 0)
            return;
        ++clapSteps_;
        for (std::size_t part = 1; part < kClapSteps.size(); ++part)
            if (kClapSteps[part] == clapSteps_)
                clapPart(part);
        if (clapSteps_ >= kClapSteps.back())
            clapSteps_ = -1;
    }

    // ---- The control step -------------------------------------------------------------------------------------------

    void controlStep()
    {
        goOnClapping();
        const PedalController::Sample foot = pedal_.last();
        const double pressure = foot.pressure;
        const double u = pedal_.position();
        const double closed = closedness(u);
        const double dt = stepSeconds_;

        // What the rims did during the last step.
        const double perStep = 1.0 / double(step_);
        lastFlux_ = fluxSum_ * perStep;
        lastClatter_ = clatterSum_ * perStep;
        const double slip = slipSum_ * perStep;
        fluxSum_ = clatterSum_ = slipSum_ = 0.0;

        // The strategies glide into one another over some 10 ms.
        const float glide = float(dt / 0.010);
        for (int s = 0; s < kStrategies; ++s) {
            float& b = blend_[std::size_t(s)];
            const float goal = s == strategy_ ? 1.0f : 0.0f;
            if (b != goal) {
                b = std::clamp(goal, b - glide, b + glide);
                blendMoved_ = true;
            }
        }
        const double micro = double(blend_[kMicroContact]) * closed;
        const double modal = double(blend_[kClampModal]) * closed;

        // The clamp: how firmly the pair is held. Pedal Tightness says how a resting foot holds it, whether that is a
        // Closed note's or a pedal's lying shut. A lighter foot holds it less, and one that presses on holds it more. A
        // hard ring lifts the top cymbal off the clamp, which then holds it less.
        const double ringing = bank_.bandEnergy(coreTop_);
        const double pressing =
            std::max(0.0, u - PedalController::kRestingFoot) / (1.0 - PedalController::kRestingFoot);
        const double lifting = std::max(0.0, PedalController::kNoteClosed - std::max(u, PedalController::kContact)) /
                               (PedalController::kNoteClosed - PedalController::kContact);
        const double grip = std::clamp(tightness_ + laws_.pressTightness * (pressing - 0.3 * lifting), 0.0, 1.0);
        const double held = laws_.clampLoose * std::pow(laws_.clampTight / laws_.clampLoose, grip) / double(decaySeen_);
        if (blendMoved_ || std::fabs(grip - gripNow_) > 0.01) {
            // Which Modes the clamp takes most: each strategy's own when loose, the low ones for all when tight.
            const float tight = float(grip),
                        share = (1.0f - tight) / std::max(blend_[0] + blend_[1] + blend_[2], 1e-6f);
            for (std::size_t k = plates_.begin; k < plates_.end; ++k)
                clampWeight_[k] = share * (blend_[0] * clampShape_[0][k] + blend_[1] * clampShape_[1][k] +
                                           blend_[2] * clampShape_[2][k]) + tight * clampTight_[k];
            blendMoved_ = false;
            gripNow_ = grip;
            clampNow_.fill(-1.0f);
        }
        const double loose = 1.0 - grip;
        const double lift = 1.0 / (1.0 + loose * (modal * laws_.clampLoosen + micro * laws_.microLoosen) * ringing);
        const double near = std::exp(-double(foot.gapMm) / 1.15) * laws_.proxRate / double(decaySeen_);
        const double clamp = (1.0 - closed) * near + closed * held * lift * (1.0 + micro * (laws_.microClamp - 1.0));
        const double knock =
            lastFlux_ > 0.0 ? std::min(16.0, 0.9 * lastClatter_ + 0.65 * lastFlux_) * (1.0 - closed) : 0.0;
        const double drainCurve = std::pow(ringing, 1.6);
        const double drain = (1.0 - std::min(1.0, 2.0 * pressure)) * 7.5 * drainCurve / (drainCurve + 0.45);
        damp(slow_, clampWeight_, clampNow_[0], clamp + knock + drain);
        damp(fast_, clampWeight_, clampNow_[1], clamp + 0.35 * knock);
        // The closed pair's own table: tighter than recorded, it decays faster, and as the pedal lifts it lets go to
        // the open plates.
        const double asRecorded = laws_.clampLoose * std::pow(laws_.clampTight / laws_.clampLoose, kRecordedTightness);
        const double fromRecorded = std::max(0.0, held - asRecorded / double(decaySeen_));
        damp(closed_, clampTight_, closedDampNow_, fromRecorded + (1.0 - closed) * 60.0);
        const float stiff = float(pressure);
        if (std::fabs(stiff - stiffNow_) > 1e-3f || (stiff == 0.0f && stiffNow_ != 0.0f)) {
            stiffNow_ = stiff;
            bank_.setPitch(slow_, 1.0f + 0.032f * stiff);
            bank_.setPitch(fast_, 1.0f + 0.015f * stiff);
        }

        // The Bloom (ADR 0004): what the drain takes from the slow Modes runs up through four stages.
        const double shut = 0.85 * clamp;
        const double bathKeep = std::exp(-dt * (1e3 / laws_.bathMs + shut));
        bath_ = bath_ * bathKeep + 8.0 * drain * ringing * dt;
        const double stageRate = 1e3 / laws_.stageMs, stageKeep = std::exp(-dt * (stageRate + shut));
        const double passed = 1.0 - std::exp(-dt * stageRate);
        double above = bath_;
        for (double& s : stage_) {
            s = s * stageKeep + above * passed;
            above = s;
        }
        // The sizzle: the rims' clatter, held for some 28 ms.
        const double gate = 1.0 - closed * (1.0 - double(blend_[kClampModal]) * laws_.modalSizzle * loose);
        const double target = lastClatter_ * gate;
        sizzle_ = std::clamp(sizzle_ * std::exp(-dt * (1.0 / 0.028 + shut)) + target * 85.0 * dt, 0.0, 3.0);
        // MicroContact's friction follows the slip up at once and lets go within a few milliseconds.
        const double rub = slip * micro;
        const double keep = std::exp(-dt / (1e-3 * laws_.microReleaseMs));
        friction_ = rub > friction_ ? friction_ + (rub - friction_) * (1.0 - std::exp(-dt / 0.0008))
                                    : rub + (friction_ - rub) * keep;
        if (friction_ < 1e-7)
            friction_ = 0.0;

        const double hiss = sizzleAmount_ * std::pow(sizzle_, laws_.sizzleExponent);
        const double washAmount = std::sqrt(sizzleAmount_);
        for (std::size_t s = 0; s < kStages; ++s) {
            const double bloom = washAmount * std::sqrt(stage_[s]);
            drive_[s].set(tiny(bloomGain_[s] * bloom + sizzleGain_[s] * hiss + frictionGain_[s] * friction_));
            fill_[s].set(tiny(bloomFill_[s] * bloom + sizzleFill_[s] * hiss + frictionFill_[s] * friction_));
        }
        if (shelfGain_.to != float(brightness_))
            shelfGain_.set(shelfGain_.to + (brightness_ - double(shelfGain_.to)) * std::min(1.0, dt / 0.005));
        else
            shelfGain_.hold(brightness_);
        if (std::fabs(double(shelfGain_.to) - brightness_) < 1e-5)
            shelfGain_.to = float(brightness_);

        // Can the rims meet during this step? Only then is the core worth stepping a sample at a time.
        double farthest = 0.0;
        for (const ModeRange plate : {coreTop_, coreBottom_})
            farthest += (plate.begin == coreTop_.begin ? 2.15 : 1.45) *
                        std::sqrt(2.0 * bank_.bandEnergy(plate) * double(kCoreModes));
        contact_ =
            double(nearGap_ * foot.gapMm) - farthest - std::fabs(double(clutch_)) - 1.0 < 0.0 || !pedal_.settled();
        if (!contact_)
            rimKnown_ = false;

        if (++silenceCount_ >= 32) {
            silenceCount_ = 0;
            listen();
        }
    }

    static double tiny(double x) { return x < 1e-5 ? 0.0 : x; }

    // The range's damping: `rate` on a Mode of weight 1. Small changes wait, since each costs every Mode an exp().
    void damp(ModeRange range, std::span<const float> weights, float& now, double rate)
    {
        if (now >= 0.0f && std::fabs(rate - double(now)) <= 0.01 * double(now) && !(rate == 0.0 && now != 0.0f))
            return;
        now = float(rate);
        bank_.setDamping(range, weights, now);
    }

    // Every 10 ms or so: which parts still sound, and whether the whole hat is silent.
    void listen()
    {
        closedOn_ = !(bank_.bandEnergy(closed_) < 1e-12);
        thudOn_ = !(bank_.bandEnergy(thud_) < 1e-12);
        if (closedOn_ || thudOn_ || tickOn_ || clapSteps_ >= 0 || !pedal_.settled() || air_ > 1e-6f)
            return;
        for (std::size_t s = 0; s < kStages; ++s)
            if (!drive_[s].zero() || !fill_[s].zero())
                return;
        if (std::fabs(clutch_) > 1e-4f || bank_.bandEnergy(plates_) > 1e-12 ||
            std::fabs(highPass_.z1) + std::fabs(highPass_.z2) + std::fabs(shelf_.z1) + std::fabs(shelf_.z2) > 1e-7)
            return;
        idle_ = true;
        // What is left is far below hearing: drop it, so that the next event finds the same hat however long the
        // silence.
        std::fill(bank_.stateR().begin(), bank_.stateR().end(), 0.0f);
        std::fill(bank_.stateI().begin(), bank_.stateI().end(), 0.0f);
        bath_ = sizzle_ = friction_ = 0.0;
        stage_.fill(0.0);
        clutch_ = clutchSpeed_ = 0.0f;
        rimKnown_ = false;
        highPass_.z1 = highPass_.z2 = shelf_.z1 = shelf_.z2 = 0.0;
        air_ = 0.0f;
        // A Choke stays: it holds until the next Strike, and a foot on the pedal doesn't lift the hand.
    }

    // ---- Rendering --------------------------------------------------------------------------------------------------

    static constexpr int kMaxStep = 128;  // step_ at 384 kHz

    // Up to one control step. The pedal goes first, so that a clap falls between two runs of the Modes, at its sample.
    void renderSpan(float* out, int length)
    {
        int start = 0;
        for (int i = 0; i < length; ++i) {
            const PedalController::Sample foot = pedal_.next();
            if (foot.chick > 0.0f) {
                renderRun(out, start, i);
                clap(foot.chick);
                start = i;
            }
            gap_[std::size_t(i)] = foot.gapMm;
            closing_[std::size_t(i)] = foot.closingMmPerS;
            pressure_[std::size_t(i)] = foot.pressure;
        }
        renderRun(out, start, length);
    }

    void renderRun(float* out, int begin, int end)
    {
        const int length = end - begin;
        if (length <= 0)
            return;
        float* const y = out + begin;
        const float* att = nullptr;
        if (choking_) {
            for (int i = begin; i < end; ++i)
                att_[std::size_t(i)] = choke_.next();
            att = att_.data() + begin;
        }
        if (contact_)
            renderCore(y, begin, length, att);
        else
            bank_.render({coreTop_.begin, coreBottom_.end}, length, {.out = y, .att = att});
        bank_.render(low_, length, {.out = y, .accumulate = true, .att = att});
        const float first = float(phase_ + begin), scale = 1.0f / float(step_);
        for (std::size_t s = 0; s < kStages; ++s) {
            const bool noisy = !drive_[s].zero();
            if (noisy)
                for (int i = 0; i < length; ++i)
                    env_[std::size_t(i)] = drive_[s].at((first + float(i)) * scale);
            bank_.render(driven_[s], length, {.out = y, .accumulate = true, .att = att, .noise = noisy,
                                              .noiseEnv = noisy ? env_.data() : nullptr});
        }
        if (closedOn_)
            bank_.render(closed_, length, {.out = y, .accumulate = true, .att = att});
        if (thudOn_)
            bank_.render(thud_, length, {.out = y, .accumulate = true, .att = att});
        renderNoise(y, begin, length, att);
    }

    // The rims against each other: render_hihat_v2.cpp's contact, a sample at a time.
    void renderCore(float* y, int begin, int length, const float* att)
    {
        const double fs = sampleRate_;
        const float clutchPull = float(std::pow(2.0 * kPi * 28.0, 2.0)), dt = float(1.0 / fs);
        std::array<float, kRimPoints> lean;
        for (int j = 0; j < kRimPoints; ++j)
            lean[std::size_t(j)] = float(tiltMm_ * 0.5 * (1.0 - std::cos(2.0 * kPi * j / kRimPoints)));
        const float recoil = float(0.0055 * perSample_);
        const bool rubbing = blend_[kMicroContact] > 0.0f;
        const float stick = float(laws_.microStick), slipScale = float(laws_.microSlip);
        std::array<float, kRimPoints> top, bottom, force;
        for (int i = 0; i < length; ++i) {
            const float gap = nearGap_ * gap_[std::size_t(begin + i)];
            const float pressure = pressure_[std::size_t(begin + i)];
            const float closing = closing_[std::size_t(begin + i)];
            clutchSpeed_ -= (clutchPull * clutch_ + 34.0f * clutchSpeed_) * dt;
            clutch_ = std::clamp(clutch_ + clutchSpeed_ * dt, -3.5f, 3.5f);
            bank_.readPorts(coreTop_, reachSpans_, top.data());
            bank_.readPorts(coreBottom_, reachSpans_, bottom.data());
            if (!rimKnown_) {
                rimTop_ = top;
                rimBottom_ = bottom;
                rimKnown_ = true;
            }
            float flux = 0.0f;
            float slip = 0.0f;
            float thrown = 0.0f;
            bool touching = false;
            for (std::size_t j = 0; j < kRimPoints; ++j) {
                const float topMove = top[j] - rimTop_[j];
                const float bottomMove = bottom[j] - rimBottom_[j];
                const float topSpeed = topMove * float(fs) + clutchSpeed_;
                const float bottomSpeed = bottomMove * float(fs);
                const float local = gap + lean[j] * (1.0f - 0.85f * pressure);
                const float approach = (bottomSpeed - topSpeed) + closing;
                float impulse = 0.0f;
                for (int s = 1; s <= 4; ++s) {
                    const float share = 0.25f * float(s);
                    const float depth =
                        (rimBottom_[j] + share * bottomMove) - (rimTop_[j] + share * topMove + clutch_) - local;
                    if (depth > 0.0f) {
                        const float f = 22.0f * depth * std::sqrt(depth) * std::max(0.0f, 1.0f + 0.0028f * approach);
                        flux += 0.25f * f * (0.35f + 0.006f * std::max(0.0f, approach));
                        impulse += 0.25f * f;
                    }
                }
                force[j] = impulse > 0.0f ? std::tanh(impulse * 0.06f) * recoil : 0.0f;
                thrown += force[j];
                touching = touching || impulse > 0.0f;
                if (rubbing) {
                    // Micro-slip under the clamp: the held rims stick until they slide fast enough, then chatter.
                    const float sliding = std::fabs(bottomSpeed - topSpeed) - stick;
                    if (sliding > 0.0f)
                        slip += (1.0f - 0.5f * lean[j] / (0.1f + lean[3])) * sliding / (sliding + slipScale);
                }
                rimTop_[j] = top[j];
                rimBottom_[j] = bottom[j];
            }
            clutchSpeed_ += thrown * 120.0f;
            const float hold = att != nullptr ? att[i] : 1.0f;
            const float* pushes = touching ? force.data() : nullptr;
            y[i] = bank_.step(coreTop_, pushSpans_, pushes, hold) + bank_.step(coreBottom_, pushSpans_, pushes, hold);
            fluxSum_ += double(flux);
            clatterSum_ += flux > 0.0f ? double(std::tanh(flux * 0.55f)) : 0.0;
            slipSum_ += double(slip) / kRimPoints;
        }
    }

    // Everything that isn't a Mode, then the output's own filters.
    void renderNoise(float* y, int begin, int length, const float* att)
    {
        const float first = float(phase_ + begin), scale = 1.0f / float(step_);
        bool filling = false;
        for (const Ramp& r : fill_)
            filling = filling || !r.zero();
        std::array<float, 4> tick, fill;
        std::array<float, 1> puff;
        for (int i = 0; i < length; ++i) {
            float rest = 0.0f;
            if (tickOn_) {
                tickNoise_.next(tick);
                float left = 0.0f;
                for (std::size_t b = 0; b < tick.size(); ++b) {
                    rest += tick[b] * (tickSlow_[b] - tickFast_[b]);
                    tickSlow_[b] *= tickSlowKeep_;
                    tickFast_[b] *= tickFastKeep_;
                    left += tickSlow_[b];
                }
                if (left < 1e-7f) {
                    tickOn_ = false;
                    tickSlow_.fill(0.0f);
                    tickFast_.fill(0.0f);
                    tickNoise_.reset();
                }
            }
            if (filling) {
                fillNoise_.next(fill);
                const float x = (first + float(i)) * scale;
                for (std::size_t s = 0; s < kStages; ++s)
                    rest += fill[s] * fill_[s].at(x);
            }
            // The air squeezed out through the last few millimetres, its pressure as the square of its speed.
            const float gap = gap_[std::size_t(begin + i)], closing = closing_[std::size_t(begin + i)];
            if (closing > 35.0f && gap < 3.8f && gap > 0.04f)
                air_ = std::min(2.4f, air_ + 1.4f * std::max(0.0f, lastGap_ - gap) * (closing / 520.0f) *
                                                 (1.0f - gap / 3.8f));
            lastGap_ = gap;
            if (air_ > 0.0f) {
                airNoise_.next(puff);
                rest += puff[0] * air_ * float(airAmount_ * laws_.airLevel);
                air_ = air_ > 1e-6f ? air_ * airKeep_ : 0.0f;
            }
            if (att != nullptr)
                handGain_ *= att[i];
            const float raw = kModesLevel * y[i] + rest * handGain_;
            const double clean = highPass_.process(double(raw));
            const double high = shelf_.process(clean);
            const float shelf = shelfGain_.at((first + float(i)) * scale);
            y[i] = float(outputGain_ * (clean + (double(shelf) - 1.0) * high));
        }
    }

    const HiHatData& data_;
    const hihat::Laws laws_;
    const double outputGain_;
    const hihat::NoiseLaw bloomGain_, sizzleGain_, frictionGain_, bloomFill_, sizzleFill_, frictionFill_;

    double sampleRate_ = 0.0, stepSeconds_ = 0.0, perSample_ = 1.0;  // prepare() sets them
    int step_ = 16;    // samples per control step
    int phase_ = 0;    // samples into it
    int silenceCount_ = 0;
    bool idle_ = true;

    // Modifiers, as read at the start of the block.
    int strategy_ = kDualTable;
    double tightness_ = 0.3, tiltMm_ = 1.7, sizzleAmount_ = 1.0, shank_ = 0.0, brightness_ = 1.0, airAmount_ = 1.0,
           barkAmount_ = 1.0;
    float decaySeen_ = 0.0f, nearGap_ = 1.0f;
    bool settleParams_ = true, driveSet_ = false, blendMoved_ = true;
    std::array<float, kStrategies> blend_{};

    // The Modes. plates_ is slow_ then fast_; slow_ is the two cores then low_, and fast_ the driven stages.
    ModalBank bank_;
    ModeRange coreTop_, coreBottom_, low_, closed_, thud_, plates_, slow_, fast_;
    std::array<ModeRange, kStages> driven_{};
    std::vector<Row> rows_;
    std::vector<float> startR_, startI_, clapR_, clapI_, thudGain_, driveWeight_, perMode_, clampWeight_, clampTight_;
    std::array<std::vector<float>, kStrategies> clampShape_;
    std::vector<std::uint8_t> band_;
    std::vector<float> bandShare_, under_;
    std::array<std::vector<float>, kRimPoints> reach_, push_;
    std::array<std::span<const float>, kRimPoints> reachSpans_{}, pushSpans_{};
    std::array<float, 2> clampNow_{};
    float stiffNow_ = -1.0f, closedDampNow_ = -1.0f;
    double gripNow_ = -1.0;
    bool closedOn_ = false, thudOn_ = false;

    // The rims.
    PedalController pedal_;
    bool contact_ = false, rimKnown_ = false;
    std::array<float, kRimPoints> rimTop_{}, rimBottom_{};
    float lastGap_ = 0.0f;
    float bite_ = 0.0f;   // the clap in hand
    int clapSteps_ = -1;  // control steps since it began; -1 when it is over
    float clutch_ = 0.0f, clutchSpeed_ = 0.0f;  // the top cymbal riding on its clutch, mm and mm/s
    double fluxSum_ = 0.0, clatterSum_ = 0.0, slipSum_ = 0.0, lastFlux_ = 0.0, lastClatter_ = 0.0;

    // The noise and its drives.
    double bath_ = 0.0, sizzle_ = 0.0, friction_ = 0.0;
    std::array<double, kStages> stage_{};
    std::array<Ramp, kStages> drive_{}, fill_{};
    NoiseBands<4> tickNoise_, fillNoise_;
    NoiseBands<1> airNoise_;
    std::array<float, 4> tickSlow_{}, tickFast_{};
    float tickSlowKeep_ = 0.0f, tickFastKeep_ = 0.0f, air_ = 0.0f, airKeep_ = 0.0f;
    bool tickOn_ = false;
    std::uint32_t jitter_ = 0x9E3779B9u;

    // The hand and the output.
    cymbal::ChokeRamp choke_;
    bool choking_ = false;
    float handGain_ = 1.0f;  // the Choke so far, for what isn't a Mode
    Biquad highPass_, shelf_;
    Ramp shelfGain_;

    std::array<float, kMaxStep> gap_{}, closing_{}, pressure_{}, att_{}, env_{};
};

} // namespace

std::unique_ptr<DrumModel> createHiHatModel(const HiHatData& data, std::string* /*errorOut*/)
{
    return std::make_unique<HiHatModel>(data);
}

} // namespace drum::models
