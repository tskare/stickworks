// Modal cowbell (96 Modes on ModalBank; RockBell, ChaCha, and GeometricPlate strategies).
// Mouth/crown ContactForce inputs feed the bank; lowest 8 Modes pass through a soft-saturating fold ("clang").
// Factory: createCowbellModel().

#include "ContactForce.h"
#include "DrumModel.h"
#include "ModalBank.h"
#include "ModalCymbal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace drum::models {
namespace {

constexpr std::size_t kModes = 96;
constexpr std::size_t kLowModes = 8;  // the fundamentals and the body: what the clang folds
static_assert(kModes % ModalBank::kSimdStride == 0 && kLowModes % ModalBank::kSimdStride == 0);
constexpr double kLevel = 0.56;       // a hard Strike peaks a few dB under full scale, as the other Models' do
constexpr int kGrid = 64;             // samples between looks at whether the Drum has fallen silent
constexpr double kClangSeconds = 0.005;  // a moved Clang slider glides over this

struct CowbellMode {
    double hz = 0.0;
    double decay = 0.0;  // 1/s, open
    double mouth = 0.0;  // level after a unit force there, signed
    double crown = 0.0;
};
using CowbellModes = std::array<CowbellMode, kModes>;  // ascending in frequency

double fromDb(double db) { return std::pow(10.0, db / 20.0); }
double decayForT60(double seconds) { return std::log(1000.0) / seconds; }

// A fixed stream of numbers in [-1, 1), so that a designed table is the same in every build.
class Scatter {
public:
    explicit Scatter(std::uint32_t seed) : state_(seed) {}
    double next() { return double(cymbal::unitUniform(state_)) / std::numbers::sqrt3; }
    double sign() { return next() < 0.0 ? -1.0 : 1.0; }

private:
    std::uint32_t state_;
};

void sortByFrequency(CowbellModes& modes)
{
    std::sort(modes.begin(), modes.end(), [](const CowbellMode& a, const CowbellMode& b) { return a.hz < b.hz; });
}

// What the two designed bells have in common: a table of the low Modes, and a law for the overtones above them.
struct LowMode {
    double hz, t60, mouthDb, crownDb;
};
struct BellDesign {
    std::uint32_t seed;
    std::array<LowMode, kLowModes> low;
    double overtonesFrom, overtonesTo;  // Hz
    std::size_t clusters;               // 0 spreads the overtones evenly in log frequency
    double t60From, t60To;              // at the two ends
    double levelDb;                     // the overtones', at both spots, before...
    double tiltDb;                      // ... this from the first to the last
    double strongEvery;                 // one overtone in so many stands out
    double strongDb;                    // by this
};

constexpr BellDesign kRockBell{
    .seed = 0x540812u,
    .low = {{{540.0, 0.75, 0.0, -14.0}, {812.0, 0.60, -1.5, -7.0}, {1253.0, 0.42, -16.0, -11.0},
             {1463.0, 0.38, -13.0, -10.0}, {1594.0, 0.40, -19.0, -12.0}, {1806.0, 0.34, -15.0, -9.0},
             {2009.0, 0.33, -17.0, -10.0}, {2151.0, 0.32, -14.0, -8.0}}},
    .overtonesFrom = 2420.0, .overtonesTo = 13500.0, .clusters = 11, .t60From = 0.34, .t60To = 0.10,
    .levelDb = -18.0, .tiltDb = 9.0, .strongEvery = 6.0, .strongDb = 8.0};

constexpr BellDesign kChaCha{
    .seed = 0x8601235u,
    .low = {{{860.0, 0.45, 0.0, -12.0}, {1235.0, 0.38, -0.5, -5.0}, {1905.0, 0.24, -19.0, -13.0},
             {2140.0, 0.22, -17.0, -12.0}, {2492.0, 0.22, -21.0, -13.0}, {2730.0, 0.20, -18.0, -11.0},
             {3015.0, 0.19, -20.0, -12.0}, {3290.0, 0.18, -17.0, -10.0}}},
    .overtonesFrom = 3650.0, .overtonesTo = 14000.0, .clusters = 0, .t60From = 0.20, .t60To = 0.07,
    .levelDb = -24.0, .tiltDb = 10.0, .strongEvery = 11.0, .strongDb = 11.0};

CowbellModes designedBell(const BellDesign& design)
{
    CowbellModes modes;
    Scatter scatter(design.seed);
    for (std::size_t i = 0; i < kLowModes; ++i) {
        const LowMode& m = design.low[i];
        const double sign = i == 0 ? 1.0 : scatter.sign();
        modes[i] = {m.hz, decayForT60(m.t60), sign * fromDb(m.mouthDb), sign * fromDb(m.crownDb)};
    }
    const std::size_t count = kModes - kLowModes;
    const double range = std::log(design.overtonesTo / design.overtonesFrom);
    for (std::size_t i = 0; i < count; ++i) {
        double x;  // 0 .. 1 along the range, in log frequency
        if (design.clusters > 0) {
            const std::size_t cluster = i * design.clusters / count;
            x = (double(cluster) + 0.5 + 0.28 * scatter.next()) / double(design.clusters);
        } else {
            x = (double(i) + 0.5 + 0.45 * scatter.next()) / double(count);
        }
        const double t60 = design.t60From * std::pow(design.t60To / design.t60From, x) * (1.0 + 0.3 * scatter.next());
        const bool strong = std::fmod(double(i) + 1.0, design.strongEvery) < 1.0;
        const double levelDb =
            design.levelDb + design.tiltDb * x + 5.0 * scatter.next() + (strong ? design.strongDb : 0.0);
        const double sign = scatter.sign();
        // The crown is stiffer: struck there, the middle of the range speaks more and the top about the same.
        const double crownDb = levelDb + 5.0 * (1.0 - x);
        modes[kLowModes + i] = {design.overtonesFrom * std::exp(range * x), decayForT60(t60), sign * fromDb(levelDb),
                                sign * fromDb(crownDb)};
    }
    sortByFrequency(modes);
    return modes;
}

// Two faces of a flat-sided bell. The front's (1,1) and (2,1) are the two pitches: alpha + beta = 540 and
// 4 alpha + beta = 812. The back face is 3% smaller each way, so its Modes lie 6% higher and beat against the front's.
CowbellModes plateBell()
{
    constexpr double alpha = (812.0 - 540.0) / 3.0, beta = 540.0 - alpha;
    constexpr double kAcross = 0.36;                    // where the stick lands, over the width
    constexpr double kMouthUp = 0.92, kCrownUp = 0.13;  // and over the height, from the crown
    std::vector<CowbellMode> all;
    Scatter scatter(0x9147eu);
    for (int face = 0; face < 2; ++face)
        for (int m = 1; m <= 24; ++m)
            for (int n = 1; n <= 12; ++n) {
                const double hz = (alpha * m * m + beta * n * n) * (face == 0 ? 1.0 : 1.06);
                const double across = std::sin(m * std::numbers::pi * kAcross);
                // Over the height the bell is held at the crown and free at the mouth.
                const auto up = [n](double y) { return std::sin((n - 0.5) * std::numbers::pi * y); };
                const double octaves = std::log2(hz / 540.0);
                const double level = fromDb((face == 0 ? 0.0 : -13.0) - 2.5 * octaves);
                const double t60 = 0.75 * std::exp2(-0.62 * octaves) * (1.0 + 0.15 * scatter.next());
                all.push_back({hz, decayForT60(t60), level * across * up(kMouthUp), level * across * up(kCrownUp)});
            }
    std::sort(all.begin(), all.end(), [](const CowbellMode& a, const CowbellMode& b) { return a.hz < b.hz; });
    CowbellModes modes;
    std::copy_n(all.begin(), kModes, modes.begin());
    return modes;
}

constexpr const char* kStrategyNames[] = {"RockBell", "ChaCha", "GeometricPlate"};
constexpr std::size_t kStrategies = std::size(kStrategyNames);
// Each strategy's upper pitch. Inharmonicity moves only what lies above it.
constexpr std::array<double, kStrategies> kUpperPitchHz{812.0, 1235.0, 812.0};

enum Mod : std::size_t { kStrategy, kPosition, kTape, kInharmonicity, kHardness, kClang, kModCount };

const std::array<ParamSpec, kModCount>& specs()
{
    static const std::array<ParamSpec, kModCount> list{{
        withDefault({.id = "strategy", .displayName = "Mode Strategy", .kind = ParamKind::Choice,
                     .tooltip = "Where the Modes come from: two designed bells, or the law of a flat plate",
                     .choices = kStrategyNames, .choiceCount = int(kStrategies)}, 0.0f),
        withDefault({.id = "position", .displayName = "Mouth / Crown",
                     .tooltip = "Where the stick lands: 0 = the open mouth, loud and low, 1 = the closed crown, a short "
                                "ping"}, 0.2f),
        withDefault({.id = "tape", .displayName = "Tape / Muffle",
                     .tooltip = "Tape or a hand on the bell: takes the ring away, the highs first"}, 0.0f),
        withDefault({.id = "inharmonicity", .displayName = "Inharmonicity",
                     .tooltip = "Draws the overtones together or spreads them apart. The two pitches stay"}, 0.5f),
        withDefault({.id = "hardness", .displayName = "Stick Hardness",
                     .tooltip = "From a soft mallet to the shoulder of a wooden stick"}, 0.6f),
        withDefault({.id = "clang", .displayName = "Clang / Saturation",
                     .tooltip = "Metallic bite on hard Strikes"}, 0.35f),
    }};
    return list;
}

class CowbellModel final : public DrumModel {
public:
    CowbellModel() : tables_{designedBell(kRockBell), designedBell(kChaCha), plateBell()} { specs(); }

    std::span<const ParamSpec> paramSpecs() const override { return specs(); }
    double lastGpuTimeSeconds() const override { return 0.0; }
    bool isIdle() const override { return silent_; }

    void prepare(double sampleRate, int maxBlockSize) override
    {
        prepared_ = false;
        if (sampleRate <= 0.0 || !std::isfinite(sampleRate) || maxBlockSize <= 0)
            return;
        maxBlockSize_ = maxBlockSize;
        bank_.prepare({.sampleRate = sampleRate});
        const std::array<ModeDef, kModes> none{};
        all_ = bank_.addModes(none);  // setModes() fills them at the first render()
        low_ = {all_.begin, all_.begin + kLowModes};
        high_ = {low_.end, all_.end};
        for (std::size_t s = 0; s < kStrategies; ++s) {
            mouthGain_[s] = bank_.modeArray();
            crownGain_[s] = bank_.modeArray();
            for (std::size_t i = 0; i < kModes; ++i) {  // negative: a positive force pushes a Mode up
                mouthGain_[s][all_.begin + i] = float(-tables_[s][i].mouth);
                crownGain_[s][all_.begin + i] = float(-tables_[s][i].crown);
            }
        }
        contact_.prepare(sampleRate);
        mouth_.prepare(sampleRate, 0.0);
        crown_.prepare(sampleRate, 0.0);
        choke_.prepare(sampleRate);
        clangStep_ = 1.0 / std::max(1.0, kClangSeconds * sampleRate);
        shaped_ = false;
        prepared_ = true;
        reset();
    }

    void reset() override
    {
        clear();
        mouth_.reset();
        crown_.reset();
        gridLeft_ = 0;
        strikes_ = 0;
    }

    void render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params) override
    {
        if (numSamples <= 0)
            return;
        if (!prepared_ || numSamples > maxBlockSize_) {
            std::fill_n(out, numSamples, 0.0f);
            return;
        }
        ScopedFlushDenormals flushDenormals;
        shapeModes(params);

        std::size_t next = 0;
        int pos = 0;
        while (pos < numSamples) {
            if (gridLeft_ == 0) {
                if (!silent_ && !mouth_.pending() && !crown_.pending() && bank_.isSilent())
                    clear();
                gridLeft_ = kGrid;
            }
            while (next < events.size() && std::clamp(events[next].sampleOffset, 0, numSamples - 1) <= pos)
                applyEvent(events[next++], params);
            int end = std::min(numSamples, pos + gridLeft_);
            if (next < events.size())
                end = std::min(end, std::max(std::clamp(events[next].sampleOffset, 0, numSamples - 1), pos + 1));
            renderSpan(out + pos, end - pos);
            gridLeft_ -= end - pos;
            pos = end;
        }
    }

private:
    static double mod(const ModelParams& params, Mod m) { return double(specs()[m].fromNorm(params.mods[m])); }

    // The Modes' frequencies and decays from the modifiers, on what is ringing as well.
    void shapeModes(const ModelParams& params)
    {
        const int strategy = int(mod(params, kStrategy));
        const double tape = mod(params, kTape), inharmonicity = mod(params, kInharmonicity);
        if (!shaped_ || strategy != strategy_ || tape != tape_ || inharmonicity != inharmonicity_) {
            strategy_ = strategy;
            tape_ = tape;
            inharmonicity_ = inharmonicity;
            shaped_ = true;
            const CowbellModes& table = tables_[std::size_t(strategy)];
            const double upper = kUpperPitchHz[std::size_t(strategy)];
            const double spread = 1.0 + 0.24 * (inharmonicity - 0.5);
            const double hold = std::pow(tape, 1.5);
            std::array<ModeDef, kModes> modes;
            for (std::size_t i = 0; i < kModes; ++i) {
                const double hz = table[i].hz <= upper ? table[i].hz : upper * std::pow(table[i].hz / upper, spread);
                modes[i] = {hz, table[i].decay + hold * (10.0 + 24.0 * hz / 1000.0)};
            }
            bank_.setModes(all_, modes);
        }
        bank_.setTuning(all_, std::isfinite(params.tuneSemitones)
                                  ? std::exp2(std::clamp(double(params.tuneSemitones), -12.0, 12.0) / 12.0) : 1.0);
        bank_.setDecayScale(all_, std::isfinite(params.decay) ? std::clamp(double(params.decay), 0.25, 4.0) : 1.0);
        clangTarget_ = mod(params, kClang);
        if (silent_)
            clang_ = clangTarget_;
    }

    void applyEvent(const ModelEvent& event, const ModelParams& params)
    {
        switch (event.type) {
        case ModelEventType::Strike:
            choke_.end();
            choking_ = false;
            strike(event, params);
            break;
        case ModelEventType::Choke:
            choke_.start();
            choking_ = true;
            break;
        case ModelEventType::Control:
        case ModelEventType::Release:
        default:
            break;
        }
    }

    void strike(const ModelEvent& event, const ModelParams& params)
    {
        const std::uint32_t seed = strikes_++;
        const double velocity = std::isfinite(event.velocity) ? std::clamp(double(event.velocity), 0.0, 1.0) : 0.0;
        if (velocity <= 0.0)
            return;
        const double strength = std::pow(velocity, 1.5);
        const double level = kLevel * strength;
        const double hardness = mod(params, kHardness);
        const double contactSeconds = 0.0012 * std::pow(0.25, hardness);  // a full-strength Strike's: 1.2 to 0.3 ms
        const auto contact = contact_.makeContact(strength, contactSeconds, 0.05 + 0.35 * hardness, seed);
        // The event's own position counts from the crown; without one, the modifier says where.
        const float radius = event.strikeRadius;
        const double crown = radius > 0.0f ? 1.0 - double(std::min(radius, 1.0f)) : mod(params, kPosition);
        mouth_.add(contact, level * (1.0 - crown));
        crown_.add(contact, level * crown);
        silent_ = false;
    }

    void clear()
    {
        bank_.reset();
        choke_.reset();
        choking_ = false;
        silent_ = true;
        clang_ = clangTarget_;
    }

    void renderSpan(float* out, int len)
    {
        if (silent_) {
            std::fill_n(out, len, 0.0f);
            return;
        }
        float mouth[kGrid], crown[kGrid], att[kGrid], low[kGrid];
        std::array<ModalBank::Input, 2> inputs;
        const bool struck = mouth_.pending() || crown_.pending();
        if (struck) {
            mouth_.read(mouth, len);
            crown_.read(crown, len);
            inputs = {ModalBank::Input{.gainI = mouthGain_[std::size_t(strategy_)], .signal = mouth},
                      ModalBank::Input{.gainI = crownGain_[std::size_t(strategy_)], .signal = crown}};
        }
        if (choking_)
            for (int n = 0; n < len; ++n)
                att[n] = choke_.next();
        ModalBank::RenderArgs args{.att = choking_ ? att : nullptr};
        if (struck)
            args.inputs = inputs;
        args.out = low;
        bank_.render(low_, len, args);
        args.out = out;
        bank_.render(high_, len, args);
        for (int n = 0; n < len; ++n)
            out[n] += clangFold(low[n]);
    }

    // The low Modes, folded: their sum x becomes sin(u) / kFold with u = kFold x, saturating at kDeepest, mixed in by
    // the Clang. For a small swing that is x itself.
    float clangFold(float x)
    {
        clang_ += std::clamp(clangTarget_ - clang_, -clangStep_, clangStep_);
        if (clang_ <= 0.0)
            return x;
        constexpr float kFold = 4.0f, kDeepest = 2.4f;
        const float folded = std::sin(kDeepest * std::tanh(kFold / kDeepest * x)) / kFold;
        return x + float(clang_) * (folded - x);
    }

    std::array<CowbellModes, kStrategies> tables_;
    int maxBlockSize_ = 0;
    bool prepared_ = false;

    ModalBank bank_;
    ModeRange all_, low_, high_;
    std::array<std::vector<float>, kStrategies> mouthGain_, crownGain_;
    int strategy_ = 0;
    double tape_ = 0.0, inharmonicity_ = 0.5;
    bool shaped_ = false;

    ContactForce contact_;
    ForceQueue mouth_, crown_;
    std::uint32_t strikes_ = 0;

    drum::cymbal::ChokeRamp choke_;
    bool choking_ = false;

    double clang_ = 0.0, clangTarget_ = 0.0, clangStep_ = 1.0;
    int gridLeft_ = 0;
    bool silent_ = true;
};

} // namespace

std::unique_ptr<DrumModel> createCowbellModel(std::string* /*errorOut*/)
{
    return std::make_unique<CowbellModel>();
}

} // namespace drum::models
