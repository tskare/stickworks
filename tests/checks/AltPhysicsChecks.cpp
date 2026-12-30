// The alternative physics Models (.scratch/drum-kit/issues/10-alt-physics-models-fdtd-dwm.md): fdtd2d_surface, dwm2d_mesh and
// modal_parametric.
//
// For all three: they stay finite and bounded at every corner of their settings, from 32 to 192 kHz, through rolls, Chokes
// and sliders thrown about while they ring; a slider moved mid-ring doesn't click; the pitch is the same at every rate.
// For the two grids, whose solvers are headers of their own, the energy itself: it never grows by itself, which is why the
// above holds. Then each one's own physics, and WAVs to listen to: a drum, a plate, and a tour of the modifiers.

#include "ModelRegistry.h"
#include "ScopedFlushDenormals.h"
#include "TestAudioUtils.h"
#include "checks/ModelChecks.h"
#include "models/FdtdSurface.h"
#include "models/StrikeForce.h"
#include "models/WaveguideMesh.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace drum::test {
namespace {

using models::FdtdSurface;
using models::GridField;
using models::WaveguideMesh;

constexpr double kRates[] = {32000.0, 44100.0, 48000.0, 96000.0, 192000.0};

using Setting = std::pair<const char*, float>;

ModelParams with(const DrumModel& model, const std::vector<Setting>& settings, float tune = 0.0f, float decay = 1.0f)
{
    ModelParams params = defaultParamsFor(model);
    for (const auto& [id, value] : settings)
        set(model, params, id, value);
    params.tuneSemitones = tune;
    params.decay = decay;
    return params;
}

double dbOf(double ratio) { return db(ratio * ratio); }

// How far the sound's sharpest bend (second difference: large at a jump, or a sudden change of slope) stands out of the bends
// within 5 ms around it. A steady tone gives 1.4 and a dense ring 3 to 5; a click stands alone.
double clickiness(const std::vector<float>& y, int begin, int end)
{
    constexpr int kReach = 240, kSelf = 3;
    const auto size = int(y.size());
    std::vector<double> bend(y.size(), 0.0), sum(y.size() + 1, 0.0);
    for (int n = 2; n < size; ++n)
        bend[std::size_t(n)] =
            double(y[std::size_t(n)]) - 2.0 * double(y[std::size_t(n - 1)]) + double(y[std::size_t(n - 2)]);
    for (std::size_t n = 0; n < y.size(); ++n)
        sum[n + 1] = sum[n] + bend[n] * bend[n];
    const auto between = [&](int a, int b) { return sum[std::size_t(b)] - sum[std::size_t(a)]; };
    double worst = 0.0;
    for (int n = begin; n < end; ++n) {
        const int a = std::max(0, n - kReach), b = std::min(size, n + kReach + 1);
        const int c = std::max(a, n - kSelf), d = std::min(b, n + kSelf + 1);
        const double around = std::sqrt((between(a, b) - between(c, d)) / double((b - a) - (d - c)));
        worst = std::max(worst, std::fabs(bend[std::size_t(n)]) / (around + 1e-7));
    }
    return worst;
}

// ---- Stability at every setting ---------------------------------------------------------------------------------------

// Ten full Strikes 20 ms apart, a Choke in the ring, one more Strike, and its ring.
std::vector<ModelEvent> rollAndChoke(double rate)
{
    std::vector<ModelEvent> events;
    for (int i = 0; i < 10; ++i)
        events.push_back(strike(seconds(0.003 + 0.02 * i, rate) + i, 1.0f));
    events.push_back(choke(seconds(0.24, rate)));
    events.push_back(strike(seconds(0.29, rate), 1.0f));
    return events;
}

struct Extremes {
    double loudest = 0.0;
    std::string loudestAt;
    double growth = 0.0, longGrowth = 0.0;
    std::string growthAt, longGrowthAt;
    std::size_t bad = 0;
    int renders = 0, longer = 0;

    void take(DrumModel& model, double rate, const ModelParams& params, const std::string& name)
    {
        const std::vector<ModelEvent> events = rollAndChoke(rate);
        const std::vector<float> y = render(model, rate, 512, 512, seconds(0.5, rate), events, params);
        ++renders;
        bad += countNonFinite(y);
        const int end = int(y.size());
        const double peak = maxAbs(y, 0, end);
        if (peak > loudest) {
            loudest = peak;
            loudestAt = name;
        }
        // The last ring must die down. Modes that beat can swell at the pickup for a while: where the second 0.1 s peaks over
        // the first, 4 s tell a beat from a scheme that grows, by the RMS of the last second against the first's.
        const int last = seconds(0.29, rate), middle = (last + end) / 2;
        double early = maxAbs(y, last, middle), late = maxAbs(y, middle, end);
        if (late > early && early > 1e-6) {
            ++longer;
            const std::vector<float> z = render(model, rate, 512, 512, seconds(4.3, rate), events, params);
            bad += countNonFinite(z);
            early = rms(z, last, seconds(1.29, rate));
            late = rms(z, seconds(3.29, rate), seconds(4.3, rate));
            if (late / early > longGrowth) {
                longGrowth = late / early;
                longGrowthAt = name;
            }
            return;
        }
        if (early > 1e-6 && late / early > growth) {
            growth = late / early;
            growthAt = name;
        }
    }
};

// Every modifier at each end alone and with the rest, and every corner that `cornerMods` spans (the rest at an end that
// changes from corner to corner), each at Tune -12, 0 and +12.
void checkExtremes(DrumModel& model, const std::vector<const char*>& cornerMods)
{
    const auto specs = model.paramSpecs();
    const ModelParams standard = defaultParamsFor(model);
    std::vector<ModelParams> settings;
    const auto ends = [&](std::size_t i) { return specs[i].kind == ParamKind::Choice ? specs[i].choiceCount : 2; };
    const auto at = [&](std::size_t i, int end) { return float(end) / float(ends(i) - 1); };
    for (std::size_t i = 0; i < specs.size(); ++i)
        for (int end = 0; end < ends(i); ++end) {
            settings.push_back(standard);
            settings.back().mods[i] = at(i, end);
        }
    std::vector<std::size_t> corner;
    for (const char* id : cornerMods)
        corner.push_back(std::size_t(findParam(specs, id)));
    std::vector<int> digits(corner.size(), 0);
    for (unsigned count = 0;; ++count) {
        ModelParams p = standard;
        for (std::size_t i = 0; i < specs.size(); ++i)
            p.mods[i] = float((count * 5 + i * (count / 3 + 1)) % 2);
        for (std::size_t c = 0; c < corner.size(); ++c)
            p.mods[corner[c]] = at(corner[c], digits[c]);
        p.decay = count % 2 == 0 ? 4.0f : 0.25f;
        settings.push_back(p);
        std::size_t c = 0;
        while (c < corner.size() && ++digits[c] == ends(corner[c]))
            digits[c++] = 0;
        if (c == corner.size())
            break;
    }
    for (float end : {0.0f, 1.0f}) {
        ModelParams p = standard;
        p.mods.fill(end);
        settings.push_back(p);
    }

    Extremes seen;
    for (double rate : kRates)
        for (std::size_t i = 0; i < settings.size(); ++i)
            for (float tune : {-12.0f, 0.0f, 12.0f}) {
                ModelParams p = settings[i];
                p.tuneSemitones = tune;
                std::string name = fmt("%.0f Hz, Tune %+.0f, mods", rate, double(tune));
                for (std::size_t m = 0; m < specs.size(); ++m)
                    name += fmt(" %.2g", double(p.mods[m]));
                seen.take(model, rate, p, name);
            }
    const std::vector<float> usual = render(model, 48000.0, 512, 512, 24000, {strike(100, 1.0f)});
    const double over = dbOf(seen.loudest / maxAbs(usual, 0, int(usual.size())));
    check(seen.bad == 0, fmt("ten-Strike rolls and a Choke at every corner of the settings, 32 to 192 kHz: no NaN/Inf in "
                             "%.0f renders", double(seen.renders)));
    check(over <= 40.0,
          fmt("  and bounded: at most %+.1f dB over one ordinary Strike (<= +40), at ", over) + seen.loudestAt);
    check(seen.growth <= 1.0 && seen.longGrowth <= 0.9,
          fmt("  and every last ring dies down: its second 0.1 s peaks at no more than its first; %.0f that beat past it were given "
              "4 s, and the last second's RMS is at most %.4f of the first's (<= 0.9), at ",
              double(seen.longer), seen.longGrowth) +
              seen.longGrowthAt);
}

// Every slider thrown to a random place at every block, during a roll and through the ring after it; then left alone.
void checkThrownSliders(DrumModel& model)
{
    std::size_t bad = 0;
    double worst = 0.0, growth = 0.0;
    for (double rate : kRates)
        for (int block : {64, 512}) {
            std::mt19937 random(unsigned(rate) + unsigned(block));
            std::uniform_real_distribution<float> anywhere(0.0f, 1.0f);
            const int thrown = seconds(0.8, rate), total = seconds(1.3, rate);
            ModelParams params = defaultParamsFor(model);
            model.prepare(rate, block);
            model.reset();
            const std::vector<float> y = renderBlocks(model, block, total, rollAndChoke(rate), [&](int start) {
                if (start < thrown) {
                    for (float& mod : params.mods)
                        mod = random() % 3 == 0 ? float(random() % 2) : anywhere(random);
                    params.tuneSemitones = 24.0f * anywhere(random) - 12.0f;
                    params.decay = 4.0f;
                }
                return params;
            });
            bad += countNonFinite(y);
            worst = std::max(worst, maxAbs(y, 0, total));
            const double early = maxAbs(y, thrown, seconds(1.0, rate)), late = maxAbs(y, seconds(1.1, rate), total);
            if (early > 1e-6)
                growth = std::max(growth, late / early);
        }
    const std::vector<float> usual = render(model, 48000.0, 512, 512, 24000, {strike(100, 1.0f)});
    const double over = dbOf(worst / maxAbs(usual, 0, int(usual.size())));
    check(bad == 0 && over <= 40.0 && growth <= 1.05,
          fmt("every slider thrown anywhere at every block during a roll, 32 to 192 kHz: finite, at most %+.1f dB over one "
              "Strike (<= +40); left alone it doesn't grow, %.3f (<= 1.05)", over, growth));
}

// ---- Skipped while idle ------------------------------------------------------------------------------------------------

// A host may leave out a Model that isIdle(). Its next Strike sounds the same as if it had been rendered all along, also
// where a modifier has moved meanwhile. A Model whose control steps are on a grid of their own needs `skipped` to be a
// multiple of 256: KitMixer::catchUp() sees to that. The others take any number.
void checkSkippedWhileIdle(DrumModel& model, int skipped)
{
    constexpr int kBlock = 100;  // not a multiple of a control step, or every Strike comes just behind one
    const auto specs = model.paramSpecs();
    int tried = 0, asleep = 0;
    std::string differ;
    for (std::size_t i = 0; i < specs.size(); ++i)
        for (const float to : {0.0f, 1.0f}) {
            ModelParams before = defaultParamsFor(model);
            before.decay = 0.25f;
            ModelParams after = before;
            before.mods[i] = 1.0f - to;
            after.mods[i] = to;
            const auto play = [&](bool skip) {
                std::vector<float> y(kBlock);
                model.prepare(48000.0, kBlock);
                model.reset();
                std::vector<ModelEvent> events = {strike(3, 0.8f)};
                model.render(y.data(), kBlock, events, before);
                for (int b = 0; b < 48000 * 20 / kBlock && !model.isIdle(); ++b)
                    model.render(y.data(), kBlock, {}, before);
                asleep += model.isIdle();
                for (int left = skip ? 0 : skipped; left > 0; left -= kBlock)
                    model.render(y.data(), std::min(left, kBlock), {}, after);
                std::vector<float> sound;
                events = {strike(7, 0.8f)};
                for (int b = 0; b < 40; ++b) {
                    model.render(y.data(), kBlock, b == 0 ? std::span<const ModelEvent>(events) : std::span<const ModelEvent>(),
                                 after);
                    sound.insert(sound.end(), y.begin(), y.end());
                }
                return sound;
            };
            ++tried;
            if (play(false) != play(true))
                differ += std::string(" ") + specs[i].id + (to > 0.0f ? " up" : " down");
        }
    check(differ.empty() && asleep == 2 * tried,
          fmt("left out for %.0f samples while idle, with a modifier moved meanwhile: the next Strike is the same in every "
              "bit, %.0f moves", double(skipped), double(tried)) + (differ.empty() ? "" : "; not with" + differ) +
              (asleep == 2 * tried ? "" : "; it didn't always fall asleep"));
}

// ---- A slider moved while the Drum rings -------------------------------------------------------------------------------

// Each modifier (and Tune, and Decay) jumps from one end to the other 0.15 s after a Strike, at a block's edge. Whatever bends
// then stands out no more than the bends of the two settings by themselves do. The Model's control steps are counted from the
// Strike, so three places for that put the jump at three places in a control step.
void checkNoClicks(DrumModel& model, const std::vector<Setting>& sound)
{
    const double rate = 48000.0;
    const int at = 512 * 14, total = at + seconds(0.25, rate), before = seconds(0.02, rate);
    const auto specs = model.paramSpecs();
    double worst = 0.0;
    std::string worstAt, bad;
    const auto tryJump = [&](const ModelParams& from, const ModelParams& to, const std::string& name) {
        for (const int struck : {40, 51, 62}) {
            const std::vector<ModelEvent> events = {strike(struck, 0.8f)};
            const std::vector<float> a = render(model, rate, 512, 512, total, events, from);
            const std::vector<float> b = render(model, rate, 512, 512, total, events, to);
            const std::vector<float> y = renderSwitching(model, rate, 512, total, events, from, at, to);
            const double natural =
                std::max(clickiness(a, at - before, total - 300), clickiness(b, at - before, total - 300));
            const double ratio = clickiness(y, at, total - 300) / natural;
            if (countNonFinite(y) > 0)
                bad += " " + name;
            if (ratio > worst) {
                worst = ratio;
                worstAt = name;
            }
        }
    };
    const ModelParams standard = with(model, sound);
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const int ends = specs[i].kind == ParamKind::Choice ? specs[i].choiceCount : 2;
        for (int from = 0; from < ends; ++from)
            for (int to = 0; to < ends; ++to) {
                if (from == to)
                    continue;
                ModelParams a = standard, b = standard;
                a.mods[i] = float(from) / float(ends - 1);
                b.mods[i] = float(to) / float(ends - 1);
                tryJump(a, b, std::string(specs[i].id) + fmt(" %.3g to %.3g", double(specs[i].fromNorm(a.mods[i])),
                                                             double(specs[i].fromNorm(b.mods[i]))));
            }
    }
    for (float sign : {-1.0f, 1.0f}) {
        ModelParams a = standard, b = standard;
        a.tuneSemitones = -12.0f * sign;
        b.tuneSemitones = 12.0f * sign;
        tryJump(a, b, fmt("Tune %+.0f to %+.0f", double(a.tuneSemitones), double(b.tuneSemitones)));
        a = b = standard;
        a.decay = sign > 0.0f ? 0.25f : 4.0f;
        b.decay = sign > 0.0f ? 4.0f : 0.25f;
        tryJump(a, b, fmt("Decay x%.2f to x%.2f", double(a.decay), double(b.decay)));
    }
    check(bad.empty() && worst <= 2.0, fmt("a slider thrown from end to end mid-ring doesn't click: its sharpest bend "
                                           "stands out %.2f times as much as the two "
                                           "settings' own (<= 2), with ",
                                           worst) +
                                           worstAt + (bad.empty() ? "" : "; NaN/Inf:" + bad));
}

// ---- Pitch ------------------------------------------------------------------------------------------------------------

double pitchOf(DrumModel& model, const ModelParams& params, double rate, double loHz, double hiHz)
{
    const std::vector<float> y = render(model, rate, 512, 512, seconds(1.3, rate), {strike(100, 0.3f)}, params);
    const double rough = dominantFrequency(y, seconds(0.2, rate), seconds(1.2, rate), rate, loHz, hiHz, 0.25);
    return dominantFrequency(y, seconds(0.2, rate), seconds(1.2, rate), rate, rough - 0.3, rough + 0.3, 0.01);
}

// The Mode in [loHz, hiHz] sounds at the same pitch at every rate from `lowestRate` up. Returns it at 48 kHz.
double checkPitchAcrossRates(DrumModel& model, const ModelParams& params, const std::string& name, double loHz, double hiHz,
                             double lowestRate = 44100.0)
{
    std::string list;
    double lo = 1e9, hi = 0.0, at48 = 0.0;
    for (double rate : kRates) {
        if (rate < lowestRate)
            continue;
        const double hz = pitchOf(model, params, rate, loHz, hiHz);
        list += (list.empty() ? "" : ", ") + fmt("%.2f", hz);
        lo = std::min(lo, hz);
        hi = std::max(hi, hz);
        if (rate == 48000.0)
            at48 = hz;
    }
    const double cents = 1200.0 * std::log2(hi / lo);
    check(cents <= 3.0,
          name + ": " + list + fmt(" Hz at %.4g to 192 kHz, %.2f cents apart (<= 3)", lowestRate / 1000.0, cents));
    return at48;
}

// ---- WAVs ---------------------------------------------------------------------------------------------------------------

std::string besideWav(const std::string& wavPath, const std::string& suffix)
{
    const std::size_t dot = wavPath.rfind(".wav");
    return (dot == std::string::npos ? wavPath : wavPath.substr(0, dot)) + "_" + suffix + ".wav";
}

void writeWav(const std::string& path, std::vector<float> y, const char* what)
{
    // A tour's extremes go over full scale: the whole file is turned down, so its parts still compare.
    const double peak = maxAbs(y, 0, int(y.size())), gain = std::min(1.0, 0.89 / std::max(peak, 1e-9));
    for (float& sample : y)
        sample *= float(gain);
    const std::string turned = gain < 1.0 ? fmt(" (turned down by %.1f dB)", -dbOf(gain)) : "";
    if (writeWav24(path, y, 48000))
        std::printf("wrote %s: %s%s\n", path.c_str(), what, turned.c_str());
    else
        check(false, "write " + path);
}

// Soft to hard, a roll that ends in a Strike that rings, and a choked one.
void writePhrase(DrumModel& model, const std::string& path, const ModelParams& params, double ring, const char* what)
{
    const double sr = 48000.0;
    std::vector<ModelEvent> events;
    double t = 0.05;
    for (float velocity : {0.3f, 0.6f, 1.0f}) {
        events.push_back(strike(seconds(t, sr), velocity));
        t += ring;
    }
    for (int i = 0; i < 16; ++i)
        events.push_back(strike(seconds(t + 0.09 * i, sr), 0.25f + 0.045f * float(i)));
    t += 16 * 0.09 + ring;
    events.push_back(strike(seconds(t, sr), 1.0f));
    events.push_back(choke(seconds(t + 0.3, sr)));
    writeWav(path, render(model, sr, 512, 512, seconds(t + 0.8, sr), events, params), what);
}

struct Stop {
    std::vector<Setting> settings;
    float tune = 0.0f;
};

// One sound after another, two Strikes each, the settings changing between them while the last one still rings.
void writeTour(DrumModel& model, const std::string& path, const std::vector<Stop>& stops, double each, const char* what)
{
    const double sr = 48000.0;
    std::vector<ModelEvent> events;
    std::vector<std::pair<int, ModelParams>> changes;
    for (std::size_t i = 0; i < stops.size(); ++i) {
        const double t = 0.05 + each * double(i);
        changes.push_back({i == 0 ? 0 : seconds(t - 0.1, sr), with(model, stops[i].settings, stops[i].tune)});
        events.push_back(strike(seconds(t, sr), 0.5f));
        events.push_back(strike(seconds(t + 0.4 * each, sr), 1.0f));
    }
    model.prepare(sr, 256);
    model.reset();
    std::size_t next = 0;
    writeWav(path, renderBlocks(model, 256, seconds(0.05 + each * double(stops.size()), sr), events,
                                [&](int start) {
                                    while (next + 1 < changes.size() && changes[next + 1].first <= start)
                                        ++next;
                                    return changes[next].second;
                                }),
             what);
}

// ---- The solvers' energy -------------------------------------------------------------------------------------------------

template <class Solver>
struct Struck {
    std::unique_ptr<Solver> solver = std::make_unique<Solver>();
    int tickSamples;

    Struck(const typename Solver::Settings& settings, double rate) : tickSamples(int(std::lround(rate / 1500.0)))
    {
        solver->setTargets(settings);
        solver->prepare(rate, tickSamples / rate);
        GridField<float> shape;
        solver->grid().footprint(0.3, 0.35, 0.06, shape);
        solver->hold(shape);
        solver->push(shape, 1.0f);
        solver->step(1.0f);
    }
};

} // namespace

// ---- fdtd2d_surface ------------------------------------------------------------------------------------------------------

void runFdtdChecks(DrumModel& model, const ModelInfo& /*info*/, const std::string& wavPath)
{
    using Solver = FdtdSurface<float>;
    using Rim = Solver::Rim;
    const ScopedFlushDenormals flushDenormals;

    std::printf("\n-- the scheme's energy H --\n");
    // Without losses H stays what it is, right up to the stability limit: Tune +12 on the stiffest plate asks for more.
    double spread = 0.0, most = 0.0, rise = 0.0;
    for (double rate : {44100.0, 192000.0})
        for (Rim rim : {Rim::Supported, Rim::Clamped, Rim::Free})
            for (double stiffness : {0.0, 0.3, 1.0})
                for (double tune : {0.5, 2.0}) {
                    Solver::Settings s{.tensionHz = 350.0, .stiffness = stiffness, .tuneRatio = tune, .loss = 0.0,
                                       .highLoss = 0.0, .tensionRise = 0.0, .rim = rim};
                    Struck<Solver> lossless(s, rate);
                    const double start = lossless.solver->energy();
                    for (int n = 0; n < seconds(0.3, rate); ++n) {
                        lossless.solver->step(1.0f);
                        if (n % 97 == 0)
                            spread = std::max(spread, std::fabs(lossless.solver->energy() / start - 1.0));
                    }
                    most = std::max(most, lossless.solver->stability());
                    s.loss = 0.5;
                    s.highLoss = 1.5;
                    Struck<Solver> lossy(s, rate);
                    double before = lossy.solver->energy();
                    const double first = before;
                    for (int n = 0; n < seconds(0.1, rate); ++n) {
                        lossy.solver->step(1.0f);
                        const double now = lossy.solver->energy();
                        rise = std::max(rise, (now - before) / first);
                        before = now;
                    }
                }
    check(spread <= 1e-4,
          fmt("losses off, H stays within %.1e of itself over 0.3 s (<= 1e-4): every rim, drumhead to plate, up "
              "to S = %.3f",
              spread, most));
    check(rise <= 1e-6,
          fmt("losses on, H never rises from one sample to the next: by at most %.1e of its start (<= 1e-6)", rise));

    // S itself, with everything moving at once and Strikes so hard that the energy's own tension is nearly all there.
    double highest = 0.0, mostEnergy = 0.0, leftEnergy = 0.0;
    for (double rate : kRates) {
        std::mt19937 random(7);
        std::uniform_real_distribution<double> anywhere(0.0, 1.0);
        const auto somewhere = [&] {
            return Solver::Settings{.tensionHz = 30.0 + 320.0 * anywhere(random),
                                    .stiffness = double(random() % 3) / 2.0,
                                    .tuneRatio = std::exp2(2.0 * anywhere(random) - 1.0),
                                    .loss = 1.0,
                                    .highLoss = 6.0 * std::pow(anywhere(random), 6.0),
                                    .tensionRise = 1.0,
                                    .rim = Rim(random() % 3)};
        };
        Struck<Solver> moving(somewhere(), rate);
        GridField<float> shape;
        moving.solver->grid().footprint(0.5, 0.35, 0.03, shape);
        for (int n = 0; n < seconds(3.0, rate); ++n) {
            const bool struck = n < seconds(1.0, rate);
            if (struck && n % (3 * moving.tickSamples) == 0)
                moving.solver->setTargets(somewhere());
            if (n % moving.tickSamples == 0) {
                const double h = moving.solver->tick() / Solver::kReferenceEnergy;
                mostEnergy = std::max(mostEnergy, std::isfinite(h) ? h : 1e30);
            }
            if (struck && n % seconds(0.05, rate) == 0)
                moving.solver->push(shape, 3.0f);
            moving.solver->step(1.0f);
            highest = std::max(highest, moving.solver->stability());
        }
        const double h = moving.solver->energy() / Solver::kReferenceEnergy;
        leftEnergy = std::max(leftEnergy, std::isfinite(h) ? h : 1e30);
    }
    check(highest <= Solver::kStabilityLimit + 1e-5,
          fmt("settings thrown about every 2 ms for 1 s while struck three times as hard as "
              "can be: S at most %.4f (<= %.2f)",
              highest, Solver::kStabilityLimit));
    check(mostEnergy >= 5.0 && mostEnergy <= 1000.0 && leftEnergy <= 0.1 * mostEnergy,
          fmt("  and H at most %.0f times an ordinary full Strike's (5 to 1000), then %.1e 2 s later (<= a tenth)",
              mostEnergy, leftEnergy));

    std::printf("\n-- every setting --\n");
    checkExtremes(model, {"tension", "stiffness", "high_damping", "rim", "tension_rise"});
    checkThrownSliders(model);
    const std::vector<Setting> plate = {{"tension", 30.0f}, {"stiffness", 0.7f}, {"rim", 2.0f}, {"high_damping", 0.03f},
                                        {"tension_rise", 0.1f}, {"strike_position", 0.6f}, {"beater_width", 0.05f}};
    checkSkippedWhileIdle(model, 300);
    std::printf("drumhead: ");
    checkNoClicks(model, {});
    std::printf("plate: ");
    checkNoClicks(model, plate);

    std::printf("\n-- pitch --\n");
    const std::vector<Setting> head = {
        {"tension", 140.0f}, {"stiffness", 0.0f}, {"tension_rise", 0.0f}, {"high_damping", 0.02f}};
    const double fundamental = checkPitchAcrossRates(model, with(model, head), "a 140 Hz drumhead", 130.0, 150.0, 32000.0);
    check(std::fabs(fundamental / 140.0 - 1.0) <= 0.001,
          fmt("  which is the Tension slider's 140 Hz: %.2f (within 0.1%%)", fundamental));
    const double up = checkPitchAcrossRates(model, with(model, head, 12.0f), "Tune +12", 270.0, 290.0, 32000.0);
    const double down = checkPitchAcrossRates(model, with(model, head, -12.0f), "Tune -12", 65.0, 75.0, 32000.0);
    check(std::fabs(up / fundamental - 2.0) <= 0.004 && std::fabs(down / fundamental - 0.5) <= 0.001,
          fmt("  an octave up and down: x%.4f, x%.4f", up / fundamental, down / fundamental));
    // The circle's own Modes, though the grid is square: zeros of J1, J2 over J0's first.
    for (const auto& [ratio, name] : {std::pair{1.5933, "(1,1)"}, std::pair{2.1355, "(2,1)"}, std::pair{2.9173, "(1,2)"}}) {
        const double hz = pitchOf(model, with(model, head), 48000.0, 140.0 * ratio * 0.98, 140.0 * ratio * 1.02);
        check(std::fabs(hz / fundamental / ratio - 1.0) <= 0.01,
              std::string("  its Mode ") + name +
                  fmt(" at %.4f of the fundamental: %.4f in theory (within 1%%)", hz / fundamental, ratio));
    }
    for (const auto& [rim, name, lo, hi] :
         {std::tuple{0.0f, "supported", 130.0, 145.0}, std::tuple{1.0f, "clamped", 165.0, 180.0},
          std::tuple{2.0f, "free", 52.0, 58.0}}) {
        const ModelParams stiff = with(model, {{"tension", 30.0f},
                                               {"stiffness", 1.0f},
                                               {"tension_rise", 0.0f},
                                               {"high_damping", 0.01f},
                                               {"rim", rim},
                                               {"strike_position", 0.8f},
                                               {"pickup_position", 0.8f}});
        const double hz = checkPitchAcrossRates(model, stiff, std::string("the stiffest plate, ") + name, lo, hi);
        // Tune +12 there asks for more than the bound has: every rate from 44.1 kHz up must stop at the same pitch.
        ModelParams tuned = stiff;
        tuned.tuneSemitones = 12.0f;
        const double top = checkPitchAcrossRates(model, tuned, "  with Tune +12, held by the bound", hz * 1.32, hz * 1.40);
        report(fmt("  the bound lets it rise by %.2f semitones of the 12", 12.0 * std::log2(top / hz)));
    }
    // Plates without tension against thin-plate theory's omega R^2 / kappa: a free (nu = 0.3) and a clamped round plate, solved
    // from their characteristic equations in J_m and I_m, and for the supported rim the limit of supported polygons, the
    // squares of J0's, J1's and J2's first zeros.
    const double kappa = std::sqrt(4.0 * Solver::kStiffnessShare / Solver::kBendingBound) * models::kSpacing *
                         models::kSpacing * Solver::kReferenceRate;
    for (const auto& [rim, name, theory, within] :
         {std::tuple{Rim::Free, "free", std::array{5.358, 9.003, 12.439}, 0.04},
          std::tuple{Rim::Clamped, "clamped", std::array{10.216, 21.26, 34.88}, 0.06},
          std::tuple{Rim::Supported, "supported", std::array{5.783, 14.682, 26.374}, 0.015}}) {
        Struck<Solver> plateAlone({.tensionHz = 0.0, .stiffness = 1.0, .loss = 0.5, .highLoss = 0.0, .rim = rim}, 48000.0);
        std::vector<float> y;
        const auto taps = models::Taps::at(0.75, 2.0);
        for (int n = 0; n < 96000; ++n) {
            y.push_back(plateAlone.solver->read(taps));
            plateAlone.solver->step(1.0f);
        }
        std::string list;
        double off = 0.0;
        for (double lambda : theory) {
            const double hz = lambda * kappa / (2.0 * std::numbers::pi);
            const double found = dominantFrequency(y, 0, 96000, 48000.0, hz * 0.90, hz * 1.05, 0.05);
            off = std::max(off, std::fabs(found / hz - 1.0));
            list += fmt(" %.2f (%.2f)", lambda * found / hz, lambda);
        }
        check(off <= within, std::string("a plate alone, ") + name + ": omega R^2 / kappa =" + list +
                                 fmt(" in brackets thin-plate theory's: within %.1f%% (<= %.1f%%)", 100.0 * off, 100.0 * within));
    }

    std::printf("\n-- the pitch dive --\n");
    ModelParams diving = with(model, head);
    set(model, diving, "tension_rise", 1.0f);
    const auto dive = [&](float velocity) {
        const std::vector<float> y = render(model, 48000.0, 512, 512, 96000, {strike(0, velocity)}, diving);
        return 12.0 * std::log2(dominantFrequency(y, 480, 3360, 48000.0, 120.0, 215.0) /
                                dominantFrequency(y, 72000, 96000, 48000.0, 120.0, 215.0));
    };
    const double hard = dive(1.0f), soft = dive(0.15f);
    check(hard >= 1.0 && soft <= 0.35 * hard,
          fmt("Pitch Dive full up, a hard Strike starts %.2f semitones high (>= 1), a soft one %.2f (<= 35%% of it)", hard,
              soft));

    std::printf("\n-- WAVs --\n");
    writePhrase(model, besideWav(wavPath, "drum"), with(model, {}), 0.9, "as a drum: the default tom");
    writePhrase(model, besideWav(wavPath, "plate"), with(model, plate), 2.2, "as a plate: stiff, thin-rimmed, free");
    writeTour(
        model, wavPath,
        {{{}},
         {{{"tension", 60.0f}}},
         {{{"tension", 300.0f}}},
         {{{"tension", 80.0f}, {"stiffness", 0.15f}}},
         {{{"tension", 40.0f}, {"stiffness", 0.5f}}},
         {{{"tension", 40.0f}, {"stiffness", 1.0f}}},
         {{{"tension", 40.0f}, {"stiffness", 1.0f}, {"rim", 1.0f}}},
         {{{"tension", 40.0f}, {"stiffness", 1.0f}, {"rim", 2.0f}}},
         {{{"tension", 40.0f}, {"stiffness", 1.0f}, {"rim", 2.0f}, {"strike_position", 0.9f}, {"high_damping", 0.01f}}},
         {{{"strike_position", 0.0f}, {"pickup_position", 0.0f}}},
         {{{"strike_position", 0.9f}, {"pickup_position", 0.85f}}},
         {{{"high_damping", 1.2f}}},
         {{{"beater_width", 0.4f}}},
         {{{"beater_width", 0.03f}, {"high_damping", 0.03f}}},
         {{{"tension_rise", 1.0f}}},
         {{}, 7.0f}},
        1.6,
        "a tour, 1.6 s each (a medium and a hard Strike): default, tension 60 and 300 Hz, stiffness 0.15, 0.5, 1, then "
        "clamped, "
        "free, free and struck at the edge, center, rim, muffled, wide mallet, sharp stick, pitch dive, Tune +7");
}

// ---- dwm2d_mesh ----------------------------------------------------------------------------------------------------------

void runMeshChecks(DrumModel& model, const ModelInfo& /*info*/, const std::string& wavPath)
{
    using Solver = WaveguideMesh<float>;
    const ScopedFlushDenormals flushDenormals;

    std::printf("\n-- the mesh's energy --\n");
    // Without losses the scheme keeps the energy, which double shows; and float, whose rounding must go one way or the other,
    // only ever loses some.
    double spread = 0.0, grown = 0.0, lost = 0.0, rise = 0.0;
    const auto somewhere = [](std::mt19937& random, double losses, auto& settings) {
        std::uniform_real_distribution<double> anywhere(0.0, 1.0);
        settings.pitchHz = 30.0 + 320.0 * anywhere(random);
        settings.tuneRatio = std::exp2(2.0 * anywhere(random) - 1.0);
        settings.loss = losses * anywhere(random);
        settings.highLoss = losses * 100.0 * anywhere(random);
        settings.reflection = 2.0 * anywhere(random) - 1.0;
        settings.rimDamping = losses * anywhere(random);
    };
    const auto run = [&]<class S>(std::type_identity<S>, const typename S::Settings& first, double rate, double losses,
                                  bool thrown, auto&& each) {
        std::mt19937 random(11);
        typename S::Settings settings = first;
        Struck<S> mesh(settings, rate);
        const double start = mesh.solver->energy();
        double before = start;
        for (int n = 0; n < seconds(0.3, rate); ++n) {
            if (thrown && n % (3 * mesh.tickSamples) == 0) {
                somewhere(random, losses, settings);
                mesh.solver->setTargets(settings);
            }
            if (thrown && n % mesh.tickSamples == 0)
                mesh.solver->tick();
            mesh.solver->step(1.0f);
            const double now = mesh.solver->energy();
            each(now / start, (now - before) / start);
            before = now;
        }
    };
    using Exact = WaveguideMesh<double>;
    for (double rate : kRates) {
        const auto lossless = [&](double pitch, double reflection, bool thrown) {
            if (rate <= 48000.0)
                run(std::type_identity<Exact>{}, {.pitchHz = pitch, .loss = 0.0, .highLoss = 0.0, .reflection = reflection},
                    rate, 0.0, thrown, [&](double share, double) { spread = std::max(spread, std::fabs(share - 1.0)); });
            run(std::type_identity<Solver>{}, {.pitchHz = pitch, .loss = 0.0, .highLoss = 0.0, .reflection = reflection},
                rate, 0.0, thrown, [&](double share, double) {
                    grown = std::max(grown, share - 1.0);
                    lost = std::max(lost, 1.0 - share);
                });
        };
        for (double reflection : {-1.0, 0.8, 1.0})
            for (double pitch : {15.0, 700.0})
                lossless(pitch, reflection, false);
        lossless(100.0, 0.0, true);
        for (double pitch : {15.0, 700.0})
            run(std::type_identity<Solver>{},
                {.pitchHz = pitch, .loss = 0.5, .highLoss = 6.0, .reflection = 1.0, .rimDamping = 0.01}, rate, 1.0, false,
                [&](double, double step) { rise = std::max(rise, step); });
        run(std::type_identity<Solver>{}, {}, rate, 1.0, true, [&](double, double step) { rise = std::max(rise, step); });
    }
    check(spread <= 1e-9,
          fmt("losses off, the energy stays within %.1e of itself over 0.3 s in double (<= 1e-9): 15 to 700 Hz, rim "
              "reflection -1 to +1, and with pitch, Tune and rim thrown about every 2 ms",
              spread));
    check(grown <= 1e-5 && lost <= 0.05, fmt("in float it never grows: at most %.1e over its start (<= 1e-5, a few samples' "
                                             "rounding), 32 to 192 kHz; that rounding then takes up to %.2f%% (<= 5%%)",
                                             grown, 100.0 * lost));
    check(rise <= 1e-6,
          fmt("losses on, steady or thrown about, it never rises from one sample to the next: by at most %.1e of its "
              "start (<= 1e-6)",
              rise));

    std::printf("\n-- every setting --\n");
    checkExtremes(model, {"pitch", "rim_reflection", "rim_damping", "mesh_lowpass", "hardness"});
    checkThrownSliders(model);
    checkSkippedWhileIdle(model, 300);
    const std::vector<Setting> plate = {{"pitch", 170.0f},       {"rim_reflection", 1.0f},  {"rim_damping", 0.0f},
                                        {"mesh_lowpass", 0.01f}, {"strike_position", 0.8f}, {"hardness", 1.0f},
                                        {"second_pickup", 0.7f}};
    std::printf("drumhead: ");
    checkNoClicks(model, {});
    std::printf("free sheet: ");
    checkNoClicks(model, plate);

    std::printf("\n-- pitch and rim --\n");
    const std::vector<Setting> head = {{"pitch", 110.0f}, {"rim_damping", 0.0f}, {"mesh_lowpass", 0.02f}};
    const double fundamental = checkPitchAcrossRates(model, with(model, head), "a 110 Hz drumhead", 105.0, 115.0, 32000.0);
    check(std::fabs(fundamental / 110.0 - 1.0) <= 0.001,
          fmt("  which is the Pitch slider's 110 Hz: %.2f (within 0.1%%)", fundamental));
    const double up = checkPitchAcrossRates(model, with(model, head, 12.0f), "Tune +12", 210.0, 230.0, 32000.0);
    check(std::fabs(up / fundamental - 2.0) <= 0.004, fmt("  an octave: x%.4f", up / fundamental));
    std::vector<Setting> top = head;
    top[0].second = 350.0f;
    checkPitchAcrossRates(model, with(model, top, 12.0f), "Pitch 350 Hz and Tune +12", 680.0, 720.0);
    std::vector<Setting> loose = head;
    loose.push_back({"rim_reflection", 1.0f});
    const double freeHz =
        checkPitchAcrossRates(model, with(model, loose), "the free rim's lowest Mode", 75.0, 95.0, 32000.0);
    check(std::fabs(freeHz / fundamental / 0.7656 - 1.0) <= 0.015,
          fmt("  at %.4f of the held one: 1.8412 / 2.4048 = 0.7656 in theory (within 1.5%%)", freeHz / fundamental));
    std::vector<Setting> open = head;
    open[1].second = 1.0f;
    const auto lateLevel = [&](const std::vector<Setting>& settings) {
        const std::vector<float> y = render(model, 48000.0, 512, 512, 14400, {strike(0, 0.8f)}, with(model, settings));
        return rms(y, 4800, 14400);
    };
    const double swallowed = dbOf(lateLevel(open) / lateLevel(head));
    check(swallowed <= -30.0,
          fmt("Rim Damping 1 swallows what arrives: %.0f dB against 0, 0.1-0.3 s after a Strike (<= -30)", swallowed));

    std::printf("\n-- WAVs --\n");
    writePhrase(model, besideWav(wavPath, "drum"), with(model, {}), 0.8, "as a drum: the default tom");
    writePhrase(model, besideWav(wavPath, "plate"), with(model, plate), 2.2,
                "as a plate: a free sheet, hardly damped, two pickups");
    writeTour(model, wavPath,
              {{{}},
               {{{"pitch", 50.0f}}},
               {{{"pitch", 300.0f}}},
               {{{"rim_reflection", 0.5f}}},
               {{{"rim_reflection", 0.9f}}},
               {{{"rim_reflection", 1.0f}}},
               {{{"rim_reflection", 1.0f}, {"mesh_lowpass", 0.01f}, {"pitch", 200.0f}, {"strike_position", 0.8f}}},
               {{{"rim_damping", 0.1f}}},
               {{{"rim_damping", 1.0f}}},
               {{{"mesh_lowpass", 1.2f}}},
               {{{"mesh_lowpass", 0.004f}}},
               {{{"strike_position", 0.0f}, {"pickup_position", 0.0f}}},
               {{{"strike_position", 0.9f}, {"pickup_position", 0.85f}}},
               {{{"hardness", 0.0f}}},
               {{{"hardness", 1.0f}}},
               {{{"second_pickup", 1.0f}}},
               {{}, 7.0f}},
              1.6,
              "a tour, 1.6 s each (a medium and a hard Strike): default, pitch 50 and 300 Hz, rim sprung at 0.5 and 0.9, "
              "free, free and "
              "bright, rim damped 0.1 and 1, low-pass strong and nearly off, center, rim, soft mallet, hard stick, second "
              "pickup, Tune +7");
}

// ---- modal_parametric ------------------------------------------------------------------------------------------------------

void runParametricChecks(DrumModel& model, const ModelInfo& /*info*/, const std::string& wavPath)
{
    std::printf("\n-- every setting --\n");
    checkExtremes(model, {"strategy", "mode_count", "pitch", "stretch", "decay_tilt", "ring_time"});
    checkThrownSliders(model);
    checkSkippedWhileIdle(model, 256);
    std::printf("drumhead: ");
    checkNoClicks(model, {});
    const std::vector<Setting> plate = {{"strategy", 1.0f}, {"mode_count", 256.0f}, {"pitch", 60.0f}, {"decay_tilt", 0.45f},
                                        {"hardness", 0.95f}, {"ring_time", 7.0f}, {"strike_position", 0.75f}};
    std::printf("plate: ");
    checkNoClicks(model, plate);

    std::printf("\n-- where the Modes sit --\n");
    // Each law's first Modes, those a Strike at 0.3 R excites well.
    struct Law {
        const char* name;
        float index;
        std::vector<double> ratios;
        double tolerance;
    };
    const Law laws[] = {
        {"Bessel Membrane", 0.0f, {1.0, 1.5933, 2.2954, 2.9173}, 0.0005},
        {"Chladni Plate", 1.0f, {1.0, 2.25, 4.0}, 0.031},  // each moved by up to 3%
        {"Ideal Bar", 2.0f, {1.0, 2.7565, 5.4039, 8.9330}, 0.0005},
        {"Power Law", 3.0f, {1.0}, 0.0005}};
    const std::vector<Setting> open = {{"pitch", 200.0f}, {"mode_count", 40.0f}, {"decay_tilt", 0.0f}, {"ring_time", 8.0f},
                                       {"hardness", 1.0f}};
    for (const Law& law : laws) {
        std::vector<Setting> settings = open;
        settings.push_back({"strategy", law.index});
        std::string list;
        double off = 0.0;
        for (double ratio : law.ratios) {
            const double reach = std::max(0.01, law.tolerance);
            const double hz =
                pitchOf(model, with(model, settings), 48000.0, 200.0 * ratio * (1.0 - reach), 200.0 * ratio * (1.0 + reach));
            off = std::max(off, std::fabs(hz / (200.0 * ratio) - 1.0));
            list += fmt(" %.3f", hz / 200.0);
        }
        check(off <= law.tolerance, std::string(law.name) + ": Modes at" + list +
                                        fmt(" of the fundamental, within %.2f%% of the law "
                                            "(<= %.2f%%)",
                                            100.0 * off, 100.0 * law.tolerance));
    }
    checkPitchAcrossRates(model, with(model, open), "the drumhead's fundamental", 190.0, 210.0, 32000.0);

    // The shapes: at the center only round Modes sound, and a free bar's center is a node of every second Mode.
    const auto level = [&](std::vector<Setting> settings, float position, double hz) {
        settings.push_back({"strike_position", position});
        const std::vector<float> y = render(model, 48000.0, 512, 512, 48000, {strike(0, 0.8f)}, with(model, settings));
        const Spectrum s = powerSpectrum(y, 4800, 48000, 48000.0);
        return bandEnergy(s, hz - 6.0, hz + 6.0);
    };
    const double membraneNull = db(level(open, 0.0f, 318.66) / level(open, 0.4f, 318.66));
    std::vector<Setting> bar = open;
    bar.push_back({"strategy", 2.0f});
    const double barNull = db(level(bar, 0.0f, 551.3) / level(bar, 0.6f, 551.3));
    check(membraneNull <= -40.0 && barNull <= -40.0, fmt("struck at the center, the drumhead's (1,1) is %.0f dB down on a "
                                                         "Strike at 0.4 R, and the bar's second Mode %.0f dB "
                                                         "(<= -40)",
                                                         membraneNull, barNull));

    // More Modes, or other laws, at about the same level.
    double lo = 1e9, hi = -1e9;
    for (float strategy = 0.0f; strategy < 5.0f; strategy += 1.0f)
        for (float count : {16.0f, 64.0f, 256.0f}) {
            const std::vector<float> y = render(model, 48000.0, 512, 512, 24000, {strike(0, 1.0f)},
                                                with(model, {{"strategy", strategy}, {"mode_count", count}}));
            const double loud = dbOf(rms(y, 0, 4800));
            lo = std::min(lo, loud);
            hi = std::max(hi, loud);
        }
    check(hi - lo <= 9.0,
          fmt("strategies and Mode counts are within %.1f dB of each other over a Strike's first 0.1 s (<= 9)", hi - lo));

    std::printf("\n-- WAVs --\n");
    writePhrase(model, besideWav(wavPath, "drum"), with(model, {}), 0.8, "as a drum: the default Bessel membrane");
    writePhrase(model, besideWav(wavPath, "plate"), with(model, plate), 2.5, "as a plate: 256 Modes by Chladni's law");
    writeTour(
        model, wavPath,
        {{{}},
         {{{"strategy", 1.0f}}},
         {{{"strategy", 2.0f}}},
         {{{"strategy", 3.0f}}},
         {{{"strategy", 4.0f}}},
         {{{"mode_count", 16.0f}}},
         {{{"mode_count", 256.0f}}},
         {{{"pitch", 50.0f}}},
         {{{"pitch", 400.0f}}},
         {{{"stretch", 0.6f}}},
         {{{"stretch", 1.5f}}},
         {{{"strike_position", 0.0f}}},
         {{{"strike_position", 0.95f}}},
         {{{"decay_tilt", 0.0f}}},
         {{{"decay_tilt", 2.0f}}},
         {{{"hardness", 0.0f}}},
         {{{"hardness", 1.0f}}},
         {{{"ring_time", 0.2f}}},
         {{{"ring_time", 6.0f}}}},
        1.6,
        "a tour, 1.6 s each (a medium and a hard Strike): default, then Chladni plate, bar, power law, random clusters, 16 "
        "and 256 "
        "Modes, pitch 50 and 400 Hz, stretch 0.6 and 1.5, center, rim, decay tilt 0 and 2, soft, hard, ring 0.2 and 6 s");
}

} // namespace drum::test
