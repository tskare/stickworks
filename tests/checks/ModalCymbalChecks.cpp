// The modal cymbals' own checks:
//   - modal_cymbal_cpu (Phases 1-2): no NaN/Inf, an attack transient, a decaying tail, faster decay on a Choke, a
//     Strike after a Choke sounding as on an unchoked cymbal, block-size invariance, 44.1 vs 48 kHz spectra, its
//     level, tick, tilt, decay and superposition, and the Bloom;
//   - modal_cymbal (Phase 3): the same checks, and the same Strikes against modal_cymbal_cpu (the two differ only by
//     float rounding);
//   - modal_ride, modal_flat_ride and modal_crash18: the same Strikes against their CPU Models. What every cymbal is
//     asked besides (its spots, Tune, going idle) is in CymbalSpotChecks.cpp.

#include "DrumData.h"
#include "ModalCymbal.h"
#include "ModelRegistry.h"
#include "TestAudioUtils.h"
#include "checks/ModelChecks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace drum::test {
namespace {

// The GPU Model against the CPU Model on the same Strikes (spec Phase 3, "Verification"): they share the Mode data,
// the Excitation and the Bloom, and the CPU uploads every coefficient the GPU multiplies, so they differ only by float
// rounding (the order of the sum over Modes, and the cascade in float). Measured on the M2 Pro: max |diff| up to
// 2.2e-6 of the peak, and every octave of the difference 90 dB or more under the CPU Model's (both in the 210-Strike
// case; the others stay under 1.1e-6 and -97 dB). The tolerances leave about 4.5x and 10 dB of room; a noise seed
// off by one, a stage gain off by 1% (-41 dB) or a Strike a sample late fails them. If the difference ever jumps to
// about 1e-4, concentrated in 250 Hz-1 kHz, look first at drainFactor: the match relies on clang and the Metal
// compiler rounding its polynomial the same way.
void runGpuCpuComparison(DrumModel& gpu, const std::string& gpuId)
{
    const std::string cpuId = gpuId + "_cpu";
    std::printf("\n-- %s against %s on the same Strikes --\n", gpuId.c_str(), cpuId.c_str());
    std::string error;
    const auto cpu = ModelRegistry::create(cpuId, &error);
    check(cpu != nullptr, "create(\"" + cpuId + "\") for the comparison" + (cpu ? "" : ": " + error));
    if (!cpu)
        return;
    constexpr double kMaxShareOfPeak = 1e-5;
    constexpr double kMaxOctaveDb = -80.0;

    struct Case {
        const char* what;
        double sampleRate;
        int blockSize;
        double seconds;
        std::vector<std::pair<double, float>> strikes;  // time (s), velocity; velocity < 0 is a Choke
        ModelParams params;
        double switchAt = 1e9;  // seconds
        ModelParams after = {};
        bool spots = false;     // the Strikes land on the bow, the bell and the edge in turn, not at Default
    };
    const ModelParams standard = defaultParamsFor(gpu);
    ModelParams bloomOff = standard;
    set(gpu, bloomOff, "bloom", 0.0f);
    ModelParams sliders = standard;
    set(gpu, sliders, "bloomArrivalMs", 23.0f);
    set(gpu, sliders, "bloomSustainS", 0.9f);
    set(gpu, sliders, "bloomSpeed", 1.3f);
    set(gpu, sliders, "bloomLevel", 1.5f);
    set(gpu, sliders, "darkStartDb", 6.0f);
    ModelParams decayMoved = sliders;
    decayMoved.decay = 0.6f;
    ModelParams spread35 = standard, spread80 = standard;
    set(gpu, spread35, "bloomSpread", 0.35f);
    set(gpu, spread80, "bloomSpread", 0.8f);
    ModelParams down5 = standard, up5 = standard, up12 = standard;
    down5.tuneSemitones = -5.0f;
    up5.tuneSemitones = 5.0f;
    up12.tuneSemitones = 12.0f;
    std::vector<std::pair<double, float>> roll;
    for (int i = 0; i < 10; ++i)
        roll.push_back({0.01 + 0.25 * i, 1.0f});
    // More Strikes in one block than the GPU Model's 128 Strike rows: 60 a few samples apart, then 150 at one sample.
    std::vector<std::pair<double, float>> pile;
    for (int i = 0; i < 60; ++i)
        pile.push_back({(100.0 + 7.0 * i) / 48000.0, 0.3f});
    for (int i = 0; i < 150; ++i)
        pile.push_back({700.0 / 48000.0, 0.02f + 0.001f * float(i % 7)});
    pile.push_back({0.8, 0.9f});
    const std::vector<Case> cases = {
        {"the Bloom off: Strike, Choke, Strike, 48 kHz, blocks of 512", 48000.0, 512, 3.0,
         {{0.003, 0.8f}, {1.5, -1.0f}, {2.0, 0.6f}}, bloomOff},
        {"a hard and a soft Strike, a Choke, a re-Strike, 48 kHz, blocks of 73", 48000.0, 73, 3.0,
         {{0.003, 1.0f}, {1.1, 0.3f}, {1.6, -1.0f}, {1.9, 0.7f}}, standard},
        {"a roll of ten hard Strikes, 44.1 kHz, blocks of 512", 44100.0, 512, 3.0, roll, standard},
        {"the Bloom's sliders, and Decay moved mid-control-block, blocks of 96", 48000.0, 96, 3.0,
         {{0.002, 1.0f}, {1.3, 0.8f}}, sliders, 0.7, decayMoved},
        {"the Bloom switched on while the cymbal rings, blocks of 128", 48000.0, 128, 3.0,
         {{0.01, 1.0f}, {2.0, 0.9f}}, bloomOff, 1.0, standard},
        {"the Bloom's spread at 0.35, 44.1 kHz, blocks of 512", 44100.0, 512, 3.0,
         {{0.003, 1.0f}, {1.5, 0.8f}}, spread35},
        {"the Bloom's spread moved alone, mid-control-block, blocks of 96", 48000.0, 96, 3.0,
         {{0.002, 1.0f}, {1.3, 0.8f}}, spread35, 0.7, spread80},
        {"210 Strikes in one block of 1024, 150 of them at one sample", 48000.0, 1024, 1.5, pile, standard},
        {"same-sample Strikes and Chokes, 96 kHz, blocks of 100", 96000.0, 100, 2.0,
         {{256.0 / 96000.0, 1.0f}, {256.0 / 96000.0, 0.5f}, {0.6, -1.0f}, {0.6, 0.9f}, {0.9, 0.4f}, {0.9, -1.0f},
          {1.4, 1.0f}}, standard},
        {"Tune -5, 48 kHz, blocks of 512", 48000.0, 512, 3.0, {{0.003, 1.0f}, {1.5, 0.8f}}, down5},
        {"Tune +5, 48 kHz, blocks of 512", 48000.0, 512, 3.0, {{0.003, 1.0f}, {1.5, 0.8f}}, up5},
        {"Tune moved from 0 to +12 while the cymbal rings, 44.1 kHz, blocks of 96", 44100.0, 96, 3.0,
         {{0.002, 1.0f}, {1.3, 0.8f}}, standard, 0.7, up12},
        {"Tune moved from +12 to -5 while the cymbal rings, 32 kHz, blocks of 96", 32000.0, 96, 3.0,
         {{0.002, 1.0f}, {1.3, 0.8f}}, up12, 0.7, down5},
        {"Strikes on the bow, the bell and the edge, 48 kHz, blocks of 73", 48000.0, 73, 3.0,
         {{0.003, 1.0f}, {0.5, 0.9f}, {1.0, 1.0f}, {1.5, 0.4f}, {1.8, 0.6f}, {2.2, 0.8f}}, standard, 1e9, {}, true},
        {"a Choke, silence until both stop, and a Strike that wakes them, blocks of 512", 48000.0, 512, 5.0,
         {{0.003, 1.0f}, {0.6, -1.0f}, {3.7, 0.9f}}, standard},
        {"the same, blocks of 73", 48000.0, 73, 5.0, {{0.003, 1.0f}, {0.6, -1.0f}, {3.7, 0.9f}}, standard},
    };

    for (const Case& c : cases) {
        std::vector<ModelEvent> events;
        for (const auto& [t, v] : c.strikes)
            events.push_back(v < 0.0f ? choke(seconds(t, c.sampleRate)) : strike(seconds(t, c.sampleRate), v));
        if (c.spots)
            for (std::size_t i = 0; i < events.size(); ++i)
                events[i].articulation = std::array{Articulation::Bow, Articulation::Bell, Articulation::Edge}[i % 3];
        const int total = seconds(c.seconds, c.sampleRate);
        const int switchAt = c.switchAt < 1e8 ? seconds(c.switchAt, c.sampleRate) : total;
        const auto a = renderSwitching(*cpu, c.sampleRate, c.blockSize, total, events, c.params, switchAt, c.after);
        const auto b = renderSwitching(gpu, c.sampleRate, c.blockSize, total, events, c.params, switchAt, c.after);
        std::vector<float> diff(a.size());
        for (std::size_t i = 0; i < a.size(); ++i)
            diff[i] = b[i] - a[i];
        const double share = maxAbsDiff(a, b, 0, total) / std::max(maxAbs(a, 0, total), 1e-30);
        const Spectrum sa = powerSpectrum(a, 0, total, c.sampleRate);
        const Spectrum sd = powerSpectrum(diff, 0, total, c.sampleRate);
        double worst = -300.0;
        for (double lo = 62.5; lo < 0.5 * c.sampleRate; lo *= 2.0)
            worst = std::max(worst, db(bandEnergy(sd, lo, 2.0 * lo) / std::max(bandEnergy(sa, lo, 2.0 * lo), 1e-300)));
        check(countNonFinite(b) == 0 && share <= kMaxShareOfPeak && worst <= kMaxOctaveDb,
              std::string(c.what) +
                  fmt(": max|diff| %.2g of the peak, worst octave %.1f dB re the CPU Model's", share, worst) +
                  fmt(" (<= %.0e, <= %.0f dB)", kMaxShareOfPeak, kMaxOctaveDb));
    }
}

// Each cymbal's modifiers start at its own Drum data's values, bit for bit: a trip through the normalized float would
// change the default sound. On every cymbal's, and on a Drum whose values are odd ones, one beyond its slider's range.
void checkDefaultsAreTheDrumDatas()
{
    DrumData odd = drums::crash_cc0();
    odd.excitation.darkDbMax = 4.1;
    odd.bloom.tauStageS = 0.0317;
    odd.bloom.tauBathS = 2.7;
    odd.bloom.driveCompress = 0.13;
    bool exact = true;
    for (const DrumData* data : {&drums::crash_cc0(), &drums::crash_dark_cc0(), &drums::ride20(),
                                 &drums::flat_ride_cc0(), static_cast<const DrumData*>(&odd)}) {
        const cymbal::CymbalMods mods(*data);
        ModelParams params;
        for (std::size_t i = 0; i < mods.specs().size(); ++i)
            params.mods[i] = mods.specs()[i].defaultNorm;
        const cymbal::BloomSettings bloom = mods.bloom(params);
        exact = exact && bloom.on && bloom.tauStage == data->bloom.tauStageS && bloom.tauBath == data->bloom.tauBathS &&
                bloom.level == 1.0 && bloom.spread == data->bloom.driveCompress &&
                bloom.darkDb == data->excitation.darkDbMax && mods.darkDb(params) == data->excitation.darkDbMax &&
                mods.tickLevelDb(params) == 0.0f;
        params.mods[cymbal::kModTickLevel] = 0.0f;
        exact = exact && mods.tickLevelDb(params) == cymbal::kTickOffDb;
    }
    check(exact, "a cymbal's default modifiers give its own Drum data's values exactly, and the tick level's bottom no tick");
}

} // namespace

void runCymbalChecks(DrumModel& model, const ModelInfo& /*info*/, const std::string& wavPath)
{
    checkDefaultsAreTheDrumDatas();
    const double sr = 48000.0;
    ModelParams noTick = defaultParamsFor(model);
    set(model, noTick, "tickLevelDb", -40.0f);  // the tick off: what's left is the Modes alone
    // The Bloom off: Phase 1's linear cymbal, for the checks that hold only without it (superposition, the level
    // target, the darker Strike's depth). Everything else runs with the Bloom on, the default (spec Phase 2).
    ModelParams linearNoTick = noTick;
    set(model, linearNoTick, "bloom", 0.0f);

    // ---- 48 kHz Strike -> Choke -> Strike timeline (rendered in 512-sample blocks) -------------------------------
    std::printf("\n-- 48 kHz Strike -> Choke -> Strike timeline --\n");
    const int total = seconds(3.0, sr);
    const int strike1 = 137;
    const int chokeAt = seconds(1.5, sr);
    const int strike2 = seconds(2.0, sr);
    const std::vector<ModelEvent> timeline = {strike(strike1, 0.8f), choke(chokeAt), strike(strike2, 0.6f)};
    const std::vector<float> y = render(model, sr, 512, 512, total, timeline);

    check(countNonFinite(y) == 0, fmt("no NaN/Inf in %.0f samples", double(y.size())));
    check(maxAbs(y, 0, strike1) == 0.0, fmt("exact silence before the Strike (samples 0..%.0f): max|y| = %g",
                                            double(strike1 - 1), maxAbs(y, 0, strike1)));
    check(firstNonZero(y) == strike1, fmt("sound starts at the Strike's sample: %.0f (%.0f)",
                                          double(firstNonZero(y)), double(strike1)));

    // Attack transient: the first 10 ms against the ring at 0.5-1 s.
    const double attackPeak = maxAbs(y, strike1, strike1 + seconds(0.01, sr));
    const double attackRms = rms(y, strike1, strike1 + seconds(0.01, sr));
    const double ringRms = rms(y, seconds(0.5, sr), seconds(1.0, sr));
    // No upper bound: the tick's level is tuned by ear, and the level target leaves it out (spec Phase 1, "Level").
    check(attackPeak > 0.05 && std::isfinite(attackPeak),
          fmt("attack transient: peak %.4f in the first 10 ms (> 0.05)", attackPeak));
    check(db(attackRms * attackRms / (ringRms * ringRms)) > 6.0,
          fmt("attack stands out: first 10 ms RMS %.4f is %.1f dB over the 0.5-1 s ring (> 6 dB)", attackRms,
              db(attackRms * attackRms / (ringRms * ringRms))));

    // Decaying tail (unchoked): every window quieter than the one before.
    const std::vector<float> unchoked = render(model, sr, 512, 512, total, {strike(strike1, 0.8f)});
    const double tailEdges[] = {0.1, 0.5, 1.0, 1.5, 2.0, 3.0};
    bool decaying = true;
    std::string tail;
    double previous = 1e9;
    for (std::size_t i = 0; i + 1 < std::size(tailEdges); ++i) {
        const double r = rms(unchoked, seconds(tailEdges[i], sr), seconds(tailEdges[i + 1], sr));
        decaying = decaying && r < previous;
        previous = r;
        tail += fmt(" %.1f", 20.0 * std::log10(std::max(r, 1e-12)));
    }
    const double tailDrop = db(std::pow(rms(unchoked, seconds(0.1, sr), seconds(0.5, sr)) /
                                            rms(unchoked, seconds(2.0, sr), seconds(3.0, sr)), 2.0));
    check(decaying && tailDrop > 6.0, "decaying tail: RMS dBFS at 0.1/0.5/1/1.5/2-3 s:" + tail +
                                          fmt(" (falling, %.1f dB overall, > 6 dB)", tailDrop));

    // The Choke.
    check(maxAbsDiff(y, unchoked, 0, chokeAt) == 0.0,
          fmt("no change before the Choke (samples < %.0f vs an unchoked render): max|diff| = %g", double(chokeAt),
              maxAbsDiff(y, unchoked, 0, chokeAt)));
    const int c0 = chokeAt + seconds(0.2, sr), c1 = chokeAt + seconds(0.45, sr);
    const double chokedDrop = db(std::pow(rms(unchoked, c0, c1) / std::max(rms(y, c0, c1), 1e-30), 2.0));
    check(chokedDrop > 40.0, chokedDrop > 150.0
                                 ? std::string("faster decay on the Choke: 0.2-0.45 s after it, over 150 dB under "
                                               "the unchoked ring (> 40 dB)")
                                 : fmt("faster decay on the Choke: 0.2-0.45 s after it, %.1f dB under the unchoked "
                                       "ring (> 40 dB)", chokedDrop));
    const double rampRatio = rms(y, chokeAt, chokeAt + seconds(0.002, sr)) /
                             rms(unchoked, chokeAt, chokeAt + seconds(0.002, sr));
    check(rampRatio > 0.8, fmt("the Choke ramps rather than cuts: its first 2 ms keep %.2f of the RMS (> 0.8)",
                               rampRatio));
    const double steadyStep = maxStep(unchoked, chokeAt - seconds(0.01, sr), chokeAt + seconds(0.01, sr));
    const double chokeStep = maxStep(y, chokeAt, chokeAt + seconds(0.01, sr));
    check(chokeStep <= 1.0001 * steadyStep,
          fmt("Choke fades without a click: max step %.5f vs the unchoked ring's %.5f", chokeStep, steadyStep));

    // A Strike after the Choke sounds as on an unchoked cymbal (spec §2): with the Bloom and the tick off, the
    // timeline after the re-Strike is the same Strike on a silent cymbal plus the choked ring's residue. (With the
    // Bloom on, the driven Modes' noise has moved on, so the Bloom section compares band energies instead.)
    const std::vector<float> yNoTick = render(model, sr, 512, 512, total, timeline, linearNoTick);
    const std::vector<float> fresh = render(model, sr, 512, 512, total, {strike(strike2, 0.6f)}, linearNoTick);
    const double reDiff = maxAbsDiff(yNoTick, fresh, strike2, total);
    check(reDiff <= 1e-4, fmt("re-Strike after the Choke matches the same Strike on an unchoked cymbal (Bloom and "
                              "tick off): max|diff| = %g (<= 1e-4)", reDiff));
    const std::vector<float> freshTick = render(model, sr, 512, 512, total, {strike(strike2, 0.6f)});
    const double reLevel = db(std::pow(rms(y, strike2, total) / rms(freshTick, strike2, total), 2.0));
    check(std::fabs(reLevel) < 0.5, fmt("re-Strike after the Choke, with its tick and the Bloom: level %+.2f dB vs "
                                        "fresh (within 0.5 dB)", reLevel));

    const std::vector<float> again = render(model, sr, 512, 512, total, timeline);
    check(maxAbsDiff(y, again, 0, total) == 0.0, "reset() and re-render reproduce the timeline exactly, tick included");

    if (writeWav24(wavPath, y, int(sr)))
        std::printf("wrote %s (48 kHz, 24-bit mono, %.2f s, raw Model output before the host's output gain)\n",
                    wavPath.c_str(), double(total) / sr);
    else
        check(false, "write " + wavPath);

    // ---- Re-Strike by superposition (spec Phase 1, "Re-Strike") ------------------------------------------------
    std::printf("\n-- re-Strike adds to the live state (Bloom off) --\n");
    const int sTotal = seconds(1.0, sr);
    const int sA = 100, sB = seconds(0.3, sr);
    const std::vector<float> yA = render(model, sr, 512, 512, sTotal, {strike(sA, 0.7f)}, linearNoTick);
    const std::vector<float> yB = render(model, sr, 512, 512, sTotal, {strike(sB, 0.9f)}, linearNoTick);
    const std::vector<float> yAB =
        render(model, sr, 512, 512, sTotal, {strike(sA, 0.7f), strike(sB, 0.9f)}, linearNoTick);
    double superDiff = 0.0;
    for (int n = 0; n < sTotal; ++n)
        superDiff = std::max(superDiff, std::fabs(double(yAB[std::size_t(n)]) - double(yA[std::size_t(n)]) -
                                                  double(yB[std::size_t(n)])));
    check(superDiff <= 1e-5, fmt("two Strikes sound as the sum of each alone (Bloom and tick off): max|diff| = %g "
                                 "(<= 1e-5)",
                                 superDiff));

    // ---- Same-sample events apply in list order (spec §2) -----------------------------------------------------
    std::printf("\n-- same-sample events apply in list order --\n");
    const int t = seconds(0.2, sr);
    const int q0 = t + seconds(0.25, sr), q1 = seconds(0.6, sr);
    const std::vector<float> strikeThenChoke = render(model, sr, 512, 512, q1, {strike(100, 0.8f), strike(t, 0.8f),
                                                                                choke(t)});
    const std::vector<float> chokeThenStrike = render(model, sr, 512, 512, q1, {strike(100, 0.8f), choke(t),
                                                                                strike(t, 0.8f)});
    check(maxAbs(strikeThenChoke, q0, q1) < 1e-4,
          fmt("Strike then Choke at one sample: choked, max|y| 0.25 s later = %g (< 1e-4)",
              maxAbs(strikeThenChoke, q0, q1)));
    check(rms(chokeThenStrike, q0, q1) > 0.01,
          fmt("Choke then Strike at one sample: sounds, RMS 0.25 s later = %.4f (> 0.01)",
              rms(chokeThenStrike, q0, q1)));

    // ---- Block-size invariance --------------------------------------------------------------------------------
    std::printf("\n-- block-size invariance --\n");
    const int invTotal = seconds(2.5, sr);
    const std::vector<float> y512 = render(model, sr, 512, 512, invTotal, timeline);
    for (int block : {64, 73}) {
        const std::vector<float> yb = render(model, sr, 512, block, invTotal, timeline);
        const double d = maxAbsDiff(yb, y512, 0, invTotal);
        check(d <= 1e-4 && firstNonZero(yb) == firstNonZero(y512),
              fmt("blocks of %.0f vs 512: max|diff| = %g (<= 1e-4), Strike at sample %.0f in both", double(block), d,
                  double(firstNonZero(yb))));
    }

    // ---- Sample-rate independence: catches a hard-coded 48 kHz -------------------------------------------------
    // Modes alone (Bloom/tick off) so single-Strike random noise doesn't shift the centroid between rates; the
    // universal multi-Strike check covers the full sound with Bloom and tick on.
    std::printf("\n-- 44.1 kHz vs 48 kHz spectra (0.05-0.55 s, below 20 kHz) --\n");
    auto spectrumAt = [&](double rate) {
        const std::vector<float> yr = render(model, rate, 512, 512, seconds(0.6, rate), {strike(137, 0.8f)}, linearNoTick);
        check(countNonFinite(yr) == 0 && rms(yr, 0, int(yr.size())) > 1e-3,
              fmt("%.1f kHz: no NaN/Inf, and it sounds", rate / 1000.0));
        return powerSpectrum(yr, 137 + seconds(0.05, rate), 137 + seconds(0.55, rate), rate);
    };
    const Spectrum s48 = spectrumAt(48000.0);
    const Spectrum s44 = spectrumAt(44100.0);
    const double cen48 = centroidHz(s48, 20.0, 20000.0), cen44 = centroidHz(s44, 20.0, 20000.0);
    const double pk48 = peakHz(s48, 20.0, 20000.0), pk44 = peakHz(s44, 20.0, 20000.0);
    check(std::fabs(cen44 / cen48 - 1.0) <= 0.02,
          fmt("spectral centroid: %.1f Hz at 44.1 kHz vs %.1f Hz at 48 kHz (within 2%%)", cen44, cen48));
    check(std::fabs(pk44 / pk48 - 1.0) <= 0.02,
          fmt("dominant peak: %.2f Hz at 44.1 kHz vs %.2f Hz at 48 kHz (within 2%%)", pk44, pk48));
    const Spectrum s96 = spectrumAt(96000.0);
    const double cen96 = centroidHz(s96, 20.0, 20000.0);
    check(std::fabs(cen96 / cen48 - 1.0) <= 0.02,
          fmt("spectral centroid: %.1f Hz at 96 kHz vs %.1f Hz at 48 kHz (within 2%%)", cen96, cen48));
    spectrumAt(32000.0);

    // Modes at or above Nyquist are muted (spec Phase 1). The 16" table tops out at 18.3 kHz, so at 44.1 kHz and up
    // nothing is muted; at 32 kHz its Modes at 16-18.3 kHz would otherwise fold back to 13.7-16 kHz. Compare the
    // 13.7-15.8 kHz band's share against 2-13 kHz (main-table Modes only, so one normalization) at both rates,
    // with the Bloom off (its noise would differ between the rates).
    auto foldBandDb = [&](double rate) {
        const std::vector<float> yr =
            render(model, rate, 512, 512, seconds(0.6, rate), {strike(137, 0.8f)}, linearNoTick);
        const Spectrum sp = powerSpectrum(yr, 137 + seconds(0.05, rate), 137 + seconds(0.55, rate), rate);
        return db(bandEnergy(sp, 13700.0, 15800.0) / bandEnergy(sp, 2050.0, 13000.0));
    };
    const double fold32 = foldBandDb(32000.0), fold48 = foldBandDb(48000.0);
    check(std::fabs(fold32 - fold48) <= 0.2,
          fmt("no aliasing at 32 kHz: 13.7-15.8 kHz share %.2f dB vs %.2f dB at 48 kHz (within 0.2 dB)", fold32,
              fold48));

    // ---- Level, velocity, tilt, decay (spec Phase 1, "Level", "The tilt", "Velocity to A") ---------------------
    std::printf("\n-- level and the Excitation --\n");
    const int lTotal = seconds(0.5, sr);
    const std::vector<float> full = render(model, sr, 512, 512, lTotal, {strike(0, 1.0f)}, linearNoTick);
    const double fullDb = 20.0 * std::log10(maxAbs(full, 0, lTotal));
    check(std::fabs(fullDb + 6.0) <= 0.1, fmt("full-velocity Strike, no tick, no Bloom: peak %.2f dBFS (-6 +- 0.1)",
                                              fullDb));
    // With the tick the peak is higher, and by design not held to a target: the level target leaves the tick out
    // (spec Phase 1, "Level"), and the tick's level follows the recordings' first 2 ms (drum.toml [tick]).
    const std::vector<float> fullTick = render(model, sr, 512, 512, lTotal, {strike(0, 1.0f)});
    report(fmt("full-velocity Strike with its tick and the Bloom: peak %+.2f dBFS (before the host's Output Gain)",
               20.0 * std::log10(maxAbs(fullTick, 0, lTotal))));

    std::string peaks;
    bool rising = true;
    double last = 0.0;
    for (float v : {0.0f, 0.25f, 0.5f, 0.75f, 1.0f}) {
        const std::vector<float> yv = render(model, sr, 512, 512, lTotal, {strike(0, v)}, noTick);
        const double p = maxAbs(yv, 0, lTotal);
        rising = rising && p > last;
        last = p;
        peaks += fmt(" %.1f", 20.0 * std::log10(p));
    }
    check(rising, "peak rises with velocity: dBFS at velocity 0/0.25/0.5/0.75/1:" + peaks);

    // The darker Strike: at full velocity (A > 1) the Modes from 2 kHz up start darkStartDb lower against the main
    // table's Modes just below 2 kHz (both share the energy-keeping normalization; the wash lies below 1.25 kHz).
    // Bloom off: its driven Modes would add to the highs.
    auto highOverMid = [&](float darkDb) {
        ModelParams p = linearNoTick;
        set(model, p, "darkStartDb", darkDb);
        const std::vector<float> yd = render(model, sr, 512, 512, seconds(0.6, sr), {strike(0, 1.0f)}, p);
        const Spectrum sd = powerSpectrum(yd, 0, seconds(0.5, sr), sr);
        return bandEnergy(sd, 2050.0, 20000.0) / bandEnergy(sd, 1300.0, 1950.0);
    };
    const double tilt3 = db(highOverMid(3.0f) / highOverMid(0.0f));
    const double tilt6 = db(highOverMid(6.0f) / highOverMid(0.0f));
    check(std::fabs(tilt3 + 3.0) <= 0.1 && std::fabs(tilt6 + 6.0) <= 0.1,
          fmt("Dark start 3 dB / 6 dB: highs %.2f / %.2f dB against 0 dB (-3 / -6 +- 0.1)", tilt3, tilt6));

    // Decay: the slider multiplies every Mode's decay time.
    auto lateRms = [&](float decay) {
        ModelParams p = noTick;
        p.decay = decay;
        const std::vector<float> yd = render(model, sr, 512, 512, seconds(1.5, sr), {strike(0, 0.8f)}, p);
        return std::pair{rms(yd, 0, seconds(0.002, sr)), rms(yd, seconds(1.0, sr), seconds(1.5, sr))};
    };
    const auto [early05, late05] = lateRms(0.5f);
    const auto [early1, late1] = lateRms(1.0f);
    const auto [early2, late2] = lateRms(2.0f);
    check(late05 < late1 && late1 < late2 && std::fabs(db(early2 / early05)) < 0.5,
          fmt("Decay x0.5 / x1 / x2: RMS at 1-1.5 s %.1f / %.1f / %.1f dBFS (rising), same start",
              20.0 * std::log10(late05), 20.0 * std::log10(late1), 20.0 * std::log10(late2)));

    // ---- The tick (spec Phase 1, "The tick") -------------------------------------------------------------------
    std::printf("\n-- the tick --\n");
    const int tickAt = 1000;
    const std::vector<float> withTick = render(model, sr, 512, 512, seconds(1.2, sr), {strike(tickAt, 0.8f)});
    const std::vector<float> without = render(model, sr, 512, 512, seconds(1.2, sr), {strike(tickAt, 0.8f)}, noTick);
    std::vector<float> tick(withTick.size());
    for (std::size_t n = 0; n < tick.size(); ++n)
        tick[n] = withTick[n] - without[n];
    const int tickEnd = tickAt + seconds(0.002, sr) + 1;
    check(maxAbs(tick, 0, tickAt) == 0.0 && maxAbs(tick, tickEnd, int(tick.size())) == 0.0,
          fmt("the tick lasts from the Strike's sample for 2 ms: max|tick| outside = %g",
              std::max(maxAbs(tick, 0, tickAt), maxAbs(tick, tickEnd, int(tick.size())))));
    // The attack's 0-5 ms centroid, Modes and tick together, against the recordings' 6.5-9.9 kHz at every layer
    // (crash-cymbal ticket 12, "the tick itself"). Each Strike's tick is fresh noise, so average over 6 Strikes,
    // each choked 0.1 s later so the next starts on a silent cymbal.
    std::string centroids;
    for (float v : {0.25f, 0.8f, 1.0f}) {
        constexpr int kStrikes = 6;
        const int spacing = seconds(0.5, sr);
        std::vector<ModelEvent> run;
        for (int i = 0; i < kStrikes; ++i) {
            run.push_back(strike(tickAt + i * spacing, v));
            run.push_back(choke(tickAt + i * spacing + seconds(0.1, sr)));
        }
        const std::vector<float> ya = render(model, sr, 512, 512, tickAt + kStrikes * spacing, run);
        double c = 0.0;
        for (int i = 0; i < kStrikes; ++i) {
            const int at = tickAt + i * spacing;
            c += centroidHz(powerSpectrum(ya, at, at + seconds(0.005, sr), sr, false), 20.0, 20000.0) / kStrikes;
        }
        centroids += fmt(" %.0f", c);
    }
    report("attack 0-5 ms centroid at velocity 0.25/0.8/1, mean of 6 Strikes, Hz:" + centroids +
           " (the recordings: 6.5-9.9 kHz, ticket 12)");
    // Its level, measured: mean power over its length against the ring's mean power above 707 Hz at 0.25-1 s, with
    // the Bloom: ticket 12's reference, which drum.toml's [tick] level_db folds in (its law gives about 19.1 dB at
    // velocity 0.8 with the values of 2026-12-18).
    const int ring0 = tickAt + seconds(0.25, sr), ring1 = tickAt + seconds(1.0, sr);
    const Spectrum ringSpectrum = powerSpectrum(without, ring0, ring1, sr, false);
    const double ringPower = 2.0 * bandEnergy(ringSpectrum, 707.1, 24000.0) / double(ringSpectrum.fftSize) /
                             double(ring1 - ring0);
    const double tickPower = std::pow(rms(tick, tickAt, tickEnd - 1), 2.0);
    const double tickDb = db(tickPower / ringPower);
    report(fmt("tick level at velocity 0.8: %.2f dB re the ring above 707 Hz with the Bloom (drum.toml's law: "
               "about 19.1 dB)", tickDb));
    ModelParams louder = defaultParamsFor(model);
    set(model, louder, "tickLevelDb", 6.0f);
    const std::vector<float> withLouder = render(model, sr, 512, 512, tickEnd + 10, {strike(tickAt, 0.8f)}, louder);
    std::vector<float> tickLouder(withLouder.size());
    for (std::size_t n = 0; n < tickLouder.size(); ++n)
        tickLouder[n] = withLouder[n] - without[n];
    const double sliderDb = db(std::pow(rms(tickLouder, tickAt, tickEnd) / rms(tick, tickAt, tickEnd), 2.0));
    check(std::fabs(sliderDb - 6.0) <= 0.05, fmt("Tick level +6 dB raises the tick by %.2f dB", sliderDb));
    const std::vector<float> twoTicks = render(model, sr, 512, 512, tickEnd + 10, {strike(tickAt, 0.8f), strike(tickAt + 40, 0.8f)});
    const std::vector<float> twoTicksAgain =
        render(model, sr, 512, 512, tickEnd + 10, {strike(tickAt, 0.8f), strike(tickAt + 40, 0.8f)});
    check(countNonFinite(twoTicks) == 0 && maxAbsDiff(twoTicks, twoTicksAgain, 0, int(twoTicks.size())) == 0.0,
          "overlapping ticks (Strikes 40 samples apart) render, reproducibly");

    // ---- The Bloom (spec Phase 2) ------------------------------------------------------------------------------
    std::printf("\n-- the Bloom --\n");
    // Strengths A = 0.25 and 1: velocity layers 04 and 24 under drum.toml's pairing, spread over layers 1-28.
    const float soft = 3.0f / 27.0f, hard = 23.0f / 27.0f;
    const int at = seconds(0.01, sr);  // where the lab's renders put the Strike
    // Mean power in [loHz, hiHz] over y[begin, end), comparable across windows of different lengths.
    auto power = [&](const std::vector<float>& yy, int begin, int end, double loHz, double hiHz) {
        const Spectrum sp = powerSpectrum(yy, begin, end, sr);
        return bandEnergy(sp, loHz, hiHz) / double(sp.fftSize) / double(end - begin);
    };
    auto after = [&](const std::vector<float>& yy, int from, double t0, double t1, double loHz, double hiHz) {
        return power(yy, from + seconds(t0, sr), from + seconds(t1, sr), loHz, hiHz);
    };
    const int bTotal = at + seconds(3.01, sr);
    const std::vector<float> hardOn = render(model, sr, 512, 512, bTotal, {strike(at, hard)}, noTick);
    const std::vector<float> hardOff = render(model, sr, 512, 512, bTotal, {strike(at, hard)}, linearNoTick);
    const std::vector<float> softOn = render(model, sr, 512, 512, bTotal, {strike(at, soft)}, noTick);
    const std::vector<float> softOff = render(model, sr, 512, 512, bTotal, {strike(at, soft)}, linearNoTick);
    check(countNonFinite(hardOn) == 0 && countNonFinite(softOn) == 0, "no NaN/Inf with the Bloom");
    // The Model's control blocks start every 256 samples from reset(); the Strike at sample 480 lies in the one
    // starting at 256, so the Bloom reads it at 512.
    const int firstRead = (at / 256 + 1) * 256;
    check(maxAbsDiff(hardOn, hardOff, 0, firstRead) == 0.0 &&
              maxAbsDiff(hardOn, hardOff, firstRead, firstRead + 256) > 0.0,
          fmt("the Bloom reads the Strike at the next control block (sample %.0f) and not before: identical to the "
              "Bloom off until then", double(firstRead)));
    const double hardLift = db(after(hardOn, at, 0.25, 1.0, 2000.0, 8000.0) / after(hardOff, at, 0.25, 1.0, 2000.0, 8000.0));
    const double softLift = db(after(softOn, at, 0.25, 1.0, 2000.0, 8000.0) / after(softOff, at, 0.25, 1.0, 2000.0, 8000.0));
    check(hardLift > 3.0 && std::fabs(softLift) < 1.0,
          fmt("a hard Strike blooms and a soft one stays near the linear ring: 2-8 kHz at 0.25-1 s, %+.1f dB at A = 1 "
              "(> +3) and %+.1f dB at A = 0.25 (within 1) over the Bloom off", hardLift, softLift));
    // The drain: Prototype 33's low-mid fall (power at 0.8-3 s over that at 0.02-0.15 s), at 400 Hz-1 kHz, where
    // the Bloom drives nothing, so only the drain changes it. Prototype 33's own class on these tables: -15.3 dB at
    // A = 1 (its fit's table load: -16.7 dB at 400-1600 Hz).
    auto lowMidFall = [&](const std::vector<float>& yy) {
        return db(after(yy, at, 0.8, 3.0, 400.0, 1000.0) / after(yy, at, 0.02, 0.15, 400.0, 1000.0));
    };
    const double fallOn = lowMidFall(hardOn), fallOff = lowMidFall(hardOff);
    const double softFallOn = lowMidFall(softOn), softFallOff = lowMidFall(softOff);
    check(fallOn < fallOff - 2.0 && std::fabs(softFallOn - softFallOff) < 0.5,
          fmt("the drain pulls 400 Hz-1 kHz down at a hard Strike, %.1f dB vs %.1f dB with the Bloom off (over 2 dB "
              "further), and barely at a soft one, %+.2f dB", fallOn, fallOff, softFallOn - softFallOff));

    // Ten hard Strikes 0.4 s apart stay bounded (spec Phase 2, "Stability").
    auto rollPeakDb = [&](float velocity) {
        std::vector<ModelEvent> roll;
        for (int i = 0; i < 10; ++i)
            roll.push_back(strike(at + seconds(0.4 * i, sr), velocity));
        const std::vector<float> ten = render(model, sr, 512, 512, at + seconds(4.6, sr), roll, noTick);
        const std::vector<float> one = render(model, sr, 512, 512, at + seconds(4.6, sr), {strike(at, velocity)}, noTick);
        return std::pair{countNonFinite(ten) == 0, 20.0 * std::log10(maxAbs(ten, 0, int(ten.size())) /
                                                                     maxAbs(one, 0, int(one.size())))};
    };
    const auto [rollFinite, rollDb] = rollPeakDb(1.0f);
    check(rollFinite && rollDb < 6.0,
          fmt("ten full-velocity Strikes 0.4 s apart peak %+.1f dB over a single one (< +6 dB)", rollDb));
    report(fmt("ten Strikes at A = 1, 0.4 s apart: peak %+.1f dB over a single one (Prototype 33 v2: +2.9 dB)",
               rollPeakDb(hard).second));

    // A Strike after a Choke blooms as on an unchoked cymbal (spec Phase 2, "Verification"). The driven Modes' noise
    // runs from reset() whatever is struck, so both renders draw the same noise, and what's left of the choked ring,
    // bath and stages is far below audibility: the two match sample for sample, and band by band.
    const int re = at + seconds(1.3, sr);
    const std::vector<float> chokedRe = render(model, sr, 512, 512, re + seconds(1.05, sr),
                                               {strike(at, hard), choke(at + seconds(0.8, sr)), strike(re, hard)}, noTick);
    const std::vector<float> freshRe = render(model, sr, 512, 512, re + seconds(1.05, sr), {strike(re, hard)}, noTick);
    double reWorst = 0.0;
    std::string reBands;
    for (const auto& [lo, hi] : {std::pair{50.0, 1000.0}, {1000.0, 2000.0}, {2000.0, 4000.0}, {4000.0, 8000.0},
                                 {8000.0, 16000.0}}) {
        const double d = db(after(chokedRe, re, 0.25, 1.0, lo, hi) / after(freshRe, re, 0.25, 1.0, lo, hi));
        reWorst = std::max(reWorst, std::fabs(d));
        reBands += fmt(" %+.2f", d);
    }
    const double reSampleDiff = maxAbsDiff(chokedRe, freshRe, re, int(freshRe.size()));
    check(reWorst < 1.0 && reSampleDiff <= 1e-4,
          "a hard Strike after a Choke blooms as on an unchoked cymbal: 0.05-1/1-2/2-4/4-8/8-16 kHz at 0.25-1 s, dB vs "
          "fresh:" + reBands + " (each within 1 dB); " + fmt("max|diff| from the re-Strike on = %g (<= 1e-4)",
                                                             reSampleDiff));

    // The Bloom sliders (spec Phase 2, "Bloom sliders").
    auto hardWith = [&](ModelParams p) { return render(model, sr, 512, 512, bTotal, {strike(at, hard)}, p); };
    auto highs = [&](const std::vector<float>& yy, double t0, double t1) {
        return after(yy, at, t0, t1, 2000.0, 8000.0);
    };
    ModelParams level0 = noTick, level2 = noTick;
    set(model, level0, "bloomLevel", 0.0f);
    set(model, level2, "bloomLevel", 2.0f);
    const double h0 = highs(hardWith(level0), 0.25, 1.0), h1 = highs(hardOn, 0.25, 1.0),
                 h2 = highs(hardWith(level2), 0.25, 1.0);
    check(h0 < h1 && h1 < h2, fmt("Bloom level 0 / 1 / 2: 2-8 kHz at 0.25-1 s %.1f / %.1f / %.1f dB (rising)", db(h0),
                                  db(h1), db(h2)));
    ModelParams quick = noTick, slowSustain = noTick, speed2 = noTick, halved = noTick;
    set(model, quick, "bloomArrivalMs", 21.0f);
    set(model, slowSustain, "bloomSustainS", 0.9f);
    set(model, speed2, "bloomSpeed", 2.0f);
    set(model, halved, "bloomArrivalMs", 21.0f);
    set(model, halved, "bloomSustainS", 0.225f);
    const std::vector<float> yQuick = hardWith(quick);
    const std::vector<float> yHalved = hardWith(halved);
    check(highs(yQuick, 0.05, 0.2) > highs(hardOn, 0.05, 0.2),
          fmt("Bloom arrival 21 ms vs the fit's 42: 2-8 kHz at 0.05-0.2 s %+.1f dB (earlier, so louder)",
              db(highs(yQuick, 0.05, 0.2) / highs(hardOn, 0.05, 0.2))));
    const std::vector<float> ySustain = hardWith(slowSustain);
    check(highs(ySustain, 1.0, 1.5) > highs(hardOn, 1.0, 1.5),
          fmt("Bloom sustain 0.9 s vs the fit's 0.45: 2-8 kHz at 1-1.5 s %+.1f dB (lasts longer, so louder)",
              db(highs(ySustain, 1.0, 1.5) / highs(hardOn, 1.0, 1.5))));
    // Not to the bit: 21 ms and 0.225 s as float sliders differ from 42 / 2 ms and 0.45 / 2 s in the last bits.
    const double speedDiff = maxAbsDiff(hardWith(speed2), yHalved, 0, bTotal);
    check(speedDiff <= 1e-5, fmt("Bloom speed 2 sounds as arrival 21 ms with sustain 0.225 s: max|diff| = %g "
                                 "(<= 1e-5), so it divides both", speedDiff));

    // The Bloom's spread (Prototype 33's drive_compress): moves each octave's drive from its loud Modes to the rest.
    {
        ModelParams spread0 = noTick, spread35 = noTick, spread1 = noTick;
        set(model, spread0, "bloomSpread", 0.0f);
        set(model, spread35, "bloomSpread", 0.35f);
        set(model, spread1, "bloomSpread", 1.0f);
        const std::vector<float> y0 = hardWith(spread0);
        const std::vector<float> y35 = hardWith(spread35);
        // render() prepares the Model afresh, and prepare() rebuilds the drive unspread, so the Model has to spread it
        // again although the setting hasn't moved.
        check(maxAbsDiff(hardWith(spread35), y35, 0, bTotal) == 0.0 && maxAbsDiff(y35, y0, 0, bTotal) > 0.0,
              "Bloom spread 0.35 rendered twice, prepared afresh each time: the same bits, and not spread 0's");
        // Each octave keeps its power. Not exactly: the drive is matched for a steady Bloom, and each Mode takes its
        // own ring time to follow it. Over 24 Strikes the change averages 0.1 dB at 0.25-1 s, and +0.3 to +0.9 dB at
        // 1-3 s.
        double worst = 0.0;
        std::string bands;
        for (const auto& [lo, hi] :
             {std::pair{1000.0, 2000.0}, {2000.0, 4000.0}, {4000.0, 8000.0}, {8000.0, 16000.0}}) {
            const double d = db(after(y35, at, 0.25, 1.0, lo, hi) / after(y0, at, 0.25, 1.0, lo, hi));
            worst = std::max(worst, std::fabs(d));
            bands += fmt(" %+.2f", d);
        }
        check(worst <= 1.0, "Bloom spread 0.35 keeps each octave's level: 1-2/2-4/4-8/8-16 kHz at 0.25-1 s, dB vs 0:" +
                                bands + " (each within 1 dB)");
        // It spreads: how many bins share 2-4 kHz's power at 0.5-2 s, (sum P)^2 / sum P^2.
        auto sharing = [&](const std::vector<float>& yy) {
            const Spectrum sp = powerSpectrum(yy, at + seconds(0.5, sr), at + seconds(2.0, sr), sr);
            double sum = 0.0, squares = 0.0;
            for (std::size_t k = 1; k < sp.power.size(); ++k) {
                const double hz = double(k) * sp.binHz;
                if (hz >= 2000.0 && hz <= 4000.0) {
                    sum += sp.power[k];
                    squares += sp.power[k] * sp.power[k];
                }
            }
            return sum * sum / squares;
        };
        const double n0 = sharing(y0), n35 = sharing(y35), n1 = sharing(hardWith(spread1));
        check(n0 < n35 && n35 < n1, fmt("Bloom spread 0 / 0.35 / 1: 2-4 kHz's power at 0.5-2 s shared by %.0f / %.0f / "
                                        "%.0f bins (rising)", n0, n35, n1));
        // It takes effect while the cymbal rings, with the Decay slider still, from the next control block on.
        const int moveAt = 512 * 40;
        const std::vector<float> moved =
            renderSwitching(model, sr, 512, bTotal, {strike(at, hard)}, spread0, moveAt, spread35);
        check(maxAbsDiff(moved, y0, 0, moveAt) == 0.0 && maxAbsDiff(moved, y0, moveAt, moveAt + 512) > 0.0,
              "Bloom spread moved mid-ring: takes effect in that block, and not before");
        const std::vector<float> y35In73 = render(model, sr, 512, 73, bTotal, {strike(at, hard)}, spread35);
        const double d73 = maxAbsDiff(y35In73, y35, 0, bTotal);
        check(d73 <= 1e-4, fmt("Bloom spread 0.35, blocks of 73 vs 512: max|diff| = %g (<= 1e-4)", d73));
        // Its weights count the whole table, so a rate that mutes the top Modes leaves the others' drive alone:
        // spread 1 does about the same to 8-10.5 kHz at 22.05 kHz as at 48 kHz. (Not exactly: at 22.05 kHz the top
        // stage's fill is squeezed into this band, and the spread leaves the fill alone.) Counting only the sounding
        // Modes instead puts the two 3.7 dB apart.
        auto topPower = [&](const std::vector<float>& yy, int from, double rate) {
            const Spectrum sp = powerSpectrum(yy, from + seconds(0.5, rate), from + seconds(1.5, rate), rate);
            return bandEnergy(sp, 8000.0, 10500.0);
        };
        auto topChange = [&](double rate) {
            double e0 = 0.0, e1 = 0.0;
            for (int i = 0; i < 4; ++i) {  // the Bloom is noise: average over four Strike times
                const int t = 480 + i * 1792;
                const int total = t + seconds(1.6, rate);
                e0 += topPower(render(model, rate, 512, 512, total, {strike(t, hard)}, spread0), t, rate);
                e1 += topPower(render(model, rate, 512, 512, total, {strike(t, hard)}, spread1), t, rate);
            }
            return db(e1 / e0);
        };
        const double top48 = topChange(48000.0), top22 = topChange(22050.0);
        check(std::fabs(top48 - top22) <= 2.0,
              fmt("Bloom spread 1's effect on 8-10.5 kHz at 0.5-1.5 s: %+.2f dB at 22.05 kHz vs %+.2f dB at 48 kHz "
                  "(within 2 dB)", top22, top48));
    }

    // Turning the Bloom off and on mid-ring.
    {
        const int tTotal = seconds(1.5, sr);
        model.prepare(sr, 512);
        model.reset();
        std::vector<float> yt(std::size_t(tTotal), 0.0f);
        for (int start = 0; start < tTotal; start += 512) {
            ModelParams p = noTick;
            set(model, p, "bloom", start >= seconds(0.5, sr) && start < seconds(1.0, sr) ? 0.0f : 1.0f);
            std::vector<ModelEvent> ev;
            if (start == 0)
                ev.push_back(strike(at, 1.0f));
            model.render(yt.data() + start, std::min(512, tTotal - start), ev, p);
        }
        check(countNonFinite(yt) == 0 && maxAbs(yt, 0, tTotal) <= 1.0,
              fmt("the Bloom turned off at 0.5 s and on at 1 s mid-ring: finite, peak %.3f", maxAbs(yt, 0, tTotal)));
    }

    // Prototype 33's Choke measure: A = 1, Choked at 0.5 s; the first 10 ms step at which the 20 ms RMS that
    // follows is 40 dB under the 0.45-0.5 s RMS. The spec's rate (ln 1000 / 0.15 s, ramped in over 20 ms) gives
    // about 0.1 s, as in Prototype 33 (spec Phase 2, "Choke").
    {
        const std::vector<float> yc =
            render(model, sr, 512, 512, at + seconds(1.2, sr), {strike(at, hard), choke(at + seconds(0.5, sr))}, noTick);
        const double pre = rms(yc, at + seconds(0.45, sr), at + seconds(0.5, sr));
        double t40 = -1.0;
        for (int step = 1; step <= 50 && t40 < 0.0; ++step) {
            const double tc = 0.5 + 0.01 * step;
            if (20.0 * std::log10(std::max(rms(yc, at + seconds(tc, sr), at + seconds(tc + 0.02, sr)), 1e-12) / pre) <=
                -40.0)
                t40 = 0.01 * step;
        }
        check(t40 >= 0.07 && t40 <= 0.15,
              fmt("Choke at A = 1 with the Bloom: -40 dB after %.2f s (0.07-0.15 s; Prototype 33 v2: 0.09 s)", t40));
    }
}

void runGpuCymbalChecks(DrumModel& model, const ModelInfo& info, const std::string& wavPath)
{
    runCymbalChecks(model, info, wavPath);
    runGpuCpuComparison(model, info.id);
}

void runGpuCymbalComparison(DrumModel& model, const ModelInfo& info, const std::string& /*wavPath*/)
{
    runGpuCpuComparison(model, info.id);
}

} // namespace drum::test
