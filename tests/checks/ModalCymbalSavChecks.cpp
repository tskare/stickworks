// SAV-specific checks for modal_cymbal_sav (Bilbao Offset-SAV nonlinear modal coupling + Berger tension glide):
//   - couplingOn ON vs OFF: real nonlinear high-frequency bloom on a hard Strike, nearly linear on a soft Strike;
//   - tensionGlide > 0 vs 0: measurable upward pitch / spectral shift in the early ring;
//   - all 3 prebuilt topologies (Balanced, Wide, Chaotic): distinct outputs, finite and bounded under repeated hard Strikes;
//   - re-strike during active ringing: click-free (no jump above normal onset step) and bounded.

#include "ModelRegistry.h"
#include "TestAudioUtils.h"
#include "checks/ModelChecks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace drum::test {

void runModalCymbalSavChecks(DrumModel& model, const ModelInfo& /*info*/, const std::string& /*wavPath*/)
{
    std::printf("\n-- Bilbao Offset-SAV modal coupling checks --\n");
    const double sr = 48000.0;
    const int at = seconds(0.01, sr);

    ModelParams noTick = defaultParamsFor(model);
    set(model, noTick, "tickLevelDb", -40.0f);

    ModelParams linearNoTick = noTick;
    set(model, linearNoTick, "couplingOn", 0.0f);

    // 1. couplingOn ON vs OFF: real nonlinear bloom on a hard Strike, nearly linear on a soft Strike.
    {
        const int total = at + seconds(1.6, sr);
        const std::vector<float> hardOn = render(model, sr, 512, 512, total, {strike(at, 1.0f)}, noTick);
        const std::vector<float> hardOff = render(model, sr, 512, 512, total, {strike(at, 1.0f)}, linearNoTick);
        const std::vector<float> softOn = render(model, sr, 512, 512, total, {strike(at, 0.1f)}, noTick);
        const std::vector<float> softOff = render(model, sr, 512, 512, total, {strike(at, 0.1f)}, linearNoTick);

        const int w0 = at + seconds(0.25, sr);
        const int w1 = at + seconds(1.5, sr);
        const Spectrum sHardOn = powerSpectrum(hardOn, w0, w1, sr);
        const Spectrum sHardOff = powerSpectrum(hardOff, w0, w1, sr);
        const Spectrum sSoftOn = powerSpectrum(softOn, w0, w1, sr);
        const Spectrum sSoftOff = powerSpectrum(softOff, w0, w1, sr);

        const double hardHfLift = db(bandEnergy(sHardOn, 2000.0, 8000.0) / std::max(bandEnergy(sHardOff, 2000.0, 8000.0), 1e-300));
        const double softHfLift = db(bandEnergy(sSoftOn, 2000.0, 8000.0) / std::max(bandEnergy(sSoftOff, 2000.0, 8000.0), 1e-300));

        const double hardDiffRms = [&] {
            double s = 0.0;
            for (int n = w0; n < w1; ++n) {
                const double d = double(hardOn[std::size_t(n)]) - double(hardOff[std::size_t(n)]);
                s += d * d;
            }
            return std::sqrt(s / double(w1 - w0));
        }();
        const double hardRefRms = rms(hardOff, w0, w1);

        check(countNonFinite(hardOn) == 0 && countNonFinite(softOn) == 0 && hardHfLift > 1.5 &&
                  std::fabs(softHfLift) < 0.5 && hardDiffRms > 0.15 * hardRefRms,
              fmt("couplingOn ON vs OFF (2-8 kHz, 0.25-1.5 s): hard Strike %+.2f dB (> +1.5 dB), soft Strike %+.2f dB "
                  "(|dB| < 0.5), hard diff/ref RMS %.2f (> 0.15)",
                  hardHfLift, softHfLift, hardDiffRms / std::max(hardRefRms, 1e-30)));
    }

    // 2. tensionGlide > 0 produces measurable spectral / pitch shift vs 0.
    {
        const int total = at + seconds(0.6, sr);
        ModelParams pureSav = noTick;
        set(model, pureSav, "washLevel", 0.0f);
        set(model, pureSav, "tensionGlide", 0.0f);

        ModelParams withGlide = pureSav;
        set(model, withGlide, "tensionGlide", 1.0f);

        const std::vector<float> y0 = render(model, sr, 512, 512, total, {strike(at, 1.0f)}, pureSav);
        const std::vector<float> y1 = render(model, sr, 512, 512, total, {strike(at, 1.0f)}, withGlide);

        const int e0 = at + seconds(0.02, sr);
        const int e1 = at + seconds(0.25, sr);
        const Spectrum sp0 = powerSpectrum(y0, e0, e1, sr);
        const Spectrum sp1 = powerSpectrum(y1, e0, e1, sr);
        const double cen0 = centroidHz(sp0, 200.0, 12000.0);
        const double cen1 = centroidHz(sp1, 200.0, 12000.0);
        const double pk0 = peakHz(sp0, 300.0, 2000.0);
        const double pk1 = peakHz(sp1, 300.0, 2000.0);
        const double relDiff = maxAbsDiff(y0, y1, e0, e1) / std::max(maxAbs(y0, e0, e1), 1e-30);
        const double peakShiftCents = 1200.0 * std::log2(std::max(pk1, 1.0) / std::max(pk0, 1.0));
        const double centroidRelShift = std::fabs(cen1 / std::max(cen0, 1.0) - 1.0);

        check(countNonFinite(y1) == 0 && relDiff > 0.05 && (std::fabs(peakShiftCents) > 5.0 || centroidRelShift > 0.005),
              fmt("tensionGlide 1.0 vs 0.0 (0.02-0.25 s): centroid %.1f -> %.1f Hz (%+.2f%%), ", cen0, cen1,
                  100.0 * (cen1 / std::max(cen0, 1.0) - 1.0)) +
                  fmt("dominant peak %.1f -> %.1f Hz (%+.1f cents), ", pk0, pk1, peakShiftCents) +
                  fmt("max|diff|/peak %.2f", relDiff));
    }

    // 3. All 3 topologies (Balanced, Wide, Chaotic) differ and stay bounded & NaN-free under repeated hard Strikes.
    {
        const int total = at + seconds(2.2, sr);
        std::vector<ModelEvent> roll;
        for (int i = 0; i < 8; ++i)
            roll.push_back(strike(at + seconds(0.2 * i, sr), 1.0f));

        const std::vector<float> single = render(model, sr, 512, 512, at + seconds(0.5, sr), {strike(at, 1.0f)}, noTick);
        const double singlePeak = maxAbs(single, 0, int(single.size()));

        std::array<std::vector<float>, 3> runs;
        std::array<double, 3> peaksDb{};
        std::size_t bad = 0;
        for (int t = 0; t < 3; ++t) {
            ModelParams p = noTick;
            set(model, p, "topology", float(t));
            runs[std::size_t(t)] = render(model, sr, 512, 512, total, roll, p);
            bad += countNonFinite(runs[std::size_t(t)]);
            peaksDb[std::size_t(t)] =
                20.0 * std::log10(maxAbs(runs[std::size_t(t)], 0, total) / std::max(singlePeak, 1e-30));
        }

        const int w0 = at + seconds(0.2, sr);
        const double d01 = maxAbsDiff(runs[0], runs[1], w0, total) / std::max(singlePeak, 1e-30);
        const double d02 = maxAbsDiff(runs[0], runs[2], w0, total) / std::max(singlePeak, 1e-30);
        const double d12 = maxAbsDiff(runs[1], runs[2], w0, total) / std::max(singlePeak, 1e-30);

        const bool bounded = peaksDb[0] <= 18.0 && peaksDb[1] <= 18.0 && peaksDb[2] <= 18.0;
        const bool distinct = d01 > 0.02 && d02 > 0.02 && d12 > 0.02;
        check(bad == 0 && bounded && distinct,
              fmt("all 3 topologies (Balanced / Wide / Chaotic) under 8 hard Strikes: peaks %+.1f / %+.1f / %+.1f dB re "
                  "single (<= +18 dB), ", peaksDb[0], peaksDb[1], peaksDb[2]) +
                  fmt("pairwise max|diff|/peak %.2f / %.2f / %.2f (> 0.02), ", d01, d02, d12) +
                  fmt("NaN/Inf %.0f", double(bad)));
    }

    // 4. Re-strike during active ringing is click-free and bounded (including when bloomSpeed changes between Strikes).
    {
        const int restrikeAt = at + seconds(0.4, sr);
        const int total = at + seconds(1.5, sr);
        const std::vector<float> single = render(model, sr, 512, 512, total, {strike(at, 0.9f)}, noTick);
        const std::vector<float> pair =
            render(model, sr, 512, 512, total, {strike(at, 0.9f), strike(restrikeAt, 0.9f)}, noTick);

        ModelParams fastSpeed = noTick;
        set(model, fastSpeed, "bloomSpeed", 1.5f);
        const std::vector<float> pairSwitched = renderSwitching(
            model, sr, 512, total, {strike(at, 0.9f), strike(restrikeAt, 0.9f)}, noTick, restrikeAt - 64, fastSpeed);

        const double singlePeak = maxAbs(single, 0, total);
        const double singleOnsetStep = maxStep(single, at, at + seconds(0.01, sr));
        const double pairPeakDb = 20.0 * std::log10(maxAbs(pair, 0, total) / std::max(singlePeak, 1e-30));
        const double switchPeakDb = 20.0 * std::log10(maxAbs(pairSwitched, 0, total) / std::max(singlePeak, 1e-30));
        const double restrikeStep = maxStep(pair, restrikeAt - 4, restrikeAt + seconds(0.01, sr));
        const double switchStep = maxStep(pairSwitched, restrikeAt - 4, restrikeAt + seconds(0.01, sr));

        // Tail after re-strike decays rather than blowing up.
        const double tailEarly = rms(pairSwitched, restrikeAt + seconds(0.05, sr), restrikeAt + seconds(0.25, sr));
        const double tailLate = rms(pairSwitched, restrikeAt + seconds(0.8, sr), total);

        check(countNonFinite(pair) == 0 && countNonFinite(pairSwitched) == 0 && pairPeakDb <= 8.0 &&
                  switchPeakDb <= 8.0 && restrikeStep <= 2.5 * singleOnsetStep &&
                  switchStep <= 2.5 * singleOnsetStep && tailLate < tailEarly,
              fmt("re-strike during ringing (fixed / bloomSpeed switched): peak %+.2f / %+.2f dB re single (<= +8), ",
                  pairPeakDb, switchPeakDb) +
                  fmt("step x%.2f / x%.2f of single onset (<= 2.5), ", restrikeStep / std::max(singleOnsetStep, 1e-30),
                      switchStep / std::max(singleOnsetStep, 1e-30)) +
                  fmt("tail decays %.1f -> %.1f dBFS", 20.0 * std::log10(std::max(tailEarly, 1e-12)),
                      20.0 * std::log10(std::max(tailLate, 1e-12))));
    }

    // 5. Live topology switch without reset() keeps full SAV nonlinear coupling active (Wide & Chaotic).
    {
        const int switchAt = 512;
        const int strikeAt = switchAt + 128;
        const int total = strikeAt + seconds(1.2, sr);
        const int w0 = strikeAt + seconds(0.2, sr);
        const int w1 = strikeAt + seconds(1.1, sr);

        for (int targetTopo : {1, 2}) {
            ModelParams onParams = noTick;
            set(model, onParams, "topology", float(targetTopo));
            ModelParams offParams = onParams;
            set(model, offParams, "couplingOn", 0.0f);

            const std::vector<float> yOn =
                renderSwitching(model, sr, 512, total, {strike(strikeAt, 1.0f)}, noTick, switchAt, onParams);
            const std::vector<float> yOff =
                renderSwitching(model, sr, 512, total, {strike(strikeAt, 1.0f)}, noTick, switchAt, offParams);

            const double lift = db(bandEnergy(powerSpectrum(yOn, w0, w1, sr), 2000.0, 8000.0) /
                                   std::max(bandEnergy(powerSpectrum(yOff, w0, w1, sr), 2000.0, 8000.0), 1e-300));
            const char* name = targetTopo == 1 ? "Wide" : "Chaotic";
            check(countNonFinite(yOn) == 0 && lift > 1.5,
                  std::string("live topology switch Balanced -> ") + name +
                      fmt(" without reset(): 2-8 kHz lift %+.2f dB (> +1.5 dB)", lift));
        }
    }

    // 6. Tuning above Nyquist and back down without reset() preserves SAV coupling (no stale bEff == 0).
    {
        const double lowSr = 32000.0;
        const int block = 512;
        const int strikeAt = 2 * block + 64;
        const int total = strikeAt + seconds(1.2, lowSr);
        const int w0 = strikeAt + seconds(0.2, lowSr);
        const int w1 = strikeAt + seconds(1.1, lowSr);

        ModelParams wide = noTick;
        set(model, wide, "topology", 1.0f);  // Wide reaches ~10 kHz -> +12 st pushes top modes past 16 kHz Nyquist
        ModelParams wideUp = wide;
        wideUp.tuneSemitones = 12.0f;
        ModelParams wideOff = wide;
        set(model, wideOff, "couplingOn", 0.0f);

        auto runTuneBounce = [&](const ModelParams& finalParams) {
            model.prepare(lowSr, block);
            model.reset();
            return renderBlocks(model, block, total, {strike(strikeAt, 1.0f)}, [&](int start) {
                if (start == 0)
                    return wide;
                if (start == block)
                    return wideUp;
                return finalParams;
            });
        };

        const std::vector<float> yOn = runTuneBounce(wide);
        const std::vector<float> yOff = runTuneBounce(wideOff);
        const double lift = db(bandEnergy(powerSpectrum(yOn, w0, w1, lowSr), 2000.0, 8000.0) /
                               std::max(bandEnergy(powerSpectrum(yOff, w0, w1, lowSr), 2000.0, 8000.0), 1e-300));
        check(countNonFinite(yOn) == 0 && lift > 1.5,
              fmt("Wide topology tuned +12 st past 32 kHz Nyquist and back to 0 without reset(): 2-8 kHz lift %+.2f dB "
                  "(> +1.5 dB)", lift));
    }
}

} // namespace drum::test
