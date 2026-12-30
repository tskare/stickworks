// The sine's own checks (Phase 0): no NaN/Inf, silence before the Strike, a 440 Hz tone after it, nothing changed before
// the Choke, silence after it, sound again after the next Strike, 440 Hz at 44.1 kHz too, block-size invariance.

#include "ModelRegistry.h"
#include "TestAudioUtils.h"
#include "checks/ModelChecks.h"

#include <cmath>
#include <string>
#include <vector>

namespace drum::test {

void runSineChecks(DrumModel& model, const ModelInfo& /*info*/, const std::string& wavPath)
{
    constexpr double kTargetHz = 440.0;
    constexpr double kToleranceHz = 1.0;

    // ---- 48 kHz Strike -> Choke -> Strike timeline (rendered in 512-sample blocks) -------------------------------
    std::printf("\n-- 48 kHz Strike -> Choke -> Strike timeline --\n");
    const double sr = 48000.0;
    const int total = seconds(1.5, sr);
    const int strike1 = 137;
    const int chokeAt = seconds(0.5, sr);
    const int strike2 = seconds(0.8, sr);
    const std::vector<ModelEvent> timeline = {strike(strike1, 0.8f), choke(chokeAt), strike(strike2, 0.6f)};
    const std::vector<float> y = render(model, sr, 512, 512, total, timeline);

    check(countNonFinite(y) == 0, fmt("no NaN/Inf in %.0f samples", double(y.size())));
    check(maxAbs(y, 0, strike1) == 0.0, fmt("exact silence before the Strike (samples 0..%.0f): max|y| = %g",
                                            double(strike1 - 1), maxAbs(y, 0, strike1)));

    const int a0 = seconds(0.05, sr), a1 = seconds(0.45, sr);
    check(rms(y, a0, a1) > 0.1, fmt("tone after the Strike [0.05 s, 0.45 s): RMS = %.4f (> 0.1)", rms(y, a0, a1)));
    check(maxAbs(y, a0, a1) <= 1.0, fmt("bounded peak [0.05 s, 0.45 s): %.4f (<= 1.0)", maxAbs(y, a0, a1)));
    const double f1 = dominantFrequency(y, a0, a1, sr);
    check(std::fabs(f1 - kTargetHz) <= kToleranceHz,
          fmt("dominant frequency [0.05 s, 0.45 s): %.2f Hz (440 +- 1 Hz)", f1));

    const std::vector<float> unchoked = render(model, sr, 512, 512, total, {strike(strike1, 0.8f)});
    check(maxAbsDiff(y, unchoked, 0, chokeAt) == 0.0,
          fmt("no change before the Choke (samples < %.0f vs an unchoked render): max|diff| = %g", double(chokeAt),
              maxAbsDiff(y, unchoked, 0, chokeAt)));

    const int s0 = seconds(0.52, sr), s1 = seconds(0.78, sr);
    check(maxAbs(y, s0, s1) < 1e-5, fmt("silence after the Choke [0.52 s, 0.78 s): max|y| = %g (< 1e-5)",
                                        maxAbs(y, s0, s1)));

    // A click shows as a sample-to-sample step far above the steady sine's own.
    const double steadyStep = maxStep(y, a0, a1);
    const double chokeStep = maxStep(y, chokeAt, chokeAt + seconds(0.01, sr));
    check(chokeStep <= 1.1 * steadyStep,
          fmt("Choke fades without a click: max step %.4f vs the steady tone's %.4f", chokeStep, steadyStep));

    const int r0 = seconds(0.85, sr), r1 = seconds(1.3, sr);
    check(rms(y, r0, r1) > 0.1, fmt("Strike after the Choke sounds [0.85 s, 1.3 s): RMS = %.4f (> 0.1)",
                                    rms(y, r0, r1)));
    const double f2 = dominantFrequency(y, r0, r1, sr);
    check(std::fabs(f2 - kTargetHz) <= kToleranceHz,
          fmt("dominant frequency after the re-Strike [0.85 s, 1.3 s): %.2f Hz (440 +- 1 Hz)", f2));

    // Spec §2: from the Strike's sample, the Choke is gone and the Strike sounds as on an unchoked Drum.
    const std::vector<float> fresh = render(model, sr, 512, 512, total, {strike(strike2, 0.6f)});
    check(maxAbsDiff(y, fresh, strike2, total) <= 1e-6,
          fmt("re-Strike matches the same Strike on an unchoked Drum: max|diff| = %g (<= 1e-6)",
              maxAbsDiff(y, fresh, strike2, total)));

    const std::vector<float> again = render(model, sr, 512, 512, total, timeline);
    check(maxAbsDiff(y, again, 0, total) == 0.0, "reset() and re-render reproduce the timeline exactly");

    if (writeWav24(wavPath, y, int(sr)))
        std::printf("wrote %s (48 kHz, 24-bit mono, %.2f s, raw Model output before the host's output gain)\n",
                    wavPath.c_str(), double(total) / sr);
    else
        check(false, "write " + wavPath);

    // ---- Events at the same sample apply in list order (spec §2) -----------------------------------------------
    std::printf("\n-- same-sample events apply in list order --\n");
    const int t = seconds(0.2, sr);
    const int quiet0 = t + seconds(0.02, sr), quiet1 = seconds(0.4, sr);
    const std::vector<float> strikeThenChoke =
        render(model, sr, 512, 512, quiet1, {strike(100, 0.8f), strike(t, 0.8f), choke(t)});
    check(maxAbs(strikeThenChoke, quiet0, quiet1) < 1e-5,
          fmt("Strike then Choke at one sample: choked, max|y| afterwards = %g (< 1e-5)",
              maxAbs(strikeThenChoke, quiet0, quiet1)));
    const std::vector<float> chokeThenStrike =
        render(model, sr, 512, 512, quiet1, {strike(100, 0.8f), choke(t), strike(t, 0.8f)});
    check(rms(chokeThenStrike, quiet0, quiet1) > 0.1,
          fmt("Choke then Strike at one sample: sounds, RMS afterwards = %.4f (> 0.1)",
              rms(chokeThenStrike, quiet0, quiet1)));

    // ---- 44.1 kHz: catches a hard-coded 48 kHz (440 * 44100 / 48000 = 404.25 Hz) --------------------------------
    std::printf("\n-- 44.1 kHz rate independence --\n");
    const double sr44 = 44100.0;
    const std::vector<float> y44 = render(model, sr44, 512, 512, seconds(0.5, sr44), {strike(137, 0.8f)});
    check(countNonFinite(y44) == 0, "no NaN/Inf at 44.1 kHz");
    const double f44 = dominantFrequency(y44, seconds(0.05, sr44), seconds(0.45, sr44), sr44);
    check(std::fabs(f44 - kTargetHz) <= kToleranceHz, fmt("dominant frequency at 44.1 kHz: %.2f Hz (440 +- 1 Hz)", f44));

    // ---- Block-size invariance ---------------------------------------------------------------------------------
    std::printf("\n-- block-size invariance --\n");
    const std::vector<ModelEvent> invariance = {strike(137, 0.8f), choke(24000), strike(38400, 0.6f)};
    const int invTotal = seconds(1.0, sr);
    const std::vector<float> y512 = render(model, sr, 512, 512, invTotal, invariance);
    const std::vector<float> y64 = render(model, sr, 512, 64, invTotal, invariance);
    const double d64 = maxAbsDiff(y64, y512, 0, invTotal);
    check(d64 <= 1e-4, fmt("blocks of 64 vs 512: max|y_64 - y_512| = %g (<= 1e-4)", d64));
    // An odd block size moves every boundary relative to the events.
    const std::vector<float> y73 = render(model, sr, 512, 73, invTotal, invariance);
    const double d73 = maxAbsDiff(y73, y512, 0, invTotal);
    check(d73 <= 1e-4, fmt("blocks of 73 vs 512: max|y_73 - y_512| = %g (<= 1e-4)", d73));
}

} // namespace drum::test
