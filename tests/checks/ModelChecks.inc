// The Models with checks of their own, for render_test: MODEL_CHECKS(<Model id>, <function>), one line each.
//
// A new Model needs no line here. render_test runs runUniversalModelChecks() (tests/RenderTest.cpp) on every Model in
// the registry and writes it a WAV. To add checks that only make sense for your Model:
//
//   1. Write tests/checks/<Name>Checks.cpp:
//
//          #include "ModelRegistry.h"
//          #include "TestAudioUtils.h"
//          #include "checks/ModelChecks.h"
//
//          namespace drum::test {
//          void runMyChecks(DrumModel& model, const ModelInfo& info, const std::string& wavPath)
//          {
//              const std::vector<float> y = render(model, 48000.0, 512, 512, 48000, {strike(137, 0.8f)});
//              check(rms(y, 137, 4800) > 0.01, "...");
//          }
//          } // namespace drum::test
//
//      `wavPath` already holds the universal audition; write over it with writeWav24() if another timeline shows your
//      Model better. Start parameters from defaultParamsFor(model): ModelParams{} is not the default sound.
//   2. Add that file to render_test in CMakeLists.txt, under its heading.
//   3. Add its line below, under its heading. Several Models may share a function, and a Model may have several lines.
//
// The headings keep Models that land at the same time from touching the same lines. (Included several times on purpose,
// with MODEL_CHECKS defined differently: no include guard.)

// Any slot
MODEL_CHECKS("sine", runSineChecks)
MODEL_CHECKS("fdtd2d_surface", runFdtdChecks)
MODEL_CHECKS("dwm2d_mesh", runMeshChecks)
MODEL_CHECKS("modal_parametric", runParametricChecks)
// Shells
MODEL_CHECKS("shell_kick", runShellChecks)
MODEL_CHECKS("shell_snare", runShellChecks)
MODEL_CHECKS("shell_tom_hi", runShellChecks)
MODEL_CHECKS("shell_tom_mid", runShellChecks)
MODEL_CHECKS("shell_tom_floor", runShellChecks)
// Hi-hats
MODEL_CHECKS("hihat_modal", runHiHatChecks)
// Cymbals
MODEL_CHECKS("modal_cymbal_cpu", runCymbalChecks)
MODEL_CHECKS("modal_cymbal", runGpuCymbalChecks)
MODEL_CHECKS("modal_cymbal_sav", runModalCymbalSavChecks)
MODEL_CHECKS("modal_cymbal_cpu", runCymbalSpotChecks)
MODEL_CHECKS("modal_cymbal", runCymbalSpotChecks)
MODEL_CHECKS("modal_ride_cpu", runCymbalSpotChecks)
MODEL_CHECKS("modal_ride", runCymbalSpotChecks)
MODEL_CHECKS("modal_ride", runGpuCymbalComparison)
MODEL_CHECKS("modal_flat_ride_cpu", runCymbalSpotChecks)
MODEL_CHECKS("modal_flat_ride", runCymbalSpotChecks)
MODEL_CHECKS("modal_flat_ride", runGpuCymbalComparison)
MODEL_CHECKS("modal_crash18_cpu", runCymbalSpotChecks)
MODEL_CHECKS("modal_crash18", runCymbalSpotChecks)
MODEL_CHECKS("modal_crash18", runGpuCymbalComparison)
// Aux percussion
MODEL_CHECKS("cowbell_modal", runCowbellChecks)
MODEL_CHECKS("wg1d_perc", runWg1dPercChecks)
