# Stickworks

**Stickworks** is a real-time, physically modeled drum kit and acoustics research platform, with both CPU and GPU drum models.

Every drum and cymbal is synthesized and playable live. Mode tables are fitted offline from personal and CC0 recordings (or generated from physical laws) and driven in real time by modal filter banks, nonlinear coupling schemes, finite-difference grids, and waveguide meshes. Note that some of the bloom and hi-hat models are developed and tuned by hand rather than physically derived.

![Stickworks UI](docs/images/stickworks-ui.png)

**AI Disclosure and License**: This project has been developed using directed AI agents -- primarily Gemini 3/4 and Claude Code 2025-2026. As I told them to reference a few projects and GPU experiments from my PhD research, and as this started as an attempt to tidy those up and increase performance, this is released under a similar permissive open-source license.

Practically: there are a few models to add, more performance controls, tuning, and some musical tuning (e.g. 2D waveguide meshes in the Physics Lab preset) so if you're interested in these, perhaps check back in a bit.

Feedback and collaboration welcome! travisskare@gmail.com

---

## Project Status: in development

Stickworks is currently in a developmental stage and may be indefinitely; requires macOS 14+ (Apple Silicon / `arm64`).

**Features:**
- 25-slot modular drum kit as both a `Standalone` build target or `AU`/`VST3` build targets
- Real-time CPU NEON SIMD and Metal GPU modal filter banks with single-command-buffer GPU kit batching
- 21 physical synthesis models spanning modal cymbals, Bilbao et al.'s Offset-SAV nonlinear coupling, drum shells, continuous-pedal hi-hat, 2D FDTD plates/membranes, 2D digital waveguide meshes, 1D banded waveguides, and a parametric mode lab experiment
- Stereo mix bus (overhead mic pair, FDN room reverb, 3:1 glue compressor) and sympathetic snare-wire bleed
- Velocity-sensitive pads, right-click drum properties, Kit A/B compare, `.drumkit` save/load, 5 built-in kit presets, per-slot MIDI Learn, built-in MIDI loop player + `.mid` import, and an embedded searchable bibliography
- Zero-JUCE offline DSP/measurement CLI tools (`drum_lab`, `hihat_lab`, `render_test`, `bench`) and an automated headless test suite

**In progress / planned:**
- Additional recorded strike-spot captures (cymbal bow/bell/edge variations) and ongoing tuning by ear
- AU/VST3 host validation (`auval`) and code signing
- Top-down interactive SVG drum kit stage view (UI surface seam already in place)
- Continuous MIDI choke pressure release and stereo dual-pickup cymbals

---

## CPU & Metal GPU Modal Filter Bank

Stickworks supports running its high-mode-count modal cymbals on either the CPU or the Apple Metal GPU, selectable per slot with a single click (`CPU` ↔ `GPU` toggle in the Inspector, preserving all modifiers):

- **CPU Modal Filter Bank (`ModalBank`, arm64 NEON + Accelerate):**
  - Parallel bank of damped harmonic oscillators using the float32-stable coupled-form complex-phasor update (Mathews & Smith, 2003), tiled across arm64 NEON registers with `vForce` coefficient updates.
  - Supports arbitrary sample rates, mid-ring pitch modulation and damping without clicks, exact idle-skip catch-up, and deterministic per-mode noise generators.
- **Metal GPU Modal Filter Bank (`ModalCymbalModel` + `GpuKitBatch`):**
  - Classic Metal compute shaders compiled at build time into an embedded `.metallib` and executed over Apple Silicon unified memory (`MTLResourceStorageModeShared`).
  - Runs the exact same Mode/Wash tables, Excitation, per-mode noise PRNG, Bloom cascade, and two-pass deterministic parallel reduction (no float atomics)—matching the CPU engine to float32 rounding.
  - Multiple GPU cymbals active in a kit are batched into **one command buffer per audio block** (`GpuKitBatch`) to amortize GPU dispatch latency.
- **Real-Time Dispatch Modes:**
  - **Step 1 (Audio Thread):** Renders synchronously on the audio callback (zero added latency; always used in AU/VST3 builds).
  - **Step 2 (Double-Buffered Worker Thread, default in Standalone):** Offloads block synthesis to a real-time worker thread joined to CoreAudio's `AudioWorkgroup` with configurable `1–4` blocks of latency, keeping `processBlock()` lock-free and wait-free. Includes an optional opt-in GPU keep-busy filler.

---

## Supported Synthesis Models

Every model below is selectable in any kit slot from the Inspector or right-click drum menu:

### Cymbals — Modal Filter Bank (CPU & Metal GPU)

| Model ID | Display Name | Compute | Description |
|---|---|---|---|
| `modal_cymbal_cpu` | Crash (CPU) | CPU NEON | Recorded-mode modal crash + low-band wash table + one-way energy-reservoir cascade Bloom. |
| `modal_cymbal` | Crash (GPU) | Metal GPU | Same crash model, mode tables, and Bloom running on Metal compute shaders. |
| `modal_cymbal_sav` | Crash (Bilbao SAV) | CPU (double + NEON) | Experimental nonlinear crash using **Bilbao, Ducceschi & Zama (2023) Offset-SAV** 3-wave modal coupling and **Berger** tension pitch glide (*Balanced*, *Wide*, *Chaotic* topologies). |
| `modal_crash18_cpu` / `modal_crash18` | Dark Crash (CPU / GPU) | CPU / Metal GPU | Darker, longer-sustaining crash with cascade Bloom. |
| `modal_ride_cpu` / `modal_ride` | Ride (CPU / GPU) | CPU / Metal GPU | Ride cymbal with separate bow & bell mode tables and restrained Bloom. |
| `modal_flat_ride_cpu` / `modal_flat_ride` | Flat Ride (CPU / GPU) | CPU / Metal GPU | Dry, articulated flat ride with crisp stick definition. |

### Drum Shells — Unified Modal Shell Model

| Model ID | Display Name | Compute | Description |
|---|---|---|---|
| `shell_kick` | Shell: Kick | CPU NEON | 22" ported kick with coupled two-head cavity modes, port/mic blend, pitch dive, and selectable beaters (*Felt*, *Wood*, *Plastic*, *Wool*). |
| `shell_snare` | Shell: Snare | CPU NEON | 14" snare with coupled heads, statistical-energy snare wire hiss, rimshot, and ESPRIT-fitted hoop cross-stick. |
| `shell_tom_hi`, `shell_tom_mid`, `shell_tom_floor` | High / Mid / Floor Tom | CPU NEON | 12", 14", and 16" toms with bottom-head coupling, lug-splitting tuning evenness, muffling, and energy-based pitch dive. |

### Hi-Hat

| Model ID | Display Name | Compute | Description |
|---|---|---|---|
| `hihat_modal` | Playable Hi-Hat | CPU NEON | 14" continuous-pedal hi-hat supporting open, half-open, closed, bark, chick, and splash—with 3 selectable closed-hat physical strategies: *DualTable*, *ClampModal*, and *MicroContact* (Hunt–Crossley two-plate rim collision). |

### Aux Percussion

| Model ID | Display Name | Compute | Description |
|---|---|---|---|
| `cowbell_modal` | Cowbell | CPU NEON | Three designed cowbells struck from mouth to crown (open or taped) excited by a Hertzian Hunt–Crossley stick contact model. |
| `wg1d_perc` | 1D Waveguide Aux | CPU | Banded 1D digital waveguide percussion (*Woodblock*, *Clave*, *Agogo*, *Tubular Bell*) with dispersion allpass tuning and strike-position comb filtering. |

### Physics Lab & Experimental Models (Any Slot)

| Model ID | Display Name | Compute | Description |
|---|---|---|---|
| `fdtd2d_surface` | 2D FDTD Membrane / Plate | CPU | Explicit 2D finite-difference time-domain stiff membrane / metal plate (Bilbao, 2009) with Berger tension rise and selectable rim conditions (*Clamped*, *Supported*, *Free*). |
| `dwm2d_mesh` | 2D Waveguide Mesh | CPU | 2D rectilinear digital waveguide mesh (Van Duyne & Smith, 1993) with power-normalized scattering junctions and self-loop pitch tuning. |
| `modal_parametric` | Parametric Mode Lab | CPU NEON | Up to 256 live-configurable modes placed by selectable physical laws (*Bessel Membrane*, *Chladni Plate*, *Uniform Bar*, *Power Law*, *Clusters*). |
| `sine` | Sine | Metal GPU | Minimal 440 Hz Metal GPU reference/pipeline test model. |

---

## Prerequisites

- macOS 14.0+
- Full Xcode (`xcode-select` pointing to `/Applications/Xcode.app/Contents/Developer`)
- Apple's Metal Toolchain:
  ```bash
  xcodebuild -downloadComponent MetalToolchain
  ```
- CMake 3.22+ and Ninja (`brew install cmake ninja`)

JUCE `9.0.6` is fetched automatically via `CPM.cmake` (reusing `$CPM_SOURCE_CACHE` if set).

---

## Build & Run

```bash
# Configure and build the Standalone macOS app
cmake -S . -B build -G Ninja
cmake --build build --target Stickworks_Standalone

# Launch Stickworks
open build/Stickworks_artefacts/Release/Standalone/Stickworks.app
```

To also build **AU** and **VST3** plugin targets (into `build/` only—nothing is installed automatically):

```bash
cmake -S . -B build -G Ninja -DDRUMGPU_BUILD_PLUGINS=ON
cmake --build build
```

---

## Offline CLI Tools, Tests & Benchmarks

`drum_core` and all headless CLI tools have **zero JUCE dependency**:

```bash
cmake --build build --target render_test dispatch_test modal_bank_test drum_lab drum_lab_test kit_mix_bus_test bench

# Verify every registered Model (stability, choke, block-size invariance, 44.1/48/96 kHz, CPU vs GPU match)
./build/render_test

# Verify SIMD ModalBank, audio processor, mix bus, presets, and headless UI layout/interactions
./build/modal_bank_test
./build/drum_lab_test
./build/dispatch_test

# Benchmark block render times (burst & real-time paced)
./build/bench --paced

# Offline render & acoustic comparison CLI
./build/drum_lab list-models
./build/drum_lab render --model modal_cymbal_sav --out crash_sav.wav
./build/drum_lab groove --pattern basic_rock --out groove.wav
```

---

## Credits and References

- **Mode Data:** Cymbal, hi-hat, and drum shell mode tables are fitted from **Virtuosity Drums** (Versilian Studios & Karoryfer Samples, [CC0 1.0 Public Domain](https://github.com/sfzinstruments/virtuosity_drums)) and, for cymbals, personal recordings
- **Bibliography:** Full academic citations covering the physical models, integrators, filters, reverb, and real-time threading architecture live in [`docs/BIBLIOGRAPHY.md`](docs/BIBLIOGRAPHY.md) and are embedded directly inside the app's top-right Menu → Bibliography & References.
- **Terminology:** See [`GLOSSARY.md`](GLOSSARY.md) for the domain vocabulary used across the codebase and UI.

---

## License

Stickworks' source code—including the zero-JUCE DSP/Metal core (`drum_core`), Metal shaders, and offline CLI tools (`drum_lab`, `hihat_lab`, `render_test`, `bench`)—is released under the [MIT License](LICENSE).

The standalone app and AU/VST3 plugin targets (`Stickworks` and `dispatch_test`) depend on **JUCE 9** (fetched at build time via `CPM.cmake`), which is dual-licensed under the **GNU AGPLv3** (open source) and the **JUCE Commercial License**. Building or distributing binaries linked against JUCE requires complying with one of JUCE's licenses.

