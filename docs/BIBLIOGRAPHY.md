# Bibliography

A running list of sources that inform a design decision (`PROJECT_SPEC.md` §6). Add an entry when a decision or an implementation uses a source, and cite it at the implementation site too. Research notes under `.scratch/` cite many more sources; a source moves here only once a decision rests on it.

## Nonlinear coupling (Phase 2)

- S. Bilbao, M. Ducceschi, F. Zama, "Explicit exactly energy-conserving methods for Hamiltonian systems", *J. Comput. Phys.* 472 (2023); arXiv:2206.12391, https://arxiv.org/abs/2206.12391.
  - Informs: the scalar-auxiliary-variable (SAV) integrator for Phase 2's coupling, whose stability guarantee holds for any coupling energy bounded below (ADR 0002; crash-cymbal ticket 09).
- M. Ducceschi, C. Touzé, "Modal approach for nonlinear vibrations of damped impacted plates: Application to sound synthesis of gongs and cymbals", *J. Sound Vib.* 344 (2015) 313–331, doi:10.1016/j.jsv.2015.01.029.
  - Informs:
    - the physical free-edge circle used as the first offline listening reference, and its coupling coefficients (crash-cymbal ticket 19, where the user rejected it by ear)
    - the cost comparison that ruled out physical tensor coupling on the GPU (ADR 0002; tickets 09 and 18)

## Oscillators and filters (Phase 1)

- M. Mathews, J. O. Smith III, "Methods for synthesizing very high Q parametrically well behaved two pole filters", *Proc. Stockholm Musical Acoustics Conference (SMAC 03)*, Stockholm, 6–9 Aug 2003, pp. 405–408, https://ccrma.stanford.edu/~jos/smac03maxjos/.
  - Informs: `modal_cymbal_cpu`'s Mode update, a complex phasor multiplied each sample by r·e^{iωT} (the "product of complex numbers" form). It stays well behaved in float32 at the cymbal's very high Q, and its frequency and damping can change mid-ring without transients, which the Decay slider relies on (`src/dsp/models/ModalCymbalCpuModel.cpp`). Prototype 33 v2 uses the same update. `ModalBank`, the Mode stepper that every CPU Model shares, is the same update in NEON; there the pitch dive and the hi-hat's stiffening rest on it too (`src/dsp/ModalBank.h`, `src/dsp/ModalBank.cpp`).
- R. Bristow-Johnson, "Cookbook formulae for audio equalizer biquad filter coefficients", published as the W3C Working Group Note "Audio EQ Cookbook", 8 June 2021, https://www.w3.org/TR/audio-eq-cookbook/.
  - Informs: the octave band-passes of the tick and of the Bloom's fill, a 2nd-order Butterworth (Q = 1/√2) high-pass and low-pass in cascade, as in Prototype 33's fill filters (`src/dsp/Excitation.h`, `src/dsp/models/ModalCymbalCpuModel.cpp`).

## Noise

- F. B. Brown, "Random number generation with arbitrary strides", *Trans. Am. Nucl. Soc.* 71 (1994) 202–203, https://www.osti.gov/biblio/89100.
  - Informs: `ModalBank::advanceNoise()`, which jumps each Mode's linear congruential generator over any number of draws in O(log N), so that a skipped silence can keep its place in the noise (`src/dsp/ModalBank.cpp`).

## Cymbal Mode data

- R. Perrin, G. M. Swallowe, T. R. Moore, S. A. Zietlow, "Normal modes of an 18 inch crash cymbal", *Proc. Inst. Acoust.* 28 Pt 1 (2006) 653–662; and R. Perrin, G. M. Swallowe, S. A. Zietlow, T. R. Moore, "The normal modes of cymbals", *Proc. Inst. Acoust.* 30 Pt 2 (2008) 460–467.
  - Informs: the flat plate is the wrong substrate, so the Modes and output are fixed before the coupling (crash-cymbal ticket 09, round 3). A real crash's low Modes sit far above a flat plate's: (2,0) at 49 Hz against 18 Hz, and (2,1) at 354 Hz against 120 Hz (research 05).
- Virtuosity Drums (Versilian Studios, Karoryfer Samples), sample library recorded at Virtuosity Musical Instruments, Boston; CC0 1.0. https://github.com/sfzinstruments/virtuosity_drums.
  - Informs:
    - the crash, dark crash, flat ride, and ride Mode, bell and Wash tables and laws (`assets/mode_tables/crash_cc0/`, `crash_dark_cc0/`, `flat_ride_cc0/`, `ride20/`, `tools/mode_extract/mode_extract/ride.py`), from the overhead recordings of its crash, flat ride, and ride (bow and bell).
    - the recordings behind the hi-hat's Mode tables, and the open, half-open and closed Strikes that `hihat_lab` scores the Model against (`assets/mode_tables/hihat14/hihat.toml`).

## Drum shells

- F. Avanzini, R. Marogna, B. Bank, "Efficient synthesis of tension modulation in strings and membranes based on energy estimation", *J. Acoust. Soc. Am.* 131(1) (2012) 897–906, doi:10.1121/1.3651097.
  - Informs: the shells' pitch dive. The heads' tension follows a smoothed estimate of their own energy, not the instantaneous displacement (`src/dsp/models/UnifiedShellModel.cpp`).
- T. D. Rossing, I. Bork, H. Zhao, D. O. Fystrom, "Acoustics of snare drums", *J. Acoust. Soc. Am.* 92(1) (1992) 84–94, doi:10.1121/1.404080.
  - Informs: the two heads' (0,1) Modes coupled by the air between them, which the shells hold as two normal Modes (`src/dsp/models/UnifiedShellModel.cpp`).
- R. Worland, "Normal modes of a musical drumhead under non-uniform tension", *J. Acoust. Soc. Am.* 127(1) (2010) 525–533, doi:10.1121/1.3268605.
  - Informs: each Mode with nodal diameters is a pair, split a little by uneven lugs (`tools/shell_data_gen/ShellDataGen.cpp`, `src/dsp/ShellData.h`), and by the toms' Tuning Evenness (`src/dsp/models/UnifiedShellModel.cpp`).
- N. H. Fletcher, T. D. Rossing, *The Physics of Musical Instruments*, 2nd ed., Springer, 1998.
  - Informs: the pressure far from a small source follows the acceleration of the air it moves, f² times the displacement. The snare's and the toms' `overtoneTilt` weights each Mode by that, re the (0,1) Mode (`src/dsp/models/UnifiedShellModel.cpp`). It leaves out how unevenly the higher Modes radiate.
- X. Serra, J. O. Smith III, "Spectral Modeling Synthesis: A Sound Analysis/Synthesis System Based on a Deterministic plus Stochastic Decomposition", *Computer Music Journal* 14(4) (1990) 12–24, doi:10.2307/3680788.
  - Informs: filtered noise with envelopes for what isn't separate partials, here the heads' crowded upper Modes (`UpperModes` in `src/dsp/models/UnifiedShellModel.cpp`).
- R. H. Lyon, R. G. DeJong, *Theory and Application of Statistical Energy Analysis*, 2nd ed., Butterworth-Heinemann, 1995.
  - Informs: the snare wires as a store of energy that the head fills and that drains into hiss, instead of each coil's motion (`src/dsp/SnareWires.h`). The idea only; its rates are fitted.
- Fitted here, with no paper behind them: the upper Modes' levels and decays, the snare's Modes one by one (`assets/mode_tables/shell_snare/head_modes.csv`), how its Strikes answer to velocity (`touchPower`, `touchDb`, `touchBendDb`), what its wires take from the heads (`wiresOnFirst`: plain damping) and the wires' own course. The fit is to Virtuosity Drums' snare and toms (Cymbal Mode data, above); see `.scratch/drum-kit/prototypes/shells-v2/README.md` and `snare-v3/README.md`.
- R. Roy, T. Kailath, "ESPRIT — estimation of signal parameters via rotational invariance techniques", *IEEE Trans. Acoust., Speech, Signal Process.* 37(7) (1989) 984–995, doi:10.1109/29.32276.
  - Informs:
    - the offline fit of the snare's hoop Modes, with their phases, from a recorded cross-stick (`tools/shell_data_gen/fit_hoop_modes.py`).
    - the open and closed hi-hats' Mode tables, fitted with the least-squares form in subbands (`tools/mode_extract/mode_extract/make_hihat_data.py`; `assets/mode_tables/hihat14/`; ADR 0003).

## Aux percussion

- G. Essl, P. R. Cook, "Banded Waveguides: Towards Physical Modeling of Bowed Bar Percussion Instruments", *Proc. Int. Computer Music Conf. (ICMC)*, Beijing, 1999, pp. 321–324.
  - Informs: `wg1d_perc`, one delay loop with its own band-pass for each band of a struck bar's frequencies, as long as the wave's trip round the bar at that band's speed (`src/dsp/models/Wg1dPercModel.cpp`). The band-pass is the peak-gain-1 one of Bristow-Johnson's cookbook (above).
- J. O. Smith III, *Physical Audio Signal Processing*, W3K Publishing, 2010, https://ccrma.stanford.edu/~jos/pasp/.
  - Informs: `wg1d_perc`'s delay lines and loop filters, its stiffness allpass, and the comb 1 − z^(−βN) that stands for the point where the stick lands (the "Extended Karplus-Strong Algorithm" page).
- D. A. Jaffe, J. O. Smith, "Extensions of the Karplus-Strong Plucked-String Algorithm", *Computer Music Journal* 7(2) (1983) 56–69, doi:10.2307/3680063.
  - Informs: tuning a loop between samples with a first-order allpass. `wg1d_perc` solves its coefficient for the exact phase at the band's own frequency, with the other loop filters' phase taken off first.
- P. R. Cook, G. P. Scavone, "The Synthesis ToolKit (STK)", *Proc. ICMC*, Beijing, 1999, pp. 164–166; source at https://github.com/thestk/stk (`src/ModalBar.cpp`, `src/BandedWG.cpp`).
  - Informs: the frequency ratios of `wg1d_perc`'s woodblock (the "Wood2" preset), agogo ("Agogo") and clave (the uniform bar, 1 : 2.756 : 5.404 : 8.933). The rest of each instrument is designed.
- C. R. Nave, "Tubular Bells", *HyperPhysics*, https://hyperphysics.gsu.edu/hbase/Music/tbell.html, after T. D. Rossing.
  - Informs: `wg1d_perc`'s tubular bell, whose strike note is not one of its own frequencies but is heard from three that are nearly 2 : 3 : 4.
- K. H. Hunt, F. R. E. Crossley, "Coefficient of Restitution Interpreted as Damping in Vibroimpact", *J. Appl. Mech.* 42(2) (1975) 440–445, doi:10.1115/1.3423596.
  - Informs: two contacts, each a Hertz spring (power 3/2) with damping in proportion to the same power, so that the force starts and ends at zero:
    - the stick's force in both aux Models (`src/dsp/models/ContactForce.h`)
    - the force between the hi-hat's rims, k·x^1.5·(1 + λ·ẋ), which is stronger closing than parting and so loses energy at every knock (`renderCore()` in `src/dsp/models/HiHatModel.cpp`; hi-hat research 01).

## Hi-hat

Its sources serve other Drums too: Virtuosity Drums (Cymbal Mode data), Roy and Kailath (Drum shells), and Hunt and Crossley (Aux percussion).

## Mix bus

Smith's *Physical Audio Signal Processing* (Aux percussion) serves the room too: "FDN Reverberation", and "Mode Density Requirement", 0.15 modes a hertz for each second of T60, which sets the delay lines' sum (`src/dsp/RoomReverb.h`). The filters are Bristow-Johnson's (Oscillators and filters).

- J.-M. Jot, A. Chaigne, "Digital delay networks for designing artificial reverberators", *AES 90th Convention*, Paris, Feb 1991, preprint 3030.
  - Informs: the room's late part, delay lines fed back through an orthogonal matrix, each with a low-pass loss set from the T60 wanted at low and at high frequencies and from the line's length (`src/dsp/RoomReverb.h`). The proof that it is stable is worked out in that file.
- M. R. Schroeder, "Natural sounding artificial reverberation", *J. Audio Eng. Soc.* 10(3) (1962) 219–223.
  - Informs: the allpasses that thicken the room's first echoes (`src/dsp/RoomReverb.h`).
- M. R. Schroeder, "New method of measuring reverberation time", *J. Acoust. Soc. Am.* 37 (1965) 409–412, doi:10.1121/1.1909343.
  - Informs: the check of the room's T60, by integrating its response backwards (`tests/KitMixBusTest.cpp`).
- T. I. Laakso, V. Välimäki, M. Karjalainen, U. K. Laine, "Splitting the unit delay", *IEEE Signal Process. Mag.* 13(1) (1996) 30–60, doi:10.1109/79.482137.
  - Informs: the overheads' delays between samples, by a windowed sinc (`src/dsp/KitMixBus.cpp`).
- D. Giannoulis, M. Massberg, J. D. Reiss, "Digital dynamic range compressor design—a tutorial and analysis", *J. Audio Eng. Soc.* 60(6) (2012) 399–408.
  - Informs: the bus compressor, its quadratic knee, and the smoothing of the gain in dB after it (`src/dsp/KitMixBus.cpp`).

- ITU-R, Recommendation BS.1770-5, "Algorithms to measure audio programme loudness and true-peak audio level", Nov 2023, https://www.itu.int/rec/R-REC-BS.1770.
  - Informs: the loudness of the bus's defaults against the dry kit, which their makeup gain is set by (`loudness()` in `tests/KitMixBusTest.cpp`).

## Physical models on a grid, and Mode laws

- S. Bilbao, *Numerical Sound Synthesis: Finite Difference Schemes and Simulation in Musical Acoustics*, Wiley, 2009.
  - Informs: `fdtd2d_surface`'s explicit scheme for a stiff membrane with two loss terms, and the energy method that shows it stable (`src/dsp/models/FdtdSurface.h`). The stability bound there, which takes in the loss, the rim and the rising tension, is worked out in that file and isn't in the book.
- H. M. Berger, "A new approach to the analysis of large deflections of plates", *J. Appl. Mech.* 22(4) (1955) 465–472, doi:10.1115/1.4011138.
  - Informs: Pitch Dive in `fdtd2d_surface`, one tension for the whole surface that rises with how hard it moves (`src/dsp/models/FdtdSurface.h`). The Model lets it follow the energy instead of Berger's stretched area.
- S. A. Van Duyne, J. O. Smith III, "Physical modeling with the 2-D digital waveguide mesh", *Proc. Int. Computer Music Conf. (ICMC 93)*, Tokyo, 1993, pp. 40–47, https://ccrma.stanford.edu/~jos/pdf/mesh.pdf.
  - Informs: `dwm2d_mesh`, its scattering junctions and its rectilinear mesh (`src/dsp/models/WaveguideMesh.h`).
- S. Bilbao, "Wave and scattering methods for the numerical integration of partial differential equations", PhD thesis, Stanford University, 2001, https://ccrma.stanford.edu/~bilbao/master/.
  - Informs: the self-loops that hold the mesh's pitch on a grid of fixed size, and the power-normalized waves that keep its energy while the pitch moves (`src/dsp/models/WaveguideMesh.h`).
- T. D. Rossing, "Chladni's law for vibrating plates", *Am. J. Phys.* 50(3) (1982) 271–274, doi:10.1119/1.12866.
  - Informs: the Chladni Plate strategy of `modal_parametric`, f ∝ (m + 2n)² (`src/dsp/models/ParametricModalModel.cpp`).
- S. Bilbao, C. J. Webb, "Physical modeling of timpani drums in 3D on GPGPUs", *J. Audio Eng. Soc.* 61(10) (2013) 737–748, https://aes2.org/publications/elibrary-page/?id=16967.
  - Informs: the idea of the offline lab, a head stepped by finite differences together with the air it moves in 3D (`tools/fdtd3d_lab/fdtd3d_cavity.py`). Its scheme, for the air inside only, is its own.

## Measuring a sound

- M. R. Schroeder, "New method of measuring reverberation time", *J. Acoust. Soc. Am.* 37(3) (1965) 409–412, doi:10.1121/1.1909343.
  - Informs: `drum_lab compare`'s T60, a straight line through the energy still to come at each moment (`tools/drum_lab/Compare.cpp`, `decayCurve()`; drum-kit ticket 12).
- A. Lundeby et al., "Uncertainties of measurements in room acoustics", *Acustica* 81(4) (1995) 344–355.
  - Informs: the same curve's end. Where the noise or the end of the file stops the integral, the energy missing after it is estimated and added. (Read in abstract only: that how an analyzer treats the end and the noise shifts its results. The estimate here, an exponential through the last third, is this project's own.)

## Real-time dispatch and threading

- JUCE 9.0.6 source, https://github.com/juce-framework/JUCE/tree/9.0.6 (commit `654bdbc7`).
  - Informs Step 2 (§3 rule 2; crash-cymbal ticket 07):
    - the CoreAudio backend delivers a fixed callback size per device start
    - `Thread::startRealtimeThread` and `RealtimeOptions`
    - `AudioWorkgroup` and `audioWorkgroupContextChanged`
    - `Thread::notify()` locks a mutex, which is why the worker is woken with a semaphore instead
  - Informs the kit mix's pan law (drum-kit ticket 03; `src/dsp/KitMixer.cpp`, `panGains()`): the constant-power sine rule with unity gain at the centre, `sin3dB` in `modules/juce_dsp/processors/juce_Panner.cpp`.
- H.-J. Boehm, "Can seqlocks get along with programming language memory models?", *Proc. ACM SIGPLAN Workshop on Memory Systems Performance and Correctness (MSPC '12)*, Beijing, 2012, pp. 12–20, doi:10.1145/2247684.2247688.
  - Informs: the audio thread reads a slot's modifiers together with its Model's generation, without waiting for a swap (drum-kit ticket 03; `src/PluginProcessor.cpp`, `takeSnapshot()`).
- Apple, "Understanding Audio Workgroups", https://developer.apple.com/documentation/audiotoolbox/understanding-audio-workgroups, and "Adding Parallel Real-Time Threads to Audio Workgroups", https://developer.apple.com/documentation/audiotoolbox/adding-parallel-real-time-threads-to-audio-workgroups.
  - Informs: the Step 2 worker joins the device workgroup (§3 rule 2; ticket 07).
- Apple, Metal Performance Shaders "Tuning Hints", https://developer.apple.com/documentation/metalperformanceshaders/tuning-hints; and the `MTLResourceStorageModeShared` coherency note in `Metal.framework/Headers/MTLResource.h` (macOS 26.2 SDK).
  - Informs: ADR 0001. Apple advises keeping work queued, but shared buffers are coherent only at command-buffer boundaries.
- Apple Developer Forums thread 768160, "OS choosing performance state poorly for GPU use case" (DTS replies, Dec 2024 and May 2025), https://developer.apple.com/forums/thread/768160.
  - Informs: the GPU keep-busy filler is opt-in and off by default (§3 rule 6). DTS calls the approach "wasteful and not future-proof".
- Anukari devlog: "Huge macOS performance improvements" (28 May 2025), https://anukari.com/blog/devlog/huge-macos-performance-improvements; "Anukari on the CPU", parts 1–3 (Nov 2025), https://anukari.com/blog/devlog/anukari-on-the-cpu-part-1-gpu-issues.
  - Informs: ADR 0001 (early-committed command buffers as the rejected alternative) and its context (a commercial GPU audio engine's move to CPU SIMD).
