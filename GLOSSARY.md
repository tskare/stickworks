# Stickworks

A drum kit synthesized by physical modeling, run in real time on the GPU and CPU. These terms describe the instruments and how they are played.

## Language

**Drum**:
One playable piece of the kit, cymbals included, sounded by one **Model** at a time.
_Avoid_: voice, kit piece, instrument

**Model**:
A synthesis algorithm that turns **Strikes** and **Chokes** into the sound of a **Drum**, such as Sine or Modal Cymbal.
_Avoid_: engine, algo, synth

**Strike**:
A hit on a **Drum** at an exact sample, carrying a velocity.
_Avoid_: hit, trigger, note

**Strike strength**:
How hard a **Strike** lands, derived from its velocity. It sets the size and tilt of the **Excitation**.
_Avoid_: amplitude, hit strength

**Choke**:
A quick damping of a ringing **Drum**, as when a player grabs a cymbal. It lasts until the next **Strike**.
_Avoid_: mute, stop, note-off

**Mode**:
One resonant vibration of a **Drum**, with its own frequency, decay, and amplitude.
_Avoid_: partial, resonator

**Mode table**:
The list of a **Drum**'s **Modes**, each with its frequency, decay rate, level (how strongly a **Strike** sets it sounding, as heard at the mic) and onset phase, taken from a **Velocity layer** of a real cymbal.
_Avoid_: mode data file, partial list

**Velocity layer**:
One recording of a real cymbal struck at one of a sample library's velocities, numbered from softest to hardest.
_Avoid_: layer (alone), take, sample

**Wash table**:
A **Drum**'s second list of **Modes**: many weak ones at random frequencies between the **Mode table**'s, which together give a hard **Strike** the dense low-frequency spread heard in loud recordings.
_Avoid_: noise floor, residual, supplement

**Drum data**:
Everything fitted offline from one **Drum**'s **Velocity layers** and built into the app: its **Mode table**, its **Wash table**, and the values its **Excitation** and **Bloom** are tuned with.
_Avoid_: assets, preset, profile, voicing

**Bloom**:
The rise and spread of a cymbal's high frequencies over the first few tenths of a second after a hard **Strike**. A soft **Strike** barely blooms.
_Avoid_: shimmer, swell

**Excitation**:
What a **Strike** puts into a **Drum**: each **Mode**'s starting state, sized and tilted by the **Strike strength**, plus a short stick tick.
_Avoid_: impulse, burst, force pulse
