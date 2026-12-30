# Cowbell Mode tables

There is no cowbell recording yet, so there is no table here, and nothing reads this directory. `cowbell_modal`'s three strategies (`RockBell`, `ChaCha`, `GeometricPlate`) are designed in `src/dsp/models/CowbellModel.cpp`. This is the format a table fitted from a recording should have, so that it can become a fourth strategy.

One file per spot that was struck, both from the same bell and the same mic:

- `<bell>_mouth.csv`: struck at the open mouth. Needed.
- `<bell>_crown.csv`: struck at the closed crown. Optional: without it, take the mouth's levels with the designed bells' ratio of crown to mouth.

Each is a Mode table as `tools/mode_extract` writes it (`../crash_cc0/mode_table.csv` is one):

1. `#` comment lines first, with the provenance: the sample library and its URL, its licence, the bell (make, size), the stick, the Velocity layer, the file's name, and the extraction command. Only the table goes into git, never the recording.
2. A header line that names the columns.
3. One row per Mode, by ascending frequency.

The columns the Model needs, whatever others are there:

| Column | Unit | Meaning |
| --- | --- | --- |
| `freq_hz` | Hz | the Mode's frequency |
| `decay_per_s` | 1/s | amplitude falls as exp(-decay t) |
| `level` | linear, any scale | amplitude at the onset |
| `phase_rad` | rad | onset phase: level * exp(-decay t) * cos(2 pi freq t + phase) |

To use one:

- Keep the 96 strongest Modes (`kModes`), the two pitches among them. The clang folds the lowest eight, so they should lie below about 2 kHz.
- The recording's levels already hold the stick's contact, and the Model applies a contact of its own. Divide each level by the contact force's spectrum at that frequency, at the Strike the layer stands for.
- The Model starts every Mode in sine phase, as a force does. The measured phase only matters if that sounds wrong.
- Open and taped bells need no tables of their own: the Tape modifier adds damping.
