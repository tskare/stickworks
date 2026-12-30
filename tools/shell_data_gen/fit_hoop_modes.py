#!/usr/bin/env python3
"""Fits the snare's hoop and shell Modes to one recorded cross-stick (drum-kit ticket 06). Offline; the build doesn't run it.

    flac -d snaremic_snareoff_crossstick_vl10.flac
    uv run --with numpy --with scipy python tools/shell_data_gen/fit_hoop_modes.py \\
        snaremic_snareoff_crossstick_vl10.wav > hoop_modes.csv

  1. Each subband's poles by LS-ESPRIT (R. Roy, T. Kailath, IEEE Trans. ASSP 37 (1989) 984-995).
  2. One least-squares solve of all the complex amplitudes on the first 80 ms of the waveform, dropping the weakest
     Modes and solving again until MODES are left. So the table's phases are the recording's own.
"""
import sys

import numpy as np
from scipy import linalg
from scipy.io import wavfile

MODES = 64
BANDS = [(150, 350), (350, 650), (650, 1000), (1000, 1500), (1500, 2200),
         (2200, 3000), (3000, 4000), (4000, 5200), (5200, 6800), (6800, 9000), (9000, 12000), (12000, 16000)]
PRE_S = 0.0004      # the table's time 0: this long before the waveform first passes a tenth of its peak
FIT_S = 0.08        # the least-squares window
POLES_S = (0.0006, 0.055)  # the ESPRIT window
ORDER = 14          # poles per band, before pruning
SIGMA = (8.0, 450.0)
RIDGE = 1e-3


def load(path):
    fs, a = wavfile.read(path)
    x = a.astype(float) / (np.iinfo(a.dtype).max if a.dtype.kind == "i" else 1.0)
    x = x if x.ndim == 1 else x.mean(axis=1)
    onset = int(np.argmax(np.abs(x) > 0.1 * np.abs(x).max())) - int(PRE_S * fs)
    return x[onset:onset + int(0.3 * fs)], fs


def esprit(x, fs, lo, hi):
    """Poles (Hz, 1/s) of the subband [lo, hi), from its complex baseband."""
    n, guard = len(x), 0.35 * (hi - lo)
    k0, k1 = int((lo - guard) * n / fs), int((hi + guard) * n / fs)
    fk = np.arange(k0, k1) * fs / n
    taper = np.clip(np.minimum((fk - (lo - guard)) / guard, ((hi + guard) - fk) / guard), 0, 1)
    z = np.fft.ifft(np.fft.fft(x)[k0:k1] * np.sin(0.5 * np.pi * taper) ** 2)
    rate = (k1 - k0) * fs / n
    y = z[int(np.ceil(POLES_S[0] * rate)):int(POLES_S[1] * rate)]
    rows = len(y) // 2
    u, s, _ = np.linalg.svd(linalg.hankel(y[:rows], y[rows - 1:]), full_matrices=False)
    p = min(ORDER, rows - 2, int((s > s[0] * 3e-3).sum()))
    w = np.linalg.eigvals(np.linalg.lstsq(u[:-1, :p], u[1:, :p], rcond=None)[0])
    f = np.angle(w) / (2 * np.pi) * rate
    f = np.where(f < 0, f + rate, f) + k0 * fs / n
    sigma = -np.log(np.abs(w)) * rate
    keep = (f >= lo) & (f < hi) & (sigma > SIGMA[0]) & (sigma < SIGMA[1])
    return list(zip(f[keep], sigma[keep]))


def amplitudes(poles, y, fs):
    """Complex amplitudes c: y ~ sum of Re(c exp((-sigma + i w) t))."""
    t = np.arange(len(y)) / fs
    f, s = np.array(poles).T[:, :, None]
    envelope = np.exp(-s * t)
    b = np.concatenate([envelope * np.cos(2 * np.pi * f * t), -envelope * np.sin(2 * np.pi * f * t)]).T
    g = b.T @ b
    c = np.linalg.solve(g + np.eye(len(g)) * RIDGE * np.trace(g) / len(g), b.T @ y)
    return c[:len(poles)] + 1j * c[len(poles):]


def main(recording):
    y, fs = load(recording)
    fade = int(0.1 * fs)
    padded = np.concatenate([y * np.r_[np.ones(len(y) - fade), np.hanning(2 * fade)[fade:]], np.zeros(fade)])
    poles = [p for lo, hi in BANDS for p in esprit(padded, fs, lo, hi)]
    window = y[:int(FIT_S * fs)]
    while True:
        c = amplitudes(poles, window, fs)
        excess = len(poles) - MODES
        if excess <= 0:
            break
        energy = np.abs(c) ** 2 / np.array([p[1] for p in poles])
        weakest = set(np.argsort(energy)[:max(1, excess // 4)])
        poles = [p for i, p in enumerate(poles) if i not in weakest]
    print("freq_hz,decay_per_s,level,phase_rad")
    for (f, s), a in sorted(zip(poles, c), key=lambda m: m[0][0]):
        print(f"{f:.7g},{s:.6g},{abs(a):.6g},{np.angle(a):.5f}")


if __name__ == "__main__":
    main(sys.argv[1])
