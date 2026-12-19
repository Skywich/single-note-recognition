# -*- coding: utf-8 -*-
"""用自相关法逐段估计基频，核对音频的实际音域。

用法：
    .venv\\Scripts\\python.exe tools/f0_scan.py <wav> [<wav> ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def name_of(f: float) -> str:
    m = int(round(69 + 12 * np.log2(f / 440.0)))
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def f0_autocorr(seg: np.ndarray, sr: int) -> float | None:
    seg = seg - np.mean(seg)
    if np.max(np.abs(seg)) < 1e-4:
        return None
    ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = int(sr / 1200), int(sr / 80)
    if hi >= len(ac):
        hi = len(ac) - 1
    k = lo + int(np.argmax(ac[lo:hi]))
    if ac[k] < 0.2:
        return None
    return sr / k


def scan(path: Path, step_s: float = 0.45) -> None:
    sr, data = wavfile.read(path)
    y = data.astype(np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)
    win = int(0.30 * sr)
    step = int(step_s * sr)
    out = []
    for s in range(0, max(1, len(y) - win), step):
        f = f0_autocorr(y[s:s + win], sr)
        out.append("--" if f is None else name_of(f))
    print(f"{path.name:30s} {' '.join(out)}")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        scan(Path(a))
