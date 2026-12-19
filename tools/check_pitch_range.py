# -*- coding: utf-8 -*-
"""核对测试音频的实际基频，判断与标注（MIDI）的八度关系。

用法：
    .venv\\Scripts\\python.exe tools/check_pitch_range.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
DECODED = ROOT / "test" / "_decoded"
AUDIO = ROOT / "data" / "test_audio"

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def hz_to_name(f: float) -> str:
    midi = 69 + 12 * np.log2(f / 440.0)
    m = int(round(midi))
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def peaks(path: Path, top: int = 4):
    sr, data = wavfile.read(path)
    y = data.astype(np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)
    # 取最响的 0.5 s 窗口
    win = int(0.5 * sr)
    n = max(1, len(y) // win)
    energies = [np.sum(y[i * win:(i + 1) * win] ** 2) for i in range(n)]
    i0 = int(np.argmax(energies))
    seg = y[i0 * win:(i0 + 1) * win]
    seg = seg * np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg, n=1 << 18))
    freqs = np.fft.rfftfreq(1 << 18, 1.0 / sr)
    band = (freqs > 80) & (freqs < 1500)
    idx = np.where(band)[0]
    order = idx[np.argsort(spec[idx])[::-1]]
    out, used = [], []
    for k in order:
        f = freqs[k]
        if all(abs(f - u) > 25 for u in used):
            used.append(f)
            out.append((f, spec[k]))
        if len(out) >= top:
            break
    return out


def main() -> None:
    files = sorted(p for p in AUDIO.rglob("*") if p.suffix.lower() in (".wav", ".mp3"))
    for f in files:
        wav = f if f.suffix.lower() == ".wav" else DECODED / (f.stem + ".wav")
        if not wav.is_file():
            print(f"{str(f.relative_to(AUDIO)):40s} 未解码")
            continue
        pk = peaks(wav)
        desc = "  ".join(f"{hz:.1f}Hz={hz_to_name(hz)}" for hz, _ in pk)
        print(f"{str(f.relative_to(AUDIO)):40s} {desc}")


if __name__ == "__main__":
    main()
