#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate 26 standard-frequency reference WAV files (B3-C6).

These are clean oscillator reference tones for software integration and baseline
verification. They are NOT recordings of a real piano. For a faithful piano
experiment, replace them with 26 recordings from the same instrument/source used
for the standard templates, then run build_templates.py again.
"""
from __future__ import annotations

import csv
import json
import math
import wave
from pathlib import Path

import numpy as np

# The 26-note range and frequencies follow Table 1 of the paper, B3 through C6.
NOTES = [
    ("B3", 246.94), ("C4", 261.62), ("C#4", 277.18), ("D4", 293.66),
    ("D#4", 311.12), ("E4", 329.62), ("F4", 349.22), ("F#4", 369.99),
    ("G4", 391.99), ("G#4", 415.30), ("A4", 440.00), ("A#4", 466.16),
    ("B4", 493.88), ("C5", 523.25), ("C#5", 554.36), ("D5", 587.33),
    ("D#5", 622.25), ("E5", 659.25), ("F5", 698.45), ("F#5", 739.98),
    ("G5", 783.99), ("G#5", 830.60), ("A5", 880.00), ("A#5", 932.32),
    ("B5", 987.76), ("C6", 1046.50),
]

SAMPLE_RATE = 44_100
TONE_SECONDS = 0.80
SILENCE_SECONDS = 0.30
AMPLITUDE = 0.55
FADE_SECONDS = 0.02


def write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    samples = np.asarray(samples, dtype=np.float64)
    samples = np.clip(samples, -1.0, 1.0)
    pcm = np.round(samples * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def make_tone(frequency: float) -> np.ndarray:
    n_tone = int(round(TONE_SECONDS * SAMPLE_RATE))
    n_silence = int(round(SILENCE_SECONDS * SAMPLE_RATE))
    t = np.arange(n_tone, dtype=np.float64) / SAMPLE_RATE
    tone = AMPLITUDE * np.sin(2.0 * math.pi * frequency * t)

    # Short fades avoid clicks at the beginning/end of the oscillator sample.
    fade_n = min(int(round(FADE_SECONDS * SAMPLE_RATE)), n_tone // 2)
    if fade_n > 1:
        fade = np.linspace(0.0, 1.0, fade_n, endpoint=True)
        tone[:fade_n] *= fade
        tone[-fade_n:] *= fade[::-1]

    silence = np.zeros(n_silence, dtype=np.float64)
    return np.concatenate([silence, tone, silence])


def main() -> None:
    # 合并后标准音数据统一放在仓库根目录的 data/standard_notes/ 下。
    out_dir = Path(__file__).resolve().parents[1] / "data" / "standard_notes"
    out_dir.mkdir(parents=True, exist_ok=True)

    for note_name, frequency in NOTES:
        path = out_dir / f"{note_name}.wav"
        write_pcm16_wav(path, make_tone(frequency), SAMPLE_RATE)
        print(f"Generated: {path.name:8s} {frequency:8.2f} Hz")

    csv_path = out_dir / "standard_notes_metadata.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["index_0_based", "note", "frequency_hz", "filename"])
        for index, (note_name, frequency) in enumerate(NOTES):
            writer.writerow([index, note_name, f"{frequency:.2f}", f"{note_name}.wav"])

    metadata = {
        "description": "Synthetic standard-frequency oscillator references; not real piano recordings.",
        "range": "B3-C6",
        "count": len(NOTES),
        "sample_rate_hz": SAMPLE_RATE,
        "tone_seconds": TONE_SECONDS,
        "silence_before_and_after_seconds": SILENCE_SECONDS,
        "amplitude_peak": AMPLITUDE,
        "notes": [{"index": i, "note": n, "frequency_hz": f, "file": f"{n}.wav"}
                  for i, (n, f) in enumerate(NOTES)],
    }
    (out_dir / "standard_notes_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nFinished: {len(NOTES)} WAV files saved in {out_dir}")


if __name__ == "__main__":
    main()
