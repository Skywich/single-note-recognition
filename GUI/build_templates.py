#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the 26 x 26 normalized standard-note template matrix.

Default mode uses the local Goertzel implementation below so the package can
run before member 3's module is merged. After calc_goertzel_spectrum.py is ready,
run with --use-team-module to regenerate templates through the team's function.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

NOTES = [
    ("B3", 246.94), ("C4", 261.62), ("C#4", 277.18), ("D4", 293.66),
    ("D#4", 311.12), ("E4", 329.62), ("F4", 349.22), ("F#4", 369.99),
    ("G4", 391.99), ("G#4", 415.30), ("A4", 440.00), ("A#4", 466.16),
    ("B4", 493.88), ("C5", 523.25), ("C#5", 554.36), ("D5", 587.33),
    ("D#5", 622.25), ("E5", 659.25), ("F5", 698.45), ("F#5", 739.98),
    ("G5", 783.99), ("G#5", 830.60), ("A5", 880.00), ("A#5", 932.32),
    ("B5", 987.76), ("C6", 1046.50),
]
TARGET_FREQS = np.asarray([freq for _, freq in NOTES], dtype=np.float64)


def read_mono_and_trim(path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(str(path), dtype="float64", always_2d=True)
    audio = np.mean(audio, axis=1)
    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-10:
        raise ValueError(f"Audio file is silent: {path}")

    # Remove leading/trailing silence, retaining a small 10 ms margin.
    active = np.flatnonzero(np.abs(audio) >= peak * 0.02)
    if active.size:
        margin = int(round(0.01 * sample_rate))
        start = max(0, int(active[0]) - margin)
        end = min(audio.size, int(active[-1]) + margin + 1)
        audio = audio[start:end]
    return audio, int(sample_rate)


def local_goertzel_spectrum(note_signal: np.ndarray, sample_rate: int,
                             target_freqs: np.ndarray) -> np.ndarray:
    """Return an L2-normalized Goertzel magnitude vector, length 26.

    A Hamming window is applied, matching the project plan's suggested setup.
    Keep this preprocessing choice identical in member 3's module.
    """
    x = np.asarray(note_signal, dtype=np.float64).reshape(-1)
    if x.size < 8:
        raise ValueError("A note segment is too short for Goertzel analysis.")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    x = x - np.mean(x)
    x = x * np.hamming(x.size)
    magnitudes = np.empty(len(target_freqs), dtype=np.float64)

    for i, frequency in enumerate(target_freqs):
        if frequency <= 0 or frequency >= sample_rate / 2:
            raise ValueError(f"Target frequency {frequency} Hz is outside (0, Nyquist).")
        omega = 2.0 * np.pi * frequency / sample_rate
        coeff = 2.0 * np.cos(omega)
        q1 = 0.0
        q2 = 0.0
        for sample in x:
            q0 = float(sample) + coeff * q1 - q2
            q2, q1 = q1, q0
        power = q1 * q1 + q2 * q2 - coeff * q1 * q2
        magnitudes[i] = np.sqrt(max(power, 0.0))

    norm = float(np.linalg.norm(magnitudes))
    if norm <= 1e-12:
        raise ValueError("Goertzel spectrum has zero energy; cannot normalize.")
    return magnitudes / norm


def get_team_function() -> Callable:
    try:
        from calc_goertzel_spectrum import calc_goertzel_spectrum
    except Exception as exc:
        raise RuntimeError(
            "Cannot import calc_goertzel_spectrum.py. Put member 3's file in this "
            "directory, and make sure it defines calc_goertzel_spectrum(note_signal, sr, target_freqs)."
        ) from exc
    return calc_goertzel_spectrum


def main() -> None:
    parser = argparse.ArgumentParser(description="Build B3-C6 normalized templates.")
    parser.add_argument("--input-dir", default="standard_notes",
                        help="Folder containing B3.wav, C4.wav, ..., C6.wav")
    parser.add_argument("--output-dir", default=".", help="Where to save .npy/.csv files")
    parser.add_argument("--use-team-module", action="store_true",
                        help="Use member 3's calc_goertzel_spectrum.py instead of the local implementation")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    team_function = get_team_function() if args.use_team_module else None

    templates = []
    for index, (note_name, frequency) in enumerate(NOTES):
        wav_path = input_dir / f"{note_name}.wav"
        if not wav_path.exists():
            raise FileNotFoundError(f"Missing standard-note WAV: {wav_path}")
        note_signal, sample_rate = read_mono_and_trim(wav_path)

        if team_function is None:
            spectrum = local_goertzel_spectrum(note_signal, sample_rate, TARGET_FREQS)
        else:
            spectrum = np.asarray(
                team_function(note_signal, sample_rate, TARGET_FREQS), dtype=np.float64
            ).reshape(-1)
            if spectrum.size != len(NOTES):
                raise ValueError(
                    f"Member 3's function returned length {spectrum.size} for {note_name}; expected 26."
                )
            norm = float(np.linalg.norm(spectrum))
            if norm <= 1e-12:
                raise ValueError(f"Member 3's output for {note_name} has zero energy.")
            spectrum = spectrum / norm

        templates.append(spectrum)
        print(f"[{index + 1:02d}/26] {note_name:4s} -> vector length {spectrum.size}")

    matrix = np.vstack(templates)
    if matrix.shape != (26, 26):
        raise RuntimeError(f"Template matrix shape error: {matrix.shape}")

    npy_path = output_dir / "templates_B3_C6.npy"
    csv_path = output_dir / "templates_B3_C6.csv"
    metadata_path = output_dir / "templates_B3_C6_metadata.json"
    np.save(npy_path, matrix)

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["template_note"] + [n for n, _ in NOTES])
        for (note_name, _), row in zip(NOTES, matrix):
            writer.writerow([note_name] + [f"{value:.10f}" for value in row])

    metadata = {
        "range": "B3-C6",
        "note_count": 26,
        "matrix_shape": list(matrix.shape),
        "row_order": [n for n, _ in NOTES],
        "column_order": [n for n, _ in NOTES],
        "frequencies_hz": {n: f for n, f in NOTES},
        "row_l2_norms": [float(v) for v in np.linalg.norm(matrix, axis=1)],
        "builder": "member 3 calc_goertzel_spectrum.py" if args.use_team_module else "local Goertzel implementation",
        "window": "Hamming",
        "note": "Replace oscillator WAVs with real standard-note recordings for piano-timbre experiments.",
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nTemplate matrix created:")
    print(f"  NPY : {npy_path}")
    print(f"  CSV : {csv_path}")
    print(f"  JSON: {metadata_path}")
    print(f"  Shape: {matrix.shape}; row L2 norms: {np.linalg.norm(matrix, axis=1).min():.6f} - {np.linalg.norm(matrix, axis=1).max():.6f}")
    print("Send templates_B3_C6.npy (and its row order) to member 4.")


if __name__ == "__main__":
    main()
