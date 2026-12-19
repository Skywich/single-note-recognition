#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成“同源 / 跨音源”实验用的 26 音音阶 WAV。

每个音源生成一个 B3–C6 半音上行的音阶：
    开头 0.5 s 静音 + 26 个 1 s 音符（音间 0.5 s）+ 结尾 0.5 s 静音
    总时长 = 0.5 + 26*1.0 + 25*0.5 + 0.5 = 39.5 s

音源：
    同源      正弦波（与模板标准音相同的振荡器参数）
    方波      带限傅里叶级数
    三角波    带限傅里叶级数
    锯齿波    带限傅里叶级数
    钢琴      Windows GM 音色库（gm.dls）钢琴采样，FluidSynth 渲染
    吉他      Windows GM 音色库（gm.dls）钢弦民谣吉他采样，FluidSynth 渲染

用法（仓库根目录）：
    .venv\\Scripts\\python.exe tools\\generate_experiment_audio.py ^
        --fluidsynth .scratch_gm\\fluidsynth\\...\\fluidsynth.exe ^
        --soundfont C:\\Windows\\System32\\drivers\\gm.dls
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from generate_standard_notes import NOTES  # noqa: E402

SR = 44_100
NOTE_SECONDS = 1.0
GAP_SECONDS = 0.5
LEAD_SECONDS = 0.5
TAIL_SECONDS = 0.5
AMPLITUDE = 0.55
SYNTH_FADE_SECONDS = 0.020
GM_FADE_IN_SECONDS = 0.005
GM_FADE_OUT_SECONDS = 0.015
TEMPO_US = 500_000       # 120 bpm
PPQ = 480
MIDI_B3 = 59             # B3 = MIDI 59，与 src/calc_goertzel_spectrum.py 一致
GM_VELOCITY = 100
#: GM 音色：0 = Acoustic Grand Piano，25 = Acoustic Guitar (steel)
GM_PIANO_PROGRAM = 0
GM_GUITAR_PROGRAM = 25

SOURCE_SPECS = [
    {
        "key": "sine", "folder": "同源", "label": "正弦波（同源）",
        "wave": "sine", "filename": "sine_B3-C6_scale.wav",
        "method": "正弦波振荡器，与模板标准音同频、同幅度、同淡入淡出时长",
    },
    {
        "key": "square", "folder": "方波", "label": "方波",
        "wave": "square", "filename": "square_B3-C6_scale.wav",
        "method": "带限 Fourier 级数（只取低于 Nyquist 的奇次谐波）",
    },
    {
        "key": "triangle", "folder": "三角波", "label": "三角波",
        "wave": "triangle", "filename": "triangle_B3-C6_scale.wav",
        "method": "带限 Fourier 级数（只取低于 Nyquist 的奇次谐波）",
    },
    {
        "key": "saw", "folder": "锯齿波", "label": "锯齿波",
        "wave": "saw", "filename": "saw_B3-C6_scale.wav",
        "method": "带限 Fourier 级数（取低于 Nyquist 的全部谐波）",
    },
    {
        "key": "piano", "folder": "钢琴", "label": "钢琴",
        "wave": "gm", "filename": "piano_B3-C6_scale.wav", "program": GM_PIANO_PROGRAM,
        "method": f"Windows GM gm.dls 钢琴采样（GM program {GM_PIANO_PROGRAM}，FluidSynth 离线渲染）",
    },
    {
        "key": "guitar", "folder": "吉他", "label": "吉他",
        "wave": "gm", "filename": "guitar_B3-C6_scale.wav", "program": GM_GUITAR_PROGRAM,
        "method": f"Windows GM gm.dls 钢弦吉他采样（GM program {GM_GUITAR_PROGRAM}，FluidSynth 离线渲染）",
    },
]


@dataclass
class Generated:
    spec: dict
    path: Path


def write_pcm16(path: Path, samples: np.ndarray, sr: int) -> None:
    """写成单声道 16-bit PCM WAV。"""
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    x = np.clip(x, -1.0, 1.0)
    pcm = np.round(x * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _fade(n: int, fade_in: int, fade_out: int) -> np.ndarray:
    y = np.ones(n, dtype=np.float64)
    fade_in = min(max(fade_in, 0), n // 2)
    fade_out = min(max(fade_out, 0), n // 2)
    if fade_in > 0:
        y[:fade_in] = np.linspace(0.0, 1.0, fade_in, endpoint=True)
    if fade_out > 0:
        y[-fade_out:] = np.linspace(1.0, 0.0, fade_out, endpoint=True)
    return y


def _normalize_peak(x: np.ndarray, peak: float = AMPLITUDE) -> np.ndarray:
    m = float(np.max(np.abs(x)))
    return x * (peak / m) if m > 0.0 else x


def _bandlimited(wave_type: str, frequency: float, seconds: float = NOTE_SECONDS,
                 fade_seconds: float = SYNTH_FADE_SECONDS,
                 amplitude: float = AMPLITUDE) -> np.ndarray:
    n = int(round(seconds * SR))
    t = np.arange(n, dtype=np.float64) / SR
    two_pi_f_t = 2.0 * math.pi * frequency * t
    x = np.zeros(n, dtype=np.float64)

    if wave_type == "sine":
        x = np.sin(two_pi_f_t)
    elif wave_type == "square":
        # 4/pi * (sin(wt) + sin(3wt)/3 + sin(5wt)/5 + ...)
        for k in range(1, int((SR / 2.0 - 1.0) / frequency) + 1, 2):
            x += np.sin(k * two_pi_f_t) / k
        x *= 4.0 / math.pi
    elif wave_type == "triangle":
        # 8/pi^2 * (sin(wt) - sin(3wt)/9 + sin(5wt)/25 - ...)
        for k in range(1, int((SR / 2.0 - 1.0) / frequency) + 1, 2):
            sign = 1.0 if ((k - 1) // 2) % 2 == 0 else -1.0
            x += sign * np.sin(k * two_pi_f_t) / (k * k)
        x *= 8.0 / (math.pi ** 2)
    elif wave_type == "saw":
        # 2/pi * (sin(wt) - sin(2wt)/2 + sin(3wt)/3 - ...)
        for k in range(1, int((SR / 2.0 - 1.0) / frequency) + 1):
            sign = 1.0 if k % 2 == 1 else -1.0
            x += sign * np.sin(k * two_pi_f_t) / k
        x *= 2.0 / math.pi
    else:
        raise ValueError(f"未知波形：{wave_type}")

    fade_n = int(round(fade_seconds * SR))
    x *= _fade(n, fade_n, fade_n)
    return _normalize_peak(x, amplitude)


def _varlen(value: int) -> bytes:
    buf = [value & 0x7F]
    value >>= 7
    while value:
        buf.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(buf))


def make_one_note_midi(path: Path, program: int, midi_note: int,
                       seconds: float = NOTE_SECONDS,
                       velocity: int = GM_VELOCITY) -> None:
    """写一个只含单个音的 SMF（120 bpm，480 PPQ）。"""
    ticks = int(round(seconds * 1_000_000.0 / TEMPO_US * PPQ))
    events: list[tuple[int, bytes]] = [
        (0, b"\xff\x51\x03" + struct.pack(">I", TEMPO_US)[1:]),
        (0, bytes([0xC0, program])),
        (0, bytes([0xB0, 7, 100])),    # channel volume
        (0, bytes([0xB0, 10, 64])),    # pan center
        (0, bytes([0x90, midi_note, velocity])),
        (ticks, bytes([0x80, midi_note, 0])),
    ]
    events.sort(key=lambda item: item[0])
    track = bytearray()
    last = 0
    for tick, raw in events:
        track += _varlen(tick - last) + raw
        last = tick
    track += b"\x00\xff\x2f\x00"
    midi = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, PPQ)
    path.write_bytes(header + midi)


def render_gm_note(fluidsynth: Path, soundfont: Path, program: int, midi_note: int,
                   tag: str, tmp_dir: Path, seconds: float = NOTE_SECONDS,
                   velocity: int = GM_VELOCITY,
                   fade_in_seconds: float = GM_FADE_IN_SECONDS,
                   fade_out_seconds: float = GM_FADE_OUT_SECONDS) -> np.ndarray:
    """用 FluidSynth 离线渲染一个指定长度的 GM 音符，返回归一化后的单声道波形。"""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    midi_path = tmp_dir / f"{tag}.mid"
    wav_path = tmp_dir / f"{tag}.wav"
    make_one_note_midi(midi_path, program, midi_note, seconds=seconds, velocity=velocity)
    cmd = [
        str(fluidsynth), "-ni", "-g", "0.7", "-r", str(SR),
        "-R", "0", "-C", "0", "-F", str(wav_path), str(soundfont), str(midi_path),
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FluidSynth 渲染失败（{tag}）：rc={proc.returncode}\n"
            + proc.stderr.decode("utf-8", errors="replace")[-1500:]
        )

    from scipy.io import wavfile
    sr, data = wavfile.read(wav_path)
    if sr != SR:
        raise RuntimeError(f"FluidSynth 输出采样率 {sr}，应为 {SR}")
    y = np.asarray(data, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)
    n = int(round(seconds * SR))
    if y.size < n:
        y = np.pad(y, (0, n - y.size))
    y = y[:n]

    y *= _fade(n, int(round(fade_in_seconds * SR)), int(round(fade_out_seconds * SR)))
    return _normalize_peak(y)


def assemble_scale(notes: list[np.ndarray]) -> np.ndarray:
    """插入首尾静音和音间静音，得到 39.5 s 的音阶。"""
    if len(notes) != 26:
        raise ValueError(f"需要 26 个音，实际 {len(notes)}")
    lead = np.zeros(int(round(LEAD_SECONDS * SR)), dtype=np.float64)
    tail = np.zeros(int(round(TAIL_SECONDS * SR)), dtype=np.float64)
    gap = np.zeros(int(round(GAP_SECONDS * SR)), dtype=np.float64)
    parts: list[np.ndarray] = [lead]
    for index, note in enumerate(notes):
        parts.append(note)
        if index != len(notes) - 1:
            parts.append(gap)
    parts.append(tail)
    return np.concatenate(parts)


def generate_source(spec: dict, output_dir: Path, fluidsynth: Path | None,
                    soundfont: Path | None, tmp_dir: Path) -> Generated:
    notes: list[np.ndarray] = []
    for index, (_, frequency) in enumerate(NOTES):
        if spec["wave"] == "gm":
            if fluidsynth is None or soundfont is None:
                raise RuntimeError("生成钢琴/吉他需要 --fluidsynth 与 --soundfont")
            notes.append(render_gm_note(
                fluidsynth, soundfont, int(spec["program"]), MIDI_B3 + index,
                f'{spec["key"]}_{NOTES[index][0]}', tmp_dir,
            ))
        else:
            notes.append(_bandlimited(spec["wave"], float(frequency)))
    scale = assemble_scale(notes)
    out_path = output_dir / spec["folder"] / spec["filename"]
    write_pcm16(out_path, scale, SR)
    return Generated(spec=spec, path=out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成同源/跨音源 26 音音阶实验音频")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "test" / "音源",
                        help="输出根目录（默认 test/音源）")
    parser.add_argument("--fluidsynth", type=Path,
                        default=None, help="FluidSynth 可执行文件（仅钢琴/吉他需要）")
    parser.add_argument("--soundfont", type=Path,
                        default=Path(r"C:\Windows\System32\drivers\gm.dls"),
                        help="GM 音色库文件（默认 Windows 自带 gm.dls）")
    parser.add_argument("--tmp-dir", type=Path, default=ROOT / ".scratch_gm" / "render",
                        help="GM 临时文件目录")
    parser.add_argument("--only", nargs="*", default=None,
                        help="只生成指定 key（sine/square/triangle/saw/piano/guitar）")
    args = parser.parse_args(argv)

    output_dir = args.output_dir.resolve()
    fluidsynth = args.fluidsynth.resolve() if args.fluidsynth else None
    if fluidsynth is None:
        # 兼容本仓库实验时放在 .scratch_gm 下的 Fluidsynth 便携版
        candidates = sorted((ROOT / ".scratch_gm").glob("**/fluidsynth.exe"))
        if candidates:
            fluidsynth = candidates[0]
    soundfont = args.soundfont.resolve() if args.soundfont else None
    if fluidsynth is not None and not fluidsynth.is_file():
        raise FileNotFoundError(f"找不到 FluidSynth：{fluidsynth}")

    generated: list[Generated] = []
    for spec in SOURCE_SPECS:
        if args.only and spec["key"] not in args.only:
            continue
        item = generate_source(spec, output_dir, fluidsynth, soundfont, args.tmp_dir.resolve())
        generated.append(item)
        print(f"[{spec['label']}] {item.path}")

    metadata = {
        "sr": SR,
        "range": [name for name, _ in NOTES],
        "frequencies_hz": [float(freq) for _, freq in NOTES],
        "note_seconds": NOTE_SECONDS,
        "gap_seconds": GAP_SECONDS,
        "lead_seconds": LEAD_SECONDS,
        "tail_seconds": TAIL_SECONDS,
        "total_seconds": LEAD_SECONDS + 26 * NOTE_SECONDS + 25 * GAP_SECONDS + TAIL_SECONDS,
        "amplitude_peak": AMPLITUDE,
        "format": "mono PCM16 WAV, 44100 Hz",
        "sources": [
            {key: value for key, value in spec.items() if key != "program"}
            for spec in SOURCE_SPECS
        ],
    }
    metadata_path = output_dir / "音源生成信息.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"元数据：{metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
