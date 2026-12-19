#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""根据 test/乐句midi.MID 生成六个音源的实际乐句样本。

音高与节奏均取自 MIDI：
    - MIDI 17 个音，120 BPM，按原始起止时间与间隔，不加首尾静音；
    - 样本总时长约 7.615 s（44.1 kHz 单声道 PCM16）；
    - 同源正弦、方波、三角波、锯齿波：带限合成；
    - 钢琴、吉他：Windows GM gm.dls 采样 + FluidSynth 离线渲染（使用 MIDI 原始力度）。

输出（每个音源一个文件，追加到原音阶样本旁）：
    test/音源/同源/sine_phrase.wav
    test/音源/方波/square_phrase.wav
    ...

用法（仓库根目录）：
    .venv\\Scripts\\python.exe tools\\generate_phrase_audio.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"
for p in (SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from generate_experiment_audio import (  # noqa: E402
    AMPLITUDE,
    SR,
    SOURCE_SPECS,
    _bandlimited,
    render_gm_note,
    write_pcm16,
)
from read_midi import note_name, parse  # noqa: E402

MIDI_PATH = ROOT / "test" / "乐句midi.MID"
OUTPUT_DIR = ROOT / "test" / "音源"
PHRASE_SYNTH_FADE_SECONDS = 0.010
PHRASE_GM_FADE_IN_SECONDS = 0.005
PHRASE_GM_FADE_OUT_SECONDS = 0.010

PHRASE_METHODS = {
    "sine": "正弦波振荡器，音高按 MIDI 标准（A4=440 Hz），节奏严格取自 MIDI",
    "square": "带限 Fourier 级数（只取低于 Nyquist 的奇次谐波），音高/节奏取自 MIDI",
    "triangle": "带限 Fourier 级数（只取低于 Nyquist 的奇次谐波），音高/节奏取自 MIDI",
    "saw": "带限 Fourier 级数（取低于 Nyquist 的全部谐波），音高/节奏取自 MIDI",
    "piano": "Windows GM gm.dls 钢琴采样（GM program 0，使用 MIDI 力度，FluidSynth 离线渲染）",
    "guitar": "Windows GM gm.dls 钢弦吉他采样（GM program 25，使用 MIDI 力度，FluidSynth 离线渲染）",
}


def midi_to_frequency(midi_note: int) -> float:
    return 440.0 * 2.0 ** ((float(midi_note) - 69.0) / 12.0)


def build_events(midi_path: Path) -> tuple[list[dict[str, Any]], int, float, int]:
    """读取 MIDI，转换为采样点级的音高/起止时间。"""
    notes, sec_per_tick, division = parse(midi_path, with_velocity=True)
    if not notes:
        raise ValueError(f"MIDI 中没有音符：{midi_path}")

    events: list[dict[str, Any]] = []
    for index, (start_tick, end_tick, midi_note, velocity) in enumerate(notes, start=1):
        start_sample = int(round(start_tick * sec_per_tick * SR))
        end_sample = int(round(end_tick * sec_per_tick * SR))
        if end_sample <= start_sample:
            raise ValueError(f"第 {index} 个音时值非法")
        events.append({
            "index": index,
            "note": note_name(midi_note),
            "midi": int(midi_note),
            "velocity": int(velocity),
            "start_tick": int(start_tick),
            "end_tick": int(end_tick),
            "start_sample": start_sample,
            "end_sample": end_sample,
            "start_s": start_sample / SR,
            "end_s": end_sample / SR,
            "duration_ms": (end_sample - start_sample) * 1000.0 / SR,
        })

    # 不添加首尾静音：数组长度就到最后一个音的结束位置。
    total_samples = max(event["end_sample"] for event in events)
    return events, total_samples, sec_per_tick, division


def generate_source(spec: dict, events: list[dict[str, Any]], total_samples: int,
                    output_dir: Path, fluidsynth: Path | None,
                    soundfont: Path | None, tmp_dir: Path) -> Path:
    phrase = np.zeros(total_samples, dtype=np.float64)
    for event in events:
        duration = (event["end_sample"] - event["start_sample"]) / float(SR)
        if spec["wave"] == "gm":
            if fluidsynth is None or soundfont is None:
                raise RuntimeError("生成钢琴/吉他乐句需要 FluidSynth 与 GM 音色库")
            note = render_gm_note(
                fluidsynth, soundfont, int(spec["program"]), int(event["midi"]),
                f'{spec["key"]}_phrase_{event["index"]:02d}', tmp_dir,
                seconds=duration, velocity=int(event["velocity"]),
                fade_in_seconds=PHRASE_GM_FADE_IN_SECONDS,
                fade_out_seconds=PHRASE_GM_FADE_OUT_SECONDS,
            )
        else:
            note = _bandlimited(
                spec["wave"], midi_to_frequency(int(event["midi"])),
                seconds=duration, fade_seconds=PHRASE_SYNTH_FADE_SECONDS,
                amplitude=AMPLITUDE,
            )

        start = int(event["start_sample"])
        end = min(start + note.size, total_samples)
        phrase[start:end] += note[:end - start]

    out_path = output_dir / spec["folder"] / f'{spec["key"]}_phrase.wav'
    write_pcm16(out_path, phrase, SR)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按 乐句midi.MID 生成六个音源的实际乐句样本")
    parser.add_argument("--midi", type=Path, default=MIDI_PATH,
                        help="乐句 MIDI（默认 test/乐句midi.MID）")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="输出根目录（默认 test/音源）")
    parser.add_argument("--fluidsynth", type=Path, default=None,
                        help="FluidSynth 可执行文件（仅钢琴/吉他需要；默认自动查找 .scratch_gm）")
    parser.add_argument("--soundfont", type=Path,
                        default=Path(r"C:\Windows\System32\drivers\gm.dls"),
                        help="GM 音色库文件（默认 Windows 自带 gm.dls）")
    parser.add_argument("--tmp-dir", type=Path, default=ROOT / ".scratch_gm" / "render",
                        help="GM 临时文件目录")
    parser.add_argument("--only", nargs="*", default=None,
                        help="只生成指定 key（sine/square/triangle/saw/piano/guitar）")
    args = parser.parse_args(argv)

    midi_path = args.midi.resolve()
    output_dir = args.output_dir.resolve()
    events, total_samples, sec_per_tick, division = build_events(midi_path)

    fluidsynth = args.fluidsynth.resolve() if args.fluidsynth else None
    if fluidsynth is None:
        candidates = sorted((ROOT / ".scratch_gm").glob("**/fluidsynth.exe"))
        if candidates:
            fluidsynth = candidates[0]
    soundfont = args.soundfont.resolve() if args.soundfont else None
    if fluidsynth is not None and not fluidsynth.is_file():
        raise FileNotFoundError(f"找不到 FluidSynth：{fluidsynth}")

    generated: list[dict[str, Any]] = []
    for spec in SOURCE_SPECS:
        if args.only and spec["key"] not in args.only:
            continue
        out_path = generate_source(
            spec, events, total_samples, output_dir, fluidsynth, soundfont,
            args.tmp_dir.resolve(),
        )
        generated.append({
            "key": spec["key"],
            "folder": spec["folder"],
            "label": spec["label"],
            "filename": out_path.name,
            "method": PHRASE_METHODS[spec["key"]],
        })
        print(f"[{spec['label']}] {out_path}")

    notes_json = [
        {
            key: event[key] for key in (
                "index", "note", "midi", "velocity", "start_tick", "end_tick",
                "start_sample", "end_sample", "start_s", "end_s", "duration_ms",
            )
        }
        for event in events
    ]
    metadata = {
        "midi": str(midi_path.relative_to(ROOT).as_posix()),
        "sr": SR,
        "division": division,
        "sec_per_tick": sec_per_tick,
        "bpm": 60.0 / (sec_per_tick * division),
        "note_count": len(events),
        "total_seconds": total_samples / SR,
        "total_samples": total_samples,
        "lead_seconds": 0.0,
        "tail_seconds": 0.0,
        "format": "mono PCM16 WAV, 44100 Hz",
        "amplitude_peak": AMPLITUDE,
        "synthetic_fade_seconds": PHRASE_SYNTH_FADE_SECONDS,
        "gm_fade_in_seconds": PHRASE_GM_FADE_IN_SECONDS,
        "gm_fade_out_seconds": PHRASE_GM_FADE_OUT_SECONDS,
        "sources": generated,
        "notes": notes_json,
    }
    metadata_path = output_dir / "乐句生成信息.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"元数据：{metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
