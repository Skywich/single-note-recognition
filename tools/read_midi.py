# -*- coding: utf-8 -*-
"""读取 SMF(.mid) 的标注音高序列（仅用标准库）。

用法：
    .venv\\Scripts\\python.exe tools/read_midi.py data/test_audio/song/1.mid
"""
from __future__ import annotations

import sys
from pathlib import Path

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def _vlq(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    while True:
        b = data[pos]
        pos += 1
        value = (value << 7) | (b & 0x7F)
        if not (b & 0x80):
            return value, pos


def parse(path: str | Path, with_velocity: bool = False):
    data = Path(path).read_bytes()
    assert data[:4] == b"MThd", "不是标准 MIDI 文件"
    n_tracks = int.from_bytes(data[10:12], "big")
    division = int.from_bytes(data[12:14], "big")
    pos = 14
    notes = []          # (start_tick, end_tick, midi)
    tempo = 500000      # 默认 120 BPM
    open_notes = {}
    for _ in range(n_tracks):
        assert data[pos:pos + 4] == b"MTrk"
        length = int.from_bytes(data[pos + 4:pos + 8], "big")
        pos += 8
        end = pos + length
        tick = 0
        status = None
        while pos < end:
            delta, pos = _vlq(data, pos)
            tick += delta
            b = data[pos]
            if b & 0x80:
                status = b
                pos += 1
            if status == 0xFF or (b & 0xF0) == 0xF0:
                meta = data[pos]
                pos += 1
                ln, pos = _vlq(data, pos)
                payload = data[pos:pos + ln]
                pos += ln
                if meta == 0x51 and ln == 3:
                    tempo = int.from_bytes(payload, "big")
                continue
            kind = status & 0xF0
            ch = status & 0x0F
            if kind in (0xC0, 0xD0):
                pos += 1
                continue
            note = data[pos]
            vel = data[pos + 1]
            pos += 2
            if kind == 0x90 and vel > 0:
                open_notes[(ch, note)] = (tick, vel)
            elif kind == 0x80 or (kind == 0x90 and vel == 0):
                st = open_notes.pop((ch, note), None)
                if st is not None:
                    start_tick, start_velocity = st
                    if with_velocity:
                        notes.append((start_tick, tick, note, start_velocity))
                    else:
                        notes.append((start_tick, tick, note))
        pos = end
    notes.sort()
    sec_per_tick = tempo / 1_000_000 / division
    return notes, sec_per_tick, division


def main() -> None:
    for p in sys.argv[1:]:
        notes, spt, division = parse(p)
        print(f"=== {Path(p).name}  共 {len(notes)} 个音, division={division}, "
              f"1 tick={spt*1000:.2f} ms ===")
        seq = [note_name(m) for _, _, m in notes]
        print("  序列:", " ".join(seq))
        print("  时值(ms):", [round((e - s) * spt * 1000) for s, e, _ in notes])


if __name__ == "__main__":
    main()
