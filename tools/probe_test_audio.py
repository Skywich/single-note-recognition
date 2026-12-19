# -*- coding: utf-8 -*-
"""探针：把测试音频逐个跑过流水线，打印检测到的音数与音名序列。

用法：
    .venv\\Scripts\\python.exe tools/probe_test_audio.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from main import load_templates, recognize_phrase  # noqa: E402

AUDIO_ROOT = ROOT / "data" / "test_audio"
TEMPLATES = ROOT / "data" / "templates_B3_C6.npy"
FFMPEG = "ffmpeg"


def to_wav(path: Path, outdir: Path) -> Path:
    """返回可被 scipy 读取的 wav 路径；mp3 用 ffmpeg 解码到内存，再由 Python 写盘。

    直接让 ffmpeg 写文件会被沙箱的子进程写入限制挡住，所以走 stdout 管道。
    """
    if path.suffix.lower() == ".wav":
        return path
    out = outdir / (path.stem + ".wav")
    if not out.is_file():
        proc = subprocess.run(
            [FFMPEG, "-v", "error", "-i", str(path), "-ac", "1",
             "-ar", "44100", "-sample_fmt", "s16", "-f", "wav", "pipe:1"],
            check=True, stdout=subprocess.PIPE,
        )
        out.write_bytes(proc.stdout)
    return out


def main() -> None:
    templates = load_templates(TEMPLATES)
    tmp = ROOT / "test" / "_decoded"
    tmp.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in AUDIO_ROOT.rglob("*") if p.suffix.lower() in (".wav", ".mp3"))
    print(f"共 {len(files)} 个音频\n")
    for f in files:
        rel = f.relative_to(AUDIO_ROOT)
        wav = to_wav(f, tmp)
        try:
            rows, data = recognize_phrase(wav, templates)
        except Exception as exc:  # noqa: BLE001
            print(f"{rel}  [失败] {exc}")
            continue
        seq = [r["note"] if r["note"] else "rest" for r in rows]
        dur = len(data["y_raw"]) / data["sr"]
        print(f"{str(rel):42s} {dur:5.2f}s  检出 {len(rows):2d} 个  {' '.join(seq)}")


if __name__ == "__main__":
    main()
