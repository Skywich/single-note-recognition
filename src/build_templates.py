#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 26 个标准音 WAV 处理成 26x26 的 L2 归一化模板矩阵（组内流水线版）。

组长合并说明：本脚本原先是成员 5（FeO）写的独立实现，用 soundfile 读音频、
并内置一份本地 Goertzel。合并进 main 后改为直接调用组内三个板块，保证
“模板”和“待测信号”走完全相同的处理链（计划书 §4.1 的离线模板流程）：

    标准音 WAV ──► preprocess（M1）──► segment_notes（M2）
               ──► calc_goertzel_spectrum（M3）──► 模板矩阵 S (26x26)

接口与输出保持不变：
    data/templates_B3_C6.npy                 模板矩阵（供 M4 / GUI 直接 np.load）
    data/templates_B3_C6.csv                 可读版本（报告/检查用）
    data/templates_B3_C6_metadata.json       行序、频率、生成方式等元数据

用法（在仓库根目录）：
    .venv\\Scripts\\python.exe -m src.build_templates
    .venv\\Scripts\\python.exe -m src.build_templates --input-dir data/standard_notes
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

# 允许 `python src/build_templates.py` 直接运行（脚本目录进 sys.path）
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from calc_goertzel_spectrum import (  # noqa: E402
    NOTE_NAMES,
    TARGET_FREQS,
    calc_goertzel_spectrum,
)
from preprocess import preprocess  # noqa: E402
from segment_notes import segment_notes  # noqa: E402

REPO_ROOT = SRC_DIR.parent
DATA_DIR = REPO_ROOT / "data"


def build_one_template(wav_path: Path, frame_ms: float = 25.0,
                       hop_ms: float = 10.0) -> np.ndarray:
    """一个标准音 WAV → 一条 L2 归一化模板向量。"""
    data_dict = preprocess(str(wav_path), frame_ms=frame_ms, hop_ms=hop_ms)
    notes = segment_notes(data_dict)
    if not notes:
        raise ValueError(f"标准音 {wav_path.name} 中没有检测到音符，请检查录音/静音段")
    # 单个标准音文件正常只有一段；若有毛刺取最长的一段
    note = max(notes, key=len)
    spectrum = np.asarray(
        calc_goertzel_spectrum(note, data_dict["sr"], TARGET_FREQS), dtype=np.float64
    ).reshape(-1)
    if spectrum.size != len(NOTE_NAMES):
        raise ValueError(
            f"{wav_path.name} 的 Goertzel 输出长度为 {spectrum.size}，应为 {len(NOTE_NAMES)}"
        )
    norm = float(np.linalg.norm(spectrum))
    if norm <= 1e-12:
        raise ValueError(f"{wav_path.name} 的频谱能量为 0，无法归一化")
    return spectrum / norm


def main() -> None:
    parser = argparse.ArgumentParser(
        description="用组内流水线（M1 预处理 → M2 切分 → M3 Goertzel）生成 B3-C6 模板矩阵"
    )
    parser.add_argument("--input-dir", default=str(DATA_DIR / "standard_notes"),
                        help="26 个标准音 WAV 所在目录（默认 data/standard_notes）")
    parser.add_argument("--output-dir", default=str(DATA_DIR),
                        help="模板矩阵输出目录（默认 data/）")
    parser.add_argument("--frame-ms", type=float, default=25.0, help="帧长 ms（默认 25）")
    parser.add_argument("--hop-ms", type=float, default=10.0, help="帧移 ms（默认 10）")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"标准音目录不存在：{input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[np.ndarray] = []
    for index, name in enumerate(NOTE_NAMES):
        wav_path = input_dir / f"{name}.wav"
        if not wav_path.is_file():
            raise FileNotFoundError(f"缺少标准音文件：{wav_path}")
        spectrum = build_one_template(wav_path, args.frame_ms, args.hop_ms)
        rows.append(spectrum)
        print(f"[{index + 1:02d}/26] {name:4s} -> ||S|| = {np.linalg.norm(spectrum):.6f}")

    matrix = np.vstack(rows)
    if matrix.shape != (len(NOTE_NAMES), len(TARGET_FREQS)):
        raise RuntimeError(f"模板矩阵形状错误：{matrix.shape}")

    npy_path = output_dir / "templates_B3_C6.npy"
    csv_path = output_dir / "templates_B3_C6.csv"
    metadata_path = output_dir / "templates_B3_C6_metadata.json"
    np.save(npy_path, matrix)

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["template_note"] + list(NOTE_NAMES))
        for name, row in zip(NOTE_NAMES, matrix):
            writer.writerow([name] + [f"{value:.10f}" for value in row])

    metadata = {
        "range": "B3-C6",
        "note_count": len(NOTE_NAMES),
        "matrix_shape": list(matrix.shape),
        "row_order": list(NOTE_NAMES),
        "column_order": list(NOTE_NAMES),
        "frequencies_hz": {
            name: float(freq) for name, freq in zip(NOTE_NAMES, TARGET_FREQS)
        },
        "row_l2_norms": [float(v) for v in np.linalg.norm(matrix, axis=1)],
        "builder": "src/build_templates.py: preprocess(M1) -> segment_notes(M2) -> "
                   "calc_goertzel_spectrum(M3)",
        "window": "Hamming（在 M3 calc_goertzel_spectrum 内部加窗）",
        "standard_notes_dir": str(input_dir),
        "note": "合成标准正弦音，不是真实钢琴录音；换真实录音后重新运行本脚本即可。",
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n模板矩阵已生成：")
    print(f"  NPY : {npy_path}")
    print(f"  CSV : {csv_path}")
    print(f"  JSON: {metadata_path}")
    print(f"  Shape: {matrix.shape}; "
          f"row L2 norms {np.linalg.norm(matrix, axis=1).min():.6f} - "
          f"{np.linalg.norm(matrix, axis=1).max():.6f}")


if __name__ == "__main__":
    main()
