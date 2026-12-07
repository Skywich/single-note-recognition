# -*- coding: utf-8 -*-
r"""信号与系统课程项目 —— 主程序：基于频域匹配滤波的钢琴单音 / 乐句识别。

处理链（严格对应《信号与系统课程项目计划 v1.0.6》§4、§5）：

    WAV ──► preprocess（板块1）──► segment_notes（板块2）
        ──► calc_goertzel_spectrum（板块3）──► match_filter_decision（板块4）
        ──► 音名 / MIDI / 频率 / 相关值

主程序只负责“按模块串起来 + 结果展示”，不重复实现任何算法；每个板块的实现在
`src/` 下各自的文件里：

    板块 1  preprocess.py              成员 1 / Skywich
    板块 2  segment_notes.py           成员 2 / banS
    板块 3  calc_goertzel_spectrum.py  成员 3 / 天启
    板块 4  match_filter_decision.py   成员 4 / saku
    板块 5  gui.py                     成员 5 / FeO（--gui 启动）

模板矩阵：默认读取 `data/templates_B3_C6.npy`（成员 5 生成、26×26、每行 L2 归一化）。
需要重新生成时运行 `python -m src.build_templates`（走组内 M1→M2→M3 流水线）。

运行（Windows，仓库根目录）：

    .venv\Scripts\python.exe -m src.main
    .venv\Scripts\python.exe -m src.main --wav data\test_audio.wav
    .venv\Scripts\python.exe -m src.main --templates data\templates_B3_C6.npy
    .venv\Scripts\python.exe -m src.main --gui
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np

# --- 让同目录的板块模块可以被平铺导入（兼容 python -m src.main 与 python src/main.py）---
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from calc_goertzel_spectrum import (  # noqa: E402
    NOTE_NAMES,
    TARGET_FREQS,
    calc_goertzel_spectrum,
)
from match_filter_decision import (  # noqa: E402
    match_filter_decision,
    match_filter_scores,
)
from preprocess import preprocess  # noqa: E402
from segment_notes import segment_notes_detailed  # noqa: E402

REPO_ROOT = SRC_DIR.parent
DATA_DIR = REPO_ROOT / "data"

DEFAULT_AUDIO = DATA_DIR / "test_audio.wav"
DEFAULT_TEMPLATES = DATA_DIR / "templates_B3_C6.npy"

#: B3 的 MIDI 编号（论文表 1：B3–C6 共 26 个音）
MIDI_B3 = 59
#: 计划 §4.2 建议的单音判决阈值
DEFAULT_MIN_SCORE = 0.35


def _silence_scipy_warnings() -> None:
    """屏蔽 scipy 对 WAV 里 bext/junk 附加块的提示（REAPER 导出的文件会有）。

    这类块不影响采样读取，属于噪声提示；真正的格式/数据问题仍会抛出异常。
    """
    try:
        from scipy.io.wavfile import WavFileWarning
    except Exception:  # pragma: no cover - scipy 缺失时无需处理
        return
    warnings.filterwarnings("ignore", category=WavFileWarning)


def load_templates(path: str | Path) -> np.ndarray:
    """读取并校验 (26, 26) 模板矩阵。

    - 形状必须为 (音数, 频率点数) = (26, 26)；
    - 每行应当是 L2 归一化模板（匹配滤波判决 r_ij ≤ 1 的前提）；
      若行范数与 1 的偏差在 1e-6 内则做一次防御性归一化，偏差更大则报错，
      避免拿未归一化的矩阵做判决。
    """
    template_path = Path(path)
    if not template_path.is_file():
        raise FileNotFoundError(
            f"找不到模板矩阵：{template_path}\n"
            "请先运行 `.venv\\Scripts\\python.exe -m src.build_templates` 生成。"
        )
    matrix = np.asarray(np.load(template_path), dtype=np.float64)
    expected = (len(NOTE_NAMES), len(TARGET_FREQS))
    if matrix.shape != expected:
        raise ValueError(f"模板矩阵形状应为 {expected}，实际为 {matrix.shape}")

    row_norms = np.linalg.norm(matrix, axis=1)
    if np.any(~np.isfinite(row_norms)) or np.any(row_norms <= 0.0):
        raise ValueError("模板矩阵中存在全零或非法行，请重新生成模板")
    if np.max(np.abs(row_norms - 1.0)) > 1e-6:
        raise ValueError(
            "模板矩阵每行必须 L2 归一化（当前行范数 "
            f"{row_norms.min():.6f} ~ {row_norms.max():.6f}）；"
            "请用 src/build_templates.py 重新生成"
        )
    return matrix / row_norms[:, None]


def recognize_phrase(
    audio_path: str | Path,
    templates: np.ndarray,
    *,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    min_score: float = DEFAULT_MIN_SCORE,
) -> tuple[list[dict], dict]:
    """整段音频识别：预处理 → 端点检测 → 逐音 Goertzel → 匹配滤波判决。

    返回
    ----
    (rows, data_dict) :
        rows 是按时间顺序的结果列表，每项包含起止时间、音名、MIDI、频率、
        最大相关值与全部 26 路相关值（低置信度时 note/midi 为 None）；
        data_dict 是模块 1 的上下文（GUI 画波形时要用）。
    """
    data_dict = preprocess(str(audio_path), frame_ms=frame_ms, hop_ms=hop_ms)
    sr = int(data_dict["sr"])
    segments = segment_notes_detailed(data_dict)

    rows: list[dict] = []
    for index, seg in enumerate(segments, start=1):
        note_signal = np.asarray(
            data_dict["y_raw"][seg.start:seg.end], dtype=np.float64
        ).reshape(-1)
        if note_signal.size == 0:
            continue

        # 计划伪代码：输入也要按峰值归一化（M3 内部再做 L2 归一化）
        peak = float(np.max(np.abs(note_signal)))
        if peak > 0.0:
            note_signal = note_signal / peak

        spectrum = calc_goertzel_spectrum(note_signal, sr, TARGET_FREQS)
        best_idx, max_corr = match_filter_decision(spectrum, templates)
        scores = match_filter_scores(spectrum, templates)

        confident = max_corr >= min_score
        rows.append({
            "index": index,
            "start": seg.start,
            "end": seg.end,
            "start_time": seg.start_time,
            "end_time": seg.end_time,
            "duration_ms": seg.duration_ms,
            "idx": int(best_idx) if confident else None,
            "note": NOTE_NAMES[best_idx] if confident else None,
            "midi": MIDI_B3 + int(best_idx) if confident else None,
            "freq_hz": float(TARGET_FREQS[best_idx]) if confident else None,
            "score": float(max_corr),
            "scores": scores,
        })
    return rows, data_dict


def _print_banner(args: argparse.Namespace, template_path: Path) -> None:
    print("=" * 78)
    print(" 基于频域匹配滤波的钢琴单音 / 乐句识别 —— 主程序")
    print(" preprocess(M1) → segment_notes(M2) → calc_goertzel_spectrum(M3) → "
          "match_filter_decision(M4)")
    print("=" * 78)
    print(f"音域：B3-C6，{len(NOTE_NAMES)} 个标准音（A4 = 440 Hz）  |  "
          f"帧长 {args.frame_ms:g} ms / 帧移 {args.hop_ms:g} ms  |  "
          f"判决阈值 {args.min_score:.2f}")
    print(f"模板矩阵：{template_path}")
    print()


def _print_results(rows: Sequence[dict], data_dict: dict) -> str:
    duration = len(data_dict["y_raw"]) / float(data_dict["sr"])
    print(f"输入音频：时长 {duration:.3f} s  |  sr = {data_dict['sr']} Hz  |  "
          f"检测到 {len(rows)} 个单音")
    print()
    header = (f"{'序号':>4}  {'起止/s':>15}  {'时长/ms':>7}  {'音名':<4}  "
              f"{'MIDI':>4}  {'频率/Hz':>8}  {'相关值':>7}")
    print(header)
    print("-" * 78)
    sequence: list[str] = []
    for row in rows:
        name = row["note"] if row["note"] is not None else "rest"
        sequence.append(name)
        midi = str(row["midi"]) if row["midi"] is not None else "--"
        freq = f"{row['freq_hz']:.2f}" if row["freq_hz"] is not None else "--"
        print(f"{row['index']:>4}  {row['start_time']:>6.3f}-{row['end_time']:<6.3f}  "
              f"{row['duration_ms']:>7.1f}  {name:<4}  {midi:>4}  {freq:>8}  "
              f"{row['score']:>7.3f}")
    print("-" * 78)
    text = " ".join(sequence)
    print(f"识别序列：{text}")
    print("=" * 78)
    return text


def _run_gui(audio_path: Path | None) -> int:
    import gui  # 板块 5：GUI 在需要时才导入（依赖 tkinter + matplotlib）

    gui.main()
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="钢琴单音 / 乐句识别主程序：四个板块串联 + GUI 入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例（仓库根目录）：\n"
            "  .venv\\Scripts\\python.exe -m src.main\n"
            "  .venv\\Scripts\\python.exe -m src.main --wav data\\test_audio.wav\n"
            "  .venv\\Scripts\\python.exe -m src.main --gui\n"
        ),
    )
    parser.add_argument("--wav", type=Path, default=DEFAULT_AUDIO,
                        help="待识别的 WAV（默认 data/test_audio.wav）")
    parser.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATES,
                        help="模板矩阵 .npy（默认 data/templates_B3_C6.npy）")
    parser.add_argument("--frame-ms", type=float, default=25.0, help="帧长 ms（默认 25）")
    parser.add_argument("--hop-ms", type=float, default=10.0, help="帧移 ms（默认 10）")
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE,
                        help=f"单音判决阈值（默认 {DEFAULT_MIN_SCORE}）")
    parser.add_argument("--gui", action="store_true", help="启动图形界面（板块 5）")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _silence_scipy_warnings()

    if args.frame_ms <= 0 or args.hop_ms <= 0:
        print("[错误] --frame-ms 与 --hop-ms 必须为正数", file=sys.stderr)
        return 2
    if args.frame_ms < args.hop_ms:
        print("[错误] 帧移不能大于帧长（--hop-ms <= --frame-ms）", file=sys.stderr)
        return 2

    if args.gui:
        return _run_gui(args.wav)

    if not args.wav.is_file():
        print(f"[错误] 找不到音频文件：{args.wav}", file=sys.stderr)
        return 2

    _print_banner(args, args.templates)
    try:
        templates = load_templates(args.templates)
        print(f"[1] 模板：{templates.shape[0]} 个标准音 × "
              f"{templates.shape[1]} 个频点，行范数 min/max = "
              f"{np.linalg.norm(templates, axis=1).min():.6f}/"
              f"{np.linalg.norm(templates, axis=1).max():.6f}")
        print()
        rows, data_dict = recognize_phrase(
            args.wav, templates,
            frame_ms=args.frame_ms, hop_ms=args.hop_ms, min_score=args.min_score,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    if not rows:
        print("[提示] 未检测到音符：请确认音频不是全静音，或检查录音电平与端点阈值。",
              file=sys.stderr)
        return 1

    _print_results(rows, data_dict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
