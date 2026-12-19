#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行“实际乐句（乐句midi.MID）”实验，结果追加到现有音源文件夹。

与上一轮音阶实验相同，调用项目主程序（preprocess → segment_notes → Goertzel →
match_filter_decision）和真实 Tk GUI。结果文件统一加“乐句_”前缀，保留原有
音阶实验文件不动；音源样本为 test/音源/<音源>/<key>_phrase.wav。

准确率口径：正确识别的音数 / MIDI 中的总音数（本乐句为 17）。

用法（仓库根目录）：
    .venv\\Scripts\\python.exe tools\\run_phrase_experiment.py
    .venv\\Scripts\\python.exe tools\\run_phrase_experiment.py --no-screenshots
    .venv\\Scripts\\python.exe tools\\run_phrase_experiment.py --only sine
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

from calc_goertzel_spectrum import NOTE_NAMES  # noqa: E402
from generate_experiment_audio import SOURCE_SPECS  # noqa: E402
from generate_phrase_audio import MIDI_PATH, PHRASE_METHODS, build_events  # noqa: E402
from main import load_templates, recognize_phrase  # noqa: E402
from run_experiment import (  # noqa: E402
    _top3,
    align_truth_to_rows,
    capture_gui_screenshot,
    fmt_number,
    run_cli,
    write_csv,
)

AUDIO_ROOT = ROOT / "test" / "音源"
RESULT_ROOT = ROOT / "test" / "结果"
TEMPLATE_PATH = ROOT / "data" / "templates_B3_C6.npy"
PREFIX = "乐句_"


def describe_missing(pairs: list[tuple[str, dict[str, Any] | None]],
                     events: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """列出漏检目标音，并说明哪些相邻音被合并。"""
    missing: list[str] = []
    details: list[str] = []
    for index, (truth, row) in enumerate(pairs):
        if row is not None:
            continue
        event = events[index]
        missing.append(truth)
        details.append(
            f"第 {index + 1} 音 {truth}（MIDI {event['start_s']:.3f}–{event['end_s']:.3f} s）未单独检出。"
        )
        if index + 1 < len(pairs):
            next_truth, next_row = pairs[index + 1]
            if next_row is not None and float(next_row.get("start_time", 9e9)) < event["end_s"]:
                details.append(
                    f"软件把该音与第 {index + 2} 音 {next_truth} 合并为一个 "
                    f"{next_row['start_time']:.3f}–{next_row['end_time']:.3f} s 的片段，"
                    f"合并片段被识别为 {next_row.get('note') or '未识别'}。"
                )
    return missing, details


def process_source(spec: dict, templates: np.ndarray, events: list[dict[str, Any]],
                   truth: list[str], take_screenshots: bool) -> dict[str, Any]:
    folder = spec["folder"]
    wav_path = AUDIO_ROOT / folder / f'{spec["key"]}_phrase.wav'
    result_dir = RESULT_ROOT / folder
    result_dir.mkdir(parents=True, exist_ok=True)

    rows, _ = recognize_phrase(wav_path, templates)
    cli_rc, cli_out, cli_err = run_cli(wav_path)
    (result_dir / f"{PREFIX}软件命令行输出.txt").write_text(
        cli_out + ("\n[stderr]\n" + cli_err if cli_err.strip() else ""),
        encoding="utf-8",
    )

    pairs, extras = align_truth_to_rows(truth, rows)
    correct = sum(1 for truth_note, row in pairs if row is not None and row.get("note") == truth_note)
    missing, missing_details = describe_missing(pairs, events)

    # 识别结果表（与上一轮音阶实验相同列，补充真值与是否正确）
    result_rows: list[list[Any]] = []
    for index, (truth_note, row) in enumerate(pairs, start=1):
        if row is None:
            result_rows.append([index, truth_note, "未识别", "", "", "", "否", ""])
            continue
        result_rows.append([
            index,
            truth_note,
            row.get("note") or "未识别",
            fmt_number(row.get("freq_hz"), 2),
            fmt_number(row.get("score"), 6),
            fmt_number(row.get("duration_ms", 0.0) / 1000.0, 3),
            "是" if row.get("note") == truth_note else "否",
            _top3(row),
        ])
    write_csv(
        result_dir / f"{PREFIX}识别结果.csv",
        ["序号", "标准音", "识别音符", "基频Hz", "相关度", "单音时长s", "是否正确", "前三候选"],
        result_rows,
    )

    # 完整相关度矩阵
    matrix_rows: list[list[Any]] = []
    for index, (truth_note, row) in enumerate(pairs, start=1):
        if row is None:
            matrix_rows.append([index, truth_note, "未识别"] + [""] * len(NOTE_NAMES))
            continue
        scores = [fmt_number(v, 8) for v in np.asarray(row.get("scores", []), dtype=np.float64)]
        matrix_rows.append([index, truth_note, row.get("note") or "未识别"] + scores)
    write_csv(
        result_dir / f"{PREFIX}相关度矩阵.csv",
        ["序号", "标准音", "识别音符"] + list(NOTE_NAMES),
        matrix_rows,
    )

    matched_scores = [float(row["score"]) for _, row in pairs if row is not None]
    score_min = min(matched_scores) if matched_scores else None
    score_mean = float(np.mean(matched_scores)) if matched_scores else None
    score_max = max(matched_scores) if matched_scores else None

    screenshot_path = result_dir / f"{PREFIX}软件运行截图.png"
    if take_screenshots:
        capture_gui_screenshot(
            wav_path, TEMPLATE_PATH, screenshot_path,
            expected_count=len(truth), tree_height=26, warn_on_mismatch=False,
        )
    screenshot_present = screenshot_path.is_file()

    accuracy = correct / len(truth)
    lines = [
        f"# 实际乐句：{spec['label']}：识别准确率",
        "",
        f"- 乐句 MIDI：`{MIDI_PATH.relative_to(ROOT).as_posix()}`（{len(truth)} 个音）",
        f"- 测试音频：`{wav_path.relative_to(ROOT).as_posix()}`",
        f"- 音源生成方式：{PHRASE_METHODS[spec['key']]}",
        f"- 模板：`{TEMPLATE_PATH.relative_to(ROOT).as_posix()}`（正弦波标准音模板，B3–C6，26 个标准音）",
        f"- 软件切分到的单音数：{len(rows)}",
        f"- 正确识别的单音数：{correct}",
        f"- **准确率 = {correct} / {len(truth)} = {accuracy * 100:.2f}%**",
        f"- 最大相关度范围：{fmt_number(score_min, 4)} ~ {fmt_number(score_max, 4)}，"
        f"平均 {fmt_number(score_mean, 4)}",
        "",
        "> 相关度为该单音 26 路匹配滤波相关值的最大值；模板每行已做 L2 归一化。",
        f"> 完整 17×26（17 个乐句音 × 26 个模板）相关度矩阵见本目录 `{PREFIX}相关度矩阵.csv`。",
        "",
        "## 逐音结果",
        "",
        "| 序号 | 标准音 | 识别结果 | 相关度 | 是否正确 |",
        "|---:|:---:|:---:|---:|:---:|",
    ]
    for index, (truth_note, row) in enumerate(pairs, start=1):
        if row is None:
            lines.append(f"| {index} | {truth_note} | 未识别 | — | 否 |")
        else:
            lines.append(
                f"| {index} | {truth_note} | {row.get('note') or '未识别'} | "
                f"{fmt_number(row.get('score'), 4)} | "
                f"{'是' if row.get('note') == truth_note else '否'} |"
            )
    if missing:
        lines += ["", "## 漏检说明", ""]
        lines.extend(f"- {detail}" for detail in missing_details)
    if extras:
        lines += ["", "## 额外切分片段", ""]
        for row in extras:
            lines.append(
                f"- 识别音符 {row.get('note') or '未识别'}，相关度 "
                f"{fmt_number(row.get('score'), 4)}，起止 "
                f"{row.get('start_time', 0):.3f}–{row.get('end_time', 0):.3f} s"
            )
    if screenshot_present:
        lines += ["", "## GUI 运行截图", "", f"![GUI 运行截图]({PREFIX}软件运行截图.png)"]
    (result_dir / f"{PREFIX}准确率.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"[{spec['label']}] 切分 {len(rows)} 段，正确 {correct}/{len(truth)} "
        f"({accuracy * 100:.2f}%)，漏检 {('、'.join(missing) if missing else '无')}"
    )
    return {
        "key": spec["key"],
        "folder": folder,
        "label": spec["label"],
        "filename": wav_path.name,
        "method": PHRASE_METHODS[spec["key"]],
        "detected": len(rows),
        "correct": correct,
        "total": len(truth),
        "accuracy": accuracy,
        "score_min": score_min,
        "score_mean": score_mean,
        "score_max": score_max,
        "cli_returncode": cli_rc,
        "screenshot": screenshot_present,
        "missing": missing,
        "missing_details": missing_details,
        "rows": result_rows,
        "extras": len(extras),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行实际乐句实验并保存结果")
    parser.add_argument("--no-screenshots", action="store_true", help="不运行 GUI 截图")
    parser.add_argument("--only", nargs="*", default=None,
                        help="只处理指定 key（sine/square/triangle/saw/piano/guitar）")
    args = parser.parse_args(argv)

    events, total_samples, sec_per_tick, division = build_events(MIDI_PATH)
    truth = [event["note"] for event in events]
    templates = load_templates(TEMPLATE_PATH)
    specs = [spec for spec in SOURCE_SPECS if not args.only or spec["key"] in args.only]
    results: list[dict[str, Any]] = []
    for spec in specs:
        results.append(process_source(spec, templates, events, truth, not args.no_screenshots))

    midi_seconds = total_samples / 44100.0
    missing_sets = {tuple(item["missing"]) for item in results}
    all_same_missing = len(missing_sets) == 1
    lines = [
        "# 实际乐句：同源 / 跨音源实验汇总",
        "",
        "## 实验设置",
        "",
        f"- 乐句标准：`{MIDI_PATH.relative_to(ROOT).as_posix()}`，"
        f"{len(truth)} 个音，120 BPM，总时长 {midi_seconds:.4f} s。",
        f"- 音高序列：{' '.join(truth)}。",
        "- 节奏：严格按 MIDI 各音的起止时间与间隔，**不加首尾静音**（按用户确认的设定）。",
        f"- 模板：`{TEMPLATE_PATH.relative_to(ROOT).as_posix()}`（由正弦波标准音生成，实验期间固定不变）。",
        "- 软件：`python -m src.main --wav <乐句WAV>`，预处理、端点检测、Goertzel 与匹配滤波均使用项目默认参数"
        "（帧长 25 ms、帧移 10 ms、判决阈值 0.35）。",
        "- 音源：同源正弦、方波、三角波、锯齿波、钢琴、吉他（沿用上一轮六个音源）。",
        "- 钢琴/吉他：Windows 自带 GM 音色库 `gm.dls` 采样，FluidSynth 2.6.4 离线渲染，使用 MIDI 原始力度；"
        "其余音源为 44.1 kHz 带限合成信号。",
        f"- 准确率 = 正确识别的音数 / MIDI 总音数 = 正确音数 / {len(truth)}。",
        "",
        "## 识别准确率",
        "",
        "| 类别 | 音源 | 测试音频 | 切分单音数 | 正确数 | 准确率 | 相关度范围 |",
        "|:---:|:---:|---|---:|---:|---:|---:|",
    ]
    for item in results:
        category = "同源" if item["key"] == "sine" else "跨音源"
        lines.append(
            f"| {category} | {item['label']} | `{('test/音源/' + item['folder'] + '/' + item['filename'])}` | "
            f"{item['detected']} | {item['correct']} | "
            f"**{item['correct']} / {item['total']} = {item['accuracy'] * 100:.2f}%** | "
            f"{fmt_number(item['score_min'], 4)} ~ {fmt_number(item['score_max'], 4)} |"
        )
    same_items = [item for item in results if item["key"] == "sine"]
    cross_items = [item for item in results if item["key"] != "sine"]
    if same_items and cross_items:
        same_correct = sum(item["correct"] for item in same_items)
        cross_correct = sum(item["correct"] for item in cross_items)
        same_total = sum(item["total"] for item in same_items)
        cross_total = sum(item["total"] for item in cross_items)
        total_correct = same_correct + cross_correct
        total = same_total + cross_total
        lines += [
            "",
            f"- 同源合计：{same_correct} / {same_total} = {same_correct / same_total * 100:.2f}%。",
            f"- 跨音源合计：{cross_correct} / {cross_total} = {cross_correct / cross_total * 100:.2f}%。",
            f"- 全部音源合计：{total_correct} / {total} = {total_correct / total * 100:.2f}%。",
        ]
    if all_same_missing and results and results[0]["missing"]:
        first_missing = results[0]["missing"][0]
        missing_index = truth.index(first_missing) + 1
        detected_count = results[0]["detected"]
        lines += [
            "",
            "## 漏检说明",
            "",
            f"{len(results)} 个音源均漏检第 {missing_index} 音 {first_missing}，"
            f"软件均只切分出 {detected_count} 个片段（每个音源 {results[0]['correct']} / {results[0]['total']} 正确）。"
            f"以下以“{results[0]['label']}”的切分结果为例：",
            "",
        ]
        lines.extend(f"- {detail}" for detail in results[0]["missing_details"])
        lines += [
            "",
            "> MIDI 中第 2 音 D4（0.750–0.901 s）与第 3 音 E4（1.000–1.365 s）之间只有 99 ms 间隔。"
            "端点检测以 25 ms 为一帧、10 ms 为帧移，并在片段前后各留 10/20 ms 余量；"
            "经过帧重叠和前后余量后，两个检测区间之间的间隔小于 50 ms 的合并门限，"
            "于是被合并成一个片段。合并片段被识别为 E4，因此 D4 没有单独输出。"
            "这是软件对本次严格按 MIDI 节奏输入的默认行为，不是音源生成错误；"
            "若要让两个音都单独检出，需要调整端点检测参数或改变乐句的时间间隔。",
        ]
    lines += [
        "",
        "## 保存位置",
        "",
        f"乐句结果均以 `{PREFIX}` 为前缀追加到原 `test/结果/<音源>/` 文件夹中，上一轮音阶结果保持不变：",
        "",
        f"- `{PREFIX}软件运行截图.png`：软件 GUI 真实运行后的截图（含输入波形与识别结果表）；",
        f"- `{PREFIX}识别结果.csv`：每个 MIDI 音的目标音、识别结果、最大相关度、是否正确、前三候选；",
        f"- `{PREFIX}相关度矩阵.csv`：17 个乐句音对 26 个模板的完整相关值（17×26）；",
        f"- `{PREFIX}准确率.md`：该音源的准确率与逐音结果；",
        f"- `{PREFIX}软件命令行输出.txt`：主程序完整命令行输出。",
        "",
        f"乐句样本位于 `test/音源/<音源>/*_phrase.wav`，生成参数见 "
        f"`test/音源/乐句生成信息.json`。",
    ]
    summary_path = RESULT_ROOT / "乐句实验汇总.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    (RESULT_ROOT / "乐句实验数据.json").write_text(
        json.dumps({"results": results, "phrase": truth, "midi": str(MIDI_PATH.relative_to(ROOT).as_posix())},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n汇总：{summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
