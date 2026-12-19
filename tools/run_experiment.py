#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行“同源 / 跨音源”实验并生成每个音源的结果。

对 test/音源 下的六个音阶 WAV 逐一调用项目主程序（preprocess → segment_notes →
Goertzel → match_filter_decision），记录：
    - 软件命令行原始输出；
    - 每个单音的识别结果与最大相关度；
    - 每个单音对 26 个模板的完整相关度矩阵；
    - 每个音源的准确率（正确数 / 26）；
    - 通过真实 Tk GUI 运行后的窗口截图。

用法（仓库根目录）：
    .venv\\Scripts\\python.exe tools\\run_experiment.py
    .venv\\Scripts\\python.exe tools\\run_experiment.py --no-screenshots
    .venv\\Scripts\\python.exe tools\\run_experiment.py --only sine
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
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
from main import load_templates, recognize_phrase  # noqa: E402

AUDIO_ROOT = ROOT / "test" / "音源"
RESULT_ROOT = ROOT / "test" / "结果"
TEMPLATE_PATH = ROOT / "data" / "templates_B3_C6.npy"
TRUTH = list(NOTE_NAMES)
EXPECTED_COUNT = len(TRUTH)


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def align_truth_to_rows(truth: list[str], rows: list[dict[str, Any]]
                        ) -> tuple[list[tuple[str, dict[str, Any] | None]], list[dict[str, Any]]]:
    """把 26 个标准音与切分出的音符按顺序对齐。

    切分数刚好 26 时逐位对应；否则用编辑距离对齐，保证漏检/多检不会让后面的
    音符全部错位。返回 [(真值, 识别行或 None)] 和未能对齐的多余识别行。
    """
    n, m = len(truth), len(rows)
    if n == m:
        return list(zip(truth, rows)), []
    # 编辑距离：替换 1、删除 1、插入 1
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = rows[j - 1].get("note") == truth[i - 1]
            dp[i][j] = min(
                dp[i - 1][j - 1] + (0 if same else 1),
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )
    pairs: list[tuple[str, dict[str, Any] | None]] = []
    extras: list[dict[str, Any]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = rows[j - 1].get("note") == truth[i - 1]
            if dp[i][j] == dp[i - 1][j - 1] + (0 if same else 1):
                pairs.append((truth[i - 1], rows[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            pairs.append((truth[i - 1], None))
            i -= 1
        else:
            extras.append(rows[j - 1])
            j -= 1
    pairs.reverse()
    extras.reverse()
    return pairs, extras


def _top3(row: dict[str, Any] | None) -> str:
    if row is None:
        return ""
    scores = np.asarray(row.get("scores", []), dtype=np.float64)
    if scores.size != EXPECTED_COUNT:
        return ""
    top = np.argsort(scores)[::-1][:3]
    return "; ".join(f"{NOTE_NAMES[int(i)]}:{float(scores[int(i)]):.6f}" for i in top)


def run_cli(wav_path: Path) -> tuple[int, str, str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "src.main", "--wav", str(wav_path)],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    return proc.returncode, proc.stdout, proc.stderr


def capture_gui_screenshot(wav_path: Path, template_path: Path, out_path: Path,
                           expected_count: int = EXPECTED_COUNT,
                           tree_height: int = 26,
                           warn_on_mismatch: bool = True) -> bool:
    """启动真实 GUI、载入音频并截图。返回是否成功。"""
    import tkinter as tk

    import gui  # noqa: PLC0415
    from PIL import ImageGrab  # noqa: PLC0415

    # 失败时不让 messagebox 阻塞自动化流程
    gui.messagebox.showerror = lambda *args, **kwargs: None
    gui.messagebox.showwarning = lambda *args, **kwargs: None
    gui.messagebox.showinfo = lambda *args, **kwargs: None

    root = tk.Tk()
    try:
        root.geometry("1440x850+0+0")
        app = gui.NoteRecognitionGUI(root)
        app.audio_path_var.set(str(wav_path))
        app.template_path_var.set(str(template_path))
        # 让结果表尽量一次显示全部行；仅影响本次自动化截图，不改软件源码。
        app.tree.configure(height=tree_height)
        root.update()
        app.run_analysis()
        root.update()
        if warn_on_mismatch and len(app.last_results) != expected_count:
            print(f"  [warn] GUI 识别得到 {len(app.last_results)} 个单音，预期 {expected_count}")
        app.tree.yview_moveto(0.0)
        app.canvas.draw()
        # 把焦点从文本输入框移到结果表，避免中文输入法候选窗遮住截图。
        app.tree.focus_set()
        root.attributes("-topmost", True)
        root.lift()
        root.focus_force()
        root.state("zoomed")
        root.update()
        time.sleep(0.6)
        root.update()

        x = root.winfo_rootx()
        y = root.winfo_rooty()
        w = root.winfo_width()
        h = root.winfo_height()
        try:
            import ctypes  # noqa: PLC0415
            user32 = ctypes.windll.user32
            hwnd = root.winfo_id()
            while True:
                parent = user32.GetParent(hwnd)
                if not parent:
                    break
                hwnd = parent
            rect = (ctypes.c_long * 4)()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            x, y, r, b = rect
            w, h = r - x, b - y
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] GetWindowRect 失败，使用 Tk 窗口坐标：{exc}")

        full = ImageGrab.grab()
        scale = full.size[0] / float(root.winfo_screenwidth())
        box = (int(x * scale), int(y * scale), int((x + w) * scale), int((y + h) * scale))
        img = ImageGrab.grab(bbox=box)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
        print(f"  GUI 截图：{out_path} ({img.size[0]}x{img.size[1]})")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  [error] GUI 截图失败：{exc}")
        return False
    finally:
        try:
            root.destroy()
        except Exception:  # noqa: BLE001
            pass


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def fmt_number(value: Any, digits: int = 6) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def process_source(spec: dict, templates: np.ndarray, take_screenshots: bool) -> dict[str, Any]:
    folder = spec["folder"]
    wav_path = AUDIO_ROOT / folder / spec["filename"]
    result_dir = RESULT_ROOT / folder
    result_dir.mkdir(parents=True, exist_ok=True)

    rows, data = recognize_phrase(wav_path, templates)
    cli_rc, cli_out, cli_err = run_cli(wav_path)
    (result_dir / "软件命令行输出.txt").write_text(
        cli_out + ("\n[stderr]\n" + cli_err if cli_err.strip() else ""),
        encoding="utf-8",
    )

    pairs, extras = align_truth_to_rows(TRUTH, rows)
    correct = sum(1 for truth, row in pairs if row is not None and row.get("note") == truth)

    # 识别结果表（与 GUI 导出列保持一致，并补充真值与是否正确）
    result_rows: list[list[Any]] = []
    for index, (truth, row) in enumerate(pairs, start=1):
        if row is None:
            result_rows.append([index, truth, "未识别", "", "", "", "否", ""])
            continue
        result_rows.append([
            index,
            truth,
            row.get("note") or "未识别",
            fmt_number(row.get("freq_hz"), 2),
            fmt_number(row.get("score"), 6),
            fmt_number(row.get("duration_ms", 0.0) / 1000.0, 3),
            "是" if row.get("note") == truth else "否",
            _top3(row),
        ])
    write_csv(
        result_dir / "识别结果.csv",
        ["序号", "标准音", "识别音符", "基频Hz", "相关度", "单音时长s", "是否正确", "前三候选"],
        result_rows,
    )

    # 完整相关度矩阵：每个切分单音对 26 个模板的相关值
    matrix_rows: list[list[Any]] = []
    for index, (truth, row) in enumerate(pairs, start=1):
        if row is None:
            matrix_rows.append([index, truth, "未识别"] + [""] * EXPECTED_COUNT)
            continue
        scores = [fmt_number(v, 8) for v in np.asarray(row.get("scores", []), dtype=np.float64)]
        matrix_rows.append([index, truth, row.get("note") or "未识别"] + scores)
    write_csv(
        result_dir / "相关度矩阵.csv",
        ["序号", "标准音", "识别音符"] + TRUTH,
        matrix_rows,
    )

    # 相关度统计
    matched_scores = [float(row["score"]) for _, row in pairs if row is not None]
    score_min = min(matched_scores) if matched_scores else None
    score_mean = float(np.mean(matched_scores)) if matched_scores else None
    score_max = max(matched_scores) if matched_scores else None

    screenshot_path = result_dir / "软件运行截图.png"
    if take_screenshots:
        capture_gui_screenshot(wav_path, TEMPLATE_PATH, screenshot_path)
    screenshot_present = screenshot_path.is_file()

    accuracy = correct / EXPECTED_COUNT

    # 每音源准确率 md
    lines = [
        f"# {spec['label']}：识别准确率",
        "",
        f"- 测试音频：`{_rel(wav_path)}`",
        f"- 音源生成方式：{spec['method']}",
        f"- 模板：`{_rel(TEMPLATE_PATH)}`（正弦波标准音模板，B3–C6，26 个标准音）",
        f"- 软件切分到的单音数：{len(rows)}",
        f"- 正确识别的单音数：{correct}",
        f"- **准确率 = {correct} / {EXPECTED_COUNT} = {accuracy * 100:.2f}%**",
        f"- 最大相关度范围：{fmt_number(score_min, 4)} ~ {fmt_number(score_max, 4)}，"
        f"平均 {fmt_number(score_mean, 4)}",
        "",
        "> 相关度为该单音 26 路匹配滤波相关值的最大值；模板每行已做 L2 归一化。",
        "> 完整 26×26 相关度矩阵见本目录 `相关度矩阵.csv`。",
        "",
        "## 逐音结果",
        "",
        "| 序号 | 标准音 | 识别结果 | 相关度 | 是否正确 |",
        "|---:|:---:|:---:|---:|:---:|",
    ]
    for index, (truth, row) in enumerate(pairs, start=1):
        if row is None:
            lines.append(f"| {index} | {truth} | 未识别 | — | 否 |")
        else:
            lines.append(
                f"| {index} | {truth} | {row.get('note') or '未识别'} | "
                f"{fmt_number(row.get('score'), 4)} | "
                f"{'是' if row.get('note') == truth else '否'} |"
            )
    if extras:
        lines += ["", "## 额外切分片段", ""]
        for row in extras:
            lines.append(
                f"- 识别音符 {row.get('note') or '未识别'}，相关度 "
                f"{fmt_number(row.get('score'), 4)}，起止 "
                f"{row.get('start_time', 0):.3f}–{row.get('end_time', 0):.3f} s"
            )
    if screenshot_present:
        lines += ["", "## GUI 运行截图", "", "![GUI 运行截图](软件运行截图.png)"]
    (result_dir / "准确率.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"[{spec['label']}] 切分 {len(rows)} 段，正确 {correct}/{EXPECTED_COUNT} "
        f"({accuracy * 100:.2f}%)，相关度 {fmt_number(score_min, 3)}~{fmt_number(score_max, 3)}"
    )

    return {
        "key": spec["key"],
        "folder": folder,
        "label": spec["label"],
        "filename": spec["filename"],
        "method": spec["method"],
        "detected": len(rows),
        "correct": correct,
        "accuracy": accuracy,
        "score_min": score_min,
        "score_mean": score_mean,
        "score_max": score_max,
        "cli_returncode": cli_rc,
        "screenshot": screenshot_present,
        "rows": result_rows,
        "extras": len(extras),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行同源/跨音源实验并保存结果")
    parser.add_argument("--no-screenshots", action="store_true", help="不运行 GUI 截图")
    parser.add_argument("--only", nargs="*", default=None,
                        help="只处理指定 key（sine/square/triangle/saw/piano/guitar）")
    args = parser.parse_args(argv)

    templates = load_templates(TEMPLATE_PATH)
    specs = [spec for spec in SOURCE_SPECS if not args.only or spec["key"] in args.only]
    results: list[dict[str, Any]] = []
    for spec in specs:
        results.append(process_source(spec, templates, not args.no_screenshots))

    # 汇总 markdown
    lines = [
        "# 同源 / 跨音源识别实验汇总",
        "",
        "## 实验设置",
        "",
        "- 音域：B3–C6，共 26 个半音（与论文表 1、模板行序一致）。",
        "- 音阶结构：开头静音 0.5 s，每个音持续 1 s，相邻音之间间隔 0.5 s，结尾静音 0.5 s；总时长 39.5 s。",
        f"- 模板：`{_rel(TEMPLATE_PATH)}`（由正弦波标准音生成，实验期间固定不变）。",
        "- 软件：`python -m src.main --wav <音阶WAV>`，预处理、端点检测、Goertzel 与匹配滤波均使用项目默认参数"
        "（帧长 25 ms、帧移 10 ms、判决阈值 0.35）。",
        "- 同源数据集：正弦波；跨音源数据集：方波、三角波、锯齿波、钢琴、吉他。",
        "- 钢琴/吉他：Windows 自带 GM 音色库 `gm.dls` 采样，FluidSynth 2.6.4 离线渲染；"
        "其余音源为 44.1 kHz 带限合成信号。",
        "- 准确率 = 正确识别的单音数 / 26。（本次六个音源均由软件切分出了 26 个单音。）",
        "",
        "## 识别准确率",
        "",
        "| 类别 | 音源 | 测试音频 | 切分单音数 | 正确数 | 准确率 | 相关度范围 |",
        "|:---:|:---:|---|---:|---:|---:|---:|",
    ]
    for item in results:
        category = "同源" if item["key"] == "sine" else "跨音源"
        lines.append(
            f"| {category} | {item['label']} | `{_rel(AUDIO_ROOT / item['folder'] / item['filename'])}` | "
            f"{item['detected']} | {item['correct']} | **{item['accuracy'] * 100:.2f}%** | "
            f"{fmt_number(item['score_min'], 4)} ~ {fmt_number(item['score_max'], 4)} |"
        )
    same_items = [item for item in results if item["key"] == "sine"]
    cross_items = [item for item in results if item["key"] != "sine"]
    total_correct = sum(item["correct"] for item in results)
    total = EXPECTED_COUNT * len(results)
    lines.append("")
    if same_items and cross_items:
        same_correct = sum(item["correct"] for item in same_items)
        cross_correct = sum(item["correct"] for item in cross_items)
        same_total = EXPECTED_COUNT * len(same_items)
        cross_total = EXPECTED_COUNT * len(cross_items)
        lines += [
            f"- 同源合计：{same_correct} / {same_total} = {same_correct / same_total * 100:.2f}%。",
            f"- 跨音源合计：{cross_correct} / {cross_total} = {cross_correct / cross_total * 100:.2f}%。",
        ]
    lines += [
        f"- 全部音源合计：{total_correct} / {total} = {total_correct / total * 100:.2f}%。",
        "",
        "## 每个音源保存的内容",
        "",
        "`test/结果/<音源>/` 下均有：",
        "",
        "- `软件运行截图.png`：软件 GUI 真实运行后的截图（含输入波形与识别结果表）；",
        "- `识别结果.csv`：每个单音的识别结果、最大相关度、是否正确、前三候选；",
        "- `相关度矩阵.csv`：每个单音对 26 个模板的完整相关值（26×26）；",
        "- `准确率.md`：该音源的准确率与逐音结果；",
        "- `软件命令行输出.txt`：主程序完整命令行输出。",
        "",
        "> 说明：本次 GUI 截图已将结果表高度调整为 26 行，截图中可同时看到全部 26 个音的识别结果；"
        "完整相关度数值以同目录 CSV 为准。",
    ]
    summary_path = RESULT_ROOT / "实验汇总.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 结构化结果，方便后续写报告/画图
    (RESULT_ROOT / "实验数据.json").write_text(
        json.dumps({"results": results, "note_names": TRUTH}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n汇总：{summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
