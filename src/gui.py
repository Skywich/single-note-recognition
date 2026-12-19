#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tkinter GUI for the frequency-domain matched-filter piano-note project.

Expected team interfaces in the same folder (合并后统一位于 src/):
  preprocess.py:
      preprocess_audio(audio_path, frame_ms=25, hop_ms=10) -> dict
      dict contains y_raw, frames, sr, frame_len, hop_len
  segment_notes.py:
      segment_notes(data_dict) -> list of 1-D numpy arrays
  calc_goertzel_spectrum.py:
      calc_goertzel_spectrum(note_signal, sr, target_freqs) -> length-26 vector
  match_filter_decision.py:
      match_filter_decision(S_i, templates) -> (best_note_idx, max_corr_value)

The GUI intentionally calls the above modules rather than reimplementing the
team's main algorithm. See README.md for the agreed function signatures.

合并说明（组长整理）：
  · 26 个音的音名与频率不再在 GUI 里重复定义，统一从 calc_goertzel_spectrum
    导入 NOTE_NAMES / TARGET_FREQS，避免行序与模板矩阵不一致；
  · 标准音模板矩阵默认放在仓库 data/templates_B3_C6.npy；
  · 启动时把 src/ 加入 sys.path，`python src/gui.py` 与 `python -m src.main --gui`
    都能正常加载同目录的其它板块模块。
"""
from __future__ import annotations

import csv
import importlib
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# --- 让同目录的板块模块可以被 importlib 加载（无论从哪个工作目录启动）---
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from calc_goertzel_spectrum import NOTE_NAMES, TARGET_FREQS  # noqa: E402

#: 数据目录：源码运行时为仓库根目录 data/；PyInstaller 单文件运行时为解包目录 data/
if getattr(sys, "frozen", False):
    DATA_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent)) / "data"
else:
    DATA_DIR = SRC_DIR.parent / "data"



def import_team_function(module_name: str, candidate_names: tuple[str, ...]) -> Callable:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise RuntimeError(
            f"无法导入 {module_name}.py。请确认对应板块模块位于 src/ 目录。\n"
            f"原始错误：{exc}"
        ) from exc
    for name in candidate_names:
        function = getattr(module, name, None)
        if callable(function):
            return function
    raise RuntimeError(
        f"在 {module_name}.py 中找不到函数：{' / '.join(candidate_names)}。"
    )


def load_team_pipeline() -> tuple[Callable, Callable, Callable, Callable]:
    preprocess_fn = import_team_function("preprocess", ("preprocess_audio", "preprocess"))
    segment_fn = import_team_function("segment_notes", ("segment_notes",))
    goertzel_fn = import_team_function("calc_goertzel_spectrum", ("calc_goertzel_spectrum",))
    match_fn = import_team_function("match_filter_decision", ("match_filter_decision",))
    return preprocess_fn, segment_fn, goertzel_fn, match_fn


def load_template_matrix(template_path: str | Path) -> np.ndarray:
    path = Path(template_path)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到模板文件：{path}\n请先运行 src/build_templates.py 生成 templates_B3_C6.npy。"
        )
    matrix = np.asarray(np.load(path), dtype=np.float64)
    if matrix.shape != (26, 26):
        raise ValueError(f"模板矩阵形状必须为 (26, 26)，当前为 {matrix.shape}。")
    row_norms = np.linalg.norm(matrix, axis=1)
    if np.any(row_norms <= 1e-12):
        raise ValueError("模板矩阵中存在零向量，请重新生成模板。")
    # Normalize defensively so the GUI's top-3 display and module 4 use unit templates.
    return matrix / row_norms[:, None]


def run_recognition(audio_path: str | Path, template_path: str | Path) -> tuple[dict, list[dict[str, Any]]]:
    """Run the group pipeline and return (preprocessed_data, recognition_rows)."""
    preprocess_fn, segment_fn, goertzel_fn, match_fn = load_team_pipeline()
    templates = load_template_matrix(template_path)

    # Agreed interface from the project plan: mono/normalization/framing context dict.
    data_dict = preprocess_fn(str(audio_path), frame_ms=25, hop_ms=10)
    if not isinstance(data_dict, dict):
        raise TypeError("preprocess_audio 必须返回字典 data_dict。")
    if "sr" not in data_dict or "y_raw" not in data_dict:
        raise KeyError("预处理字典至少需要包含 'y_raw' 和 'sr'。")

    sample_rate = int(data_dict["sr"])
    notes_list = segment_fn(data_dict)
    if notes_list is None or len(notes_list) == 0:
        raise ValueError("端点检测没有分割出单音。请检查录音音量、静音段或组员 2 的阈值参数。")

    results: list[dict[str, Any]] = []
    for segment_index, note_signal in enumerate(notes_list, start=1):
        note_signal = np.asarray(note_signal, dtype=np.float64).reshape(-1)
        if note_signal.size == 0:
            continue

        spectrum = np.asarray(
            goertzel_fn(note_signal, sample_rate, TARGET_FREQS), dtype=np.float64
        ).reshape(-1)
        if spectrum.size != 26:
            raise ValueError(
                f"第 {segment_index} 个音符的 Goertzel 输出长度为 {spectrum.size}，应为 26。"
            )
        spectrum_norm = float(np.linalg.norm(spectrum))
        if spectrum_norm <= 1e-12:
            raise ValueError(f"第 {segment_index} 个音符的频谱能量为 0，无法识别。")
        # Ensure the input spectrum is L2-normalized, as required by the project proof.
        spectrum = spectrum / spectrum_norm

        best_idx, max_corr = match_fn(spectrum, templates)
        best_idx = int(best_idx)
        if not 0 <= best_idx < len(NOTE_NAMES):
            raise ValueError(
                f"匹配模块返回的索引 {best_idx} 不在 0-25 范围内；请确认模块 4 使用 0 起始索引。"
            )

        # These dot products are equivalent to the matched-filter sample at n=N-1.
        # They are used only to visualize the top-3 candidates in the GUI.
        all_scores = templates @ spectrum
        top_indices = np.argsort(all_scores)[::-1][:3]
        top3 = [(NOTE_NAMES[int(i)], float(all_scores[int(i)])) for i in top_indices]

        results.append({
            "index": segment_index,
            "note": NOTE_NAMES[best_idx],
            "frequency_hz": float(TARGET_FREQS[best_idx]),
            "correlation": float(max_corr),
            "duration_s": float(note_signal.size / sample_rate),
            "top3": top3,
        })

    if not results:
        raise ValueError("未得到有效的单音识别结果。")
    return data_dict, results


class NoteRecognitionGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("基于频域匹配滤波的音频信号分析与识别")
        self.root.geometry("1120x760")
        self.root.minsize(900, 620)

        self.base_dir = SRC_DIR
        self.audio_path_var = tk.StringVar()
        self.template_path_var = tk.StringVar(
            value=str(DATA_DIR / "templates_B3_C6.npy")
        )
        self.status_var = tk.StringVar(value="请选择待识别的 WAV 音频文件。")
        self.summary_var = tk.StringVar(value="尚未进行识别")
        self.sequence_var = tk.StringVar(value="识别结果：--")
        self.last_results: list[dict[str, Any]] = []

        self._build_widgets()

    def _build_widgets(self) -> None:
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            outer, text="钢琴音符识别系统", font=("Microsoft YaHei UI", 18, "bold")
        ).pack(anchor=tk.W, pady=(0, 10))

        file_frame = ttk.LabelFrame(outer, text="输入设置", padding=10)
        file_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(file_frame, text="待测音频：").grid(row=0, column=0, sticky=tk.W, padx=(0, 6), pady=5)
        ttk.Entry(file_frame, textvariable=self.audio_path_var).grid(
            row=0, column=1, sticky=tk.EW, padx=5, pady=5
        )
        ttk.Button(file_frame, text="选择音频", command=self.choose_audio).grid(
            row=0, column=2, padx=5, pady=5
        )

        ttk.Label(file_frame, text="标准音模板：").grid(row=1, column=0, sticky=tk.W, padx=(0, 6), pady=5)
        ttk.Entry(file_frame, textvariable=self.template_path_var).grid(
            row=1, column=1, sticky=tk.EW, padx=5, pady=5
        )
        ttk.Button(file_frame, text="选择模板", command=self.choose_template).grid(
            row=1, column=2, padx=5, pady=5
        )

        self.run_button = ttk.Button(file_frame, text="开始识别", command=self.run_analysis)
        self.run_button.grid(row=0, column=3, rowspan=2, padx=(14, 4), ipadx=12, ipady=8)
        file_frame.columnconfigure(1, weight=1)

        summary_frame = ttk.Frame(outer)
        summary_frame.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(summary_frame, textvariable=self.summary_var, font=("Microsoft YaHei UI", 10)).pack(anchor=tk.W)
        ttk.Label(
            summary_frame, textvariable=self.sequence_var,
            font=("Microsoft YaHei UI", 13, "bold"), foreground="#145a8d"
        ).pack(anchor=tk.W, pady=(5, 0))

        content = ttk.Panedwindow(outer, orient=tk.HORIZONTAL)
        content.pack(fill=tk.BOTH, expand=True)

        plot_frame = ttk.LabelFrame(content, text="输入音频波形", padding=6)
        result_frame = ttk.LabelFrame(content, text="单音识别结果", padding=6)
        content.add(plot_frame, weight=3)
        content.add(result_frame, weight=2)

        self.figure = Figure(figsize=(6.2, 4.2), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title("Waveform")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Normalized amplitude")
        self.ax.grid(True, alpha=0.25)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        columns = ("no", "note", "freq", "corr", "duration")
        self.tree = ttk.Treeview(result_frame, columns=columns, show="headings", height=15)
        headings = {
            "no": ("序号", 48), "note": ("音符", 72), "freq": ("基频(Hz)", 86),
            "corr": ("相关度", 80), "duration": ("时长(s)", 78),
        }
        for key, (label, width) in headings.items():
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, anchor=tk.CENTER, stretch=True)
        self.tree.pack(fill=tk.BOTH, expand=True)

        self.top3_label = ttk.Label(result_frame, text="候选音符：--", justify=tk.LEFT, wraplength=350)
        self.top3_label.pack(fill=tk.X, pady=(8, 0))

        bottom = ttk.Frame(outer)
        bottom.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(bottom, textvariable=self.status_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(bottom, text="导出 CSV 结果", command=self.export_csv).pack(side=tk.RIGHT, padx=(8, 0))
        ttk.Button(bottom, text="清空结果", command=self.clear_results).pack(side=tk.RIGHT)

    def choose_audio(self) -> None:
        path = filedialog.askopenfilename(
            title="选择待识别音频",
            filetypes=[("音频文件", "*.wav *.mp3"), ("WAV 文件", "*.wav"), ("MP3 文件", "*.mp3"), ("所有文件", "*.*")],
        )
        if path:
            self.audio_path_var.set(path)
            self.status_var.set("已选择音频，点击“开始识别”运行分析。")

    def choose_template(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 26 个标准音模板矩阵",
            filetypes=[("NumPy 模板文件", "*.npy"), ("所有文件", "*.*")],
        )
        if path:
            self.template_path_var.set(path)

    def run_analysis(self) -> None:
        audio_path = self.audio_path_var.get().strip()
        template_path = self.template_path_var.get().strip()
        if not audio_path:
            messagebox.showwarning("缺少输入", "请先选择待识别的音频文件。")
            return
        if not Path(audio_path).exists():
            messagebox.showerror("文件不存在", f"找不到音频文件：\n{audio_path}")
            return

        self.run_button.configure(state=tk.DISABLED)
        self.status_var.set("正在进行预处理、端点检测、Goertzel 分析和匹配判决……")
        self.root.update_idletasks()
        try:
            data_dict, results = run_recognition(audio_path, template_path)
            self.last_results = results
            self._show_results(data_dict, results)
            self.status_var.set(f"识别完成：共分割并识别 {len(results)} 个单音。")
        except Exception as exc:
            self.status_var.set("识别失败，请检查输入文件、模板及组内算法模块。")
            messagebox.showerror("识别失败", str(exc))
        finally:
            self.run_button.configure(state=tk.NORMAL)

    def _show_results(self, data_dict: dict, results: list[dict[str, Any]]) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for item in results:
            self.tree.insert("", tk.END, values=(
                item["index"], item["note"], f"{item['frequency_hz']:.2f}",
                f"{item['correlation']:.4f}", f"{item['duration_s']:.3f}",
            ))

        sequence = "  ".join(item["note"] for item in results)
        self.sequence_var.set(f"识别结果：{sequence}")
        average_corr = float(np.mean([item["correlation"] for item in results]))
        self.summary_var.set(
            f"采样率：{int(data_dict['sr'])} Hz    |    识别音符数：{len(results)}    |    平均相关度：{average_corr:.4f}"
        )
        first_top3 = results[0]["top3"]
        self.top3_label.configure(
            text="第 1 个音符的前三候选：" + "；".join(f"{n} ({s:.4f})" for n, s in first_top3)
        )

        y = np.asarray(data_dict["y_raw"], dtype=np.float64).reshape(-1)
        sr = int(data_dict["sr"])
        step = max(1, int(np.ceil(y.size / 12000)))
        y_plot = y[::step]
        t_plot = np.arange(y_plot.size) * step / sr
        self.ax.clear()
        self.ax.plot(t_plot, y_plot, linewidth=0.7)
        self.ax.set_title("Input audio waveform")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Normalized amplitude")
        self.ax.grid(True, alpha=0.25)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def export_csv(self) -> None:
        if not self.last_results:
            messagebox.showinfo("暂无结果", "请先完成一次音频识别。")
            return
        path = filedialog.asksaveasfilename(
            title="导出识别结果",
            defaultextension=".csv",
            initialfile="recognition_results.csv",
            filetypes=[("CSV 文件", "*.csv")],
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["序号", "识别音符", "基频Hz", "相关度", "单音时长s", "前三候选"])
            for item in self.last_results:
                top3_text = "; ".join(f"{n}:{score:.6f}" for n, score in item["top3"])
                writer.writerow([
                    item["index"], item["note"], f"{item['frequency_hz']:.2f}",
                    f"{item['correlation']:.8f}", f"{item['duration_s']:.6f}", top3_text,
                ])
        self.status_var.set(f"识别结果已导出：{path}")
        messagebox.showinfo("导出成功", f"结果已保存到：\n{path}")

    def clear_results(self) -> None:
        self.last_results = []
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.summary_var.set("尚未进行识别")
        self.sequence_var.set("识别结果：--")
        self.top3_label.configure(text="候选音符：--")
        self.ax.clear()
        self.ax.set_title("Waveform")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Normalized amplitude")
        self.ax.grid(True, alpha=0.25)
        self.canvas.draw_idle()
        self.status_var.set("结果已清空。")


def main() -> None:
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
    except tk.TclError:
        pass
    NoteRecognitionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
