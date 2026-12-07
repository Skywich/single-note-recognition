# -*- coding: utf-8 -*-
"""模块 2（M2）：音频时域处理 —— 短时能量/过零率端点检测与单音切分。

对应《信号与系统课程项目计划 v1.0.6》第 5 节“2. 音频时域处理”：

    输入：模块 1 输出的 data_dict（含 y_raw / frames / sr / frame_len / hop_len）
    输出：notes_list —— list[np.ndarray]，每个元素是一个单音的一维波形

    segment_notes(data_dict) -> list[np.ndarray]

算法（计划 §4.2 建议参数）：
    1. 逐帧短时能量 STE = mean(frames[n]**2)；
    2. 逐帧短时过零率 ZCR = mean(frames[n,1:] * frames[n,:-1] < 0)；
    3. 噪声能量取最低 10% 帧；高阈值触发起点，低阈值滞后延伸；
    4. 帧区间换算回采样点（start = k*hop_len，end = k*hop_len + frame_len），
       起点前留 10 ms、终点后留 20 ms 余量；
    5. 合并间隔 < 50 ms 的相邻片段，过滤短于 50 ms 的毛刺；
    6. 用 ZCR 门限排除宽带噪声（摩擦声/爆音）。

可选扩展接口 `segment_notes_detailed`：与 segment_notes 同一套阈值，但额外返回
每个单音的起止采样点，供主程序 / GUI 显示“第 k 个音 0.27–0.78 s”。

说明：成员 2（banS）的 segment_notes 分支在合并时没有实际代码（两次
"testing" 提交未改动任何文件），因此本模块由组长按计划书接口与 demo.py 中
已验证的算法生成，作为板块 2 的交付实现。

自检：
    .venv\\Scripts\\python.exe -m src.segment_notes
    .venv\\Scripts\\python.exe -m src.segment_notes data\\test_audio.wav
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# 允许 `python src/segment_notes.py` 直接运行（脚本目录进 sys.path）
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

REPO_ROOT = SRC_DIR.parent
DATA_DIR = REPO_ROOT / "data"

#: 计划 §4.2 建议参数（与主程序 / GUI 共用同一组默认值）
DEFAULT_MIN_NOTE_MS = 50.0
DEFAULT_MERGE_GAP_MS = 50.0
DEFAULT_PRE_MARGIN_MS = 10.0
DEFAULT_POST_MARGIN_MS = 20.0
#: 高过零率通常是宽带噪声；钢琴乐音即使含高次谐波也远低于此门限
DEFAULT_ZCR_GATE = 0.45


@dataclass(frozen=True)
class NoteSegment:
    """一个单音在原始波形中的区间（采样点，左闭右开）。"""

    start: int
    end: int
    sr: int

    @property
    def start_time(self) -> float:
        return self.start / float(self.sr)

    @property
    def end_time(self) -> float:
        return self.end / float(self.sr)

    @property
    def duration_ms(self) -> float:
        return (self.end - self.start) * 1000.0 / self.sr


def frame_features(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐帧短时能量（STE）与短时过零率（ZCR）。

    参数
    ----
    frames : (帧数, 帧长) 的二维数组，来自模块 1。

    返回
    ----
    (energy, zcr) : 两个长度 帧数 的一维数组。
    """
    if frames.ndim != 2 or frames.shape[1] == 0:
        raise ValueError("frames 必须是形状 (帧数, 帧长) 的二维数组")
    x = np.asarray(frames, dtype=np.float64)
    energy = np.mean(x * x, axis=1)
    if x.shape[1] < 2:
        zcr = np.zeros(x.shape[0], dtype=np.float64)
    else:
        # 相邻采样点异号即一次过零
        zcr = np.mean((x[:, 1:] * x[:, :-1]) < 0.0, axis=1)
    return energy, zcr


def detect_segments(
    data_dict: dict,
    *,
    min_note_ms: float = DEFAULT_MIN_NOTE_MS,
    merge_gap_ms: float = DEFAULT_MERGE_GAP_MS,
    pre_margin_ms: float = DEFAULT_PRE_MARGIN_MS,
    post_margin_ms: float = DEFAULT_POST_MARGIN_MS,
    zcr_gate: float = DEFAULT_ZCR_GATE,
) -> list[NoteSegment]:
    """端点检测：返回每个单音的采样点区间（不做切片）。"""
    y_raw = np.asarray(data_dict["y_raw"], dtype=np.float64).reshape(-1)
    frames = np.asarray(data_dict["frames"])
    sr = int(data_dict["sr"])
    frame_len = int(data_dict["frame_len"])
    hop_len = int(data_dict["hop_len"])

    if sr <= 0 or frame_len <= 0 or hop_len <= 0:
        raise ValueError("data_dict 中的 sr / frame_len / hop_len 必须为正整数")
    if y_raw.size == 0 or frames.size == 0:
        return []

    energy, zcr = frame_features(frames)
    max_energy = float(np.max(energy))
    if max_energy <= 1e-20:
        return []  # 全静音

    # 噪声能量：取能量最低的 10% 帧。
    # 若整段都在发声（没有静音），10% 分位数可能接近峰值；此时把高阈值封顶在
    # 0.5*max、低阈值再压到高阈值的 0.8 倍，保证仍能起振且低阈值低于高阈值。
    noise_energy = float(np.percentile(energy, 10.0))
    high_th = min(max(noise_energy * 4.0, max_energy * 0.01, 1e-20), max_energy * 0.5)
    low_th = min(max(noise_energy * 2.0, max_energy * 0.005, 1e-20), high_th * 0.8)

    # ---- 状态机：高阈值触发起点，低阈值滞后延伸 ----
    raw_intervals: list[tuple[int, int]] = []
    i = 0
    n_frame = len(energy)
    while i < n_frame:
        if energy[i] >= high_th and zcr[i] < zcr_gate:
            j = i + 1
            while j < n_frame and energy[j] >= low_th:
                j += 1
            raw_intervals.append((i, j))  # [start_frame, end_frame)
            i = j
        else:
            i += 1

    if not raw_intervals:
        return []

    pre = int(round(pre_margin_ms * sr / 1000.0))
    post = int(round(post_margin_ms * sr / 1000.0))
    min_len = int(round(min_note_ms * sr / 1000.0))
    merge_gap = int(round(merge_gap_ms * sr / 1000.0))

    # ---- 帧区间 -> 采样点区间，并为起止各留一点余量 ----
    intervals: list[list[int]] = []
    for start_f, end_f in raw_intervals:
        start = max(0, start_f * hop_len - pre)
        # end_f 是第一个低于低阈值的帧，最后一个有效帧是 end_f-1
        end = min(y_raw.size, (end_f - 1) * hop_len + frame_len + post)
        if end > start:
            intervals.append([start, end])

    # ---- 合并间隔小于 merge_gap 的相邻片段（同音连奏 / 短停顿）----
    merged: list[list[int]] = []
    for start, end in intervals:
        if merged and start - merged[-1][1] < merge_gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    # ---- 过滤短于 min_note_ms 的毛刺 ----
    return [
        NoteSegment(start=int(start), end=int(end), sr=sr)
        for start, end in merged
        if end - start >= min_len
    ]


def segment_notes(data_dict: dict, **kwargs) -> list[np.ndarray]:
    """短时能量 + 过零率端点检测，从 y_raw 中切出所有单音。

    参数
    ----
    data_dict : dict
        模块 1（preprocess）的输出字典。
    **kwargs :
        min_note_ms / merge_gap_ms / pre_margin_ms / post_margin_ms / zcr_gate，
        一般用默认值即可，调参见计划 §4.2。

    返回
    ----
    list[np.ndarray]
        每个元素是一个单音的一维 NumPy 数组；没有检测到音符时返回 []。
        数组是 y_raw 的切片副本，修改它不会影响 data_dict。
    """
    y_raw = np.asarray(data_dict["y_raw"], dtype=np.float64).reshape(-1)
    segments = detect_segments(data_dict, **kwargs)
    return [y_raw[seg.start:seg.end].copy() for seg in segments]


def segment_notes_detailed(data_dict: dict, **kwargs) -> list[NoteSegment]:
    """与 segment_notes 相同，但返回带起止采样点的 NoteSegment 列表。

    供主程序 / GUI 显示每个单音的时间位置；阈值逻辑与 segment_notes 完全一致。
    """
    return detect_segments(data_dict, **kwargs)


def _main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    wav = Path(argv[0]) if argv else DATA_DIR / "test_audio.wav"
    if not wav.is_file():
        print(f"[错误] 找不到音频：{wav}", file=sys.stderr)
        return 2

    from preprocess import preprocess  # 延迟导入，避免仅做单元测试时依赖 scipy

    print(f"[输入] {wav}")
    data = preprocess(str(wav))
    segments = detect_segments(data)
    print(f"[预处理] sr={data['sr']} Hz, frame_len={data['frame_len']}, "
          f"hop_len={data['hop_len']}, frames={data['frames'].shape}")
    print(f"[端点检测] 共 {len(segments)} 段")
    print(f"{'序号':>4}  {'起止/s':>15}  {'时长/ms':>8}  {'采样点':>17}")
    print("-" * 56)
    for k, seg in enumerate(segments, start=1):
        print(f"{k:>4}  {seg.start_time:>6.3f}-{seg.end_time:<6.3f}  "
              f"{seg.duration_ms:>8.1f}  {seg.start:>8}-{seg.end:<8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
