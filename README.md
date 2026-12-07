# 信号与系统课程项目：基于频域匹配滤波的钢琴音识别

复现论文《基于频域匹配滤波的音频信号分析与识别》（赵凌览、李晓峰，实验科学与技术，
2018, 16(5): 34-38）：对钢琴单音做 **Goertzel 离散谱线 + L2 能量归一化 + 匹配滤波相关判决**，
识别范围 B3–C6 共 26 个半音。

```
WAV ──► 预处理(M1) ──► 分帧+端点检测(M2) ──► Goertzel 谱(M3) ──► 匹配滤波判决(M4) ──► 音名/MIDI
```

## 环境（Windows）

- Windows 10/11 x64，Python 3.13（项目内 `.venv`）
- 依赖：numpy、scipy（M1 读 wav）、matplotlib（GUI 画波形）

项目内已经带好虚拟环境，缺失时重建：

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 目录结构

```
.
├─ main 入口：src/main.py            # 主程序：按模块串联四个板块
├─ src/
│  ├─ preprocess.py                  # 板块1 音频前期处理（读wav/归一化/分帧）
│  ├─ segment_notes.py               # 板块2 时域端点检测与单音切分
│  ├─ calc_goertzel_spectrum.py      # 板块3 Goertzel 离散谱 + L2 归一化
│  ├─ match_filter_decision.py       # 板块4 匹配滤波与最大值判决
│  ├─ gui.py                         # 板块5 Tkinter GUI
│  ├─ build_templates.py             # 模板矩阵生成（M1→M2→M3 流水线）
│  └─ generate_standard_notes.py     # 生成 26 个标准音 WAV
├─ data/
│  ├─ test_audio.wav                 # 验收用测试音频（7 个单音：E4 D4 C4 D4 E4 E4 E4）
│  ├─ test_audio/                    # 波形对比实验音频（piano/saw/square/triangle 的 C4–C5 音阶）
│  ├─ templates_B3_C6.npy            # 26×26 L2 归一化模板矩阵（M4 用）
│  ├─ templates_B3_C6.csv/json       # 模板可读版本与元数据
│  └─ standard_notes/                # 26 个标准音 WAV（B3…C6）+ 频率索引
├─ docs/                             # 计划书、模块文档、实验报告模板
├─ demo.py                           # 组长写的完整 Demo（仅 numpy，可独立运行）
├─ TODOLIST.md                       # 收尾任务清单（报告 + 答辩分工）
└─ requirements.txt
```

## 运行主程序

在仓库根目录：

```bat
.venv\Scripts\python.exe -m src.main
.venv\Scripts\python.exe -m src.main --wav data\test_audio.wav
.venv\Scripts\python.exe -m src.main --wav data\test_audio.wav --min-score 0.35
.venv\Scripts\python.exe -m src.main --gui
```

默认参数下对 `data/test_audio.wav` 的输出：

```
检测到 7 个单音
   1   0.000-0.135     135.0  E4      64    329.63    0.999
   2   0.490-0.635     145.0  D4      62    293.66    0.995
   3   1.000-1.135     135.0  C4      60    261.63    0.997
   4   1.500-1.635     135.0  D4      62    293.66    0.997
   5   2.000-2.135     135.0  E4      64    329.63    0.998
   6   2.490-2.625     135.0  E4      64    329.63    0.998
   7   2.990-3.125     135.0  E4      64    329.63    0.998
识别序列：E4 D4 C4 D4 E4 E4 E4
```

## 各板块与接口

| 板块 | 负责人 | 文件 | 对外接口 |
|---|---|---|---|
| 1 音频前期处理 | Skywich | `src/preprocess.py` | `preprocess(audio_path, frame_ms=25, hop_ms=10) -> dict`（`y_raw` / `frames` / `sr` / `frame_len` / `hop_len`） |
| 2 音频时域处理 | banS | `src/segment_notes.py` | `segment_notes(data_dict) -> list[np.ndarray]`；扩展 `segment_notes_detailed(data_dict) -> list[NoteSegment]` |
| 3 音频频域处理 | 天启 | `src/calc_goertzel_spectrum.py` | `calc_goertzel_spectrum(note_signal, sr, target_freqs) -> np.ndarray(26,)`（L2 范数 1） |
| 4 匹配滤波与判决 | saku | `src/match_filter_decision.py` | `match_filter_decision(S_i, templates) -> (best_note_idx, max_corr_value)` |
| 5 GUI 与标准音 | FeO | `src/gui.py`、`src/build_templates.py` | `python -m src.main --gui`；模板/标准音见 `data/` |

主程序 `src/main.py` 只做串联与展示，不重复实现算法。各模块文档：

- 板块1：[docs/M1/README.md](docs/M1/README.md)
- 板块3：[docs/M3/README.md](docs/M3/README.md)
- 板块5：[docs/M5/README.md](docs/M5/README.md)

## 模板与标准音

`data/templates_B3_C6.npy` 是 26×26 的模板矩阵（第 j 行 = 第 j 个标准音的归一化频谱，
行序 B3, C4, C#4, … C6）。需要重新生成时：

```bat
.venv\Scripts\python.exe -m src.build_templates
```

该脚本走组内流水线（M1 预处理 → M2 端点检测 → M3 Goertzel），输出覆盖
`data/templates_B3_C6.npy` / `.csv` / `_metadata.json`；标准音 WAV 可用
`python -m src.generate_standard_notes` 重新生成。

> 注意：`data/standard_notes/` 目前是**合成标准正弦音**，不是真实钢琴录音。
> 换成真实录音后重新运行 `src/build_templates.py` 即可，模板音源与测试音源必须分开。

## 测试

各板块自带命令行自检（`tests/` 下的单元测试已在收尾清理中移除）：

```bat
.venv\Scripts\python.exe src\match_filter_decision.py        # 板块4 自检（含论文表3/表4 对照）
.venv\Scripts\python.exe -m src.segment_notes                # 板块2 端点检测自检
.venv\Scripts\python.exe src\calc_goertzel_spectrum.py       # 板块3 自检
```

`data/test_audio/` 下有 piano / saw / square / triangle 四种波形的 C4–C5 音阶，
可直接喂给主程序做波形对比与鲁棒性测试：

```bat
.venv\Scripts\python.exe -m src.main --wav data\test_audio\saw\saw_C4-C5_scale.wav
```

`demo.py` 是组长的独立参考实现（只用 numpy、自带合成音与自检），可与之对照：

```bat
.venv\Scripts\python.exe demo.py --wav data\test_audio.wav
```

## 分支合并说明

五个板块来自不同组员分支，已按 `--no-ff` 方式合并进 `main`，保留各人提交历史：

| 分支 | 组员 | 内容 |
|---|---|---|
| `preprocess` | Skywich | 板块1（`src/preprocess.py` 等）及前期处理设计文档 |
| `calc_goertzel_spectrum` | 天启 | 板块3 + `docs/M3/` |
| `match_filter_decision` | saku | 板块4 |
| `gui` | FeO | 板块5 GUI、26 个标准音 WAV、模板矩阵 |
| `segment_notes` | banS | 分支无实际代码改动，板块2 由组长按计划书接口生成 |

合并后所有板块代码统一迁入 `src/`，标准音与模板迁入 `data/`，由 `src/main.py` 以模块方式调用。
