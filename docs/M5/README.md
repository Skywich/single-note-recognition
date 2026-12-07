# FeO：音频信号分析与识别 GUI（Python）

本文件夹对应课程项目计划书中第 5 号成员“GUI 设计 + 26 个标准音原始数据/归一化序列”任务。

> **合并说明（组长）**：本分支已合并进 `main`，文件位置统一为：
> `src/gui.py`、`src/generate_standard_notes.py`、`src/build_templates.py`；
> 26 个标准音 WAV 在 `data/standard_notes/`，模板矩阵在 `data/templates_B3_C6.npy`。
> `build_templates.py` 已改为直接调用组内 M1 预处理 → M2 切分 → M3 Goertzel 的流水线
> （不再依赖 soundfile）。GUI 用法：`python -m src.main --gui`。
> 下文保留组员原始说明，其中“与 gui.py 同一目录”现在指 `src/`。

## 1. 本成员交付内容

| 文件/目录 | 用途 | 交给谁/如何使用 |
|---|---|---|
| `gui.py` | 图形界面：选择音频、调用组内算法、显示音符序列和相关度、导出 CSV | 项目整合时运行 |
| `generate_standard_notes.py` | 生成 B3-C6 共 26 个标准频率 WAV | 生成 `standard_notes/` 数据 |
| `standard_notes/` | 26 个原始标准音 WAV + 音符频率索引 | 可交给 3 号成员处理，或用于模块联调 |
| `build_templates.py` | 把 26 个标准音处理成 26×26 的 L2 归一化模板矩阵 | 输出交给 4 号成员 |
| `templates_B3_C6.npy` | 模板矩阵，形状 `(26, 26)` | 4 号成员直接 `np.load()` |
| `templates_B3_C6.csv` | 模板矩阵的可读版本 | 检查/展示/报告使用 |
| `templates_B3_C6_metadata.json` | 记录音符索引、频率、矩阵维度和生成方式 | 防止成员间索引顺序不一致 |

## 2. 安装与首次生成

建议使用 Python 3.10 或更新版本。在本目录打开终端：

```bash
pip install -r requirements.txt
python generate_standard_notes.py
python build_templates.py
```

运行后，`standard_notes/` 中会生成 26 个 WAV；项目根目录会生成：

- `templates_B3_C6.npy`
- `templates_B3_C6.csv`
- `templates_B3_C6_metadata.json`

模板矩阵的每一行对应一个标准音，每一列对应一个目标频率。行顺序和列顺序均为：

`B3, C4, C#4, D4, D#4, E4, F4, F#4, G4, G#4, A4, A#4, B4, C5, C#5, D5, D#5, E5, F5, F#5, G5, G#5, A5, A#5, B5, C6`

矩阵维度必须为 `(26, 26)`。每一行做 L2 归一化，供匹配滤波器计算相关度。

## 3. 与 3 号成员模块对接（重要）

当前 `build_templates.py` 默认使用文件内置的 Goertzel 计算，目的是让你在 3 号成员代码完成前也能生成一套联调模板。

等 3 号成员的 `calc_goertzel_spectrum.py` 完成后，把它放到本目录，并确认函数接口为：

```python
def calc_goertzel_spectrum(note_signal, sr, target_freqs):
    # 返回长度为 26 的 L2 归一化一维 NumPy 数组
    ...
```

然后重新运行：

```bash
python build_templates.py --use-team-module
```

这会使用 3 号成员的正式算法重新生成 `templates_B3_C6.npy`。**建议最终交给 4 号成员的是这次生成的模板矩阵，而不是之前的本地联调版本。**

注意：项目计划中建议使用 Hamming 窗。3 号成员的正式算法需要与模板生成时采用相同的去直流/加窗/频谱幅值处理方式，否则即使维度一致，模板和待测数据也可能存在系统差异。若 3 号成员采用了不同预处理，请统一算法后重新生成模板。

## 4. GUI 与 1-4 号成员的接口约定

将下列组员文件与 `gui.py` 放在同一目录：

```text
preprocess.py
segment_notes.py
calc_goertzel_spectrum.py
match_filter_decision.py
gui.py
templates_B3_C6.npy
```

接口按项目计划书统一如下：

```python
# preprocess.py：1 号成员
preprocess_audio(audio_path, frame_ms=25, hop_ms=10) -> data_dict
# data_dict 至少包含 y_raw、frames、sr、frame_len、hop_len

# segment_notes.py：2 号成员
segment_notes(data_dict) -> notes_list
# notes_list 是 list，每个元素是一个单音的一维 NumPy 数组

# calc_goertzel_spectrum.py：3 号成员
calc_goertzel_spectrum(note_signal, sr, target_freqs) -> S_i
# S_i 是长度 26 的 L2 归一化一维数组

# match_filter_decision.py：4 号成员
match_filter_decision(S_i, templates) -> (best_note_idx, max_corr_value)
# best_note_idx 必须为 0-25 的 0 起始索引
# templates 的形状为 (26, 26)，每行对应一个标准音模板
```

如果 1 号成员将预处理函数命名为 `preprocess()`，GUI 也兼容这个名称；其他函数请尽量按上述接口命名。

启动界面：

```bash
python gui.py
```

在界面中选择音频文件和模板矩阵，点击“开始识别”。结果窗口显示每个分割音符的识别结果、对应基频、相关度和单音时长；顶部显示最终音符序列。可将识别结果导出为 CSV。

GUI 的 MP3 选项能否使用，取决于 1 号成员的 `preprocess.py` 是否支持 MP3 解码。课程项目建议优先使用 WAV 文件，便于统一采样率与数据格式。

## 5. 26 个标准音频的说明

本包内附的 WAV 是按论文表 1 的基频生成的**标准频率正弦振荡器样本**，用于程序联调、频率网格检查和基线测试。它们不是从真实钢琴录制的音频，因此不包含真实钢琴的音色与泛音结构。

论文方法强调利用音符的基音与泛音频谱特征。要做真实钢琴识别实验，建议录制或采集 26 个真实钢琴标准音，按同样的文件名放进 `standard_notes/`（例如 `C4.wav`、`C#4.wav`），并重新运行 `build_templates.py --use-team-module`。模板音源与测试音源应按项目计划分开，不能把同一段录音同时用于模板和测试。

## 6. GUI 能展示什么

- 音频文件路径和模板文件路径；
- 预处理后音频的时域波形；
- 每一个被切分单音的识别音名、基频、匹配相关度、音符时长；
- 识别得到的整段音符序列；
- 第一个单音的前三个候选模板及相关度；
- CSV 结果导出。

说明：计划书中 2 号模块当前只约定返回单音数组，没有返回每个单音在原始音频中的起止时间。因此 GUI 暂时显示每个切分片段的时长，不伪造片段起止时间。若后续 2 号成员额外返回 `start/end`，可以再增加时间轴标记。
