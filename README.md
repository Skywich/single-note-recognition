# 信号与系统课程项目：频域匹配滤波钢琴音识别

## 环境（Windows）

本项目只使用 Windows 原生 Python 环境，不依赖 WSL/Linux：

- Windows 10/11 x64
- Python 3.13（项目内 `.venv` 由 `D:\Miniforge3\python.exe` 创建）
- numpy / scipy / matplotlib（见 `requirements.txt`）

项目内已经带好 Windows 虚拟环境：

```bat
.venv\Scripts\python.exe --version
```

如果 `.venv` 丢失，可在 Windows CMD / PowerShell 中重建：

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 运行 Demo

```bat
.venv\Scripts\python.exe demo.py
.venv\Scripts\python.exe demo.py --save-audio demo_audio
.venv\Scripts\python.exe demo.py --wav my_phrase.wav
.venv\Scripts\python.exe demo.py --wav my.wav --templates data\templates
```

也可以激活环境后运行：

```bat
.venv\Scripts\activate.bat
python demo.py
```

## 各板块模块（组员提交代码）

五个板块的实现正在从各自分支合并进 `main`，合并完成后统一放入 `src/`，
由主程序按模块调用。当前已合并：

| 板块 | 负责人 | 交付文件 | 对外接口 |
|---|---|---|---|
| 1 音频前期处理 | Skywich | `src/preprocess.py`、`src/preprocess_m.py`、`src/demo_preprocess.py` | `preprocess(audio_path, frame_ms=25, hop_ms=10) -> dict` |
| 2 音频时域处理 | banS | 待生成 `src/segment_notes.py` | `segment_notes(data_dict) -> list[np.ndarray]` |
| 3 音频频域处理 | 天启 | `calc_goertzel_spectrum.py`、`tests/test_m3.py`、`docs/M3/` | `calc_goertzel_spectrum(note_signal, sr, target_freqs) -> np.ndarray` |
| 4 匹配滤波与判决 | saku | 合并中 | `match_filter_decision(S_i, templates) -> (idx, max_corr)` |
| 5 GUI 与标准音 | FeO | 合并中 | `RecognitionGUI` / `launch_gui` |

模块 1 说明见 [docs/音频前期处理脚本计划.md](docs/音频前期处理脚本计划.md)；
模块 3 的原理、代码讲解、用法见 [docs/M3/README.md](docs/M3/README.md)。
合并完成后所有模块统一迁入 `src/`，由 `src/main.py` 串联。

## 文件

- `demo.py`：完整可运行的单音 + 乐句识别 Demo（组长的参考实现，仅依赖 numpy）
- `calc_goertzel_spectrum.py`：模块 3（合并后迁入 `src/`）
- `src/`：各板块模块（合并完成后统一放这里）
- `data/`：测试音频与标准音数据
- `tests/`：单元自检
- `requirements.txt`：Windows 环境依赖
- `.venv/`：Windows 虚拟环境，不要提交到 git
