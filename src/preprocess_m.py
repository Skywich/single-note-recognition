# -*- coding: utf-8 -*-
"""preprocess_m.py —— 模块 1（M1）历史文件名的兼容入口。

组内原始分支里 `preprocess_m.py` 是“规范实现”，`preprocess.py` 是带逐行注释的
参考实现，两者算法完全一致（仅变量名与报错文案不同）。合并进 main 时统一保留
一份实现：`src/preprocess.py`。本文件只做转发，保证旧文档/旧脚本里的
`from preprocess_m import preprocess` 仍然可用。

对外接口与 `preprocess.py` 完全相同：
    preprocess(audio_path, frame_ms=25.0, hop_ms=10.0) -> dict
"""

from preprocess import preprocess  # noqa: F401  (re-export)

__all__ = ["preprocess"]


if __name__ == "__main__":
    # 兼容旧的命令行自检：py src\preprocess_m.py <wav文件路径>
    import sys

    if len(sys.argv) != 2:
        print("用法：python src\\preprocess_m.py <wav文件路径>")
        raise SystemExit(1)

    import numpy as np

    ctx = preprocess(sys.argv[1])
    for key, value in ctx.items():
        if isinstance(value, np.ndarray):
            print(f"{key:10s} shape={value.shape} dtype={value.dtype}")
        else:
            print(f"{key:10s} {value}")
    print(f"{'峰值':10s} {float(np.max(np.abs(ctx['y_raw'])))}")
