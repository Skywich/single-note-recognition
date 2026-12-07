# -*- coding: utf-8 -*-
"""信号与系统课程项目 —— 五个板块的模块包。

板块与文件对应关系（《信号与系统课程项目计划 v1.0.6》第 5 节）：

    板块 1  音频前期处理        preprocess.py              成员 1 / Skywich
    板块 2  音频时域处理        segment_notes.py           成员 2 / banS
    板块 3  音频频域处理        calc_goertzel_spectrum.py  成员 3 / 天启
    板块 4  匹配滤波与判决      match_filter_decision.py   成员 4 / saku
    板块 5  GUI 与标准音        gui.py / build_templates.py 成员 5 / FeO

主程序入口：`python -m src.main`（见 src/main.py）。

注意：各模块内部使用平铺导入（`from preprocess import preprocess`），因为组员
原始代码就是按“同目录文件”组织的；`src/main.py` 会把 `src/` 加入 sys.path，
直接运行 `python src/main.py` 或 `python -m src.main` 都能工作。
"""
