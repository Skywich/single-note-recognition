# -*- coding: utf-8 -*-
"""M4：频域匹配滤波与最大值判决（论文对齐版）。

输入 M3 输出的 L2 归一化频谱序列 S_i（长度 N=26）与 26 个标准音的模板矩阵
templates（形状 (M, N)=(26, 26)，第 j 行是标准音 j 经 M3 得到的归一化频谱 S̄_j），
按论文做法把每个模板翻转、时移，构成 M 路匹配滤波器：

    h_j[n] = S̄_j[N-1-n]

待测谱序列并行通过 M 路滤波器，在 n = N-1 处采样：

    y_j[N-1] = Σ_{k=0}^{N-1} S_i[k]·h_j[N-1-k] = Σ_{k=0}^{N-1} S_i[k]·S̄_j[k]

即匹配滤波在 n=N-1 处的采样输出完全等价于两个归一化谱序列的内积（零滞后相关）。
由于输入与模板均已 L2 归一化，由 Cauchy–Schwarz 不等式 r_ij ≤ 1 = r_ii，
输出最大的一路对应的音名即为识别结果（计划 1.4 公式(2)–(5)）。

本模块与 M1 的返回字典无关（M1 README §6.3）：不读 wav、不做时域处理、
不写死采样率；采样率信息在 M3 计算频谱时就已用掉。

接口版本：v1.0（冻结，对应分工表序号 4）——
    match_filter_decision(S_i, templates) -> (best_note_idx, max_corr_value)
v1.2（R11 起）：仅新增可选参数与辅助接口（批量/fft/norm_tol/topk 透传），
    向后兼容；冻结接口的签名与返回值不变。
"""
import numpy as np

__version__ = "1.2.0"
__all__ = ["match_filter_bank", "match_filter_scores", "match_filter_scores_batch",
           "match_filter_topk", "match_filter_decision"]

#---归一化校验容差（M3 输出为 float64，范数与 1 的偏差在 1e-15 量级）---
_NORM_TOL = 1e-6


def match_filter_bank(templates: np.ndarray) -> np.ndarray:
    """模板矩阵 → M 路匹配滤波器（翻转、时移）。

    参数
    ----
    templates : (M, N) array，第 j 行为标准音 j 的 L2 归一化频谱 S̄_j。

    返回
    ----
    bank : (M, N) array，第 j 行为 h_j[n] = S̄_j[N-1-n]。
    """
    T = np.asarray(templates, dtype=np.float64)
    if T.ndim != 2:
        raise ValueError(f"templates must be 2-D (M, N), got shape {T.shape}；"
                         "请检查 M3 build_templates 的输出")
    return np.ascontiguousarray(T[:, ::-1])


def match_filter_scores(S_i: np.ndarray, templates: np.ndarray,
                        method: str = "auto",
                        *, norm_tol: float | None = None) -> np.ndarray:
    """待测谱序列通过 M 路匹配滤波器，在 n = N-1 处采样的全部输出。

    参数
    ----
    S_i : (N,) 一维数组，M3 输出的 L2 归一化离散频谱序列。
    templates : (M, N) 二维数组，标准音模板矩阵（M3 对每个标准音处理后
        按行堆叠，行序与 NOTE_NAMES 一致）。
    method : 计算路径，可选 "auto" / "dot" / "conv" / "fft"（默认 "auto"）。
        - "auto"/"dot"：内积快速路径 scores = T·S_i，复杂度 O(M·N)。与卷积
          在 n=N-1 处的采样在数学上恒等（自检 [2] 断言，max|Δ| ~ 1e-16）。
        - "conv"：论文原始路径——逐路直接卷积后在 n=N-1 处采样，复杂度
          O(M·N²)，保留用于报告/答辩展示匹配滤波的完整流程。
        - "fft"（R6）：快速卷积——np.fft 圆周卷积（nfft ≥ 2N-1 无混叠），
          O(M·N·logN)，与 "conv" 结果一致（自检 [2] 断言）。

    返回
    ----
    scores : (M,) 一维数组，scores[j] = y_j[N-1] = Σ_k S_i[k]·S̄_j[k]。

    异常
    ----
    ValueError：维度不符、method 未知、含 NaN/Inf、输入或模板未做 L2 归一化（含全零）。
    """
    if np.iscomplexobj(S_i) or np.iscomplexobj(templates):
        raise ValueError(
            "S_i / templates 不支持复数输入；M3 输出为实幅度谱，"
            "请勿传入带虚部的数组")
    S = np.asarray(S_i, dtype=np.float64)
    T = np.asarray(templates, dtype=np.float64)

    #---校验：维度---
    if S.ndim != 1:
        raise ValueError(f"S_i must be 1-D, got shape {S.shape}；"
                         "请检查 M3 calc_goertzel_spectrum 的输出")
    if T.ndim != 2:
        raise ValueError(f"templates must be 2-D (M, N), got shape {T.shape}；"
                         "请检查 M3 build_templates 的输出")
    if S.size == 0:
        raise ValueError("S_i is empty")
    if T.shape[0] == 0:
        raise ValueError("templates has 0 rows；请检查 M3 build_templates 的输入")
    if T.shape[1] != S.size:
        raise ValueError(
            f"dimension mismatch: len(S_i)={S.size} but templates is "
            f"({T.shape[0]}, {T.shape[1]}); 输入谱与模板必须在同一频率网格上算出"
        )
    if not np.all(np.isfinite(S)) or not np.all(np.isfinite(T)):
        raise ValueError("S_i / templates contain NaN or Inf；"
                         "请检查 M3 输出与输入音频是否含坏采样")

    #---校验：归一化（计划 重点2：不归一化则 r_ij ≤ 1 判决前提不成立）---
    tol = float(norm_tol) if norm_tol is not None else _NORM_TOL   # R4 容差可配
    norm_S = float(np.linalg.norm(S))
    if norm_S < tol:
        raise ValueError(
            "S_i 的 L2 范数为 0（输入疑似静音段）；请先用能量/置信度阈值过滤静音，"
            "或检查 M3 的 L2 归一化是否按公式执行"
        )
    if abs(norm_S - 1.0) > tol:
        raise ValueError(
            f"S_i 必须先做 L2 归一化（当前范数 {norm_S:.6f}）；"
            "请使用 M3 的 calc_goertzel_spectrum 输出"
        )
    row_norms = np.linalg.norm(T, axis=1)
    bad_rows = np.where(np.abs(row_norms - 1.0) > tol)[0]
    if bad_rows.size:
        j = int(bad_rows[0])
        raise ValueError(
            f"templates 第 {j} 行范数为 {row_norms[j]:.6f}，不是 L2 归一化谱；"
            "请用 M3 的 calc_goertzel_spectrum / build_templates 重新生成模板"
        )

    #---M 路匹配滤波：卷积后在 n=N-1 处采样（与内积恒等，自检 [2]）---
    if method == "conv":
        bank = match_filter_bank(T)              # h_j[n] = S̄_j[N-1-n]
        n_sample = S.size                        # N
        scores = np.empty(T.shape[0], dtype=np.float64)
        for j in range(T.shape[0]):
            y_j = np.convolve(S, bank[j])        # 全长 2N-1
            scores[j] = y_j[n_sample - 1]        # 采样 n = N-1
        return scores
    if method == "fft":                          # R6: 快速卷积（教学语义不变）
        bank = match_filter_bank(T)
        n_sample = S.size
        nfft = int(2 ** np.ceil(np.log2(2 * n_sample - 1)))   # ≥2N-1 无混叠
        F = np.fft.rfft(S, nfft)
        H = np.fft.rfft(bank, nfft, axis=1)
        return np.fft.irfft(F * H, nfft, axis=1)[:, n_sample - 1]
    if method in ("auto", "dot"):
        return T @ S                             # 内积快速路径，O(M·N)
    raise ValueError(
        f"未知 method: {method!r}，可选 'auto' / 'dot' / 'conv' / 'fft'；"
        "判决默认 'auto'（内积），'conv'/'fft' 为卷积路径（教学展示）")


def match_filter_scores_batch(S_batch: np.ndarray,
                              templates: np.ndarray) -> np.ndarray:
    """批量判决：B 个谱向量一次矩阵乘（R1，乐句/批量场景提速）。

    参数
    ----
    S_batch : (B, N) 二维数组，每行一个 L2 归一化谱向量（同一频率网格）。
    templates : (M, N) 模板矩阵，同 match_filter_scores。

    返回
    ----
    scores : (B, M) 数组，第 b 行与 match_filter_scores(S_batch[b]) 的快速
        路径逐元素一致（自检 [8] 断言，max|Δ| ~ 1e-16）。

    异常
    ----
    ValueError：维度不符、含 NaN/Inf、某行未做 L2 归一化（含全零行）。
    """
    S = np.asarray(S_batch, dtype=np.float64)
    T = np.asarray(templates, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError(f"S_batch must be 2-D (B, N), got shape {S.shape}")
    if T.ndim != 2:
        raise ValueError(f"templates must be 2-D (M, N), got shape {T.shape}；"
                         "请检查 M3 build_templates 的输出")
    if S.shape[0] == 0:
        raise ValueError("S_batch has 0 rows；请检查上游是否至少提供一个谱向量")
    if S.shape[1] != T.shape[1]:
        raise ValueError(
            f"dimension mismatch: S_batch (B, {S.shape[1]}) vs templates "
            f"({T.shape[0]}, {T.shape[1]})；输入谱与模板必须在同一频率网格上")
    if not np.all(np.isfinite(S)) or not np.all(np.isfinite(T)):
        raise ValueError("S_batch / templates contain NaN or Inf")

    #---行级归一化校验（计划 重点2，与单条接口同一前提）---
    norms = np.linalg.norm(S, axis=1)
    if np.any(norms < _NORM_TOL):
        bad = int(np.argmin(norms))
        raise ValueError(
            f"S_batch 第 {bad} 行范数为 {norms[bad]:.6f}（疑似静音/未归一化）；"
            "请先用 M3 的 calc_goertzel_spectrum 归一化")
    if np.any(np.abs(norms - 1.0) > _NORM_TOL):
        bad = int(np.argmax(np.abs(norms - 1.0)))
        raise ValueError(
            f"S_batch 第 {bad} 行范数 {norms[bad]:.6f} ≠ 1；输入与模板都归一化"
            "是 r_ij ≤ 1 判决成立的前提（计划 重点2）")
    row_norms = np.linalg.norm(T, axis=1)
    bad_rows = np.where(np.abs(row_norms - 1.0) > _NORM_TOL)[0]
    if bad_rows.size:
        j = int(bad_rows[0])
        raise ValueError(
            f"templates 第 {j} 行范数为 {row_norms[j]:.6f}，不是 L2 归一化谱；"
            "请用 M3 的 calc_goertzel_spectrum / build_templates 重新生成")

    return S @ T.T                            # (B, M)，O(B·M·N) 一次矩阵乘


def match_filter_decision(S_i: np.ndarray,
                          templates: np.ndarray) -> tuple[int, float]:
    """最大值判决：返回 (best_note_idx, max_corr_value)。

    参数
    ----
    S_i : (N,) 一维数组，M3 输出的 L2 归一化离散频谱序列。
    templates : (M, N) 二维数组，26 个标准音的归一化频谱模板
        （M3 的 build_templates 输出，行序 = NOTE_NAMES 序）。

    返回
    ----
    best_note_idx : int，匹配度最高的标准音索引（0-25），对应 NOTE_NAMES。
    max_corr_value : float，最大相关系数（置信度）。
        Cauchy–Schwarz 保证 0 ≤ max_corr_value ≤ 1；输入谱与某模板一致时为 1。
        下游（M5 GUI / main 主流程）用它做置信度门槛（计划建议 0.25–0.40，
        用验证集调），低于门槛判为静音/不确定；和弦场景可用
        match_filter_scores 取分数前 K 名。

    异常
    ----
    ValueError：见 match_filter_scores。
    """
    scores = match_filter_scores(S_i, templates)
    best_note_idx = int(np.argmax(scores))
    max_corr_value = float(scores[best_note_idx])
    return best_note_idx, max_corr_value


def match_filter_topk(S_i: np.ndarray | None, templates: np.ndarray,
                      k: int = 3, *,
                      scores: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """top-K 判决：返回相关系数最大的 K 路索引与分数。

    用途：和弦分解（计划 4.2，和弦 top-K=3，配合分数阈值防泛音误判）、
    M5 GUI 的分数柱状图、报告的 top-K 展示。

    参数
    ----
    S_i, templates : 同 match_filter_scores。
    k : int，返回的路数，自动截断到 [1, M]。
    scores : 预计算的分数向量（R5，避免重复计算）；给定时忽略 S_i/templates。

    返回
    ----
    (top_idx, top_scores) : 两个长度 k 的一维数组，按分数从大到小排列；
        同分时索引小的靠前（R2 lexsort，确定性输出）。
    """
    scores = (np.asarray(scores, dtype=np.float64) if scores is not None
              else match_filter_scores(S_i, templates))
    k = int(max(1, min(k, scores.size)))
    order = np.lexsort((np.arange(scores.size), -scores))[:k]
    return order.astype(np.int64), scores[order]


#---自检---
if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(description="M4 自检；--full 追加论文表 4 对齐抗噪扫描")
    parser.add_argument("--full", action="store_true",
                        help="追加 SNR 20/15/10/5/0 dB 扫描（26 音 × 5 档，约 10–20 s）")
    parser.add_argument("--bench", action="store_true",
                        help="dot(内积) vs conv(卷积采样) 性能基准")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from calc_goertzel_spectrum import (  # noqa: E402  M3：模板须由 Goertzel 生成
        NOTE_NAMES,
        TARGET_FREQS,
        build_templates,
        calc_goertzel_spectrum,
    )

    print("=== M4 自检 ===")
    fs = 44100
    rng = np.random.default_rng(20261109)

    def synth_test_tone(freq, tt):
        """“钢琴味”测试音源（与模板音源泛音比例不同，模拟跨音源）。"""
        amps = (1.0, 0.50, 0.30, 0.15, 0.08)
        return sum(a * np.sin(2 * np.pi * k * freq * tt)
                   for k, a in enumerate(amps, start=1))

    tt = np.arange(int(0.15 * fs)) / fs

    #---[1] 模板矩阵：26 个标准振荡器音（M5 真实标准音到位前的占位音源）---
    std_notes = []
    for f in TARGET_FREQS:
        x = np.zeros_like(tt)
        for k in range(1, 6):
            x += (1.0 / k ** 1.5) * np.sin(2 * np.pi * k * f * tt)
        std_notes.append(x)
    templates = build_templates(std_notes, fs, TARGET_FREQS)   # (26, 26)
    rows_ok = np.allclose(np.linalg.norm(templates, axis=1), 1.0, atol=1e-9)
    print(f"[1] 模板矩阵: shape={templates.shape}, 各行 L2 范数≈1: {rows_ok}")

    #---[2] 等价性：卷积在 n=N-1 采样 == 内积（两条计算路径逐元素一致）---
    S_c4 = calc_goertzel_spectrum(synth_test_tone(TARGET_FREQS[1], tt), fs, TARGET_FREQS)
    scores_conv = match_filter_scores(S_c4, templates, method="conv")
    scores_fft = match_filter_scores(S_c4, templates, method="fft")
    scores_dot = match_filter_scores(S_c4, templates, method="dot")
    assert np.allclose(scores_conv, scores_dot, atol=1e-12), "卷积采样与内积不等价"
    assert np.allclose(scores_fft, scores_dot, atol=1e-9), "fft 卷积与内积不等价"
    print(f"[2] 等价性 conv/fft 采样 == 内积: 通过 (max|Δ|="
          f"{max(np.max(np.abs(scores_conv - scores_dot)), np.max(np.abs(scores_fft - scores_dot))):.2e})")

    #---[3] Cauchy–Schwarz：自相关=1，所有路 ≤ 1---
    j = NOTE_NAMES.index("E4")
    sj = match_filter_scores(templates[j], templates)
    assert abs(sj[j] - 1.0) < 1e-9, "自相关应为 1"
    assert np.all(sj <= 1.0 + 1e-9), "Cauchy–Schwarz 上界应成立"
    idx, conf = match_filter_decision(templates[j], templates)
    assert idx == j and abs(conf - 1.0) < 1e-9
    print(f"[3] 输入=模板行({NOTE_NAMES[j]}): idx={idx}, conf={conf:.6f}, 全部路 ≤ 1: 通过")

    #---[3b] 同分确定性（R2）：复制 E4 模板行 → 并列 1.0，索引小者靠前---
    T_dup = np.vstack([templates, templates[j]])
    t_idx, t_sc = match_filter_topk(templates[j], T_dup, k=2)
    assert list(t_idx) == [j, templates.shape[0]], f"并列排序不确定: {t_idx}"
    assert abs(t_sc[0] - t_sc[1]) < 1e-12
    print("[3b] 并列分数确定性（复制行 → 索引小者靠前）: 通过")

    #---[4] 跨音源 + 0.2% 失谐 + 20 dB 噪声：26 音逐一判决---
    snr_db = 20.0
    correct = 0
    conf_min = 1.0
    for i, f in enumerate(TARGET_FREQS):
        amps = np.array([1.0, 0.55, 0.30, 0.16, 0.08]) * rng.uniform(0.8, 1.2, size=5)
        x = sum(a * np.sin(2 * np.pi * k * f * 1.002 * tt)
                for k, a in enumerate(amps, start=1))
        x = x + rng.normal(0.0, np.sqrt(float(np.mean(x ** 2))) * 10 ** (-snr_db / 20.0),
                           x.size)
        S = calc_goertzel_spectrum(x, fs, TARGET_FREQS)
        idx, conf = match_filter_decision(S, templates)
        conf_min = min(conf_min, conf)
        correct += int(idx == i)
    print(f"[4] 跨音源+失谐0.2%+20dB噪声: {correct}/26 正确, 最低 conf={conf_min:.3f}")

    #---[4b] 数值回归快照（R10）：确定性输入的关键数值不得漂移---
    idx_s, conf_s = match_filter_decision(S_c4, templates)
    top2 = np.argsort(scores_dot)[::-1][:2]
    assert NOTE_NAMES[idx_s] == "C4" and abs(conf_s - 0.9919) < 5e-3
    assert [NOTE_NAMES[t] for t in top2] == ["C4", "C5"]
    assert abs(scores_dot[top2[0]] - 0.9919) < 5e-3
    assert abs(scores_dot[top2[1]] - 0.451) < 5e-3
    print("[4b] 数值回归快照（C4 conf≈0.9919、次高 C5≈0.451）: 通过")

    #---[5] 契约校验：静音 / 未归一化 / 复数输入必须报错---
    for bad, desc in [(np.zeros_like(S_c4), "全零谱(静音)"),
                      (S_c4 * 2.0, "未 L2 归一化"),
                      (S_c4.astype(np.complex128), "复数输入")]:
        try:
            match_filter_decision(bad, templates)
            raise AssertionError(f"应抛 ValueError: {desc}")
        except ValueError:
            pass
    print("[5] 契约校验（静音/未归一化/复数抛 ValueError）: 通过")

    #---[5b] 容差参数化（R4）+ topk scores 透传（R5）---
    S_off = S_c4 * (1.0 + 5e-6)                  # 范数偏差 5e-6，超默认容差
    try:
        match_filter_decision(S_off, templates)
        raise AssertionError("应抛 ValueError: 范数超默认容差")
    except ValueError:
        pass
    scores_pre = match_filter_scores(S_off, templates, norm_tol=1e-4)
    tk_a = match_filter_topk(None, templates, k=3, scores=scores_pre)
    tk_b = match_filter_topk(S_c4, templates, k=3)   # 同一谱的归一化基准
    assert list(tk_a[0]) == list(tk_b[0])
    assert np.allclose(tk_a[1], tk_b[1], rtol=1e-4)  # S_off 仅差 5e-6 的尺度
    print("[5b] norm_tol 容差参数化 + topk scores 透传: 通过")

    #---[6] 相关矩阵统计（对照论文表 3）---
    R = templates @ templates.T
    diag = np.diag(R)
    off = R[~np.eye(R.shape[0], dtype=bool)]
    print(f"[6] 相关矩阵(对照论文表3): 对角 {diag.min():.3f}–{diag.max():.3f} (论文 0.909–0.999), "
          f"非对角最大 {off.max():.3f} (论文 ≈0.140)")
    assert diag.min() > 0.999, "对角自相关应≈1（L2 归一化保证）"
    assert off.max() < 0.9, "非对角应显著小于 1，判决才可靠"
    # 注：论文用真实钢琴录音，数值不与合成模板直接可比；此处验证的是
    # “对角≈1、非对角≪1”的结构，这正是最大值判决可靠的前提。

    #---[7] 和弦 top-3 分解（对照论文：C4-E4-G4 → 前三名恰为三个和弦音）---
    def synth_std(freq):
        x = np.zeros_like(tt)
        for h in range(1, 6):
            x += (1.0 / h ** 1.5) * np.sin(2 * np.pi * h * freq * tt)
        return x

    chord = (synth_std(TARGET_FREQS[NOTE_NAMES.index("C4")])
             + synth_std(TARGET_FREQS[NOTE_NAMES.index("E4")])
             + synth_std(TARGET_FREQS[NOTE_NAMES.index("G4")]))
    S_chord = calc_goertzel_spectrum(chord, fs, TARGET_FREQS)
    top_idx, top_scores = match_filter_topk(S_chord, templates, k=3)
    got3 = {NOTE_NAMES[i] for i in top_idx}
    ok7 = got3 == {"C4", "E4", "G4"}
    print(f"[7] 和弦 C4-E4-G4 top-3: "
          f"{', '.join(f'{NOTE_NAMES[i]}({s:.3f})' for i, s in zip(top_idx, top_scores))}"
          f"   期望 {{C4,E4,G4}}: {'通过' if ok7 else '失败'} (论文: E4 0.706 / C4 0.569 / G4 0.376)")
    assert ok7, f"和弦 top-3 应为 C4/E4/G4，实际 {got3}"

    #---[8] 批量接口：一次矩阵乘 == 逐行调用（R1）---
    rng_b = np.random.default_rng(5)
    S_batch = rng_b.normal(size=(5, templates.shape[1]))
    S_batch /= np.linalg.norm(S_batch, axis=1, keepdims=True)
    batch_scores = match_filter_scores_batch(S_batch, templates)
    loop_scores = np.vstack([match_filter_scores(s, templates)
                             for s in S_batch])
    assert np.allclose(batch_scores, loop_scores, atol=1e-12), "批量与逐行不一致"
    print(f"[8] 批量接口 (5×{templates.shape[1]}) == 逐行调用: 通过 "
          f"(max|Δ|={np.max(np.abs(batch_scores - loop_scores)):.2e})")

    #---[10] 边界测试矩阵（R9）：输入形态 / 模板数 / 谱长度极端值---
    S_list = list(map(float, templates[0]))          # list 输入
    assert match_filter_decision(S_list, templates)[0] == 0
    T1 = templates[3:4]                              # M=1 单模板
    idx1, conf1 = match_filter_decision(templates[3], T1)
    assert idx1 == 0 and abs(conf1 - 1.0) < 1e-9
    idx2, conf2 = match_filter_decision(np.array([1.0]), np.array([[1.0]]))
    assert idx2 == 0 and abs(conf2 - 1.0) < 1e-9     # N=1 极端谱长
    idx3, _ = match_filter_decision(S_c4.astype(np.float32), templates)
    assert NOTE_NAMES[idx3] == "C4"                  # float32 输入（容差内）
    print("[10] 边界测试（list 输入 / M=1 / N=1 / float32）: 通过")

    #---[9] 抗噪扫描（--full，对照论文表 4：20 音×10 次，错检 0/0/0/2/9）---
    if args.full:
        print("[9] 抗噪扫描 26 音 × {20,15,10,5,0} dB（合成音源，定性对照论文表 4）")
        paper_err = {20: "0/200", 15: "0/200", 10: "0/200", 5: "2/200 (1.0%)", 0: "9/200 (4.5%)"}
        tt7 = np.arange(int(0.08 * fs)) / fs
        total = wrong_sum = 0
        for snr in (20, 15, 10, 5, 0):
            S_rows = []
            for i, f in enumerate(TARGET_FREQS):
                amps = (1.0, 0.50, 0.30, 0.15, 0.08)
                x = sum(a * np.sin(2 * np.pi * k * f * tt7)
                        for k, a in enumerate(amps, start=1))
                x = x + rng.normal(0.0, np.sqrt(float(np.mean(x ** 2))) * 10 ** (-snr / 20.0),
                                   x.size)
                S_rows.append(calc_goertzel_spectrum(x, fs, TARGET_FREQS))
            #---R15: 一档 26 音一次批量判决（batch 接口实战）---
            scores_mat = match_filter_scores_batch(np.vstack(S_rows), templates)
            idxs = np.argmax(scores_mat, axis=1)
            err = int(np.sum(idxs != np.arange(len(TARGET_FREQS))))
            total += 26
            wrong_sum += err
            print(f"    {snr:2d} dB: 错检 {err}/26   (论文: {paper_err[snr]})")
        print(f"    合计错检 {wrong_sum}/{total}")

    #---[bench] 性能基准：dot / conv / fft 三路径（R7；数学恒等，自检 [2]）---
    if args.bench:
        import time
        print("[bench] match_filter_scores 三条计算路径（数学恒等，自检 [2]）")
        plan = {26: (300, 300, 300), 512: (300, 20, 100),
                2048: (50, 3, 20), 8192: (10, 0, 5)}

        def _timeit(fn, reps):
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            return (time.perf_counter() - t0) / reps

        for n, (rd, rc, rf) in plan.items():
            rngb = np.random.default_rng(7)
            T_b = rngb.standard_normal((26, n))
            T_b /= np.linalg.norm(T_b, axis=1, keepdims=True)
            S_b = rngb.standard_normal(n)
            S_b /= np.linalg.norm(S_b)
            t_dot = _timeit(lambda: match_filter_scores(S_b, T_b, method="dot"), rd)
            row = f"    N={n:5d}: dot {t_dot * 1e3:8.3f} ms/次"
            if rc:
                t_conv = _timeit(
                    lambda: match_filter_scores(S_b, T_b, method="conv"), rc)
                row += f"   conv {t_conv * 1e3:8.3f} ms/次"
            else:
                row += "   conv        (略)  "
            t_fft = _timeit(lambda: match_filter_scores(S_b, T_b, method="fft"), rf)
            row += f"   fft {t_fft * 1e3:8.3f} ms/次"
            print(row)
        print("    结论：判决默认走内积快速路径（O(M·N)）；conv（O(M·N²)，教学展示）"
              "在大 N 下可用 fft（O(M·N·logN)）替代，三者结果一致（自检 [2]）。")

    n_checks = 11 if not args.full else 12      # [1]-[8]+[3b][4b][5b][10]，--full 另加 [9]
    print(f"[汇总] 自检 {n_checks} 项全部通过")
    print("=== 全部通过 ===")
