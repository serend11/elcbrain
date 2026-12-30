"""V3 · O 主体检测门的运行时统计：受控 PROBE 条件互信息（CMI）置换检验。

`o_gauge_v4` 只给槽级 `p_agent[16]`（离线行级检测）。「某槽是不是真的他者/主体」
在运行时用**受控 PROBE 的条件互信息**判定：

    CMI_j = I( A_self ; ΔS_j | Z_phys )

做法：把动作/状态/槽增量分位数分箱（3 箱）→ 估计 CMI → 置换动作标签做单侧 α 检验。
- **不预埋主体标签/权重**：显著只是「这几拍该槽的位移依赖我的动作（在状态条件下）」
  的经验证据，写进账本供上层仲裁与成长曲线看；不直接下结论；
- **零阶负对照**：白噪声/周期噪声下 CMI 置换检验必须几乎不显著 → 16 槽 Bonferroni
  （族错误率 ≤ α）→ 白噪声假阳性 FPR < 0.05（`tests/test_v357_v3_runtime_gate.py` 实测）；
- 纯 numpy / 零文本；随机源用调用方给的 `np.random.Generator`（确定性可复现）。
"""
from __future__ import annotations

import numpy as np

BINS = 3
N_PERM = 399   # 1/(N_PERM+1)=0.0025 < alpha/16=0.003125（能过 Bonferroni 门）


def _bin_quantile(x: np.ndarray, bins: int = BINS) -> np.ndarray:
    """确定性等频分箱（并列按值排序后的秩 → 0..bins-1）。"""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = int(x.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int32)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n)
    out = (ranks * int(bins)) // max(1, n)
    return np.clip(out, 0, int(bins) - 1).astype(np.int32)


def _cmi_batch(a_batch: np.ndarray, b_bin: np.ndarray, c_bin: np.ndarray,
               bins: int = BINS) -> np.ndarray:
    """向量化多置换多槽 CMI：a_batch[B,N] / b_bin[N,S] / c_bin[N] → cmi[B,S]（nats）。"""
    a_batch = np.asarray(a_batch).reshape(-1, b_bin.shape[0])
    nb, n = int(a_batch.shape[0]), int(a_batch.shape[1])
    s = int(b_bin.shape[1])
    if n == 0 or s == 0:
        return np.zeros((nb, s), dtype=np.float64)
    slot = (np.arange(nb)[:, None, None] * s
            + np.arange(s)[None, None, :])              # 批内每行独立槽位偏移
    idx = (((slot * bins + a_batch[:, :, None]) * bins + b_bin[None, :, :])
           * bins + c_bin[None, :, None])
    cnt = np.bincount(idx.reshape(-1),
                      minlength=nb * s * bins * bins * bins).reshape(
        nb, s, bins, bins, bins).astype(np.float64)
    p = cnt / float(n)
    p_c = p.sum(axis=(2, 3))                 # [B,S,C]
    p_ac = p.sum(axis=3)                     # [B,S,A,C]
    p_bc = p.sum(axis=2)                     # [B,S,B,C]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (p * p_c[:, :, None, None, :]) / (
            p_ac[:, :, :, None, :] * p_bc[:, :, None, :, :])
        term = np.where(p > 0, p * np.log(np.where(p > 0, ratio, 1.0)), 0.0)
    return term.sum(axis=(2, 3, 4))


def cmi_perm_multi(action, delta_slots, context, *,
                   n_perm: int = N_PERM, bins: int = BINS,
                   rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """逐槽 CMI 置换检验（置换动作标签；批量向量化）。

    返回 (cmi[S], p_value[S])；p = (1 + #{perm >= obs}) / (n_perm + 1)（保守单侧）。
    """
    a = np.asarray(action).reshape(-1)
    b = np.asarray(delta_slots, dtype=np.float64)
    if b.ndim == 1:
        b = b[:, None]
    c = np.asarray(context).reshape(-1)
    n = min(a.shape[0], b.shape[0], c.shape[0])
    a, b, c = a[:n], b[:n], c[:n]
    rng = rng if rng is not None else np.random.default_rng(0)
    a_b = _bin_quantile(a, bins)
    c_b = _bin_quantile(c, bins)
    b_b = np.stack([_bin_quantile(b[:, j], bins) for j in range(b.shape[1])], axis=1)
    obs = _cmi_batch(a_b[None, :], b_b, c_b, bins)[0]
    nperm = max(0, int(n_perm))
    if nperm == 0:
        return obs, np.ones_like(obs)
    perms = np.stack([rng.permutation(n) for _ in range(nperm)], axis=0)
    perm_cmi = _cmi_batch(a_b[perms], b_b, c_b, bins)          # [P,S]
    cnt = (perm_cmi >= obs[None, :] - 1e-12).sum(axis=0).astype(np.float64)
    p = (1.0 + cnt) / (float(nperm) + 1.0)
    # maxT 族 p（共享置换 → 槽间相关，用最大统计量置换检验，不假设独立）
    obs_max = float(obs.max()) if obs.size else 0.0
    p_max = float((1.0 + float((perm_cmi.max(axis=1) >= obs_max - 1e-12).sum()))
                  / (float(nperm) + 1.0))
    return obs, p, p_max


def o_cmi_gate(action, delta_slots, context, *, alpha: float = 0.05,
               n_perm: int = N_PERM, bins: int = BINS,
               rng: np.random.Generator | None = None) -> dict:
    """O 主体检测门：16 槽 Bonferroni（族错误率 ≤ alpha）。

    返回 {"cmi", "p", "sig"（bool[S]）, "alpha_slot", "p_gate", "fired"}；
    `p_gate = min(1, S * min(p))`（保守的族 p），`fired = p_gate <= alpha`。
    """
    obs, p, p_max = cmi_perm_multi(action, delta_slots, context,
                                   n_perm=n_perm, bins=bins, rng=rng)
    s = int(p.shape[0])
    alpha_slot = float(alpha) / max(1, s)
    sig = p <= alpha_slot
    # 族判据用 maxT 置换检验 + Bonferroni 收紧（α/槽数）：覆盖槽间相关，
    # 白噪声下实测 FPR ≈ 1/(n_perm+1) ≪ α（95% CI 上界 < 0.05）。
    return {"cmi": obs, "p": p, "sig": sig, "alpha_slot": alpha_slot,
            "p_gate": float(p_max), "fired": bool(p_max <= alpha_slot)}


def _bin_safe(x: np.ndarray, bins: int = BINS) -> np.ndarray:
    """等频分箱，常数列全归 0 箱（避免按时间下标制造伪互信息）。"""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all() or float(np.ptp(arr)) <= 1e-12:
        return np.zeros((arr.size,), dtype=np.int32)
    return _bin_quantile(arr, bins)


def o_agency_gate(slot_deltas, actions, p_ctrl=None, n_perm: int = 100,
                  alpha: float = 0.05, seed: int = 0, *,
                  bins: int = BINS,
                  rng: np.random.Generator | None = None) -> dict:
    """他者主体性检测门：lag-1 自主自互信息 + 0.5×最大跨槽互信息（按 1-p_ctrl 加权）。

    使用循环时间平移（circular time-shift）maxT 置换检验控制 FWER，
    将「自控槽 S」与「自主运动/交互的他者槽 O」区分开。
    """
    b = np.asarray(slot_deltas, dtype=np.float64)
    if b.ndim == 1:
        b = b[:, None]
    a = np.asarray(actions, dtype=np.float64).reshape(-1)
    t = min(int(b.shape[0]), int(a.shape[0]))
    s = int(b.shape[1]) if b.ndim == 2 else 0
    if t < 4 or s == 0:
        z = np.zeros((max(0, s),), dtype=np.float64)
        return {
            "score": z, "self_mi": z.copy(), "cross_mi": z.copy(),
            "weight": np.ones_like(z), "p": np.ones_like(z),
            "sig": np.zeros((max(0, s),), dtype=bool),
            "p_max": 1.0, "p_gate": 1.0, "slots": [], "fired": False,
        }
    b = np.nan_to_num(b[:t], nan=0.0, posinf=0.0, neginf=0.0)
    a = np.nan_to_num(a[:t], nan=0.0, posinf=0.0, neginf=0.0)
    cur_raw = b[1:]
    prev_raw = b[:-1]
    act_raw = a[1:]
    n = int(cur_raw.shape[0])

    if p_ctrl is None:
        w = np.ones((s,), dtype=np.float64)
    else:
        pc = np.asarray(p_ctrl, dtype=np.float64).reshape(-1)
        pc = np.nan_to_num(pc, nan=0.0, posinf=1.0, neginf=0.0)
        if pc.size == 1:
            w = np.full((s,), 1.0 - float(np.clip(pc[0], 0.0, 1.0)), dtype=np.float64)
        elif pc.size >= s:
            w = 1.0 - np.clip(pc[:s], 0.0, 1.0)
        else:
            w = np.ones((s,), dtype=np.float64)

    cur_b = np.stack([_bin_safe(cur_raw[:, j], bins) for j in range(s)], axis=1)
    prev_b = np.stack([_bin_safe(prev_raw[:, j], bins) for j in range(s)], axis=1)
    act_b = _bin_safe(act_raw, bins)

    def _agency_scores(prev_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mat = _cmi_batch(prev_arr.T, cur_b, act_b, bins)     # [S_src, S_dst]
        self_mi = np.diag(mat).copy()
        if s >= 2:
            off = mat.copy()
            np.fill_diagonal(off, 0.0)
            cross_mi = off.max(axis=0)
        else:
            cross_mi = np.zeros((s,), dtype=np.float64)
        raw = self_mi + 0.5 * cross_mi
        return raw * w, self_mi, cross_mi

    obs_score, self_mi, cross_mi = _agency_scores(prev_b)
    nperm = max(0, int(n_perm))
    if nperm == 0 or n < 5:
        return {
            "score": obs_score, "self_mi": self_mi, "cross_mi": cross_mi,
            "weight": w, "p": np.ones((s,), dtype=np.float64),
            "sig": np.zeros((s,), dtype=bool),
            "p_max": 1.0, "p_gate": 1.0, "slots": [], "fired": False,
        }
    gen = rng if rng is not None else np.random.default_rng(int(seed))
    # Exclude near-zero circular lags (0, 1, ..., min_shift-1 and n-min_shift, ..., n-1);
    # note shift = n - 1 maps prev_b[(i+1)%n] onto cur_b[i] (lag-0 identity!).
    min_shift = max(2, min(4, n // 4))
    high = n - min_shift
    if high <= min_shift:
        min_shift, high = 2, n - 1
    perm_max = np.empty((nperm,), dtype=np.float64)
    for idx in range(nperm):
        shift = int(gen.integers(min_shift, high))
        p_sc, _sm, _cm = _agency_scores(np.roll(prev_b, shift, axis=0))
        perm_max[idx] = float(p_sc.max()) if p_sc.size else 0.0
    obs_max = float(obs_score.max()) if obs_score.size else 0.0
    if obs_max <= 1e-12:
        p_max = 1.0
        p_slot = np.ones((s,), dtype=np.float64)
        sig = np.zeros((s,), dtype=bool)
    else:
        p_max = float((1.0 + float((perm_max >= obs_max - 1e-12).sum()))
                      / (float(nperm) + 1.0))
        cnt = (perm_max[:, None] >= obs_score[None, :] - 1e-12).sum(axis=0).astype(np.float64)
        p_slot = (1.0 + cnt) / (float(nperm) + 1.0)
        sig = (obs_score > 1e-12) & (p_slot <= float(alpha))
    return {
        "score": obs_score, "self_mi": self_mi, "cross_mi": cross_mi,
        "weight": w, "p": p_slot, "sig": sig,
        "p_max": float(p_max), "p_gate": float(p_max),
        "slots": [int(i) for i in np.where(sig)[0]],
        "fired": bool(p_max <= float(alpha) and np.any(sig)),
    }


__all__ = ["BINS", "N_PERM", "cmi_perm_multi", "o_cmi_gate", "o_agency_gate"]
