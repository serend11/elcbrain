"""内核 ① 门面最小切片（V2b' · P0-2，2026-12-15）：预测抵消门 + 动作绑定。

只做两条"物理最小链路"，不引入任何语义先验：
  1. 预测抵消门（轨道 A）：精度加权残差（2026-12-17 量纲修正，RMS Mahalanobis）
         z_t = sqrt(mean(((z_true − ẑ) / max(|σ̂|, ε))²))
               （训练 logvar lv = log(err_i² + floor) 是逐维残差方差，σ̂ = exp(lv/2)；
               标量 σ̂ 按同方差向量 full(D, σ̂) 处理，避免 √D 跳变）
         e_t = 1 − exp(−z_t) ∈ [0, 1)              （单调饱和映射；B4 的
               cancel_threshold 走 q8 = raw/256，值域 [0, 0.996]，故 e_t 需
               落同一无量纲区间才能比较——旧式 norm/mean(σ) 实测 26 永远
               不可能低于任何可编码的 θ）
     读 B4 单缓存行的 `cancel_threshold`（θ_cancel）：
         e_t <  θ_cancel → 原地抵消，B1 静默（0 B，不向上游发包）
         e_t ≥  θ_cancel → 点火，发稀疏脉冲 B1 帧（≤62 B）
  2. 异步因果绑定（轨道 B）：动作出口登记 `v4_command`（OPEN），
     延迟反馈按 `command_id` 归位（SETTLED，只结算一次）。

模块纯 numpy + stdlib，无文本序列化（在热路径白名单内）。
"""
from __future__ import annotations

import math

import numpy as np

from . import underwater as _uw

DEFAULT_THETA_CANCEL = 1.0
EPS_SIGMA = 1e-6


def residual(z_true, z_hat, sigma_hat, *, eps: float = EPS_SIGMA) -> float:
    """精度加权残差 e_t ∈ [0, 1)（饱和映射后的 RMS Mahalanobis 距离）。

    `z_true`/`z_hat`: 同形状向量（或多维拍展平）；`sigma_hat`: 与 z 同维的
    逐维不确定度（异方差预测器 logvar → σ = exp(lv/2)），或标量（按同方差
    向量 `full(D, σ)` 处理，无 √D 跳变）。
      z_t = sqrt(mean(((z_true − ẑ) / max(|σ̂|, ε))²))
      e_t = 1 − exp(−z_t)                    （单调压缩到 B4 q8 的 [0,1) 值域）
    相同输入 → 0.0；距离越大越接近 1（严格单调）；确定性、无阈值。
    """
    if sigma_hat is None:
        raise ValueError("sigma_hat must not be None")
    zt = np.asarray(z_true, dtype=np.float32).reshape(-1)
    zh = np.asarray(z_hat, dtype=np.float32).reshape(-1)
    if zt.shape != zh.shape or zt.size == 0:
        raise ValueError("z_true and z_hat must be non-empty with same shape")
    if not (np.isfinite(zt).all() and np.isfinite(zh).all()):
        raise ValueError("z_true/z_hat must be finite")
    sg = np.asarray(sigma_hat, dtype=np.float32).reshape(-1)
    if sg.size == 0:
        raise ValueError("sigma_hat must be non-empty")
    if not np.isfinite(sg).all():
        raise ValueError("sigma_hat must be finite")
    diff = (zt - zh).astype(np.float64)
    if sg.size == zt.size:
        sg_safe = np.maximum(np.abs(sg.astype(np.float64)), float(eps))
        z = float(np.sqrt(np.mean((diff / sg_safe) ** 2)))
    elif sg.size == 1:
        scale = max(abs(float(sg[0])), float(eps))
        z = float(np.sqrt(np.mean((diff / scale) ** 2)))
    else:
        scale = max(float(np.linalg.norm(sg.astype(np.float64))), float(eps))
        z = float(np.linalg.norm(diff)) / scale
    if not math.isfinite(z):
        return 1.0
    return float(1.0 - math.exp(-min(max(z, 0.0), 700.0)))


def adaptive_theta(history, *, quantile: float = 0.95, lo: float = 0.05,
                   hi: float = 0.99, min_n: int = 32,
                   default: float = 0.35) -> float:
    """从近期 e_t 历史估计 θ_cancel（在线分位数；不预设语义阈值）。

    样本不足 min_n → 默认常数；否则取 quantile 分位并夹到 B4 q8 可编码区间
    [lo, hi]（hi<1 留出「点火」余量）。纯函数、确定性。
    """
    vals = [float(v) for v in (history or ()) if 0.0 <= float(v) < 1.0]
    if len(vals) < int(min_n):
        return float(default)
    q = float(np.quantile(np.asarray(vals, dtype=np.float32), float(quantile)))
    return float(min(max(q, float(lo)), float(hi)))


def theta_from_b4(b4: bytes) -> float:
    """从 64 B B4 帧读取消抵消/点火阈值 θ_cancel（q8）。"""
    return float(_uw.decode_b4(b4).cancel_threshold)


def cancel_gate(z_true, z_hat, sigma_hat, *, b4: bytes | None = None,
                theta_cancel: float | None = None, pulses=(),
                flags: int = 0) -> dict:
    """预测抵消门：低残差 → B1 静默；高残差 → B1 稀疏脉冲。

    返回 {"e_t", "theta", "cancelled", "b1", "n_pulses"}。
    `pulses` 为 `(channel, patch, delta)` 或 `Pulse` 序列；抵消时一律不发包。
    """
    theta = float(theta_cancel) if theta_cancel is not None else (
        theta_from_b4(b4) if b4 is not None else DEFAULT_THETA_CANCEL)
    e_t = residual(z_true, z_hat, sigma_hat)
    cancelled = bool(e_t < theta)
    if cancelled:
        frame = b""
        n = 0
    else:
        pl = tuple(pulses or ())
        frame = _uw.encode_b1(pl, flags=flags)
        n = len(pl)
    return {"e_t": float(e_t), "theta": float(theta),
            "cancelled": cancelled, "b1": frame, "n_pulses": int(n)}


def slot_residual(s_true, s_ref, *, scale: float | None = None,
                  eps: float = EPS_SIGMA) -> float:
    """槽位空间残差 e_t_slot ∈ [0, 1)（2026-12-18 科学评审定案：突变信号在 ΔS 不在 Δz）。

    12-seed 实测 AUC(ΔS) 0.82–0.90 显著压过 AUC(Δz) 0.58–0.62（p=0.0005, 12/12 seed）。
    `s_true`/`s_ref` 形状相同（如 [16,64]）；`scale` 可由调用方传因果滑动基线（默认取
    ‖s_true‖_F 归一化），经 1 − exp(−r) 压缩到与 B4 q8 相同的 [0, 1) 区间。
    """
    st = np.asarray(s_true, dtype=np.float32).reshape(-1)
    sr = np.asarray(s_ref, dtype=np.float32).reshape(-1)
    if st.shape != sr.shape or st.size == 0:
        raise ValueError("s_true and s_ref must be non-empty with same shape")
    if not (np.isfinite(st).all() and np.isfinite(sr).all()):
        raise ValueError("s_true/s_ref must be finite")
    den = float(scale) if (scale is not None and float(scale) > float(eps)) else float(np.linalg.norm(st))
    r = float(np.linalg.norm(st - sr)) / max(den, float(eps))
    return float(1.0 - np.exp(-r))


def blindspot_alert(e_t: float, theta: float, pain: float, *,
                    pain_hi: float = 0.6) -> bool:
    """盲区触发器（v4.2 §十二 #4）：低潜残差 + 高外源痛感 → 绕过 z_t 从原始 X_t 招魂。

    编码器选择性失明时 `e_t < theta`（潜空间风平浪静），但内核 ③ 收到高外源痛感
    （`pain >= pain_hi`）；返回 True 供调用方触发高优先级原始令牌复核。
    """
    return bool(float(e_t) < float(theta) and float(pain) >= float(pain_hi))


class CusumGate:
    """Page's CUSUM drift detector with frozen post-warmup baseline.

    Estimates (mu0, var0) strictly during warmup (`n < warm`) and then freezes
    the reference baseline during detection — avoiding truncated-core variance
    collapse (from conditioning updates on |z| <= k) and self-blinding under
    gradual/sustained shifts. Call `rebaseline()` explicitly to adapt.
    """

    def __init__(self, *, k: float = 0.5, h: float = 5.0, warm: int = 16,
                 ema: float = 0.05, min_std: float = 1e-3):
        self.k = max(0.0, float(k))
        self.h = max(1e-6, float(h))
        self.warm = max(2, int(warm))
        self.ema = min(max(float(ema), 1e-4), 1.0)
        self.min_std = max(1e-9, float(min_std))
        self.mu0 = 0.0
        self.var0 = 0.0
        self.s_pos = 0.0
        self.s_neg = 0.0
        self.alarm = False
        self.n = 0
        self._buf: list[float] = []

    def reset(self) -> None:
        self.mu0 = 0.0
        self.var0 = 0.0
        self.s_pos = 0.0
        self.s_neg = 0.0
        self.alarm = False
        self.n = 0
        self._buf = []

    def rebaseline(self, samples=None) -> None:
        """Reset CUSUM accumulators and re-enter warmup (or seed from samples)."""
        self.reset()
        if samples is None:
            return
        vals = [float(v) for v in samples if math.isfinite(float(v))]
        if not vals:
            return
        self._buf = vals[-self.warm:]
        self.n = len(vals)
        m = sum(vals) / float(self.n)
        v = (sum((t - m) * (t - m) for t in vals) / float(self.n - 1)
             if self.n >= 2 else 0.0)
        self.mu0 = m
        self.var0 = max(0.0, v)

    def update(self, x: float) -> tuple[bool, float]:
        val = float(x)
        if not math.isfinite(val):
            return bool(self.alarm), float(max(self.s_pos, self.s_neg))
        if self.n < self.warm:
            self._buf.append(val)
            self.n = len(self._buf)
            m = sum(self._buf) / float(self.n)
            v = (sum((t - m) * (t - m) for t in self._buf) / float(self.n - 1)
                 if self.n >= 2 else 0.0)
            self.mu0 = m
            self.var0 = max(0.0, v)
            return False, 0.0
        std0 = max(math.sqrt(max(0.0, self.var0)), self.min_std)
        z = (val - self.mu0) / std0
        cap = max(100.0, self.h * 25.0)
        self.s_pos = min(cap, max(0.0, self.s_pos + z - self.k))
        self.s_neg = min(cap, max(0.0, self.s_neg - z - self.k))
        stat = max(self.s_pos, self.s_neg)
        self.alarm = bool(stat >= self.h)
        self.n += 1
        return bool(self.alarm), float(stat)

    def to_state(self) -> dict:
        return {
            "k": float(self.k), "h": float(self.h),
            "warm": int(self.warm), "ema": float(self.ema),
            "min_std": float(self.min_std),
            "mu0": float(self.mu0), "var0": float(self.var0),
            "s_pos": float(self.s_pos), "s_neg": float(self.s_neg),
            "alarm": bool(self.alarm), "n": int(self.n),
            "buf": [float(v) for v in self._buf[-self.warm:]],
        }

    @classmethod
    def from_state(cls, state: dict | None) -> "CusumGate":
        st = state if isinstance(state, dict) else {}
        g = cls(
            k=float(st.get("k", 0.5)),
            h=float(st.get("h", 5.0)),
            warm=int(st.get("warm", 16)),
            ema=float(st.get("ema", 0.05)),
            min_std=float(st.get("min_std", 1e-3)),
        )
        try:
            mu0 = float(st.get("mu0", 0.0))
            var0 = float(st.get("var0", 0.0))
            sp = float(st.get("s_pos", 0.0))
            sn = float(st.get("s_neg", 0.0))
            if all(math.isfinite(x) for x in (mu0, var0, sp, sn)):
                g.mu0 = mu0
                g.var0 = max(0.0, var0)
                g.s_pos = max(0.0, sp)
                g.s_neg = max(0.0, sn)
            g.alarm = bool(st.get("alarm", False))
            g.n = max(0, int(st.get("n", 0)))
            buf = st.get("buf")
            if isinstance(buf, (list, tuple)):
                g._buf = [float(v) for v in buf if math.isfinite(float(v))][-g.warm:]
        except (TypeError, ValueError):
            g.reset()
        return g


def top_slot_pulses(s_cur, s_ref, max_pulses: int = 4) -> tuple:
    """Select top-k slots with largest nonzero L2 delta as B1-compatible pulses."""
    if s_cur is None or s_ref is None or int(max_pulses) <= 0:
        return ()
    sc = np.asarray(s_cur, dtype=np.float32)
    sr = np.asarray(s_ref, dtype=np.float32)
    if sc.ndim == 3 and sc.shape[0] == 1:
        sc = sc[0]
    if sr.ndim == 3 and sr.shape[0] == 1:
        sr = sr[0]
    if sc.ndim == 1:
        sc = sc[None, :]
    if sr.ndim == 1:
        sr = sr[None, :]
    if sc.shape != sr.shape or sc.ndim != 2 or sc.shape[0] == 0 or sc.shape[1] == 0:
        return ()
    if not (np.isfinite(sc).all() and np.isfinite(sr).all()):
        return ()
    limit = min(int(max_pulses), int(_uw.B1_MAX_PULSES), int(sc.shape[0]))
    diff = (sc - sr).astype(np.float64)
    norms = np.linalg.norm(diff, axis=1)
    active = [(float(norms[i]), i) for i in range(diff.shape[0])
              if math.isfinite(float(norms[i])) and float(norms[i]) > 0.0]
    if not active:
        return ()
    active.sort(key=lambda pair: (-pair[0], pair[1]))
    pulses = []
    for norm_i, idx in active[:limit]:
        row = diff[idx]
        dom_idx = int(np.argmax(np.abs(row)))
        sign = 1 if float(row[dom_idx]) >= 0.0 else -1
        mag = int(round(min(127.0, max(1.0, norm_i * 16.0))))
        pulses.append((1, idx & 0xFFFF, sign * mag))
    return tuple(pulses)


def bind_action(k, z_t, action_sem, z_hat, sigma_hat, *,
                command_id: str | None = None) -> str:
    """动作出口：登记待结算动作（v4_command OPEN），返回 command_id。"""
    from . import transition_record as _tr
    return _tr.open_command(k, z_t, action_sem, z_hat, sigma_hat,
                            command_id=command_id)


def settle_action(k, command_id: str, feedback: bytes | None = None, *,
                  status: str = "SETTLED") -> int:
    """延迟反馈归位：按 command_id 结算一次（返回受影响行数）。"""
    from . import transition_record as _tr
    return _tr.settle_command(k, command_id, feedback, status=status)


__all__ = ["DEFAULT_THETA_CANCEL", "EPS_SIGMA", "residual", "slot_residual",
           "blindspot_alert", "adaptive_theta", "theta_from_b4", "cancel_gate",
           "CusumGate", "top_slot_pulses", "bind_action", "settle_action"]
