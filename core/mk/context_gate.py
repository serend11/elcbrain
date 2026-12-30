"""V3 · Context Gate：语境分轨自生长（空器官：初始 1 条未分化轨）。

宪章口径（docs/宪章-空器官解剖与自生长边界-2026-12-15.md）：
  · 不预装四分类语用标签、不设 Day-0 命中率；只给**生长法则**；
  · 初始只有 1 条未分化轨；当样本缓冲里反复出现**双峰结构**——典型是
    「按事实预测落空（fact_err 高）但关系通道回暖（warmth 高）」与另一簇
    常规模式分得很开——经槽桥 `bimodal_split` 劈裂，自发生成独立语境分轨；
  · 验收看**成长曲线**（分轨数 / 分轨后预测误差下降 / 关系通道回暖），
    不是出生当天分对了几类。

样本向量 = [fact_err, warmth, 0…0]（前两维是本门的两路信号；槽桥要求 64 维）。
纯 numpy + json/kv 持久（非热路径白名单模块）。
"""
from __future__ import annotations

import json

import numpy as np

from . import slot_bridge as _sb

DIM = 64
KV_KEY = "v4.context_gate"


def _vec(fact_err: float, warmth: float) -> np.ndarray:
    v = np.zeros((DIM,), dtype=np.float32)
    v[0] = float(fact_err)
    v[1] = float(warmth)
    return v


class ContextGate:
    """语境门：1 条初始轨 + 双峰劈裂生长；支持 to_state/from_state（纯 dict）。"""

    def __init__(self, *, min_samples: int = 24, max_tracks: int = 8,
                 buffer: int = 96, min_cluster: int = 8, min_gap: float = 0.15):
        self.min_samples = max(2, int(min_samples))
        self.max_tracks = max(1, int(max_tracks))
        self.buffer_n = max(self.min_samples, int(buffer))
        self.min_cluster = max(2, int(min_cluster))
        # 信号空间 (fact_err, warmth) 上两簇质心的最小间距：单峰噪声团不劈裂
        self.min_gap = float(min_gap)
        self.tracks: list[np.ndarray] = [_vec(0.5, 0.5)]   # 初始未分化轨
        self._buf: list[np.ndarray] = []
        self.ticks = 0
        self.splits = 0
        self.curve: list[dict] = []      # 成长曲线（每次观察/劈裂记点）
        self._err_sum = 0.0
        self._err_n = 0

    # ── 观察 / 生长 ──────────────────────────────────────────────
    def observe(self, fact_err: float, warmth: float) -> dict:
        """喂一拍两路信号：更新轨质心、记成长点；缓冲双峰时劈裂新轨。"""
        self.ticks += 1
        fe = float(np.clip(fact_err, 0.0, 1.0))
        wa = float(np.clip(warmth, 0.0, 1.0))
        v = _vec(fe, wa)
        idx = self.assign(fe, wa)
        # 轨质心在线更新（EMA 式；确定性）
        t = self.tracks[idx]
        self.tracks[idx] = ((t * 0.9 + v * 0.1) / max(1e-6, float(np.linalg.norm(t * 0.9 + v * 0.1)))).astype(np.float32)
        self._err_sum += fe
        self._err_n += 1
        grew = False
        self._buf.append(v)
        if len(self._buf) > self.buffer_n:
            self._buf.pop(0)
        if len(self._buf) >= self.min_samples and len(self.tracks) < self.max_tracks:
            samples = np.stack(self._buf, axis=0)
            pair = _sb.bimodal_split(samples, min_cluster=self.min_cluster)
            if pair is not None:
                c0, c1 = pair
                # 信号空间间距门：单峰噪声团（2-means 总能切一刀）不劈裂
                d0 = samples @ np.asarray(c0, dtype=np.float32)
                d1 = samples @ np.asarray(c1, dtype=np.float32)
                g0, g1 = samples[d0 >= d1], samples[d1 > d0]
                gap = (float(np.linalg.norm(g0[:, :2].mean(0) - g1[:, :2].mean(0)))
                       if len(g0) and len(g1) else 0.0)
                # 只与「已劈裂出的分轨」查重；初始未分化轨（tracks[0]）本就该被分化
                others = self.tracks[1:]
                if gap >= self.min_gap and \
                        all(float(np.dot(c, s)) < 0.995 for c in (c0, c1) for s in others):
                    self.tracks.append(np.asarray(c1, dtype=np.float32))
                    self.tracks.append(np.asarray(c0, dtype=np.float32))
                    self.splits += 1
                    grew = True
                    self._buf = []                 # 劈裂后重开缓冲
        if grew or (self.ticks % 8 == 0):
            self.curve.append({"tick": self.ticks, "n_tracks": len(self.tracks),
                               "splits": self.splits,
                               "mean_fact_err": round(self._err_sum / max(1, self._err_n), 4),
                               "assign": int(idx)})
        return {"tracks": len(self.tracks), "grew": grew, "assign": int(idx)}

    def assign(self, fact_err: float, warmth: float) -> int:
        """最近质心轨（余弦相似度，确定性 tie → 最小下标）。"""
        v = _vec(fact_err, warmth)
        sims = [float(np.dot(v, t)) for t in self.tracks]
        return int(np.argmax(sims))

    # ── 状态 ────────────────────────────────────────────────────
    def to_state(self) -> dict:
        return {"min_samples": self.min_samples, "max_tracks": self.max_tracks,
                "buffer": self.buffer_n, "min_cluster": self.min_cluster,
                "tracks": [t.tolist() for t in self.tracks],
                "ticks": self.ticks, "splits": self.splits,
                "curve": list(self.curve)}

    @classmethod
    def from_state(cls, state: dict | None) -> "ContextGate":
        st = state if isinstance(state, dict) else {}
        kw = {k: int(st[k]) for k in ("min_samples", "max_tracks", "buffer", "min_cluster")
              if isinstance(st.get(k), (int, float))}
        g = cls(**kw)
        try:
            tr = st.get("tracks")
            if isinstance(tr, list) and tr:
                arrs = [np.asarray(t, dtype=np.float32).reshape(-1) for t in tr]
                if all(a.shape == (DIM,) and np.isfinite(a).all() for a in arrs):
                    g.tracks = arrs
            g.ticks = int(st.get("ticks") or 0)
            g.splits = int(st.get("splits") or 0)
            if isinstance(st.get("curve"), list):
                g.curve = [dict(c) for c in st["curve"] if isinstance(c, dict)][-200:]
        except (TypeError, ValueError):
            pass
        return g


def load_gate(k) -> ContextGate:
    """从 kv 读语境门（无则初始 1 轨）。"""
    try:
        st = json.loads(k.kv_get(KV_KEY) or "null")
    except Exception:                                      # noqa: BLE001
        st = None
    return ContextGate.from_state(st if isinstance(st, dict) else None)


def save_gate(k, gate: ContextGate) -> None:
    try:
        k.kv_set(KV_KEY, json.dumps(gate.to_state(), ensure_ascii=False))
    except Exception:                                      # noqa: BLE001
        pass


__all__ = ["ContextGate", "load_gate", "save_gate", "KV_KEY"]
