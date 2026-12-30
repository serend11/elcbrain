"""S 的 action-conditioned 成功头（轻量 logistic，2026-12-03）。

输入 S 的 z（64 维，状态） + 动作 id（5 类），输出“这个动作会达成意图”的
概率。训练脚本 `training/trace/scripts/train_s_action_head.py`，数据是真实
dungeon 转移（标签=动作意图是否达成，不是 reward>0）。

用法（只在 s.gate=1 时）：
  head = SActionHead()
  p = head.predict(z, action_id)
  factor = head.factor(p)     # 低于阈值 → 0.3，否则 1.0
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "legacy" / "trace_s_act.json"  # 2026-12-17 归档
ACTIONS = ("move", "pick", "attack", "rest", "exit")
ACT_ID = {a: i for i, a in enumerate(ACTIONS)}
FACTOR_LOW = 0.3


class SActionHead:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else MODEL_PATH
        self.ok = False
        self.thr = 0.0
        self._mu = self._sd = self._w = None
        self.b = 0.0
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self._mu = np.asarray(d["mu"], dtype=np.float64)
            self._sd = np.asarray(d["sd"], dtype=np.float64)
            self._w = np.asarray(d["w"], dtype=np.float64)
            self.b = float(d["b"])
            self.thr = float((d.get("metrics") or {}).get("threshold") or 0.5)
            # V2b 版本隔离：z 维由权重形状决定（旧 64d 头 / 新 128d 头均可加载）
            self.z_dim = int(self._w.size - len(ACTIONS))
            self.ok = bool(self.z_dim in (64, 128) and self._w.size == self.z_dim + len(ACTIONS))
        except Exception:
            self.ok = False
            self.z_dim = 0

    def predict(self, z: list, action_id: int) -> float:
        if not self.ok:
            return 1.0
        zz = np.asarray(z, dtype=np.float64).reshape(-1)
        if zz.shape[0] != self.z_dim:
            return 1.0                 # z 维度与头不匹配 → 中性（不回传错形状）
        oh = np.zeros(len(ACTIONS), dtype=np.float64)
        oh[max(0, min(len(ACTIONS) - 1, int(action_id)))] = 1.0
        x = np.concatenate([zz, oh])
        p = 1.0 / (1.0 + np.exp(-float(((x - self._mu) / self._sd) @ self._w + self.b)))
        return float(p)

    def factor(self, p: float) -> float:
        return FACTOR_LOW if p < self.thr else 1.0
