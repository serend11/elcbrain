"""选择（第 4 批，2026-11-26）—— 把情绪倾向变成"做哪一件"。

理论依据：
  · 选择 = 对可供性的**加权评分**（方案 2.5：乘子 → 可供性；不是"风险系数"）。
  · 情绪改变的是评分的**权重**，不是事实（Lerner & Keltner 2001：评价倾向；
    Frijda 1986：情绪=行动准备状态）。
  · 信息增益有内在价值（主动推断的简化：好奇心本身是奖励；Oudeyer & Kaplan）。

分层：
  · 本文件是**心智层**——只认 intent_contract.AXES 里的抽象轴；
    affordance 的 id 由世界起，心智只选择、不构造、不解析含义。
  · 执行交给 `world.apply(id)`；学习交给世界自己的决算——三件事分开。
"""
from __future__ import annotations

from .intent_contract import Basis, Factor, Intent, choose as _choose


def _weights(k) -> dict:
    try:
        from . import emotion
        return emotion.weights(k)
    except Exception:
        return {}


def _why(k) -> str:
    try:
        from . import emotion
        return emotion.state(k)["label"]
    except Exception:
        return "neutral"


def score(k, aff: dict, weights: dict | None = None,
          base: float | None = None) -> Intent:
    """一条 affordance 的分数：基础分 × 各抽象轴上的情绪乘子。

    `base` 由世界给（他学到的动作价值 Q 归一化到 0..1）——**情绪只在
    "经验值多少"之上调制，不替代经验**。世界不给 base 时才用平底 0.5
    （零经验的新局面：此时打探/等待的固有价值才显现）。
    """
    w = _weights(k) if weights is None else weights
    had_base = base is not None
    if had_base:
        # 2026-11-27：有经验时情绪只做"调制"，不能压过经验。
        # 否则恐惧会把"进怪物房"压死（实测通关率 9/10 → 1/10）。
        w = {a: 0.3 * float(x) for a, x in w.items()}
    basis = Basis("emotion", _why(k))
    kind = str(aff.get("kind") or "wait")
    if base is None:
        base = 0.50
        if kind == "probe":                 # 打探本身有价值（信息增益）
            base += 0.10 * float(aff.get("info_gain") or 0.0)
        elif kind == "wait":                # 不动也有保底价值（不是零分）
            base += 0.05
    else:
        base = max(0.0, min(1.0, float(base)))
    factors = []
    for axis, ww in w.items():
        if axis not in aff:
            continue
        v = float(aff.get(axis) or 0.0)
        # 权重为负 = 偏好该轴的低值（如恐惧：暴露越低越好）
        vv = v if ww >= 0 else 1.0 - v
        factors.append(Factor(axis, vv, basis, weight=min(1.0, abs(float(ww)))))
    return Intent(str(aff["id"]), kind, base, tuple(factors))


def choose(k, affs: list[dict], weights: dict | None = None,
           base_fn=None) -> Intent | None:
    """在所有可供性里选一个（都不想做 → None）。

    base_fn(aff) 由世界提供（动作价值归一化）；缺省用平底分。
    """
    w = _weights(k) if weights is None else weights
    return _choose(affs, lambda a: score(
        k, a, w, (base_fn(a) if base_fn else None)))


def risk_of(affs: list[dict], intent: Intent | None) -> float:
    """选中项的暴露度（J1 验收用：愤怒应更高、恐惧应更低）。"""
    if intent is None:
        return 0.0
    for a in affs:
        if a.get("id") == intent.affordance_id:
            return float(a.get("exposure") or 0.0)
    return 0.0
