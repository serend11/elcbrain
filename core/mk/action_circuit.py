"""动作提案与串行仲裁（2026-11-30，C6+）—— 多路出价，一个闸门。

人脑对应：皮层-基底节-丘脑的多条平行环路先各自提出动作，再由基底节
Go/NoGo 与丘脑收敛（Alexander et al. 1986；Mink 1996；Frank 2004）。
AI 认知架构对应：Soar/ACT-R 的 operator proposal 并行、selection 串行。

工程纪律：
  · 提案只读；候选打分可在 `parallel.py` 中扇出；
  · 仲裁必须串行、确定性；
  · 默认 mode 的优先级与旧行为逐位一致：plan > bandit；skill > plan > bandit；
  · 不写死"选哪个动作"，只决定"哪一路提案有资格先被考虑"。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Proposal:
    source: str
    aid: str
    score: float
    why: str = ""
    meta: dict = field(default_factory=dict)


def from_skill(p: dict | None, ids: set) -> Proposal | None:
    if not p or p.get("aid") not in ids:
        return None
    return Proposal("skill", str(p["aid"]), float(p.get("score") or 0.0),
                    str(p.get("why") or "skill"),
                    {"nodes": p.get("nodes")})


def from_plan(p: dict | None, ids: set) -> Proposal | None:
    if not p or p.get("aid") not in ids:
        return None
    return Proposal("plan", str(p["aid"]), float(p.get("score") or 0.0),
                    str(p.get("why") or "plan"),
                    {"nodes": p.get("nodes")})


def from_bandit(aff: dict | None) -> Proposal | None:
    if not aff or not aff.get("id"):
        return None
    return Proposal("bandit", str(aff["id"]), float(aff.get("score") or 0.0),
                    str(aff.get("why") or ""), {"fk": aff.get("_fk")})


def from_transition(p: dict | None, ids: set | None = None) -> Proposal | None:
    """M2：学习到的转移模型提案（低置信不会走到这里）。"""
    if not p or not p.get("aid"):
        return None
    if ids is not None and p["aid"] not in ids:
        return None
    return Proposal("transition", str(p["aid"]),
                    float(p.get("score") or 0.0),
                    str(p.get("why") or "transition"),
                    {"nodes": p.get("nodes"), "plan": p.get("plan")})


def _order(mode: str) -> tuple:
    return {
        "plan": ("plan", "transition", "bandit", "w"),
        "skill": ("skill", "plan", "transition", "bandit", "w"),
        "bandit": ("bandit",),
    }.get(str(mode or "plan"), ("plan", "transition", "bandit", "w"))


def _prior(by: dict, mode: str) -> Proposal | None:
    for source in _order(mode):
        if source in by:
            return by[source]
    return None


def arbitrate(proposals: list[Proposal], mode: str, *,
              trust: dict | None = None, explore: bool = False,
              margin: float = 0.10, gain=None) -> Proposal | None:
    """串行仲裁。

    冷启动（没有可靠性账本）：沿用旧优先级——plan > transition > w > bandit；
    skill 模式 skill 最先。这与历史行为逐位一致。

    有账本后（trust 来自 decision.trust）：
      · 每个来源的出价先按**自己的历史**校准成「预计成功率」
        （不同来源的分数不可直接比量纲）；
      · 校准样本 < MIN_TRUST_N 的来源不许越级，只能当先验；
      · 挑战者要超过先验来源一个 margin 才接管（可受 BrainGain 标量调质调节）；
      · explore=True（每 N 拍一次）时，先验来源暂让一次，让挑战者攒证据——
        否则先验永远赢、其它来源永远没有结算数据，可靠性无从谈起。
    """
    eff_margin = (float(gain.arb_margin(margin))
                  if (gain is not None and hasattr(gain, "arb_margin"))
                  else float(margin))
    by = {p.source: p for p in proposals if p}
    prior = _prior(by, mode)
    if not trust:
        return prior
    from . import decision as _decision
    scored = []
    for i, p in enumerate(proposals):
        if not p:
            continue
        rel = _decision.reliability(trust, p.source, p.score)
        if rel is not None:
            scored.append((rel, i, p))
    if not scored:
        return prior
    best_rel, _i, best = max(scored, key=lambda x: (x[0], -x[1]))
    if explore:
        # 探索拍优先给**还没攒够样本**的来源——否则没人选的来源永远
        # 没有结算数据，可靠性比较只是先验来源的独角戏。
        # 必须在 `best is prior` 之前判定：生产实测（2026-12-08 扫雷）
        # 先验 bandit 既是最高校准又是先验，提前 return 会让探索永远
        # 走不到，W 一次也拿不到拍。
        unproven = [p for p in proposals
                    if p is not prior
                    and int(((trust or {}).get(p.source) or {}).get("n") or 0)
                    < _decision.MIN_TRUST_N]
        if unproven:
            return max(unproven, key=lambda p: p.score)
    if prior is None:
        return best
    if best is prior:
        return prior
    if explore:
        return best
    rel_prior = _decision.reliability(trust, prior.source, prior.score)
    if rel_prior is None:
        return best if best_rel >= 0.60 else prior
    return best if best_rel >= rel_prior + eff_margin else prior
