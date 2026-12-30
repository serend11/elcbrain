"""意图契约（C-1，2026-11-26）—— 心智与世界之间唯一的数据形状。

世界只枚举能做什么（affordance），心智只选择做不做（id 或 None）。
心智**不许**构造任何世界参数：它交给世界的只有 {id, kind, 分数, 为什么}。

依据：方案 1.3（乘子 → 可供性）与附录 C 自攻 #2——`apply_risk` 会让世界
返回参数，那是把决策外移；正确形态是心智返回 id，决策留在心智。

不变式（tests/test_v114_layering.py 逐条断言）：
  I1  value == clamp(base × Πfactors)        分数可复算，不是黑箱
  I2  每个因子都带依据（raw_id / journal op） 可反查
  I3  to_world() 的输出里没有任何世界参数   只有 id
  I4  因子只许作用于抽象轴                  轴名白名单，别的名字直接抛错
  I5  选择只看 value，不看 id 里的字         换世界零改动（id 是世界起的）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

# 抽象轴白名单：心智只许知道这些量（方案 0.2 分层判据）
AXES = ("exposure",        # 押出去的可失去比例
        "reversible",      # 能不能收回
        "latency",         # 多久见效
        "info_gain",       # 能看到多少新东西
        "urgency",         # 世界给的紧迫度
        "control",         # 世界给的可控度
        "goal_congruence"  # 世界给的"离目标近了还是远了"
        )

KINDS = ("commit_resource", "probe", "withdraw", "wait")


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


@dataclass(frozen=True)
class Basis:
    """一条依据：指向可查的东西（raw_id / journal op / kv 键）。"""
    source: str
    ref: str

    def to_dict(self) -> dict:
        return {"source": self.source, "ref": self.ref}


@dataclass(frozen=True)
class Factor:
    """一个乘子：作用在某条抽象轴上，必须带依据。"""
    axis: str
    value: float
    basis: Basis
    weight: float = 1.0          # 这个轴在他此刻的偏好里占多重（0..1）

    def __post_init__(self):
        if self.axis not in AXES:
            raise ValueError(f"因子只能作用于抽象轴，收到 {self.axis!r}")

    def multiplier(self) -> float:
        """以 1 为中心的乘子（2026-11-27）：1 − w + w·v。

        旧式 v×w 等于"低值直接压死"——恐惧会把所有带暴露的动作按比例
        打折，连"该不该去传送门"都被否决（实测通关率 9/10 → 1/10）。
        现在中性 = 不变，权重只决定偏移幅度；v=0/w=1 仍可到 0（明确的否决），
        但 w=0.3 时只在 ±30% 内调制。
        """
        w = clamp(self.weight)
        return 1.0 - w + w * clamp(self.value)


@dataclass(frozen=True)
class Intent:
    """"我想做这一件"：指向一条 affordance，带可复算的分数。"""
    affordance_id: str
    kind: str
    base: float
    factors: tuple[Factor, ...] = field(default=())

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"未知的意图种类 {self.kind!r}")
        object.__setattr__(self, "factors", tuple(self.factors))

    def value(self) -> float:
        v = clamp(self.base)
        for f in self.factors:
            v = clamp(v * f.multiplier()) if f.multiplier() > 0 else 0.0
        return round(v, 6)

    def to_world(self) -> dict:
        """交给世界的东西：只有 id 与可审计的解释——**没有任何参数**。"""
        return {"id": self.affordance_id, "kind": self.kind,
                "value": self.value(),
                "why": [{"axis": f.axis, "value": round(f.multiplier(), 4),
                         "basis": f.basis.to_dict()} for f in self.factors]}


def choose(affs: Iterable[dict], scorer: Callable[[dict], Intent | None]) -> Intent | None:
    """心智的选择：对每条 affordance 打分，取最高；一条都不想做得 None。

    `affs` 是世界给的列表，`scorer` 是心智的打分函数。这里**不读** id 里的
    任何字——换一个世界，这个函数一行不改。
    """
    best: Intent | None = None
    for a in affs:
        it = scorer(a)
        if it is None or it.affordance_id != a.get("id"):
            continue
        if best is None or it.value() > best.value():
            best = it
    return best


def invariant(intent: Intent) -> bool:
    """I1：分数必须等于 base × Π乘子（防有人在别处偷偷改分）。"""
    v = clamp(intent.base)
    for f in intent.factors:
        v = v * f.multiplier() if f.multiplier() > 0 else 0.0
    return abs(clamp(v) - intent.value()) < 1e-6
