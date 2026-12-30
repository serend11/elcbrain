"""脑干—皮层 4 条极窄强类型标准流契约（Phase P1.3 · 2026-12-14）。

将躯体/外设、认知内核与可进化身体器官之间的全部合法数据界面收口为 4 个不可变结构：
  1. SensoryPacket   （躯体 → 内核）
  2. MotorCommand    （内核 → 躯体 / 外围器官）
  3. OutcomeFeedback （躯体 → 内核）
  4. OrganVariant    （可进化身体 → 宪法微核 EvolutionGate）

约束：顶层仅导入标准库，保证零加载期环。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

PROVENANCE_TIERS = (
    "self_exp",
    "internal_sim",
    "user_claim",
    "organ_proposal",
    "raw_web",
)

MOTOR_MODES = (
    "ACT",
    "PROBE",
    "THINK",
    "REFUTE",
    "QUESTION",
    "VERIFY",
    "REVISE",
    "SILENT",
)


@dataclass(frozen=True)
class SensoryPacket:
    """躯体/环境送入内核的标准感官包（含 CRMN 来源轨道与法则 3 低维自指遥测）。"""

    provenance: str
    world: str
    features: dict[str, Any]
    raw_ref: str = ""
    self_telemetry: tuple[float, ...] = ()
    affordances: tuple[dict[str, Any], ...] = ()
    at: str = ""

    def __post_init__(self) -> None:
        if self.provenance not in PROVENANCE_TIERS:
            raise ValueError(
                f"invalid provenance {self.provenance!r}, expected one of {PROVENANCE_TIERS}"
            )
        if not isinstance(self.features, dict):
            raise TypeError("features must be a dict")
        object.__setattr__(self, "self_telemetry", tuple(float(x) for x in self.self_telemetry))
        object.__setattr__(self, "affordances", tuple(self.affordances))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MotorCommand:
    """内核对外/对器官坍缩出的唯一指令出口。"""

    mode: str
    action: str
    args: dict[str, Any] = field(default_factory=dict)
    expected_state: dict[str, Any] | None = None
    evidence_refs: tuple[str, ...] = ()
    command_id: str = ""

    def __post_init__(self) -> None:
        if self.mode not in MOTOR_MODES:
            raise ValueError(f"invalid motor mode {self.mode!r}, expected one of {MOTOR_MODES}")
        if not isinstance(self.args, dict):
            raise TypeError("args must be a dict")
        object.__setattr__(self, "evidence_refs", tuple(str(x) for x in self.evidence_refs))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OutcomeFeedback:
    """躯体执行指令后回传内核的因果阻力与惊奇残差。"""

    command_id: str
    actual_state: dict[str, Any]
    reward_or_resistance: float = 0.0
    surprise_residual: float = 0.0
    done: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.actual_state, dict):
            raise TypeError("actual_state must be a dict")
        object.__setattr__(self, "reward_or_resistance", float(self.reward_or_resistance))
        object.__setattr__(self, "surprise_residual", float(self.surprise_residual))
        object.__setattr__(self, "done", bool(self.done))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OrganVariant:
    """可进化身体器官向宪法微核 EvolutionGate 提交的原子变更提案。"""

    organ_id: str
    parent_epoch: int
    blob: dict[str, Any]
    train_refs_sha: str
    anchor_delta: float = 0.0
    holdout_ci: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not self.organ_id:
            raise ValueError("organ_id must be non-empty")
        if int(self.parent_epoch) < 0:
            raise ValueError("parent_epoch must be >= 0")
        if not isinstance(self.blob, dict):
            raise TypeError("blob must be a dict")
        object.__setattr__(self, "parent_epoch", int(self.parent_epoch))
        object.__setattr__(self, "anchor_delta", float(self.anchor_delta))
        if self.holdout_ci is not None:
            if len(self.holdout_ci) != 2:
                raise ValueError("holdout_ci must be a 2-tuple (lo, hi)")
            object.__setattr__(
                self, "holdout_ci", (float(self.holdout_ci[0]), float(self.holdout_ci[1]))
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
