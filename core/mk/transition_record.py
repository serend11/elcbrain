"""V2a · 统一 TransitionRecord + 异步因果绑定（SSOT §7/§11，schema v45）。

- `TransitionRecord`：所有世界共用的转移记录契约（非网格 world 也走它）；
  写入 `experience`（v45 四列：command_id/delay_ticks/provenance/telemetry）；
- `provenance` 五档强制：`self_exp / user_claim / raw_web / internal_sim / organ_proposal`；
  `internal_sim` 永远带自己的 provenance，不混进 `self_exp` 证据查询；
- 来源信任是"空器官"（2026-12-15 宪章）：**初始通道可靠度全部中性 0.5**，
  按预测误差在线贝叶斯更新（`observe_channel`），不写死 `self_exp=1.0` /
  `user_claim≤0.25` 权重表；`organ_proposal` 的 D4' `c0≤0.35` 仅作安全护栏；
- `v4_command`：动作发出时只登记（z_t/action_sem/z_hat/sigma_hat），延迟反馈按
  `command_id` 归位（OPEN → SETTLED/VOID，只能结算一次）。
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field

import numpy as np

from .util import now, sha16

PROVENANCES = ("self_exp", "user_claim", "raw_web", "internal_sim",
               "organ_proposal")
# 来源信任 = 空器官（2026-12-15 宪章）：所有通道初始中性 0.5（Beta(1,1)），
# 由预测误差在线贝叶斯更新（observe_channel），不预装任何来源折价表。
# D4' 外部器官提案安全上限（c0 ≤ 0.35）保留：这是安全护栏，不是信任先验。
NEUTRAL_CHANNEL_WEIGHT = 0.5
CHANNEL_PRIOR = 1.0
ORGAN_MAX_CONF = 0.35
Z_DIM = 128
A_SEM = 32


@dataclass(frozen=True)
class TransitionRecord:
    world: str
    action: str
    state_sig: str = ""
    next_state: str = ""
    reward: float = 0.0
    done: bool = False
    situation: str = ""
    command_id: str = ""
    delay_ticks: int = 0
    provenance: str = "self_exp"
    telemetry: bytes | None = None
    source: str = "v4"
    meta: dict = dc_field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"world": self.world, "action": self.action,
                "state_sig": self.state_sig, "next_state": self.next_state,
                "reward": float(self.reward), "done": bool(self.done),
                "situation": self.situation, "command_id": self.command_id,
                "delay_ticks": int(self.delay_ticks),
                "provenance": self.provenance,
                "telemetry": None if self.telemetry is None
                else bytes(self.telemetry).hex(),
                "source": self.source, "meta": dict(self.meta)}


SIM_SOURCES = ("internal_sim", "sim", "rollout", "imagination")


def validate(rec: TransitionRecord) -> None:
    if not isinstance(rec, TransitionRecord):
        raise TypeError("validate expects TransitionRecord")
    if rec.provenance not in PROVENANCES:
        raise ValueError(f"invalid provenance {rec.provenance!r}")
    if int(rec.delay_ticks) < 0:
        raise ValueError("delay_ticks must be >= 0")
    if not str(rec.action or ""):
        raise ValueError("action is required")
    if rec.telemetry is not None and not isinstance(rec.telemetry, (bytes, bytearray)):
        raise ValueError("telemetry must be bytes or None")
    # 宪法红线（v4_1 §9B 记忆隔离）：模拟/内部推演产物严禁冒充 self_exp 写进账本
    if rec.provenance == "self_exp":
        meta = rec.meta if isinstance(rec.meta, dict) else {}
        if (str(rec.source or "") in SIM_SOURCES
                or bool(meta.get("internal_sim"))
                or str(meta.get("provenance") or "") in ("internal_sim", "organ_proposal")):
            raise ValueError("internal_sim must not be written as self_exp")


def write(k, rec: TransitionRecord) -> str:
    """把统一转移记录写入 experience（追加原列 + v45 四列）。返回 experience id。"""
    validate(rec)
    from . import experience
    eid = experience.record(
        k, activity=rec.world or "life", action=str(rec.action),
        outcome=("done" if rec.done else "step"),
        situation=str(rec.situation or ""), observation="",
        reward=float(rec.reward or 0.0),
        world=str(rec.world or ""), source=str(rec.source or "v4"),
        type="v4.transition", settled_at=now(), meta=dict(rec.meta or {}),
        situation_key=str(rec.state_sig or ""))
    if rec.next_state:
        experience.set_next(k, eid, str(rec.next_state))
    tele = None if rec.telemetry is None else bytes(rec.telemetry)
    k.db.execute(
        "UPDATE experience SET command_id=?, delay_ticks=?, provenance=?, "
        "telemetry=? WHERE id=?",
        (str(rec.command_id or ""), int(rec.delay_ticks), rec.provenance,
         tele, eid))
    k.db.commit()
    return eid


def get(k, eid: str) -> dict | None:
    row = k.db.execute("SELECT * FROM experience WHERE id=?", (eid,)).fetchone()
    if not row:
        return None
    d = dict(row)
    if d.get("telemetry") is not None:
        d["telemetry"] = bytes(d["telemetry"])
    return d


def channel_reliability(k, channel: str) -> float:
    """来源通道当前可靠度（空器官：无记录 = 中性 0.5）。"""
    if channel not in PROVENANCES:
        raise ValueError(f"invalid provenance {channel!r}")
    try:
        row = k.db.execute(
            "SELECT alpha,beta FROM v4_channel_reliability WHERE channel=?",
            (str(channel),)).fetchone()
    except Exception:                                      # noqa: BLE001
        return NEUTRAL_CHANNEL_WEIGHT
    if not row:
        return NEUTRAL_CHANNEL_WEIGHT
    a, b = float(row["alpha"] or 0.0), float(row["beta"] or 0.0)
    if a + b <= 0:
        return NEUTRAL_CHANNEL_WEIGHT
    return max(0.0, min(1.0, a / (a + b)))


def observe_channel(k, channel: str, hit: bool, *, weight: float = 1.0,
                    at: str | None = None) -> float:
    """在线贝叶斯更新某来源通道可靠度（预测准=hit；Beta 后验均值）。

    初始 Beta(1,1)=0.5；real 撞墙通道多次命中自然→1，屡落空通道自然→0；
    不设任何写死的来源上限/折价表。返回新可靠度。
    """
    if channel not in PROVENANCES:
        raise ValueError(f"invalid provenance {channel!r}")
    w = max(1e-9, float(weight))
    try:
        row = k.db.execute(
            "SELECT alpha,beta FROM v4_channel_reliability WHERE channel=?",
            (str(channel),)).fetchone()
    except Exception:                                      # noqa: BLE001
        row = None
    a = float(row["alpha"]) if row else CHANNEL_PRIOR
    b = float(row["beta"]) if row else CHANNEL_PRIOR
    if hit:
        a += w
    else:
        b += w
    new_w = max(0.0, min(1.0, a / (a + b)))
    k.db.execute(
        "INSERT INTO v4_channel_reliability"
        "(channel,alpha,beta,weight,updated_at) VALUES(?,?,?,?,?) "
        "ON CONFLICT(channel) DO UPDATE SET alpha=excluded.alpha,"
        "beta=excluded.beta,weight=excluded.weight,"
        "updated_at=excluded.updated_at",
        (str(channel), a, b, new_w, at or now()))
    k.db.commit()
    return new_w


def _guard_evidence(k, provenance: str, c: float, w0: float | None) -> float:
    """写入口守卫：D4' 安全上限 + 默认取通道当前可靠度（不预装来源信任）。"""
    if provenance == "organ_proposal" and float(c) > ORGAN_MAX_CONF + 1e-9:
        raise ValueError("organ_proposal c0 must be <= 0.35")
    if w0 is None:
        return channel_reliability(k, provenance)
    w = float(w0)
    if not 0.0 <= w <= 1.0:
        raise ValueError("w0 must be within [0,1]")
    return w


def add_evidence(k, *, claim_key: str, provenance: str, f: float = 0.0,
                 c: float = 0.0, stamp: str = "", src_ref: str = "",
                 at: str | None = None, w0: float | None = None) -> int:
    """写一条 `v4_evidence`（NARS 证据账）；provenance 不在五档内拒绝。"""
    if provenance not in PROVENANCES:
        raise ValueError(f"invalid provenance {provenance!r}")
    # 宪法红线：带 sim: 前缀的模拟证据不得冒充 self_exp
    if provenance == "self_exp" and str(src_ref or "").lower().startswith("sim:"):
        raise ValueError("internal_sim must not be written as self_exp")
    w0_eff = _guard_evidence(k, provenance, float(c), w0)
    cur = k.db.execute(
        "INSERT INTO v4_evidence(claim_key,provenance,f,c,stamp,src_ref,at,w0) "
        "VALUES(?,?,?,?,?,?,?,?)",
        (str(claim_key), str(provenance), float(f), float(c),
         str(stamp or ""), str(src_ref or ""), at or now(), w0_eff))
    k.db.commit()
    return int(cur.lastrowid)


def list_evidence(k, *, claim_key: str | None = None,
                  provenance: str | None = None) -> list[dict]:
    q = "SELECT * FROM v4_evidence WHERE 1=1"
    args: list = []
    if claim_key is not None:
        q += " AND claim_key=?"
        args.append(str(claim_key))
    if provenance is not None:
        q += " AND provenance=?"
        args.append(str(provenance))
    q += " ORDER BY id"
    return [dict(r) for r in k.db.execute(q, args)]


# ── v4_command：异步因果绑定 ──────────────────────────────────────────
def _f32_bytes(a, dim: int, name: str) -> bytes:
    v = np.asarray(a, dtype=np.float32).reshape(-1)
    if v.shape[0] != dim:
        raise ValueError(f"{name} must have dim {dim}")
    if not np.isfinite(v).all():
        raise ValueError(f"{name} has non-finite values")
    return v.tobytes()


def _bytes_f32(raw) -> np.ndarray | None:
    if raw is None:
        return None
    return np.frombuffer(bytes(raw), dtype=np.float32).copy()


def open_command(k, z_t, action_sem, z_hat, sigma_hat, *,
                 command_id: str | None = None, at: str | None = None) -> str:
    """登记一条待结算动作（据 z_t/动作语义/预测分布）。command_id 可外部给定。"""
    ztb = _f32_bytes(z_t, Z_DIM, "z_t")
    asb = _f32_bytes(action_sem, A_SEM, "action_sem")
    zhb = _f32_bytes(z_hat, Z_DIM, "z_hat")
    sgb = _f32_bytes(sigma_hat, Z_DIM, "sigma_hat")
    ts = at or now()
    cid = str(command_id or ("cmd_" + sha16(ts + ztb.hex()[:40])))
    k.db.execute(
        "INSERT INTO v4_command(command_id,issued_at,z_t,action_sem,z_hat,"
        "sigma_hat,status) VALUES(?,?,?,?,?,?,'OPEN')",
        (cid, ts, ztb, asb, zhb, sgb))
    k.db.commit()
    return cid


def settle_command(k, command_id: str, feedback: bytes | None = None, *,
                   status: str = "SETTLED") -> int:
    """延迟反馈归位：OPEN → SETTLED/VOID，只此一次（返回受影响行数）。"""
    if status not in ("SETTLED", "VOID"):
        raise ValueError("status must be SETTLED or VOID")
    fb = None if feedback is None else bytes(feedback)
    cur = k.db.execute(
        "UPDATE v4_command SET status=?, settled_at=?, feedback=? "
        "WHERE command_id=? AND status='OPEN'",
        (status, now(), fb, str(command_id)))
    k.db.commit()
    return int(cur.rowcount or 0)


def get_command(k, command_id: str) -> dict | None:
    row = k.db.execute(
        "SELECT * FROM v4_command WHERE command_id=?",
        (str(command_id),)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["z_t"] = _bytes_f32(d.get("z_t"))
    d["action_sem"] = _bytes_f32(d.get("action_sem"))
    d["z_hat"] = _bytes_f32(d.get("z_hat"))
    d["sigma_hat"] = _bytes_f32(d.get("sigma_hat"))
    if d.get("feedback") is not None:
        d["feedback"] = bytes(d["feedback"])
    return d


def pending_commands(k, limit: int = 100) -> list[dict]:
    rows = k.db.execute(
        "SELECT command_id FROM v4_command WHERE status='OPEN' "
        "ORDER BY issued_at, command_id LIMIT ?", (int(limit),)).fetchall()
    return [d for r in rows if (d := get_command(k, r["command_id"]))]


__all__ = ["PROVENANCES", "SIM_SOURCES", "NEUTRAL_CHANNEL_WEIGHT", "CHANNEL_PRIOR",
           "ORGAN_MAX_CONF", "channel_reliability", "observe_channel",
           "Z_DIM", "A_SEM", "TransitionRecord", "validate",
           "write", "get", "add_evidence", "list_evidence",
           "open_command", "settle_command", "get_command", "pending_commands"]
