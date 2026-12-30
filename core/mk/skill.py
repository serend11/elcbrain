"""技能库（2026-11-30，C7）—— 成功轨迹的状态→动作复用。

纪律：
  · 只存**成功局**里的 (state_sig, action)；失败不写技能（写失败会把噪声当经验）；
  · 只存动作 id 与局面签名，不存台词、偏好或「应该玩什么」；
  · 表可 DROP 重建；raw 不被本模块改写；
  · 局结束由 bus 的 game.result 事件驱动（game_loop 只发布结果）。

文献：Blundell et al. 2016（MFEC，无梯度情景控制）；
Sutton, Precup & Singh 1999（options/技能是可复用的时间抽象动作）。
"""
from __future__ import annotations

import hashlib
import json

from .util import now

TABLE = "skill"


def _ensure(k) -> None:
    k.db.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE} ("
        "  id          TEXT PRIMARY KEY,"
        "  feature_key TEXT NOT NULL,"
        "  state_sig   TEXT NOT NULL,"
        "  action      TEXT NOT NULL,"
        "  uses        INTEGER DEFAULT 0,"
        "  wins        INTEGER DEFAULT 0,"
        "  created_at  TEXT NOT NULL,"
        "  updated_at  TEXT NOT NULL,"
        "  UNIQUE(feature_key, state_sig, action))")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_lookup "
        f"ON {TABLE}(feature_key, state_sig)")


def _id(feature_key: str, state_sig: str, action: str) -> str:
    raw = f"{feature_key}\u0000{state_sig}\u0000{action}"
    return "sk_" + hashlib.sha1(raw.encode()).hexdigest()[:16]


def _norm_traj(traj) -> list[tuple[str, str]]:
    out = []
    for item in traj or []:
        if isinstance(item, dict):
            sig, act = item.get("sig"), item.get("act") or item.get("aid")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            sig, act = item[0], item[1]
        else:
            continue
        if sig and act:
            out.append((str(sig), str(act)))
    return out[:60]


def record_use(k, feature_key: str, state_sig: str, action: str, won: bool) -> bool:
    """记一次技能使用结果：赢了建/加 uses+wins；输了只对已有技能 uses+1（绝不新建）。"""
    if not feature_key or not state_sig or not action:
        return False
    _ensure(k)
    ts = now()
    if won:
        k.db.execute(
            f"INSERT INTO {TABLE}(id,feature_key,state_sig,action,uses,wins,"
            "created_at,updated_at) VALUES(?,?,?,?,1,1,?,?) "
            "ON CONFLICT(feature_key,state_sig,action) DO UPDATE SET "
            "uses=uses+1, wins=wins+1, updated_at=excluded.updated_at",
            (_id(feature_key, state_sig, action), feature_key, state_sig,
             action, ts, ts))
        return True
    cur = k.db.execute(
        f"UPDATE {TABLE} SET uses=uses+1, updated_at=? "
        "WHERE feature_key=? AND state_sig=? AND action=?",
        (ts, feature_key, state_sig, action))
    return int(cur.rowcount or 0) > 0


def learn_episode(k, feature_key: str, traj, won: bool) -> dict:
    """把一局成功轨迹写进技能库。同一 (局面,动作) 多次成功 → uses/wins 增长。"""
    pairs = _norm_traj(traj)
    if not won:
        updated = 0
        for sig, act in dict.fromkeys(pairs):
            if record_use(k, feature_key, sig, act, won=False):
                updated += 1
        return {"learned": 0, "skipped": "loss", "updated": updated}
    if not pairs:
        return {"learned": 0, "skipped": "empty_trajectory"}
    learned = 0
    for sig, act in pairs:
        if record_use(k, feature_key, sig, act, won=True):
            learned += 1
    return {"learned": learned, "feature_key": feature_key, "won": True}


def propose(k, feature_key: str, state_sig: str) -> dict | None:
    """按当前局面签名查一个成功动作；查不到返回 None（交给 plan/bandit）。"""
    if not feature_key or not state_sig:
        return None
    try:
        _ensure(k)
        row = k.db.execute(
            f"SELECT action, uses, wins FROM {TABLE} "
            "WHERE feature_key=? AND state_sig=? "
            "ORDER BY CAST(wins AS REAL)/MAX(uses,1) DESC, wins DESC, updated_at DESC LIMIT 1",
            (feature_key, state_sig)).fetchone()
    except Exception as e:                                  # noqa: BLE001
        _journal(k, "skill_read_error", e)
        return None
    if not row:
        return None
    return {"aid": row["action"], "score": 1.0,
            "why": f"skill:reuse({int(row['wins'])}/{int(row['uses'])})",
            "nodes": 1}


def consolidate(k, *, min_uses: int = 5, min_rate: float = 0.2) -> dict:
    """修剪长期低胜率技能；保留高胜率。返回可审计计数。"""
    try:
        _ensure(k)
        before = int(k.db.execute(
            f"SELECT count(*) FROM {TABLE}").fetchone()[0])
        cur = k.db.execute(
            f"DELETE FROM {TABLE} WHERE uses>=? AND "
            "CAST(wins AS REAL)/uses < ?", (int(min_uses), float(min_rate)))
        after = int(k.db.execute(
            f"SELECT count(*) FROM {TABLE}").fetchone()[0])
        return {"before": before, "after": after,
                "pruned": int(cur.rowcount if cur.rowcount >= 0
                              else before - after)}
    except Exception as e:                                  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:120]}


def has(k, feature_key: str) -> bool:
    """这个特征族是否已有成功技能（策略层据此决定 skill 臂是否可选）。"""
    if not feature_key:
        return False
    try:
        _ensure(k)
        row = k.db.execute(
            f"SELECT 1 FROM {TABLE} WHERE feature_key=? LIMIT 1",
            (feature_key,)).fetchone()
        return bool(row)
    except Exception:                                      # noqa: BLE001
        return False


def stats(k) -> dict:
    try:
        _ensure(k)
        row = k.db.execute(
            f"SELECT count(*) AS n, coalesce(sum(uses),0) AS uses, "
            f"coalesce(sum(wins),0) AS wins FROM {TABLE}").fetchone()
        return {"skills": int(row["n"]), "uses": int(row["uses"]),
                "wins": int(row["wins"])}
    except Exception as e:                                  # noqa: BLE001
        return {"skills": 0, "uses": 0, "wins": 0,
                "error": f"{type(e).__name__}: {e}"[:120]}


def on_result(k, ev: dict) -> dict:
    """bus 订阅：game.result → 成功局学技能。"""
    p = (ev or {}).get("payload") or {}
    # 胜负三态（2026-12-07 P0②）：won=None 没有胜负可学，也不算失败。
    if p.get("won") is None:
        return {"learned": 0, "skipped": "no_verdict"}
    return learn_episode(k, str(p.get("feature_key") or p.get("game") or ""),
                         p.get("traj") or [], bool(p.get("won")))


def _journal(k, op: str, e) -> None:
    try:
        k._journal(op, "kv", None,
                   after={"err": f"{type(e).__name__}: {e}"[:160]})
    except Exception:                                      # noqa: BLE001
        pass
