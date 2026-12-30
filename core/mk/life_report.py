"""生活燃料与只读状态快照报告（2026-12-14，P0 Step 3 / Wave C）。

职责：
  1. `daily_fuel(k, hours=24.0)`：按窗口统计新增燃料（raw 按 source / tier
     拆解）、学习产出（experience / learn=1）、决策结算与仿真注册。
  2. `report(k, hours=24.0)`：汇总模式、schema 版本、燃料与总量及单行摘要。
  3. `export_status_snapshot(k, path=None, min_interval_s=10.0)`：
     节流并原子写 JSON 快照给 `deploy/status_server.py` 只读消费。

约束：顶层仅标准库 + `.util`（零加载期环）；`:memory:` 库默认不写 `/tmp`。
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone

from .util import now

STATUS_SNAPSHOT_DEFAULT = "/tmp/mk_status_snapshot.json"
_SOURCE_TIER = {
    "self": "self_exp", "game": "self_exp",
    "user": "user_claim", "user_correction": "user_claim", "teacher": "user_claim",
    "web": "web", "reflection": "reflection",
}


def _snapshot_path(path: str | None = None) -> str:
    if path is not None:
        return str(path)
    return os.environ.get("MK_STATUS_SNAPSHOT", STATUS_SNAPSHOT_DEFAULT) or STATUS_SNAPSHOT_DEFAULT


def _scalar(k, sql: str, args: tuple = (), default=0):
    try:
        row = k.db.execute(sql, args).fetchone()
        return default if not row or row[0] is None else row[0]
    except Exception:
        return default


def _latest_after(k, op: str) -> dict | None:
    try:
        row = k.db.execute(
            "SELECT after FROM journal WHERE op=? ORDER BY id DESC LIMIT 1", (op,)
        ).fetchone()
        data = json.loads(row[0]) if row and row[0] else None
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def daily_fuel(k, *, hours: float = 24.0) -> dict:
    """统计窗口内新入脑燃料（raw source/tier）与学习/决策/仿真产出。"""
    if hasattr(k, "flush"):
        k.flush()
    win = float(hours)
    cut = (datetime.now(timezone.utc) - timedelta(hours=win)).isoformat(timespec="seconds")
    raw_new, chars_new = 0, 0
    by_source: dict[str, int] = {}
    by_tier = {"self_exp": 0, "user_claim": 0, "web": 0, "reflection": 0, "other": 0}
    try:
        rows = k.db.execute(
            "SELECT COALESCE(source, '') AS src, count(*) AS n, "
            "COALESCE(sum(length(body)), 0) AS chars "
            "FROM raw WHERE captured_at >= ? GROUP BY COALESCE(source, '')",
            (cut,),
        ).fetchall()
        for r in rows:
            src, n, chars = str(r[0] or ""), int(r[1] or 0), int(r[2] or 0)
            raw_new += n
            chars_new += chars
            key = src or "other"
            by_source[key] = by_source.get(key, 0) + n
            by_tier[_SOURCE_TIER.get(src.strip().lower(), "other")] += n
    except Exception:
        pass
    exp_new, exp_learn_1 = 0, 0
    try:
        row = k.db.execute(
            "SELECT count(*), COALESCE(sum(CASE WHEN learn='1' THEN 1 ELSE 0 END), 0) "
            "FROM experience WHERE at >= ?", (cut,),
        ).fetchone()
        if row:
            exp_new, exp_learn_1 = int(row[0] or 0), int(row[1] or 0)
    except Exception:
        pass
    dec_new, dec_settled = 0, 0
    try:
        row = k.db.execute(
            "SELECT count(*), COALESCE(sum(CASE WHEN settled_at IS NOT NULL "
            "THEN 1 ELSE 0 END), 0) FROM decision_log WHERE at >= ?", (cut,),
        ).fetchone()
        if row:
            dec_new, dec_settled = int(row[0] or 0), int(row[1] or 0)
    except Exception:
        pass
    sim_registered = int(
        _scalar(k, "SELECT count(*) FROM journal WHERE op='sim_registered' AND at >= ?", (cut,)) or 0
    )
    return {
        "window_hours": win, "since": cut, "raw_new": raw_new, "chars_new": chars_new,
        "by_source": by_source, "by_tier": by_tier,
        "exp_new": exp_new, "exp_learn_1": exp_learn_1,
        "dec_new": dec_new, "dec_settled": dec_settled, "sim_registered": sim_registered,
    }


def report(k, *, hours: float = 24.0) -> dict:
    """生成含模式、燃料分解、总量与单行摘要的完整只读报告。"""
    from .kernel import SCHEMA_VERSION

    fuel = daily_fuel(k, hours=hours)
    totals = {
        "raw": int(_scalar(k, "SELECT count(*) FROM raw") or 0),
        "experience": int(_scalar(k, "SELECT count(*) FROM experience") or 0),
        "intent_active": int(_scalar(
            k, "SELECT count(*) FROM intent WHERE done_at IS NULL AND cancelled_at IS NULL"
        ) or 0),
    }
    summary_text = (
        f"{float(hours):g}h fuel: raw+{fuel['raw_new']} ({fuel['chars_new']} chars), "
        f"exp+{fuel['exp_new']} (learn1={fuel['exp_learn_1']}), "
        f"dec+{fuel['dec_new']} (settled={fuel['dec_settled']}), sim+{fuel['sim_registered']} | "
        f"totals: raw={totals['raw']} exp={totals['experience']} intent={totals['intent_active']}"
    )
    return {
        "at": now(), "window_hours": float(hours), "schema_version": SCHEMA_VERSION,
        "explore_mode": str(k.kv_get("mind.explore") or "noise"),
        "game_seed": str(k.kv_get("game.seed") or "1"),
        "fuel": fuel, "totals": totals, "summary_text": summary_text,
    }


def export_status_snapshot(k, path: str | None = None, *, min_interval_s: float = 10.0) -> bool:
    """导出紧凑状态 JSON 快照（原子写 + 按内核节流）。"""
    if path is None and getattr(k, "path", "") == ":memory:":
        return False
    now_m = time.monotonic()
    last_m = float(getattr(k, "_last_status_snap_t", 0.0) or 0.0)
    if last_m > 0.0 and min_interval_s > 0.0 and (now_m - last_m) < float(min_interval_s):
        return False
    if hasattr(k, "flush"):
        k.flush()
    beat = _latest_after(k, "resident_beat")
    last_beat = {kk: beat.get(kk) for kk in ("beat", "phase", "ms", "error", "at")} if beat else None
    snap = {
        "exported_ts": round(time.time(), 3), "at": now(),
        "brain": {
            "raw": int(_scalar(k, "SELECT count(*) FROM raw") or 0),
            "self": int(_scalar(k, "SELECT count(*) FROM raw WHERE source='self'") or 0),
            "intent_active": int(_scalar(
                k, "SELECT count(*) FROM intent WHERE done_at IS NULL AND cancelled_at IS NULL"
            ) or 0),
            "trade_memories": int(_scalar(
                k, "SELECT count(*) FROM raw WHERE source='self' AND body LIKE '%平仓%'"
            ) or 0),
        },
        "last_beat": last_beat, "last_thought": _latest_after(k, "agent_trace"),
        "last_think": _latest_after(k, "think_trace"),
        "activity": str(k.kv_get("life.focus") or k.kv_get("world.id") or ""),
        "fuel": daily_fuel(k),
    }
    dst = _snapshot_path(path)
    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{dst}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(snap, f, ensure_ascii=False)
        os.replace(tmp, dst)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except Exception:
            pass
        return False
    try:
        setattr(k, "_last_status_snap_t", now_m)
    except Exception:
        pass
    return True
