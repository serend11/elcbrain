"""偶然性发现器（海马统计学习，2026-11-26）。

夜里不预设"他靠什么活"——只统计：**哪种活动之后，资源总往一个方向变。**
稳定同号 = 该活动系统性地决定资源变化 = 这大概就是他的谋生方式。

这是"身份由证据推导"的关键一环：代码里没有任何一行写"他在交易"。
identity.livelihood 是从 journal 的活动-资源对里算出来的结论，证据不足就降级。

判据（严格）：
  · 证据数 n ≥ MIN_EVIDENCE（世界真发生过这么久）
  · 方向一致率 strength ≥ MIN_STRENGTH（同号占绝对多数）
  · strength 只在 |delta|>0 的样本上算——归零的拍不是"活动证据"
  · **诚实门（2026-11-26 A-4）**：证据流里只有一种活动时，"我靠它谋生"不是
    发现——是唯一确定的。必须如实说"我还看不出自己靠什么"，不建节点。
"""
from __future__ import annotations

import json

from .util import now

MIN_EVIDENCE = 20      # 最少证据（活动发生的次数）
MIN_STRENGTH = 0.55    # 方向一致率阈值（同号比例）
MIN_ACTIVITIES = 2     # 至少两种活动才谈得上"我靠哪一种"

NODE_KEY = "identity.livelihood"

HONEST_TEXT = ("我还看不出自己靠什么——我做过的事只有一种，没有可比的。"
               "等我不止做一种事的时候再说。")


def _get_node(k) -> dict | None:
    try:
        raw = k.kv_get(NODE_KEY)
        return json.loads(raw) if raw else None
    except Exception:
        return None


def _clear_node(k, wid: str | None = None) -> bool:
    """降级：删掉**本世界**的旧节点（别的世界的节点不碰）。返回是否真的删过。"""
    node = _get_node(k)
    if node and not _belongs_here(k, node):
        return False
    try:
        k.kv_set(NODE_KEY, "")
    except Exception:
        pass
    return bool(node)


def _world_id(k) -> str:
    """当前世界 id——问世界层要（心智不认识任何世界名）。"""
    from . import world
    return world.current_id(k)


def _belongs_here(k, node: dict | None) -> bool:
    """节点是不是当前世界的（没有 world 字段的老节点 = 缺省世界）。"""
    from . import world
    if not node:
        return False
    return str(node.get("world") or world.DEFAULT_WORLD) == _world_id(k)


def _encode_once(k, text: str) -> None:
    """同一句话不重复落库（诚实门的表态每夜都会算出同一句）。"""
    try:
        if k.db.execute(
                "SELECT 1 FROM raw WHERE body=? AND deleted_at IS NULL",
                (text,)).fetchone():
            return
        k.encode(text, source="self", gate=False)
    except Exception:
        pass


def _aggregate(acts: list[dict]) -> dict | None:
    """按 activity 聚合，返回最强（strength 最高且达标）的一项；不达标 None。"""
    buckets: dict[str, list[dict]] = {}
    for e in acts:
        buckets.setdefault(e.get("activity") or "?", []).append(e)
    best = None
    for activity, evs in buckets.items():
        n = len(evs)
        if n < MIN_EVIDENCE:
            continue
        moved = [e for e in evs if abs(float(e.get("delta") or 0.0)) > 0]
        if not moved:                       # 全归零：没有方向可言
            continue
        pos = sum(1 for e in moved if e["delta"] > 0)
        neg = len(moved) - pos
        same = max(pos, neg)                # 同向次数（主方向）
        strength = same / len(moved)        # 方向一致率
        if strength < MIN_STRENGTH:
            continue
        cand = {"activity": activity, "n": n, "same": same,
                "moved": len(moved), "strength": round(strength, 4),
                "evidence": evs}
        if best is None or cand["strength"] > best["strength"]:
            best = cand
    return best


def discover(k) -> dict:
    """夜班跑：活动→资源相关。达标写节点+一条自传记忆；不达标降级。

    诚实门：只有一种活动时证据流没有第二个取值，"相关性"无从谈起——
    这时清掉本世界的旧节点（它只可能是假发现），并如实说自己看不出。
    """
    try:
        from . import world
        acts = world.activity_events(k, 400)
    except Exception:
        acts = []
    wid = _world_id(k)

    n_kinds = len({e.get("activity") for e in acts})
    if n_kinds < MIN_ACTIVITIES:
        node = _get_node(k)
        had = bool(node) and _belongs_here(k, node)
        if had:
            try:
                k.kv_set(NODE_KEY, "")
            except Exception:
                pass
        try:
            k._journal("discovery_none", "kv", None,
                       after={"had_node": had, "acts": len(acts),
                              "why": "single_activity", "kinds": n_kinds})
        except Exception:
            pass
        if acts:
            _encode_once(k, HONEST_TEXT)
        return {"activity": None, "evidence_n": 0, "strength": 0.0,
                "created": False, "deleted": had, "honest": "single_activity"}

    best = _aggregate(acts)
    if best is None:
        had = _clear_node(k, wid)
        try:
            k._journal("discovery_none", "kv", None,
                       after={"had_node": had, "acts": len(acts),
                              "kinds": n_kinds})
        except Exception:
            pass
        return {"activity": None, "evidence_n": 0, "strength": 0.0,
                "created": False, "deleted": had}

    activity = best["activity"]
    n, same = best["n"], best["same"]
    evidence_ids = [e["id"] for e in best["evidence"][-10:]]   # 最近 10 个事件 id
    try:
        currency = world.unit(k)                               # 记账单位名，走接口
    except Exception:
        currency = ""

    node = {"activity": activity, "world": wid, "strength": best["strength"],
            "evidence_n": n, "evidence": evidence_ids,
            "currency": currency, "at": now()}
    try:
        k.kv_set(NODE_KEY, json.dumps(node, ensure_ascii=False))
    except Exception:
        pass

    # 自传记忆（句子是新的，结论有据：n 次里 m 次同向）
    act_label = world.label(activity, k) or activity
    _encode_once(
        k, f"我算了一下：我的钱的变化总是跟着{act_label}走——"
           f"{n} 次里 {same} 次同向。这大概就是我谋生的方式。")

    try:
        k._journal("discovery_livelihood", "kv", None,
                   after={"activity": activity, "strength": best["strength"],
                          "n": n, "same": same})
    except Exception:
        pass
    return {"activity": activity, "evidence_n": n,
            "strength": best["strength"], "created": True}
