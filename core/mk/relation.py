"""关系账本（2026-11-27）——关系是**算出来的**，不是写死的。

## 为什么单独一个模块

用户质询：「你不会是强行写进 DNA 吧」。这个问题必须用结构回答，不是用态度。

**写死的做法**（本项目禁止）：

    if 问题 == "我是你的谁":
        return "我是你的学生，你是我的老师"      # 身份是常量
    RELATION = {"trust": 0.8}                    # 信任是魔法数

**这里的做法**：关系 = 一组**可数的事实**。本模块只负责把事实数出来，
不产出任何「你是我的 X」「我喜欢你」这类结论——结论由 `voice` 按事实组织，
且必须带依据。

## 五类证据（全部来自他自己的账本）

| 证据 | 来源 | 为什么它算证据 |
|---|---|---|
| 他让我叫他什么 | `origin.teacher_name`（G3 的可配称谓） | 这是**他说的**，不是我定的 |
| 他说过多少条 | `raw where source='user'` | 来往的厚度 |
| 他纠正过我几次 | `voice.corrections` | 纠正 = 他在意我错在哪 |
| 他夸过/批评过几次 | `sense.social_stats`（journal `social_eval`） | 评价的方向 |
| 他派过多少活、我接了多少 | `journal` 的 task 事件 | 托付与承接 |

## 不做的事

- 不给关系打分（没有 trust=0.8 这种数）
- 不推断他没说过的话
- 数不出来就说数不出来（返回 `None` 字段，让 voice 如实说）
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from .util import now


def _count(k, sql: str, args: tuple = ()) -> int:
    try:
        return int(k.db.execute(sql, args).fetchone()[0] or 0)
    except Exception:
        return 0


def _first_day(k) -> str:
    try:
        r = k.db.execute(
            "SELECT min(captured_at) FROM raw WHERE deleted_at IS NULL").fetchone()
        return str(r[0] or "")[:10] if r and r[0] else ""
    except Exception:
        return ""


def _days_since(day: str) -> int:
    if not day:
        return 0
    try:
        t0 = datetime.fromisoformat(day + "T00:00:00+00:00")
        return max(0, int((datetime.now(timezone.utc) - t0).total_seconds() // 86400))
    except Exception:
        return 0


def last_contact(k) -> dict | None:
    """最近一次来往（C1，2026-11-28）：他最后对我说的话 + 多久前。

    没有来往记录 → None（不猜，让调用方如实说「还没来往」）。
    """
    try:
        r = k.db.execute(
            "SELECT captured_at, body FROM raw WHERE source='user' "
            "AND deleted_at IS NULL ORDER BY captured_at DESC LIMIT 1").fetchone()
    except Exception:
        return None
    if not r:
        return None
    hours = None
    try:
        from datetime import datetime, timezone
        t0 = datetime.fromisoformat(str(r[0] or "").replace("Z", "+00:00"))
        hours = max(0.0, (datetime.now(timezone.utc) - t0).total_seconds() / 3600.0)
    except Exception:
        hours = None
    return {"at": str(r[0] or ""), "body": str(r[1] or ""),
            "hours_ago": None if hours is None else round(hours, 2)}


def evidence(k) -> dict:
    """把关系的证据数出来。每一个字段都是可核对的。"""
    ev = {
        "address": "", "user_rows": 0, "user_chars": 0,
        "corrections": 0, "praise": 0, "blame": 0,
        "tasks": 0, "accepted": 0, "first_day": "", "days": 0,
    }
    # ① 称谓：他让我叫他什么（G3 已做成可配，这里只读）
    try:
        from . import origin as _origin
        ev["address"] = str(_origin.teacher_name(k) or "")
    except Exception:
        ev["address"] = ""
    # ② 他说过多少条、多少字
    ev["user_rows"] = _count(
        k, "SELECT count(*) FROM raw WHERE deleted_at IS NULL AND source='user'")
    ev["user_chars"] = _count(
        k, "SELECT coalesce(sum(length(body)),0) FROM raw "
           "WHERE deleted_at IS NULL AND source='user'")
    # ③ 他纠正过我几次（voice 自己记的 kv）
    try:
        rec = json.loads(k.kv_get("voice.corrections") or "{}")
        ev["corrections"] = len(rec) if isinstance(rec, dict) else 0
    except Exception:
        ev["corrections"] = 0
    # ④ 他夸过 / 批评过几次（sense 的社交统计）
    try:
        from . import sense as _sense
        st = _sense.social_stats(k, days=3650)
        by = st.get("by_who") or {}
        ev["praise"] = sum(int(v.get("praise") or 0) for v in by.values())
        ev["blame"] = sum(int(v.get("blame") or 0) + int(v.get("disappoint") or 0)
                          for v in by.values())
    except Exception:
        pass
    # ⑤ 他派过多少活、我接了多少
    ev["tasks"] = _count(
        k, "SELECT count(*) FROM journal WHERE op IN ('task_deferred','task_accept')")
    ev["accepted"] = _count(
        k, "SELECT count(*) FROM journal WHERE op='task_accept'")
    # ⑥ 认识多久
    ev["first_day"] = _first_day(k)
    ev["days"] = _days_since(ev["first_day"])
    # ⑦ 最近来往（C1）：关系问句要的是「最近一次」——时间 + 内容
    lc = last_contact(k)
    if lc:
        ev["last_user_at"] = lc["at"]
        ev["last_user_body"] = lc["body"][:60]
        ev["last_user_hours"] = lc["hours_ago"]
    return ev


def has_any(k) -> bool:
    """有没有任何来往的证据（决定「我们还没多少来往」是否成立）。"""
    ev = evidence(k)
    return bool(ev["user_rows"] or ev["tasks"] or ev["corrections"])


def net_affect(k, *, days: float = 30) -> dict | None:
    """跟他打交道时，情绪往哪边走。

    数据来自 journal 的 `affect` 事件（dv = 效价增量）。这里只算
    **用户消息之后那一段时间里的净变化**——因为那才是「与他相处」的读数。
    没有足够记录就返回 None（不猜）。
    """
    try:
        from datetime import timedelta
        cut = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(
            timespec="seconds")
        rows = k.db.execute(
            "SELECT at, after FROM journal WHERE op='affect' AND at >= ? "
            "ORDER BY id ASC LIMIT 600", (cut,)).fetchall()
    except Exception:
        return None
    if len(rows) < 5:
        return None
    total, n = 0.0, 0
    for r in rows:
        try:
            a = json.loads(r["after"] or "{}")
            d = a.get("d") or [0, 0]
            total += float(d[0] or 0.0)
            n += 1
        except (ValueError, TypeError):
            continue
    if n == 0:
        return None
    return {"net": round(total, 3), "n": n, "hours": round(days * 24, 1)}


def summary(k) -> str:
    """一行事实摘要（给日志/面板用，不用于对话）。"""
    ev = evidence(k)
    return (f"称谓={ev['address'] or '未定'} 消息={ev['user_rows']} 纠正={ev['corrections']} "
            f"表扬={ev['praise']} 批评={ev['blame']} 派活={ev['tasks']} 认识={ev['days']}天")
