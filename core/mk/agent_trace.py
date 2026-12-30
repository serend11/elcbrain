"""内心话 + 身体日志（2026-11-28，agent 身体的可见层）。

他每拍选动作的"为什么"只有 Q 值，没有一句话理由——这一层补的不是决策
（决策归 choice/Q，一行不改），是**决策的可见层**：

    thought_of(k, row)   事实骨架（Q 差距 / 上次同动作结果 / 情绪）→ 表达层
                         （lang.reword 若开走构式换说；particles.on 时句尾
                         挂他自己习得的语气词——内心话也是语言使用，用得
                         越多构式库长得越快）
    snap(k)              拍出口调用：取最新决策行 → thought → 落账
    record / since / last / clear

纪律（三条，与项目哲学对齐）：
  · thought 在动作**已经选完执行**之后生成——只读派生，不参与决策；
  · 内容全部来自他自己的数据（Q 表 / journal / 情绪），没有的如实缺省，
    绝不编（"没更多依据，如实说"也是一种内心话）；
  · 任何异常静默返回——观测层绝不干扰拍。

检查器（status_server /api/inner）读 journal op='agent_trace' 展示：
  last_thought = 最近一条；trace = 最近 20 条。
"""
from __future__ import annotations

import json

from .util import now

_THOUGHT_OPS_KEY = None


def on(k) -> bool:
    """行为追踪（2026-11-29 转正：agent_trace.on 已删，线上=1）。"""
    return True


def _flush_pending(k) -> None:
    """让攒批世界先落账（dungeon 等把动作缓在内存里，攒够 20 步/5 秒才写）。

    不 flush 的话内心话永远读到上一批（滞后一批 = 说错"这一拍"）。调用的是
    世界自己的公开契约 `flush`，世界侧零侵入；没有该函数的世界跳过。
    """
    try:
        from . import world as _w
        fn = getattr(_w.current(k), "flush", None)
        if callable(fn):
            fn(k)
    except Exception:
        pass


def _latest_row(k):
    """最新一条决策行（复用 postmortem 的展开逻辑：steps 攒批 → 逐步）。"""
    from . import postmortem as _pm
    _flush_pending(k)
    rows = _pm._rows(k, _pm._since(6), limit=30)
    return rows[0] if rows else None


def _last_same(k, op: str, before_id: int, act: str):
    """上一次同动作的结果（本行之前；不编）。"""
    try:
        rows = k.db.execute(
            "SELECT id, after FROM journal WHERE op=? AND id<? "
            "ORDER BY id DESC LIMIT 1", (op, before_id)).fetchone()
    except Exception:
        return None
    if not rows:
        return None
    try:
        d = json.loads(rows[1] or "{}")
    except (ValueError, TypeError):
        return None
    steps = d.get("steps")
    if steps:
        for s in reversed(steps):
            sd = s if isinstance(s, dict) else {}
            if str(sd.get("aid") or "").split(":", 1)[0] == act:
                r = sd.get("result", sd.get("reward"))
                return f"{'+' if isinstance(r, (int, float)) and r >= 0 else ''}{r}"
        return None
    r = d.get("result", d.get("reward"))
    if r is None and str(d.get("kind") or "") == "liquidated":
        r = -float(d.get("margin_lost") or 0)   # 强平的 result 语义：亏损
    if r is None:
        return None
    return f"{'+' if isinstance(r, (int, float)) and r >= 0 else ''}{r}"


def thought_of(k, row: dict) -> dict | None:
    """从最新决策行生成一条内心话。row 是 postmortem._rows 的形状。"""
    from . import world as _w
    from . import emotion as _em

    d = dict(row.get("data") or {})
    p = dict(row.get("params") or {})
    steps = d.get("steps")
    if steps:                                    # 攒批行：取最后一个动作
        s = steps[-1] if isinstance(steps[-1], dict) else {}
        d = {**d, **s}
        p = {**p, **(s.get("params") or {})}
    act = str(p.get("act") or d.get("aid") or "").split(":", 1)[0]
    if not act:
        return None
    state = str(p.get("state") or d.get("state") or "")
    aid = str(d.get("aid") or act)
    op = str(row.get("op") or "")

    # ── 内容源（全部已有数据）──────────────────────────
    name = ""
    try:
        name = _w.act_label(act, k)
    except Exception:
        name = act

    q_pick = q_next = None
    try:
        vals = _w.action_values(k, state) or {}
        if isinstance(vals, dict) and vals:
            ranked = sorted(vals.items(), key=lambda x: -float(x[1]))
            if str(ranked[0][0]).split(":", 1)[0] == act:
                q_pick = round(float(ranked[0][1]), 2)
                q_next = (round(float(ranked[1][1]), 2)
                          if len(ranked) > 1 else None)
    except Exception:
        pass

    last_same = _last_same(k, op, int(row.get("journal_id") or 0), act)
    try:
        mood = str((_em.state(k) or {}).get("label") or "")
    except Exception:
        mood = ""

    # ── 骨架（有据才说；没有依据也是一种如实）──────────
    bits = []
    if q_pick is not None:
        bits.append(f"我的手感它 {q_pick:+.2f} 分最高"
                    + (f"（次选 {q_next:+.2f}）" if q_next is not None else ""))
    if last_same:
        bits.append(f"上次这么干 {last_same}")
    why = "，".join(bits)
    # 意图≠执行的诚实门（2026-11-30 用户抓出）：内心话原先只取动作标签
    # （"市价做空"），但执行可能因余额不足失败（fills=0、result<0）——
    # 那就得如实说"想做但没做成"，不能假装成交。result 是这拍的决算：
    # 负数=没拿到好结果（开仓失败/亏损），这里只对"开仓类动作"补诚实表述。
    _open_act = act in ("long_market", "short_market", "long_limit", "short_limit")
    # postmortem 的展开行把决算放在 row["result"]；攒批行可能在 data 里。
    result = row.get("result")
    if result is None:
        result = d.get("result")
    _failed = isinstance(result, (int, float)) and result < 0
    _honest = "，但没做成（余额不足或没成交）" if (_open_act and _failed) else ""
    if why:
        skeleton = f"{name}{_honest}。{why}——所以这拍选它。心情{mood or '平'}。"
    else:
        skeleton = (f"{name}{_honest}。这一拍没有更多依据，如实说："
                    f"我按现在的手感选的。心情{mood or '平'}。")

    # ── 表达层（他自己的语言器官；关着就逐字）──────────
    reply = skeleton
    try:
        from . import lang as _lang
        r = {"ok": True, "reply": skeleton, "kind": "recall",
             "basis": [{"id": int(row.get("journal_id") or 0)}]}
        rr = _lang.reword(k, r)
        if isinstance(rr, dict) and rr.get("reply"):
            reply = str(rr["reply"])
    except Exception:
        reply = skeleton
    try:
        from . import particles as _pt
        if _pt.on(k):
            tail = _pt.pick(k, "陈述")
            if tail:
                if reply.endswith(("。", "！", "？")):
                    reply = reply[:-1] + tail + reply[-1]
                else:
                    reply += tail
    except Exception:
        pass

    return {"thought": reply, "skeleton": skeleton, "aid": aid, "act": act,
            "activity": op, "state": state, "q_pick": q_pick,
            "q_next": q_next, "last_same": last_same, "mood": mood,
            "result": result, "journal_id": int(row.get("journal_id") or 0)}


def record(k, t: dict) -> None:
    if not t:
        return
    after = {
        "thought": t.get("thought"), "aid": t.get("aid"),
        "act": t.get("act"), "activity": t.get("activity"),
        "mood": t.get("mood"), "q_pick": t.get("q_pick"),
        "q_next": t.get("q_next"), "last_same": t.get("last_same"),
        "result": t.get("result"), "at": now()}
    if t.get("think"):          # 带类型的少步思考（若调用方提供）
        after["think"] = t.get("think")
    k._journal("agent_trace", "kv", None, after=after)


def on_workspace(k, ev) -> None:
    """V1：state.changed 的真实订阅者——把统一工作空间焦点摘要挂到本拍（内存，不写库）。"""
    p = (ev or {}).get("payload") or {}
    try:
        k._ws_event = {"beat": int(p.get("beat") or 0),
                       "phase": str(p.get("phase") or ""),
                       "focus": str(p.get("focus") or ""),
                       "has_error": bool(p.get("has_error")),
                       "n_items": len(p.get("items") or ())}
    except Exception:                                       # noqa: BLE001
        pass
    return None


def snap(k) -> dict | None:
    """拍出口调用：最新决策行 → 内心话 → 落账。观测层异常绝不干扰拍。"""
    try:
        row = _latest_row(k)
        if not row:
            return None
        t = thought_of(k, row)
        if not t:
            return None
        # V1：推演已前置到 mind_loop.decide 仲裁之前（think_trace 常开、受门控）；
        # 这里不再在行动之后补想（think_trace 的"拍尾空转"已拆）。
        record(k, t)
        return t
    except Exception:
        return None


def since(k, n: int = 20) -> list[dict]:
    rows = k.db.execute(
        "SELECT after FROM journal WHERE op='agent_trace' "
        "ORDER BY id DESC LIMIT ?", (int(n),)).fetchall()
    out = []
    for r in rows:
        try:
            out.append(json.loads(r[0] or "{}"))
        except (ValueError, TypeError):
            continue
    return out


def last(k) -> dict | None:
    rows = since(k, 1)
    return rows[0] if rows else None
