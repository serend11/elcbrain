"""决策解释后端：把机器母语的一步，译成一句人话理由（2026-11-25）。

为什么需要它（对"思考不可语言化"的修正）：
"思考不编译、出口才编译"是说**内部不许用人话**，不是"说不出为什么"。
内部是数字（Q 值/候选分/转移概率）——那正是可解释的原料：每个数字都能
追到一次具体经历。缺的从来不是"语言能力"，是**这个后端本身**（第三个
出口适配器：voice 说事实、creature 做表情、explain 讲理由）。

三条约束（与全系统一致）：
  ① 零 LLM：模板 + 数字 + 台账，不生成没有依据的因果；
  ② 每个理由必须挂一个可查的账：Q 值来自 `arcade.lessons`，
     台账来自哪一局、哪个格子；
  ③ 没有记录就承认——"我还没走过需要解释的一步"，不编动机。
"""
from __future__ import annotations

import json

from .util import now

KEY = "explain.last"


def remember(k, rec: dict) -> None:
    """记下最近一步（只保留一步：解释问的是"刚才"，不是历史全量）。"""
    rec = dict(rec)
    rec["at"] = now()
    k.kv_set(KEY, json.dumps(rec, ensure_ascii=False))


def last(k) -> dict | None:
    raw = k.kv_get(KEY)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def _lessons(k) -> dict:
    try:
        return json.loads(k.kv_get("arcade.lessons") or "{}")
    except (TypeError, ValueError):
        return {}


def _fmt(x) -> str:
    try:
        return f"{float(x):.2f}"
    except (TypeError, ValueError):
        return str(x)


def why(k) -> dict:
    """把最近一步译成"我为什么这么走"。没有记录 → 如实说没有。"""
    rec = last(k)
    if not rec:
        return {"ok": False, "kind": "none", "basis": [], "evidence": [],
                "reply": "我还没走过需要解释的一步——你先让我做点什么，我才能说为什么。"}
    q = rec.get("q") or {}
    chose = rec.get("chose")
    if not q or not chose:
        return {"ok": False, "kind": "none", "basis": [], "evidence": [],
                "reply": "刚才那一步我没留下可解释的记录（只有动作，没有取舍）。"}
    # Q 值的键在游戏里是 0..3，动作名另存；统一转成 {动作名: 值}
    acts = rec.get("actions") or list(q)
    pairs = sorted(((acts[i] if i < len(acts) else str(i), float(v))
                    for i, v in enumerate(q.values())), key=lambda x: -x[1])
    best, bv = pairs[0]
    alt, av = pairs[1] if len(pairs) > 1 else ("—", 0.0)
    cv = dict(pairs).get(chose, 0.0)

    lessons = _lessons(k)
    nxt = rec.get("next")
    parts = []
    if chose == best:
        parts.append(f"我走「{chose}」这一步，是因为它这一刻的预期最好"
                     f"（{_fmt(cv)}，第二是「{alt}」{_fmt(av)}）")
    else:
        parts.append(f"我走「{chose}」不是因为它最好（最好的是「{best}」{_fmt(bv)}，"
                     f"它是{_fmt(cv)}），这一步是**试探**")
    # 最差方向：如果有台账，说清"为什么不敢走那边"
    worst, wv = pairs[-1]
    if worst != chose and lessons:
        cell = rec.get("next_of", {}).get(worst) if rec.get("next_of") else None
        rec_l = lessons.get(str(cell)) if cell else None
        if rec_l and rec_l.get("pain"):
            parts.append(f"没走「{worst}」，是因为那个格子（{cell}）我踩过 "
                         f"{rec_l['pain']} 次陷阱，最近一次在第 {rec_l['last_ep']} 局")
    if nxt:
        lr = lessons.get(str(nxt)) or {}
        if lr.get("food"):
            parts.append(f"结果走到了 {tuple(nxt)}：那个格子我吃到过 {lr['food']} 次食物")
        elif lr.get("pain"):
            parts.append(f"结果走到了 {tuple(nxt)}：这个格子我踩过 {lr['pain']} 次陷阱")
    td = rec.get("td")
    if isinstance(td, (int, float)) and abs(td) > 1e-9:
        parts.append(f"这一步之后，我对它的预期改了 {_fmt(td)}（预测误差）")
    reply = "；".join(parts) + "。"
    if lessons:
        reply += "（依据：微环境教训台账 arcade.lessons，按局号可查）"
    return {"ok": True, "kind": "explain", "basis": [], "reply": reply,
            "evidence": [{"type": "arcade_lessons", "cells": len(lessons)},
                         {"type": "decision", "chose": chose, "q": dict(pairs)}],
            "numbers": {"chosen": cv, "best": bv, "second": av, "td": td}}


# 问"这一步怎么回事"的各种说法（2026-11-26 补）：
# 体检 g3 问"你刚才是怎么找到食物的"，不含"为什么"，于是走普通检索 → 0/3。
# 这些问法要的都是**刚才那一步的取舍**，而 explain 手里正好有那份记录。
_ASK_STEP = ("为什么", "为啥", "怎么想的", "why", "怎么找到", "怎么走的",
             "怎么走", "为什么这么", "刚才怎么", "怎么做到", "怎么选",
             "为什么往", "凭什么", "哪来的把握", "怎么决定")


def trace_why(k) -> dict:
    """最近一条 W 的世界一步预测：我预测 X，后来 Y，对/错。

    数据来自 predict.py 的 `prediction` 表（category='trace_world'），
    外部证据是真实下一状态；这里只复述，不重新裁决。
    """
    try:
        row = k.db.execute(
            "SELECT claim,status,outcome,settled_at,confidence FROM prediction "
            "WHERE category='trace_world' AND status IN ('hit','miss') "
            "ORDER BY settled_at DESC LIMIT 1").fetchone()
    except Exception:
        row = None
    if not row:
        return {"ok": False, "kind": "trace_none", "basis": [], "evidence": [],
                "reply": "我还没有可复述的世界预测——还没在地牢里跑出一步。"}
    claim = row["claim"] or ""
    note = row["outcome"] or ""
    reply = (f"我预测{claim}，后来{note}，"
             + ("猜对了。" if row["status"] == "hit" else "我错了。"))
    return {"ok": True, "kind": "trace", "basis": [], "reply": reply,
            "evidence": [{"type": "prediction", "settled_at": row["settled_at"],
                          "confidence": row["confidence"]}]}


# 问"你之前预测得对不对"的说法。只在**真有世界预测台账**时接管，
# 否则返回 None，不能因为问法命中就抢走别的回答。
_ASK_PREDICT = ("之前预测", "上次预测", "猜错", "猜对", "打脸", "后来",
                "你说过", "你之前说", "错了吗", "哪儿错", "哪里错", "意外")


def answer(k, text: str = "") -> dict | None:
    """给 voice 的入口：问"这一步"且真有记录时接管。

    只有在**存在可解释的记录**时才接管（last() 非空）——否则返回 None，
    让正常检索回答，不能因为问法命中就把别人的问题抢走。
    """
    t = text or ""
    if any(m in t for m in _ASK_PREDICT):
        got = trace_why(k)
        if got.get("ok"):
            return got
        return None
    if not any(m in t for m in _ASK_STEP):
        return None
    if last(k) is None:                 # 没有"刚才那一步"，不接管
        return None
    # 领域隔离（2026-11-26）：`last()` 记的是**小游戏里的一步**。问别的事
    # （"你为什么总是重仓"）时不能拿迷宫走法回答——那是最刺眼的答非所问。
    # 判据：问题里出现游戏外的实词（不是"走/找/那边/方向/食物"这类），就不接管。
    # 世界词住 world.vocabulary()（C-10）：心智不背领域词表。
    _GAME_WORDS = ("走", "那边", "这边", "方向", "食物", "格子", "迷宫",
                   "这一步", "刚才", "墙", "陷阱", "路")
    try:
        from . import world as _w
        _world_words = _w.vocabulary(k)
    except Exception:
        _world_words = ()
    _OTHER = ("钱", "亏", "赚", "书", "读", "主人", "心情", "承诺", "答应") + _world_words
    if any(w in t for w in _OTHER) and not any(w in t for w in _GAME_WORDS):
        return None
    got = why(k)
    return got if got.get("ok") else got       # 没有记录也要如实说（不落回检索）


def stats(k) -> dict:
    rec = last(k) or {}
    return {"has_last": bool(rec), "at": rec.get("at"), "chose": rec.get("chose"),
            "lessons": len(_lessons(k))}
