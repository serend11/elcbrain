"""自适应难度引擎（2026-11-29）—— "无限的套娃会变难"。

设计原则（与"像人"对齐）：
    · 难度控制器是**通用机制**（表现→难度参数），不含任何具体玩法——
      玩法参数（怪物血量、棋力）由各游戏自己解释难度值的含义
    · 数据来自他自己的表现窗口（最近 N 局），难度跟随能力——
      能力涨难度涨（无限递进），连败降难度（挫败保护）——
      这正是"心流通道"（Csikszentmihalyi flow channel）的自动化
    · 每次难度变化落 journal（difficulty_shift），可审计可回放

kv 布局：adaptive.<game> = {"level": n, "recent": [1,0,1,1,...]（最近表现）}
"""
from __future__ import annotations

import json

WINDOW = 5          # 表现窗口：最近 5 局
UP_STREAK = 3       # 窗口内 ≥3 胜 → 升难度
DOWN_LOSES = 3      # 窗口内 ≥3 负 → 降难度（挫败保护）


def state(k, game: str) -> dict:
    try:
        return json.loads(k.kv_get(f"adaptive.{game}") or "") or {"level": 1, "recent": []}
    except Exception:
        return {"level": 1, "recent": []}


def on_event(k, ev: dict) -> dict:
    """bus 订阅：一局结束 → 更新自适应难度。"""
    p = (ev or {}).get("payload") or {}
    return report(k, str(p.get("game") or ""), p.get("won"),
                  note=str(p.get("note") or "")[:80] or None)


def report(k, game: str, won, note: str | None = None) -> dict:
    """一局结束，上报表现。返回 {level, shifted}——难度值由游戏自己解释。

    won=None 表示这一局没有胜负概念（跑完固定步数即结束）——不参与难度
    判断，否则"跑完"会被当成连败去降难度（2026-12-07 P0②）。
    """
    st = state(k, game)
    if won is None:
        return {"level": st.get("level", 1), "shifted": 0,
                "skipped": "no_verdict"}
    st["recent"] = (st["recent"] + [1 if won else 0])[-WINDOW * 2:]
    shifted = 0
    w = st["recent"][-WINDOW:]
    if len(w) == WINDOW:
        if sum(w) >= UP_STREAK and all(x for x in w[-3:]):
            st["level"] += 1
            shifted = +1
            st["recent"] = []
        elif sum(w) <= WINDOW - DOWN_LOSES and not any(x for x in w[-3:]):
            if st["level"] > 1:
                st["level"] -= 1
                shifted = -1
            st["recent"] = []
    k.kv_set(f"adaptive.{game}", json.dumps(st, ensure_ascii=False))
    k._journal("difficulty_shift", "kv", None,
               after={"game": game, "level": st["level"], "shifted": shifted,
                      "note": (note or "")[:60]})
    return {"level": st["level"], "shifted": shifted}
