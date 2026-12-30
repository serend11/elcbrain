"""当前心愿（2026-12-06）—— 身体侧的"现在想做什么"，接到既有目标栈。

为什么需要
----------
`mk/goal.py` 是**既有的自主性目标栈**（三层 L1/L2/L3 + 五拍循环 + 四来源
生成，1068 行），它管的是"意识层面的目标"。本模块管的是**身体侧**的
"此刻想做什么"——MC 里想弄明白一个方块、想做一样材料齐了的东西。

**教训（2026-12-06 事故）**：本模块最初叫 `goal.py`，直接**覆盖**了既有
的 1068 行目标栈，导致 resident/autonomy/life 全线异常（全量回归 24 failed）。
已恢复原文件并改名 `wish.py`。**新建模块前必须先确认同名文件不存在**。

分工
----
- `goal.py`（既有）：大目标/子目标/微目标栈、`deviation()` 偏离立目标、
  `tick()` 五拍循环 —— 不动它；
- 本模块：由身体状态（缺口/好奇/材料）导出**一个即时心愿**，供身体侧
  课程提示用；心愿不是目标栈的一层，不进 journal 的 goal 通道。

纪律
----
- 心愿由**状态**导出，不是常量表（MC 曾写死 `_GOALS` 木镐链）；
- 一个都不成立 → None（如实"没特别想做的"，不硬编）；
- 只影响课程提示，不决定动作——动作仍由 affordances × 成功率 × 三头选出。
"""
from __future__ import annotations

import json

from . import skill_card
from .util import now

WISH_KEY = "wish.current"          # 当前心愿 {"item", "why", "kind", "at"}
WISH_LOG_KEY = "wish.history"      # 变更历史（可审计）
MAX_WISH_LOG = 50


def _load(k, key: str, default):
    try:
        v = json.loads(k.kv_get(key) or "")
        return v if isinstance(v, type(default)) else default
    except Exception:                                      # noqa: BLE001
        return default


def current(k) -> dict | None:
    g = _load(k, WISH_KEY, {})
    return g if g.get("item") else None


def _set(k, item: str, why: str, kind: str) -> dict:
    g = {"item": str(item), "why": str(why)[:160], "kind": str(kind),
         "at": now()}
    k.kv_set(WISH_KEY, json.dumps(g, ensure_ascii=False))
    hist = _load(k, WISH_LOG_KEY, [])
    hist.append(dict(g))
    k.kv_set(WISH_LOG_KEY, json.dumps(hist[-MAX_WISH_LOG:],
                                      ensure_ascii=False))
    try:
        k._journal("wish_set", "kv", None, after=g)
    except Exception:                                      # noqa: BLE001
        pass
    return g


def _craftable(k, inv: dict, cards: dict) -> list[str]:
    """已有材料 + 已知配方 → 现在就能做的东西（按产出数量降序）。"""
    out = []
    for item, card in (cards or {}).items():
        if int((inv or {}).get(item) or 0) > 0:
            continue
        ings = card.get("ingredients") or []
        if not ings:
            continue
        ok = True
        for ing in ings:
            any_of = ing.get("any_of") or []
            if any_of:
                have = sum(int((inv or {}).get(x) or 0) for x in any_of)
            else:
                have = int((inv or {}).get(
                    skill_card.item_key(ing.get("name") or "")) or 0)
            if have < int(ing.get("count") or 1):
                ok = False
                break
        if ok:
            out.append((int((card.get("output") or {}).get("count") or 1),
                        str(item)))
    out.sort(key=lambda x: (-x[0], x[1]))
    return [x[1] for x in out]


def propose(k, *, inventory: dict, cards: dict,
            novelty: list[str] | None = None,
            gaps: list[str] | None = None) -> dict | None:
    """由状态导出目标提案；一个都不成立 → None（如实"没特别想做的"）。

    优先级：缺口（我不懂的）> 好奇（没见过的）> 能做的（材料齐的）。
    """
    novelty = [str(x) for x in (novelty or []) if str(x).strip()]
    gaps = [str(x) for x in (gaps or []) if str(x).strip()]
    cur = current(k)

    # 1) 缺口：他发现自己不懂的事 → 目标是"搞懂它"
    for g in gaps:
        topic = g.split(":", 1)[-1]
        if topic and topic != "capability":
            if cur and cur.get("item") == topic:
                return cur
            return _set(k, topic, f"我发现自己不懂「{topic}」——先弄明白",
                        "gap")
    # 2) 好奇：刚见到没见过的东西
    if novelty:
        topic = novelty[0]
        if cur and cur.get("item") == topic:
            return cur
        return _set(k, topic, f"我刚见到没见过的东西「{topic}」——想弄明白",
                    "curiosity")
    # 3) 手上有材料 + 已知配方 → 能做什么
    can = _craftable(k, inventory, cards)
    if can:
        item = can[0]
        if cur and cur.get("item") == item:
            return cur
        return _set(k, item, f"材料齐了，可以做{item}", "craftable")
    return cur


def clear(k) -> None:
    k.kv_set(WISH_KEY, "{}")


def status(k) -> dict:
    g = current(k) or {}
    hist = _load(k, WISH_LOG_KEY, [])
    return {"current": g, "n_changes": len(hist),
            "last": hist[-3:] if hist else []}
