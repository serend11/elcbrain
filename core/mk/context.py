"""
当下情境（阶段 6）—— 让检索知道"此刻身在哪个局面"。

同一句话，在"正在谈星火"和"正在谈青松"下该想起不同的东西。
这不是日志（最近看过什么），是**还活跃着的上下文**：每条情境一个槽，
按半衰 6 小时衰减；低于 0.02 归零（状态层不许物理抹）。

接入方式（对接方案 4.1：不改老模块签名）：
  · 新函数 push / push_text / decay / bias / contextual_recall
  · 老 recall 一个字节不动；contextual_recall 是**外层重排**（score × (1+boost×匹配度)）
  · 唯一的写入点：CLI `mk context --push` / `--from-text`；tick 每小时衰减

为什么偏置乘在 score 上而不是过滤：过滤会让"当下"变成盲区，
而人要的是"更容易想起相关的"，不是"想不起别的"（Brown 1958 线索依赖提取）。
"""
from __future__ import annotations

import json
from datetime import timedelta

from .util import _dt, mentions, now, tokenize

HALF_LIFE_H = 6.0
FLOOR = 0.02


def _decayed(k, weight: float, updated_at: str) -> float:
    d = _dt(updated_at)
    if not d:
        return 0.0
    hours = max(0.0, ((_dt(now()) - d).total_seconds()) / 3600.0)
    return weight * (0.5 ** (hours / HALF_LIFE_H))


def decay(k) -> int:
    """惰性衰减：把所有槽按各自 updated_at 折算到现在。返回归零数。

    惰性而不是定时乘：定时乘会在错过的 tick 上少衰减一次；
    按 updated_at 算，进程停三天再开也对。
    """
    n0 = 0
    for r in k.db.execute("SELECT id, weight, updated_at FROM context_slot"):
        w = round(_decayed(k, float(r["weight"]), r["updated_at"]), 4)
        if w < FLOOR:
            w = 0.0
            n0 += 1
        k.db.execute("UPDATE context_slot SET weight=?, updated_at=? WHERE id=?",
                     (w, now(), r["id"]))
    return n0


def push(k, key: str, weight: float = 0.6, source: str = "manual") -> dict:
    """把一条情境推到当下。同 key 累加（封顶 1.0），不覆盖。

    累加而不是覆盖：同一局面被反复提到，说明它更重要（Roediger 提取练习）。
    """
    key = (key or "").strip()
    if not key:
        raise ValueError("情境 key 不能为空")
    w = max(0.0, min(1.0, float(weight)))
    decay(k)
    row = k.db.execute("SELECT weight FROM context_slot WHERE key=?", (key,)).fetchone()
    new = max(0.0, min(1.0, (float(row["weight"]) if row else 0.0) + w))
    k.db.execute(
        "INSERT INTO context_slot(key,weight,source,updated_at) VALUES(?,?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET weight=?,source=?,updated_at=?",
        (key, new, source, now(), new, source, now()))
    k._journal("context_push", "context_slot", key,
               after={"weight": round(new, 3), "source": source})
    return {"key": key, "weight": round(new, 3)}


def push_text(k, body: str, weight: float = 0.5, source: str = "encode") -> list[dict]:
    """从一段文本推情境：有人名推 person:，命中 schema 骨架推 topic:。

    没有 NER 就只做这两类 —— 项目名/主题靠阶段0 的 schema 认，不靠猜。
    """
    out = []
    for name in mentions(body)["names"][:3]:
        out.append(push(k, f"person:{name}", weight, source))
    toks = set(k._content_tokens(body))
    for r in k.db.execute("SELECT scope_key, slots FROM schema_node"):
        try:
            fixed = set(json.loads(r["slots"]).get("fixed") or {})
        except (ValueError, TypeError):
            continue
        if fixed & toks:
            out.append(push(k, f"topic:{r['scope_key']}", weight, source))
    return out


def slots(k, *, only_active: bool = True) -> list[dict]:
    decay(k)
    q = "SELECT * FROM context_slot"
    if only_active:
        q += " WHERE weight >= ?"
        return [dict(r) for r in k.db.execute(q + " ORDER BY weight DESC", (FLOOR,))]
    return [dict(r) for r in k.db.execute(q + " ORDER BY weight DESC")]


def bias(k, body: str) -> dict:
    """一条记忆与当前情境的匹配度：{key: weight}。key 的字面部分出现在正文里才算。

    不用向量：情境是"局面标签"，要的是精确触发（同 intents_for_query 的理由）。
    """
    toks = set(tokenize(body or ""))
    out = {}
    for r in slots(k):
        label = r["key"].split(":", 1)[-1]
        if label and (label in (body or "") or set(tokenize(label)) & toks):
            out[r["key"]] = float(r["weight"])
    return out


def clear(k) -> int:
    n = k.db.execute("DELETE FROM context_slot").rowcount
    k._journal("context_clear", "context_slot", None, after={"removed": n})
    return n


def contextual_recall(k, q: str, n: int = 5, *, pool: int | None = None,
                      boost: float = 4.0) -> list[dict]:
    """外层重排：召回照旧，名次分乘上"与当下情境的匹配度"。

    boost=4.0：情境全匹配（weight 1.0）时名次分 ×5 —— 实测要把第 8 名的
    相关条目提进前 5，2.0 不够（只能提到第 6）。代价是同质化更强，
    所以只在显式 `--with-context` 时启用，老 recall 一个字节不动。
    """
    base = k.recall(q, k=pool or max(12, n * 3), log=False)
    if not base:
        return []
    # 在**名次空间**里加权，不用 score 重排：recall 的返回顺序还含热度/折叠因素，
    # 按 score 排会改掉"没有情境时"的顺序 —— 那就违背了"默认不改老行为"。
    # 名次分 1/(rank+1) × (1+boost×匹配度)：无匹配时严格保序。
    scored = []
    for i, r in enumerate(base):
        m = bias(k, r.get("body", ""))
        f = max(m.values()) if m else 0.0
        scored.append(((1.0 / (i + 1)) * (1.0 + boost * f), i, r, m))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out = []
    for _s, _i, r, m in scored[:n]:
        r = dict(r)
        r["ctx"] = sorted(m)
        out.append(r)
    return out
