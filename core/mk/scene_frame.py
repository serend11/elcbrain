"""场景帧：机器母语层（2026-11-24 架构定案）。

核心原则：**思考不编译，出口才编译。**
本模块是"不编译"的那一层——scene_frame 是预演/做梦/思考的统一对象
（结构化空间表征，Kosslyn 意象的科学形态），**不含任何人类语言结构**。

四要素，全部来自现有结构（现算不落库，同 body.state 的读时现算原则）：

  entities    上下文的内容词（词面，不假装 NER——铁律"没有实体识别就用字面匹配"）
  relations   schema_node 槽位命中（fixed/var 骨架即关系，CA3 关系表征的工程形态）
  transitions temporal 边（带 edge_id + trust——学过的可靠性直接可用）
  marks       body.state(fatigue/alertness) + mood(valence/arousal/repair)
              （躯体标记：预演时每个"下一步"自带的好坏感）
  basis       全部 raw_id / schema_id / edge_id，逐项可反查

开关 `scene.frame` 默认关；关闭时 build() 返回 None（零开销，老路径零影响）。

消费方（只读，不改任何老路径）：

  worldmodel.step   → 输出 `frame` 字段（预演真化：候选升级为帧 delta）
  voice.compose     → 帧 → 构式 → 句子（出口编译，人话后端）
  creature_render   → marks → 表情/动作参数（情绪的运动表达后端）
  webapi /api/scene → 原样透传（机器互操作不过人类语言的桥）

验收口径（母语层，非出口）：帧的预测质量用"转移预测精度"测，PPL 不进来。
"""
from __future__ import annotations

import json

# 帧容量上限：一帧看全，但不能无限大（长文上下文会爆）
MAX_ENTITIES = 12
MAX_RELATIONS = 6
MAX_TRANSITIONS = 8


def on(k) -> bool:
    """母语层场景层（2026-11-29 转正，scene.frame 已删）：无条件生效；
    场景层空/不中时代码自然降级到老的一次性 compose（结构内建）。"""
    return True


def _ctx_rows(k, ctx_ids=None, limit: int = 3) -> list[dict]:
    """构建帧的上下文：给定 id 列表，或库里最近 limit 条。"""
    if ctx_ids:
        out = []
        for rid in ctx_ids:
            row = k.db.execute(
                "SELECT id, body, captured_at FROM raw "
                "WHERE id=? AND deleted_at IS NULL", (rid,)).fetchone()
            if row:
                out.append(dict(row))
        return out
    return [dict(r) for r in k.db.execute(
        "SELECT id, body, captured_at FROM raw "
        "WHERE deleted_at IS NULL AND body NOT LIKE '刚才走神%' "
        "ORDER BY captured_at DESC, id DESC LIMIT ?", (limit,))][::-1]


def _entities(k, ctx: list[dict]) -> list[str]:
    """实体 = 上下文的内容词（词面，不抽主体、不假装 NER）。"""
    toks: list[str] = []
    for c in ctx:
        for t in k._content_tokens(c.get("body") or ""):
            if t not in toks:
                toks.append(t)
    # 频次优先（内容词按出现次数排；同频保持原序——确定性）
    # 注意：排序键里不能用 toks.index（排序中列表变异 → ValueError，踩过）
    freq = {}
    for c in ctx:
        for t in k._content_tokens(c.get("body") or ""):
            freq[t] = freq.get(t, 0) + 1
    order = {t: i for i, t in enumerate(toks)}
    toks.sort(key=lambda t: (-freq.get(t, 0), order[t]))
    return toks[:MAX_ENTITIES]


def _relations(k, token_set: set[str]) -> list[dict]:
    """关系 = 与上下文有交集的图式槽位骨架（fixed/var 即关系）。"""
    out = []
    try:
        rows = list(k.db.execute(
            "SELECT id, scope_key, slots, support FROM schema_node"))
    except Exception:
        return out
    for r in rows:
        try:
            slots = json.loads(r["slots"] or "{}")
        except (ValueError, TypeError):
            continue
        fixed = set(slots.get("fixed") or {})
        if not (fixed & token_set):
            continue
        out.append({"schema": r["id"], "scope": r["scope_key"],
                    "fixed": sorted(fixed)[:6],
                    "var": list(slots.get("var") or [])[:4],
                    "support": int(r["support"] or 0)})
        if len(out) >= MAX_RELATIONS:
            break
    return out


def _transitions(k, ctx: list[dict]) -> list[dict]:
    """转移 = temporal 边（带 edge_id 与 trust——预测误差回写的落点）。"""
    out = []
    for c in ctx:
        try:
            rows = k.db.execute(
                "SELECT e.id AS edge, e.dst AS to_id, e.trust, "
                "       e.weight, r.body AS to_body "
                "FROM idx_edge e JOIN raw r ON r.id = e.dst "
                "WHERE e.src=? AND e.pred='temporal' AND e.invalidated_at IS NULL "
                "AND r.deleted_at IS NULL ORDER BY e.id", (c["id"],))
        except Exception:
            continue
        for r in rows:
            out.append({"from": c["id"], "to": r["to_id"],
                        "body": (r["to_body"] or "")[:40],
                        "edge": r["edge"],
                        "trust": round(float(r["trust"] if r["trust"] is not None
                                             else 1.0), 3),
                        "weight": round(float(r["weight"] or 1.0), 3)})
            if len(out) >= MAX_TRANSITIONS:
                return out
    return out


def _marks(k) -> dict:
    """躯体标记 = 身体状态 + 情绪（真实内感受来源，不是模拟）。"""
    out = {"fatigue": None, "alertness": None,
           "valence": None, "arousal": None, "repair": None}
    try:
        from . import body
        b = body.state(k)
        out["fatigue"] = b.get("fatigue")
        out["alertness"] = b.get("alertness")
    except Exception:
        pass
    try:
        m = k.mood()
        out["valence"] = m.get("valence")
        out["arousal"] = m.get("arousal")
        out["repair"] = bool(m.get("repair"))
    except Exception:
        pass
    return out


def build(k, ctx_ids=None, at: str | None = None,
          extra: list[dict] | None = None,
          ctx_objs: list[dict] | None = None) -> dict | None:
    """构建场景帧。开关关闭返回 None（调用点据此走老路径）。

    ctx_ids   上下文条目 id 列表；None = 最近 3 条
    ctx_objs  直接给上下文对象 [{id?, body}]（worldmodel 用：它的
              "当下"可能不在库里，按 id 查会丢）
    extra     额外候选（worldmodel 用：待打分的 next 候选
              [{id?, body}]），帧里作为 candidates 段，不参与转移估计
    返回 {entities, relations, transitions, marks, candidates, basis, ctx}
    """
    if not on(k):
        return None
    ctx = [{"id": c.get("id"), "body": c.get("body") or ""}
           for c in (ctx_objs or [])] or _ctx_rows(k, ctx_ids)
    if not ctx and not extra:
        return {"skipped": "记忆里还没有可比的情境", "basis": []}

    ents = _entities(k, ctx)
    token_set = set(ents)
    rels = _relations(k, token_set)
    trans = _transitions(k, ctx)
    marks = _marks(k)

    cands = []
    for c in (extra or []):
        body = c.get("body") or ""
        toks = list(k._content_tokens(body))[:6] if body else []
        cands.append({"id": c.get("id"), "body": body[:80],
                      "tokens": toks})

    basis = [c["id"] for c in ctx]
    basis += [r["schema"] for r in rels]
    basis += [t["edge"] for t in trans]

    return {"entities": ents,
            "relations": rels,
            "transitions": trans,
            "marks": marks,
            "candidates": cands,
            "ctx": [{"id": c["id"], "body": (c.get("body") or "")[:80]}
                    for c in ctx],
            "basis": [b for b in basis if b]}


def to_json(frame: dict | None) -> str:
    """帧的可透传序列化（API/MCP 后端用；机器互操作不过人类语言的桥）。"""
    return json.dumps(frame or {}, ensure_ascii=False)


def describe(frame: dict | None) -> dict:
    """给两个非人后端用的摘要（creature/API 只读这几项）。"""
    if not frame:
        return {}
    m = frame.get("marks") or {}
    return {"n_entities": len(frame.get("entities") or []),
            "n_relations": len(frame.get("relations") or []),
            "n_transitions": len(frame.get("transitions") or []),
            "valence": m.get("valence"), "arousal": m.get("arousal"),
            "fatigue": m.get("fatigue"), "repair": m.get("repair")}
