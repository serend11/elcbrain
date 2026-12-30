"""
一步世界模型（阶段 1）—— 给定当下情境，推演"接下来最可能发生什么"。

只做一步。多步会指数放大误差，一步命中率稳不住之前，多步只是自我感动。

三个打分源，全部来自已有结构（无训练、无 LLM）：
  ① 类比后继  在记忆里找与当下最像的过去情境 → 它之后发生了什么
              （Hassabis 2007：预演建在记忆上；Schacter 2007：回忆与想象共用回路）
  ② 话题连续  候选与当下最后一条的相似度（事情通常顺着当前线索走）
  ③ 图式一致  候选与 schema_node 槽位骨架的重合（阶段0 的产出接进来）

转移从 temporal 边估（时间相邻），候选生成从后继 + 同图式成员来。
输出仍是命题：{next, p, basis}，basis 指向具体记忆 id —— 可追溯是护城河。
"""
from __future__ import annotations

import json

from .util import tokenize

# 打分权重：主信号是"上次类似情境之后发生了什么"，连续性是先验，图式是弱约束。
# 三个数是有意粗糙的 —— 20 个情境的评测集撑不起更细的调参（那是假精度）。
W_ANALOG, W_CONTINUITY, W_CONGRUENCE, W_ACTION = 0.55, 0.30, 0.15, 0.20


def _load_context(k, state, limit: int = 3) -> list[dict]:
    """把 state 归一成 [{id?, body}]。三种输入形态：
    None → 库里最近 limit 条（"我现在所处的上下文就是刚发生的"）
    str / [str] → 直接当上下文文本（不在库里也算数——"当下"不需要是记忆）
    [dict] → 原样透传
    """
    if state is None:
        rows = [dict(r) for r in k.db.execute(
            "SELECT id, body FROM raw WHERE deleted_at IS NULL "
            "ORDER BY captured_at DESC, id DESC LIMIT ?", (limit,))]
        return list(reversed(rows))
    items = [state] if isinstance(state, str) else list(state)
    out = []
    for it in items[-limit:]:
        if isinstance(it, dict):
            out.append(it)
            continue
        row = k.db.execute("SELECT id,body FROM raw WHERE id=?", (it,)).fetchone()
        if row:
            out.append({"id": row["id"], "body": row["body"]})
            continue
        # 传的是正文而不是 id：**必须按正文找回 id**，否则"候选池要排除上下文"
        # 这一步会失效（id 是文本、池子的键是 raw_id），结果模型会预测"刚刚发生过的事"。
        row = k.db.execute(
            "SELECT id,body FROM raw WHERE body=? AND deleted_at IS NULL LIMIT 1",
            (it,)).fetchone()
        out.append({"id": row["id"], "body": row["body"]} if row
                   else {"id": it, "body": it})
    return out


def _mean_vec(vecs):
    if not vecs:
        return None
    import numpy as np
    return list(np.mean(np.array(vecs, dtype=np.float32), axis=0))


def _analogs(k, ctx_vec, pool: int = 500, top: int = 3) -> list[tuple[str, str, float]]:
    """记忆里与当下最像的过去情境（embedding 余弦，不走向量索引，避免 RRF 把"最近"
    当相关性）。返回 [(id, body, sim)]。

    ponytail: 每次全扫最近 pool 条（500 × 512 维 ≈ 毫秒级）。10 万条库要 ANN 或
    缓存池 —— 那是阶段2 的对账规模问题，现在不做。
    """
    from .embed import cosine
    rows = [dict(r) for r in k.db.execute(
        "SELECT id, body FROM raw WHERE deleted_at IS NULL AND valid_until IS NULL "
        "ORDER BY captured_at DESC LIMIT ?", (pool,))]
    scored = []
    for r in rows:
        scored.append((r["id"], r["body"], float(cosine(ctx_vec, k._embed(r["body"])))))
    scored.sort(key=lambda x: -x[2])
    return scored[:top]


def _successors(k, raw_id: str, limit: int = 3,
                exclude: set[str] | None = None) -> list[dict]:
    """时间后继：这一步之后实际发生了什么（temporal 边，按发生时间排）。

    返回带 edge_id 与 trust —— 没有 edge_id 就没法把预测误差归因到具体的边
    （learn.credit 靠它），没有 trust 就学不动（改了也没人读）。
    """
    out = []
    for r in k.db.execute(
            "SELECT r.id, r.body, e.id AS edge_id, coalesce(e.trust, 1.0) AS trust "
            "FROM idx_edge e JOIN raw r ON r.id = e.dst "
            "WHERE e.src=? AND e.pred='temporal' AND e.invalidated_at IS NULL "
            "AND r.deleted_at IS NULL ORDER BY r.captured_at, r.id LIMIT ?",
            (raw_id, max(limit, 8))):
        if exclude and r["edge_id"] in exclude:
            continue
        out.append(dict(r))
        if len(out) >= limit:
            break
    return out


def _schema_slots(k, ctx_tokens: set[str]) -> list[tuple[str, dict, list[str]]]:
    """与当下 token 有交集的 schema（阶段0 产出）。没有就是空 —— 阶段1 不依赖阶段0 跑过。"""
    out = []
    for r in k.db.execute("SELECT id,scope_key,slots,members FROM schema_node"):
        try:
            slots = json.loads(r["slots"])
            members = json.loads(r["members"])
        except (ValueError, TypeError):
            continue
        fixed = set(slots.get("fixed") or {})
        if fixed & ctx_tokens:
            out.append((r["id"], slots, members))
    return out


def step(k, state=None, action: str | None = None,
         candidates: list[str] | None = None, *, topk: int = 3,
         exclude_edges: set[str] | None = None, analog_top: int = 3,
         bill: bool = True, exclude_ids: set[str] | None = None) -> dict:
    """推一步。

    state        None=用库里最近 3 条；也可给文本列表（"当下"不必已在库里）
    action       可选。给了就偏向与动作词重合的候选（"我打算推进合同"）
    candidates   给了就只在其间排序（评测/三选一）；不给就自己生成候选
    返回 {"next": [...], "basis": {...}}；next 每项 {body, p, id?, why}
    """
    from .embed import cosine
    ctx = _load_context(k, state)
    if not ctx:
        return {"skipped": "记忆里还没有可比的情境"}

    # 预演是要花钱的（自主性 P0）：预算免费时，想法会无限展开。
    # 2026-11-29 转正（budget.auto 已删）：一步扣 STEP_COST，不够就不推。
    # 注意：**先确认推得动再扣费** —— 推不动还收钱是坑人。
    if bill and True:
        from . import budget
        paid = budget.charge(k, "simulate", budget.STEP_COST)
        if not paid["ok"]:
            return {"skipped": f"预算不足：{paid['reason']}", "basis": {}}

    exclude_edges = set(exclude_edges or ())
    exclude_ids = set(exclude_ids or ())
    ctx_vecs = [k._embed(c["body"]) for c in ctx]
    ctx_vec = _mean_vec(ctx_vecs)
    ctx_tokens = set()
    for c in ctx:
        ctx_tokens |= set(k._content_tokens(c["body"]))

    anal = _analogs(k, ctx_vec, top=analog_top)
    succ_pool: list[dict] = []      # {id, body, asim, edge, trust}
    for aid, _abody, asim in anal:
        for sp in _successors(k, aid, 4, exclude=exclude_edges):
            succ_pool.append({"id": sp["id"], "body": sp["body"], "asim": asim,
                              "edge": sp["edge_id"], "trust": float(sp["trust"])})
    schemas = _schema_slots(k, ctx_tokens)

    # 同一条候选句可能被多条边指过来：只要有一条 trust=1，单罚一条就白罚了
    # （实测：59/73 个样本有 credit_edges，命中率却一点没动）。所以按**均值**罚。
    trust_by_body: dict[str, list[float]] = {}
    for p in succ_pool:
        trust_by_body.setdefault(p["body"], []).append(p["trust"])

    def score(body: str) -> tuple[float, dict]:
        v = k._embed(body)
        # trust 是学出来的可靠性：1.0 时系数为 1（不改变老排序），
        # 预测落空后被压下去，同一条路下次就不那么容易被选中。
        raw = max((p["asim"] * float(cosine(v, k._embed(p["body"])))
                   for p in succ_pool), default=0.0)
        ts = trust_by_body.get(body) or [1.0]
        analog = raw * (0.3 + 0.7 * (sum(ts) / len(ts)))
        cont = float(cosine(v, ctx_vecs[-1]))
        congru = 0.0
        sid = None
        for sch_id, slots, _members in schemas:
            m = _match(body, slots)
            if m > congru:
                congru, sid = m, sch_id
        total = W_ANALOG * analog + W_CONTINUITY * cont + W_CONGRUENCE * congru
        if action:
            at = set(tokenize(action))
            total += W_ACTION * len(at & set(tokenize(body))) / max(1, len(at))
        return total, {"analog": round(float(analog), 3),
                       "continuity": round(float(cont), 3),
                       "congruence": round(float(congru), 3), "schema": sid}

    if candidates:
        scored = [(b, *score(b)) for b in candidates]
    else:
        pool: dict[str, str] = {}
        for p in succ_pool:
            pool[p["id"]] = p["body"]
        for _sid, _slots, members in schemas:
            for rid in members:
                if rid not in pool:
                    body = _body_of(k, rid)
                    if body:
                        pool[rid] = body
        # 已经发生的不再"预测"（上下文自身排除）；被评测的那条也要排除 ——
        # 不排除等于"答案就在候选里"，命中率会假到 100%。
        for c in ctx:
            pool.pop(c.get("id"), None)
        for rid in exclude_ids:
            pool.pop(rid, None)
        scored = [(b, *score(b)) for b in pool.values()][:40]
        if not scored:
            return {"skipped": "没有可推的候选（先攒一些时间相邻的记忆）"}

    scored.sort(key=lambda x: -x[1])
    # 归因只认"撑着第一名的那条边"：把整批候选用过的边都罚一遍是误伤
    # （一条边参与了但没起作用，不该替别人的错背锅）。
    top_body = scored[0][0]
    credit_edges = [p["edge"] for p in succ_pool if p["body"] == top_body][:1]
    import math
    mx = scored[0][1] or 1e-9
    exps = [math.exp((s - mx) * 3.0) for _, s, _ in scored]
    z = sum(exps)
    nxt = []
    for (body, s, comp), e in zip(scored[:topk], exps[:topk]):
        nxt.append({"body": body, "p": round(e / z, 3), "why": comp})
    out = {"next": nxt,
           "basis": {"analogs": [{"id": a, "sim": round(float(s), 3)} for a, _, s in anal],
                     "successors": [{"id": p["id"], "body": p["body"][:30],
                                     "edge": p["edge"], "trust": round(p["trust"], 3)}
                                    for p in succ_pool[:6]],
                     "edges": sorted({p["edge"] for p in succ_pool}),
                     "credit_edges": credit_edges,
                     "schemas": [s for s, _slots, _mem in schemas],
                     "context": [c.get("id") for c in ctx]},
           "action": action}
    # 母语层（2026-11-24 定案：思考不编译，出口才编译）：
    # 开关 scene.frame 打开时，把本次推演升级成场景帧（帧吃同一份 ctx，
    # 候选进 candidates 段）。关闭时**不加 frame 键**——老契约逐位不变。
    try:
        from . import scene_frame as SF
        fr = SF.build(k, ctx_objs=ctx,
                      extra=[{"id": None, "body": b} for b in
                             [x["body"] for x in nxt]])
        if fr is not None:
            out["frame"] = fr
    except Exception:
        pass                                   # 母语层是可选层：拉不起来不毁预演
    return out


def _match(body: str, slots: dict) -> float:
    from .abstraction import match
    return match(body, slots)


def _body_of(k, raw_id: str) -> str:
    row = k.db.execute("SELECT body FROM raw WHERE id=? AND deleted_at IS NULL",
                       (raw_id,)).fetchone()
    return row["body"] if row else ""
