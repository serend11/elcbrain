"""
空闲重组（阶段 3）—— 发散：找"结构像、表面不像"的成对记忆，生成候选。

机制（简化版结构映射，Gentner 1983 的系统性原则）：
  结构 = 邻域签名（两条记忆的邻居们说的是不是同一类词）
  发散 = 表面相似度低（本来就长得像的，不值得"联想"）
  候选分 = 0.5 × 邻域重合 + 0.5 × (1 − 表面余弦)

生成器与评估器**不同源**：这里的 score 只用于排序；采纳/拒绝只来自外部裁决
（CLI 或前端）。自己给自己打分的"创意"是自嗨（Beaty 2015；对接方案·开源对照）。

候选有 TTL（默认 7 天）：过期的自动作废，不清理三天就变垃圾场。
"""
from __future__ import annotations

import json
from datetime import timedelta

from .util import _dt, now, sha16

MIN_SCORE_DEFAULT = 0.30
KEEP = 5          # 每周留 5 个候选（对接方案阶段 3 验收）


def _active_adjacency(k) -> dict[str, set[str]]:
    adj: dict[str, set[str]] = {}
    for r in k.db.execute(
            "SELECT src, dst FROM idx_edge WHERE invalidated_at IS NULL"):
        adj.setdefault(r["src"], set()).add(r["dst"])
        adj.setdefault(r["dst"], set()).add(r["src"])
    return adj


def _graph_metrics(k, sample: int = 200) -> dict:
    """图结构指标：平均最短路径 + 平均聚类系数（D6：看结构，不看边数）。

    ponytail: 采样 200 个节点 BFS，不是全图精确值。全图精确最短路径在
    10 万条上要几十秒，监控指标不需要那个精度；有需要再上近似算法。
    """
    adj = _active_adjacency(k)
    nodes = sorted(adj)[:sample]
    if len(nodes) < 3:
        return {"nodes": len(nodes), "edges": 0, "avg_path": None, "clustering": None}
    ns = set(nodes)
    lengths = []
    for s in nodes[:50]:                      # 起点也采样：50 × BFS
        dist = {s: 0}
        q = [s]
        while q:
            u = q.pop(0)
            for v in adj.get(u, ()):
                if v in ns and v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        lengths.extend(d for v, d in dist.items() if v != s)
    edges = sum(len([v for v in adj[u] if v in ns]) for u in nodes) // 2
    # 平均聚类系数（只看度 ≥2 的节点）
    cc = []
    for u in nodes:
        nb = [v for v in adj.get(u, ()) if v in ns]
        if len(nb) < 2:
            continue
        links = sum(1 for i in range(len(nb)) for j in range(i + 1, len(nb))
                    if nb[j] in adj.get(nb[i], ()))
        cc.append(2.0 * links / (len(nb) * (len(nb) - 1)))
    return {"nodes": len(nodes), "edges": edges,
            "avg_path": round(sum(lengths) / len(lengths), 2) if lengths else None,
            "clustering": round(sum(cc) / len(cc), 3) if cc else None}


def generate(k, n: int = 10, keep: int = KEEP, ttl_days: int = 7,
             min_score: float | None = None, limit: int = 60) -> dict:
    """扫最近的一批记忆，成对打分，留 top-keep 进候选池。

    limit 默认 60：pairs ≈ 1770，邻域签名与余弦都带缓存，毫秒级。
    """
    from .embed import cosine
    min_score = MIN_SCORE_DEFAULT if min_score is None else min_score
    rows = [dict(r) for r in k.db.execute(
        "SELECT id, body FROM raw WHERE deleted_at IS NULL AND valid_until IS NULL "
        "ORDER BY captured_at DESC LIMIT ?", (limit,))]
    if len(rows) < 4:
        return {"skipped": "记忆太少，联不想（至少 4 条）"}
    # 每周预算：池子里还有没裁决的候选，就不再想新的。
    # 否则跑两次攒十个，人会直接不看了 —— 候选一多就没人裁。
    open_n = k.db.execute(
        "SELECT count(*) FROM hypothesis WHERE status='candidate' AND expires_at > ?",
        (now(),)).fetchone()[0]
    if open_n >= keep:
        return {"skipped": f"候选池已满（{open_n} 个未裁决）—— 先裁决再想新的",
                "kept": 0}

    adj = _active_adjacency(k)
    toks = {r["id"]: set(k._content_tokens(r["body"])) for r in rows}
    vecs = {r["id"]: k._embed(r["body"]) for r in rows}

    def sig(rid: str) -> set[str]:
        out: set[str] = set()
        for nb in adj.get(rid, ()):
            out |= toks.get(nb, set())
        return out

    sigs = {r["id"]: sig(r["id"]) for r in rows}
    existing = {json.dumps(sorted(json.loads(r["parents"])))
                for r in k.db.execute(
                    "SELECT parents FROM hypothesis WHERE status IN ('candidate','accepted')")}

    scored = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            if b["id"] in adj.get(a["id"], ()):        # 已经连着的不算联想
                continue
            sa, sb = sigs[a["id"]], sigs[b["id"]]
            if len(sa) < 2 or len(sb) < 2:
                continue
            jac = len(sa & sb) / len(sa | sb)
            sim = float(cosine(vecs[a["id"]], vecs[b["id"]]))
            if sim > 0.9:                              # 几乎重复的不算发散
                continue
            score = 0.5 * jac + 0.5 * (1.0 - sim)
            if score < min_score:
                continue
            scored.append((round(score, 3), jac, sim, a, b))
    scored.sort(key=lambda x: (-x[0], x[3]["id"], x[4]["id"]))

    created = []
    t = now()
    exp = (_dt(t) + timedelta(days=ttl_days)).isoformat(timespec="seconds")
    for score, jac, sim, a, b in scored[:n]:
        key = json.dumps(sorted([a["id"], b["id"]]))
        if key in existing:
            continue
        hid = sha16(f"{a['id']}|{b['id']}|{t}")
        claim = (f"「{a['body'][:20]}」与「{b['body'][:20]}」可能是同一模式的两次出现"
                 f"（邻域重合 {jac:.0%}，表面相似 {sim:.0%}）")
        k.db.execute(
            "INSERT INTO hypothesis(id,claim,parents,score,status,created_at,expires_at) "
            "VALUES(?,?,?,?,'candidate',?,?)",
            (hid, claim, key, score, t, exp))
        k._journal("recombine", "hypothesis", hid,
                   after={"score": score, "jac": round(jac, 3), "sim": round(sim, 3)})
        created.append({"id": hid, "claim": claim, "score": score,
                        "parents": [a["id"], b["id"]]})
        if len(created) >= keep:
            break

    return {"created": created, "scanned": len(scored),
            "kept": len(created), "graph": _graph_metrics(k)}


def settle_hypothesis(k, hid: str, status: str, note: str = "") -> dict:
    """外部裁决：accept / reject。只此一次，拒绝也要理由（留痕）。"""
    if status not in ("accepted", "rejected"):
        raise ValueError("status 只能是 accepted / rejected")
    row = k.db.execute("SELECT * FROM hypothesis WHERE id=?", (hid,)).fetchone()
    if not row:
        raise ValueError(f"没有这个候选：{hid}")
    if row["status"] != "candidate":
        raise ValueError(f"已经裁决过了（{row['status']}），改判要新生成一条")
    k.db.execute("UPDATE hypothesis SET status=?, note=? WHERE id=? AND status='candidate'",
                 (status, (note or "")[:300], hid))
    if status == "accepted":
        # Aha = 内生 RPE（批 2；Danek 2013：insight 解更准更快更自信；
        # Dubey 2022：Aha 强度∝解的意外度）。被采纳的候选要有生理后果，
        # 否则"那条重构路径"得不到强化——顿悟不给奖励，顿悟就不再来。
        try:
            k.mod_release("DA", 0.3, reason="aha")
            k._mood_update(da=0.2, dv=0.1, reason="想通了一件事")
        except Exception:
            pass
        # 自我实验闭环（批 3）：accepted 候选 → 闸门 → 可核查 falsifier →
        # register 成 prediction → settle 后 RPE 沿 parents 回写。
        # 闸不过/不可核查的候选停在 accepted，note 写明原因（不硬塞）。
        # 自我实验闭环无条件（2026-11-29 转正，hypothesis.autoregister 已删）：
        # accepted 候选过闸→可核查 falsifier→登记成 prediction——预测闭环的进料口。
        if True:
            try:
                import json as _json
                from datetime import timedelta as _td
                from . import predict as _predict
                from .agenda import curiosity_gap
                from .util import _dt as _dt_u
                basis = _json.loads(row["parents"] or "[]")
                conf = max(0.05, min(0.95, float(row["score"] or 0.5)))
                wv = max((float(k.kv_get(f"want:{b}") or 0.0)
                          for b in basis if isinstance(b, (str, int)) and b),
                         default=0.0)
                g = _predict.register_gate(k, conf, wv)
                reg_note = ""
                if g["ok"]:
                    hz = (_dt_u(now()) + _td(days=7)).isoformat(timespec="seconds")
                    fz = _predict.checkable_falsifier(k, row["claim"], hz, basis)
                    if fz:
                        pr = _predict.register(k, row["claim"], hz, fz,
                                               confidence=conf, basis=basis,
                                               category=f"hypothesis:{hid[:8]}")
                        reg_note = f"已登记预测 {pr['id'][:8]}"
                    else:
                        reg_note = "登记被拒：falsifier 不可核查（停在 accepted）"
                else:
                    reg_note = f"登记被拒：{g['why']}"
                if reg_note:
                    k.db.execute("UPDATE hypothesis SET note=? WHERE id=?",
                                 (reg_note[:300], hid))
            except Exception:
                pass
    k._journal("hypothesis_" + status, "hypothesis", hid, after={"note": note[:80]})
    return {"id": hid, "status": status}


def expire(k) -> int:
    """TTL 到期 → expired。候选烂在池子里比没有更糟。"""
    cur = k.db.execute(
        "UPDATE hypothesis SET status='expired' "
        "WHERE status='candidate' AND expires_at <= ?", (now(),))
    if cur.rowcount:
        k._journal("hypothesis_expire", "hypothesis", None,
                   after={"expired": cur.rowcount})
    return cur.rowcount


def stats(k) -> dict:
    """采纳率的分母是**已裁决**（accepted+rejected）；expired 不进分母。
    拒绝率同时给 —— 只报采纳是自夸，两个都报才是度量。"""
    c = {s: 0 for s in ("candidate", "accepted", "rejected", "expired")}
    for r in k.db.execute("SELECT status, count(*) n FROM hypothesis GROUP BY status"):
        c[r["status"]] = r["n"]
    judged = c["accepted"] + c["rejected"]
    return {"counts": c,
            "adoption": round(c["accepted"] / judged, 3) if judged else None,
            "rejection": round(c["rejected"] / judged, 3) if judged else None,
            "judged": judged}
