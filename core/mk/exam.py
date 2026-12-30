"""自我考试与掌握度（阶段 30，发育蓝图第一块）。

理论依据（docs/发育蓝图.md）：
  考试    Lake et al. 2017：学会学习的验收 = 可泛化，泛化用留出考试度量
  课程    Oudeyer Learning Progress（2007/2019 CURIOUS）：注意力偏向
          「误差下降最快」的域（金发姑娘区），并回访退步的域
  重描述  Karmiloff-Smith RR：行为掌握（I）之后，知识被内生地重描述为
          可言语报告的 E3 ——「学到大学生的表现」= 能讲出自己学会了什么

三个考场（全部客观、可留出）：
  thread      线程预测：shadow 留出流的命中率（天然在线 holdout）
  completion  图式补全：schema 更新**之后**才写入的新条目上量骨架覆盖
              （match(body, slots)）——抽图式时没见过的新经验，真留出
  recall      检索召回：时序邻居互查（a 的正文查 b 是否进 top5）——
              考索引组织质量，不是复读

年级 = 各开考域掌握度的均值映射（短板不藏：缺考域不算数但会写明）。
课程 = Learning Progress 最大的域（|lp| 最大，退步的优先回访）→ 练习动作。
"""
from __future__ import annotations

import json

from .util import now

GRADE_BANDS = ((0.70, "大学"), (0.55, "高中"), (0.40, "初中"),
               (0.25, "小学"), (0.0, "学前"))
MIN_SAMPLES = 5         # 开考最低样本（少于 = 缺考，不猜）
LP_GATE = 0.02          # 课程触发阈：|学习进度| 至少这么多才值得练

# 课程域 → 练习动作的说明（动作本体在 practice() 里惰性导入执行）
PRACTICE = {
    "thread": "重放与转移计数（shadow + transitions）",
    "completion": "重新抽象近期经验（abstract）",
    "recall": "重建索引与时序边（task_index + link_sequence）",
}


def exam_thread(k) -> dict:
    """线程预测考场：shadow 留出流的命中率（预测时看不到答案——天然留出；近 2000 行滑窗防全表扫描）。"""
    n, h = k.db.execute(
        "SELECT count(*), coalesce(sum(hit),0) FROM ("
        "  SELECT hit, basis FROM shadow_prediction ORDER BY rowid DESC LIMIT 2000"
        ") WHERE basis LIKE '%transition%'").fetchone()
    n, h = int(n or 0), int(h or 0)
    return {"domain": "thread", "samples": n,
            "score": round(h / n, 3) if n >= MIN_SAMPLES else None,
            "note": None if n >= MIN_SAMPLES else f"样本 {n} < {MIN_SAMPLES}，缺考"}


def exam_completion(k, limit: int = 20) -> dict:
    """图式补全考场：骨架对**新经验**的覆盖（abstraction.match）。

    留出协议：考题 = captured_at > schema.updated_at 的同 scope 条目——
    抽图式时它们还没写进来。没有新条目 = 缺考（不拿训练数据凑数）。
    """
    import json as _json
    from .abstraction import match
    rows = [dict(r) for r in k.db.execute(
        "SELECT scope_key,slots,updated_at FROM schema_node "
        "ORDER BY updated_at DESC LIMIT ?", (limit,))]
    scores = []
    for r in rows:
        slots = _json.loads(r["slots"])
        fixed = slots.get("fixed") or {}
        if not fixed:
            continue
        scope_word = r["scope_key"].split(":")[-1].split("#")[0]
        news = k.db.execute(
            "SELECT body FROM raw WHERE body LIKE ? AND captured_at > ? "
            "AND deleted_at IS NULL AND valid_until IS NULL LIMIT 10",
            (f"%{scope_word}%", r["updated_at"])).fetchall()
        for e in news:
            scores.append(match(e["body"], slots))
    n = len(scores)
    return {"domain": "completion", "samples": n,
            "score": round(sum(scores) / n, 3) if n >= MIN_SAMPLES else None,
            "note": None if n >= MIN_SAMPLES else f"新经验 {n} 条 < {MIN_SAMPLES}，缺考"}


def exam_recall(k, limit: int = 30) -> dict:
    """检索召回考场：时序邻居互查（a 的正文去查，b 应在 top5）。

    考的是索引与时序边的组织质量。查询来自真实条目对——组织测试，非复读。
    """
    edges = [dict(r) for r in k.db.execute(
        "SELECT src,dst FROM idx_edge WHERE pred='temporal' "
        "AND invalidated_at IS NULL ORDER BY rowid DESC LIMIT ?", (limit,))]
    ids = {e["dst"] for e in edges} | {e["src"] for e in edges}
    if not ids:
        return {"domain": "recall", "samples": 0, "score": None,
                "note": "没有时序边，缺考"}
    bodies = {r["id"]: r["body"] for r in k.db.execute(
        "SELECT id,body FROM raw WHERE id IN (%s)"
        % ",".join("?" * len(ids)), tuple(ids))}
    hits, n = 0, 0
    for e in edges:
        qa, qb = bodies.get(e["src"]), bodies.get(e["dst"])
        if not qa or not qb:
            continue
        try:
            res = k.recall(qb[:80], k=5, log=False)
        except Exception:
            continue
        n += 1
        hits += 1 if any(r.get("id") == e["src"] for r in res) else 0
    return {"domain": "recall", "samples": n,
            "score": round(hits / n, 3) if n >= MIN_SAMPLES else None,
            "note": None if n >= MIN_SAMPLES else f"边 {n} < {MIN_SAMPLES}，缺考"}


def grade(domains: dict) -> str:
    """年级 = 开考域掌握度均值 → 阈值映射。缺考域不算数（短板藏不住，但也不冤枉）。"""
    opened = [d["score"] for d in domains.values()
              if d.get("score") is not None]
    if not opened:
        return "未入学"
    m = sum(opened) / len(opened)
    for th, g in GRADE_BANDS:
        if m >= th:
            return g
    return "学前"


def report(k) -> dict:
    """考一次全部域 → 掌握度 + 学习进度（与上次考试比）+ 年级。"""
    parts = {"thread": exam_thread(k),
             "completion": exam_completion(k),
             "recall": exam_recall(k)}
    try:
        last = json.loads(k.kv_get("exam.last") or "{}")
    except ValueError:
        last = {}
    for d, r in parts.items():
        prev = (last.get(d) or {}).get("score")
        r["lp"] = None if (r.get("score") is None or prev is None) \
            else round(r["score"] - prev, 3)
    k.kv_set("exam.last", json.dumps(
        {d: {"score": r.get("score")} for d, r in parts.items()}))
    k._journal("exam", "kv", None,
               after={d: r.get("score") for d, r in parts.items()})
    g = grade(parts)
    # 口径说明（2026-11-23）：三个考场考的都是**互动历史**——预测准不准、
    # 图式能不能补全新经验、索引能不能被邻居查到。不是"知识量"。
    # 库里只有文章、没有预测/判断时，三个域全缺考，grade 显示「未入学」，
    # 读起来像"它什么都不会"。把"缺什么"讲清楚，比换一个更好听的年级诚实。
    n_pred = k.db.execute("SELECT count(*) FROM prediction").fetchone()[0]
    n_judge = k.db.execute("SELECT count(*) FROM judge").fetchone()[0]
    need = {d: {"samples": r["samples"], "need": MIN_SAMPLES}
            for d, r in parts.items() if r.get("score") is None}
    return {"domains": parts, "grade": g, "at": now(),
            "kind": "interaction",
            "inputs": {"predictions": n_pred, "judgements": n_judge},
            "need": need,
            "note": (None if g != "未入学" else
                     f"考的是互动历史（预测 {n_pred} 条、判断 {n_judge} 条），"
                     f"不是知识量；每个考场至少 {MIN_SAMPLES} 条样本才开考。"
                     "这不是「什么都不会」，是「还没开始互动」。")}


def curriculum(k) -> dict | None:
    """Learning Progress 课程：|lp| 最大的域（退步的优先回访，CURIOUS）。"""
    rep = report(k)
    cands = [(d, r["lp"]) for d, r in rep["domains"].items() if r.get("lp") is not None]
    if not cands:
        return None
    d, lp = max(cands, key=lambda x: abs(x[1]))
    if abs(lp) < LP_GATE:
        return None
    return {"domain": d, "lp": lp, "practice": PRACTICE[d],
            "grade": rep["grade"]}


def practice(k, domain: str) -> dict:
    """按课程域做一次练习（动作惰性导入，走 idle 账本）。"""
    from . import idle
    t0 = __import__("time").time()
    if domain == "thread":
        from . import shadow, transitions
        shadow.run(k, limit=100)
        transitions._run_transitions(k, limit=200)
        produced = k.db.execute(
            "SELECT count(*) FROM shadow_prediction").fetchone()[0]
    elif domain == "completion":
        from . import abstraction
        r = abstraction.abstract(k, days=14, force=True)
        produced = len(r.get("schemas") or [])
    elif domain == "recall":
        Scheduler_ = __import__("mk.scheduler", fromlist=["Scheduler"]).Scheduler
        Scheduler_(k).task_index()
        k._link_sequence(max_gap_hours=24 * 10)
        produced = k.db.execute("SELECT count(*) FROM idx_edge").fetchone()[0]
    else:
        return {"skipped": f"没有这个考场的练习动作：{domain}"}
    rid = idle._log(k, f"practice:{domain}", None, __import__("time").time() - t0,
                    produced, "课程练习（Learning Progress 驱动）")
    return {"run": rid, "domain": domain, "produced": produced}


def redescribe(k, *, min_evidence: int = 3, min_rate: float = 0.6,
               limit: int = 5) -> dict:
    """RR E3 重描述：把高置信、有外部结算证据的转移写成可言语报告的规则卡。

    要求：观察 ≥min_evidence 次且**结算命中率 ≥min_rate**——没有证据的
    规则不配进言语层（这是它和"硬编码规则"的区别：卡片是从账本长出来的）。
    幂等：同一张卡不重复发。卡片进 digest(kind='rule')，voice 可引用。
    """
    import json as _json
    counts = transitions_counts(k)
    # 结算证据：shadow_prediction 的转移行（basis 里带 from/to）
    evidence: dict[tuple[str, str], list[int]] = {}
    for r in k.db.execute(
            "SELECT id,basis,hit FROM shadow_prediction "
            "WHERE basis LIKE '%transition%' ORDER BY rowid DESC LIMIT 400"):
        try:
            b = _json.loads(r["basis"])
        except (ValueError, TypeError):
            continue
        key = (b.get("from"), b.get("to"))
        if key in counts:
            evidence.setdefault(key, []).append(r["hit"])
    cards, skipped = [], 0
    for (f, t), n in sorted(counts.items(), key=lambda x: -x[1]):
        if len(cards) >= limit:
            break
        if n < min_evidence:
            skipped += 1
            continue
        ev = evidence.get((f, t), [])
        if len(ev) < min_evidence:
            skipped += 1
            continue
        rate = sum(ev) / len(ev)
        if rate < min_rate:
            skipped += 1
            continue
        pred = predict_p(k, f)
        body = (f"我学会了：在「{f}」之后，接下来多半是「{t}」"
                f"（{sum(ev)} / {len(ev)} 次命中，把握 {pred:.2f}）")
        exists = k.db.execute(
            "SELECT 1 FROM digest WHERE kind='rule' AND body=?", (body,)).fetchone()
        if exists:
            skipped += 1
            continue
        k.db.execute(
            "INSERT INTO digest(period,level,kind,body,sources,reps,built_at) "
            "VALUES('rule',1,'rule',?,?,?,?)",
            (body, _json.dumps([f, t], ensure_ascii=False), "[]", now()))
        cards.append(body)
    k.db.commit()
    if cards:
        k._journal("redescribe", "digest", None,
                   after={"cards": len(cards), "skipped": skipped})
    return {"cards": cards, "skipped": skipped}


def transitions_counts(k) -> dict[tuple[str, str], int]:
    return {(r["from_key"], r["to_key"]): int(r["n"]) for r in k.db.execute(
        "SELECT from_key,to_key,n FROM state_transition WHERE n > 0")}


def predict_p(k, from_state: str) -> float:
    from . import transitions
    counts = transitions_counts(k)
    states = sorted({s for pair in counts for s in pair})
    return transitions.predict(k, from_state, states=states)["p"]
