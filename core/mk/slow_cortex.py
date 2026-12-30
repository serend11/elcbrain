"""慢皮层 v1（2026-11-30）—— 可重建的词权重通道。

海马负责快编码原文；皮层慢系统从多次经历里提炼"哪些词重要"。本模块只做
那一层慢统计：读 raw / idx_edge / schema_node，算出 term 权重，写进
**可重建表** idx_term_weight。raw 一个字节都不碰，表随时可 DROP 重算。

公式（全部是库里的真实计数，没有任何写死的词表/词性）：

    tf(t)      = 出现次数 / 语料内容词总数          （c-TF-IDF 的 tf 口径：
                                                    除以"类文档"规模，避免长文虚高）
    idf(t)     = log(1 + N / df(t))                 （越常见的词越轻）
    edge(t)    = 1 + Σw / (df + Σw)                 （关联图上的边权，饱和到 2）
    schema(t)  = 1 + Σ(support×confidence) / (N + 同左)
                                                    （被图式骨架收纳的支撑，饱和到 2）
    expo(t)    = 1 + 访问次数 / (df + 访问次数)     （重复暴露：raw 去重后，
                                                    重复只体现在 heat 的访问计数上）
    weight     = tf × idf × edge × schema × expo

为什么重复暴露会升权：同一段文本再走进来时 sha 命中、raw 不新增，只 `_touch`
加 access_count。expo 把这些访问算进权重——见 tests/test_v220_slow_cortex.py。

纪律：
  · 零 LLM、零新依赖；
  · raw 只读，本模块唯一的写目标是 idx_term_weight（可 DROP 重建）；
  · `slow_cortex.on` 默认 "1"（2026-11-30 转正）：检索侧读词权重做温和加成；
    显式设 "0" 可回到旧行为，关闭态检索逐位不变。distill 是手动/夜班命令，
    关闭态也能跑（它只写自己的可重建表）。
  · 异常写 journal（op='slow_cortex_error'）后原样抛出，不静默降级。
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from collections import Counter

from . import lexicon
from .util import now, tokenize

TABLE = "idx_term_weight"


# -------------------------------------------------- 开关
def on(k) -> bool:
    """慢皮层参与检索（2026-12-11 转正：slow_cortex.on 已删，无条件启用）。"""
    return True


# -------------------------------------------------- 建表
def _ensure(k) -> None:
    """幂等建表：不动 schema.sql / kernel 迁移。"""
    k.db.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE} ("
        "  term       TEXT PRIMARY KEY,"
        "  weight     REAL NOT NULL,"
        "  support    INTEGER NOT NULL,"
        "  updated_at TEXT NOT NULL)")


# -------------------------------------------------- 统计
def _doc_terms(body: str) -> list[str]:
    """正文 → 内容词（含重复，tf 需要）。过滤口径与建边一致（lexicon）。"""
    return [t for t in tokenize(body) if lexicon.is_content(t)]


def _scan(k, limit: int | None = None, ids_for: str | None = None) -> dict:
    """一次读完三处证据：raw（tf/df）、heat（重复暴露）、idx_edge/schema_node。

    只读，不改任何既有表。limit 限制扫描的**最新**文档数（大库手动压成本用）。
    ids_for 给 explain 用：顺便收集含该词的 raw_id（可反查）。
    """
    heat: dict[str, int] = {}
    for r in k.db.execute(
            "SELECT raw_id, access_count, resurface_count FROM heat"):
        heat[r["raw_id"]] = (int(r["access_count"] or 0)
                             + int(r["resurface_count"] or 0))

    sql = ("SELECT id, body FROM raw WHERE deleted_at IS NULL "
           "ORDER BY captured_at DESC, id DESC")
    args: tuple = ()
    if limit:
        sql += " LIMIT ?"
        args = (max(1, int(limit)),)

    tf: Counter = Counter()
    df: Counter = Counter()
    expo: Counter = Counter()
    ids: list[str] = []
    n_docs = n_tokens = 0
    for r in k.db.execute(sql, args):
        toks = _doc_terms(r["body"] or "")
        if not toks:
            continue
        n_docs += 1
        n_tokens += len(toks)
        per = Counter(toks)
        h = heat.get(r["id"], 0)
        for t, c in per.items():
            tf[t] += c
            df[t] += 1
            expo[t] += h
        if ids_for and ids_for in per:
            ids.append(r["id"])

    # 边证据：只认活的 shares_terms（terms 是逗号分隔的共享词面）
    edge_sum: dict[str, float] = {}
    edge_n: Counter = Counter()
    for r in k.db.execute(
            "SELECT weight, terms FROM idx_edge "
            "WHERE pred='shares_terms' AND invalidated_at IS NULL"):
        w = float(r["weight"] or 0.0)
        for t in (r["terms"] or "").split(","):
            t = t.strip()
            if not t:
                continue
            edge_sum[t] = edge_sum.get(t, 0.0) + w
            edge_n[t] += 1

    # 图式证据：schema_node.slots.fixed 是机器抽出的骨架词，support×confidence
    # 是它被多少条经历支撑、有多可信。
    schema_sup: dict[str, float] = {}
    schema_n: Counter = Counter()
    schema_bad = 0
    for r in k.db.execute("SELECT slots, support, confidence FROM schema_node"):
        try:
            fixed = json.loads(r["slots"] or "{}").get("fixed") or {}
        except (ValueError, TypeError):
            schema_bad += 1                 # 损坏的 slots 计数留痕，不静默当 0
            continue
        sup = float(r["support"] or 0) * float(r["confidence"] or 0.0)
        for t in fixed:
            schema_sup[t] = schema_sup.get(t, 0.0) + sup
            schema_n[t] += 1

    return {"docs": n_docs, "tokens": n_tokens, "tf": tf, "df": df, "expo": expo,
            "edge_sum": edge_sum, "edge_n": edge_n, "schema_sup": schema_sup,
            "schema_n": schema_n, "schema_bad": schema_bad, "ids": ids}


def _components(s: dict, term: str) -> dict:
    """单个词的分项——distill 与 explain 共用同一套公式，保证可反查。"""
    n = s["docs"]
    total = s["tokens"]
    tf_n = int(s["tf"].get(term, 0))
    df_n = int(s["df"].get(term, 0))
    tf_norm = (tf_n / total) if total else 0.0
    idf = math.log(1.0 + n / df_n) if df_n else 0.0
    ew = float(s["edge_sum"].get(term, 0.0))
    edge_boost = 1.0 + ew / (df_n + ew) if (df_n + ew) > 0 else 1.0
    ss = float(s["schema_sup"].get(term, 0.0))
    schema_boost = 1.0 + ss / (n + ss) if (n + ss) > 0 else 1.0
    ex = float(s["expo"].get(term, 0.0))
    expo_boost = 1.0 + ex / (df_n + ex) if (df_n + ex) > 0 else 1.0
    w = tf_norm * idf * edge_boost * schema_boost * expo_boost
    return {"tf": tf_n, "df": df_n, "tf_norm": round(tf_norm, 6),
            "idf": round(idf, 6), "edge_weight": round(ew, 6),
            "edge_boost": round(edge_boost, 6),
            "schema_support": round(ss, 6),
            "schema_boost": round(schema_boost, 6),
            "exposure": int(ex), "expo_boost": round(expo_boost, 6),
            "weight": w}


# -------------------------------------------------- 对外接口
def distill(k, limit: int | None = None) -> dict:
    """从 raw + idx_edge + schema_node 重算词权重，整表重写。

    可重建：DROP 掉 idx_term_weight 再调用一次，权重逐位可复现
    （updated_at 是新时间，其余由库内计数唯一决定）。
    """
    t0 = time.time()
    stage = "ensure"
    try:
        _ensure(k)
        stage = "scan"
        s = _scan(k, limit=limit)
        stage = "build"
        t = now()
        rows = []
        for term in sorted(s["tf"]):
            c = _components(s, term)
            w = round(c["weight"], 6)
            if w <= 0.0:                    # 出现在 raw 里但统计量为 0：不放假权重
                continue
            rows.append((term, w, int(c["df"]), t))
        stage = "write"
        k.db.execute("BEGIN")
        k.db.execute(f"DELETE FROM {TABLE}")
        k.db.executemany(
            f"INSERT INTO {TABLE}(term,weight,support,updated_at) VALUES(?,?,?,?)",
            rows)
        k.db.execute("COMMIT")
    except Exception as e:                  # 新路径异常：留痕后原样抛出
        try:
            k.db.execute("ROLLBACK")
        except sqlite3.OperationalError:
            pass
        _journal_error(k, stage, e)
        raise

    dt = time.time() - t0
    try:
        k._journal("slow_cortex_distill", TABLE, None, after={
            "terms": len(rows), "docs": s["docs"], "tokens": s["tokens"],
            "limit": limit, "switch": on(k), "schema_bad": s["schema_bad"],
            "seconds": round(dt, 4)})
    except Exception:
        # 账本写失败不改变已落表的统计；表本身可重建（不掩盖上面的计算异常）。
        pass
    return {"terms": len(rows), "docs": s["docs"], "seconds": round(dt, 4),
            "tokens": s["tokens"], "schema_bad": s["schema_bad"]}


def weights(k, terms) -> dict:
    """按 term 查权重；缺失或还没 distill 一律 0.0（本模块的读契约）。"""
    if isinstance(terms, str):
        terms = [terms]
    ts = [str(t) for t in (terms or []) if t]
    out = {t: 0.0 for t in ts}
    if not ts:
        return out
    ph = ",".join("?" * len(ts))
    try:
        for r in k.db.execute(
                f"SELECT term, weight FROM {TABLE} WHERE term IN ({ph})", ts):
            out[r["term"]] = float(r["weight"] or 0.0)
    except sqlite3.OperationalError:
        return out                          # 表还没建：未蒸馏 = 全 0
    return out


def boost_from_weights(w: dict, text: str, query_terms=None) -> float:
    """用已查好的权重复算乘子（检索热路径一次查库、逐条算，避免 N 次 SQL）。"""
    if not isinstance(w, dict) or not w:
        return 1.0
    terms = [t for t in (query_terms or tokenize(text or "")) if len(t) > 1]
    if not terms:
        return 1.0
    mx = max(w.values()) if w else 0.0
    if mx <= 0.0:
        return 1.0
    body_terms = set(_doc_terms(text or ""))
    hit = sum(v for t, v in w.items() if t in body_terms)
    cov = hit / (mx * max(1, len(terms)))
    return round(1.0 + max(0.0, min(0.1, 0.1 * cov)), 4)


def boost(k, text: str, query_terms=None) -> float:
    """检索用的温和乘子 ∈ [1.0, 1.1]；关闭时恒 1.0。

    只加成、不注入候选：文本命中的查询词权重越高，乘子越大。
    归一化用 max(weight) × 词数，保证上界 10%，不会压过 RRF 的词法证据。
    """
    if not on(k):
        return 1.0
    terms = [t for t in (query_terms or tokenize(text or "")) if len(t) > 1]
    if not terms:
        return 1.0
    return boost_from_weights(weights(k, terms), text, terms)


def explain(k, term: str) -> dict:
    """一个词的权重从哪来：分项数值 + 来源计数 + 可反查的 raw_id。

    与 distill 同源同公式，重算值与已存值不一致时如实标出（库里数据变了）。
    代价是一次全库扫描（诊断用，不在检索热路径上）。
    """
    term = str(term or "")
    stored_w, updated, found = 0.0, None, False
    try:
        r = k.db.execute(
            f"SELECT weight, updated_at FROM {TABLE} WHERE term=?",
            (term,)).fetchone()
        if r:
            found = True
            stored_w = float(r["weight"] or 0.0)
            updated = r["updated_at"]
    except sqlite3.OperationalError:
        pass

    s = _scan(k, ids_for=term or None)
    c = _components(s, term)
    recomputed = round(c["weight"], 6)
    return {
        "term": term,
        "distilled": found,
        "weight": round(stored_w, 6),
        "support": int(c["df"]),
        "updated_at": updated,
        "recomputed": recomputed,
        "matches_stored": (found and abs(recomputed - round(stored_w, 6)) <= 1e-6),
        "sources": {
            "raw_docs": int(c["df"]),
            "raw_ids": s["ids"][:5],
            "occurrences": int(c["tf"]),
            "edges": int(s["edge_n"].get(term, 0)),
            "edge_weight": round(float(s["edge_sum"].get(term, 0.0)), 6),
            "schema_nodes": int(s["schema_n"].get(term, 0)),
            "schema_support": round(float(s["schema_sup"].get(term, 0.0)), 6),
            "exposure": int(c["exposure"]),
            "docs_scanned": s["docs"],
            "corpus_tokens": s["tokens"],
            "schema_bad": s["schema_bad"],
        },
        "components": {key: c[key] for key in
                       ("tf", "tf_norm", "idf", "edge_boost",
                        "schema_boost", "expo_boost")},
    }


def _journal_error(k, stage: str, e: Exception) -> None:
    try:
        k._journal("slow_cortex_error", TABLE, None,
                   after={"stage": stage,
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass                                # 连账本都写不了：只能让原异常上抛
