#!/usr/bin/env python3
"""多金标评测（B1）—— 一个查询对应多条记忆，测「召回完整性」。

为什么需要这把尺子（2026-11-29 发现的缺陷）：
    现有三族全是**单条金标**（gold = 唯一正解 id）。排序对了 → hit@1 命中 → 算有效；
    排序对了、但把另外三条同样相关的记忆挤出前五 → 评测**看不见**。
    所以"覆盖度 / 去冗余 / 多样性"这类改动，在旧尺子上数学上测不出。
    这不是机制无效，是尺子量不到。

数据：MSC（Multi-Session Chat）`data/e7/msc/test.parquet`，**本会话之前从未使用**。
    同一个人的同一件事实分布在多个 session 的对话里 —— 天然的多金标。
    构造规则（确定性，可复现）：
      1. 按 dialoug_id 聚合全部 session 的对话轮次，每轮 = 一条记忆
      2. 从 persona 句子里取实词关键词（长度≥4、非停用词）
      3. 该关键词在 ≥MIN_GOLD 且 ≤MAX_GOLD 条轮次里出现 → 成为一个查询
      4. query = "what did I say about {kw}"，gold = 全部出现处
    刻意让 query 与正文词面重合：这一族测的是**召回完整性**，不是语义改写
    （语义改写由 bench/dataset 的「改写」族负责，两者互补，不重叠）。

指标：recall@5 / recall@10 / nDCG@10 / hit@1。
    recall 才是这一族的主指标 —— hit@1 只要求命中一条，正是旧尺子的毛病。

用法：
    python3 bench/eval_multigold.py --n 60 --embed hash
    python3 bench/eval_multigold.py --n 60 --embed bge --out /tmp/mg_bge.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))

from mk import embed as embed_mod           # noqa: E402
from mk.kernel import MiniKernel           # noqa: E402
from mk.scheduler import Scheduler         # noqa: E402
from mk.util import fts_query, tokenize    # noqa: E402

PARQUET = ROOT / "data" / "e7" / "msc" / "test.parquet"

STOP = set("""a an the i you he she it we they my your his her its our their
am is are was were be been being do does did have has had will would can could
should may might must of in on at to for with about from by as and or but not
no yes so if then than that this these those there here what which who whom
when where why how all any both each few more most other some such only own
same very just also really enjoy enjoys like likes love loves dont don't im i'm
get got go going want wants know think thing things lot lots""".split())


def load_dialogues(n: int) -> dict[int, list[dict]]:
    """按 dialogue 聚合所有 session 的轮次。确定性：按 parquet 文件顺序。"""
    import pyarrow.parquet as pq
    tbl = pq.read_table(PARQUET).to_pylist()
    dial: dict[int, list[dict]] = defaultdict(list)
    for row in tbl:
        did = int(row["dialoug_id"])
        sid = int(row["session_id"])
        for ti, text in enumerate(row["dialogue"] or []):
            text = (text or "").strip()
            if len(text) < 8:
                continue
            dial[did].append({
                "id": f"D{did}:S{sid}:T{ti}",
                "body": text,
                "did": did, "sid": sid, "ti": ti,
                "persona": list(row.get("persona1") or []) +
                           list(row.get("persona2") or []),
            })
    # 只取前 n 个对话（按 did 排序，保证可复现）
    out = {d: dial[d] for d in sorted(dial)[:n]}
    gi = 0
    for d in sorted(out):
        for t in out[d]:
            t["gi"] = gi
            gi += 1
    return out


def build_queries(dialogues: dict[int, list[dict]],
                  min_gold: int = 2, max_gold: int = 8) -> list[dict]:
    """从 persona 关键词造多金标查询。一个 dialogue 内，同一关键词 ≥min_gold 次。

    gold 存的是 turn 的全局序号（gi）—— raw_id 由 encode 决定（sha16），
    提交前拿不到，所以这里只记位置，评测时再映射。
    """
    out = []
    for did, turns in dialogues.items():
        where: dict[str, list[int]] = defaultdict(list)
        for t in turns:
            for w in set(tokenize(t["body"])):
                if len(w) >= 4 and w.lower() not in STOP:
                    where[w.lower()].append(t["gi"])
        pwords = set()
        for t in turns:
            for p in t["persona"]:
                for w in tokenize(p):
                    if len(w) >= 4 and w.lower() not in STOP:
                        pwords.add(w.lower())
        cand = [(w, gis) for w, gis in where.items()
                if w in pwords and min_gold <= len(gis) <= max_gold]
        for w, gis in sorted(cand)[:3]:
            out.append({
                "q": f"what did I say about {w}",
                "kw": w,
                "did": did,
                "gold_gi": gis,
                "family": "多金标",
            })
    return out


def prepare(db: str, turns: list[dict], kind: str) -> dict[int, str]:
    """建库；返回 gi → raw_id 的映射（encode 会按 sha16 去重，同文本共用一条）。"""
    for suf in ("", "-wal", "-shm"):
        try:
            os.unlink(db + suf)
        except FileNotFoundError:
            pass
    k = MiniKernel(db, embedder=make_embedder(kind))
    s = Scheduler(k)
    base = "2026-11-01T09:00:00+08:00"
    rid_of: dict[int, str] = {}
    for t in turns:
        rid = k.encode(t["body"], occurred_at=base, gate=False, source="msc")
        if rid:
            rid_of[t["gi"]] = rid
    s.task_index(limit=len(turns) * 2)
    k.consolidate()
    return rid_of


def make_embedder(kind: str):
    if kind == "bge":
        from mk import onnx_embed
        ok, why = onnx_embed.avail()
        if not ok:
            raise SystemExit(f"语义后端不可用：{why}")
        return onnx_embed.load()
    return embed_mod.HashingEmbedder()


def _keep(_rid):
    return True


def recall_at(ids: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ids[:k]) & gold) / len(gold)


def ndcg_at(ids: list[str], gold: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, rid in enumerate(ids[:k]) if rid in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


def run_config(name: str, fn, queries: list[dict]) -> dict:
    r5 = r10 = n10 = h1 = 0.0
    lat = []
    for q in queries:
        gold = set(q["gold"])
        t0 = time.perf_counter()
        try:
            ids = fn(q["q"])
        except Exception:
            ids = []
        lat.append((time.perf_counter() - t0) * 1000)
        r5 += recall_at(ids, gold, 5)
        r10 += recall_at(ids, gold, 10)
        n10 += ndcg_at(ids, gold, 10)
        h1 += 1.0 if (ids and ids[0] in gold) else 0.0
    n = len(queries)
    lat.sort()
    return {
        "config": name, "n": n,
        "hit@1": round(h1 / n, 3),
        "recall@5": round(r5 / n, 3),
        "recall@10": round(r10 / n, 3),
        "ndcg@10": round(n10 / n, 3),
        "p95_ms": round(lat[int(n * 0.95) - 1], 1) if n else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/tmp/mk_multigold.db")
    ap.add_argument("--n", type=int, default=60, help="取多少个 dialogue")
    ap.add_argument("--embed", choices=["hash", "bge"], default="hash")
    ap.add_argument("--out", default="/tmp/multigold.json")
    a = ap.parse_args()

    dial = load_dialogues(a.n)
    turns = [t for d in dial.values() for t in d]
    queries = build_queries(dial)
    if not queries:
        raise SystemExit("没有构造出多金标查询 —— 检查 min_gold 阈值")

    gs = [len(q["gold_gi"]) for q in queries]
    print(f"对话 {len(dial)} 个 · 记忆 {len(turns)} 条 · 多金标查询 {len(queries)} 条")
    print(f"每条查询的金标数：min {min(gs)} / 中位 {sorted(gs)[len(gs)//2]} / max {max(gs)}")

    rid_of = prepare(a.db, turns, a.embed)
    # 映射到 raw_id；encode 按文本去重，所以去重后金标可能少于 2 条 —— 那种查询没有意义
    kept = []
    for q in queries:
        gold = {rid_of[g] for g in q["gold_gi"] if g in rid_of}
        if len(gold) >= 2:
            kept.append({**q, "gold": gold})
    queries = kept
    print(f"去重后有效查询 {len(queries)} 条")
    if not queries:
        raise SystemExit("去重后没有有效多金标查询")

    k = MiniKernel(a.db, embedder=make_embedder(a.embed))

    def fts_only(q: str) -> list[str]:
        try:
            return k._fts_ids(fts_query(q), _keep)[:10]
        except Exception:
            return []

    def vec_only(q: str) -> list[str]:
        qv = embed_mod.query_vec(k._embed, q)
        return [rid for _, rid in k._vector_hits(qv, float(k.cfg("vec.min_sim")), _keep)[:10]]

    def full(q: str) -> list[str]:
        return [r["id"] for r in k.recall(q, k=10, log=False)]

    rows = []
    rows.append(run_config("纯 BM25", fts_only, queries))
    rows.append(run_config("纯向量", vec_only, queries))
    rows.append(run_config("全链路", full, queries))

    for r in rows:
        print(f"{r['config']:6s} n={r['n']:3d}  hit@1 {r['hit@1']:.3f}  "
              f"recall@5 {r['recall@5']:.3f}  recall@10 {r['recall@10']:.3f}  "
              f"ndcg@10 {r['ndcg@10']:.3f}  p95 {r['p95_ms']}ms")

    Path(a.out).write_text(json.dumps(
        {"backend": a.embed, "dialogues": len(dial), "memories": len(turns),
         "queries": len(queries), "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
