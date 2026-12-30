#!/usr/bin/env python3
"""融合层损失解剖（B1 尺子的第一次正式使用）。

对每条多金标查询，回答一个问题：
BM25 能找到的正解，在全链路里是 (a) 被挤到 11 名之后，还是 (b) 彻底消失？
(a) → 修排序（RRF / cov_rank / MMR）
(b) → 修召回（门槛 / 图扩展 / 候选生成）
"""
from __future__ import annotations
import os, sys, tempfile
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, 'core')
from eval_multigold import load_dialogues, build_queries, prepare, make_embedder
from mk.kernel import MiniKernel
from mk.util import fts_query

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
K = 30
dial = load_dialogues(N)
turns = [t for d in dial.values() for t in d]
queries = build_queries(dial)
db = tempfile.mktemp(suffix='.db')
try:
    rid_of = prepare(db, turns, 'bge')
    qs = []
    for q in queries:
        gold = {rid_of[g] for g in q['gold_gi'] if g in rid_of}
        if len(gold) >= 2:
            qs.append({**q, 'gold': gold})
    k = MiniKernel(db, embedder=make_embedder('bge'))
    keep = lambda _r: True

    stat = Counter(); ranks_full = []; ranks_bm25 = []
    lost_examples = []
    for q in qs:
        gold = q['gold']
        bm25 = k._fts_ids(fts_query(q['q']), keep, limit=K*3)[:K]
        full = [r['id'] for r in k.recall(q['q'], k=K, log=False)]
        bm25_hit = {r for r in bm25 if r in gold}
        full_hit = {r for r in full if r in gold}
        # BM25 在前 10 就能命中的，全链路却在哪？
        bm25_top5 = {r for r in bm25[:5] if r in gold}
        for r in bm25_top5:
            if r in full[:10]:
                stat['kept_top10'] += 1
            elif r in full:
                pos = full.index(r) + 1
                stat['pushed_out'] += 1; ranks_full.append(pos)
            else:
                stat['vanished'] += 1
                if len(lost_examples) < 6:
                    lost_examples.append((q['kw'], r))
        if bm25_top5:
            ranks_bm25.append(min(bm25.index(r) for r in bm25_top5) + 1)
        if full_hit:
            ranks_full.append(min(full.index(r) for r in full_hit & set(full)) + 1)
    total = sum(stat.values())
    print(f"BM25 top5 的正解共 {total} 条，全链路去向：")
    for kk, vv in stat.most_common():
        print(f"  {kk:12s} {vv:4d} ({vv/total:.1%})")
    if ranks_full:
        ranks_full.sort()
        print(f"  被挤出去的条目在全链路的名次：中位 {ranks_full[len(ranks_full)//2]}，"
              f"p90 {ranks_full[int(len(ranks_full)*0.9)-1]}")
    print("  彻底消失的例子：", lost_examples[:4])
finally:
    for s in ("", "-wal", "-shm"):
        try: os.unlink(db+s)
        except FileNotFoundError: pass
