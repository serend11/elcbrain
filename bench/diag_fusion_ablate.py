#!/usr/bin/env python3
"""融合层消融：逐环节关闭，看哪个环节吃掉了 recall@5。"""
from __future__ import annotations
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, 'core')
from eval_multigold import load_dialogues, build_queries, prepare, make_embedder
from mk.kernel import MiniKernel
from mk.util import fts_query

N = 20
dial = load_dialogues(N)
turns = [t for d in dial.values() for t in d]
queries = build_queries(dial)
db = tempfile.mktemp(suffix='.db')
try:
    rid_of = prepare(db, turns, 'bge')
    qs = [{**q, 'gold': {rid_of[g] for g in q['gold_gi'] if g in rid_of}}
          for q in queries]
    qs = [q for q in qs if len(q['gold']) >= 2]
    k = MiniKernel(db, embedder=make_embedder('bge'))
    keep = lambda _r: True

    def r5(fn):
        tot = 0.0
        for q in qs:
            ids = fn(q['q'])[:5]
            tot += len(set(ids) & q['gold']) / len(q['gold'])
        return tot / len(qs)

    bm25 = lambda q: k._fts_ids(fts_query(q), keep, limit=10)[:5]

    variants = {}
    variants['纯BM25'] = bm25
    variants['全链路'] = lambda q: [r['id'] for r in k.recall(q, k=10, log=False)]
    variants['无图扩展'] = lambda q: [r['id'] for r in
                                    k.recall(q, k=10, log=False, expand=False)]
    variants['无摘要路'] = lambda q: [r['id'] for r in
                                    k.recall(q, k=10, log=False, digests=False)]
    _orig = k._diversify
    k._diversify = lambda items, kk, lam=0.25: items[:kk]
    variants['无MMR(按分数)'] = lambda q: [r['id'] for r in
                                          k.recall(q, k=10, log=False)]
    k._diversify = _orig

    print(f"{'配置':12s} recall@5   (n={len(qs)} 查询)")
    for name, fn in variants.items():
        print(f"{name:12s} {r5(fn):.3f}")
finally:
    for s in ("", "-wal", "-shm"):
        try: os.unlink(db+s)
        except FileNotFoundError: pass
