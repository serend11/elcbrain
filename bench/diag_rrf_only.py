#!/usr/bin/env python3
"""验证：RRF(fts+vec 等权) 在多金标上 vs 纯 BM25 —— 融合本身损失多少。"""
from __future__ import annotations
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, 'core')
from eval_multigold import load_dialogues, build_queries, prepare, make_embedder
from mk.kernel import MiniKernel
from mk.util import fts_query, RRF_K, ROUTE_W
from mk import embed as embed_mod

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
        return sum(len(set(fn(q['q'])[:5]) & q['gold']) / len(q['gold'])
                   for q in qs) / len(qs)

    def bm25(q):
        return k._fts_ids(fts_query(q), keep, limit=5)[:5]

    def vec(q):
        qv = embed_mod.query_vec(k._embed, q)
        return [rid for _, rid in k._vector_hits(qv, float(k.cfg("vec.min_sim")), keep)[:5]]

    def rrf_simple(q, w_vec=1.0):
        cand = {}
        for i, rid in enumerate(bm25(q) + k._fts_ids(fts_query(q), keep, limit=10)[5:10]):
            cand[rid] = cand.get(rid, 0) + ROUTE_W['fts'] / (RRF_K + i + 1)
        qv = embed_mod.query_vec(k._embed, q)
        for i, rid in enumerate([r for _, r in k._vector_hits(
                qv, float(k.cfg("vec.min_sim")), keep)[:10]]):
            cand[rid] = cand.get(rid, 0) + w_vec / (RRF_K + i + 1)
        return sorted(cand, key=lambda r: (-cand[r], r))[:10]

    def rrf_fts_only(q):
        cand = {}
        for i, rid in enumerate(bm25(q)):
            cand[rid] = cand.get(rid, 0) + 1.0 / (RRF_K + i + 1)
        return sorted(cand, key=lambda r: (-cand[r], r))

    print(f"{'配置':22s} recall@5  (n={len(qs)})")
    print(f"{'纯BM25':22s} {r5(bm25):.3f}")
    print(f"{'纯向量':22s} {r5(vec):.3f}")
    print(f"{'RRF(fts独奏)':22s} {r5(rrf_fts_only):.3f}")
    print(f"{'RRF(fts+vec 等权)':22s} {r5(lambda q: rrf_simple(q, 1.0)):.3f}")
    print(f"{'RRF(vec降权0.3)':22s} {r5(lambda q: rrf_simple(q, 0.3)):.3f}")
    print(f"{'RRF(vec降权0.1)':22s} {r5(lambda q: rrf_simple(q, 0.1)):.3f}")
finally:
    for s in ("", "-wal", "-shm"):
        try: os.unlink(db+s)
        except FileNotFoundError: pass
