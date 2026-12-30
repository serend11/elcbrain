#!/usr/bin/env python3
"""vec top1 相似度在三类场景的真实分布（决定自适应判据能否成立）。"""
from __future__ import annotations
import os, sys, json, tempfile
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, 'core')
from eval_multigold import load_dialogues, build_queries, prepare, make_embedder
from mk.kernel import MiniKernel
from mk.scheduler import Scheduler
from mk import embed as embed_mod

# 场景1：多金标
dial = load_dialogues(20)
turns = [t for d in dial.values() for t in d]
qs_mg = build_queries(dial)
db1 = tempfile.mktemp(suffix='.db')
rid_of = prepare(db1, turns, 'bge')
k1 = MiniKernel(db1, embedder=make_embedder('bge'))
def top1_sim(k, q):
    qv = embed_mod.query_vec(k._embed, q)
    hits = k._vector_hits(qv, 0.0, lambda _r: True)[:3]
    return [round(h[0], 3) for h in hits]
mg_sims = [top1_sim(k1, q['q'])[0] for q in qs_mg]
print(f"多金标 vec top1: min {min(mg_sims):.3f} 中位 {sorted(mg_sims)[len(mg_sims)//2]:.3f} max {max(mg_sims):.3f}")

# 场景2：bench 三族（改写/模糊）
items=[json.loads(l) for l in open('bench/dataset/items.jsonl')]
qs_b=[json.loads(l) for l in open('bench/dataset/queries.jsonl')]
db2 = tempfile.mktemp(suffix='.db')
k2 = MiniKernel(db2, embedder=make_embedder('bge'))
s2 = Scheduler(k2)
for it in items:
    k2.encode(it['body'], occurred_at=it['occurred_at'], gate=False, source='b')
s2.task_index(limit=len(items)*2); k2.consolidate()
for fam in ('改写','模糊'):
    sims = []
    for q in qs_b:
        if q['family'] != fam: continue
        sims.append(top1_sim(k2, q['q'])[0])
    sims.sort()
    print(f"{fam} vec top1: min {sims[0]:.3f} 中位 {sims[len(sims)//2]:.3f} max {sims[-1]:.3f} (n={len(sims)})")
for db in (db1, db2):
    for s in ("", "-wal", "-shm"):
        try: os.unlink(db+s)
        except FileNotFoundError: pass
