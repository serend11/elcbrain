#!/usr/bin/env python3
"""
B7 实验三（终审）—— 把学到的投影接进全链路，量总判据「300 线索 top-1」。

实验一/二是纯余弦层面的：字面训 W 改写不涨、改写监督也不泛化（留出 0.147，
连训练对本身都拟合不动，0.18 —— 线性容量不够）。
终审把最好配置（lam=0.1，字面+CV改写混合训）接到 kernel 的查询向量上，
跑 bench 的全链路（RRF+图+摘要+重排），量：
  · 三族 hit@1 对照基线 1.000 / 0.720 / 0.320
  · 300 线索（每族等比抽 300 条）top-1 —— 方案 B7 判死线的总判据

用法：python3 bench/b7_final_verdict.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "core"))
from mk import embed as embed_mod
from mk import onnx_embed
from mk.kernel import MiniKernel

ROOT = Path(__file__).parent.parent
DB = "/tmp/mk_bench_b7.db"


def fit_ridge(Q, D, lam):
    A = Q.T @ Q + lam * np.eye(Q.shape[1])
    return np.linalg.solve(A, Q.T @ D)


def main():
    emb0 = onnx_embed.load()
    items = [json.loads(l) for l in (ROOT / "bench/dataset/items.jsonl").open()]
    queries = [json.loads(l) for l in (ROOT / "bench/dataset/queries.jsonl").open()]
    id2row = {it["id"]: i for i, it in enumerate(items)}
    dvecs = np.array([emb0(it["body"]) for it in items])
    qvecs = np.array([emb0.embed_query(q["q"]) for q in queries])
    gold = np.array([id2row[q["gold"]] for q in queries])
    fam = np.array([q["family"] for q in queries])

    # 交叉验证式训练（实验二最好配置）：每条查询用不含自己的 2/3 改写 + 字面训 W
    lit = np.where((fam == "精确") | (fam == "模糊"))[0]
    para = np.where(fam == "改写")[0]
    rng = np.random.RandomState(2026)
    perm = rng.permutation(len(para))
    W = fit_ridge(qvecs[np.concatenate([lit, para[perm[len(para) // 3:]]])],
                  dvecs[gold[np.concatenate([lit, para[perm[len(para) // 3:]]])]],
                  0.1)

    k = MiniKernel(DB, embedder=emb0)

    class Projected:
        """查询侧套投影的 embedder 包装。文档侧不动（索引不变，零重建成本）。"""
        def __init__(self, inner, W):
            self._inner, self._W = inner, W
        @property
        def name(self):
            return self._inner.name + "+b7proj"
        @property
        def dim(self):
            return self._inner.dim
        def __call__(self, text):
            return self._inner(text)
        def embed_query(self, text):
            v = np.array(self._inner.embed_query(text))
            p = self._W.T @ v
            p = p / max(1e-9, float(np.linalg.norm(p)))
            return p.tolist()

    def run(fam_name, proj):
        k._embed = proj
        sub = [q for q in queries if q["family"] == fam_name]
        ranks = []
        for q in sub:
            ids = [h["id"] for h in k.recall(q["q"], k=10, log=False)]
            ranks.append(next((i + 1 for i, rid in enumerate(ids[:10])
                               if rid == q["gold"]), None))
        n = len(sub)
        return (round(sum(1 for r in ranks if r == 1) / n, 3),
                round(sum(1 / r for r in ranks if r) / n, 3))

    print("== 全链路对照（基线：精确 1.000 / 模糊 0.720 / 改写 0.320） ==")
    orig = embed_mod.CallableEmbedder(emb0, name="bge-orig", dim=emb0.dim)
    for f in ("精确", "模糊", "改写"):
        h1_o, mrr_o = run(f, orig)
        h1_p, mrr_p = run(f, Projected(emb0, W))
        print(f"{f}: 原始 h@1={h1_o} mrr={mrr_o}  |  投影后 h@1={h1_p} mrr={mrr_p}")

    print("\n== 300 线索总判据（每族等比抽样 300 条，原始 vs 投影后） ==")
    by = {f: [q for q in queries if q["family"] == f] for f in ("精确", "模糊", "改写")}
    total_n = sum(len(v) for v in by.values())
    picks = {f: rng.choice(len(v), size=round(300 * len(v) / total_n),
                           replace=False).tolist() if len(v) > 300 * len(v) / total_n
             else list(range(len(v))) for f, v in by.items()}
    for label, proj in (("原始", orig), ("投影", Projected(emb0, W))):
        hit = 0
        for f, idxs in picks.items():
            k._embed = proj
            for i in idxs:
                q = by[f][i]
                ids = [h["id"] for h in k.recall(q["q"], k=10, log=False)]
                hit += 1 if ids and ids[0] == q["gold"] else 0
        print(f"{label}: 300 线索 top-1 = {hit}/300 = {hit/300:.3f}")


if __name__ == "__main__":
    main()
