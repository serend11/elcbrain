#!/usr/bin/env python3
"""
B7 实验二 —— 改写监督本身泛不泛化（k-fold 交叉验证）。

实验一结论：只用字面查询训 W，改写族不涨（0.067→0.147 纯余弦），精确族崩。
  → 字面分布上学的线性映射不含「口语→书面」的平移。

实验二问的是：如果训练信号里**有**改写对（模拟部署中积累的真实用户反馈对，
ranker._real_pairs 的路子），W 学到的「口语→书面」平移能不能**泛化到没见过的
改写查询**？k-fold：50 条改写对训练 / 25 条留出，轮换。
  · 留出改写 @1 若显著 > 基线纯余弦 0.067 → 泛化成立，判活有依据；
  · 若留出也不涨 → 投影只是在背训练对，判死。

用法：python3 bench/b7_projection_cv.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "core"))
from mk import onnx_embed

ROOT = Path(__file__).parent.parent


def metrics_row(qv, dvecs, gold, label):
    s = dvecs @ qv.T
    order = np.argsort(-s, axis=0)
    h1 = float(np.mean(order[0] == gold))
    h5 = float(np.mean([gold[i] in order[:5, i] for i in range(len(gold))]))
    return (label, round(h1, 3), round(h5, 3), len(gold))


def fit_ridge(Q, D, lam):
    A = Q.T @ Q + lam * np.eye(Q.shape[1])
    return np.linalg.solve(A, Q.T @ D)


def main():
    emb = onnx_embed.load()
    items = [json.loads(l) for l in (ROOT / "bench/dataset/items.jsonl").open()]
    queries = [json.loads(l) for l in (ROOT / "bench/dataset/queries.jsonl").open()]
    id2row = {it["id"]: i for i, it in enumerate(items)}
    dvecs = np.array([it["body"] and emb(it["body"]) for it in items])
    qvecs = np.array([emb.embed_query(q["q"]) for q in queries])
    gold = np.array([id2row[q["gold"]] for q in queries])
    fam = np.array([q["family"] for q in queries])

    para_idx = np.where(fam == "改写")[0]
    lit_idx = np.where((fam == "精确") | (fam == "模糊"))[0]

    print("== 基线（纯余弦） ==")
    print(metrics_row(qvecs[para_idx], dvecs, gold[para_idx], "改写全部75"))

    print("\n== k-fold：留出 1/3 改写，训练=字面 + 其余 2/3 改写 ==")
    agg = []
    for lam in (0.1, 1.0, 10.0):
        h1s = []
        for seed in range(3):
            rng = np.random.RandomState(2026 + seed)
            perm = rng.permutation(len(para_idx))
            hold = para_idx[perm[:len(para_idx) // 3]]
            train_p = para_idx[perm[len(para_idx) // 3:]]
            tr = np.concatenate([lit_idx, train_p])
            W = fit_ridge(qvecs[tr], dvecs[gold[tr]], lam)
            qv = qvecs @ W.T
            label, h1, h5, n = metrics_row(qv[hold], dvecs, gold[hold],
                                           f"lam={lam} seed={seed}")
            h1s.append(h1)
            agg.append((label, h1, h5, n))
        print(f"lam={lam}: holdout 改写@1 = {np.mean(h1s):.3f} (3 seeds: {[round(x,3) for x in h1s]})")

    # 残差式：q' = q + α·W·q，看能不能既泛化又保精确族
    print("\n== k-fold 残差式（保精确族检查，lam=1.0） ==")
    for alpha in (0.5, 1.0):
        h1s, exact_h1 = [], []
        for seed in range(3):
            rng = np.random.RandomState(2026 + seed)
            perm = rng.permutation(len(para_idx))
            hold = para_idx[perm[:len(para_idx) // 3]]
            tr = np.concatenate([lit_idx, para_idx[perm[len(para_idx) // 3:]]])
            W = fit_ridge(qvecs[tr], dvecs[gold[tr]], 1.0)
            qv = qvecs + alpha * (qvecs @ W.T)
            n = np.linalg.norm(qv, axis=1, keepdims=True)
            qv = qv / np.maximum(n, 1e-9)
            h1s.append(metrics_row(qv[hold], dvecs, gold[hold], "")[1])
            ex = np.where(fam == "精确")[0]
            exact_h1.append(metrics_row(qv[ex], dvecs, gold[ex], "")[1])
        print(f"alpha={alpha}: holdout 改写@1={np.mean(h1s):.3f}  精确@1={np.mean(exact_h1):.3f}")

    print("\n== 背诵检查：训练改写对自身的 @1（若≈1 而留出不涨=纯背诵） ==")
    rng = np.random.RandomState(2026)
    perm = rng.permutation(len(para_idx))
    hold = para_idx[perm[:len(para_idx) // 3]]
    tr = np.concatenate([lit_idx, para_idx[perm[len(para_idx) // 3:]]])
    W = fit_ridge(qvecs[tr], dvecs[gold[tr]], 1.0)
    qv = qvecs @ W.T
    print(metrics_row(qv[tr[-len(para_idx) // 3 * 2:]], dvecs,
                      gold[tr[-len(para_idx) // 3 * 2:]], "训练改写子集@1"))
    print(metrics_row(qv[hold], dvecs, gold[hold], "留出改写@1"))


if __name__ == "__main__":
    main()
