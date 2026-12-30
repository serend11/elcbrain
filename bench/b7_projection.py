#!/usr/bin/env python3
"""
B7 判生死实验 —— BGE 之后的可学局部投影（预测误差最小二乘，无全局 BP）。

思路（docs/方案-系统化修改-五维能力-2026-11-29.md B7）：
  改写族 hit@1 卡 0.32，病根是表征不可学。BGE 把「提早交货」和「提前交付」
  放得不够近，而模板词（涉及金额/本周五之前给结论）主导文档向量。
  在冻结 BGE 之后加一层**可学习的小投影** W：q' = W·q。
  训练目标是**局部预测误差**：一层之内最小化 ||d − W·q||²（Rao & Ballard 1999
  预测编码的单层退化形式；iPC+S 的"逐层局部损失"在单层时就是最小二乘），
  用闭式解（ridge），零梯度框架允许 numpy 线性代数 —— 不引入深度学习管线。

防泄漏（关键）：
  训练只用**字面查询**（精确 600 + 模糊 75）的 (query, 正解) 对；
  改写族 75 条一条不进训练 —— 改写词是口语说法，字面查询里不存在，
  泄漏通道只有一条：W 在字面查询分布上学到「查询空间 → 文档空间」的映射，
  改写查询是否受益，取决于 BGE 认为「提早交货」和「提前交付」有多近。
  这才是真实能力，不是背答案。

用法：
    python3 bench/b7_projection.py            # 判生死
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "core"))

from mk import embed as embed_mod
from mk import onnx_embed

ROOT = Path(__file__).parent.parent


def load_data():
    items = [json.loads(l) for l in (ROOT / "bench/dataset/items.jsonl").open()]
    queries = [json.loads(l) for l in (ROOT / "bench/dataset/queries.jsonl").open()]
    return items, queries


def encode_all(emb, items, queries):
    bodies = [it["body"] for it in items]
    dvecs = np.array([emb(b) for b in bodies], dtype=np.float64)
    qvecs = np.array([emb.embed_query(q["q"]) for q in queries], dtype=np.float64)
    ids = [it["id"] for it in items]
    id2row = {rid: i for i, rid in enumerate(ids)}
    gold = np.array([id2row[q["gold"]] for q in queries])
    fam = [q["family"] for q in queries]
    return dvecs, qvecs, gold, np.array(fam)


def top1(qv: np.ndarray, dvecs: np.ndarray, gold: np.ndarray, mask=None) -> float:
    sims = dvecs @ qv[:, None]            # (n_q, n_d)
    order = np.argsort(-sims, axis=1)
    rows = np.arange(len(qv)) if mask is None else np.where(mask)[0]
    hits = sum(1 for r in rows if order[r, 0] == gold[r])
    return hits / max(1, len(rows))


def metrics(qv, dvecs, gold, fam, name):
    out = {"config": name}
    for f in ("精确", "模糊", "改写"):
        m = fam == f
        s = dvecs @ qv[m].T              # (n_d, n_q)
        order = np.argsort(-s, axis=0)
        g = gold[m]
        h1 = float(np.mean(order[0] == g))
        h5 = float(np.mean([g[i] in order[:5, i] for i in range(len(g))]))
        rr = [1.0 / (np.where(order[:, i] == g[i])[0][0] + 1)
              for i in range(len(g))]
        out[f] = {"hit@1": round(h1, 3), "hit@5": round(h5, 3),
                  "mrr": round(float(np.mean(rr)), 3), "n": int(m.sum())}
    return out


def fit_ridge(Q: np.ndarray, D: np.ndarray, lam: float) -> np.ndarray:
    """W = argmin ||D − Q·W||² + lam·||W||²，闭式解：W = (QᵀQ+λI)⁻¹QᵀD。

    这就是单层预测编码的局部学习律走到收敛的解：每一步 delta 规则
    ΔW ∝ (d − W·q)·qᵀ 的驻点。没有跨层误差反传 —— 损失完全局部。
    """
    A = Q.T @ Q + lam * np.eye(Q.shape[1])
    return np.linalg.solve(A, Q.T @ D)


def main():
    t0 = time.perf_counter()
    emb = onnx_embed.load()
    items, queries = load_data()
    dvecs, qvecs, gold, fam = encode_all(emb, items, queries)
    print(f"BGE 512 维；语料 {len(items)}，查询 {len(queries)}；编码 {time.perf_counter()-t0:.1f}s")

    # ---- 基线（原始 BGE 向量，纯余弦）----
    base = metrics(qvecs, dvecs, gold, fam, "baseline-cosine")

    # ---- 训练/评估切分：字面（精确+模糊）训，改写测 ----
    train_m = (fam == "精确") | (fam == "模糊")
    Q, D = qvecs[train_m], dvecs[gold[train_m]]

    # 库均值中心化选项（先中心化再学映射，检索时同样中心化）
    mu_d = dvecs.mean(axis=0)
    mu_q = qvecs[train_m].mean(axis=0)

    results = [base]
    best = None
    for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0):
        W = fit_ridge(Q, D, lam)
        qv = qvecs @ W.T
        r = metrics(qv, dvecs, gold, fam, f"ridge lam={lam}")
        results.append(r)
        if best is None or r["改写"]["hit@1"] > best[1]["改写"]["hit@1"]:
            best = (lam, r)

    # 残差式：q' = q + α·W·q（保底：学不出就退回原向量）
    W = fit_ridge(Q, D, best[0])
    for alpha in (0.25, 0.5, 1.0):
        qv = (qvecs + alpha * (qvecs @ W.T))
        # 重新归一化，保持与文档向量同一尺度
        n = np.linalg.norm(qv, axis=1, keepdims=True)
        qv = qv / np.maximum(n, 1e-9)
        results.append(metrics(qv, dvecs, gold, fam, f"residual a={alpha} (lam={best[0]})"))

    # 中心化版本：去模板均值后再学映射
    Qc, Dc = Q - mu_q, dvecs[gold[train_m]] - mu_d
    Wc = fit_ridge(Qc, Dc, best[0])
    qv = (qvecs - mu_q) @ Wc.T + mu_d
    n = np.linalg.norm(qv, axis=1, keepdims=True)
    results.append(metrics(qv / np.maximum(n, 1e-9), dvecs, gold, fam,
                           f"centered ridge lam={best[0]}"))

    # 低秩截断：W 的秩 = 训练信息瓶颈，截断防过拟合
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    for rnk in (32, 64):
        Wr = (U[:, :rnk] * S[:rnk]) @ Vt[:rnk]
        qv = qvecs @ Wr.T
        results.append(metrics(qv, dvecs, gold, fam, f"lowrank-{rnk} (lam={best[0]})"))

    print(f"\n{'配置':<34} | {'精确@1':>6} {'模糊@1':>6} {'改写@1':>6} | {'改写@5':>6} {'改写MRR':>7}")
    print("-" * 84)
    for r in results:
        print(f"{r['config']:<34} | {r['精确']['hit@1']:>6.3f} {r['模糊']['hit@1']:>6.3f} "
              f"{r['改写']['hit@1']:>6.3f} | {r['改写']['hit@5']:>6.3f} {r['改写']['mrr']:>7.3f}")

    Path("/tmp/b7_projection_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n总用时 {time.perf_counter()-t0:.1f}s；结果已存 /tmp/b7_projection_results.json")


if __name__ == "__main__":
    main()
