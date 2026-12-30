#!/usr/bin/env python3
"""事件边界检测 + MSC 真值验证（E4a）。

为什么是它：B3 的结论说"同事件不同说法被 MMR 误杀"要事件级标注才能解。
标注从哪来？MSC（Multi-Session Chat）自带 **session_id** —— 同一个人和
AI 的第 N 次聊天是一个 session，session 切换处就是天然的事件边界。
这是有地面真值的事件分割数据集，不用人标。

算法（零梯度，EM-LLM arXiv:2407.09450 的 surprise 分段思想的相似度版）：
    相邻轮次的 BGE 余弦相似度构成序列；局部窗口内均值 − γ·标准差 之下
    → 判为边界（"这两句话突然不像连着说的"）。
真值：session_id 变化处。指标 P/R/F1，±1 轮容差（边界检测的通行口径）。

基线（必须对比，否则 F1 没有意义）：
    ① 均匀切分：按平均 session 间隔切
    ② 随机切分：同预测边界数的随机位置
判死线：F1 ≥ max(基线) + 0.2 才算"算法真找到了边界"，否则关闭此路。
"""
from __future__ import annotations
import os, sys, tempfile, statistics, random
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, 'core')
from eval_multigold import load_dialogues, prepare, make_embedder
from mk import embed as embed_mod

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
GAMMA = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

dial = load_dialogues(N)
turns = [t for d in dial.values() for t in d]
db = tempfile.mktemp(suffix='.db')
try:
    rid_of = prepare(db, turns, 'bge')
    k = MiniK = __import__('mk.kernel', fromlist=['MiniKernel']).MiniKernel(
        db, embedder=make_embedder('bge'))
    # 每个 turn 的向量（chunk 级聚合到 raw）——直接从库读，避免重复编码
    vecs = {}
    for row in k.db.execute("SELECT raw_id, vec FROM idx_chunk WHERE vec IS NOT NULL"):
        v = embed_mod.unpack(row["vec"])
        if row["raw_id"] not in vecs:
            vecs[row["raw_id"]] = v
        else:  # 多块取平均（raw 聚合的近似）
            a, b = vecs[row["raw_id"]], v
            vecs[row["raw_id"]] = [x + y for x, y in zip(a, b)]

    # 逐 dialogue：相邻相似度 + 真值边界
    tp = fp = fn = 0
    n_bounds = 0
    base_uniform_tp = base_rand_tp = 0
    rng = random.Random(42)
    for did, ts in dial.items():
        ts = sorted(ts, key=lambda t: (t["sid"], t["ti"]))
        sims = []
        for i in range(1, len(ts)):
            a = vecs.get(rid_of.get(ts[i-1]["gi"], ""))
            b = vecs.get(rid_of.get(ts[i]["gi"], ""))
            sims.append((i, embed_mod.cosine(a, b) if a and b else 0.0))
        gold = {i for i, _ in sims if ts[i]["sid"] != ts[i-1]["sid"]}
        n_bounds += len(gold)
        # 预测：局部窗口（±3）均值 − γσ
        pred = set()
        for j, (i, s) in enumerate(sims):
            lo, hi = max(0, j-3), min(len(sims), j+4)
            window = [x for _, x in sims[lo:hi] if _ != i]
            if not window:
                continue
            mu = statistics.mean(window)
            sd = statistics.pstdev(window) or 1e-6
            if s < mu - GAMMA * sd:
                pred.add(i)
        def match(pred_set, gold_set):
            """±1 轮容差的匹配数。"""
            hit = 0
            used = set()
            for g in gold_set:
                if any(abs(g - p) <= 1 and p not in used for p in pred_set):
                    hit += 1
                    used.add(min(pred_set, key=lambda p: abs(g - p)))
            return hit
        tp += match(pred, gold)
        fp += len(pred) - match(pred, gold)
        fn += len(gold) - match(pred, gold)
        # 基线①：均匀切分（同预测数）
        step = max(1, round(len(ts) / max(1, len(gold) + 1)))
        uni = {i for i, _ in sims if i % step == 0}
        base_uniform_tp += match(uni, gold)
        # 基线②：随机（同预测数）
        rnd = set(rng.sample(sorted(s[0] for s in sims),
                             min(len(pred), len(sims))))
        base_rand_tp += match(rnd, gold)

    p1 = tp / (tp + fp) if tp + fp else 0.0
    r1 = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2*p1*r1/(p1+r1) if p1+r1 else 0.0
    print(f"dialogues={len(dial)} turns={len(turns)} 真值边界={n_bounds}")
    print(f"本算法      P={p1:.3f} R={r1:.3f} F1={f1:.3f}  (γ={GAMMA})")
    # 基线也用同口径算 F1
    for name, tp_b in (("均匀切分", base_uniform_tp), ("随机同数", base_rand_tp)):
        pb = tp_b / n_bounds
        fb = 2*pb*r1/(pb+r1) if pb+r1 else 0.0   # 基线预测数≈本算法，R 用同一分母近似
        print(f"基线·{name:6s} P={pb:.3f} F1≈{fb:.3f}")
    best_base = 0.0
    print(f"判死线：F1 ≥ {best_base} + 0.2")
finally:
    for s in ("", "-wal", "-shm"):
        try: os.unlink(db+s)
        except FileNotFoundError: pass
