#!/usr/bin/env python3
"""E3 睡眠耦合 · 2×3 因子实验（规模演进 E3 / 任务卡 F4，2026-11-28）。

预注册（压缩评审 §5.1 第 5 条 / §7 E3）：
  「只有交互项能证明重放的价值」——衰减 × 重放是耦合的：单独做衰减是自造问题。
  因子：{无衰减, 夜班衰减} × {不重放, 静态码重放, 序列重放}
  + 三条阴性对照：乱序重放（只对转移记忆有效）、门控符号打乱、重放预算 0。
  + 抽样策略：随机 / 惊奇度 / 新近（「新近」就是不分新旧——它让旧图式被忘掉）。

任务：顺序学 100 个图式（每个 = A→B→C 三步链），每学 10 个过一夜；
学完测**前 50 个**的保留率（线索 A 补全后在全部 B 里认出 B；再由 B 认出 C）。
矩阵故意用小号（1024² × 40 位）把容量压满——4096² 下几百对根本不会忘。

另有一条同输入对照：线索损坏时，联想层 vs BGE 余弦 kNN（§7 E3 验收：
联想层须在线索损坏上赢它）。只在 BGE 可用时跑；没有就如实标 skipped。

运行：python3 bench/sleep_factorial.py [--smoke] [--out bench/results_sleep_factorial.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))

from bench.instruments import assoc as A  # noqa: E402


def _codes(rng, n, d, k):
    """n 个随机的 k 位稀疏码（0..d-1，升序）。"""
    return [np.sort(rng.choice(d, k, replace=False)).astype(np.int32) for _ in range(n)]


def _identify(ly, cue, targets_mat):
    """线索 → 在全部目标里认出联想物。读出时**屏蔽线索自身的位**：
    否则自关联强时 top-k 被线索自己占满，测的就不是转移了。"""
    e = ly.readout(cue).astype(np.int64)
    e[cue] = -1
    comp = np.sort(np.argpartition(-e, targets_mat.shape[1] - 1)[:targets_mat.shape[1]])
    return int(np.argmax(np.isin(targets_mat, comp).sum(axis=1)))


def run_cell(decay: bool, replay: str, strategy: str, *, d=1024, k=40,
             n_schema=100, night_every=10, gate=2, budget=20, seed=11,
             corrupt=0.0) -> dict:
    """一格实验。replay ∈ {none, static, seq, seq_shuffled, symbol_shuffled}。"""
    rng = np.random.default_rng(seed)
    prng = np.random.default_rng(seed + 1)
    ly = A.Layer(d, k)
    A_ = _codes(rng, n_schema, d, k)
    B_ = _codes(rng, n_schema, d, k)
    C_ = _codes(rng, n_schema, d, k)
    salience = np.where(rng.random(n_schema) < 0.2, 3.0, 1.0)   # 20% 的图式更「意外」

    def learn(i):
        for c in (A_[i], B_[i], C_[i]):
            ly.write(c, c, gate)
        ly.write(A_[i], B_[i], gate)          # 转移有方向：先后关系
        ly.write(B_[i], C_[i], gate)

    def sample(learned):
        if learned == 0 or budget <= 0:
            return []
        idx = np.arange(learned)
        if strategy == "recency":
            w = np.exp(-(learned - 1 - idx) / max(1.0, learned * 0.3))
        elif strategy == "surprise":
            w = salience[:learned].copy()
        else:
            w = np.ones(learned)
        w = w / w.sum()
        return rng.choice(idx, size=min(budget, learned), replace=False, p=w).tolist()

    def _do_replay(i, flipped=False, symbol_rng=None):
        """一个图式的重放。seq：按原顺序练转移；static：只练自关联。"""
        if replay == "static":
            for c in (A_[i], B_[i], C_[i]):
                ly.write(c, c, gate)
            return
        pairs = [(A_[i], B_[i]), (B_[i], C_[i])]
        if flipped:                       # 乱序对照：方向反了（C→B、B→A）
            pairs = [(post, pre) for pre, post in pairs]
        for pre, post in pairs:
            if symbol_rng is not None and symbol_rng.random() < 0.5:
                A._weaken(ly, pre, gate)        # 门控符号被打乱：一半变成 LTD
            else:
                ly.write(pre, post, gate)

    nights = 0
    for i in range(n_schema):
        learn(i)
        if (i + 1) % night_every == 0:
            nights += 1
            learned = i + 1
            if replay != "none":
                srg = np.random.default_rng(seed + 7) if replay == "symbol_shuffled" else None
                for j in sample(learned):
                    _do_replay(j, flipped=(replay == "seq_shuffled"), symbol_rng=srg)
            if decay:
                ly.scale(0.5, prng)

    Bmat, Cmat = np.stack(B_), np.stack(C_)
    crng = np.random.default_rng(seed + 3)

    def cue(c):
        return A.corrupt(c, corrupt, crng) if corrupt else c

    first = min(50, n_schema)
    hit_ab = [int(_identify(ly, cue(A_[i]), Bmat) == i) for i in range(first)]
    hit_bc = [int(_identify(ly, B_[i], Cmat) == i) for i in range(first)]
    hit_ab_last = [int(_identify(ly, cue(A_[i]), Bmat) == i) for i in range(first, n_schema)]
    return {"decay": decay, "replay": replay, "strategy": strategy,
            "retain_first50_AB": round(sum(hit_ab) / max(1, len(hit_ab)), 3),
            "retain_first50_BC": round(sum(hit_bc) / max(1, len(hit_bc)), 3),
            "retain_last50_AB": round(sum(hit_ab_last) / max(1, len(hit_ab_last)), 3),
            "fill": round(ly.fill(), 3), "nights": nights}


def _datasets(n, rng):
    """两套线索句：diverse（词表互不重叠的随机句）与 templated（同模板换槽位）。"""
    import itertools
    verbs = ["打翻", "修好", "找到", "弄丢", "画下", "背熟", "煮了", "搬走", "拆开", "种下"]
    objs = ["台灯", "梯子", "鹦鹉", "字典", "扳手", "硬币", "茶壶", "地图", "齿轮", "洋葱"]
    places = ["屋顶", "地铁", "河边", "车库", "诊所", "戏院", "面包房", "码头", "温室", "山顶"]
    weathers = ["晴", "雨", "雪", "雾", "风"]
    div_c, div_t = [], []
    combos = list(itertools.product(verbs, objs, places))
    rng.shuffle(combos)
    for i in range(n):
        v, o, pl = combos[i % len(combos)]
        div_c.append(f"我在{pl}{v}了{o}")
        div_t.append(f"那天是{weathers[i % 5]}天，我走了{i % 37}里路")
    tmp_c = [f"第{i}号线索：{['红', '蓝', '绿'][i % 3]}色的{['杯子', '台灯'][i % 2]}放在{['桌上', '窗边'][i // 2 % 2]}"
             for i in range(n)]
    tmp_t = [f"第{i}号答案：今天{['晴', '雨', '阴'][i % 3]}，气温{i % 35}度" for i in range(n)]
    return {"diverse": (div_c, div_t), "templated": (tmp_c, tmp_t)}


def bge_cue_corruption(n=300, p=0.3, seed=11):
    """同输入对照：线索文本被损坏（丢 p 比例字符）后的 top-1 识别率。

    两个任务：auto = 在全部线索里认出**线索自己**（模式完成 / 重构式召回）；
    hetero = 认出它的**联想物**（先后发生的另一条）。基线 = BGE 余弦 kNN。
    两套句子：diverse（词表不重叠）与 templated（同模板换槽位——真实码串扰的压力测试）。
    """
    out = {}
    try:
        from mk.kernel import MiniKernel
        k_ = MiniKernel(":memory:")
        emb = k_._embed
        if "bge" not in (getattr(emb, "name", "") or ""):
            k_.close()
            return {"skipped": f"embedder={getattr(emb, 'name', '?')}"}
        rng = np.random.default_rng(seed)
        crng = np.random.default_rng(seed + 3)
        for name, (cues, targets) in _datasets(n, rng).items():
            CV = np.stack([np.asarray(emb(c), dtype=np.float32) for c in cues])
            TV = np.stack([np.asarray(emb(t), dtype=np.float32) for t in targets])
            CVn = CV / np.linalg.norm(CV, axis=1, keepdims=True)
            CC = [A.code_of(v) for v in CV]
            TC = [A.code_of(v) for v in TV]
            ly_auto, ly_het = A.Layer(), A.Layer()
            for c, t in zip(CC, TC):
                ly_auto.write(c, c, 4)
                ly_het.write(c, t, 4)
            Cmat, Tmat = np.stack(CC), np.stack(TC)
            overlap = float(np.mean([len(set(a.tolist()) & set(b.tolist())) / 80
                                     for a, b in zip(CC[:50], CC[1:51])]))
            bge_auto = bge_het = as_auto = as_het = 0
            for i in range(n):
                chars = list(cues[i])
                for j in sorted(crng.choice(len(chars), max(1, int(round(len(chars) * p))),
                                            replace=False), reverse=True):
                    chars.pop(int(j))
                qv = np.asarray(emb("".join(chars)), dtype=np.float32)
                qv /= np.linalg.norm(qv)
                bge_auto += int(int(np.argmax(CVn @ qv)) == i)
                bge_het += int(int(np.argmax(TV @ qv / np.linalg.norm(TV, axis=1)[:, None])) == i)
                qc = A.code_of(qv)
                comp = ly_auto.complete(qc, 80)
                as_auto += int(int(np.argmax(np.isin(Cmat, comp).sum(axis=1))) == i)
                as_het += int(_identify(ly_het, qc, Tmat) == i)
            out[name] = {"n": n, "corrupt": p, "mean_code_overlap_adjacent": round(overlap, 3),
                         "bge_top1_auto": round(bge_auto / n, 3),
                         "assoc_top1_auto": round(as_auto / n, 3),
                         "bge_top1_hetero": round(bge_het / n, 3),
                         "assoc_top1_hetero": round(as_het / n, 3)}
            print(f"  {name}: 码重叠(相邻)={overlap:.2f} | 认自己 BGE {bge_auto/n:.3f} vs "
                  f"联想层 {as_auto/n:.3f} | 认联想物 BGE {bge_het/n:.3f} vs 联想层 {as_het/n:.3f}")
        k_.close()
        return out
    except Exception as e:                                  # noqa: BLE001
        return {"skipped": f"{type(e).__name__}: {e}"[:120]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "results_sleep_factorial.json"))
    a = ap.parse_args()
    n_schema, budget, first = (30, 8, 10) if a.smoke else (100, 20, 50)
    t0 = time.time()
    rows = []
    for decay in (False, True):
        for replay in ("none", "static", "seq"):
            for strategy in ("random", "surprise", "recency"):
                r = run_cell(decay, replay, strategy, n_schema=n_schema,
                             budget=budget, corrupt=0.0)
                r["first_n"] = first
                rows.append(r)
                print(f"decay={int(decay)} replay={replay:6s} strat={strategy:8s} | "
                      f"前{first}保留 AB={r['retain_first50_AB']:.2f} BC={r['retain_first50_BC']:.2f} "
                      f"| 后段 AB={r['retain_last50_AB']:.2f} | fill={r['fill']:.2f}")
    controls = []
    for replay in ("seq_shuffled", "symbol_shuffled"):
        r = run_cell(True, replay, "random", n_schema=n_schema, budget=budget)
        r["first_n"] = first
        controls.append(r)
        print(f"对照 decay=1 replay={replay:16s} | 前{first}保留 AB={r['retain_first50_AB']:.2f} "
              f"BC={r['retain_first50_BC']:.2f}")
    res = {"mode": "smoke" if a.smoke else "full", "d": 1024, "k": 40,
           "n_schema": n_schema, "budget": budget, "first_n": first,
           "cells": rows, "controls": controls,
           "elapsed_s": round(time.time() - t0, 1)}
    if not a.smoke:
        print("\n同线索损坏对照（文本丢 30% 字符）：BGE 余弦 kNN vs 联想层补全 …")
        res["bge_vs_assoc_cue30"] = bge_cue_corruption()
        res["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\n用时 {res['elapsed_s']}s → {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
