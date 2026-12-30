#!/usr/bin/env python3
"""E4 创新先导：睡眠**亚状态调度**（交错 vs 分段）——预注册比较。

背景：Nature 2025（Chang, Tang, Oliva, 637:1161–1169）发现小鼠 NREM 睡眠里
瞳孔收缩/放大是两个亚状态，**新记忆在收缩期重放、旧记忆在放大期重放**；
破坏收缩期抹掉新记忆、破坏放大期抹掉旧记忆。它否证的正是「随机交错重放」
这条理论替代。我们 E3 实现的正是交错（`assoc.night` 的 n/o 交替），所以
必须问一句：在我们的计数矩阵模型里，分段调度能不能测出差异？

预注册（先写判据再跑）：
  · 同预算对照：每晚 20 条重放、**2 次缩放**，只改组成——
      mixed_2x：每段 10 条（新旧混合）→ 缩放 → 再 10 条混合 → 缩放
      split_2x：第 1 段 10 条**新** → 缩放 → 第 2 段 10 条**旧** → 缩放
      split_old_first：反过来（旧→新）
  · 指标：前 50 个图式（旧）与后 50 个（新）的保留率（线索 A→B、B→C）。
  · 判据：若 split_2x 的「旧」保留 ≥ mixed_2x 且差不小于 5pp，记为
    「分段调度在矩阵模型里成立」；否则如实记「模型测不出，Nature 的结论
    不能直接搬进计数矩阵」。
  · 另加 mixed_1x / split_1x（1 次缩放）作量级参照，不作为判据。

运行：python3 bench/sleep_schedule.py [--smoke]
输出：bench/results_sleep_schedule.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))
from bench.instruments import assoc as A         # noqa: E402


def _identify(ly, cue, targets_mat):
    e = ly.readout(cue).astype(np.int64)
    e[cue] = -1
    comp = np.sort(np.argpartition(-e, targets_mat.shape[1] - 1)[: targets_mat.shape[1]])
    return int(np.argmax(np.isin(targets_mat, comp).sum(axis=1)))


def run(schedule: str, seed: int = 11, d=1024, k=40, n=100, night_every=10,
        gate=2, budget=20) -> dict:
    rng = np.random.default_rng(seed)
    prng = np.random.default_rng(seed + 1)
    ly = A.Layer(d, k)
    codes = [np.sort(rng.choice(d, k, replace=False)).astype(np.int32) for _ in range(3 * n)]
    A_, B_, C_ = codes[0::3], codes[1::3], codes[2::3]

    def learn(i):
        for c in (A_[i], B_[i], C_[i]):
            ly.write(c, c, gate)
        ly.write(A_[i], B_[i], gate)
        ly.write(B_[i], C_[i], gate)

    def rep(i):
        ly.write(A_[i], B_[i], gate)
        ly.write(B_[i], C_[i], gate)
        for c in (A_[i], B_[i], C_[i]):
            ly.write(c, c, gate)

    def pick(learned, want_old):
        lo, hi = (0, max(1, learned // 2)) if want_old else (learned // 2, learned)
        pool = [i for i in range(lo, hi)]
        rng.shuffle(pool)
        return pool[: budget // 2]

    for i in range(n):
        learn(i)
        if (i + 1) % night_every:
            continue
        learned = i + 1
        old = pick(learned, True)
        new = pick(learned, False)
        rng.shuffle(old); rng.shuffle(new)
        if schedule == "mixed_2x":
            half_o, half_n = old[: len(old) // 2], new[: len(new) // 2]
            for j in half_o + half_n:
                rep(j)
            ly.scale(0.5, prng)
            for j in old[len(old) // 2:] + new[len(new) // 2:]:
                rep(j)
            ly.scale(0.5, prng)
        elif schedule in ("split_2x", "split_old_first"):
            first, second = (new, old) if schedule == "split_2x" else (old, new)
            for j in first:
                rep(j)
            ly.scale(0.5, prng)
            for j in second:
                rep(j)
            ly.scale(0.5, prng)
        elif schedule == "mixed_1x":
            for j in old + new:
                rep(j)
            ly.scale(0.5, prng)
        elif schedule == "split_1x":
            for j in new:
                rep(j)
            ly.scale(0.5, prng)
            for j in old:
                rep(j)
        else:
            raise ValueError(schedule)

    Bm, Cm = np.stack(B_), np.stack(C_)
    def hit_first():
        return (sum(_identify(ly, A_[i], Bm) == i for i in range(50)) / 50,
                sum(_identify(ly, B_[i], Cm) == i for i in range(50)) / 50)
    def hit_last():
        return sum(_identify(ly, A_[i], Bm) == i for i in range(50, 100)) / 50
    ab, bc = hit_first()
    return {"schedule": schedule, "seed": seed, "old_AB": round(ab, 3),
            "old_BC": round(bc, 3), "new_AB": round(hit_last(), 3),
            "fill": round(ly.fill(), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "results_sleep_schedule.json"))
    a = ap.parse_args()
    schedules = ["mixed_2x", "split_2x", "split_old_first", "mixed_1x", "split_1x"]
    seeds = [11] if a.smoke else [11, 7, 21, 33, 47]
    n = 30 if a.smoke else 100
    rows = []
    for sc in schedules:
        for sd in seeds:
            r = run(sc, seed=sd, n=n)
            rows.append(r)
            print(f"{sc:16s} seed={sd:2d} | 旧 AB/BC {r['old_AB']:.2f}/{r['old_BC']:.2f} "
                  f"| 新 AB {r['new_AB']:.2f} | fill {r['fill']:.2f}")
    def mean(sc, key):
        v = [r[key] for r in rows if r["schedule"] == sc]
        return round(sum(v) / len(v), 3), round(min(v), 3), round(max(v), 3)
    print("\n=== 均值（min–max）===")
    summary = {}
    for sc in schedules:
        summary[sc] = {"old_AB": mean(sc, "old_AB"), "old_BC": mean(sc, "old_BC"),
                       "new_AB": mean(sc, "new_AB")}
        print(f"{sc:16s} 旧 AB {summary[sc]['old_AB']} | 旧 BC {summary[sc]['old_BC']} "
              f"| 新 AB {summary[sc]['new_AB']}")
    m2, s2 = summary["mixed_2x"]["old_AB"][0], summary["split_2x"]["old_AB"][0]
    m2c, s2c = summary["mixed_2x"]["old_BC"][0], summary["split_2x"]["old_BC"][0]
    verdict = ("分段成立" if (s2 - m2 >= 0.05 and s2c - m2c >= 0.05)
               else "模型测不出（不搬）")
    print(f"\n判据（split_2x vs mixed_2x 旧保留，AB 与 BC 都 ≥ +5pp）："
          f"AB {s2-m2:+.3f} / BC {s2c-m2c:+.3f} → {verdict}")
    res = {"verdict": verdict, "delta_old_AB": round(s2 - m2, 3),
           "delta_old_BC": round(s2c - m2c, 3), "summary": summary, "rows": rows,
           "n_schema": n, "seeds": seeds}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"→ {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
