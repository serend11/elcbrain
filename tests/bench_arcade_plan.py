#!/usr/bin/env python3
"""小游戏基准：计划树（Dyna 预演）到底帮不帮（2026-11-26）。

为什么用小游戏而不是行情：行情受外网/历史数据限制，而迷宫是**同一环境、
同一交互预算、可复现**的对照实验——方案 4.4 的判据本来就是"同等交互次数
下，不可逆损失更少 / 到精通更快"。用交易回测替代它反而引入路径噪声。

对照：
  A 组：纯 Q（plan_depth=0，行为与旧版逐位一致）
  B 组：Q + 经验模型 + 每步 Dyna 巩固（plan_depth=2, plan_steps=5）

指标（越小/越快越好）：
  pains        掉陷阱次数（不可逆损失）
  first_master 滚动 20 局胜率首次 ≥0.9 的局号（越早=学得越快）
  late_win_rate 后 50 局胜率
  ms           耗时（规划是有代价的）

运行：python3 tests/bench_arcade_plan.py [--episodes 200] [--seeds 1,2,3]
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel          # noqa: E402
from mk import arcade                     # noqa: E402


def run(seed: int, episodes: int, depth: int, steps: int) -> dict:
    k = MiniKernel(":memory:")
    k.kv_set("arcade.lr", "0.25")
    k.kv_set("arcade.explore", "0.30")
    t0 = time.perf_counter()
    r = arcade.play(k, episodes=episodes, seed=seed, register=False,
                    plan_depth=depth, plan_steps=steps)
    ms = (time.perf_counter() - t0) * 1000
    out = {"seed": seed, "depth": depth, "pains": r["pains"],
           "win_rate": r["win_rate"], "late": r.get("late_win_rate"),
           "first_master": r.get("first_master"),
           "beats_random": r["beats_random"], "ms": round(ms, 1),
           "plan": (r.get("plan") or {}).get("transitions")}
    k.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seeds", type=str, default="1,2,3")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    rows = []
    for s in seeds:
        rows.append(run(s, args.episodes, 0, 0))
        rows.append(run(s, args.episodes, 2, 5))
    print(f"episodes={args.episodes} seeds={seeds}")
    print("seed depth  pains  win_rate  late   first_master  beats  ms     transitions")
    for r in rows:
        print(f"{r['seed']:<4} {r['depth']:<6} {r['pains']:<6} "
              f"{r['win_rate']:<9} {str(r['late']):<6} {str(r['first_master']):<13} "
              f"{str(r['beats_random']):<6} {r['ms']:<6} {r['plan']}")
    print("\n── 汇总 ──")
    for dep in (0, 2):
        g = [r for r in rows if r["depth"] == dep]
        fm = [r["first_master"] for r in g if r["first_master"]]
        print(f"depth={dep}: pains 合计 {sum(r['pains'] for r in g)}，"
              f"平均 win_rate {statistics.mean(r['win_rate'] for r in g):.3f}，"
              f"平均 late {statistics.mean(r['late'] for r in g if r['late'] is not None):.3f}，"
              f"到精通 {fm if fm else '未达成'}，"
              f"平均 {statistics.mean(r['ms'] for r in g):.0f} ms")


if __name__ == "__main__":
    main()
