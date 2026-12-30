#!/usr/bin/env python3
"""噪声底：同一臂跑两次，生产链路是否逐位可复现（2026-12-06）。

为什么需要：A/B 的配对前提是"两臂只差被测变量"。若同一臂跑两次结果
就不同，那配对比较测的是噪声。已知两个可疑源：
  · `mind_loop.precompute_trans_values` 的 150ms 墙钟截止；
  · `parallel.map` 的 40ms 超时。

跑法：同一臂（同 kv、同 seed）跑 N 次，比对源阶段与目标阶段指标。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "core"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_semantic_ab as B                  # noqa: E402

N = 3
SRC, TGT = "dungeon", "sokoban"


def main() -> int:
    runs = []
    for i in range(N):
        r = B._one_arm(SRC, TGT, 0, 120, 120, on=False)
        runs.append(r)
        print(f"run{i}: src runs={r['src']['runs']} wins={r['src']['wins']} "
              f"n_exp={r['src']['n_exp']} | "
              f"tgt runs={r['tgt']['runs']} wins={r['tgt']['wins']} "
              f"n_exp={r['tgt']['n_exp']} idle={r['tgt']['idle_rate']}",
              flush=True)
    same_src = all(r["src"] == runs[0]["src"] for r in runs)
    same_tgt = all(r["tgt"] == runs[0]["tgt"] for r in runs)
    print(f"源阶段逐位相同: {same_src}   目标阶段逐位相同: {same_tgt}")
    for key in sorted(runs[0]["src"]):
        vals = [r["src"].get(key) for r in runs]
        if len(set(map(repr, vals))) > 1:
            print(f"  源阶段差异字段 {key}: {vals}")
    for key in sorted(runs[0]["tgt"]):
        vals = [r["tgt"].get(key) for r in runs]
        if len(set(map(repr, vals))) > 1:
            print(f"  目标阶段差异字段 {key}: {vals}")
    return 0 if (same_src and same_tgt) else 1


if __name__ == "__main__":
    raise SystemExit(main())
