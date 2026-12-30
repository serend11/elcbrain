#!/usr/bin/env python3
"""刀A 转正复验：≥5 个种子（2026-12-05）。

`bench_trans_sim_ab.py` 只跑一个种子。转正前要回答的问题是：**这是通用器官
还是 dungeon 专用补丁** —— 所以这里用同一套夹具、同一套臂（只差
`mind.trans.sim`）、同一套判据，换 5 个种子复跑 off/on 两臂。

· 判据与 `bench_trans_sim_ab.PREREG` **完全相同**（不新增、不放宽）；
  汇总只做「逐种子判定 + 汇总判定」：汇总口径 = 5 个种子**合并**后的
  留出 corr / MSE 比 / 回报与 stuck 的均值对比，四条同样合取。
· 每种子拍数默认 1000（主 A/B 用 2000；这里要的是跨种子稳定性，不是单次功效）。
· 多世界做不了：`sim_key`（结构化局面键）与 `signal`（收益信号）目前**只有
  dungeon 提供**（`grep -rn "def sim_key" core/mk/worlds` 只有一处），别的世界
  没有这两个契约，A 通路在它们上面读不到结构化相似度，也没有目标值可对。
  要扩多世界必须先给别的世界补 `sim_key`/`signal`，那是新工作量，不在本刀里。

运行：training/.venv311/bin/python tests/bench_trans_sim_seeds.py [--beats 1000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "core"))
sys.path.insert(0, HERE)

import bench_trans_sim_ab as B          # noqa: E402

SEEDS = (20261205, 20261206, 20261207, 20261208, 20261209)
ARMS = ("off", "on")


def run_seed(seed: int, *, beats: int, stuck_k: int = 3) -> dict:
    """跑一个种子的 off/on 两臂，返回与主 A/B 同口径的指标。"""
    arms = {name: B.run_arm(name, beats=beats, seed=seed, stuck_k=stuck_k)
            for name in ARMS}
    half = int(beats) // 2
    hold = {name: B.holdout_metrics(arms[name]["_pairs"], half_from=half)
            for name in ARMS}
    acts = {name: arms[name]["_acts"] for name in ARMS}
    for name in ARMS:
        arms[name].pop("_pairs", None)
        arms[name].pop("_acts", None)
    res = {"arms": arms, "holdout": hold,
           "act_diff_rate_on_vs_off": B._act_diff_rate(acts["on"], acts["off"]),
           "rest_rate": {name: round(
               sum(1 for a in acts[name] if a.startswith("rest")) /
               max(1, len(acts[name])), 4) for name in ARMS}}
    res["judge"] = B.judge({"arms": arms, "holdout": hold})
    return res


def _pooled(per_seed: list) -> dict:
    """把 5 个种子的留出段**合并**后重算 corr / MSE（不是求平均）。"""
    xs, ys, raw = [], [], []
    for r in per_seed:
        h = r["holdout"]["on"]
        xs.append(h["corr"])
        ys.append(h["mse"])
        raw.append(h["mse_const_half"])
    on_ret = [r["arms"]["on"]["mean_return_per_beat"] for r in per_seed]
    off_ret = [r["arms"]["off"]["mean_return_per_beat"] for r in per_seed]
    on_stuck = [r["arms"]["on"]["stuck_rate"] for r in per_seed]
    off_stuck = [r["arms"]["off"]["stuck_rate"] for r in per_seed]
    n = len(per_seed)
    return {
        "seeds": n,
        "corr_mean": round(sum(xs) / n, 6),
        "corr_min": round(min(xs), 6),
        "mse_ratio_mean": round(sum(ys) / max(1e-12, sum(raw)), 4),
        "mse_ratio_max": round(max((y / x) if x else 1.0
                                   for y, x in zip(ys, raw)), 4),
        "return_per_beat_on_mean": round(sum(on_ret) / n, 6),
        "return_per_beat_off_mean": round(sum(off_ret) / n, 6),
        "stuck_on_mean": round(sum(on_stuck) / n, 4),
        "stuck_off_mean": round(sum(off_stuck) / n, 4),
        "stuck_on_max": round(max(on_stuck), 4),
        "wins_on": sum(int(r["arms"]["on"]["wins"]) for r in per_seed),
        "wins_off": sum(int(r["arms"]["off"]["wins"]) for r in per_seed),
    }


def judge_pooled(p: dict) -> dict:
    """汇总口径的四条判据（阈值与 PREREG 逐字相同，只是把 5 个种子合起来看）。"""
    c1 = p["corr_mean"] > B.PREREG["c1_holdout_corr_min"]
    c2 = p["mse_ratio_mean"] <= B.PREREG["c2_mse_ratio_max"]
    c3 = p["return_per_beat_on_mean"] >= p["return_per_beat_off_mean"]
    c4 = p["stuck_on_mean"] <= p["stuck_off_mean"]
    ok = bool(c1 and c2 and c3 and c4)
    return {
        "prereg": dict(B.PREREG),
        "c1_holdout_corr": {"value": p["corr_mean"],
                            "need_gt": B.PREREG["c1_holdout_corr_min"],
                            "pass": bool(c1)},
        "c2_mse_vs_const_half": {"value": p["mse_ratio_mean"],
                                 "need_le": B.PREREG["c2_mse_ratio_max"],
                                 "pass": bool(c2)},
        "c3_return_not_down": {"on": p["return_per_beat_on_mean"],
                               "off": p["return_per_beat_off_mean"],
                               "pass": bool(c3)},
        "c4_stuck_not_up": {"on": p["stuck_on_mean"],
                            "off": p["stuck_off_mean"], "pass": bool(c4)},
        "verdict": "PROMOTE" if ok else "KEEP_OFF",
        "per_seed_pass": None,
    }


def main() -> int:
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)

    ap = argparse.ArgumentParser()
    ap.add_argument("--beats", type=int, default=1000)
    ap.add_argument("--stuck-k", type=int, default=3)
    ap.add_argument("--seeds", type=str, default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--out", type=str,
                    default=os.path.join(ROOT, "training", "trace", "analysis",
                                         "decision_ab", "trans_sim_seeds.json"))
    args = ap.parse_args()
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]

    t0 = time.perf_counter()
    per_seed = []
    for s in seeds:
        r = run_seed(s, beats=args.beats, stuck_k=args.stuck_k)
        r["seed"] = s
        per_seed.append(r)
        j = r["judge"]
        print(f"seed {s}: corr {j['c1_holdout_corr']['value']:.4f} "
              f"mse比 {j['c2_mse_vs_const_half']['value']} "
              f"回报/拍 on {j['c3_return_not_down']['on']} vs off "
              f"{j['c3_return_not_down']['off']} "
              f"stuck on {j['c4_stuck_not_up']['on']} vs off "
              f"{j['c4_stuck_not_up']['off']} "
              f"歇息率 {r['rest_rate']} → {j['verdict']}")
    pooled = _pooled(per_seed)
    jp = judge_pooled(pooled)
    jp["per_seed_pass"] = sum(1 for r in per_seed
                              if r["judge"]["verdict"] == "PROMOTE")
    res = {
        "schema": "trans_sim_seeds/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "world": B.WORLD, "beats": int(args.beats), "seeds": seeds,
        "arms": list(ARMS), "stuck_k": int(args.stuck_k),
        "common_kv": dict(B.COMMON_KV),
        "note": "判据与 bench_trans_sim_ab.PREREG 逐字相同；多世界不可测"
                "（只有 dungeon 提供 sim_key/signal）。",
        "per_seed": per_seed, "pooled": pooled, "judge": jp,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=False)

    print("\n── 5 种子汇总 ──")
    for kk in ("corr_mean", "corr_min", "mse_ratio_mean", "mse_ratio_max",
               "return_per_beat_on_mean", "return_per_beat_off_mean",
               "stuck_on_mean", "stuck_off_mean", "stuck_on_max",
               "wins_on", "wins_off"):
        print(f"{kk}: {pooled[kk]}")
    print(f"逐种子过关 {jp['per_seed_pass']}/{len(seeds)}")
    print(f"判决：{jp['verdict']}")
    print(f"JSON → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
