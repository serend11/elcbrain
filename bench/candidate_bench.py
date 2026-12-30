#!/usr/bin/env python3
"""E2 候选场基准（2026-11-28）—— 预注册三条验收的数字。

  (1) 打乱状态码 → 泛化消失：训练后对特征下标做随机置换（只在读出时置换），
      未见 (s,a) 的估计应回落到乐观初值、误差回到表格水平。
  (2) 对未见状态对有泛化：70/30 划分 5 次，未见但共享 token 的状态上，
      候选 MAE 对比表格（恒为乐观初值）与「训练均值常数」两个基线。
  (3) 到精通拍数：bench/dungeon_harness.run，seeds 1–5 × 400 拍 × 开/关两臂，
      报金币/局数/首金拍数的配对差。阈值（按噪声重定）：均值差 ≥ 2pp
      （占关臂均值的 2%）或 ≥ 4/5 种子不更差。

用法：python3 bench/candidate_bench.py [--beats 400] [--seeds 1,2,3,4,5]
输出：bench/results_candidate.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
sys.path.insert(0, os.path.join(ROOT, "bench"))

from mk import candidate as C           # noqa: E402
from mk import tdlearn as TDL          # noqa: E402
from mk.worlds import dungeon as DG    # noqa: E402
import dungeon_harness as H            # noqa: E402

OPT = TDL.OPTIMISTIC_INIT

# 合成域：真·dungeon 键风格（g/d/w/m 四段），真值对 token 可加
G_POOL, D_POOL = (0, 1, 2), ("11", "0-1", "-10", "01", "10", "00")
W_POOL = tuple(format(i, "04b") for i in range(16))
M_POOL = (0, 1)
ACTS = ("move:n", "move:s", "move:e", "move:w", "rest:here")


def _key(g, d, w, m) -> str:
    return f"g:{g}|d:{d}|w:{w}|m:{m}"


def _true(s: str, a: str) -> float:
    g, d, w, m = (t.split(":", 1)[1] for t in s.split("|"))
    return (0.3 * int(g) + 0.06 * w.count("1") - 0.25 * int(m)
            + (0.1 if d[0] == "1" else 0.0) + (-0.05 if a == "rest:here" else 0.0))


def _split(seed: int):
    keys = [_key(g, d, w, m) for g in G_POOL for d in D_POOL
            for w in W_POOL for m in M_POOL]
    rng = random.Random(seed)
    rng.shuffle(keys)
    cut = int(0.7 * len(keys))
    return keys[:cut], keys[cut:]


def _train(f: C.Field, train, seed: int, epochs: int = 3, noise: float = 0.05):
    rng = random.Random(seed)
    for _ in range(epochs):
        for s in train:
            for a in ACTS:
                f.td(s, a, _true(s, a) + rng.gauss(0, noise))


def _errs(f: C.Field, test):
    e, fell, n = [], 0, 0
    for s in test:
        for a in ACTS:
            v = f.value(s, a)
            e.append(abs(v - _true(s, a)))
            fell += 1 if v == OPT else 0
            n += 1
    return e, fell, n


def acceptance_generalization(dim: int = 512) -> dict:
    per, agg = [], {"cand": [], "table": [], "mean": [], "perm": [], "win": [], "fell": []}
    for split_seed in (7, 99, 2026, 11, 31):
        train, test = _split(split_seed)
        f = C.Field(dim=dim)
        _train(f, train, seed=split_seed)
        e, _, n = _errs(f, test)
        et = [abs(OPT - _true(s, a)) for s in test for a in ACTS]
        mu = sum(_true(s, a) for s in train for a in ACTS) / (len(train) * len(ACTS))
        em = [abs(mu - _true(s, a)) for s in test for a in ACTS]
        wins = sum(1 for a, b in zip(e, et) if a < b)
        f.perm = np.random.default_rng(split_seed).permutation(dim)
        ep, fell, _ = _errs(f, test)
        f.perm = None
        row = {"split": split_seed, "n_items": n,
               "mae_candidate": round(float(np.mean(e)), 4),
               "mae_table_init": round(float(np.mean(et)), 4),
               "mae_train_mean_const": round(float(np.mean(em)), 4),
               "mae_permuted": round(float(np.mean(ep)), 4),
               "fell_to_init_frac": round(fell / n, 3),
               "win_frac_vs_table": round(wins / n, 3)}
        per.append(row)
        for kk, v in (("cand", e), ("table", et), ("mean", em), ("perm", ep)):
            agg[kk].append(float(np.mean(v)))
        agg["win"].append(wins / n)
        agg["fell"].append(fell / n)
    mean = {kk: round(float(np.mean(v)), 4) for kk, v in agg.items()}
    return {"per_split": per, "mean": mean,
            "pass_1_perm": {"fell_to_init_frac": mean["fell"],
                            "ok": mean["fell"] >= 0.9 and mean["perm"] <= 1.1 * mean["table"]},
            "pass_2_gen": {"ratio_cand_vs_table": round(mean["cand"] / mean["table"], 4),
                           "ratio_cand_vs_meanconst": round(mean["cand"] / mean["mean"], 4),
                           "ok": mean["cand"] < 0.5 * mean["table"] and mean["win"] >= 0.8}}


def acceptance_mastery(beats: int, seeds, ablation: bool = False) -> dict:
    """两臂：off / on。`ablation=True` 时再加第三臂 `bias_only`：把状态特征换成
    常数 token（读出只剩「动作偏置」），用来回答「增益到底来自状态 token 泛化，
    还是只来自对动作的偏好」。"""
    calls = []
    orig = DG._cand_value
    DG._cand_value = lambda *a, **kw: (calls.append(1), orig(*a, **kw))[1]
    orig_feat = C.feature_idx
    rows, t0 = [], time.perf_counter()
    arms = ("off", "on", "bias_only") if ablation else ("off", "on")
    try:
        for sd in seeds:
            row = {"seed": sd}
            for arm in arms:
                calls.clear()
                ta = time.perf_counter()
                # 消融臂：状态特征恒为同一个 token → 候选值只随动作变
                C.feature_idx = (lambda s_key, d=C.DEFAULT_DIM, perm=None:
                                 orig_feat("g:x", d, perm)) if arm == "bias_only" else orig_feat
                # off 臂 = 旧「乐观初值」口径：候选值恒返回 OPTIMISTIC_INIT
                _saved = None
                if arm == "off":
                    _saved = DG._cand_value
                    DG._cand_value = lambda *a, **kw: DG._tdl.OPTIMISTIC_INIT
                try:
                    r = H.run(beats, sd)
                finally:
                    if _saved is not None:
                        DG._cand_value = _saved
                C.feature_idx = orig_feat
                r["cand_calls"] = len(calls)
                r["time_s"] = round(time.perf_counter() - ta, 2)
                row[arm] = r
            for m in ("gold", "runs", "first_gold_beat"):
                a, b = row["off"][m], row["on"][m]
                row[f"d_{m}"] = (None if a is None or b is None else b - a)
            rows.append(row)
    finally:
        DG._cand_value = orig

    def summ(m, lower_better=False):
        d = [r[f"d_{m}"] for r in rows if r[f"d_{m}"] is not None]
        off = [r["off"][m] for r in rows if r[f"d_{m}"] is not None]
        if not d:
            return {"n": 0, "ok": False}
        mean_d = sum(d) / len(d)
        mean_off = sum(off) / len(off)
        not_worse = sum(1 for x in d if (x <= 0 if lower_better else x >= 0))
        rel = (100.0 * mean_d / mean_off) if mean_off else None
        return {"n": len(d), "mean_off": round(mean_off, 3),
                "mean_on": round(mean_off + mean_d, 3),
                "mean_diff": round(mean_d, 3),
                "rel_pp": None if rel is None else round(rel, 2),
                "seeds_not_worse": not_worse, "of": len(d),
                "ok": (rel is not None and rel >= 2.0) or not_worse >= 4}
    s = {"gold": summ("gold"), "runs": summ("runs"),
         "first_gold_beat": summ("first_gold_beat", lower_better=True)}
    if ablation:
        s["ablation_bias_only"] = {m: round(float(np.mean(
            [r["bias_only"][m] for r in rows])), 3) for m in ("gold", "runs", "first_gold_beat")}
    return {"beats": beats, "seeds": list(seeds), "per_seed": rows, "summary": s,
            "threshold": "mean diff ≥ 2pp of off-arm mean, or ≥4/5 seeds not worse",
            "pass": {"gold": s["gold"]["ok"], "runs": s["runs"]["ok"]},
            "time_s": round(time.perf_counter() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beats", type=int, default=400)
    ap.add_argument("--seeds", default="1,2,3,4,5")
    a = ap.parse_args()
    t0 = time.perf_counter()
    out = {"protocol": {
        "date": "2026-11-28", "module": "core/mk/candidate.py",
        "switch": "无（2026-11-29 起常开）", "dim_default": C.DEFAULT_DIM,
        "feature": "状态键分词哈希：每 token 2 位，普通键 8 位、k: 前缀 10 位",
        "readout": "线性 TD（lr=0.3）× 动作，512 维 float32；活跃位过半未更新 → 乐观初值",
        "main_path": "plan.Model ≤800 边 + numpy 策略迭代（(I−γP^π)V=r^π，≤10 步）",
        "gate": "v = Q[s,a] if known else candidate_value（残差补位）",
        "gain_unit": "(1)(2) MAE；(3) 配对差，pp = 占关臂均值的百分比",
    }}
    t1 = time.perf_counter()
    out["generalization_512"] = acceptance_generalization(512)
    out["generalization_256"] = acceptance_generalization(256)["mean"]
    out["generalization_1024"] = acceptance_generalization(1024)["mean"]
    t2 = time.perf_counter()
    out["mastery"] = acceptance_mastery(a.beats, [int(x) for x in a.seeds.split(",")],
                                        ablation=True)
    # 稳健性：预注册之外再跑 seeds 6–10（同口径，只报不判）
    out["mastery_seeds_6_10"] = acceptance_mastery(a.beats, [6, 7, 8, 9, 10], ablation=True)
    # 合并 10 个种子的配对统计（预注册是 1–5；这里只报不判，防「5 个种子的运气」）
    pooled = {}
    for m, lower in (("gold", False), ("runs", False), ("first_gold_beat", True)):
        ds, offs, ons = [], [], []
        for r in out["mastery"]["per_seed"] + out["mastery_seeds_6_10"]["per_seed"]:
            if r[f"d_{m}"] is not None:
                ds.append(r[f"d_{m}"]); offs.append(r["off"][m]); ons.append(r["on"][m])
        nw = sum(1 for x in ds if (x <= 0 if lower else x >= 0))
        mo = sum(offs) / len(offs)
        pooled[m] = {"n": len(ds), "mean_off": round(mo, 3),
                     "mean_on": round(sum(ons) / len(ons), 3),
                     "mean_diff": round(sum(ds) / len(ds), 3),
                     "rel_pp": round(100.0 * sum(ds) / len(ds) / mo, 2) if mo else None,
                     "seeds_not_worse": nw}
    out["mastery_pooled_1_10"] = pooled
    out["time_s"] = {"gen": round(t2 - t1, 1), "mastery": round(time.perf_counter() - t2, 1),
                     "total": round(time.perf_counter() - t0, 1)}
    path = os.path.join(ROOT, "bench", "results_candidate.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps({"gen_512_mean": out["generalization_512"]["mean"],
                      "pass_1": out["generalization_512"]["pass_1_perm"],
                      "pass_2": out["generalization_512"]["pass_2_gen"],
                      "mastery": out["mastery"]["summary"], "time": out["time_s"]},
                     ensure_ascii=False, indent=2))
    print("→", path)


if __name__ == "__main__":
    main()
