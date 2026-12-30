#!/usr/bin/env python3
"""P4 门禁：S（自我模型）在真实 dungeon 转移上的零样本 AUC。

判据：AUC(p_success, 实际 success) ≥ 0.60，且正负样本各 ≥ 20。

重要口径：S 的 `conf` 头**不吃动作**（`conf = self.conf(hh)`，hh 只含
z/persp/avail），所以这是**状态级**成功概率，不是动作级。
它可用于“这一步要不要小心”，不能用于“几个 affordance 里选哪个”。
动作级门控需要新的 action-conditioned 头（另训），不在本基准范围内。

success 的定义与 S 训练一致：reward > 0（dungeon 用 apply 的 delta）。
运行：python3 tests/bench_s_self.py [--samples 512] [--seed 20261203]
退出码：0 = 过门；1 = 不过；2 = 缺模型。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                    # noqa: E402
from mk.worlds import dungeon                       # noqa: E402
from mk import s_adapter as SA                      # noqa: E402

AUC_MIN = 0.60
MIN_CLASS = 20


def _auc(score: np.ndarray, truth: np.ndarray) -> float | None:
    n1 = int((truth > 0.5).sum())
    n0 = len(truth) - n1
    if not n1 or not n0:
        return None
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[truth > 0.5].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _ece(prob: np.ndarray, truth: np.ndarray, bins: int = 10) -> float:
    conf = np.maximum(prob, 1.0 - prob)
    pred = (prob >= 0.5).astype(np.float32)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = (conf >= lo) & (conf < hi if b < bins - 1 else conf <= hi)
        n = int(sel.sum())
        if n:
            total += (n / len(prob)) * abs(float((pred[sel] == truth[sel]).mean())
                                           - float(conf[sel].mean()))
    return total


def _pick_action(k, rng, goal_bias: float) -> str:
    if goal_bias > 0 and rng.random() < goal_bias:
        try:
            plan = dungeon._plan(k, budget=600)
        except Exception:
            plan = None
        if plan and plan.get("aid"):
            return str(plan["aid"])
    affs = dungeon.affordances(k) or []
    cand = [a["id"] for a in affs
            if a.get("id") not in ("rest:here", "rest:spawn")]
    return rng.choice(cand or [a["id"] for a in affs] or ["rest:here"])


def collect(k, rt, samples: int, seed: int, goal_bias: float = 0.5,
            max_steps: int = 20000) -> dict:
    rng = random.Random(seed)
    k.kv_set("dungeon.seed", str(seed))
    k.kv_set("dungeon.seed_n", "0")
    if not dungeon._load(k):
        dungeon._save(k, dungeon._new_state(k))

    prob, truth, actions, verbs = [], [], [], []
    steps = skipped = 0
    while len(prob) < samples and steps < max_steps:
        steps += 1
        st = dungeon._load(k)
        if not st:
            dungeon._save(k, dungeon._new_state(k))
            continue
        aid = _pick_action(k, rng, goal_bias)
        sem = dungeon.semantics(aid)
        affs = dungeon.affordances(k)
        enc = SA.encode(st, sem, aid, affs)
        got = rt.predict(enc)
        if got is None:
            skipped += 1
            continue
        r = dungeon.apply(k, aid)
        if not r.get("ok"):
            skipped += 1
            continue
        prob.append(float(got["p_success"]))
        truth.append(1.0 if float(r.get("delta") or 0.0) > 0 else 0.0)
        actions.append(str(aid).split(":")[0])
        verbs.append(enc["verb"])
    p = np.array(prob, dtype=np.float64)
    y = np.array(truth, dtype=np.float64)
    auc = _auc(p, y)
    pos = int(y.sum())
    neg = len(y) - pos
    by_action = {}
    for a in sorted(set(actions)):
        sel = np.array([x == a for x in actions])
        if sel.sum() >= 10 and 0 < y[sel].sum() < sel.sum():
            by_action[a] = {"n": int(sel.sum()), "success": round(float(y[sel].mean()), 3),
                            "auc": round(float(_auc(p[sel], y[sel]) or 0.0), 3)}
    powered = pos >= MIN_CLASS and neg >= MIN_CLASS
    ok = bool(auc is not None and auc >= AUC_MIN and powered)
    return {
        "n": len(p), "pos": pos, "neg": neg, "base_rate": round(float(y.mean()), 4),
        "auc": round(float(auc or 0.0), 4), "ece": round(float(_ece(p, y)), 4),
        "mean_p": round(float(p.mean()), 4), "powered": powered,
        "by_action": by_action, "skipped": skipped, "steps": steps,
        "ok": ok, "degraded": not ok,
        "threshold": {"auc": AUC_MIN, "min_class": MIN_CLASS},
        "model": "models/legacy/trace_s.onnx",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    rt = SA.SRuntime()
    if not rt.available():
        print("SKIP | models/legacy/trace_s.onnx 或 onnxruntime 缺失")
        return 2

    k = MiniKernel(":memory:")
    m = collect(k, rt, args.samples, args.seed)
    out = os.path.join(ROOT, "models", "legacy", "trace_s_eval.json")
    try:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
    except OSError:
        pass

    print("=" * 60)
    print(f"S 零样本 AUC | n={m['n']} 正={m['pos']} 负={m['neg']} "
          f"基率={m['base_rate']} mean_p={m['mean_p']}")
    print(f"AUC = {m['auc']:.4f}（门 ≥ {AUC_MIN}）  ECE = {m['ece']:.4f}  "
          f"powered={m['powered']}")
    print(f"按动作：{m['by_action']}")
    print(f"VERDICT = {'PASS（状态级信号可用；动作级门控需新头）' if m['ok'] else 'FAIL（S 不接）'}")
    print("=" * 60)
    return 0 if m["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
