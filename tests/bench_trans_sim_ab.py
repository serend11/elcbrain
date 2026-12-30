#!/usr/bin/env python3
"""刀A 转正预注册 A/B：结构化键 + 收益信号 + 严格字段口径（2026-12-05）。

跑的是**生产链路**（`game_loop.tick` → cycle → experience → wm_transition →
mind_loop 打分 → dungeon.apply），零训练、不碰 `models/`、不联网。所有臂共享
同一批固定种子的 dungeon 局（`dungeon.seed` + `dungeon.seed_n=0`）与同一个
探索随机源（`mind.explore=seeded`），臂之间**只差 kv**。

臂：
  off        mind.trans.sim=0                 （对照；账本照写，只是读数不进打分）
  on         mind.trans.sim=1                 （处理）
  on_frozen  on，但跑到一半把 `transition.learn` 置 0 → 后半程账本冻结
             （"时间留出"的严格版：前半学、后半只读）

口径：
  · 真实后果 = `dungeon.apply` 返回的 `signal`（任务奖励 + 击杀增量 + 位移塑形，
    歇息再扣 0.01）；目标值 target = 0.5 + 0.5·tanh(signal/0.5)（与 `value()`
    的映射同构，corr 不受影响、MSE 可比）。
  · 留出 = 后一半拍。每拍的读数在**它自己的后果入账之前**取（转移在下一拍才
    结算），所以不含自污染。
  · 覆盖 = 该拍选中的动作在账本里有读数（source != none）；没读数按中性 0.5
    计入（保守口径，主指标用这个），另报"只算有读数的拍"。
  · 回报 = `apply` 的 task delta（与 `bench_decision_ab.py` 同口径）。
  · stuck 率 = 局面签名连续 ≥K 拍不变（K=3，签名口径照搬 bench_decision_ab）。

预注册判据（先写死再跑，四条合取）：
  C1 留出 corr(value, target) > 0.15                      （主臂 on）
  C2 留出 MSE ≤ 0.8 × MSE(恒 0.5)                          （主臂 on）
  C3 mean_return_per_beat(on) ≥ mean_return_per_beat(off)
  C4 stuck_rate(on) ≤ stuck_rate(off)
四条全过 → 转正（把 `mind.trans.sim` 默认改成 1）；否则保持默认 0。

运行：training/.venv311/bin/python tests/bench_trans_sim_ab.py [--beats 2000]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "core"))
sys.path.insert(0, HERE)

import bench_decision_ab as BDA       # noqa: E402  复用 _state_sig / DECIDERS

WORLD = "dungeon"
VALUE_MID = 0.5
VALUE_SCALE = 0.5

# 与 bench_decision_ab 同一套夹具；只多三处：
#   transition.learn=1  账本必须写（否则 A 通路没有数据可读）
#   mind.transition=0   关掉 transition 的**提案**（predict/plan），只留相似度
#                       读侧 —— 臂之间唯一的差别必须是 mind.trans.sim
#   dungeon.noop.cost   歇息偏置的世界侧修法（no-op 不吃位移塑形，改付一步
#                       进度的机会成本）。**所有臂共享**，臂间仍只差
#                       mind.trans.sim；不设则逐位同旧口径。
COMMON_KV = dict(BDA.COMMON_KV)
COMMON_KV.update({"transition.learn": "1", "mind.transition": "0",
                  "mind.plan": "1", "mind.plan.coach": "1",
                  "mind.efe.beta": "0", "mind.w.beta": "0",
                  "dungeon.noop.cost": "0.09"})

ARMS = {
    "off": {"mind.trans.sim": "0"},
    "on": {"mind.trans.sim": "1"},
    "on_frozen": {"mind.trans.sim": "1"},
}
ORDER = ("off", "on", "on_frozen")

# ── 预注册判据（改这里等于改判据，必须在跑之前定）────────────────
PREREG = {
    "c1_holdout_corr_min": 0.15,
    "c2_mse_ratio_max": 0.80,      # MSE(on) / MSE(恒0.5) 上限
    "c3_return_not_down": True,
    "c4_stuck_not_up": True,
    "primary_arm": "on",
    "baseline_arm": "off",
    "note": "四条合取；全过才把 mind.trans.sim 默认改成 1。",
}


def _target(signal: float) -> float:
    return VALUE_MID + 0.5 * math.tanh(float(signal) / VALUE_SCALE)


def _corr(xs: list, ys: list) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs)
    sy = sum((y - my) ** 2 for y in ys)
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return round(cov / math.sqrt(sx * sy), 6)


def run_arm(name: str, *, beats: int, seed: int, stuck_k: int = 3) -> dict:
    """跑一臂 beats 拍（生产链路），返回决策指标 + 留出读数。"""
    from mk.kernel import MiniKernel
    from mk import game_loop as GL
    from mk import mind_loop as ML
    from mk import transition as TR
    from mk.worlds import dungeon as W

    cap = {"tval": {}, "ml": {}, "r": {}}
    _pre, _dec, _app = (ML.precompute_trans_values, ML.decide, W.apply)

    def pre(k, world, sig, stage, affs, **kw):
        out = _pre(k, world, sig, stage, affs, **kw)
        cap["tval"] = dict(out)
        return out

    def dec(*a, **kw):
        out = _dec(*a, **kw)
        cap["ml"] = dict(out)
        return out

    def app(k, aid, **kw):
        r = _app(k, aid, **kw)
        cap["r"] = dict(r or {})
        return r

    ML.precompute_trans_values, ML.decide, W.apply = pre, dec, app
    k = MiniKernel(":memory:")
    try:
        for kk, vv in COMMON_KV.items():
            k.kv_set(kk, vv)
        for kk, vv in ARMS[name].items():
            k.kv_set(kk, vv)
        k.kv_set("dungeon.seed", str(seed))
        k.kv_set("dungeon.seed_n", "0")

        half = int(beats) // 2
        decider_n = {d: 0 for d in BDA.DECIDERS}
        total = 0.0
        runs = wins = stuck_beats = nochange = errors = 0
        acts: list[str] = []
        pairs: list[dict] = []          # 每拍一条读数记录
        n = 0
        t0 = time.perf_counter()
        for step in range(int(beats)):
            if name == "on_frozen" and step == half:
                k.kv_set("transition.learn", "0")     # 后半程账本冻结
            before = BDA._state_sig(W._load(k) or {})
            cap["tval"], cap["ml"], cap["r"] = {}, {}, {}
            try:
                out = GL.tick(k, WORLD)
            except Exception:                              # noqa: BLE001
                errors += 1
                n += 1
                continue
            n += 1
            act = str(out.get("act") or cap["ml"].get("act") or "")
            acts.append(act)
            r = cap["r"]
            dec = str(cap["ml"].get("decider") or "none")
            decider_n[dec if dec in decider_n else "none"] += 1
            if r.get("ok") or r.get("delta") is not None:
                total += float(r.get("delta") or 0.0)
            if r.get("run_done"):
                runs += 1
                if r.get("won"):
                    wins += 1
            after = BDA._state_sig(W._load(k) or {})
            nochange = nochange + 1 if after == before else 0
            if nochange >= int(stuck_k):
                stuck_beats += 1
            sig = r.get("signal")
            pairs.append({
                "step": step,
                "act": act,
                "value": cap["tval"].get(act),
                "signal": (float(sig) if isinstance(sig, (int, float))
                           else None),
                "holdout": step >= half,
            })
        ms = (time.perf_counter() - t0) * 1000.0
        final = W._load(k) or {}
        cells = TR.cells(k)
        return {
            "arm": name, "kv": dict(ARMS[name]), "beats": n,
            "total_return": round(total, 4),
            "mean_return_per_beat": round(total / max(1, n), 6),
            "gold": int(final.get("gold") or 0),
            "kills": int(final.get("kills") or 0),
            "runs": runs, "wins": wins,
            "win_rate": round(wins / runs, 4) if runs else 0.0,
            "stuck_k": int(stuck_k), "stuck_beats": stuck_beats,
            "stuck_rate": round(stuck_beats / max(1, n), 4),
            "decider_counts": dict(decider_n),
            "decider_dist": {d: round(decider_n[d] / max(1, n), 4)
                             for d in BDA.DECIDERS},
            "errors": errors,
            "ledger_cells": len(cells),
            "ledger_cells_with_sim_key": sum(1 for c in cells if c["sim_key"]),
            "ledger_cells_with_signal": sum(1 for c in cells
                                            if c["signal_n"] > 0),
            "ms": round(ms, 1), "ms_per_beat": round(ms / max(1, n), 3),
            "_acts": acts, "_pairs": pairs,
        }
    finally:
        ML.precompute_trans_values, ML.decide, W.apply = _pre, _dec, _app
        k.close()


def holdout_metrics(pairs: list, *, half_from: int) -> dict:
    """留出段（step >= half_from）的 corr / MSE / 覆盖。"""
    hold = [p for p in pairs if p["holdout"]]
    used = [p for p in hold if p["signal"] is not None]
    vals = [VALUE_MID if p["value"] is None else float(p["value"])
            for p in used]
    tgts = [_target(p["signal"]) for p in used]
    raw = [float(p["signal"]) for p in used]
    cov_vals = [float(p["value"]) for p in used if p["value"] is not None]
    cov_tgts = [_target(p["signal"]) for p in used if p["value"] is not None]
    mse = (sum((v - t) ** 2 for v, t in zip(vals, tgts)) / len(used)
           if used else 0.0)
    mse_base = (sum((VALUE_MID - t) ** 2 for t in tgts) / len(used)
                if used else 0.0)
    return {
        "holdout_beats": len(hold),
        "holdout_used": len(used),
        "coverage": round(len(cov_vals) / len(used), 4) if used else 0.0,
        "corr": _corr(vals, tgts),
        "corr_covered_only": _corr(cov_vals, cov_tgts),
        "corr_vs_raw_signal": _corr(vals, raw),
        "mse": round(mse, 6),
        "mse_const_half": round(mse_base, 6),
        "mse_ratio": round(mse / mse_base, 4) if mse_base > 0 else None,
        "value_mean": round(sum(vals) / len(vals), 6) if vals else None,
        "target_mean": round(sum(tgts) / len(tgts), 6) if tgts else None,
    }


def _act_diff_rate(a: list, b: list) -> float:
    n = min(len(a), len(b))
    if not n:
        return 0.0
    return round(sum(1 for i in range(n) if a[i] != b[i]) / n, 4)


def judge(res: dict) -> dict:
    on, off = res["arms"]["on"], res["arms"]["off"]
    h = res["holdout"]["on"]
    c1 = h["corr"] > PREREG["c1_holdout_corr_min"]
    ratio = h["mse_ratio"]
    c2 = ratio is not None and ratio <= PREREG["c2_mse_ratio_max"]
    c3 = on["mean_return_per_beat"] >= off["mean_return_per_beat"]
    c4 = on["stuck_rate"] <= off["stuck_rate"]
    ok = bool(c1 and c2 and c3 and c4)
    return {
        "prereg": dict(PREREG),
        "c1_holdout_corr": {"value": h["corr"], "need_gt":
                            PREREG["c1_holdout_corr_min"], "pass": bool(c1)},
        "c2_mse_vs_const_half": {"value": ratio, "need_le":
                                 PREREG["c2_mse_ratio_max"], "pass": bool(c2)},
        "c3_return_not_down": {
            "on": on["mean_return_per_beat"], "off": off["mean_return_per_beat"],
            "pass": bool(c3)},
        "c4_stuck_not_up": {"on": on["stuck_rate"], "off": off["stuck_rate"],
                            "pass": bool(c4)},
        "verdict": "PROMOTE" if ok else "KEEP_OFF",
        "decision": ("过预注册判据 → 把 kv `mind.trans.sim` 默认改成 1"
                     if ok else
                     "未过预注册判据 → `mind.trans.sim` 保持默认 0"),
    }


def run_ab(*, beats: int = 2000, seed: int = 20261205,
           stuck_k: int = 3) -> dict:
    arms = {}
    for name in ORDER:
        arms[name] = run_arm(name, beats=beats, seed=seed, stuck_k=stuck_k)
    half = int(beats) // 2
    holdout = {name: holdout_metrics(arms[name]["_pairs"], half_from=half)
               for name in ORDER}
    acts = {name: arms[name]["_acts"] for name in ORDER}
    for name in ORDER:
        arms[name].pop("_pairs", None)
        arms[name].pop("_acts", None)
    res = {
        "schema": "trans_sim_ab/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "world": WORLD, "beats": int(beats), "seed": int(seed),
        "stuck_k": int(stuck_k),
        "path": "game_loop.tick → cycle → experience → wm_transition → mind_loop",
        "common_kv": dict(COMMON_KV),
        "arms": arms, "order": list(ORDER),
        "holdout": holdout,
        "act_diff_rate_on_vs_off": _act_diff_rate(acts["on"], acts["off"]),
        "act_diff_rate_on_vs_frozen": _act_diff_rate(acts["on"],
                                                    acts["on_frozen"]),
        "rest_rate": {name: round(
            sum(1 for a in acts[name] if a.startswith("rest")) /
            max(1, len(acts[name])), 4) for name in ORDER},
    }
    res["judge"] = judge(res)
    return res


def _fmt(res: dict) -> str:
    head = (f"{'臂':<11}{'拍数':>6}{'回报/拍':>11}{'总回报':>10}{'金':>5}"
            f"{'局':>5}{'胜':>5}{'stuck率':>9}{'歇息率':>8}{'cells':>7}"
            f"{'sig':>6}{'ms/拍':>8}")
    lines = [head, "-" * len(head)]
    for name in res["order"]:
        r = res["arms"][name]
        lines.append(
            f"{name:<11}{r['beats']:>6}{r['mean_return_per_beat']:>11.5f}"
            f"{r['total_return']:>10.3f}{r['gold']:>5}{r['runs']:>5}"
            f"{r['wins']:>5}{r['stuck_rate']:>9.4f}"
            f"{res['rest_rate'][name]:>8.4f}{r['ledger_cells']:>7}"
            f"{r['ledger_cells_with_signal']:>6}{r['ms_per_beat']:>8.2f}")
    lines.append("")
    lines.append(f"{'臂':<11}{'覆盖':>8}{'corr':>9}{'corr(有读数)':>13}"
                 f"{'MSE':>10}{'MSE(恒0.5)':>12}{'比值':>8}")
    for name in res["order"]:
        h = res["holdout"][name]
        lines.append(
            f"{name:<11}{h['coverage']:>8.4f}{h['corr']:>9.4f}"
            f"{h['corr_covered_only']:>13.4f}{h['mse']:>10.6f}"
            f"{h['mse_const_half']:>12.6f}{str(h['mse_ratio']):>8}")
    return "\n".join(lines)


def main() -> int:
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)

    ap = argparse.ArgumentParser()
    ap.add_argument("--beats", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--stuck-k", type=int, default=3)
    ap.add_argument("--out", type=str,
                    default=os.path.join(ROOT, "training", "trace", "analysis",
                                         "decision_ab", "trans_sim_ab.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    res = run_ab(beats=args.beats, seed=args.seed, stuck_k=args.stuck_k)
    res["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # 上一轮的结果**不覆盖**：整份挪进 history（判据/臂/拍数/种子口径都没变，
    # 变的只有代码；历史留着才能对照"这一刀到底改了什么"）。
    prev = None
    if os.path.exists(args.out):
        try:
            with open(args.out, encoding="utf-8") as f:
                prev = json.load(f)
        except Exception:                                   # noqa: BLE001
            prev = None
    if isinstance(prev, dict):
        hist = prev.get("history")
        hist = list(hist) if isinstance(hist, list) else []
        hist.append({kk: vv for kk, vv in prev.items() if kk != "history"})
        res["history"] = hist
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=False)

    print(f"刀A 转正 A/B · world={WORLD} beats={args.beats} seed={args.seed} "
          f"· 耗时 {res['wall_ms'] / 1000.0:.1f}s")
    print(_fmt(res))
    print(f"\n动作差异率 on vs off = {res['act_diff_rate_on_vs_off']}")
    j = res["judge"]
    print("\n── 预注册判据 ──")
    print(f"C1 留出 corr > {j['c1_holdout_corr']['need_gt']}："
          f"{j['c1_holdout_corr']['value']} → "
          f"{'PASS' if j['c1_holdout_corr']['pass'] else 'FAIL'}")
    print(f"C2 MSE ≤ {j['c2_mse_vs_const_half']['need_le']}×恒0.5："
          f"{j['c2_mse_vs_const_half']['value']} → "
          f"{'PASS' if j['c2_mse_vs_const_half']['pass'] else 'FAIL'}")
    print(f"C3 回报/拍不降：on {j['c3_return_not_down']['on']} vs off "
          f"{j['c3_return_not_down']['off']} → "
          f"{'PASS' if j['c3_return_not_down']['pass'] else 'FAIL'}")
    print(f"C4 stuck 不升：on {j['c4_stuck_not_up']['on']} vs off "
          f"{j['c4_stuck_not_up']['off']} → "
          f"{'PASS' if j['c4_stuck_not_up']['pass'] else 'FAIL'}")
    print(f"\n判决：{j['verdict']} —— {j['decision']}")
    print(f"JSON → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
