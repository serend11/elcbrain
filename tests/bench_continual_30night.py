#!/usr/bin/env python3
"""L4 持续学习：N 夜跨夜对比（先 3 夜试点，试点门过后再烧 30 夜）。

方案 §4.2/§4.4 的夹具。每夜三件事：

  1. 白天：**未见世界 farm** 跑 `--day` 拍。`game_loop._shadow_settle` 与
     `dungeon` 共用同一条影子账本通路（source='w'，带 sem 列）；
  2. 夜班：`deep_consolidate.run` 按世界分桶拟合读出（farm 自己的桶）；
  3. 快照：在**另一个 kernel**（不进夜训）上采集留出转移，比较夜班前后
     反事实 lift / cos / top1。

口径（与 bench_trace_shadow_multi / bench_night_effect 同源）
------------------------------------------------------------
  next(a) = encode_slots(prev_slots, world, sem=a, out="next")   W 的动作条件化 next
  z2      = encode_slots(next_slots, world, out="z")             真实下一状态
  读出    = next + next @ W_farm（`latent_readout.deep_readout(k, "farm")`）
  lift    = mean[cos(next(true), z2) − cos(next(其他动作), z2)]（只配不同动作）
  top1    = 留出批内检索 argmax 命中率

判据：
  · 试点门（§4.4）：3 夜后 lift 上升 ≥ +0.005 → 才继续 30 夜；
  · L4 (c)（§4.2）：至少 1 个未见世界 lift 上升 > 0.02。
  本脚本只测未见世界；(a)(b) 的 17 世界不遗忘另由 bench_trace_shadow_multi 跑。

运行：
  training/.venv311/bin/python tests/bench_continual_30night.py --nights 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# 世界生成依赖 dict/set 顺序（实体 canon）。PYTHONHASHSEED 必须在任何世界
# 模块导入前固定，否则同一 seed 在不同进程里会出现不同局面。
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import numpy as np                                          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                             # noqa: E402
from mk.worlds import farm                                    # noqa: E402
from mk import deep_consolidate as dc                         # noqa: E402
from mk import latent_readout as LR                           # noqa: E402
from mk import shadow as SH                                   # noqa: E402
from mk import trace_adapter as TA                            # noqa: E402
from mk import game_loop as GL                                # noqa: E402
from mk.predictor import OnnxPredictor                        # noqa: E402

WORLD = "farm"
ACTIONS = ("sow:field", "tend:field", "reap:field", "rest:shade")
DOC = "continual/v1"
PILOT_NIGHTS = 3
PILOT_MIN_RISE = 0.005          # §4.4 试点门：哪怕 +0.005
L4C_MIN_RISE = 0.02             # §4.2 (c)
DEFAULT_OUT = os.path.join(ROOT, "training", "trace", "analysis",
                           "continual", "continual_30night.json")


def _new_kernel(seed: int) -> MiniKernel:
    k = MiniKernel(":memory:")
    k.kv_set("farm.seed", str(seed))
    # 2026-12-05：farm 现在有 _new_state(seed)；用它生成可复现但**随 seed 变**的
    # 初始局面，多轨迹复验才不会重复同一条 farm 轨迹（T7）。
    farm._save(k, farm._new_state(k, seed))
    return k


def _pick(rng) -> str:
    return str(ACTIONS[int(rng.integers(0, len(ACTIONS)))])


def _apply_ok(k, aid: str) -> tuple[str, dict, dict, dict]:
    """执行一拍；非法动作退化为 rest（保证每拍都有真实转移）。"""
    st0 = farm._load(k)
    r = farm.apply(k, aid)
    if not r.get("ok"):
        aid = "rest:shade"
        r = farm.apply(k, aid)
    st1 = farm._load(k)
    return aid, st0, st1, r


def run_day(k, seed: int, steps: int) -> dict:
    """真实一天：apply + 通用影子钩子（与 dungeon 同一条账本）。"""
    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(steps):
        aid = _pick(rng)
        aid, st0, st1, r = _apply_ok(k, aid)
        if not r.get("ok"):
            continue
        ok += 1
        GL._shadow_settle(k, WORLD, farm, st0, st1, aid, r)
    row = k.db.execute(
        "SELECT count(*) n, sum(source='w') w FROM shadow_prediction "
        "WHERE world=?", (WORLD,)).fetchone()
    return {"steps": steps, "applied_ok": ok,
            "shadow_rows": int(row["n"] or 0),
            "shadow_rows_w": int(row["w"] or 0)}


def collect_holdout(seed: int, n: int, max_steps: int = 4000) -> dict:
    """留出转移（独立 kernel）：prev 槽位 + 真实动作 + 下一状态的 z。"""
    k = _new_kernel(seed)
    rng = np.random.default_rng(seed)
    prev_s, aids, z2s = [], [], []
    steps = 0
    while len(prev_s) < n and steps < max_steps:
        steps += 1
        st0 = farm._load(k)
        pred = SH.predict_world(k, WORLD, st0, "rest:shade",
                                sem=farm.semantics("rest:shade"))
        if pred is None or getattr(pred, "degraded", False):
            continue
        prev = list((pred.payload or {}).get("slots_in") or [])
        if not prev:
            continue
        aid = _pick(rng)
        aid, _st0, st1, r = _apply_ok(k, aid)
        if not r.get("ok"):
            continue
        enc2 = TA.encode(st1, "", world=WORLD)
        nxt = TA.decode_slots(enc2["s"], enc2["m"])   # 与 sparse 同口径
        if not nxt:
            continue
        z2 = TA.encode_slots(nxt, world=WORLD, out="z")
        if z2 is None:
            continue
        prev_s.append(prev)
        aids.append(aid)
        z2s.append(z2[0])
    k.close()
    return {"prev": prev_s, "aid": aids, "z2": np.stack(z2s),
            "steps": steps}


def _next_of(prev_slots: list, aid: str) -> np.ndarray | None:
    z = TA.encode_slots(prev_slots, world=WORLD, sem=farm.semantics(aid),
                        out="next")
    return None if z is None else z[0]


def _correct(x: np.ndarray, W: np.ndarray | None) -> np.ndarray:
    return x if W is None else (x + x @ W).astype(np.float32)


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = (a * b).sum(1)
    den = np.maximum(np.linalg.norm(a, axis=1) *
                     np.linalg.norm(b, axis=1), 1e-8)
    return num / den


def evaluate(ho: dict, W: np.ndarray | None = None) -> dict:
    """留出：反事实 lift / cos / top1；W=None 即夜班前。"""
    z2 = np.asarray(ho["z2"], dtype=np.float32)
    base, perm = [], []
    for slots, aid in zip(ho["prev"], ho["aid"]):
        b = _next_of(slots, aid)
        ps = [_next_of(slots, a) for a in ACTIONS if a != aid]
        base.append(b)
        perm.append([p for p in ps if p is not None])
    base = np.stack(base)
    c_base = _cos(_correct(base, W), z2)
    # 逐样本对其他三个动作取均值（动作无条件化，口径同 margin）
    perm_cos = []
    for i, ps in enumerate(perm):
        if not ps:
            perm_cos.append(np.nan)
            continue
        cc = _cos(_correct(np.stack(ps), W), z2[i:i + 1])
        perm_cos.append(float(cc.mean()))
    perm_cos = np.asarray(perm_cos, dtype=np.float32)
    diff = c_base - perm_cos
    ok = np.isfinite(diff)
    # 批内检索 top1（与 bench_night_effect 同口径）
    pred = _correct(base, W)
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-8)
    tn = z2 / np.maximum(np.linalg.norm(z2, axis=1, keepdims=True), 1e-8)
    sim = pn @ tn.T
    top1 = float((sim.argmax(1) == np.arange(len(pred))).mean())
    cos = float(c_base.mean())
    return {"n": int(ok.sum()), "cos": round(cos, 4),
            "top1": round(top1, 4),
            "cf_lift": round(float(diff[ok].mean()) if ok.any() else 0.0, 4),
            "cf_win": round(float((diff[ok] > 0).mean()) if ok.any() else 0.0, 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", type=int, default=PILOT_NIGHTS)
    ap.add_argument("--day", type=int, default=500, help="每夜白天拍数")
    ap.add_argument("--holdout", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    if not OnnxPredictor().available():
        print("SKIP | onnxruntime 或模型缺失")
        return 2

    t_all = time.perf_counter()
    k = _new_kernel(args.seed)
    # 固定考卷：30 夜里用同一批留出转移，趋势才可比（独立 kernel，不进夜训）。
    ho = collect_holdout(int(args.seed) + 10_000, args.holdout)
    if len(ho["prev"]) < 8:
        print(f"SKIP | 留出样本太少（{len(ho['prev'])}）")
        return 2
    nights = []
    for night in range(1, max(1, int(args.nights)) + 1):
        seed_n = int(args.seed) + night
        day = run_day(k, seed_n, args.day)
        # 每夜推进一个 UTC 日：deep_consolidate 的幂等键是「今天已跑过」，
        # 同一天连跑三夜会被 already_consolidated_today 静默跳过（2026-12-05
        # 试点首跑踩到：夜 2/3 的夜班 v=None）。
        night_out = dc.run(k, max_items=dc.MAX_ITEMS,
                           now_ts=time.time() + (night - 1) * 86_400)
        rec = night_out.get("per_world", {}).get(WORLD, {})
        W, ver = LR.deep_readout(k, WORLD)
        before = evaluate(ho, None)
        after = evaluate(ho, W)
        rise = round(after["cf_lift"] - before["cf_lift"], 4)
        snap = {
            "night": night,
            "seed": seed_n,
            "day": day,
            "night_run": {x: night_out.get(x) for x in
                          ("ok", "skipped", "version", "nights", "n",
                           "rolled_back", "drop", "anchor_before",
                           "anchor_after", "n_worlds", "sec")},
            "world_bucket": rec,
            "readout": {"active_version": ver,
                        "W_frob": None if W is None else
                        round(float(np.linalg.norm(W)), 4),
                        "loaded": W is not None},
            "holdout": {"n": len(ho["prev"]), "steps": ho["steps"]},
            "score": {"before": before, "after": after},
            "delta": {"cf_lift": rise,
                      "cf_win": round(after["cf_win"] - before["cf_win"], 4),
                      "cos": round(after["cos"] - before["cos"], 4),
                      "top1": round(after["top1"] - before["top1"], 4)},
        }
        nights.append(snap)
        print(f"夜 {night}: 白天 {day['shadow_rows_w']} 行 | "
              f"夜班 v{night_out.get('version')} n={night_out.get('n')} "
              f"回滚={night_out.get('rolled_back')} | "
              f"lift {before['cf_lift']:+.4f} → {after['cf_lift']:+.4f} "
              f"(Δ {rise:+.4f}) | cos {before['cos']:.4f} → "
              f"{after['cos']:.4f} | top1 {before['top1']:.4f} → "
              f"{after['top1']:.4f}")
    k.close()

    last = nights[-1]["delta"]["cf_lift"] if nights else 0.0
    trend = [n["delta"]["cf_lift"] for n in nights]
    out = {
        "doc": DOC,
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "world": WORLD,
        "config": {"nights": args.nights, "day": args.day,
                   "holdout": args.holdout, "seed": args.seed},
        "nights": nights,
        "gate": {
            "pilot_nights": PILOT_NIGHTS,
            "pilot_min_rise": PILOT_MIN_RISE,
            "l4c_min_rise": L4C_MIN_RISE,
            "lift_trend": trend,
            "pilot_ok": bool(last >= PILOT_MIN_RISE),
            "l4c_ok": bool(last > L4C_MIN_RISE),
        },
        "sec": round(time.perf_counter() - t_all, 2),
    }
    try:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    except OSError as e:                                      # noqa: BLE001
        print(f"WARN | 落盘失败：{e}")

    print("=" * 68)
    print(f"lift 轨迹：{trend}")
    print(f"试点门（{PILOT_NIGHTS} 夜 Δlift ≥ {PILOT_MIN_RISE}）= "
          f"{'PASS' if out['gate']['pilot_ok'] else 'FAIL'}；"
          f"L4(c)（Δlift > {L4C_MIN_RISE}）= "
          f"{'PASS' if out['gate']['l4c_ok'] else 'FAIL'}")
    print(f"JSON → {args.out}")
    print("=" * 68)
    return 0 if out["gate"]["pilot_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
