#!/usr/bin/env python3
"""刀3 验收：夜班读出对**留出转移**的预测误差（真实 W + 真实 dungeon 一天）。

模拟一天
--------
1. 白天：真实 dungeon 走 `--day` 步。`dungeon.apply` 内部已经做了
   「W 预测 → shadow.settle_world 落 `shadow_prediction`(source='w') → 快权重写侧」，
   所以这一步就是真实的一天，不需要伪造行。
2. 夜班：`deep_consolidate.run`（或 `--sleep` 走完整 `sleep.night_tick`）。
3. 验收：在**同一批留出转移**（另一个 kernel、不进 shadow 表、不参与夜训）上
   比较夜班前后的预测误差。

口径（与 tests/bench_trace_shadow.py 同源，避免数字不可比）
----------------------------------------------------------
    pred_next[i] = 修正后的 next latent
    z2[i]        = 真实下一状态在同一窗口下的 z
    top1         = 批内检索 argmax 命中率；cos = 逐条对角余弦
误差 = 1 - cos（主）、1 - top1（副）。判据：夜班后误差不得上升超过 2pp。

三列对照
--------
· before        ：只用 W 的 `next`（夜班前）；
· after         ：`next + next @ W`（W = param_version 里**未回滚的生效版本**，
                  也就是运行时真正会加载的那一版；2026-12-05 从 z+z@W 改正）；
· after_proposed：把锚集门控钉平后重跑一夜得到的 W——**只作诊断**，
                  回答"如果不回滚会怎样"；
· fw_only       ：`fast_weight.apply(next)`（白天的在线可塑，夜班不动它）。

运行：training/.venv311/bin/python tests/bench_night_effect.py [--day 200]
退出码：0 = 误差没上升超过 2pp；1 = 上升了（锚集硬约束被违反）。
"""
from __future__ import annotations

import argparse
import hashlib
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
from mk.worlds import dungeon                                # noqa: E402
from mk import deep_consolidate as dc                        # noqa: E402
from mk import fast_weight as FW                             # noqa: E402
from mk import latent_readout as LR                          # noqa: E402
from mk import trace_adapter as TA                           # noqa: E402
from mk.predictor import MODEL_PATH, OnnxPredictor           # noqa: E402

DOC = "night_effect/v1"
MAX_RISE_PP = 0.02
DEFAULT_OUT = os.path.join(ROOT, "training", "trace", "analysis",
                           "night_effect", "night_effect.json")


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pick_action(k, rng, goal_bias: float = 0.2) -> str:
    if goal_bias > 0 and rng.random() < goal_bias:
        try:
            plan = dungeon._plan(k, budget=600)
        except Exception:                                    # noqa: BLE001
            plan = None
        if plan and plan.get("aid"):
            return str(plan["aid"])
    affs = dungeon.affordances(k) or []
    cand = [a["id"] for a in affs
            if a.get("id") not in ("rest:here", "rest:spawn")]
    return str(rng.choice(cand or [a["id"] for a in affs] or ["rest:here"]))


def _new_kernel(seed: int) -> MiniKernel:
    k = MiniKernel(":memory:")
    k.kv_set("dungeon.seed", str(seed))
    k.kv_set("dungeon.seed_n", "0")
    dungeon._save(k, dungeon._new_state(k))
    return k


def run_day(seed: int, steps: int) -> tuple[MiniKernel, dict]:
    """真实一天：dungeon.apply 自己落 shadow 行、训练快权重。"""
    k = _new_kernel(seed)
    rng = np.random.default_rng(seed)
    ok = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        aid = _pick_action(k, rng)
        try:
            if dungeon.apply(k, aid).get("ok"):
                ok += 1
        except Exception:                                    # noqa: BLE001
            pass
    row = k.db.execute(
        "SELECT count(*) n, sum(source='w') w FROM shadow_prediction").fetchone()
    fw = FW.of(k)
    return k, {"steps": steps, "applied_ok": ok,
               "shadow_rows": int(row["n"] or 0),
               "shadow_rows_w": int(row["w"] or 0),
               "fast_weight": None if fw is None else fw.stats(),
               "sec": round(time.perf_counter() - t0, 2)}


def collect_holdout(seed: int, n: int, max_steps: int = 6000) -> dict:
    """留出转移：另一个 kernel（不进夜训的 shadow 表），只留前向结果。"""
    k = _new_kernel(seed)
    rng = np.random.default_rng(seed)
    rt = OnnxPredictor().rt
    nxt, zs, z2s = [], [], []
    steps = terminal = skipped = 0
    while len(nxt) < n and steps < max_steps:
        steps += 1
        st = dungeon._load(k)
        if not st:
            dungeon._save(k, dungeon._new_state(k))
            continue
        aid = _pick_action(k, rng)
        sem = dungeon.semantics(aid)
        try:
            enc = TA.encode_dungeon(st, sem, aid)
        except Exception:                                    # noqa: BLE001
            skipped += 1
            continue
        before = (tuple(st["map"]["player"]), st.get("gold"), st.get("mhp"))
        dec, _ = rt.infer(enc)
        r = dungeon.apply(k, aid)
        st2 = dungeon._load(k)
        if not r.get("ok") or st2 is None:
            skipped += 1
            continue
        if r.get("run_done"):
            terminal += 1                       # 终局没有"下一状态"
            continue
        after = (tuple(st2["map"]["player"]), st2.get("gold"), st2.get("mhp"))
        if after == before:
            skipped += 1                        # 状态没变 = 拿自己当负样本
            continue
        # 关键：下一状态必须用**动作前的同一个窗口**编码（见 bench_trace_shadow）
        enc2 = TA.encode_dungeon(st2, None, "", offset=enc["offset"])
        dec2, _ = rt.infer(enc2)
        nxt.append(np.asarray(dec["next"], np.float32).copy())
        zs.append(np.asarray(dec["z"], np.float32).copy())
        z2s.append(np.asarray(dec2["z"], np.float32).copy())
    k.close()
    return {"next": np.stack(nxt), "z": np.stack(zs), "z2": np.stack(z2s),
            "steps": steps, "terminal": terminal, "skipped": skipped}


def _retrieval(pred: np.ndarray, tgt: np.ndarray) -> dict:
    p = pred / np.maximum(1e-12, np.linalg.norm(pred, axis=1, keepdims=True))
    t = tgt / np.maximum(1e-12, np.linalg.norm(tgt, axis=1, keepdims=True))
    sim = p @ t.T
    diag = np.diag(sim)
    idx = np.arange(len(pred))
    rank = (sim > diag[:, None]).sum(1) + 1
    return {"top1": float((sim.argmax(1) == idx).mean()),
            "top5": float((rank <= 5).mean()),
            "cos": float(diag.mean())}


def _score(pred: np.ndarray, tgt: np.ndarray) -> dict:
    r = _retrieval(pred, tgt)
    return {"top1": round(r["top1"], 4), "top5": round(r["top5"], 4),
            "cos": round(r["cos"], 4),
            "err_cos": round(1.0 - r["cos"], 4),
            "err_top1": round(1.0 - r["top1"], 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, default=200, help="白天走多少步")
    ap.add_argument("--holdout", type=int, default=96, help="留出转移条数")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--dump-w", default="",
                    help="可选：把生效的 dungeon 桶导出为 JSON（供四门/多世界复测）")
    ap.add_argument("--sleep", action="store_true",
                    help="夜班走完整 sleep.night_tick（默认只跑 deep_consolidate）")
    args = ap.parse_args()

    if not OnnxPredictor().available():
        print(f"SKIP | onnxruntime 或 {MODEL_PATH} 缺失")
        return 2

    t_all = time.perf_counter()
    ho = collect_holdout(args.seed + 1, args.holdout)
    if len(ho["next"]) < 8:
        print(f"SKIP | 留出样本太少（{len(ho['next'])}）")
        return 2

    k, day = run_day(args.seed, args.day)

    # ── 夜班 ──
    if args.sleep:
        from mk import sleep
        night_out = sleep.night_tick(k, 1)
        night = night_out.get("deep_consolidate") or {}
        night_err = night_out.get("deep_consolidate_error")
    else:
        night = dc.run(k, max_items=dc.MAX_ITEMS)
        night_err = None

    W, ver = LR.deep_readout(k, "dungeon")
    after_pred = None if W is None else ho["next"] + ho["next"] @ W
    if args.dump_w and W is not None:
        try:
            os.makedirs(os.path.dirname(args.dump_w) or ".", exist_ok=True)
            with open(args.dump_w, "w", encoding="utf-8") as f:
                json.dump({"W": {"dungeon": np.round(W, 5).tolist()},
                           "version": ver,
                           "model_sha256": _sha256(MODEL_PATH)},
                          f, ensure_ascii=False)
        except OSError as e:                                  # noqa: BLE001
            print(f"WARN | 导出读出失败：{e}")

    # ── 诊断：把锚集门控钉平再跑一夜，看"如果不回滚会怎样" ──
    proposed = {"ran": False, "W_frob": None, "score": None}
    if not night.get("skipped"):
        orig = dc._anchor_hit
        dc._anchor_hit = lambda *a, **kw: 1.0
        try:
            d2 = dc.run(k, now_ts=time.time() + 86_400)
        finally:
            dc._anchor_hit = orig
        W2, ver2 = LR.deep_readout(k, "dungeon")
        if W2 is not None:
            proposed = {"ran": True, "version": ver2,
                        "W_frob": round(float(np.linalg.norm(W2)), 4),
                        "score": _score(ho["next"] + ho["next"] @ W2, ho["z2"]),
                        "note": "锚集门控被钉平，仅诊断用"}

    # ── 快权重列（夜班不动它）──
    fw = FW.of(k)
    fw_score = None
    if fw is not None and fw.stats()["warm"]:
        fw_score = _score(np.stack([np.asarray(fw.apply(z), np.float32)
                                    for z in ho["next"]]), ho["z2"])

    before = _score(ho["next"], ho["z2"])
    noop = _score(ho["z"], ho["z2"])
    after = before if after_pred is None else _score(after_pred, ho["z2"])

    rise_cos = round(after["err_cos"] - before["err_cos"], 4)
    rise_top1 = round(after["err_top1"] - before["err_top1"], 4)
    ok_cos = rise_cos <= MAX_RISE_PP + 1e-9
    ok_top1 = rise_top1 <= MAX_RISE_PP + 1e-9
    out = {
        "doc": DOC,
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_sha256": _sha256(MODEL_PATH),
        "seed": args.seed,
        "day": day,
        "night": {x: night.get(x) for x in
                  ("ok", "skipped", "name", "version", "nights", "n",
                   "anchor_before", "anchor_after", "drop", "rolled_back",
                   "n_reinit", "utility_tracked", "plasticity", "l2init_lambda",
                   "delta_frob", "sec")},
        "night_error": night_err,
        "readout": {"active_version": ver,
                    "W_frob": None if W is None else round(float(np.linalg.norm(W)), 4),
                    "loaded": W is not None},
        "holdout": {"n": int(len(ho["next"])), "steps": ho["steps"],
                    "terminal": ho["terminal"], "skipped": ho["skipped"],
                    "random_top1": round(1.0 / max(1, len(ho["next"])), 6)},
        "score": {"before": before, "after": after, "noop": noop,
                  "fw_only": fw_score,
                  "after_proposed": proposed.get("score")},
        "delta": {"err_cos_rise": rise_cos, "err_top1_rise": rise_top1,
                  "improved_cos": bool(after["err_cos"] < before["err_cos"] - 1e-9),
                  "improved_top1": bool(after["err_top1"] < before["err_top1"] - 1e-9)},
        "proposed": proposed,
        "gate": {"max_rise_pp": MAX_RISE_PP, "ok_cos": bool(ok_cos),
                 "ok_top1": bool(ok_top1), "ok": bool(ok_cos and ok_top1)},
        "sec": round(time.perf_counter() - t_all, 2),
    }
    try:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    except OSError as e:                                      # noqa: BLE001
        print(f"WARN | 落盘失败：{e}")
    k.close()

    print("=" * 68)
    print(f"白天 {day['steps']} 步 → shadow 行 {day['shadow_rows_w']} 条(source=w)  "
          f"快权重 {day['fast_weight']}")
    print(f"夜班 {night.get('name')} v{night.get('version')}  n={night.get('n')}  "
          f"锚集 {night.get('anchor_before')} → {night.get('anchor_after')}  "
          f"drop={night.get('drop')}  回滚={night.get('rolled_back')}")
    print(f"生效读出版本 = {ver}  W_frob = {out['readout']['W_frob']}")
    print(f"留出 {out['holdout']['n']} 条（随机 top1 = {out['holdout']['random_top1']}）")
    for name in ("before", "after", "noop", "fw_only", "after_proposed"):
        s = out["score"][name]
        if s:
            print(f"  {name:14s} cos={s['cos']:.4f} err_cos={s['err_cos']:.4f} "
                  f"top1={s['top1']:.4f} err_top1={s['err_top1']:.4f}")
    print(f"误差变化：err_cos {rise_cos:+.4f}  err_top1 {rise_top1:+.4f}  "
          f"下降={out['delta']['improved_cos']}/{out['delta']['improved_top1']}")
    print(f"VERDICT = {'PASS' if out['gate']['ok'] else 'FAIL'}  "
          f"（门：误差上升 ≤ {MAX_RISE_PP}pp）")
    print(f"JSON → {args.out}")
    print("=" * 68)
    return 0 if out["gate"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
