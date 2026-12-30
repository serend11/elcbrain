#!/usr/bin/env python3
"""TRACE 第 4 步：dungeon 影子对照（2026-12-02）。

判据来自 v24：W 的 `next_top1` 是 **in-batch 检索**，不是逐槽命中——
`retrieval(out["next"], z2)` 里 z2 = encode(实际下一状态)。所以这里也必须用
同样的口径，否则数字不可比：

    pred_next[i] = ONNX 的 "next"（状态 i 的预测 latent）
    z2[i]        = ONNX 的 "z"（实际下一状态 i+1 的编码）
    top1         = normalize(pred_next) @ normalize(z2).T 的 argmax 命中

batch 固定 512（与 v24 的 evaluate_w batch_size 一致）。200 局面会让检索
变简单（候选少），所以不采用。

动作来自真实 dungeon.apply（不是手写物理），状态由随机策略走出来的合法局面。
终局转移（exit/死亡/步数耗尽）进入 done 统计，但没有“下一状态”，不进检索。

运行：python3 tests/bench_trace_shadow.py [--samples 512] [--seed 20261202]
退出码：0 = 五门通过；1 = 未通过（verdict.degraded=True）。

五门（2026-12-02 定稿，2026-12-05 加第⑤门）：
  ① next_top1 ≥ 0.30                       —— 绝对可检索
  ② next_top1 − noop_top1 ≥ 0.10           —— 比“不变”真强（单世界批次防同质）
  ③ done AUC ≥ 0.60                        —— 排序有效（校准只能修水平）
  ④ done ECE（留出半区 + 偏置校准）< 0.10   —— 水平有效；raw ECE 同时报出
  ⑤ next_top1 > 1/BATCH（512 → 0.001953）  —— 刀0：必须高于随机 top1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys

# 世界生成依赖 dict/set 顺序（实体 canon）。PYTHONHASHSEED 必须在任何世界
# 模块导入前固定，否则同一 seed 在不同进程里会出现不同局面。
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                    # noqa: E402
from mk.worlds import dungeon                       # noqa: E402
from mk import trace_adapter as TA                  # noqa: E402
from mk.predictor import MODEL_PATH, OnnxPredictor  # noqa: E402

BATCH = 512
RANDOM_TOP1 = 1.0 / BATCH
NEXT_TOP1_MIN = 0.30
NEXT_TOP1_LIFT = 0.10
DONE_AUC_MIN = 0.60
DONE_ECE_MAX = 0.10
DOC = "trace_shadow_dungeon/v1"


def _forward(sess, enc) -> dict:
    # 按图的真实输入喂（新图含 gid/sz；g 不在导出图里，走槽位回退）
    feed = {}
    for i in sess.get_inputs():
        n = i.name
        if n in enc:
            feed[n] = enc[n]
        elif n == "gid":
            B = np.asarray(enc["s"]).shape[0]
            feed[n] = np.full((B,), 0, dtype=np.int64)   # dungeon=0
        elif n == "g":
            from mk import trace_adapter as _ta
            feed[n] = _ta.grid_from_slots(
                np.asarray(enc["s"])[0], np.asarray(enc["m"])[0])[None, ...]
        else:
            raise KeyError(f"影子基准缺少输入 {n}")
    raw = sess.run(None, feed)
    return {o.name: v for o, v in zip(sess.get_outputs(), raw)}


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _retrieval_batched(pred: np.ndarray, tgt: np.ndarray,
                       batch: int = 512) -> dict:
    """与 v24 的 evaluate_w 同口径：按 batch 算 retrieval，再按样本数加权。

    先固定种子打乱：v24 的 holdout 是随机 minibatch，而我们的样本按时间
    排列（连续状态高度相似），不打乱会让 batch 内的负样本失真。
    """
    perm = np.random.default_rng(0).permutation(len(pred))
    pred, tgt = pred[perm], tgt[perm]
    out = {"top1": 0.0, "top5": 0.0, "cos": 0.0}
    n = len(pred)
    for i in range(0, n, batch):
        r = _retrieval(pred[i:i + batch], tgt[i:i + batch])
        w = len(pred[i:i + batch]) / n
        for k in out:
            out[k] += r[k] * w
    return out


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


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _fit_bias(logits: np.ndarray, truth: np.ndarray) -> float:
    """只调偏置的 Platt 校准：让平均预测概率对齐真实基率（保持排序不变）。

    done 头在裁剪输入上排序仍有效（AUC 0.83），但绝对水平停在先验附近；
    这里只修“水平”，不动排序——所以它不会掩盖模型本身的好坏。
    """
    target = float(truth.mean())
    lo, hi = -12.0, 12.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if float(_sigmoid(logits + mid).mean()) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _auc(score: np.ndarray, truth: np.ndarray) -> float | None:
    n1 = int((truth > 0.5).sum())
    n0 = len(truth) - n1
    if not n1 or not n0:
        return None
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[truth > 0.5].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _pick_action(k, rng, goal_bias: float = 0.0) -> str:
    """一部分走“去传送门”的计划（制造终局样本），其余随机走（保状态多样）。"""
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


def collect(k, sess, samples: int, seed: int, goal_bias: float = 0.0,
            min_done: int = 0, max_steps: int = 20000,
            readout=None) -> dict:
    rng = random.Random(seed)
    k.kv_set("dungeon.seed", str(seed))
    k.kv_set("dungeon.seed_n", "0")
    if not dungeon._load(k):
        dungeon._save(k, dungeon._new_state(k))

    nexts, z2s, noops = [], [], []
    done_p, done_y = [], []
    pos_hits, pos_total = [], 0
    reward_err, prims = [], {}
    steps = terminal = skipped = 0

    while (len(nexts) < samples or int(sum(done_y)) < min_done) and steps < max_steps:
        steps += 1
        st = dungeon._load(k)
        if not st:
            dungeon._save(k, dungeon._new_state(k))
            continue
        aid = _pick_action(k, rng, goal_bias)
        sem = dungeon.semantics(aid)
        enc = TA.encode_dungeon(st, sem, aid)
        # apply 会原地改 st，所以先把“动作前”的关键事实拍成快照
        before = (tuple(st["map"]["player"]), st.get("gold"), st.get("mhp"))
        out = _forward(sess, enc)
        dec = TA.decode(out, enc["s"], enc["m"],
                        int(enc["eff"][0]), int(enc["sel"][0]), int(enc["arg"][0]))
        prims[dec["primitive"]] = prims.get(dec["primitive"], 0) + 1

        r = dungeon.apply(k, aid)
        st2 = dungeon._load(k)
        if not r.get("ok") or st2 is None:
            skipped += 1
            continue

        done_p.append(float(dec["done"]))
        done_y.append(1.0 if r.get("run_done") else 0.0)

        if r.get("run_done"):
            terminal += 1            # 终局：没有“下一状态”，不进检索
            continue

        # 状态没变（rest/无效移动）不进检索：等于拿自己当负样本，虚高
        after = (tuple(st2["map"]["player"]), st2.get("gold"), st2.get("mhp"))
        if after == before:
            skipped += 1
            continue

        # 关键：s2 必须用**动作前的同一个窗口**编码。窗口跟着 agent 走时，
        # 同一状态在 t 与 t+1 处于不同坐标系，latent 检索会假性归零
        # （实测 top1 0.00 → 0.31）。
        enc2 = TA.encode_dungeon(st2, None, "", offset=enc["offset"])
        out2 = _forward(sess, enc2)
        _nxt = out["next"][0]
        if readout is not None:
            # 夜班读出：与运行时 latent_readout 同口径（next + next@W）
            _nxt = _nxt + _nxt @ readout
        nexts.append(_nxt.copy())
        z2s.append(out2["z"][0].copy())
        noops.append(out["z"][0].copy())

        actual = (st2.get("map") or {}).get("player")
        pred_agent = dec["agent"]
        if pred_agent is not None and actual is not None:
            pw = TA.crop_to_world(pred_agent, enc["offset"])
            pos_total += 1
            pos_hits.append(1.0 if tuple(pw) == tuple(actual) else 0.0)
        reward_err.append(abs(float(dec["reward"]) - float(r.get("delta") or 0.0)))

    n = len(nexts)
    ret = _retrieval_batched(np.stack(nexts), np.stack(z2s)) if n >= 2 else {}
    noop = _retrieval_batched(np.stack(noops), np.stack(z2s)) if n >= 2 else {}
    prob = np.array(done_p, dtype=np.float32)
    truth = np.array(done_y, dtype=np.float32)
    # 校准诊断：奇偶对半，一半拟合偏置、一半算 ECE（绝不在同一半上又拟合又评）
    ece_cal, cal_shift = None, None
    if len(prob) >= 8 and 0 < truth.sum() < len(truth):
        tr = np.arange(len(prob)) % 2 == 0
        te = ~tr
        if 0 < truth[tr].sum() < len(truth[tr]) and len(truth[te]):
            cal_shift = round(_fit_bias(_logit(prob[tr]), truth[tr]), 4)
            ece_cal = round(_ece(_sigmoid(_logit(prob[te]) + cal_shift), truth[te]), 4)
    metrics = {
        "doc": DOC, "world": "dungeon", "seed": seed,
        "model_sha256": _sha256(MODEL_PATH),
        "n_retrieval": n, "n_done": len(done_p), "n_terminal": terminal,
        "n_done_pos": int(sum(done_y)), "n_skipped": skipped, "steps": steps,
        "next_top1": round(ret.get("top1", 0.0), 4),
        "next_top5": round(ret.get("top5", 0.0), 4),
        "next_cos": round(ret.get("cos", 0.0), 4),
        "noop_top1": round(noop.get("top1", 0.0), 4),
        "done_ece": round(_ece(prob, truth), 4),
        "done_ece_cal": ece_cal, "done_cal_shift": cal_shift,
        "done_auc": _auc(prob, truth),
        "done_rate": round(float(truth.mean()) if len(truth) else 0.0, 4),
        "pos_hit": round(sum(pos_hits) / max(1, pos_total), 4),
        "pos_n": pos_total,
        "reward_err": round(float(np.mean(reward_err)) if reward_err else 0.0, 4),
        "primitives": prims,
    }
    # 判据（2026-12-02 定稿，比原字面多两条护栏）：
    #   ① next_top1 ≥ 0.30；
    #   ② 相对 noop 有 lift ≥ 0.10 —— 单世界批次里状态高度相似，只看绝对值
    #      会被“重复目标/同质负样本”骗；
    #   ③ done 排序必须过 chance（AUC ≥ 0.60）——校准只能修水平，不能修排序；
    #   ④ done ECE 用**留出半区 + 偏置校准**后的值（raw 同时报出）。
    lift = metrics["next_top1"] - metrics["noop_top1"]
    ece_gate = ece_cal if ece_cal is not None else metrics["done_ece"]
    ranked = metrics["done_auc"] is not None and metrics["done_auc"] >= DONE_AUC_MIN
    metrics["next_lift"] = round(lift, 4)
    # ⑤ 刀0：检索 top1 必须严格高于随机猜（1/batch）
    metrics["top1_above_random"] = bool(metrics["next_top1"] > RANDOM_TOP1)
    metrics["done_ece_gate"] = ece_gate
    metrics["ok"] = (metrics["next_top1"] >= NEXT_TOP1_MIN
                     and lift >= NEXT_TOP1_LIFT
                     and ranked
                     and ece_gate < DONE_ECE_MAX
                     and metrics["top1_above_random"])
    metrics["degraded"] = not metrics["ok"]
    metrics["thresholds"] = {"next_top1": NEXT_TOP1_MIN,
                             "next_lift": NEXT_TOP1_LIFT,
                             "done_auc": DONE_AUC_MIN,
                             "done_ece": DONE_ECE_MAX,
                             "top1_random": round(RANDOM_TOP1, 6)}
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--goal", type=float, default=0.5,
                    help="走计划去传送门的概率（制造终局样本）")
    ap.add_argument("--min-done", type=int, default=64,
                    help="至少收集多少个终局样本，done 的 ECE/AUC 才有意义")
    ap.add_argument("--readout", default="",
                    help="可选：夜班读出 W 的 JSON（64×64 或按世界分桶的 blob），"
                         "按 next+next@W 评")
    ap.add_argument("--out", default="",
                    help="可选：JSON 落盘路径（默认写 models/trace_eval.json 生产裁决；"
                         "带 --readout 复测时务必指定，别覆盖生产裁决）")
    args = ap.parse_args()

    readout = None
    if args.readout:
        with open(args.readout, "r", encoding="utf-8") as _f:
            blob = json.load(_f)
        if isinstance(blob, dict) and "W" in blob:
            blob = blob["W"]
        if isinstance(blob, dict):
            blob = blob.get("dungeon") or next(iter(blob.values()), None)
        readout = np.asarray(blob, dtype=np.float32).reshape(64, 64)

    if not OnnxPredictor().available():
        print(f"SKIP | onnxruntime 或 {MODEL_PATH} 缺失")
        return 2

    k = MiniKernel(":memory:")
    sess = OnnxPredictor().rt.session()
    m = collect(k, sess, args.samples, args.seed,
                goal_bias=args.goal, min_done=args.min_done,
                readout=readout)
    k.kv_set("trace.eval", json.dumps(m, ensure_ascii=False))
    try:                       # 落盘一份：status() 无 k 时也能读到裁决
        out = args.out or os.path.join(str(MODEL_PATH.parent),
                                       "trace_eval.json")
        with open(out, "w", encoding="utf-8") as _f:
            _f.write(json.dumps(m, ensure_ascii=False, indent=2))
    except OSError:
        pass

    print("=" * 64)
    print(f"世界={m['world']}  seed={m['seed']}  检索样本={m['n_retrieval']}  "
          f"done 样本={m['n_done']}（终局 {m['n_terminal']}，正例 {m['n_done_pos']}）")
    print(f"next_top1 = {m['next_top1']:.4f}  (门 ≥ {NEXT_TOP1_MIN})   "
          f"noop_top1 = {m['noop_top1']:.4f}   lift = {m['next_lift']:+.4f}")
    print(f"next_top5 = {m['next_top5']:.4f}  cos = {m['next_cos']:.4f}")
    print(f"top1 > 随机（1/{BATCH} ≈ {RANDOM_TOP1:.6f}） = {m['top1_above_random']}")
    print(f"done ECE = {m['done_ece']:.4f}  (门 < {DONE_ECE_MAX})   "
          f"done AUC = {m['done_auc']}  done 基率 = {m['done_rate']:.4f}")
    print(f"done ECE（留出半区 + 偏置校准）= {m['done_ece_cal']}   "
          f"偏置 = {m['done_cal_shift']}   判据用 = {m['done_ece_gate']}")
    print(f"pos_hit = {m['pos_hit']:.4f} (n={m['pos_n']})   "
          f"reward_err = {m['reward_err']:.4f}")
    print(f"原语分布 = {m['primitives']}")
    print(f"VERDICT = {'PASS' if m['ok'] else 'FAIL（degraded=True）'}")
    print("=" * 64)
    return 0 if m["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
