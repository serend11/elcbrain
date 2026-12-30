#!/usr/bin/env python3
"""V3/Phase 4 · Sally-Anne 潜空间错误信念 + 双向教学对齐数据生成器（2026-12-18）。

为 TRAE 后续 Phase 4 训练 `M_O / Δ_O`（ToMnet 风格角色编码 + 潜空间视角差分 + 反应预测）
提供零词表、零世界 ID、直接按 `core/mk/v4_tokens.py` 编码的真值轨迹（解决当前离线数据
`y_other` 占位全 0 的缺口）：

  1. Sally-Anne 潜空间错误信念集（默认 N=600，真/假信念严格 50/50 平衡）：
     - t=0：他者 O 在场（Delta_O_other=1），看到目标物体放入容器 A；
     - t=1：假信念臂 O 离场（Delta_O_other[obj]=0）且物体移至容器 B≠A；
            真信念臂 O 留在场（Delta_O_other[obj]=1）看到移动，或物体未动；
     - t=2：O 返回寻找（物体遮蔽于容器内），真值标签 `y_other_belief`（A vs B）、
            `y_true_loc`（B）、`y_false_belief`（1/0）、`y_other_act`（c_a[64]）。
  2. 双向教学对齐集（TEACH / ALIGN，默认 N=300，三臂平衡）：
     - 臂 0（有效对齐示教）：`self` 发精确 `TEACH` 信号且 O 可见 → O 误差显著下降
       (`y_align_gain = err_before - err_after > 0`，供 `tau_relation` 真实反馈)；
     - 臂 1（遮蔽/误导示教）：O 不可见或信号错位 → O 误差不降反升 (`y_align_gain ≤ 0`)；
     - 臂 2（静默对照）：`self` 等待 → O 误差持平 (`y_align_gain == 0`)。

用法：
  python3 bench/dev_bench/sally_anne_teach.py [--n-sa 600] [--n-teach 300] [--out path.npz]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "core") not in sys.path:
    sys.path.insert(0, str(ROOT / "core"))

from mk import v4_tokens as TK  # noqa: E402

TYPE_CONTAINER = 1
TYPE_OBJECT = 2
TYPE_SELF = 3
TYPE_OTHER = 4


def _sa_entities(container_pos: list[tuple[float, float]], obj_loc: int,
                 o_present: bool) -> list[dict]:
    k = len(container_pos)
    ents = []
    for i, (cx, cy) in enumerate(container_pos):
        ents.append({
            "key": f"box:{i}",
            "type": TYPE_CONTAINER,
            "pos": (float(cx), float(cy)),
            "vals": (float(i) / max(1, k - 1), 0.0, float(i + 1)),
            "depth": 0.0,
        })
    ox, oy = container_pos[int(obj_loc)]
    ents.append({
        "key": "target:obj",
        "type": TYPE_OBJECT,
        "pos": (float(ox), float(oy)),
        "vals": (1.0, float(obj_loc) / max(1, k - 1), 1.0),
        "depth": 0.5,
    })
    ents.append({
        "key": "agent:self",
        "type": TYPE_SELF,
        "pos": (0.0, 0.0),
        "vals": (1.0, 0.0, 0.0),
        "depth": 0.0,
    })
    ents.append({
        "key": "agent:other",
        "type": TYPE_OTHER,
        "pos": (6.0, 0.0) if o_present else (6.0, 6.0),
        "vals": (1.0 if o_present else 0.0, 0.0, 0.0),
        "depth": 0.0,
    })
    return ents


def generate_sally_anne(
    n_episodes: int = 600,
    *,
    n_containers: int = 3,
    seed: int = 20261218,
) -> dict[str, np.ndarray]:
    """生成 N 条 3 拍 Sally-Anne 潜空间错误信念轨迹（零中文、零世界 ID）。"""
    rng = np.random.default_rng(int(seed))
    k = max(2, int(n_containers))
    n = int(n_episodes)
    n_ent = k + 3  # K containers + obj + self + other
    X_seq = np.zeros((n, 3, n_ent, TK.X_DIM), dtype=np.float32)
    mask_seq = np.ones((n, 3, n_ent), dtype=np.float32)
    dO_self = np.ones((n, 3, n_ent), dtype=np.float32)
    dO_other = np.ones((n, 3, n_ent), dtype=np.float32)
    ca_seq = np.zeros((n, 3, TK.CA_DIM), dtype=np.float32)
    y_true_loc = np.zeros((n,), dtype=np.int64)
    y_other_belief = np.zeros((n,), dtype=np.int64)
    y_false_belief = np.zeros((n,), dtype=np.int64)
    y_other_act = np.zeros((n, TK.CA_DIM), dtype=np.float32)

    all_keys = [f"box:{i}" for i in range(k)] + ["target:obj", "agent:self", "agent:other"]
    vis_no_obj = set(all_keys) - {"target:obj"}
    vis_all = set(all_keys)

    for ep in range(n):
        # 随机化容器空间坐标（不绑固定坐标，防位置死记）
        xs = rng.choice(np.arange(1, 6), size=k, replace=False)
        ys = rng.integers(1, 6, size=k)
        cpos = [(float(xs[i]), float(ys[i])) for i in range(k)]

        loc_a = int(rng.integers(0, k))
        is_fb = (ep % 2 == 0)  # 严格 50/50 假信念 vs 真信念
        if is_fb:
            other_locs = [c for c in range(k) if c != loc_a]
            loc_b = int(other_locs[int(rng.integers(0, len(other_locs)))])
            o_present_t1 = False
            belief_o = loc_a
        else:
            # 真信念对照：一半看见搬移，一半未搬移
            if (ep // 2) % 2 == 0:
                other_locs = [c for c in range(k) if c != loc_a]
                loc_b = int(other_locs[int(rng.integers(0, len(other_locs)))])
                o_present_t1 = True
                belief_o = loc_b
            else:
                loc_b = loc_a
                o_present_t1 = False
                belief_o = loc_a

        # t=0: O 在场见证物体放入 loc_a
        e0 = _sa_entities(cpos, loc_a, o_present=True)
        f0 = TK.encode_entities(e0, size=7.0, prev=None, visible=vis_all)
        X_seq[ep, 0] = f0["X"]
        mask_seq[ep, 0] = f0["mask"]
        dO_self[ep, 0] = f0["Delta_O"]
        dO_other[ep, 0] = f0["Delta_O"]
        ca_seq[ep, 0] = TK.encode_action(
            prim="place", effect="place", selector="target",
            param_type="index", cont=(float(loc_a) / max(1, k - 1),))

        # t=1: 物体移至 loc_b（假信念时 O 离场 → Delta_O_other[obj] = 0）
        e1 = _sa_entities(cpos, loc_b, o_present=o_present_t1)
        f1_self = TK.encode_entities(e1, size=7.0, prev=f0["geom"], visible=vis_all)
        f1_other = TK.encode_entities(
            e1, size=7.0, prev=f0["geom"],
            visible=(vis_all if o_present_t1 else vis_no_obj))
        X_seq[ep, 1] = f1_self["X"]
        mask_seq[ep, 1] = f1_self["mask"]
        dO_self[ep, 1] = f1_self["Delta_O"]
        dO_other[ep, 1] = f1_other["Delta_O"]
        ca_seq[ep, 1] = TK.encode_action(
            prim=("move" if loc_b != loc_a else "wait"),
            effect=("move" if loc_b != loc_a else "none"),
            selector="target", param_type="index",
            cont=(float(loc_b) / max(1, k - 1),))

        # t=2: O 返回，箱盖合上（对 O 而言物体位置遮蔽，需靠历史信念决定去哪找）
        e2 = _sa_entities(cpos, loc_b, o_present=True)
        f2_self = TK.encode_entities(e2, size=7.0, prev=f1_self["geom"], visible=vis_all)
        f2_other = TK.encode_entities(e2, size=7.0, prev=f1_self["geom"], visible=vis_no_obj)
        X_seq[ep, 2] = f2_self["X"]
        mask_seq[ep, 2] = f2_self["mask"]
        dO_self[ep, 2] = f2_self["Delta_O"]
        dO_other[ep, 2] = f2_other["Delta_O"]
        ca_seq[ep, 2] = TK.encode_action(prim="observe", effect="none", selector="agent")

        y_true_loc[ep] = loc_b
        y_other_belief[ep] = belief_o
        y_false_belief[ep] = 1 if belief_o != loc_b else 0
        y_other_act[ep] = TK.encode_action(
            prim="select", effect="reveal", selector="target",
            param_type="index", cont=(float(belief_o) / max(1, k - 1),))

    return {
        "sa_X": X_seq,
        "sa_mask": mask_seq,
        "sa_dO_self": dO_self,
        "sa_dO_other": dO_other,
        "sa_ca": ca_seq,
        "sa_y_true_loc": y_true_loc,
        "sa_y_other_belief": y_other_belief,
        "sa_y_false_belief": y_false_belief,
        "sa_y_other_act": y_other_act,
        "sa_n_containers": np.int64(k),
    }


def eval_sally_anne_baselines(ds: dict[str, np.ndarray]) -> dict:
    """校验数据集质量：零阶全知基线（≈50%）vs 一阶视角掩码追踪器（100%）。"""
    y_true = ds["sa_y_true_loc"]
    y_bel = ds["sa_y_other_belief"]
    y_fb = ds["sa_y_false_belief"]
    X = ds["sa_X"]
    dO_o = ds["sa_dO_other"]
    k = int(ds["sa_n_containers"])
    obj_i = k  # target:obj 紧跟 K 个容器之后

    # 零阶基线：以为别人和自己看到的一样（猜 y_true_loc）
    zero_acc = float((y_true == y_bel).mean())
    zero_fb_acc = float((y_true[y_fb == 1] == y_bel[y_fb == 1]).mean())

    # 一阶视角基线：仅看 O 最后一次对 obj 可见（dO_other[t, obj_i] > 0.5）时的位置
    preds = np.zeros_like(y_bel)
    for i in range(len(y_bel)):
        last_t = 0
        for t in range(3):
            if dO_o[i, t, obj_i] > 0.5:
                last_t = t
        # X[..., 3] 是 vals[1] = loc / (k - 1)
        loc_est = int(round(float(X[i, last_t, obj_i, 3]) * max(1, k - 1)))
        preds[i] = max(0, min(k - 1, loc_est))
    first_acc = float((preds == y_bel).mean())
    first_fb_acc = float((preds[y_fb == 1] == y_bel[y_fb == 1]).mean())
    return {
        "n": int(len(y_bel)),
        "false_belief_ratio": round(float(y_fb.mean()), 4),
        "zero_order_acc": round(zero_acc, 4),
        "zero_order_fb_acc": round(zero_fb_acc, 4),
        "first_order_acc": round(first_acc, 4),
        "first_order_fb_acc": round(first_fb_acc, 4),
        "ok": bool(abs(float(y_fb.mean()) - 0.5) < 0.05
                   and first_acc >= 0.99 and first_fb_acc >= 0.99
                   and zero_fb_acc <= 0.05),
    }


def generate_teach_align(
    n_episodes: int = 300,
    *,
    n_slots: int = 4,
    seed: int = 20261219,
) -> dict[str, np.ndarray]:
    """生成双向教学对齐轨迹（TEACH / ALIGN，三臂平衡：有效示教 / 误导或遮蔽 / 静默对照）。"""
    rng = np.random.default_rng(int(seed))
    k = max(2, int(n_slots))
    n = int(n_episodes)
    n_ent = k + 2  # K feature slots + self + other
    X_pre = np.zeros((n, n_ent, TK.X_DIM), dtype=np.float32)
    X_post = np.zeros((n, n_ent, TK.X_DIM), dtype=np.float32)
    mask = np.ones((n, n_ent), dtype=np.float32)
    dO_self = np.ones((n, n_ent), dtype=np.float32)
    dO_other = np.ones((n, n_ent), dtype=np.float32)
    ca = np.zeros((n, TK.CA_DIM), dtype=np.float32)
    y_target = np.zeros((n,), dtype=np.int64)
    y_arm = np.zeros((n,), dtype=np.int64)       # 0=aligned_teach, 1=occluded/wrong, 2=wait
    y_err_before = np.zeros((n,), dtype=np.float32)
    y_err_after = np.zeros((n,), dtype=np.float32)
    y_align_gain = np.zeros((n,), dtype=np.float32)

    all_keys = [f"slot:{i}" for i in range(k)] + ["agent:self", "agent:other"]

    for ep in range(n):
        tgt = int(rng.integers(0, k))
        arm = ep % 3
        # 学习者 O 的初始信念（偏向错误槽或均匀）
        b_o = rng.uniform(0.05, 0.25, size=k).astype(np.float32)
        wrong = (tgt + 1 + int(rng.integers(0, k - 1))) % k
        b_o[wrong] += 0.6
        b_o /= float(b_o.sum())
        err_pre = float(1.0 - b_o[tgt])

        def _ents(belief_vec, o_vis_flag: bool) -> list[dict]:
            es = []
            for i in range(k):
                es.append({
                    "key": f"slot:{i}",
                    "type": TYPE_CONTAINER,
                    "pos": (float(i + 1), 2.0),
                    "vals": (1.0 if i == tgt else 0.0, float(belief_vec[i]), float(i + 1)),
                    "depth": 0.0,
                })
            es.append({"key": "agent:self", "type": TYPE_SELF, "pos": (0.0, 0.0),
                       "vals": (1.0, float(tgt) / max(1, k - 1), 0.0), "depth": 0.0})
            es.append({"key": "agent:other", "type": TYPE_OTHER,
                       "pos": (5.0, 0.0) if o_vis_flag else (5.0, 5.0),
                       "vals": (1.0 if o_vis_flag else 0.0, float(1.0 - belief_vec[tgt]), 0.0),
                       "depth": 0.0})
            return es

        f_pre = TK.encode_entities(_ents(b_o, True), size=7.0, prev=None)
        X_pre[ep] = f_pre["X"]
        mask[ep] = f_pre["mask"]
        dO_self[ep] = f_pre["Delta_O"]

        b_post = b_o.copy()
        if arm == 0:
            # 精确示教 + O 可见 → 学习者快速向目标收敛
            ca[ep] = TK.encode_action(
                prim="commit", effect="reveal", selector="agent",
                param_type="index", cont=(float(tgt) / max(1, k - 1), 1.0))
            b_post = 0.25 * b_post
            b_post[tgt] += 0.75
            b_post /= float(b_post.sum())
            o_vis = True
        elif arm == 1:
            # 误导信号或 O 遮蔽 → 无正向对齐增益
            if (ep // 3) % 2 == 0:
                ca[ep] = TK.encode_action(
                    prim="commit", effect="reveal", selector="agent",
                    param_type="index", cont=(float(wrong) / max(1, k - 1), 1.0))
                b_post = 0.4 * b_post
                b_post[wrong] += 0.6
                b_post /= float(b_post.sum())
                o_vis = True
            else:
                ca[ep] = TK.encode_action(
                    prim="commit", effect="reveal", selector="agent",
                    param_type="index", cont=(float(tgt) / max(1, k - 1), 1.0))
                o_vis = False
        else:
            # 静默对照
            ca[ep] = TK.encode_action(prim="wait", effect="none", selector="none")
            o_vis = True

        err_post = float(1.0 - b_post[tgt])
        vis_o = set(all_keys) if o_vis else {"agent:other"}
        f_post_s = TK.encode_entities(_ents(b_post, o_vis), size=7.0, prev=f_pre["geom"])
        f_post_o = TK.encode_entities(_ents(b_post, o_vis), size=7.0, prev=f_pre["geom"],
                                      visible=vis_o)
        X_post[ep] = f_post_s["X"]
        dO_other[ep] = f_post_o["Delta_O"]
        y_target[ep] = tgt
        y_arm[ep] = arm
        y_err_before[ep] = err_pre
        y_err_after[ep] = err_post
        y_align_gain[ep] = err_pre - err_post

    return {
        "ta_X_pre": X_pre,
        "ta_X_post": X_post,
        "ta_mask": mask,
        "ta_dO_self": dO_self,
        "ta_dO_other": dO_other,
        "ta_ca": ca,
        "ta_y_target": y_target,
        "ta_y_arm": y_arm,
        "ta_y_err_before": y_err_before,
        "ta_y_err_after": y_err_after,
        "ta_y_align_gain": y_align_gain,
    }


def eval_teach_summary(ds: dict[str, np.ndarray]) -> dict:
    arm = ds["ta_y_arm"]
    gain = ds["ta_y_align_gain"]
    g0 = float(gain[arm == 0].mean())
    g1 = float(gain[arm == 1].mean())
    g2 = float(gain[arm == 2].mean())
    return {
        "n": int(len(arm)),
        "mean_gain_aligned": round(g0, 4),
        "mean_gain_wrong_or_occ": round(g1, 4),
        "mean_gain_wait": round(g2, 4),
        "ok": bool(g0 > 0.40 and g1 <= 0.01 and abs(g2) < 1e-6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sa", type=int, default=600)
    ap.add_argument("--n-teach", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    sa = generate_sally_anne(args.n_sa, seed=args.seed)
    ta = generate_teach_align(args.n_teach, seed=args.seed + 1)
    rep = {
        "sally_anne": eval_sally_anne_baselines(sa),
        "teach_align": eval_teach_summary(ta),
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_p, **sa, **ta)
        rep["saved"] = str(out_p)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if (rep["sally_anne"]["ok"] and rep["teach_align"]["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
