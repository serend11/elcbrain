#!/usr/bin/env python3
"""v276 · 检索指标的信息上限（符号 oracle）——回答「lift 0.63 是否越界」。

为什么需要这个脚本
------------------
§10.2 测过一个符号 oracle（规则推演 agent 位移），在 **v27 数据**上得到
`oracle top1 0.3262 / lift +0.3242`，于是被当作「信息上限 ≈ +0.32」。
但 v27 的标签里 agent 坐标恒为 (3,3)（offset 未修），那个上限是**坏数据上的上限**。
v42 之后标签带位移，上限必然变高——在没重测之前，`lift +0.6347` 无法判断是否越界。

本脚本在**当前数据 + 当前基准口径**（512 批内检索、同一套 `_feed`/`_top1_hits`）上测四个 pred：

  copy_s        预测 = 当前状态编码（W 的 noop 理想形态，等价于「不推演」）
  oracle_rule   只按 arg 方向推演 agent 位移（0=N/1=E/2=S/3=W），**不做撞墙判定**
  oracle_peek   按**真实观测到的** agent 位移推演（含撞墙信息）——动作信息的上界
  oracle_exact  预测 = 真实下一状态编码（恒等上界，sanity check，应 ≈1.0）

三个 oracle 都只改 agent 槽的坐标，其余槽位/掩码/视网膜照抄当前状态——
所以它们衡量的是「仅凭动作把 agent 放对位置」能拿到多少 top1。

不含位移语义的世界（hanoi 的 `place/coord`、sudoku4 的填数）不在本脚本范围内。

用法：
  training/.venv311/bin/python tests/bench_oracle_ceiling.py \
      --worlds dungeon,sokoban,minesweeper --samples 512 --seed 1000
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# 与影子基准同纪律：世界生成依赖 dict/set 顺序，先钉死再导入世界模块。
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "training/trace"))
sys.path.insert(0, str(ROOT / "training/trace/scripts"))

from mk.predictor import OnnxPredictor                 # noqa: E402
import gen_multiverse_data as GEN                      # noqa: E402
import bench_trace_shadow_multi as BSM                 # noqa: E402
from trace_p1.schema import TYPE_ID                     # noqa: E402

# arg → (dx, dy) 格；与各世界 semantics 的 _DIR_ARG 同序（0=N 1=E 2=S 3=W）
DIR_DXY = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
# 只测「translate/agent + 方向 arg」的世界
SHIFT_WORLDS = {"dungeon", "sokoban", "minesweeper"}
N_TYPES = len(TYPE_ID)
AGENT_IDX = TYPE_ID.get("agent", -1)


def _stack(rows: list, key: str) -> np.ndarray:
    return np.stack([np.asarray(r[key], np.float32) for r in rows])


def _agent_slots(s_row: np.ndarray, m_row: np.ndarray) -> np.ndarray:
    if AGENT_IDX < 0:
        return np.zeros(0, np.int64)
    return np.where((m_row > 0.5) & (s_row[:, AGENT_IDX] > 0.5))[0]


def _shift_agent(s_row: np.ndarray, m_row: np.ndarray,
                 sz: int, dx: int, dy: int) -> np.ndarray:
    """把 agent 槽的归一坐标平移 (dx, dy) 格，裁剪到 [0,1]。"""
    out = s_row.copy()
    span = max(1.0, float(sz - 1))
    for i in _agent_slots(s_row, m_row):
        out[i, N_TYPES] = np.clip(out[i, N_TYPES] + dx / span, 0.0, 1.0)
        out[i, N_TYPES + 1] = np.clip(out[i, N_TYPES + 1] + dy / span, 0.0, 1.0)
    return out


def _true_shift(s_row, m_row, s2_row, sz) -> tuple[int, int]:
    """真实观测到的 agent 位移（格）。多个 agent 槽取第一个；无则 (0,0)。"""
    idx = _agent_slots(s_row, m_row)
    if len(idx) == 0:
        return (0, 0)
    span = max(1.0, float(sz - 1))
    i = int(idx[0])
    dx = int(round((s2_row[i, N_TYPES] - s_row[i, N_TYPES]) * span))
    dy = int(round((s2_row[i, N_TYPES + 1] - s_row[i, N_TYPES + 1]) * span))
    return (dx, dy)


def _eval_world(world: str, steps: int, seed: int, sess) -> dict:
    np.random.seed(seed)
    rows = GEN.gen_world(world, steps, seed=seed)
    if len(rows) < 8:
        return {"world": world, "n": len(rows), "error": "too few rows"}

    order = np.random.default_rng(seed).permutation(len(rows))
    rows = [rows[int(i)] for i in order]

    s = _stack(rows, "s"); m = _stack(rows, "m")
    s2 = _stack(rows, "s2"); m2 = _stack(rows, "m2")
    g = np.stack([BSM._grid_of(r, "g") for r in rows])
    g2 = np.stack([BSM._grid_of(r, "g2") for r in rows])
    eff = np.asarray([r["eff"] for r in rows], np.int64)
    sel = np.asarray([r["sel"] for r in rows], np.int64)
    arg = np.asarray([r["arg"] for r in rows], np.int64)
    avail = _stack(rows, "avail")
    szv = np.asarray([r["sz"] for r in rows], np.int64)
    gid = np.full(len(rows), GEN.GIDS.get(world, -1), np.int64)

    # 构造符号 oracle 的 s 通道（其余通道照抄）。非 translate/agent 的世界
    # （hanoi 的 place/coord、sudoku4 的填数）没有"移动 agent"语义，
    # 只测 copy_s 与 exact 的差——即该世界检索口径的信息上限（headroom）。
    shift = world in SHIFT_WORLDS
    s_rule = s.copy(); s_peek = s.copy()
    if shift:
        for i in range(len(rows)):
            dx, dy = DIR_DXY.get(int(arg[i]), (0, 0))
            s_rule[i] = _shift_agent(s[i], m[i], int(szv[i]), dx, dy)
            tdx, tdy = _true_shift(s[i], m[i], s2[i], int(szv[i]))
            s_peek[i] = _shift_agent(s[i], m[i], int(szv[i]), tdx, tdy)

    keys = ["copy_s", "oracle_exact"] + (["oracle_rule", "oracle_peek"] if shift else [])
    hits = {k: [] for k in keys}
    dz_norm, dp_norm = [], []
    for i in range(0, len(rows), BSM.BATCH):
        sl = slice(i, min(i + BSM.BATCH, len(rows)))
        if sl.stop - sl.start < 8:
            continue
        nb = sl.stop - sl.start
        zeros_a = np.zeros(nb, np.int64)
        zeros_v = np.zeros_like(avail[sl])

        def _z(sc, mc, gc):
            return BSM._forward(sess, BSM._feed(
                sc, mc, gc, gid[sl], zeros_a, zeros_a, zeros_a, zeros_v, szv[sl]))["z"]

        z_true = _z(s[sl], m[sl], g[sl])
        z2 = _z(s2[sl], m2[sl], g2[sl])
        hits["copy_s"].append(BSM._top1_hits(z_true, z2))
        hits["oracle_exact"].append(BSM._top1_hits(z2, z2))
        if shift:
            hits["oracle_rule"].append(BSM._top1_hits(_z(s_rule[sl], m[sl], g[sl]), z2))
            zp = _z(s_peek[sl], m[sl], g[sl])
            hits["oracle_peek"].append(BSM._top1_hits(zp, z2))
            dp_norm.append(np.linalg.norm(zp - z_true, axis=1))
        dz_norm.append(np.linalg.norm(z2 - z_true, axis=1))

    out = {"world": world, "n": 0}
    top1 = {}
    for k, v in hits.items():
        hm = np.concatenate(v) if v else np.zeros(0, bool)
        top1[k] = float(hm.mean()) if len(hm) else None
        out["n"] = int(len(hm))
    base = top1["copy_s"] or 0.0
    out.update({
        "copy_s": round(base, 4),
        "oracle_rule": (None if top1.get("oracle_rule") is None
                        else round(top1["oracle_rule"], 4)),
        "oracle_peek": (None if top1.get("oracle_peek") is None
                        else round(top1["oracle_peek"], 4)),
        "oracle_exact": round(top1["oracle_exact"] or 0, 4),
        "lift_rule": (None if top1.get("oracle_rule") is None
                      else round(top1["oracle_rule"] - base, 4)),
        "lift_peek": (None if top1.get("oracle_peek") is None
                      else round(top1["oracle_peek"] - base, 4)),
        # 通用 headroom：exact − copy_s（该世界检索口径能提供的最大 lift）
        "headroom": round((top1["oracle_exact"] or 0) - base, 4),
        "true_delta_norm": round(float(np.concatenate(dz_norm).mean()), 4),
        "peek_delta_norm": (None if not dp_norm
                            else round(float(np.concatenate(dp_norm).mean()), 4)),
    })
    out["peek_over_true"] = (None if out["peek_delta_norm"] is None else
                             round(out["peek_delta_norm"]
                                   / max(1e-8, out["true_delta_norm"]), 4))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="dungeon,sokoban,minesweeper")
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "training/trace/analysis"
                                        "/oracle_ceiling/oracle_ceiling.json"))
    args = ap.parse_args()

    op = OnnxPredictor()
    if not op.available():
        print("SKIP | onnxruntime 或 trace_w.onnx 缺失")
        return 2
    sess = op.rt.session()

    worlds = [w.strip() for w in args.worlds.split(",") if w.strip()]
    rep = {"onnx": str(op.path), "samples": args.samples, "seed": args.seed,
           "worlds": {}}
    print(f"{'world':<12}{'copy_s':>9}{'rule':>9}{'peek':>9}{'exact':>9}"
          f"{'lift_peek':>11}{'headroom':>10}")
    for w in worlds:
        r = _eval_world(w, args.samples, args.seed, sess)
        rep["worlds"][w] = r
        if "error" in r:
            print(f"{w:<12} {r['error']}")
            continue
        fmt = lambda x: ("   -" if x is None else f"{x:>8.4f}")  # noqa: E731
        print(f"{w:<12}{r['copy_s']:>9.4f}{fmt(r['oracle_rule'])}{fmt(r['oracle_peek'])}"
              f"{r['oracle_exact']:>9.4f}{fmt(r['lift_peek'])}{r['headroom']:>10.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n已写", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
