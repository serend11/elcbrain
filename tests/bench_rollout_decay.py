#!/usr/bin/env python3
"""v276 · 多步 rollout 的前置门：单步增量幅度与误差复合（B 该不该立项）。

为什么不直接写 rollout
----------------------
上一轮实测：W 的 `next` 增量幅度只有真实位移的 **1/11**（0.1638 vs 1.7970），
且 `cos(next−z, z2−z) = 0.0064`（几乎正交）。单步检索不受影响（只要 next 比
noop 更靠近 z2 就够了），但 k 步 rollout 会**收敛到不动点**：预测轨迹的位移
远小于真实位移，多步只会把"不动"重复 k 次。

本脚本把这件事量化成两条曲线（teacher-forced + 自由 rollout），按**预注册判据**决定

    k=4 时 fr_disp < 0.10（预测轨迹只有真实位移的 10%，即"衰减 >90%"）
      → 先修增量幅度，不要写 rollout
    k=4 时 fr_disp ≥ 0.30 且 fr_drift < 1.0
      → rollout 可用，B 立项

指标
----
  tf_ratio[k]  |next(z_k) − z_k| / |z_{k+1} − z_k|     单步增量幅度比（teacher-forced）
  tf_cos[k]    cos(next(z_k) − z_k, z_{k+1} − z_k)     单步增量方向
  fr_disp[k]   |ẑ_k − ẑ_0| / |z_k − z_0|               自由 rollout 的累计位移比
  fr_drift[k]  |ẑ_k − z_k| / |z_k − z_0|               自由 rollout 的归一化误差
  fr_cos[k]    cos(ẑ_k − ẑ_0, z_k − z_0)               累计位移方向

`z_t` 一律由真实状态编码得到（teacher）；`ẑ_{t+1} = latent_step(ẑ_t, a_t)`。
注意 `latent_step` 目前**没有导出到 ONNX**（导出图没有 z 输入）——所以即使
判据通过，B 还需要先给 ONNX 加 `latent_step` 入口。

用法：
  training/.venv311/bin/python tests/bench_rollout_decay.py \
      --ckpt training/trace/release_w77/w77.pt --world dungeon \
      --steps 3000 --segments 64 --horizon 8
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "training/trace"))
sys.path.insert(0, str(ROOT / "training/trace/scripts"))

import gen_multiverse_data as GEN                      # noqa: E402
import bench_trace_shadow_multi as BSM                 # noqa: E402
import bench_ceiling as BC                              # noqa: E402
from mk.kernel import MiniKernel                        # noqa: E402
from trace_p1 import model as M                         # noqa: E402
from trace_p1.model import W, load_w                    # noqa: E402
from trace_p1.schema import TYPES                       # noqa: E402

# 预注册判据（先写死，跑完不许改）
DECAY_BLOCK = 0.10      # k=4 时 fr_disp 低于此值 → 增量幅度倒塌，B 不立项
DISP_GO = 0.30          # k=4 时 fr_disp 至少要到这
DRIFT_GO = 1.00         # k=4 时 fr_drift 不得高于此值
DECIDE_K = 4


def _load_model(ckpt_path: Path) -> W:
    # 唯一构造路径：结构开关跟权重一起从 ckpt 读（旧 ckpt 缺 gate_floor，
    # 显式 strict_struct=False，否则 w51c 之前的权重会被拒绝加载）。
    return W.from_ckpt(ckpt_path, n_types=len(TYPES), strict_struct=False)


def _make_chains(world: str, n_chains: int, horizon: int, seed: int) -> list:
    """用世界模块造连续链，整条链复用**同一个 offset**。

    不能用 gen_world 的行直接拼链：dungeon 的编码默认「窗口跟着 agent 走」，
    所以第 i 行的 `s2`（旧窗口）与第 i+1 行的 `s`（新窗口）不是同一个坐标系，
    逐位对不上。正确做法与 bench_ceiling 一致：先编码起点得到 offset，
    此后每一步都用同一个 offset 编码（这也正是训练目标 z2 的口径）。
    """
    mod = BC._world_mod(world)
    k = MiniKernel(":memory:")
    if world in ("gomoku", "wordchain"):
        k.kv_set(f"{world}.on", "1")
    BC._init_state(mod, k)
    rng = np.random.default_rng(seed)
    chains: list = []
    guard, max_guard = 0, n_chains * 40 + 200
    while len(chains) < n_chains and guard < max_guard:
        guard += 1
        st0 = copy.deepcopy(mod._load(k) or {})
        if not st0:
            BC._init_state(mod, k)
            continue
        affs = mod.affordances(k) or []
        ids = [i for i in dict.fromkeys(str(a.get("id") or "") for a in affs) if i]
        moves = [i for i in ids if i.startswith("move:")]
        if len(moves) >= 2:
            ids = moves                     # 主要测位移：优先只用 move
        if len(ids) < 2:
            BC._init_state(mod, k)
            continue
        enc0 = GEN._enc_state(world, st0, affs)
        if enc0 is None:
            BC._init_state(mod, k)
            continue
        offset = enc0.get("offset")
        chain, acts, cur, ok = [enc0], [], st0, True
        for _t in range(horizon):
            aid = ids[int(rng.integers(len(ids)))]
            mod._save(k, copy.deepcopy(cur))
            try:
                mod.apply(k, aid)
                nxt = copy.deepcopy(mod._load(k) or {})
                enc = GEN._enc_state(world, nxt, [], offset=offset)
            except Exception:                                   # noqa: BLE001
                ok = False
                break
            if enc is None:
                ok = False
                break
            eff, sel, arg = BC._sem_ids(mod, world, aid)
            acts.append((eff, sel, arg))
            chain.append(enc)
            cur = nxt
        if ok and len(chain) == horizon + 1:
            chains.append((chain, acts))
        BC._advance(mod, k, cur, ids, rng)
    return chains


def _batches(chains: list, world: str, horizon: int):
    """把 [t][chain] 的状态与动作打成张量；t=0..horizon（含终点）。"""
    n = len(chains)
    gidv = GEN.GIDS.get(world, -1)
    szv = int(GEN.SIZES.get(world, 7))
    out = []
    for t in range(horizon + 1):
        s = torch.from_numpy(np.stack(
            [np.asarray(c[0][t]["s"], np.float32) for c in chains]))
        m = torch.from_numpy(np.stack(
            [np.asarray(c[0][t]["m"], np.float32) for c in chains]))
        g = torch.from_numpy(np.stack(
            [np.asarray(c[0][t]["g"], np.float32) for c in chains]))
        avail = torch.zeros((n, 9), dtype=torch.float32)
        sz = torch.full((n,), szv, dtype=torch.long)
        gid = torch.full((n,), gidv, dtype=torch.long)
        # 动作取第 t 步（预测 t → t+1）；终点只需要状态
        if t < horizon:
            eff = torch.tensor([c[1][t][0] for c in chains], dtype=torch.long)
            sel = torch.tensor([c[1][t][1] for c in chains], dtype=torch.long)
            arg = torch.tensor([c[1][t][2] for c in chains], dtype=torch.long)
        else:
            eff = torch.zeros(n, dtype=torch.long)
            sel = torch.zeros(n, dtype=torch.long)
            arg = torch.zeros(n, dtype=torch.long)
        sem = {"eff": eff, "sel": sel, "arg": arg, "avail": avail,
               "g": g, "gid": gid, "sz": sz}
        out.append((s, m, sem))
    return out


def run(ckpt: Path, world: str, steps: int, n_seg: int, horizon: int,
        seed: int) -> dict:
    w = _load_model(ckpt)
    chains = _make_chains(world, n_seg, horizon, seed)
    if len(chains) < 8:
        return {"error": f"连续链太少：{len(chains)}", "n_chains": len(chains)}

    packs = _batches(chains, world, horizon)
    zs, nxts = [], []
    with torch.no_grad():
        for t in range(horizon + 1):
            s, m, sem = packs[t]
            o = w(s, m, sem)
            zs.append(o["z"])
            nxts.append(o["next"])

        # 自由 rollout：ẑ_0 = z_0；ẑ_{t+1} = latent_step(ẑ_t, a_t)
        chain = [zs[0]]
        for t in range(horizon):
            sem = {kk: v for kk, v in packs[t][2].items()
                   if kk in ("eff", "sel", "arg")}
            z_next, _a = w.latent_step(chain[-1], sem)
            chain.append(z_next)

    def _n(x):
        return torch.linalg.norm(x, dim=-1)

    out = {"horizon": [], "n_chains": len(chains), "world_steps": steps}
    with torch.no_grad():
        for k in range(1, horizon + 1):
            dp = nxts[k - 1] - zs[k - 1]          # 预测增量（teacher-forced）
            dt = zs[k] - zs[k - 1]                # 真实增量
            dt0 = zs[k] - zs[0]
            pred_tot = chain[k] - chain[0]
            ndp, ndt, ndt0 = _n(dp), _n(dt), _n(dt0)
            # 逐样本比值在 |dt|≈0（撞墙/歇息、agent 回到原点）时会爆炸，
            # 所以一律用**均值之比**（分母不为 0，可解释），并单列 no-op 步占比。
            tf_ratio = (ndp.mean() / ndt.mean().clamp(min=1e-8)).item()
            tf_cos = torch.nn.functional.cosine_similarity(
                dp, dt, dim=-1).mean().item()
            fr_disp = (_n(pred_tot).mean() / ndt0.mean().clamp(min=1e-8)).item()
            fr_drift = (_n(chain[k] - zs[k]).mean()
                        / ndt0.mean().clamp(min=1e-8)).item()
            fr_cos = torch.nn.functional.cosine_similarity(
                pred_tot, dt0, dim=-1).mean().item()
            out["horizon"].append({
                "k": k,
                "tf_ratio": round(tf_ratio, 4),
                "tf_cos": round(tf_cos, 4),
                "fr_disp": round(fr_disp, 4),
                "fr_drift": round(fr_drift, 4),
                "fr_cos": round(fr_cos, 4),
                "tf_inc_mean": round(ndp.mean().item(), 4),
                "true_inc_mean": round(ndt.mean().item(), 4),
                "noop_step_ratio": round(
                    float((ndt < 0.05).float().mean().item()), 4),
            })

    row = next((h for h in out["horizon"] if h["k"] == DECIDE_K), None)
    if row is None:
        out["verdict"] = {"decision": "INCONCLUSIVE", "reason": "horizon < 4"}
    elif row["fr_disp"] < DECAY_BLOCK:
        out["verdict"] = {
            "decision": "BLOCK_B",
            "rule": f"k={DECIDE_K} fr_disp={row['fr_disp']} < {DECAY_BLOCK}",
            "reason": ("预测轨迹的累计位移不到真实的 10%：增量幅度倒塌，"
                       "多步只会把'不动'重复 k 次。先修增量幅度（loss 加权/残差尺度），"
                       "不要写 rollout。"),
        }
    elif row["fr_disp"] >= DISP_GO and row["fr_drift"] < DRIFT_GO:
        out["verdict"] = {
            "decision": "GO_B",
            "rule": (f"k={DECIDE_K} fr_disp={row['fr_disp']} ≥ {DISP_GO} "
                     f"且 fr_drift={row['fr_drift']} < {DRIFT_GO}"),
            "reason": "位移保真且误差有界 → 可以做 rollout（仍需先把 latent_step 导出到 ONNX）。",
        }
    else:
        out["verdict"] = {
            "decision": "HOLD",
            "rule": f"k={DECIDE_K} fr_disp={row['fr_disp']} fr_drift={row['fr_drift']}",
            "reason": "介于两条门之间：先把增量幅度与误差分别改进，再复测。",
        }
    out["prereg"] = {"decay_block": DECAY_BLOCK, "disp_go": DISP_GO,
                     "drift_go": DRIFT_GO, "decide_k": DECIDE_K}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "models/trace_w.pt"))
    ap.add_argument("--world", default="dungeon")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--segments", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "training/trace/analysis"
                                        "/rollout_decay/rollout_decay.json"))
    args = ap.parse_args()

    rep = run(Path(args.ckpt), args.world, args.steps, args.segments,
              args.horizon, args.seed)
    rep.update({"ckpt": str(args.ckpt), "world": args.world})
    if "error" in rep:
        print("FAIL |", rep["error"])
        return 2

    print(f"{'k':>3}{'tf_ratio':>10}{'tf_cos':>9}{'fr_disp':>9}"
          f"{'fr_drift':>10}{'fr_cos':>9}")
    for h in rep["horizon"]:
        print(f"{h['k']:>3}{h['tf_ratio']:>10.4f}{h['tf_cos']:>9.4f}"
              f"{h['fr_disp']:>9.4f}{h['fr_drift']:>10.4f}{h['fr_cos']:>9.4f}")
    v = rep["verdict"]
    print(f"\n判决：{v['decision']} | {v.get('rule', '')}\n{v.get('reason', '')}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n已写", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
