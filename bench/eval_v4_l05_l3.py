#!/usr/bin/env python3
"""v4 L0.5 决策价值增益 β 与 L3 样本效率比 η 闭环评测台（2026-12-18）。

对齐 `docs/v4_1_jepa.md` §九 A 与 `docs/训练任务书-v4.3-训练侧收口-2026-12-17.md` §2：
  1. L0.5 决策价值增益 β：
     - 跨 5 个世界（dungeon + 4 个 Test-LOWO：minesweeper / sokoban / auction / hanoi）
     - 同随机种子配对跑 N 局，对比：
         W-ON     : 单次 enc_v4 + 批量 w_pred_v4 前滚 ẑ_{t+1}(a) = z_t + Δ̂z(a)，
                    由纯 NumPy 在线可塑 ValueHead(128d) 打分 V(ẑ_{t+1}(a)) 选动作
                    （零冻结 reward 头；真实一步结算后用 TD(0)/LMS 在线更新 ValueHead）
         W-OFF    : 屏蔽 W，同探索率 ε 均匀随机选合法动作（纯先验基线）
         RAND-ENC : 同架构 128d 随机投影编码器 + 动作线性映射 + 同款在线 ValueHead
                    （L3 对照：测预训练四 ONNX 表征相对随机初始化的样本效率比 η_L3）
     - 指标：配对回报差 ΔR_i = R_i^(W) − R_i^(no-W)，均值 β = E[ΔR]，
       2,000 次配对 bootstrap 95% CI（判据：至少 4/5 世界 β > 0 且 CI 下界 > 0）。
  2. L3 样本效率比 η_L3：
     - 对比 W-ON（预训练 W + 在线 FastWeight/ValueHead）vs RAND-ENC（随机初始化同维读出）
       达到目标回报阈值 R* 所需的交互步数比 η_L3 = steps(rand) / steps(pretrained)，
       同时报告全期均回报差（避免阈值未达时信息丢失）。

纯只读评测：不改权重、不写生产库。
用法：python3 bench/eval_v4_l05_l3.py [--games 100] [--max-steps 60] [--out path.json]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import fast_weight as FW                        # noqa: E402
from mk import trace_adapter as TA                      # noqa: E402
from mk import trace_runtime as TR                      # noqa: E402
from mk import world as WMOD                            # noqa: E402
from mk.kernel import MiniKernel                        # noqa: E402

WORLDS = ("dungeon", "minesweeper", "sokoban", "auction", "hanoi")


def _boot_ci(diffs: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    d = np.asarray(diffs, dtype=np.float64)
    if len(d) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    ms = d[idx].mean(axis=1)
    return float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def _reward(r: dict | None) -> float:
    """统一每拍回报口径（沿用 bench_decision_ab._reward）：delta 优先，否则终局胜1/负0。"""
    if not isinstance(r, dict):
        return 0.0
    if "delta" in r and r["delta"] is not None:
        return float(r["delta"])
    if r.get("run_done"):
        return 1.0 if r.get("won") else 0.0
    return 0.0


class _RandProjW:
    """L3 对照臂：同 128d 潜空间的随机固定投影（零预训练知识，相同 ValueHead 学习规则）。"""

    def __init__(self, seed: int = 20261218):
        rng = np.random.default_rng(seed)
        self.W_x = (rng.standard_normal((32, 128)) / np.sqrt(32.0)).astype(np.float32)
        self.W_a = (rng.standard_normal((64, 128)) / np.sqrt(64.0)).astype(np.float32)

    def encode_z(self, enc: dict) -> np.ndarray:
        X = np.asarray(enc["X"], np.float32)[0]
        m = np.asarray(enc["mask"], np.float32)[0]
        cnt = max(1.0, float(m.sum()))
        pooled = (X * m[:, None]).sum(axis=0) / cnt
        return np.tanh(pooled @ self.W_x).astype(np.float32)

    def next_z_batch(self, z: np.ndarray, ca_batch: np.ndarray) -> np.ndarray:
        return (z[None, :] + 0.5 * np.tanh(ca_batch @ self.W_a)).astype(np.float32)


def _init_world(k: MiniKernel, wmod, world: str, seed: int):
    random.seed(seed)
    if world == "dungeon":
        k.kv_set("dungeon.seed", str(seed))
        k.kv_set("dungeon.seed_n", "0")
    st = wmod._new_state(k)
    wmod._save(k, st)
    return st


def _run_world_arm(world: str, arm: str, *, rt: TR.FourOnnxRuntime | None,
                   rand_w: _RandProjW | None, n_games: int, max_steps: int,
                   seed0: int, eps: float = 0.15, max_cands: int = 16) -> dict:
    """单臂连续玩 n_games 局（共享在线 ValueHead + FastWeight，按固定种子开局）。"""
    wmod = WMOD.load(world)
    sem_fn = getattr(wmod, "semantics", None)
    vh = FW.ValueHead(zdim=TR.Z_DIM_V4, lr=0.15, decay=0.995)
    fw = FW.FastWeight(zdim=TR.Z_DIM_V4) if arm == "w_on" else None
    zr = np.zeros((1, TR.M_SLOTS_V4, TR.D_SLOT_V4), np.float32)
    b40 = np.zeros((1, 3), np.float32)

    returns = []
    wins = []
    steps_per_game = []
    cum_steps = 0
    total_w_calls = 0

    for g in range(n_games):
        k = MiniKernel(":memory:")
        try:
            gseed = seed0 + g * 97
            _init_world(k, wmod, world, gseed)
            rng = random.Random(gseed * 13 + 7)
            TA.v4_reset_tokens()
            ep_ret = 0.0
            ep_won = 0
            ep_steps = 0
            for t in range(max_steps):
                st = wmod._load(k)
                affs = wmod.affordances(k)
                if not affs:
                    break
                aids = [str(a["id"]) for a in affs if a.get("id")]
                if not aids:
                    break
                if len(aids) > max_cands:
                    cand_aids = rng.sample(aids, max_cands)
                else:
                    cand_aids = aids

                chosen = None
                z_cur = None
                z_hat_chosen = None

                if arm == "w_off" or rng.random() < eps:
                    chosen = rng.choice(cand_aids)
                    if arm in ("w_on", "rand_enc"):
                        sem0 = sem_fn(chosen) if callable(sem_fn) else None
                        enc0 = TA.encode(st, chosen, world=world, sem=sem0,
                                         affordances=affs, step=t)
                        if "X" in enc0:
                            if arm == "w_on" and rt is not None:
                                e0 = rt.encode({"X": enc0["X"], "mask": enc0["mask"],
                                                "Delta_O": enc0["Delta_O"],
                                                "S_hat": zr, "b4_field": b40})
                                z_cur = e0["z"][0]
                                w0 = rt.predict(e0["S"], e0["z"], enc0["c_a"])
                                z_hat_chosen = z_cur + w0["dz"][0]
                            elif rand_w is not None:
                                z_cur = rand_w.encode_z(enc0)
                                z_hat_chosen = rand_w.next_z_batch(
                                    z_cur, np.asarray(enc0["c_a"], np.float32))[0]
                else:
                    # 编码当前状态 1 次 + 批算所有候选动作的 c_a 与下一步 ẑ(a)
                    sem0 = sem_fn(cand_aids[0]) if callable(sem_fn) else None
                    enc0 = TA.encode(st, cand_aids[0], world=world, sem=sem0,
                                     affordances=affs, step=t)
                    if "X" in enc0:
                        cas = [np.asarray(enc0["c_a"], np.float32).reshape(-1)]
                        for aid in cand_aids[1:]:
                            sem_i = sem_fn(aid) if callable(sem_fn) else None
                            enc_i = TA.encode(st, aid, world=world, sem=sem_i,
                                              affordances=affs, step=t,
                                              tokens_advance=False)
                            cas.append(np.asarray(enc_i["c_a"], np.float32).reshape(-1))
                        ca_b = np.stack(cas, axis=0)
                        K = len(cand_aids)
                        if arm == "w_on" and rt is not None:
                            e0 = rt.encode({"X": enc0["X"], "mask": enc0["mask"],
                                            "Delta_O": enc0["Delta_O"],
                                            "S_hat": zr, "b4_field": b40})
                            S_b = np.repeat(e0["S"], K, axis=0)
                            z_b = np.repeat(e0["z"], K, axis=0)
                            w_b = rt.predict(S_b, z_b, ca_b)
                            z_hats = z_b + w_b["dz"]
                            if fw is not None and fw.n > 0:
                                z_hats = fw.apply(z_hats)
                            z_cur = e0["z"][0]
                            total_w_calls += 1
                        else:
                            z_cur = rand_w.encode_z(enc0)
                            z_hats = rand_w.next_z_batch(z_cur, ca_b)
                        # 用在线 ValueHead 打分；冷启动未热身时回退均匀
                        scores = [vh.predict(zh) for zh in z_hats]
                        if all(sc is not None for sc in scores):
                            best_i = int(np.argmax(scores))
                        else:
                            best_i = rng.randrange(K)
                        chosen = cand_aids[best_i]
                        z_hat_chosen = z_hats[best_i]
                    else:
                        chosen = rng.choice(cand_aids)

                try:
                    res = wmod.apply(k, chosen)
                except Exception:
                    break
                r = _reward(res)
                ep_ret += r
                ep_steps += 1
                cum_steps += 1
                done = bool(isinstance(res, dict) and res.get("run_done"))
                if done and res.get("won"):
                    ep_won = 1

                # 真实一步结算 → 编码真实下一状态 z_{t+1} → 在线更新 ValueHead + FastWeight
                if arm in ("w_on", "rand_enc"):
                    st2 = wmod._load(k)
                    if isinstance(st2, dict) and st2:
                        affs2 = wmod.affordances(k) or affs
                        aid2 = str(affs2[0]["id"]) if affs2 and affs2[0].get("id") else chosen
                        sem2 = sem_fn(aid2) if callable(sem_fn) else None
                        enc2 = TA.encode(st2, aid2, world=world, sem=sem2,
                                         affordances=affs2, step=t + 1,
                                         tokens_advance=False)
                        if "X" in enc2:
                            if arm == "w_on" and rt is not None:
                                e2 = rt.encode({"X": enc2["X"], "mask": enc2["mask"],
                                                "Delta_O": enc2["Delta_O"],
                                                "S_hat": zr, "b4_field": b40})
                                z_next = e2["z"][0]
                            else:
                                z_next = rand_w.encode_z(enc2)
                            v_nxt = 0.0 if done else (vh.predict(z_next) or 0.0)
                            vh.update(z_next, r, 0.9 * v_nxt)
                            if fw is not None and z_hat_chosen is not None:
                                fw.update(z_hat_chosen[None, :], z_next[None, :])
                if done:
                    break
            returns.append(ep_ret)
            wins.append(ep_won)
            steps_per_game.append(ep_steps)
        finally:
            k.close()

    return {
        "arm": arm,
        "returns": returns,
        "wins": wins,
        "steps_per_game": steps_per_game,
        "mean_return": round(float(np.mean(returns)), 4),
        "win_rate": round(float(np.mean(wins)), 4),
        "total_steps": int(cum_steps),
        "w_calls": int(total_w_calls),
    }


def _steps_to_target(returns: list[float], steps: list[int], target: float,
                     win: int = 10) -> int | None:
    """滑动窗口 win 局均回报首次 >= target 时的累计交互步数；未达返回 None。"""
    if len(returns) < win:
        return None
    c_steps = np.cumsum(steps)
    for i in range(win - 1, len(returns)):
        if float(np.mean(returns[i - win + 1:i + 1])) >= target:
            return int(c_steps[i])
    return None


def eval_bundle(model_dir: str, *, worlds=WORLDS, n_games: int = 80,
                max_steps: int = 60, seed0: int = 1000) -> dict:
    rt = TR.FourOnnxRuntime(model_dir=model_dir)
    ok, why, info = rt.validation()
    if not ok:
        return {"error": f"validate failed: {why}", "model_dir": model_dir}
    rand_w = _RandProjW(seed=20261218)
    by_world = {}
    n_l05_pass = 0
    for wi, w in enumerate(worlds):
        t0 = time.time()
        ws = seed0 + wi * 10000
        a_on = _run_world_arm(w, "w_on", rt=rt, rand_w=None,
                              n_games=n_games, max_steps=max_steps, seed0=ws)
        a_off = _run_world_arm(w, "w_off", rt=None, rand_w=None,
                               n_games=n_games, max_steps=max_steps, seed0=ws)
        a_rnd = _run_world_arm(w, "rand_enc", rt=None, rand_w=rand_w,
                               n_games=n_games, max_steps=max_steps, seed0=ws)
        diffs_off = np.asarray(a_on["returns"]) - np.asarray(a_off["returns"])
        beta_off = float(diffs_off.mean())
        ci_off = _boot_ci(diffs_off, seed=wi)
        l05_pass = bool(beta_off > 0.0 and ci_off[0] > 0.0)
        if l05_pass:
            n_l05_pass += 1

        diffs_rnd = np.asarray(a_on["returns"]) - np.asarray(a_rnd["returns"])
        beta_rnd = float(diffs_rnd.mean())
        ci_rnd = _boot_ci(diffs_rnd, seed=wi + 100)

        # L3 样本效率比：目标阈值 R* 取两臂里较高尾段与随机基线的中点（保证非退化）
        r_star = max(a_off["mean_return"] + 0.05,
                     0.5 * (a_off["mean_return"] + max(a_on["mean_return"], a_rnd["mean_return"])))
        s_on = _steps_to_target(a_on["returns"], a_on["steps_per_game"], r_star)
        s_rnd = _steps_to_target(a_rnd["returns"], a_rnd["steps_per_game"], r_star)
        eta_l3 = (round(float(s_rnd) / float(s_on), 3)
                  if (s_on is not None and s_rnd is not None and s_on > 0) else None)

        by_world[w] = {
            "n_games": n_games,
            "w_on_mean_return": a_on["mean_return"],
            "w_off_mean_return": a_off["mean_return"],
            "rand_enc_mean_return": a_rnd["mean_return"],
            "w_on_win_rate": a_on["win_rate"],
            "w_off_win_rate": a_off["win_rate"],
            "rand_enc_win_rate": a_rnd["win_rate"],
            "L05_beta_vs_noW": round(beta_off, 4),
            "L05_ci95_vs_noW": [round(ci_off[0], 4), round(ci_off[1], 4)],
            "L05_pass": l05_pass,
            "L3_beta_vs_randEnc": round(beta_rnd, 4),
            "L3_ci95_vs_randEnc": [round(ci_rnd[0], 4), round(ci_rnd[1], 4)],
            "L3_r_star": round(r_star, 4),
            "L3_steps_w_on": s_on,
            "L3_steps_rand_enc": s_rnd,
            "L3_eta": eta_l3,
            "sec": round(time.time() - t0, 2),
        }
        print(f"  [{Path(model_dir).name:20s}] {w:12s} W={a_on['mean_return']:+.3f} "
              f"noW={a_off['mean_return']:+.3f} rand={a_rnd['mean_return']:+.3f} | "
              f"β={beta_off:+.4f} CI[{ci_off[0]:+.4f},{ci_off[1]:+.4f}] "
              f"{'PASS' if l05_pass else 'FAIL'} | η_L3={eta_l3}", flush=True)

    return {
        "model_dir": model_dir,
        "epoch_id": info.get("epoch_id", ""),
        "n_games_per_world": n_games,
        "max_steps": max_steps,
        "L05_worlds_passed": f"{n_l05_pass}/{len(worlds)}",
        "L05_gate_pass_4of5": bool(n_l05_pass >= 4),
        "by_world": by_world,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+",
                    default=[str(ROOT / "models"),
                             str(ROOT / "models/backup_v7b_20261217")])
    ap.add_argument("--games", type=int, default=80)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    t0 = time.time()
    res = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "bundles": []}
    for d in args.dirs:
        if Path(d).is_dir():
            print(f"▶ 评测 bundle: {d}", flush=True)
            res["bundles"].append(eval_bundle(d, n_games=args.games, max_steps=args.max_steps))
    res["total_sec"] = round(time.time() - t0, 2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved →", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
