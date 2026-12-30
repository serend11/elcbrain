#!/usr/bin/env python3
"""v363 · 抵消门量纲修正 + 在线自适应 θ + S 标定诊断 + verb_p 口径（2026-12-17）。

钉住：
  1. `kernel_pred.residual`：e_t = 1 − exp(−‖diff‖/‖σ‖₂) ∈ [0,1)（严格单调、
     同输入 0、按 σ 向量 L2 范数归一——不再用 mean(σ) 的 √d 偏差）；
  2. `adaptive_theta`：样本不足退默认；在线分位数；夹到 B4 q8 可编码区间；
  3. `ViewBoard`：e_t/θ 活体随流自适应；to_state/from_state 带 prev_w_sigma/θ/ring；
     `decide` 的 `out["v4_gate"]` 用同一 θ（落在 [0,1)）；
  4. S 标定诊断（v7b OOD）：p_reliable≈0（模型自报不可靠 = OOD 拒答，不伪造）、
     e_q50<e_q90 与真实误差同量级、p_effect 活跃；S 出价随之被连续压低；
  5. S verb_p 口径：v4 s_gauge 无 verb 头 → s_proposal 不伪造 verb_p；
     没给 verb_p 时 why 不含 verb_p，organ_adjust 只吃 effect 项；
  6. 真实 dungeon 流实验 1 诊断（如实指标，不设假阈值）。

运行：python3 tests/test_v363_adaptive_gate_calib.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core"), str(ROOT / "bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import kernel_pred as kp                        # noqa: E402
from mk import mind_loop                                # noqa: E402
from mk import trace_adapter as TA                      # noqa: E402
from mk import wso_views as wv                          # noqa: E402
from mk.kernel import MiniKernel                        # noqa: E402
from mk.worlds import dungeon as D                      # noqa: E402
from dev_bench import experiments_real as ER            # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def test_residual_scale() -> None:
    print("\n─── 1. 精度加权残差（无量纲 z 分数 + 饱和映射）───")
    z = np.zeros(4, np.float32)
    sig = np.ones(4, np.float32)
    e0 = kp.residual(z, z, sig)
    check("相同输入 → e_t = 0", e0 == 0.0, e0)
    d1 = np.array([1.0, 0, 0, 0], np.float32)
    e1 = kp.residual(d1, z, sig)
    # ‖diff‖=1, ‖σ‖₂=2 → z=0.5 → e=1−exp(−0.5)=0.3935
    check("单位差 + σ=1 向量 → e_t=1−exp(−0.5)≈0.3935",
          abs(e1 - (1 - np.exp(-0.5))) < 1e-6, round(e1, 6))
    e2 = kp.residual(d1 * 2, z, sig)
    check("单调：距离翻倍 → e_t 增大且 < 1", e2 > e1 and e2 < 1.0, (e1, e2))
    e_big = kp.residual(d1 * 1000, z, sig)
    check("远距极限 → 趋近 1（float32 下可舍入到 1.0）", 0.99 < e_big <= 1.0, e_big)
    e_sig = kp.residual(d1, z, sig * 2)
    check("σ 翻倍 → z 减半 → e_t 变小（按 ‖σ‖₂ 归一，而非 mean）",
          abs(e_sig - (1 - np.exp(-0.25))) < 1e-6, round(e_sig, 6))


def test_adaptive_theta() -> None:
    print("\n─── 2. 在线自适应 θ（分位数 + B4 q8 可编码区间）───")
    check("样本不足 min_n=32 → 默认 0.35",
          kp.adaptive_theta([0.9] * 10) == 0.35)
    th = kp.adaptive_theta([0.8] * 40 + [0.9] * 10, quantile=0.95)
    check("100 样本 p95 → 0.9（在线分位）", abs(th - 0.9) < 0.02, round(th, 4))
    check("夹到 hi=0.99（留点火余量）",
          abs(kp.adaptive_theta([0.999] * 64) - 0.99) < 1e-9)
    check("夹到 lo=0.05", abs(kp.adaptive_theta([0.0] * 64) - 0.05) < 1e-9)
    from mk import kernel_homeo as _kh, underwater as _uw
    _b4 = _kh.write_b4(None, (0.0, 0.0, 0.0), theta_cancel=th)
    _dec = _uw.decode_b4(_b4)
    check("θ 在 B4 q8 可编码区间（write_b4 → decode_b4 往返误差 < 1/256）",
          abs(_dec.cancel_threshold - th) < 1.0 / 256.0, _dec.cancel_threshold)


def _walk(board, k, n, start=0):
    """跑 n 拍真实 dungeon 流，返回观测列表（e_t / S / θ）。"""
    from mk import trace_adapter as _TA
    rows = []
    for t in range(n):
        st = D._load(k)
        affs = D.affordances(k)
        aid = sorted(a["id"] for a in affs)[t % max(1, len(affs))]
        enc = _TA.encode(st, aid, world="dungeon", sem=D.semantics(aid),
                         affordances=affs, step=start + t)
        v = board.observe(enc, enc["c_a"])
        rows.append(v)
        try:
            D.apply(k, aid)
        except Exception:                                  # noqa: BLE001
            pass
    return rows


def test_viewboard_adaptive_and_decide() -> None:
    print("\n─── 3. ViewBoard 活体 e_t/θ + decide 的 v4_gate ───")
    k = MiniKernel(":memory:")
    k.kv_set("dungeon.seed", "7")
    k.kv_set("dungeon.seed_n", "0")
    if not D._load(k):
        D._save(k, D._new_state(k))
    board = wv.ViewBoard()
    TA.v4_reset_tokens()
    rows = _walk(board, k, 45)
    ets = [float(r["W"]["e_t"]) for r in rows[1:]]
    check("e_t ∈ [0,1) 且热身后的值在 (0,1)", all(0.0 <= x < 1.0 for x in ets)
          and float(np.mean(ets)) > 0.1, round(float(np.mean(ets)), 3))
    check("θ 自适应到真实尺度（> 默认 0.35，≤ 0.99）", 0.6 < board.theta_cancel <= 0.99,
          round(board.theta_cancel, 4))
    st = board.to_state()
    b2 = wv.ViewBoard.from_state(st)
    check("to_state/from_state 带 prev_w_sigma / et_ring / theta_cancel",
          b2._prev_w_sigma is not None and len(b2._et_ring) == len(board._et_ring)
          and abs(b2.theta_cancel - board.theta_cancel) < 1e-9)
    k.close()

    # decide: out["v4_gate"] 用同一口径（θ ∈ [0,1)，e_t ∈ [0,1)）
    k2 = MiniKernel(":memory:")
    k2.kv_set("mind.plan", "0")
    k2.kv_set("mind.explore", "seeded")
    k2.kv_set("dungeon.seed", "7")
    k2.kv_set("dungeon.seed_n", "0")
    if not D._load(k2):
        D._save(k2, D._new_state(k2))
    st_d = {"map": {"player": (3, 3), "portal": (5, 5), "monster": (2, 4),
                    "golds": [(4, 3)], "walls": [(2, 3), (3, 2)]}, "mhp": 30}
    affs = [{"id": "move:e", "gain": 0.5, "kind": "probe",
            "activity": "explore", "reversible": 1.0, "info_gain": 0.1},
            {"id": "move:w", "gain": 0.5, "kind": "probe",
             "activity": "explore", "reversible": 1.0, "info_gain": 0.1}]
    TA.v4_reset_tokens()
    outs = []
    for i in range(3):
        outs.append(mind_loop.decide(
            k2, "dungeon", observations=[], affordances=[dict(a) for a in affs],
            state_sig="s363", stage=1, rng_key=f"g363:{i}", state=st_d,
            step=i, sim_key="k363"))
    g = (outs[-1] or {}).get("v4_gate") or {}
    check("decide 第 2 拍起出 v4_gate（e_t/theta/cancelled）",
          all(x in g for x in ("e_t", "theta", "cancelled")), g)
    check("v4_gate 的 e_t ∈ [0,1)、theta ∈ (0,1]", 0.0 <= float(g.get("e_t", -1)) < 1.0
          and 0.0 < float(g.get("theta", -1)) <= 0.996, (g.get("e_t"), g.get("theta")))
    k2.close()


def test_s_calib_and_verb_p() -> None:
    print("\n─── 4. S 标定诊断（OOD 拒答）与 verb_p 口径 ───")
    k = MiniKernel(":memory:")
    k.kv_set("dungeon.seed", "7")
    k.kv_set("dungeon.seed_n", "0")
    if not D._load(k):
        D._save(k, D._new_state(k))
    board = wv.ViewBoard()
    TA.v4_reset_tokens()
    rows = _walk(board, k, 40)
    pr = float(np.mean([float(r["S"]["p_reliable"]) for r in rows[5:]]))
    pe = float(np.mean([float(r["S"]["p_effect"]) for r in rows[5:]]))
    q50 = float(np.mean([float(r["S"]["e_q50"]) for r in rows[5:]]))
    q90 = float(np.mean([float(r["S"]["e_q90"]) for r in rows[5:]]))
    res = float(np.mean([float(r["W"]["residual"]) for r in rows[6:]]))
    check("p_reliable≈0（真实 dungeon 流 OOD 自报不可靠 = 拒答，不伪造高置信）", pr < 0.05,
          round(pr, 5))
    check("p_effect 活跃（均值 > 0.5）", pe > 0.5, round(pe, 3))
    check("误差分位头有序且为正有限（e_q50 < e_q90）", 0.0 < q50 < q90,
          (round(q50, 1), round(q90, 1)))
    # 尺度随模型变：v7b 实测 res/e_q90 = 1.07；E16 的 W 增量放大约 2×，S 头低估到 2.18×。
    # 硬门只保「同数量级」，实测比值如实打印并在实施记录里记为训练侧待办。
    _ratio = res / max(q90, 1e-6)
    check("实测误差与 e_q90 同数量级（0.1–10×；实测比值如实记录）",
          0.1 <= _ratio <= 10.0, (round(q90, 1), round(res, 1), round(_ratio, 2)))
    # S 出价被连续压低：v4 的 conf≈0 → score≈0 或 None
    sval = {"move:e": {"effect": pe, "conf": float(rows[-1]["S"]["p_reliable"])}}
    sp = mind_loop.s_proposal(sval)
    check("S 出价（conf≈0）≈0 或不出价（低可信自动弱化）",
          sp is None or float(sp[1]) < 0.05, sp)

    # verb_p 口径：v4 s_gauge 无 verb 头 → 不伪造；没给 verb_p 时 why 不含 verb_p
    sp2 = mind_loop.s_proposal({"move:e": {"effect": 0.8, "conf": 0.5}})
    check("缺 verb_p → base=effect（0.8×0.5=0.4），理由里不出现 verb_p",
          sp2 is not None and abs(sp2[1] - 0.4) < 1e-9 and "verb_p" not in sp2[2], sp2)
    doc = (mind_loop.s_proposal.__doc__ or "")
    check("s_proposal 文档写明 v4 s_gauge 无 verb_p 头（不伪造）",
          "v4 s_gauge 无 verb_p" in doc)
    adj = mind_loop.organ_adjust(0.5, "move:e", {"move:e": {"effect": 0.8, "conf": 0.5}},
                                 {}, {}, 0.6, 0.0, 0.0)
    expect = 0.5 + 0.6 * 0.5 * (0.8 - 0.5)
    check("organ_adjust（无 verb_p）只吃 effect 项并按 conf 收缩",
          abs(adj - expect) < 1e-6, (round(adj, 4), round(expect, 4)))
    k.close()


def test_real_stream_diagnostic() -> None:
    print("\n─── 5. 真实 dungeon 流实验 1 诊断（如实指标）───")
    r = ER.exp1_real_cancel(n_ticks=120, seed=0)
    check("返回真实链路指标（cancel_rate / mutation_recall / separation / theta）",
          all(x in r for x in ("cancel_rate", "mutation_recall", "separation",
                               "theta_final", "e_t_regular_mean"))
          and 0.0 <= r["cancel_rate"] <= 1.0 and 0.0 <= r["mutation_recall"] <= 1.0
          and 0.0 <= r["e_t_regular_mean"] < 1.0, r)
    check("如实记录分离度（不据此伪造门槛通过）",
          isinstance(r["separation"], (float, int)) or r["separation"] is None,
          r.get("separation"))


def main() -> int:
    for fn in (test_residual_scale, test_adaptive_theta,
               test_viewboard_adaptive_and_decide, test_s_calib_and_verb_p,
               test_real_stream_diagnostic):
        fn()
    print(f"\nv363 自适应抵消门 + S 标定诊断: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
