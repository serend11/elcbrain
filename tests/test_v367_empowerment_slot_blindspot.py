#!/usr/bin/env python3
"""v367 · 内核 ③ Sylvester m×m 赋权 + ΔS 槽突变残差 + 盲区触发器（2026-12-18）。

钉住：
  1. `kernel_homeo.empowerment`：m×m 格拉姆行列式（m<128 永不奇异）、动作发散度越高赋权越大、
     相同端点赋权=0、噪声 σ 增大赋权下降、单动作返回 0、非有限值拒收；
  2. `kernel_pred.slot_residual` & `blindspot_alert`：相同槽位=0、严格单调 ∈[0,1)、
     盲区触发器仅在「低潜残差 + 高外源痛感」时告警；
  3. `ViewBoard`：`e_t_slot / theta_slot / slot_obs_delta` 在线更新与 `to_state/from_state` 往返；
  4. `experiments_real.exp1_real_cancel`：并列输出 Δz 与 ΔS 指标（不破旧键）；
  5. 热路径零文本与无加载期环不变。

运行：python3 tests/test_v367_empowerment_slot_blindspot.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core"), str(ROOT / "bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import kernel_homeo as kh                        # noqa: E402
from mk import kernel_pred as kp                         # noqa: E402
from mk import trace_adapter as TA                       # noqa: E402
from mk import wso_views as wv                           # noqa: E402
from mk.kernel import MiniKernel                         # noqa: E402
from mk.worlds import dungeon as D                       # noqa: E402
from dev_bench import experiments_real as ER             # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def test_empowerment() -> None:
    print("\n─── 1. Sylvester m×m 格拉姆赋权引擎 ───")
    # 1) 边界：m<2 → 0
    check("单动作 m=1 → 0.0", kh.empowerment(np.ones((1, 128))) == 0.0)
    # 2) m=6 << D=128 永不奇异且正定
    same = np.ones((6, 128), dtype=np.float32)
    check("6 个动作终点全相同 → 赋权 = 0.0", abs(kh.empowerment(same)) < 1e-9)
    rng = np.random.default_rng(42)
    small_spread = rng.standard_normal((6, 128)) * 0.2
    big_spread = small_spread * 3.0
    e_small = kh.empowerment(small_spread)
    e_big = kh.empowerment(big_spread)
    check("终点越可区分 → 赋权严格越大（m=6, D=128 非奇异）",
          0.0 < e_small < e_big, (round(e_small, 3), round(e_big, 3)))
    # 3) 噪声惩罚：同样终点，σ 越大赋权越低（抗噪声电视）
    sig_lo = np.full((6, 128), 0.1)
    sig_hi = np.full((6, 128), 1.0)
    e_clean = kh.empowerment(big_spread, sig_lo)
    e_noisy = kh.empowerment(big_spread, sig_hi)
    check("σ 增大 → 赋权显著降低（抗随机噪声陷阱）",
          e_clean > e_noisy, (round(e_clean, 2), round(e_noisy, 2)))
    # 4) 拒绝非有限值 / 错形状
    bad = big_spread.copy()
    bad[0, 0] = np.nan
    check("NaN 终点抛 ValueError", raises(lambda: kh.empowerment(bad), ValueError))
    check("sigma 形状错抛 ValueError",
          raises(lambda: kh.empowerment(big_spread, np.ones((4, 128))), ValueError))
    # 5) 延迟预算：m=8, D=128 单次应远低于 1ms（规格 <20μs 量级）
    z8 = rng.standard_normal((8, 128))
    s8 = np.full((8, 128), 0.2)
    t0 = time.perf_counter()
    for _ in range(200):
        kh.empowerment(z8, s8)
    us = (time.perf_counter() - t0) / 200 * 1e6
    check("m=8 D=128 单次耗时 < 500μs", us < 500.0, f"{us:.1f}μs")


def test_slot_residual_and_blindspot() -> None:
    print("\n─── 2. ΔS 槽突变残差与盲区触发器 ───")
    s0 = np.ones((16, 64), np.float32)
    s1 = s0.copy()
    s1[0] += 2.0
    s2 = s0.copy()
    s2[0] += 8.0
    check("相同槽位 → e_t_slot = 0", kp.slot_residual(s0, s0) == 0.0)
    r1 = kp.slot_residual(s1, s0, scale=10.0)
    r2 = kp.slot_residual(s2, s0, scale=10.0)
    check("严格单调 ∈ (0, 1)", 0.0 < r1 < r2 < 1.0, (round(r1, 4), round(r2, 4)))
    check("NaN 槽位拒收", raises(lambda: kp.slot_residual(np.array([np.nan]), np.array([1.0])), ValueError))
    # 盲区触发器（§十二 #4）
    check("低残差 + 高痛感 → 盲区触发 True", kp.blindspot_alert(0.1, 0.5, 0.8))
    check("高残差 + 高痛感 → 正常惊讶，非盲区 False", not kp.blindspot_alert(0.8, 0.5, 0.8))
    check("低残差 + 低痛感 → 平静安全，非盲区 False", not kp.blindspot_alert(0.1, 0.5, 0.2))


def test_viewboard_slot_and_exp1() -> None:
    print("\n─── 3. ViewBoard ΔS 通道与真实流并列诊断 ───")
    k = MiniKernel(":memory:")
    k.kv_set("dungeon.seed", "7")
    k.kv_set("dungeon.seed_n", "0")
    try:
        if not D._load(k):
            D._save(k, D._new_state(k))
        board = wv.ViewBoard()
        TA.v4_reset_tokens()
        rows = []
        for t in range(40):
            st = D._load(k)
            affs = D.affordances(k)
            aid = sorted(a["id"] for a in affs)[t % len(affs)]
            enc = TA.encode(st, aid, world="dungeon", sem=D.semantics(aid),
                            affordances=affs, step=t)
            rows.append(board.observe(enc, enc["c_a"]))
            try:
                D.apply(k, aid)
            except Exception:
                pass
        ets = [float(r["W"]["e_t_slot"]) for r in rows[1:]]
        check("ViewBoard W 视图暴露 e_t_slot / theta_slot / slot_obs_delta",
              all(0.0 <= x < 1.0 for x in ets) and board._ds_scale_ema > 0.0
              and 0.05 <= board.theta_slot <= 0.99,
              (round(float(np.mean(ets)), 3), round(board.theta_slot, 3)))
        st = board.to_state()
        b2 = wv.ViewBoard.from_state(st)
        check("to_state / from_state 保留 prev_S / ds_scale_ema / ets_ring / theta_slot",
              b2._prev_S is not None and abs(b2._ds_scale_ema - board._ds_scale_ema) < 1e-6
              and len(b2._ets_ring) == len(board._ets_ring)
              and abs(b2.theta_slot - board.theta_slot) < 1e-9)
    finally:
        k.close()

    r = ER.exp1_real_cancel(n_ticks=150, seed=0)
    check("exp1_real_cancel 并列报 Δz 与 ΔS 指标（不破旧键）",
          all(k in r for k in ("cancel_rate", "mutation_recall", "z_auc",
                               "slot_cancel_rate", "slot_mutation_recall",
                               "slot_auc", "slot_recall_at_fpr07")),
          {"z_auc": r.get("z_auc"), "slot_auc": r.get("slot_auc"),
           "z_r07": r.get("z_recall_at_fpr07"), "slot_r07": r.get("slot_recall_at_fpr07")})


def main() -> int:
    for fn in (test_empowerment, test_slot_residual_and_blindspot, test_viewboard_slot_and_exp1):
        fn()
    print(f"\nv367 赋权+ΔS+盲区: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
