#!/usr/bin/env python3
"""v361 · 剩余 V3/V4/V5 缺口：① VERIFY 拦截接推演主环；② 因果 rt 误差口径对齐
（纯 W 预测 z+dz，不含 Delta read）与 S 标定诊断；③ daynight 兼容层声明。

运行：python3 tests/test_v361_verify_and_rt_calib.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import action_circuit as _ac                    # noqa: E402
from mk import mind_loop                               # noqa: E402
from mk import reflexive as rx                         # noqa: E402
from mk import trace_adapter as TA                     # noqa: E402
from mk import wso_views as wv                         # noqa: E402
from mk.kernel import MiniKernel                       # noqa: E402
from mk.worlds import dungeon as _dungeon              # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def test_verify_focus_wiring() -> None:
    print("\n─── ① VERIFY 拦截接推演主环 ───")
    k = MiniKernel(":memory:")
    P = _ac.Proposal
    winner = P("bandit", "move:s", 0.5, "w")
    # 推演第一步认定的焦点（key）= move:e，实际胜者 = move:s → 不一致
    out: dict = {}
    r = mind_loop._reflexive_verify(k, {"steps": [{"key": "move:e"}]}, winner, out)
    check("推演焦点 ≠ 实际胜者 → hijack 事件（verify/probe）",
          r is not None and r["expected"] == "move:e" and r["observed"] == "move:s"
          and r["action"] == "verify" and r["probe"] is True, r)
    ev = rx.of(k).events
    check("落 v4_reflexive（kind=hijack）",
          any(e["kind"] == "hijack" for e in ev), [e["kind"] for e in ev])
    n = k.db.execute("SELECT COUNT(*) FROM v4_reflexive WHERE kind='hijack'").fetchone()[0]
    check("hijack 写库", n >= 1, n)
    # 一致 → 不记
    out2: dict = {}
    r2 = mind_loop._reflexive_verify(k, {"steps": [{"key": "move:s"}]}, winner, out2)
    check("焦点一致 → 不记", r2 is None and "reflexive_verify" not in out2)
    # 无推演/无 key → 不记
    check("无推演（pre=None/空 steps）→ 安全返回 None",
          mind_loop._reflexive_verify(k, None, winner, {}) is None
          and mind_loop._reflexive_verify(k, {}, winner, {}) is None
          and mind_loop._reflexive_verify(k, {"steps": []}, winner, {}) is None)
    k.close()


def test_rt_err_pure_w_pred() -> None:
    print("\n─── ② 因果 rt 误差口径 = 纯 W 预测 z+dz（训练 build_rt_v4 同口径） ───")
    board = wv.ViewBoard()
    TA.v4_reset_tokens()
    st0 = {"map": {"player": (3, 3), "portal": (6, 2), "monster": (5, 3),
                   "golds": [(2, 3)], "walls": [(2, 2), (3, 2), (4, 2)]}, "mhp": 20, "hp": 20}
    st1 = {"map": dict(st0["map"], player=(4, 3)), "mhp": 20, "hp": 20}
    e0 = TA.encode(st0, "move:e", world="dungeon", sem=_dungeon.semantics("move:e"))
    v0 = board.observe(e0, e0["c_a"])
    prev_w = v0["W"]["z_plus_dz"].copy()
    prev_full = v0["W"]["z_next_hat"].copy()
    e1 = TA.encode(st1, "move:e", world="dungeon", sem=_dungeon.semantics("move:e"))
    v1 = board.observe(e1, e1["c_a"])
    z1 = v1["W"]["z"]
    err_pure = float(np.linalg.norm(z1 - prev_w))
    check("err_prev = ‖z − 上一拍纯 z+dz‖（不是含 Delta read 的 z_next_hat）",
          abs(float(board.err_prev) - err_pure) < 1e-3,
          (round(float(board.err_prev), 3), round(err_pure, 3)))
    check("_prev_w_z == 本拍 z+dz（供下拍用）",
          np.allclose(board._prev_w_z, v1["W"]["z_plus_dz"], atol=1e-6))
    # 持续几步：M 写入后 read 项非零 → z_next_hat ≠ z+dz（但 err 仍用纯 z+dz）
    diffs = []
    for i in range(4):
        stx = {"map": dict(st0["map"], player=(3 + i, 3)), "mhp": 20, "hp": 20}
        ex = TA.encode(stx, "move:e", world="dungeon", sem=_dungeon.semantics("move:e"))
        vx = board.observe(ex, ex["c_a"])
        diffs.append(float(np.linalg.norm(vx["W"]["z_next_hat"] - vx["W"]["z_plus_dz"])))
    check("Delta 记忆在岗：z_next_hat 含 read 项（与 z+dz 有差）",
          max(diffs) > 1e-4, [round(x, 3) for x in diffs])
    # 落盘续接
    st = board.to_state()
    b2 = wv.ViewBoard.from_state(st)
    check("to_state/from_state 带 prev_w_z", b2._prev_w_z is not None
          and np.allclose(b2._prev_w_z, board._prev_w_z, atol=1e-6))


def test_s_calib_diagnostic() -> None:
    print("\n─── ③ S 标定诊断（真实 dungeon 走 30 步）───")
    k = MiniKernel(":memory:")
    k.kv_set("dungeon.seed", "7")
    k.kv_set("dungeon.seed_n", "0")
    if not _dungeon._load(k):
        _dungeon._save(k, _dungeon._new_state(k))
    board = wv.ViewBoard()
    TA.v4_reset_tokens()
    import random
    rng = random.Random(0)
    res, pr, pe, dzn = [], [], [], []
    for _ in range(30):
        st = _dungeon._load(k)
        affs = _dungeon.affordances(k)
        aid = rng.choice([a["id"] for a in affs])
        enc = TA.encode(st, aid, world="dungeon", sem=_dungeon.semantics(aid),
                        affordances=affs)
        v = board.observe(enc, enc["c_a"])
        res.append(float(v["W"]["residual"]))
        dzn.append(float(np.linalg.norm(v["W"]["dz"])))
        pr.append(float(v["S"]["p_reliable"]))
        pe.append(float(v["S"]["p_effect"]))
        try:
            _dungeon.apply(k, aid)
        except Exception:                                  # noqa: BLE001
            pass
    m = float(np.mean(res[1:]))
    dzm = float(np.mean(dzn[1:]))
    ratio = m / max(dzm, 1e-6)
    # 口径守卫（尺度无关）：err 必须与「模型自身的预测增量 ‖dz‖」同量级。
    # 旧门限「err 均值 < 60」是 v7b 尺度（err≈39 / dz≈36）；E16 的 dz 放大约 2×（离线 swap
    # pred_delta_norm 65.4，v7b 时代 25.3），实测 err≈73 / dz≈73，比值仍≈1.0。
    # 混进 Delta read 的旧 bug 会把比值推到 ≈1.9（v7b 实测），故用比值而非绝对值。
    check("因果误差与模型自身预测增量同量级（‖err‖/‖dz‖ < 1.5；绝对值随模型尺度）",
          ratio < 1.5 and m > 0.0, (round(m, 1), round(dzm, 1), round(ratio, 3)))
    check("p_effect 正常活跃（均值 > 0.5）", float(np.mean(pe)) > 0.5, round(float(np.mean(pe)), 3))
    # p_reliable 实测近 0（v7b 评测自承 in_dist 低可靠率 58% + 这里 OOD 风险）——如实记录，不伪造
    check("p_reliable 如实近 0（不伪造；S 由 conf 连续收缩 → 自动弱化）",
          float(np.mean(pr)) < 0.05, round(float(np.mean(pr)), 4))
    k.close()


def test_daynight_compat_note() -> None:
    print("\n─── ④ daynight 墙钟降兼容观察层 ───")
    src = (ROOT / "core/mk/daynight.py").read_text(encoding="utf-8")
    check("daynight 头注声明：墙钟只作兼容观察层，睡眠判据是事件驱动",
          "兼容观察层" in src[:400] and "kernel_homeo" in src[:400])
    rsrc = (ROOT / "core/mk/resident.py").read_text(encoding="utf-8")
    check("resident 事件睡眠优先于墙钟相位（should_sleep → phase=night）",
          "should_sleep" in rsrc and 'phase = "night"' in rsrc)


def main() -> int:
    for fn in (test_verify_focus_wiring, test_rt_err_pure_w_pred,
               test_s_calib_diagnostic, test_daynight_compat_note):
        fn()
    print(f"\nv361 VERIFY/rt 口径/S 诊断: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
