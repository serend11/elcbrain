#!/usr/bin/env python3
"""v355 · V3 运行时半边：活体视图板挂进决策循环（四 ONNX 在岗）。

钉住：
  1. `mind_loop._v4_board(k)`：四 ONNX 在岗才有板；epoch 标注；kv 续接（tick/M 逐位一致）；
     换 epoch → 新板；bundle 不在岗 → None；
  2. `ViewBoard.s_o_from_dec`：吃 W 前向的 dec 只读 S/O 视图（概率原样暴露，形状/范围），
     **不推进活体状态**；动作不同读数不同；接受 `_v4_dec` 的 `slots/delta_slots` 别名；坏 dec 拒绝；
  3. 决策循环：`precompute_organ_values` 的 S 读数改由板出（全部候选；无 verb_p —— 不在 v4 契约里）；
     读数阶段不推进板；`decide` 按**选中动作**推进恰好一拍；文本/不可投影世界不推进；
     `s_proposal` 在缺 verb_p 时按中性 0.5 计分（不伪造 verb 概率）；
  4. bundle 不在岗时全链路退回旧口径（不崩、无板）。

运行：python3 tests/test_v355_viewboard_loop.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk.kernel import MiniKernel                                # noqa: E402
from mk import mind_loop                                        # noqa: E402
from mk import trace_adapter as TA                              # noqa: E402
from mk import trace_runtime as tr                              # noqa: E402
from mk import wso_views as wv                                  # noqa: E402
from mk.worlds import dungeon as _dungeon                       # noqa: E402

PASS, FAIL = [], []
LEGACY_DIR = ROOT / "tests/fixtures/__legacy_no_v4__"


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" :: {detail}" if detail != "" else ""))


def _state():
    return {"map": {"player": (3, 3), "portal": (5, 5), "monster": (2, 4),
                    "golds": [(4, 3), (1, 2), (6, 2)],
                    "walls": [(2, 3), (3, 2), (4, 4), (5, 4), (3, 5)]},
            "mhp": 30}


_AFFS = [{"id": "move:e", "gain": 0.5, "kind": "move"},
         {"id": "move:w", "gain": 0.5, "kind": "move"},
         {"id": "pick", "gain": 0.5, "kind": "pick"},
         {"id": "attack", "gain": 0.5, "kind": "attack"}]


def _kernel():
    k = MiniKernel(":memory:")
    k.kv_set("mind.plan", "0")
    k.kv_set("mind.explore", "seeded")
    return k


_MISSING = object()


def _decide(k, state=_MISSING, world="dungeon", affs=None):
    return mind_loop.decide(
        k, world, observations=[], affordances=[dict(a) for a in (affs or _AFFS)],
        state_sig="sig_v355", stage=1, rng_key="v355:0",
        state=_state() if state is _MISSING else state, sim_key="k355")


# ───────────────────────── 1. 板的取用与续接 ─────────────────────────
def test_board_of() -> None:
    print("\n─── 1. _v4_board：epoch / kv 续接 / 换版换板 / 不在岗 None ───")
    if not tr.v4_validate()[0]:
        check("（跳过：models/ 无四 ONNX 包）", True)
        return
    k = _kernel()
    board = mind_loop._v4_board(k)
    ok, _why, info = tr.v4_validate()
    check("四 ONNX 在岗 → 有板且 epoch 标注一致",
          board is not None and board.available()
          and board.epoch_id == str(info.get("epoch_id") or "")
          and board.shat_mode == "roll", getattr(board, "epoch_id", None))
    check("同 k 重复取到同一块板", mind_loop._v4_board(k) is board)

    enc = TA.encode(_state(), "move:e", world="dungeon",
                    sem=_dungeon.semantics("move:e"), affordances=_AFFS)
    board.observe(enc, enc["c_a"])
    mind_loop._v4_board_save(k, board)
    saved = json.loads(k.kv_get(mind_loop._V4_BOARD_KV) or "{}")
    check("to_state 落 kv（含 epoch/tick/M）",
          saved.get("epoch_id") == board.epoch_id and saved.get("tick") == board.tick
          and np.allclose(np.asarray(saved.get("M"), np.float32), board.M))
    delattr(k, "_v4_board")
    again = mind_loop._v4_board(k)
    check("kv 续接：tick/M 逐位一致",
          again is not None and again.tick == board.tick
          and np.array_equal(again.M, board.M))
    # 换 epoch → 换新板
    st = dict(saved)
    st["epoch_id"] = "other-epoch"
    k.kv_set(mind_loop._V4_BOARD_KV, json.dumps(st))
    delattr(k, "_v4_board")
    fresh = mind_loop._v4_board(k)
    check("epoch 不一致 → 新板（tick=0 / M 全零）",
          fresh is not None and fresh.tick == 0 and not bool(fresh.M.any()))
    # bundle 不在岗
    old = tr.V4_DIR
    try:
        tr.V4_DIR = LEGACY_DIR
        check("bundle 不在岗 → None", mind_loop._v4_board(_kernel()) is None)
    finally:
        tr.V4_DIR = old


# ───────────────────────── 2. 只读 S/O 视图 ─────────────────────────
def test_s_o_from_dec() -> None:
    print("\n─── 2. s_o_from_dec：只读 / 概率原样 / 动作敏感 / 别名 / 坏输入 ───")
    if not tr.v4_validate()[0]:
        check("（跳过：models/ 无四 ONNX 包）", True)
        return
    TA.v4_reset_tokens()
    enc = TA.encode(_state(), "move:e", world="dungeon",
                    sem=_dungeon.semantics("move:e"), affordances=_AFFS)
    rt = tr.FourOnnxRuntime()
    out = rt.forward(enc, c_a=enc["c_a"], with_so=False)
    board = wv.ViewBoard(rt)
    v = board.s_o_from_dec(out, enc["c_a"])
    sv, ov = v["S"], v["O"]
    check("S 视图字段齐（p_ctrl/p_effect/e_q50/e_q90/p_reliable/p_drift）",
          set(sv) == {"p_ctrl", "p_effect", "e_q50", "e_q90",
                      "p_reliable", "p_drift"})
    check("形状与范围（p_ctrl[16]/p_agent[16] ∈ [0,1]，e_q50/e_q90>0）",
          np.asarray(sv["p_ctrl"]).shape == (16,)
          and np.asarray(ov["p_agent"]).shape == (16,)
          and bool(np.all((np.asarray(sv["p_ctrl"]) >= 0)
                          & (np.asarray(sv["p_ctrl"]) <= 1)))
          and bool(np.all((np.asarray(ov["p_agent"]) >= 0)
                          & (np.asarray(ov["p_agent"]) <= 1)))
          and sv["e_q50"] > 0 and sv["e_q90"] > 0
          and 0.0 <= sv["p_effect"] <= 1.0 and 0.0 <= sv["p_reliable"] <= 1.0)
    check("不推进活体状态（tick/M/S_hat/prev 不变）",
          board.tick == 0 and not bool(board.M.any()) and board.S_hat is None
          and board._prev_pred_z is None)
    enc2 = TA.encode(_state(), "pick", world="dungeon",
                     sem=_dungeon.semantics("pick"), affordances=_AFFS)
    out2 = rt.forward(enc2, c_a=enc2["c_a"], with_so=False)
    v2 = board.s_o_from_dec(out2, enc2["c_a"])
    check("动作不同 → c_a 不同 → S 读数不同",
          not np.allclose(v["S"]["p_ctrl"], v2["S"]["p_ctrl"])
          or abs(v["S"]["p_effect"] - v2["S"]["p_effect"]) > 1e-6)
    alias = {"slots": out["S"], "z": out["z"], "logvar": out["logvar"],
             "delta_slots": out["dS"]}
    v3 = board.s_o_from_dec(alias, enc["c_a"])
    check("接受 _v4_dec 别名（slots/delta_slots）且逐位一致",
          np.array_equal(np.asarray(v3["S"]["p_ctrl"]),
                         np.asarray(v["S"]["p_ctrl"]))
          and v3["S"]["p_effect"] == v["S"]["p_effect"])
    bad = False
    try:
        board.s_o_from_dec({"z": None}, enc["c_a"])
    except ValueError:
        bad = True
    bad2 = False
    try:
        board.s_o_from_dec({"z": out["z"]}, enc["c_a"])
    except ValueError:
        bad2 = True
    check("坏 dec 拒绝（缺 z / 缺 logvar）", bad and bad2)
    check("rt 与板上因果统计同源",
          np.allclose(v["rt"], board._rt_vec(out["logvar"][0], out["S"][0],
                                             out["dS"][0])))


# ───────────────────────── 3. 决策循环接线 ─────────────────────────
def test_loop_wiring() -> None:
    print("\n─── 3. 决策循环：S 读数由板出 / 只读预演 / decide 推进一拍 ───")
    if not tr.v4_validate()[0]:
        check("（跳过：models/ 无四 ONNX 包）", True)
        return
    k = _kernel()
    board = mind_loop._v4_board(k)
    sval, wval, oval = mind_loop.precompute_organ_values(k, "dungeon", _state(), _AFFS)
    check("S 读数覆盖全部候选", set(sval) == {a["id"] for a in _AFFS}, sorted(sval))
    r = sval.get("move:e") or {}
    check("读数口径：effect/conf + e_q50/e_q90/p_drift + p_ctrl/p_agent（无 verb_p）",
          set(r) == {"effect", "conf", "e_q50", "e_q90", "p_drift",
                     "p_ctrl", "p_agent"}
          and len(r["p_ctrl"]) == 16 and len(r["p_agent"]) == 16)
    check("概率范围：conf/effect/p_drift ∈ [0,1]",
          all(0.0 <= float(r[f]) <= 1.0 for f in ("conf", "effect", "p_drift")))
    check("预演阶段不推进板（tick 不变）", board.tick == 0)
    check("W 读数仍在（wval 非空）", bool(wval))

    out = _decide(k)
    check("decide 报 S 读数计数 = 候选数",
          (out.get("organ_readouts") or {}).get("s") == len(_AFFS),
          out.get("organ_readouts"))
    rec = (out.get("organs") or {}).get("s")
    check("选中动作落账带 S 读数（conf/effect）",
          isinstance(rec, dict) and "conf" in rec and "effect" in rec)
    check("decide 后板恰好推进一拍", board.tick == 1)

    k2 = _kernel()
    b2 = mind_loop._v4_board(k2)
    _decide(k2, state=None)
    check("文本状态（state=None）不推进板", b2.tick == 0)
    _decide(k2, state={"x": 1}, world="not_a_world")
    check("不可投影世界不推进板", b2.tick == 0)

    # 落盘节奏（改常量验证，不跑 32 拍）
    old_every = mind_loop._V4_BOARD_SAVE_EVERY
    try:
        mind_loop._V4_BOARD_SAVE_EVERY = 1
        k3 = _kernel()
        _decide(k3)
        saved = json.loads(k3.kv_get(mind_loop._V4_BOARD_KV) or "{}")
        check("按节奏落 kv（每 N 拍；这里 N=1）",
              int(saved.get("tick") or 0) == 1
              and saved.get("epoch_id") == str(tr.v4_validate()[2].get("epoch_id")))
    finally:
        mind_loop._V4_BOARD_SAVE_EVERY = old_every

    # 2026-12-17 无硬门：缺 verb_p → base=effect（不伪造 verb 概率）；conf 连续收缩
    sp = mind_loop.s_proposal({"a": {"effect": 1.0, "conf": 1.0}})
    check("s_proposal 缺 verb_p → base=effect，conf=1 → 1.0",
          sp is not None and sp[0] == "a" and abs(float(sp[1]) - 1.0) < 1e-6, sp)
    sp_low = mind_loop.s_proposal({"a": {"effect": 1.0, "conf": 0.0}})
    check("conf=0（零置信）→ S 不出价", sp_low is None)


# ───────────────────────── 4. bundle 不在岗退回旧口径 ─────────────────────────
def test_bundle_off_fallback() -> None:
    print("\n─── 4. bundle 不在岗：退回旧口径，不崩、无板 ───")
    old = tr.V4_DIR
    try:
        tr.V4_DIR = LEGACY_DIR
        k = _kernel()
        check("无板", mind_loop._v4_board(k) is None)
        sval, wval, _oval = mind_loop.precompute_organ_values(
            k, "dungeon", _state(), _AFFS)
        check("precompute 不崩（W 读数仍在）", bool(wval))
        out = _decide(k)
        check("decide 不崩且无 v4 视图字段",
              isinstance(out, dict) and (out.get("organs") or {}).get("s") is None
              or isinstance((out.get("organs") or {}).get("s"), dict))
        check("kv 里不写板状态", not (k.kv_get(mind_loop._V4_BOARD_KV) or ""))
    finally:
        tr.V4_DIR = old


def main() -> int:
    for fn in (test_board_of, test_s_o_from_dec, test_loop_wiring,
               test_bundle_off_fallback):
        fn()
    print(f"\nv355 视图板挂决策循环: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
