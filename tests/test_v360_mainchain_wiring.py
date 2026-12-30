#!/usr/bin/env python3
"""v360 · 主干接线（2026-12-17，第一/二/三批）：
  A. 三判据仲裁进主链（僵局 / 灾难否决 / T 全同退回原分）
  B. ④ 反噬过滤 + settle_decide + kv 续接
  C. 抵消门 / B4 场 / 异步因果绑定进 decide（v4_gate）
  D. 通道可靠度：self_exp 在线更新 + 暖度读端
  E. ViewBoard O 主体检测门（CMI 置换）挂板 / Context Gate 挂 decide
  F. 空器官宪章：文本情绪词表已拆、S 置信无硬门

运行：python3 tests/test_v360_mainchain_wiring.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import action_circuit as _ac                            # noqa: E402
from mk import context_gate as cg                               # noqa: E402
from mk import kernel_homeo as kh                               # noqa: E402
from mk import mind_loop                                        # noqa: E402
from mk import modulators, sense                                # noqa: E402
from mk import reflexive as rx                                  # noqa: E402
from mk import trace_adapter as TA                              # noqa: E402
from mk import transition_record as trec                        # noqa: E402
from mk import wso_views as wv                                  # noqa: E402
from mk.kernel import MiniKernel                                # noqa: E402
from mk.worlds import dungeon as _dungeon                       # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def _state():
    return {"map": {"player": (3, 3), "portal": (5, 5), "monster": (2, 4),
                    "golds": [(4, 3)], "walls": [(2, 3), (3, 2)]}, "mhp": 30}


def _affs():
    base = {"gain": 0.5, "kind": "probe", "activity": "explore",
            "reversible": 1.0, "info_gain": 0.1}
    return [
        dict(base, id="move:e", latency=1.0, exposure=0.5),
        dict(base, id="move:w", latency=0.0, exposure=0.0),
        dict(base, id="move:n", latency=1.0, exposure=0.2),
    ]


def test_homeo_arbitrate() -> None:
    print("\n─── A. 三判据仲裁进主链 ───")
    k = MiniKernel(":memory:")
    P = _ac.Proposal
    winner = P("bandit", "move:e", 0.50, "w")
    props = [P("bandit", "move:e", 0.50, "w"), P("bandit", "move:w", 0.49, "w")]
    out: dict = {}
    got = mind_loop._homeo_arbitrate(k, "dungeon", props, _affs(), winner, out)
    # move:w latency 0 → T 偏小、被 move:e 支配？不——T 每维越小越优：e=(.5,.5-1,0) 控；w=(-.5,-1,0)
    # w 在 cost 更小、control 更小 → w 支配 e → front={w} → choice=w（换了）
    check("僵局（gap=.01<0.075）触发三判据并可能换选",
          "homeo" in out and out["homeo"]["trigger"] == "stalemate"
          and isinstance(got, _ac.Proposal) and str(got.aid) == "move:w",
          (out.get("homeo"), None if got is None else got.aid))
    k.close()


def test_homeo_equal_T_keeps_old() -> None:
    k = MiniKernel(":memory:")
    P = _ac.Proposal
    affs = [{"id": a, "latency": 1.0, "exposure": 0.0, "reversible": 1.0}
            for a in ("move:e", "move:w")]
    # 同 T：都取相同 latency/exposure/reversible → 帕累托全并列 → prefer=原分 → 不变
    winner = P("bandit", "move:e", 0.50, "w")
    props = [winner, P("bandit", "move:w", 0.49, "w")]
    out: dict = {}
    got = mind_loop._homeo_arbitrate(k, "dungeon", props, affs, winner, out)
    check("同 T 僵局 → 仍按原分（winner 不变）",
          got is None and out.get("homeo", {}).get("from") == "move:e",
          out.get("homeo"))
    # 非僵局（gap=0.3）→ 不介入、不写 out
    out2: dict = {}
    winner2 = P("bandit", "move:e", 0.80, "w")
    props2 = [winner2, P("bandit", "move:w", 0.50, "w")]
    got2 = mind_loop._homeo_arbitrate(k, "dungeon", props2, _affs(), winner2, out2)
    check("非僵局（gap=.3）→ 不介入（out 无 homeo）",
          got2 is None and "homeo" not in out2, out2)
    # 灾难否决：带 veto 的候选被踢出
    out3: dict = {}
    affs3 = _affs()
    affs3[0]["veto"] = True
    winner3 = P("bandit", "move:e", 0.50, "w")
    props3 = [winner3, P("bandit", "move:w", 0.49, "w")]
    got3 = mind_loop._homeo_arbitrate(k, "dungeon", props3, affs3, winner3, out3)
    check("灾难否决（veto）→ 剔除 move:e 并换选",
          "move:e" in (out3.get("homeo") or {}).get("vetoed", [])
          and isinstance(got3, _ac.Proposal) and str(got3.aid) == "move:w",
          out3.get("homeo"))
    k.close()


def test_reflexive_filter_and_settle() -> None:
    print("\n─── B. ④ 反噬过滤 + settle_decide + kv 续接 ───")
    k = MiniKernel(":memory:")
    ref = rx.of(k)
    for t in (1, 2):
        ref.settle("dungeon:move:n", actual=0.0, potential=0.9,
                   family="dungeon:move:n", tick=t)
    check("两次反事实落差 → 刻 scar", ref.scopes["dungeon:move:n"]["scar"] is True)
    P = _ac.Proposal
    props = [P("bandit", "move:n", 0.6), P("bandit", "move:e", 0.5)]
    out: dict = {}
    got = mind_loop._reflexive_filter(k, "dungeon", props, out)
    check("有 scar 的作用域从候选剔除（保留其余）",
          [str(p.aid) for p in got] == ["move:e"]
          and out.get("reflexive_block") == ["move:n"], out)
    props1 = [P("bandit", "move:n", 0.6)]
    got1 = mind_loop._reflexive_filter(k, "dungeon", props1, {})
    check("唯一候选不剔除（fail-safe）", len(got1) == 1)
    # kv 续接：新 k 从 pack_state 恢复
    rx.save_state(k, ref)
    raw = k.kv_get(rx.RX_KV)
    st2 = rx.unpack_state(raw)
    check("pack_state/unpack_state 往返（scar 保持）",
          st2["scopes"]["dungeon:move:n"]["scar"] is True and raw)
    k2 = MiniKernel(":memory:")
    k2.kv_set(rx.RX_KV, raw)
    k2._v4_reflexive = None
    check("新 k 从 kv 恢复 ④ 状态", rx.of(k2).scopes["dungeon:move:n"]["scar"] is True)
    k2.close()
    # settle_decide：新结算（ok/n 位变）才 settle；predicted=潜能
    k3 = MiniKernel(":memory:")
    orig = mind_loop.act_stats
    mind_loop.act_stats = lambda kk, w: {"move:e": {"ok": 0, "n": 1}}   # type: ignore
    try:
        k3._v4_prev_pick = {"aid": "move:e", "predicted": 0.9, "ok": 0,
                            "n": 0, "world": "dungeon", "step": 0}
        rx.settle_decide(k3, "dungeon", 1, {"act": "move:e", "predicted": 0.9})
        s = rx.of(k3).scopes.get("dungeon:move:e")
        check("settle_decide：新结算 → settle（gap>0 → run 计数）",
              s is not None and s["n"] == 1 and s["run"] >= 1
              and s["ema_gap"] > 0, s)
    finally:
        mind_loop.act_stats = orig
    k3.close()
    k.close()


def test_v4_gate_in_decide() -> None:
    print("\n─── C. 抵消门 / B4 / 因果绑定（decide 主链） ───")
    k = MiniKernel(":memory:")
    k.kv_set("mind.plan", "0")
    k.kv_set("mind.explore", "seeded")
    TA.v4_reset_tokens()
    outs = []
    for i in range(4):
        o = mind_loop.decide(k, "dungeon", observations=[],
                             affordances=[dict(a) for a in _affs()],
                             state_sig="s_gate", stage=1, rng_key=f"g:{i}",
                             state=_state(), step=i, sim_key="kg")
        outs.append(o)
    g1 = outs[1].get("v4_gate") or {}
    check("第 2 拍起出抵消门读数（e_t/theta/cancelled）",
          all(x in g1 for x in ("e_t", "theta", "cancelled")), g1)
    check("B4 场已写（b4.field 非空）", bool(k.kv_get("b4.field")))
    n_cmd = k.db.execute("SELECT COUNT(*) FROM v4_command").fetchone()[0]
    n_set = k.db.execute("SELECT COUNT(*) FROM v4_command WHERE status='SETTLED'").fetchone()[0]
    n_open = k.db.execute("SELECT COUNT(*) FROM v4_command WHERE status='OPEN'").fetchone()[0]
    check("因果绑定：登记 v4_command 且上一拍被结算",
          n_cmd >= 3 and n_set >= 2 and n_open <= 1, (n_cmd, n_set, n_open))
    check("out['context_gate'] 挂上（Context Gate 进 decide）",
          isinstance(outs[-1].get("context_gate"), dict)
          and "tracks" in outs[-1]["context_gate"], outs[-1].get("context_gate"))
    k.close()


def test_o_gate_and_channel() -> None:
    print("\n─── D/E. 通道可靠度读端 + ViewBoard O 门 + ContextGate ───")
    k = MiniKernel(":memory:")
    w0 = mind_loop._homeo_warm(k)
    trec.observe_channel(k, "self_exp", True)
    w1 = mind_loop._homeo_warm(k)
    check("self_exp 命中 → 通道可靠度上升 → 暖度读端变化",
          abs(w0 - 0.5) < 1e-9 and w1 > w0, (w0, w1))
    trec.observe_channel(k, "self_exp", False)
    check("落空 → 可靠度回落", mind_loop._homeo_warm(k) <= w1)

    board = wv.ViewBoard()
    TA.v4_reset_tokens()
    st = _state()
    last = None
    for i in range(70):
        s2 = {"map": dict(st["map"], player=(3 + (i % 3), 3)), "mhp": 30}
        a = f"move:{'nsew'[i % 4]}"
        enc = TA.encode(s2, a, world="dungeon", sem=_dungeon.semantics(a))
        last = board.observe(enc, enc["c_a"])
    check("ViewBoard.o_cmi 在窗满（≥40）且 32 拍整点时跑过一次置换",
          board.o_cmi is not None and "p_gate" in board.o_cmi
          and "fired" in board.o_cmi, board.o_cmi)
    check("observe 返回带 o_cmi 字段", "o_cmi" in last)

    g = cg.ContextGate()
    r = mind_loop._context_gate_step(k, 32, {"success_rate": {"ok": 1, "n": 4}})
    check("_context_gate_step 返回成长字段且 step%32 落 kv",
          isinstance(r, dict) and "tracks" in r and bool(k.kv_get(cg.KV_KEY)), r)
    k.close()


def test_charter_token_removal() -> None:
    print("\n─── F. 空器官宪章：词表拆除 / S 无硬门 ───")
    check("modulators 无 STRESS_CUES/APPRAISAL_CUES/_cue_hit",
          not hasattr(modulators, "STRESS_CUES")
          and not hasattr(modulators, "APPRAISAL_CUES")
          and not hasattr(modulators, "_cue_hit"))
    check("appraise 文本恒 neutral",
          modulators.appraise("气得不行，彻底崩溃") == "neutral")
    check("sense.appraise_social 文本恒 neutral",
          sense.appraise_social("你做得太差了") == "neutral")
    check("goal 无 _INTERNAL_CUES 词表",
          not hasattr(__import__("mk.goal", fromlist=["x"]), "_INTERNAL_CUES"))
    check("mind_loop 无 S_CONF_MIN 硬门常量", not hasattr(mind_loop, "S_CONF_MIN"))
    sp = mind_loop.s_proposal({"a": {"effect": 0.9, "conf": 0.0}})
    check("S conf=0（零置信）→ 不独立出价", sp is None)
    sp2 = mind_loop.s_proposal({"a": {"effect": 0.9, "conf": 0.5}})
    check("S 非零 conf → 出价 = base×conf（0.9×0.5=0.45；低 conf 抢不过别人）",
          sp2 is not None and abs(sp2[1] - 0.45) < 1e-9, sp2)


def main() -> int:
    for fn in (test_homeo_arbitrate, test_homeo_equal_T_keeps_old,
               test_reflexive_filter_and_settle, test_v4_gate_in_decide,
               test_o_gate_and_channel, test_charter_token_removal):
        fn()
    print(f"\nv360 主干接线（三批）: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
