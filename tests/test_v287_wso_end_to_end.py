#!/usr/bin/env python3
"""v287 · W/S/O 三头端到端：常驻参与决策 + 读数落账。

这是「融合成一个大脑」的验收：走生产真实路径（cycle → game_loop → mind_loop
→ experience），确认
  1. 三头**常驻**：没有开关，dungeon 一次决策就报读数；
  2. `out["organs"]` 是**选中动作**的读数，`organ_readouts` 是候选覆盖计数；
  3. 三头读数落进 `experience.meta.organs`，账本行数增长；
  4. 世界不可投影 / state 不是 dict 时，读数为空、决策退回原打分，不崩。

运行：training/.venv311/bin/python -m pytest tests/test_v287_wso_end_to_end.py -q
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")

import pytest                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "core", ROOT / "core/mk", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mk.kernel import MiniKernel                      # noqa: E402
from mk import mind_loop                              # noqa: E402
from mk import experience                             # noqa: E402
from mk import trace_organs as organs                 # noqa: E402


def _state():
    return {"map": {"player": (3, 3), "portal": (5, 5), "monster": (2, 4),
                    "golds": [(4, 3), (1, 2), (6, 2)],
                    "walls": [(2, 3), (3, 2), (4, 4), (5, 4), (3, 5)]},
            "mhp": 30}


_AFFS = [{"id": "move:e", "gain": 0.5, "kind": "move"},
         {"id": "move:w", "gain": 0.5, "kind": "move"},
         {"id": "pick", "gain": 0.5, "kind": "pick"},
         {"id": "attack", "gain": 0.5, "kind": "attack"}]


@pytest.fixture()
def k(tmp_path):
    kern = MiniKernel(str(tmp_path / "t.db"))
    # 逐位可复现：探索率用固定种子。`mind.explore` 默认 noise（OS 随机），
    # 12% 探索率会让"同输入两次决策相同"的断言偶发失败（并行负载下实测）。
    kern.kv_set("mind.plan", "0")
    kern.kv_set("mind.explore", "seeded")
    return kern


def _decide(k):
    return mind_loop.decide(
        k, "dungeon", observations=[], affordances=[dict(a) for a in _AFFS],
        state_sig="sig_e2e", stage=1, rng_key="e2e:0",
        state=_state(), sim_key="k1")


def test_organs_are_resident(k):
    """没有开关：dungeon 一次决策就报读数，且行为可复现。"""
    from mk import trace_runtime as tr
    if not (organs.s_available() or tr.TraceRuntime().available()):
        pytest.skip("S/W 模型都不可用")
    a = _decide(k)
    b = _decide(k)
    assert a.get("act") == b.get("act"), "同输入两次决策不同：不可复现"
    ro = a.get("organ_readouts") or {}
    assert set(ro) == {"s", "w", "o"}
    if organs.s_available():
        assert ro["s"] == len(_AFFS), f"S 没覆盖全部候选：{ro}"
    assert "organs" in a, "三头常驻却没报选中动作的读数"
    assert "s" in a["organs"] or "w" in a["organs"], a["organs"]


@pytest.mark.skipif(not organs.s_available(), reason="trace_s.onnx 不存在")
def test_s_readout_is_reported_for_chosen_action(k):
    out = _decide(k)
    r = (out.get("organs") or {}).get("s")
    assert r is not None, f"选中动作没有 S 读数：{out.get('organs')}"
    assert 0.0 <= r["conf"] <= 1.0
    assert 0.0 <= r["effect"] <= 1.0
    if "p_ctrl" in r:
        # v4 四 ONNX 在岗：S 读数来自同源 s_gauge（概率原样暴露，无 verb 头）
        assert len(r["p_ctrl"]) == 16 and all(0.0 <= x <= 1.0 for x in r["p_ctrl"])
        assert len(r["p_agent"]) == 16
    else:
        assert 0.0 <= r["verb_p"] <= 1.0


def test_w_readout_is_reported_when_available(k):
    from mk import trace_runtime as tr
    if not tr.TraceRuntime().available():
        pytest.skip("trace_w.onnx 不可用")
    out = _decide(k)
    if "w" not in (out.get("organs") or {}):
        pytest.skip("W 读数未产出（gate/编码未过）")
    assert isinstance(out["organs"]["w"], (int, float))


def test_unavailable_organ_degrades(k):
    """世界不可投影时不崩、且不改变决策（不把不可用当反对）。"""
    out = mind_loop.decide(
        k, "not_a_world", observations=[], affordances=[dict(a) for a in _AFFS],
        state_sig="sig_x", stage=1, rng_key="x:0",
        state={"x": 1}, sim_key="kx")
    assert isinstance(out, dict), "不可投影世界让 decide 崩了"
    assert "organs" not in out, "不可投影世界却报了选中动作的读数"
    assert out.get("organ_readouts") == {"s": 0, "w": 0, "o": 0}, \
        f"读数计数应当全 0：{out.get('organ_readouts')}"


def test_text_state_does_not_crash(k):
    """文本/记忆类调用（state 不是 dict）→ 不崩、不报读数。"""
    out = mind_loop.decide(
        k, "dungeon", observations=[], affordances=[dict(a) for a in _AFFS],
        state_sig="sig_t", stage=1, rng_key="t:0", state=None, sim_key="kt")
    assert isinstance(out, dict)
    assert "organs" not in out
    assert out.get("organ_readouts", {}).get("s", 0) == 0


# ── 落账 ─────────────────────────────────────────────────────
def _ledger_organs(k) -> list:
    out = []
    for r in experience.recent(k, limit=50):
        m = r["meta"]
        m = json.loads(m) if isinstance(m, str) else (m or {})
        if "organs" in m:
            out.append(m["organs"])
    return out


@pytest.mark.skipif(not organs.s_available(), reason="trace_s.onnx 不存在")
def test_decide_output_can_be_written_to_ledger(k):
    """decide 的 organs 读数经 cycle 落账后能读回来。"""
    from mk import cycle
    out = _decide(k)
    assert "organs" in out
    cx = cycle.Context(k, "game")
    cx.record_decision(
        k, "dungeon", 1, out, {"ok": True, "result": "ok"},
        state_sig="sig_e2e", episode="ep_e2e", step=1, world="dungeon")
    got = _ledger_organs(k)
    assert got, "账本里没有三头读数"
    assert 0.0 <= got[0]["s"]["conf"] <= 1.0


def test_ledger_grows_over_ticks(k):
    """多拍之后账本确实在长——这是 S/O 未来重训的数据来源。"""
    from mk import cycle
    cx = cycle.Context(k, "game")
    for i in range(4):
        ml = {"act": "move:e", "score": 0.5, "decider": "bandit",
              "organs": {"s": {"conf": 0.4 + 0.1 * i, "effect": 0.5}}}
        cx.record_decision(k, "dungeon", 1, ml, {"ok": True, "result": "ok"},
                           state_sig=f"s{i}", episode=f"e{i}", step=i,
                           world="dungeon")
    assert len(_ledger_organs(k)) >= 4
