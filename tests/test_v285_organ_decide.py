#!/usr/bin/env python3
"""v285 · W/S/O 三头接进决策打分链。

钉住四件事：
  1. **常驻**：三头权重是模块常量（非 0），没有开关/kv 覆盖；
  2. `organ_adjust` 的守卫：读数缺失 → 原样返回（不把「不可用」误读成「反对」）；
  3. dungeon 上 S/W 对每个候选都产出读数，且读数随动作变；
  4. 读数缺失的候选不被器官惩罚（与有读数的候选同分）。

运行：training/.venv311/bin/python -m pytest tests/test_v285_organ_decide.py -q
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")

import pytest                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "core", ROOT / "core/mk", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mk import mind_loop                              # noqa: E402
from mk import trace_organs as organs                 # noqa: E402
# 四 ONNX 已进 models/（2026-12-16）：本套件测 64d 旧器官（v3），
# 显式把 v4 bundle 目录指到不存在处，保持原口径（不是削弱断言）。
from mk import trace_runtime as _tr                   # noqa: E402
_tr.V4_DIR = ROOT / 'tests' / 'fixtures' / '__legacy_no_v4__'



# ── organ_adjust 的纯函数行为 ─────────────────────────────────
def test_organ_adjust_noop_when_all_weights_zero():
    """三个权重全 0 → 原样返回（守卫）。"""
    s = mind_loop.organ_adjust(0.5, "a", {"a": {"conf": 0.9, "effect": 0.9}},
                              {"a": 1.0}, {"a": 0.9}, 0.0, 0.0, 0.0)
    assert s == 0.5


def test_organ_adjust_noop_when_no_readout():
    """有权重但该动作无读数 → 原样返回（不是当 0 惩罚）。"""
    s = mind_loop.organ_adjust(0.5, "a", {}, {}, {}, 1.0, 1.0, 1.0)
    assert s == 0.5, "读数缺失被当成了「器官反对」"


def test_organ_adjust_s_shifts_by_verb_p_and_effect():
    """S 的偏移 = ws × ((verb_p−0.5) + (effect−0.5))。

    用 verb_p 而非 conf：conf 头只吃 z+avail（self_model.py:66），同一局面下
    所有候选恒等 → 对排序零贡献。
    """
    s = mind_loop.organ_adjust(0.5, "a", {"a": {"verb_p": 0.9, "effect": 0.7,
                                                "conf": 0.9}}, {}, {},
                              0.1, 0.0, 0.0)
    # 2026-12-17（无硬门）：conf 连续收缩偏移（conf=.9）
    assert s == round(0.5 + 0.1 * 0.9 * ((0.9 - 0.5) + (0.7 - 0.5)), 3)


def test_organ_adjust_s_conf_contracts_continuously():
    """2026-12-17 空器官宪章：无硬阈值门，conf 连续收缩（低 conf 趋近中性）。"""
    lo = mind_loop.organ_adjust(0.5, "a", {"a": {"verb_p": 0.9, "effect": 0.9,
                                                 "conf": 0.24}}, {}, {},
                                0.1, 0.0, 0.0)
    assert lo == round(0.5 + 0.1 * 0.24 * 0.8, 3) and 0.5 < lo < 0.56
    z = mind_loop.organ_adjust(0.5, "a", {"a": {"verb_p": 0.9, "effect": 0.9,
                                                "conf": 0.0}}, {}, {},
                               0.1, 0.0, 0.0)
    assert z == 0.5


def test_organ_adjust_s_ignores_conf():
    """conf 不参与价值项——它对所有候选同偏移，改了也不影响排序。"""
    a = mind_loop.organ_adjust(0.5, "a", {"a": {"verb_p": 0.5, "effect": 0.5,
                                                "conf": 0.0}}, {}, {},
                              0.1, 0.0, 0.0)
    b = mind_loop.organ_adjust(0.5, "a", {"a": {"verb_p": 0.5, "effect": 0.5,
                                                "conf": 1.0}}, {}, {},
                              0.1, 0.0, 0.0)
    assert a == b == 0.5, "conf 影响了价值项：会给所有候选加同一个偏移"


def test_organ_adjust_w_uses_reward_with_zero_mid():
    """W 的偏移 = ww × (reward − 0)，中性锚是 0 不是 0.5。"""
    s = mind_loop.organ_adjust(0.5, "a", {}, {"a": 0.4}, {}, 0.0, 0.2, 0.0)
    assert s == round(0.5 + 0.2 * 0.4, 3)


def test_organ_adjust_negative_readout_lowers_score():
    """负奖励必须降分（不能因为锚是 0 而被吃掉）。"""
    hi = mind_loop.organ_adjust(0.5, "a", {}, {"a": 0.6}, {}, 0.0, 0.2, 0.0)
    lo = mind_loop.organ_adjust(0.5, "a", {}, {"a": -0.6}, {}, 0.0, 0.2, 0.0)
    assert lo < hi


def test_organ_adjust_o_uses_prior_with_zero_mid():
    """O 的偏移 = wo × 落点先验；非负先验的中性锚是 0。"""
    s = mind_loop.organ_adjust(0.5, "a", {}, {}, {"a": 0.09}, 0.0, 0.0, 1.0)
    assert s == 0.59


def test_organ_adjust_only_affects_candidates_with_readout():
    """同一批里，有读数的被调整、无读数的不动——不能全体同偏移。"""
    sval = {"a": {"verb_p": 0.9, "effect": 0.9, "conf": 1.0}}
    a = mind_loop.organ_adjust(0.5, "a", sval, {}, {}, 0.1, 0.0, 0.0)
    b = mind_loop.organ_adjust(0.5, "b", sval, {}, {}, 0.1, 0.0, 0.0)
    assert a > 0.5 and b == 0.5


# ── 常驻：权重是常量，没有开关 ────────────────────────────────
def test_organ_weights_are_resident_constants():
    """三头权重是模块常量（非 0）；没有 DEFAULT 开关，也没有 kv 读取。"""
    assert mind_loop.ORGAN_S_W > 0
    assert mind_loop.ORGAN_W_W > 0
    assert mind_loop.ORGAN_O_W == 0.0   # V3：旧 trace_o_play 降影子对照（只落账不进打分）
    for gone in ("ORGAN_S_DEFAULT", "ORGAN_W_DEFAULT", "ORGAN_O_DEFAULT"):
        assert not hasattr(mind_loop, gone), f"{gone} 又回来了：三头被做成开关"


def test_precompute_unsupported_world_returns_empty():
    """无法投影的世界不报错、返回空 → organ_adjust 不参与（不是开关）。"""
    s, w, o = mind_loop.precompute_organ_values(
        None, "not_a_world", {"x": 1}, [{"id": "a"}])
    assert s == {} and w == {} and o == {}


def test_precompute_missing_state_returns_empty():
    """state 不是 dict（文本/记忆类调用）→ 空，不做「半个预测」。"""
    s, w, o = mind_loop.precompute_organ_values(
        None, "dungeon", None, [{"id": "move:e"}])
    assert s == {} and w == {} and o == {}


# ── 真接线：dungeon 上打开 S/W ───────────────────────────────
def _dungeon():
    return {"map": {"player": (3, 3), "portal": (5, 5), "monster": (2, 4),
                    "golds": [(4, 3), (1, 2), (6, 2)],
                    "walls": [(2, 3), (3, 2), (4, 4), (5, 4), (3, 5)]},
            "mhp": 30}


_AFFS = [{"id": "move:e", "gain": 0.5}, {"id": "move:w", "gain": 0.5},
         {"id": "pick", "gain": 0.5}, {"id": "attack", "gain": 0.5}]


def _precompute():
    return mind_loop.precompute_organ_values(
        None, "dungeon", _dungeon(), _AFFS)


@pytest.mark.skipif(not organs.s_available(), reason="trace_s.onnx 不存在")
def test_precompute_s_gives_readout_for_each_candidate():
    s, _w, _o = _precompute()
    assert set(s) == {a["id"] for a in _AFFS}, f"S 读数不全：{set(s)}"
    for v in s.values():
        assert 0.0 <= v["verb_p"] <= 1.0
        assert 0.0 <= v["effect"] <= 1.0
        assert 0.0 <= v["conf"] <= 1.0


@pytest.mark.skipif(not organs.s_available(), reason="trace_s.onnx 不存在")
def test_s_readout_differs_across_candidates():
    """不同动作的 S 读数必须不同——否则接进决策等于加常数。

    `conf` 不算：它只吃 z+avail，同一局面下所有候选恒等（设计使然）。
    """
    s, _w, _o = _precompute()
    vps = {round(v["verb_p"], 6) for v in s.values()}
    effs = {round(v["effect"], 6) for v in s.values()}
    assert len(vps) > 1, f"verb_p 是常量：{vps}"
    assert len(effs) > 1, f"effect 是常量：{effs}"


@pytest.mark.skipif(not organs.s_available(), reason="trace_s.onnx 不存在")
def test_s_conf_is_constant_within_state():
    """conf 对同一局面所有候选恒等——所以不能进价值项（否则全体同偏移）。"""
    s, _w, _o = _precompute()
    confs = {round(v["conf"], 6) for v in s.values()}
    assert len(confs) == 1, f"conf 竟然随动作变（{confs}）——接线口径要重新审视"


def test_real_s_readout_is_gated_when_conf_is_low():
    """真实 S 读数：conf 低于门槛时全体不偏移；抬到门槛之上排名才会变。"""
    if not organs.s_available():
        pytest.skip("trace_s.onnx 不存在")
    s, _w, _o = _precompute()
    base = {a["id"]: 0.5 for a in _AFFS}
    adj = {aid: mind_loop.organ_adjust(base[aid], aid, s, {}, {},
                                       mind_loop.ORGAN_S_W, 0.0, 0.0)
           for aid in base}
    # 2026-12-17（无硬门）：低 conf 不再全体静默，而是按 conf 连续收缩
    # （conf≈0 → 偏移≈0；不再有 S_CONF_MIN 常量）。
    for aid in base:
        c = float((s.get(aid) or {}).get("conf") or 0.0)
        if c < 0.25:
            assert abs(adj[aid] - 0.5) <= 0.25 * mind_loop.ORGAN_S_W * 2 + 1e-9, adj
    forced = {aid: dict(v, conf=1.0) for aid, v in s.items()}
    adj2 = {aid: mind_loop.organ_adjust(base[aid], aid, forced, {}, {},
                                        mind_loop.ORGAN_S_W, 0.0, 0.0)
            for aid in base}
    assert len(set(adj2.values())) > 1, f"读数本身对排序零贡献：{adj2}"
