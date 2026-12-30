#!/usr/bin/env python3
"""v284 · W/S/O 三头生产侧运行时。

钉住四件事：
  1. S 头可加载，读数形状/值域正确；
  2. S 吃的 z 与 `TraceRuntime.infer` 的 z 同源（同一 gid=-1 口径）；
  3. O 博弈头可加载，落点预测在可用格内、概率归一；
  4. 三个器官**没有开关**（常驻），只有可用性。

运行：training/.venv311/bin/python -m pytest tests/test_v284_trace_organs.py -q
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np                                    # noqa: E402
import pytest                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "core", ROOT / "core/mk", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mk import trace_adapter as ta                     # noqa: E402
from mk import trace_organs as organs                  # noqa: E402
# 四 ONNX 已进 models/（2026-12-16）：本套件测旧 S 头（64d，v4 z=128 下按契约停用），
# 显式把 v4 bundle 目录指到不存在处，保持原口径（不是削弱断言）。
from mk import trace_runtime as _tr                   # noqa: E402
_tr.V4_DIR = ROOT / 'tests' / 'fixtures' / '__legacy_no_v4__'



def _sem(aid: str):
    """动作语义。必须用 `core.world.action`（dungeon 声明在那份模块里）。"""
    import mk.worlds.dungeon  # noqa: F401
    from core.world.action import lookup
    return lookup("dungeon", aid)


def _state():
    return {"map": {"player": (3, 3), "portal": (5, 5), "monster": (2, 4),
                    "golds": [(4, 3), (1, 2), (6, 2)],
                    "walls": [(2, 3), (3, 2), (4, 4), (5, 4), (3, 5)]},
            "mhp": 30}


def _enc(aid="move:e"):
    return ta.encode(_state(), aid, world="dungeon", sem=_sem(aid),
                     affordances=[{"id": "move:e"}, {"id": "move:w"},
                                  {"id": "pick"}, {"id": "attack"}])


# ── 没有开关：器官常驻 ───────────────────────────────────────
class _K:
    """最小 kernel 替身：只提供 kv_get。"""

    def __init__(self, kv: dict | None = None):
        self.kv = kv or {}

    def kv_get(self, key, default=None):
        return self.kv.get(key, default)


def test_no_switches_exist():
    """器官是常驻的：运行时不能有 s_enabled/o_enabled/w_enabled 这类开关。"""
    for name in ("s_enabled", "o_enabled", "w_enabled", "_flag"):
        assert not hasattr(organs, name), \
            f"开关 {name} 又回来了：器官不该能被拔掉"
    # 状态里只有可用性，没有 on/off
    st = organs.status(_K())
    assert "on" not in st["s"] and "on" not in st["o_play"] and "on" not in st["w"]


# ── S 头 ─────────────────────────────────────────────────────
def test_s_available_and_readout_shape():
    if not organs.s_available():
        pytest.skip("trace_s.onnx 不存在（先跑 export_so_onnx.py）")
    r = organs.s_readout(_enc("move:e"), "move:e")
    assert r is not None, "S 读数失败：接线会静默降级"
    assert 0.0 <= r["conf"] <= 1.0
    assert 0.0 <= r["effect"] <= 1.0
    assert 0.0 <= r["verb_p"] <= 1.0
    assert r["verb"] == "move"
    assert len(r["progress"]) == 6
    assert np.asarray(r["z"], np.float32).shape == (64,)
    assert np.isfinite(r["z"]).all()


def test_s_verb_probability_normalized_over_available():
    """verb 概率只在**可用动作**上归一（与训练同口径的 masked_fill）。"""
    if not organs.s_available():
        pytest.skip("trace_s.onnx 不存在")
    enc = _enc("move:e")
    r = organs.s_readout(enc, "move:e")
    # 逐 verb 读一遍，概率和应≈1（avail 非空时）
    tot = sum(organs.s_readout(enc, v)["verb_p"] for v in organs.ACTIONS)
    assert abs(tot - 1.0) < 1e-4, f"verb 概率没归一：{tot}"


def test_s_z_matches_w_same_source():
    """S 吃的 z 必须与 W 生产前向的 z 同源——否则 S 静默失效。

    S 图内部自己调 `w.encode(s,m,g)`（不传 gid ≡ gid=-1），生产 `infer` 现在
    也恒为 gid=-1，两者应当逐值一致（float32 误差内）。
    """
    if not organs.s_available():
        pytest.skip("trace_s.onnx 不存在")
    from mk import trace_runtime as tr
    rt = tr.TraceRuntime()
    if not rt.available():
        pytest.skip("trace_w.onnx 不可用")
    enc = _enc("move:e")
    zs = organs.s_readout(enc, "move:e")["z"]
    zw = np.asarray(rt.infer(enc)[0]["z"], np.float32)[0]
    d = float(np.abs(np.asarray(zs, np.float32) - zw).max())
    assert d < 1e-4, f"S 的 z 与 W 的 z 不同源：max|Δ|={d:.3e}"


def test_s_readout_degrades_gracefully():
    """坏输入不能让主循环崩——返回 None 由调用方降级。"""
    if not organs.s_available():
        pytest.skip("trace_s.onnx 不存在")
    assert organs.s_readout({}, "move:e") is None
    assert organs.s_readout({"s": np.zeros((1, 2, 2), np.float32)},
                            "move:e") is None


def test_s_different_states_give_different_z():
    """z 必须随状态变（否则 S 读数是常量，接线无意义）。"""
    if not organs.s_available():
        pytest.skip("trace_s.onnx 不存在")
    a = np.asarray(organs.s_readout(_enc("move:e"), "move:e")["z"], np.float32)
    st2 = _state()
    st2["map"]["player"] = (1, 1)
    st2["map"]["golds"] = [(6, 6)]
    enc2 = ta.encode(st2, "move:e", world="dungeon", sem=_sem("move:e"),
                     affordances=[{"id": "move:e"}])
    b = np.asarray(organs.s_readout(enc2, "move:e")["z"], np.float32)
    assert not np.allclose(a, b), "不同状态的 z 相同：S 没在读状态"


# ── O 博弈头 ─────────────────────────────────────────────────
def test_oplay_available_and_readout():
    if not organs.oplay_available():
        pytest.skip("trace_o_play.onnx 不存在（先跑 export_so_onnx.py）")
    board = np.zeros((3, 15, 15), np.float32)
    board[0, 7, 7] = 1.0
    avail = np.ones(225, np.float32)
    avail[7 * 15 + 7] = 0.0               # 中心已占
    r = organs.oplay_readout(board, avail)
    assert r is not None
    assert 0 <= r["cell"] < 225
    assert r["cell"] != 7 * 15 + 7, "落点预测落在已占格：avail 掩码没生效"
    assert 0.0 <= r["cell_p"] <= 1.0
    assert 0.0 <= r["threat"] <= 1.0


def test_oplay_respects_avail_mask():
    """只给一个可落点时，预测必须落在那一格。"""
    if not organs.oplay_available():
        pytest.skip("trace_o_play.onnx 不存在")
    board = np.zeros((3, 15, 15), np.float32)
    avail = np.zeros(225, np.float32)
    avail[42] = 1.0
    r = organs.oplay_readout(board, avail)
    assert r["cell"] == 42, f"应落在 42，实际 {r['cell']}"
    assert r["cell_p"] > 0.99


def test_oplay_degrades_gracefully():
    if not organs.oplay_available():
        pytest.skip("trace_o_play.onnx 不存在")
    assert organs.oplay_readout(np.zeros((2, 2), np.float32),
                                np.ones(4, np.float32)) is None


def test_oplay_returns_full_probs():
    """O 必须给出全盘概率，决策层才能按候选落点取值（逐动作先验）。"""
    if not organs.oplay_available():
        pytest.skip("trace_o_play.onnx 不存在")
    board = np.zeros((3, 15, 15), np.float32)
    avail = np.ones(225, np.float32)
    r = organs.oplay_readout(board, avail)
    assert r is not None
    probs = np.asarray(r["probs"], np.float32)
    assert probs.shape == (225,)
    assert abs(float(probs.sum()) - 1.0) < 1e-4, "落点概率没有归一"
    assert int(np.argmax(probs)) == r["cell"]


# ── 体检 ─────────────────────────────────────────────────────
def test_status_reports_availability_only():
    st = organs.status(_K())
    assert set(st) >= {"s", "o_play", "w"}
    assert isinstance(st["s"]["available"], bool)
    assert isinstance(st["w"]["available"], bool)
    assert isinstance(st["o_play"]["available"], bool)
