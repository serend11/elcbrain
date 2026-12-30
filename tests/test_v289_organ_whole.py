#!/usr/bin/env python3
"""v289 · 一个整体：器官不认世界、没有开关、所有世界都能投影。

这是 2026-12-06 用户纠正的验收：
  「不要开关、不要认世界、要一个整体；游戏也是大脑整体去玩它。」

钉住四件事：
  1. `trace_entities.ENTITIES` 覆盖 19 个世界（18 个固定 + 规则卡棋），
     每个投影都产出合法实体；
  2. `trace_adapter.encode` 对**所有**可投影世界都给出 enc（gid 恒 -1）；
  3. `TraceRuntime.infer` 忽略 enc 里的世界身份，输出与 gid 无关；
  4. 运行时没有 `s_enabled/o_enabled/w_enabled` 之类的开关面。

运行：training/.venv311/bin/python -m pytest tests/test_v289_organ_whole.py -q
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
from mk import trace_entities as te                    # noqa: E402
from mk import trace_organs as organs                  # noqa: E402
# 四 ONNX 已进 models/（2026-12-16）：本套件测 64d 旧器官（v3），
# 显式把 v4 bundle 目录指到不存在处，保持原口径（不是削弱断言）。
from mk import trace_runtime as _tr                    # noqa: E402
_tr.V4_DIR = ROOT / 'tests' / 'fixtures' / '__legacy_no_v4__'


# 每个世界的一份最小状态（键与该世界 _new_state 一致，只保留投影要用的字段）。
STATES = {
    "farm": {"stage": 1, "balance": 24.0, "harvested": 1, "watered": True},
    "minesweeper": {"pos": [1, 1], "exit": [3, 3]},
    "sokoban": {"player": [1, 1], "walls": [[0, 0]], "boxes": [[2, 2]],
                "targets": [[3, 3]]},
    "sudoku4": {"grid": [[1, 0, 0, 0], [0, 2, 0, 0],
                         [0, 0, 3, 0], [0, 0, 0, 4]]},
    "xiangqi_end": {"board": {"0,0": "K", "9,4": "k", "2,3": "R"}},
    "hanoi": {"n": 3, "pegs": [[3, 2, 1], [], []]},
    "game24": {"nums": [[4, 1], [6, 1], [1, 1], [1, 1]]},
    "memory_pair": {"deck": ["A", "B", "C", "D"], "open": 0, "matched": [],
                    "lives": 3, "cols": 4},
    "seq_spot": {"seq": [3, 1, 2, 5], "anomalies": [2]},
    "concept_sort": {"words": ["苹果", "香蕉"], "placed": {"苹果": "水果"}},
    "timeline": {"cards": [{"text": "a"}, {"text": "b"}], "picked": [0]},
    "twentyq": {"asked_attrs": ["颜色"], "asked": 1},
    "cyoa": {"node": "start"},
    "wordchain": {"chain": ["苹果"], "turn": 1, "links": 1},
    "prisoner": {"hist": [["C", "D"]], "score": 5, "round": 2},
    "auction": {"cash": 1000.0, "v": 300.0, "cur_bid": 50.0,
                "npcs": [{"est": 320.0, "aggr": 1.5}]},
    "relay": {"nodes": [{"x": 1, "c": 2}, {"x": 3, "c": 0}],
              "pos": 1, "delivered": 0},
    "ledger": {"stacks": [{"x": 0, "h": 3, "p": 1}], "score": 4},
    "rulecard": {"board": [[0, 1], [2, 0]], "rows": 2, "cols": 2},
}

DUNGEON = {"map": {"player": (3, 3), "portal": (5, 5), "monster": (2, 4),
                   "golds": [(4, 3)], "walls": [[2, 3]]},
           "mhp": 30}
GOMOKU = {"board": [[0] * 15 for _ in range(15)], "turn": 2,
          "last": {"r": 7, "c": 7}}
GOMOKU["board"][7][7] = 1


def _enc(world: str):
    st = GOMOKU if world == "gomoku" else (
        DUNGEON if world == "dungeon" else STATES[world])
    return ta.encode(st, "move:e", world=world, sem=None,
                     affordances=[{"id": "move:e"}, {"id": "wait:board"}])


def test_entities_cover_worlds():
    assert len(te.ENTITIES) == 19, sorted(te.ENTITIES)
    for world in te.ENTITIES:
        assert te.can_encode(world, STATES[world])
        assert ta.supports(world)
    # 有专属编码器的 4 个世界也必须在支持集合里
    assert te.NATIVE == {"dungeon", "gomoku", "sokoban", "farm"}
    for world in te.NATIVE:
        assert ta.supports(world)
    # 没有投影的桥接世界自然不支持（不是「开关关掉」，是没有输入）
    assert not ta.supports("minecraft")


@pytest.mark.parametrize("world", sorted(set(STATES) | {"dungeon", "gomoku"}))
def test_every_world_encodes_with_no_world_id(world):
    """所有可投影世界的 enc 都同形，且 gid 恒 -1（器官不认世界）。"""
    enc = _enc(world)
    assert int(enc["gid"][0]) == -1, f"{world}: 还在把世界身份喂给器官"
    assert enc["s"].shape[0] == 1 and enc["m"].shape[0] == 1
    assert enc["s"].shape[1] == ta.MAX_ENT
    assert enc["g"].shape == (1, 3, 15, 15)
    assert int(enc["stats"]["n_kept"]) >= 1, f"{world}: 投影没有实体"


def test_w_runtime_ignores_world_id():
    """同一状态只改 enc['gid']，W 的 z/reward/done 逐位相同。"""
    from mk import trace_runtime as tr
    rt = tr.TraceRuntime()
    if not rt.available():
        pytest.skip("trace_w.onnx 不可用")
    enc = _enc("minesweeper")
    outs = []
    for gid in (-1, 0, 4):
        e = dict(enc)
        e["gid"] = np.array([gid], dtype=np.int64)
        outs.append(rt.infer(e)[0])
    z0 = np.asarray(outs[0]["z"], np.float32)
    for d in outs[1:]:
        assert np.array_equal(z0, np.asarray(d["z"], np.float32))
        assert float(d["reward"]) == float(outs[0]["reward"])
        assert float(d["done"]) == float(outs[0]["done"])
    assert all(d["z_gid"] == -1 for d in outs)


def test_no_switch_surface():
    """器官运行时没有开关函数；体检只报可用性。"""
    for name in ("s_enabled", "o_enabled", "w_enabled", "_flag"):
        assert not hasattr(organs, name), f"{name} 是开关，不该存在"
    st = organs.status(None)
    assert set(st) >= {"s", "o_play", "w"}
    assert "on" not in st["s"] and "on" not in st["o_play"] and "on" not in st["w"]


def test_mind_loop_weights_are_module_constants():
    from mk import mind_loop
    assert mind_loop.ORGAN_S_W > 0
    assert mind_loop.ORGAN_W_W > 0
    assert mind_loop.ORGAN_O_W == 0.0   # V3：旧 trace_o_play 降影子对照（只落账不进打分）
    for gone in ("ORGAN_S_DEFAULT", "ORGAN_W_DEFAULT", "ORGAN_O_DEFAULT"):
        assert not hasattr(mind_loop, gone)


def test_organ_readouts_exist_for_all_worlds():
    """dungeon 以外的世界也能出 S 读数（不是只对见过的世界生效）。"""
    if not organs.s_available():
        pytest.skip("trace_s.onnx 不存在")
    got = []
    for world in sorted(te.ENTITIES):
        r = organs.s_readout(_enc(world), "move:e")
        if r is not None:
            got.append(world)
    assert len(got) >= 15, f"只有 {len(got)} 个世界出读数：{got}"
