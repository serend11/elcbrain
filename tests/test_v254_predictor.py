#!/usr/bin/env python3
"""v254 · 预测器官接口 + 动作语义（无 torch）。

钉住：
  1. 动作语义：生产世界用 declare/lookup，合成世界用 from_game 读 describe()；
  2. 预测器顺序：神经优先、规则兜底，任一不可用/异常都降级而不抛；
  3. 全不可用 → degraded=True，source='none'（主循环不受影响）；
  4. 第 3 步适配层：dungeon 7×7 裁剪、能力门、translate 解码、世界账本。

运行：python3 tests/test_v254_predictor.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.world.action import declared, from_game, lookup          # noqa: E402
from core.world.games import GridGoal, SwapWorld                   # noqa: E402
from core.world.schema import EFFECT_ID, SELECTOR_ID               # noqa: E402
from core.mk import predictor as P                                 # noqa: E402
from core.mk import trace_runtime as TR                            # noqa: E402
from core.mk import trace_adapter as TA                            # noqa: E402
from core.mk import shadow as S                                    # noqa: E402
from core.mk.worlds import dungeon, gomoku, wordchain              # noqa: E402
from core.mk.worlds import memory_pair as MP                       # noqa: E402


def case_dungeon_semantics():
    for letter, idx in (("n", 0), ("e", 1), ("s", 2), ("w", 3)):
        s = dungeon.semantics(f"move:{letter}")
        assert (s.effect, s.selector) == ("translate", "agent"), s
        assert s.arg1 == float(idx), s
    p = dungeon.semantics("pick:gold")
    assert (p.effect, p.selector) == ("remove", "coord"), p
    a = dungeon.semantics("attack:monster")
    assert (a.effect, a.selector) == ("toggle", "coord"), a
    r = dungeon.semantics("rest:here")
    assert (r.effect, r.selector) == ("none", "none"), r
    assert declared("dungeon", "move")


def case_gomoku_semantics():
    s = gomoku.semantics("place:3:4")
    assert (s.effect, s.selector) == ("place", "coord"), s
    assert (s.arg1, s.arg2) == (3.0, 4.0), s
    assert gomoku.semantics("wait:board").effect == "none"


def case_wordchain_semantics():
    s = wordchain.semantics("link:苹果")
    assert (s.effect, s.selector) == ("place", "coord"), s
    w = wordchain.semantics("wait:chain")
    assert (w.effect, w.selector) == ("none", "none"), w
    assert declared("wordchain", "link")


# ── 第 3 步：适配层（dungeon 7×7 裁剪 / 能力门 / 解码）────────
def _dungeon_state(wall: tuple[int, int] | None = None) -> dict:
    walls = [(x, y) for x in range(12) for y in range(8)
             if x in (0, 11) or y in (0, 7)]
    if wall:
        walls.append(wall)
    return {"map": {"player": [5, 4], "walls": walls,
                    "golds": [[4, 4]], "monster": [7, 4], "portal": [9, 6]},
            "mhp": 30, "hp": 100, "gold": 0, "tick": 0, "runs": 0}


def case_trace_encode_dungeon():
    import numpy as np

    st = _dungeon_state()
    enc = TA.encode_dungeon(st, dungeon.semantics("move:e"), "move:e")
    assert enc["s"].shape == (1, TA.MAX_ENT, 15), enc["s"].shape
    assert enc["s"].dtype == np.float32
    assert int(enc["m"].sum()) == enc["stats"]["n_kept"] <= TA.MAX_ENT
    slot = int(np.argmax(enc["s"][0, :, 0]))          # agent one-hot
    x = round(float(enc["s"][0, slot, 10]) * 6)
    y = round(float(enc["s"][0, slot, 11]) * 6)
    assert (x, y) == (3, 3), (x, y)                   # agent 恒在裁剪中心
    assert int(enc["eff"][0]) == EFFECT_ID["translate"]
    assert int(enc["arg"][0]) == 1                    # move:e
    assert enc["offset"] == (2, 1)


def case_trace_decode_translate():
    import numpy as np

    enc = TA.encode_dungeon(_dungeon_state(), dungeon.semantics("move:e"), "move:e")
    s, m = enc["s"], enc["m"]
    slot = int(np.argmax(s[0, :, 0]))
    out = {"type": np.zeros((1, TA.MAX_ENT, 11), np.float32),
           "dx": np.zeros((1, TA.MAX_ENT, 7), np.float32),
           "dy": np.zeros((1, TA.MAX_ENT, 7), np.float32),
           "attr": np.zeros((1, TA.MAX_ENT, 3), np.float32),
           "agate": np.zeros((1, TA.MAX_ENT), np.float32),
           "rew": np.zeros((1,), np.float32),
           "done": np.array([-10.0], np.float32),
           "ptr": np.zeros((1, 13), np.float32),
           "anc": np.zeros((1, 13), np.float32),
           "cell": np.zeros((1, 9), np.float32),
           "cell2": np.zeros((1, 10), np.float32)}
    out["ptr"][0, slot] = 10.0
    out["type"][0, slot, 0] = 10.0                    # agent
    dec = TA.decode(out, s, m, int(enc["eff"][0]), int(enc["sel"][0]),
                    int(enc["arg"][0]))
    assert dec["primitive"] == "translate", dec
    assert dec["agent"] == (4, 3), dec["agent"]       # 从中心向东一步
    assert TA.crop_to_world(dec["agent"], enc["offset"]) == (6, 4)
    assert dec["done"] < 0.5


def case_trace_decode_wall_blocks():
    import numpy as np

    enc = TA.encode_dungeon(_dungeon_state(wall=(6, 4)),
                            dungeon.semantics("move:e"), "move:e")
    s, m = enc["s"], enc["m"]
    slot = int(np.argmax(s[0, :, 0]))
    out = {"type": np.zeros((1, TA.MAX_ENT, 11), np.float32),
           "dx": np.zeros((1, TA.MAX_ENT, 7), np.float32),
           "dy": np.zeros((1, TA.MAX_ENT, 7), np.float32),
           "attr": np.zeros((1, TA.MAX_ENT, 3), np.float32),
           "agate": np.zeros((1, TA.MAX_ENT), np.float32),
           "rew": np.zeros((1,), np.float32),
           "done": np.zeros((1,), np.float32),
           "ptr": np.zeros((1, 13), np.float32),
           "anc": np.zeros((1, 13), np.float32),
           "cell": np.zeros((1, 9), np.float32),
           "cell2": np.zeros((1, 10), np.float32)}
    out["ptr"][0, slot] = 10.0
    out["type"][0, slot, 0] = 10.0
    dec = TA.decode(out, s, m, int(enc["eff"][0]), int(enc["sel"][0]),
                    int(enc["arg"][0]))
    # 撞墙：translate 不生效 → 回退神经；至少不能预测成“穿墙到 (4,3)”
    assert dec["primitive"] == "neural", dec
    assert dec["agent"] != (4, 3), dec["agent"]


def case_trace_gate_and_buckets():
    # 2026-12-04：一个器官 × 多世界——gomoku 也有编码器（全盘 15×15 + sz 条件化）
    # 2026-12-06：能力制——有实体投影的世界都参与（wordchain 不再是「只观察」）
    assert TA.supports("dungeon") and TA.supports("gomoku")
    assert TA.supports("wordchain")
    assert TA.supports("memory_pair") and TA.supports("auction")
    assert not TA.supports("not_a_world")
    assert TA.gate("dungeon", TA.MAX_ENT, (7, 7))[0] is True
    assert TA.gate("dungeon", TA.MAX_ENT + 1, (7, 7))[0] is False
    assert TA.gate("gomoku", 5, (15, 15))[0] is True
    assert TA.gate("gomoku", 5, (16, 16))[0] is False   # 超出 SZ_MAX 仍拒绝
    pick = TA.encode_dungeon(_dungeon_state(), dungeon.semantics("pick:gold"),
                             "pick:gold")
    assert int(pick["sel"][0]) == SELECTOR_ID["coord"]
    assert int(pick["arg"][0]) == 4                  # agent 在 3×3 桶中心
    hit = TA.encode_dungeon(_dungeon_state(), dungeon.semantics("attack:monster"),
                            "attack:monster")
    assert int(hit["arg"][0]) == 4                   # 怪物 (7,4) → 相对 (5,3) → 桶 4


def case_shadow_world_ledger():
    class _K:
        def __init__(self):
            self.d = {}

        def kv_get(self, key):
            return self.d.get(key)

        def kv_set(self, key, val):
            self.d[key] = val

    k = _K()
    pred = P.Prediction(reward=0.5, done=False, confidence=0.8,
                        source="trace-onnx",
                        payload={"primitive": "translate", "done_prob": 0.1,
                                 "agent_world": [6, 4], "n_dropped": 0})
    S.settle_world(k, S.WorldStep(
        world="dungeon", action="move:e", pred=pred, sig_before="a",
        sig_after="b", done=False, reward=0.0,
        state_after={"map": {"player": [6, 4]}}))
    S.flush_world(k)
    rows = S.world_log(k, "dungeon")
    assert len(rows) == 1 and rows[0]["pos_hit"] is True, rows
    stt = S.world_stats(k, "dungeon")
    assert stt["n"] == 1 and stt["pos_hit"] == 1.0, stt


def case_trace_done_calibration():
    assert abs(TR.shift_prob(0.5, 0.0) - 0.5) < 1e-9
    assert TR.shift_prob(0.5, -4.0) < 0.05
    assert TR.shift_prob(0.2, 4.0) > 0.8
    # 只改水平不改排序：原概率大的，平移后仍大
    assert TR.shift_prob(0.2, -4.0) < TR.shift_prob(0.6, -4.0)


def case_shadow_writes_predict():
    """第 5 步：世界误差要真的进 predict.py 的登记/对账表。"""
    from core.mk.kernel import MiniKernel
    from core.mk import predict as PR

    k = MiniKernel(":memory:")
    k.kv_set("trace.predict_every", "1")
    k.kv_set("predictor.on", "1")          # P3：决策开关打开才进 predict 台账
    pred = P.Prediction(reward=0.0, done=False, confidence=0.8,
                        source="trace-onnx",
                        payload={"primitive": "translate", "done_prob": 0.05,
                                 "agent_world": [6, 4], "n_dropped": 0})
    # 本用例只测“误差入台账”，不测裁决门；工作区里的 trace_eval.json 可能
    # 处于 degraded（模型迭代期），不能让它决定单测结果。
    orig = S._eval_ok
    S._eval_ok = lambda _k: True
    try:
        S.settle_world(k, S.WorldStep(
            world="dungeon", action="move:e", pred=pred, sig_before="a",
            sig_after="b", done=False, reward=0.0,
            state_after={"map": {"player": [6, 4]}}))
    finally:
        S._eval_ok = orig
    row = k.db.execute(
        "SELECT count(*) n FROM prediction WHERE category='trace_world'").fetchone()
    assert int(row["n"]) == 1, row
    settled = k.db.execute(
        "SELECT status FROM prediction WHERE category='trace_world'").fetchone()
    assert settled["status"] == "hit", settled


def case_shadow_w_row():
    """P2/M7：W 的影子行带 source/latency/slots，且只记录不调质。"""
    from core.mk.kernel import MiniKernel

    k = MiniKernel(":memory:")
    pred = P.Prediction(reward=0.0, done=False, confidence=0.9,
                        source="trace-onnx", world="dungeon",
                        entities={"entities": None, "agent": [6, 4]},
                        payload={"primitive": "translate", "done_prob": 0.02,
                                 "agent_world": [6, 4], "offset": (2, 1),
                                 "slots_in": [[0, 0, 3, 3, 0, 0, 0]],
                                 "latency_ms": 1.7, "n_dropped": 0})
    S.settle_world(k, S.WorldStep(
        world="dungeon", action="move:e", pred=pred, sig_before="a",
        sig_after="b", done=False, reward=0.0,
        state_after={"map": {"player": [6, 4], "walls": [], "golds": [],
                             "monster": [7, 4], "portal": [9, 6]}, "mhp": 30}))
    row = k.db.execute(
        "SELECT source,latency_ms,prev_slots,pred_slots,next_slots,basis "
        "FROM shadow_prediction").fetchone()
    assert row["source"] == "w", dict(row)
    assert int(row["latency_ms"]) == 1
    assert row["prev_slots"] and row["next_slots"], dict(row)
    assert "trace_world" in (row["basis"] or "")
    n_pred = k.db.execute(
        "SELECT count(*) n FROM prediction WHERE category='trace_world'").fetchone()["n"]
    assert int(n_pred) == 0, "predictor.on 默认关时不许调质"


def case_surprise_reconcile():
    """P3/M9：surprise 能读到已裁决预测（修 outcome/status 混用）。"""
    from core.mk.kernel import MiniKernel
    from core.mk import predict as PR
    from core.mk import surprise as SU

    k = MiniKernel(":memory:")
    for i, (outcome, conf) in enumerate((("hit", 0.9), ("miss", 0.8),
                                         ("hit", 0.7), ("miss", 0.6))):
        r = PR.register(k, f"claim{i}", horizon="2026-12-02T23:59:59+00:00",
                        falsifier="外部证据核对", confidence=conf,
                        basis=[], category="trace_world")
        PR.settle(k, r["id"], outcome, note="note")
    rep = SU.reconcile(k)
    assert rep["n"] == 4 and rep["brier"] > 0, rep
    got = SU.consume(k)
    assert got["n"] == 0 or isinstance(got, dict)      # 未 record 时也不崩


def case_p3_reconcile_and_surprise():
    """P3：对账率 100%（登记即裁决），surprise 能区分对/错。"""
    from core.mk.kernel import MiniKernel
    from core.mk import surprise as SU

    k = MiniKernel(":memory:")
    k.kv_set("predictor.on", "1")
    k.kv_set("trace.predict_every", "1")
    k.kv_set("surprise.on", "1")
    orig = S._eval_ok
    S._eval_ok = lambda _k: True          # 同上：单测不依赖工作区里的裁决文件
    try:
        for actual in ([6, 4], [5, 4], [6, 4], [1, 1], [6, 4], [2, 2]):
            pred = P.Prediction(reward=0.0, done=False, confidence=0.95,
                                source="trace-onnx", world="dungeon",
                                entities={"entities": None, "agent": [6, 4]},
                                payload={"primitive": "translate", "done_prob": 0.02,
                                         "agent_world": [6, 4], "offset": (2, 1),
                                         "slots_in": [], "latency_ms": 1.0,
                                         "sem": [1, 1, 1], "n_dropped": 0})
            S.settle_world(k, S.WorldStep(
                world="dungeon", action="move:e", pred=pred, sig_before="a",
                sig_after="b", done=False, reward=0.0,
                state_after={"map": {"player": actual, "walls": [], "golds": [],
                                     "monster": [7, 4], "portal": [9, 6]},
                             "mhp": 30}))
    finally:
        S._eval_ok = orig
    row = k.db.execute(
        "SELECT count(*) n, sum(status IN ('hit','miss')) settled "
        "FROM prediction WHERE category='trace_world'").fetchone()
    assert int(row["n"]) == 6 and int(row["settled"]) == 6, dict(row)
    cons = SU.consume(k)
    assert cons["n"] == 6 and cons["mean"] > 0.1, cons
    assert SU.reconcile(k)["n"] == 6


def case_explain_trace_world():
    """第 5 步：explain 能复述“我预测 X，后来 Y，我错了”。"""
    from core.mk.kernel import MiniKernel
    from core.mk import predict as PR
    from core.mk import explain

    k = MiniKernel(":memory:")
    r = PR.register(k, "做「move:e」后 agent 在 (6, 4)",
                    horizon="2026-12-02T23:59:59+00:00",
                    falsifier="下一步实际 agent 位置不是 (6, 4) 即为错",
                    confidence=0.8, basis=[], category="trace_world")
    PR.settle(k, r["id"], "miss", note="实际在 (5, 4)；done=否")
    got = explain.trace_why(k)
    assert got["ok"] and "我预测" in got["reply"] and "我错了" in got["reply"], got
    a = explain.answer(k, "你之前预测什么了")
    assert a and a["kind"] == "trace", a


def case_adapter_matches_holdout():
    """P0：适配器与训练侧编码逐位一致（任务书 §4.1 / §7）。"""
    import numpy as np

    p = os.path.join(ROOT, "training", "trace", "release_v27",
                     "trace_full_v27", "data", "holdout.npz")
    if not os.path.exists(p):
        print("  (skip: holdout.npz 缺失)")
        return
    z = np.load(p)
    s, m = z["s"][:256], z["m"][:256]
    if s.shape[1] != TA.MAX_ENT:
        print(f"  (skip: holdout 槽位 {s.shape[1]} != 当前 {TA.MAX_ENT}，待重生成)")
        return
    for i in range(len(s)):
        ents = []
        for j in range(s.shape[1]):
            if m[i, j] < 0.5:
                continue
            t = int(np.argmax(s[i, j, :10]))
            x = int(round(float(s[i, j, 10]) * 6))
            y = int(round(float(s[i, j, 11]) * 6))
            a = [int(round(float(s[i, j, 12 + k]) * 8)) for k in range(3)]
            ents.append((t, x, y, a[0], a[1], a[2]))
        s2, m2 = TA.encode_entities(ents)
        assert np.array_equal(s2, s[i]), f"row {i} s 不一致"
        assert np.array_equal(m2, m[i]), f"row {i} m 不一致"


def case_schema_drift_detects():
    """R2：schema 常量漂移 → schema_ok False，自动停用。"""
    import json
    import tempfile
    from pathlib import Path

    src = json.loads((P.MODEL_PATH.parent / "trace_w.schema.json").read_text(
        encoding="utf-8"))
    bad = dict(src.get("constants") or {})
    bad["TYPES"] = list(reversed(bad.get("TYPES") or []))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bad.json"
        p.write_text(json.dumps({"constants": bad}), encoding="utf-8")
        assert TR.schema_ok(p) is False
    assert TR.schema_ok() is True


def case_timeout_degrades():
    """R5：超过 20ms → 丢弃 + timeout 计数，不拖住一拍。"""
    import time as _t

    class Slow:
        name = "slow"

        def available(self):
            return True

        def applicable(self, **kw):
            return True

        def step(self, **kw):
            _t.sleep(0.05)
            return P.Prediction(source="slow")

    before = P._STATS["timeout"]
    out = P.predict_step(predictors=[Slow()])
    assert out.source == "none" and out.degraded is True
    assert P._STATS["timeout"] == before + 1


def case_charge_simulate():
    """M2：神经路也要扣预算；predictor.charge=0 可关。"""
    from core.mk.kernel import MiniKernel
    from core.mk import budget

    k = MiniKernel(":memory:")
    before = budget.budget(k)["spent"]
    TR.charge(k)
    assert budget.budget(k)["spent"] > before
    spent = budget.budget(k)["spent"]
    k.kv_set("predictor.charge", "0")
    TR.charge(k)
    assert budget.budget(k)["spent"] == spent


def case_last_confidence_per_world():
    """M5：置信按世界分开存；多世界并发不猜。"""
    P._STATS["conf_by_world"].clear()
    P._stat(ok=True, conf=0.9, world="dungeon")
    assert P.last_confidence("dungeon") == 0.9
    assert P.last_confidence() == 0.9
    P._stat(ok=True, conf=0.4, world="gomoku")
    assert P.last_confidence() is None              # 两个世界 → 不猜
    assert P.last_confidence("gomoku") == 0.4


def case_shadow_migration():
    """M7：老库打开时自动补 shadow_prediction 的 8 列。"""
    import os
    import sqlite3
    import tempfile
    from core.mk.kernel import MiniKernel

    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        con = sqlite3.connect(path)
        con.execute(
            "CREATE TABLE shadow_prediction (id TEXT PRIMARY KEY, prev_id TEXT NOT NULL,"
            " next_id TEXT NOT NULL, top3 TEXT NOT NULL, hit INTEGER, rank INTEGER,"
            " rpe REAL, basis TEXT, created_at TEXT, settled_at TEXT)")
        con.commit()
        con.close()
        k = MiniKernel(path)
        cols = {r["name"] for r in k.db.execute(
            "PRAGMA table_info(shadow_prediction)")}
        need = {"source", "latency_ms", "prev_slots", "pred_slots",
                "next_slots", "action", "sem", "world"}
        assert need <= cols, (need - cols)
        k.close()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def case_adapter_entry_and_error():
    """M1：统一 encode 入口；未知世界/坏状态抛 AdapterError。"""
    st = _dungeon_state()
    enc = TA.encode(st, "move:e", "dungeon", dungeon.semantics("move:e"))
    assert enc["meta"]["schema"] == "v1"
    assert enc["meta"]["unknown_action"] is False
    for args in ((st, "x", "gomoku"), ({}, "x", "dungeon")):
        try:
            TA.encode(*args)
            assert False, args
        except TA.AdapterError:
            pass
    rest = TA.encode(st, "rest:here", "dungeon", dungeon.semantics("rest:here"))
    assert rest["meta"]["unknown_action"] is True


def case_trace_onnx_smoke():
    """真模型在岗时才跑；缺失时跳过（不把 CI 变成硬依赖）。"""
    p = P.OnnxPredictor()
    if not p.available():
        print("  (skip: onnxruntime 或 trace_w.onnx 缺失)")
        return
    sem = dungeon.semantics("move:e")
    pred = P.trace_step(state=_dungeon_state(), action="move:e",
                        world="dungeon", sem=sem)
    assert pred is not None, "真模型在岗却返回 None"
    assert pred.source == "trace-onnx" and pred.world == "dungeon"
    assert pred.in_distribution and pred.quantized
    # 四 ONNX 在岗（2026-12-16 起 models/ 装了 v7b 包）：primitive="v4"，z 为 128d
    assert pred.payload["primitive"] in ("translate", "neural", "toggle", "swap", "v4")
    if pred.payload["primitive"] == "v4":
        assert pred.payload["z"].shape[-1] == TR.model_z_dim() == 128


def case_memory_pair_semantics():
    s = MP.semantics("mp_flip:3:4")
    assert s.effect == "toggle", s
    assert s.selector == "coord", s
    assert (s.arg1, s.arg2) == (3.0, 4.0), s
    assert s.ids() == (EFFECT_ID["toggle"], SELECTOR_ID["coord"]), s
    assert declared("memory_pair", "mp_flip")


def case_unknown_action_not_guessed():
    s = lookup("memory_pair", "no_such_action:1:2")
    assert s.effect == "none" and s.selector == "none", s
    assert (s.arg1, s.arg2) == (1.0, 2.0), s


def case_from_game():
    g = from_game(GridGoal(), (0, 1, 0))
    assert (g.effect, g.selector) == ("translate", "agent"), g
    s = from_game(SwapWorld(), (0, 1, 0))
    assert (s.effect, s.selector) == ("swap", "coord"), s


class _None:
    name = "none-impl"

    def available(self):
        return True

    def step(self, **kw):
        return None


class _Stub:
    name = "stub"

    def available(self):
        return True

    def step(self, **kw):
        return P.Prediction(entities="next", confidence=0.5, source=self.name)


class _Down:
    name = "down"

    def available(self):
        return False

    def step(self, **kw):
        raise AssertionError("不可用的预测器不应被调用")


def case_fallback_order():
    out = P.predict_step(state="s", action=None, predictors=[_None(), _Stub()])
    assert out.source == "stub" and not out.degraded, out


def case_all_down():
    out = P.predict_step(state="s", action=None, predictors=[_Down()])
    assert out.source == "none" and out.degraded, out


def case_onnx_missing_is_degraded():
    p = P.OnnxPredictor(path="/nonexistent/trace_w.onnx")
    assert not p.available()
    st = P.status([p, P.HeuristicPredictor()])
    assert st["active"] == "heuristic", st
    assert st["degraded"] is True, st


def main():
    tasks = [
        ("记忆翻牌语义 = toggle/coord", case_memory_pair_semantics),
        ("地牢语义 = translate/agent + 方向参数", case_dungeon_semantics),
        ("五子棋语义 = place/coord + 行列", case_gomoku_semantics),
        ("接龙语义 = place/coord", case_wordchain_semantics),
        ("适配层：dungeon 7×7 裁剪", case_trace_encode_dungeon),
        ("适配层：translate 解码", case_trace_decode_translate),
        ("适配层：撞墙不穿墙", case_trace_decode_wall_blocks),
        ("适配层：能力门 + 3×3 桶", case_trace_gate_and_buckets),
        ("影子：世界一步账本", case_shadow_world_ledger),
        ("done 校准只改水平", case_trace_done_calibration),
        ("适配器与 holdout 逐位一致", case_adapter_matches_holdout),
        ("影子：误差写入 predict 台账", case_shadow_writes_predict),
        ("影子：W 行列（source/slots）", case_shadow_w_row),
        ("surprise：对账读到裁决", case_surprise_reconcile),
        ("P3：对账率 + surprise 区分度", case_p3_reconcile_and_surprise),
        ("R2：schema 漂移可检测", case_schema_drift_detects),
        ("R5：20ms 超时降级", case_timeout_degrades),
        ("M2：神经路扣预算", case_charge_simulate),
        ("M5：置信按世界隔离", case_last_confidence_per_world),
        ("M7：老库自动补列", case_shadow_migration),
        ("M1：统一 encode 入口 + AdapterError", case_adapter_entry_and_error),
        ("解释：我预测 X 后来 Y", case_explain_trace_world),
        ("适配层：真 ONNX 冒烟", case_trace_onnx_smoke),
        ("未注册动作不猜", case_unknown_action_not_guessed),
        ("合成世界读 describe()", case_from_game),
        ("预测器回退顺序", case_fallback_order),
        ("全部不可用即降级", case_all_down),
        ("ONNX 缺失时降级到规则", case_onnx_missing_is_degraded),
    ]
    ok, bad = [], []
    for name, fn in tasks:
        try:
            fn()
            ok.append(name)
            print(f"PASS | {name}")
        except Exception as e:                       # noqa: BLE001
            bad.append(name)
            print(f"FAIL | {name}: {e}")
    print(f"\n{'=' * 56}\n{len(ok)} passed, {len(bad)} failed")
    if bad:
        print("失败项：", "、".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
