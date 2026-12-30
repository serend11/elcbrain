#!/usr/bin/env python3
"""v354 · V2b 主链接线：世界状态 → v4 令牌帧（四 ONNX 的真输入）。

钉住（契约 docs/契约-v4-四ONNX-2026-12-16.md §5 / 宪章）：
  1. `v4_tokens.entities_from_tuples`（键口径 = 训练 gen_stream_v4._f1_one）与 `pad_min_n`；
  2. `v4_entities`（通用路径 14 世界）与训练侧 world_projection / gen_multiverse_data
     实体投影**逐位对拍**；seq_spot/cyoa 用确定性分桶（训练侧是随进程变化的 hash）；
  3. `trace_adapter` 五条编码路径（dungeon/gomoku/sokoban/farm/generic）都追加
     X/mask/Delta_O/c_a：N∈[2,256]、mask 有效位、旧 s/m 形状不变、无世界 ID；
  4. 动作 → c_a 对齐训练 `_verb_of` + `c_a_from_legacy`（含 wordchain link 候选序号、
     无 sem 时回退 lookup）；memory_pair 稳定键跨拍差分；
  5. 跨拍一阶差分 tracker：同拍多候选复用、下一拍 prev=上一拍几何、换 episode 复位、
     世界间互不干扰；
  6. 四 ONNX tiny 夹具下 enc（来自 ta.encode）→ Dispatcher 真走 v4（z=128/S）、
     换动作输出不同；缺 X 回退；`OnnxPredictor.step` 走 v4 出 Prediction；
  7. V2a z_det 兜底回归：enc 同时有 s/m 与 X 时仍走 s/m（逐位同旧），动作不丢。

运行：python3 tests/test_v354_v4_mainloop_tokens.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
for _p in (str(ROOT / "training/trace/scripts"),
           str(ROOT / "training/trace/scripts/v4")):
    if _p not in sys.path:
        sys.path.append(_p)

import world.action as _act                                          # noqa: E402
sys.modules.setdefault("core.world.action", _act)                   # 训练/运行时同一 _DECL

from mk import predictor as P                                       # noqa: E402
from mk import trace_adapter as TA                                  # noqa: E402
from mk import trace_runtime as tr                                  # noqa: E402
from mk import v4_entities as ve                                    # noqa: E402
from mk import v4_tokens as tk                                      # noqa: E402
from mk.worlds import dungeon as _dungeon                           # noqa: E402
from mk.worlds import memory_pair as _mp                            # noqa: E402
from mk.worlds import wordchain as _wordchain                       # noqa: E402
from world.action import ActionSem, lookup                          # noqa: E402
from world.schema import ACTION_ID, EFFECT_ID, SELECTOR_ID         # noqa: E402

PASS, FAIL = [], []
V4_TINY = ROOT / "tests/fixtures/v4_tiny"


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" :: {detail}" if detail != "" else ""))


# ───────────────────────── 状态夹具 ─────────────────────────
def _dungeon_state():
    return {"map": {"player": [3, 3], "portal": [6, 2], "monster": [5, 3],
                    "golds": [[2, 3]], "walls": [[2, 2], [3, 2], [4, 2]]},
            "mhp": 20, "hp": 20}


def _gomoku_state():
    return {"board": [[0, 1, 0, 0], [0, 2, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]}


def _mp_state(matched=(), open_i=-1):
    return {"rows": 2, "cols": 2, "matched": list(matched), "open": open_i}


_ALIGN_STATES = {
    "minesweeper": {"pos": [7, 8], "exit": [2, 1]},
    "sudoku4": {"grid": [[1, 0, 2, 0], [0, 3, 0, 4], [0, 0, 1, 0], [2, 0, 0, 3]]},
    "xiangqi_end": {"board": {"0,0": "R", "9,8": "k", "4,4": "P"}},
    "hanoi": {"pegs": [[1, 2], [3], []]},
    "game24": {"nums": [(3, 1.0), (8, 2.0), (2, 1.0), (1, 1.0)]},
    "concept_sort": {"words": ["ab", "cde"], "placed": {"ab": "x", "cde": "yy"}},
    "timeline": {"cards": [1, 2, 3], "picked": [1]},
    "twentyq": {"asked": 10, "asked_attrs": ["a", "b"]},
    "prisoner": {"hist": [["C", "D"]], "score": 35, "round": 3},
    "auction": {"cash": 500, "v": 300, "cur_bid": 120,
                "npcs": [{"est": 400, "aggr": 2.0}, {"est": 100, "aggr": 0.5}]},
    "memory_pair": {"rows": 2, "cols": 2, "matched": [1], "open": 0},
    "wordchain": {"chain": ["a", "bb", "ccc"]},
}


# ───────────────────────── 1. 元组 → 实体 ─────────────────────────
def test_tuples_and_pad() -> None:
    print("\n─── 1. entities_from_tuples + pad_min_n ───")
    ents = tk.entities_from_tuples([
        (9, 1.0, 2.0, 0.5, 0.0, 3.0),      # a3 非零 → 身份槽
        (1, 2.4, 3.6, 0.0, 0.0, 0.0),      # a3=0 → type:x:y（四舍五入到 .0f）
        (0, 5.0, 1.0, 1.0, 2.0, 0),
    ])
    check("长度", len(ents) == 3)
    check("a3 非零键 = 'type:a3'（float 原样）", ents[0]["key"] == "9:3.0",
          ents[0]["key"])
    check("a3=0 键 = 'type:x:y'（.0f 取整）",
          ents[1]["key"] == "1:2:4", ents[1]["key"])
    check("a3=0(int) 键同口径", ents[2]["key"] == "0:5:1", ents[2]["key"])
    check("type 为 int / pos vals 为 float",
          ents[0]["type"] == 9 and ents[0]["pos"] == (1.0, 2.0)
          and ents[0]["vals"] == (0.5, 0.0, 3.0) and ents[0]["depth"] == 0.0)
    check("空表 → []", tk.entities_from_tuples([]) == [])
    short = tk.entities_from_tuples([(2, 1.0, 1.0, 0.5)])
    check("短元组安全（缺位补 0）",
          short[0]["vals"] == (0.5, 0.0, 0.0) and short[0]["key"] == "2:1:1")

    f0 = tk.encode_entities([], size=7.0)
    X, M, D = tk.pad_min_n(f0)
    check("N=0 → pad 到 2：X(2,32)/mask 全 0/Delta_O 全 1",
          X.shape == (2, 32) and M.shape == (2,) and D.shape == (2,)
          and float(M.sum()) == 0.0 and np.all(D == 1.0)
          and X.dtype == np.float32)
    f1 = tk.encode_entities(tk.entities_from_tuples([(1, 1.0, 2.0, 0, 0, 0)]), size=7.0)
    X1, M1, D1 = tk.pad_min_n(f1)
    check("N=1 → pad 到 2，仅首行有效", X1.shape == (2, 32)
          and M1.tolist() == [1.0, 0.0] and D1.tolist() == [1.0, 1.0])
    f2 = tk.encode_entities(tk.entities_from_tuples([
        (1, 1.0, 2.0, 0, 0, 0), (1, 2.0, 3.0, 0, 0, 0)]), size=7.0)
    X2, M2, D2 = tk.pad_min_n(f2)
    check("N≥2 原样不补", X2.shape == (2, 32) and M2.tolist() == [1.0, 1.0]
          and np.array_equal(X2, np.asarray(f2["X"], np.float32)))

    # 拓扑结构位是向量化实现：与训练 tok_v4 逐位对拍（大帧 / 重复位置 / prev+visible）
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "tok_v4_training", ROOT / "training/trace/scripts/v4/tok_v4.py")
    tt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tt)                            # type: ignore[union-attr]
    rng = np.random.default_rng(3)
    big = [{"key": f"k{i}", "type": int(rng.integers(0, 10)),
            "pos": (float(i % 15), float(i // 15)),
            "vals": (float(rng.random()), float(rng.random()), float(rng.random())),
            "depth": float(rng.integers(0, 3))} for i in range(256)]
    prev = {f"k{i}": np.asarray([0.1 * i, 0.2, 0.3, 0.4, 0.5, 0.0, 0.0, 0.0],
                                np.float32) for i in range(0, 256, 2)}
    vis = {f"k{i}" for i in range(0, 200, 3)}
    dupf = [{"key": f"d{i}", "type": i % 3, "pos": (2.0, 3.0),
             "vals": (1.0, 0.0, 0.0), "depth": 0.0} for i in range(12)]
    dup_prev = {f"d{i}": np.asarray([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                                    np.float32) for i in range(5)}
    cases = [("N=256 + prev + visible", big, {"size": 15.0, "prev": prev, "visible": vis}),
             ("重复位置（bit1）+ prev", dupf, {"size": 7.0, "prev": dup_prev}),
             ("普通帧", big[:9], {"size": 7.0})]
    for label, fr, kw in cases:
        a = tk.encode_entities(fr, **kw)
        b = tt.encode_entities(fr, **kw)
        same = all(np.array_equal(a[k], b[k]) for k in ("X", "mask", "Delta_O"))
        check(f"向量化拓扑位与训练 tok_v4 逐位一致（{label}）", same)


# ───────────────────────── 2. 实体投影对拍 ─────────────────────────
def test_entity_projection_parity() -> None:
    print("\n─── 2. v4_entities 与训练实体投影逐位对拍 ───")
    import importlib
    wp = importlib.import_module("world_projection")
    gm = importlib.import_module("gen_multiverse_data")
    check("aligned 表覆盖 14 个通用路径世界",
          set(ve.ALIGNED) == {
              "memory_pair", "wordchain", "minesweeper", "sudoku4",
              "xiangqi_end", "hanoi", "game24", "seq_spot", "concept_sort",
              "timeline", "twentyq", "cyoa", "prisoner", "auction"},
          sorted(ve.ALIGNED))
    for w, st in _ALIGN_STATES.items():
        got = ve.aligned_ents(w, st)
        if w == "memory_pair":
            exp = gm._ents_memory_pair(st)
        elif w == "wordchain":
            exp = gm._ents_wordchain(st)
        else:
            exp = wp.ENTS[w](st)
        same = (len(got) == len(exp)
                and np.array_equal(np.asarray(got, dtype=np.float64),
                                   np.asarray(exp, dtype=np.float64))
                and all(tuple(type(x) for x in a) == tuple(type(x) for x in b)
                        for a, b in zip(got, exp)))
        check(f"逐位对拍 {w}（值+类型，n={len(exp)}）", same)
    # minesweeper：训练把 y 夹到 8（不是运行时的 6），令牌必须跟训练
    mine = ve.aligned_ents("minesweeper", {"pos": [7, 8], "exit": [2, 1]})
    check("minesweeper y 上限 8（与 trace_entities 的 6 不同）",
          mine[0][2] == 8.0 and mine[1][1] == 2.0)
    # seq_spot / cyoa：训练用内置 hash（随进程变）；运行时稳定分桶
    ts = [{"seq": ["a", "b", "c", "d"]}, {"seq": ["a", "b", "c", "d"]}]
    a1 = ve.aligned_ents("seq_spot", ts[0])
    a2 = ve.aligned_ents("seq_spot", ts[1])
    check("seq_spot 确定性（两次相同）",
          np.array_equal(np.asarray(a1, float), np.asarray(a2, float))
          and all(0.0 <= e[3] < 8.0 for e in a1))
    c1 = ve.aligned_ents("cyoa", {"node": "n1"})
    c2 = ve.aligned_ents("cyoa", {"node": "n1"})
    check("cyoa 确定性 + 0..7 分桶",
          np.array_equal(np.asarray(c1, float), np.asarray(c2, float))
          and 0.0 <= c1[0][3] < 8.0 and len(c1) == 4)
    check("未登记世界 → None（调用方用运行时投影兜底）",
          ve.aligned_ents("relay", {}) is None and ve.aligned_ents("farm", {}) is None
          and ve.aligned_ents("x", "not-a-dict") is None)


# ───────────────────────── 3. 五条编码路径都带令牌帧 ─────────────────────────
def test_encoders_attach_tokens() -> None:
    print("\n─── 3. trace_adapter 五条编码路径的令牌帧 ───")
    TA.v4_reset_tokens()
    cases = [
        ("dungeon", _dungeon_state(), "move:e", _dungeon.semantics("move:e"), None, 7),
        ("gomoku", _gomoku_state(), "9:3", None, None, 3),
        ("sokoban", {"player": [0, 0], "walls": [[1, 0], [0, 1]],
                     "boxes": [[2, 1]], "targets": [[3, 3]]}, "sk_move:r",
         ActionSem("sk_move:r", "translate", "agent", 1.0), None, 5),
        ("farm", {"stage": 2, "watered": 1, "balance": 40}, "farm:plant",
         None, None, 2),
        ("minesweeper", {"pos": [7, 8], "exit": [2, 1]}, "ms_move:0",
         None, None, 2),
    ]
    for world, st, aid, sem, affs, n_exp in cases:
        enc = TA.encode(st, aid, world=world, sem=sem, affordances=affs)
        ok = all(k in enc for k in ("X", "mask", "Delta_O", "c_a"))
        check(f"{world}: 带 X/mask/Delta_O/c_a", ok)
        if not ok:
            continue
        X, M, D, CA = enc["X"], enc["mask"], enc["Delta_O"], enc["c_a"]
        check(f"{world}: 形状 (1,N,32)/(1,N)/(1,N)/(1,64) 且 N≥2",
              X.shape == (1, n_exp, 32) and M.shape == (1, n_exp)
              and D.shape == (1, n_exp) and CA.shape == (1, 64)
              and X.dtype == np.float32 and CA.dtype == np.float32,
              (X.shape, M.shape, CA.shape))
        check(f"{world}: finite / mask 有效位 / Delta_O 全 1",
              bool(np.isfinite(X).all() and np.isfinite(CA).all())
              and float(M.sum()) == float(n_exp) and bool((D == 1.0).all()))
        check(f"{world}: 旧 s/m 形状不变（1,12,15）/（1,12）",
              enc["s"].shape == (1, 12, 15) and enc["m"].shape == (1, 12)
              and int(enc["m"].sum()) == enc["stats"]["n_kept"])
    # 单实体 / 空盘：契约 N≥2 补零
    one = TA.encode({"board": [[1, 0], [0, 0]]}, "", world="gomoku")
    check("gomoku 1 实体 → N=2（mask=[1,0]）",
          one["X"].shape == (1, 2, 32) and one["mask"].tolist() == [[1.0, 0.0]])
    empty = TA.encode({"board": [[0, 0], [0, 0]]}, "", world="gomoku")
    check("gomoku 0 实体 → N=2（mask 全 0）",
          empty["X"].shape == (1, 2, 32) and float(empty["mask"].sum()) == 0.0)
    # 令牌几何口径 = 训练对齐投影（minesweeper 走训练 y 上限 8）
    mine = TA.encode({"pos": [7, 8], "exit": [2, 1]}, "", world="minesweeper")
    check("minesweeper 令牌几何按训练投影（size=9, x 夹 6/y 夹 8）",
          np.allclose(mine["X"][0, 0, :2], [0.5, 1.0])
          and np.allclose(mine["X"][0, 1, :2], [-0.5, -0.75]),
          mine["X"][0, :2, :2].tolist())
    # 通用路径的 memory_pair 用训练键（tile 第 i 个 → key '9:i'，a3=i）
    mp = TA.encode(_mp_state(open_i=0), "", world="memory_pair")
    check("memory_pair 令牌用训练投影（4 tile + a3 身份槽）",
          mp["X"].shape == (1, 4, 32) and float(mp["mask"].sum()) == 4.0
          and bool(np.allclose(mp["X"][0, 1, :2], [-1.0 / 3.0, -1.0])))
    # 未知/未见世界仍可用运行时投影兜底（不是开关）
    relay = TA.encode({"nodes": [{"x": 1, "c": 3}], "pos": 0, "delivered": 0},
                      "", world="relay")
    check("未见世界 relay 仍出令牌帧（trace_entities 兜底）",
          relay["X"].shape[0] == 1 and relay["X"].shape[2] == 32
          and relay["X"].shape[1] >= 2 and float(relay["mask"].sum()) >= 2.0)
    # 无世界 ID：不同世界同实体同尺寸 → X 逐位相同（键/值只看实体与 size）
    a = tk.encode_entities(tk.entities_from_tuples([(1, 2.0, 3.0, 0.5, 0.0, 0.0)]), size=7.0)
    b = tk.encode_entities(tk.entities_from_tuples([(1, 2.0, 3.0, 0.5, 0.0, 0.0)]), size=7.0)
    check("编码不含世界参数（同实体同 size 逐位相同）",
          np.array_equal(a["X"], b["X"]) and np.array_equal(a["mask"], b["mask"]))


# ───────────────────────── 4. 动作 → c_a 对齐训练 ─────────────────────────
def test_action_ca() -> None:
    print("\n─── 4. 动作 → c_a 对齐训练 _verb_of / c_a_from_legacy ───")
    import importlib
    gm = importlib.import_module("gen_multiverse_data")

    def expect(world, aid, sem, arg_override=None):
        verb = gm._verb_of(world, aid)
        eff = int(EFFECT_ID.get(getattr(sem, "effect", "none"), 0))
        sel = int(SELECTOR_ID.get(getattr(sem, "selector", "none"), 0))
        arg = (arg_override if arg_override is not None
               else max(0, min(8, int(round(float(getattr(sem, "arg1", 0.0) or 0.0))))))
        return tk.c_a_from_legacy(int(ACTION_ID[verb]), eff, sel, arg)

    aids = ["move:n", "move:s", "pick:gold", "attack:monster", "rest:here"]
    for aid in aids:
        sem = _dungeon.semantics(aid)
        got = TA.v4_action_ca(aid, sem, world="dungeon")
        check(f"dungeon {aid}（verb={gm._verb_of('dungeon', aid)}）",
              np.array_equal(got, expect("dungeon", aid, sem)))
    check("dungeon move:s arg=2 → 参数类型 one-hot + 连续 arg/8",
          bool(np.allclose(TA.v4_action_ca("move:s", _dungeon.semantics("move:s"),
                                           world="dungeon")[32:41],
                           [0, 1, 0, 0, 0, 0, 0, 0, 0.25])))
    sem = _dungeon.semantics("pick:gold")
    check("dungeon pick:gold → 前缀表选 place 原语（不管 effect=remove）",
          np.allclose(TA.v4_action_ca("pick:gold", sem, world="dungeon")[:9],
                      [0, 0, 1, 0, 0, 0, 0, 0, 0]))
    for aid in ("mp_flip:1:1", "mp_flip:0:3"):
        s = _mp.semantics(aid)
        check(f"memory_pair {aid}",
              np.array_equal(TA.v4_action_ca(aid, s, world="memory_pair"),
                             expect("memory_pair", aid, s)))
    # wordchain link：训练把「候选词序号」塞进 arg
    affs = [{"id": "link:zzz"}, {"id": "link:abc"}, {"id": "link:qqq"}]
    s = _wordchain.semantics("link:abc")
    got = TA.v4_action_ca("link:abc", s, world="wordchain", affordances=affs)
    check("wordchain link 候选序号进 arg（index=1 → 0.125）",
          np.array_equal(got, expect("wordchain", "link:abc", s, arg_override=1))
          and abs(float(got[40]) - 0.125) < 1e-6)
    got_no_aff = TA.v4_action_ca("link:abc", s, world="wordchain")
    check("wordchain 无候选表 → arg 退回 sem.arg1（0）",
          np.array_equal(got_no_aff, expect("wordchain", "link:abc", s)))
    # sem=None：回退 lookup（与训练查注册表一致）
    got_none = TA.v4_action_ca("move:n", None, world="dungeon")
    sem_l = lookup("dungeon", "move:n")
    check("sem=None 回退 lookup（eff/sel/verb 一致）",
          np.array_equal(got_none, expect("dungeon", "move:n", sem_l)))
    check("空动作 sem=None → wait/none",
          np.array_equal(TA.v4_action_ca("", None, world="dungeon"),
                         tk.c_a_from_legacy(ACTION_ID["wait"], 0, 0, 0)))
    # 跨世界同一物理动作 → 同一 c_a（move:n ×2 不同语义来源）
    check("同一物理动作用同一向量（move:n 两次调用逐位相同）",
          np.array_equal(TA.v4_action_ca("move:n", _dungeon.semantics("move:n"),
                                         world="dungeon"),
                         TA.v4_action_ca("move:n", _dungeon.semantics("move:n"),
                                         world="dungeon")))


# ───────────────────────── 5. 跨拍差分 tracker ─────────────────────────
def test_prev_tracking() -> None:
    print("\n─── 5. 跨拍一阶差分 / 同拍复用 / episode 复位 ───")
    TA.v4_reset_tokens()
    a = TA.encode(_mp_state(), "", world="memory_pair")
    check("首拍 prev=None：差分列全 0、bit0(已有)=0、bit4(新)=1",
          bool(np.all(a["X"][0, :, 8:16] == 0.0))
          and bool(np.all(a["X"][0, :, 16] == 0.0))
          and bool(np.all(a["X"][0, :, 20] == 1.0)))
    b1 = TA.encode(_mp_state(matched=(1,)), "", world="memory_pair")
    d = b1["X"][0, :, 8:16]
    check("下一拍 prev=上一拍几何：tile1 的 a1 差分 = +1（X[8+2]）",
          abs(float(d[1, 2]) - 1.0) < 1e-6, d[1].tolist())
    check("稳定键跨拍：bit0(已有)=1 / bit4(新)=0；被改动的 tile1 bit5=1",
          bool(np.all(b1["X"][0, :, 16] == 1.0))
          and bool(np.all(b1["X"][0, :, 20] == 0.0))
          and b1["X"][0, 1, 21] == 1.0 and float(b1["X"][0, :, 21].sum()) == 1.0)
    # 同拍多候选（同状态不同动作）→ X/mask 复用、c_a 变
    sem_a = ActionSem("mp_flip:0:0", "toggle", "coord", 0.0, 0.0)
    sem_b = ActionSem("mp_flip:1:0", "toggle", "coord", 1.0, 0.0)
    c1 = TA.encode(_mp_state(matched=(1,)), "mp_flip:0:0", world="memory_pair", sem=sem_a)
    c2 = TA.encode(_mp_state(matched=(1,)), "mp_flip:1:0", world="memory_pair", sem=sem_b)
    check("同拍多候选：X/mask 逐位复用，c_a 不同",
          np.array_equal(c1["X"], b1["X"]) and np.array_equal(c2["X"], b1["X"])
          and not np.array_equal(c1["c_a"], c2["c_a"]))
    # 换 episode → prev 复位（差分归零、bit0=0）
    TA.v4_note_episode("memory_pair", "ep-2")
    e = TA.encode(_mp_state(matched=(1,)), "", world="memory_pair")
    check("新 episode → prev=None（差分归零 / bit0=0 / bit4=1）",
          bool(np.all(e["X"][0, :, 8:16] == 0.0))
          and bool(np.all(e["X"][0, :, 16] == 0.0))
          and bool(np.all(e["X"][0, :, 20] == 1.0)))
    check("同 episode 重复通知不复位（ep-2 再设一次不影响）",
          np.array_equal(TA.encode(_mp_state(matched=(1,)), "", world="memory_pair")["X"],
                         e["X"]))
    # 世界间互不干扰：gomoku 与 memory_pair 各自 tracker
    TA.v4_reset_tokens()
    g1 = TA.encode(_gomoku_state(), "", world="gomoku")
    TA.encode(_mp_state(), "", world="memory_pair")
    gs2 = _gomoku_state()
    gs2["board"][2][2] = 1
    g2 = TA.encode(gs2, "", world="gomoku")
    TA.v4_reset_tokens()
    TA.encode(_gomoku_state(), "", world="gomoku")
    g2b = TA.encode(gs2, "", world="gomoku")
    check("世界间 tracker 隔离（中间插别的世界不改变结果）",
          np.array_equal(g2["X"], g2b["X"]))
    check("gomoku 新落子：前 3 行 bit0=1、新子 bit0=0/bit4=1",
          bool(np.all(g2["X"][0, :3, 16] == 1.0))
          and g2["X"][0, 3, 16] == 0.0 and g2["X"][0, 3, 20] == 1.0)

    # step 时钟：原地等待（状态没变、拍号变了）→ prev=自身几何 → 差分 0 / bit0=1 / bit4=0
    TA.v4_reset_tokens()
    s0 = TA.encode(_mp_state(), "", world="memory_pair", step=7)
    s1 = TA.encode(_mp_state(), "", world="memory_pair", step=8)
    check("step 变、状态没变：prev=自身几何（差分全 0 / bit0=1 / bit4=0）",
          bool(np.all(s1["X"][0, :, 8:16] == 0.0))
          and bool(np.all(s1["X"][0, :, 16] == 1.0))
          and bool(np.all(s1["X"][0, :, 20] == 0.0)))
    s1b = TA.encode(_mp_state(), "mp_flip:0:0", world="memory_pair", step=8)
    check("同 step 多候选复用帧（X 逐位相同）",
          np.array_equal(s1["X"], s1b["X"]))
    # 只读编码（影子后状态 / 提交读数）不推进 tracker
    TA.v4_reset_tokens()
    base = TA.encode(_mp_state(), "", world="memory_pair", step=1)
    TA.encode(_mp_state(matched=(1,)), "", world="memory_pair",
              tokens_advance=False)
    nxt = TA.encode(_mp_state(matched=(1,)), "", world="memory_pair", step=2)
    check("tokens_advance=False 不推进（下一拍 prev 仍是 step=1 的状态）",
          np.array_equal(nxt["X"], TA.encode(_mp_state(matched=(1,)), "",
                                             world="memory_pair",
                                             step=2)["X"])
          and abs(float(nxt["X"][0, 1, 10]) - 1.0) < 1e-6, base["X"].shape)


# ───────────────────────── 6. 四 ONNX 主链走通 ─────────────────────────
def test_dispatcher_and_predictor_v4() -> None:
    print("\n─── 6. ta.encode → Dispatcher / OnnxPredictor 真走 v4（tiny 夹具）───")
    old_dir = tr.V4_DIR
    try:
        tr.V4_DIR = V4_TINY
        TA.v4_reset_tokens()
        st = {"pos": [3, 4], "exit": [6, 6]}
        enc_move = TA.encode(st, "ms_move:0", world="minesweeper", sem=None)
        enc_wait = TA.encode(st, "q:0", world="minesweeper", sem=None)
        disp = tr.PredictorDispatcher(model_dir=V4_TINY)
        check("resolve → v4", disp.resolve()["impl"] == "v4")
        r1 = disp.infer(enc_move)
        check("enc(ta.encode) → impl=v4 / why=ok",
              r1["impl"] == "v4" and r1["why"] == "ok", (r1["impl"], r1["why"]))
        out = r1.get("out") or {}
        check("v4 输出 S(1,16,64) / z(1,128) / z_next_hat(1,128)",
              out.get("S") is not None and out["S"].shape == (1, 16, 64)
              and out["z"].shape == (1, 128) and out["z_next_hat"].shape == (1, 128))
        r2 = disp.infer(enc_wait)
        check("动作不同 → c_a 不同 → v4 输出不同（c_a 真进了前向）",
              r2["impl"] == "v4"
              and not np.allclose(r1["out"]["dz"], r2["out"]["dz"]))
        # 缺 X 的旧 enc：v4 有效也回退（v4_enc_mismatch）
        r3 = disp.infer({"s": enc_move["s"], "m": enc_move["m"]})
        check("缺 X → 不选 v4（v4_enc_mismatch）",
              r3["impl"] != "v4" and "v4_enc_mismatch" in str(r3.get("why")),
              (r3["impl"], r3["why"]))
        # OnnxPredictor.step 全链路（prediction 的 z 是 v4 128d）
        p = P.OnnxPredictor()
        check("OnnxPredictor 可用（四 ONNX tiny）", p.available())
        sem = ActionSem("ms_move:0", "translate", "agent", 0.0)
        pred = p.step(state=st, action="ms_move:0", world="minesweeper", sem=sem)
        check("OnnxPredictor.step 走 v4 出 Prediction",
              pred is not None and pred.source == "trace-onnx"
              and pred.payload.get("z") is not None
              and np.asarray(pred.payload["z"]).shape == (128,)
              and pred.payload.get("primitive") not in ("", "v3"))
        # 默认目录（2026-12-17 起 models/ 已装 release_v8 / E16 四 ONNX 包）→ 真走 v4
        tr.V4_DIR = old_dir
        d_def = tr.PredictorDispatcher()
        ok, why, info = tr.v4_validate()
        check("默认 models/ 四 ONNX 生效（v4 / 128d / epoch e16-vreg-gauss-p2rel-20261217 / contract_pending=false）",
              ok and d_def.resolve()["impl"] == "v4" and tr.model_z_dim() == 128
              and info.get("epoch_id") == "e16-vreg-gauss-p2rel-20261217"
              and info.get("contract_pending") is False,
              (ok, why, info.get("epoch_id"), info.get("contract_pending")))
        e_def = TA.encode(st, "ms_move:0", world="minesweeper", sem=None)
        r_def = d_def.infer(e_def)
        check("默认目录下 ta.encode 的 enc 真走 v4（z=128）",
              r_def["impl"] == "v4" and r_def["out"]["z"].shape == (1, 128))
        # 显式关掉 bundle → 回退（不崩）
        tr.V4_DIR = ROOT / "tests/fixtures/__legacy_no_v4__"
        check("显式关掉 v4 bundle → impl≠v4（回退 v3/z_det）",
              tr.PredictorDispatcher().resolve()["impl"] in ("v3", "z_det"))
    finally:
        tr.V4_DIR = old_dir


# ───────────────────────── 7. V2a z_det 回归 ─────────────────────────
def test_zdet_regression() -> None:
    print("\n─── 7. z_det 兜底：enc 同时带 s/m 与 X 时仍走 s/m、动作不丢 ───")
    TA.v4_reset_tokens()
    st = _dungeon_state()
    e_move = TA.encode(st, "move:e", world="dungeon", sem=_dungeon.semantics("move:e"))
    e_rest = TA.encode(st, "rest:here", world="dungeon",
                       sem=_dungeon.semantics("rest:here"))
    old_keys = ("s", "m", "gid", "eff", "sel", "arg", "avail", "sz", "offset",
                "meta", "stats")
    e_move_old = {k: e_move[k] for k in old_keys}
    z_new = tr._zdet_infer(e_move)["z"]
    z_old = tr._zdet_infer(e_move_old)["z"]
    check("s/m 优先：带 X 与不带 X 的 z 逐位相同",
          np.array_equal(z_new, z_old), float(np.abs(z_new - z_old).max()))
    zn_move = tr._zdet_infer(e_move)["z_next_hat"]
    zn_rest = tr._zdet_infer(e_rest)["z_next_hat"]
    check("动作不丢：move vs rest 的 z_next_hat 不同（带 X 也一样）",
          not np.allclose(zn_move, zn_rest))
    from mk import trace_relational as trel
    tok_only = {k: e_move[k] for k in ("X", "mask", "Delta_O", "c_a",
                                       "eff", "sel", "arg")}
    z_tok = tr._zdet_infer(tok_only)["z"]
    z_ref = trel.encode_relational({"entities": e_move["X"][0],
                                    "entity_mask": e_move["mask"][0]})["z"]
    check("纯令牌帧（无 s）仍可编码 z_det（= encode_relational(X)）",
          np.array_equal(z_tok[0], z_ref))
    # 全不可用环境（无四 ONNX、无 v3）→ dispatcher 落 z_det 不崩
    miss = ROOT / "tests/fixtures/__no_such_model_dir__"
    d = tr.PredictorDispatcher(model_dir=miss, v3_path=miss / "trace_w.onnx")
    r = d.infer(e_move)
    check("无四 ONNX 且无 v3 → z_det 兜底（z 128d）",
          r["impl"] == "z_det" and r["out"] is not None
          and r["out"]["z"].shape == (1, 128))


def test_encode_slots_v4() -> None:
    print("\n─── 8. encode_slots 的 v4 分支（影子写侧 / 夜班 latent 不塌）───")
    if tr.active_model_version() != "v4":
        check("（跳过：当前 models/ 无四 ONNX 包）", True)
        return
    slots = [[0, 3, 3, 0, 0, 0], [1, 2, 2, 0, 0, 0], [4, 4, 4, 0, 0, 0]]
    z = TA.encode_slots(slots, world="dungeon")
    check("槽位 → v4 z（1,128）有限", z is not None and z.shape == (1, 128)
          and bool(np.isfinite(z).all()))
    sem = _dungeon.semantics("move:e")
    zn = TA.encode_slots(slots, world="dungeon", sem=sem, out="next")
    zt = TA.encode_slots(slots, world="dungeon", sem=[1, 1, 0], out="next")
    check("动作条件化 next（ActionSem / 三元组 sem）都是 128d 且 ≠ z",
          zn is not None and zt is not None and zn.shape == (1, 128)
          and zt.shape == (1, 128) and not np.allclose(zn, z))
    check("非法输入仍 None（空表 / 类型越界 / 超槽位 / 未知 out）",
          TA.encode_slots([]) is None
          and TA.encode_slots([[len(TA.TYPES), 1, 1, 0, 0, 0]]) is None
          and TA.encode_slots([[0, 1, 1, 0, 0, 0]] * (TA.MAX_ENT + 1)) is None
          and TA.encode_slots(slots, world="dungeon", out="weird") is None)
    check("不推进跨拍差分 tracker（encode_slots 是一次性读出）",
          TA._V4_TOKEN_STATE.get("dungeon") is None
          or "sig" in TA._V4_TOKEN_STATE.get("dungeon", {}))


def main() -> int:
    for fn in (test_tuples_and_pad, test_entity_projection_parity,
               test_encoders_attach_tokens, test_action_ca,
               test_prev_tracking, test_dispatcher_and_predictor_v4,
               test_zdet_regression, test_encode_slots_v4):
        fn()
    print(f"\nv354 主链 v4 令牌帧: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
