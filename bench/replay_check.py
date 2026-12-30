#!/usr/bin/env python3
"""E1 确定性审计（2026-12-01）—— 可执行、不联网、不碰生产。

只回答一个问题：**同样的输入，能不能重放出同样的账？**
三类检查：

  a) 经历 id 确定性
     同一 (stream, seq, type, body) 在两个独立临时库写入 → id 相同；
     交换写入顺序 → id 仍按 seq 对齐；重复写入 → INSERT OR IGNORE 不重复。
  b) 世界播种确定性
     相同 random.seed + dungeon `_new_state` 构造两局 → 去掉时间戳后状态
     完全一致；换 seed 应不同（阴性对照）。
  c) 已知非确定点（只列 WARN，不判失败）
     · bus.py 事件 id 含 now()
     · goal.py::_hash01 依赖 journal 行数
     · cycle 的决策相依赖 mind.explore（生产 secrets）

退出码：有 FAIL → 1，否则 0。
运行：python3 bench/replay_check.py
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                 # noqa: E402
from mk import decision                          # noqa: E402
from mk import experience                        # noqa: E402
from mk import game_loop                         # noqa: E402
from mk import mind_loop                         # noqa: E402
from mk import transition                        # noqa: E402
from mk.worlds import dungeon as DG              # noqa: E402

PASS, FAIL, WARN = [], [], []
FIXED_AT = "2026-12-01T00:00:00+00:00"


def check(name: str, cond: bool, detail="") -> bool:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" :: {detail}" if detail != "" else ""))
    return bool(cond)


def warn(name: str, detail: str = "") -> None:
    WARN.append(name)
    print(f"WARN | {name}" + (f" :: {detail}" if detail else ""))


# ───────────────────────── a) 经历 id 确定性 ─────────────────────────
def _write_rows(k, order: list[int], *, at: str = FIXED_AT) -> dict[int, str]:
    """按给定顺序写同一组经历，返回 seq → id。"""
    ids: dict[int, str] = {}
    for seq in order:
        ids[seq] = experience.record(
            k, activity="replay", action="probe", outcome="ok",
            situation="state:s", observation="obs", stream="replay:stream",
            seq=seq, type="replay.step", episode="replay:ep", step=seq,
            world="replay", source="bench", at=at,
            action_args={"probe": f"p{seq}"})
    return ids


def _count(k) -> int:
    return int(k.db.execute(
        f"SELECT count(*) FROM {experience.TABLE}").fetchone()[0])


def test_experience_id() -> None:
    print("\n─── E1a 经历 id 确定性 ───")
    with tempfile.TemporaryDirectory(prefix="mk-replay-") as td:
        k1 = MiniKernel(os.path.join(td, "a.db"))
        k2 = MiniKernel(os.path.join(td, "b.db"))
        try:
            ids1 = _write_rows(k1, [1, 2, 3])
            # 交换写入顺序：id 按 (stream,seq,type,body) 算，与写入先后无关。
            ids2 = _write_rows(k2, [3, 2, 1])
            check("两个独立库按 seq 的 id 完全一致", ids1 == ids2,
                  (ids1, ids2))
            check("同 seq 逐条同 id",
                  all(ids1[s] == ids2[s] for s in (1, 2, 3)),
                  [ids1[s] for s in (1, 2, 3)])

            # 同一库重复写入：INSERT OR IGNORE，不重复。
            again1 = _write_rows(k1, [3, 1, 2])
            again2 = _write_rows(k2, [2, 3, 1])
            check("重复写入不重复（库 A 仍 3 行）", _count(k1) == 3, _count(k1))
            check("重复写入不重复（库 B 仍 3 行）", _count(k2) == 3, _count(k2))
            check("重复写入 id 不变", again1 == ids1 and again2 == ids2,
                  (again1, again2))

            # id 不含墙钟：换 at 仍同 id。
            k3 = MiniKernel(os.path.join(td, "c.db"))
            try:
                ids3 = _write_rows(k3, [1, 2, 3],
                                   at="2027-01-01T12:34:56+00:00")
                check("id 不含墙钟（换 at 同 id）", ids3 == ids1,
                      (ids1, ids3))
            finally:
                k3.close()

            # 阴性对照：内容变了，id 必须变。
            k4 = MiniKernel(os.path.join(td, "d.db"))
            try:
                eid = experience.record(
                    k4, activity="replay", action="probe", outcome="ok",
                    situation="state:s", observation="obs",
                    stream="replay:stream", seq=1, type="replay.step",
                    episode="replay:ep", step=1, world="replay",
                    source="bench", at=FIXED_AT,
                    action_args={"probe": "DIFFERENT"})
                check("内容不同 → id 不同", eid != ids1[1], (eid, ids1[1]))
            finally:
                k4.close()
        finally:
            k1.close()
            k2.close()


# ───────────────────────── b) 世界播种确定性 ─────────────────────────
_VOLATILE = ("at", "updated_at", "created_at")


def _clean(st: dict) -> dict:
    return ({k: v for k, v in st.items() if k not in _VOLATILE}
            if isinstance(st, dict) else st)


def _canon(st: dict) -> str:
    return json.dumps(_clean(st), sort_keys=True, ensure_ascii=False,
                      default=str)


def _seeded_state(seed: int) -> dict:
    k = MiniKernel(":memory:")
    try:
        k.kv_set("dungeon.seed", str(int(seed)))
        random.seed(20261201)
        return DG._new_state(k)
    finally:
        k.close()


def test_world_seed() -> None:
    print("\n─── E1b 世界播种确定性 ───")
    a1 = _seeded_state(424242)
    a2 = _seeded_state(424242)
    check("同 seed 两局状态一致（去时间戳后逐位相同）",
          _canon(a1) == _canon(a2), "")
    check("地图几何一致（walls/monster/portal）",
          a1["map"]["walls"] == a2["map"]["walls"]
          and a1["map"]["monster"] == a2["map"]["monster"]
          and a1["map"]["portal"] == a2["map"]["portal"], "")
    check("玩家出生点一致", a1["map"]["player"] == a2["map"]["player"],
          (a1["map"]["player"], a2["map"]["player"]))

    # 阴性对照：换 seed 必须换出一张图（最多试 5 个，避免极小概率碰撞）。
    diff = None
    for off in range(1, 6):
        b = _seeded_state(424242 + off)
        if _canon(b) != _canon(a1):
            diff = (424242 + off, b)
            break
    check("换 seed → 状态不同（阴性对照）", diff is not None,
          diff[0] if diff else "5 个 seed 全部撞图")


# ───────────────────────── c) 已知非确定点（WARN） ─────────────────────────
def _src(rel: str) -> str:
    p = os.path.join(ROOT, "core", "mk", rel)
    try:
        with open(p, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def test_known_nondeterminism() -> None:
    print("\n─── E1c 已知非确定点（只告警） ───")
    bus = _src("bus.py")
    if "blob + now()" in bus:
        warn("bus.py 事件 id 含 now()",
             "缺省 event_id 由内容 + 墙钟派生，跨进程不可逐位复现")
    else:
        print("OK   | bus.py 未发现 now() 参与事件 id")

    goal = _src("goal.py")
    if "_hash01" in goal and "FROM journal" in goal:
        warn("goal.py::_hash01 依赖 journal 行数",
             "写日志会改变抽样结果，演练通道不是纯函数")
    else:
        print("OK   | goal.py::_hash01 未依赖 journal 行数")

    mind = _src("mind_loop.py")
    if "EXPLORE_SWITCH" in mind and "secrets.randbelow" in mind:
        warn("cycle 决策相依赖 mind.explore",
             "生产默认 secrets 噪声（自由选择）；逐位复查需 mind.explore=seeded")
    else:
        print("OK   | cycle 决策相未发现 secrets 探索源")


# ───────────────────────── d) seeded 决策与账本重建确定性 ─────────────────
def _run_seeded_seq(k: MiniKernel, steps: int = 12) -> list[dict]:
    k.kv_set("mind.explore", "seeded")
    world = "replay_sim"
    ep = "replay_sim:ep1"
    affs = [
        {"id": "move:n", "kind": "move", "gain": 0.55, "why": "north"},
        {"id": "move:s", "kind": "move", "gain": 0.55, "why": "south"},
        {"id": "move:e", "kind": "move", "gain": 0.50, "why": "east"},
    ]
    outs = []
    last_aid = None
    repeat = 0
    for step in range(1, steps + 1):
        sig = f"s:{(step - 1) % 3}"
        r = mind_loop.decide(
            k, world,
            observations=[{"kinds": ["cell", "open"]}],
            affordances=[dict(a) for a in affs],
            last_aid=last_aid, repeat=repeat,
            state_sig=sig, rng_key=f"{ep}|{step}",
            episode=ep, step=step,
        )
        act = r.get("act") or ""
        repeat = int(r.get("repeat") or 0)
        last_aid = act
        mind_loop.record_result(k, world, act, ok=(step % 2 == 0),
                                fkey=r.get("feature_key"))
        eid = experience.record(
            k, activity=world, action=act, outcome="ok",
            situation=sig, observation="obs", stream=f"{world}:stream",
            seq=step, type="replay.step", episode=ep, step=step,
            world=world, source="game", at=FIXED_AT,
            reward=(1.0 if step % 2 == 0 else -0.2),
        )
        experience.set_next(k, eid, f"s:{step % 3}")
        outs.append({
            "act": r.get("act"),
            "decider": r.get("decider"),
            "proposals": r.get("proposals"),
        })
    decision.settle_episode(k, ep, won=True)
    return outs


def _dec_rows(k: MiniKernel) -> list[tuple]:
    return [
        (r["world"], r["stage"], r["episode"], r["step"], r["state_sig"],
         r["chosen"], r["source"], r["read_value"], r["proposals"], r["reward"])
        for r in k.db.execute(
            f"SELECT world,stage,episode,step,state_sig,chosen,source,"
            f"read_value,proposals,reward FROM {decision.TABLE} ORDER BY step,id"
        )
    ]


def _trans_rows(k: MiniKernel) -> list[tuple]:
    return [
        (r["world"], r["state_key"], r["action"], r["next_counts"],
         r["reward_sum"], r["reward_n"], r["n"])
        for r in k.db.execute(
            f"SELECT world,state_key,action,next_counts,reward_sum,reward_n,n "
            f"FROM {transition.TABLE} ORDER BY world,state_key,action"
        )
    ]


def test_seeded_decision_and_rebuild() -> None:
    print("\n─── E1d seeded 决策与账本重建确定性 ───")
    k1 = MiniKernel(":memory:")
    k2 = MiniKernel(":memory:")
    try:
        seq1 = _run_seeded_seq(k1)
        seq2 = _run_seeded_seq(k2)
        check("seeded 决策序列 act/decider/proposals 完全一致",
              seq1 == seq2 and len(seq1) == 12,
              (len(seq1), len(seq2)))
        check("seeded 序列确有探索切换（非全同动作）",
              len({x["act"] for x in seq1}) >= 2,
              [x["act"] for x in seq1])

        dec_before = _dec_rows(k1)
        dr1 = decision.rebuild(k1)
        dr2 = decision.rebuild(k2)
        check("decision.rebuild 双库返回值一致且有回放",
              dr1 == dr2 and dr1["rebuilt"] == 12 and dr1["settled"] == 12,
              (dr1, dr2))
        check("decision.rebuild 前后决策账本逐行一致",
              _dec_rows(k1) == dec_before and _dec_rows(k1) == _dec_rows(k2),
              len(dec_before))

        tr1 = transition.rebuild(k1)
        tr2 = transition.rebuild(k2)
        check("transition.rebuild 双库返回值与转移表一致",
              tr1 == tr2 and tr1.get("ok") and tr1.get("learned") == 12
              and _trans_rows(k1) == _trans_rows(k2)
              and transition.stats(k1) == transition.stats(k2),
              (tr1, tr2))
    finally:
        k1.close()
        k2.close()


def main() -> int:
    test_experience_id()
    test_world_seed()
    test_known_nondeterminism()
    test_seeded_decision_and_rebuild()

    print("\n" + "=" * 60)
    print(f"E1: {'PASS' if not FAIL else 'FAIL'}")
    print(f"warnings: {len(WARN)}")
    if FAIL:
        print("失败项：", FAIL)
    print("\nseeded 审计模式用法：")
    print("  · 决策链逐位复查：kv mind.explore=seeded（种子由 world|episode|step 派生）")
    print("  · 世界动力学逐位复查：game.seed=1（默认）+ 同 episode/step；"
          "game.seed=0 回 OS 随机")
    print("  · 生产默认：mind.explore 未设 → secrets 噪声（人的自由选择，不写死）")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
