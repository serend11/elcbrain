#!/usr/bin/env python3
"""L1–L3 发育探针（2026-12-01）—— 不联网、零 LLM、只读现有模块。

三根发育标尺：

  L1 客体永久性
     同一 episode 连续两步：上一拍的 s' 必须接上下一拍的观测，
     且墙体/怪物/传送门不因一步动作而丢失。测不了就标 UNMEASURABLE。
  L2 词绑定
     `grounding.bind` 在临时库绑定「词-动作-结果」，再读回同一条；
     阴性对照：没绑过的词必须读不到。
  L3 错误信念
     检查 `person_model` 是否有 beliefs 字段/冻结语义。M4.4 未实现，
     如实输出 UNMEASURABLE，不伪造。

退出码：L1/L2 失败 → 1；L3 UNMEASURABLE 不算失败。
运行：python3 bench/developmental_battery.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                 # noqa: E402
from mk import experience                        # noqa: E402
from mk import game_loop                         # noqa: E402
from mk import grounding                         # noqa: E402
from mk.worlds import dungeon as DG              # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> bool:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" :: {detail}" if detail != "" else ""))
    return bool(cond)


# ───────────────────────── L1 客体永久性 ─────────────────────────
def _move_aid(k) -> str:
    for a in DG.affordances(k) or []:
        if str(a.get("id") or "").startswith("move:"):
            return str(a["id"])
    return "rest:here"


def test_l1_object_permanence() -> bool:
    print("\n─── L1 客体永久性（dungeon 连续两步） ───")
    k = MiniKernel(":memory:")
    ok_all = True
    try:
        k.kv_set("dungeon.seed", "20261201")
        st0 = DG._new_state(k)
        DG._save(k, st0)

        start = DG._load(k) or {}
        walls0 = start["map"]["walls"]
        monster0 = start["map"]["monster"]
        portal0 = start["map"]["portal"]
        pos0 = list(start["map"]["player"])

        rows = []
        sig = game_loop._sig(start)
        moved = False
        for step in (1, 2):
            aid = _move_aid(k)
            eid = experience.record_game(
                k, "dungeon", 1,
                {"act": aid, "mode": "probe", "decider": "bench"},
                {"ok": True, "result": "probe"},
                state_sig=sig, episode="probe:L1", step=step,
                world="dungeon", source="bench", action_args={"aid": aid})
            r = DG.apply(k, aid)
            st2 = DG._load(k) or {}
            sig2 = game_loop._sig(st2)
            experience.set_next(k, eid, sig2)
            rows.append({"eid": eid, "s": sig, "s2": sig2,
                         "ok": bool(r.get("ok")),
                         "action": str(r.get("action") or ""),
                         "pos": list((st2.get("map") or {}).get("player")
                                     or [])})
            if rows[-1]["pos"] != (rows[-2]["pos"] if len(rows) > 1 else pos0):
                moved = True
            sig = sig2

        ok_all &= check("两步都执行成功且为移动",
                        all(x["ok"] and x["action"] == "move" for x in rows),
                        [(x["ok"], x["action"]) for x in rows])
        r1 = experience.fetch(k, rows[0]["eid"]) or {}
        r2 = experience.fetch(k, rows[1]["eid"]) or {}
        ok_all &= check("第 1 拍 s' 接上第 2 拍观测",
                        str(r1.get("next_state") or "") == rows[0]["s2"]
                        == str(r2.get("situation") or ""),
                        (r1.get("next_state"), r2.get("situation")))
        ok_all &= check("第 2 拍 s' 已补记",
                        str(r2.get("next_state") or "") == rows[1]["s2"]
                        and bool(rows[1]["s2"]),
                        r2.get("next_state"))
        ok_all &= check("墙体不丢（两步后与开局一致）",
                        walls0 == (DG._load(k) or {})["map"]["walls"], "")
        ok_all &= check("怪物/传送门不丢",
                        monster0 == (DG._load(k) or {})["map"]["monster"]
                        and portal0 == (DG._load(k) or {})["map"]["portal"],
                        "")
        ok_all &= check("位置至少变化过一次", moved,
                        [pos0] + [x["pos"] for x in rows])
    finally:
        k.close()
    return ok_all


# ───────────────────────── L2 词绑定 ─────────────────────────
def test_l2_grounding() -> bool:
    print("\n─── L2 词-动作-结果绑定 ───")
    k = MiniKernel(":memory:")
    ok_all = True
    try:
        k.encode("金币很值钱", source="world", voice="other", gate=False)
        res = grounding.bind(k, "dungeon:move:e", 1.0, world="dungeon")
        rows = grounding.lookup(k, "金币")
        neg = grounding.lookup(k, "传送门")

        ok_all &= check("bind 写入成功", int(res.get("bound") or 0) >= 1,
                        res)
        row = rows[0] if rows else {}
        ok_all &= check("读回同一条绑定",
                        bool(rows)
                        and row.get("term") == "金币"
                        and row.get("affordance") == "dungeon:move:e"
                        and row.get("world") == "dungeon", row)
        ok_all &= check("结果可读（reward_mean=1.0, n=1）",
                        float(row.get("reward_mean") or 0) == 1.0
                        and int(row.get("n") or 0) == 1, row)
        ok_all &= check("阴性对照：没绑过的词读不到", neg == [], neg)
    finally:
        k.close()
    return ok_all


# ───────────────────────── L3 错误信念 ─────────────────────────
def test_l3_false_belief() -> tuple[str, str]:
    print("\n─── L3 错误信念（person_model） ───")
    k = MiniKernel(":memory:")
    try:
        cols = {str(r["name"]).lower()
                for r in k.db.execute("PRAGMA table_info(person_model)")}
    finally:
        k.close()
    try:
        with open(os.path.join(ROOT, "core", "mk", "person.py"),
                  encoding="utf-8") as f:
            src = f.read().lower()
    except OSError:
        src = ""
    has_beliefs = (any("belief" in c for c in cols)
                   or ("beliefs" in src or "错误信念" in src))
    if not has_beliefs:
        print("UNMEASURABLE | person_model 无 beliefs 字段/冻结语义"
              "（M4.4 not implemented）")
        return "UNMEASURABLE", "M4.4 not implemented"
    # 字段存在但本探针尚未接线：仍如实标不可测，不伪造通过。
    print("UNMEASURABLE | person_model 含 belief 字段，但 L3 探针尚未接线")
    return "UNMEASURABLE", "belief 字段存在，探针未接线"


def main() -> int:
    l1_ok = test_l1_object_permanence()
    l2_ok = test_l2_grounding()
    l3_status, l3_note = test_l3_false_belief()

    l1_note = ("s' 连续性 + 墙体/怪物/传送门不丢" if l1_ok else "见上方失败项")
    print("\n" + "=" * 72)
    print(f"{'层级':<4} | {'探针':<12} | {'结果':<13} | 说明")
    print("-" * 72)
    print(f"{'L1':<4} | {'客体永久性':<10} | "
          f"{'PASS' if l1_ok else 'FAIL':<11} | {l1_note}")
    print(f"{'L2':<4} | {'词-动作-结果':<8} | "
          f"{'PASS' if l2_ok else 'FAIL':<11} | "
          f"{'绑定可读回；阴性对照通过' if l2_ok else '见上方失败项'}")
    print(f"{'L3':<4} | {'错误信念':<10} | {l3_status:<11} | {l3_note}")
    print("-" * 72)
    print(f"总结：L1 {'PASS' if l1_ok else 'FAIL'} / "
          f"L2 {'PASS' if l2_ok else 'FAIL'} / L3 {l3_status}")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
