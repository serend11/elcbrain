#!/usr/bin/env python3
"""v341 · Phase P0 躯体止血与纠错闭环（在线备份 / MK_MMAP_MB + ONNX 批前向 / 4 处纠错 / 生活 predicted + schema v44 / 快照与燃料仪表）。

运行：python3 tests/test_v341_phase_p0_foundation.py
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from mk import (                                                      # noqa: E402
    SCHEMA_VERSION,
    decision,
    game_loop,
    goal as G,
    idle,
    life_report,
    mind_loop,
    predictor,
    reasoning,
    recreation,
    skill,
    thought as TH,
    trace_adapter as ta,
    trace_organs as organs,
    trace_runtime,
)
from mk.kernel import MiniKernel                                      # noqa: E402
from mk.util import now, sha16                                        # noqa: E402
from mk.worlds import dungeon                                         # noqa: E402
# 四 ONNX 已进 models/（2026-12-16）：本套件测 v3/64d 旧链路（位置头台账 / 快权重快照 /
# 价值头 / 旧 S 头批前向），显式把 v4 bundle 目录指到不存在处，保持原口径（不是削弱断言）。
from mk import trace_runtime as _tr                                  # noqa: E402
_tr.V4_DIR = ROOT / 'tests' / 'fixtures' / '__legacy_no_v4__'


PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def test_p01_online_backup_and_hygiene() -> None:
    with tempfile.TemporaryDirectory(prefix="mk-p01-") as td:
        src = os.path.join(td, "src.db")
        bak = os.path.join(td, "bak.db")
        k = MiniKernel(src)
        try:
            k.kv_set("p0.wal", "ok")
            k.encode("在线备份 WAL 未刷盘测试", source="user", gate=False)
            out_path = k.backup(bak)
            tmps = [f for f in os.listdir(td) if ".tmp." in f]
            bad_mem = False
            try:
                k.backup(":memory:")
            except ValueError:
                bad_mem = True
            check("P0.1 backup() 拒绝 :memory: 且无残留 .tmp", bad_mem and not tmps and out_path == bak,
                  {"bad_mem": bad_mem, "tmps": tmps})
        finally:
            k.close()

        k_bak = MiniKernel(bak)
        try:
            cnt = k_bak.db.execute(
                "SELECT count(*) FROM raw WHERE body LIKE '%在线备份 WAL%'").fetchone()[0]
            check("P0.1 online backup 完整捕获 WAL 写入",
                  k_bak.kv_get("p0.wal") == "ok" and cnt == 1,
                  {"kv": k_bak.kv_get("p0.wal"), "cnt": cnt})
        finally:
            k_bak.close()

        # 老库迁移快照改走在线 backup
        aged = os.path.join(td, "aged.db")
        ka = MiniKernel(aged)
        ka.kv_set("schema_version", "1")
        ka.encode("老库迁移前数据", source="user", gate=False)
        ka.close()
        ka2 = MiniKernel(aged)
        try:
            snaps = [f for f in os.listdir(td) if f.startswith("aged.db.snap-") and f.endswith("-v1")]
            snap_ok = False
            if snaps:
                sc = sqlite3.connect(os.path.join(td, snaps[0]))
                try:
                    snap_ok = (sc.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
                finally:
                    sc.close()
            check("P0.1 老库迁移使用 online backup 生成可读快照",
                  len(snaps) == 1 and snap_ok and ka2.kv_get("schema_version") == str(SCHEMA_VERSION),
                  {"snaps": snaps, "snap_ok": snap_ok})
        finally:
            ka2.close()

    ds = (ROOT / "deploy" / "deploy_server.py").read_text(encoding="utf-8")
    svc = (ROOT / "deploy" / "mk-resident.service").read_text(encoding="utf-8")
    check("P0.1 deploy_server.py 已清除明文密码且保留 --tick 60",
          "090105Syh." not in ds and "--tick 60" in ds)
    check("P0.1 mk-resident.service 统一指向 <BRAIN_HOME>/core/memory.db 与 MK_MMAP_MB=256",
          "<BRAIN_HOME>/core/memory.db" in svc and "MK_MMAP_MB=256" in svc and "--tick 60" in svc)


def test_p02_mmap_env_and_onnx_batch() -> None:
    with tempfile.TemporaryDirectory(prefix="mk-p02-") as td:
        old_env = os.environ.get("MK_MMAP_MB")
        os.environ["MK_MMAP_MB"] = "128"
        try:
            kf = MiniKernel(os.path.join(td, "mmap.db"))
            try:
                mm = kf.db.execute("PRAGMA mmap_size").fetchone()[0]
                bt = kf.db.execute("PRAGMA busy_timeout").fetchone()[0]
                check("P0.2 MK_MMAP_MB=128 生效且 busy_timeout=15000 不变",
                      mm == 128 * 1024 * 1024 and bt == 15000, {"mmap": mm, "busy": bt})
            finally:
                kf.close()
        finally:
            if old_env is None:
                os.environ.pop("MK_MMAP_MB", None)
            else:
                os.environ["MK_MMAP_MB"] = old_env

    # ONNX 批前向数值一致 + 分块（chunk_size=2 测跨块）+ 桩回退
    rt = trace_runtime.TraceRuntime()
    pred = predictor.OnnxPredictor()
    if rt.available() and organs.s_available():
        km = MiniKernel(":memory:")
        try:
            st = dungeon._new_state(km)
            affs = dungeon.affordances(km)
            encs, aids = [], []
            for aid in ("move:n", "move:e", "move:s", "move:w"):
                enc = ta.encode(st, aid, world="dungeon",
                                sem=dungeon.semantics(aid), affordances=affs)
                encs.append(enc)
                aids.append(aid)

            # 1) S 批量 vs 单步
            s_single = [organs.s_readout(e, a) for e, a in zip(encs, aids)]
            s_batch = organs.s_readout_batch(encs, aids, chunk_size=2)
            s_ok = len(s_batch) == len(s_single) and all(
                abs(b["verb_p"] - s["verb_p"]) < 1e-4
                and abs(b["effect"] - s["effect"]) < 1e-4
                and abs(b["conf"] - s["conf"]) < 1e-4
                for b, s in zip(s_batch, s_single)
            )
            check("P0.2 s_readout_batch(chunk_size=2) 与逐个 s_readout 数值一致", s_ok)

            # 2) W 批量 vs 单步（fast & decode_full）
            w_single = [rt.infer(e)[0] for e in encs]
            w_batch_fast, _ = rt.infer_batch(encs, decode_full=False)
            w_batch_full, _ = rt.infer_batch(encs, decode_full=True)
            w_ok = (
                len(w_batch_fast) == len(w_single) == len(w_batch_full)
                and all(
                    abs(bf["reward"] - ws["reward"]) < 1e-4
                    and abs(bf["done"] - ws["done"]) < 1e-4
                    and abs(bf["confidence"] - ws["confidence"]) < 1e-4
                    and abs(fl["reward"] - ws["reward"]) < 1e-4
                    and abs(fl["done"] - ws["done"]) < 1e-4
                    for bf, fl, ws in zip(w_batch_fast, w_batch_full, w_single)
                )
            )
            check("P0.2 TraceRuntime.infer_batch(fast/full) 与 infer 逐项对齐", w_ok)

            # 3) OnnxPredictor.infer_encoded_batch vs infer_encoded
            p_single = [pred.infer_encoded(e, k=km, world="dungeon", action=a, readout=False)
                        for e, a in zip(encs, aids)]
            p_batch = pred.infer_encoded_batch(encs, k=km, world="dungeon", actions=aids,
                                               readout=False, chunk_size=2)
            p_ok = len(p_batch) == len(p_single) and all(
                abs(pb["reward"] - ps["reward"]) < 1e-4
                and abs(pb["done_prob"] - ps["done_prob"]) < 1e-4
                for pb, ps in zip(p_batch, p_single)
            )
            check("P0.2 OnnxPredictor.infer_encoded_batch(chunk=2) 与 infer_encoded 一致", p_ok)

            # 4) 无 infer_batch 的桩（test_v319 风格）回退兼容
            class _LegacyRt:
                def available(self): return True
                def prepare(self): pass
                def done_shift(self): return 0.0
                def infer(self, enc):
                    return {"reward": 0.33, "done": 0.1, "confidence": 0.8,
                            "entities": None, "agent": None, "primitive": "neural"}, 0.5
            legacy_pred = predictor.OnnxPredictor()
            legacy_pred.rt = _LegacyRt()
            fb = legacy_pred.infer_encoded_batch(encs[:2], k=km, world="dungeon", actions=aids[:2],
                                                 readout=False)
            check("P0.2 缺少 infer_batch 的桩平滑回退 infer_encoded",
                  len(fb) == 2 and all(x and abs(x["reward"] - 0.33) < 1e-6 for x in fb), fb)
        finally:
            km.close()
    else:
        check("P0.2 ONNX 模型可用", False, "trace_w or trace_s missing")


def test_p03_four_error_correction_circuits() -> None:
    # ① skill 败局计数与淘汰
    k = MiniKernel(":memory:")
    try:
        r1 = skill.learn_episode(k, "dungeon", [("s1", "move:n")], won=True)
        r2 = skill.learn_episode(k, "dungeon", [("s1", "move:n"), ("s_new", "move:e")], won=False)
        for _ in range(4):
            skill.learn_episode(k, "dungeon", [("s1", "move:n")], won=False)
        row_s1 = k.db.execute(
            "SELECT uses, wins FROM skill WHERE feature_key='dungeon' AND state_sig='s1'").fetchone()
        row_new = k.db.execute(
            "SELECT count(*) FROM skill WHERE state_sig='s_new'").fetchone()[0]
        cons = skill.consolidate(k, min_uses=5, min_rate=0.2)
        after_s1 = k.db.execute(
            "SELECT count(*) FROM skill WHERE feature_key='dungeon' AND state_sig='s1'").fetchone()[0]
        check("P0.3 skill 败局记 uses 且不新建未赢技能，低胜率被 consolidate 淘汰",
              r1["learned"] == 1 and r2["learned"] == 0 and r2["updated"] == 1
              and row_s1 and row_s1["uses"] == 6 and row_s1["wins"] == 1
              and row_new == 0 and cons["pruned"] >= 1 and after_s1 == 0,
              {"r2": r2, "cons": cons, "after_s1": after_s1})
    finally:
        k.close()

    # ② long veto 生效与 7 天刷新
    k = MiniKernel(":memory:")
    try:
        from mk.action_circuit import Proposal
        h = sha16("dungeon|act_bad")
        old_short = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat(timespec="seconds")
        k.kv_set(f"action.veto.{h}", old_short)
        k.kv_set(f"action.veto.long.{h}", now())
        props = [Proposal(source="bandit", aid="act_bad", score=0.9, why="b"),
                 Proposal(source="bandit", aid="act_ok", score=0.5, why="b")]
        kept, dropped = mind_loop.filter_vetoed(k, "dungeon", props)
        check("P0.3 action.veto.long 在短 veto 过期后仍生效拦截",
              [p.aid for p in kept] == ["act_ok"] and [p.aid for p in dropped] == ["act_bad"])

        old_long = (datetime.now(timezone.utc) - timedelta(days=9)).isoformat(timespec="seconds")
        k.kv_set(f"action.veto.long.{h}", old_long)
        kept2, dropped2 = mind_loop.filter_vetoed(k, "dungeon", props, long_days=7.0)
        k.kv_set(f"correction.count.{h}", "3")
        esc = idle.escalate_corrections(k, threshold=3, days=7)
        kept3, _ = mind_loop.filter_vetoed(k, "dungeon", props, long_days=7.0)
        check("P0.3 过期 long veto 放行并可被 escalate_corrections 刷新",
              len(kept2) == 2 and not dropped2 and len(esc["escalated"]) == 1
              and [p.aid for p in kept3] == ["act_ok"])
    finally:
        k.close()

    # ③ goal suspend 真正生效与疲劳缓解后恢复
    k = MiniKernel(":memory:")
    try:
        cur = k.db.execute(
            "INSERT INTO intent(kind, level, what, created_at) VALUES('goal', 0, '连夜刷副本', ?)",
            (now(),))
        gid = cur.lastrowid
        k.db.commit()
        k.kv_set("body.state", json.dumps({"S": 0.92, "at": now()}))
        qd = G.question_active_goals(k)
        cg_susp = G._current_goal(k)
        tk = G.tick(k)
        # 恢复精力 (< 0.65)
        k.kv_set("body.state", json.dumps({"S": 0.25, "at": now()}))
        cg_resumed = G._current_goal(k)
        check("P0.3 goal suspend 写暂挂键且 tick/current_goal 跳过，休息后自动恢复",
              any(d["verdict"] == "suspend" and d["goal_id"] == gid for d in qd)
              and cg_susp is None and not G.is_suspended(k, gid)
              and cg_resumed is not None and cg_resumed["id"] == gid,
              {"tk": tk, "cg_susp": cg_susp, "cg_resumed": bool(cg_resumed)})
    finally:
        k.close()

    # ④ trace_entities 跨 PYTHONHASHSEED 确定性
    code = (
        "import json, sys; sys.path.insert(0, 'core'); "
        "from mk import trace_entities as te; "
        "print(json.dumps({"
        "'mp': te.ents_memory_pair({'deck': ['apple','banana','cherry'], 'cols': 2, 'open': 0}), "
        "'ss': te.ents_seq_spot({'seq': ['alpha','beta','gamma']}), "
        "'cy': te.ents_cyoa({'node': 'bridge_room_7'}), "
        "'wc': te.ents_wordchain({'chain': ['一帆风顺','顺理成章']})"
        "}))"
    )
    outs = []
    for seed in ("1", "999"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env,
                           capture_output=True, text=True, timeout=15)
        assert r.returncode == 0, r.stderr
        outs.append(r.stdout.strip())
    check("P0.3 trace_entities 跨 PYTHONHASHSEED=1 vs 999 坐标逐位一致",
          outs[0] == outs[1] and len(outs[0]) > 20)


def test_p04_life_predicted_and_schema_v44() -> None:
    k = MiniKernel(":memory:")
    try:
        # 1) schema v44 一次性建齐 58 表及 experience 新列（不调任何 _ensure）
        tables = {r[0] for r in k.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        eight = {"journal_cause", "decision_log", "param_version", "skill",
                 "idx_term_weight", "strategy_arm", "task", "wm_transition"}
        exp_cols = {r[1] for r in k.db.execute("PRAGMA table_info(experience)").fetchall()}
        check("P0.4 schema v44 新库直接含全部 8 张原动态表及 experience 补列",
              eight.issubset(tables) and {"situation_key", "reward_signal"}.issubset(exp_cols),
              {"missing_tables": sorted(eight - tables)})

        # 2) 冷启动不编造 predicted=None
        G._menu_pick(k, state={"boredom": 0.7, "tension": 0.2, "fatigue": 0.1})
        cands_cold = json.loads(k.kv_get("mind.last_cands") or "[]")
        check("P0.4 冷启动生活候选保持 predicted=None（不编造）",
              bool(cands_cold) and all(c.get("predicted") is None for c in cands_cold), cands_cold)

        # 3) 积累真实历史后：_menu_pick 产出 predicted -> think_step -> simulate -> settle_sims
        for _ in range(3):
            recreation.record(k, "web", True)
        G._menu_pick(k, state={"boredom": 0.7, "tension": 0.2, "fatigue": 0.1})
        cands_warm = json.loads(k.kv_get("mind.last_cands") or "[]")
        web_c = [c for c in cands_warm if c.get("aid") == "life:web"]
        th = TH.think_step(k)
        sim = reasoning.simulate(k, "life", ["life:web"])
        sim_cnt = k.db.execute("SELECT count(*) FROM journal WHERE op='sim_registered'").fetchone()[0]
        # 写一条 settled decision_log（world='web', chosen='beat'）验证 settle_sims 对齐
        decision.record(k, world="web", stage=0, state_sig="web|1", chosen="beat",
                        source="resident", value=0.6, settle_reward=1.0)
        settled = reasoning.settle_sims(k, min_n=1)

        # goal 路径历史 predicted
        decision.record(k, world="goal", stage=0, state_sig="goal|mine|x", chosen="mine",
                        source="goal", value=0.5, settle_reward=1.0)
        gp = G._hist_predicted(k, "goal", "mine")
        check("P0.4 历史经验激活生活/目标 predicted 与 sim_registered + settle_sims 闭环",
              bool(web_c) and web_c[0].get("predicted") is not None and web_c[0]["predicted"] > 0
              and bool(th.get("produced")) and len(sim.get("sims") or []) == 1 and sim_cnt >= 1
              and settled["n"] >= 1 and settled["brier"] is not None
              and gp is not None and gp > 0,
              {"web_c": web_c, "sim": sim, "settled": settled, "gp": gp})
    finally:
        k.close()


def test_p05_snapshot_fuel_and_replay() -> None:
    if str(ROOT / "deploy") not in sys.path:
        sys.path.insert(0, str(ROOT / "deploy"))
    import status_server as ss

    with tempfile.TemporaryDirectory(prefix="mk-p05-") as td:
        dbp = os.path.join(td, "life.db")
        snap_p = os.path.join(td, "status_snap.json")
        k = MiniKernel(dbp)
        try:
            k.encode("我自己在迷宫踩了一步", source="self", gate=False)
            k.encode("用户说今天多云", source="user", gate=False)
            k.encode("网页摘要一条", source="web", gate=False)
            k.db.execute(
                "INSERT INTO experience(id, at, stream, seq, type, learn) VALUES(?,?,?,?,?,?)",
                ("e_p05", now(), "s", 1, "life.beat", "1"))
            k.db.commit()
            decision.record(k, world="goal", stage=0, state_sig="s", chosen="mine",
                            source="goal", value=0.5, settle_reward=1.0)
            k._journal("sim_registered", "kv", None, after={"world": "life", "aid": "life:web"})

            fuel = life_report.daily_fuel(k, hours=24.0)
            rep = life_report.report(k, hours=24.0)
            ok_snap = life_report.export_status_snapshot(k, path=snap_p, min_interval_s=0.0)
            check("P0.5 life_report 统计分层燃料与快照导出",
                  ok_snap and fuel["raw_new"] == 3
                  and fuel["by_tier"]["self_exp"] == 1
                  and fuel["by_tier"]["user_claim"] == 1
                  and fuel["by_tier"]["web"] == 1
                  and fuel["exp_learn_1"] == 1 and fuel["dec_settled"] == 1
                  and fuel["sim_registered"] == 1
                  and rep["schema_version"] == SCHEMA_VERSION,
                  {"fuel": fuel, "rep_sv": rep["schema_version"]})
        finally:
            k.close()

        # 验证 status_server 优先读快照且无需打开 MEMORY_DB 获取 brain/fuel
        old_snap, old_mdb = ss.STATUS_SNAPSHOT, ss.MEMORY_DB
        ss.STATUS_SNAPSHOT = snap_p
        ss.MEMORY_DB = os.path.join(td, "nonexistent.db")
        try:
            got_snap = ss._read_snapshot()
            collected = ss.collect()
            check("P0.5 status_server._read_snapshot 与 collect() 走快照零锁隔离",
                  got_snap is not None
                  and collected["brain"]["raw"] == 3
                  and collected["fuel"]["exp_learn_1"] == 1
                  and collected["snapshot_age_s"] is not None,
                  {"brain": collected.get("brain"), "age": collected.get("snapshot_age_s")})
        finally:
            ss.STATUS_SNAPSHOT, ss.MEMORY_DB = old_snap, old_mdb

    ms_src = (ROOT / "deploy" / "metrics_snapshot.py").read_text(encoding="utf-8")
    check("P0.5 metrics_snapshot.py 已彻底修复 kv_key 列名", "kv_key" not in ms_src)

    r = subprocess.run([sys.executable, str(ROOT / "bench" / "replay_check.py")],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    check("P0.5 bench/replay_check.py 确定性扩展回放通过",
          r.returncode == 0 and "E1: PASS" in r.stdout, r.stdout[-200:])


def main() -> int:
    for fn in (
        test_p01_online_backup_and_hygiene,
        test_p02_mmap_env_and_onnx_batch,
        test_p03_four_error_correction_circuits,
        test_p04_life_predicted_and_schema_v44,
        test_p05_snapshot_fuel_and_replay,
    ):
        print(f"\n─── {fn.__name__} ───")
        fn()
    print(f"\nv341 Phase P0 止血与纠错闭环: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
