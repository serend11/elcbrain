#!/usr/bin/env python3
"""v328 · F4 认知链断点修复（2026-12-12）

钉住两件事（都是「代码在、但生产上永远不触发」的断点）：
  1. `TraceRuntime.prepare()` 必须真的跑一次前向预热 —— 否则在新进程里
     （mk-game-loop 是 3s one-shot）首次 forward 的 ~25ms 图初始化会被
     20ms 超时判 degraded，W 永不出预测 → 影子只走批处理、LP/情绪/快权重全空。
  2. `goal.tick` 必须每拍调用 `question_active_goals`（二阶质疑那条腿），
     以前只定义没人调 → 「质疑自己的目标」永不发生。

运行：python3 tests/test_v328_lp_question_wiring.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                        # noqa: E402
from mk import goal, trace_runtime, curiosity            # noqa: E402
from mk.util import now                                  # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail else ""))


def test_prepare_runs_warmup_forward() -> None:
    """prepare() 要跑一次真实前向（不是只建 session）。"""
    rt = trace_runtime.TraceRuntime()
    if not rt.available():
        check("W 模型不在本机，跳过预热断言", True, "skipped-no-model")
        return
    sess = rt.session()
    seen = []
    orig = sess.run
    sess.run = lambda *a, **kw: (seen.append(1), orig(*a, **kw))[1]
    try:
        rt.prepare()
        rt.prepare()                      # 第二次不该再跑（_warmed 只做一次）
    finally:
        sess.run = orig
    check("prepare() 预热跑一次且只跑一次", len(seen) == 1, {"run_calls": len(seen)})


def test_goal_tick_calls_questioning() -> None:
    """goal.tick 每拍要走到二阶质疑，并把结果落一条 journal。"""
    k = MiniKernel(":memory:")
    orig = goal.question_active_goals
    goal.question_active_goals = lambda kk, **kw: [{"goal_id": 1, "verdict": "suspend",
                                                    "reason": "test"}]
    try:
        k.db.execute("INSERT INTO intent(kind, level, what, created_at) "
                     "VALUES('goal', 0, '把积压的索引建完', ?)", (now(),))
        k.db.commit()
        goal.tick(k)
    finally:
        goal.question_active_goals = orig
    ops = [r[0] for r in k.db.execute(
        "SELECT op FROM journal WHERE op='goal_question'").fetchall()]
    k.close()
    check("goal.tick 调用二阶质疑并落 goal_question", len(ops) >= 1,
          {"goal_question_rows": len(ops)})


def test_lp_falls_back_to_world_scope() -> None:
    """goal:{gid} 没样本时，质疑要用 world:{world} 的进步率，否则永不触发。"""
    k = MiniKernel(":memory:")
    try:
        for e in (0.9, 0.9, 0.9, 0.9, 0.9, 0.9):
            curiosity.record_error(k, "world:dungeon", e)
        k.kv_set("world.id", "dungeon")
        k.db.execute("INSERT INTO intent(kind, level, what, created_at) "
                     "VALUES('goal', 0, '刷副本', ?)", (now(),))
        k.db.commit()
        k.kv_set("goal.progress.1", "9")
        res = goal.question_active_goals(k, min_effort=5)
    finally:
        k.close()
    check("无目标域样本时按世界进步率重审（噪声→abandon/suspend）",
          bool(res), {"decisions": res[:2] if res else []})


def test_review_cancelled_aggregates_repeat_failures() -> None:
    """夜班事后重审：同一件事一天内失败 >=3 次才记一条 QUESTION（不逐条刷）。"""
    from mk import goal as G
    from mk.util import now
    k = MiniKernel(":memory:")
    k.kv_set("world.id", "trading")
    for e in (0.05, 0.05, 0.005, 0.004, 0.004, 0.004):
        curiosity.record_error(k, "world:trading", e)
    for _ in range(4):
        k.db.execute("INSERT INTO intent(kind, level, what, created_at, cancelled_at) "
                     "VALUES('micro', 2, '核对预测这条洞察', ?, ?)", (now(), now()))
    k.db.commit()
    res = G.review_cancelled(k)
    rows = k.db.execute("SELECT count(*) FROM journal "
                        "WHERE op='goal_questioned'").fetchone()[0]
    k.close()
    check("一天内反复失败的行为会被聚合重审（>=3 次记一条）",
          len(res) == 1 and res[0]["fails"] == 4 and rows == 1,
          {"review": res, "journal_rows": rows})


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"\n─── {name} ───")
            fn()
    print(f"\nv328 F4 断点修复: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
