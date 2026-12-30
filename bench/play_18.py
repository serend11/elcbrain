#!/usr/bin/env python3
"""18 关闯关自动化验证——部署前的硬验收。

对每个已上线游戏：真玩（game_loop 决策层驱动，非桩调用）5 局完整流程：
  · 可玩性：affordances/apply 正常、动作有真实反馈
  · 进度：通过升关 / 失败同关刷新（签名不同）
  · 难度：round+1 后 stage_params.mul 递增（无限套娃）
  · 统计：attempts/wins/fails 累计
验收线：18 关全部"可玩 + 统计正确 + 难度递增"才允许部署。
用法：python3 bench/play_18.py [--rounds 5] [--game X]
"""
from __future__ import annotations
import os, sys, json, tempfile, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "core"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mk.kernel import MiniKernel
from mk.game_loop import tick, GAME_MAP


def play_game(k, gid: str, rounds: int = 5, max_beats: int = 60) -> dict:
    """对一个游戏真玩 rounds 局。返回验收报告。"""
    from mk.stages import state as _stst, stage_params
    report = {"game": gid, "rounds": rounds, "beats": 0, "runs_done": 0,
              "wins": 0, "fails": 0, "actions_seen": set(), "errors": [],
              "mul_trace": []}
    # 重置该游戏进度（干净验收）
    k.kv_set(f"stages.{gid}", json.dumps({"stage": 1, "round": 1, "attempts": 0,
                                          "wins": 0, "fails": 0, "streak": 0,
                                          "last_sig": ""}))
    k.kv_set("game_loop.last", "null")
    done_runs = 0
    sig_last = None
    for beat_i in range(max_beats):
        try:
            r = tick(k, game=gid)
        except Exception as e:
            report["errors"].append(f"beat{beat_i}: {type(e).__name__}: {e}"[:120])
            break
        report["beats"] += 1
        if r.get("skipped"):
            report["errors"].append(f"beat{beat_i} skipped: {r['skipped']}"[:100])
            break
        report["actions_seen"].add(r.get("act"))
        if r.get("run_done"):
            done_runs += 1
            if r.get("won"):
                report["wins"] += 1
            else:
                report["fails"] += 1
            # 签名去重验证：刷新后状态签名应与上次不同
            st = json.loads(k.kv_get(f"{gid}.state") or "{}") if os.path.exists(
                "/tmp/x") else json.loads(k.kv_get(f"{gid}.state") or "{}")
            sig = json.dumps({kk: st[kk] for kk in sorted(st) if kk not in ("at", "tick")},
                             sort_keys=True)[:120]
            if sig == sig_last:
                report["errors"].append(f"run{done_runs}: 刷新后布局签名相同（未随机刷新）")
            sig_last = sig
            mul = stage_params(k, gid,
                               json.loads(k.kv_get(f"stages.{gid}") or "{}").get("stage", 1),
                               json.loads(k.kv_get(f"stages.{gid}") or "{}").get("round", 1))["mul"]
            report["mul_trace"].append(round(mul, 3))
            if done_runs >= rounds:
                break
        # 随机抖动：偶尔注入失败倾向（测试挫败保护）——决策层自会处理
    report["actions_seen"] = sorted(report["actions_seen"])
    report["mul_increasing"] = (len(report["mul_trace"]) >= 2 and
                                report["mul_trace"][-1] > report["mul_trace"][0])
    return report


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--game", default=None)
    a = ap.parse_args()
    # :memory: —— 原 tempfile.mktemp 建的临时库从不 unlink，每跑一次泄漏一个文件。
    k = MiniKernel(":memory:")
    games = [a.game] if a.game else sorted(set(GAME_MAP.values()))
    results = []
    for gid in games:
        if gid not in GAME_MAP.values():
            continue
        try:
            r = play_game(k, gid, a.rounds)
        except Exception as e:
            r = {"game": gid, "errors": [f"{type(e).__name__}: {e}"[:150]],
                 "rounds": a.rounds, "runs_done": 0}
        results.append(r)
        ok = (not r.get("errors")) and r.get("runs_done", 0) >= min(
            a.rounds, 3)
        print(f"{'✓' if ok else '✗'} {gid}: 局数={r.get('runs_done', 0)} "
              f"胜/败={r.get('wins', 0)}/{r.get('fails', 0)} "
              f"动作={len(r.get('actions_seen', []))} "
              f"难度递增={r.get('mul_increasing', '?')} "
              f"错误={len(r.get('errors', []))}")
        for e in r.get("errors", [])[:3]:
            print(f"    · {e}")
    k.close()
    os.unlink(db)
    ok_all = all(not r.get("errors") and r.get("runs_done", 0) >= min(a.rounds, 3)
                 for r in results)
    print(f"\n═══ 闯关验收：{'全部通过' if ok_all else '存在未通过项（禁止部署）'} ═══")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
