#!/usr/bin/env python3
"""决策层 A/B 跑分：EFE 四量对决策到底有没有增量（2026-12-05）。

零训练：只通过内核 kv 开关切条件，不改 `core/mk/` 任何实现、不碰 `models/`、
不联网。世界默认 dungeon（`AB_WORLD` 可换），所有条件共享同一份固定种子
（dungeon 走 `dungeon.seed`/`dungeon.seed_n`；sokoban/auction 用全局
`random.seed`），探索随机源固定为 `mind.explore=seeded`。

> 世界选择：默认 dungeon（同时有 `plan` 与完整转移链，coach 模式下 plan
> 只记账、bandit 决策，两臂可比）。

v279 重做：上一轮各臂读数逐位相同，已撤回「W 冗余」的结论——那是夹具
没有分辨力。本轮修三件事：
  1. 世界参数化（不再写死 dungeon；dungeon 的 plan 有手写 A*，两臂完成局数
     差 8 倍，分母不可比）；
  2. 用「局数上限」取代拍数上限（两臂都打满 max_games=40 局）；
  3. 主指标改为 `return/beat`（分母恒为拍数），胜率只作辅助记录。
另加 `decider` 分布，用来区分「各臂等价」与「某臂根本没被调用」。

条件（彼此只差 kv）：
  C0 基线  mind.plan=1 + mind.plan.coach=1 + mind.efe.beta=0
  C1       C0 + mind.efe.beta=0.3                      （EFE 四量开）
  B0 参照  mind.plan=0（纯 bandit；transition 建议在**所有**条件都关掉，
           新库里 wm_transition 恒空，显式关掉只是去掉一个混淆项）

> 刀5（W 标量价值项）已按方案 §12.5 删除：本夹具不再有 C2/C3 两个 W 臂，
> 也不再读 `mind.w.beta` / `mind.w.mode`。W 预测器本身保留用于影子账本与
> 夜班读出，但不进决策打分。

口径：
  · 回报 = `apply` 返回的 task delta（dungeon：捡金 +0.5 / 清怪 +0.5 /
    出口 +2.0 / 被咬 -0.15 / 攻击 -0.05 / 走与歇 0）。**世界不报 delta 时，
    以每局结局记 1 分（胜 1 / 负 0）**——否则 sokoban/auction 的 return/beat
    会恒为 0，主指标必然饱和。
  · 胜率 = 完成的局里 win 的比例（辅助指标，分母随完成局数变，不参与判决）。
  · stuck 率 = 落在「连续 ≥K 拍动作没有改变局面签名」里的拍占比（K 默认 3）。
    局面签名按世界取「动作能改变」的字段（dungeon 沿用旧口径；sokoban 取
    玩家/箱子；auction 取区间/当前价/领先者/轮次）。「原地歇息」与「撞墙」
    都算无变化。
  · lift = 相对 B0；主指标是每拍回报差（绝对值，分母恒为拍数），胜率差只记录。
  · decider 分布 = mind_loop 仲裁结果（plan/transition/bandit/guard/none）计数。

判决（预注册，跑之前写死；见方案 §1.3）：
  主指标 Δreturn/beat = (条件 − C0) 的每拍回报差
  · Δreturn/beat ≤ 0                                  → *_REDUNDANT
  · Δreturn/beat > 0 但 Δstuck > MDE(0.005)           → *_REDUNDANT
  · Δreturn/beat > 0 且 Δstuck ≤ 0.005                → *_INCREMENTAL
  三态：Δreturn/beat > 0 → 升；= 0 → 平；< 0 → 降

运行：training/.venv311/bin/python tests/bench_decision_ab.py \
          [--beats 20000] [--max-games 40] [--conditions C0,C1]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

# 世界参数化：默认 dungeon（有 plan、转移链完整，coach 模式下两臂可比）。
WORLD = os.environ.get("AB_WORLD", "dungeon")
# stuck 合取的 MDE：stuck_k=3 是稀疏计数器，2000 拍里期望事件数 <5；在跑之前
# 写死 0.005，不许看结果回调（与方案 §10.18 C4' 同源）。
STUCK_MDE = 0.005
DECIDERS = ("plan", "transition", "bandit", "guard", "none")
TREND_ENUMS = ("升", "平", "降")

# 所有条件共享的夹具开关（只为了让跑分可复现、且只测决策层）：
#   mind.transition=0  新库 wm_transition 恒空，显式关掉去掉混淆项
#   mind.explore=seeded 探索随机源固定（生产默认是 OS 噪声）
#   parallel.on=0      打分顺序执行（关闭态逐位同顺序实现）
#   s.record=0 / s.gate=0 / predictor.on=0 / trace.predict=0 / surprise.on=0
#                      这些是账本/调质侧，不进决策；关掉只为省掉无谓的前向与写库
COMMON_KV = {
    "mind.transition": "0",
    "mind.explore": "seeded",
    "mind.features": "1",
    "parallel.on": "0",
    "s.record": "0",
    "s.gate": "0",
    "predictor.on": "0",
    "trace.predict": "0",
    "surprise.on": "0",
}

CONDITIONS = {
    "C0": {"mind.plan": "1", "mind.plan.coach": "1",
           "mind.efe.beta": "0"},
    "C1": {"mind.plan": "1", "mind.plan.coach": "1",
           "mind.efe.beta": "0.3"},
    "B0": {"mind.plan": "0", "mind.plan.coach": "0",
           "mind.efe.beta": "0"},
}
ORDER = ("C0", "C1", "B0")

# 判决用的成对比较：标签 → (条件, 标签前缀)。
# 刀5 删除后 W 臂（C2/C3）已移除，只剩 EFE 一条。
PAIRS = {"efe": ("C1", "EFE")}

RULES = ("主指标 Δreturn/beat = 每拍回报(条件) − 每拍回报(C0)；"
         f"Δreturn/beat ≤ 0 → REDUNDANT；"
         f"Δreturn/beat > 0 且 Δstuck ≤ MDE({STUCK_MDE}) → INCREMENTAL；"
         f"Δreturn/beat > 0 但 Δstuck > MDE({STUCK_MDE}) → REDUNDANT。"
         "三态：Δreturn/beat > 0 → 升；= 0 → 平；< 0 → 降。")


def _state_sig(st: dict) -> str:
    """局面签名：只取「动作能不能改变」的那几项，不含 tick/at/访问账。"""
    m = (st or {}).get("map") or {}
    return json.dumps({
        "player": m.get("player"), "gold": (st or {}).get("gold"),
        "hp": (st or {}).get("hp"), "mhp": (st or {}).get("mhp"),
        "kills": (st or {}).get("kills"), "golds": m.get("golds"),
        "monster": m.get("monster"), "portal": m.get("portal"),
        "runs": (st or {}).get("runs"),
    }, sort_keys=True, ensure_ascii=False, default=str)


# 非 dungeon 世界的局面签名键：只取「动作能改变、且决定后果」的字段。
_SIG_KEYS = {
    "sokoban": ("player", "boxes", "targets"),
    "auction": ("lo", "hi", "cur_bid", "leader", "round", "cash"),
}
_VOLATILE = frozenset({"at", "tick", "moves", "steps", "log", "last",
                       "visit_hist", "buf"})


def _sig_for(world: str, st: dict) -> str:
    """按世界取局面签名（dungeon 逐位沿用旧口径，供 bench_trans_sim_ab 复用）。"""
    if world == "dungeon":
        return _state_sig(st)
    st = st or {}
    keys = _SIG_KEYS.get(world)
    if keys:
        return json.dumps({k: st.get(k) for k in keys},
                          sort_keys=True, ensure_ascii=False, default=str)
    return json.dumps({k: v for k, v in st.items() if k not in _VOLATILE},
                      sort_keys=True, ensure_ascii=False, default=str)


def _world_module(name: str):
    """按世界名取本体模块；REGISTRY 里没登记就按同名模块加载。"""
    from mk.worlds import REGISTRY
    return importlib.import_module(f"mk.worlds.{REGISTRY.get(name, name)}")


def _reward(r: dict) -> float:
    """每拍回报：世界报 delta 就用 delta；否则以结局记分（胜 1 / 负 0）。

    sokoban/auction 的 apply 不报 delta。若只看 delta，return/beat 在这两个
    世界恒为 0，主指标会再次饱和——所以退化为「每局一分的回报口径」。
    """
    if "delta" in r:
        return float(r.get("delta") or 0.0)
    if r.get("run_done"):
        return 1.0 if r.get("won") else 0.0
    return 0.0


def run_condition(name: str, cfg: dict, *, beats: int, seed: int,
                  stuck_k: int = 3, max_games: int = 40) -> dict:
    """跑一个条件，最多 beats 拍或 max_games 局（两臂局数对齐），返回指标。"""
    from mk.kernel import MiniKernel
    from mk import mind_loop as ML

    W = _world_module(WORLD)
    if not all(callable(getattr(W, f, None))
               for f in ("_load", "_save", "_new_state")):
        raise RuntimeError(
            f"{WORLD} 不满足夹具协议（缺 _load/_save/_new_state）")

    k = MiniKernel(":memory:")
    try:
        for kk, vv in COMMON_KV.items():
            k.kv_set(kk, vv)
        for kk, vv in cfg.items():
            k.kv_set(kk, vv)
        if WORLD == "dungeon":
            k.kv_set("dungeon.seed", str(seed))
            k.kv_set("dungeon.seed_n", "0")
        else:
            # sokoban/auction 的局面生成用全局 random：条件起点播种，
            # 同一条件内序列可复现（配对设计的差异只来自 kv）。
            random.seed(int(seed))
        if not W._load(k):
            W._save(k, W._new_state(k))

        decider_n = {d: 0 for d in DECIDERS}
        total = 0.0
        runs = wins = stuck_beats = nochange_run = 0
        errors = 0
        last = {"aid": None, "repeat": 0}
        n = 0
        t0 = time.perf_counter()
        for step in range(int(beats)):
            if int(max_games) > 0 and runs >= int(max_games):
                break                                   # 局数上限：两臂对齐
            st = W._load(k)
            affs = W.affordances(k) if st else []
            if not st or not affs:
                break
            sig_before = _sig_for(WORLD, st)
            try:
                ml = ML.decide(
                    k, WORLD,
                    observations=[{"kinds": [
                        f"{WORLD}:stage1",
                        f"hp:{int((st.get('hp') or 20) // 20)}"]}],
                    affordances=affs, tutor_queries=None, guard_action=None,
                    last_aid=last.get("aid"), repeat=last.get("repeat", 0),
                    mode="plan", state_sig=sig_before, stage=1,
                    # rng_key 不带条件名：同一拍各条件抽到同一个随机数，
                    # 差异只来自 kv 开关（配对设计）。
                    rng_key=f"{seed}|{step}",
                    state=st, sem_for=getattr(W, "semantics", None))
            except Exception:                              # noqa: BLE001
                errors += 1
                decider_n["none"] += 1
                n += 1
                continue
            n += 1
            if ml.get("skipped") or not ml.get("act"):
                decider_n["none"] += 1
                sig_after = sig_before
                r = {}
            else:
                aid = str(ml["act"])
                try:
                    r = W.apply(k, aid) or {}
                except Exception:                          # noqa: BLE001
                    errors += 1
                    r = {}
                ML.record_result(k, WORLD, aid, bool(r.get("ok")),
                                 ml.get("feature_key"))
                total += _reward(r)
                dec = str(ml.get("decider") or "none")
                decider_n[dec if dec in decider_n else "none"] += 1
                if r.get("run_done"):
                    runs += 1
                    if r.get("won"):
                        wins += 1
                sig_after = _sig_for(WORLD, W._load(k) or {})
                blocked = "撞墙" in (r.get("result") or "")
                last = {"aid": f"{aid}:blocked" if blocked else aid,
                        "repeat": 99 if blocked else int(ml.get("repeat", 0) or 0)}
            nochange_run = nochange_run + 1 if sig_after == sig_before else 0
            if nochange_run >= int(stuck_k):
                stuck_beats += 1
        ms = (time.perf_counter() - t0) * 1000.0
        final = W._load(k) or {}
        return {
            "condition": name, "kv": dict(cfg), "beats": n,
            "total_return": round(total, 4),
            "mean_return_per_beat": round(total / max(1, n), 6),
            "gold": int(final.get("gold") or 0),
            "kills": int(final.get("kills") or 0),
            "runs": runs, "wins": wins,
            "win_rate": round(wins / runs, 4) if runs else 0.0,
            "max_games": int(max_games),
            "stuck_k": int(stuck_k),
            "stuck_beats": stuck_beats,
            "stuck_rate": round(stuck_beats / max(1, n), 4),
            "decider": dict(decider_n),
            "decider_counts": dict(decider_n),
            "decider_dist": {d: round(decider_n[d] / max(1, n), 4)
                             for d in DECIDERS},
            "errors": errors,
            "ms": round(ms, 1),
            "ms_per_beat": round(ms / max(1, n), 3),
        }
    finally:
        k.close()


def _lift(row: dict, base: dict) -> dict:
    return {
        "lift_win_pp": round(100.0 * (row["win_rate"] - base["win_rate"]), 4),
        "lift_return_per_beat": round(
            row["mean_return_per_beat"] - base["mean_return_per_beat"], 6),
        "lift_stuck_pp": round(
            100.0 * (row["stuck_rate"] - base["stuck_rate"]), 4),
    }


def _judge(row: dict, base_row: dict, base_lift: dict, label: str) -> dict:
    """条件 vs C0 的判决：主指标 Δreturn/beat + stuck 变化（MDE 预注册）。"""
    d_ret = round(row["lift"]["lift_return_per_beat"]
                  - base_lift["lift_return_per_beat"], 6)
    d_stuck = round(row["stuck_rate"] - base_row["stuck_rate"], 4)
    out = {
        "condition": row["condition"], "baseline": base_row["condition"],
        "delta_return_per_beat": d_ret,
        "delta_stuck_rate": d_stuck,
        # 辅助指标：只记录，不进合取（分母是完成局数，跨臂不可比）
        "delta_win_pp": round(row["lift"]["lift_win_pp"]
                              - base_lift["lift_win_pp"], 4),
        "runs": row["runs"], "base_runs": base_row["runs"],
        "decider": dict(row.get("decider") or {}),
    }
    if d_ret <= 0:
        out["verdict"] = f"{label}_REDUNDANT"
        out["reason"] = "Δreturn/beat ≤ 0"
    elif d_stuck > STUCK_MDE:
        out["verdict"] = f"{label}_REDUNDANT"
        out["reason"] = f"Δstuck 上升 {d_stuck:+.4f} 超 MDE {STUCK_MDE}"
    else:
        out["verdict"] = f"{label}_INCREMENTAL"
        out["reason"] = "Δreturn/beat > 0 且 stuck 未超 MDE"
    out["trend"] = "升" if d_ret > 0 else ("降" if d_ret < 0 else "平")
    return out


def _behaviour_sig(row: dict) -> tuple:
    """各臂是否逐位相同的行为指纹（不含耗时等诊断字段）。"""
    return (row["beats"], row["runs"], row["wins"],
            row["mean_return_per_beat"], row["stuck_rate"],
            tuple(sorted((row.get("decider") or {}).items())))


def annotate_saturation(res: dict) -> dict:
    """各臂逐位相同 → 记「夹具饱和」，把判决改写成 SATURATED。

    方案 §1.4 的第三种结果：各臂仍全同 → **不许写「冗余」**，写「夹具饱和·
    第三轮」。只在完整臂（ORDER）跑分时启用，初筛子集不触发。
    """
    rows = res.get("conditions") or {}
    if set(ORDER) - set(rows):
        res["saturation"] = False
        return res
    sat = len({_behaviour_sig(r) for r in rows.values()}) == 1
    res["saturation"] = bool(sat)
    if not sat:
        return res
    labels = {"efe": "EFE", "w": "W", "both": "BOTH"}
    for key, v in (res.get("verdicts") or {}).items():
        label = labels.get(key, key.upper())
        v["verdict"] = f"{label}_SATURATED"
        v["trend"] = "平"
        v["reason"] = "各臂读数逐位相同：夹具饱和·第三轮，不得判冗余"
    return res


def run_ab(*, beats: int = 20000, seed: int = 20261205, stuck_k: int = 3,
           max_games: int = 40, conditions: tuple = ORDER) -> dict:
    rows = {}
    for name in conditions:
        rows[name] = run_condition(name, CONDITIONS[name], beats=beats,
                                   seed=seed, stuck_k=stuck_k,
                                   max_games=max_games)
    # 没有 B0 时以 C0 做 lift 基准（初筛模式；判决仍只比条件 vs C0）。
    lift_base = "B0" if "B0" in rows else ("C0" if "C0" in rows else None)
    if lift_base:
        for row in rows.values():
            row["lift"] = _lift(row, rows[lift_base])
    verdicts = {}
    if "C0" in rows:
        for key, (cond, label) in PAIRS.items():
            if cond in rows:
                verdicts[key] = _judge(rows[cond], rows["C0"],
                                       rows["C0"]["lift"], label)
    res = {
        "schema": "decision_ab/2",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "world": WORLD,
        "beats": int(beats),
        "max_games": int(max_games),
        "seed": int(seed),
        "stuck_k": int(stuck_k),
        "stuck_mde": STUCK_MDE,
        "primary_metric": "return_per_beat",
        "rules": RULES,
        "common_kv": dict(COMMON_KV),
        "conditions": rows,
        "order": list(conditions),
        "lift_base": lift_base,
        "saturation": False,
        "verdicts": verdicts,
        "verdict_enums": {
            "efe": ["EFE_INCREMENTAL", "EFE_REDUNDANT", "EFE_SATURATED"],
        },
        "trend_enums": list(TREND_ENUMS),
    }
    return annotate_saturation(res)


def _fmt_table(res: dict) -> str:
    head = (f"{'条件':<5}{'拍数':>6}{'局':>4}{'胜':>4}{'回报/拍':>11}"
            f"{'stuck率':>9}{'lift/拍':>10}{'胜率':>8}"
            f"{'plan':>6}{'trans':>6}{'bandit':>7}{'guard':>6}{'none':>6}"
            f"{'err':>4}")
    lines = [head, "-" * len(head)]
    for name in res["order"]:
        r = res["conditions"][name]
        d = r["decider"]
        lines.append(
            f"{name:<5}{r['beats']:>6}{r['runs']:>4}{r['wins']:>4}"
            f"{r['mean_return_per_beat']:>11.6f}{r['stuck_rate']:>9.4f}"
            f"{r['lift']['lift_return_per_beat']:>+10.6f}"
            f"{r['win_rate']:>8.4f}"
            f"{d['plan']:>6}{d['transition']:>6}{d['bandit']:>7}"
            f"{d['guard']:>6}{d['none']:>6}"
            f"{r['errors']:>4}")
    return "\n".join(lines)


def main() -> int:
    # dungeon 候选动作的遍历顺序受字符串哈希影响；不固定 PYTHONHASHSEED
    # 同一条件两次跑会有抖动。强制 0 并自重启用。
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)

    ap = argparse.ArgumentParser()
    ap.add_argument("--beats", type=int, default=20000,
                    help="拍数上限（局数上限先到就提前停）")
    ap.add_argument("--max-games", type=int, default=40,
                    help="每个条件的完成局数上限（两臂对齐用）")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--stuck-k", type=int, default=3)
    ap.add_argument("--conditions", type=str, default="",
                    help="逗号分隔的条件子集，如 C0,C1（初筛）")
    ap.add_argument("--out", type=str,
                    default=os.path.join(ROOT, "training", "trace", "analysis",
                                         "decision_ab", "decision_ab.json"))
    args = ap.parse_args()

    names = tuple(n.strip() for n in args.conditions.split(",") if n.strip())
    if names:
        bad = [n for n in names if n not in CONDITIONS]
        if bad:
            ap.error(f"未知条件：{bad}（可选 {list(ORDER)}）")
    else:
        names = ORDER

    t0 = time.perf_counter()
    res = run_ab(beats=args.beats, seed=args.seed, stuck_k=args.stuck_k,
                 max_games=args.max_games, conditions=names)
    res["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=False)

    print(f"决策层 A/B · world={WORLD} beats≤{args.beats} "
          f"max_games={args.max_games} seed={args.seed} "
          f"stuck_k={args.stuck_k} · 耗时 {res['wall_ms'] / 1000.0:.1f}s")
    print(_fmt_table(res))
    print("\n── 判决 ──")
    for key, v in res["verdicts"].items():
        print(f"{key:<5} {v['condition']} vs {v['baseline']}："
              f"Δreturn/beat={v['delta_return_per_beat']:+.6f} "
              f"Δstuck={v['delta_stuck_rate']:+.4f} "
              f"(局 {v['runs']} vs {v['base_runs']}) → "
              f"「{v['trend']}」，{v['verdict']}（{v['reason']}）")
        if v.get("action"):
            print(f"      处置：{v['action']}")
    print(f"\nJSON → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
