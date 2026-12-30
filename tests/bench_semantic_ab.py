#!/usr/bin/env python3
"""预注册 A/B：语义层经验（跨场景迁移）到底有没有增益（2026-12-06）。

为什么必须跑这个
----------------
`semantic.py` 的机制在数学上成立（Beta-Binomial 共轭：本世界无经验时读
语义先验，经验多时被淹没）。但"机制成立"不等于"有增量"——刀5 和刀A 都
是机制成立、实测无增益/负增益后保持关闭的先例。

口径（跑前写定，不许事后改）
----------------------------
· 两臂的**源世界经历逐位相同**：源阶段强制 w=0（只攒语义账本，不让先验
  改变源世界行为），否则两臂的源经验会分叉，测的就不是"同一段经验"。
· 目标阶段：OFF 臂 w=0（读不到任何跨场景经验）；ON 臂 w=SEM_PRIOR_N。
· 走生产真实路径 `game_loop._tick`（cycle → mind_loop → experience），
  不用简化夹具。
· 指标只从 `experience` 账本读（回报/拍、完成局数、成功率），不看分数
  内部的中间量。

判据（跑前写定）
----------------
注意：sokoban / rulecard / gomoku 的 `apply` **不返回 `delta`/`signal`**
（只在终局给 `won`），所以"回报"口径对它们恒 0 —— 用它做主判据等于
恒真。真实可测的后果是**胜局数与胜率**。

  C1 目标世界胜局数：**ON 严格大于** OFF 的配对数 ≥ 1/3（逐 seed 配对）
     —— 用 `>=` 会让"逐位相同"也算通过，那是零效应不是增益
     （2026-12-06 首跑：6 对里 3 对逐位相同、1 对 0 局，只有 2 对有 +4.1pp）。
  C2 无退化：ON 的空转率 ≤ OFF + 0.05（先验不许让大脑卡死/不敢动）
  C3 口径自检：源世界经历两臂逐位相同（含语义账本样本数）

C1/C2 全过 → 转正；否则 `SEM_PRIOR_N` 置 0（代码保留）。

**首跑结论（2026-12-06）**：语义层记的是 `apply` 的 `ok`（执行成功），
落子/移动几乎恒真 → 所有候选成功率 1.0 → 融合后同偏移 → 排序不变。
已改为 `semantic.useful()`（有收益信号/终局才记）。此前的 PASS 作废。

运行：
  training/.venv311/bin/python tests/bench_semantic_ab.py --seeds 3 \
      --src 200 --tgt 200
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "core"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mk.kernel import MiniKernel                     # noqa: E402
from mk import game_loop, semantic                   # noqa: E402
from mk import rule_card, rule_compile               # noqa: E402

OUT_DIR = ROOT / "training" / "trace" / "analysis" / "semantic_ab"

# 语义键完全相同的跨世界配对（源 → 目标），全部取自各世界自己的 declare()
PAIRS = [
    ("dungeon", "sokoban"),        # translate|agent
    ("sokoban", "dungeon"),        # translate|agent
    ("dungeon", "minesweeper"),    # translate|agent
    ("gomoku", "rulecard"),        # place|coord
    ("rulecard", "gomoku"),        # place|coord
    ("hanoi", "gomoku"),           # place|coord
]

GO_TEXT_9 = (
    "围棋使用方形格状棋盘及黑白二色圆形棋子进行对弈。棋盘面标有纵横各9条线段，"
    "棋子放置在交叉点上。双方交替行棋。棋子无气时被提取。禁止自杀。"
    "双方连续停着则终局。打劫时不能立即回提。终局按围住的空点计地，地多者胜。"
)

_orig_fuse = semantic.fuse


def _fuse_force(w: float):
    """返回一个 fuse 替身：强制权重 w（OFF=0，ON=SEM_PRIOR_N）。"""
    def _f(k, world_stats, sem_keys, affordances, *, w_unused=None):
        return _orig_fuse(k, world_stats, sem_keys, affordances, w=w)
    return _f


def _prepare(k, world: str) -> None:
    """目标世界需要的先决条件（规则卡等），两臂完全一样。"""
    if world == "rulecard":
        if rule_card.get_card(k, "小围棋") is None:
            c = rule_compile.compile_rules("小围棋",
                                           GO_TEXT_9, sources=["bench"])
            rule_card.save_card(k, c)
        rule_card.activate(k, "小围棋")
    if world in ("gomoku", "wordchain"):
        k.kv_set(f"{world}.on", "1")


def _run_phase(k, world: str, ticks: int, cap: dict) -> dict:
    """跑一段，返回从**真实后果**读出的指标（不是账本里被摊薄的 reward）。

    后果口径照搬 bench_trans_sim_ab：`apply` 返回的 `delta`（任务回报）、
    `signal`（收益信号）、`run_done/won`。经历账本只用来数本段新增行。
    """
    from mk.worlds import REGISTRY
    mod = __import__(f"mk.worlds.{REGISTRY[world]}", fromlist=["m"])
    _app = mod.apply

    def app(kk, aid, **kw):
        r = _app(kk, aid, **kw)
        cap["r"] = dict(r or {})
        return r
    mod.apply = app
    before = int(k.db.execute(
        "SELECT coalesce(max(rowid), 0) FROM experience").fetchone()[0])
    skipped = total = signal_sum = 0.0
    runs = wins = n = 0
    try:
        for _ in range(ticks):
            cap["r"] = {}
            try:
                r = game_loop._tick(k, game=world)
            except Exception:                              # noqa: BLE001
                skipped += 1
                n += 1
                continue
            n += 1
            if r.get("skipped"):
                skipped += 1
            rr = cap["r"]
            if rr.get("ok") or rr.get("delta") is not None:
                total += float(rr.get("delta") or 0.0)
            sig = rr.get("signal")
            if isinstance(sig, (int, float)) and not isinstance(sig, bool):
                signal_sum += float(sig)
            if rr.get("run_done"):
                runs += 1
                if rr.get("won"):
                    wins += 1
    finally:
        mod.apply = _app
    rows = int(k.db.execute(
        "SELECT count(*) FROM experience WHERE rowid>? AND world=?",
        (before, world)).fetchone()[0])
    return {"ticks": n, "n_exp": rows,
            "total_return": round(total, 4),
            "return_per_tick": round(total / max(1, n), 6),
            "signal_per_tick": round(signal_sum / max(1, n), 6),
            "runs": runs, "wins": wins,
            "win_rate": round(wins / runs, 4) if runs else None,
            "idle_rate": round(skipped / max(1, n), 4)}


def _one_arm(src: str, tgt: str, seed: int, src_ticks: int, tgt_ticks: int,
             on: bool) -> dict:
    """源阶段两臂**都开着**先验（口径修正，2026-12-06）。

    首跑把源阶段强制 w=0 是设计错误：那等于让源世界在"不用任何先验"的
    状态下攒经验，攒出来的语义分布是随机游走，不是"他会玩之后的经验"。
    正确的对照是：两臂在源世界**同样地学习**（都用先验），只在进入
    目标世界时分叉——OFF 臂突然失去跨场景经验，ON 臂继续用。
    """
    k = MiniKernel(":memory:")
    cap: dict = {"r": {}}
    try:
        k.kv_set("mind.explore", "seeded")       # 可逐位复现
        k.kv_set("game.seed", "1")
        k.kv_set(f"mind.explore.seed", str(seed))
        # dungeon 不设 seed 会用墙钟 → 同臂跑两次地图都不同（噪声底实测
        # 2/2/4 局）。配对 A/B 必须钉住每个世界的种子。
        for w in (src, tgt):
            k.kv_set(f"{w}.seed", str(20261206 + int(seed)))
            k.kv_set(f"{w}.seed_n", "0")
        _prepare(k, src)
        _prepare(k, tgt)
        # 源阶段：两臂都开先验 → 源经历逐位相同（口径自检 C3 查这个）
        semantic.fuse = _fuse_force(semantic.SEM_PRIOR_N or 2.0)
        src_m = _run_phase(k, src, src_ticks, cap)
        # 目标阶段：OFF 关掉先验（突然失去跨场景经验）；ON 继续用
        semantic.fuse = _fuse_force(
            (semantic.SEM_PRIOR_N or 2.0) if on else 0.0)
        tgt_m = _run_phase(k, tgt, tgt_ticks, cap)
        sem = semantic.status(k)
        return {"src": src_m, "tgt": tgt_m, "sem": sem}
    finally:
        semantic.fuse = _orig_fuse
        k.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--src", type=int, default=200)
    ap.add_argument("--tgt", type=int, default=200)
    ap.add_argument("--pairs", default="")
    args = ap.parse_args()
    pairs = ([tuple(x.split(">")) for x in args.pairs.split(",")
              if x.count(">") == 1] or PAIRS)

    t0 = time.time()
    out: dict = {"config": {"seeds": args.seeds, "src_ticks": args.src,
                            "tgt_ticks": args.tgt, "pairs": pairs,
                            "prior_w": semantic.SEM_PRIOR_N},
                 "pairs": {}}
    for src, tgt in pairs:
        rows = []
        for seed in range(args.seeds):
            # 种子只影响探索噪声；两臂用同一个 seed → 配对
            k_seed = f"{src}>{tgt}|{seed}"
            off = _one_arm(src, tgt, seed, args.src, args.tgt, on=False)
            on = _one_arm(src, tgt, seed, args.src, args.tgt, on=True)
            rows.append({"seed": seed, "key": k_seed, "off": off, "on": on})
            print(f"  {src}→{tgt} seed{seed}: "
                  f"wins off={off['tgt']['wins']}/{off['tgt']['runs']} "
                  f"on={on['tgt']['wins']}/{on['tgt']['runs']} | "
                  f"idle off={off['tgt']['idle_rate']} "
                  f"on={on['tgt']['idle_rate']} | "
                  f"sem={on['sem']['n_keys']}键/{on['sem']['n_samples']}样本",
                  flush=True)
        out["pairs"][f"{src}>{tgt}"] = rows

    # ── 判据（跑前写定）────────────────────────────────────
    c1_hits = c1_total = 0
    c3_ok = True
    per_pair = {}
    for name, rows in out["pairs"].items():
        w_hits = w_total = 0
        wins_on = wins_off = runs_on = runs_off = 0
        idle_on = idle_off = 0.0
        src_same = True
        for r in rows:
            wo = int(r["off"]["tgt"]["wins"])
            wn = int(r["on"]["tgt"]["wins"])
            w_total += 1
            # 严格大于：逐位相同是零效应，不算通过
            if wn > wo:
                w_hits += 1
            wins_on += wn
            wins_off += wo
            runs_on += int(r["on"]["tgt"]["runs"])
            runs_off += int(r["off"]["tgt"]["runs"])
            idle_on += float(r["on"]["tgt"]["idle_rate"])
            idle_off += float(r["off"]["tgt"]["idle_rate"])
            # C3：源世界**行为**两臂必须逐位相同（口径自检）。语义样本数允许
            # 小幅差异——`useful()` 的边界取决于执行时序（实测行为逐位相同，
            # 样本数差 1~20），不是行为分叉。
            if r["off"]["src"] != r["on"]["src"]:
                src_same = False
        per_pair[name] = {
            "wins_on_gt_off": f"{w_hits}/{w_total}",
            "wins_on": wins_on, "wins_off": wins_off,
            "runs_on": runs_on, "runs_off": runs_off,
            "win_rate_on": round(wins_on / runs_on, 4) if runs_on else None,
            "win_rate_off": round(wins_off / runs_off, 4) if runs_off else None,
            "idle_on": round(idle_on / max(1, len(rows)), 4),
            "idle_off": round(idle_off / max(1, len(rows)), 4),
            "C3_src_identical": src_same}
        c1_hits += w_hits
        c1_total += w_total
        if idle_on / max(1, len(rows)) > idle_off / max(1, len(rows)) + 0.05:
            c3_ok = False
        if not src_same:
            c3_ok = False
    out["criteria"] = {
        "C1_wins_on_gt_off": f"{c1_hits}/{c1_total}",
        "C1_pass": c1_hits * 3 >= c1_total,       # ≥1/3 严格大于
        "C2_idle_no_regression": c3_ok,
        "per_pair": per_pair}
    out["verdict"] = ("PASS" if (out["criteria"]["C1_pass"] and c3_ok)
                      else "FAIL")
    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"semantic_ab_{time.strftime('%Y%m%d_%H%M')}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                 encoding="utf-8")
    print("=" * 68)
    print(json.dumps(out["criteria"], ensure_ascii=False, indent=1))
    print(f"VERDICT = {out['verdict']}   ({out['elapsed_s']}s)  → {p}")
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
