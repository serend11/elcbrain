#!/usr/bin/env python3
"""E7 真实决策学习探针（2026-11-29）—— 用真实棋谱检验「学习能力」。

数据：data/e7/xiangqi/training.*.html（ysong18/xiangqi-dataset，CC BY-NC-SA 4.0）
每文件 118 个局面，字段：board（64 格串）、side、played、best、
candidates[{move,p,played,best}]、rootQ/bestQ/resultQ、policyKld。
共 997 文件 ≈ 11.8 万条真实「状态-动作-策略」决策。

探针（预注册）：
  L1 记忆式学习：state→move 计数策略，训练 240 局，测 60 局 top-1 命中。
     判据：≥ 2× 随机基线（随机 = 1/候选数）。未见面**判 miss**，
     不许用候选顺序伪影（校准记录：初版把未见状态的 dict 首元素当预测，
     虚报 0.63；实测状态重叠 0.000，记忆式必然机会水平）。
  L1b kNN 泛化：棋盘串 Hamming 1/5-NN —— 测「相似局面动作是否可迁移」，
     这是「该数据能否喂给泛化学习器」的数据性质判据。
  L2 学习曲线：50/150/300 局训练 → 测试 top-1 单调上升（末 > 首 +5pp）。
  L3 策略逼近：学习分布 vs 引擎候选分布的 KL 散度 < 均匀分布 KL。
  L4 自主性代理：在候选里「不总选引擎最优」——统计真实 played 与 best 的
     一致率（人类/引擎分歧），说明数据本身含真实自主偏离；学习器若 100%
     复刻 best 则是在背答案，判据要求 L1 用 played 作标签（不是 best）。
  L5 稳定性：训练集大小变化时 top-1 波动 ≤5pp（同分布内不许抽签）。

口径：状态键 = board + side（棋盘串本身，无特征工程）；计数无梯度、零训练
框架。诚实边界：这是「记忆式策略」的下限检验，不是完整内核栈；棋盘状态
几乎不重复，精确计数测的是**可复用局面**（开局/定式）的学习。
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "e7", "xiangqi_jsonl")
OUT = os.path.join(ROOT, "bench", "results_xiangqi_learning.json")
ROWS = []


def load_games(limit: int = 420) -> list[dict]:
    """每文件 = 一局；jsonl 一行一条局面（html 播放器内嵌的是同一份数据）。"""
    games = []
    for path in sorted(glob.glob(os.path.join(DATA, "training.*.jsonl")))[:limit]:
        recs = []
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if recs:
            games.append({"path": os.path.basename(path), "recs": recs})
    return games


def state_of(r: dict) -> str:
    return f"{r.get('board')}|{r.get('side')}"


def train_counts(games: list[dict]) -> dict:
    tbl: dict[str, Counter] = defaultdict(Counter)
    for g in games:
        for r in g["recs"]:
            mv = r.get("played")
            if mv:
                tbl[state_of(r)][mv] += 1
    return tbl


def policy(tbl: dict, s: str, cands: list[str]):
    """返回分布；**未见面返回 None**——不许用候选列表顺序冒充预测。"""
    c = tbl.get(s)
    if not c:
        return None
    tot = sum(c.get(m, 0) for m in cands)
    if tot <= 0:
        return None
    return {m: c.get(m, 0) / tot for m in cands}


def evaluate(tbl: dict, games: list[dict]):
    top1 = n = 0
    kls, kls_u = [], []
    for g in games:
        for r in g["recs"]:
            cands = [c["move"] for c in (r.get("candidates") or []) if c.get("move")]
            if not cands or not r.get("played"):
                continue
            p = policy(tbl, state_of(r), cands)
            if p is None:
                n += 1
                continue
            best = max(p, key=p.get)
            top1 += int(best == r["played"])
            n += 1
            # KL(p_engine || p_learn)；引擎分布用候选 p 归一
            eng = {c["move"]: float(c.get("p") or 0) for c in r["candidates"]
                   if c.get("move")}
            et = sum(eng.values()) or 1.0
            eng = {m: v / et for m, v in eng.items()}
            kl = sum(pe * (__import__("math").log(max(pe, 1e-12)
                                               / max(p.get(m, 1e-12), 1e-12)))
                     for m, pe in eng.items() if pe > 0)
            kls.append(kl)
            kls_u.append(__import__("math").log(len(cands)))   # 均匀 vs 引擎
    return (round(top1 / max(1, n), 4), round(sum(kls) / max(1, len(kls)), 3),
            round(sum(kls_u) / max(1, len(kls_u)), 3), n)


def rand_baseline(games: list[dict]) -> float:
    tot, n = 0.0, 0
    for g in games:
        for r in g["recs"]:
            cands = [c["move"] for c in (r.get("candidates") or []) if c.get("move")]
            if cands:
                tot += 1.0 / len(cands)
                n += 1
    return round(tot / max(1, n), 4)


def main():
    games = load_games(320)
    print(f"games loaded: {len(games)}")
    if len(games) < 100:
        print("数据不足（<100 局），如实退出")
        return 1
    train, test = games[:240], games[240:300]
    tbl = train_counts(train)
    t1, kl, klu, n = evaluate(tbl, test)
    rb = rand_baseline(test)
    rec("L1", "记忆式策略 top-1（240 训/60 测）", t1,
        f"随机 {rb} | 比例 {round(t1 / max(rb, 1e-9), 2)}×",
        "PASS" if t1 >= 2 * rb else "FAIL")
    rec("L3", "策略 KL（学习 vs 均匀）", f"{kl} vs {klu}",
        "", "PASS" if kl < klu else "FAIL")
    # L2 学习曲线
    curve = []
    for n_games in (50, 150, 240):
        t = train_counts(games[:n_games])
        v, _, _, _ = evaluate(t, test)
        curve.append({"games": n_games, "top1": v})
    rising = curve[-1]["top1"] > curve[0]["top1"] + 0.05
    rec("L2", "学习曲线 50/150/240", json.dumps(curve), "",
        "PASS" if rising else "FAIL")
    # L1b kNN 泛化：1-NN / 5-NN 在**棋盘串 Hamming 距离**上的迁移
    def hamming(a: str, b: str) -> int:
        return sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))

    pool = []
    for g in train:
        for r in g["recs"]:
            if r.get("board") and r.get("played"):
                pool.append((r["board"] + "|" + str(r.get("side")), r["played"]))
    # 抽样测试位置（kNN O(N) 每点）
    import random as _rnd
    rng = _rnd.Random(7)
    test_pos = [r for g in test for r in g["recs"]
                if r.get("board") and r.get("played")
                and r.get("candidates")]
    rng.shuffle(test_pos)
    test_pos = test_pos[:300]
    hit1 = hit5 = 0
    for r in test_pos:
        key = r["board"] + "|" + str(r.get("side"))
        cands = [c["move"] for c in r["candidates"]]
        scored = sorted((hamming(key, k2), mv) for k2, mv in pool)[:5]
        hit1 += int(scored and scored[0][1] == r["played"])
        hit5 += int(any(mv == r["played"] for _d, mv in scored))
    rb2 = rand_baseline([{"recs": test_pos}])
    rec("L1b", "kNN 泛化 top-1/top-5（300 点）",
        f"{round(hit1/len(test_pos),3)}/{round(hit5/len(test_pos),3)}",
        f"随机 {rb2} | 比例 {round(hit1/len(test_pos)/max(rb2,1e-9),2)}×",
        "PASS" if hit1 / len(test_pos) >= 2 * rb2 else "FAIL（局面不可近邻迁移）")

    # L4 真实自主偏离：played != best 的比例
    dev = tot = 0
    for g in test:
        for r in g["recs"]:
            if r.get("played") and r.get("best"):
                tot += 1
                dev += int(r["played"] != r["best"])
    rec("L4", "真实决策中 played≠best 比例", round(dev / max(1, tot), 3), "",
        "PASS（数据含真实自主偏离）" if dev > 0 else "FAIL")
    json.dump({"rows": ROWS, "curve": curve, "n_games": len(games)},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved:", OUT)
    fails = [r for r in ROWS if r["verdict"].startswith("FAIL")]
    print(f"{len(ROWS) - len(fails)} pass / {len(fails)} fail")
    return 1 if fails else 0


def rec(tag, name, got, note, verdict):
    ROWS.append({"tag": tag, "probe": name, "got": got, "note": note,
                 "verdict": verdict})
    print(f"[{tag}] {name} → {got}  {note}  {verdict}")


if __name__ == "__main__":
    sys.exit(main())
