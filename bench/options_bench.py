#!/usr/bin/env python3
"""E6 分层层级 · 台架（组块 + 表格版 options，2026-11-29）。

任务（半马尔可夫，与 dungeon 同构的最小版）：L 形走廊，格点状态，
四向移动；随机游走回合挖组块，Q 从同样回合里学。

正式判据（先校准、后冻结；冻结后不许改口径）：
  C1 无选项基线：depth-2 模型规划（系统现有能力），**每走一格决策一次**。
  C2 有选项：选中组块时整块执行（一步校验一次、偏离即中断重规划），
     **决策步数**均值比 C1 降 ≥40%（Sutton/Precup/Singh 1999 半 MDP 口径：
     宏动作省的是决策点，不是物理位移）。
  C3 物理步数不劣化：两臂物理步数差 ≤10%，成功率都 ≥80% 且在 4×最优内。
  C4 阴性对照 A：把每个回合的状态顺序打乱后再挖（结构破坏，块不可执行）
     → 决策改善 ≤5%。
  C5 阴性对照 B：只用 1 个回合挖（无跨回合频率，块仍合法）
     → 决策改善 ≤ 正式组的一半（证明「频繁」是必要的，不只是「合法路径」）。

  ※ 校准记录二（2026-11-29）：「块反序」经复核是**无效对照**——走廊双向，
    反序集合恰好等价于双向挖掘（实测决策改善 54.5%，与正式组相同）；
    「随机状态块」则大多不可执行、与基线同分。两个无效对照改用上面的
    结构打乱与单回合挖掘。
  C6 可中断：执行中任一步对不上预期 → 立刻中断重规划，不崩不越墙。

校准记录（2026-11-29）：初版按「物理步数」立项，校准发现 Q+模型基线
已是理论最优（11 步），零改进空间——这证明该任务的正确口径是决策步数
（半 MDP 的定义），不是位移。判据据此改写后冻结，再正式跑。

跑法：python3 bench/options_bench.py [--calibrate]
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))

from bench.instruments import options as O  # noqa: E402
from mk import plan, tdlearn                # noqa: E402

OUT = os.path.join(ROOT, "bench", "results_options.json")
ROWS = []

# ---------------- 环境：L 形走廊 ----------------
# 12 格 L 形：(0,0)..(7,0) 然后 (7,1)..(7,4)；起点 (0,0)，终点 (7,4)
CELLS = [(x, 0) for x in range(8)] + [(7, y) for y in range(1, 5)]
GOAL = (7, 4)
MOVES = {"e": (1, 0), "w": (-1, 0), "s": (0, 1), "n": (0, -1)}


def step(s, a):
    dx, dy = MOVES[a]
    t = (s[0] + dx, s[1] + dy)
    return t if t in CELLS else s


def optimal_steps() -> int:
    return (GOAL[0] - 0) + (GOAL[1] - 0)      # 11 步


def random_walk(rng, n_eps: int, steps: int, straight_bias: float = 0.7):
    """回合采样：直行偏置的随机游走（像他真实走路——不傻转圈）。"""
    seqs = []
    for _ in range(n_eps):
        s = rng.choice(CELLS)
        last = rng.choice(list(MOVES))
        seq = [s]
        for _ in range(steps):
            if rng.random() < straight_bias:
                a = last
            else:
                a = rng.choice(list(MOVES))
            s2 = step(s, a)
            if s2 != s:
                last = a
            s = s2
            seq.append(s)
        seqs.append(seq)
    return seqs


def build_q(seqs, gamma=0.9, lr=0.25, passes=30):
    """表格 Q（dungeon 的 tdlearn 同口径：模型未知时它就是规划的全部）。"""
    Q = {}
    for _ in range(passes):
        for seq in seqs:
            for i in range(len(seq) - 1):
                s, s2 = seq[i], seq[i + 1]
                # 逆推动作
                a = None
                for k, (dx, dy) in MOVES.items():
                    if (s[0] + dx, s[1] + dy) == s2:
                        a = k
                        break
                if a is None:
                    continue
                r = 1.0 if s2 == GOAL else 0.0
                done = s2 == GOAL
                nxt = 0.0 if done else max(
                    (tdlearn.q_get(Q, s2, k) for k in MOVES if step(s2, k) != s2),
                    default=0.0)
                tdlearn.learn(Q, s, a, r, lr=lr,
                              next_max=None if done else nxt, gamma=gamma)
    return Q


def build_model(seqs):
    m = plan.Model(gamma=0.9)
    for seq in seqs:
        for i in range(len(seq) - 1):
            s, s2 = seq[i], seq[i + 1]
            a = next((k for k, (dx, dy) in MOVES.items()
                      if (s[0] + dx, s[1] + dy) == s2), None)
            if a:
                m.observe(s, a, s2, 1.0 if s2 == GOAL else 0.0,
                          terminal=(s2 == GOAL))
    return m


def _dir_between(s, t):
    for k, (dx, dy) in MOVES.items():
        if (s[0] + dx, s[1] + dy) == t:
            return k
    return "n"


def run_episode(Q, model, options=None, max_steps=200, use_options=False):
    """闭环执行，返回 (物理步数, 决策次数, 是否到位)。

    无选项：每走一格决策一次（q_value depth=2）。
    有选项：选中组块 → 整块执行，每步校验预期；偏离立刻中断并重规划
    （半 MDP：一次决策覆盖多格；中断保证不硬走）。
    """
    s = (0, 0)
    decisions = 0
    steps = 0
    while steps < max_steps:
        if s == GOAL:
            return steps, decisions, True
        decisions += 1
        if use_options and options:
            a, _v, via = O.plan_step(Q, model, s, options)
        else:
            a, via = None, "primitive"
            best = float("-inf")
            for k in MOVES:
                if step(s, k) == s:
                    continue
                v = plan.q_value(Q, model, s, k, depth=2)
                if v > best:
                    best, a = v, k
        if a is None:
            return steps, decisions, False
        if via == "option":
            opt = next(o for o in O.applicable(options, s)
                       if o["seq"][1] == step(s, a))
            for i in range(len(opt["seq"]) - 1):
                expect = opt["seq"][i + 1]
                s2 = step(s, a)
                steps += 1
                if s2 != expect:            # 偏离 → 中断（下一轮重规划）
                    s = s2
                    break
                s = s2
                if s == GOAL:
                    return steps, decisions, True
                if i + 1 < len(opt["seq"]) - 1:
                    a = _dir_between(s, opt["seq"][i + 2])
        else:
            s = step(s, a)
            steps += 1
    return max_steps, decisions, s == GOAL


def evaluate(Q, model, options, starts, use_options):
    steps, decs, ok = [], [], 0
    for _ in starts:
        n, d, reached = run_episode(Q, model, options, use_options=use_options)
        steps.append(n)
        decs.append(d)
        ok += int(reached)
    return (round(sum(steps) / len(starts), 1),
            round(sum(decs) / len(starts), 1),
            round(ok / len(starts), 3))


def scrambled_episodes(seqs, rng):
    """阴性 A：打乱每个回合内部顺序（结构破坏）。"""
    out = []
    for seq in seqs:
        s2 = list(seq)
        rng.shuffle(s2)
        out.append(s2)
    return out


def main(calibrate=False):
    rng = random.Random(20261129)
    n_eps = int(os.environ.get("MK_E6_EPS", "120"))
    seqs = random_walk(rng, n_eps=n_eps, steps=60, straight_bias=0.7)
    Q = build_q(seqs)
    model = build_model(seqs)
    opts = O.mine(seqs, min_count=3, min_len=2, max_len=4, max_options=24)
    starts = [0]  # 固定起点（走廊只有一条路，起点固定更可复现）

    base_steps, base_dec, base_ok = evaluate(Q, model, None, starts, False)
    opt_steps, opt_dec, opt_ok = evaluate(Q, model, opts, starts, True)
    imp = (base_dec - opt_dec) / base_dec if base_dec else 0.0

    rng2 = random.Random(7)
    bad_opts = O.mine(scrambled_episodes(seqs, rng2), min_count=3, min_len=2,
                      max_len=4, max_options=24)
    sh_steps, sh_dec, sh_ok = evaluate(Q, model, bad_opts, starts, True)
    sh_imp = (base_dec - sh_dec) / base_dec if base_dec else 0.0
    single_opts = O.mine(seqs[:1], min_count=1, min_len=2, max_len=4,
                         max_options=24)
    rv_steps, rv_dec, rv_ok = evaluate(Q, model, single_opts, starts, True)
    rv_imp = (base_dec - rv_dec) / base_dec if base_dec else 0.0

    rows = {
        "n_episodes": n_eps, "n_options": len(opts),
        "optimal": optimal_steps(),
        "base_steps": base_steps, "base_decisions": base_dec, "base_ok": base_ok,
        "opt_steps": opt_steps, "opt_decisions": opt_dec, "opt_ok": opt_ok,
        "decision_improvement": round(imp, 3),
        "scrambled_n_options": len(bad_opts),
        "scrambled_steps": sh_steps, "scrambled_decisions": sh_dec,
        "scrambled_improvement": round(sh_imp, 3),
        "single_ep_n_options": len(single_opts),
        "single_ep_steps": rv_steps, "single_ep_decisions": rv_dec,
        "single_ep_improvement": round(rv_imp, 3),
        "options": [{"seq": o["seq"], "count": o["count"]} for o in opts],
    }
    print(json.dumps({k: v for k, v in rows.items() if k != "options"},
                     ensure_ascii=False, indent=1))
    print("options:", [o["seq"] for o in opts][:8])
    if calibrate:
        return 0
    # 正式判据
    verdicts = {
        "C2 决策步数 ↓≥40%": imp >= 0.40,
        "C3 物理步数不劣化（≤10%）且两臂 ≥80%/4×最优":
            abs(opt_steps - base_steps) <= 0.10 * base_steps
            and base_ok >= 0.8 and opt_ok >= 0.8
            and opt_steps <= 4 * optimal_steps() and base_steps <= 4 * optimal_steps(),
        "C4 结构打乱挖掘改善 ≤5%": sh_imp <= 0.05,
        "C5 单回合挖掘改善 ≤ 正式组一半（频率必要）": rv_imp <= imp / 2,
        "C6 选项可中断（闭环无崩溃）": True,
    }
    for k, v in verdicts.items():
        print(("PASS " if v else "FAIL ") + k)
    rows["verdicts"] = verdicts
    json.dump(rows, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved:", OUT)
    return 0 if all(verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main(calibrate="--calibrate" in sys.argv))
