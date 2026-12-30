"""oracle 策略增益 · 满额口径重测（2026-11-28）。

背景：`bench/diag_multistep.py` 里的 `policy_gain_pp = 1.002`（24k 手、27k 决策）
被长期引用为「oracle 策略增益 +1.00pp」。它有两个口径问题：
  1. **样本内**：动作价值表与策略评估用同一批 rows，选择偏差让增益偏乐观；
  2. **样本量**：24k 手，和 21 点三臂的满额口径（200k 手 × 5 种子）不可比。

本脚本按满额口径重测同一件事，协议写死、不调参：
  · 采样 200,000 手，随机策略（每决策 hit/stand 各 50%，与旧版一致）；
  · 按**手**切 70/30：train 上估动作价值与最优动作，test 上只做评估；
  · 三种读法并报：
      a) 样本内 plug-in（复现旧口径，作对照）；
      b) 外样本 plug-in（train 定策略、test 的价值表评估）；
      c) **IPS 无偏**：behavior 是已知的 50/50，目标策略确定，权重 0/2，
         test 上逐决策估两个策略的胜率差；1000 次 bootstrap 给 95% CI。
  · 增益口径与旧版一致：逐决策的期望胜率差 ×100（pp）。

判读纪律：先注册后看数（本文件即预注册）——若 CI 跨 0，则「oracle +1pp」
不成立，按诚实口径记为「测不出」；若显著为正，以 IPS 点估计为准回写文档。

运行：python3 bench/oracle_retest.py [--hands 200000] [--seed 11]
输出：bench/results_oracle_retest.json + 终端摘要
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).with_name("results_oracle_retest.json")

HILO = {2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 0, 8: 0, 9: 0,
        10: -1, 11: -1}          # A 记 -1（Hi-Lo 惯例）


def _deck(rng):
    d = [2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 11] * 4
    rng.shuffle(d)
    return d


def _value(hand):
    total, aces = sum(hand), hand.count(11)
    while total > 21 and aces:
        total -= 10
        aces -= 1
    return total, aces > 0


def _draw(deck, rng):
    if not deck:
        deck.extend(_deck(rng))
    return deck.pop()


def _bucket(count, w=2):
    """计数分桶：±w 一格，截到 ±3 格（与 diag_multistep 完全一致）。"""
    return max(-3, min(3, int(round(count / w))))


def sample_hands(n_hands: int, seed: int, hit_p: float = 0.5):
    """按手返回决策记录：list[list[(pv, up, count_at_decision, a, out)]]。

    动作由随机策略给出（hit_p 概率要牌）——估的是状态的信息量，不是某个
    学习策略的好坏；决策时计数必须取**决策时**的值（旧版取终局计数是泄漏）。
    """
    rng = random.Random(seed)
    deck = _deck(rng)
    hands = []
    for _ in range(n_hands):
        p = [_draw(deck, rng), _draw(deck, rng)]
        d = [_draw(deck, rng), _draw(deck, rng)]
        up = d[0]
        count = sum(HILO[c] for c in p + d)
        pv, _soft = _value(p)
        while pv < 12 and pv <= 21:
            c = _draw(deck, rng)
            count += HILO[c]
            p.append(c)
            pv, _soft = _value(p)
        decisions = []
        while pv < 21 and pv >= 12:
            a = 0 if rng.random() < hit_p else 1
            decisions.append((pv, up, count, a))
            if a == 1:
                break
            c = _draw(deck, rng)
            count += HILO[c]
            p.append(c)
            pv, _soft = _value(p)
        if pv <= 21:
            while _value(d)[0] < 17:
                c = _draw(deck, rng)
                d.append(c)
        pv, dv = _value(p)[0], _value(d)[0]
        out = 1 if (pv <= 21 and (dv > 21 or pv > dv)) else 0
        hands.append([(dpv, dup, dcnt, da, out) for (dpv, dup, dcnt, da) in decisions])
    return hands


def _policy_value(rows, keyf, alpha=2.0):
    """按 keyf 分组，估每个动作的条件胜率与最优动作（拉普拉斯平滑）。"""
    cell = defaultdict(lambda: [[alpha, alpha], [alpha, alpha]])
    for r in rows:
        a, out = r[3], r[4]
        cell[keyf(r)][a][1 if out else 0] += 1.0
    val, best = {}, {}
    for kk, ab in cell.items():
        v = [ab[0][1] / (ab[0][0] + ab[0][1]), ab[1][1] / (ab[1][0] + ab[1][1])]
        val[kk] = v
        best[kk] = 0 if v[0] >= v[1] else 1
    return val, best


def policy_gain_insample(rows, alpha=2.0):
    """旧口径：同一批 rows 既估价值又评估（复现 +1.00pp 用）。"""
    key_blind = lambda r: (r[0], r[1])
    key_aware = lambda r: (r[0], r[1], _bucket(r[2]))
    v_blind, best_blind = _policy_value(rows, key_blind, alpha)
    v_aware, best_aware = _policy_value(rows, key_aware, alpha)
    flips, n, gain = 0, 0, 0.0
    for r in rows:
        kb, ka = key_blind(r), key_aware(r)
        vb, va = v_blind.get(kb), v_aware.get(ka)
        if not vb or not va:
            continue
        n += 1
        b_blind, b_aware = best_blind[kb], best_aware[ka]
        if b_blind != b_aware:
            flips += 1
        gain += va[b_aware] - va[b_blind]
    return {"n": n, "flip_rate": round(flips / max(1, n), 4),
            "gain_pp": round(100 * gain / max(1, n), 3)}


def policy_gain_outsample(train_rows, test_rows, alpha=2.0):
    """外样本 plug-in：train 定策略与价值表，test 上评估期望胜率差。"""
    key_blind = lambda r: (r[0], r[1])
    key_aware = lambda r: (r[0], r[1], _bucket(r[2]))
    v_blind, best_blind = _policy_value(train_rows, key_blind, alpha)
    v_aware, best_aware = _policy_value(train_rows, key_aware, alpha)
    flips, n, gain = 0, 0, 0.0
    for r in test_rows:
        kb, ka = key_blind(r), key_aware(r)
        vb, va = v_blind.get(kb), v_aware.get(ka)
        if not vb or not va:
            continue
        n += 1
        b_blind, b_aware = best_blind[kb], best_aware[ka]
        if b_blind != b_aware:
            flips += 1
        gain += va[b_aware] - va[b_blind]
    return {"n": n, "flip_rate": round(flips / max(1, n), 4),
            "gain_pp": round(100 * gain / max(1, n), 3)}


def policy_gain_ips(train_rows, test_rows, test_hand_ids, n_boot: int = 1000,
                    seed: int = 7):
    """IPS 无偏估计：behavior 已知（每动作 0.5），目标策略在 train 上确定。

    对每个 test 决策，目标策略若选的动作恰是行为策略实际做的动作，权重
    1/0.5 = 2，否则 0；两个策略逐决策的加权胜率差即增益（pp）。

    bootstrap 按**手**重采样（同一手的多个决策共享输赢、彼此相关；按决策
    重采样会把 CI 估窄）。手内加权平均：sum(手内 diff)/sum(手内行数)。
    """
    key_blind = lambda r: (r[0], r[1])
    key_aware = lambda r: (r[0], r[1], _bucket(r[2]))
    _vb, best_blind = _policy_value(train_rows, key_blind)
    _va, best_aware = _policy_value(train_rows, key_aware)
    per_row = []          # (aware 加权收益, blind 加权收益, 手序号)
    flips = 0
    for r, hid in zip(test_rows, test_hand_ids):
        kb, ka = key_blind(r), key_aware(r)
        bb, ba = best_blind.get(kb), best_aware.get(ka)
        if bb is None or ba is None:
            continue
        if bb != ba:
            flips += 1
        a, out = r[3], r[4]
        w = 2.0                     # 1 / p(action)，p=0.5
        per_row.append((out * w if a == ba else 0.0,
                        out * w if a == bb else 0.0, hid))
    n = len(per_row)
    if not n:
        return {"n": 0, "gain_pp": None, "ci95": None}
    try:
        import numpy as np
        arr = np.asarray([(x - y) * 100.0 for x, y, _h in per_row], dtype=float)
        hids = np.asarray([h for _x, _y, h in per_row], dtype=np.int64)
        uniq, inv = np.unique(hids, return_inverse=True)
        h_sum = np.bincount(inv, weights=arr)
        h_cnt = np.bincount(inv).astype(float)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        s = h_sum[idx].sum(axis=1)
        c = h_cnt[idx].sum(axis=1)
        boot = s / c
        lo, hi = np.percentile(boot, [2.5, 97.5])
        gain = float(arr.mean())
        return {"n": n, "n_hands": int(len(uniq)),
                "flip_rate": round(flips / n, 4),
                "gain_pp": round(gain, 3),
                "ci95": [round(float(lo), 3), round(float(hi), 3)],
                "bootstrap_unit": "hand"}
    except ImportError:             # numpy 是硬依赖；缺了也不让脚本崩
        import math
        diffs = [(x - y) * 100 for x, y, _h in per_row]
        gain = sum(diffs) / n
        var = sum((d - gain) ** 2 for d in diffs) / max(1, n - 1)
        se = math.sqrt(var / n)
        return {"n": n, "flip_rate": round(flips / n, 4),
                "gain_pp": round(gain, 3),
                "ci95": [round(gain - 1.96 * se, 3),
                         round(gain + 1.96 * se, 3)],
                "bootstrap_unit": "row_fallback"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--seeds", type=str, default="",
                    help="逗号分隔的多种子（给了就忽略 --seed，按 21 点三臂同款 5 种子口径跑）")
    a = ap.parse_args()

    seeds = ([int(x) for x in a.seeds.split(",") if x.strip()]
             if a.seeds else [a.seed])
    per_seed = []
    for sd in seeds:
        print(f"采样中（{a.hands:,} 手，seed={sd}，随机策略 50/50）…")
        hands = sample_hands(a.hands, sd)
        cut = int(len(hands) * 0.7)
        train = [r for h in hands[:cut] for r in h]
        test = [r for h in hands[cut:] for r in h]
        test_hids = [hi for hi, h in enumerate(hands[cut:]) for _r in h]
        ins = policy_gain_insample(train + test)
        outs = policy_gain_outsample(train, test)
        ips = policy_gain_ips(train, test, test_hids, seed=sd + 1)
        per_seed.append({"seed": sd, "insample": ins, "outsample": outs, "ips": ips})
        print(f"  seed={sd}: IPS {ips['gain_pp']}pp CI {ips['ci95']} "
              f"（外样本 plug-in {outs['gain_pp']}pp，翻转 {ips['flip_rate']:.1%}）")

    gains = [p["ips"]["gain_pp"] for p in per_seed if p["ips"]["gain_pp"] is not None]
    agg = {
        "n_seeds": len(gains),
        "mean_ips_pp": round(sum(gains) / len(gains), 3) if gains else None,
        "min_pp": min(gains) if gains else None,
        "max_pp": max(gains) if gains else None,
    }
    res = {
        "protocol": {
            "hands_per_seed": a.hands, "seeds": seeds, "split_by_hand": "70/30",
            "behavior_policy": "50/50 hit/stand（与 diag_multistep 一致）",
            "gain_unit": "pp（逐决策期望胜率差 ×100）",
            "n_decisions_per_seed": per_seed[0]["insample"]["n"] if per_seed else 0,
        },
        "per_seed": per_seed,
        "aggregate": agg,
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print()
    print(json.dumps({"aggregate": agg}, ensure_ascii=False, indent=2))

    print("\n判读（预注册：IPS 的 95% CI 是否跨 0，逐种子看）：")
    sig = sum(1 for p in per_seed
              if p["ips"]["ci95"] and p["ips"]["ci95"][0] > 0)
    print(f"  {sig}/{len(per_seed)} 个种子的 IPS 95% CI 下界 > 0；"
          f"均值 {agg['mean_ips_pp']}pp（范围 {agg['min_pp']}–{agg['max_pp']}pp）")
    if agg["mean_ips_pp"] is not None and agg["mean_ips_pp"] > 0 and sig >= len(per_seed) - 1:
        print("  → oracle 增益成立（满额口径）。")
    else:
        print("  → 满额口径下 oracle 增益不稳健，旧 +1.00pp 记为样本内乐观偏差。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
