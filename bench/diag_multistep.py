"""诊断：算牌 / 排序 / 预演 是不是同一个"一步 bootstrap"上限？

三个假设，各用一条可证伪的证据检验：

H1 算牌 = 状态别名（POMDP），不是深度
   若 P(赢 | 点数, 庄家明牌) 与 P(赢 | 点数, 庄家明牌, 真实计数) 有显著信息差，
   那么**任何深度**的规划在别名状态上都不可能算牌——缺的是可观测性，不是深度。
   度量：条件熵下降 / 对数损失下降（交叉验证）。

H2 排序 = 缺比较算子，不是深度
   检索已把三条都拿回来了（有召回），缺的是"比较 captured_at 并排序"这一步。
   证据在代码层（voice 只有 recall，没有 sort by time），此处只做对照统计：
   三条同主题记忆按时间排序后的"相邻可区分度"。

H3 预演 = 真的缺深度，但更缺"动作条件化"
   worldmodel 预测的是"下一件事是什么"（无动作），不是"我做了 a 之后会怎样"。
   无动作条件的模型无法分支，所以 ToT 在结构上不可能——先要有 (s,a)->s'。

运行：python3 bench/diag_multistep.py
输出：bench/diag_multistep.json + 终端摘要
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).with_name("diag_multistep.json")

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


def sample(n_hands=24000, seed=11, hit_p=0.5):
    """随机策略采样：只要 (点数, 明牌, 决策时计数, 动作, 结果)。

    故意不用学习策略——我们要估的是**状态的信息量**，不是某个策略的好坏。
    关键：计数必须取**决策时**的值。第一版取了终局计数，等于把"之后摸到的牌"
    也算了进去（既泄漏又加噪），得到的 0.42pp 不可信。
    """
    rng = random.Random(seed)
    deck = _deck(rng)
    rows = []                                  # (pv, up, count_at_decision, a, out)
    for _ in range(n_hands):
        p = [_draw(deck, rng), _draw(deck, rng)]
        d = [_draw(deck, rng), _draw(deck, rng)]
        up = d[0]
        count = sum(HILO[c] for c in p + d)     # 已见牌的 Hi-Lo 计数
        pv, _soft = _value(p)
        while pv < 12 and pv <= 21:             # 12 点以下必拿，无决策
            c = _draw(deck, rng)
            count += HILO[c]
            p.append(c)
            pv, _soft = _value(p)
        decisions = []
        while pv < 21 and pv >= 12:
            a = 0 if rng.random() < hit_p else 1
            decisions.append((pv, up, count, a))    # 决策时的计数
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
        for (dpv, dup, dcnt, da) in decisions:
            rows.append((dpv, dup, dcnt, da, out))
    return rows


def _bucket(count, w=2):
    """计数分桶：±w 一格，截到 ±3 格（等价 true count 的粗粒度）。"""
    return max(-3, min(3, int(round(count / w))))


def _logloss(rows_train, rows_test, keyf, alpha=1.0):
    """拉普拉斯平滑的查表对数损失（越低越好）。"""
    tab = defaultdict(lambda: [1.0, 1.0])       # [输, 赢] 的伪计数
    for r in rows_train:
        tab[keyf(r)][r[4]] += 1.0
    ll, n = 0.0, 0
    for r in rows_test:
        cell = tab.get(keyf(r))
        if cell is None:
            p = 0.5
        else:
            p = cell[1] / (cell[0] + cell[1])
        p = min(1 - 1e-9, max(1e-9, p))
        ll += -(r[4] * math.log(p) + (1 - r[4]) * math.log(1 - p))
        n += 1
    return ll / max(1, n)


def _mi(rows, keyf):
    joint = defaultdict(lambda: [0, 0])
    marg = [0, 0]
    for r in rows:
        joint[keyf(r)][r[4]] += 1
        marg[r[4]] += 1
    n = len(rows)
    hy = 0.0
    for c in marg:
        if c:
            p = c / n
            hy -= p * math.log2(p)
    hcond = 0.0
    for cell in joint.values():
        s = sum(cell)
        if not s:
            continue
        for c in cell:
            if c:
                p = c / s
                hcond -= (s / n) * p * math.log2(p)
    return hy - hcond


def _mi_cond(rows, kx, ky, kz):
    """I(x; y | z) = H(x|z) − H(x|y,z)。用计数直接算。"""
    def _h(rows, keys, out_idx=4):
        by = defaultdict(lambda: [0, 0])
        for r in rows:
            by[keys(r)][r[out_idx]] += 1
        n, h = len(rows), 0.0
        for cell in by.values():
            s = sum(cell)
            for c in cell:
                if c:
                    p = c / s
                    h -= (s / n) * p * math.log2(p)
        return h
    return _h(rows, kz) - _h(rows, (lambda r: (ky(r), kz(r))))


def _policy_value(rows, keyf, alpha=2.0):
    """按 keyf 分组，估每个动作的条件胜率与最优动作价值。"""
    cell = defaultdict(lambda: [[alpha, alpha], [alpha, alpha]])   # [a][win,lose]
    for r in rows:
        a, out = r[3], r[4]
        cell[keyf(r)][a][1 if out else 0] += 1.0
    val, best = {}, {}
    for kk, ab in cell.items():
        v = [ab[0][1] / (ab[0][0] + ab[0][1]), ab[1][1] / (ab[1][0] + ab[1][1])]
        val[kk] = v
        best[kk] = 0 if v[0] >= v[1] else 1
    return val, best


def policy_gain(rows, alpha=2.0):
    """算牌的**策略价值**：知道计数后改动作，能多赢多少个百分点。

    做法：按 (点数,明牌) 的边缘最优动作 vs 按 (点数,明牌,计数桶) 的最优动作，
    逐样本算两者带来的期望胜率差（regret 的反面）。这是"值不值得算"的直接答案。
    """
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
        gain += va[b_aware] - va[b_blind]      # 知道计数后的期望胜率提升
    return {"n": n, "flip_rate": round(flips / max(1, n), 4),
            "gain_pp": round(100 * gain / max(1, n), 3)}


def main():
    print("采样中（24000 手，随机策略，记录决策时计数）…")
    rows = sample()
    cut = int(len(rows) * 0.7)
    tr, te = rows[:cut], rows[cut:]

    key_a = lambda r: (r[0], r[1])
    key_b = lambda r: (r[0], r[1], _bucket(r[2]))
    ll_a, ll_b = _logloss(tr, te, key_a), _logloss(tr, te, key_b)
    mi_cond = _mi_cond(rows, lambda r: r[4], lambda r: _bucket(r[2]), key_a)
    pg = policy_gain(rows)

    states_a = len({key_a(r) for r in rows})
    states_b = len({key_b(r) for r in rows})

    res = {
        "n_decisions": len(rows),
        "logloss_pv_up": round(ll_a, 5),
        "logloss_pv_up_count": round(ll_b, 5),
        "logloss_gain_pp": round((ll_a - ll_b) * 100, 3),
        "mi_outcome_count_given_state_bits": round(mi_cond, 5),
        "policy_flip_rate": pg["flip_rate"],
        "policy_gain_pp": pg["gain_pp"],
        "states_pv_up": states_a,
        "states_pv_up_count": states_b,
        "samples_per_state_a": round(len(rows) / max(1, states_a), 1),
        "samples_per_state_b": round(len(rows) / max(1, states_b), 1),
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res, ensure_ascii=False, indent=2))

    print("\n判读：")
    if res["policy_gain_pp"] >= 0.5:
        print(f"  H1 成立：算牌能让策略多赢 {res['policy_gain_pp']}pp"
              f"（翻转率 {res['policy_flip_rate']:.1%}）。"
              f"→ 计数是可观测性问题，不是深度问题。")
    else:
        print(f"  H1 **不成立**：知道计数只多赢 {res['policy_gain_pp']}pp"
              f"（翻转率 {res['policy_flip_rate']:.1%}）。"
              f"→ 21 点的算牌是**低信噪比**任务，不适合当多步推理的靶子。")
    print(f"  信息量：I(结果;计数|点数十明牌) = {res['mi_outcome_count_given_state_bits']:.4f} bit")
    print(f"  状态空间：{states_a} → {states_b}（每状态样本 "
          f"{res['samples_per_state_a']} → {res['samples_per_state_b']}）")


if __name__ == "__main__":
    main()
