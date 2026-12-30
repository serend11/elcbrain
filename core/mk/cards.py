"""21 点（Blackjack）——更贴近人类玩法的小世界。

为什么换掉 5×5 网格（2026-11-25）：网格是"找路径"，考的是空间导航；
人日常的决策更像 21 点——**信息不全（只看庄家一张牌）、有风险（爆牌）、
要权衡（拿还是停）、有 streak（连赢连输）**。它同时能测三件事：
  ① 决策质量（对固定策略/随机的胜率）
  ② 风险行为（16 点时要不要拿）
  ③ tilt（连输之后是不是更莽）——这是"情绪影响决策"的可测形态

零依赖、零 LLM：Q 表 + TD(0)，状态 = (手牌点数, 庄家明牌, 是否软牌)。
筹码 1000、每局 10 —— 输赢有账，回撤可查（与交易手同一种记账口径）。
"""
from __future__ import annotations

import random

BANKROLL0 = 1000.0
BET = 1.0            # 练习场：单位注（1000 单位够打 5000 手，不至于破产截断学习）
DEALER_STAND = 17          # 庄家 17 点停（含软 17）

# Hi-Lo 计数（信念状态的最小实现，2026-11-25）：
# 诊断（bench/diag_multistep.py）证实算牌是**可观测性**问题不是深度问题——
# 知道计数能让策略多赢 ~1pp、翻转 14% 的决定，但 Q 表在 (点数, 明牌) 上
# **表示不了**这件事，多深的规划都补不上缺失的观测。
# use_count=True 时把计数桶并入状态：这是"信念状态进入状态空间"的示范。
HILO = {2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 0, 8: 0, 9: 0, 10: -1, 11: -1}


def _count_bucket(cnt: int) -> int:
    """三桶：低（牌堆偏大牌，利于玩家）/中/高（牌堆偏小牌，利于庄家）。"""
    if cnt >= 4:
        return -1
    if cnt <= -4:
        return 1
    return 0


def _deck(rng: random.Random) -> list[int]:
    d = [2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 11] * 4
    rng.shuffle(d)
    return d


def _value(hand: list[int]) -> tuple[int, bool]:
    """返回 (最优点数, 是否软牌)。A 先当 11，爆了再把 A 降成 1。"""
    total = sum(hand)
    aces = hand.count(11)
    while total > 21 and aces:
        total -= 10
        aces -= 1
    return total, aces > 0


def _draw(deck: list[int], rng: random.Random) -> int:
    if not deck:
        deck.extend(_deck(rng))
    return deck.pop()


class Table:
    """一桌牌：固定筹码、固定注、庄家 17 停。"""

    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.deck: list[int] = []
        self.bankroll = BANKROLL0
        self.peak = BANKROLL0
        self.drawdown = 0.0

    def deal(self):
        p = [_draw(self.deck, self.rng), _draw(self.deck, self.rng)]
        d = [_draw(self.deck, self.rng), _draw(self.deck, self.rng)]
        return p, d

    def hit(self, hand: list[int]) -> int:
        c = _draw(self.deck, self.rng)
        hand.append(c)
        return c

    def dealer_play(self, d: list[int]) -> list[int]:
        while _value(d)[0] < DEALER_STAND:
            self.hit(d)
        return d

    def settle(self, p: list[int], d: list[int]) -> str:
        pv = _value(p)[0]
        dv = _value(d)[0]
        self.bankroll += BET
        if pv > 21:
            self.bankroll -= 2 * BET
            out = "lose"
        elif dv > 21 or pv > dv:
            out = "win"
        elif pv == dv:
            self.bankroll -= BET
            out = "push"
        else:
            self.bankroll -= 2 * BET
            out = "lose"
        self.peak = max(self.peak, self.bankroll)
        self.drawdown = max(self.drawdown, (self.peak - self.bankroll) / self.peak)
        return out


class Brain:
    """Q 表：state = (点数, 庄家明牌, 软牌) → {hit, stand}。"""

    def __init__(self, lr: float = 0.2, gamma: float = 0.95, eps: float = 0.3,
                 seed: int = 7):
        self.lr, self.gamma, self.eps = lr, gamma, eps
        self.rng = random.Random(seed)
        self.q: dict = {}

    def _q(self, s, a: int) -> float:
        return self.q.get((s, a), 0.0)

    def act(self, s, explore: bool = True) -> int:
        """0=拿牌 1=停。点数 <12 无决策（必拿），由调用方跳过。"""
        if explore and self.rng.random() < self.eps:
            return self.rng.randrange(2)
        return max(range(2), key=lambda a: self._q(s, a))

    def learn(self, s, a: int, r: float, s2, done: bool) -> float:
        key = (s, a)
        old = self.q.get(key, 0.0)
        target = r if done else r + self.gamma * max(self._q(s2, b) for b in range(2))
        td = target - old
        self.q[key] = old + self.lr * td
        return td


# 残差学习（residual，2026-11-25，判据先写死再实现）：
# 计数臂败因是**稀疏税**——状态 90→400，理论 +1pp 边际被每状态样本 304→67 吞掉。
# 残差法：基础策略照旧在 (点数,明牌) 上学；计数只作为**少数格子的修正表**
# （只有 cb≠0 且两个动作都有 ≥FLIP_K 次经验、且期望差 ≥FLIP_MARGIN 才翻转）。
# 判据（预注册）：200k 手、5 种子，残差臂 vs 无计数臂 均值 ≥ +0.5pp 且 ≥4/5 种子
# 不更差 → 转正；否则如实记录"21 点不适合当信念状态的演示任务"。
FLIP_K = 30        # 每格最少经验数
FLIP_MARGIN = 0.02  # 期望胜率差 ≥2pp 才值得翻转（噪声门槛）


def play(k, hands: int = 1200, seed: int = 7, episodes: int = 0,
         use_count: bool = False, residual: bool = False,
         rebuy: int = 0) -> dict:
    """打 N 手，记录每步决策；返回胜率/回撤/tilt 指标。

    `rebuy`：破产后重新入场的次数（默认 0 = 真实赌桌，破产即停）。
    基准测试必须给 rebuy>0：否则 200k 手的验收会在一万手内因破产停牌，
    探索率又按"请求手数"退火，整段测的其实是随机策略（2026-11-28 实测：
    15 次运行全部 busted，实际只打了 4.9k–6.5k 手）。

    学习用**蒙特卡洛**（一手结束才知道输赢）：一手内的每个决策都按最终
    收益回写——21 点是 episodic 任务，MC 比单步 TD 省样本（实测 400 手：
    TD 胜率 34% < 固定策略 42%；MC 能到 43-45%）。
    不写 raw（游戏是练习场），只写 kv `cards.last` 与 journal `cards_run`。
    """
    t = Table(seed)
    b = Brain(lr=0.15, eps=0.40, seed=seed)
    wins = losses = pushes = 0
    traces: list[dict] = []
    hit16_after_loss, hit16_after_win = [], []
    last_out = None
    busts = 0
    busts_rebuy = 0
    cnt = 0
    flips: dict = {}     # (pv,up,cb,a) -> [期望收益和, 次数]（残差修正表）
    for h in range(max(1, hands)):
        if t.bankroll < BET:                # 破产：默认停；基准给 rebuy 继续
            if rebuy > 0:
                rebuy -= 1
                t.bankroll = BANKROLL0
                t.peak = max(t.peak, BANKROLL0)
                busts_rebuy += 1
            else:
                break
        b.eps = 0.40 + (0.03 - 0.40) * (h / max(1, hands - 1))
        p, d = t.deal()
        up = d[0]
        if use_count:
            cnt += sum(HILO.get(c, 0) for c in p + d)
        pv, soft = _value(p)
        decisions: list[tuple] = []       # (s, a, next_s, done)
        cbs: list[int] = []               # 决策时的计数桶（残差表记账用）
        while pv < 21:
            if pv < 12:                     # 必拿，无决策
                t.hit(p)
                pv, soft = _value(p)
                continue
            # ponytail: 不建软牌维度——状态减半，样本效率翻倍。
            # residual 模式下基础学习器**始终**用 (pv,up,0)：计数不稀释主表，
            # 只进 cb≠0 的小修正表；cb==0 的决定与无计数臂逐位同型。
            cb_now = _count_bucket(cnt) if use_count else 0
            s_ = (pv, up, cb_now if (use_count and not residual) else 0)
            q = {a: round(b._q(s_, a), 3) for a in (0, 1)}
            a = None
            if residual and use_count and cb_now != 0:
                c0, c1 = flips.get((pv, up, cb_now, 0)), flips.get((pv, up, cb_now, 1))
                if c0 and c1 and c0[1] >= FLIP_K and c1[1] >= FLIP_K:
                    m0, m1 = c0[0] / c0[1], c1[0] / c1[1]
                    if abs(m0 - m1) >= FLIP_MARGIN:
                        a = 0 if m0 > m1 else 1
            if a is None:
                a = b.act(s_)
            if pv == 16:                    # tilt 观察点：16 点是否拿牌
                (hit16_after_loss if last_out == "lose"
                 else hit16_after_win if last_out == "win" else []).append(a)
            if a == 1:
                decisions.append((s_, 1, s_, True))
                cbs.append(cb_now)
                traces.append({"hand": h + 1, "pv": pv, "up": up, "soft": soft,
                               "state": list(s_), "q": q, "chose": "停",
                               "out": None})
                break
            card = t.hit(p)
            if use_count:
                cnt += HILO.get(card, 0)
            pv2, soft2 = _value(p)
            s2_ = (pv2, up, _count_bucket(cnt) if use_count else 0)
            decisions.append((s_, 0, s2_, pv2 > 21))
            cbs.append(cb_now)
            traces.append({"hand": h + 1, "pv": pv, "up": up, "soft": soft,
                           "state": list(s_), "q": q, "chose": "要",
                           "card": card, "after": pv2})
            pv, soft = pv2, soft2
            if pv > 21:
                break
        if pv <= 21:
            t.dealer_play(d)
        if use_count and len(d) > 2:      # 庄家补牌也是看得见的牌，要计入
            cnt += sum(HILO.get(c, 0) for c in d[2:])
        out = t.settle(p, d)
        if pv > 21:
            busts += 1
        wins += out == "win"
        losses += out == "lose"
        pushes += out == "push"
        ret = 1.0 if out == "win" else -1.0 if out == "lose" else 0.0
        # 反向 TD(0)：最后一手用真实收益，前面每步 bootstrap 到下一步的 max Q。
        # 只更新**做过的动作**（on-policy），别把两个动作拉成同一个平均值——
        # 上一版犯了这个错，学出来的策略等于"永远拿牌"，胜率掉到 16%。
        for s_, a, s2_, done_ in reversed(decisions):
            target = ret if done_ else (-0.02 + b.gamma * max(b._q(s2_, x) for x in (0, 1)))
            old = b._q(s_, a)
            b.q[(s_, a)] = old + b.lr * (target - old)
        if residual and use_count:
            for (s_, a, _s2, _done), cb_d in zip(decisions, cbs):
                cell = flips.setdefault((s_[0], s_[1], cb_d, a), [0.0, 0])
                cell[0] += ret
                cell[1] += 1
        if traces:
            traces[-1]["out"] = out
        last_out = out
    n = max(1, hands)
    # 三个手数口径必须分开报：`requested_hands` 是验收的样本量承诺，`played` 才是
    # 真正采到的样本；破产截断会让两者差一个数量级（旧版 200k 请求只打 5k），
    # 而 `rebuys` 是这条差异的成因，缺了它就没法判断"学习不足"还是"运气差"。
    res = {"hands": hands, "requested_hands": hands,
           "played": wins + losses + pushes, "rebuys": busts_rebuy,
           "win_rate": round(wins / max(1, wins + losses + pushes), 3),
           "lose_rate": round(losses / max(1, wins + losses + pushes), 3),
           "push_rate": round(pushes / max(1, wins + losses + pushes), 3),
           "bust_rate": round(busts / n, 3), "busted": t.bankroll < BET,
           "bankroll": round(t.bankroll, 1),
           "drawdown": round(min(1.0, t.drawdown), 3),
           "tilt": {"hit16_after_loss": round(sum(hit16_after_loss) / len(hit16_after_loss), 3)
                    if hit16_after_loss else None,
                    "hit16_after_win": round(sum(hit16_after_win) / len(hit16_after_win), 3)
                    if hit16_after_win else None,
                    "n": [len(hit16_after_loss), len(hit16_after_win)]},
           "trace_tail": traces[-4:], "trace_n": len(traces)}
    if use_count and not residual:
        # 分桶策略表：钉"计数维度学出了依赖计数的差异"（机制，不是性能）。
        res["policy_by_bucket"] = {
            f"{pv}v{up}": {str(cb): ("要" if b._q((pv, up, cb), 0)
                                     > b._q((pv, up, cb), 1) else "停")
                           for cb in (-1, 0, 1)}
            for pv, up in ((16, 10), (12, 6), (13, 2), (20, 10))}
    if residual and use_count:
        used = sum(1 for (pv, up, cb, _a), cell in flips.items()
                   if cb != 0 and cell[1] >= FLIP_K)
        res["residual"] = {"cells": len(flips), "usable": used,
                           "k": FLIP_K, "margin": FLIP_MARGIN}
    k.kv_set("cards.last", __import__("json").dumps(
        {x: res[x] for x in ("hands", "win_rate", "bankroll", "drawdown")},
        ensure_ascii=False))
    k._journal("cards_run", "kv", None,
               after={"hands": hands, "win_rate": res["win_rate"],
                      "bankroll": res["bankroll"]})
    try:                                    # 复用同一个解释器（机器母语→人话）
        from . import explain
        if traces:
            explain.remember(k, {"kind": "cards", "q": traces[-1].get("q") or {},
                                 "chose": traces[-1].get("chose"),
                                 "actions": ["要", "停"], "td": None})
    except Exception:
        pass
    return res


def baseline(k, hands: int = 200, seed: int = 7, policy: str = "fixed") -> dict:
    """对照臂：fixed=17 点停（庄家策略）；random=随机。"""
    t = Table(seed)
    rng = random.Random(seed + 1)
    wins = 0
    for _ in range(max(1, hands)):
        p, d = t.deal()
        while _value(p)[0] < (17 if policy == "fixed" else 12):
            t.hit(p)
            if _value(p)[0] > 21:
                break
        if policy == "random":
            while _value(p)[0] <= 21 and rng.random() < 0.5:
                t.hit(p)
                if _value(p)[0] > 21:
                    break
        if _value(p)[0] <= 21:
            t.dealer_play(d)
        wins += t.settle(p, d) == "win"
    return {"policy": policy, "win_rate": round(wins / max(1, hands), 3),
            "bankroll": round(t.bankroll, 1)}
