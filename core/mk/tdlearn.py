"""值学习（算法层，2026-11-26）—— 域无关的表格 Q 学习。

方案 2.2 的分层判据：**算法层换世界零改动**。所以这个文件里
不许出现任何具体动作名/参数名/世界名词——动作集与参数集由调用方（世界）
作为参数传进来，这里只认 (state, action) 字符串键与浮点奖励。

四个算法：
    learn(q, s, a, r)           单步 Q 更新（TD(0) 的常数步长版）
    learn_params(pq, used, r)   参数 Q 同步更新（used 是 {键: 值}，键由世界给）
    decide(...)                 ε-greedy 选择（含**乐观初值**，B-4 修正版）
    pick_param(...)             参数自选（ε-greedy + 微小随机打破并列）

为什么乐观初值（B-4）：未访问动作按 0 参与 max 时，"从没学过"会被当成
"学到了 0"——而踩过坑的动作是负分，于是系统永远偏爱没学过的动作、
永远不纠错（add/limit_close/cancel_all 三动作曾在交易世界结构性劫持）。
给未访问动作一个略高于 0 的初值，让"没试过"表现为"值得一试"而不是"最优"。
"""
from __future__ import annotations

import random

OPTIMISTIC_INIT = 0.05     # 未访问动作的乐观初值（见 B-4）


def q_get(q: dict, s: str, a: str, default: float = 0.0) -> float:
    return float(q.get(f"{s}->{a}", default))


def q_set(q: dict, s: str, a: str, v: float) -> None:
    q[f"{s}->{a}"] = round(v, 4)


def learn(q: dict, s: str, a: str, reward: float, lr: float = 0.3,
          *, next_max: float | None = None, gamma: float = 0.9) -> None:
    """单步更新：Q ← Q + lr·(target − Q)。

    2026-11-27（B4）：加 bootstrap。`next_max=None` 时 target = reward，
    **逐位等于旧更新**（trading 的 9 处调用不受影响）；世界给了下一状态
    的最大值时才做 Q 学习（target = r + γ·maxQ）。
    终止步必须由调用方传 next_max=None（或 0.0 之外显式 0）——不 bootstrap。
    """
    old = q_get(q, s, a)
    target = reward + (gamma * float(next_max) if next_max is not None else 0.0)
    q_set(q, s, a, old + lr * (target - old))


def learn_params(param_q: dict, used: dict, reward: float, lr: float = 0.2) -> None:
    """参数 Q：对**这一组用过的参数键**同步更新（键格式由世界决定）。"""
    for key, val in used.items():
        if val is None:
            continue
        old = float(param_q.get(key, 0.0))
        param_q[key] = round(old + lr * (reward - old), 4)


def decide(state_key: str, pos: int, q: dict, *, flat_acts: list[str],
           pos_acts: list[str], eps: float = 0.25,
           rng: random.Random | None = None) -> str:
    """ε-greedy：以 ε 探索，否则取最大估值（未访问动作按乐观初值参与）。"""
    rng = rng or random.Random()
    acts = pos_acts if pos != 0 else flat_acts
    if not acts:
        raise ValueError("动作集不能为空：动作是世界给的，必须显式传入")
    if rng.random() < eps:
        return rng.choice(acts)
    return max(acts, key=lambda a: float(q.get(f"{state_key}->{a}",
                                               OPTIMISTIC_INIT)))


def pick_param(state: str, param_q: dict, name: str, values: list,
               rng: random.Random, eps: float = 0.3):
    """参数自选：以 ε 随机试，否则取估值最高（并列时按极小噪声打破）。

    未访问的参数值同样按乐观初值参与——否则冷启动时参数永远是"第一个值"。
    """
    if not values:
        raise ValueError("参数取值集不能为空")
    if rng.random() < eps:
        return rng.choice(values)
    key_vals = [f"{state}|{name}|{v}" for v in values]
    best = max(key_vals,
               key=lambda kv: float(param_q.get(kv, OPTIMISTIC_INIT))
               + rng.uniform(0, 0.005))
    pick = best.split(f"{state}|{name}|", 1)[1]
    for v in values:
        if str(v) == pick:
            return v
    return rng.choice(values)
