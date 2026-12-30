"""微环境「可输世界」—— 给它一个能真正打脸的小世界。

系统长期不action、不被action，settle 标签恒为 0：没有后果就没有学习。
这里补一个零依赖 5x5 网格：输赢**不另建账本**，登记/裁决仍走
`mk.predict` 的 register/settle——和外部预测同一条消费链。

三段：
  Grid  纯确定性环境（食物 / 陷阱 / 步数上限）
  Brain 表格 TD(0) + ε-greedy（q: dict[(state,action)] -> float）
  play  跑若干局、登记→裁决、实测随机基线、把快车道参数导出到 kv

参数导出（快车道→慢车道）：赢则略降学习率/探索，输则略升；
写 `arcade.lr` / `arcade.explore`，下一轮 play 直接读回——输出的是参数，不是数据。
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

from . import predict

SIZE = 5
ACTIONS = ("上", "下", "左", "右")
START = (0, 0)
FOOD = (4, 4)
HAZARDS = frozenset({(1, 3), (3, 1)})
STEP_LIMIT = 30
HORIZON = 12

_DELTA = {"上": (-1, 0), "下": (1, 0), "左": (0, -1), "右": (0, 1)}


class Grid:
    """确定性 5x5：越界原地、食物 +1 终局、陷阱 -1 终局、其余每步 -0.01。"""

    start = START
    food = FOOD
    hazards = HAZARDS

    def __init__(self):
        self._t = 0

    def reset(self) -> tuple:
        self._t = 0
        return self.start

    def step(self, s, a):
        r, c = int(s[0]), int(s[1])
        if isinstance(a, str):
            if a not in _DELTA:
                raise ValueError(f"未知动作：{a!r}")
            dr, dc = _DELTA[a]
        else:
            dr, dc = _DELTA[ACTIONS[int(a) % len(ACTIONS)]]
        # 越界 = 原地：一步挪不出去，不是撞墙受伤
        r = max(0, min(SIZE - 1, r + dr))
        c = max(0, min(SIZE - 1, c + dc))
        self._t += 1
        s2 = (r, c)
        if s2 == self.food:
            return s2, 1.0, True, "food"
        if s2 in self.hazards:
            return s2, -1.0, True, "hazard"
        if self._t >= STEP_LIMIT:
            return s2, 0.0, True, "timeout"
        return s2, -0.01, False, None


class Brain:
    """表格 TD(0)（Q-learning 备份）+ ε-greedy。纯 python，无外部依赖。"""

    def __init__(self, lr=0.25, gamma=0.95, eps=0.30, seed=7):
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.rng = random.Random(seed)
        self.q: dict = {}

    def _q(self, s, a) -> float:
        return self.q.get((tuple(s), int(a)), 0.0)

    def act(self, s, explore: bool = True) -> int:
        if explore and self.rng.random() < self.eps:
            return self.rng.randrange(len(ACTIONS))
        vals = [self._q(s, a) for a in range(len(ACTIONS))]
        return max(range(len(vals)), key=lambda i: vals[i])

    def learn(self, s, a, r, s2, done: bool) -> float:
        key = (tuple(s), int(a))
        old = self.q.get(key, 0.0)
        target = float(r) if done else float(r) + self.gamma * max(
            self._q(s2, b) for b in range(len(ACTIONS)))
        td = target - old
        self.q[key] = old + self.lr * td
        return td


def _kv_float(k, key: str, default: float) -> float:
    try:
        return float(k.kv_get(key, default))
    except (TypeError, ValueError):
        return default


def _episode(env: Grid, policy, horizon: int):
    """跑一局，返回 (success, pains)。policy(s, step) -> action index。"""
    s = env.reset()
    pains = 0
    for t in range(horizon):
        a = policy(s, t)
        s2, r, done, kind = env.step(s, a)
        if kind == "hazard":
            pains += 1
        s = s2
        if done:
            return kind == "food", pains
    return False, pains


def _random_rate(episodes: int, horizon: int, seed: int) -> float:
    rng = random.Random(seed)
    env = Grid()
    wins = 0
    for _ in range(episodes):
        ok, _p = _episode(env, lambda s, t: rng.randrange(len(ACTIONS)), horizon)
        wins += ok
    return wins / episodes if episodes else 0.0


def _adjust(x: float, high: bool, lo: float, hi: float) -> float:
    y = x * 0.9 if high else x * 1.1
    return round(min(hi, max(lo, y)), 4)


def play(k, episodes: int = 300, seed: int = 7, register: bool = True,
         plan_depth: int = 0, plan_steps: int = 0) -> dict:
    """训练 + 登记/裁决 + 实测随机基线 + 参数导出。

    plan_depth/plan_steps（2026-11-25 新增，默认 0 = 行为与旧版逐位一致）：
      >0 时给这局配一个**动作条件化经验模型**（mk.plan.Model），
      每个真实步之后做 plan_steps 次 Dyna 离线巩固（depth=plan_depth）。
      判据：同样的环境交互次数，规划臂的"到精通所需局数"更少
      （Sutton 1990 Dyna-Q；预演建在记忆上，Schacter & Buckner 2007）。
    """
    lr = _kv_float(k, "arcade.lr", 0.25)
    eps0 = _kv_float(k, "arcade.explore", 0.30)
    brain = Brain(lr=lr, gamma=0.95, eps=eps0, seed=seed)
    env = Grid()
    horizon = HORIZON
    wins = 0
    pains = 0
    lessons: dict[str, dict] = {}
    span = max(1, episodes - 1)
    model = None
    if plan_depth > 0 and plan_steps > 0:
        from . import plan as _plan
        model = _plan.Model(gamma=0.95)
    _acts = list(range(len(ACTIONS)))

    # 到精通计数：滚动 20 局胜率首次 ≥0.9 的局号（规划臂的核心对照指标）
    first_master = None
    win_ring: list[int] = []

    for ep in range(episodes):
        brain.eps = eps0 + (0.05 - eps0) * (ep / span)
        s = env.reset()
        pid = None
        if register:
            hz = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(
                timespec="seconds")
            pid = predict.register(
                k, claim=f"本局 {horizon} 步内能到食物", horizon=hz,
                falsifier=f"{horizon} 步内未到食物")["id"]

        ok = False
        for t in range(horizon):
            q_snapshot = {str(i): round(brain._q(s, i), 4) for i in range(4)}
            a = brain.act(s, explore=True)
            # 每个动作会走到哪个格子（解释器用来指认"没走那边是因为踩过"）
            next_of = {}
            for i, name in enumerate(ACTIONS):
                dr, dc = _DELTA[name]
                next_of[str(i)] = [max(0, min(SIZE - 1, s[0] + dr)),
                                   max(0, min(SIZE - 1, s[1] + dc))]
            s2, r, done, kind = env.step(s, a)
            td = brain.learn(s, a, r, s2, done)
            if model is not None:
                model.observe(tuple(s), int(a), tuple(s2), r, terminal=done)
                _plan.dyna(brain.q, model, steps=plan_steps,
                           depth=plan_depth, actions=_acts,
                           gamma=0.95, lr=brain.lr, rng=brain.rng)
            if kind == "food":
                ok = True
            elif kind == "hazard":
                pains += 1
            if kind in ("food", "hazard"):
                # 教训台账：格子 → {pain/food, 次数, 最近局号}
                key = f"{s2[0]},{s2[1]}"
                rec = lessons.setdefault(key, {"pain": 0, "food": 0, "last_ep": 0})
                rec["pain" if kind == "hazard" else "food"] += 1
                rec["last_ep"] = ep + 1
            last_rec = {"kind": "game", "episode": ep + 1, "step": t + 1,
                        "state": list(s), "q": q_snapshot, "chose": ACTIONS[a],
                        "actions": list(ACTIONS), "next": list(s2),
                        "next_of": next_of, "gain": round(r, 3),
                        "td": round(td, 4) if "td" in dir() else None,
                        "ep_kind": kind}
            s = s2
            if done:
                break

        if register:
            predict.settle(k, pid, "hit" if ok else "miss")
        wins += ok
        win_ring.append(1 if ok else 0)
        if first_master is None and len(win_ring) >= 20 \
                and sum(win_ring[-20:]) / 20 >= 0.9:
            first_master = ep + 1

    n = max(1, episodes)
    win_rate = wins / n
    p0 = _random_rate(episodes, horizon, seed + 1000)
    sigma = (p0 * (1.0 - p0) / n) ** 0.5
    beats = win_rate >= p0 + 3.0 * sigma

    # 快车道→慢车道：只导出参数，不搬运样本
    new_lr = _adjust(lr, beats, 0.05, 0.6)
    new_eps = _adjust(eps0, beats, 0.02, 0.5)
    k.kv_set("arcade.lr", str(new_lr))
    k.kv_set("arcade.explore", str(new_eps))

    k.kv_set("arcade.lessons", __import__("json").dumps(lessons, ensure_ascii=False))
    if "last_rec" in dir() or "last_rec" in locals():
        try:
            from . import explain
            explain.remember(k, last_rec)
        except Exception:
            pass
    k.kv_set("arcade.last", __import__("json").dumps(
        {"episodes": episodes, "win_rate": round(win_rate, 4),
         "pains": pains, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        ensure_ascii=False))
    k._journal("arcade_run", "kv", None,
               after={"episodes": episodes, "win_rate": round(win_rate, 4)})

    return {"episodes": episodes,
            "win_rate": win_rate,
            "late_win_rate": (round(sum(win_ring[-50:]) / max(1, len(win_ring[-50:])), 4)
                              if win_ring else None),
            "random_baseline": p0,
            "sigma": sigma,
            "beats_random": bool(beats),
            "pains": pains,
            "first_master": first_master,
            "plan": ({"depth": plan_depth, "steps": plan_steps,
                      "model_transitions": model.transitions()}
                     if model is not None else None),
            "params": {"lr": lr, "gamma": 0.95, "eps": eps0},
            "exported": {"arcade.lr": new_lr, "arcade.explore": new_eps}}
