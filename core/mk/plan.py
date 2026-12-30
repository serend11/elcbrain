"""前向模型 + n 步预演 —— 把"只会想一步"补成"能想 k 步"。

为什么需要（2026-11-25 诊断）：
`arcade.py` / `cards.py` 的价值更新都是**一步 bootstrap**：
    Q(s,a) ← r + γ·max Q(s',·)
它只能把价值往回传一格。想把"两步之后才拿到的奖励"算进当前决定，只有两条路：
  ① 多经历几次（TD 的笨办法，样本效率是 O(深度)）；
  ② **有一个可查询的模型**，在脑子里把 k 步走完再决定（Dyna, Sutton 1990；
     预演建在记忆上，Schacter & Buckner 2007）。

与 `worldmodel.py` 的分工（重要）：
  worldmodel 预言"接下来会发生什么"——**没有动作维度**，所以它无法分支，
  在结构上做不了 ToT（诊断脚本 `bench/diag_multistep.py` 的 H3）。
  本模块是**动作条件化**的：给定 (状态, 动作) 才给后继与回报。
  这才是预演/规划能成立的前提。

模型形态：**计数式的经验模型**（零参数、可审计）
  T[(s,a)][s'] = 次数      → 经验分布（拉普拉斯平滑在查询时做）
  R[(s,a)] = 回报和的均值
  没见过的 (s,a) 一律"不知道"——**不猜**，回落到 Q（诚实边界）。

两个使用面：
  `q_backup(...)`  单个 (s,a) 的 k 步价值（Dyna 的 backup 用它）
  `tot(...)`       树式预演：逐层展开，返回最佳**动作序列**与每支的分数
                   （ToT / 分支预演的最小可算版）
"""
from __future__ import annotations

from collections import defaultdict

DEFAULT_GAMMA = 0.95


class Model:
    """动作条件化的经验模型：只记发生过的事，不外推。"""

    def __init__(self, gamma: float = DEFAULT_GAMMA):
        self.gamma = gamma
        self.T: dict[tuple, dict] = defaultdict(lambda: defaultdict(int))
        self.R: dict[tuple, list] = {}          # (s,a) -> [sum, n]
        self.terminal: set = set()

    # ---------- 学习 ----------
    def observe(self, s, a, s2, r: float, terminal: bool = False) -> None:
        self.T[(s, a)][s2] += 1
        cell = self.R.setdefault((s, a), [0.0, 0])
        cell[0] += float(r)
        cell[1] += 1
        if terminal:
            self.terminal.add(s2)

    def known(self, s, a) -> bool:
        return (s, a) in self.T

    def states(self) -> set:
        out = set(self.terminal)
        for (s, a), d in self.T.items():
            out.add(s)
            out.update(d)
        return out

    # ---------- 查询 ----------
    def nexts(self, s, a, top: int = 4, alpha: float = 1e-3) -> list[tuple]:
        """经验后继分布（带极小平滑，避免 0 概率把一支整支抹掉）。"""
        d = self.T.get((s, a))
        if not d:
            return []
        items = sorted(d.items(), key=lambda kv: -kv[1])[:top]
        tot = sum(n for _, n in items)
        return [(s2, n / tot) for s2, n in items]

    def mean_r(self, s, a) -> float:
        cell = self.R.get((s, a))
        return cell[0] / cell[1] if cell and cell[1] else 0.0

    def transitions(self) -> int:
        return sum(sum(d.values()) for d in self.T.values())


def _act_space(model: Model, s, actions=None) -> list:
    """某状态下的动作集：显式给了就用；否则用模型里见过的。"""
    if actions is not None:
        return list(actions)
    return sorted({a for (ss, a) in model.T if ss == s})



def _style(Q: dict) -> str:
    """Q 的键风格：'arrow'（"s->a"，交易世界）或 'tuple'（(s,a)，老接口）。

    空 Q 默认 **tuple**（历史口径：arcade/goalspace 从空 Q 起步，用元组键）；
    交易世界显式传 style="arrow"——它自己的 Q 是字符串键，不能靠猜。
    """
    for kk in Q:
        if isinstance(kk, str) and "->" in kk:
            return "arrow"
        if isinstance(kk, tuple) and len(kk) == 2:
            return "tuple"
    return "tuple"


def _q_get(Q: dict, s, a) -> float:
    if (s, a) in Q:
        return float(Q[(s, a)])
    return float(Q.get(f"{s}->{a}", 0.0))


def _q_set(Q: dict, s, a, v: float, style: str | None = None) -> None:
    st = style or _style(Q)
    if st == "arrow":
        Q[f"{s}->{a}"] = round(v, 4)
    else:
        Q[(s, a)] = round(v, 4)


def q_value(Q: dict, model: Model, s, a, depth: int = 1,
            actions=None, gamma: float | None = None) -> float:
    """(s,a) 的 depth 步价值。depth=1 即普通一步 bootstrap。

    叶子用 Q（已有的价值估计）**或**模型最后一跳的即时回报；
    模型不知道的 (s,a) 直接回落到 Q——不编造模型没有的经验。
    """
    g = model.gamma if gamma is None else gamma
    if depth <= 0 or not model.known(s, a):
        return _q_get(Q, s, a)
    r = model.mean_r(s, a)
    if s in model.terminal:
        return r
    tot = 0.0
    for s2, p in model.nexts(s, a):
        if s2 in model.terminal:
            tot += p * r
            continue
        nxt = _state_value(Q, model, s2, depth - 1, actions, g)
        tot += p * (r + g * nxt)
    return tot


def _state_value(Q: dict, model: Model, s, depth: int, actions=None,
                 gamma: float = DEFAULT_GAMMA) -> float:
    acts = _act_space(model, s, actions)
    if not acts:
        return 0.0
    return max(q_value(Q, model, s, a, depth, actions, gamma) for a in acts)


def backup(Q: dict, model: Model, s, a, s2, r: float, done: bool,
           depth: int = 2, actions=None, gamma: float = DEFAULT_GAMMA,
           lr: float = 0.5, record: bool = True,
           style: str | None = None) -> float:
    """Dyna 式 k 步 backup：用模型把 s2 之后的路也走完，再回写 (s,a)。

    与 TD(0) 的差别：TD(0) 的 target 只到 s2 的 max Q（s2 没学过就是 0），
    这里到 s2 之后的 k−1 步——**同一次环境交互，价值能往前多传 k−1 格**。
    record=False 用于离线 replay（dyna）：巩固不该被算成新经验，
    否则"两臂环境交互次数相同"这种对照就失真了。
    """
    if record:
        model.observe(s, a, s2, r, terminal=done)
    if done:
        target = r
    else:
        target = r + gamma * _state_value(Q, model, s2, depth - 1, actions, gamma)
    st = style or _style(Q)
    old = _q_get(Q, s, a)
    _q_set(Q, s, a, old + lr * (target - old), st)
    return _q_get(Q, s, a)


def dyna(Q: dict, model: Model, steps: int = 5, actions=None,
         gamma: float = DEFAULT_GAMMA, depth: int = 2,
         rng=None, lr: float = 0.5, style: str | None = None) -> int:
    """离线巩固：随机抽已见过的 (s,a)，用模型做 depth 步 backup。

    steps=0 时什么都不做——**负对照**靠它（同样的数据，不规划）。
    返回实际做了几次 backup。
    """
    if steps <= 0 or not model.T:
        return 0
    import random
    rng = rng or random.Random(0)
    keys = list(model.T)
    n = 0
    for _ in range(steps):
        s, a = keys[rng.randrange(len(keys))]
        s2, _p = model.nexts(s, a)[0]
        r = model.mean_r(s, a)
        backup(Q, model, s, a, s2, r, done=(s2 in model.terminal),
               depth=depth, actions=actions, gamma=gamma, lr=lr,
               record=False, style=style)
        n += 1
    return n


def tot(Q: dict, model: Model, s0, depth: int = 2, actions=None,
        breadth: int = 2, gamma: float = DEFAULT_GAMMA) -> dict:
    """树式预演（ToT 的最小可算版）：展开动作序列，按模型价值排序。

    返回 {"best": [a1,a2,...], "value": float, "branches": [{seq, value, known}]}
    `known=False` 的分支是模型没见过的——**列出来但不当作依据**。
    """
    branches: list[dict] = []

    def expand(s, seq, d, acc):
        acts = _act_space(model, s, actions)
        if d <= 0 or not acts:
            if seq:                     # 根本身无路可走 → 没有分支，不是"0 分支"
                branches.append({"seq": list(seq), "value": round(acc, 4),
                                 "known": True})
            return
        disc = gamma ** len(seq)          # 与 q_value 的累加口径一致
        for a in acts:
            if not model.known(s, a):
                branches.append({"seq": list(seq) + [a],
                                 "value": round(acc + disc * _q_get(Q, s, a), 4),
                                 "known": False})
                continue
            r = model.mean_r(s, a)
            for s2, _p in model.nexts(s, a)[:breadth]:
                if s2 in model.terminal:
                    branches.append({"seq": list(seq) + [a],
                                     "value": round(acc + disc * r, 4),
                                     "known": True})
                else:
                    expand(s2, list(seq) + [a], d - 1, acc + disc * r)

    expand(s0, [], depth, 0.0)
    known = [b for b in branches if b["known"]]
    best = max(known or branches, key=lambda b: b["value"], default=None)
    return {"best": (best or {}).get("seq", []),
            "value": (best or {}).get("value", 0.0),
            "branches": sorted(branches, key=lambda b: -b["value"])[:8],
            "model_transitions": model.transitions()}


# ---------- 持久化（第 4 批 / D-10）----------
# 为什么要落盘：模型是"他的经验"，不是一次游戏的临时变量。换世界后
# 交易世界的模型必须还在（方案 5.1 第三件套），所以按世界分区存 kv。
# 有界：只留出现次数最多的 800 个 (s,a)——经验模型的价值在常用的边，
# 不常用的丢了也不影响决策（而且 kv 不该无限膨胀）。
MAX_EDGES = 800


def dump(model: "Model") -> dict:
    """模型 → 可 JSON 的字典（有界）。"""
    edges = sorted(model.T.items(), key=lambda kv: -sum(kv[1].values()))
    edges = edges[:MAX_EDGES]
    t_out = []
    for (s, a), d in edges:
        for s2, n in sorted(d.items(), key=lambda kv: -kv[1])[:6]:
            t_out.append([list(s) if isinstance(s, tuple) else s, a,
                          list(s2) if isinstance(s2, tuple) else s2, int(n)])
    r_out = []
    for (s, a), cell in model.R.items():
        key = (s, a)
        if not any((e[0], e[1]) == (key[0], key[1]) for e in t_out):
            continue
        r_out.append([list(s) if isinstance(s, tuple) else s, a,
                      round(float(cell[0]), 4), int(cell[1])])
    return {"gamma": model.gamma, "T": t_out, "R": r_out,
            "terminal": [list(x) if isinstance(x, tuple) else x
                         for x in list(model.terminal)[:200]]}


def load(data: dict) -> "Model":
    """字典 → 模型（坏数据跳过，不炸）。"""
    m = Model(gamma=float((data or {}).get("gamma") or DEFAULT_GAMMA))
    for row in (data or {}).get("T") or []:
        try:
            s, a, s2, n = row
            m.T[(s, a)][s2] += int(n)
        except (TypeError, ValueError):
            continue
    for row in (data or {}).get("R") or []:
        try:
            s, a, total, n = row
            m.R[(s, a)] = [float(total), int(n)]
        except (TypeError, ValueError):
            continue
    for x in (data or {}).get("terminal") or []:
        m.terminal.add(x)
    return m


def _key(k, name: str, world: str | None = None) -> str:
    from . import world as _w
    wid = world or _w.current_id(k)
    return f"plan.model.{wid}.{name}"


def save(k, model: "Model", name: str = "main", world: str | None = None) -> int:
    """落盘（按世界分区）。返回写入的边数；失败返回 -1。"""
    import json
    try:
        data = dump(model)
        k.kv_set(_key(k, name, world), json.dumps(data, ensure_ascii=False))
        return len(data["T"])
    except Exception:
        return -1


def load_kv(k, name: str = "main", world: str | None = None) -> "Model | None":
    """读回（按世界分区）。没有/坏了 → None。"""
    import json
    try:
        raw = k.kv_get(_key(k, name, world))
        if not raw:
            return None
        return load(json.loads(raw))
    except Exception:
        return None
