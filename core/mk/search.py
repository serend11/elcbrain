"""通用搜索层（A 流，2026-11-30）—— 纯函数、确定性、带节点预算、无 I/O。

这一层只放**算法**，不认识任何游戏名词：世界侧把规则/启发式（棋型、雷数
约束、距离）作为参数传进来，这里只负责"怎么搜"。所有函数都不修改输入
state（`apply` 必须返回新 state）；状态/动作若是容器，调用方保证可哈希。

返回值约定（第一版最容易含糊的地方，逐条写死）：
  · `bfs` / `astar` → **路径**（list，含起点与终点）；无解/超预算 → None。
  · `minimax` / `mcts` → **一个动作**（dict 里的 "action"）；无动作/超预算 → None。
  · `solve_constraint` → 一组**完整赋值**（dict）；无解/超预算 → None。

节点预算：`max_nodes` 统计"展开/评估过的状态数"，超限就安全返回 None，
不抛给调用方；确定性：不依赖随机（MCTS 的随机流只由 `seed` 决定）。
"""
from __future__ import annotations

import heapq
import math
import random
from collections import deque

DEFAULT_MAX_NODES = 20000


class _BudgetExceeded(Exception):
    """内部信号：节点预算耗尽（只在模块内捕获）。"""


# ── BFS ────────────────────────────────────────────────────
def bfs(start, neighbors, goal, *, max_nodes: int = DEFAULT_MAX_NODES):
    """广度优先，返回**最短路路径** `[start, ..., goal]`。

    neighbors(state) -> 可迭代的相邻状态；goal(state) -> bool。
    无解、或展开/访问的状态数超过 max_nodes → None。状态必须可哈希。
    """
    if int(max_nodes) <= 0:
        return None
    if goal(start):
        return [start]
    parent = {start: None}
    q = deque([start])
    visited = 0
    while q:
        s = q.popleft()
        visited += 1
        if visited > int(max_nodes):
            return None
        for t in neighbors(s):
            if t in parent:
                continue
            parent[t] = s
            if goal(t):
                path = [t]
                cur = s
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            q.append(t)
    return None


# ── A* ─────────────────────────────────────────────────────
def astar(start, neighbors, goal, heuristic, *, max_nodes: int = DEFAULT_MAX_NODES):
    """A*（每条边代价 1），返回**最优路径** `[start, ..., goal]`。

    heuristic(state) -> 到目标的代价估计（admissible 时最优）。
    无解或展开数超过 max_nodes → None。状态必须可哈希。
    """
    if int(max_nodes) <= 0:
        return None
    if goal(start):
        return [start]
    counter = 0
    g = {start: 0}
    parent = {start: None}
    open_heap = [(float(heuristic(start)), counter, start)]
    closed = set()
    expanded = 0
    while open_heap:
        _f, _n, s = heapq.heappop(open_heap)
        if s in closed:
            continue
        closed.add(s)
        expanded += 1
        if expanded > int(max_nodes):
            return None
        if goal(s):
            path = []
            cur = s
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path
        for t in neighbors(s):
            if t in closed:
                continue
            ng = g[s] + 1
            if ng < g.get(t, float("inf")):
                g[t] = ng
                parent[t] = s
                counter += 1
                heapq.heappush(open_heap, (ng + float(heuristic(t)), counter, t))
    return None


# ── minimax / alpha-beta ───────────────────────────────────
def minimax(state, actions, apply, evaluate, depth, *,
            alpha_beta: bool = True, max_nodes: int = DEFAULT_MAX_NODES):
    """固定视角 minimax，返回**最优动作**。

    视角：`evaluate(state) -> float` 永远从**根玩家**视角打分；根层取最大、
    下一层取最小、再下一层取最大……（不随节点翻转符号）。
    `actions(state)` → 该节点的动作序列；`apply(state, action)` → **新** state，
    不得原地修改入参。

    返回 {"action", "value", "nodes", "depth"}；根节点无动作、depth<=0 或
    节点预算耗尽 → None。同一价值取**先出现**的动作（确定性）。
    """
    if depth is None or int(depth) <= 0 or int(max_nodes) <= 0:
        return None
    depth = int(depth)
    root_actions = list(actions(state) or [])
    if not root_actions:
        return None

    nodes = 0

    def rec(s, d, alpha, beta, maximizing):
        nonlocal nodes
        nodes += 1
        if nodes > int(max_nodes):
            raise _BudgetExceeded
        acts = list(actions(s) or [])
        if d <= 0 or not acts:
            return float(evaluate(s))
        if maximizing:
            best = float("-inf")
            for a in acts:
                v = rec(apply(s, a), d - 1, alpha, beta, False)
                if v > best:
                    best = v
                if alpha_beta:
                    if best > alpha:
                        alpha = best
                    if beta <= alpha:
                        break
            return best
        best = float("inf")
        for a in acts:
            v = rec(apply(s, a), d - 1, alpha, beta, True)
            if v < best:
                best = v
            if alpha_beta:
                if best < beta:
                    beta = best
                if beta <= alpha:
                    break
        return best

    try:
        best_action = None
        best_value = float("-inf")
        alpha = float("-inf")
        for a in root_actions:
            v = rec(apply(state, a), depth - 1, alpha, float("inf"), False)
            if v > best_value:
                best_value = v
                best_action = a
            if alpha_beta and best_value > alpha:
                alpha = best_value
        return {"action": best_action, "value": float(best_value),
                "nodes": nodes, "depth": depth}
    except _BudgetExceeded:
        return None


# ── MCTS（UCT，单树）───────────────────────────────────────
class _Node:
    __slots__ = ("state", "parent", "action", "children",
                 "untried", "visits", "value", "depth")

    def __init__(self, state, parent, action, depth):
        self.state = state
        self.parent = parent
        self.action = action
        self.children = []
        self.untried = []
        self.visits = 0
        self.value = 0.0
        self.depth = depth


def _uct_select(node, c):
    log_n = math.log(max(1, node.visits))
    maximize = node.depth % 2 == 0
    best, best_score = None, None
    for ch in node.children:
        q = ch.value / ch.visits if ch.visits else 0.0
        expl = 1e9 if not ch.visits else c * math.sqrt(log_n / ch.visits)
        score = (q if maximize else -q) + expl
        if best_score is None or score > best_score:
            best_score, best = score, ch
    return best


def mcts(state, actions, apply, is_terminal, evaluate, *,
         iterations: int = 1000, c: float = 1.414, seed: int = 0):
    """Monte Carlo 树搜索（UCT），返回**根层最优动作**。

    `evaluate(state) -> float` 从根玩家视角打分（与 minimax 同约定）；
    `is_terminal(state) -> bool` 判断终局（终局不再展开）。
    本版的 rollout 用"叶节点直接 evaluate"（没有领域策略可模拟），
    因此它更像"带 UCT 的迭代最佳优先"——但选择/回溯规则是标准 UCT。

    返回 {"action", "value", "iterations", "nodes"}；根无动作/根即终局/
    iterations<=0 → None。随机顺序只由 seed 决定（同 seed 同结果）。
    """
    if iterations is None or int(iterations) <= 0:
        return None
    root_actions = list(actions(state) or [])
    if not root_actions or is_terminal(state):
        return None
    rng = random.Random(seed)
    root = _Node(state, None, None, 0)
    root.untried = root_actions[:]
    rng.shuffle(root.untried)
    nodes = 1
    for _ in range(int(iterations)):
        node = root
        while not node.untried and node.children:
            node = _uct_select(node, c)
        if node.untried:
            action = node.untried.pop()
            child_state = apply(node.state, action)
            child = _Node(child_state, node, action, node.depth + 1)
            if not is_terminal(child_state):
                acts = list(actions(child_state) or [])
                rng.shuffle(acts)
                child.untried = acts
            node.children.append(child)
            node = child
            nodes += 1
        value = float(evaluate(node.state))
        cur = node
        while cur is not None:
            cur.visits += 1
            cur.value += value
            cur = cur.parent
    if not root.children:
        return None
    best = max(root.children,
               key=lambda ch: (ch.visits,
                               ch.value / ch.visits if ch.visits else float("-inf")))
    mean = best.value / best.visits if best.visits else float(evaluate(best.state))
    return {"action": best.action, "value": float(mean),
            "iterations": int(iterations), "nodes": nodes}


# ── 约束求解（回溯）────────────────────────────────────────
def solve_constraint(variables, domains, constraints, *,
                     max_nodes: int = DEFAULT_MAX_NODES):
    """回溯求解 CSP，返回**一组完整赋值** `{var: value}`（顺序按 variables）。

    domains[var] → 该变量的值序列（不会被修改）；
    constraints → 单个 callable(partial_assign)->bool，或它们的序列。
    约束收到**当前部分赋值**，必须在"仍可能扩展成解"时返回 True
    （因此不要假设未赋值变量一定存在）。

    无解、或搜索节点数超过 max_nodes → None。按 variables 声明顺序赋值，
    值域按给定顺序尝试（确定性）。
    """
    if int(max_nodes) <= 0:
        return None
    vars_ = list(variables)
    doms = {v: list(domains.get(v, ())) for v in vars_}
    cons = list(constraints) if not callable(constraints) else [constraints]
    assignment = {}
    nodes = 0

    def consistent(a):
        for c in cons:
            if not c(a):
                return False
        return True

    def rec(i):
        nonlocal nodes
        nodes += 1
        if nodes > int(max_nodes):
            raise _BudgetExceeded
        if i == len(vars_):
            return consistent(assignment)
        var = vars_[i]
        for val in doms[var]:
            assignment[var] = val
            if consistent(assignment) and rec(i + 1):
                return True
            del assignment[var]
        return False

    try:
        if rec(0):
            return dict(assignment)
        return None
    except _BudgetExceeded:
        return None
