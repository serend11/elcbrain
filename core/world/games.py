"""11 个最小世界（9 训练 + 2 留出）。全部确定性、状态可数、动作离散。

留出设计：
- holdout_layout: GridGoal7（同样动力学、新尺寸与新布局）——测布局泛化；
- holdout_dynamics: SlidePuzzle3（同实体类型、新动力学）——测组合泛化。

P1j 动作语义：每个动作由环境声明 (效果, 选择器)。动作 id 不进入 W 的语义通路，
因此 slide（swap × attr_any）是训练中未见过的**组合**，但两个成分都见过：
- SwapWorld = swap × coord（训练）；
- AttrSwitch = toggle × attr_any（训练）。
"""
from __future__ import annotations

import random
from collections import deque

from .schema import (DIRS, EFFECT_ID, MAX_ENT, SELECTOR_ID, TYPE_ID, canon,
                     ent)

FREE = 0


def _slot_of(entities, pred):
    """实体在规范槽位中的下标；找不到返回 MAX_ENT（none）。"""
    for i, e in enumerate(canon(entities)):
        if pred(e):
            return i
    return MAX_ENT


def _goal_slot(entities):
    return _slot_of(entities, lambda e: e[0] == TYPE_ID["goal"])


class Game:
    name = "base"
    size = 5
    max_steps = 60
    holdout = ""

    def reset(self, rng: random.Random) -> dict:
        raise NotImplementedError

    def legal(self, st: dict) -> list[tuple[int, int, int]]:
        raise NotImplementedError

    def step(self, st: dict, act: tuple[int, int, int], rng: random.Random):
        raise NotImplementedError

    def heuristic(self, st: dict, rng: random.Random):
        return rng.choice(self.legal(st))

    # 动作语义：默认无效果、无选择器
    def describe(self, act):
        return EFFECT_ID["none"], SELECTOR_ID["none"]

    # 选择器：返回目标实体规范槽位；无则 MAX_ENT
    def slots(self, ent_list, act):
        return MAX_ENT, MAX_ENT

    # 空间选择器：返回目标 cell（0..8）；无则 MAX_ENT
    def cell(self, act):
        return MAX_ENT

    # 第二个空间目标（如 TicTacToe 对手落子）；无则 9
    def cell2(self, ent_list, next_ent, act):
        return 9

    # 工具
    def _cells(self, st):
        return {(int(e[1]), int(e[2])) for e in st["ent"] if e[0] != 0}  # 除 agent 外


def _grid(n):
    return [(x, y) for y in range(n) for x in range(n)]


def _bfs_dir(start, goals, blocked, n):
    """返回朝最近目标的第一步方向；无路返回 None。"""
    if not goals:
        return None
    q = deque([(start, None)])
    seen = {start}
    while q:
        (x, y), first = q.popleft()
        if (x, y) in goals:
            return first
        for d, (dx, dy) in enumerate(DIRS):
            nx, ny = x + dx, y + dy
            if 0 <= nx < n and 0 <= ny < n and (nx, ny) not in blocked and (nx, ny) not in seen:
                seen.add((nx, ny))
                q.append(((nx, ny), first if first is not None else d))
    return None


class GridGoal(Game):
    name = "grid_goal"
    size = 5
    max_steps = 40

    def describe(self, act):
        return EFFECT_ID["translate"], SELECTOR_ID["agent"]

    def slots(self, ent_list, act):
        return _slot_of(ent_list, lambda e: e[0] == TYPE_ID["agent"]), MAX_ENT

    def reset(self, rng):
        cells = _grid(self.size)
        agent, goal = rng.sample(cells, 2)
        pool = [c for c in cells if c not in (agent, goal)]
        walls = rng.sample(pool, min(len(pool), 5))
        return {"ent": [ent("agent", *agent), ent("goal", *goal)] + [ent("wall", *w) for w in walls],
                "done": False, "steps": 0, "info": {}}

    def legal(self, st):
        return [(0, d, 0) for d in range(4)]

    def step(self, st, act, rng):
        _, d, _ = act
        es = [list(e) for e in st["ent"]]
        ai = next(i for i, e in enumerate(es) if e[0] == 0)
        ax, ay = int(es[ai][1]), int(es[ai][2])
        nx, ny = ax + DIRS[d][0], ay + DIRS[d][1]
        blocked = {(int(e[1]), int(e[2])) for e in es if e[0] == 1}
        if 0 <= nx < self.size and 0 <= ny < self.size and (nx, ny) not in blocked:
            es[ai][1], es[ai][2] = float(nx), float(ny)
        goal = next((int(e[1]), int(e[2])) for e in es if e[0] == 2)
        done = (nx, ny) == goal
        return {"ent": [tuple(e) for e in es], "done": done, "steps": st["steps"] + 1, "info": {}}, float(done), done

    def heuristic(self, st, rng):
        a = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 0)
        g = {(int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 2}
        # goal 不是障碍：只用墙作为 blocked，BFS 才能到达终点。
        walls = {(int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 1}
        d = _bfs_dir(a, g, walls, self.size)
        return (0, d if d is not None else rng.randrange(4), 0)


class GridGoal7(GridGoal):
    name = "grid_goal7"
    size = 7
    max_steps = 70
    holdout = "layout"

    def reset(self, rng):
        cells = _grid(self.size)
        agent, goal = rng.sample(cells, 2)
        pool = [c for c in cells if c not in (agent, goal)]
        walls = rng.sample(pool, min(len(pool), 9))
        return {"ent": [ent("agent", *agent), ent("goal", *goal)] + [ent("wall", *w) for w in walls],
                "done": False, "steps": 0, "info": {}}


class CoinCollect(Game):
    name = "coin_collect"
    size = 5
    max_steps = 70

    def describe(self, act):
        return EFFECT_ID["translate"], SELECTOR_ID["agent"]

    def slots(self, ent_list, act):
        return _slot_of(ent_list, lambda e: e[0] == TYPE_ID["agent"]), MAX_ENT

    def reset(self, rng):
        cells = _grid(self.size)
        agent = rng.choice(cells)
        pool = [c for c in cells if c != agent]
        coins = rng.sample(pool, 3)
        walls = rng.sample([c for c in pool if c not in coins], 3)
        return {"ent": [ent("agent", *agent)] + [ent("coin", *c) for c in coins] + [ent("wall", *w) for w in walls],
                "done": False, "steps": 0, "info": {}}

    def legal(self, st):
        return [(0, d, 0) for d in range(4)]

    def step(self, st, act, rng):
        _, d, _ = act
        es = [list(e) for e in st["ent"]]
        ai = next(i for i, e in enumerate(es) if e[0] == 0)
        ax, ay = int(es[ai][1]), int(es[ai][2])
        nx, ny = ax + DIRS[d][0], ay + DIRS[d][1]
        reward = 0.0
        if 0 <= nx < self.size and 0 <= ny < self.size:
            blocked = {(int(e[1]), int(e[2])) for e in es if e[0] == 1}
            if (nx, ny) not in blocked:
                es[ai][1], es[ai][2] = float(nx), float(ny)
                for i in range(len(es) - 1, -1, -1):
                    if es[i][0] == 4 and (int(es[i][1]), int(es[i][2])) == (nx, ny):
                        es.pop(i)
                        reward = 1.0
        done = not any(e[0] == 4 for e in es)
        return {"ent": [tuple(e) for e in es], "done": done, "steps": st["steps"] + 1, "info": {}}, reward, done

    def heuristic(self, st, rng):
        a = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 0)
        coins = {(int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 4}
        walls = {(int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 1}
        d = _bfs_dir(a, coins, walls, self.size)
        return (0, d if d is not None else rng.randrange(4), 0)


class SokobanLite(Game):
    name = "sokoban"
    size = 5
    max_steps = 80

    def describe(self, act):
        return EFFECT_ID["translate"], SELECTOR_ID["agent"]

    def slots(self, ent_list, act):
        return _slot_of(ent_list, lambda e: e[0] == TYPE_ID["agent"]), MAX_ENT

    def reset(self, rng):
        for _ in range(200):
            cells = _grid(self.size)
            agent = rng.choice(cells)
            pool = [c for c in cells if c != agent]
            box, goal = rng.sample(pool, 2)
            walls = rng.sample([c for c in pool if c not in (box, goal)], 3)
            free = set(cells) - set(walls)
            nb = [(box[0] + dx, box[1] + dy) for dx, dy in DIRS
                  if (box[0] + dx, box[1] + dy) in free]
            if len(nb) < 2 or box == goal:
                continue
            st = {"ent": [ent("agent", *agent), ent("box", *box), ent("goal", *goal)] +
                          [ent("wall", *w) for w in walls], "done": False, "steps": 0, "info": {}}
            if self.heuristic(st, rng) is not None and self._behind_reachable(st, rng):
                return st
        return st

    def _behind_reachable(self, st, rng):
        a = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 0)
        b = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 3)
        g = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 2)
        walls = {(int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 1}
        for dx, dy in DIRS:
            behind = (b[0] - dx, b[1] - dy)
            if behind in walls:
                continue
            if _bfs_dir(a, {behind}, walls | {b}, self.size) is not None:
                return True
        return False

    def legal(self, st):
        return [(0, d, 0) for d in range(4)]

    def step(self, st, act, rng):
        _, d, _ = act
        es = [list(e) for e in st["ent"]]
        ai = next(i for i, e in enumerate(es) if e[0] == 0)
        bi = next(i for i, e in enumerate(es) if e[0] == 3)
        ax, ay = int(es[ai][1]), int(es[ai][2])
        bx, by = int(es[bi][1]), int(es[bi][2])
        nx, ny = ax + DIRS[d][0], ay + DIRS[d][1]
        walls = {(int(e[1]), int(e[2])) for e in es if e[0] == 1}
        if 0 <= nx < self.size and 0 <= ny < self.size and (nx, ny) not in walls:
            if (nx, ny) == (bx, by):
                tx, ty = bx + DIRS[d][0], by + DIRS[d][1]
                if 0 <= tx < self.size and 0 <= ty < self.size and (tx, ty) not in walls and (tx, ty) != (ax, ay):
                    es[bi][1], es[bi][2] = float(tx), float(ty)
                    es[ai][1], es[ai][2] = float(nx), float(ny)
            else:
                es[ai][1], es[ai][2] = float(nx), float(ny)
        bx, by = int(es[bi][1]), int(es[bi][2])
        gx, gy = next((int(e[1]), int(e[2])) for e in es if e[0] == 2)
        done = (bx, by) == (gx, gy)
        return {"ent": [tuple(e) for e in es], "done": done, "steps": st["steps"] + 1, "info": {}}, float(done), done

    def heuristic(self, st, rng):
        a = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 0)
        b = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 3)
        g = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 2)
        if b == (g[0], g[1]):
            return (0, rng.randrange(4), 0)
        walls = {(int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 1}
        # 优先沿差距大的轴推；轴不通再换轴
        axes = []
        if g[0] != b[0]:
            axes.append((1 if g[0] > b[0] else -1, 0))
        if g[1] != b[1]:
            axes.append((0, 1 if g[1] > b[1] else -1))
        for dx, dy in axes:
            behind = (b[0] - dx, b[1] - dy)
            if behind in walls:
                continue
            d = _bfs_dir(a, {behind}, walls | {b}, self.size)
            if d is not None:
                # 已在背后：直接推；否则走向背后
                if a == behind:
                    for dd, (vx, vy) in enumerate(DIRS):
                        if (vx, vy) == (dx, dy):
                            return (0, dd, 0)
                return (0, d, 0)
        legal = self.legal(st)
        return rng.choice(legal)


class TicTacToe(Game):
    """9 个固定 tile 实体：owner 0=空 / 1=我 / 2=对手。

    旧表示是“有棋子才建 piece”，place 要新增实体，解码器很难分配槽；
    改成固定 9 tile 后，place 只是把目标 tile 的 attr1 从 0 改成 1/2，
    实体数恒定、槽位稳定，cell 选择器也有明确的实体可指。
    """
    name = "tictactoe"
    size = 3
    max_steps = 9

    def describe(self, act):
        return EFFECT_ID["place"], SELECTOR_ID["cell"]

    def cell(self, act):
        return int(act[1])

    def cell2(self, ent_list, next_ent, act):
        empty_before = {int(e[5]) for e in ent_list
                        if e[0] == TYPE_ID["tile"] and int(e[3]) == 0}
        for e in next_ent:
            if e[0] == TYPE_ID["tile"] and int(e[3]) == 2 and int(e[5]) in empty_before:
                return int(e[5])
        return 9

    def slots(self, ent_list, act):
        c = int(act[1])
        return _slot_of(ent_list, lambda e: e[0] == TYPE_ID["tile"]
                        and int(e[5]) == c), MAX_ENT

    def reset(self, rng):
        es = [ent("tile", x, y, 0, 0, x + 3 * y) for y in range(3) for x in range(3)]
        return {"ent": es, "done": False, "steps": 0, "info": {}}

    def _win(self, es, owner):
        cells = {(int(e[1]), int(e[2])) for e in es
                 if e[0] == TYPE_ID["tile"] and int(e[3]) == owner}
        lines = [{(0, 0), (1, 0), (2, 0)}, {(0, 1), (1, 1), (2, 1)}, {(0, 2), (1, 2), (2, 2)},
                 {(0, 0), (0, 1), (0, 2)}, {(1, 0), (1, 1), (1, 2)}, {(2, 0), (2, 1), (2, 2)},
                 {(0, 0), (1, 1), (2, 2)}, {(2, 0), (1, 1), (0, 2)}]
        return any(line <= cells for line in lines)

    def _place(self, es, cell, owner):
        k = next(i for i, e in enumerate(es)
                 if e[0] == TYPE_ID["tile"] and int(e[5]) == cell)
        es[k][3] = float(owner)

    def legal(self, st):
        return [(2, int(e[5]), 0) for e in st["ent"]
                if e[0] == TYPE_ID["tile"] and int(e[3]) == 0]

    def step(self, st, act, rng):
        _, cell, _ = act
        es = [list(e) for e in st["ent"]]
        self._place(es, cell, 1)
        reward, done = 0.0, False
        if self._win(es, 1):
            reward, done = 1.0, True
        elif all(int(e[3]) != 0 for e in es if e[0] == TYPE_ID["tile"]):
            done = True
        if not done:
            # 对手：赢 > 堵 > 中心 > 角 > 随机
            empties = [int(e[5]) for e in es
                       if e[0] == TYPE_ID["tile"] and int(e[3]) == 0]
            pick = None
            for c in empties:
                trial = [list(e) for e in es]
                self._place(trial, c, 2)
                if self._win(trial, 2):
                    pick = c
                    break
            if pick is None:
                for c in empties:
                    trial = [list(e) for e in es]
                    self._place(trial, c, 1)
                    if self._win(trial, 1):
                        pick = c
                        break
            if pick is None and 4 in empties:
                pick = 4
            if pick is None:
                corners = [c for c in empties if c in (0, 2, 6, 8)]
                # 平局策略确定化：rng.choice 会给转移目标注入不可约噪声，
                # 实测 exact 上限只有 0.814，无法区分“世界模型不会”与“对手随机”。
                pick = min(corners or empties)
            self._place(es, pick, 2)
            if self._win(es, 2):
                reward, done = -1.0, True
            elif all(int(e[3]) != 0 for e in es if e[0] == TYPE_ID["tile"]):
                done = True
        return {"ent": [tuple(e) for e in es], "done": done,
                "steps": st["steps"] + 1, "info": {}}, reward, done

    def heuristic(self, st, rng):
        legal = self.legal(st)
        for _, cell, _ in legal:
            trial = [list(e) for e in st["ent"]]
            self._place(trial, cell, 1)
            if self._win(trial, 1):
                return (2, cell, 0)
        for _, cell, _ in legal:
            trial = [list(e) for e in st["ent"]]
            self._place(trial, cell, 2)
            if self._win(trial, 2):
                return (2, cell, 0)
        empties = [int(e[5]) for e in st["ent"]
                   if e[0] == TYPE_ID["tile"] and int(e[3]) == 0]
        if 4 in empties:
            return (2, 4, 0)
        corners = [c for c in (0, 2, 6, 8) if c in empties]
        return rng.choice([(2, c, 0) for c in (corners or empties)])


class Hanoi(Game):
    name = "hanoi"
    size = 3
    max_steps = 80

    def describe(self, act):
        return EFFECT_ID["stack"], SELECTOR_ID["coord"]

    def cell(self, act):
        return int(act[1])

    def slots(self, ent_list, act):
        _, f, _ = act
        tops = self._tops(ent_list)
        if f not in tops:
            return MAX_ENT, MAX_ENT
        y, _ = tops[f]
        return _slot_of(ent_list, lambda e: e[0] == TYPE_ID["disk"]
                        and int(e[1]) == f and int(e[2]) == y), MAX_ENT

    def reset(self, rng):
        es = [ent("peg", p, 0, p) for p in range(3)]
        for size in (3, 2, 1):  # 大盘在下：y 是堆叠位置
            es.append(ent("disk", 0, 3 - size, size, 0))
        return {"ent": es, "done": False, "steps": 0, "info": {}}

    def _tops(self, es):
        tops = {}
        for e in es:
            if e[0] == 6:
                p, y, s = int(e[1]), int(e[2]), int(e[3])
                if p not in tops or y > tops[p][0]:
                    tops[p] = (y, s)
        return tops

    def legal(self, st):
        tops = self._tops(st["ent"])
        out = []
        for f in range(3):
            if f not in tops:
                continue
            for t in range(3):
                if t == f:
                    continue
                if t not in tops or tops[f][1] < tops[t][1]:
                    out.append((0, f, t))
        return out

    def step(self, st, act, rng):
        _, f, t = act
        es = [list(e) for e in st["ent"]]
        tops = self._tops([tuple(e) for e in es])
        y, s = tops[f]
        di = next(i for i, e in enumerate(es) if e[0] == 6 and int(e[1]) == f and int(e[2]) == y)
        es[di][1] = float(t)
        es[di][2] = float(tops[t][0] + 1) if t in tops else 0.0
        done = all(e[0] != 6 or int(e[1]) == 2 for e in es)
        return {"ent": [tuple(e) for e in es], "done": done, "steps": st["steps"] + 1, "info": {}}, float(done), done

    def heuristic(self, st, rng):
        legal = self.legal(st)
        # 优先把盘移到 2 号柱
        for a in legal:
            if a[2] == 2:
                return a
        return rng.choice(legal)


class LightSwitch(Game):
    name = "light_switch"
    size = 3
    max_steps = 40

    def describe(self, act):
        return EFFECT_ID["toggle"], SELECTOR_ID["coord"]

    def cell(self, act):
        return int(act[1])

    def slots(self, ent_list, act):
        i = int(act[1])
        return _slot_of(ent_list, lambda e: e[0] == TYPE_ID["switch"] and int(e[5]) == i), MAX_ENT

    def reset(self, rng):
        target = [rng.randrange(2) for _ in range(9)]
        state = [rng.randrange(2) for _ in range(9)]
        if state == target:
            state[0] ^= 1
        # 统一约定：attr1=目标, attr2=状态, attr3=稳定 id；toggle 翻 attr2
        es = [ent("switch", i % 3, i // 3, target[i], state[i], i) for i in range(9)]
        return {"ent": es, "done": False, "steps": 0, "info": {}}

    def legal(self, st):
        return [(4, i, 0) for i in range(9)]

    def step(self, st, act, rng):
        _, i, _ = act
        es = [list(e) for e in st["ent"]]
        es[i][4] = 1.0 - es[i][4]
        done = all(int(e[4]) == int(e[3]) for e in es)
        return {"ent": [tuple(e) for e in es], "done": done, "steps": st["steps"] + 1, "info": {}}, float(done), done

    def heuristic(self, st, rng):
        bad = [int(e[5]) for e in st["ent"] if int(e[4]) != int(e[3])]
        return (4, rng.choice(bad), 0) if bad else (4, 0, 0)


class SwapWorld(Game):
    """训练世界：swap × coord。

    与 slide 相同的交换效果，但动作按**坐标**选 tile；slide 按**属性**选 tile。
    这样 swap 和 attr_any 各自被训练，slide 测的是二者组合。
    """
    name = "swap_world"
    size = 3
    max_steps = 100

    def describe(self, act):
        return EFFECT_ID["swap"], SELECTOR_ID["coord"]

    def cell(self, act):
        return int(act[1])

    def slots(self, ent_list, act):
        idx = int(act[1])
        x, y = idx % 3, idx // 3
        tgt = _slot_of(ent_list, lambda e: e[0] == TYPE_ID["box"]
                       and int(e[1]) == x and int(e[2]) == y)
        return tgt, _goal_slot(ent_list)

    def reset(self, rng):
        es = []
        for v in range(1, 9):
            es.append(ent("box", (v - 1) % 3, (v - 1) // 3, v))
        es.append(ent("goal", 2, 2, 0))
        st = {"ent": es, "done": False, "steps": 0, "info": {}}
        for _ in range(30):  # 从解倒推，保证可解
            legal = self.legal(st)
            if not legal:
                break
            st, _, _ = self.step(st, rng.choice(legal), rng)
        st["steps"] = 0
        return st

    def legal(self, st):
        hole = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == TYPE_ID["goal"])
        out = []
        for e in st["ent"]:
            if e[0] != TYPE_ID["box"]:
                continue
            x, y = int(e[1]), int(e[2])
            if abs(x - hole[0]) + abs(y - hole[1]) == 1:
                out.append((8, x + 3 * y, 0))
        return out

    def step(self, st, act, rng):
        _, idx, _ = act
        x, y = int(idx) % 3, int(idx) // 3
        es = [list(e) for e in st["ent"]]
        ti = next(i for i, e in enumerate(es)
                  if e[0] == TYPE_ID["box"] and int(e[1]) == x and int(e[2]) == y)
        bi = next(i for i, e in enumerate(es) if e[0] == TYPE_ID["goal"])
        es[ti][1], es[ti][2], es[bi][1], es[bi][2] = es[bi][1], es[bi][2], es[ti][1], es[ti][2]
        solved = all(e[0] != TYPE_ID["box"] or
                     (int(e[1]) == (int(e[3]) - 1) % 3 and int(e[2]) == (int(e[3]) - 1) // 3)
                     for e in es)
        return {"ent": [tuple(e) for e in es], "done": solved,
                "steps": st["steps"] + 1, "info": {}}, float(solved), solved

    def heuristic(self, st, rng):
        legal = self.legal(st)
        if not legal:
            return (7, 0, 0)
        hole = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == TYPE_ID["goal"])

        def gain(a):
            idx = a[1]
            x, y = idx % 3, idx // 3
            e = next(e for e in st["ent"] if e[0] == TYPE_ID["box"]
                     and int(e[1]) == x and int(e[2]) == y)
            v = int(e[3])
            tx, ty = (v - 1) % 3, (v - 1) // 3
            cur = abs(x - tx) + abs(y - ty)
            after = abs(hole[0] - tx) + abs(hole[1] - ty)
            return cur - after
        gs = [(gain(a), a) for a in legal]
        best = max(g for g, _ in gs)
        return rng.choice([a for g, a in gs if g == best])


class AttrSwitch(Game):
    """训练世界：toggle × attr_any。

    开关的唯一 id 放在 attr3（2..8，避开状态/目标 0/1），动作按属性值选开关；
    与 slide 的“按属性值选 tile”同一选择器族，但效果是 toggle。
    """
    name = "attr_switch"
    size = 3
    max_steps = 40

    def describe(self, act):
        return EFFECT_ID["toggle"], SELECTOR_ID["attr_any"]

    def slots(self, ent_list, act):
        i = int(act[1])
        return _slot_of(ent_list, lambda e: e[0] == TYPE_ID["switch"] and int(e[5]) == i), MAX_ENT

    def reset(self, rng):
        cells = rng.sample(_grid(self.size), 7)
        ids = list(range(2, 9))
        state = [rng.randrange(2) for _ in ids]
        target = [rng.randrange(2) for _ in ids]
        if state == target:
            state[0] ^= 1
        es = [ent("switch", x, y, target[k], state[k], ids[k])
              for k, (x, y) in enumerate(cells)]
        return {"ent": es, "done": False, "steps": 0, "info": {}}

    def legal(self, st):
        return [(4, int(e[5]), 0) for e in st["ent"] if e[0] == TYPE_ID["switch"]]

    def step(self, st, act, rng):
        _, i, _ = act
        es = [list(e) for e in st["ent"]]
        k = next(j for j, e in enumerate(es)
                 if e[0] == TYPE_ID["switch"] and int(e[5]) == int(i))
        es[k][4] = 1.0 - es[k][4]
        done = all(int(e[4]) == int(e[3]) for e in es if e[0] == TYPE_ID["switch"])
        return {"ent": [tuple(e) for e in es], "done": done, "steps": st["steps"] + 1,
                "info": {}}, float(done), done

    def heuristic(self, st, rng):
        bad = [e for e in st["ent"] if e[0] == TYPE_ID["switch"] and int(e[4]) != int(e[3])]
        if not bad:
            return (4, 2, 0)
        return (4, int(rng.choice(bad)[5]), 0)


class AttrBoxToggle(Game):
    """训练世界：toggle × attr_any × **box**。

    与 slide 同实体类型、同选择器族，但效果是 toggle。用来打破
    “box→coord / switch→attr_any”的实体类型捷径，迫使指针按 selector 选特征。
    布局：attr1=id(2..8), attr2=状态, attr3=目标；toggle 翻 attr2。
    """
    name = "attr_box_toggle"
    size = 3
    max_steps = 40

    def describe(self, act):
        return EFFECT_ID["toggle"], SELECTOR_ID["attr_any"]

    def slots(self, ent_list, act):
        i = int(act[1])
        return _slot_of(ent_list, lambda e: e[0] == TYPE_ID["box"] and int(e[3]) == i), MAX_ENT

    def reset(self, rng):
        cells = rng.sample(_grid(self.size), 7)
        ids = list(range(2, 9))
        state = [rng.randrange(2) for _ in ids]
        target = [rng.randrange(2) for _ in ids]
        if state == target:
            state[0] ^= 1
        es = [ent("box", x, y, ids[k], state[k], target[k])
              for k, (x, y) in enumerate(cells)]
        return {"ent": es, "done": False, "steps": 0, "info": {}}

    def legal(self, st):
        return [(4, int(e[3]), 0) for e in st["ent"] if e[0] == TYPE_ID["box"]]

    def step(self, st, act, rng):
        _, i, _ = act
        es = [list(e) for e in st["ent"]]
        k = next(j for j, e in enumerate(es)
                 if e[0] == TYPE_ID["box"] and int(e[3]) == int(i))
        es[k][4] = 1.0 - es[k][4]
        done = all(int(e[4]) == int(e[5]) for e in es if e[0] == TYPE_ID["box"])
        return {"ent": [tuple(e) for e in es], "done": done, "steps": st["steps"] + 1,
                "info": {}}, float(done), done

    def heuristic(self, st, rng):
        bad = [e for e in st["ent"] if e[0] == TYPE_ID["box"] and int(e[4]) != int(e[5])]
        if not bad:
            return (4, 2, 0)
        return (4, int(rng.choice(bad)[3]), 0)


class SlidePuzzle(Game):
    name = "slide_puzzle"
    size = 3
    max_steps = 100
    holdout = "dynamics"

    def describe(self, act):
        return EFFECT_ID["swap"], SELECTOR_ID["attr_any"]

    def slots(self, ent_list, act):
        v = int(act[1])
        tgt = _slot_of(ent_list, lambda e: e[0] == TYPE_ID["box"] and int(e[3]) == v)
        return tgt, _goal_slot(ent_list)

    def reset(self, rng):
        es = []
        for i in range(9):
            v = i + 1
            if v == 9:
                es.append(ent("goal", i % 3, i // 3, 0))
            else:
                es.append(ent("box", i % 3, i // 3, v))
        st = {"ent": es, "done": False, "steps": 0, "info": {}}
        for _ in range(40):  # 从解倒推：保证可解
            legal = self.legal(st)
            if not legal:
                break
            st, _, _ = self.step(st, rng.choice(legal), rng)
        st["steps"] = 0
        return st

    def legal(self, st):
        blank = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 2)
        out = []
        for e in st["ent"]:
            if e[0] != 3:
                continue
            x, y, v = int(e[1]), int(e[2]), int(e[3])
            if abs(x - blank[0]) + abs(y - blank[1]) == 1:
                out.append((6, v, 0))
        return out

    def step(self, st, act, rng):
        _, v, _ = act
        es = [list(e) for e in st["ent"]]
        ti = next(i for i, e in enumerate(es) if e[0] == 3 and int(e[3]) == v)
        bi = next(i for i, e in enumerate(es) if e[0] == 2)
        es[ti][1], es[ti][2], es[bi][1], es[bi][2] = es[bi][1], es[bi][2], es[ti][1], es[ti][2]
        solved = all(e[0] != 3 or (int(e[1]) == (int(e[3]) - 1) % 3 and int(e[2]) == (int(e[3]) - 1) // 3)
                     for e in es)
        return {"ent": [tuple(e) for e in es], "done": solved, "steps": st["steps"] + 1, "info": {}}, float(solved), solved

    def heuristic(self, st, rng):
        legal = self.legal(st)
        if not legal:
            return (7, 0, 0)
        blank = next((int(e[1]), int(e[2])) for e in st["ent"] if e[0] == 2)

        def gain(v):
            tx, ty = (v - 1) % 3, (v - 1) // 3
            e = next(e for e in st["ent"] if e[0] == 3 and int(e[3]) == v)
            cur = abs(int(e[1]) - tx) + abs(int(e[2]) - ty)
            after = abs(blank[0] - tx) + abs(blank[1] - ty)
            return cur - after
        gs = [(gain(a[1]), a) for a in legal]
        best = max(g for g, _ in gs)
        return rng.choice([a for g, a in gs if g == best])
