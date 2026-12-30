"""推箱子（sokoban）—— 网格/记忆类新游戏（2026-11-30）。

玩法：随机生成的仓库关卡——网格+箱子+目标点+墙。他把箱子推到目标点
（推 = 箱子沿推的方向顺移一格；前方是墙或另一箱则推不动）。
不可逆决策：推错可能卡死（无 undo）——箱子卡进死角 = 失败刷新；
步数耗尽 = 失败刷新；全部箱子就位 = 成功 → 升关（stages.py 进度层）。
难度：关数升 → 箱子 1→4、网格微增、墙变多、步数收紧（stages 的 mul 缩放）。
生成器：小网格随机撒箱子+目标+墙，用 BFS 状态搜索验证可解，不可解重生成。
规矩：物理在这里，策略不在这里——往哪推，由他的决策层。
"""
from __future__ import annotations

import json
import random

from ..search import astar
from ..util import now

from dataclasses import replace

try:
    from core.world.action import declare, lookup
except ImportError:                                   # pragma: no cover
    from world.action import declare, lookup

# 方向字母 → arg1（与 core.world.schema.DIRS 的 n/e/s/w 同序）。
_DIR_ARG = {"u": 0, "r": 1, "d": 2, "l": 3}

declare("sokoban", "sk_move", "translate", "agent")


def semantics(aid: str):
    """sokoban 动作 id → ActionSem。

    `sk_move:u/d/l/r` 的方向是字母，`lookup` 只解析数字，会把四个方向全压成
    arg=0（训练数据实测 arg_cover 1/9，W 学不到方向）。这里补回方向，
    训练生成器与运行时共用同一份实现。
    """
    sem = lookup("sokoban", aid)
    parts = str(aid).split(":")
    if len(parts) >= 2 and parts[0] == "sk_move":
        return replace(sem, arg1=float(_DIR_ARG.get(parts[1].lower(), 0)))
    return sem

CURRENCY = "经验"
TOPICS = {  # dict 契约（2026-11-29 教训：tuple 会被 domains() 拆成垃圾键值对）
    "sokoban_run": {"kind": "activity", "label": "推箱子", "marks": ()},
}

STATE_KEY = "sokoban.state"

_DIRS = {"u": (0, -1), "d": (0, 1), "l": (-1, 0), "r": (1, 0)}


def _dims(stage: int) -> tuple[int, int]:
    w = min(10, 6 + stage // 3)          # 6..10
    h = min(8, 5 + stage // 4)           # 5..8
    return w, h


def _boxes_n(stage: int) -> int:
    return min(4, 1 + stage // 4)        # 1..4


def _solvable(w: int, h: int, walls: set, boxes: frozenset,
              targets: frozenset, start: tuple, cap: int = 30000) -> bool:
    """BFS 状态搜索（玩家可达区归一去重）验证关卡可解。"""
    from collections import deque
    if boxes == targets:
        return True

    def region(pos, bset):
        seen = {pos}
        dq = deque([pos])
        while dq:
            x, y = dq.popleft()
            for dx, dy in _DIRS.values():
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in walls \
                        and (nx, ny) not in bset and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    dq.append((nx, ny))
        return seen

    reg = region(start, boxes)
    seen = {(frozenset(reg), boxes)}
    dq = deque([(start, boxes, reg)])
    n = 0
    while dq and n < cap:
        n += 1
        pos, bset, reg = dq.popleft()
        for dx, dy in _DIRS.values():
            nx, ny = pos[0] + dx, pos[1] + dy
            if not (0 <= nx < w and 0 <= ny < h) or (nx, ny) in walls:
                continue
            nb = bset
            if (nx, ny) in bset:                      # 推箱子
                bx, by = nx + dx, ny + dy
                if not (0 <= bx < w and 0 <= by < h) or (bx, by) in walls \
                        or (bx, by) in bset:
                    continue
                nb = frozenset((bset - {(nx, ny)}) | {(bx, by)})
                if nb == targets:
                    return True
            nreg = region((nx, ny), nb)
            key = (frozenset(nreg), nb)
            if key not in seen:
                seen.add(key)
                dq.append(((nx, ny), nb, nreg))
    return False


def _deadlocked(st: dict) -> bool:
    """死角检测（够用的保守判定）：没就位的箱子卡在两堵正交墙的夹角。"""
    w, h = st["w"], st["h"]
    walls = {tuple(x) for x in st["walls"]}
    targets = {tuple(t) for t in st["targets"]}
    for bx, by in map(tuple, st["boxes"]):
        if (bx, by) in targets:
            continue
        up = by == 0 or (bx, by - 1) in walls
        down = by == h - 1 or (bx, by + 1) in walls
        left = bx == 0 or (bx - 1, by) in walls
        right = bx == w - 1 or (bx + 1, by) in walls
        if (up or down) and (left or right):
            return True
    return False


def _cornered(box: tuple, walls: frozenset, targets: frozenset,
              w: int, h: int) -> bool:
    """单箱死角：未就位，且同时贴上下之一与左右之一（墙或边界）→ 再也推不动。"""
    if box in targets:
        return False
    x, y = box
    up = y == 0 or (x, y - 1) in walls
    down = y == h - 1 or (x, y + 1) in walls
    left = x == 0 or (x - 1, y) in walls
    right = x == w - 1 or (x + 1, y) in walls
    return (up or down) and (left or right)


def _plan_err(k, where: str, e) -> None:
    """规划路径异常留痕（不吞：journal 里能看见 sokoban_err）。"""
    try:
        k._journal("sokoban_err", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def _fallback_layout(w: int, h: int, n: int) -> dict:
    """生成器兜底：无墙直线关，必定可解（箱子在上一行，目标在下一行）。"""
    n = min(n, min(w, h - 2))
    return {"walls": [], "player": [0, 0],
            "boxes": [[c, 1] for c in range(n)],
            "targets": [[c, 2] for c in range(n)]}


def _seed_from_kv(k) -> int | None:
    """数据生成时 gen_world 会写 `sokoban.seed` / `sokoban.seed_n`；

    每次新局用 base+局号派生子种子并自增，保证局内刷新同样可复现。
    没设 kv 时返回 None（生产/旧调用保持原行为）。
    """
    base = k.kv_get("sokoban.seed")
    if base in (None, ""):
        return None
    try:
        n = int(k.kv_get("sokoban.seed_n") or 0)
        k.kv_set("sokoban.seed_n", str(n + 1))
        return int(base) + n
    except (TypeError, ValueError):
        return None


def _new_state(k, seed: int | None = None) -> dict:
    """按关卡生成仓库关卡：随机撒箱子+目标+墙，BFS 验证可解（不可解重生成）；
    每次刷新布局随机不同（签名强制）。

    可复现（T1）：随机源全部来自 `random.Random(seed)`——不碰全局 `random`，
    也不再构造无种子的 `random.Random()`。seed=None 时先查 kv 种子链，
    仍没有才用 OS 熵（生产行为不变）。
    """
    from ..stages import state, stage_params
    st = state(k, "sokoban")
    stage = min(st["stage"], 18)
    w, h = _dims(stage)
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "sokoban", st["stage"], st["round"])["mul"]
    n = max(1, min(4, int(round(_boxes_n(stage) * mul ** 0.25))))
    n = min(n, (w * h - 6) // 3)          # 空间下限
    walls_n = min(max(2, int(w * h * 0.10 * mul)), (w * h - 3 * n - 1) // 2)
    max_steps = max(24, int(w * h * 1.6 / max(0.6, mul ** 0.5)))
    if seed is None:
        seed = _seed_from_kv(k)
    rng = random.Random(seed)
    layout = None
    for _ in range(48):
        cells = [(x, y) for x in range(w) for y in range(h)
                 if (x, y) != (0, 0)]
        rng.shuffle(cells)
        targets = cells[:n]
        boxes = cells[n:2 * n]
        walls = cells[2 * n:2 * n + walls_n]
        if _solvable(w, h, set(walls), frozenset(boxes),
                     frozenset(targets), (0, 0)):
            layout = {"walls": [list(x) for x in walls],
                      "player": [0, 0],
                      "boxes": [list(b) for b in boxes],
                      "targets": [list(t) for t in targets]}
            break
    if layout is None:
        layout = _fallback_layout(w, h, n)
    base = {"w": w, "h": h, "steps": 0, "max_steps": max_steps,
            "stage": st["stage"], "round": st["round"], "at": now(),
            "moves": 0}
    base.update(layout)
    return base


def _load(k) -> dict | None:
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def on(k) -> bool:
    raw = k.kv_get("sokoban.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "sokoban.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    return [{"id": f"sk_move:{d}", "kind": "移动", "gain": 0.5, "why": f"往{d}走（可推箱）"}
            for d in ("u", "d", "l", "r")]


def plan(k, *, budget: int = 20000) -> dict | None:
    """A* 推箱搜索，返回通向目标的最优路径第一步（纯只读）。

    状态 = (玩家位置, 箱子集合)；把未就位箱子推进墙角的分支直接剪掉。
    返回 {"aid","score","why","nodes"}；aid 一定来自 affordances()；
    已通关 / 无解 / 超预算 → None。不修改 kv 状态。
    """
    try:
        return _plan(k, int(budget))
    except Exception as e:                                  # noqa: BLE001
        _plan_err(k, "plan", e)
        return None


def _plan(k, budget: int) -> dict | None:
    if budget <= 0:
        return None
    st = _load(k)
    if not st:
        return None
    w, h = int(st["w"]), int(st["h"])
    walls = frozenset(tuple(x) for x in st["walls"])
    targets = frozenset(tuple(t) for t in st["targets"])
    boxes0 = frozenset(tuple(b) for b in st["boxes"])
    if not targets or boxes0 == targets:
        return None
    start = (tuple(st["player"]), boxes0)
    dirs = (("u", 0, -1), ("d", 0, 1), ("l", -1, 0), ("r", 1, 0))

    def neighbors(state):
        (px, py), boxes = state
        out = []
        for _d, dx, dy in dirs:
            nx, ny = px + dx, py + dy
            if not (0 <= nx < w and 0 <= ny < h) or (nx, ny) in walls:
                continue
            nb = boxes
            if (nx, ny) in boxes:                      # 推箱子
                bx, by = nx + dx, ny + dy
                if not (0 <= bx < w and 0 <= by < h) or (bx, by) in walls \
                        or (bx, by) in boxes:
                    continue
                if _cornered((bx, by), walls, targets, w, h):
                    continue                            # 死锁剪枝
                nb = frozenset((boxes - {(nx, ny)}) | {(bx, by)})
            out.append(((nx, ny), nb))
        return out

    def goal(state):
        return state[1] == targets

    def heuristic(state):
        boxes = state[1]
        return sum(min(abs(b[0] - t[0]) + abs(b[1] - t[1]) for t in targets)
                   for b in boxes)

    expanded = [0]

    def counted(state):
        expanded[0] += 1
        return neighbors(state)

    path = astar(start, counted, goal, heuristic, max_nodes=budget)
    if not path or len(path) < 2:
        return None
    nxt = path[1]
    delta = (nxt[0][0] - start[0][0], nxt[0][1] - start[0][1])
    d = next((name for name, dx, dy in dirs if (dx, dy) == delta), None)
    if d is None:
        return None
    aid = f"sk_move:{d}"
    if aid not in {a["id"] for a in affordances(k)}:
        return None
    h0, h1 = heuristic(start), heuristic(nxt)
    score = round(max(0.0, min(1.0, (h0 - h1) / (h0 + 1.0))), 3)
    pushed = nxt[1] != start[1]
    return {"aid": aid, "score": score,
            "why": f"astar:{'push' if pushed else 'walk'}({expanded[0]}节点)",
            "nodes": int(expanded[0])}


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _save(k, _new_state(k))
        st = _load(k)
    base = aid.split(":", 1)[0]
    if base != "sk_move":
        return {"ok": False, "why": f"未知动作 {aid}"}
    dx, dy = _DIRS.get(aid.split(":", 1)[1], (0, 0))
    walls = {tuple(x) for x in st["walls"]}
    boxes = {tuple(b) for b in st["boxes"]}
    targets = {tuple(t) for t in st["targets"]}
    px, py = st["player"]
    nx, ny = px + dx, py + dy
    w, h = st["w"], st["h"]
    result = ""
    if not (0 <= nx < w and 0 <= ny < h) or (nx, ny) in walls:
        result = "撞墙了，原地不动"
    else:
        st["moves"] += 1
        st["player"] = [nx, ny]
        if (nx, ny) in boxes:
            bx, by = nx + dx, ny + dy
            if not (0 <= bx < w and 0 <= by < h) or (bx, by) in walls \
                    or (bx, by) in boxes:
                result = "推不动（前方被挡）"
            else:
                boxes.discard((nx, ny))
                boxes.add((bx, by))
                st["boxes"] = [list(b) for b in boxes]
                result = f"把箱子推到({bx},{by})"
                if (bx, by) in targets:
                    result += "，上目标点了"
        else:
            result = f"走到({nx},{ny})"
    st["steps"] += 1
    won = done = False
    if {tuple(b) for b in st["boxes"]} == targets:
        done, won = True, True
        result += "；全部箱子就位！这一关通过。"
    elif _deadlocked(st):
        done, result = True, result + "；箱子卡进死角，无 undo——失败"
    elif st["steps"] >= st["max_steps"]:
        done, result = True, result + "；步数耗尽，失败"
    if done:
        import hashlib as _hl
        from ..stages import attempt, report
        rep = report(k, "sokoban", won)
        # 签名强制：新关卡签名与上次相同就重摇（每次刷新必须不同内容）
        for _ in range(8):
            st2 = _new_state(k)
            _sig = _hl.md5(json.dumps([st2["walls"], st2["boxes"],
                                       st2["targets"], st2["w"], st2["h"]],
                                      sort_keys=True).encode()).hexdigest()
            _att = attempt(k, "sokoban", _sig)
            if _att["sig_ok"]:
                break
        _save(k, st2)
        return {"ok": True, "affordance": aid, "result": result,
                "won": won, "run_done": True, "stage": rep["stage"],
                "wins": rep["wins"], "fails": rep["fails"]}
    _save(k, st)
    return {"ok": True, "affordance": aid, "result": result,
            "steps": st["steps"], "pos": st["player"],
            "left": max(0, len([b for b in st["boxes"]
                                if tuple(b) not in targets]))}


def status(k) -> dict:
    st = _load(k) or {}
    return {"steps": st.get("steps"), "max_steps": st.get("max_steps"),
            "stage": st.get("stage"), "pos": st.get("player"),
            "boxes": len(st.get("boxes") or []),
            "targets": len(st.get("targets") or [])}


def current_activity(k) -> str:
    return f"在推箱子第 {(_load(k) or {}).get('stage', 1)} 关"


def decision_ops() -> list[str]:
    return [f"sk_move:{d}" for d in ("u", "d", "l", "r")]


def act_label(act: str) -> str:
    return {"sk_move:u": "上推", "sk_move:d": "下推",
            "sk_move:l": "左推", "sk_move:r": "右推"}.get(act, act)


def render_svg(st: dict) -> str:
    """实时画面：仓库网格（墙/目标/箱/他——箱子未就位标黄，就位标绿）。"""
    w, h = st.get("w", 8), st.get("h", 6)
    cell = 26
    walls = {tuple(x) for x in (st.get("walls") or [])}
    targets = {tuple(t) for t in (st.get("targets") or [])}
    boxes = {tuple(b) for b in (st.get("boxes") or [])}
    px, py = st.get("player") or [0, 0]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w*cell} {h*cell}" '
             f'width="{w*cell}" height="{h*cell}">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    for x in range(w):
        for y in range(h):
            if (x, y) in walls:
                fill, label = "#4a4a55", ""
            elif (x, y) in targets:
                fill, label = "#1f7a3d", "◎"
            else:
                fill, label = "#1e2230", ""
            parts.append(f'<rect x="{x*cell}" y="{y*cell}" width="{cell-2}" '
                         f'height="{cell-2}" fill="{fill}" rx="3"/>')
            if label:
                parts.append(f'<text x="{x*cell+cell/2}" y="{y*cell+cell/2+4}" '
                             f'font-size="12" fill="#7be3a0" text-anchor="middle">{label}</text>')
    for (bx, by) in boxes:
        color = "#43c96b" if (bx, by) in targets else "#d8a53a"
        parts.append(f'<rect x="{bx*cell+3}" y="{by*cell+3}" width="{cell-8}" '
                     f'height="{cell-8}" fill="{color}" rx="4"/>')
    parts.append(f'<circle cx="{px*cell+cell/2}" cy="{py*cell+cell/2}" r="8" fill="#4a9eff"/>')
    parts.append(f'<text x="{px*cell+cell/2}" y="{py*cell+cell/2+4}" font-size="9" '
                 f'fill="#fff" text-anchor="middle">他</text>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='sokoban', label_cn='推箱子')
