"""4×4 数独（sudoku4）—— 逻辑推理类新游戏（2026-11-30）。

玩法：4×4 宫格（2×2 宫）。生成器从完整解挖洞、每挖一格用求解器验证
**唯一解**，关数升挖得越多。动作 = 对空格填数字 1-4（fill:r:c:v）；
填错（与唯一解不符）记错误次数，3 错失败 → 同关随机刷新；
全部填对 → 成功 → 升关（stages.py 进度层）。步数超限也失败。
规矩：物理在这里，策略不在这里——哪个格填几，由他的决策层。
"""
from __future__ import annotations

import json
import random

from ..util import now

CURRENCY = "经验"
TOPICS = {  # dict 契约（tuple 会被 domains() 拆成垃圾键值对）
    "sudoku4_run": {"kind": "activity", "label": "4×4数独", "marks": ()},
}

STATE_KEY = "sudoku4.state"
MAX_ERRORS = 3


# ── 生成：完整解 + 唯一解挖洞 ──

def _base_solution() -> list:
    """规范完整解（行平移构造，天然满足行列宫约束）。"""
    return [[1, 2, 3, 4],
            [3, 4, 1, 2],
            [2, 1, 4, 3],
            [4, 3, 2, 1]]


def _shuffle_solution(rng: random.Random) -> list:
    """数字替换 + 带内行/列交换 + 带交换 + 转置（全保持有效）。"""
    g = [row[:] for row in _base_solution()]
    perm = list(range(1, 5))
    rng.shuffle(perm)
    mapping = {i + 1: perm[i] for i in range(4)}
    g = [[mapping[v] for v in row] for row in g]
    bands = [[0, 1], [2, 3]]
    if rng.getrandbits(1):
        bands[0].reverse()
    if rng.getrandbits(1):
        bands[1].reverse()
    if rng.getrandbits(1):
        bands.reverse()
    g = [g[r] for band in bands for r in band]
    stacks = [[0, 1], [2, 3]]
    if rng.getrandbits(1):
        stacks[0].reverse()
    if rng.getrandbits(1):
        stacks[1].reverse()
    if rng.getrandbits(1):
        stacks.reverse()
    cols = [c for st in stacks for c in st]
    g = [[row[c] for c in cols] for row in g]
    if rng.getrandbits(1):
        g = [list(row) for row in zip(*g)]
    return g


def _count_solutions(grid: list, limit: int = 2) -> int:
    """回 tray 计解数（4×4 极小，截断到 limit 即止）。"""
    n = 0

    def ok(g, r, c, v):
        for i in range(4):
            if g[r][i] == v or g[i][c] == v:
                return False
        br, bc = (r // 2) * 2, (c // 2) * 2
        for i in range(br, br + 2):
            for j in range(bc, bc + 2):
                if g[i][j] == v:
                    return False
        return True

    def solve(g):
        nonlocal n
        for r in range(4):
            for c in range(4):
                if g[r][c] == 0:
                    for v in range(1, 5):
                        if ok(g, r, c, v):
                            g[r][c] = v
                            solve(g)
                            g[r][c] = 0
                            if n >= limit:
                                return
                    return
        n += 1

    solve([row[:] for row in grid])
    return n


def _dig(sol: list, target_holes: int, rng: random.Random) -> list:
    """挖洞到目标格数，每步保持唯一解（挖不动的格子跳过）。"""
    grid = [row[:] for row in sol]
    cells = [(r, c) for r in range(4) for c in range(4)]
    rng.shuffle(cells)
    holes = 0
    for r, c in cells:
        if holes >= target_holes:
            break
        keep = grid[r][c]
        grid[r][c] = 0
        if _count_solutions(grid) == 1:
            holes += 1
        else:
            grid[r][c] = keep
    return grid


def _new_state(k) -> dict:
    """按关卡生成谜题：关数越高挖得越多（难度 mul 缩放），
    **签名去重保证每次刷新内容不同**。

    可复现：kv 设了 `sudoku4.seed` 时按 base+局号派生；没设则 `random.Random()`
    走 OS 熵（生产行为不变）。训练数据生成必须设，否则同一个 seed 两次跑出不同谜面
    （实测 next_top1 抖 0.39 vs 0.41，已把 L0 的 sudoku4 缺口噪声化）。
    """
    from ..stages import attempt, stage_params, state
    st = state(k, "sudoku4")
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "sudoku4", st["stage"], st["round"])["mul"]
    target = min(10, max(3, int((3 + st["stage"]) * min(mul, 1.8))))
    seed = None
    base = k.kv_get("sudoku4.seed")
    if base not in (None, ""):
        try:
            n = int(k.kv_get("sudoku4.seed_n") or 0)
            seed = int(base) + n
            k.kv_set("sudoku4.seed_n", str(n + 1))
        except (TypeError, ValueError):
            seed = None
    rng = random.Random(seed)
    sol = _shuffle_solution(rng)
    grid = _dig(sol, target, rng)
    return {"sol": sol, "grid": grid, "errors": 0, "steps": 0,
            "max_steps": 16 + target, "stage": st["stage"],
            "round": st["round"], "at": now()}


def _load(k) -> dict | None:
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def _refresh(k) -> dict:
    """失败后同关随机刷新（签名去重：谜面必须与上一局不同）。"""
    import hashlib as _hl
    from ..stages import attempt
    st2 = _new_state(k)
    for _ in range(8):
        sig = _hl.md5(json.dumps(st2["grid"], sort_keys=True).encode()).hexdigest()
        att = attempt(k, "sudoku4", sig)
        if att["sig_ok"]:
            break
        st2 = _new_state(k)
    _save(k, st2)
    return st2


def _finish(k, won: bool, result: str, extra: dict | None = None) -> dict:
    from ..stages import report
    rep = report(k, "sudoku4", won)
    _refresh(k)
    out = {"ok": True, "result": result, "won": won, "run_done": True,
           "stage": rep["stage"], "wins": rep["wins"], "fails": rep["fails"]}
    if extra:
        out.update(extra)
    return out


def on(k) -> bool:
    raw = k.kv_get("sudoku4.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "sudoku4.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    grid = st["grid"]
    out = []
    for r in range(4):
        for c in range(4):
            if grid[r][c] == 0:
                for v in range(1, 5):
                    out.append({"id": f"fill:{r}:{c}:{v}", "kind": "填数",
                                "gain": 0.5, "why": f"({r},{c}) 填 {v}"})
    return out


def _candidate_values(grid: list, r: int, c: int) -> list:
    """该格在当前局面下局部合法的数字（行/列/2×2 宫去重）。"""
    used = set()
    for i in range(4):
        used.add(grid[r][i])
        used.add(grid[i][c])
    br, bc = (r // 2) * 2, (c // 2) * 2
    for i in range(br, br + 2):
        for j in range(bc, bc + 2):
            used.add(grid[i][j])
    return [v for v in range(1, 5) if v not in used]


class _BudgetDone(Exception):
    """内部信号：枚举节点超预算（只在模块内捕获）。"""


def _all_solutions(grid: list, budget: int):
    """回溯枚举全部解（4×4 至多 288 个），返回 (solutions|None, nodes)。"""
    work = [row[:] for row in grid]
    sols = []
    nodes = [0]

    def rec():
        nodes[0] += 1
        if nodes[0] > budget:
            raise _BudgetDone
        pos = None
        for r in range(4):
            for c in range(4):
                if work[r][c] == 0:
                    pos = (r, c)
                    break
            if pos is not None:
                break
        if pos is None:
            sols.append([row[:] for row in work])
            return
        r, c = pos
        for v in _candidate_values(work, r, c):
            work[r][c] = v
            rec()
            work[r][c] = 0

    try:
        rec()
    except _BudgetDone:
        return None, nodes[0]
    return sols, nodes[0]


def _plan_err(k, where: str, e) -> None:
    """规划路径异常留痕（不吞：journal 里能看见 sudoku4_err）。"""
    try:
        k._journal("sudoku4_err", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def plan(k, *, budget: int = 20000) -> dict | None:
    """约束传播/回溯，返回一个**必然安全**的填数（纯只读）。

    安全 = 该空格在**所有**合法解里取同一个值（不依赖随机）。优先选
    局部候选最少的格。无空格 / 无必然安全格 / 无解 / 超预算 → None；
    aid 一定来自 affordances()。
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
    grid = [row[:] for row in st["grid"]]
    empties = [(r, c) for r in range(4) for c in range(4) if grid[r][c] == 0]
    if not empties:
        return None
    sols, nodes = _all_solutions(grid, budget)
    if not sols:
        return None
    aid_set = {a["id"] for a in affordances(k)}
    best = None
    for r, c in empties:
        vals = {sol[r][c] for sol in sols}
        if len(vals) != 1:                 # 不同解里取值不同 → 不保证安全
            continue
        ncand = len(_candidate_values(grid, r, c))
        if best is None or (ncand, r, c) < best[0]:
            best = ((ncand, r, c), r, c, next(iter(vals)), ncand)
    if best is None:
        return None
    _key, r, c, v, ncand = best
    aid = f"fill:{r}:{c}:{v}"
    if aid not in aid_set:
        return None
    score = round(1.0 - (ncand - 1) / 3.0, 3)
    why = ("propagate:forced" if ncand == 1
           else f"backtrack:agreed({len(sols)}解)")
    return {"aid": aid, "score": score, "why": why, "nodes": int(nodes)}


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _refresh(k)
        st = _load(k)
    if not aid.startswith("fill:"):
        return {"ok": False, "why": f"未知动作 {aid}"}
    try:
        _, r, c, v = aid.split(":")
        r, c, v = int(r), int(c), int(v)
    except Exception:
        return {"ok": False, "why": f"动作格式不对 {aid}"}
    if not (0 <= r < 4 and 0 <= c < 4 and 1 <= v <= 4):
        return {"ok": False, "why": f"坐标/数字越界 {aid}"}
    grid = st["grid"]
    if grid[r][c] != 0:
        return {"ok": True, "affordance": aid, "result": "这一格已经填过了",
                "errors": st["errors"], "steps": st["steps"]}
    st["steps"] += 1
    if v != st["sol"][r][c]:
        st["errors"] += 1
        if st["errors"] >= MAX_ERRORS:
            return _finish(k, False,
                           f"填错了 {MAX_ERRORS} 次，失败")
        _save(k, st)
        return {"ok": True, "affordance": aid, "result": f"填错了（{v} 与行列宫冲突）",
                "errors": st["errors"], "steps": st["steps"]}
    grid[r][c] = v
    if all(grid[i][j] != 0 for i in range(4) for j in range(4)):
        return _finish(k, True, "数独完成！", {"errors": st["errors"]})
    if st["steps"] >= st["max_steps"]:
        return _finish(k, False, "步数耗尽，失败")
    _save(k, st)
    left = sum(1 for i in range(4) for j in range(4) if grid[i][j] == 0)
    return {"ok": True, "affordance": aid, "result": f"填入 {v}，还剩 {left} 格",
            "errors": st["errors"], "steps": st["steps"]}


def status(k) -> dict:
    st = _load(k) or {}
    grid = st.get("grid") or []
    left = sum(1 for i in range(4) for j in range(4)
               if i < len(grid) and j < len(grid[i]) and grid[i][j] == 0)
    return {"stage": st.get("stage"), "left": left, "errors": st.get("errors"),
            "steps": st.get("steps"), "max_steps": st.get("max_steps")}


def current_activity(k) -> str:
    return f"在做 4×4 数独第 {(_load(k) or {}).get('stage', 1)} 关"


def decision_ops() -> list[str]:
    return ["fill:r:c:v"]


def act_label(act: str) -> str:
    return "填数" if act.startswith("fill:") else act


def render_svg(st: dict) -> str:
    """实时画面：4×4 宫格 + 已填数字。"""
    cell = 44
    W = H = 4 * cell
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
             f'width="{W}" height="{H}">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    for r in range(4):
        for c in range(4):
            box = (r // 2 + c // 2) % 2 == 0
            parts.append(f'<rect x="{c*cell+2}" y="{r*cell+2}" '
                         f'width="{cell-4}" height="{cell-4}" '
                         f'fill="{"#1e2230" if box else "#232838"}" rx="4" '
                         f'stroke="#39415c" stroke-width="1"/>')
    grid = st.get("grid") or []
    for r in range(min(4, len(grid))):
        for c in range(min(4, len(grid[r]))):
            v = grid[r][c]
            if v:
                cx, cy = c * cell + cell / 2, r * cell + cell / 2 + 6
                parts.append(f'<text x="{cx}" y="{cy}" font-size="22" '
                             f'fill="#e8e8e8" text-anchor="middle">{v}</text>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='sudoku4', label_cn='数独')
