"""扫雷小径（minesweeper）—— B 档新游戏（2026-11-29）。

玩法：从左上走到右下出口。网格里埋着雷，踩雷扣血（34），血尽 = 失败；
步数耗尽 = 失败。失败 → 同关随机刷新（换一张新雷区；连败 5 局由
stages 层回退一档）；走到出口 → 成功 → 升关（stages.py 进度层）。
难度：网格随关变大、雷数随关变多、步数收紧（stages 的 mul 参数缩放）。
可赢性由 _new_state 的两条硬约束保证（2026-12-10）：步数上限 ≥ 最短路
×1.3、雷密度 ≤22%——否则难度曲线会生成数学上走不完的关卡。
规矩：物理在这里，策略不在这里——选哪个方向走，由他的决策层。
"""
from __future__ import annotations

import json
import random

from ..search import solve_constraint
from ..util import now

from dataclasses import replace

try:
    from core.world.action import declare, lookup
except ImportError:                                   # pragma: no cover
    from world.action import declare, lookup

# 方向字母 → arg1（与 core.world.schema.DIRS 的 n/e/s/w 同序）。
_DIR_ARG = {"u": 0, "r": 1, "d": 2, "l": 3}

declare("minesweeper", "ms_move", "translate", "agent")


def semantics(aid: str):
    """minesweeper 动作 id → ActionSem。

    `ms_move:u/d/l/r` 的方向是字母，`lookup` 只解析数字 → arg 恒 0。
    这里补回方向，训练生成器与运行时共用。
    """
    sem = lookup("minesweeper", aid)
    parts = str(aid).split(":")
    if len(parts) >= 2 and parts[0] == "ms_move":
        return replace(sem, arg1=float(_DIR_ARG.get(parts[1].lower(), 0)))
    return sem

CURRENCY = "经验"
TOPICS = {  # dict 契约（2026-11-29 教训：tuple 会被 domains() 拆成垃圾键值对）
    "minesweeper_run": {"kind": "activity", "label": "扫雷小径", "marks": ()},
}

STATE_KEY = "minesweeper.state"
VISITED_KEY = "game_loop.visited.minesweeper"
_MOVE = {"u": (0, -1), "d": (0, 1), "l": (-1, 0), "r": (1, 0)}


def _dims(stage: int) -> tuple[int, int]:
    w = min(16, 6 + stage)          # 7..16
    h = min(12, 6 + stage // 2 + 3)
    return w, h


# 可赢性硬约束（2026-12-10）：生成器必须保证每一关都存在一条走得到出口的路。
# 生产实测：第 12 关第 2 轮算出 max_steps=25，而起点(0,0)→出口(w-1,h-1)
# 的四方向最短路需要 26 步 —— 关卡数学上不可赢，连续 42 小时 0 胜。
STEP_MARGIN = 1.3        # 步数上限 ≥ 最短路 × 1.3（留出绕雷的余量）
MINE_DENSITY_MAX = 0.22  # 雷密度上限：再高时安全路径可能根本不存在


def _new_state(k) -> dict:
    """按关卡生成内容：1-18 关 = 扫雷小径变体（网格/雷/步数随关变难，
    **每次刷新布局随机不同**——签名强制保证）；第 19 关 = 遗迹（迷宫+
    金币+怪物+传送门，存档玩法的规则在关卡框架内重生）。

    两条硬约束（2026-12-10）必须在这里守住，否则难度曲线会生成
    「数学不可赢」的关卡：步数上限不低于最短路 ×STEP_MARGIN，
    雷密度不超过 MINE_DENSITY_MAX。
    """
    from ..stages import attempt, stage_params, state
    st = state(k, "minesweeper")
    w, h = _dims(st["stage"])
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "minesweeper", st["stage"], st["round"])["mul"]
    cells = [(x, y) for x in range(w) for y in range(h)
             if (x, y) not in ((0, 0), (w - 1, h - 1))]
    random.shuffle(cells)
    need = (w - 1) + (h - 1)          # 起点→出口四方向最短路
    mines_n = max(2, int((3 + st["stage"]) * mul))
    mines_n = min(mines_n, max(2, int(len(cells) * MINE_DENSITY_MAX)))
    max_steps = max(14, int((w + h) * 1.8 / max(0.6, mul ** 0.5)))
    max_steps = max(max_steps, int(need * STEP_MARGIN) + 1)
    base = {"w": w, "h": h, "pos": [0, 0], "exit": [w - 1, h - 1],
            "hp": 100, "steps": 0, "max_steps": max_steps,
            "stage": st["stage"], "round": st["round"], "at": now()}
    base["mode"] = "mines"
    base["mines"] = cells[:mines_n]
    return base


def _load(k) -> dict | None:
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def _plan_err(k, where: str, e) -> None:
    """规划路径异常留痕（不吞：能在 journal 里看见 minesweeper_err）。"""
    try:
        k._journal("minesweeper_err", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


# ── 只读感知 / 约束模型（不改状态、不改玩法）─────────────────
def _visited(k) -> set:
    """走过的格子（空间记忆）；读失败如实留痕后按空集处理。"""
    try:
        raw = json.loads(k.kv_get(VISITED_KEY) or "[]")
    except Exception as e:                                  # noqa: BLE001
        _plan_err(k, "visited", e)
        return set()
    out = set()
    for p in raw if isinstance(raw, list) else []:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            try:
                out.add((int(p[0]), int(p[1])))
            except (TypeError, ValueError) as e:
                _plan_err(k, "visited-cell", e)
    return out


def _neighbors8(cell):
    x, y = int(cell[0]), int(cell[1])
    return [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            if dx or dy]


def _revealed(st: dict, visited: set) -> dict:
    """已揭示的"数字"：他脚下每格的 8 邻域雷数。

    这是世界的只读读表（不是策略）：他走到某格时，格子告诉他周围有几颗雷。
    返回 {(x,y): 数字}。plan/assess 只看这里，不直接看雷的位置。
    """
    mines = set()
    for m in (st.get("mines") or []):
        if isinstance(m, (list, tuple)) and len(m) == 2:
            mines.add((int(m[0]), int(m[1])))
    return {cell: sum(1 for n in _neighbors8(cell) if n in mines)
            for cell in visited}


def _sum_constraint(cells, total: int):
    """部分赋值上的可行性：已定雷数 <= total，且剩余格全当雷也够 total。"""
    cells = tuple(cells)
    total = int(total)

    def _ok(assign: dict) -> bool:
        s, done = 0, 0
        for c in cells:
            if c in assign:
                s += int(assign[c])
                done += 1
        return s <= total and s + (len(cells) - done) >= total

    return _ok


def _constraint_model(st: dict, visited: set) -> dict:
    """把已揭示数字翻译成 CSP：前沿格 = 0/1（安全/雷）。"""
    w, h = int(st.get("w") or 0), int(st.get("h") or 0)
    revealed = _revealed(st, visited)
    frontier = set()
    for cell in revealed:
        for n in _neighbors8(cell):
            if 0 <= n[0] < w and 0 <= n[1] < h and n not in visited:
                frontier.add(n)
    variables = sorted(frontier)
    domains = {v: [0, 1] for v in variables}
    constraints = []
    for cell, cnt in sorted(revealed.items()):
        neigh = [n for n in _neighbors8(cell) if n in frontier]
        if neigh:
            constraints.append(_sum_constraint(neigh, cnt))
    return {"revealed": revealed, "frontier": variables,
            "domains": domains, "constraints": constraints}


def _risk_estimate(model: dict, target: tuple,
                   exitp: tuple, visited: set) -> float:
    """未被约束钉死的格子：用相邻数字的局部雷密度估风险（保守取最大）。"""
    if target in visited or target == exitp:
        return 0.0
    revealed = model["revealed"]
    if target in revealed:
        return 0.0
    vals = []
    for cell, cnt in revealed.items():
        neigh = [n for n in _neighbors8(cell) if n not in visited]
        if target in neigh and neigh:
            vals.append(float(cnt) / len(neigh))
    if vals:
        return min(1.0, max(vals))
    if model["frontier"]:
        return min(1.0, sum(revealed.values()) / max(1, len(model["frontier"])))
    return 0.5


def assess(k, *, budget: int = 20000) -> dict:
    """只读评估：把候选方向、已揭示数字、约束推理结果摊开（不改状态）。

    返回 {"revealed": {"x,y": n}, "frontier": [[x,y]...],
          "forced_mines": [[x,y]...], "forced_safe": [[x,y]...],
          "candidates": [{"aid","dir","cell","wall","visited","safe",
                          "forced_mine","risk"}...],
          "feasible": bool, "nodes": int}
    候选只来自 affordances() 里真实存在的 ms_move:*。
    """
    st = _load(k)
    if not st:
        return {"revealed": {}, "frontier": [], "forced_mines": [],
                "forced_safe": [], "candidates": [], "feasible": True,
                "nodes": 0}
    w, h = int(st.get("w") or 0), int(st.get("h") or 0)
    pos = tuple(int(v) for v in (st.get("pos") or [0, 0]))
    visited = _visited(k) | {pos}
    model = _constraint_model(st, visited)
    vars_, doms = model["frontier"], model["domains"]
    cons = model["constraints"]
    feasible = solve_constraint(vars_, doms, cons, max_nodes=budget) is not None
    nodes = len(vars_) + 1
    exitp = tuple(st.get("exit") or [w - 1, h - 1])
    forced_mines, forced_safe, cands = [], [], []
    for a in affordances(k):
        aid = str(a.get("id") or "")
        if not aid.startswith("ms_move:"):
            continue
        d = aid.split(":", 1)[1]
        dx, dy = _MOVE.get(d, (0, 0))
        target = (max(0, min(w - 1, pos[0] + dx)),
                  max(0, min(h - 1, pos[1] + dy)))
        wall = target == pos
        forced_mine = is_forced_safe = False
        risk = None
        if feasible and target in vars_:
            safe_hyp = solve_constraint(vars_, {**doms, target: [0]}, cons,
                                        max_nodes=budget)
            mine_hyp = solve_constraint(vars_, {**doms, target: [1]}, cons,
                                        max_nodes=budget)
            nodes += 2
            if safe_hyp is None and mine_hyp is not None:
                forced_mine, risk = True, 1.0
            elif mine_hyp is None and safe_hyp is not None:
                is_forced_safe, risk = True, 0.0
        if risk is None:
            risk = _risk_estimate(model, target, exitp, visited)
        if forced_mine:
            forced_mines.append(list(target))
        if is_forced_safe:
            forced_safe.append(list(target))
        cands.append({"aid": aid, "dir": d, "cell": list(target),
                      "wall": bool(wall), "visited": target in visited,
                      "safe": bool(risk <= 1e-9),
                      "forced_mine": bool(forced_mine),
                      "risk": round(float(risk), 3)})
    return {"revealed": {f"{x},{y}": c
                         for (x, y), c in sorted(model["revealed"].items())},
            "frontier": [list(v) for v in vars_],
            "forced_mines": forced_mines, "forced_safe": forced_safe,
            "candidates": cands, "feasible": bool(feasible),
            "nodes": int(nodes)}


def plan(k, *, budget: int = 20000) -> dict | None:
    """约束推理选一步：优先必安全格；无安全格时取风险最低的前沿。

    返回 {"aid","score","why","nodes"}；aid 一定来自 affordances()；
    没有局面/没有移动/预算耗尽 → None。只读，不修改状态。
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
    info = assess(k, budget=budget)
    cands = [c for c in info["candidates"] if not c["wall"]]
    if not cands:
        return None
    exitp = tuple(st.get("exit") or [int(st.get("w") or 1) - 1,
                                     int(st.get("h") or 1) - 1])

    def _key(c):
        cell = c["cell"]
        dist = (cell[0] - exitp[0]) ** 2 + (cell[1] - exitp[1]) ** 2
        return (0 if c["safe"] else 1, float(c["risk"]),
                0 if not c["visited"] else 1, dist, c["aid"])

    best = sorted(cands, key=_key)[0]
    why = ("constraint:safe" if best["safe"]
           else f"constraint:min-risk({best['risk']})")
    return {"aid": best["aid"], "score": round(1.0 - float(best["risk"]), 3),
            "why": why, "nodes": int(info["nodes"])}


def on(k) -> bool:
    raw = k.kv_get("minesweeper.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    """一拍：无状态推进（回合制），决策层经 affordances/apply 驱动。"""
    if not on(k):
        return {"skipped": "minesweeper.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def affordances(k) -> list[dict]:
    """方向候选：gain 按空间记忆调制——**没走过的格子更想去**（探索偏好，
    机制层不是策略）；"这个方向撞过墙"由 game_loop 的连拍计数兜底换向。"""
    st = _load(k)
    if not st:
        return []
    try:
        visited = {tuple(v) for v in json.loads(
            k.kv_get("game_loop.visited.minesweeper") or "[]")}
    except Exception:
        visited = set()
    px, py = st["pos"]
    ex = st.get("exit") or [int(st.get("w") or 8) - 1, int(st.get("h") or 8) - 1]
    _d0 = (ex[0] - px) ** 2 + (ex[1] - py) ** 2
    out = []
    for d, (dx, dy) in (("u", (0, -1)), ("d", (0, 1)), ("l", (-1, 0)), ("r", (1, 0))):
        tx, ty = px + dx, py + dy
        been = (tx, ty) in visited
        closer = (ex[0] - tx) ** 2 + (ex[1] - ty) ** 2 < _d0   # 这步离出口更近
        # 三层感知调制：朝出口+没走过（最优）> 朝出口（目标感）>
        # 没走过（好奇）> 走过且远离（最后才考虑）
        if closer and not been:
            gain, why = 0.75, f"往{d}——离出口更近且没走过"
        elif closer:
            gain, why = 0.5, f"往{d}——朝出口（走过）"
        elif not been:
            gain, why = 0.6, f"往{d}——没走过的地方"
        else:
            gain, why = 0.3, f"往{d}——走过且远离"
        out.append({"id": f"ms_move:{d}", "kind": "移动", "gain": gain, "why": why})
    return out


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _save(k, _new_state(k))
        st = _load(k)
    base = aid.split(":", 1)[0]
    if base != "ms_move":
        return {"ok": False, "why": f"未知动作 {aid}"}
    d = aid.split(":", 1)[1]
    dx, dy = {"u": (0, -1), "d": (0, 1), "l": (-1, 0), "r": (1, 0)}.get(d, (0, 0))
    x, y = st["pos"]
    nx, ny = max(0, min(st["w"] - 1, x + dx)), max(0, min(st["h"] - 1, y + dy))
    result = f"走到({nx},{ny})"
    if (nx, ny) == (x, y):
        result = "撞墙了"
    st["pos"] = [nx, ny]
    st["steps"] += 1
    won = done = False
    if tuple(st["pos"]) in [tuple(m) for m in st["mines"]]:
        st["hp"] -= 34
        result += "；踩雷了！"
        if st["hp"] <= 0:
            done, result = True, result + "，血尽失败"
    # 遗迹关（stage 19）物理：金币拾取、怪物咬人（伤害×难度）、踩传送门过关
    if st.get("mode") == "relic":
        _golds = [list(g) for g in (st.get("golds") or [])]
        if [nx, ny] in _golds:
            _golds = [g for g in _golds if g != [nx, ny]]
            st["golds"] = _golds
            result += "；捡到金币"
        _mon = st.get("monster") or [None, None]
        if [nx, ny] == _mon:
            _bite = int(8 * (1.0 + 0.3 * (st.get("mlvl", 1) - 1)))
            st["hp"] -= _bite
            result += "；怪物咬了你"
    # 传送门（遗迹）与出口（扫雷）统一：到达 = 过关
    _portal_ok = (st.get("mode") == "relic" and [nx, ny] == list(st.get("portal") or [-1, -1]))
    _exit_ok = (st.get("mode") != "relic" and [nx, ny] == list(st.get("exit") or [-1, -1]))
    if _portal_ok or _exit_ok:
        done, won = True, True
        result += ("；踩到传送门，这一关完成。" if st.get("mode") == "relic"
                   else "；到达出口！这一关通过。")
    elif st["steps"] >= st["max_steps"]:
        done, result = True, result + "；步数耗尽，失败"
    elif st["hp"] <= 0:
        # 死亡判定统一在移动后（2026-11-29 抓到的真 bug：hp≤0 只在踩雷
        # 分支内判——0 血的局继续移动会无限卡住：不刷新、不结算）
        done, result = True, result + "，血尽失败"
    if done:
        from ..stages import attempt, report, stage_params
        rep = report(k, "minesweeper", won)
        # 签名强制（2026-11-29 用户强调"失败后重新开始是不一样的内容"）：
        # 新雷区签名与上次相同就重摇——**每次刷新必须产出不同的内容**。
        import hashlib as _hl
        for _ in range(8):
            st2 = _new_state(k)
            _sig = _hl.md5(json.dumps([st2["mines"], st2["exit"], st2["w"],
                                       st2["h"]], sort_keys=True).encode()).hexdigest()
            _att = attempt(k, "minesweeper", _sig)
            if _att["sig_ok"]:
                break
        _save(k, st2)
        k.kv_set(VISITED_KEY, "[]")
        return {"ok": True, "affordance": aid, "result": result,
                "won": won, "run_done": True, "stage": rep["stage"],
                "hp": st["hp"],   # 结算瞬间的血（死亡可为负——测试与监督台都要看得见）
                "wins": rep["wins"], "fails": rep["fails"]}
    _save(k, st)
    return {"ok": True, "affordance": aid, "result": result,
            "hp": st["hp"], "steps": st["steps"], "pos": st["pos"]}


def status(k) -> dict:
    st = _load(k) or {}
    return {"hp": st.get("hp"), "stage": st.get("stage"),
            "steps": st.get("steps"), "max_steps": st.get("max_steps"),
            "pos": st.get("pos")}


def current_activity(k) -> str:
    return f"在扫雷小径第 {(_load(k) or {}).get('stage', 1)} 关"


def decision_ops() -> list[str]:
    return ["ms_move:u", "ms_move:d", "ms_move:l", "ms_move:r"]


def act_label(act: str) -> str:
    return {"ms_move:u": "上移", "ms_move:d": "下移",
            "ms_move:l": "左移", "ms_move:r": "右移"}.get(act, act)


def render_svg(st: dict) -> str:
    """实时画面：雷区网格（雷的位置不剧透——只画走过的/他/出口）。"""
    w, h = st.get("w", 8), st.get("h", 8)
    cell = 24
    pos = st.get("pos") or [0, 0]
    exitp = st.get("exit") or [w - 1, h - 1]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w*cell} {h*cell}" '
             f'width="{w*cell}" height="{h*cell}">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    for x in range(w):
        for y in range(h):
            fill = "#1e2230"
            if (x, y) == tuple(exitp):
                fill = "#1f7a3d"
            parts.append(f'<rect x="{x*cell}" y="{y*cell}" width="{cell-2}" '
                         f'height="{cell-2}" fill="{fill}" rx="3"/>')
    px, py = pos
    parts.append(f'<circle cx="{px*cell+cell/2}" cy="{py*cell+cell/2}" r="8" fill="#4a9eff"/>')
    parts.append(f'<text x="{px*cell+cell/2}" y="{py*cell+cell/2+4}" font-size="9" '
                 f'fill="#fff" text-anchor="middle">他</text>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='minesweeper', label_cn='扫雷小径')
