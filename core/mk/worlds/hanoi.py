"""汉诺塔（hanoi）—— 逻辑推理类新游戏（2026-11-30）。

玩法：3 柱 N 盘（N = 3 + 关数//6，封顶 6），把全部盘子从第 0 柱
搬到第 2 柱。动作 = mv:from:to（校验：目标柱顶必须比移动盘大）。
步数限制 = 最优步数 (2^N-1) 的 1.5 倍（难度 mul 收紧）；超限失败
→ 同关随机刷新；成功 → 升关；用最优步数完成 = 满分级（perfect 标记）。
规矩：物理在这里，策略不在这里——移哪盘去哪柱，由他的决策层。
"""
from __future__ import annotations

import json
import random

from ..search import bfs
from ..util import now

from dataclasses import replace

try:
    from core.world.action import declare, lookup
except ImportError:                                   # pragma: no cover
    from world.action import declare, lookup

declare("hanoi", "mv", "place", "coord")


def semantics(aid: str):
    """hanoi 动作 id → ActionSem。

    `mv:from:to` 经 `lookup` 只把 from 写进 arg1，同一源柱的三个动作会撞在
    一起。这里编码成 arg1 = from*3 + to（3 柱 → 0..8，正好落在 arg 取值域），
    训练生成器与运行时共用。
    """
    sem = lookup("hanoi", aid)
    parts = str(aid).split(":")
    if len(parts) >= 3 and parts[0] == "mv":
        try:
            f, t = int(parts[1]), int(parts[2])
        except ValueError:
            return sem
        return replace(sem, arg1=float(f * 3 + t), arg2=float(t))
    return sem

CURRENCY = "经验"
TOPICS = {  # dict 契约（tuple 会被 domains() 拆成垃圾键值对）
    "hanoi_run": {"kind": "activity", "label": "汉诺塔", "marks": ()},
}

STATE_KEY = "hanoi.state"


def _disks(stage: int) -> int:
    return min(6, 3 + stage // 6)


def _seed_from_kv(k) -> int | None:
    """数据生成时 gen_world 会写 `hanoi.seed` / `hanoi.seed_n`；

    每次新局用 base+局号派生子种子并自增，这样局内刷新也可复现。
    没设 kv 时返回 None（生产/旧调用保持原行为）。
    """
    base = k.kv_get("hanoi.seed")
    if base in (None, ""):
        return None
    try:
        n = int(k.kv_get("hanoi.seed_n") or 0)
        k.kv_set("hanoi.seed_n", str(n + 1))
        return int(base) + n
    except (TypeError, ValueError):
        return None


def _new_state(k, seed: int | None = None) -> dict:
    """按关卡生成：盘数随关升（3..6）；步数限额 = 最优 1.5 倍再被
    难度 mul 收紧（不低于最优+1）。

    可复现（T1）：给了 seed（或 kv `hanoi.seed`）时，用 seeded RNG 生成
    **随机合法初始局面**（每盘随机选一柱，柱内大在下）——仍满足规则、仍可解
    （三柱汉诺塔状态图连通，任意合法局面到目标的最短距离 ≤ 2^n-1 = opt），
    且扰动直接进入 `ents_hanoi`（盘所在柱/层/编号），不同 seed 编码不同。
    没有 seed 时保持历史初始局面（全部在第 0 柱），生产/旧测试逐位不变。
    """
    from ..stages import attempt, stage_params, state
    st = state(k, "hanoi")
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "hanoi", st["stage"], st["round"])["mul"]
    n = _disks(st["stage"])
    opt = (1 << n) - 1
    max_moves = max(opt + 1, int(1.5 * opt / max(1.0, mul ** 0.3)))
    if seed is None:
        seed = _seed_from_kv(k)
    if seed is None:
        # 生产/旧调用：初始局面恒定，颜色扰动仍走全局 random（行为不变）
        pegs = [list(range(n, 0, -1)), [], []]
        tint = random.sample(range(1, 9), n)
    else:
        rng = random.Random(int(seed))
        # 随机合法初始局面：每盘随机落到一柱，柱内自然保持「大在下」
        pegs = [[], [], []]
        for disk in range(n, 0, -1):
            pegs[rng.randrange(3)].append(disk)
        if len(pegs[2]) == n:            # 别一开局就是通关态
            pegs[2].pop()                # 末尾是最小的盘
            pegs[rng.randrange(2)].append(1)
        tint = rng.sample(range(1, 9), n)     # 每盘一个颜色编号（仅外观）
    return {"n": n, "pegs": pegs, "tint": tint, "steps": 0,
            "max_moves": max_moves, "opt": opt,
            "stage": st["stage"], "round": st["round"], "at": now()}


def _load(k) -> dict | None:
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def _refresh(k) -> dict:
    """失败后同关随机刷新（签名去重：步数限额/颜色扰动随刷新变化）。"""
    import hashlib as _hl
    from ..stages import attempt

    def _sig(x: dict) -> str:
        return _hl.md5(json.dumps([x["pegs"], x["tint"], x["max_moves"]],
                                  sort_keys=True).encode()).hexdigest()

    # 去重基准必须是**刚失败的那个局面**：只和课程账本的 last_sig 比会漏，
    # 因为账本记的是上一次 attempt 的局面，不一定是当前这一局。
    # 实测 3 盘时 tint 撞车概率约 1/400（400 次里 1 次刷新出同一颜色），
    # 曾让 test_v213「失败后必须刷新出不同内容」偶发失败。
    old = _load(k)
    old_sig = _sig(old) if old and all(c in old for c in ("pegs", "tint", "max_moves")) else ""
    st2 = _new_state(k)
    for _ in range(8):
        if _sig(st2) != old_sig:
            break
        st2 = _new_state(k)
    attempt(k, "hanoi", _sig(st2))
    _save(k, st2)
    return st2


def _finish(k, won: bool, result: str, extra: dict | None = None) -> dict:
    from ..stages import report
    rep = report(k, "hanoi", won)
    _refresh(k)
    out = {"ok": True, "result": result, "won": won, "run_done": True,
           "stage": rep["stage"], "wins": rep["wins"], "fails": rep["fails"]}
    if extra:
        out.update(extra)
    return out


def on(k) -> bool:
    raw = k.kv_get("hanoi.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "hanoi.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def _legal(st: dict) -> list:
    out = []
    pegs = st["pegs"]
    for f in range(3):
        if not pegs[f]:
            continue
        top = pegs[f][-1]
        for t in range(3):
            if t == f:
                continue
            if not pegs[t] or pegs[t][-1] > top:
                out.append((f, t))
    return out


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    return [{"id": f"mv:{f}:{t}", "kind": "搬盘", "gain": 0.5,
             "why": f"第 {f} 柱顶盘搬到第 {t} 柱"}
            for f, t in _legal(st)]


def _plan_err(k, where: str, e) -> None:
    """规划路径异常留痕（不吞：journal 里能看见 hanoi_err）。"""
    try:
        k._journal("hanoi_err", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def plan(k, *, budget: int = 20000) -> dict | None:
    """BFS 求最优下一步（纯只读）。

    状态 = 三柱的元组；邻居 = 合法搬盘；目标是全部盘在第 2 柱。
    返回 {"aid","score","why","nodes"}；aid 一定来自 affordances()；
    已通关 / 无解 / 超预算 → None。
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
    n = int(st["n"])
    start = tuple(tuple(p) for p in st["pegs"])
    goal_state = ((), (), tuple(range(n, 0, -1)))
    if start == goal_state:
        return None

    def neighbors(state):
        out = []
        for f in range(3):
            if not state[f]:
                continue
            top = state[f][-1]
            for t in range(3):
                if t == f:
                    continue
                if not state[t] or state[t][-1] > top:
                    p = [list(peg) for peg in state]
                    p[t].append(p[f].pop())
                    out.append(tuple(tuple(peg) for peg in p))
        return out

    expanded = [0]

    def counted(state):
        expanded[0] += 1
        return neighbors(state)

    path = bfs(start, counted, lambda s: s == goal_state, max_nodes=budget)
    if not path or len(path) < 2:
        return None
    before, after = path[0], path[1]
    f = next((i for i in range(3) if len(after[i]) == len(before[i]) - 1), None)
    t = next((i for i in range(3) if len(after[i]) == len(before[i]) + 1), None)
    if f is None or t is None:
        return None
    aid = f"mv:{f}:{t}"
    if aid not in {a["id"] for a in affordances(k)}:
        return None
    return {"aid": aid, "score": 1.0,
            "why": f"bfs:optimal({expanded[0]}节点)",
            "nodes": int(expanded[0])}


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _refresh(k)
        st = _load(k)
    if not aid.startswith("mv:"):
        return {"ok": False, "why": f"未知动作 {aid}"}
    try:
        _, f, t = aid.split(":")
        f, t = int(f), int(t)
    except Exception:
        return {"ok": False, "why": f"动作格式不对 {aid}"}
    if (f, t) not in _legal(st):
        return {"ok": True, "affordance": aid, "result": "不合法：大盘不能压小盘",
                "steps": st["steps"]}
    pegs = st["pegs"]
    disk = pegs[f].pop()
    pegs[t].append(disk)
    st["steps"] += 1
    if len(pegs[2]) == st["n"]:
        perfect = st["steps"] == st["opt"]
        extra = {"steps": st["steps"], "perfect": perfect}
        if perfect:
            return _finish(k, True, f"{st['steps']} 步完成（最优 {st['opt']} 步）！满分",
                           extra)
        return _finish(k, True,
                       f"{st['steps']} 步完成（最优 {st['opt']} 步），通过",
                       extra)
    if st["steps"] >= st["max_moves"]:
        return _finish(k, False,
                       f"步数耗尽（限 {st['max_moves']} 步），失败")
    _save(k, st)
    return {"ok": True, "affordance": aid, "result":
            f"盘 {disk} → 第 {t} 柱（{st['steps']}/{st['max_moves']} 步）",
            "steps": st["steps"]}


def status(k) -> dict:
    st = _load(k) or {}
    return {"stage": st.get("stage"), "n": st.get("n"), "pegs": st.get("pegs"),
            "steps": st.get("steps"), "max_moves": st.get("max_moves"),
            "opt": st.get("opt")}


def current_activity(k) -> str:
    s = _load(k) or {}
    return f"在玩 {s.get('n', 3)} 层汉诺塔第 {s.get('stage', 1)} 关"


def decision_ops() -> list[str]:
    return ["mv:f:t"]


def act_label(act: str) -> str:
    return "搬盘" if act.startswith("mv:") else act


def render_svg(st: dict) -> str:
    """实时画面：三柱圆盘堆叠。"""
    n = st.get("n", 3)
    col_w, cell_h = 84, 16
    W, H = 3 * col_w, (n + 2) * cell_h
    base_y = H - 14
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
             f'width="{W}" height="{H}">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    palette = ("#d5493f", "#e8a13c", "#f2c94c", "#4a9e5f", "#3f7fd5", "#8a5fd5")
    tint = st.get("tint") or list(range(1, n + 1))
    for p in range(3):
        cx = p * col_w + col_w // 2
        parts.append(f'<rect x="{cx - 3}" y="{base_y - (n + 1) * cell_h}" '
                     f'width="6" height="{(n + 1) * cell_h}" fill="#39415c" rx="3"/>')
        disks = (st.get("pegs") or [[], [], []])[p]
        for i, disk in enumerate(disks):
            w = int(col_w * 0.86 * disk / n)
            y = base_y - (i + 1) * cell_h
            color = palette[(tint[disk - 1] - 1) % len(palette)] if disk <= len(tint) else "#888"
            parts.append(f'<rect x="{cx - w / 2}" y="{y}" width="{w}" '
                         f'height="{cell_h - 3}" fill="{color}" rx="4"/>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='hanoi', label_cn='汉诺塔')
