"""24 点（game24）—— 逻辑推理类新游戏（2026-11-30）。

玩法：给 4 个数字（1-13，关数升上限变大），用 +-*/ 两两组合，
把 4 个数合成 1 个数；步数限制内得到 24 = 成功。生成器保证可解
（先出随机数再用分数求解器验证，高关还要求解法含乘/除）。
动作 = expr:i:j:op（当前第 i 个数 op 第 j 个数，两数合一）。
3 步没用出来 = 失败 → 同关随机刷新；成功 → 升关。
规矩：物理在这里，策略不在这里——怎么组合，由他的决策层。
"""
from __future__ import annotations

import json
import random
from fractions import Fraction

from ..util import now

CURRENCY = "经验"
TOPICS = {  # dict 契约（tuple 会被 domains() 拆成垃圾键值对）
    "game24_run": {"kind": "activity", "label": "24点", "marks": ()},
}

STATE_KEY = "game24.state"
OPS = ("+", "-", "*", "/")


def _solve24(nums: list, require_muldiv: bool = False):
    """分数域穷举：返回一个解（表达式字符串）或 None。
    require_muldiv=True 时只接受含 * 或 / 的解。"""
    items = [(Fraction(n), str(n)) for n in nums]

    def rec(items):
        if len(items) == 1:
            val, expr = items[0]
            if val == 24 and (not require_muldiv
                              or any(o in expr for o in "*/")):
                return expr
            return None
        for i in range(len(items)):
            for j in range(len(items)):
                if i == j:
                    continue
                a, ea = items[i]
                b, eb = items[j]
                rest = [items[t] for t in range(len(items)) if t not in (i, j)]
                for op in OPS:
                    if op == "+":
                        v, e = a + b, f"({ea}+{eb})"
                    elif op == "-":
                        v, e = a - b, f"({ea}-{eb})"
                    elif op == "*":
                        v, e = a * b, f"({ea}*{eb})"
                    else:
                        if b == 0:
                            continue
                        v, e = a / b, f"({ea}/{eb})"
                    got = rec(rest + [(v, e)])
                    if got:
                        return got
        return None

    return rec(items)


def _new_state(k) -> dict:
    """按关卡生成题目：可解保证（求解器验证）；高关要求数更大且
    解法必须含乘/除。**签名去重保证每次刷新内容不同**。"""
    from ..stages import attempt, stage_params, state
    st = state(k, "game24")
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "game24", st["stage"], st["round"])["mul"]
    hi = min(13, 8 + st["stage"] // 4)          # 8..13
    lo = 1 if st["stage"] < 6 else 2            # 高关不带 1（提高组合难度）
    require_muldiv = st["stage"] >= 8 or mul >= 1.8
    for _ in range(200):
        nums = [random.randint(lo, hi) for _ in range(4)]
        if _solve24(nums, require_muldiv=require_muldiv):
            break
    else:  # 兜底：标准可解组合（6,6,4,4 → 6*4, 6-... 简单可解）
        nums = [4, 6, 6, 8]
    return {"nums": [[n, 1] for n in nums], "exprs": [str(n) for n in nums],
            "steps": 0, "max_steps": 3, "require_muldiv": require_muldiv,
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
    """失败后同关随机刷新（签名去重：题目必须与上一局不同）。"""
    import hashlib as _hl
    from ..stages import attempt
    st2 = _new_state(k)
    for _ in range(8):
        sig = _hl.md5(json.dumps(st2["nums"], sort_keys=True).encode()).hexdigest()
        att = attempt(k, "game24", sig)
        if att["sig_ok"]:
            break
        st2 = _new_state(k)
    _save(k, st2)
    return st2


def _finish(k, won: bool, result: str, extra: dict | None = None) -> dict:
    from ..stages import report
    rep = report(k, "game24", won)
    _refresh(k)
    out = {"ok": True, "result": result, "won": won, "run_done": True,
           "stage": rep["stage"], "wins": rep["wins"], "fails": rep["fails"]}
    if extra:
        out.update(extra)
    return out


def on(k) -> bool:
    raw = k.kv_get("game24.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "game24.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def _nums(st: dict) -> list:
    return [Fraction(n, d) for n, d in st["nums"]]


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    out = []
    nums = st["nums"]
    exprs = st["exprs"]
    for i in range(len(nums)):
        for j in range(len(nums)):
            if i == j:
                continue
            for op in OPS:
                out.append({"id": f"expr:{i}:{j}:{op}", "kind": "运算",
                            "gain": 0.5,
                            "why": f"({exprs[i]}) {op} ({exprs[j]})"})
    return out


def _plan_err(k, where: str, e) -> None:
    """规划路径异常留痕（不吞：journal 里能看见 game24_err）。"""
    try:
        k._journal("game24_err", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def _solvable(items: list, require_muldiv: bool) -> bool:
    """分数域穷举：items = [(Fraction, 是否已用过乘除)]，能否合成 24。"""
    if len(items) == 1:
        v, used_md = items[0]
        return v == 24 and (not require_muldiv or used_md)
    n = len(items)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, ma = items[i]
            b, mb = items[j]
            rest = [items[t] for t in range(n) if t not in (i, j)]
            for op in OPS:
                if op == "+":
                    v = a + b
                elif op == "-":
                    v = a - b
                elif op == "*":
                    v = a * b
                else:
                    if b == 0:
                        continue
                    v = a / b
                if _solvable(rest + [(v, ma or mb or op in "*/")],
                             require_muldiv):
                    return True
    return False


def plan(k, *, budget: int = 20000) -> dict | None:
    """穷举四则组合，返回能把当前局面推进到 24 的第一步（纯只读）。

    按 affordances() 的顺序试每个 (i, j, op)，对结果做分数域穷举验证；
    本关要求乘除时只认含乘除的解。返回 {"aid","score","why","nodes"}；
    aid 一定来自 affordances()；无解 / 步数不够 / 超预算 → None。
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
    nums = _nums(st)
    n = len(nums)
    if n <= 1:
        return None
    steps = int(st.get("steps") or 0)
    max_steps = int(st.get("max_steps") or 3)
    # 还需 n-1 步；最后一步之前 steps 不能先耗尽（apply 的判定顺序）。
    if steps + n - 2 >= max_steps:
        return None
    require = bool(st.get("require_muldiv"))
    exprs = st.get("exprs") or [str(x) for x in nums]
    items = [(nums[i], any(o in exprs[i] for o in "*/")) for i in range(n)]
    aid_set = {a["id"] for a in affordances(k)}
    nodes = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, ma = items[i]
            b, mb = items[j]
            rest = [items[t] for t in range(n) if t not in (i, j)]
            for op in OPS:
                nodes += 1
                if nodes > budget:
                    return None
                if op == "+":
                    v = a + b
                elif op == "-":
                    v = a - b
                elif op == "*":
                    v = a * b
                else:
                    if b == 0:
                        continue
                    v = a / b
                used_md = ma or mb or op in "*/"
                if not _solvable(rest + [(v, used_md)], require):
                    continue
                aid = f"expr:{i}:{j}:{op}"
                if aid not in aid_set:
                    continue
                finish = len(rest) == 0 and v == 24 and (
                    not require or used_md)
                return {"aid": aid, "score": 1.0 if finish else 0.8,
                        "why": "exhaustive:finish" if finish
                        else "exhaustive:solvable",
                        "nodes": int(nodes)}
    return None


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _refresh(k)
        st = _load(k)
    if not aid.startswith("expr:"):
        return {"ok": False, "why": f"未知动作 {aid}"}
    try:
        _, i, j, op = aid.split(":")
        i, j = int(i), int(j)
    except Exception:
        return {"ok": False, "why": f"动作格式不对 {aid}"}
    n = len(st["nums"])
    if not (0 <= i < n and 0 <= j < n and i != j and op in OPS):
        return {"ok": False, "why": f"无效运算 {aid}"}
    nums = _nums(st)
    a, b = nums[i], nums[j]
    if op == "+":
        v = a + b
    elif op == "-":
        v = a - b
    elif op == "*":
        v = a * b
    else:
        if b == 0:
            return {"ok": False, "why": "除零"}
        v = a / b
    st["steps"] += 1
    ea, eb = st["exprs"][i], st["exprs"][j]
    # 合一：结果放 i 位，删 j 位（先删大索引防错位）
    st["nums"][i] = [v.numerator, v.denominator]
    st["exprs"][i] = f"({ea}{op}{eb})"
    for idx in sorted([j], reverse=True):
        del st["nums"][idx]
        del st["exprs"][idx]
    if len(st["nums"]) == 1:
        v1 = Fraction(st["nums"][0][0], st["nums"][0][1])
        if v1 == 24:
            extra = {"expr": st["exprs"][0]}
            if st.get("require_muldiv") and not any(
                    o in st["exprs"][0] for o in "*/"):
                return _finish(k, False,
                               "算出 24 但没用乘除（本关要求乘除），失败",
                               extra)
            return _finish(k, True, f"算出 24！{st['exprs'][0]}", extra)
        return _finish(k, False, f"最后得 {v1}，不是 24，失败",
                       {"expr": st["exprs"][0]})
    if st["steps"] >= st["max_steps"]:
        return _finish(k, False, "步数耗尽，失败")
    _save(k, st)
    return {"ok": True, "affordance": aid, "result":
            f"({ea}){op}({eb}) = {v}，还剩 {len(st['nums'])} 个数",
            "steps": st["steps"]}


def status(k) -> dict:
    st = _load(k) or {}
    return {"stage": st.get("stage"), "nums": st.get("nums"),
            "steps": st.get("steps"), "max_steps": st.get("max_steps")}


def current_activity(k) -> str:
    return f"在算 24 点第 {(_load(k) or {}).get('stage', 1)} 关"


def decision_ops() -> list[str]:
    return ["expr:i:j:op"]


def act_label(act: str) -> str:
    return "运算" if act.startswith("expr:") else act


def render_svg(st: dict) -> str:
    """实时画面：当前数字卡片 + 目标 24。"""
    nums = st.get("nums") or []
    exprs = st.get("exprs") or []
    W, H = 400, 120
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
             f'width="{W}" height="{H}">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    parts.append(f'<text x="20" y="30" font-size="18" fill="#f2c94c">'
                 f'目标 24（第 {st.get("steps", 0)}/{st.get("max_steps", 3)} 步）</text>')
    n = max(1, len(nums))
    cw = min(86, (W - 40) / n)
    for idx, item in enumerate(nums):
        v = Fraction(item[0], item[1])
        label = exprs[idx] if idx < len(exprs) else str(v)
        x = 20 + idx * (cw + 8)
        parts.append(f'<rect x="{x}" y="48" width="{cw}" height="52" '
                     f'fill="#1e2230" rx="8" stroke="#39415c"/>')
        text = str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
        parts.append(f'<text x="{x + cw/2}" y="80" font-size="18" fill="#e8e8e8" '
                     f'text-anchor="middle">{text}</text>')
        parts.append(f'<title>{label}</title>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='game24', label_cn='24点')
