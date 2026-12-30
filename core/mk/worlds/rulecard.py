"""rulecard 世界 —— 规则卡驱动的通用棋类身体（2026-12-06）。

定位
----
这不是“围棋世界”。它是**一个身体**：读 `rule_card` 里的卡，调用
`rule_engine` 给出合法着法、执行落子、判终局。换一张卡就换一个游戏，
认知层（mind_loop）零改动。

边界
----
- 规则（棋盘/提子/自杀/计分）来自卡，不写在这里；
- 策略不在这里：affordances 只给合法着法与中性 gain，选哪手由大脑决定；
- 只落盘状态与结果，不写身份、不写规则。

动作 id：`place:<r>:<c>`（落子）、`pass`（停着）。
"""
from __future__ import annotations

import json

from .. import rule_card, rule_engine
from ..util import now

try:
    from core.world.action import declare, lookup
except ImportError:                                       # pragma: no cover
    from world.action import declare, lookup

declare("rulecard", "place", "place", "coord")
declare("rulecard", "pass", "none", "none")

STATE_KEY = "rulecard.state"
ON_KEY = "rulecard.on"
CURRENCY = "经验"
TOPICS = {"rulecard_play": {"kind": "activity", "label": "学来的棋",
                            "marks": ()}}
ACTIVITIES = ("play",)

MAX_CANDIDATES = 24          # 注意力上限：不把 361 个点全喂给决策层


def on(k) -> bool:
    raw = k.kv_get(ON_KEY)
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def semantics(aid: str):
    """动作语义：place → (place, coord)；arg 压进 0..8（W 的输入域）。"""
    sem = lookup("rulecard", aid)
    parts = str(aid or "").split(":")
    if len(parts) >= 3 and parts[0] == "place":
        try:
            r, c = int(parts[1]), int(parts[2])
        except ValueError:
            return sem
        from dataclasses import replace
        return replace(sem, arg1=float((r * 31 + c) % 9), arg2=float(c % 9))
    return sem


def _new_state(k, seed: int | None = None) -> dict:
    card = rule_card.active_card(k)
    if card is None:
        return {}
    st = rule_engine.new_state(card)
    st["at"] = now()
    return st


def _load(k) -> dict | None:
    try:
        st = json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:                                      # noqa: BLE001
        return None
    if not isinstance(st, dict) or not st:
        return None
    name = rule_card.active_name(k)
    if name and str(st.get("game") or "") != name:
        return None                    # 换游戏了：让调用方开新局
    return st


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def _stones(st: dict) -> list[tuple[int, int]]:
    return [(r, c) for r, row in enumerate(st["board"])
            for c, v in enumerate(row) if int(v)]


def _attention(st: dict, legal: list[dict], cap: int = MAX_CANDIDATES) -> list[dict]:
    """候选注意力：空盘选中心；有子时取附近空点（Chebyshev ≤2），不足再补最近。"""
    cells = [m for m in legal if not m.get("pass")]
    if len(cells) <= cap:
        return cells
    stones = _stones(st)
    if not stones:
        r0, c0 = int(st["rows"]) // 2, int(st["cols"]) // 2
        cells.sort(key=lambda m: abs(m["r"] - r0) + abs(m["c"] - c0))
        return cells[:cap]
    def dist(m):
        return min(max(abs(m["r"] - r), abs(m["c"] - c)) for r, c in stones)
    near = [m for m in cells if dist(m) <= 2]
    near.sort(key=lambda m: (dist(m), m["r"], m["c"]))
    if len(near) >= 8:
        return near[:cap]
    rest = [m for m in cells if m not in near]
    rest.sort(key=lambda m: (dist(m), m["r"], m["c"]))
    return (near + rest)[:cap]


def affordances(k) -> list[dict]:
    card = rule_card.active_card(k)
    st = _load(k)
    if card is None or not st or st.get("terminal"):
        return []
    legal = rule_engine.legal_moves(card, st)
    out = [{"id": f"place:{m['r']}:{m['c']}", "kind": "落子", "gain": 0.5,
            "why": f"落在 ({m['r']},{m['c']})"}
           for m in _attention(st, legal)]
    if any(m.get("pass") for m in legal):
        out.append({"id": "pass", "kind": "停着", "gain": 0.2,
                    "why": "停一手（判断这盘没什么可下）"})
    return out


def _finish(k, st: dict, res: dict) -> dict:
    from ..stages import report
    sc = st.get("score") or {}
    won = int(sc.get("winner") or 0) == 1
    rep = report(k, "rulecard", won)
    card = rule_card.active_card(k)
    if card is not None:
        _save(k, rule_engine.new_state(card))
    return {"ok": True, "result": res.get("result") or "终局",
            "won": bool(won), "run_done": True,
            "score": {str(a): b for a, b in sc.items() if a != "detail"},
            "detail": sc.get("detail"),
            "stage": rep["stage"], "wins": rep["wins"], "fails": rep["fails"]}


def _observe(k, card: dict, symptom: str, detail: str = "") -> dict | None:
    """对局里的反常 → 怀疑卡上某条规则（不改规则，只标疑）。

    这是「经验修正理解」的入口：引擎拒绝了它自己想下的着法、提子与
    预期不符——这些都说明它对规则的理解可能错了，而不是规则变了。
    标疑到阈值由 `rule_review` 触发重新查证。
    """
    try:
        from .. import rule_review
        return rule_review.observe(k, card.get("game") or card.get("name") or "",
                                   symptom, detail)
    except Exception:                                      # noqa: BLE001
        return None


def apply(k, aid: str, **_ignored) -> dict:
    card = rule_card.active_card(k)
    if card is None:
        return {"ok": False, "why": "没有激活的规则卡"}
    st = _load(k)
    if not st:
        st = _new_state(k)
        if not st:
            return {"ok": False, "why": "开不了局"}
        _save(k, st)
    if st.get("terminal"):
        # 终局重放（2026-12-07 P0②）：这一局已经分出过胜负，账就在 state 的
        # score 里。这里如实带回 won，别让"重看一遍终局"被落成"没有胜负"。
        _sc = st.get("score") or {}
        return {"ok": True, "result": st.get("result") or "终局",
                "run_done": True,
                "won": (int(_sc.get("winner") or 0) == 1)
                       if isinstance(_sc, dict) and _sc else None}
    aid = str(aid or "")
    if aid == "pass":
        move = {"pass": True}
    elif aid.startswith("place:"):
        try:
            _, r, c = aid.split(":")
            move = {"r": int(r), "c": int(c)}
        except (ValueError, TypeError):
            return {"ok": False, "why": f"动作格式不对 {aid}"}
    else:
        return {"ok": False, "why": f"未知动作 {aid}"}
    res = rule_engine.apply_move(card, st, move)
    if not res.get("ok"):
        # 引擎拒绝了它自己想下的着法：这条「不能下」是卡上哪条规则决定的？
        why = str(res.get("why") or "")
        symptom = ("suicide_allowed" if "自杀" in why
                   else "illegal_move")
        ob = _observe(k, card, symptom, f"{aid}: {why}")
        out = {"ok": True, "affordance": aid,
               "result": f"不合法：{why}",
               "moves": int(st.get("moves") or 0)}
        if ob and ob.get("need_review"):
            out["need_review"] = True
            out["doubted"] = ob.get("slot")
        return out
    st2 = res["state"]
    if res.get("terminal"):
        _save(k, st2)
        return _finish(k, st2, res)
    _save(k, st2)
    return {"ok": True, "affordance": aid, "result": res.get("result"),
            "captured": int(res.get("captured") or 0),
            "moves": int(st2.get("moves") or 0),
            "turn": int(st2.get("turn") or 0)}


def plan(k, *, budget: int = 20000) -> dict | None:
    """不在身体里写棋力：规则卡世界不提供搜索。

    策略必须由大脑（转移学习/器官/经验）长出来；需要强棋力时再在通用
    搜索层接“吃子/气”的评估，而不是在这里写围棋套路。
    """
    return None


def status(k) -> dict:
    st = _load(k) or {}
    card = rule_card.active_card(k) or {}
    return {"game": card.get("name"), "rows": st.get("rows"),
            "cols": st.get("cols"), "moves": st.get("moves"),
            "turn": st.get("turn"), "terminal": st.get("terminal"),
            "score": st.get("score"),
            "captures": st.get("captures")}


def current_activity(k) -> str:
    card = rule_card.active_card(k) or {}
    st = _load(k) or {}
    return (f"在按规则卡下{card.get('name') or '棋'}"
            f"（{st.get('moves', 0)} 手）")


def event_text(op: str, d: dict) -> str:
    return str(d.get("result") or op)


def outcomes(k, limit: int = 20) -> list[dict]:
    return []


def events(k, since_id: int = 0, limit: int = 20) -> list[dict]:
    return []


def event_feel(k, jid: int) -> dict | None:
    return None


def event_params(d: dict) -> dict:
    return {}
