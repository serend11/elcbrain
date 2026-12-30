"""重复囚徒困境（prisoner）—— 文本/博弈类游戏（2026-11-30）。

玩法：每局 12 轮，对手有可预测但**不公开**的策略（关数决定类型：
随机/固定循环/以牙还牙/冷酷/赢留输变）。动作 = `move:coop|defect`，
经典得分矩阵（CC=3,3 / 单方背叛=5,0 / 被背叛=0,5 / 双背叛=1,1）。
12 轮总分 ≥ 阈值 = 成功。考察对手建模：对手是什么策略，要他自己
从历史轮次里推断——系统不告诉。
"""
from __future__ import annotations

import hashlib as _hl
import json
import random

from ..util import now

CURRENCY = "经验"
TOPICS = {
    "prisoner_run": {"kind": "activity", "label": "囚徒困境", "marks": ()},
}

STATE_KEY = "prisoner.state"
ROUNDS = 12

STRATS = ["random", "cycle", "tft", "grim", "wsLS"]   # 关数升 → 越难
PAYOFF = {("C", "C"): 3, ("D", "C"): 5, ("C", "D"): 0, ("D", "D"): 1}


def _strat_for(stage: int) -> str:
    return STRATS[min(len(STRATS) - 1, (stage - 1) // 4)]


def _threshold(stage: int, mul: float) -> int:
    """阈值随关升：保证对 tft 全合作(36 分)仍可赢，封顶 32。"""
    return min(32, int((15 + stage) * min(max(mul, 0.8), 1.15)))


def _opp_move(st: dict) -> str:
    """对手按隐藏策略出招（只看历史——对手建模的"物理"）。"""
    hist = st["hist"]
    strat = st["strat"]
    r = len(hist)
    if strat == "random":
        return "C" if random.random() < 0.6 else "D"
    if strat == "cycle":
        return ["C", "C", "D"][r % 3]
    if strat == "tft":
        return "C" if r == 0 else hist[-1][0]
    if strat == "grim":
        return "D" if any(p == "D" for p, _ in hist) else "C"
    # wsLS：赢留输变（≥3 分留自己的招，否则换）
    if r == 0:
        return "C"
    p, o = hist[-1]
    got = PAYOFF[(p, o)]
    return p if got >= 3 else ("D" if p == "C" else "C")


def _new_state(k) -> dict:
    from ..stages import attempt, state, stage_params
    st = state(k, "prisoner")
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "prisoner", st["stage"], st["round"])["mul"]
    strat = _strat_for(st["stage"])
    return {"strat": strat, "hist": [], "score": 0, "round": 0,
            "threshold": _threshold(st["stage"], mul),
            "stage": st["stage"], "rnd": st["round"], "at": now()}


def _load(k):
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def on(k) -> bool:
    raw = k.kv_get("prisoner.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "prisoner.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def _finish(k, st: dict, won: bool, result: str) -> dict:
    from ..stages import attempt, report
    rep = report(k, "prisoner", won)
    for _ in range(8):
        st2 = _new_state(k)
        sig = _hl.md5(json.dumps([st2["strat"], st2["threshold"]], sort_keys=True)
                      .encode()).hexdigest()
        if attempt(k, "prisoner", sig)["sig_ok"]:
            break
    _save(k, st2)
    return {"ok": True, "affordance": "move", "result": result,
            "won": won, "run_done": True, "stage": rep["stage"],
            "score": st["score"], "threshold": st["threshold"],
            "wins": rep["wins"], "fails": rep["fails"]}


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _save(k, _new_state(k))
        st = _load(k)
    base, _, arg = aid.partition(":")
    if base != "move" or arg not in ("coop", "defect"):
        return {"ok": False, "why": f"未知动作 {aid}"}
    me = "C" if arg == "coop" else "D"
    opp = _opp_move(st)
    st["score"] += PAYOFF[(me, opp)]
    st["hist"].append([me, opp])
    st["round"] = len(st["hist"])
    pair = {"CC": "你们都合作", "CD": "你合作，他背叛",
            "DC": "你背叛，他合作", "DD": "你们都背叛"}[me + opp]
    result = f"第 {st['round']} 轮：{pair}（本轮 +{PAYOFF[(me, opp)]}，"
    result += f"总分 {st['score']}）"
    if st["round"] >= ROUNDS:
        won = st["score"] >= st["threshold"]
        tail = "达标，成功！" if won else f"未达阈值 {st['threshold']}，失败"
        return _finish(k, st, won, result + f"；12 轮结束——{tail}")
    _save(k, st)
    return {"ok": True, "affordance": aid, "result": result,
            "score": st["score"], "round": st["round"]}


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    return [{"id": "move:coop", "kind": "出招", "gain": 0.5, "why": "这一轮选择合作"},
            {"id": "move:defect", "kind": "出招", "gain": 0.5, "why": "这一轮选择背叛"}]


def _plan_err(k, where: str, e) -> None:
    """规划异常留痕（不吞）：journal 里能看见 prisoner_plan_error。"""
    try:
        k._journal("prisoner_plan_error", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:                                  # noqa: BLE001
        pass


def plan(k, *, budget: int = 20000) -> dict | None:
    """按对手历史做确定性以牙还牙（纯只读）。

    只看公开的轮次历史 hist（不读隐藏的 strat）：无历史→合作；
    对手上一轮背叛→还击，上一轮合作→继续合作（tft 的回应规则，
    不是"喜欢合作"）。返回 {"aid","score","why","nodes"}；aid 一定
    在 affordances() 中；无局面/超预算 → None。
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
    hist = st.get("hist") or []
    nodes = len(hist) + 2
    if nodes > budget:
        return None
    ids = {a["id"] for a in affordances(k)}
    if "move:coop" not in ids or "move:defect" not in ids:
        return None
    if not hist:
        return {"aid": "move:coop", "score": 0.6,
                "why": "tft:no-history→coop", "nodes": nodes}
    if hist[-1][1] == "D":
        return {"aid": "move:defect", "score": 0.5,
                "why": "tft:reply-to-defect", "nodes": nodes}
    return {"aid": "move:coop", "score": 0.6,
            "why": "tft:reply-to-coop", "nodes": nodes}


def status(k) -> dict:
    st = _load(k) or {}
    return {"stage": st.get("stage"), "round": st.get("round"),
            "score": st.get("score"), "threshold": st.get("threshold"),
            "hist": st.get("hist", []),
            "strat": st.get("strat")}          # strat 只在测试/复盘可见，决策层看不到 why


def current_activity(k) -> str:
    return (f"在玩囚徒困境第 {(_load(k) or {}).get('round', 0)}"
            f"/{ROUNDS} 轮（第 {(_load(k) or {}).get('stage', 1)} 关）")


def decision_ops() -> list[str]:
    return ["move:coop", "move:defect"]


_ACT_LABELS = {"move": "出招"}


def act_label(act: str) -> str:
    return _ACT_LABELS.get(str(act).split(":", 1)[0], str(act))


def render_svg(st: dict) -> str:
    """历史轮 + 得分（不剧透对手策略名）。"""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 240" '
             'width="420" height="240">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    parts.append(f'<text x="16" y="26" font-size="13" fill="#8fd3ff">'
                 f'囚徒困境（第 {st.get("stage", 1)} 关）'
                 f'第 {st.get("round", 0)}/{ROUNDS} 轮</text>')
    y = 50
    for i, (me, opp) in enumerate((st.get("hist") or [])[-8:]):
        mcol = "#7ee787" if me == "C" else "#ff7b72"
        ocol = "#7ee787" if opp == "C" else "#ff7b72"
        parts.append(f'<text x="24" y="{y}" font-size="11" fill="#8a90a5">轮{i + 1}</text>')
        parts.append(f'<text x="90" y="{y}" font-size="11" fill="{mcol}">'
                     f'你:{"合作" if me == "C" else "背叛"}</text>')
        parts.append(f'<text x="200" y="{y}" font-size="11" fill="{ocol}">'
                     f'他:{"合作" if opp == "C" else "背叛"}</text>')
        y += 18
    y += 8
    parts.append(f'<text x="24" y="{y}" font-size="13" fill="#ffd479">'
                 f'总分 {st.get("score", 0)} / 阈值 {st.get("threshold", 0)}</text>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='prisoner', label_cn='囚徒困境')
