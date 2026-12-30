"""拍卖竞价（auction）—— 文本/博弈类游戏（2026-11-30）。

玩法：物品有隐藏真实价值 V（随机生成），线索是估价区间；他与 2 个
NPC 竞价（NPC 出价 ≈ 价值×随机系数，规律部分暴露）。动作 =
`bid:<金额>` 出价 / `bid:pass` 弃标止损。结算规则：
  · 玩家以 ≤ 0.8×V 拍得 = 盈利成功（低于真实价值 20% 才算赚）；
  · 玩家拍得但溢价 = 失败；弃标后 NPC 拍走且成交价 > V = 止损成功；
  · NPC 以低于 V 的价格拍走 = 失败（人家捡了漏）。
难度：关数升 → 线索更模糊（区间更宽）/ NPC 更激进。
考察价值估计与止损。策略不进代码——估多少、何时停，由他的决策层。
"""
from __future__ import annotations

import hashlib as _hl
import json
import random

from ..util import now

CURRENCY = "经验"
TOPICS = {
    "auction_run": {"kind": "activity", "label": "拍卖竞价", "marks": ()},
}

STATE_KEY = "auction.state"
GOOD_RATIO = 0.8          # ≤ 0.8×V 拍得 = 盈利


def _r5(x) -> int:
    return int(round(x / 5.0) * 5)


def _new_state(k) -> dict:
    from ..stages import attempt, state, stage_params
    st = state(k, "auction")
    stage = st["stage"]
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "auction", stage, st["round"])["mul"]
    v = _r5(random.uniform(100, 900))
    # 线索宽度：低关窄（准），高关宽（模糊）
    wf = max(0.15, (0.50 - 0.02 * stage) / min(max(mul, 0.8), 1.6))
    lo = _r5(v * (1 - wf * random.uniform(0.4, 0.8)))
    hi = _r5(v * (1 + wf * random.uniform(0.4, 0.8)))
    lo, hi = min(lo, v), max(hi, v)
    # NPC：估计值 ≈ V×噪声，最高承受价 = 估计×激进度（随关升）
    aggr = min(1.35, 1.0 + 0.02 * stage + random.uniform(0.0, 0.08))
    npcs = [{"est": _r5(v * random.uniform(0.75, 1.25)), "aggr": aggr}
            for _ in range(2)]
    return {"v": v, "lo": lo, "hi": hi, "npcs": npcs,
            "inc": max(10, _r5(v * 0.06)),
            "cash": _r5(v * 2.2 + 200),
            "cur_bid": 0, "leader": 0, "round": 0,
            "max_rounds": max(4, 8 - stage // 4),
            "log": [], "stage": stage, "rnd": st["round"], "at": now()}


def _load(k):
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def on(k) -> bool:
    raw = k.kv_get("auction.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "auction.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def _npc_raise(st: dict, i: int) -> bool:
    """NPC i 是否加价：当前价低于其承受价就抬（确定性，规律可被推断）。"""
    npc = st["npcs"][i]
    npc_max = npc["est"] * npc["aggr"]
    if st["cur_bid"] < npc_max:
        st["cur_bid"] = _r5(min(npc_max, st["cur_bid"] + st["inc"]))
        st["leader"] = 10 + i
        return True
    return False


def _resolve(k, st: dict) -> dict:
    from ..stages import attempt, report
    v, price = st["v"], st["cur_bid"]
    if st["leader"] == 1:
        won = price <= v * GOOD_RATIO
        if won:
            result = f"你以 {price} 拍得（真实价值 {v}）——压价成功，盈利！"
        else:
            result = f"你以 {price} 拍得（真实价值 {v}）——溢价拍入，亏了。"
    else:
        winner = f"NPC{st['leader'] - 9}" if st["leader"] else "无人"
        if price > v:
            won = True
            result = f"你弃标后 {winner} 以 {price} 拍走（真实价值 {v}）——止损成功！"
        else:
            won = False
            result = f"{winner} 以 {price} 捡漏拍走（真实价值 {v}）——你让得太早了。"
    rep = report(k, "auction", won)
    for _ in range(8):
        st2 = _new_state(k)
        sig = _hl.md5(json.dumps([st2["v"], st2["lo"], st2["hi"],
                                  [n["est"] for n in st2["npcs"]]],
                                 sort_keys=True).encode()).hexdigest()
        if attempt(k, "auction", sig)["sig_ok"]:
            break
    _save(k, st2)
    return {"ok": True, "affordance": "bid", "result": result,
            "won": won, "run_done": True, "stage": rep["stage"],
            "v": v, "price": price, "wins": rep["wins"], "fails": rep["fails"]}


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _save(k, _new_state(k))
        st = _load(k)
    base, _, arg = aid.partition(":")
    if base != "bid":
        return {"ok": False, "why": f"未知动作 {aid}"}
    if arg.strip() == "pass":
        st["log"].append("你弃标")
        # 弃标后两个 NPC 自己抬到各自承受价（确定性模拟，抬不动为止）
        for _ in range(100):
            raised = _npc_raise(st, 0) | _npc_raise(st, 1)
            if not raised:
                break
        return _resolve(k, st)
    try:
        amt = int(arg)
    except ValueError:
        return {"ok": False, "why": "金额不对"}
    if amt <= st["cur_bid"]:
        return {"ok": False, "why": f"出价须高于当前价 {st['cur_bid']}"}
    if amt > st["cash"]:
        return {"ok": False, "why": f"资金不够（现金 {st['cash']}）"}
    st["cur_bid"] = amt
    st["leader"] = 1
    st["round"] += 1
    st["log"].append(f"你出价 {amt}")
    for i in (0, 1):                                  # NPC 立刻应价
        if _npc_raise(st, i):
            st["log"].append(f"NPC{i + 1} 抬到 {st['cur_bid']}")
    if st["round"] >= st["max_rounds"]:
        return _resolve(k, st)
    _save(k, st)
    return {"ok": True, "affordance": aid,
            "result": f"你出价 {amt}；当前最高价 {st['cur_bid']}，"
                      f"{'你领先' if st['leader'] == 1 else '对方领先'}"
                      f"（第 {st['round']}/{st['max_rounds']} 轮）",
            "cur_bid": st["cur_bid"], "leader": st["leader"],
            "round": st["round"]}


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    out = []
    for step in (1, 2, 3):
        amt = st["cur_bid"] + st["inc"] * step
        if amt <= st["cash"]:
            out.append({"id": f"bid:{amt}", "kind": "竞价", "gain": 0.5,
                        "why": f"出价 {amt}（当前 {st['cur_bid']}）"})
    out.append({"id": "bid:pass", "kind": "止损", "gain": 0.4, "why": "弃标，退出竞价"})
    return out


def _plan_err(k, where: str, e) -> None:
    """规划异常留痕（不吞）：journal 里能看见 auction_plan_error。"""
    try:
        k._journal("auction_plan_error", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:                                  # noqa: BLE001
        pass


def plan(k, *, budget: int = 20000) -> dict | None:
    """按估价区间与止损线出价（纯只读）。

    估值取线索区间中点，出价上限 = 0.8×估值（盈利线）；只挑当前价之上、
    上限与现金之内可出的最高档（NPC 会立即应价，低档只会被反超）。
    已在领先或没有可盈利档位 → 弃标结算。不读隐藏的真实价值 v。
    返回 {"aid","score","why","nodes"}；aid 一定在 affordances() 中；
    无估值/无局面/超预算 → None。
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
    lo, hi = st.get("lo"), st.get("hi")
    if lo is None or hi is None:                  # 无估值线索：不猜
        return None
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return None
    if hi <= 0 or lo < 0 or lo > hi:
        return None
    affs = affordances(k)
    nodes = len(affs)
    if nodes > budget:
        return None
    ids = {a["id"] for a in affs}
    est = (lo + hi) / 2.0
    cap = GOOD_RATIO * est
    if cap <= 0:
        return None
    cur = int(st.get("cur_bid") or 0)
    cash = int(st.get("cash") or 0)
    if st.get("leader") == 1 and "bid:pass" in ids:
        # 已经领先：不再抬自己的价，弃标即按当前价结算。
        return {"aid": "bid:pass", "score": 0.8,
                "why": f"estimate:lock-lead(cur {cur}<=cap {int(cap)})",
                "nodes": nodes}
    bids = []
    for aid in ids:
        if not aid.startswith("bid:") or aid == "bid:pass":
            continue
        try:
            amt = int(aid.split(":", 1)[1])
        except (TypeError, ValueError):
            continue
        if cur < amt <= cap and amt <= cash:
            bids.append(amt)
    if bids:
        amt = max(bids)
        margin = max(0.0, (cap - amt) / cap)
        return {"aid": f"bid:{amt}", "score": round(margin, 3),
                "why": f"estimate:bid({amt}<=cap {int(cap)})", "nodes": nodes}
    if "bid:pass" in ids:
        return {"aid": "bid:pass", "score": 0.4,
                "why": f"estimate:stop-loss(cur {cur}>cap {int(cap)})",
                "nodes": nodes}
    return None


def status(k) -> dict:
    st = _load(k) or {}
    return {"stage": st.get("stage"), "lo": st.get("lo"), "hi": st.get("hi"),
            "cur_bid": st.get("cur_bid"), "leader": st.get("leader"),
            "round": st.get("round"), "max_rounds": st.get("max_rounds"),
            "cash": st.get("cash"), "inc": st.get("inc"),
            "log": st.get("log", [])}


def current_activity(k) -> str:
    return f"在拍卖场竞价（第 {(_load(k) or {}).get('stage', 1)} 关）"


def decision_ops() -> list[str]:
    return ["bid:100", "bid:150", "bid:200", "bid:pass"]


_ACT_LABELS = {"bid": "出价"}


def act_label(act: str) -> str:
    return _ACT_LABELS.get(str(act).split(":", 1)[0], str(act))


def render_svg(st: dict) -> str:
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 240" '
             'width="420" height="240">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    parts.append(f'<text x="16" y="26" font-size="13" fill="#8fd3ff">'
                 f'拍卖竞价（第 {st.get("stage", 1)} 关）</text>')
    parts.append(f'<text x="16" y="50" font-size="12" fill="#ffd479">'
                 f'线索：这物品估价 {st.get("lo", 0)} ~ {st.get("hi", 0)}</text>')
    leader = st.get("leader", 0)
    who = {0: "无人", 1: "你"}.get(leader, f"NPC{leader - 9}")
    parts.append(f'<text x="16" y="76" font-size="12" fill="#e8e8f0">'
                 f'当前最高价：{st.get("cur_bid", 0)}（{who}领先）'
                 f'　第 {st.get("round", 0)}/{st.get("max_rounds", 8)} 轮</text>')
    parts.append(f'<text x="16" y="100" font-size="12" fill="#8a90a5">'
                 f'现金 {st.get("cash", 0)}　加价步长 {st.get("inc", 10)}</text>')
    # 价值标尺：区间 + 当前价位置（不剧透真实价值 V）
    lo, hi, cur = st.get("lo", 0), st.get("hi", 1), st.get("cur_bid", 0)
    x0, x1 = 30, 390
    span = max(1, hi - lo)
    def _x(p):
        return int(x0 + (x1 - x0) * min(max((p - lo) / span, 0), 1))
    parts.append(f'<line x1="{x0}" y1="140" x2="{x1}" y2="140" '
                 f'stroke="#2a3042" stroke-width="4"/>')
    parts.append(f'<text x="{_x(cur) - 12}" y="132" font-size="10" '
                 f'fill="#4a9eff">▲当前价</text>')
    parts.append(f'<circle cx="{_x(cur)}" cy="140" r="7" fill="#4a9eff"/>')
    parts.append(f'<text x="{x0}" y="164" font-size="10" fill="#8a90a5">{lo}</text>')
    parts.append(f'<text x="{x1 - 30}" y="164" font-size="10" fill="#8a90a5">{hi}</text>')
    y = 190
    for line in (st.get("log") or [])[-3:]:
        parts.append(f'<text x="16" y="{y}" font-size="11" fill="#6d7590">{line}</text>')
        y += 16
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='auction', label_cn='拍卖竞价')
