"""时间线拼图（timeline）—— 文本/博弈类游戏（2026-11-30）。

玩法：从 raw 表（他的真实记忆，只读）抽相邻的 5-8 条经历，按时间
打乱成卡牌；动作 = `pick:<卡号>` 逐张把卡片按"发生先后"排进序列，
排满自动结算；也可以 `order:<序列>` 一次提交。排对 = 成功（考察
时序记忆与自传）。raw 不够时退回内置合成事件（测试/空库兜底）。
难度：关数升 → 事件更多。规矩：只读 raw/judge，绝不修改。
"""
from __future__ import annotations

import hashlib as _hl
import json
import random

from ..util import now

CURRENCY = "经验"
TOPICS = {
    "timeline_run": {"kind": "activity", "label": "时间线拼图", "marks": ()},
}

STATE_KEY = "timeline.state"

# raw 不足时的合成记忆（兜底，测试与空库用；按时间升序）
FALLBACK = [
    ("在旧书店淘到一本缺角的诗集", "2025-03-02 10:20"),
    ("第一次自己修好了漏水的龙头", "2025-05-11 16:40"),
    ("把窗台那盆薄荷分了三盆送人", "2025-08-09 09:05"),
    ("深夜给老友写了一封很长的信", "2025-10-21 23:15"),
    ("在暴雨里把伞让给了赶车的人", "2025-12-06 18:30"),
    ("学会了一道要等两小时的高汤", "2026-02-14 12:00"),
    ("把一年前的笔记重读了一遍", "2026-04-19 21:45"),
    ("在山顶看完日出才下山", "2026-06-30 05:50"),
]


def _pick_from_raw(k, n: int) -> list[dict]:
    """从 raw 抽相邻 n 条真实经历（按 captured_at 升序、秒级去重）。只读。"""
    evs, seen = [], set()
    try:
        rows = k.db.execute(
            "SELECT body, captured_at FROM raw "
            "WHERE deleted_at IS NULL AND body IS NOT NULL "
            "ORDER BY captured_at DESC LIMIT 300").fetchall()
    except Exception:
        rows = []
    for r in rows:                                  # DESC → 倒着收集
        ts = str(r["captured_at"] or "")[:19]
        body = str(r["body"] or "").strip().replace("\n", " ")
        if not ts or len(body) < 4 or ts in seen:
            continue
        seen.add(ts)
        evs.append({"text": body[:60], "at": ts})
    evs.reverse()                                   # 升序
    if len(evs) < n:
        return []
    start = random.randrange(0, len(evs) - n + 1)
    return evs[start:start + n]


def _n_events(stage: int) -> int:
    return min(8, 4 + (stage + 1) // 2)             # 1关=5 … 7关+=8


def _new_state(k) -> dict:
    from ..stages import attempt, state, stage_params
    st = state(k, "timeline")
    n = _n_events(st["stage"])
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "timeline", st["stage"], st["round"])["mul"]
    n = min(8, n + (1 if mul >= 2.0 and n < 8 else 0))
    cards = _pick_from_raw(k, n)
    if len(cards) < n:                              # 兜底：合成记忆
        cards = [{"text": t, "at": a} for t, a in FALLBACK[:n]]
    order = list(range(len(cards)))
    random.shuffle(order)                           # 展示顺序（打乱）
    return {"cards": cards, "order": order, "picked": [],
            "n": len(cards), "stage": st["stage"], "round": st["round"],
            "at": now()}


def _load(k):
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def on(k) -> bool:
    raw = k.kv_get("timeline.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "timeline.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def _disp(st: dict) -> list[dict]:
    """展示卡片：按打乱后的顺序，卡号 = 展示序号。"""
    return [st["cards"][i] for i in st["order"]]


def _finish(k, st: dict, won: bool, result: str) -> dict:
    from ..stages import attempt, report
    rep = report(k, "timeline", won)
    for _ in range(8):
        st2 = _new_state(k)
        sig = _hl.md5(json.dumps([c["text"] for c in st2["cards"]],
                                 sort_keys=True).encode()).hexdigest()
        if attempt(k, "timeline", sig)["sig_ok"]:
            break
    _save(k, st2)
    return {"ok": True, "affordance": "pick", "result": result,
            "won": won, "run_done": True, "stage": rep["stage"],
            "wins": rep["wins"], "fails": rep["fails"]}


def _check_and_finish(k, st: dict) -> dict:
    """picked 排满 → 结算：picked 里的展示序号按真实时序排对才算赢。"""
    seq = st["picked"]
    truth = [st["order"][i] for i in seq]           # 展示序号 → 原始时序位次
    won = truth == sorted(truth) and len(set(truth)) == st["n"]
    if won:
        return _finish(k, st, True,
                       "时间线拼对了——每件事都落回了它发生的先后。")
    miss = sum(1 for a, b in zip(truth, sorted(truth)) if a != b)
    return _finish(k, st, False,
                   f"时间线没有拼对（{miss} 张卡放错了位置）。")


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _save(k, _new_state(k))
        st = _load(k)
    base, _, arg = aid.partition(":")
    if base == "pick":
        try:
            i = int(arg)
        except ValueError:
            return {"ok": False, "why": "卡号不对"}
        if not (0 <= i < st["n"]):
            return {"ok": False, "why": "没有这张卡"}
        if i in st["picked"]:
            return {"ok": False, "why": "这张卡已经排进去了"}
        st["picked"].append(i)
        disp = _disp(st)[i]["text"]
        if len(st["picked"]) >= st["n"]:
            return _check_and_finish(k, st)
        _save(k, st)
        return {"ok": True, "affordance": aid,
                "result": f"把「{disp[:24]}…」排进了第 {len(st['picked'])} 位",
                "picked": len(st["picked"])}
    if base == "order":
        try:
            seq = [int(x) for x in str(arg).replace("，", ",").split(",") if x.strip()]
        except ValueError:
            return {"ok": False, "why": "序列格式不对"}
        if sorted(seq) != list(range(st["n"])):
            return {"ok": False, "why": "序列必须是 0..n-1 的一个排列"}
        st["picked"] = seq
        return _check_and_finish(k, st)
    return {"ok": False, "why": f"未知动作 {aid}"}


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    disp = _disp(st)
    return [{"id": f"pick:{i}", "kind": "排序", "gain": 0.5,
             "why": f"把「{disp[i]['text'][:18]}…」排进下一个位置"}
            for i in range(st["n"]) if i not in st["picked"]]


def _plan_err(k, where: str, e) -> None:
    """规划异常留痕（不吞：journal 里能看见 timeline_plan_error）。"""
    try:
        k._journal("timeline_plan_error", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def plan(k, *, budget: int = 20000) -> dict | None:
    """按事件时间排序，选当前最确定的下一张卡（纯只读）。

    时间戳是卡面可见信息（status 里本来就给出）。取尚未排入的卡里时间最早
    的那张；有时间并列、缺时间、或已排序列里出现了更晚的卡（顺序已经错了）
    → 不确定，返回 None，交给 bandit 兜底。aid 一定来自 affordances()。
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
    n = int(st.get("n") or 0)
    picked = list(st.get("picked") or [])
    if n <= 0 or len(picked) >= n:
        return None
    disp = _disp(st)
    times: dict[int, str] = {}
    nodes = 0
    for i, c in enumerate(disp):                 # 读一遍所有卡面（时间线索）
        nodes += 1
        if nodes > budget:
            return None
        ts = str(c.get("at") or "").strip()
        if not ts:
            return None                          # 没有时间线索 → 不确定
        times[i] = ts
    rem = [i for i in range(n) if i not in picked]
    if not rem:
        return None
    earliest = min(times[i] for i in rem)
    cands = [i for i in rem if times[i] == earliest]
    if len(cands) != 1:
        return None                              # 时间并列 → 不确定
    if any(times[p] > earliest for p in picked):
        return None                              # 已排的比当前最早还晚 → 不赌
    aid = f"pick:{cands[0]}"
    if aid not in {a["id"] for a in affordances(k)}:
        return None
    return {"aid": aid, "score": 1.0,
            "why": f"time:earliest({nodes}节点)", "nodes": int(nodes)}


def status(k) -> dict:
    st = _load(k) or {}
    return {"stage": st.get("stage"), "n": st.get("n"),
            "picked": st.get("picked", []),
            "cards": [{"i": i, "text": c["text"], "at": c["at"]}
                      for i, c in enumerate(_disp(st) if st else [])]}


def current_activity(k) -> str:
    return f"在拼时间线（第 {(_load(k) or {}).get('stage', 1)} 关）"


def decision_ops() -> list[str]:
    return ["pick:0", "pick:1", "pick:2", "pick:3", "order:0,1,2,3,4"]


_ACT_LABELS = {"pick": "排一张卡", "order": "一次提交排序"}


def act_label(act: str) -> str:
    return _ACT_LABELS.get(str(act).split(":", 1)[0], str(act))


def render_svg(st: dict) -> str:
    """信息面板：打乱的事件卡 + 已排序列 + 时间轴槽位。"""
    disp = _disp(st) if st else []
    n = st.get("n", len(disp))
    picked = st.get("picked") or []
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 440 260" '
             'width="440" height="260">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    parts.append(f'<text x="16" y="26" font-size="13" fill="#8fd3ff">'
                 f'时间线拼图（第 {st.get("stage", 1)} 关，{n} 张卡）</text>')
    y = 50
    for i, c in enumerate(disp):
        mark = f'→ 已排第 {picked.index(i) + 1} 位' if i in picked else ""
        parts.append(f'<rect x="14" y="{y - 13}" width="412" height="20" '
                     f'fill="#1e2230" rx="4"/>')
        parts.append(f'<text x="22" y="{y}" font-size="11" fill="#e8e8f0">'
                     f'[{i}] {c["text"][:26]} {mark}</text>')
        y += 24
    y += 6
    parts.append(f'<line x1="20" y1="{y}" x2="420" y2="{y}" stroke="#2a3042" stroke-width="2"/>')
    for slot in range(n):
        cx = 24 + slot * (396 // max(1, n))
        fill = "#1f7a3d" if slot < len(picked) else "#262b3d"
        parts.append(f'<circle cx="{cx}" cy="{y}" r="7" fill="{fill}"/>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='timeline', label_cn='时间线拼图')
