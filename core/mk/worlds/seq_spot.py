"""序列找茬（seq_spot）—— 网格/记忆类新游戏（2026-11-30）。

玩法：呈现一串符号序列（大部分按周期规律排布，中间埋 1-2 个异常项）。
动作 `sq_spot:<index>` 标出他认为是异常项的位置：标中 = 成功 → 升关；
标错 = 失败刷新（换一条新序列，签名强制不同）。一眼定夺——不可逆决策。
难度：关数升 → 序列更长（8→22）、周期规律更长更隐蔽、异常 1→2 个。
规矩：序列是物理，找茬靠他的观察——策略不在这里。
"""
from __future__ import annotations

import json
import random

from ..util import now

CURRENCY = "经验"
TOPICS = {  # dict 契约（2026-11-29 教训：tuple 会被 domains() 拆成垃圾键值对）
    "seq_spot_run": {"kind": "activity", "label": "序列找茬", "marks": ()},
}

STATE_KEY = "seq_spot.state"

ALPHABET = ["▲", "●", "◆", "■", "★", "✦", "☯", "❖"]


def _length(stage: int) -> int:
    return min(22, 8 + stage)                # 9..22


def _period(stage: int) -> int:
    return min(6, 2 + stage // 4)            # 2..6（周期越长规律越隐蔽）


def _anomalies_n(stage: int) -> int:
    return 1 if stage < 9 else 2             # 1→2


def _new_state(k) -> dict:
    """按关卡生成一条序列：周期规律打底，中间埋异常项（每次刷新不同）。"""
    from ..stages import state, stage_params
    st = state(k, "seq_spot")
    stage = min(st["stage"], 18)
    n = _length(stage)
    p = _period(stage)
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "seq_spot", st["stage"], st["round"])["mul"]
    anomalies_n = min(max(1, int(round(_anomalies_n(stage) * mul ** 0.3))), 2)
    base = random.sample(ALPHABET, p)         # 周期底纹
    seq = [base[i % p] for i in range(n)]
    # 异常位置从第 p 项之后挑（先让规律露一次脸），互相不贴着
    pool = list(range(p, n))
    random.shuffle(pool)
    picked = []
    for i in pool:
        if all(abs(i - j) >= 2 for j in picked):
            picked.append(i)
        if len(picked) >= anomalies_n:
            break
    for i in picked:
        bad = [s for s in ALPHABET if s != base[i % p]]
        seq[i] = random.choice(bad)
    return {"seq": seq, "anomalies": sorted(picked), "guessed": None,
            "stage": st["stage"], "round": st["round"], "at": now()}


def _load(k) -> dict | None:
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def on(k) -> bool:
    raw = k.kv_get("seq_spot.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "seq_spot.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    return [{"id": f"sq_spot:{i}", "kind": "找茬", "gain": 0.5,
             "why": f"标出第 {i} 项是异常"}
            for i in range(len(st["seq"]))]


def _plan_err(k, where: str, e) -> None:
    """规划路径异常留痕（不吞：plan 出错必须能在 journal 看见）。"""
    try:
        k._journal("seq_spot_plan_error", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def plan(k, *, budget: int = 20000) -> dict | None:
    """按已见序列的周期模式找异常位置（纯只读）。

    对 p=2..6 试周期：用前 p 项当底纹，统计 p 之后偏离底纹的位置。选
    **支撑最多、偏离 1–2 个** 的周期，返回最早的那个异常位置。序列太短、
    找不到可靠周期、或没有任何偏离 → None（交给 bandit 探索）。
    不读状态里的隐藏答案 anomalies。预算耗尽/异常 → None。
    """
    try:
        return _plan(k, int(budget))
    except Exception as e:                                  # noqa: BLE001
        _plan_err(k, "plan", e)
        return None


def _plan(k, budget: int) -> dict | None:
    if budget <= 1:
        return None
    st = _load(k)
    if not st:
        return None
    seq = st.get("seq") or []
    n = len(seq)
    if n < 4:
        return None
    aid_set = {a["id"] for a in affordances(k)}
    nodes = 0
    best = None
    for p in range(2, min(6, n // 2) + 1):
        nodes += n
        if nodes > budget:
            return None
        base = {r: seq[r] for r in range(p)}
        mism = [i for i in range(p, n) if seq[i] != base[i % p]]
        if not mism or len(mism) > 2:
            continue
        support = (n - p) - len(mism)
        if support < p:                     # 符合底纹的位置太少：模式不足
            continue
        key = (-support, len(mism), p)
        if best is None or key < best[0]:
            best = (key, p, mism, support)
    if best is None:
        return None
    _key, p, mism, support = best
    for i in mism:
        aid = f"sq_spot:{i}"
        if aid not in aid_set:
            continue
        score = round(min(1.0, support / max(1, n - p)), 3)
        return {"aid": aid, "score": score,
                "why": f"seq_spot:period{p}({len(mism)}异常)",
                "nodes": nodes}
    return None


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _save(k, _new_state(k))
        st = _load(k)
    base = aid.split(":", 1)[0]
    if base != "sq_spot":
        return {"ok": False, "why": f"未知动作 {aid}"}
    try:
        i = int(aid.split(":", 1)[1])
    except ValueError:
        return {"ok": False, "why": f"位置不合法 {aid}"}
    n = len(st["seq"])
    if not (0 <= i < n):
        return {"ok": False, "why": f"越界位置 {aid}"}
    st["guessed"] = i
    won = i in st["anomalies"]
    if won:
        result = f"第 {i} 项确实是异常——找对了！这一关通过。"
    else:
        ans = "、".join(str(a) for a in st["anomalies"])
        result = f"第 {i} 项其实守规律——标错了。异常在 {ans}，失败"
    import hashlib as _hl
    from ..stages import attempt, report
    rep = report(k, "seq_spot", won)
    # 签名强制：新序列签名与上次相同就重摇
    for _ in range(8):
        st2 = _new_state(k)
        _sig = _hl.md5(json.dumps(st2["seq"], sort_keys=True).encode()).hexdigest()
        _att = attempt(k, "seq_spot", _sig)
        if _att["sig_ok"]:
            break
    _save(k, st2)
    return {"ok": True, "affordance": aid, "result": result,
            "won": won, "run_done": True, "stage": rep["stage"],
            "wins": rep["wins"], "fails": rep["fails"]}


def status(k) -> dict:
    st = _load(k) or {}
    return {"stage": st.get("stage"), "length": len(st.get("seq") or []),
            "guessed": st.get("guessed")}


def current_activity(k) -> str:
    return f"在序列找茬第 {(_load(k) or {}).get('stage', 1)} 关"


def decision_ops() -> list[str]:
    return ["sq_spot"]


def act_label(act: str) -> str:
    return f"标记第 {act.split(':', 1)[1]} 项" if act.startswith("sq_spot:") else act


def render_svg(st: dict) -> str:
    """实时画面：序列横排（异常不剧透——只画符号与下标）。"""
    seq = st.get("seq") or []
    guessed = st.get("guessed")
    cell = 30
    width = max(len(seq) * cell, 60)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 60" '
             f'width="{width}" height="60">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    for i, s in enumerate(seq):
        fill = "#2b3550" if i == guessed else "#1e2230"
        x = i * cell + 2
        parts.append(f'<rect x="{x}" y="6" width="{cell-6}" height="{cell-6}" '
                     f'fill="{fill}" rx="4"/>')
        parts.append(f'<text x="{x+(cell-6)/2}" y="26" font-size="13" fill="#fff" '
                     f'text-anchor="middle">{s}</text>')
        parts.append(f'<text x="{x+(cell-6)/2}" y="50" font-size="9" fill="#8892a8" '
                     f'text-anchor="middle">{i}</text>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='seq_spot', label_cn='序列找茬')
