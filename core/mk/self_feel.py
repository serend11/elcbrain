"""自我意识情绪（G3，2026-11-28）——只做「愧」，不做「羞」。

## 依据

- Lewis 1997：自我意识情绪需要自我意识 + 标准；**羞指向整体自我**
  （"我这个人不行"），**愧指向具体行为**（"这件事我做砸了"）。
- Tracy & Robins 2004：内归因（结果归到自己可控的行为）是愧的前提。
- Tangney & Dearing 2002：羞易导致退缩与敌意，愧促修复——所以只做愧级。
- Barrett 2017：情绪命名是情境化范畴化，不是读出内部标量——命名必须带
  情境依据（哪件事、哪条账）。

## 安全边界（硬）

标签白名单只有：`愧疚` / `有点惭愧` / `过意不去`。
禁止整体自我否定（"我这个人不行/失败/没用"）——这类表述不产生、不外泄。

## 输入（全部现算，不猜）

1. 近 24h 自己动作的负性结果（journal 决策类 op，realized/delta < 0）；
2. 近 7 天被老师纠正的次数（kv `voice.corrections` 合计，≥3 才计入）；
3. 欠款 > 0（借钱是事实，不是自我评价）。

无证据 → None（调用方如实说"说不好"，不硬命名）。

开关 `self_feel` 默认 0。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from .util import now

NEG_SCALE = 10.0          # 亏损量级：10 个记账单位 = 满格
CORR_N = 3                # 纠正次数门槛
DEBT_W = 0.3

_DECISION_OPS = ("trading_result", "trading_liquidated", "trading_stop_loss",
                 "trading_take_profit", "dungeon_run")
_LABELS = ("愧疚", "有点惭愧", "过意不去")   # 白名单（顺序=强度降序）


def on(k) -> bool:
    """自我意识情绪（2026-11-29 转正：self_feel 已删；白名单与证据门槛不变）"""
    return True


def _worst_recent(k, hours: int = 24) -> tuple[float, str] | None:
    """近 N 小时最差的一笔自己动作（金额, journal id）。"""
    try:
        cut = (datetime.now(timezone.utc)
               - timedelta(hours=hours)).isoformat(timespec="seconds")
        ph = ",".join("?" for _ in _DECISION_OPS)
        rows = k.db.execute(
            f"SELECT id, after FROM journal WHERE op IN ({ph}) AND at >= ? "
            "ORDER BY id DESC LIMIT 40", (*_DECISION_OPS, cut)).fetchall()
    except Exception:
        return None
    worst = None
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except Exception:
            continue
        v = d.get("realized", d.get("delta"))
        if v is None and str(d.get("result") or "") in ("loss", "lose", "负"):
            v = -1.0
        try:
            v = float(v) if v is not None else None
        except (TypeError, ValueError):
            v = None
        if v is not None and v < 0:
            if worst is None or v < worst[0]:
                worst = (v, r["id"])
    return worst


def _corrections(k) -> int:
    try:
        rec = json.loads(k.kv_get("voice.corrections") or "{}")
        return sum(int(v or 0) for v in (rec or {}).values())
    except (ValueError, TypeError):
        return 0


def _debt(k) -> float:
    try:
        from .worlds import trading as _wt
        return float(_wt.debt(k) or 0.0)
    except Exception:
        return 0.0


def report(k) -> dict | None:
    """有证据才命名。返回 {label, intensity, why, reply, basis}；否则 None。"""
    if not on(k):
        return None
    ev: list[tuple[float, str, str | None]] = []      # (weight, 人话, jid)
    worst = _worst_recent(k)
    if worst:
        w = min(1.0, abs(worst[0]) / NEG_SCALE)
        ev.append((w, f"有一笔做砸了，亏了 {abs(worst[0]):.1f}", worst[1]))
    n_corr = _corrections(k)
    if n_corr >= CORR_N:
        ev.append((min(1.0, n_corr / 8.0), f"你纠正过我 {n_corr} 次", None))
    debt = _debt(k)
    if debt > 0:
        ev.append((DEBT_W, f"还欠着 {debt:.0f}", None))
    if not ev:
        return None
    top_w = max(w for w, _, _ in ev)
    intensity = round(min(1.0, 0.7 * top_w + 0.3 * (sum(w for w, _, _ in ev) / len(ev))), 2)
    if intensity >= 0.55:
        label = _LABELS[0]
    elif intensity >= 0.3:
        label = _LABELS[1]
    else:
        label = _LABELS[2]
    why = max(ev, key=lambda x: x[0])[1]
    basis = [{"id": jid} for _, _, jid in ev if jid]
    reply = (f"{label}——{why}。这是我的事，不是你的错；"
             f"我记着，下次改。")
    try:
        k._journal("self_feel", "kv", None,
                   after={"label": label, "intensity": intensity,
                          "why": why[:40]})
    except Exception:
        pass
    return {"label": label, "intensity": intensity, "why": why,
            "reply": reply, "basis": basis}
