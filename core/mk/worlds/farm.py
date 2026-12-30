"""种田世界（C-4，2026-11-26）—— 第二个世界，用来证明分派器真的不认识世界。

设计立场（与 `worlds/__init__.py` 的接口清单逐项对齐）：
  · 这里没有任何"心智"名词：没有 intent、没有因子、没有情绪。只有一块地、
    一份账、四个动作，以及世界自己的一拍（`beat`）。
  · 状态全部落在 kv 的 `farm.*` 命名空间，换世界不串味。
  · 每一次动作都留一条 journal（`farm_cycle`），`after` 里带决策当时的状态、
    动作、参数和结果——复盘层（postmortem）只通过接口问，不 import 这里。

它不 import trading，也不 import 任何心智模块。`mk.world` 按 kv world.id 转发。

猜的接口细节（README/接口清单没写死的地方，按最保守的形状实现）：
  · status() 的通用字段沿用 v110 测试认的形状：currency/balance/equity/
    daily_cost/activities。
  · events() 每条带 kind（cost/gain/info）与 text；activity_events() 每条带
    id/at/activity/delta。
  · event_params() 至少给 state/act，再给本世界的决策参数；event_result()
    给这次动作对资源的净变化（负数=花掉/亏掉）。
  · FEEL / FEEL_SCALE 不在必需清单里，但 trading 有、world.py 会再导出，
    这里补一份同形状的常量，避免将来按缺省世界读常量时炸。
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone

try:                                      # 与 sokoban/minesweeper 同形
    from core.world.action import declare, lookup
except ImportError:                       # pragma: no cover
    from world.action import declare, lookup

# farm 是 v42 训练集之外的**未见世界**（GID 里没有它 → 运行时 gid=-1，
# W 走零世界嵌入）。动作语义仍按通用四类声明，器官不认"种地"这个词：
#   sow  = place  （在空地块上放下作物）
#   tend = toggle （给地块切换"浇过水"）
#   reap = remove （把成熟作物摘走）
#   rest = none   （什么都不改变局面）
# selector 用 cell（0..8 的 3×3 桶）。farm 只有一个地块，固定落在桶 0。
declare("farm", "sow", "place", "cell")
declare("farm", "tend", "toggle", "cell")
declare("farm", "reap", "remove", "cell")
declare("farm", "rest", "none", "none")


def semantics(aid: str):
    """farm 动作 id → ActionSem（`sow:field` 等前缀已在上面注册）。"""
    return lookup("farm", aid)


# ── 世界常量（接口清单要求的三个）─────────────────────────────
CURRENCY = "谷"
ACTIVITIES = ("sow", "tend", "reap", "rest")
# 契约话题（condition/resource/activity 是**标准 id**，见 worlds/__init__.py）
# + 本世界自己的扩展话题。
TOPICS = {
    "condition": {"label": "天时",
                  "marks": ("天气", "天时", "地气", "干不干", "下雨")},
    "resource": {"label": "余粮",
                 "marks": ("余粮", "还剩多少", "够不够吃", "账上", "收成")},
    "activity": {"label": "种地",
                 "marks": ("种地", "种田", "下地", "农活"),
                 "count_marks": ("几回", "几次", "多少回"),
                 "count_verbs": ("种", "收", "浇")},
}

# 与 trading 同名的可选常量（不在必需清单，补上更省事）
FEEL = {"gain": 1.0, "cost": -1.0, "flat": 0.0}
FEEL_SCALE = 5.0

# ── 本地规则（这些是"世界"的知识，心智永远看不到）────────────
CROP = "麦"
PRICE = 1.0              # 一谷卖多少钱
SEED_COST = 2.0          # 播一次种的成本
UPKEEP = 0.05            # 每拍的地租/水钱
START_BALANCE = 50.0     # 初始家底
YIELD_WATERED = 4        # 照料过的收成（谷）
YIELD_DRY = 3            # 没照料过的收成（谷）

STATE_KEY = "farm.state"
NOTES_KEY = "farm.notes"      # speak_note 追加到这里
ON_KEY = "farm.on"
DECISION_OPS = ("farm_cycle", )

_ACT_LABELS = {
    "sow": "播种",
    "tend": "照料",
    "reap": "收割",
    "rest": "歇着",
}
_PARAM_LABELS = {"plot": "地块", "water": "浇水", "crop": "作物"}
_PARAM_UNITS = {"plot": "块", "water": "次", "crop": ""}


# ── 小工具 ──────────────────────────────────────────────────
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _since_iso(days: float) -> str:
    return (datetime.now(timezone.utc)
            - timedelta(days=max(0.0, float(days)))).isoformat()


def _vkey(v) -> str:
    """和复盘层同口径的取值键（数字用 %g，其它原样）。"""
    try:
        return "%g" % float(v)
    except (TypeError, ValueError):
        return str(v)


def _default_state() -> dict:
    return {"day": 0, "balance": START_BALANCE, "stage": 0, "watered": False,
            "crop": CROP, "harvested": 0, "last": None, "last_delta": 0.0}


def _new_state(k, seed: int | None = None) -> dict:
    """按 seed 生成一局农场的初始状态（数据生成的种子链入口）。

    `stage/watered/balance/harvested/day` 都由 `random.Random(seed)` 决定；
    这些量全部进入 `world_projection.ents_farm` 的编码（stage→agent、harvested→
    goal、balance→coin、watered→switch），所以不同 seed 的农场数据不再相同。
    seed=None 时 `random.Random(None)` 走 OS 熵（生产行为不变）。
    `_default_state` 保留给旧调用（没有种子的场景）。
    """
    rng = random.Random(seed)
    st = _default_state()
    # 初始地块阶段：偏空/幼苗，偶尔已成熟——保证 5 个 seed 里至少出现多种阶段
    st["stage"] = rng.choice((0, 0, 1, 2, 3))
    st["watered"] = bool(rng.getrandbits(1)) if int(st["stage"]) > 0 else False
    st["balance"] = round(START_BALANCE + rng.uniform(-12.0, 12.0), 2)
    st["day"] = int(rng.randrange(0, 4))
    st["harvested"] = int(rng.randrange(0, 4))
    return st


def _load(k) -> dict:
    st = _default_state()
    try:
        raw = k.kv_get(STATE_KEY)
        got = json.loads(raw) if raw else {}
    except Exception:
        got = {}
    if isinstance(got, dict):
        st.update({key: got[key] for key in st if key in got})
    try:
        st["balance"] = float(st["balance"])
    except (TypeError, ValueError):
        st["balance"] = START_BALANCE
    try:
        st["stage"] = int(st["stage"])
    except (TypeError, ValueError):
        st["stage"] = 0
    st["watered"] = bool(st["watered"])
    return st


def _save(k, st: dict) -> None:
    try:
        k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))
    except Exception:
        pass


def _json_after(row) -> dict:
    try:
        d = json.loads(row["after"] or "{}")
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _journal(k, op: str, after: dict) -> None:
    try:
        k._journal(op, "kv", None, after=after)
    except Exception:
        pass


# ── 现状 ────────────────────────────────────────────────────
def status(k) -> dict:
    st = _load(k)
    growing = max(0, min(3, int(st["stage"]))) * 0.5
    equity = float(st["balance"]) + growing
    return {
        "world": "farm",
        "currency": CURRENCY,
        "balance": round(float(st["balance"]), 2),
        "equity": round(equity, 2),
        "daily_cost": UPKEEP,
        "activities": list(ACTIVITIES),          # 契约：活动 id（人话在 label/read 里）
        "activity_labels": {a: _ACT_LABELS[a] for a in ACTIVITIES},
        "day": int(st["day"]),
        "stage": int(st["stage"]),
        "crop": str(st["crop"]),
        "watered": bool(st["watered"]),
        "harvested": int(st["harvested"]),
        "last_activity": st.get("last"),
    }


def read(k, topic: str) -> dict | None:
    """按标准话题读**抽象量**（档位由心智做，这里只给数）。"""
    st = _load(k)
    topic = str(topic or "")
    stage = int(st["stage"])
    bal = float(st["balance"])
    if topic in ("resource", "farm", "harvest"):
        return {"amount": round(bal, 2),
                "worth": round(bal + max(0, min(3, stage)) * 0.5, 2),
                "buffer_days": round(bal / UPKEEP, 1) if UPKEEP else None,
                "harvested": int(st["harvested"])}
    if topic == "condition":
        # holding=没在手上的东西（农场没有"持仓"概念，别让它冒充）
        return {"value": float(stage), "level": round(min(1.0, stage / 3.0), 3),
                "range": 3.0, "holding": 0, "stage": stage,
                "wet": 1.0 if st["watered"] else 0.0}
    if topic == "activity":
        return {"rounds": int(st["harvested"]),
                "holding": stage, "amount": round(bal, 2), "unit": CURRENCY}
    if topic == "weather":
        return {"value": 1.0 if st["watered"] else 0.0,
                "level": 1.0 if st["watered"] else 0.0,
                "range": 0.0, "holding": stage}
    return None



def count(k, days: int = 1) -> dict:
    """契约形状：最近 N 天做完多少回 / 赢多少回 / 净结果 / 单位。

    额外带 by_activity 供世界自己诊断，但 {rounds,wins,net,unit} 一定有。
    """
    out = {"rounds": 0, "wins": 0, "net": 0.0, "unit": "次",
           "by_activity": {}}
    try:
        rows = k.db.execute(
            "SELECT op, after FROM journal WHERE at >= ? AND op LIKE 'farm%'",
            (_since_iso(days),)).fetchall()
    except Exception:
        return out
    for r in rows:
        if r["op"] != "farm_cycle":
            continue
        d = _json_after(r)
        act = str(d.get("activity") or "")
        try:
            delta = float(d.get("result") or d.get("delta") or 0.0)
        except (TypeError, ValueError):
            delta = 0.0
        out["rounds"] += 1
        out["net"] = round(out["net"] + delta, 4)
        if delta > 0:
            out["wins"] += 1
        if act:
            out["by_activity"][act] = out["by_activity"].get(act, 0) + 1
    return out

def current_activity(k):
    return _load(k).get("last")


# ── 事件 ────────────────────────────────────────────────────
def event_text(op: str, d: dict) -> str:
    """一次事件的人话。相同的事只有一个说法（复盘层只认这一份）。"""
    d = d or {}
    if op == "farm_cycle":
        act = str(d.get("activity") or d.get("act") or "")
        label = _ACT_LABELS.get(act, act or "干活")
        delta = d.get("result")
        if delta is None:
            delta = d.get("delta")
        delta = float(delta or 0.0)
        if delta < 0:
            return f"我{label}，花掉 {abs(delta):.1f}{CURRENCY}。"
        if delta > 0:
            return f"我{label}，进账 {delta:.1f}{CURRENCY}。"
        return f"我{label}，账上没动。"
    if op == "farm_cost":
        amount = float(d.get("amount") or 0.0)
        return f"地租与水钱扣了 {amount:.2f}{CURRENCY}。"
    if op == "farm_fund":
        amount = float(d.get("amount") or 0.0)
        return f"我往田里添了 {amount:.1f}{CURRENCY}。"
    return ""


def _feel(delta: float, why: str) -> dict:
    """事件的情绪分量（沿用缺省世界 event_feel 的三元形状）。"""
    dv = max(-1.0, min(1.0, float(delta) / FEEL_SCALE))
    return {"dv": round(dv, 4), "da": 0.0, "why": why or ""}


def events(k, since_id: int = 0, limit: int = 50) -> list[dict]:
    """最近的世界事件，按 id 升序。"""
    try:
        rows = k.db.execute(
            "SELECT id, at, op, after FROM journal "
            "WHERE id > ? AND op LIKE 'farm%' ORDER BY id ASC LIMIT ?",
            (int(since_id), int(limit))).fetchall()
    except Exception:
        return []
    out = []
    for r in rows:
        d = _json_after(r)
        op = str(r["op"])
        if op == "farm_cost":
            delta = -float(d.get("amount") or 0.0)
        else:
            delta = float(d.get("result") or d.get("amount") or 0.0)
        kind = "cost" if delta < 0 else ("gain" if delta > 0 else "info")
        text = event_text(op, d)
        out.append({"id": int(r["id"]), "at": r["at"], "op": op, "kind": kind,
                    "text": text, "data": d, "delta": round(delta, 4),
                    "feel": _feel(delta, text), "activity": d.get("activity")})
    return out


def event_feel(k, event_id: int):
    """这一事件对"我"的情绪分量（-1..1），不编：没这条就 None。"""
    try:
        row = k.db.execute(
            "SELECT id, op, after FROM journal WHERE id = ?",
            (int(event_id),)).fetchone()
    except Exception:
        row = None
    if not row:
        return None
    d = _json_after(row)
    op = str(row["op"])
    delta = float(d.get("result") or d.get("amount") or 0.0)
    if op == "farm_cost":
        delta = -abs(delta)
    return {"id": int(row["id"]), "delta": round(delta, 4),
            **_feel(delta, event_text(op, d))}


def event_params(d: dict) -> dict:
    """把一条留痕拆成复盘层认识的参数。"""
    d = d or {}
    return {
        "state": str(d.get("state") or ""),
        "act": str(d.get("act") or d.get("activity") or ""),
        "plot": int(d.get("plot") or 0),
        "water": int(d.get("water") or 0),
        "crop": str(d.get("crop") or CROP),
    }


def event_result(d: dict):
    """这次动作对资源的净变化（负=花掉，正=进账）。"""
    d = d or {}
    try:
        return round(float(d.get("result", d.get("delta", 0.0)) or 0.0), 4)
    except (TypeError, ValueError):
        return 0.0


def activity_events(k, limit: int = 300) -> list[dict]:
    """活动-资源对，按时间升序（`discovery` 的输入）。"""
    ph = ",".join("?" for _ in DECISION_OPS)
    try:
        rows = k.db.execute(
            f"SELECT id, at, op, after FROM journal WHERE op IN ({ph}) "
            f"ORDER BY id DESC LIMIT ?",
            (*DECISION_OPS, int(limit))).fetchall()
    except Exception:
        return []
    out = []
    for r in reversed(rows):
        d = _json_after(r)
        act = d.get("activity")
        if not act:
            continue
        out.append({"id": int(r["id"]), "at": r["at"], "op": str(r["op"]),
                    "activity": str(act), "delta": event_result(d)})
    return out


# ── 选择 ────────────────────────────────────────────────────
def affordances(k) -> list[dict]:
    """此刻能做什么（只枚举，不决定）。id 里不藏世界参数给心智用。"""
    return [
        {"id": "sow:field", "kind": "commit_resource", "activity": "sow",
         "label": _ACT_LABELS["sow"], "exposure": 0.2, "reversible": 0.2,
         "latency": 1.0, "info_gain": 0.0, "cost": SEED_COST},
        {"id": "tend:field", "kind": "probe", "activity": "tend",
         "label": _ACT_LABELS["tend"], "exposure": 0.0, "reversible": 1.0,
         "latency": 0.0, "info_gain": 0.5},
        {"id": "reap:field", "kind": "withdraw", "activity": "reap",
         "label": _ACT_LABELS["reap"], "exposure": 0.0, "reversible": 1.0,
         "latency": 0.0, "info_gain": 0.0},
        {"id": "rest:shade", "kind": "wait", "activity": "rest",
         "label": _ACT_LABELS["rest"], "exposure": 0.0, "reversible": 1.0,
         "latency": 0.0, "info_gain": 0.0},
    ]


def outcomes(k, limit: int = 50) -> list[dict]:
    """最近几次动作的结果（新的在前）。"""
    acts = activity_events(k, limit)
    out = []
    for e in reversed(acts[-int(limit):]):
        out.append({**e, "label": _ACT_LABELS.get(e["activity"], e["activity"]),
                    "text": event_text("farm_cycle", e)})
    return out


# ── 复盘 ────────────────────────────────────────────────────
def _bucket(k, limit: int = 800) -> list[dict]:
    acts = activity_events(k, limit)
    buckets: dict[str, list[dict]] = {}
    for e in acts:
        buckets.setdefault(e["activity"], []).append(e)
    out = []
    for act, evs in buckets.items():
        moved = [e for e in evs if abs(float(e["delta"] or 0.0)) > 0]
        pos = sum(1 for e in moved if e["delta"] > 0)
        neg = len(moved) - pos
        total = sum(float(e["delta"] or 0.0) for e in evs)
        out.append({
            "activity": act, "label": _ACT_LABELS.get(act, act),
            "n": len(evs), "moved": len(moved),
            "same": max(pos, neg) if moved else 0,
            "strength": round(max(pos, neg) / len(moved), 4) if moved else 0.0,
            "total_delta": round(total, 4),
            "mean": round(total / len(evs), 4) if evs else 0.0,
            "evs": [e["id"] for e in evs[-5:]],
        })
    out.sort(key=lambda x: (-x["strength"], -x["n"]))
    return out


def attribution(k, min_events: int = 6, min_bucket: int = 2) -> dict:
    """契约形状：{"n","say","factors","basis"}；留痕不足时 say=None（不编）。"""
    buckets = [b for b in _bucket(k)
               if b["n"] >= int(min_events) and b["moved"] >= int(min_bucket)]
    acts = activity_events(k, 400)
    if len(acts) < int(min_events) or not buckets:
        return {"n": len(acts), "say": None, "factors": [], "basis": []}
    buckets.sort(key=lambda b: -abs(b["mean"]))
    b0 = buckets[0]
    say = (f"我翻了自己的账（{len(acts)} 次）：「{b0['label']}」这类事平均每次 "
           f"{b0['mean']:+.1f}，一共 {b0['n']} 次。这是账上算出来的。")
    return {"n": len(acts), "say": say,
            "factors": [{"name": "activity", "best": b0["activity"],
                         "mean": b0["mean"], "n": b0["n"],
                         "mean_best": b0["mean"], "mean_worst": None,
                         "gap": round(abs(b0["mean"]), 3),
                         "basis": list(b0.get("evs") or [])[:5]}],
            "basis": [{"id": i} for i in list(b0.get("evs") or [])[:5]]}


def trade_count(k, days: int = 1) -> dict:
    """契约别名：与 count 同形状（rounds/wins/net/unit）。"""
    return count(k, days)


def decision_ops() -> tuple:
    return DECISION_OPS


def decision_params() -> tuple:
    return ("plot", "water")
def param_format(name: str, v) -> str:
    name = str(name)
    if name == "plot":
        try:
            return f"{int(v)}号地"
        except (TypeError, ValueError):
            return str(v)
    if name == "water":
        try:
            return "浇过" if int(v) else "没浇"
        except (TypeError, ValueError):
            return str(v)
    if name == "crop":
        return str(v)
    return str(v)
def _stage_of(state: str) -> int:
    """状态串约定：d<天>|s<阶段>|<干/湿>。取不出来就按 0 算。"""
    try:
        part = str(state).split("|")[1]
        return int(part.lstrip("s"))
    except Exception:
        return 0


def action_values(k, state: str) -> dict:
    """同状态下，他自己给各动作的估值（复盘层拿来反事实）。"""
    stage = _stage_of(state)
    vals = {"sow": 0.20, "tend": 0.25, "reap": 0.10, "rest": 0.05}
    if stage <= 0:
        vals["sow"] = 0.70
    elif stage >= 3:
        vals["reap"] = 0.80
    else:
        vals["tend"] = 0.65
    return vals


def param_values(k, state: str, name: str) -> dict:
    """同状态下，同一参数的各取值他估值多少（键用 %g）。"""
    name = str(name)
    if name == "plot":
        return {"1": 0.46, "2": 0.52, "3": 0.31}
    if name == "water":
        return {"0": 0.12, "1": 0.61}
    if name == "crop":
        return {_vkey("麦"): 0.55, _vkey("豆"): 0.38}
    return {}


def param_values_all(k, name: str) -> dict:
    """跨情形平均：各取值的平均估值（留痕不全时只能这么比）。"""
    name = str(name)
    if name == "plot":
        return {"1": 0.42, "2": 0.48, "3": 0.35}
    if name == "water":
        return {"0": 0.18, "1": 0.57}
    if name == "crop":
        return {_vkey("麦"): 0.50, _vkey("豆"): 0.41}
    return {}


def review(k) -> dict:
    st = status(k)
    return {
        "world": "farm",
        "summary": (f"第 {st['day']} 天，账上 {st['balance']:.1f}{CURRENCY}；"
                    f"地{'空着' if st['stage'] == 0 else '里长着' + st['crop']}。"),
        "status": st,
        "by_activity": _bucket(k),
        "recent": outcomes(k, 8),
    }


# ── 运行 ────────────────────────────────────────────────────
def on(k) -> bool:
    raw = k.kv_get(ON_KEY)
    if raw is None or raw == "":
        return True
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    """世界自己的一拍：地租 → 看地 → 做一个动作 → 留痕。

    动作由地的状态决定（空→播，长→照料，熟→收）。这不是心智的决策，
    是世界的节律；心智要看的是 affordances/outcomes。
    """
    st = _load(k)
    day = int(st["day"]) + 1
    balance = float(st["balance"]) - UPKEEP
    _journal(k, "farm_cost", {"amount": UPKEEP, "balance_after": round(balance, 4),
                              "day": day})

    stage = int(st["stage"])
    watered = bool(st["watered"])
    act = "rest"
    delta = 0.0
    gained = 0
    if stage <= 0 and balance >= SEED_COST:
        act = "sow"
        delta = -SEED_COST
        stage = 1
        watered = False
    elif 0 < stage < 3:
        act = "tend"
        stage += 1
        watered = True
    elif stage >= 3:
        act = "reap"
        gained = YIELD_WATERED if watered else YIELD_DRY
        delta = gained * PRICE
        stage = 0
        watered = False

    balance = round(balance + delta, 6)
    state = f"d{day}|s{int(st['stage'])}|{'湿' if st['watered'] else '干'}"
    plot = 1 + (day % 3)
    after = {
        "activity": act, "act": act, "state": state,
        "result": round(delta, 4), "balance_after": round(balance, 4),
        "plot": plot, "water": 1 if st["watered"] else 0,
        "crop": str(st["crop"]), "day": day, "gained": gained,
    }
    _journal(k, "farm_cycle", after)

    st.update({"day": day, "balance": balance, "stage": stage,
               "watered": watered, "last": act,
               "last_delta": round(delta, 4)})
    if gained:
        st["harvested"] = int(st["harvested"]) + gained
    _save(k, st)
    return {"world": "farm", "day": day, "activity": act,
            "label": _ACT_LABELS.get(act, act), "delta": round(delta, 4),
            "balance": round(balance, 2), "stage": stage,
            "text": event_text("farm_cycle", after)}


def fund(k, amount: float, kind: str = "gift") -> dict:
    """往田里添钱（外部注入/测试用），如实记账。借/给在此不区分（没有信贷）。"""
    st = _load(k)
    try:
        amt = float(amount)
    except (TypeError, ValueError):
        amt = 0.0
    st["balance"] = round(float(st["balance"]) + amt, 6)
    _save(k, st)
    _journal(k, "farm_fund", {"amount": amt,
                              "balance_after": round(st["balance"], 4)})
    return {"world": "farm", "ok": True, "amount": amt,
            "balance": round(st["balance"], 2)}


def origin_story(k) -> list[tuple[str, int]]:
    """来历 = 正典四条种子（来历唯一，不随活动变；地里的现状走 read/topics）。"""
    from .. import origin as _origin
    return _origin.seeds(k)


# ── 可选的笔记出口 ──────────────────────────────────────────
def speak_note(k, text: str, kind: str | None = None) -> dict:
    """把他的这句话追加到应用可见的笔记里（kv 一行，不评价、不改写）。"""
    line = str(text or "").strip()
    if not line:
        return {"ok": False, "skipped": "空话不记"}
    if kind:
        line = f"[{kind}] {line}"
    try:
        old = str(k.kv_get(NOTES_KEY) or "")
        new = (old + "\n" + line) if old else line
        k.kv_set(NOTES_KEY, new)
        return {"ok": True, "kv": NOTES_KEY, "lines": new.count("\n") + 1}
    except Exception as e:                        # noqa: BLE001
        return {"ok": False, "error": str(e)[:80]}


# ── 词表 ────────────────────────────────────────────────────
def vocabulary() -> tuple:
    words = list(ACTIVITIES) + [_ACT_LABELS[a] for a in ACTIVITIES]
    words += [CURRENCY, CROP] + list(_PARAM_LABELS.values())
    return tuple(dict.fromkeys(words))


def apply(k, aid: str, **_ignored) -> dict:
    """执行一条 affordance（选择→执行）。非法动作如实拒绝，不硬来。"""
    st = _load(k)
    aid = str(aid or "")
    act = {"sow:field": "sow", "tend:field": "tend", "reap:field": "reap",
           "rest:shade": "rest"}.get(aid)
    if not act:
        return {"ok": False, "why": f"不认识的 affordance {aid}",
                "affordance": aid}
    stage = int(st["stage"])
    bal = float(st["balance"])
    if act == "sow" and (stage > 0 or bal - UPKEEP < SEED_COST):
        return {"ok": False, "why": "现在不能播（地不空或余粮不够）",
                "affordance": aid}
    if act == "tend" and not (0 < stage < 3):
        return {"ok": False, "why": "现在没什么可照料", "affordance": aid}
    if act == "reap" and stage < 3:
        return {"ok": False, "why": "还没熟", "affordance": aid}

    day = int(st["day"]) + 1
    balance = bal - UPKEEP
    _journal(k, "farm_cost", {"amount": UPKEEP,
                              "balance_after": round(balance, 4), "day": day})
    watered = bool(st["watered"])
    delta = 0.0
    gained = 0
    if act == "sow":
        delta, stage, watered = -SEED_COST, 1, False
    elif act == "tend":
        stage, watered = stage + 1, True
    elif act == "reap":
        gained = YIELD_WATERED if watered else YIELD_DRY
        delta, stage, watered = gained * PRICE, 0, False
    balance = round(balance + delta, 6)
    state = f"d{day}|s{stage}|{'湿' if watered else '干'}"
    _journal(k, "farm_cycle", {
        "activity": act, "act": act, "state": state,
        "result": round(delta, 4), "balance_after": round(balance, 4),
        "plot": 1 + (day % 3), "water": 1 if watered else 0,
        "crop": str(st["crop"]), "day": day, "gained": gained,
        "via": "apply"})
    if act == "reap" and gained:
        st["harvested"] = int(st.get("harvested") or 0) + gained
    st.update({"day": day, "balance": balance, "stage": stage,
               "watered": watered, "last": act, "last_delta": delta})
    _save(k, st)
    return {"ok": True, "action": act, "delta": round(delta, 4),
            "balance_after": balance, "affordance": aid}
