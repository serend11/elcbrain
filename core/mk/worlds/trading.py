"""交易世界（C-2，2026-11-26）：原 world.py 的全部逻辑，逐字搬入，零行为变化。

分工：
  mk/trading.py        物理层（账本/撮合/保证金算术/工具）
  mk/worlds/trading.py 世界层（本文件）：把物理翻译成**通用量**给心智——
                       status / events / affordances / attribution / 话题与词表
  mk/world.py          分派器：按 kv `world.id` 转发到当前世界

心智只许通过分派器问问题；这里认识一切具体名词与算术，但**不含任何策略**。
换一个世界 = 在 worlds/ 下再写一个同样接口的文件，心智零改动。
"""
from __future__ import annotations

import json
import math

CURRENCY = "USDT"                     # 世界的记账单位（换世界时改这里/换实现）

# 世界话题（C-7/C-8/C-10）：心智按话题路由，**不认识这些触发词**——
# 词表住在这里。心智只问 world.topics() / world.read(k, topic)。
TOPICS = {
    "condition": {"label": "行情",
                  "marks": ("行情", "价格", "盘面", "币价", "涨了", "跌了")},
    "resource": {"label": "钱",
                 "marks": ("余额", "权益", "本金", "赚了", "亏了", "赚多少",
                           "亏多少", "账户里", "剩多少", "还剩", "还有多少",
                           "多少钱")},
    "activity": {"label": "交易",
                 "marks": ("交易", "模拟盘", "账户", "回合"),
                 # 问"做了多少回"：计数词 × (话题词 或 泛动词)
                 "count_marks": ("几笔", "几次", "几回", "多少笔", "多少回"),
                 "count_verbs": ("做", "赢", "输")},
}

# 活动表（2026-11-26 A-3）：世界**声明**自己有哪些活动、各自的证据从哪来。
# 心智只拿到 activity id；加一种活动 = 这里加一行，不动 discovery 一行代码。
ACTIVITIES = {
    "trade": {"label": "做交易", "source_op": "trading_cycle",
              "delta_field": "realized"},
}

# 事件种类 → 他的感受（2026-11-26 D-8）。评价是世界层的判断（Smith & Ellsworth
# 1985：情绪=评价的产物），不靠心智去猜词面。强度随 |delta| 走（量级→强度）。
#   (dv, da, 中文短语)
FEEL = {
    "cost":  (-0.04, 0.00, "有一笔固定开销"),
    "loss":  (-0.15, 0.15, "失去了一部分资源"),
    "gain":  (0.10, 0.08, "得到了一部分资源"),
    "gift":  (0.08, 0.05, "收到了馈赠"),
    "dead":  (-0.40, 0.30, "资源归零"),
}
FEEL_SCALE = 20.0          # |delta| 达到这个量级时感受封顶（世界的记账单位）

# 活动 id → 给人看的 label（心智层的记忆句子用它，而不是 domain 术语）
_LABELS = {a: v["label"] for a, v in ACTIVITIES.items()}

# 一次"决策的后果"事件（带 params 留痕）——事后解剖问世界要（A-5）
_DECISION_OPS = ("trading_liquidated", "trading_stop_loss",
                 "trading_take_profit", "trading_trailing_stop",
                 "trading_result")
# 决策参数（事后解剖逐个问"这一步是不是它"）——顺序即解剖顺序
_DECISION_PARAMS = ("lev", "size", "sl", "tp", "trail", "mode")

# journal op → 通用事件 kind（世界只报"钱怎么动的"，不解释"为什么"）
_EVENT_KIND = {
    "rent_collected": "cost",
    "trading_liquidated": "loss",
    "trading_stop_loss": "loss",
    "trading_take_profit": "gain",
    "trading_trailing_stop": "gain",
    "user_deposit": "gift",
    "user_loan": "flat",        # 借来的不是收获：欠着，得还
    "trading_dead": "dead",
}
def _account(k) -> dict:
    """只读交易账本：共用物理层 _migrate()，缺省/损坏返回 {}（不自造 1000.0）。"""
    from .. import trading as _td
    return _td._account(k, create_blank=False)


def _market(k) -> dict | None:
    """市场快照：OKX ticker（3s 超时）；拿不到就用账本里的缓存价。"""
    try:
        from .. import trading
    except Exception:
        return None
    sym = getattr(trading, "SYMBOL", "")
    price = high = low = None
    try:
        t = trading.okx_public_ticker(sym, timeout=3.0)
    except Exception:
        t = None
    if t:
        try:
            price = float(t.get("price") or 0) or None
            high = float(t.get("high24h") or 0) or None
            low = float(t.get("low24h") or 0) or None
        except (TypeError, ValueError):
            price = high = low = None
    if price is None:                          # 失败 → 缓存价（账本 prices）
        cached = (_account(k).get("prices") or {})
        try:
            price = float(cached.get(sym) or 0) or None
        except (TypeError, ValueError):
            price = None
    if price is None:
        return None
    return {"symbol": sym, "price": float(price),
            "high24": float(high if high is not None else price),
            "low24": float(low if low is not None else price)}


def status(k) -> dict:
    """世界现状（通用字段）。读 kv trading.account + OKX ticker。"""
    acct = _account(k)
    try:
        from .. import trading
        daily_cost = float(getattr(trading, "RENT_PER_DAY", 50.0))
    except Exception:
        daily_cost = 50.0
    positions = acct.get("positions") or {}
    balance = acct.get("balance")
    equity = acct.get("equity")
    return {
        "currency": CURRENCY,
        "balance": float(balance or 0.0),
        "equity": float(equity if equity is not None else (balance or 0.0)),
        "daily_cost": daily_cost,
        "debt": debt(k),          # 欠主人的（借款）
        "realized_day": round(float(acct.get("realized_day") or 0.0), 4),
        "realized_day_date": str(acct.get("realized_day_date") or ""),
        "activities": list(ACTIVITIES.keys()),   # 这个世界能做的事（来自活动表）
        "positions_n": len(positions),
        "market": _market(k),
    }


def _event_text(op: str, d: dict) -> str:
    """世界口吻的事件文本（含世界词——这是世界层，允许说房租/强平/入金）。"""
    if op == "rent_collected":
        return (f"房租扣了 {d.get('amount', 50)}，"
                f"余额剩 {d.get('balance_after')}")
    if op == "trading_liquidated":
        return f"我被强平了，损失 {d.get('margin_lost')} USDT"
    if op in ("trading_stop_loss", "trading_take_profit", "trading_trailing_stop"):
        zh = {"trading_stop_loss": "止损", "trading_take_profit": "止盈",
              "trading_trailing_stop": "追踪止损"}[op]
        return f"{d.get('symbol', '')} 的{zh}被打到 {d.get('price')}，" \
               f"盈亏 {d.get('realized', 0)}"
    if op == "user_loan":
        return (f"主人借给我 {d.get('amount')} USDT，"
                f"一共欠他 {d.get('debt_after')}——这不是我的钱，是要还的。")
    if op == "user_deposit":
        return (f"主人转来 {d.get('amount')} USDT，"
                f"余额 {d.get('balance_after')}")
    if op == "trading_dead":
        return "权益归零——交易之门关闭"
    return op


def event_text(op: str, d: dict) -> str:
    """世界口吻的事件文本——**唯一出口**（A-6：同一事件不许有第二个声音）。

    世界的物理层（trading）写记忆时必须走这里，不许自己拼带口吻的句子。
    """
    return _event_text(op, d or {})


def _event_delta(op: str, d: dict) -> float | None:
    """事件的资源增量（通用量；拿不到就 None，不猜）。"""
    try:
        if op == "rent_collected":
            return -abs(float(d.get("amount") or 0.0))
        if op == "trading_liquidated":
            return -abs(float(d.get("margin_lost") or 0.0))
        if op in ("trading_stop_loss", "trading_take_profit",
                  "trading_trailing_stop"):
            return float(d.get("realized") or 0.0)
        if op in ("user_deposit", "user_loan"):
            return abs(float(d.get("amount") or 0.0))
    except (TypeError, ValueError):
        return None
    return None


def _feel(kind: str, delta: float | None) -> dict:
    """事件 → 感受增量（世界层评价）。强度 = 基准 × 量级因子（下限 0.3）。

    loss/gain 的**方向由 delta 符号决定**（止损被打但落袋为正不算失去；
    止盈被打却落袋为负也不是收获）——种类是机制，方向是结果。
    """
    if kind in ("loss", "gain"):
        if delta is not None and delta > 0:
            dv, da, why = FEEL["gain"]
        else:
            dv, da, why = FEEL["loss"]
    else:
        dv, da, why = FEEL.get(kind, (0.0, 0.0, "世界发生了一件事"))
    if delta is None or abs(delta) < 1e-9:
        mag = 0.3
    else:
        mag = max(0.3, math.tanh(abs(float(delta)) / FEEL_SCALE))
    return {"dv": round(dv * mag, 4), "da": round(da * mag, 4), "why": why}


def events(k, since_id: int = 0, limit: int = 50) -> list[dict]:
    """通用事件流：{"id","kind","at","text","data","delta","feel"}，按 id 升序。

    feel 是世界层对这件事的评价（D-8）：心智消化事件时直接用它改情态，
    不必再从文本词面去猜——journal 上的结构化事件从此有了情绪入口。
    """
    ops = tuple(_EVENT_KIND.keys())
    ph = ",".join("?" for _ in ops)
    rows = k.db.execute(
        f"SELECT id, at, op, after FROM journal WHERE id>? AND op IN ({ph}) "
        f"ORDER BY id LIMIT ?", (since_id, *ops, limit)).fetchall()
    out = []
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except Exception:
            d = {}
        kind = _EVENT_KIND.get(r["op"], "cost")
        delta = _event_delta(r["op"], d)
        out.append({"id": int(r["id"]),
                    "kind": kind,
                    "at": r["at"], "text": _event_text(r["op"], d), "data": d,
                    "delta": delta, "feel": _feel(kind, delta)})
    return out


def event_feel(k, event_id: int) -> dict | None:
    """按 journal id 取一条世界事件的通用量（kind/delta/feel）。

    目标栈消化"世界事件"微目标时用（C-11：心智只拿 kind + delta + feel，
    不拿世界口吻的 text——那里面有世界词）。
    """
    row = k.db.execute("SELECT id, at, op, after FROM journal WHERE id=?",
                       (int(event_id),)).fetchone()
    if not row or row["op"] not in _EVENT_KIND:
        return None
    try:
        d = json.loads(row["after"] or "{}")
    except Exception:
        d = {}
    kind = _EVENT_KIND[row["op"]]
    delta = _event_delta(row["op"], d)
    return {"id": int(row["id"]), "kind": kind, "at": row["at"],
            "delta": delta, "feel": _feel(kind, delta)}


def activity_events(k, limit: int = 300) -> list[dict]:
    """活动-资源对：{"id","at","activity","delta"}，按 id 升序。

    activity id 来自世界声明的活动表（ACTIVITIES），不是函数里写死的字面量
    （A-3）。没有 delta 的记录跳过（不是"活动发生了"的证据）。
    """
    out = []
    for act, spec in ACTIVITIES.items():
        rows = k.db.execute(
            "SELECT id, at, after FROM journal WHERE op=? ORDER BY id DESC LIMIT ?",
            (spec["source_op"], int(limit))).fetchall()
        for r in reversed(rows):                    # 旧 → 新
            try:
                d = json.loads(r["after"] or "{}")
            except Exception:
                continue
            field = spec["delta_field"]
            if field not in d:
                continue
            try:
                delta = float(d.get(field) or 0.0)
            except (TypeError, ValueError):
                continue
            out.append({"id": int(r["id"]), "at": r["at"],
                        "activity": act, "delta": delta})
    out.sort(key=lambda e: e["id"])
    return out


def review(k) -> dict | None:
    """世界层面的复盘数据（通用接口：任何世界都能给"我做得怎么样"）。"""
    try:
        from .. import trading as _td
        return _td.TOOLS["self_review"]["fn"](k, {})
    except Exception:
        return None


def trade_count(k, days: int = 1) -> dict:
    """最近 N 天平掉的回合数（世界数据；心智只问"我最近做了多少"）。"""
    try:
        import sqlite3
        from .. import trading as _td
        db = str(_td.JOURNAL_DB)
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=3)
        row = con.execute(
            "SELECT count(*), sum(CASE WHEN net_pnl>0 THEN 1 ELSE 0 END), "
            "round(sum(net_pnl),2) FROM trades WHERE account_id=? "
            "AND status!='open' AND closed_at >= datetime('now', ?)",
            (_td.ACCOUNT_ID, f"-{int(days)} day")).fetchone()
        con.close()
        return {"rounds": int(row[0] or 0), "wins": int(row[1] or 0),
                "net": float(row[2] or 0)}
    except Exception:
        return {}


# ---- 世界词汇：只有世界层认识"这行里这些词"（心智层通过接口问）----
_ACT_LABELS = {"hold": "按兵不动", "long_market": "市价做多",
               "short_market": "市价做空", "long_limit": "挂单做多",
               "short_limit": "挂单做空", "close": "全平",
               "close_half": "平一半", "close_quarter": "平四分之一",
               "add": "加仓", "cancel": "撤单", "order": "挂单"}
# 参数的单位后缀（原 param_unit 函数收敛为表；单位是事实，不是策略）
_PARAM_UNITS = {"lev": " 倍", "size": "", "sl": "%", "tp": "%", "trail": "%",
                "mode": "", "offset": "%"}
# 这个世界的人还会说的词（没列进话题表，但一听就是在说这个世界的事）
_VOCAB_EXTRA = ("仓", "止损", "止盈", "杠杆", "房租", "保证金", "强平", "爆仓")
_PARAM_LABELS = {"lev": "杠杆", "size": "仓位", "sl": "止损", "tp": "止盈",
                 "trail": "追踪", "mode": "保证金模式", "offset": "挂单深度"}
def decision_ops() -> tuple:
    """哪些 journal op 是"一次决策的后果"（带 params 留痕）。"""
    return _DECISION_OPS


def decision_params() -> tuple:
    """一次决策里可以逐个问责的参数名（顺序即解剖顺序）。"""
    return _DECISION_PARAMS
def param_format(name: str, v) -> str:
    """参数值 → 人话。世界不认识的名字/值就原样说（不猜）。"""
    if name == "mode":
        return {"isolated": "逐仓", "cross": "全仓"}.get(str(v), str(v))
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if name == "size":
        return f"{f * 100:.0f}%" if 0 < f <= 1 else f"{f:g}"
    if name in ("sl", "tp", "trail", "offset"):
        return f"{f * 100:.1f}%"
    return f"{f:g}{_PARAM_UNITS.get(name, '')}"



def event_params(d: dict) -> dict:
    """一条决策后果事件里"当初怎么决定的"（统一成 params 形态）。

    新事件带 params；老事件只有顶层字段——由世界层归一，心智不必认识字段名。
    """
    d = d or {}
    p = dict(d.get("params") or {})
    for name in _DECISION_PARAMS:
        if name not in p and d.get(name) is not None:
            p[name] = d[name]
    if "lev" not in p and d.get("leverage") is not None:
        p["lev"] = d["leverage"]
    return p


def event_result(d: dict) -> float | None:
    """一条决策后果事件的资源结果（亏为负）。拿不到就 None。"""
    d = d or {}
    try:
        if "realized" in d:
            return float(d.get("realized") or 0.0)
        if d.get("margin_lost"):
            return -abs(float(d.get("margin_lost") or 0.0))
    except (TypeError, ValueError):
        return None
    return None


def _param_q(k) -> dict:
    try:
        return json.loads(k.kv_get("trading.param_q") or "{}")
    except (TypeError, ValueError):
        return {}


def _action_q(k) -> dict:
    try:
        return json.loads(k.kv_get("trading.q") or "{}")
    except (TypeError, ValueError):
        return {}


def _vkey(v) -> str:
    """取值的归一化键（"200" 与 "200.0" 同一个）。"""
    try:
        return "%g" % float(v)
    except (TypeError, ValueError):
        return str(v)


def action_values(k, state: str) -> dict:
    """同一状态下各动作的估值 {动作名: 值}（他自己学出来的，不是算出来的）。

    2026-12-01：交易已死且无持仓时，把四种**开仓**动作压到负值——
    不删 key（避免调用方 KeyError），但让 select 不再选开仓。
    """
    pre = f"{state}->"
    vals = {key[len(pre):]: float(v) for key, v in _action_q(k).items()
            if key.startswith(pre)}
    try:
        from .. import trading as _td
        if _td.dead(k) and not (_account(k).get("positions")):
            for aid in ("long_market", "long_limit",
                        "short_market", "short_limit"):
                if aid in vals:
                    # 压到 0 以下：低于任何正常的"不动/平仓"估值
                    vals[aid] = min(float(vals[aid]), 0.0) - 1.0
    except Exception:
        pass
    return vals


def param_values(k, state: str, name: str) -> dict:
    """同一状态下某参数各取值的估值 {取值键: 值}。"""
    pre = f"{state}|{name}|"
    out = {}
    for key, v in _param_q(k).items():
        if not key.startswith(pre):
            continue
        out[_vkey(key[len(pre):])] = float(v)
    return out


def param_values_all(k, name: str) -> dict:
    """跨状态聚合：某参数各取值在所有状态下的平均估值 {取值键: 均值}
    （"我这辈子用这个取值就没好过"的反事实要用它）。"""
    agg: dict[str, list[float]] = {}
    for key, v in _param_q(k).items():
        parts = str(key).split("|")
        if len(parts) >= 3 and parts[-2] == name:
            agg.setdefault(_vkey(parts[-1]), []).append(float(v))
    return {kk: sum(vv) / len(vv) for kk, vv in agg.items() if vv}


def attribution(k, min_events: int = 6, min_bucket: int = 2) -> dict | None:
    """"问题出在哪一步"——从他自己的决策留痕里算（A-2 / D-1）。

    同一个参数的不同取值，各自的平均结果差得够大，才说"差得最多的是它"。
    诚实门：留痕不足 min_events 条、或任一参数都拉不开差距 → say=None
    （调用方必须如实说"样本不够"，不许退回写死的结论）。
    """
    ops = decision_ops()
    ph = ",".join("?" for _ in ops)
    rows = k.db.execute(
        f"SELECT id, after FROM journal WHERE op IN ({ph}) "
        f"ORDER BY id DESC LIMIT 400", ops).fetchall()
    samples = []                       # (journal_id, params, result)
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except Exception:
            continue
        p = event_params(d)
        res = event_result(d)
        if not p.get("state") or res is None:
            continue
        samples.append((int(r["id"]), p, res))
    if len(samples) < min_events:
        return {"n": len(samples), "say": None, "factors": [], "basis": []}
    scale = sum(abs(s[2]) for s in samples) / len(samples) or 1.0
    factors = []
    for name in decision_params():
        buckets: dict = {}
        for jid, p, res in samples:
            if p.get(name) is None:
                continue
            b = buckets.setdefault(str(p.get(name)), [0.0, 0, []])
            b[0] += res
            b[1] += 1
            b[2].append(jid)
        good = {v: b for v, b in buckets.items() if b[1] >= min_bucket}
        if len(good) < 2:
            continue
        means = {v: b[0] / b[1] for v, b in good.items()}
        best = max(means, key=means.get)
        worst = min(means, key=means.get)
        gap = means[best] - means[worst]
        if gap < 0.5 * scale:                 # 差距不到平均波动的六成：不算数
            continue
        factors.append({"name": name, "best": best, "worst": worst,
                        "mean_best": round(means[best], 2),
                        "mean_worst": round(means[worst], 2),
                        "gap": round(gap, 2), "n_best": good[best][1],
                        "n_worst": good[worst][1],
                        "basis": good[worst][2] + good[best][2]})
    if not factors:
        return {"n": len(samples), "say": None, "factors": [], "basis": []}
    factors.sort(key=lambda f: -f["gap"])
    f0 = factors[0]
    say = (f"翻我自己的账（{len(samples)} 次留痕）：{_PARAM_LABELS.get(f0['name'], f0['name'])}是 "
           f"{param_format(f0['name'], f0['worst'])} 那几次，平均每次 "
           f"{f0['mean_worst']:+.1f}；是 {param_format(f0['name'], f0['best'])} "
           f"那几次，平均 {f0['mean_best']:+.1f}——差得最多的是"
           f"{_PARAM_LABELS.get(f0['name'], f0['name'])}。这是账上算出来的，不是我猜的。")
    return {"n": len(samples), "say": say, "factors": factors,
            "basis": [{"id": i} for i in f0["basis"][:5]]}


def current_activity(k) -> dict | None:
    """他此刻在做什么（D-2："你在干什么"的数据源）。拿不到就 None。"""
    for act, spec in ACTIVITIES.items():
        row = k.db.execute(
            "SELECT id, at, after FROM journal WHERE op=? ORDER BY id DESC LIMIT 1",
            (spec["source_op"],)).fetchone()
        if not row:
            continue
        try:
            d = json.loads(row["after"] or "{}")
        except Exception:
            d = {}
        return {"activity": act, "label": _LABELS.get(act, act),
                "at": row["at"], "id": int(row["id"]),
                "detail": str(d.get("note") or d.get("action") or "")[:40]}
    return None
def vocabulary() -> tuple:
    """世界的全部人话词表：话题词 + 活动/动作/参数名 + 口语词。

    用途只有一个——让心智层判断"这句话是不是在问我的世界"，
    从而把不属于"刚才那一步"的问题让出去（explain 的领域隔离）。
    """
    out = []
    for spec in TOPICS.values():
        for m in spec.get('marks', ()):
            if m not in out:
                out.append(m)
    for group in (list(_LABELS.values()) + list(_ACT_LABELS.values())
                  + list(_PARAM_LABELS.values()) + list(_VOCAB_EXTRA)):
        for w in group:
            if w and w not in out:
                out.append(w)
    return tuple(out)


def read(k, topic: str) -> dict | None:
    """按话题读世界的**抽象量**——档位和措辞由心智层做，名词由 world.label 给。

    condition：level（今日区间里的位置 0..1）/ range（区间宽窄）/ holding
    resource ：amount / worth / buffer_days（还能撑几天）
    activity ：holding / amount / unit
    """
    if topic not in TOPICS:
        return None
    st = status(k) or {}
    if not st:
        return None
    if topic == "condition":
        mk = st.get("market") or {}
        px = mk.get("price")
        if not px:
            return None
        hi, lo = float(mk.get("high24") or px), float(mk.get("low24") or px)
        span = hi - lo
        level = 0.5 if span <= 0 else max(0.0, min(1.0, (float(px) - lo) / span))
        return {"value": float(px), "level": round(level, 3),
                "range": round(span / float(px), 4),
                "holding": int(st.get("positions_n") or 0)}
    if topic == "resource":
        bal = float(st.get("balance") or 0.0)
        eq = float(st.get("equity") or bal)
        cost = float(st.get("daily_cost") or 0.0)
        if not bal and not eq:
            return None                      # 没有账户数据 → 不说"0"
        return {"amount": bal, "worth": eq,
                "buffer_days": (bal / cost) if cost > 0 else None}
    if topic == "activity":
        if not st.get("balance") and not st.get("equity"):
            return None
        return {"holding": int(st.get("positions_n") or 0),
                "amount": float(st.get("balance") or 0.0),
                "unit": str(st.get("currency") or "")}
    return None


def count(k, days: int = 1) -> dict:
    """最近 N 天做完的回合数（通用量：rounds / wins / net / unit）。"""
    got = trade_count(k, days)
    if not got:
        return {}
    return {**got, "unit": "笔"}


# ---- 来历（2026-11-28 收口，用户拍板：旧来历全删，只留正典）----
# 旧的三段辍学叙事（ORIGIN_LORE）已删除：身份不随世界变（D2/D3）。
# 来历只有一套正典 = origin.seeds（互联网出生/失忆/老师/交易与游戏）。
# 房租/本金等处境事实由 read('condition'/'resource') 现算给出，不进种子。
def origin_story(k) -> list[tuple[str, int]]:
    """来历 = 正典四条种子。世界参数不再生成身份叙事。"""
    from .. import origin as _origin
    return _origin.seeds(k)


# ---- 运行（C-14）：常驻循环只问"世界这一拍发生了什么" ----
def on(k) -> bool:
    """这个世界现在开不开（它自己的开关，心智不认识开关名）。

    2026-11-29 转正（原 trading.on 开关已删，线上=1）：交易台是他赖以为生
    的工作台，1543 个交易周期/7 天——没有"关掉他还是他"的合法状态。
    """
    return True


def beat(k) -> dict:
    """世界的一拍：物理推进 + 经历够了自己长规律。常驻循环只调这个。"""
    # 市场信息查取（2026-11-29，交易主训练场）：他自己上网看行情——
    # 现价 encode 进记忆（source='web'），判断由他召回这些记忆形成。
    # DNA 合规：外部信息是信息不是规则；查取间隔 30 分钟幂等（不刷屏）。
    try:
        import time as _t
        _last = float(k.kv_get("trading.webinfo_at") or 0)
        _web, _web_err = None, None
        if _t.time() - _last >= 1800:
            from ..web_knowledge import market_info as _mi
            _r = _mi(k)
            k.kv_set("trading.webinfo_at", str(_t.time()))
            if _r and _r.get("ok"):
                _web = _r
        from .. import trading as _td
        out = _td.cycle(k) or {}
        # `out` 必须在 cycle 之后才存在——旧代码在 :624 就用 out[...]，
        # 每次 market_info 成功必抛 NameError，except handler 里又用 out
        # 再炸一次 → 整拍崩掉（每 30 分钟一次，2026-12-06 查出）。
        if _web:
            out["market_web"] = _web
        if _web_err:
            out["market_web_error"] = _web_err
    except Exception as _e:
        # 这里不能再碰 out（可能尚未定义）；只留痕。
        try:
            k._journal("trading_web_err", "kv", None,
                       after={"err": str(_e)[:100]})
        except Exception:
            pass
        out = {}
    try:
        _td.grow_principles(k)
    except Exception:
        pass
    return out


DEBT_KEY = "trading.debt"


def debt(k) -> float:
    """欠主人多少（记账单位）。没有借款 → 0。"""
    try:
        return round(float(k.kv_get(DEBT_KEY) or 0.0), 2)
    except (TypeError, ValueError):
        return 0.0


def fund(k, amount: float, kind: str = "gift") -> dict:
    """主人转账（C-13）。kind="gift" 是给；kind="loan" 是**借**。

    借与给必须分账：借要留欠款，记忆里也说清"这是借的，得还"——
    否则他把借来的钱当自己的，激励就歪了。
    """
    amt = round(float(amount or 0), 2)
    if not (0 < amt <= 10000):
        return {"ok": False, "why": "金额需在 0-10000 之间"}
    try:
        acct = json.loads(k.kv_get("trading.account") or "{}")
    except ValueError:
        acct = {}
    if not acct:
        return {"ok": False, "why": "account not initialized"}
    acct["balance"] = round(float(acct["balance"]) + amt, 6)
    acct.setdefault("equity", acct["balance"])
    k.kv_set("trading.account", json.dumps(acct, ensure_ascii=False))
    if kind == "loan":
        d_after = round(debt(k) + amt, 2)
        k.kv_set(DEBT_KEY, f"{d_after:.2f}")
        # 币种跟着账走：心智层不写死任何世界货币名（v114 分层纪律）
        k.kv_set("life.debt_unit", CURRENCY)
        d = {"amount": amt, "balance_after": acct["balance"],
             "debt_after": d_after, "kind": "loan"}
        k._journal("user_loan", "kv", None, after=d)
        return {"ok": True, "amount": amt, "balance_after": acct["balance"],
                "debt_after": d_after, "kind": "loan",
                "text": event_text("user_loan", d)}
    d = {"amount": amt, "balance_after": acct["balance"]}
    k._journal("user_deposit", "kv", None, after=d)
    return {"ok": True, "amount": amt, "balance_after": acct["balance"],
            "kind": "gift", "text": event_text("user_deposit", d)}


# ---- 可供性（方案 1.3）：世界只枚举能做什么，心智只选择做不做 ----
# 每条 affordance 只有抽象量：押出去多少 / 能不能收回 / 多久见效 / 能看到多少。
# 细粒度（哪一档杠杆、哪一档比例）在列表里，不在心智的标量里。
_TOOL_INFO = {     # 一件工具能带来多少"新信息"（世界的物理：它量的是什么）
    "candles": 0.9, "order_book": 0.8, "tape": 0.8, "taker_volume": 0.7,
    "long_short": 0.6, "funding_rate": 0.6, "open_interest": 0.5,
    "loan_ratio": 0.4, "fear_greed": 0.4, "indicators": 0.7, "instruments": 0.6,
    "positions": 0.5, "account": 0.4, "self_review": 0.3,
    "bookshelf": 0.4, "read_book": 0.6,
}


def _aff(id_: str, kind: str, exposure: float, reversible: float,
         latency: float, info: float) -> dict:
    return {"id": id_, "kind": kind, "exposure": round(exposure, 4),
            "reversible": round(reversible, 4), "latency": round(latency, 4),
            "info_gain": round(info, 4)}


def affordances(k) -> list[dict]:
    """此刻能做的事（只枚举，不决定）。换一种局面，列表就不一样。"""
    from .. import trading as _td
    out = [_aff("hold", "wait", 0.0, 1.0, 0.0, 0.0)]
    for name in getattr(_td, "TOOLS", {}):
        out.append(_aff(f"tool:{name}", "probe", 0.0, 1.0, 0.0,
                        _TOOL_INFO.get(name, 0.3)))
    acct = _account(k)
    has_pos = bool(acct.get("positions"))
    if not has_pos:
        for side in ("long", "short"):
            for lev in getattr(_td, "LEVERAGES", []):
                # 押出去的比例=保证金占比；杠杆越高，被扫出去之前能回头的余地越小
                for size in getattr(_td, "SIZE_FRACS", []):
                    out.append(_aff(f"open:{side}:{lev}:{size:g}", "commit_resource",
                                    float(size), max(0.0, 1.0 - float(lev) / 125.0),
                                    0.0, 0.0))
    else:
        for aid, frac in (("close", 1.0), ("close_half", 0.5),
                          ("close_quarter", 0.25)):
            out.append(_aff(aid, "withdraw", 0.0, 1.0, 0.0, 0.0))
        for size in getattr(_td, "SIZE_FRACS", []):
            out.append(_aff(f"add:{size:g}", "commit_resource", float(size) * 0.5,
                            0.5, 0.0, 0.0))
        out.append(_aff("limit_close", "withdraw", 0.0, 1.0, 0.5, 0.0))
        out.append(_aff("cancel_all", "wait", 0.0, 1.0, 0.0, 0.0))
    return out


def outcomes(k, limit: int = 50) -> list[dict]:
    """已经发生过的后果（心智据此给 affordance 记分）：{"id","result","at","journal_id"}。"""
    ops = decision_ops()
    if not ops:
        return []
    ph = ",".join("?" for _ in ops)
    out = []
    for r in k.db.execute(
            f"SELECT id, at, after FROM journal WHERE op IN ({ph}) "
            f"ORDER BY id DESC LIMIT ?", (*ops, int(limit))).fetchall():
        try:
            d = json.loads(r["after"] or "{}")
        except Exception:
            continue
        p = event_params(d)
        res = event_result(d)
        if not p.get("act") or res is None:
            continue
        out.append({"id": f"act:{p['act']}", "result": res, "at": r["at"],
                    "journal_id": int(r["id"])})
    return out


def speak_note(k, text: str, kind: str | None = None) -> dict:
    """他说的话落到这个世界的"笔记"里（可选出口：给应用界面看的）。"""
    from .. import trading as _td
    nid = _td.speak_note(k, text, kind=kind)
    return {"ok": True, "id": nid} if nid else {"ok": False}


# ---------- 选择→执行（第 4 批）：apply(id) ----------
_OPEN_RE = None


def apply(k, aid: str, *, price_override: float | None = None,
          rng=None) -> dict:
    """执行一条 affordance。**只执行、不学习**——学习归 cycle 的决算。

    为什么把"做"和"学到"分开：情绪选出的高风险动作要能被单独观测
    （J1 验收：愤怒 → 高风险选择比例上升），不能跟 Q 更新搅在一起。
    非法/不认识的动作如实返回 ok=False，不硬做、不猜参数。
    """
    from .. import trading as _td
    import random as _r
    aid = str(aid or "")
    rng = rng or _r.Random(0)
    acct = _td._account(k)
    if not acct.get("balance") and not acct.get("equity"):
        return {"ok": False, "why": "account not initialized", "affordance": aid}
    focus = str(acct.get("focus") or "")
    if not focus:
        focus = next(iter(acct.get("prices") or {}), "")
    if not focus:
        return {"ok": False, "why": "没有可选品种", "affordance": aid}
    prices = dict(acct.get("prices") or {})
    price = price_override or acct.get("price") or prices.get(focus)
    if not price:
        price = _td._price_of(focus)          # 允许一次网络取价
    if not price:
        return {"ok": False, "why": "拿不到价格", "affordance": aid}
    price = float(price)
    fills: list = []
    realized = 0.0
    note = ""

    if aid == "hold":
        note = "按兵不动"
    elif aid.startswith("tool:"):
        name = aid.split(":", 1)[1]
        tool = (_td.TOOLS or {}).get(name)
        if not tool:
            return {"ok": False, "why": f"没有这个工具 {name}", "affordance": aid}
        try:
            v = tool["fn"](k, {"symbol": focus})
        except Exception as e:                # noqa: BLE001
            return {"ok": False, "why": str(e)[:60], "affordance": aid}
        k._journal("trading_apply", "kv", None,
                   after={"affordance": aid, "action": "probe", "ok": v is not None})
        return {"ok": v is not None, "action": "probe", "tool": name,
                "obs": (json.dumps(v, ensure_ascii=False)[:120] if v else None),
                "affordance": aid}
    elif aid.startswith("open:"):
        try:
            _, side, lev_s, size_s = aid.split(":")
            lev, size = int(lev_s), float(size_s)
        except (ValueError, TypeError):
            return {"ok": False, "why": f"动作格式不对 {aid}", "affordance": aid}
        if side not in ("long", "short"):
            return {"ok": False, "why": f"方向不对 {side}", "affordance": aid}
        params = {"state": f"apply|{lev}", "act": f"{side}_market",
                  "lev": lev, "size": size, "sl": 0.0, "tp": 0.0, "trail": 0.0,
                  "mode": "isolated", "offset": 0.001}
        f, _extra = _td._open_position(
            acct, focus, side, price, float(acct["balance"]) * size, lev,
            "isolated", params, "apply")
        if not f:
            return {"ok": False, "why": "开仓未成交（保证金/规则不允许）",
                    "affordance": aid}
        fills.append(f)
        note = f"{side} {lev}x {size:.0%}"
    elif aid in ("close", "close_half", "close_quarter"):
        if focus not in (acct.get("positions") or {}):
            return {"ok": False, "why": "没有持仓可平", "affordance": aid}
        frac = {"close": 1.0, "close_half": 0.5, "close_quarter": 0.25}[aid]
        f, rz = _td._close_position(acct, focus, price, frac, "apply",
                                    reason="manual")
        if not f:
            return {"ok": False, "why": "平仓未成交", "affordance": aid}
        fills.append(f)
        realized += float(rz or 0.0)
        note = f"平 {int(frac * 100)}%"
    elif aid.startswith("add:"):
        if focus not in (acct.get("positions") or {}):
            return {"ok": False, "why": "没有持仓可加", "affordance": aid}
        try:
            size = float(aid.split(":", 1)[1])
        except (ValueError, TypeError):
            return {"ok": False, "why": f"动作格式不对 {aid}", "affordance": aid}
        f, _ = _td._add_position(acct, focus, price,
                                 float(acct["balance"]) * size * 0.5, "apply")
        if not f:
            return {"ok": False, "why": "加仓未成交", "affordance": aid}
        fills.append(f)
        note = f"加 {size * 50:.0f}% 余额"
    elif aid == "limit_close":
        p = (acct.get("positions") or {}).get(focus)
        if not p:
            return {"ok": False, "why": "没有持仓可挂单", "affordance": aid}
        side = "sell" if p["side"] == "long" else "buy"
        lpx = round(price * 1.002 if side == "sell" else price * 0.998, 4)
        _td._place_order(acct, focus, side, lpx, p["margin"],
                         int(p["leverage"]), {}, reduce_only=True, qty=p["qty"])
        note = f"挂只减仓单 {lpx}"
    elif aid == "cancel_all":
        n = _td._cancel_order(acct, None)
        note = f"撤掉 {n} 张挂单"
    else:
        return {"ok": False, "why": f"不认识的 affordance {aid}",
                "affordance": aid}

    # 账本收尾（与 cycle 的 ⑨ 同口径：权益/浮动/价格快照）
    all_prices = dict(acct.get("prices") or {})
    all_prices[focus] = price
    floating, per_pos = _td._floating(acct, all_prices)
    acct["equity"] = round(float(acct["balance"]) + sum(
        p["margin"] for p in acct["positions"].values()) + floating, 6)
    acct["floating"] = floating
    acct["floating_by_symbol"] = per_pos
    acct["prices"] = {s: round(v, 4) for s, v in list(all_prices.items())[-12:]}
    acct["price"] = price
    acct["focus"] = focus
    try:
        q = json.loads(k.kv_get("trading.q") or "{}")
        pq = json.loads(k.kv_get("trading.param_q") or "{}")
    except ValueError:
        q, pq = {}, {}
    _td._save(k, acct, q, None, pq)
    k._journal("trading_apply", "kv", None,
               after={"affordance": aid, "action": note,
                      "realized": round(realized, 4), "price": price,
                      "fills": len(fills)})
    return {"ok": True, "action": note, "realized": round(realized, 4),
            "fills": len(fills), "affordance": aid}
