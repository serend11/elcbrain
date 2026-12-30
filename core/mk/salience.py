"""
显著性（阶段 3）—— 张力：什么时候值得"想"，而不是"查"。

四个输入，全部查表现算，零新状态：
  冲突      mind.conflicts()：对两件互相打架的事都点了头（理解，不是检索）
  未结目标  intent 表里还没做的事
  预测误差  prediction 表最近 30 天的 miss 率（阶段2 的产出第一次当输入）
  沉默      距最后一次编码的天数

张力超阈值 → 该"想"（空闲重组）或"说"（一句命题）。
不做无条件多步/定时空想：人也不是每时每刻都在走神（Jensen 2024 的 meta-control）。
"""
from __future__ import annotations

import random
from datetime import timedelta

from .util import _dt, now

# 四项权重。粗糙是有意的：没有标注数据前，细调是假精度。
W = {"conflict": 0.35, "intent": 0.25, "error": 0.25, "silence": 0.15}
# v80 批 1（Menon 2011 突显网络 / Sridharan 2008）：念头的点亮度 =
# 内容张力 × 内感受唤醒——脑岛把心跳/唤醒整合成"这事对我重要"。
# tension 里没有身体 = 无身体的日程表（探针实证：arousal=0.003、调质全 0
# 而 tension 照样 0.5）。urge 的权重从 silence/error 挪：silence 的"空虚"
# 已由 boredom_discount 在成本侧承担，此处让位。
W_URGE = {"conflict": 0.35, "intent": 0.25, "error": 0.20, "silence": 0.05,
          "urge": 0.15}


def components(k) -> dict:
    """原始计数（调试/解释用）。"""
    n_conf = len(k.conflicts(limit=20))
    n_intent = len(k.intents("open", limit=100))
    row = k.db.execute(
        "SELECT sum(status='hit') h, sum(status='miss') m FROM prediction "
        "WHERE settled_at >= ?",
        ((_dt(now()) - timedelta(days=30)).isoformat(timespec="seconds"),)).fetchone()
    hits, miss = int(row["h"] or 0), int(row["m"] or 0)
    last = k.db.execute(
        "SELECT max(captured_at) t FROM raw WHERE deleted_at IS NULL").fetchone()["t"]
    d = _dt(last)
    silence_days = round(max(0.0, ((_dt(now()) - d).total_seconds() / 86400.0)), 2) if d else 99.0
    # v80 批 1：内感受两路输入（body 唤醒 + NE 水平）——缺席时按 0，不猜。
    arousal, ne = 0.0, 0.0
    try:
        from . import body as _body_mod
        arousal = float(_body_mod.state(k)["arousal"])
    except Exception:
        arousal = 0.0
    try:
        ne = float(k.mod_state()["levels"].get("NE", 0.0))
    except Exception:
        ne = 0.0
    return {"conflict": n_conf, "intent": n_intent,
            "hit": hits, "miss": miss, "silence_days": silence_days,
            "arousal": round(arousal, 3), "ne": round(ne, 3)}


def tension(k) -> dict:
    """张力 = 加权和（每项归一到 0..1）。focus = 最大的那一项，回答"为什么现在想"。"""
    c = components(k)
    settled = c["hit"] + c["miss"]
    err_rate = (c["miss"] / settled) if settled else 0.0
    norm = {
        "conflict": min(1.0, c["conflict"] / 5.0),
        "intent": min(1.0, c["intent"] / 5.0),
        "error": err_rate * min(1.0, settled / 10.0),   # 样本太少不算数
        "silence": min(1.0, c["silence_days"] / 14.0),
    }
    # urge 项无条件（2026-11-29 转正，salience.urge 已删）：
    # 当下状态乘在内容张力上——唤醒/NE 是身体遥测，不是配置。
    norm["urge"] = max(0.0, min(1.0, 0.6 * c["arousal"] + 0.4 * c["ne"]))
    wtab = W_URGE
    t = sum(wtab[k_] * v for k_, v in norm.items())
    focus = max(norm.items(), key=lambda x: wtab[x[0]] * x[1])[0]
    # P5 广播联动（2026-11-25）：把全局工作空间的胜者带出来——
    # 只有它还是**未结目标**才算"在场"；语言区（initiative）引用同一个 id，
    # 两处可对账：对不上就说明广播是假的。
    bid = None
    try:
        import json as _bj
        _b = _bj.loads(k.kv_get("broadcast.last") or "null")
        _bid = (_b or {}).get("root") or (_b or {}).get("id")
        if _bid:
            _row = k.db.execute(
                "SELECT 1 FROM intent WHERE id=? AND done_at IS NULL "
                "AND cancelled_at IS NULL", (_bid,)).fetchone()
            if _row:
                bid = str(_bid)
    except Exception:
        bid = None
    return {"tension": round(t, 3), "focus": focus,
            "components": {k_: round(v, 3) for k_, v in norm.items()},
            "detail": c,
            "broadcast_id": bid,
            "threshold": float(k.kv_get("salience.threshold", "0.35") or 0.35)}


def expected_value(k, item: dict | None = None) -> dict:
    """该不该想：worth = P(改变决定) × 后果 − 成本（三项都归一到 0..1）。

    为什么不用"张力 > 阈值"：阈值是拍的，且跟"想了有没有用"无关。
    P 从账本估：近 30 天想过且有产出的比例（Beta(2,3) 先验，样本少不极端）。
    这就是 Jensen 2024 meta-control 的工程版：想不想，取决于值不值。
    """
    from . import agenda, budget
    cutoff = (_dt(now()) - timedelta(days=30)).isoformat(timespec="seconds")
    row = k.db.execute(
        "SELECT count(*) n, sum(produced>0) ok FROM idle_run "
        "WHERE at>=? AND mode!='quiet'", (cutoff,)).fetchone()
    n, ok = int(row["n"] or 0), int(row["ok"] or 0)
    p_change = round((ok + 2 * 0.4) / (n + 2), 3)      # Beta(2,3) 先验：0.4

    t = tension(k)
    it = item if item is not None else agenda.top(k)
    # L5 验证代理 A 抓到：议程空时仍用 0.5×tension 当后果 → should_think 说
    # "该想"（worth>0）但 think() 无议程可做——"该想/没得想"分裂。
    # 没议程 = 没得想：后果只能来自议程项（张力本身不是"想什么"）。
    consequence = (round(0.5 * t["tension"] + 0.5 * it["gain"], 3)
                   if it else 0.0)
    depth = 2 if consequence >= 0.6 else 1
    cost = round(budget.STEP_COST * depth / max(1e-6, budget.budget(k)["cap"]), 3)
    # F1 无聊折扣（路线 2026-11-24）：空虚 = 没有新东西进来。越久没输入，
    # 行动成本越低（最低 1/4）——人无聊时会自己降低"值得想"的门槛。
    # 没有这一项，冷库上 worth 永远 <0（见 should_think 的死锁注释）。
    cost = round(cost * boredom_discount(k), 3)
    worth = round(p_change * consequence - cost, 3)
    return {"worth": worth, "p_change": p_change, "consequence": consequence,
            "cost": cost, "depth": depth,
            "focus": it["kind"] if it else None,
            "target": it["target"] if it else None}


def boredom_hours(k, cap: float = 48.0) -> float:
    """最近一条记忆到现在多少小时（封顶 cap）——"空虚"的可操作定义。"""
    row = k.db.execute(
        "SELECT max(captured_at) m FROM raw WHERE deleted_at IS NULL").fetchone()
    m = row["m"] if row else None
    d0 = _dt(m) if m else None
    if not d0:
        return cap
    return min(cap, max(0.0, (_dt(now()) - d0).total_seconds() / 3600.0))


def boredom_discount(k) -> float:
    """成本折扣：48h 无输入 → 成本 1/4。让"空虚"自己降低行动门槛。"""
    return round(max(0.25, 1.0 - boredom_hours(k) / 48.0), 3)


def bored_state(k) -> float:
    """无聊的两因子定义（Eastwood 2012 "未投入的心智"；批 1）：
    无聊 = 想要投入却无法投入 = 久无输入 × 议程拿不出东西。
    不是单纯"没人喂我"——议程满时久静默不叫无聊（那叫待机）。
    供 idle 漫游（批 2）/drive（批 3）消费；本函数零副作用。
    """
    try:
        from . import agenda as _agenda_mod
        n = len(_agenda_mod.items(k, 5))
    except Exception:
        n = 0
    return round(min(1.0, boredom_hours(k) / 48.0) * (1.0 - min(5, n) / 5.0), 3)


def should_think(k) -> bool:
    """默认按张力（老行为）；`salience.ev=1` 时按期望收益（新行为）。

    F2 ε-贪婪（仅 ev 模式）：worth≤0 也以 eps 概率强制想一次。
    不加这条冷库死锁：没产出 → P(改变决定) 停在先验 0.4 → worth<0
    → 永不想 → 永无产出。explore.eps 可调（0 关掉）。
    """
    # EV 元控制无条件（2026-11-29 转正，salience.ev 已删）：
    # 「想不想取决于值不值」（Jensen 2024 meta-control 的工程版）；
    # ε-贪婪防冷库死锁。旧阈值路退役（threshold 仍是 initiative 的读数）。
    if expected_value(k)["worth"] > 0:
        return True
    try:
        eps = float(k.kv_get("explore.eps", "0.2"))
    except (TypeError, ValueError):
        eps = 0.2
    return random.random() < eps


def calibrate(k, target_rate: float = 0.35, lr: float = 0.02) -> dict:
    """用"想过之后有没有产出"校准张力阈值。

    产出率低于目标 → 阈值上调（更挑）；高于目标 → 下调（更愿意想）。
    这是把拍出来的 0.35 换成学出来的唯一路径；样本 <10 不动（小样本上调是噪声）。
    """
    cutoff = (_dt(now()) - timedelta(days=30)).isoformat(timespec="seconds")
    row = k.db.execute(
        "SELECT count(*) n, sum(produced>0) ok FROM idle_run "
        "WHERE at>=? AND mode!='quiet'", (cutoff,)).fetchone()
    n, ok = int(row["n"] or 0), int(row["ok"] or 0)
    if n < 10:
        return {"skipped": f"样本不足（{n}<10）", "threshold": float(
            k.kv_get("salience.threshold", "0.35") or 0.35)}
    rate = ok / n
    old = float(k.kv_get("salience.threshold", "0.35") or 0.35)
    new = round(max(0.15, min(0.80, old + lr * (target_rate - rate))), 3)
    k.kv_set("salience.threshold", str(new))
    k._journal("salience_calibrate", "kv", "salience.threshold",
               before={"threshold": old}, after={"threshold": new,
                                                 "rate": round(rate, 3), "n": n})
    return {"threshold": new, "old": old, "rate": round(rate, 3), "n": n}
