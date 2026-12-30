"""事后解剖：把一次损失拆到「那一步」。

为什么需要这个模块（2026-11-26）
  他能说"胜率 46%、最狠一次亏 31.7"——这是**统计归因**，是人在敷衍时才会说的话。
  人类真正的归因是**单点、具体、可想象**的："那一步我不该在那时候那么做。"
  要把话说到这一步，需要三样东西：
  ① 决策留痕（做决定时的状态/动作/参数）——问世界要 `world.decision_ops()`
  ② 反事实（"如果换成别的会怎样"）——他自己 Q 表里就有**别的选择值多少**
  ③ 选哪一步来反事实——不是随便挑，按**异常度**挑

理论依据
  Roese (1997, Psychological Bulletin)：反事实思维是归因的核心机制——
    人是通过"如果把 X 换成 Y"来定位原因的，不是通过算相关系数。
  Kahneman & Miller (1986, Psychological Review) 规范理论：反事实的**可塑性**
    ——越不寻常的行为越容易被想象成"本来可以不那样"，因此越容易被当成原因。
    可计算代理：该取值在**他自己历史**里的出现份额。
  Byrne (2005, The Rational Imagination)：最小改动原则——反事实只改一个前提
    （mutant），其他保持。所以只指出**一步**，不列一堆。
  Baron & Hershey (1988, JPSP)：结果偏差——知道结果后评价决策会系统性扭曲。
    对策：只用**决策当时**的状态与参数做评估，不用事后的信息。
  Pearl (2009) 因果阶梯 L3：反事实是**模型推演，不是事实**——说出口时必须标注。

设计红线
  · 零策略：不评价"应该怎么做"，只报告"他自己学到的价值"和"他历史多异常"
  · 零编造：没有别的取值可比 → 如实说"我没有别的经验可比"
  · 域独立（A-5，2026-11-26 重写）：op 名表、参数名表、单位表、取值格式、
    Q 表的键——**全部问世界要**。这里一张兜底表都没有：接口缺了就让缺失暴露。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from . import world
from .util import now

MIN_TOTAL = 5          # 历史样本少于这个数，不谈"反常"
GAP_MIN = 0.08         # 差距小于它：不算"错的那一步"
GAP_STRONG = 0.15      # 差距大于它：可以明说"这一步是错的"
RARE_SHARE = 0.20      # 规范理论：出现份额 ≤ 20% 算反常
TZ_CN = timezone(timedelta(hours=8))


def _parse(ts: str) -> datetime | None:
    try:
        d = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d
    except Exception:
        return None


def _vkey(v) -> str:
    try:
        return "%g" % float(v)
    except (TypeError, ValueError):
        return str(v)


def _pname(name: str, k) -> str:
    """参数名 → 人话。问世界；世界不认识就原样说（不猜）。"""
    return world.param_label(name, k)


def _aname(act: str, k) -> str:
    """动作 → 人话。问世界；世界不认识就原样说（不猜）。"""
    return world.act_label(act, k)


def _fmt(name: str, v, k) -> str:
    """参数值 → 人话。问世界（单位/百分比/档位名都在世界那边）。"""
    return world.param_format(name, v, k)


def _rows(k, since_iso: str, limit: int = 800) -> list[dict]:
    """一段时间内的决策后果事件，统一成 {journal_id, at, op, params, result}。"""
    ops = world.decision_ops(k)
    if not ops:
        return []
    ph = ",".join("?" for _ in ops)
    out = []
    try:
        # 攒批世界（遗迹）的决策行在一条 *_steps 里：SQL 也要把它们捞出来，
        # 否则展开逻辑永远看不到（2026-11-28 修）。
        rows = k.db.execute(
            f"SELECT id, at, op, after FROM journal "
            f"WHERE (op IN ({ph}) OR op LIKE '%_steps') AND at >= ? "
            f"ORDER BY id DESC LIMIT ?", (*ops, since_iso, limit)).fetchall()
    except Exception:
        return out
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except Exception:
            continue
        # 攒批（11-27 G6）：一条 dungeon_steps 里带逐步明细，展开成决策行；
        # 只保留属于决策 op 的步骤（2026-11-28 修，否则遗迹解剖恒空）。
        steps = d.get("steps")
        if steps:
            for s in steps:
                sd = s if isinstance(s, dict) else {}
                op = str(sd.get("op") or r["op"])
                if op not in ops:
                    continue
                out.append({"journal_id": int(r["id"]), "at": r["at"],
                            "op": op, "data": sd,
                            "params": world.event_params(sd, k),
                            "result": world.event_result(sd, k)})
            continue
        out.append({"journal_id": int(r["id"]), "at": r["at"], "op": r["op"],
                    "data": d, "params": world.event_params(d, k),
                    "result": world.event_result(d, k)})
    return out


def _since(hours: float) -> str:
    return (datetime.now(timezone.utc)
            - timedelta(hours=max(1.0, float(hours)))).isoformat()


def _loss(r: dict) -> float:
    """这一事件的资源损失（只算负结果）。

    2026-11-28 修：世界给的 result 可能是**文本**（遗迹的「移动到 2,2」），
    旧实现 `res < 0` 会 TypeError。现在先找数值字段（reward/delta/
    realized），再退回可解析的文本，最后 0.0（不编）。
    """
    d = r.get("data") or {}
    for src in (d, r):
        for key in ("reward", "delta", "realized"):
            v = src.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return round(-float(v), 2) if v < 0 else 0.0
    res = r.get("result")
    if isinstance(res, (int, float)) and not isinstance(res, bool):
        return round(-float(res), 2) if res < 0 else 0.0
    try:
        v = float(str(res))
    except (TypeError, ValueError):
        return 0.0
    return round(-v, 2) if v < 0 else 0.0


def _worst(rows: list[dict], k) -> dict | None:
    """最痛的那一次（留了可追问的痕迹：状态+动作，或至少一个决策参数）。"""
    best = None
    for r in rows:
        loss = _loss(r)
        p = r["params"]
        traceable = (p.get("state") and p.get("act")) or any(
            p.get(n) is not None for n in world.decision_params(k))
        if loss <= 0 or not traceable:
            continue
        if best is None or loss > best["loss"]:
            best = {**r, "loss": loss}
    return best


def _dist(rows: list[dict], name: str) -> dict:
    """他自己历史上这个参数用过哪些取值（异常度的分母）。"""
    out: dict[str, int] = {}
    for r in rows:
        v = r["params"].get(name)
        if v is None:
            continue
        key = _vkey(v)
        out[key] = out.get(key, 0) + 1
    return out


def _rare(rows: list[dict], name: str, used) -> dict | None:
    """规范理论：这个取值在他自己历史里有多不寻常。样本太少不谈。"""
    d_ = _dist(rows, name)
    total = sum(d_.values())
    if total < MIN_TOTAL:
        return None
    times = d_.get(_vkey(used), 0)
    share = times / total
    if 0 < share <= RARE_SHARE:
        return {"name": name, "value": used, "share": round(share, 3),
                "total": total, "times": times}
    return None


def _cf_action(k, state: str, act: str) -> dict | None:
    """动作反事实：同状态下别的动作，他自己的估值给谁高。"""
    vals = world.action_values(k, state)
    if len(vals) < 2 or act not in vals:
        return None
    best = max(vals, key=lambda a: vals[a])
    if best == act:
        return None                                # 他选的就是最好的，不硬找错
    gap = vals[best] - vals[act]
    if gap < GAP_MIN:
        return None
    return {"layer": "act", "used": act, "best": best,
            "q_used": round(vals[act], 3), "q_best": round(vals[best], 3),
            "gap": round(gap, 3)}


def _cf_param(k, state: str, name: str, used) -> dict | None:
    """参数反事实：同状态下同参数的其他取值，他自己的估值给谁高。"""
    vals = world.param_values(k, state, name)
    if len(vals) < 2:
        return None
    used_key = _vkey(used)
    if used_key not in vals:
        return None
    best_key = max(vals, key=lambda x: vals[x])
    if best_key == used_key:
        return None
    gap = vals[best_key] - vals[used_key]
    if gap < GAP_MIN:
        return None
    return {"layer": "param", "name": name, "used": used, "best": best_key,
            "q_used": round(vals[used_key], 3), "q_best": round(vals[best_key], 3),
            "gap": round(gap, 3)}


def _cf_param_global(k, name: str, used) -> dict | None:
    """跨情形聚合：同一个取值在各情形下的平均估值（留痕不全时只能这么比）。"""
    means = world.param_values_all(k, name)
    if len(means) < 2:
        return None
    used_key = _vkey(used)
    if used_key not in means:
        return None
    best_key = max(means, key=lambda x: means[x])
    if best_key == used_key:
        return None
    gap = means[best_key] - means[used_key]
    if gap < GAP_MIN:
        return None
    return {"name": name, "used": used, "best": best_key,
            "q_used": round(means[used_key], 3), "q_best": round(means[best_key], 3),
            "gap": round(gap, 3)}


def _when(ts: str) -> str:
    d = _parse(ts)
    return d.astimezone(TZ_CN).strftime("%m-%d %H:%M") if d else "那会儿"


def _describe(p: dict, k) -> str:
    """把一次决策的参数说成人话（值为 0 的参数是"没设"，不念出来）。"""
    parts = []
    for n in world.decision_params(k):
        v = p.get(n)
        if v is None:
            continue
        try:
            if float(v) == 0.0:
                continue
        except (TypeError, ValueError):
            pass
        parts.append(f"{_pname(n, k)} {_fmt(n, v, k)}")
    return "，".join(parts)


def _dissect_partial(k, worst: dict, rows: list[dict]) -> dict:
    """部分解剖：这次决策没留下状态/动作，只能从留下的参数 + 结果反推。

    诚实边界：说清楚"当时的细节没留下"，反事实是跨情形平均，不是那一次的。
    """
    p = worst["params"]
    lines = [f"我翻了自己 {_when(worst['at'])} 那一次，结果亏了 {worst['loss']:.1f}。",
             "那一次的细节（当时的判断和取舍）没留下来，我只能从留下的参数和结果反推。"]
    cands = []
    for name in world.decision_params(k):
        if p.get(name) is None:
            continue
        cf = _cf_param_global(k, name, p.get(name))
        if cf:
            cands.append(cf)
    cands.sort(key=lambda x: -x["gap"])
    pick = cands[0] if cands else None
    rare = _rare(rows, pick["name"], pick["used"]) if pick else None
    if rare:
        lines.append(f"这一步有多不寻常：我这一阵做过 {rare['total']} 次这种决定，"
                     f"这个取值只用过 {rare['times']} 次（{rare['share']:.0%}）"
                     f"——按我自己的习惯，这算反常的一步。")
    if pick:
        verdict = ("这一步是错的。" if pick["gap"] >= GAP_STRONG
                   else "这一步可能不太对，但差别只有这么大——我还没吃够教训。")
        lines.append(f"按我在各种情形下的经验：{_pname(pick['name'], k)} "
                     f"{_fmt(pick['name'], pick['best'], k)}平均是 {pick['q_best']:+.2f}，"
                     f"{_fmt(pick['name'], pick['used'], k)}平均是 {pick['q_used']:+.2f}，"
                     f"差 {pick['gap']:.2f}——{verdict}")
    else:
        lines.append("可我现在还没有别的经验能拿来比——这一步错在哪，我还说不上来。")
    lines.append("（这是拿我眼下的经验推的，不是当时就知道的。）")
    return {"reply": "\n".join(lines),
            "basis": [{"id": worst["journal_id"]}],
            "kind": "postmortem",
            "decision": {"journal_id": worst["journal_id"], "at": worst["at"],
                         "op": worst["op"], "act": str(p.get("act") or ""),
                         "state": str(p.get("state") or ""), "loss": worst["loss"],
                         "pick": pick, "rare": rare, "partial": True}}


def dissect(k, hours: float = 72) -> dict | None:
    """解剖最近最痛的一次决策，指出「那一步」。

    返回 {"reply","basis","decision"} 或 None（无留痕的决策 → 调用方退回统计层）。
    """
    rows = _rows(k, _since(hours))
    worst = _worst(rows, k)
    if not worst:
        return None
    p = worst["params"]
    if not (p.get("state") and p.get("act")):
        return _dissect_partial(k, worst, rows)   # 留痕不全：只能从参数反推
    state, act = str(p.get("state") or ""), str(p.get("act") or "")

    # ── ① 反事实：动作层 vs 参数层，取差距最大的（最小改动，只改一个前提）──
    cands = []
    ca = _cf_action(k, state, act)
    if ca:
        cands.append(ca)
    for name in world.decision_params(k):
        if p.get(name) is None:
            continue
        cp = _cf_param(k, state, name, p.get(name))
        if cp:
            cands.append(cp)
    cands.sort(key=lambda x: -x["gap"])
    pick = cands[0] if cands else None

    # ── ② 异常度（规范理论）：这一步在他自己历史里有多不寻常 ──
    rare = _rare(rows, pick["name"], pick["used"]) if (
        pick and pick["layer"] == "param") else None

    # ── ③ 说话（有据才说；反事实必须标"这是我现在的经验，不是事实"）──
    desc = _describe(p, k)
    head = (f"我翻了自己 {_when(worst['at'])} 那一步：{_aname(act, k)}"
            + (f"，{desc}" if desc else "")
            + f"，结果亏了 {worst['loss']:.1f}。")
    lines = [head]
    if rare:
        lines.append(f"这一步有多不寻常：我这一阵做过 {rare['total']} 次这种决定，"
                     f"这个值只用过 {rare['times']} 次（{rare['share']:.0%}）"
                     f"——按我自己的习惯，这算反常的一步。")
    if pick and pick["layer"] == "param":
        verdict = ("这一步是错的。" if pick["gap"] >= GAP_STRONG
                   else "这一步可能不太对，但差别只有这么大——我还没吃够教训。")
        lines.append(f"按我现在的经验：同样情形下"
                     f"{_pname(pick['name'], k)} {_fmt(pick['name'], pick['best'], k)}的估值是 "
                     f"{pick['q_best']:+.2f}，"
                     f"我用的 {_fmt(pick['name'], pick['used'], k)}是 {pick['q_used']:+.2f}。"
                     f"差 {pick['gap']:.2f}——{verdict}")
    elif pick and pick["layer"] == "act":
        verdict = ("那一步我就不该那么动手。" if pick["gap"] >= GAP_STRONG
                   else "那一步可能不太对，但差别只有这么大——我还没吃够教训。")
        lines.append(f"按我现在的经验：同样情形下"
                     f"「{_aname(pick['best'], k)}」的估值是 "
                     f"{pick['q_best']:+.2f}，我实际选的"
                     f"「{_aname(pick['used'], k)}」是 {pick['q_used']:+.2f}。"
                     f"差 {pick['gap']:.2f}——{verdict}")
    else:
        lines.append("但我现在还没有别的经验能拿来比——这一步错在哪，我还说不上来。"
                     "等我多经历几次再回头看。")
    lines.append("（这些是拿我眼下的经验推的，不是当时就知道的。）")
    return {"reply": "\n".join(lines), "basis": [{"id": worst["journal_id"]}],
            "kind": "postmortem",
            "decision": {"journal_id": worst["journal_id"], "at": worst["at"],
                         "op": worst["op"], "act": act, "state": state,
                         "loss": worst["loss"], "pick": pick, "rare": rare}}


def save_lesson(k, hours: float = 72) -> dict | None:
    """夜班用：把最痛的那一步写成一条记忆（他明天还记着这个教训）。"""
    got = dissect(k, hours)
    if not got:
        return None
    try:
        key = f"postmortem.{got['decision']['journal_id']}"
        if k.kv_get(key):
            return {"skipped": "already"}
        k.encode(got["reply"], source="self", gate=False, voice="quoted")
        k.kv_set(key, now())
        return {"ok": True, "basis": got["basis"]}
    except Exception as e:                        # noqa: BLE001
        return {"error": str(e)[:80]}
