"""
动作选择（阶段 11）—— 想清楚之后，还得决定"做不做、做哪个"。

对应基底节的三件事（对接方案 G2 / 风险表"无抑制"）：
  ① **NoGo 先于 Go**：冲突度 ≥ 0.6 的候选直接否决，哪怕它最诱人。
     没有这一步，系统会永远选择"最爽的那个"，而不是"能做的那个"。
  ② **互斥**：同一个互斥组（group）里只能有一个动作；最近选过，其余全部否决。
  ③ **冷却**：刚选过的动作降权（×0.5/次），避免"连续两次同选"
     （验收：连续两次同选概率显著下降）。

不做什么：不做价值学习（那是阶段 2 的对账该干的），不做多步规划（阶段 1 只做一步）。
选择是**出口的闸门**，不是另一个思考器官。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .util import _dt, now

CONFLICT_VETO = 0.6      # 冲突到这个程度，NoGo
COOLDOWN_HOURS = 24      # 冷却窗口
COOLDOWN_FACTOR = 0.5    # 每次冷却降权


def _recent(k, hours: int = COOLDOWN_HOURS) -> list[dict]:
    cutoff = (_dt(now()) - timedelta(hours=hours)).isoformat(timespec="seconds")
    return [dict(r) for r in k.db.execute(
        "SELECT * FROM choice_log WHERE at >= ? ORDER BY at DESC", (cutoff,))]


def decide(k, options: list[dict], *, hours: int = COOLDOWN_HOURS) -> dict:
    """在候选里选一个。options 每项：{action, value, conflict, group?}。

    返回 {"chosen", "vetoed", "scores"}；全被否决时 chosen=None（宁可不做）。
    """
    if not options:
        raise ValueError("没有候选可选")
    # STN 全局刹车（批 3；Frank 框架超直接通路）：高冲突时**推迟整个决定**
    # 给理性争取时间——不是逐项否决（CONFLICT_VETO 已管那个），是整体降速。
    # 人脑冲动决策的失败模式就是 STN 失效。value 全体 ×0.5，journal 留痕。
    try:
        n_conf = len(k.conflicts(limit=20))
    except Exception:
        n_conf = 0
    if n_conf >= 5:
        options = [{**o, "value": round(float(o.get("value", 0.5)) * 0.5, 3)}
                   for o in options]
        k._journal("stn_brake", "choice_log", None,
                   after={"conflicts": n_conf, "options": len(options)})
    recent = _recent(k, hours)
    chosen_recent = [r for r in recent if r["outcome"] == "chosen"]
    last_groups = {r["group_key"] for r in chosen_recent if r["group_key"]}

    vetoed, scored = [], []
    for o in options:
        action = str(o.get("action") or "").strip()
        if not action:
            raise ValueError("每个候选都要有 action")
        value = max(0.0, min(1.0, float(o.get("value", 0.5))))
        conflict = max(0.0, min(1.0, float(o.get("conflict", 0.0))))
        group = (o.get("group") or "").strip() or None

        if conflict >= CONFLICT_VETO:
            vetoed.append({"action": action, "why": f"冲突 {conflict:.1f} ≥ {CONFLICT_VETO}（NoGo）"})
            continue
        # 互斥只排除**同组的其它动作**；同一个动作可以重复选（走冷却降权），
        # 否则"上次选了它"会把"这次还想选它"也一并禁掉 —— 那是失忆，不是抑制。
        same_group_repeat = any(r["action"] == action for r in chosen_recent)
        if group and group in last_groups and not same_group_repeat:
            vetoed.append({"action": action, "why": f"互斥组「{group}」最近已选过别的"})
            continue
        cool = sum(1 for r in chosen_recent if r["action"] == action)
        score = value * (1.0 - conflict) * (COOLDOWN_FACTOR ** cool)
        scored.append({"action": action, "value": value, "conflict": conflict,
                       "group": group, "score": round(score, 3), "cooldown": cool})

    if not scored:
        for v in vetoed:
            _log(k, v["action"], None, None, None, None, "vetoed")
        k._journal("select", "choice_log", None,
                   after={"chosen": None, "vetoed": len(vetoed)})
        return {"chosen": None, "vetoed": vetoed, "scores": []}

    scored.sort(key=lambda x: (-x["score"], x["action"]))
    best = scored[0]
    # 先记否决、最后记选中：history 按 id 倒序，"最近一次决定"才不会被否决项顶掉
    for v in vetoed:
        _log(k, v["action"], None, None, None, None, "vetoed")
    _log(k, best["action"], best["group"], best["value"], best["conflict"],
         best["score"], "chosen")
    k._journal("select", "choice_log", None,
               after={"chosen": best["action"], "score": best["score"],
                      "vetoed": [v["action"] for v in vetoed]})
    return {"chosen": best, "vetoed": vetoed, "scores": scored}


def _log(k, action, group, value, conflict, score, outcome):
    k.db.execute(
        "INSERT INTO choice_log(at,action,group_key,value,conflict,score,outcome) "
        "VALUES(?,?,?,?,?,?,?)",
        (now(), action, group, value, conflict, score, outcome))


def history(k, limit: int = 20) -> list[dict]:
    return [dict(r) for r in k.db.execute(
        "SELECT * FROM choice_log ORDER BY id DESC LIMIT ?", (limit,))]


def stats(k, hours: int = COOLDOWN_HOURS) -> dict:
    rows = _recent(k, hours)
    chosen = [r for r in rows if r["outcome"] == "chosen"]
    counts: dict[str, int] = {}
    for r in chosen:
        counts[r["action"]] = counts.get(r["action"], 0) + 1
    return {"chosen": len(chosen), "vetoed": len(rows) - len(chosen),
            "by_action": counts,
            "repeat_picks": sum(c - 1 for c in counts.values() if c > 1)}
