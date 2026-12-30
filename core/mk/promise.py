"""承诺："我答应了"——身份性的意图（阶段38，②"我想要"的最小兑现）。

为什么与 intent 分开：
  intent  = 事情要办（到期提醒、办完打勾）——事务性；
  promise = 我答应了谁什么——**身份性**。它的规矩比 intent 严：
    · 撤销必须留理由（drop 无 reason 直接拒绝）——不许悄悄消失；
    · 到期必提（voice.initiative 的 tier0，不被新张力挤掉）；
    · agenda 里优先于普通张力（gain 最高）。
  人对自己承诺的违约成本高于错过一件事——这是"我是谁"的一部分
  （与阶段37 的自传体自我同一条线：叙事里的承诺必须被兑现或解释）。
"""
from __future__ import annotations

import secrets

from .util import _dt, now

DUE_GAIN = 0.95          # 到期承诺在议程里的固定高增益（tier0 硬理由）


def make(k, what: str, *, to_who: str = "self", due_at: str | None = None,
         source: str | None = None) -> dict:
    what = (what or "").strip()
    if not what:
        raise ValueError("承诺不能为空——说不出答应什么，就不算承诺")
    pid = "p" + secrets.token_hex(7)
    k.db.execute(
        "INSERT INTO promise(id,what,to_who,due_at,made_at,source,status) "
        "VALUES(?,?,?,?,?,?,'open')",
        (pid, what, to_who or "self", due_at, now(), source))
    k.db.commit()
    k._journal("promise_make", "promise", pid,
               after={"what": what[:60], "to_who": to_who, "due_at": due_at})
    return {"id": pid, "what": what, "to_who": to_who, "due_at": due_at}


def list_open(k, limit: int = 50) -> list[dict]:
    return [dict(r) for r in k.db.execute(
        "SELECT * FROM promise WHERE status='open' ORDER BY "
        "coalesce(due_at,'9999') LIMIT ?", (limit,))]


def due(k, at: str | None = None) -> list[dict]:
    """已到期且今天没提醒过的（reminded_at 防一天内反复提）。"""
    ts = at or now()
    return [dict(r) for r in k.db.execute(
        "SELECT * FROM promise WHERE status='open' AND due_at IS NOT NULL "
        "AND due_at <= ? AND (reminded_at IS NULL OR substr(reminded_at,1,10) < ?) "
        "ORDER BY due_at", (ts, (ts or "")[:10]))]


def mark_reminded(k, pid: str) -> None:
    k.db.execute("UPDATE promise SET reminded_at=? WHERE id=?", (now(), pid))
    k.db.commit()


def complete(k, pid: str, note: str = "") -> dict:
    cur = k.db.execute(
        "UPDATE promise SET status='done', done_at=? WHERE id=? AND status='open'",
        (now(), pid))
    k.db.commit()
    if not cur.rowcount:
        raise ValueError(f"没有这条未结承诺：{pid}")
    k._journal("promise_done", "promise", pid, after={"note": note[:60]})
    return {"id": pid, "status": "done"}


def drop(k, pid: str, reason: str) -> dict:
    """撤销承诺。**理由必填**——不许悄悄消失（这是身份性承诺与事务的分界）。"""
    reason = (reason or "").strip()
    if not reason:
        raise ValueError("撤销承诺必须说明理由——不许悄悄消失")
    cur = k.db.execute(
        "UPDATE promise SET status='dropped', done_at=?, dropped_reason=? "
        "WHERE id=? AND status='open'", (now(), reason, pid))
    k.db.commit()
    if not cur.rowcount:
        raise ValueError(f"没有这条未结承诺：{pid}")
    k._journal("promise_drop", "promise", pid, after={"reason": reason[:60]})
    return {"id": pid, "status": "dropped", "reason": reason}


def settle_by_source(k, source: str, ok: bool, note: str = "") -> dict | None:
    """按来源结算承诺（task:<intent_id>）。

    承诺必须「记下来 → 兑现或失约」闭环；只写不结等于没有承诺。
    没有对应的 open 承诺时返回 None（普通 intent 关闭不制造假结算）。
    """
    row = k.db.execute(
        "SELECT id FROM promise WHERE source=? AND status='open' "
        "ORDER BY made_at DESC LIMIT 1", (source,)).fetchone()
    if not row:
        return None
    if ok:
        return complete(k, row["id"], note or "目标闭环")
    return drop(k, row["id"], note or "目标取消，承诺未兑现")


def sweep(k, overdue_days: int = 7) -> dict:
    """逾期未兑现的承诺 → 记为失约（dropped），理由写明天数。

    只处理有 due_at 且逾期超过 N 日的 open 承诺；没有期限的承诺不自动丢——
    「答应的事」不该因为没有截止日就悄悄消失（与 drop 的理由必填同一条纪律）。
    """
    from datetime import timedelta

    days = max(1, int(overdue_days))
    cutoff = (_dt(now()) - timedelta(days=days)).isoformat(timespec="seconds")
    rows = [dict(r) for r in k.db.execute(
        "SELECT id FROM promise WHERE status='open' AND due_at IS NOT NULL "
        "AND due_at < ?", (cutoff,))]
    dropped = 0
    for r in rows:
        try:
            drop(k, r["id"], f"逾期超过 {days} 天未兑现")
            dropped += 1
        except ValueError:
            pass                      # 并发下已被结算：不是错误
    return {"checked": len(rows), "dropped": dropped}


def agenda_item(k, item: dict | None = None) -> dict | None:
    """把最早到期的承诺做成议程项（gain 固定最高——先兑现答应过的事）。"""
    if item is None:
        rows = due(k)
        if not rows:
            return None
        item = rows[0]
    late = ""
    try:
        d = (_dt(now()) - _dt(item["due_at"])).total_seconds() / 86400
        late = f"，已逾期 {round(d)} 天" if d > 0 else ""
    except (TypeError, ValueError):
        pass
    return {"kind": "promise", "target": f"promise:{item['id']}",
            "gain": DUE_GAIN, "impact": 0.95, "uncertainty": 0.1,
            "why": f"你答应过「{item['what'][:24]}」{late}"}
