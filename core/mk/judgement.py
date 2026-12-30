"""
判断路径 —— 这套系统真正的主表。

raw 记住发生过什么，judge 记住你怎么想。
修订 = 追加 + supersedes + valid_from/valid_until，永不 UPDATE。
"""
from __future__ import annotations

from .util import _norm_ts, now

# affect journal 的 why 会被 speak_why 念出来——存中文短语，不存 judge:agree。
_STANCE_WHY = {"agree": "认同了一个判断", "pin": "确定了一个判断",
               "disagree": "否掉了一个判断", "unsure": "拿不准一个判断"}


class JudgementMixin:
    def add_judge(self, raw_id: str, stance: str, reason: str = "",
                  author: str = "user", supersedes: int | None = None) -> int:
        """判断可修订：追加新行 + supersedes，绝不 UPDATE 旧行。

        判断是这套系统的主表。写下判断 = 一次再巩固，所以它同时：
          · 把条目拉回热层（archived_at 清空、热度抬到 0.7）
          · 重置衰减基线（否则判断完第二天就凉了）
        """
        t = now()
        self.mod_on_judge(stance)
        old_stance = None
        if supersedes is not None:
            row = self.db.execute(
                "SELECT stance FROM judge WHERE id=?", (supersedes,)).fetchone()
            old_stance = row["stance"] if row else None
            self.db.execute(
                "UPDATE judge SET valid_until=? WHERE id=? AND valid_until IS NULL",
                (t, supersedes))
        cur = self.db.execute(
            "INSERT INTO judge(raw_id,at,stance,reason,author,supersedes,valid_from) "
            "VALUES(?,?,?,?,?,?,?)",
            (raw_id, t, stance, reason, author, supersedes, t))
        # 负性判断给更高的下限：负性记忆的再激活更精确、更持久
        # （Girardeau 团队的效价证据）。这是"先记住"，消退快是"再放下"，两回事。
        floor = 0.75 if stance == "disagree" else 0.7
        self.db.execute(
            "INSERT INTO heat(raw_id,score,last_decay_at) VALUES(?,?,?) "
            "ON CONFLICT(raw_id) DO UPDATE SET "
            "  score=MAX(heat.score,?), last_decay_at=excluded.last_decay_at,"
            "  archived_at=NULL",
            (raw_id, floor, t, floor))

        # 情态：写下判断会改变内部状态。改口比首次判断更扰动。
        dv = {"agree": 0.04, "pin": 0.06, "disagree": -0.06, "unsure": -0.01}.get(stance, 0.0)
        da = {"agree": 0.05, "pin": 0.05, "disagree": 0.12, "unsure": 0.08}.get(stance, 0.04)
        if old_stance and old_stance != stance:
            dv -= 0.02
            da += 0.15          # 认知失调是唤醒，不是情绪
        self._mood_update(dv=dv, da=da,
                          reason=_STANCE_WHY.get(stance, "写下了一个判断"))

        self._journal("judge", "judge", cur.lastrowid,
                      after={"raw_id": raw_id, "stance": stance, "supersedes": supersedes})
        return cur.lastrowid
    def judges(self, raw_id: str, *, include_history: bool = False,
               as_of: str | None = None) -> list[dict]:
        """取判断。默认只返回仍有效的；as_of 返回"那一刻有效的"。"""
        if as_of:
            sql = ("SELECT * FROM judge WHERE raw_id=? AND valid_from<=? "
                   "AND (valid_until IS NULL OR valid_until>?) ORDER BY id")
            args = (raw_id, as_of, as_of)
        else:
            sql = "SELECT * FROM judge WHERE raw_id=?"
            if not include_history:
                sql += " AND valid_until IS NULL"
            sql += " ORDER BY id"
            args = (raw_id,)
        return [dict(r) for r in self.db.execute(sql, args)]
    def timeline(self, raw_id: str) -> dict:
        """一条记忆的完整履历：何时记下、你判断过什么、改口过几次。
        这是产品真正要回答的问题 —— 不是"我说过什么"，是"我怎么变的"。"""
        row = self.db.execute(
            "SELECT id,body,source,occurred_at,captured_at,deleted_at FROM raw WHERE id=?",
            (raw_id,)).fetchone()
        if not row:
            return {}
        js = [dict(r) for r in self.db.execute(
            "SELECT * FROM judge WHERE raw_id=? ORDER BY id", (raw_id,))]
        ns = [dict(r) for r in self.db.execute(
            "SELECT * FROM note WHERE raw_id=? ORDER BY id", (raw_id,))]
        events = []
        for j in js:
            events.append({"at": j["at"], "kind": "judge", "id": j["id"],
                           "stance": j["stance"], "reason": j["reason"],
                           "supersedes": j["supersedes"],
                           "valid_from": j["valid_from"], "valid_until": j["valid_until"]})
        for n in ns:
            events.append({"at": n["at"], "kind": "note", "id": n["id"], "text": n["text"]})
        events.sort(key=lambda e: e["at"])
        flips = sum(1 for e in events if e["kind"] == "judge" and e["supersedes"])
        return {"raw": dict(row), "events": events,
                "judgements": len(js), "revisions": flips,
                "current": js[-1]["stance"] if js and js[-1]["valid_until"] is None else None}
    def beliefs(self, as_of: str | None = None, *, stance: str | None = None,
                k: int = 20) -> list[dict]:
        """「那时我怎么想」：取某一时刻仍然有效的判断，连同它指向的原文。"""
        t = _norm_ts(as_of, end=True) or now()
        sql = ("SELECT j.*, r.body, r.captured_at FROM judge j JOIN raw r ON r.id=j.raw_id "
               "WHERE r.deleted_at IS NULL AND j.valid_from<=? "
               "AND (j.valid_until IS NULL OR j.valid_until>?)")
        args: list = [t, t]
        if stance:
            sql += " AND j.stance=?"
            args.append(stance)
        sql += " ORDER BY j.at DESC LIMIT ?"
        args.append(k)
        out = []
        for r in self.db.execute(sql, args):
            d = dict(r)
            d["current"] = d["valid_until"] is None
            out.append(d)
        return out
