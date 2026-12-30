"""外部任务（2026-11-27）—— 主人可以派活，接不接是他的决定。

为什么这样设计（用户判据）：
  · 任务**不是人格**：只以"请求"存在（一条记忆 + 一行 task 表），
    不写 persona/种子/性格参数。人格不因派活而改变。
  · "像人一样自愿"：他自己判断可行性/手上负载/兴趣，然后接、拖、或拒；
    接 = 生成一条 kind='task' 的 intent（他自己的承诺），拒要给理由，都留痕。
  · 判据只用**当下状态**（有哪个世界、手上有几件事、概念层对关键词的亲和），
    不是写死的偏好表——同一个人在不同处境下会给出不同答案。

状态：pending（待定）/ accepted（接下）/ declined（拒了）/ deferred（先拖着）
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from .util import now

TABLE = """
CREATE TABLE IF NOT EXISTS task (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL,
  by TEXT NOT NULL DEFAULT 'user',
  text TEXT NOT NULL,
  detail TEXT,
  due_at TEXT,
  status TEXT NOT NULL DEFAULT 'pending',
  question TEXT,
  decided_at TEXT,
  reason TEXT,
  intent_id INTEGER
)"""

# 关键词 → 他手上的能力（世界/书架/游戏/写作）。这不是"兴趣"，是"会不会"。
_DOMAINS = (
    (("交易", "盘", "复盘", "行情", "仓位", "账"), 1.0, "交易"),
    (("读", "书", "看书", "读读"), 0.95, "读书"),
    (("记", "整理", "归档", "梳理"), 0.9, "整理记忆"),
    (("写", "日记", "总结", "复盘写"), 0.85, "写东西"),
    (("红警", "游戏", "打一局", "玩一局"), 0.8, "玩游戏"),
    (("学", "弄懂", "研究"), 0.7, "学新东西"),
)
# 明确不会的：不是"没兴趣"，是"没有这个能力"。先判不能，再判会。
_CANNOT = ((("代码", "编程", "编译", "C++", "Python", "脚本", "驱动", "内核",
             "算法实现", "网站", "App", "前端", "后端", "数据库设计",
             "神经网络", "训练模型", "机器学习", "深度学习", "微调"),
            0.12, "不会写程序"),)

MIN_FEASIBLE = 0.35      # 低于它：如实说不会（不硬接，也不脚本化请教）
LOAD_LIMIT = 3           # 手上未完成的 task 超过它 → 先拖着
ACCEPT_AT = 0.55         # 可行性达到它才接


def ensure(k) -> None:
    k.db.execute(TABLE)
    # 老库补列（SQLite 没有 IF NOT EXISTS 加列，靠 pragma 判）
    cols = {r["name"] for r in k.db.execute("PRAGMA table_info(task)")}
    if "detail" not in cols:
        k.db.execute("ALTER TABLE task ADD COLUMN detail TEXT")
    if "question" not in cols:
        k.db.execute("ALTER TABLE task ADD COLUMN question TEXT")
    k.db.commit()


def post(k, text: str, due_at: str | None = None, by: str = "user",
         detail: str | None = None) -> dict:
    """派一个任务：先成为他听到的一句话（记忆），再进任务表等他自己决定。"""
    ensure(k)
    t = (text or "").strip()
    if not t:
        return {"ok": False, "why": "任务不能为空"}
    due = (due_at or "").strip() or None
    cur = k.db.execute(
        "INSERT INTO task(at,by,text,detail,due_at) VALUES(?,?,?,?,?)",
        (now(), by, t[:200], (detail or "").strip()[:600] or None, due))
    k.db.commit()
    tid = cur.lastrowid
    say = f"{by}让我：{t}" + (f"（希望 {due} 前）" if due else "")
    if detail:
        say += f"。他还说：{detail.strip()[:120]}"
    rid = None
    try:
        rid = k.encode(say, source="user", gate=False)
    except Exception:
        pass
    k._journal("task_posted", "task", tid,
               after={"text": t[:60], "due_at": due, "by": by})
    return {"ok": True, "id": tid, "text": t, "detail": detail,
            "due_at": due, "memory_id": rid, "status": "pending"}


def rows(k, status: str | None = None, n: int = 30) -> list[dict]:
    ensure(k)
    sql = "SELECT * FROM task"
    args: list = []
    if status:
        sql += " WHERE status=?"
        args.append(status)
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(int(n))
    return [dict(r) for r in k.db.execute(sql, args)]


def pending(k) -> list[dict]:
    return list(reversed(rows(k, "pending", 20)))


def _feasible(k, text: str) -> tuple[float, str]:
    """会不会做：关键词 → 能力域；再用概念层亲和度微调（他关心的会稍微愿意一点）。"""
    score, dom = 0.15, "没做过这类事"
    for words, sc, name in _CANNOT:
        if any(w in text for w in words):
            return sc, name
    for words, s, name in _DOMAINS:
        if any(w in text for w in words):
            score, dom = s, name
            break
    try:
        from . import concept
        for w in text.split()[:6]:
            c = concept.get(k, w[:8])
            if c and float(c.get("affect") or 0) > 0.2:
                score = min(1.0, score + 0.08)
                break
    except Exception:
        pass
    return round(score, 2), dom


def _open_load(k) -> int:
    try:
        return int(k.db.execute(
            "SELECT count(*) FROM task WHERE status IN ('pending','accepted')"
        ).fetchone()[0])
    except Exception:
        return 0


def _accept(k, t: dict, dom: str) -> dict:
    try:
        cur = k.db.execute(
            "INSERT INTO intent(what,on_topic,created_at,parent,level,kind,"
            "falsifier,due_at) VALUES(?,?,?,?,?,?,?,?)",
            (t["text"][:120], "task", now(), None, 2, "task",
             "没做或做了一半就停", t.get("due_at")))
        k.db.commit()
        iid = cur.lastrowid
    except Exception:
        iid = None
    k.db.execute(
        "UPDATE task SET status='accepted', decided_at=?, reason=?, intent_id=? "
        "WHERE id=?", (now(), f"会做（{dom}）", iid, t["id"]))
    k.db.commit()
    if iid is not None:
        try:
            from . import promise as _promise
            # source 带 intent id：承诺关闭时按来源精确结算，不靠文本匹配。
            _promise.make(k, t["text"][:120], to_who=t.get("by") or "self",
                          due_at=t.get("due_at"),
                          source=(f"task:{iid}" if iid is not None else "task"))
        except Exception as e:                              # noqa: BLE001
            try:
                k._journal("promise_make_error", "task", t["id"],
                           after={"error": f"{type(e).__name__}: {e}"[:160]})
            except Exception:
                pass
    try:
        k.encode(f"我接下了：{t['text'][:60]}。既然答应了，就做。", source="self",
                 gate=False)
    except Exception:
        pass
    k._journal("task_accepted", "task", t["id"],
               after={"text": t["text"][:60], "intent_id": iid, "domain": dom})
    return {"id": t["id"], "status": "accepted", "intent_id": iid, "reason": dom}


def answer(k, tid: int, text: str) -> dict | None:
    """主人回答了他的请教：那句话成为记忆；够用就边学边接。"""
    ensure(k)
    row = k.db.execute("SELECT * FROM task WHERE id=?", (int(tid),)).fetchone()
    if not row:
        return None
    t = dict(row)
    said = (text or "").strip()
    if not said:
        return {"id": tid, "status": t["status"], "why": "回答是空的"}
    try:
        k.encode(f"{t['by']}教我：{said[:200]}（关于：{t['text'][:40]}）",
                 source="user", gate=False)
    except Exception:
        pass
    # 有人教 = 可以边学边做：接下，但把教导写进 detail，别装作会
    try:
        cur = k.db.execute(
            "INSERT INTO intent(what,on_topic,created_at,parent,level,kind,"
            "falsifier,due_at) VALUES(?,?,?,?,?,?,?,?)",
            (t["text"][:120], "task", now(), None, 2, "task",
             "没做或做了一半就停", t.get("due_at")))
        k.db.commit()
        iid = cur.lastrowid
    except Exception:
        iid = None
    k.db.execute(
        "UPDATE task SET status='accepted', decided_at=?, reason=?, "
        "detail=?, question=NULL, intent_id=? WHERE id=?",
        (now(), "有人教了，边学边做", said[:600], iid, tid))
    k.db.commit()
    k._journal("task_taught", "task", tid,
               after={"text": t["text"][:60], "answer": said[:100],
                      "intent_id": iid})
    return {"id": tid, "status": "accepted", "intent_id": iid,
            "reason": "有人教了，边学边做"}


def _decline(k, t: dict, why: str) -> dict:
    k.db.execute(
        "UPDATE task SET status='declined', decided_at=?, reason=? WHERE id=?",
        (now(), why[:160], t["id"]))
    k.db.commit()
    try:
        k.encode(f"{t['by']}让我：{t['text'][:50]}。我没接——{why[:60]}。",
                 source="self", gate=False)
    except Exception:
        pass
    k._journal("task_declined", "task", t["id"],
               after={"text": t["text"][:60], "why": why[:80]})
    return {"id": t["id"], "status": "declined", "reason": why}


def _defer(k, t: dict, why: str) -> dict:
    k.db.execute("UPDATE task SET reason=? WHERE id=?", (why[:160], t["id"]))
    k.db.commit()
    k._journal("task_deferred", "task", t["id"],
               after={"text": t["text"][:60], "why": why[:80]})
    return {"id": t["id"], "status": "deferred", "reason": why}


def consider(k, limit: int = 1) -> list[dict]:
    """每拍看一眼待定任务：接、拖、或拒。一次最多处理 limit 条。"""
    out = []
    for t in pending(k)[:max(1, limit)]:
        score, dom = _feasible(k, t["text"])
        if score < MIN_FEASIBLE:
            out.append(_decline(k, t, f"我不会（{dom}）"))
            continue
        if _open_load(k) >= LOAD_LIMIT:
            out.append(_defer(k, t, f"手上还有 {_open_load(k)} 件事没做完"))
            continue
        if score >= ACCEPT_AT:
            out.append(_accept(k, t, dom))
        else:
            out.append(_defer(k, t, f"能做，但没把握（{dom}）"))
    return out


def decide(k, tid: int) -> dict | None:
    """就这一条当场裁决（派活后立刻给回话，不用等下一拍）。"""
    ensure(k)
    row = k.db.execute("SELECT * FROM task WHERE id=? AND status='pending'",
                       (int(tid),)).fetchone()
    if not row:
        return None
    t = dict(row)
    score, dom = _feasible(k, t["text"])
    if score < MIN_FEASIBLE:
        # 不会就是不会：如实说（陈述事实），**不**脚本化"请教"——
        # 要不要开口问，得由他自己的主动性长出来，不是这里的一条规则。
        return _decline(k, t, f"我不会（{dom}）")
    if _open_load(k) > LOAD_LIMIT:
        return _defer(k, t, f"手上还有 {_open_load(k) - 1} 件事没做完")
    if score >= ACCEPT_AT:
        return _accept(k, t, dom)
    return _defer(k, t, f"能做，但没把握（{dom}）")


def stats(k) -> dict:
    ensure(k)
    got = {r["status"]: r["n"] for r in k.db.execute(
        "SELECT status, count(*) AS n FROM task GROUP BY status")}
    return {"by_status": got, "pending": got.get("pending", 0),
            "accepted": got.get("accepted", 0)}
