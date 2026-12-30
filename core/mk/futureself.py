"""未来自我（futureself）——"你的梦想是什么 / 你想要什么"。

零 LLM：愿望不是写死的台词（不写"赚钱/买房/变强"），是从他自己的证据
按优先级拼出来的：
  1) 约定记忆：来历里那句"赚到了可以向他提要求"——这是世界给的约定，
     但也只是**一条记忆**，不是代码开关；没有它就不说"提要求"。
  2) 未结 intent：他答应过自己的事（事务性的"想要"）。
  3) 谋生节点：已经把某件事做成身份，就想把它做下去。
  4) 最正面、最扎实的情绪概念：想把它弄明白。
  5) visibility 分布（A6）：留下什么、给谁看——只报证据与倾向，
     不替他做公开决定（隐私边界）。
一条证据都没有 → "还没想好"（诚实门：没攒够"想要"就不假装有）。
"""
from __future__ import annotations

MAX_WISHES = 3


def _wish_agreement(k) -> dict | None:
    """① 约定记忆：来源必须是 raw 里那句"可以向他提要求"（可反查）。"""
    try:
        row = k.db.execute(
            "SELECT id FROM raw WHERE deleted_at IS NULL "
            "AND body LIKE '%提要求%' ORDER BY rowid DESC LIMIT 1").fetchone()
    except Exception:
        return None
    if not row:
        return None
    return {"text": "我想攒够，向主人提一个真正的要求",
            "basis": [{"id": row["id"]}], "kind": "futureself_wish"}


def _wish_intents(k) -> list[dict]:
    """② 未结 intent：他给自己留的、还没了结的事。"""
    try:
        rows = [dict(r) for r in k.db.execute(
            "SELECT id, what FROM intent WHERE done_at IS NULL "
            "AND cancelled_at IS NULL ORDER BY due_at LIMIT 2")]
    except Exception:
        return []
    out = []
    for r in rows:
        what = str(r.get("what") or "").strip()
        if not what:
            continue
        out.append({"text": f"我答应过自己的：{what[:30]}",
                    "basis": [{"id": str(r["id"])}], "kind": "futureself_wish"})
    return out


def _wish_livelihood(k) -> dict | None:
    """③ 谋生：有证据撑起来的身份 → 想把它继续下去。"""
    try:
        from . import self_model
        liv = self_model.livelihood(k)
    except Exception:
        return None
    if not liv:
        return None
    return {"text": "我想把这件事做下去，别把它做丢",
            "basis": liv.get("basis") or [], "kind": "futureself_wish"}


def _wish_concept(k) -> dict | None:
    """④ 最低唤醒、支撑够多、最可信的那条概念 → 想弄明白它。"""
    try:
        from . import world
        wid = world.current_id(k)
    except Exception:
        return None
    try:
        row = k.db.execute(
            "SELECT key FROM concept WHERE world_id=? AND affect IS NOT NULL "
            "AND affect <= 0.2 AND support_n >= 3 "
            "ORDER BY confidence DESC LIMIT 1", (wid,)).fetchone()
    except Exception:
        return None
    if not row:
        return None
    return {"text": f"我想弄明白「{row['key']}」",
            "basis": [{"id": f"concept:{row['key']}"}], "kind": "futureself_wish"}


def _wish_visibility(k) -> dict | None:
    """⑤ 留下什么（A6，2026-11-29）：visibility 分布作为一条证据。

    "留下什么"不该只在封存那天才想起来——平时标注的 private/legacy/
    engraved 分布就是他每天都在做的选择，futureself 把它如实报出来。
    隐私边界：**只呈现证据与倾向，不替他做公开决定**——话说到
    "想自己慢慢定"为止，不推荐谁该看什么。
    """
    try:
        rows = k.db.execute(
            "SELECT visibility, count(*) AS n FROM raw "
            "WHERE deleted_at IS NULL GROUP BY visibility").fetchall()
    except Exception:
        return None
    dist = {r["visibility"]: int(r["n"]) for r in rows}
    total = sum(dist.values())
    if total <= 0:
        return None
    eng = dist.get("engraved", 0)
    leg = dist.get("legacy", 0)
    try:
        one = k.db.execute(
            "SELECT id FROM raw WHERE deleted_at IS NULL "
            "AND visibility IN ('engraved','legacy') "
            "ORDER BY captured_at DESC LIMIT 1").fetchone()
    except Exception:
        one = None
    basis = [{"id": one["id"]}] if one else []
    if eng + leg > 0:
        text = (f"我留下的东西里，{eng + leg} 条标了可以给别人看"
                f"（篆刻 {eng} 条、传承 {leg} 条，其余 {dist.get('private', 0)} 条只给自己）"
                "——给谁看、留多少，这件事我想自己慢慢定。")
    else:
        text = ("我留下的东西现在全都只给自己看——哪天想给外人看几条，"
                "那也得我自己定。")
    return {"text": text, "basis": basis, "kind": "futureself_visibility"}


def wishes(k) -> list[dict]:
    """按优先级拼愿望，最多 3 条；每条都带 basis，空列表也是诚实答案。"""
    out: list[dict] = []
    for pick in (_wish_agreement(k), _wish_intents(k),
                 _wish_livelihood(k), _wish_concept(k),
                 _wish_visibility(k)):
        if not pick:
            continue
        for w in (pick if isinstance(pick, list) else [pick]):
            if len(out) >= MAX_WISHES:
                break
            out.append(w)
        if len(out) >= MAX_WISHES:
            break
    return out[:MAX_WISHES]


def answer(k) -> dict:
    ws = wishes(k)
    if not ws:
        return {"reply": "还没想好——我还没攒够自己的「想要」。",
                "basis": [], "kind": "futureself_empty"}
    reply = "；".join(w["text"] for w in ws) + "。"
    basis = [b for w in ws for b in (w.get("basis") or [])]
    return {"reply": reply, "basis": basis, "kind": "futureself"}
