"""看法（opinion）——"你对 X 有什么看法"。

零 LLM：立场不是一个写死的态度，而是**他自己留下的判断**（judge）和
**他自己归纳出的概念**（concept）合出来的。为什要这么绕：
  · 直接说"我觉得 X 很好"就是替人编态度；
  · 有 judge 才有正负号（agree=+，disagree=−，unsure=0），
    没有判断就说"说不上好坏"，不许拿概念的热度冒充好感。
诚实门：相关记忆 < 3 条 → None（上层退到诚实拒答；一条记忆不算"有看法"）。
"""
from __future__ import annotations

import re

from . import concept

MIN_EVIDENCE = 3          # 少于 3 条相关记忆 → 不表态
NEUTRAL = 0.15            # |stance| 低于它 → 说不上好坏
MAX_BASIS = 5             # 最多给 5 条反查

# 判断色：正负号来自 judge，pin 只是"钉住了"，给个弱正值。
_STANCE = {"agree": 1.0, "disagree": -1.0, "unsure": 0.0, "pin": 0.6}

# 三种问法都要能抽出 X（2-12 字；排除标点，避免把整句吞进去）。
_ASK = (
    re.compile(r"对\s*[「『\"“]?([^」』\"”，。！？?、\s]{2,12})[」』\"”]?\s*"
               r"(?:有什么看法|有何看法|怎么看|有什么想法|的看法)"),
    re.compile(r"你\s*怎么看\s*[「『\"“]?([^」』\"”，。！？?、\s]{2,12})"),
    re.compile(r"你\s*觉得\s*[「『\"“]?([^」』\"”，。！？?、\s]{2,12})[」』\"”]?\s*"
               r"(?:怎么样|如何|怎样)"),
)
_JUNK = ("这个", "那个", "所谓的", "你们说的", "到底", "一下")


def ask_topic(text) -> str | None:
    """从"对 X 有什么看法 / 你怎么看 X / 你觉得 X 怎么样"里取出 X。"""
    t = (text or "").strip()
    for pat in _ASK:
        m = pat.search(t)
        if not m:
            continue
        topic = m.group(1).strip()
        for junk in _JUNK:
            topic = topic.replace(junk, "")
        topic = topic.strip()
        if 2 <= len(topic) <= 12:
            return topic
    return None


def _detach(k, raw_id: str) -> float:
    """情绪脱钩量（heat.detach）：判断的电荷会随时间变淡，内容不变。"""
    row = k.db.execute("SELECT detach FROM heat WHERE raw_id=?",
                       (raw_id,)).fetchone()
    try:
        return float(row["detach"]) if row and row["detach"] is not None else 0.0
    except (KeyError, TypeError):
        return 0.0


def _judge(k, raw_id: str) -> str | None:
    """这条记忆当前有效的判断（valid_until IS NULL 才是"现在的想法"）。"""
    row = k.db.execute(
        "SELECT stance FROM judge WHERE raw_id=? AND valid_until IS NULL "
        "ORDER BY id DESC LIMIT 1", (raw_id,)).fetchone()
    return row["stance"] if row else None


def answer(k, topic) -> dict | None:
    """对 topic 的看法。没有 ≥3 条证据就 None（不编态度）。"""
    topic = (topic or "").strip()
    if not topic:
        return None

    # 相关记忆：正文提到 topic 的活着条目（含概念成员，去重保序）。
    rows = [dict(r) for r in k.db.execute(
        "SELECT id, body FROM raw WHERE deleted_at IS NULL AND body LIKE ? "
        "ORDER BY rowid DESC LIMIT 60", (f"%{topic}%",))]
    ids = [r["id"] for r in rows]
    c = concept.get(k, topic)
    if c:
        for m in concept.members(k, c["id"]):
            if m["raw_id"] not in ids:
                ids.append(m["raw_id"])
    # 书里读到的句子 ≠ 亲身遇过：要分开算（否则"遇过 42 次"其实是同一本书 42 句）。
    book_n = sum(1 for r in rows if str(r["body"]).startswith("《"))
    n = len(ids)
    n_own = max(0, n - book_n)
    if n < MIN_EVIDENCE:               # 诚实门
        return None

    # 立场 = 相关记忆的判断色 ×(1−脱钩) 的均值；没有判断就是 0（说不上好坏）。
    vals, neg, pos = [], 0, 0
    for rid in ids:
        st = _judge(k, rid)
        if not st:
            continue
        v = _STANCE.get(st, 0.0) * (1.0 - _detach(k, rid))
        vals.append(v)
        if v < 0:
            neg += 1
        elif v > 0:
            pos += 1
    stance = round(sum(vals) / len(vals), 3) if vals else 0.0

    # 把握 = min(0.9, 亲身证据数/8) × 概念置信；只读过书不算把握。
    conf = min(0.9, n_own / 8.0)
    if c:
        conf *= float(c.get("confidence") or 0.0)
    conf = round(min(0.9, conf), 3)

    if abs(stance) < NEUTRAL:
        head = f"对「{topic}」，我说不上好坏——我还在看"
    elif stance > 0:
        head = f"对「{topic}」，我的看法偏正面"
    else:
        head = f"对「{topic}」，我的看法偏负面"

    part = [f"我亲身遇过 {n_own} 次"] if n_own else ["我没亲身遇过"]
    if book_n:
        part.append(f"书里另有 {book_n} 句提到它")
    if neg:
        part.append(f"其中 {neg} 次是负面的")
    elif pos:
        part.append(f"其中 {pos} 次是正面的")
    body = head + "。" + "，".join(part)
    if c:
        co = [r for r in concept.rels(k, c["id"]) if r.get("pred") == "co"]
        if co:
            body += f"；它总和「{co[0]['other']}」一起出现"
    body += f"。把握 {conf:.0%}。"

    return {"reply": body, "basis": [{"id": i} for i in ids[:MAX_BASIS]],
            "kind": "opinion", "stance": stance, "confidence": conf}
