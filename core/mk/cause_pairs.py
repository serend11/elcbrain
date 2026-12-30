"""因果对抽取（A2，2026-11-28）——把「为什么」答到文内的因果句，而不是相邻句。

## 问题（审查 §9.1 A2）

阅读理解实测：问「作者为什么不熬夜」，他答了**相邻句**。原因不在某一句话
里，而在两句话的**关系**里（「我总熬夜」→「心脏开始报警」）。旧通路只找
单句里带「因为/所以」的记忆，跨句的因果结构看不见。

## 依据

- Hobbs 1990：篇章因果最常见的显式标记就是连接词——它是「关系」的锚，
  不是「内容」的一部分。
- Mann & Thompson 1988（RST）：Evidence/Result/Contrast 三种关系由连接词
  承担，且只作用在相邻单元上（篇章结构，不跨段猜）。
- 本模块只做**显式标记**的相邻句对（conf 0.8）；转折（conf 0.5）只存
  不答——统计式因果（Granger/共现）不在这里冒充因果。

## 存储

表 `causal_edge(id, src_id, dst_id, marker, kind, confidence, at)`：
src=原因句（或前提句），dst=结果句（或转折后的现状）。UNIQUE 幂等。
全部可从 raw 重建（删表不丢原文），删记忆级联清理由调用方/维护兜底。

## 开关

`cause.on` 默认 0：关闭时 ingest 不抽、回答不改（逐位同旧）。

## 用法

- `mine_book(k, title, sents)`：入库后抽相邻句对（只认同一本书的句子）。
- `answer(k, text)`：问句 → 先找最相关的一句，再沿边取「另一半」原句。
  找不到边就返回 None（调用方退回旧通路，不编）。
"""
from __future__ import annotations

import json
import re

from .util import now, sha16

# 显式因果标记（dst 句里有 → src 是原因；dst 句以「因为/由于」开头 → 方向反过来）
_CAUSE_MARKS = ("所以", "因此", "于是", "导致", "结果", "害得", "以至于", "才")
_CAUSE_LEAD = ("因为", "由于", "要不是", "幸亏")
# 转折标记：只存不答（conf 0.5）
_CONTRAST_MARKS = ("但是", "可是", "然而", "却", "不过")

# 问句里不当线索的词（与 voice 的因果分支同一口径）
_STOP = ("为什么", "为啥", "什么", "怎么", "怎样", "总是", "老是", "经常",
         "一直", "这个", "那个", "作者", "我们", "你们", "他们", "自己",
         "你为", "么总", "么这", "么你", "是不是", "到底")

CONF_CAUSE = 0.8
CONF_CONTRAST = 0.5
MIN_TERM_HITS = 3          # 与旧通路一致：1 个双字内容词命中 = 3 分


def on(k) -> bool:
    """跨句因果（2026-11-29 转正：cause.on 已删，线上=1）。"""
    return True


def _marker_of(sent: str) -> tuple[str, str] | None:
    """这一句带什么标记 → ("cause"|"contrast", marker)。"""
    s = (sent or "").strip()
    for m in _CAUSE_LEAD:
        if s.startswith(m):
            return ("cause", m)
    for m in _CAUSE_MARKS:
        if m in s:
            return ("cause", m)
    for m in _CONTRAST_MARKS:
        if m in s:
            return ("contrast", m)
    return None


def _edge_id(src_id: str, dst_id: str, marker: str) -> str:
    return sha16(f"ce|{src_id}|{dst_id}|{marker}")


def _insert(k, src_id: str, dst_id: str, marker: str, kind: str,
            conf: float) -> bool:
    """写一条边（幂等）。返回是否新增。"""
    try:
        cur = k.db.execute(
            "INSERT OR IGNORE INTO causal_edge"
            "(id, src_id, dst_id, marker, kind, confidence, at) "
            "VALUES(?,?,?,?,?,?,?)",
            (_edge_id(src_id, dst_id, marker), src_id, dst_id, marker,
             kind, conf, now()))
        return bool(cur.rowcount)
    except Exception:
        return False


def mine_book(k, title: str, sents: list[str]) -> dict:
    """入库后抽相邻句对的因果/转折边。返回 {"pairs", "cause", "contrast"}。

    句子 → raw id 用「《书名》句」精确反查（encode 去重时 id 稳定，
    不以 ingest 返回列表的下标为准——那个列表可能少项）。
    """
    out = {"pairs": 0, "cause": 0, "contrast": 0}
    if not title or not sents:
        return out
    ids: list[str | None] = []
    for s in sents:
        body = f"《{title}》{s}"
        try:
            row = k.db.execute(
                "SELECT id FROM raw WHERE body=? AND deleted_at IS NULL",
                (body,)).fetchone()
            ids.append(row["id"] if row else None)
        except Exception:
            ids.append(None)
    for i in range(len(sents) - 1):
        a, b = ids[i], ids[i + 1]
        if not a or not b:
            continue
        got = _marker_of(sents[i + 1])
        if got:
            kind, marker = got
            if kind == "cause":
                # dst 以「因为」开头 → 原因在后句：边方向反过来
                if any(sents[i + 1].strip().startswith(m) for m in _CAUSE_LEAD):
                    added = _insert(k, b, a, marker, "cause", CONF_CAUSE)
                else:
                    added = _insert(k, a, b, marker, "cause", CONF_CAUSE)
                out["cause"] += 1 if added else 0
            else:
                added = _insert(k, a, b, marker, "contrast", CONF_CONTRAST)
                out["contrast"] += 1 if added else 0
            out["pairs"] += 1 if added else 0
            continue
        # 前句自己带「因为」也能和后句连（后句是结果）
        got2 = _marker_of(sents[i])
        if got2 and got2[0] == "cause" and any(
                sents[i].strip().startswith(m) for m in _CAUSE_LEAD):
            added = _insert(k, a, b, got2[1], "cause", CONF_CAUSE)
            out["pairs"] += 1 if added else 0
            out["cause"] += 1 if added else 0
    try:
        k._journal("cause_mine", "kv", None,
                   after={"book": title[:20], **out})
    except Exception:
        pass
    return out


def _terms(text: str) -> list[str]:
    """问句 → 双字内容词（与 voice 因果分支同口径，不引入新词表）。"""
    toks = []
    for t in re.findall(r"[\u4e00-\u9fff]{2}", text or ""):
        if t in _STOP or any(s in t for s in ("为什", "为啥")):
            continue
        if t not in toks:
            toks.append(t)
    return toks


def _score(body: str, terms: list[str]) -> int:
    # 书名前缀（《随笔-熬夜》）不参与打分——否则「熬夜」会命中所有书句，
    # 因果对就退化成"每句都相关"（2026-11-28 实测踩过）。
    b = re.sub(r"^《[^》]{1,40}》", "", body or "")
    return sum(3 for t in terms if t in b)


def answer(k, text: str) -> dict | None:
    """问句 → 沿因果边取「另一半」原句。找不到就 None（调用方退回旧路）。

    返回 {"reply", "basis", "kind": "cause"}。

    选句规则：按词面分降序取候选（最多 8 句），**逐句找边**——第一句
    有边的才答。读后感/摘要这类派生行（「读完《…》：主要讲…」）不是
    原文句，排除在候选外（它们没有边，也污染打分）。
    """
    terms = _terms(text)
    if not terms:
        return None
    try:
        rows = k.db.execute(
            "SELECT id, body FROM raw WHERE deleted_at IS NULL "
            "AND body NOT LIKE '%?%' AND body NOT LIKE '%？%' "
            "AND body NOT LIKE '读完《%' "
            "ORDER BY id DESC LIMIT 400").fetchall()
    except Exception:
        return None
    cands = []
    for r in rows:
        s = _score(r["body"], terms)
        if s >= MIN_TERM_HITS:
            cands.append((s, r))
    if not cands:
        return None
    cands.sort(key=lambda x: -x[0])
    for s, r in cands[:8]:
        rid = r["id"]
        edge = None
        try:
            edge = k.db.execute(
                "SELECT * FROM causal_edge WHERE (src_id=? OR dst_id=?) "
                "ORDER BY CASE kind WHEN 'cause' THEN 0 ELSE 1 END, "
                "confidence DESC LIMIT 1", (rid, rid)).fetchone()
        except Exception:
            return None
        if not edge:
            continue
        other_id = edge["dst_id"] if edge["src_id"] == rid else edge["src_id"]
        try:
            other = k.db.execute(
                "SELECT id, body FROM raw WHERE id=?", (other_id,)).fetchone()
        except Exception:
            return None
        if not other:
            continue
        b0 = (r["body"] or "").strip()
        b1 = (other["body"] or "").strip()
        if edge["kind"] == "cause":
            tail = "前一句是原因，后一句是它带来的结果——书里是这么连着的。"
        else:
            tail = ("这两句是转折着说的——没有前者，就没有后面这句「"
                    + (edge["marker"] or "但是") + "」。")
        return {
            "reply": (f"书里这两句是连着的：「{_short(b0)}」「{_short(b1)}」"
                      f"——{tail}依据是这两条原文，不是我现编的。"),
            "basis": [{"id": r["id"]}, {"id": other["id"]}],
            "kind": "cause",
        }
    return None


def _short(body: str, limit: int = 52) -> str:
    import re as _re
    b = _re.sub(r"\s+", " ", (body or "").strip())
    return b if len(b) <= limit else b[:limit] + "…"


def edges(k, limit: int = 50) -> list[dict]:
    """观测用：最近的边（面板/体检可查）。"""
    try:
        return [dict(r) for r in k.db.execute(
            "SELECT id, src_id, dst_id, marker, kind, confidence, at "
            "FROM causal_edge ORDER BY id DESC LIMIT ?", (int(limit),))]
    except Exception:
        return []
