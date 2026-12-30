"""
重构式回忆（阶段 7）—— 每次取用，把索引往 schema 拉一点。

这是整个系统里**唯一会主动制造错误**的机制，所以四条硬约束：
  ① 只改可重建层 `idx_chunk`（text/tsv/vec）。`raw.body` 一个字节不动。
  ② 默认关闭（kv reconstruct.on=0）。手动 `mk reconstruct --id` 或开闸才动。
  ③ 单条累计细节损失封顶 30%；一次丢一句，丢不动就不丢。
  ④ 篆刻（engraved）/传承（legacy）豁免 —— 要交给后代的东西不许"记歪"。

机制（Spens & Burgess 2023 的工程版）：
  schema 能重建的（结构句）留下，schema 重建不了的（细节句）丢掉 ——
  "细节保留率下降、可检索性上升"是同一个硬币的两面。
  每次丢哪句由**结构浓度**决定（不含 fixed 词的句子最该丢），不是随机。

诚实提醒：rebuild（mk rebuild）会从 raw 全量重建索引，重构痕迹随之消失。
这是设计而不是缺陷：重构是"读的方式"，不是"记的内容"。
"""
from __future__ import annotations

import json
import re

from .embed import pack
from .util import now, tokenize

SENT = re.compile(r"(?<=[。！？；])")
CAP = 0.30          # 单条累计细节损失上限


def _best_schema(k, body: str):
    """与正文最贴的 schema：{fixed} 与正文 token 的交集占比最高者。"""
    toks = set(k._content_tokens(body))
    best = None
    for r in k.db.execute("SELECT scope_key, slots, confidence FROM schema_node"):
        try:
            fixed = set(json.loads(r["slots"]).get("fixed") or {})
        except (ValueError, TypeError):
            continue
        if not (fixed & toks):
            continue
        pull = len(fixed & toks) / max(1, len(fixed))
        if best is None or pull > best[3]:
            best = (r["scope_key"], fixed, r["confidence"], pull)
    return best


def gist(k, body: str) -> dict | None:
    """按句保留结构、丢掉一句细节。返回 None = 不适合重构（不动比乱动好）。"""
    sch = _best_schema(k, body)
    if not sch:
        return None                      # 没有结构参照，就没有"往哪拉"
    sents = [s for s in SENT.split(body) if s.strip()]
    if len(sents) < 3:
        return None                      # 两句以下，丢一句必然超 30% 上限
    total = len(tokenize(body))
    if total < 12:
        return None                      # 太短，token 统计没有意义
    fixed = sch[1]

    def density(s: str) -> float:
        ts = set(tokenize(s))
        return len(ts & fixed) / max(1, len(ts))

    # 结构浓度最低且不含 fixed 词的句子 → 细节句
    for i in sorted(range(len(sents)), key=lambda x: (density(sents[x]), x)):
        lost = len(tokenize(sents[i]))
        if len(set(tokenize(sents[i])) & fixed) > 0:
            continue                     # 带结构的句子不丢（哪怕它短）
        if lost / total > CAP:
            continue                     # 一句就超上限，不动
        new = "".join(sents[:i] + sents[i + 1:]).strip()
        return {"text": new, "detail_loss": round(lost / total, 3),
                "dropped": sents[i].strip()[:60],
                "schema": sch[0], "schema_pull": round(sch[3], 3)}
    return None


def used_loss(k, raw_id: str) -> float:
    """这条记忆已经被重构掉多少细节（累计）。"""
    s = k.db.execute(
        "SELECT coalesce(sum(json_extract(delta,'$.detail_loss')),0) "
        "FROM memory_trace WHERE raw_id=?", (raw_id,)).fetchone()[0]
    return round(float(s or 0.0), 3)


def reconstruct(k, raw_id: str, mode: str = "recall", *, force: bool = False) -> dict:
    """对一个 raw_id 做一次重构（丢一句细节，重写索引块）。

    2026-11-29 转正（reconstruct.on 已删）：重构无条件——CAP 上限与
    engraved/legacy 豁免是安全边界，不是开关。
    返回 {"skipped"} 或 {"detail_loss","core_gain","schema_pull","before","after"}。
    """
    row = k.db.execute("SELECT id, body, visibility FROM raw WHERE id=? AND deleted_at IS NULL",
                       (raw_id,)).fetchone()
    if not row:
        raise ValueError(f"没有这条记忆：{raw_id}")
    if row["visibility"] in ("engraved", "legacy"):
        return {"skipped": f"{row['visibility']} 豁免（要传下去的东西不许记歪）"}
    prior = used_loss(k, raw_id)
    if prior >= CAP:
        return {"skipped": f"细节损失已到上限（{prior:.0%} ≥ {CAP:.0%}）"}

    chunks = [dict(r) for r in k.db.execute(
        "SELECT ord, text FROM idx_chunk WHERE raw_id=? ORDER BY ord", (raw_id,))]
    if not chunks:
        return {"skipped": "还没有索引块（先 mk index）"}

    total_tokens = sum(len(tokenize(c["text"])) for c in chunks) or 1
    lost_tokens = 0
    changed = []
    for c in chunks:
        if prior + lost_tokens / total_tokens >= CAP:
            break
        g = gist(k, c["text"])
        if not g:
            continue
        k.db.execute(
            "UPDATE idx_chunk SET text=?, tsv=?, vec=? WHERE raw_id=? AND ord=?",
            (g["text"], " ".join(tokenize(g["text"])), pack(k._embed(g["text"])),
             raw_id, c["ord"]))
        lost_tokens += len(tokenize(c["text"])) - len(tokenize(g["text"]))
        changed.append(g)
    if not changed:
        return {"skipped": "没有可重构的块（单句 / 无结构参照 / 丢一句就超上限）"}

    loss = round(lost_tokens / total_tokens, 3)
    # core_gain = 结构词保留率（结构句从不丢，正常应恒为 1.0；小于 1 说明有问题）
    after_all = "".join(r["text"] for r in k.db.execute(
        "SELECT text FROM idx_chunk WHERE raw_id=? ORDER BY ord", (raw_id,)))
    sch0 = _best_schema(k, row["body"])
    if sch0:
        fixed0 = sch0[1]
        before_fixed = len(fixed0 & set(tokenize(row["body"])))
        after_fixed = len(fixed0 & set(tokenize(after_all)))
        core_gain = round(after_fixed / max(1, before_fixed), 3)
    else:
        core_gain = 0.0
    delta = {"detail_loss": loss, "core_gain": core_gain,
             "schema_pull": changed[0]["schema_pull"]}
    after_text = after_all
    k.db.execute(
        "INSERT INTO memory_trace(raw_id,at,delta,before,after,mode) VALUES(?,?,?,?,?,?)",
        (raw_id, now(), json.dumps(delta, ensure_ascii=False),
         row["body"][:120], after_text[:120], mode))
    k._journal("reconstruct", "idx_chunk", raw_id,
               after={**delta, "dropped": changed[0]["dropped"][:40]})
    return {"raw_id": raw_id, "mode": mode, **delta,
            "before": row["body"][:60], "after": after_text[:60],
            "dropped": changed[0]["dropped"]}


def due(k, uses: int = 5, limit: int = 10) -> list[dict]:
    """该重构的：被取用 ≥uses 次、非篆刻/传承、还没到损失上限。"""
    out = []
    for r in k.db.execute(
            "SELECT r.id, r.body, r.visibility, coalesce(h.access_count,0) ac "
            "FROM raw r JOIN heat h ON h.raw_id=r.id "
            "WHERE r.deleted_at IS NULL AND r.valid_until IS NULL "
            "AND h.access_count >= ? AND r.visibility NOT IN ('engraved','legacy') "
            "ORDER BY h.access_count DESC LIMIT ?", (uses, max(limit * 3, 10))):
        if used_loss(k, r["id"]) < CAP:
            out.append(dict(r))
        if len(out) >= limit:
            break
    return out


def traces(k, raw_id: str | None = None, limit: int = 20) -> list[dict]:
    if raw_id:
        rows = k.db.execute(
            "SELECT * FROM memory_trace WHERE raw_id=? ORDER BY id DESC LIMIT ?",
            (raw_id, limit))
    else:
        rows = k.db.execute(
            "SELECT * FROM memory_trace ORDER BY id DESC LIMIT ?", (limit,))
    return [dict(r) for r in rows]
