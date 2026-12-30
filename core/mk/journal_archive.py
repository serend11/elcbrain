"""journal 夜间归档（D4，2026-11-28）——账本分段锚点，链不断。

问题：G6 实测账本 22 MB/天，journal 主表无界增长；但它是审计链的载体，
不能简单删旧行。

依据：Merkle 链式审计（本项目 journal 已有 prev_hash/hash 链，见
kernel._journal）。归档原则：**不改写历史，只搬冷段**——
  · N 天前的行整段搬进 journal_arc_YYYYMM（列与主表一致，逐字搬）；
  · chain_anchor 记段首 prev_hash、段尾 hash、行数（Merkle 锚点）；
  · 主表剩下的第一行 prev_hash 应等于锚点的 tail_hash（跨表连续）；
  · verify() 只做这一条链接检查 + 行数对账，不做全链重算（全链在
    `mk chain` 的职责里）。

开关 `archive.journal.on` 默认 0：关闭时一行不动（逐位同旧）。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from .util import now, sha16

KEEP_DAYS = 30
BATCH = 2000


def on(k) -> bool:
    """账本夜间归档（D4，2026-11-29 转正：archive.journal.on 已删）"""
    return True


def _arc_table(month: str) -> str:
    return f"journal_arc_{month}"


def archive_old(k, days: int = KEEP_DAYS, batch: int = BATCH) -> dict:
    """把 N 天前的 journal 行搬进月度归档表。返回移动行数与锚点。"""
    if not on(k):
        return {"skipped": "archive.journal.on=off"}
    cutoff = (datetime.now(timezone.utc)
              - timedelta(days=max(1, int(days)))).isoformat(timespec="seconds")
    try:
        rows = [dict(r) for r in k.db.execute(
            "SELECT * FROM journal WHERE at < ? ORDER BY id ASC LIMIT ?",
            (cutoff, int(batch)))]
    except Exception as e:                                  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:100]}
    if not rows:
        return {"moved": 0, "cutoff": cutoff}
    month = str(rows[0].get("at") or "")[:7].replace("-", "") or "unknown"
    arc = _arc_table(month)
    cols = list(rows[0].keys())
    try:
        k.db.execute(
            f"CREATE TABLE IF NOT EXISTS {arc} AS "
            f"SELECT * FROM journal WHERE 0")
        ph = ",".join("?" for _ in cols)
        collist = ",".join(cols)
        moved = 0
        for r in rows:
            k.db.execute(
                f"INSERT OR IGNORE INTO {arc}({collist}) VALUES({ph})",
                tuple(r[c] for c in cols))
            moved += 1
        ids = [r["id"] for r in rows]
        ph2 = ",".join("?" for _ in ids)
        k.db.execute(f"DELETE FROM journal WHERE id IN ({ph2})", tuple(ids))
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("journal_archive_err", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:100]})
        except Exception:
            pass
        return {"error": f"{type(e).__name__}: {e}"[:100]}
    # 锚点：段首 prev / 段尾 hash / 行数
    head_prev = str(rows[0].get("prev_hash") or "")
    tail_hash = str(rows[-1].get("hash") or "")
    aid = sha16(f"arc|{arc}|{rows[0]['id']}|{rows[-1]['id']}")
    try:
        k.db.execute(
            "INSERT OR REPLACE INTO chain_anchor"
            "(id, table_name, first_id, last_id, n, head_prev_hash, tail_hash, at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (aid, arc, int(rows[0]["id"]), int(rows[-1]["id"]), len(rows),
             head_prev, tail_hash, now()))
    except Exception as e:                                  # noqa: BLE001
        return {"moved": moved, "table": arc,
                "anchor_error": f"{type(e).__name__}: {e}"[:100]}
    try:
        k._journal("journal_archive", "kv", None,
                   after={"table": arc, "moved": moved,
                          "first": int(rows[0]["id"]),
                          "last": int(rows[-1]["id"])})
    except Exception:
        pass
    return {"moved": moved, "table": arc, "anchor": aid,
            "first_id": int(rows[0]["id"]), "last_id": int(rows[-1]["id"])}


def verify(k) -> dict:
    """校验跨表连续：主表剩余第一行的 prev_hash == 锚点 tail_hash。

    没有锚点 → ok=True、checked=0（还没归档过，不算错）。
    """
    out = {"ok": True, "checked": 0, "broken": []}
    try:
        anchors = [dict(r) for r in k.db.execute(
            "SELECT * FROM chain_anchor ORDER BY last_id ASC")]
    except Exception:
        return {"ok": True, "checked": 0, "broken": [], "note": "无锚点表"}
    for a in anchors:
        out["checked"] += 1
        try:
            nxt = k.db.execute(
                "SELECT id, prev_hash FROM journal WHERE id > ? "
                "ORDER BY id ASC LIMIT 1", (int(a["last_id"]),)).fetchone()
            arc_n = k.db.execute(
                f"SELECT count(*) FROM {a['table_name']} "
                f"WHERE id BETWEEN ? AND ?",
                (int(a["first_id"]), int(a["last_id"]))).fetchone()[0]
        except Exception as e:                              # noqa: BLE001
            out["ok"] = False
            out["broken"].append({"anchor": a["id"],
                                  "error": f"{type(e).__name__}: {e}"[:80]})
            continue
        if arc_n != int(a["n"]):
            out["ok"] = False
            out["broken"].append({"anchor": a["id"], "why": "归档行数不符",
                                  "expect": int(a["n"]), "got": int(arc_n)})
        if nxt is not None:
            nxt_prev = str(nxt["prev_hash"] or "")
            if nxt_prev and str(a["tail_hash"] or "") and nxt_prev != a["tail_hash"]:
                out["ok"] = False
                out["broken"].append({"anchor": a["id"], "why": "跨表链接断开",
                                      "next_id": int(nxt["id"])})
    return out
