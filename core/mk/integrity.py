"""
完整性 —— 哈希链与内容校验。

为什么需要它：
  `journal` 原本只是一张普通表。任何拿到 .db 文件的人（包括未来的你）
  用一条 UPDATE 就能改写审计记录，而系统不会有任何反应 ——
  这一点是实测过的：改掉第一条审计内容，`mk verify` 照常回答"一致"。

  于是"不可篡改"只是**应用层的自觉**，不是**可验证的事实**。

这里做两件事，都不改变可读性，也不引入依赖：

  ① 哈希链：每条审计记录带 prev_hash，任何一条被改动，后面的全部对不上。
     链本身还顺手补了一个缺口 —— prev_hash 天然是"先后顺序"，
     这正是 CA3 序列记忆缺的那半边。

  ② 内容校验：每一条 raw 的 sha 与 sha256(body) 必须相符。
     这一条**不需要链**，所以它对历史数据同样有效：
     哪怕链是后来才建的，改过的正文一样会被抓出来。

两个检查故意分开，因为它们防的是不同的攻击：
    链  → 有人删/改了审计记录（掩盖痕迹）
    sha → 有人改了正文但没更新指纹（改内容）

它不做什么：
  · 不防"同时改正文和 sha"——那需要外部锚定（把根哈希抄到库外）。
    这正是 `mk chain --anchor` 的用途：把根哈希写到一个独立文件里，
    或者打印出来抄在纸上。锚定之后，改库就必须连外部记录一起改。
  · 不加密。保密是另一个问题，见 crypto.py。
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

GENESIS = "0" * 64


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def entry_hash(prev: str, at: str, op: str, tbl: str, row_id,
               before, after, actor: str) -> str:
    """一条审计记录的哈希。

    必须**确定性**：同样的字段永远算出同样的值，否则链自己会断。
    所以用紧凑分隔符 + 固定字段顺序，不用 sort_keys（顺序由调用方固定）。
    """
    payload = json.dumps([prev, at, op, tbl, row_id, before, after, actor],
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def body_hash(body: str) -> str:
    return hashlib.sha256((body or "").encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- 链校验
def verify_chain(k) -> dict:
    """从头重算整条链。返回断开的位置，而不是只给一个布尔值 ——
    "第几条断了"才是能拿去排查的信息。"""
    if hasattr(k, "flush"):
        k.flush()
    rows = k.db.execute(
        "SELECT id,at,op,tbl,row_id,before,after,actor,prev_hash,hash "
        "FROM journal ORDER BY id").fetchall()
    if not rows:
        return {"ok": True, "count": 0, "root": GENESIS, "broken_at": None,
                "reason": "空链"}

    prev = GENESIS
    for i, r in enumerate(rows, 1):
        if (r["prev_hash"] or "") != prev:
            return {"ok": False, "count": len(rows), "root": prev,
                    "broken_at": r["id"],
                    "reason": f"第 {i} 条（id={r['id']}）的 prev_hash 与上一条不符"}
        calc = entry_hash(prev, r["at"], r["op"], r["tbl"], r["row_id"],
                          r["before"], r["after"], r["actor"])
        if calc != r["hash"]:
            return {"ok": False, "count": len(rows), "root": prev,
                    "broken_at": r["id"],
                    "reason": f"第 {i} 条（id={r['id']}）的内容与哈希不符 —— 记录被改过"}
        prev = calc

    return {"ok": True, "count": len(rows), "root": prev, "broken_at": None,
            "reason": "完整"}


def verify_bodies(k, limit: int = 0) -> dict:
    """正文与指纹是否相符。独立于链，所以对历史数据也有效。"""
    bad = []
    q = "SELECT id, body, sha FROM raw"
    if limit:
        q += f" LIMIT {int(limit)}"
    for r in k.db.execute(q):
        if body_hash(r["body"]) != r["sha"]:
            bad.append(r["id"])
            if len(bad) >= 20:
                break
    total = k.db.execute("SELECT count(*) FROM raw").fetchone()[0]
    return {"ok": not bad, "checked": total, "bad": bad}


def verify_all(k) -> dict:
    chain = verify_chain(k)
    bodies = verify_bodies(k)
    return {"ok": chain["ok"] and bodies["ok"], "chain": chain, "bodies": bodies}


# ---------------------------------------------------------------- 锚定
def anchor(k, path: str, note: str = "") -> dict:
    """把当前根哈希追加到库外的一个文件。

    为什么这一步不能省：链在库里面，改库的人可以连链一起重算。
    只有当根哈希**在库外面也有一份**时，"没被改过"才是一个对外成立的断言。

    这个文件是只追加的，一行一个快照。可以放到网盘、git、打印、发给朋友。
    """
    v = verify_chain(k)
    line = json.dumps({"at": _now(), "count": v["count"], "root": v["root"],
                       "ok": v["ok"], "note": note}, ensure_ascii=False)
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return {"path": path, "created": new, "count": v["count"],
            "root": v["root"], "ok": v["ok"], "record": line}


def verify_anchor(k, path: str) -> dict:
    """对照锚定文件：当前链是否仍然包含锚定过的那一段。

    只要求"锚定时的那条哈希仍在链上"（count 之前的记录没被换掉），
    不要求根哈希相同 —— 之后当然会继续追加新记录。
    """
    if hasattr(k, "flush"):
        k.flush()
    if not os.path.exists(path):
        return {"ok": False, "reason": f"锚定文件不存在：{path}"}
    snaps = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                snaps.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not snaps:
        return {"ok": False, "reason": "锚定文件是空的"}

    rows = k.db.execute(
        "SELECT id,at,op,tbl,row_id,before,after,actor FROM journal ORDER BY id").fetchall()
    # 从内容**重算**整条链，不读库里存的 hash ——
    # 改库的人不会顺手把后面每条重算一遍，所以只有重算才能抓住他。
    computed = []
    prev = GENESIS
    for r in rows:
        prev = entry_hash(prev, r["at"], r["op"], r["tbl"], r["row_id"],
                          r["before"], r["after"], r["actor"])
        computed.append(prev)

    bad = []
    for s in snaps:
        n, root = s.get("count"), s.get("root")
        if not n or root == GENESIS:
            continue
        if len(computed) < n:
            bad.append(f"锚定 {n} 条，但库里只剩 {len(computed)} 条 —— 记录被删了")
        elif computed[n - 1] != root:
            bad.append(f"锚定 {n} 条的根哈希对不上 —— 那一段被改过或替换了")
    return {"ok": not bad, "snapshots": len(snaps), "reason":
            "；".join(bad) if bad else f"{len(snaps)} 个锚定点全部吻合"}
