"""
Pollock 式打败链 —— 当两条记忆互相打架时，用"用户最新表态"裁决谁还活着。

不是删除，也不是改 raw（raw 不可变是宪法）。做法只有一个：
把输家那条 judge 行的 valid_until 设成现在 —— 它仍然是历史，只是不再有效。
冲突检测（mind.conflicts）只看 valid_until IS NULL，所以下一次它就消失了。
每一步都留 journal + kv，回放时能还原"谁因为哪条规则赢了谁"。

优先级（可复现，逐条短路）：
  ① at 更晚的一方赢          —— 用户最新的表态压过旧的；
  ② at 相同 → 正文内容词更多的一方赢 —— 更具体的表述信息量更大；
  ③ 仍相同 → raw_id 字典序小的一方赢 —— 纯确定性，不靠数据库返回顺序。
"""
from __future__ import annotations

from .util import now, tokenize


def _content_words(text: str) -> int:
    """内容词数：去重后的多字 token。bigram 下它近似"提到了几个不同的东西"。"""
    return len({t for t in tokenize(text or "") if len(t) > 1})


def _live_judge(k, raw_id: str):
    """一条记忆当前有效的最新 judge 行。没有就返回 None（不猜）。"""
    return k.db.execute(
        "SELECT * FROM judge WHERE raw_id=? AND valid_until IS NULL "
        "ORDER BY at DESC, id DESC LIMIT 1", (raw_id,)).fetchone()


def _raw_body(k, raw_id: str) -> str:
    r = k.db.execute("SELECT body FROM raw WHERE id=?", (raw_id,)).fetchone()
    return r["body"] if r else ""


def _decide(k, a_id: str, b_id: str, ja, jb) -> tuple[str, str, str]:
    """返回 (winner_raw_id, loser_raw_id, rule)。规则见模块 docstring。"""
    if ja["at"] != jb["at"]:
        if ja["at"] > jb["at"]:
            return a_id, b_id, "later_at"
        return b_id, a_id, "later_at"
    na = _content_words(_raw_body(k, a_id))
    nb = _content_words(_raw_body(k, b_id))
    if na != nb:
        if na > nb:
            return a_id, b_id, "more_content"
        return b_id, a_id, "more_content"
    # 完全打平：字典序小者赢。与 conflicts 的返回顺序无关，可复现。
    if a_id < b_id:
        return a_id, b_id, "id_lex"
    return b_id, a_id, "id_lex"


def resolve(k, limit: int = 20, dry_run: bool = False) -> dict:
    """裁决当前冲突对。dry_run 只算不写。

    只动输家**当前有效的那条 judge 行**（valid_until=now()）；不删行、
    不碰 raw、不建表。同一批里一条 judge 行只判一次 —— 它可能同时出现在
    多个冲突对里，重复写只会制造重复 journal。
    """
    pairs = k.conflicts(limit=limit)
    decisions = []
    invalidated: set[int] = set()

    for c in pairs:
        a_id, b_id = c["a_id"], c["b_id"]
        ja, jb = _live_judge(k, a_id), _live_judge(k, b_id)
        if not ja or not jb:
            continue
        winner, loser, rule = _decide(k, a_id, b_id, ja, jb)
        loser_judge = ja if loser == a_id else jb
        if int(loser_judge["id"]) in invalidated:
            continue
        invalidated.add(int(loser_judge["id"]))
        decisions.append({"winner": winner, "loser": loser, "rule": rule,
                          "kind": c["kind"], "winner_judge": int(
                              (jb if winner == b_id else ja)["id"]),
                          "loser_judge": int(loser_judge["id"])})

    if not dry_run:
        at = now()
        for d in decisions:
            k.db.execute(
                "UPDATE judge SET valid_until=? WHERE id=? AND valid_until IS NULL",
                (at, d["loser_judge"]))
            k.kv_set(f"defeat.{d['loser_judge']}", d["winner"])
            k._journal("defeat_chain", "judge", d["loser_judge"],
                       after={"winner": d["winner"], "loser": d["loser"],
                              "rule": d["rule"], "kind": d["kind"],
                              "winner_judge": d["winner_judge"]})

    return {"resolved": len(decisions),
            "remaining": len(k.conflicts(limit=50)),
            "decisions": [{"winner": d["winner"], "loser": d["loser"],
                           "rule": d["rule"], "kind": d["kind"]}
                          for d in decisions]}
