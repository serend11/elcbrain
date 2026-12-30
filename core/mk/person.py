"""
他人模型（阶段 12 / G5）—— 不是"关于他的事实"，是"他会怎么反应"的预测器。

三类输入，全部来自已有数据：
  在意  你对他相关的事点过 agree/pin → 这类话题可以提
  忌讳  你点过 disagree → 这类话题别提
  答应过 intent 表里跟他有关、还没做的事

confidence = f(支撑条目数) × 时间折扣。**会过时**是刻意的：
三个月前的判断不该和昨天的一样可信（对接方案 G5 的原始要求）。

不做：性格分析、情绪识别、人格打分。只回答"这个话题该不该跟他提"。
"""
from __future__ import annotations

import json
from collections import Counter

from .util import _dt, now, mentions, tokenize

HALF_LIFE_DAYS = 60      # confidence 的时间半衰
DECAY_FLOOR = 0.35       # 折扣下限：再久也不至于完全不可用


def _scan(k, name: str, limit: int = 500) -> list[dict]:
    """最近提到这个人的条目 + 其判断立场（没有判断的按 0 处理）。"""
    out = []
    for r in k.db.execute(
            "SELECT r.id, r.body FROM raw r WHERE r.deleted_at IS NULL "
            "ORDER BY r.captured_at DESC LIMIT ?", (limit,)):
        m = mentions(r["body"] or "")
        # 称谓可能不是姓氏类（如「老师」）——原文里出现了这个名字也算提到他，
        # 否则教师纠正永远进不了 person_model（based_on 恒 0）。
        if name not in (m["names"] + m["honorifics"]) and name not in (r["body"] or ""):
            continue
        j = k.db.execute(
            "SELECT stance FROM judge WHERE raw_id=? AND valid_until IS NULL "
            "ORDER BY at DESC LIMIT 1", (r["id"],)).fetchone()
        out.append({"id": r["id"], "body": r["body"],
                    "stance": j["stance"] if j else None})
    return out


def build(k, name: str) -> dict:
    """从他的条目里聚合 traits。没有判断的条目不进任何一栏（不猜）。"""
    name = (name or "").strip()
    if not name:
        raise ValueError("name 不能为空")
    rows = _scan(k, name)
    care, taboo = Counter(), Counter()
    for r in rows:
        if r["stance"] in ("agree", "pin"):
            care.update(k._content_tokens(r["body"]))
        elif r["stance"] == "disagree":
            taboo.update(k._content_tokens(r["body"]))
    # 姓名本身不是话题；保留计数（多数票比"出现过"更抗噪）
    drop = set(tokenize(name)) | {name}
    care = {t: n for t, n in care.most_common(40) if t not in drop and len(t) > 1}
    taboo = {t: n for t, n in taboo.most_common(40) if t not in drop and len(t) > 1}

    promised = []
    for r in k.db.execute(
            "SELECT what FROM intent WHERE done_at IS NULL AND cancelled_at IS NULL"):
        if name in (r["what"] or ""):
            promised.append(r["what"][:40])

    based = len([r for r in rows if r["stance"]])
    conf = round(min(0.95, 0.25 + 0.12 * based), 3) if based else 0.0
    traits = {"在意": care, "忌讳": taboo, "答应过": promised}
    k.db.execute(
        "INSERT INTO person_model(name,traits,confidence,based_on,updated_at) "
        "VALUES(?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET traits=?,confidence=?,"
        "based_on=?,updated_at=?",
        (name, json.dumps(traits, ensure_ascii=False), conf, based, now(),
         json.dumps(traits, ensure_ascii=False), conf, based, now()))
    k._journal("person_build", "person_model", name,
               after={"based_on": based, "confidence": conf,
                      "care": len(care), "taboo": len(taboo)})
    return {"name": name, "traits": traits, "confidence": conf, "based_on": based}


def get(k, name: str) -> dict | None:
    """读模型并做时间折扣（不写库）。"""
    r = k.db.execute("SELECT * FROM person_model WHERE name=?", (name,)).fetchone()
    if not r:
        return None
    d = _dt(r["updated_at"])
    days = max(0.0, ((_dt(now()) - d).total_seconds() / 86400.0)) if d else 999.0
    decay = max(DECAY_FLOOR, 0.5 ** (days / HALF_LIFE_DAYS))
    return {"name": r["name"], "traits": json.loads(r["traits"]),
            "confidence": round(float(r["confidence"]) * decay, 3),
            "confidence_raw": float(r["confidence"]),
            "based_on": r["based_on"], "updated_at": r["updated_at"],
            "age_days": round(days, 1)}


def advise(k, name: str, topic: str) -> dict:
    """该不该跟他提这个话题。命中忌讳 → 别提；命中在意 → 可以提；否则看情况。"""
    m = get(k, name)
    toks = set(k._content_tokens(topic or ""))
    if not m:
        return {"name": name, "verdict": "没把握", "confidence": 0.0,
                "why": "还没有他的模型（先 mk person --build）"}
    taboo = {t: n for t, n in (m["traits"].get("忌讳") or {}).items() if t in toks}
    care = {t: n for t, n in (m["traits"].get("在意") or {}).items() if t in toks}
    tw, cw = sum(taboo.values()), sum(care.values())
    if tw and tw >= cw:      # 打平时忌讳优先：踩雷的成本高于错过机会
        verdict, why = "别提", f"他忌讳：{'、'.join(sorted(taboo))}"
    elif cw:
        verdict, why = "可以提", f"他在意：{'、'.join(sorted(care))}"
    else:
        verdict, why = "看情况", "这个话题不在他的在意/忌讳里"
    return {"name": name, "verdict": verdict,
            "confidence": m["confidence"], "why": why,
            "age_days": m["age_days"]}


def baseline_advice(k, name: str, topic: str, pool: int = 5) -> str:
    """对照组：只用全库检索（前 5 条里第一个提到他的人怎么被判断过）。

    这是"没有 person_model 时的做法"——检索告诉你'我说过什么'，
    不告诉你'他会怎么反应'。
    """
    for r in k.recall(topic, k=pool, log=False):
        if name in mentions(r.get("body", ""))["names"] + mentions(r.get("body", ""))["honorifics"]:
            j = k.db.execute(
                "SELECT stance FROM judge WHERE raw_id=? AND valid_until IS NULL "
                "ORDER BY at DESC LIMIT 1", (r["id"],)).fetchone()
            if j:
                return {"agree": "可以提", "pin": "可以提",
                        "disagree": "别提"}.get(j["stance"], "看情况")
            return "看情况"
    return "没把握"


def models(k) -> list[dict]:
    return [{"name": r["name"], "confidence": r["confidence"],
             "based_on": r["based_on"], "updated_at": r["updated_at"]}
            for r in k.db.execute(
                "SELECT * FROM person_model ORDER BY confidence DESC")]
