"""概念层（方案 9.2，2026-11-26）—— 从经历里长出"一个词是什么"。

为什么需要它（红队判据②"理解≠检索"）：
  "市场"这个词他背得出，但"市场是什么"他答不出——因为系统里**没有概念**，
  只有原文和词频。概念不是词典（词典是别人给的），是**归纳**：
      候选词（他自己的语料里反复出现的词）
        → 实例（它在哪些记忆里出现过，w=归属度）
        → 反例（像它但不是它的边界样本，counter_n）
        → 关系（和谁共现、谁在前、是否候选因果）
        → 安慰剂对照（随机配对的期望共现，低于它不算关系）
        → 置信（支撑涨、反例砍，上限 0.95：归纳永远可被推翻）

四条铁律：
  1. 零 LLM：gloss 留空；"是什么"只用统计 + 他自己的记忆回答。
  2. 支撑 < 3 不建概念（一条记忆不算"概念"）。
  3. 删掉他的相关记忆 → 概念必须消散（`_reconcile` 每夜跑；验收专门测）。
  4. 域无关：词从**他的语料**里来，不预设任何领域词表；换世界自然换词。

存储（v37）：concept / concept_member / concept_rel —— 全部是可重建层，
删表不丢原文；反过来删原文，概念必须跟着死（这是"从经历长出来"的定义）。
"""
from __future__ import annotations

import math
import os
import re
from datetime import datetime, timezone

from .util import now

MIN_SUPPORT = 3                # 成员少于 3 个不建概念（一条记忆不算概念）
MIN_TERM_FREQ = 3              # 候选词至少在语料里出现 3 次
SIM_IN = 0.45                  # 归属度 ≥ 它 → 算成员
SIM_EDGE = 0.35                # 0.35..0.45 → 边界样本（记反例）
MAX_MEMBERS = 40               # 一个概念最多挂多少实例（防爆）
MAX_NEW = 12                   # 一轮最多新建几个概念

# ---------------- 概念质量门槛（2026-11-27）----------------
# 为什么加：纯词频会把「100」「swap」「市里我平」当概念（字符模式 ≠ 世界里的东西）。
# 依据：PMI 词边界（Church & Hanks 1990）、预测编码（Rao & Ballard 1999；
# Clark 2013：概念的价值在于降低对下一步的不确定性）、词频≠意义。
JUNK_RE = re.compile(r"^[\d\W_]+$")          # 纯数字/符号
ASCII_RE = re.compile(r"^[A-Za-z0-9_\-+./%]+$")  # 纯 ASCII（代码/币种/英文碎片）
DIGIT_RE = re.compile(r"\d")
STOP = {"这个", "那个", "什么", "怎么", "可以", "因为", "所以", "但是", "就是",
        "不是", "没有", "一个", "我们", "他们", "自己", "时候", "现在", "还是",
        "已经", "如果", "然后", "这样", "那样", "这么", "那么", "东西"}
IG_MIN = 0.015          # 信息增益门槛（bit）；低于它说明这个词不预测任何事
IG_MIN_EVENTS = 5       # 至少 5 次"之后发生了什么"才谈预测


def _is_junk(key: str) -> bool:
    k = (key or "").strip()
    if len(k) < 2 or k in STOP:
        return True
    if JUNK_RE.match(k) or ASCII_RE.match(k) or DIGIT_RE.search(k):
        return True
    return False


def _cohesion(key: str, corpus: str) -> float:
    """字符级 PMI：这个词内部咬得紧不紧（防"市里我平"这种切错的短语）。"""
    if len(key) < 3 or not corpus:
        return 9.9
    n = max(1, len(corpus))
    p_key = corpus.count(key) / n
    if p_key <= 0:
        return 0.0
    vals = []
    for i in range(len(key) - 1):
        a, b = key[i], key[i + 1]
        p_ab = corpus.count(a + b) / n
        p_a, p_b = corpus.count(a) / n, corpus.count(b) / n
        if p_ab <= 0 or p_a <= 0 or p_b <= 0:
            return 0.0
        vals.append(math.log(p_ab / (p_a * p_b) + 1e-9))
    return sum(vals) / len(vals)


def _base_events(k) -> dict:
    rows = k.db.execute(
        "SELECT op, count(*) c FROM journal GROUP BY op ORDER BY c DESC LIMIT 12")
    tot = sum(r["c"] for r in rows) or 1
    return {r["op"]: r["c"] / tot for r in rows}


def _entropy(dist: dict) -> float:
    return -sum(p * math.log(p + 1e-12, 2) for p in dist.values() if p > 0)


def _event_gain(k, ids, base: dict) -> tuple[float, int]:
    """这些记忆之后发生的事，比全局分布更能预测吗？（信息增益，bit）"""
    cond: dict = {}
    n = 0
    for rid in ids[:20]:
        row = k.db.execute(
            "SELECT COALESCE(occurred_at, captured_at) AS t FROM raw WHERE id=?",
            (rid,)).fetchone()
        if not row:
            continue
        nxt = k.db.execute(
            "SELECT op FROM journal WHERE at > ? ORDER BY at ASC LIMIT 1",
            (row["t"],)).fetchone()
        if not nxt:
            continue
        cond[nxt["op"]] = cond.get(nxt["op"], 0) + 1
        n += 1
    if n < IG_MIN_EVENTS:
        return 0.0, n
    dist = {op: c / n for op, c in cond.items()}
    return round(_entropy(base) - _entropy(dist), 4), n

REL_MIN = 3                    # 共现少于 3 次不建关系
CORPUS_N = 400                 # 增量窗口（条）


# ---------------------------------------------------------------- 基础
def enabled(k) -> bool:
    """概念层（2026-11-29 转正：concept.on 已删，默认本就为 1）。"""
    return True


def _wid(k) -> str:
    from . import world
    return world.current_id(k)


def _sha16(s: str) -> str:
    import hashlib
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def _cid(wid: str, key: str) -> str:
    return _sha16(f"{wid}|{key}")


def _embedder():
    """默认语义后端（拿不到就 None——降级只用词面，别装懂）。"""
    try:
        from . import embed
        e = embed.get_default()
        if embed.is_degraded():
            return None
        return e
    except Exception:
        return None


def _sim(e, a: str, b: str) -> float | None:
    if not e:
        return None
    try:
        from . import embed
        return float(embed.cosine(e(a), e(b)))
    except Exception:
        return None


def _rows_since(k, since_rowid: int, limit: int) -> list[dict]:
    return [dict(r) for r in k.db.execute(
        "SELECT rowid AS rid, id, body, arousal FROM raw "
        "WHERE deleted_at IS NULL AND rowid > ? ORDER BY rowid LIMIT ?",
        (int(since_rowid), int(limit)))]


def _rows_recent(k, limit: int) -> list[dict]:
    rows = [dict(r) for r in k.db.execute(
        "SELECT rowid AS rid, id, body, arousal FROM raw "
        "WHERE deleted_at IS NULL ORDER BY rowid DESC LIMIT ?", (int(limit),))]
    return list(reversed(rows))


def _instances(k, key: str, limit: int = MAX_MEMBERS) -> list[dict]:
    return [dict(r) for r in k.db.execute(
        "SELECT rowid AS rid, id, body, arousal FROM raw "
        "WHERE deleted_at IS NULL AND body LIKE ? ORDER BY rowid DESC LIMIT ?",
        (f"%{key}%", int(limit)))]


# ---------------------------------------------------------------- 读写
def get(k, key: str) -> dict | None:
    row = k.db.execute(
        "SELECT * FROM concept WHERE world_id=? AND key=?",
        (_wid(k), str(key))).fetchone()
    return dict(row) if row else None


def members(k, cid: str) -> list[dict]:
    return [dict(r) for r in k.db.execute(
        "SELECT m.raw_id, m.w, m.role, r.body, r.arousal FROM concept_member m "
        "LEFT JOIN raw r ON r.id=m.raw_id "
        "WHERE m.concept_id=? AND r.deleted_at IS NULL ORDER BY m.w DESC",
        (cid,))]


def rels(k, cid: str) -> list[dict]:
    rows = [dict(r) for r in k.db.execute(
        "SELECT * FROM concept_rel WHERE a_id=? OR b_id=? "
        "ORDER BY n DESC LIMIT 12", (cid, cid))]
    out = []
    for r in rows:
        other = r["b_id"] if r["a_id"] == cid else r["a_id"]
        row = k.db.execute("SELECT key FROM concept WHERE id=?", (other,)).fetchone()
        if row:
            out.append({**r, "other": row["key"], "other_id": other})
    return out


def _put_concept(k, key: str, members_rows: list[dict]) -> str:
    """建/更新一个概念：成员、支撑、情绪（成员唤醒度均值）、置信。"""
    from . import abstraction
    wid = _wid(k)
    cid = _cid(wid, key)
    t = now()
    alive = [m for m in members_rows if m.get("body") is not None]
    support = len(alive)
    if not support:
        return cid
    old = k.db.execute("SELECT counter_n, created_at FROM concept WHERE id=?",
                       (cid,)).fetchone()
    counter = int(old["counter_n"]) if old else 0
    conf = abstraction._confidence(support, counter)
    aro = [float(m.get("arousal") or 0.0) for m in alive]
    affect = round(sum(aro) / len(aro), 3) if aro else None
    k.db.execute(
        "INSERT INTO concept(id,world_id,key,gloss,support_n,counter_n,confidence,"
        "affect,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(id) DO UPDATE SET support_n=excluded.support_n,"
        "counter_n=excluded.counter_n,confidence=excluded.confidence,"
        "affect=excluded.affect,updated_at=excluded.updated_at",
        (cid, wid, key, None, support, counter, conf, affect,
         (old["created_at"] if old else t), t))
    for m in alive:
        k.db.execute(
            "INSERT INTO concept_member(concept_id,raw_id,w,role,at) "
            "VALUES(?,?,?,?,?) ON CONFLICT(concept_id,raw_id) DO UPDATE SET "
            "w=excluded.w", (cid, m["id"], 1.0, "member", t))
    return cid


def _drop(k, cid: str, why: str) -> None:
    row = k.db.execute("SELECT key FROM concept WHERE id=?", (cid,)).fetchone()
    k.db.execute("DELETE FROM concept_member WHERE concept_id=?", (cid,))
    k.db.execute("DELETE FROM concept_rel WHERE a_id=? OR b_id=?", (cid, cid))
    k.db.execute("DELETE FROM concept WHERE id=?", (cid,))
    try:
        k._journal("concept_dropped", "concept", cid,
                   after={"key": (row["key"] if row else ""), "why": why})
    except Exception:
        pass


# ---------------------------------------------------------------- 归纳
def induce(k, *, full: bool = False, limit: int = CORPUS_N) -> dict:
    """夜班/低频：把新经历归纳成概念（增量；full 扫最近一大段）。

    A. 候选词：他语料里反复出现的 2-4 字词/英文词（reading._concept_counts）
    B. 建概念：出现过的实例 ≥3 才建；已有概念则刷新支撑/情绪/置信
    C. 对账：成员全被删的概念 → 消散（规则 3）
    """
    if not enabled(k):
        return {"skipped": "concept.on=off"}
    wid = _wid(k)
    wm_key = f"concept.wm.{wid}"
    try:
        wm = int(k.kv_get(wm_key) or 0)
    except (TypeError, ValueError):
        wm = 0
    rows = _rows_recent(k, 2000) if full else _rows_since(k, wm, limit)
    if not rows:
        return {"skipped": "没有新经历", "scanned": 0}
    from . import reading
    corpus = "\n".join(str(r["body"] or "") for r in rows)
    counts = reading._concept_counts(corpus)
    existing = {r["key"] for r in k.db.execute(
        "SELECT key FROM concept WHERE world_id=?", (wid,))}
    # A. 新候选
    base_ev = _base_events(k)
    cands = []
    filtered = {"junk": 0, "cohesion": 0, "predict": 0}
    for w, n in counts.most_common(160):
        if n < MIN_TERM_FREQ or len(w) < 2 or w in existing:
            continue
        if _is_junk(w):
            filtered["junk"] += 1
            continue
        if _cohesion(w, corpus) < 1.2:
            filtered["cohesion"] += 1
            continue
        cands.append((w, n))
    new = 0
    for key, _n in cands[:MAX_NEW]:
        inst = _instances(k, key)
        if len(inst) < MIN_SUPPORT:      # 规则 2
            continue
        gain, n_ev = _event_gain(k, [x["rid"] for x in inst], base_ev)
        # 只有"有足够事件证据且确实不预测"时才拒；没证据不判（否则小语料永远长不出概念）
        if n_ev >= IG_MIN_EVENTS and gain < IG_MIN:
            filtered["predict"] += 1
            continue
        _put_concept(k, key, inst)
        new += 1
    # B. 已有概念刷新（增量窗口里出现过的）
    updated = 0
    for key in existing:
        if key not in corpus:
            continue
        inst = _instances(k, key)
        if len(inst) < MIN_SUPPORT:
            _drop(k, _cid(wid, key), "成员不足（记忆被删/被压缩）")
            continue
        if _is_junk(key) or _cohesion(key, corpus) < 1.2:
            _drop(k, _cid(wid, key), "噪声词（过滤规则收紧）")
            continue
        _put_concept(k, key, inst)
        updated += 1
    # B2. 无条件清理：历史遗留的噪声词不因为"本轮没出现"就留着
    dropped = 0
    for _r in [dict(x) for x in k.db.execute(
            "SELECT id, key FROM concept WHERE world_id=?", (wid,))]:
        if _is_junk(_r["key"]) or _cohesion(_r["key"], corpus) < 1.2:
            _drop(k, _r["id"], "噪声词（历史遗留，规则收紧）")
            dropped += 1
    # C. 对账：所有概念的成员存活数
    dropped += _reconcile(k)
    if not full:
        k.kv_set(wm_key, str(max(r["rid"] for r in rows)))
    # 自动合并在中文短词上会误伤（"报价/报"这种包含关系），先不默认做；
    # 需要时由夜班/人工调 _merge_duplicates。质量门槛（过滤/预测）不受影响。
    merged = 0
    out = {"new": new, "updated": updated, "dropped": dropped,
           "merged": merged, "filtered": filtered,
           "scanned": len(rows), "terms": len(cands)}
    try:
        k._journal("concept_induce", "kv", None, after=out)
    except Exception:
        pass
    return out


def _reconcile(k) -> int:
    """成员存活数 < MIN_SUPPORT 的概念消散（删记忆 → 概念必须死）。"""
    dropped = 0
    for row in k.db.execute(
            "SELECT id FROM concept WHERE world_id=?", (_wid(k),)).fetchall():
        alive = k.db.execute(
            "SELECT count(*) c FROM concept_member m JOIN raw r ON r.id=m.raw_id "
            "WHERE m.concept_id=? AND r.deleted_at IS NULL",
            (row["id"],)).fetchone()["c"]
        if alive < MIN_SUPPORT:
            _drop(k, row["id"], "reconcile：存活实例不足")
            dropped += 1
    return dropped


def _corpus_stats(k) -> tuple[int, dict]:
    """语料规模与每个概念的实例数（安慰剂期望共现 = n_a·n_b/N）。"""
    n = k.db.execute("SELECT count(*) c FROM raw WHERE deleted_at IS NULL"
                     ).fetchone()["c"]
    inst = {r["id"]: int(r["c"]) for r in k.db.execute(
        "SELECT concept_id id, count(*) c FROM concept_member m "
        "JOIN raw r ON r.id=m.raw_id WHERE r.deleted_at IS NULL "
        "GROUP BY concept_id")}
    return int(n), inst


def relate(k, *, limit: int = 40) -> dict:
    """概念间关系：共现（co）。安慰剂 = 独立假设下的期望共现 n_a·n_b/N，
    低于期望不算关系（DoWhy 的反证判据：相关不是因果，先要超过噪音）。"""
    if not enabled(k):
        return {"skipped": "concept.on=off"}
    wid = _wid(k)
    concepts = [dict(r) for r in k.db.execute(
        "SELECT id, key FROM concept WHERE world_id=? "
        "ORDER BY confidence DESC LIMIT ?", (wid, int(limit)))]
    N, inst = _corpus_stats(k)
    if len(concepts) < 2 or not N:
        return {"skipped": "概念不足", "N": N}
    made = 0
    for i, a in enumerate(concepts):
        na = inst.get(a["id"], 0)
        if na < REL_MIN:
            continue
        for b in concepts[i + 1:]:
            nb = inst.get(b["id"], 0)
            if nb < REL_MIN:
                continue
            n = k.db.execute(
                "SELECT count(*) c FROM raw WHERE deleted_at IS NULL "
                "AND body LIKE ? AND body LIKE ?",
                (f"%{a['key']}%", f"%{b['key']}%")).fetchone()["c"]
            if n < REL_MIN:
                continue
            placebo = max(1, round(na * nb / max(1, N)))
            if n <= placebo:             # 没超过噪音地板
                continue
            conf = round(min(0.95, (n - placebo) / max(1.0, n)), 3)
            rid = _sha16(f"{a['id']}|co|{b['id']}")
            k.db.execute(
                "INSERT INTO concept_rel(id,world_id,a_id,b_id,pred,n,placebo,"
                "confidence,at) VALUES(?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET n=excluded.n,"
                "placebo=excluded.placebo,confidence=excluded.confidence,"
                "at=excluded.at",
                (rid, wid, a["id"], b["id"], "co", int(n), int(placebo),
                 conf, now()))
            made += 1
    if made:
        try:
            k._journal("concept_relate", "kv", None,
                       after={"rels": made, "N": N})
        except Exception:
            pass
    return {"rels": made, "N": N}


# ---------------------------------------------------------------- 反刍（四步）
def ruminate(k, cid: str, *, max_new: int = 3) -> dict:
    """对一个概念想一次（方案 9.3 四步）。produced>0 = 这一次真有产出。

    ① 反例回收：相似但不在册的记忆 → 归属度 ≥0.45 收为成员；0.35..0.45
       记反例（counter +1）。没有语义后端时如实 0（不装懂）。
    ② 补充关系：concept.relate（共现 + 安慰剂对照）。
    ③ 因果测试：和它共现最强的概念当"结果"，cause.test_pair 做列联表 +
       安慰剂反证；verdict=candidate 才落 cause 关系。
    ④ 重算置信：support/counter → confidence（上限 0.95）。
    """
    if not enabled(k):
        return {"skipped": "concept.on=off", "produced": 0}
    row = k.db.execute("SELECT * FROM concept WHERE id=?", (cid,)).fetchone()
    if not row:
        return {"skipped": "概念不存在（可能已消散）", "produced": 0}
    c = dict(row)
    key = c["key"]
    produced = 0
    steps: dict = {}

    # ① 反例回收
    added = 0
    counter_add = 0
    e = _embedder()
    if e:
        member_ids = {m["raw_id"] for m in members(k, cid)}
        try:
            pool = k.recall(key, k=10, log=False) or []
        except Exception:
            pool = []
        for r in pool:
            rid = str(r.get("id") or "")
            if not rid or rid in member_ids:
                continue
            s = _sim(e, key, str(r.get("body") or ""))
            if s is None:
                continue
            if s >= SIM_IN and added < max_new:
                k.db.execute(
                    "INSERT OR IGNORE INTO concept_member(concept_id,raw_id,w,"
                    "role,at) VALUES(?,?,?,?,?)",
                    (cid, rid, round(s, 3), "member", now()))
                added += 1
            elif s >= SIM_EDGE:
                counter_add += 1
    else:
        steps["degraded"] = "无语义后端：边界样本跳过（只用词面）"
    steps["members_added"] = added
    steps["counter_added"] = counter_add
    produced += added + (1 if counter_add else 0)

    # ② 关系
    try:
        rel = relate(k)
        steps["rels"] = rel.get("rels", 0)
        produced += 1 if rel.get("rels") else 0
    except Exception as exc:                       # noqa: BLE001
        steps["rels"] = f"err:{exc}"[:40]

    # ③ 因果测试（候选才落）
    try:
        top = [r for r in rels(k, cid) if r.get("pred") == "co"][:1]
        if top:
            from . import cause
            t = cause.test_pair(k, act=f"term:{key}", outcome=top[0]["other"])
            steps["cause"] = {x: t.get(x) for x in ("verdict", "ate", "lift",
                                                    "why")}
            if t.get("verdict") == "candidate":
                rid = _sha16(f"{cid}|cause|{top[0]['other_id']}")
                k.db.execute(
                    "INSERT INTO concept_rel(id,world_id,a_id,b_id,pred,n,"
                    "placebo,confidence,at) VALUES(?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(id) DO UPDATE SET n=excluded.n,"
                    "confidence=excluded.confidence,at=excluded.at",
                    (rid, _wid(k), cid, top[0]["other_id"], "cause",
                     int(t.get("n_with") or 0), int(t.get("n_without") or 0),
                     round(min(0.95, float(t.get("ate") or 0)), 3), now()))
                produced += 1
    except Exception as exc:                       # noqa: BLE001
        steps["cause"] = f"err:{exc}"[:40]

    # ④ 重算置信
    alive = members(k, cid)
    counter = int(c["counter_n"]) + counter_add
    if alive:
        _put_concept(k, key, [{"id": m["raw_id"], "body": m.get("body"),
                               "arousal": m.get("arousal")} for m in alive])
    k.db.execute("UPDATE concept SET counter_n=?, updated_at=? WHERE id=?",
                 (counter, now(), cid))
    from . import abstraction
    conf = abstraction._confidence(len(alive), counter) if alive else 0.0
    k.db.execute("UPDATE concept SET confidence=? WHERE id=?", (conf, cid))
    steps["confidence"] = conf
    steps["support"] = len(alive)
    return {"concept": key, "produced": int(produced), "steps": steps}


# ---------------------------------------------------------------- 说话
_ASK = re.compile(
    r"^(?:你|我)?\s*(?:知道|说说|讲讲|解释)?\s*[「『\"“]?"
    r"([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9\-]{1,11})"
    r"[」』\"”]?\s*(?:是什么|是啥|是什么意思|指什么|什么含义)")


def ask_term(text: str) -> str | None:
    """从"X 是什么"里取出 X（长词优先；去掉常见修饰）。"""
    t = (text or "").strip()
    m = _ASK.search(t)
    if not m:
        return None
    term = m.group(1).strip()
    for junk in ("这个", "那个", "所谓的", "你们说的", "到底"):
        term = term.replace(junk, "")
    return term if 2 <= len(term) <= 12 else None


def describe(k, term: str) -> dict | None:
    """回答"X 是什么"——只用他自己的概念（没有概念就 None，让上层诚实拒答）。"""
    term = (term or "").strip()
    if not term:
        return None
    if not enabled(k):
        return None                      # 能力关掉 → 交给上层旧路径（负对照口径）
    c = get(k, term)
    if c and int(c["support_n"]) >= MIN_SUPPORT:
        ms = members(k, c["id"])
        rs = rels(k, c["id"])
        n = int(c["support_n"])
        parts = [f"「{term}」我遇过 {n} 次"]
        if rs:
            co = [f"「{r['other']}」一起出现（{r['n']} 次）" for r in rs
                  if r["pred"] == "co"][:3]
            cs = [f"「{r['other']}」可能是它的结果（候选）" for r in rs
                  if r["pred"] == "cause"][:1]
            if co:
                parts.append("和" + "、".join(co))
            if cs:
                parts.append("；".join(cs))
        aff = c.get("affect")
        if aff is not None:
            if aff >= 0.55:
                parts.append("提起它我心里是紧的")
            elif aff <= 0.2:
                parts.append("它在我这儿没什么分量")
        conf = float(c["confidence"])
        body = "，".join(parts) + f"。这是我自己归纳的，把握 {conf:.0%}。"
        return {"reply": body, "kind": "concept",
                "basis": [{"id": m["raw_id"]} for m in ms[:5]],
                "confidence": conf}
    # 没有概念，但也许有原文——如实说"我还没归纳出它是什么"
    inst = _instances(k, term, limit=1)
    if inst:
        return {"reply": f"「{term}」我见过，但还没归纳出它是什么"
                         f"——等我再多经历几次，这个概念会自己长出来。",
                "kind": "concept_partial", "basis": [{"id": inst[0]["id"]}],
                "confidence": 0.0}
    return None


def stats(k) -> dict:
    wid = _wid(k)
    rows = [dict(r) for r in k.db.execute(
        "SELECT key, support_n, counter_n, confidence, affect FROM concept "
        "WHERE world_id=? ORDER BY support_n DESC LIMIT 10", (wid,))]
    n = k.db.execute("SELECT count(*) c FROM concept WHERE world_id=?",
                     (wid,)).fetchone()["c"]
    rel = k.db.execute("SELECT count(*) c FROM concept_rel WHERE world_id=?",
                       (wid,)).fetchone()["c"]
    return {"world": wid, "concepts": n, "rels": rel, "top": rows}


def _merge_duplicates(k) -> int:
    """两个词挂的实例几乎一样 → 只留支撑更高的那个（同义/切词重复）。"""
    wid = _wid(k)
    groups = {}
    for r in k.db.execute(
            "SELECT id, key, support_n FROM concept WHERE world_id=?", (wid,)):
        mids = frozenset(m["raw_id"] for m in k.db.execute(
            "SELECT raw_id FROM concept_member WHERE concept_id=?", (r["id"],)))
        if len(mids) < MIN_SUPPORT:
            continue
        groups.setdefault(mids, []).append(dict(r))
    dropped = 0
    for mids, items in groups.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda x: -int(x["support_n"]))
        kept = []
        for it in items:
            if any(it["key"] in x["key"] or x["key"] in it["key"] for x in kept):
                _drop(k, it["id"], "与更结实的概念实例重复（合并）")
                dropped += 1
            else:
                kept.append(it)
    # 近似重复：Jaccard ≥ 0.8
    allc = [dict(r) for r in k.db.execute(
        "SELECT id, key, support_n FROM concept WHERE world_id=?", (wid,))]
    mem = {c["id"]: frozenset(m["raw_id"] for m in k.db.execute(
        "SELECT raw_id FROM concept_member WHERE concept_id=?", (c["id"],)))
        for c in allc}
    for i, a in enumerate(allc):
        for b in allc[i + 1:]:
            sa, sb = mem.get(a["id"]) or frozenset(), mem.get(b["id"]) or frozenset()
            if not sa or not sb:
                continue
            j = len(sa & sb) / len(sa | sb)
            same_word = (a["key"] in b["key"] or b["key"] in a["key"])
            if j >= 0.8 and same_word:
                loser = a if int(a["support_n"]) < int(b["support_n"]) else b
                if k.db.execute("SELECT 1 FROM concept WHERE id=?",
                                (loser["id"],)).fetchone():
                    _drop(k, loser["id"], "近似重复（Jaccard≥0.8）")
                    dropped += 1
    return dropped


def correct(k, key: str, ok: bool) -> dict | None:
    """主人纠正："对/不对"。对 → 置信升；不对 → 降，连续错就消散。"""
    wid = _wid(k)
    row = k.db.execute("SELECT * FROM concept WHERE world_id=? AND key=?",
                       (wid, key)).fetchone()
    if not row:
        return None
    c = dict(row)
    conf = float(c["confidence"])
    counter = int(c["counter_n"])
    if ok:
        conf = min(0.95, conf + 0.08)
        counter = max(0, counter - 1)
    else:
        conf = max(0.0, conf - 0.2)
        counter += 1
    if conf <= 0.15 or counter >= 3:
        _drop(k, c["id"], "被主人纠正后消散")
        return {"key": key, "dropped": True}
    k.db.execute("UPDATE concept SET confidence=?, counter_n=?, updated_at=? "
                 "WHERE id=?", (round(conf, 3), counter, now(), c["id"]))
    k.db.commit()
    k._journal("concept_correct", "concept", c["id"],
               after={"key": key, "ok": ok, "confidence": round(conf, 3)})
    return {"key": key, "confidence": round(conf, 3), "counter": counter}


def audit(k, n: int = 20) -> dict:
    """抽样审计：多少概念是噪声（纯数字/ASCII/停用词）。"""
    rows = [dict(r) for r in k.db.execute(
        "SELECT key, support_n, confidence FROM concept WHERE world_id=? "
        "ORDER BY support_n DESC LIMIT ?", (_wid(k), int(n)))]
    junk = [r["key"] for r in rows if _is_junk(r["key"])]
    return {"n": len(rows), "junk": junk,
            "junk_rate": round(len(junk) / len(rows), 3) if rows else 0.0,
            "rows": rows}
