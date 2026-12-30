"""学习进步率好奇心与结构化问题（Phase C1，2026-12-12）。

把好奇心从"单步标量加分"升级为两件可计算、可审计的认知机制：
  1. 学习进步率（Learning Progress，Oudeyer & Kaplan 2007；Schmidhuber 2010）：
     LP = mean(early_errors) - mean(recent_errors)。
     · 误差低且不再降 → boring（已掌握，撤预算）
     · 误差高且不降   → noise（噪声电视问题，主动抑制无效探索）
     · 误差正在下降   → interesting（真有趣，给预算深挖）
  2. 结构化问题对象（Question，Loewenstein 1994；Gottlieb 2013）：
     从真实内部表（wm_transition 高惊奇格 / journal_cause 无机制边 /
     judge 立场冲突）自动长出显式"我不懂的是什么"，进目标与闲思队列。

约束：零 LLM、零新表（复用 kv 与 journal）、可随时清空重建。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from .util import now

ERR_KEY = "curiosity.err_hist"
Q_KEY = "curiosity.questions"

MAX_HIST = 24
MAX_SCOPES = 48
MAX_QUESTIONS = 20

LP_POS = 0.05          # 误差显著下降 → interesting
ERR_LOW = 0.12         # 误差已低 → boring
ERR_NOISE = 0.45       # 持续高误差且无进步 → noise（防噪声电视）


@dataclass(frozen=True)
class Question:
    """一条显式内部问题：我知道自己不懂什么。"""
    qid: str
    kind: str                          # why_diff | how_mechanism | resolve_conflict | gap
    subject: str
    slots: dict[str, Any]
    lp: float = 0.0
    regime: str = "uncertain"
    basis: tuple[str, ...] = ()
    status: str = "open"               # open | investigated | resolved
    at: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["basis"] = list(self.basis)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Question":
        return cls(
            qid=str(d.get("qid") or ""),
            kind=str(d.get("kind") or "gap"),
            subject=str(d.get("subject") or ""),
            slots=dict(d.get("slots") or {}),
            lp=float(d.get("lp") or 0.0),
            regime=str(d.get("regime") or "uncertain"),
            basis=tuple(str(x) for x in (d.get("basis") or ())),
            status=str(d.get("status") or "open"),
            at=str(d.get("at") or ""),
        )


def _qid(kind: str, subject: str) -> str:
    return hashlib.sha1(f"{kind}|{subject}".encode("utf-8")).hexdigest()[:12]


def _load_hist(k) -> dict[str, list[float]]:
    try:
        raw = k.kv_get(ERR_KEY)
        d = json.loads(raw) if raw else {}
        return d if isinstance(d, dict) else {}
    except Exception:                                      # noqa: BLE001
        return {}


def _save_hist(k, hist: dict[str, list[float]]) -> None:
    # 防止无限增长：只留最近 MAX_SCOPES 个域
    if len(hist) > MAX_SCOPES:
        keys = list(hist.keys())[-MAX_SCOPES:]
        hist = {s: hist[s] for s in keys}
    try:
        k.kv_set(ERR_KEY, json.dumps(hist, ensure_ascii=False))
    except Exception:                                      # noqa: BLE001
        pass


def _compute_lp(series: list[float], window: int = 6) -> dict:
    n = len(series)
    if n < 4:
        cur = round(sum(series) / n, 4) if n else 0.0
        return {"n": n, "err_early": cur, "err_recent": cur,
                "lp": 0.0, "regime": "uncertain", "lp_factor": 1.0}
    w = max(2, min(int(window), n // 2))
    tail = series[-2 * w:]
    early = tail[:w]
    recent = tail[w:]
    e0 = sum(early) / len(early)
    e1 = sum(recent) / len(recent)
    lp = e0 - e1                                           # >0 表示误差在下降
    if lp >= LP_POS:
        regime = "interesting"
        lp_factor = round(1.0 + min(0.8, 2.5 * lp), 3)
    elif e1 <= ERR_LOW:
        regime = "boring"
        lp_factor = 0.4
    elif e1 >= ERR_NOISE and lp <= 0.01 and n >= 6:
        regime = "noise"
        lp_factor = 0.25
    else:
        regime = "uncertain"
        lp_factor = 1.0
    return {
        "n": n,
        "err_early": round(e0, 4),
        "err_recent": round(e1, 4),
        "lp": round(lp, 4),
        "regime": regime,
        "lp_factor": lp_factor,
    }


def record_error(k, scope: str, err: float, *, window: int = 6) -> dict:
    """记录某域/话题一次预测误差，返回当前学习进步率与分区。"""
    sc = str(scope or "").strip()
    if not sc:
        return {"scope": "", "n": 0, "lp": 0.0, "regime": "uncertain", "lp_factor": 1.0}
    try:
        val = max(0.0, min(1.0, float(err)))
    except (TypeError, ValueError):
        val = 0.0
    hist = _load_hist(k)
    seq = list(hist.get(sc) or [])
    seq.append(round(val, 4))
    if len(seq) > MAX_HIST:
        seq = seq[-MAX_HIST:]
    hist[sc] = seq
    _save_hist(k, hist)
    out = _compute_lp(seq, window=window)
    out["scope"] = sc
    return out


def learning_progress(k, scope: str, *, window: int = 6) -> dict:
    """只读查询某域的学习进步率（LP）。无历史返回中性 lp_factor=1.0。"""
    sc = str(scope or "").strip()
    hist = _load_hist(k)
    seq = [float(x) for x in (hist.get(sc) or [])]
    out = _compute_lp(seq, window=window)
    out["scope"] = sc
    return out


def _load_questions(k) -> list[Question]:
    try:
        raw = k.kv_get(Q_KEY)
        arr = json.loads(raw) if raw else []
        if not isinstance(arr, list):
            return []
        return [Question.from_dict(x) for x in arr if isinstance(x, dict)]
    except Exception:                                      # noqa: BLE001
        return []


def _save_questions(k, qs: list[Question]) -> None:
    try:
        k.kv_set(Q_KEY, json.dumps([q.to_dict() for q in qs[:MAX_QUESTIONS]],
                                   ensure_ascii=False))
    except Exception:                                      # noqa: BLE001
        pass


def _table_exists(k, name: str) -> bool:
    try:
        row = k.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (name,)).fetchone()
        return row is not None
    except Exception:                                      # noqa: BLE001
        return False


def detect_questions(k, *, limit: int = 5) -> list[Question]:
    """从真实内部账本检测结构化问题，按学习进步率排序并持久化。"""
    existing = {q.qid: q for q in _load_questions(k)}
    found: list[Question] = []
    ts = now()

    # 1. wm_transition 高惊奇格子：同一 (world, state, action) 结果难以预测
    if _table_exists(k, "wm_transition"):
        try:
            rows = k.db.execute(
                "SELECT world, state_sig, action, n, surprise_ema "
                "FROM wm_transition WHERE n >= 3 AND surprise_ema >= 0.45 "
                "ORDER BY surprise_ema DESC, n DESC LIMIT ?",
                (limit * 2,)).fetchall()
            for r in rows:
                w = str(r["world"] or "")
                sig = str(r["state_sig"] or "")[:32]
                act = str(r["action"] or "")
                subj = f"{w}:{sig}:{act}"
                lp_info = learning_progress(k, f"world:{w}")
                qid = _qid("why_diff", subj)
                found.append(Question(
                    qid=qid,
                    kind="why_diff",
                    subject=subj,
                    slots={"world": w, "state": sig, "action": act,
                           "n": int(r["n"]), "surprise": round(float(r["surprise_ema"]), 3)},
                    lp=lp_info["lp"],
                    regime=lp_info["regime"],
                    basis=(f"wm_transition:{w}:{act}",),
                    status=existing[qid].status if qid in existing else "open",
                    at=ts,
                ))
        except Exception:                                  # noqa: BLE001
            pass

    # 2. journal_cause 强相关但缺机制说明的因果边
    if _table_exists(k, "journal_cause"):
        try:
            rows = k.db.execute(
                "SELECT action, outcome, conf, lift, hits "
                "FROM journal_cause WHERE hits >= 3 AND conf >= 0.35 "
                "ORDER BY conf DESC, hits DESC LIMIT ?",
                (limit,)).fetchall()
            for r in rows:
                act = str(r["action"] or "")
                out_c = str(r["outcome"] or "")
                subj = f"{act}->{out_c}"
                qid = _qid("how_mechanism", subj)
                found.append(Question(
                    qid=qid,
                    kind="how_mechanism",
                    subject=subj,
                    slots={"action": act, "outcome": out_c,
                           "conf": round(float(r["conf"]), 3),
                           "lift": round(float(r["lift"]), 3),
                           "hits": int(r["hits"])},
                    lp=0.06,
                    regime="interesting",
                    basis=(f"journal_cause:{subj}",),
                    status=existing[qid].status if qid in existing else "open",
                    at=ts,
                ))
        except Exception:                                  # noqa: BLE001
            pass

    # 3. judge 同一条目存在立场改口/冲突（需要弄清原因）
    if _table_exists(k, "judge"):
        try:
            rows = k.db.execute(
                "SELECT raw_id, count(DISTINCT stance) AS c "
                "FROM judge GROUP BY raw_id HAVING c >= 2 LIMIT ?",
                (limit,)).fetchall()
            for r in rows:
                rid = str(r["raw_id"] or "")
                qid = _qid("resolve_conflict", rid)
                found.append(Question(
                    qid=qid,
                    kind="resolve_conflict",
                    subject=rid,
                    slots={"raw_id": rid, "stances": int(r["c"])},
                    lp=0.08,
                    regime="interesting",
                    basis=(rid,),
                    status=existing[qid].status if qid in existing else "open",
                    at=ts,
                ))
        except Exception:                                  # noqa: BLE001
            pass

    # 合并已有 open 问题（如外部/假设系统注入的）
    merged: dict[str, Question] = {
        qid: q for qid, q in existing.items() if q.status == "open"
    }
    for q in found:
        if q.status != "resolved":
            merged[q.qid] = q

    # 排序：interesting > uncertain > boring > noise，再按 LP 降序
    _rank = {"interesting": 3, "uncertain": 2, "boring": 1, "noise": 0}
    ordered = sorted(
        merged.values(),
        key=lambda q: (-_rank.get(q.regime, 1), -q.lp, q.qid),
    )
    _save_questions(k, ordered)
    return ordered[:max(1, int(limit))]


def add_question(k, kind: str, subject: str, slots: dict | None = None,
                 *, basis: tuple[str, ...] = (), lp: float = 0.05) -> Question:
    """显式登记一条结构化问题（供推理/反思/对话调用）。"""
    qid = _qid(kind, subject)
    q = Question(
        qid=qid, kind=kind, subject=subject,
        slots=dict(slots or {}), lp=round(float(lp), 4),
        regime="interesting" if lp >= LP_POS else "uncertain",
        basis=tuple(basis), status="open", at=now(),
    )
    qs = [x for x in _load_questions(k) if x.qid != qid]
    qs.insert(0, q)
    _save_questions(k, qs)
    try:
        k._journal("curiosity_q", "kv", qid,
                   after={"kind": kind, "subject": subject[:60], "lp": q.lp})
    except Exception:                                      # noqa: BLE001
        pass
    return q


def top_question(k) -> Question | None:
    """返回当前最值得深挖的一条 open 问题（自动跳过 noise 噪声电视）。"""
    qs = [q for q in _load_questions(k) if q.status == "open" and q.regime != "noise"]
    if not qs:
        qs = [q for q in detect_questions(k, limit=5) if q.regime != "noise"]
    return qs[0] if qs else None


def resolve_question(k, qid: str, note: str = "") -> bool:
    qs = _load_questions(k)
    hit = False
    out = []
    for q in qs:
        if q.qid == qid:
            hit = True
            out.append(Question(
                qid=q.qid, kind=q.kind, subject=q.subject, slots=q.slots,
                lp=q.lp, regime="boring", basis=q.basis,
                status="resolved", at=now(),
            ))
        else:
            out.append(q)
    if hit:
        _save_questions(k, out)
        try:
            k._journal("curiosity_resolved", "kv", qid,
                       after={"note": str(note or "")[:80]})
        except Exception:                                  # noqa: BLE001
            pass
    return hit
