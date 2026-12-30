"""惊讶（surprise）—— 三模误差的唯一标量出口。

对应《融合任务书》§2.5 / M9。四条约束：

  ① **只有一个数**：Brier 分量 `e = (p − y)²`。W 的预测、S 的把握、O 的读人，
     全部折算到同一个标量；不再让每个模块各算一套误差；
  ② **不建新表**：只写 kv 与 journal。journal 有哈希链完整性校验，动表结构
     风险最高；kv 存滚动状态与最近窗口；
  ③ **不自动裁决**：没有外部证据就不判（沿用 `predict.py` 的原则——系统不给
     自己判卷）。`reconcile()` 只汇总**已经裁决**的预测；
  ④ **分类别报**：只给总分是营销。报告必须带 category 与 n。

消费方（三处，读同一个数）：
  · `calib`      —— 校准表更新
  · `budget`     —— plan_depth 的 uncertainty
  · `voice`      —— 解释"我错在哪"
"""
from __future__ import annotations

import json

from .util import now

KEY = "surprise.state"          # 滚动状态：n / sum / 最近窗口 / 分来源
REPORT_KEY = "surprise.report"  # reconcile 产出的报告
RING = 120                      # 最近窗口长度（够看趋势，不撑爆 kv）
JOURNAL_EVERY = 100             # 每 100 条写一次 journal，避免刷爆


def brier(p: float, y: float) -> float:
    """单次预测的惊讶：Brier 分量，(概率 − 结果)²。"""
    try:
        p = max(0.0, min(1.0, float(p)))
    except (TypeError, ValueError):
        p = 0.5
    y = 1.0 if float(y) >= 0.5 else 0.0
    return round((p - y) ** 2, 6)


def _load(k) -> dict:
    try:
        d = json.loads(k.kv_get(KEY) or "{}")
    except ValueError:
        d = {}
    if not isinstance(d, dict):
        d = {}
    d.setdefault("n", 0)
    d.setdefault("sum", 0.0)
    d.setdefault("ring", [])
    d.setdefault("by_source", {})
    d.setdefault("since", now())
    return d


def _save(k, st: dict) -> None:
    st["ring"] = st["ring"][-RING:]
    k.kv_set(KEY, json.dumps(st, ensure_ascii=False))


def record(k, source: str, p: float, hit: float, *, meta=None) -> float:
    """记录一次预测误差，返回本次惊讶值。

    source: "w" | "s" | "o"（谁做的预测）
    p     : 预测成立的概率（0..1）
    hit   : 实际是否成立（1/0）
    """
    e = brier(p, hit)
    st = _load(k)
    st["n"] += 1
    st["sum"] = round(st["sum"] + e, 6)
    st["ring"].append([round(float(p), 4), int(float(hit) >= 0.5), e])
    src = str(source or "?")[:16]
    b = st["by_source"].setdefault(src, {"n": 0, "sum": 0.0})
    b["n"] += 1
    b["sum"] = round(b["sum"] + e, 6)
    st["last"] = {"source": src, "p": round(float(p), 4), "hit": int(float(hit) >= 0.5),
                  "e": e, "at": now()}
    _save(k, st)
    if st["n"] % JOURNAL_EVERY == 0:
        try:
            k._journal("surprise", "kv", None, after={"n": st["n"],
                                                       "mean": round(st["sum"] / st["n"], 4)})
        except Exception:                                  # noqa: BLE001
            pass
    if meta:
        st["last"]["meta"] = meta
    return e


def consume(k, n: int = 20) -> dict:
    """给 calib / budget / voice 读：最近 n 条均值 + 趋势。"""
    st = _load(k)
    ring = st["ring"][-max(1, int(n)):]
    if not ring:
        return {"n": 0, "mean": 0.0, "trend": 0.0, "source": ""}
    mean = sum(r[2] for r in ring) / len(ring)
    half = len(ring) // 2
    early = sum(r[2] for r in ring[:half]) / max(1, half)
    late = sum(r[2] for r in ring[half:]) / max(1, len(ring) - half)
    return {"n": len(ring), "mean": round(mean, 4),
            "trend": round(late - early, 4),
            "source": (st.get("last") or {}).get("source", "")}


def reconcile(k, limit: int = 500) -> dict:
    """汇总**已裁决**的预测：分类别 Brier / 覆盖率 / 校准误差。

    只读 prediction 表；一条都不改。没有已裁决样本时返回 n=0，不报错。
    """
    try:
        # predict.settle 把裁决写进 status，把证据说明写进 outcome；
        # 旧查询按 outcome IN ('hit','miss') 会永远读不到（2026-12-02 修）。
        rows = k.db.execute(
            "SELECT category, confidence, status AS verdict FROM prediction "
            "WHERE status IN ('hit','miss') "
            "ORDER BY settled_at DESC LIMIT ?", (int(limit),)).fetchall()
    except Exception as e:                                # noqa: BLE001
        return {"n": 0, "err": f"{type(e).__name__}: {e}"}
    if not rows:
        rep = {"n": 0, "at": now()}
        k.kv_set(REPORT_KEY, json.dumps(rep, ensure_ascii=False))
        return rep
    buckets = {}
    cats = {}
    total = 0.0
    for r in rows:
        p = float(r["confidence"] or 0.0)
        y = 1.0 if r["verdict"] == "hit" else 0.0
        e = (p - y) ** 2
        total += e
        b = min(9, int(p * 10))
        s = buckets.setdefault(b, [0, 0.0, 0.0])
        s[0] += 1
        s[1] += p
        s[2] += y
        c = cats.setdefault(str(r["category"] or "-"), [0, 0.0])
        c[0] += 1
        c[1] += e
    n = len(rows)
    ece = 0.0
    for b, (cnt, sp, sy) in buckets.items():
        ece += (cnt / n) * abs(sp / cnt - sy / cnt)
    rep = {"n": n, "brier": round(total / n, 4), "ece": round(ece, 4),
           "by_category": {c: {"n": v[0], "brier": round(v[1] / v[0], 4)}
                           for c, v in cats.items()},
           "at": now()}
    k.kv_set(REPORT_KEY, json.dumps(rep, ensure_ascii=False))
    try:
        k._journal("surprise_reconcile", "kv", None, after=rep)
    except Exception:                                      # noqa: BLE001
        pass
    return rep


def count_high(k, thr: float = 0.35) -> int:
    """最近惊奇 ring 里 e ≥ thr 的条数（给 V5 事件驱动睡眠用；不引 json 进热路径模块）。"""
    st = _load(k)
    return int(sum(1 for r in (st.get("ring") or [])
                   if len(r) >= 3 and float(r[2]) >= float(thr)))


def status(k) -> dict:
    """给 predictor.status() / diag 用的一行摘要。"""
    st = _load(k)
    rep = {}
    try:
        rep = json.loads(k.kv_get(REPORT_KEY) or "{}")
    except ValueError:
        pass
    return {"n": st["n"],
            "mean": round(st["sum"] / st["n"], 4) if st["n"] else 0.0,
            "recent": consume(k, 20)["mean"],
            "report_n": rep.get("n", 0),
            "brier": rep.get("brier"), "ece": rep.get("ece")}
