"""
置信校准（Brier / ECE）—— 把"我说 0.9"变成"我说 0.9 时实际对了多少"。

predict.stats 里的 ECE 只做四档粗分；这里做 10 箱细表，并把表存进 kv，
让 adjust() 能把一个原始置信度映射成**该箱的实测命中率**。这不是训练，
只是对已裁决样本的对账：没有表就原样返回，样本不足就拒绝出表。

Brier 定义（标准）：mean((confidence - y)^2)，y=1 当且仅当 status='hit'。
只取 hit/miss —— void 是"没人管"，不是"错了"，掺进来会把校准算好看。
"""
from __future__ import annotations

import json

from .util import now

N_BINS = 10
MIN_FLOOR = 0.02
MAX_CEIL = 0.98


def _bin_index(p: float) -> int:
    return min(N_BINS - 1, max(0, int(p * N_BINS)))


def _table_key(category: str | None) -> str:
    return "calib.table" if not category else f"calib.table.{category}"


def run(k, min_n: int = 20, category: str | None = None) -> dict:
    """算校准表。样本 < min_n 直接跳过（小样本上的 ECE 是假精度）。

    category 给出时只统计该类预测（如 `s_world`），表存到独立 kv 键，
    不与人类/W 的预测混在一起。
    """
    sql = ("SELECT confidence, status FROM prediction "
           "WHERE status IN ('hit','miss') AND confidence IS NOT NULL")
    args: list = []
    if category:
        sql += " AND category=?"
        args.append(str(category))
    rows = [dict(r) for r in k.db.execute(sql, args)]
    n = len(rows)
    if n < min_n:
        return {"skipped": f"样本 {n} < {min_n}"}

    buckets = [[] for _ in range(N_BINS)]
    se = 0.0
    hits = 0
    for r in rows:
        c = max(0.0, min(1.0, float(r["confidence"])))
        y = 1.0 if r["status"] == "hit" else 0.0
        hits += int(y)
        se += (c - y) ** 2
        buckets[_bin_index(c)].append((c, y))

    bins = []
    ece = 0.0
    for i, grp in enumerate(buckets):
        lo, hi = i / N_BINS, (i + 1) / N_BINS
        if not grp:
            bins.append({"lo": round(lo, 2), "hi": round(hi, 2),
                         "n": 0, "conf": None, "rate": None})
            continue
        conf = sum(c for c, _ in grp) / len(grp)
        rate = sum(y for _, y in grp) / len(grp)
        ece += len(grp) / n * abs(conf - rate)
        bins.append({"lo": round(lo, 2), "hi": round(hi, 2),
                     "n": len(grp), "conf": round(conf, 4),
                     "rate": round(rate, 4)})

    table = {"bins": bins, "base_rate": round(hits / n, 4),
             "n": n, "brier": round(se / n, 4), "ece": round(ece, 4),
             "category": category or ""}
    key = _table_key(category)
    k.kv_set(key, json.dumps(table, ensure_ascii=False))
    k._journal("calib_run", "kv", key,
               after={"n": n, "brier": table["brier"], "ece": table["ece"],
                      "base_rate": table["base_rate"],
                      "category": category or ""})
    return table


def adjust(k, p: float, min_bin: int = 5, category: str | None = None) -> float:
    """把原始置信 p 映射到所在箱的实测命中率。

    箱内样本 < min_bin 时向 base_rate 收缩：
        (rate*n + base*n0) / (n + n0)，n0 = 5
    —— 一个箱里只有 1 条样本时，别把 0 或 1 当成概率。
    没有表 → 原样返回（仍夹在 [0.02, 0.98]，永不说"绝对"）。
    """
    raw = float(p)
    table = k.kv_get(_table_key(category))
    if table:
        try:
            data = json.loads(table)
            bins = data.get("bins") or []
            base = float(data.get("base_rate", 0.5))
            idx = _bin_index(raw)
            b = bins[idx] if idx < len(bins) else {}
            n_i = int(b.get("n") or 0)
            rate = b.get("rate")
            if rate is None:
                v = base
            elif n_i >= min_bin:
                v = float(rate)
            else:
                n0 = 5.0
                v = (float(rate) * n_i + base * n0) / (n_i + n0)
            return round(max(MIN_FLOOR, min(MAX_CEIL, v)), 4)
        except (ValueError, TypeError, KeyError, IndexError):
            pass
    return round(max(MIN_FLOOR, min(MAX_CEIL, raw)), 4)


def overnight(k) -> dict:
    """夜班合同的一部分：只刷新校准表并返回结果。

    刻意不接 adapt 的 γ —— 校准改的是"说出口的置信"，不是学习步长。
    把两者绑在一起，会让一次样本不足的夜班悄悄改掉整个预测链的动力学。
    """
    return run(k)
