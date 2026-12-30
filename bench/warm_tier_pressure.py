#!/usr/bin/env python3
"""E4b · I1 温层压测：10⁶ 对的内存/体积/查询延迟（E4a 要求的「留出真实点」）。

做法：临时库用真实 schema（MiniKernel 建表），批量插 10⁶ 条 assoc_warm，
量：库体积、双向邻居查询 p50/p95（200 次随机）、插入耗时；再按 ×10 外推
10⁷（报告中明确标「外推」）。raw_id 用 16 hex（真实长度）。

运行：python3 bench/warm_tier_pressure.py [--n 1000000]
"""
import argparse
import json
import os
import random
import sqlite3
import statistics
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
from mk.kernel import MiniKernel        # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    a = ap.parse_args()
    d = tempfile.mkdtemp()
    p = os.path.join(d, "warm.db")
    k = MiniKernel(p)
    k.close()
    con = sqlite3.connect(p)
    con.execute("PRAGMA journal_mode=WAL")
    rng = random.Random(11)
    ids = [f"{rng.getrandbits(64):016x}" for _ in range(40000)]   # 4 万个不同节点
    t0 = time.time()
    rows = []
    for _ in range(a.n):
        x, y = rng.sample(ids, 2)
        rows.append((min(x, y), max(x, y), rng.randint(1, 12), "2026-11-28T00:00:00+00:00"))
    con.executemany("INSERT OR REPLACE INTO assoc_warm(a,b,w,at) VALUES(?,?,?,?)", rows)
    con.commit()
    ins = time.time() - t0
    size = os.path.getsize(p) / 1e6
    lat = []
    for _ in range(200):
        q = rng.choice(ids)
        t1 = time.time()
        con.execute("SELECT CASE WHEN a=? THEN b ELSE a END AS o, w FROM assoc_warm "
                    "WHERE a=? OR b=? LIMIT 200", (q, q, q)).fetchall()
        lat.append((time.time() - t1) * 1000)
    con.close()
    lat.sort()
    out = {"n": a.n, "nodes": len(ids), "db_mb": round(size, 1),
           "insert_s": round(ins, 1), "bytes_per_row": round(size * 1e6 / a.n, 1),
           "q_p50_ms": round(statistics.median(lat), 3),
           "q_p95_ms": round(lat[int(0.95 * len(lat))], 3),
           "extrapolate_1e7": {"db_mb": round(size * 10, 0),
                               "insert_min": round(ins * 10 / 60, 1)}}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    json.dump(out, open(os.path.join(ROOT, "bench", "results_warm_pressure.json"), "w"),
              ensure_ascii=False, indent=2)
    os.remove(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
