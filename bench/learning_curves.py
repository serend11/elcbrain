#!/usr/bin/env python3
"""学习曲线（闭环 3）—— 让"不断学习"可见。

四条曲线里的前两条（其余两条要跨天实测，这里先给可算的）：
  · 保持率曲线：按 heat.stability 的行级分布，算 7/30 天理论保持率，
    并按"被读过几次"（access_count）分组对比——分组分化才是"有人形"的证据
  · 教训曲线：影子预测累计 hit_rate + 教训 note 数——
    "犯错的数量与被记住的数量"
用法：python3 bench/learning_curves.py [--db memory.db]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))
from mk.kernel import MiniKernel   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="memory.db")
    a = ap.parse_args()
    k = MiniKernel(a.db)
    out: dict = {}

    # ── 保持率 ──
    rows = k.db.execute(
        "SELECT stability, access_count, score FROM heat WHERE stability IS NOT NULL"
    ).fetchall()
    if rows:
        import math
        def retain(stability, days):
            hl = stability / 24 / 30 * 24 * 30 / 24  # 与 consolidation 同口径：stability 天
            return 0.5 ** (days / max(stability, 1e-6))
        groups: dict[int, list] = {0: [], 1: [], 2: []}
        for r in rows:
            g = min(2, r["access_count"])
            groups[g].append(r["stability"])
        out["heat_rows"] = len(rows)
        for days in (7, 30):
            per = {}
            for g, sts in sorted(groups.items()):
                if sts:
                    per[f"access{g}"] = round(sum(retain(s, days) for s in sts) / len(sts), 3)
            out[f"retain_{days}d"] = per
        # 分化度：access≥2 与 access=0 的 30 天保持率之比 —— >1 才是"常想的更牢"
        if groups[2] and groups[0]:
            hi = sum(retain(s, 30) for s in groups[2]) / len(groups[2])
            lo = sum(retain(s, 30) for s in groups[0]) / len(groups[0])
            out["differentiation_30d"] = round(hi / max(lo, 1e-6), 2)
        out["stability_median"] = round(
            sorted(r["stability"] for r in rows)[len(rows) // 2], 1)
    else:
        out["heat_rows"] = 0

    # ── 教训 ──
    out["lessons_total"] = k.db.execute(
        "SELECT COUNT(*) c FROM note WHERE author='self'").fetchone()["c"]
    out["shadow_hit_rate"] = None
    try:
        from mk.shadow import _hit_rate
        out["shadow_hit_rate"] = _hit_rate(k)
    except Exception:
        pass

    print(json.dumps(out, ensure_ascii=False, indent=2))
    Path("/tmp/learning_curves.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
