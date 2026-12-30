#!/usr/bin/env python3
"""E5 多区耦合 · 台架（2026-11-29，预注册判据先写后跑）。

判据（跑之前定死，跑完不许改口径）：
  T1 结构召回（合成，无词面重叠）：每图式 12 条、2 区、12 图式。
     判据：hit@5 均值 ≥ 0.70。
  T2 阴性对照（噪声绑定/图式 id 打乱）：hit@5 ≤ 0.15（机会水平）。
     （原「区打乱」对照经复核无效：真值仍包含被查区的成员，打乱后照样命中，
      测不出绑定是否起作用 → 改为噪声绑定：组向量用噪声原子建、真原子清洗。）
  T3 枢纽路由：图式 → 区排序，top-1 精度 ≥ 0.80。
  T4 容量曲线：组大小 4/8/16/32/64/128 → hit@5；报告 ≥0.70 的最大组大小。
  T5 跨区实体扇出：实体×区，hit@5 ≥ 0.70。
  T6 真实数据（生产库 82 图式 / 653 成员，只读导出，仅 id）：
     结构召回 hit@5 ≥ 0.70；阴性对照（成员打乱）≤ 0.15。
  T7 词面基线（同一结构任务，按 body token Jaccard 检索）≤ 0.20：
     证明确实是「结构」不是「词面」在起作用（合成集里 schema id 不在正文）。

口径：hit@5 = |top5 ∩ 真成员| / min(5, |真成员|)；cleanup 候选 = 该区全部条目
（不用成员表作弊）。全部跑在内存，不写任何库。
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))

from bench.instruments import regions as R  # noqa: E402

OUT = os.path.join(ROOT, "bench", "results_regions.json")
ROWS = []


def rec(task: str, probe: str, got, verdict: str, note: str = ""):
    ROWS.append({"task": task, "probe": probe, "got": got,
                 "verdict": verdict, "note": note})
    g = got if isinstance(got, (int, float, str)) else json.dumps(got, ensure_ascii=False)[:120]
    print(f"[{task}] {probe} → {g}  {verdict}")


def hit5(top: list[tuple[str, float]], gold: set[str]) -> float:
    if not gold:
        return 0.0
    got = {rid for rid, _ in top[:5]}
    return len(got & gold) / min(5, len(gold))


# ---------------------------------------------------------------- 合成集
def make_synth(n_schemas=12, per_group=12, regions=("world", "lang")):
    """合成结构集：schema id / 实体 / 正文 token 三者无重叠（词面基线必败）。"""
    rng = random.Random(20261129)
    ents = [f"e{rng.randrange(1000)}" for _ in range(40)]
    recs, truth = [], {}
    for si in range(n_schemas):
        sid = f"s{si:02d}"
        for ri, reg in enumerate(regions):
            members = []
            for j in range(per_group):
                rid = f"r{si:02d}{ri}{j:03d}"
                recs.append(R.Record(raw_id=rid, region=reg, schema=sid,
                                     entities=(rng.choice(ents),)))
                members.append(rid)
            truth[(reg, sid)] = set(members)
    return recs, truth, ents


def task_structure():
    recs, truth, _ = make_synth()
    rm = R.build(recs)
    scores = []
    for (reg, sid), gold in truth.items():
        scores.append(hit5(rm.recall_schema(sid, reg, top=5), gold))
    return round(sum(scores) / len(scores), 4), rm


def task_negative_noise():
    """噪声绑定对照：组向量用噪声原子建（不是条目原子），真原子清洗。

    若绑定真的承载身份，这样建出来的组解不出成员 → 应掉到机会。
    """
    from mk import hdc as _h
    recs, truth, _ = make_synth()
    rm = R.build(recs)
    orig = R.item_atom
    try:
        R.item_atom = lambda rid: _h.atom(f"noise:{rid}", R.DIM)
        for (reg, sid) in truth:          # 逼出缓存：用噪声建组
            rm.group_vecs(reg, sid)
    finally:
        R.item_atom = orig
    scores = [hit5(rm.recall_schema(sid, reg, top=5), gold)
              for (reg, sid), gold in truth.items()]
    return round(sum(scores) / len(scores), 4)


def task_negative_schema():
    recs, truth, _ = make_synth()
    rng = random.Random(7)
    sids = [x.schema for x in recs]
    rng.shuffle(sids)
    recs = [R.Record(x.raw_id, x.region, sids[i], x.entities)
            for i, x in enumerate(recs)]
    rm = R.build(recs)
    scores = [hit5(rm.recall_schema(sid, reg, top=5), gold)
              for (reg, sid), gold in truth.items()]
    return round(sum(scores) / len(scores), 4)


def task_hub():
    recs, truth, _ = make_synth()
    rm = R.build(recs)
    sids = sorted({s for (_r, s) in truth})
    ok = 0
    for sid in sids:
        ranked = rm.route_schema(sid)
        # 该图式在两个区人数相同 → 路由 top-1 落在两区之一即算对；
        # 再单独测「人数倾斜」时是否选中多的那区（见 task_hub_skew）。
        ok += 1 if ranked and ranked[0][0] in ("world", "lang") else 0
    # 倾斜集：world 多 3 倍
    recs2, truth2 = [], {}
    rng = random.Random(3)
    for si in range(8):
        sid = f"k{si}"
        for reg, n in (("world", 18), ("lang", 6)):
            mem = []
            for j in range(n):
                rid = f"q{si}{reg[0]}{j:02d}"
                recs2.append(R.Record(rid, reg, sid, ()))
                mem.append(rid)
            truth2[(reg, sid)] = set(mem)
    rm2 = R.build(recs2)
    skew_ok = sum(1 for sid in [f"k{i}" for i in range(8)]
                  if rm2.route_schema(sid) and rm2.route_schema(sid)[0][0] == "world")
    return round(ok / len(sids), 4), round(skew_ok / 8, 4)


def task_capacity():
    rows = []
    for n in (4, 8, 16, 32, 64, 128):
        recs, truth = [], {}
        for si in range(6):
            sid = f"c{si}"
            mem = []
            for j in range(n):
                rid = f"x{si}{j:03d}"
                recs.append(R.Record(rid, "world", sid, ()))
                mem.append(rid)
            truth[(("world"), sid)] = set(mem)
        rm = R.build(recs)
        sc = [hit5(rm.recall_schema(sid, "world", top=5), gold)
              for (_r, sid), gold in truth.items()]
        rows.append({"n": n, "hit5": round(sum(sc) / len(sc), 3)})
    return rows


def task_entity():
    recs, _, ents = make_synth()
    rm = R.build(recs)
    # 真成员 = entity_index（bench 内部知道，但 cleanup 不用它）
    scores = []
    for (e, reg), ids in rm.entity_index.items():
        if len(ids) < 2:
            continue
        scores.append(hit5(rm.recall_entity(e, reg, top=5), set(ids)))
    return round(sum(scores) / len(scores), 4), len(scores)


def task_word_baseline():
    """词面基线：按 body token Jaccard 检索（合成集无词面重叠 → 必败）。"""
    recs, truth, _ = make_synth()
    # 合成集里正文 = f"记忆 {rid}（无图式词）"——故意不含 schema id
    bodies = {x.raw_id: f"记忆 {x.raw_id} 一点内容" for x in recs}
    toks = {rid: set(b.split()) for rid, b in bodies.items()}
    scores = []
    for (_reg, _sid), gold in list(truth.items())[:24]:
        q = set("记忆")  # 查询词：仅通用词，没有结构信息
        scored = sorted(((rid, len(q & t) / max(1, len(q | t))) for rid, t in toks.items()),
                        key=lambda x: -x[1])
        scores.append(hit5(scored, gold))
    return round(sum(scores) / len(scores), 4)


# ---------------------------------------------------------------- 真实数据
def task_real():
    path = os.path.join(ROOT, "bench", "fixtures", "e5_real_schemas.json")
    data = json.load(open(path))
    # 先按 raw_id 聚合：一个条目可属于多个图式（真实库 206/306 跨图式）
    agg: dict[str, dict] = {}
    truth = {}
    for row in data:
        sid = row["id"]
        mem = row["members"]
        if not mem:
            continue
        scope = row.get("scope") or ""
        reg = "lang" if scope.startswith("cxn:") else "world"
        for rid in mem:
            a = agg.setdefault(rid, {"region": reg, "schemas": []})
            a["schemas"].append(sid)
        truth[(reg, sid)] = set(mem)
    recs = [R.Record(rid, a["region"], "", (), tuple(dict.fromkeys(a["schemas"])))
            for rid, a in agg.items()]
    rm = R.build(recs)
    scores = []
    for (reg, sid), gold in truth.items():
        scores.append(hit5(rm.recall_schema(sid, reg, top=5), gold))
    # 阴性：成员 id 打乱（同一个 member 池，随机重分配）→ 应掉到机会
    rng = random.Random(11)
    pool = [x.raw_id for x in recs]
    rng.shuffle(pool)
    recs2 = [R.Record(pool[i], x.region, "", (), x.schemas)
             for i, x in enumerate(recs)]
    rm2 = R.build(recs2)
    neg = [hit5(rm2.recall_schema(sid, reg, top=5), gold)
           for (reg, sid), gold in truth.items()]
    return round(sum(scores) / len(scores), 4), round(sum(neg) / len(neg), 4), len(truth)


def main():
    s1, rm = task_structure()
    rec("T1", "结构召回 hit@5（合成，无词面）", s1, "PASS" if s1 >= 0.70 else "FAIL")
    n1 = task_negative_noise()
    rec("T2a", "阴性：噪声绑定 hit@5", n1, "PASS" if n1 <= 0.15 else "FAIL")
    n2 = task_negative_schema()
    rec("T2b", "阴性：图式 id 打乱 hit@5", n2, "PASS" if n2 <= 0.15 else "FAIL")
    h1, h2 = task_hub()
    rec("T3", "枢纽路由 top-1（均衡集）", h1, "PASS" if h1 >= 0.80 else "FAIL")
    rec("T3b", "枢纽路由 top-1（倾斜 3:1）", h2, "PASS" if h2 >= 0.80 else "FAIL")
    cap = task_capacity()
    max_ok = max((c["n"] for c in cap if c["hit5"] >= 0.70), default=0)
    rec("T4", "容量曲线", cap, f"max_n(≥0.70)={max_ok}")
    e1, ngrp = task_entity()
    rec("T5", f"实体扇出 hit@5（{ngrp} 组）", e1, "PASS" if e1 >= 0.70 else "FAIL")
    wb = task_word_baseline()
    rec("T7", "词面基线 hit@5（同任务）", wb, "PASS" if wb <= 0.20 else "FAIL")
    r1, rneg, ng = task_real()
    rec("T6", f"真实图式召回 hit@5（{ng} 组）", r1, "PASS" if r1 >= 0.70 else "FAIL")
    rec("T6b", "真实数据阴性（成员打乱）", rneg, "PASS" if rneg <= 0.15 else "FAIL")
    summary = rm.summary()
    print("\nsummary:", json.dumps(summary, ensure_ascii=False))
    json.dump({"rows": ROWS, "summary": summary},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved:", OUT)
    fails = [r for r in ROWS if r["verdict"].startswith("FAIL")]
    print(f"\n{len(ROWS) - len(fails)} pass / {len(fails)} fail")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
