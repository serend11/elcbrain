"""自传体自我：把记忆排成"我是谁"的故事线（阶段37）。

为什么做（上一轮盘点的第一缺口）：
  系统有一堆记忆、规则卡、考试分数，但没有**"我"的模型**——
  没有分章的人生、没有转折点、没有"这三年我一直在跟同一件事较劲"。
  人脑的自我不是记忆的总和，是**不断重写的叙事**（Conway 2005 自传体记忆；
  McAdams 2001 叙事身份）。本模块只用**已有的账本**重排，不新增数据源。

诚实约束（本项目的规矩）：
  · 每章每个数字都来自统计（条数/主题词/情绪价/规则数/裁决数），
    summary 是模板拼接，不是生成——**叙事不许编造**；
  · 每章带 basis（原始条目 id），转折点带证据——可反查；
  · 可重建层：全量重写（DELETE + INSERT），语料变了故事就重排；
  · 记忆太少就不讲（<5 条）。宁可说"还没什么可讲的"，不编童年。

章怎么切：
  先按 30 天切初窗 → 算每窗的**主题签名**（内容词 top3）→
  相邻窗口签名 Jaccard ≥ 0.2 就并入同一章，否则开新章。
  （相似度阈值是保守的：宁可把一段长日子讲成一章，也不硬切。）
"""
from __future__ import annotations

import json
from collections import Counter

from . import lexicon as lex
from .util import _dt, _hours_between, now

WINDOW_DAYS = 30
MIN_WIN = 12             # 每窗至少这么多条（真实博客 3 篇/月，30 天窗全是噪声）
MERGE_SIM = 0.2          # 相邻窗主题 Jaccard ≥ 此 → 同一章
TOP_K = 3
MIN_ENTRIES = 5


def _rows(k) -> list[dict]:
    return [dict(r) for r in k.db.execute(
        "SELECT id,body,captured_at FROM raw WHERE deleted_at IS NULL "
        "AND valid_until IS NULL ORDER BY captured_at, rowid")]


def _topic_tok(k):
    """主题词分词器：有 BPE 规则就用（"幼儿园"是词不是"幼儿"碎片），否则 bigram。"""
    try:
        from . import tokenizer as tk
        if k.db.execute("SELECT count(*) FROM bpe_merge").fetchone()[0]:
            cut = tk.encoder(k)
            return lambda b: [t for t in cut(b) if len(t) > 1 or t.isdigit()]
    except Exception:
        pass
    return None


def _sig(k, bodies: list[str], cut=None) -> tuple[list[str], set[str]]:
    """一章的主题词。

    过两遍共享词表：词级虚词（一个/没有/这个）和泛词（朋友/自己/工作）
    都不是章节名——它们在真实语料里每章都排第一，导致三章同名。
    全被滤掉时退回原频率（宁可名字泛，也不能没有名字）。
    """
    raw: Counter = Counter()
    for b in bodies:
        raw.update(cut(b) if cut else k._content_tokens(b))
    # 章节名要像"名字"：词级虚词、泛词、含虚字的跨词碎片（"了一/的人/有一"）、
    # 纯数字都不是。bigram 分词没有词典，只能用这三条判据挡住最常见的噪声。
    cnt: Counter = Counter({
        t: c for t, c in raw.items()
        if lex.is_content(t) and t not in lex.WEAK_TERMS
        and not any(ch in lex.STOP_CHARS for ch in t) and not t.isdigit()})
    if not cnt:
        cnt = raw
    top = [t for t, _ in cnt.most_common(TOP_K)]
    return top, set(top)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def _v(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 3) if vals else 0.0


def rebuild(k, *, window_days: float = WINDOW_DAYS,
            merge_sim: float = MERGE_SIM) -> dict:
    """重排全部章节（可重建层）。返回 {chapters, turning, current}。"""
    from .emotion_loop import tone_for          # 2026-12-17：情绪价来自 judge（数值）
    rows = [r for r in _rows(k) if _dt(r["captured_at"]) and r["body"]]
    if len(rows) < MIN_ENTRIES:
        return {"skipped": f"记忆太少（{len(rows)} 条 < {MIN_ENTRIES}），还没什么故事可讲"}
    t0 = _dt(rows[0]["captured_at"])
    wins: dict[int, list[dict]] = {}
    for r in rows:
        d = _dt(r["captured_at"])
        w = int((d - t0).total_seconds() // (window_days * 86400))
        wins.setdefault(w, []).append(r)
    order = sorted(wins)
    # 稀疏语料自适应：把过小的窗并入下一窗（真实博客 3 篇/月 → 窗拉长到几个月），
    # 否则主题签名全是"我们/没有/可以"这类高频虚词的噪声，故事会碎成几十章。
    wgroups: list[list[int]] = []
    cur: list[int] = []
    for w in order:
        cur.append(w)
        if sum(len(wins[x]) for x in cur) >= MIN_WIN:
            wgroups.append(cur)
            cur = []
    if cur:
        if wgroups:
            wgroups[-1].extend(cur)
        else:
            wgroups.append(cur)
    cut = _topic_tok(k)
    sigs = [_sig(k, [r["body"] for x in g for r in wins[x]], cut)
            for g in wgroups]
    groups: list[list[int]] = [[0]]
    for i in range(1, len(wgroups)):
        if _jaccard(sigs[i - 1][1], sigs[i][1]) >= merge_sim:
            groups[-1].append(i)
        else:
            groups.append([i])

    chapters = []
    for idx, g in enumerate(groups, 1):
        rs = [r for i in g for x in wgroups[i] for r in wins[x]]
        topics, _ = _sig(k, [r["body"] for r in rs], cut)
        first_win = [r for x in wgroups[g[0]] for r in wins[x]]
        last_win = [r for x in wgroups[g[-1]] for r in wins[x]]
        v_start = _v([tone_for(k, r["id"], r["body"]) for r in first_win])
        v_end = _v([tone_for(k, r["id"], r["body"]) for r in last_win])
        start, end = rs[0]["captured_at"], rs[-1]["captured_at"]
        days = round(_hours_between(_dt(end), _dt(start)) / 24, 1)
        rules = k.db.execute(
            "SELECT count(*) FROM digest WHERE kind='rule' AND built_at >= ? "
            "AND built_at <= ?", (start, end)).fetchone()[0]
        st = k.db.execute(
            "SELECT count(*) AS n, coalesce(sum(status='hit'),0) AS h "
            "FROM prediction WHERE status IN ('hit','miss') "
            "AND settled_at >= ? AND settled_at <= ?", (start, end)).fetchone()
        hits, settled = int(st["h"] or 0), int(st["n"] or 0)
        summary = (f"第 {idx} 章（{start[:10]} → {end[:10]}，{days:g} 天）："
                   f"{len(rs)} 条记忆，围绕「{'、'.join(topics)}」；"
                   f"情绪 {v_start:+.2f}→{v_end:+.2f}"
                   + (f"；学会 {rules} 条规则" if rules else "")
                   + (f"；{settled} 次预测兑现 {hits} 次" if settled else ""))
        chapters.append({
            "idx": idx, "start": start, "end": end, "days": days,
            "n": len(rs), "topics": topics,
            "v_start": v_start, "v_end": v_end,
            "rules": rules, "hit": hits, "settled": settled,
            "basis": [r["id"] for r in rs[:5]], "summary": summary})

    # 转折点：章边界（主题切换，证据 = 新章前 3 条）
    turning = []
    for ch in chapters[1:]:
        prev = chapters[ch["idx"] - 2]
        turning.append({
            "at": ch["start"], "kind": "topic_shift",
            "from": prev["topics"], "to": ch["topics"],
            "evidence": ch["basis"][:3]})
    # 情绪转折：章内恶化（首→末）与**章间落差**都要看——
    # 真实生活里"那阵子心情变了"往往正好对应换章（主题也换了）。
    for ch in chapters:
        if abs(ch["v_end"] - ch["v_start"]) >= 0.35:
            turning.append({
                "at": ch["end"], "kind": "mood_shift", "scope": "within",
                "dv": round(ch["v_end"] - ch["v_start"], 3),
                "evidence": ch["basis"][-3:]})
    for a, b in zip(chapters, chapters[1:]):
        dv = round(b["v_end"] - a["v_end"], 3)
        if abs(dv) >= 0.35:
            turning.append({
                "at": b["start"], "kind": "mood_shift", "scope": "between",
                "dv": dv, "evidence": (a["basis"][-2:] + b["basis"][:2])})

    last = chapters[-1]
    recent_cut = (now(),)
    current = {"idx": last["idx"], "topics": last["topics"],
               "summary": last["summary"],
               "chapters": len(chapters)}
    # 写表（可重建：全量重写）
    t = now()
    k.db.execute("DELETE FROM self_chapter")
    k.db.executemany(
        "INSERT INTO self_chapter(idx,start_at,end_at,days,n,topics,v_start,"
        "v_end,rules,hit,settled,basis,summary,built_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(c["idx"], c["start"], c["end"], c["days"], c["n"],
          json.dumps(c["topics"], ensure_ascii=False), c["v_start"],
          c["v_end"], c["rules"], c["hit"], c["settled"],
          json.dumps(c["basis"], ensure_ascii=False), c["summary"], t)
         for c in chapters])
    k.db.commit()
    # 2026-11-28：记新鲜度（speak 用它决定是否重建——回答路径不再每次
    # DELETE+INSERT，报告 §3.2.3 B-6）。
    try:
        n_raw = int(k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0])
        k.kv_set("self_story.built_n", str(n_raw))
        k.kv_set("self_story.built_at", t)
    except Exception:
        pass
    k._journal("self_rebuild", "self_chapter", None,
               after={"chapters": len(chapters), "turning": len(turning)})
    return {"chapters": chapters, "turning": turning, "current": current}


def load(k) -> dict:
    rows = [dict(r) for r in k.db.execute(
        "SELECT * FROM self_chapter ORDER BY idx")]
    if not rows:
        return {"chapters": [], "turning": [], "current": None}
    chapters = [{"idx": r["idx"], "start": r["start_at"], "end": r["end_at"],
                 "days": r["days"], "n": r["n"],
                 "topics": json.loads(r["topics"]), "v_start": r["v_start"],
                 "v_end": r["v_end"], "rules": r["rules"], "hit": r["hit"],
                 "settled": r["settled"],
                 "basis": json.loads(r["basis"] or "[]"),
                 "summary": r["summary"]} for r in rows]
    last = chapters[-1]
    return {"chapters": chapters, "turning": [],
            "current": {"idx": last["idx"], "topics": last["topics"],
                        "summary": last["summary"],
                        "chapters": len(chapters)}}


def _fresh(k, ttl: float = 600.0) -> bool:
    """表里的章节还新鲜吗：raw 条数未变且上次重建在 TTL 内。"""
    try:
        from datetime import datetime, timezone
        n_raw = int(k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0])
        bn = int(k.kv_get("self_story.built_n") or -1)
        at = str(k.kv_get("self_story.built_at") or "")
        if bn != n_raw or not at:
            return False
        t0 = datetime.fromisoformat(at.replace("Z", "+00:00"))
        return (datetime.now(timezone.utc) - t0).total_seconds() <= ttl
    except Exception:
        return False


def speak(k, max_chapters: int = 2) -> dict:
    """把故事讲成话（voice 用）：最后 N 章 + 当前那一章。

    2026-11-28：新鲜就直接读表（self_chapter），不重建——回答路径不再有
    DELETE+INSERT 的写副作用（报告 B-6）。表空/过期才 rebuild。
    """
    rep = load(k) if _fresh(k) else rebuild(k)
    chs = list(rep.get("chapters") or [])
    if not chs:
        why = rep.get("skipped") or "记忆还太少"
        return {"body": f"我还没什么故事可讲：{why}。", "basis": []}
    chs = chs[-max_chapters:]
    head = (f"我从 {rep['chapters'][0]['start'][:10]} 到现在，"
            f"分 {len(rep['chapters'])} 章。")
    body = head + "".join(c["summary"] + "。" for c in chs[:-1])
    cur = chs[-1]
    body += (f"现在是第 {cur['idx']} 章（{cur['start'][:10]} 起），"
             f"围绕「{'、'.join(cur['topics'])}」，已经 {cur['n']} 条记忆。")
    # E2（Phase B）：多来源语料要分得清"不是同一个人写的"——
    # 评测 C 的教训：三人合并库被讲成"一个人的一生"。
    from collections import Counter as _C
    srcs = _C()
    for c in chs:
        for b in c.get("basis", []):
            r = k.db.execute("SELECT source FROM raw WHERE id=?", (b,)).fetchone()
            if r and r["source"]:
                srcs[r["source"]] += 1
    if len(srcs) >= 2:
        dist = "、".join(f"{k2} {v} 条" for k2, v in srcs.most_common())
        body = (f"（这些记忆来自 {len(srcs)} 个来源：{dist}"
                f"——我分得清它们不是同一个人写的。）") + body
    basis = [b for c in chs for b in c["basis"][:2]]
    return {"body": body, "basis": basis, "sources": dict(srcs)}
