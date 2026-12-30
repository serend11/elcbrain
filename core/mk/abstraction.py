"""
抽象层（阶段 0）—— 从 N 条同类条目抽公共槽位结构。

零 LLM：三个统计核全部复用 induct.py（DBSCAN Ester 1996 / c-TF-IDF
Grootendorst 2022 / PrefixSpan Pei 2001），本文件只加两样东西：
  ① 结构映射（Gentner 1983 的简化版）：共享词 → fixed，变异词按上下文分组 → var，
     频繁序列 → invariants。不做完整 SME（全库 O(n²) 不值得）。
  ② 写 schema_node + 信息量触发（Generative Agents 的机制，非 LLM 实现）。

与 digest kind='schema' 的分工：
  digest      人确认过的**叙述图式** → 参与检索（consolidation.register_schema）
  schema_node 机器抽出的**结构模板** → 供补全/预演/门控（本文件），不进检索

接入方式：模块级函数（kernel 签名不动）。调用方只有 scheduler / cli 两处，
外加 schema.sql 建表 —— 与对接方案 4.1 的"三个接入点"一致。
"""
from __future__ import annotations

import json
from collections import Counter

from . import lexicon as lex
from .induct import ctfidf, dbscan_cosine, prefix_span
from .util import _dt, now, sha16, tokenize


def _stop() -> set[str]:
    from . import embed as embed_mod
    return embed_mod.stop_chars()


def _scope_rows(k, scope: str | None, days: int, limit: int) -> list[dict]:
    """scope 内的候选条目（活的、未失效、在时间窗内）。scope=None 时取最近的一批。

    scope 用**字面包含**匹配（scope 是"星火"这种人写的范围词）——
    没有项目标签体系之前，这是唯一不撒谎的 scoping 方式（README §2：不假装有 NER）。
    """
    from datetime import timedelta
    from .util import _dt
    cutoff = (_dt(now()) - timedelta(days=max(1, days))).isoformat(timespec="seconds")
    if scope:
        return [dict(r) for r in k.db.execute(
            "SELECT id,body,captured_at,arousal FROM raw "
            "WHERE deleted_at IS NULL AND valid_until IS NULL AND body LIKE ? "
            "AND captured_at >= ? ORDER BY captured_at DESC LIMIT ?",
            (f"%{scope}%", cutoff, limit))]
    return [dict(r) for r in k.db.execute(
        "SELECT id,body,captured_at,arousal FROM raw "
        "WHERE deleted_at IS NULL AND valid_until IS NULL AND captured_at >= ? "
        "ORDER BY captured_at DESC LIMIT ?", (cutoff, limit))]


def _structure_map(bodies: list[str]) -> dict:
    """结构映射：三条约束，全部可从词面算出。

    fixed      出现在过半成员里的词 → 模板骨架（"星火""提前交付"）
    var        只出现在部分成员里的词，按**前一个可变词**分组 →
               没有句法分析器时最简的槽位对齐（"预算会"和"验收会"各自成组）
    invariants PrefixSpan 挖出的频繁序列 → 谁在谁前面

    刻意不做：词性标注、依存句法、槽位命名。没有标注数据就没有真槽位名，
    硬起名字是假精度（ponytail: 槽位名是上下文词，等有 NER 再升级）。
    """
    # 序列长度上限：prefix_span 在长序列上组合爆炸（实测 90 条 × 600+ token
    # 直接把进程打死 SIGKILL）。结构骨架本来只需要看"句子的开头怎么起"——
    # 截到前 80 token 既省内存又不改变结构判据（长文的事件在开头就说清了）。
    SEQ_CAP = 80
    seqs = [tokenize(b)[:SEQ_CAP] for b in bodies]
    n = len(seqs)
    if n < 3:
        return {}

    def content(t: str) -> bool:
        # 单字也可能是槽位值（"3 万"的 3 和 万），所以 short=True ——
        # 曾经用 len>1 过滤，结果金额槽整组消失（单字数字全被误杀）。
        # 词级虚词（一个/可以/这个/没有）由共享词表挡掉：
        # 它们出现在 ≥60% 成员里是**语言共性**，不是结构骨架。
        return lex.is_content(t, short=True)

    df = Counter()
    for s in seqs:
        df.update(set(s))
    # 骨架门槛：**严格过半**（n//2 + 1）。
    # 旧值是 60%——真实异构语料上能过的只剩「一个/可以/这个/没有」，内容词
    # 永远差一两个百分点（实测香港/银行在 12 篇同主题里都是 7/12=58%）。
    # 也不能用 ≥50%：两组各 6 条合并时，组特有的「报价/合同」正好 6/12，
    # 会被当成公共骨架（v53 的负对照）。过半 = 两组共同才留下。
    need = max(2, n // 2 + 1)
    fixed = {t: c for t, c in df.items() if c >= need and content(t)}

    var: dict[str, Counter] = {}
    for s in seqs:
        for i, t in enumerate(s):
            if t in fixed or not content(t):
                continue
            ctx = "^"                        # 句首/无上下文
            for j in range(i - 1, -1, -1):
                if s[j] not in fixed:
                    ctx = s[j]
                    break
            var.setdefault(ctx, Counter())[t] += 1

    # 序列约束也过一遍词表：跨词边界的「是一 / 的了」不是结构。
    # 比 fixed 更严——要求每个 token 不含任何停用字。
    inv = []
    for _sup, p in prefix_span(seqs, minsup=need, maxlen=6):
        if len(p) < 2:
            continue
        if not all(content(t) and not any(c in lex.STOP_CHARS for c in t) for t in p):
            continue
        q = tuple(t for i, t in enumerate(p) if i == 0 or t != p[i - 1])
        if len(q) >= 2:
            inv.append(q)
        if len(inv) >= 2:
            break
    return {
        "fixed": fixed,
        "var": {c: [t for t, _ in cnt.most_common(8)] for c, cnt in var.items()},
        "invariants": inv,
        "n": n,
    }


def _confidence(support: int, counter: int) -> float:
    """置信 = 支撑涨、反例砍。上限 0.95（永不满格 —— 归纳永远可被推翻）。"""
    base = min(0.95, 0.30 + 0.07 * support)
    ratio = counter / max(1, support + counter)
    return round(base * (1.0 - min(0.5, ratio)), 3)


def _upsert(k, scope_key: str, slots: dict, members: list[str],
            counter: int) -> tuple[str, bool]:
    sid = sha16(scope_key)
    conf = _confidence(len(members), counter)
    t = now()
    row = k.db.execute("SELECT id FROM schema_node WHERE id=?", (sid,)).fetchone()
    vals = (scope_key, json.dumps(slots, ensure_ascii=False),
            json.dumps(members, ensure_ascii=False), len(members), counter, conf)
    if row:
        k.db.execute(
            "UPDATE schema_node SET scope_key=?, slots=?, members=?, support=?, "
            "counter=?, confidence=?, updated_at=? WHERE id=?", (*vals, t, sid))
    else:
        k.db.execute(
            "INSERT INTO schema_node(id,scope_key,slots,members,support,counter,"
            "confidence,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (sid, *vals, t, t))
    k._journal("abstract", "schema_node", sid,
               after={"scope": scope_key, "support": len(members),
                      "counter": counter, "confidence": conf,
                      "mode": "update" if row else "create"})
    return sid, row is not None


def info_gain(k, scope: str | None = None, days: int = 7) -> float:
    """累计信息量 —— 触发式抽取的门槛（GA 的机制，但**不许模型自评分**）。

    四个因子全部查表现算（对接方案 8.3 写死的口径）：
      新增实体数   scope 窗口里、现有 schema 没覆盖的内容词
      最大相似度   窗口内两两余弦的最大值（越像越不值得再抽）
      情绪强度     raw.arousal 均值（v11 已有）
      被取用次数   heat.access_count 之和（用过的更值得结构化）
    取用次数做了饱和（min 40）—— 否则高频条目会把增益推到天上，触发器失效。
    """
    rows = _scope_rows(k, scope, days=days, limit=120)
    if len(rows) < 3:
        return 0.0
    toks = [set(k._content_tokens(r["body"])) for r in rows]
    union = set().union(*toks)

    covered: set[str] = set()
    q = ("SELECT slots FROM schema_node WHERE scope_key LIKE ?"
         if scope else "SELECT slots FROM schema_node")
    args = (f"%{scope}%",) if scope else ()
    for r in k.db.execute(q, args):
        try:
            covered |= set(json.loads(r["slots"]).get("fixed") or {})
        except (ValueError, TypeError):
            pass
    new_entities = len([t for t in union - covered
                        if lex.is_content(t) and t not in lex.WEAK_TERMS])

    max_sim = 0.0
    sample = rows[:40]                       # 40×40 余弦是毫秒级；全量没必要
    if len(sample) >= 2:
        vecs = [k._embed(r["body"]) for r in sample]
        from .embed import cosine
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                max_sim = max(max_sim, cosine(vecs[i], vecs[j]))

    arousal = sum(float(r.get("arousal") or 0.0) for r in rows) / len(rows)
    ids = [r["id"] for r in rows]
    ph = ",".join("?" * len(ids))
    use = k.db.execute(
        f"SELECT coalesce(sum(access_count),0) FROM heat WHERE raw_id IN ({ph})",
        ids).fetchone()[0] or 0
    return round(new_entities * (1.0 - max_sim) * (0.5 + arousal)
                 * (1.0 + min(int(use), 40) / 10.0), 3)


def register_candidates(k, *, days: int = 90, min_count: int = 3,
                        min_common: int = 2) -> dict:
    """候选 → 登记一步完成（人确认后执行；不自动跑）。

    `mk schemas` 只列候选、`mk schema-build <编号>` 一次登记一个，中间要人工
    抄编号。这里把"够格的候选"一次登记完：同类 ≥3 条、共同元素 ≥2 个。
    同名已登记过的跳过——重复登记不会让图式更真，只会多一份摘要。
    """
    cands = k.schema_candidates(days=days)
    made, skipped = [], []
    for c in cands:
        if c["count"] < min_count or len(c["common"]) < min_common:
            skipped.append(c["cluster"])
            continue
        # 主题命名：跳过与已选 token 字面重叠的（"人工/工智/智能"同源碎片）
        pick: list[str] = []
        for w in c["common"]:
            if all(not set(w) & set(p) for p in pick):
                pick.append(w)
            if len(pick) == 2:
                break
        topic = "、".join(pick) or f"簇{c['cluster']}"
        exists = k.db.execute(
            "SELECT 1 FROM digest WHERE kind='schema' AND period=? "
            "AND superseded_at IS NULL", (topic,)).fetchone()
        if exists:
            skipped.append(c["cluster"])
            continue
        schema = {"topic": topic,
                  "steps": (c["sequence"][0] if c["sequence"] else []),
                  "common": c["common"], "variants": [], "version": 1}
        sid = k.register_schema(topic, schema, c["sources"])
        made.append({"cluster": c["cluster"], "topic": topic, "id": sid,
                     "sources": len(c["sources"])})
    return {"registered": made, "skipped": skipped, "candidates": len(cands)}


def nest_schemas(k, *, min_shared: int = 2, min_group: int = 2) -> dict:
    """G2 schema 嵌套：共享 ≥2 个骨架 token 的图式 → 收敛出父图式。

    图式有两处存货，都得认（ponytail: 单一函数吃两种行，不建统一视图）：
      · schema_node（abstract 落的，slots.fixed）——子行可写 parent_id；
      · digest kind='schema'（register_schema / schemas --build 落的，
        body 里"共同元素：a、b、c"）——父行也落 digest，链接写进 body。
    幂等：父 period = "meta:token、token"，已存在就跳过。
    """
    import json as _json
    import re as _re
    from itertools import combinations as _comb

    toks: dict[str, set] = {}
    node_ids: dict[str, str] = {}          # token源 id → schema_node 行（可设 parent）
    conf: dict[str, float] = {}
    label: dict[str, str] = {}

    for r in k.db.execute("SELECT id, scope_key, slots, confidence FROM schema_node"):
        try:
            sl = _json.loads(r["slots"] or "{}")
        except ValueError:
            continue
        fixed = set(sl.get("fixed") or {}) | set(sl.get("common") or [])
        fixed = {t for t in fixed if lex.is_content(t) and len(t) > 1}
        if len(fixed) >= 2:
            toks[r["id"]] = fixed
            node_ids[r["id"]] = r["id"]
            conf[r["id"]] = float(r["confidence"] or 0.0)
            label[r["id"]] = r["scope_key"]

    # 双写后的同一图式（schema_node 与 digest 各一行，2026-11-24 起
    # register_schema 双写）：以 schema_node 行为准，digest 侧跳过同名，
    # 否则 nest_schemas 把孩子数算成两倍（v79-④ 实测 children=4）。
    dual = {label[i] for i in toks if i in label}
    for r in k.db.execute(
            "SELECT id, period, body FROM digest "
            "WHERE kind='schema' AND superseded_at IS NULL "
            "AND period NOT LIKE 'meta:%'"):
        if r["period"] in dual:
            continue
        line = next((ln for ln in (r["body"] or "").splitlines()
                     if ln.startswith("共同元素")), "")
        toks_d = {t.strip() for t in _re.split(r"[、：]", line)[1:] if t.strip()}
        toks_d = {t for t in toks_d if lex.is_content(t) and len(t) > 1}
        if len(toks_d) >= 2:
            toks[r["id"]] = toks_d
            conf[r["id"]] = 0.5
            label[r["id"]] = r["period"]

    parent_of = {i: i for i in toks}

    def find(x):
        while parent_of[x] != x:
            parent_of[x] = parent_of[parent_of[x]]
            x = parent_of[x]
        return x

    # 混型键：schema_node.id 是 TEXT sha、digest.id 是 INTEGER rowid——
    # sorted() 直接排会 TypeError（评测 D 在双源库上踩到）。按 str 排。
    for a, b in _comb(sorted(toks, key=str), 2):
        if len(toks[a] & toks[b]) >= min_shared:
            parent_of[find(a)] = find(b)

    groups: dict[str, list] = {}
    for i in sorted(toks, key=str):
        groups.setdefault(find(i), []).append(i)

    made = []
    for members in groups.values():
        if len(members) < min_group:
            continue
        shared = set.intersection(*(toks[i] for i in members))
        if len(shared) < min_shared:
            continue
        shared_s = sorted(shared)
        scope = "meta:" + "、".join(shared_s[:3])
        dup = k.db.execute(
            "SELECT id FROM digest WHERE period=? AND kind='schema' "
            "AND superseded_at IS NULL", (scope,)).fetchone()
        if dup:
            continue
        kids = "、".join(label[i] for i in members)
        cur = k.db.execute(
            "INSERT INTO digest(period,level,kind,body,sources,reps,built_at) "
            "VALUES(?,3,'schema',?,?,?,?)",
            (scope,
             f"# 父图式：{scope}\n共享骨架：{'、'.join(shared_s)}\n"
             f"子图式：{kids}\n共同元素：{'、'.join(shared_s)}",
             _json.dumps(members, ensure_ascii=False),
             _json.dumps(members[:5], ensure_ascii=False), now()))
        made.append({"parent": cur.lastrowid, "scope": scope,
                     "children": len(members), "shared": shared_s})
        # schema_node 子行顺手上 parent_id（digest 子行没有这列，链接已在 body）
        node_kids = [node_ids[i] for i in members if i in node_ids]
        if node_kids:
            k.db.execute(
                "UPDATE schema_node SET parent_id=? "
                "WHERE id IN (%s) AND parent_id IS NULL" % ",".join("?" * len(node_kids)),
                [scope] + node_kids)
    return {"parents": made}


def registered_coverage(k, rows: list[dict] | None = None, *, days: int = 90,
                       limit: int = 300, min_match: float = 0.6) -> dict:
    """**已登记**图式对当前语料的覆盖率。

    为什么单独算：`abstract()` 的 coverage 是"**本次**抽出的结构覆盖了多少行"。
    只跑一次、或这次没抽出新结构时它天然是 0，读起来像"抽象什么都没干"——
    评估里就踩过这个口径（登记了图式，coverage 仍 0.0）。
    这里量的是"库里已有的图式能解释多少条"：fixed 命中 ≥60% 就算被覆盖。

    min_match=0.6：与 `abstract()` 的成员判据（0.4）不同——那是"够格当成员"，
    这是"这条能不能被这个图式解释"，要求多数骨架词在场。
    """
    if rows is None:
        rows = _scope_rows(k, None, days=days, limit=limit)
    import re as _re
    schemas: list[set] = []
    for r in k.db.execute("SELECT slots FROM schema_node"):
        try:
            fixed = set(json.loads(r["slots"]).get("fixed") or {})
        except (ValueError, TypeError):
            continue
        if fixed:
            schemas.append(fixed)
    # 人工登记的图式存在 digest（kind='schema'），没有 slots，只有一行
    # 「共同元素：a、b、c」——把它当作松骨架一起算，否则"登记了却覆盖 0"。
    for r in k.db.execute(
            "SELECT body FROM digest WHERE kind='schema' AND superseded_at IS NULL"):
        line = next((ln for ln in (r["body"] or "").splitlines()
                     if ln.startswith("共同元素")), "")
        toks = [x.strip() for x in _re.split(r"[、：]", line)[1:] if x.strip()]
        if len(toks) >= 2:
            schemas.append(set(toks))
    covered = 0
    for r in rows:
        toks = set(tokenize(r["body"]))
        if any(len(f & toks) / len(f) >= min_match for f in schemas):
            covered += 1
    return {"schemas": len(schemas), "rows": len(rows), "covered": covered,
            "ratio": round(covered / max(1, len(rows)), 3)}


def abstract(k, scope: str | None = None, *, force: bool = False,
             days: int = 90, limit: int = 300, eps: float = 0.5,
             min_samples: int = 3) -> dict:
    """从同类条目抽公共槽位结构，写 schema_node。

    两种模式：
      scope 给定  → 该范围内**一个**结构（最大的簇），其余算反例（过度归纳监控）
      scope 为空  → 全批聚类，每簇一个结构（scope_key=auto:<特有词>，反例未知记 0）

    force=False 时受 info_gain ≥ abstract.min_gain 约束（abstract.on 已于
    2026-11-29 转正删除——图式浮现由信息增益判据决定，不由配置决定）。
    """
    if not force:
        g = info_gain(k, scope)
        thr = float(k.kv_get("abstract.min_gain", "6.0") or 6.0)
        if g < thr:
            return {"skipped": f"info_gain {g} < {thr}", "info_gain": g}

    rows = _scope_rows(k, scope, days=days, limit=limit)
    if len(rows) < min_samples:
        return {"skipped": f"只有 {len(rows)} 条，同类事件 ≥{min_samples} 条才会浮现"}

    vecs = [k._embed(r["body"]) for r in rows]
    labels, ncl = dbscan_cosine(vecs, eps=eps, min_samples=min_samples)
    by_label: dict[int, list[dict]] = {}
    for r, lab in zip(rows, labels):
        if lab >= 0:
            by_label.setdefault(lab, []).append(r)
    if not by_label:
        return {"skipped": "没有 ≥3 条的相似簇（DBSCAN 全判噪声）"}

    bg = [tokenize(r["body"]) for r in rows]
    out = []
    clusters = sorted(by_label.items(), key=lambda x: -len(x[1]))
    if scope:                               # 一个 scope 只留一个结构
        clusters = clusters[:1]

    for lab, items in clusters:
        slots = _structure_map([it["body"] for it in items])
        if not slots or not slots["fixed"]:
            continue                        # 没有公共结构就没有 schema
        # 反例判定看**结构**不看聚类：DBSCAN 在短中文上会被一个高频词（"星火"）
        # 拉高整体相似度，把结构不符的条目也吸进簇。成员必须真的共享 fixed 骨架。
        fit = [it for it in items if match(it["body"], slots) >= 0.4]
        if len(fit) < min_samples:
            continue
        if scope:
            key = scope
            counter = len(rows) - len(fit)  # 同 scope 里结构不符的条目（含噪声）
        else:
            toks = [tokenize(it["body"]) for it in fit]
            top = next((t for t, _ in ctfidf(toks, bg)
                        if t and not all(c in _stop() for c in t)), f"簇{lab}")
            key = f"auto:{top}"
            counter = 0                     # 自动模式的 scope 边界未知，不谎报反例
        sid, updated = _upsert(k, key, slots, [it["id"] for it in fit], counter)
        out.append({"id": sid, "scope": key, "support": len(fit),
                    "counter": counter, "updated": updated})

    covered = sum(x["support"] for x in out)
    return {"schemas": out,
            # 本次新抽出/更新的结构覆盖（旧口径，保留给已有调用方）
            "coverage": round(covered / len(rows), 3),
            # 库里**已登记**的图式对这批语料的覆盖（这才是"抽象到底覆盖了多少"）。
            # 注意用的是**全量窗口**，不是本次 scope 的成员——否则 scope 一收窄，
            # 覆盖率必然 1.0，等于自己跟自己比。
            "registered": registered_coverage(k, days=days, limit=limit),
            "rows": len(rows), "info_gain": info_gain(k, scope)}


def match(body: str, slots: dict) -> float:
    """图式一致性 congruence（D1 预留接口：下一轮 gate 接它，本轮只实现）。

    = 正文命中的 fixed 结构词 / fixed 总数。0..1。
    为什么不做加权：fixed 里每个词的地位本该由系统性决定（Gentner），
    但没有标注数据前，等权是最不撒谎的假设。
    """
    fixed = set((slots or {}).get("fixed") or {})
    if not fixed:
        return 0.0
    return round(len(fixed & set(tokenize(body))) / len(fixed), 3)


def complete(slots: dict, partial: list[str]) -> dict:
    """遮槽补全：给部分词，schema 说缺了什么（阶段0 验收 T1 的测试对象）。

    返回两栏：
      missing_fixed  模板里应有、输入里没有的结构词（按支撑度排序）
      var            上下文命中时的候选值（每组按频率排序，取前 3）
    这是"可生成模板"的最小兑现（Spens & Burgess 2023）：
    能重建缺失部分，才叫图式；只能检索原文，那叫索引。
    """
    partial_set = set(partial or [])
    fixed = (slots or {}).get("fixed") or {}
    missing = [t for t, _ in sorted(fixed.items(), key=lambda x: -x[1])
               if t not in partial_set]
    var = {}
    for ctx, vals in ((slots or {}).get("var") or {}).items():
        if ctx == "^" or ctx in partial_set:
            var[ctx] = list(vals)[:3]
    return {"missing_fixed": missing, "var": var}

def split(k, scope: str, *, min_group: int = 3) -> dict:
    """把一个图式按"区分词"一分为二（结构学习 L1）。

    为什么需要：counter 只会把置信度压低，不会让系统**分出**一个新类别。
    人遇到例外不是"把旧规则调低一点"，而是"这类事其实是两种"。

    判据（不用 counter，因为它分不出例外）：
      找一个词，使得含它的和含不含它的两组**各自都能抽出结构**，
      且两个结构的 fixed 差异最大（contrast 高）。这就是"区分词"。

    做法：parent 原地变成较大组的结构（scope_key 不变，读者不用改），
    较小组写成 `scope#token` 的新图式。幂等：已有同名子图式就跳过。
    """
    from .util import tokenize
    row = k.db.execute(
        "SELECT id,slots,members,support FROM schema_node WHERE scope_key=?",
        (scope,)).fetchone()
    if not row:
        return {"skipped": f"没有这个图式：{scope}"}
    # 只在自己的成员里分。用 scope LIKE 会把已经分出去的子图式又捞回来，
    # 结果每次 split 都在同一批数据上反复切（实测：第二次切出"星火#迟交"）。
    import json as _json
    try:
        mids = [m for m in _json.loads(row["members"]) if m]
    except (ValueError, TypeError):
        mids = []
    if len(mids) < 2 * min_group:
        return {"skipped": f"成员只有 {len(mids)} 条，分不成两组（每组 ≥{min_group}）"}
    ph = ",".join("?" * len(mids))
    rows = [dict(r) for r in k.db.execute(
        f"SELECT id,body,captured_at FROM raw WHERE id IN ({ph}) "
        "AND deleted_at IS NULL AND valid_until IS NULL", mids)]
    if len(rows) < 2 * min_group:
        return {"skipped": f"只有 {len(rows)} 条，分不成两组（每组 ≥{min_group}）"}

    import re as _re
    toks = {}
    for r in rows:
        ts = set(k._content_tokens(r["body"]))
        # 再补 2–6 字的连续汉字串：切词只有 bigram 时，"提前交付"会被切出
        # "提前/前交/交付"，挑区分词可能挑到"前交"这种半截词。加上长串候选，
        # 同一批行的候选里优先用最长的那个当名字。
        ts |= set(_re.findall(r"[\u4e00-\u9fff]{2,6}", r["body"] or ""))
        toks[r["id"]] = ts
    by_token: dict[str, set[str]] = {}
    for rid, ts in toks.items():
        for t in ts:
            if lex.is_content(t) and t not in lex.STOP_TERMS:
                by_token.setdefault(t, set()).add(rid)
    # 行集合完全相同的候选只留最长的（名字更好读），剩下的丢掉
    best_name: dict[frozenset, str] = {}
    for t, ids in by_token.items():
        key = frozenset(ids)
        cur = best_name.get(key)
        if cur is None or len(t) > len(cur):
            best_name[key] = t
    counts = {t: len(ids) for ids, t in
              ((ids, t) for ids, t in ((k2, v) for k2, v in best_name.items()))}

    best = None
    for tok, cnt in counts.items():
        if cnt < min_group or len(rows) - cnt < min_group:
            continue
        if (k.db.execute("SELECT 1 FROM schema_node WHERE scope_key IN (?,?)",
                         (f"{scope}#{tok}", f"{scope}#!{tok}")).fetchone()):
            continue
        a = [r for r in rows if tok in toks[r["id"]]]
        b = [r for r in rows if tok not in toks[r["id"]]]
        sa, sb = _structure_map([r["body"] for r in a]), _structure_map([r["body"] for r in b])
        if not sa or not sb or not sa["fixed"] or not sb["fixed"]:
            continue
        fa, fb = set(sa["fixed"]), set(sb["fixed"])
        contrast = 1.0 - len(fa & fb) / max(1, len(fa | fb))
        score = round(contrast * min(len(a), len(b)), 3)
        if best is None or score > best[0]:
            best = (score, tok, a, b, sa, sb, contrast)

    if not best:
        return {"skipped": "没有能把样本分成两个**都成立**的结构的词"}

    score, tok, a, b, sa, sb, contrast = best
    if len(a) >= len(b):            # 大的留在 parent（scope_key 不变）
        big, small, sbig, ssmall = a, b, sa, sb
        small_has = False
    else:
        big, small, sbig, ssmall = b, a, sb, sa
        small_has = True
    # 子图式的名字必须说明它是哪一边：含这个词写 `#词`，不含写 `#!词`。
    # 否则"星火#提前"里坐着的其实是没有"提前"的那 4 条，读起来完全反了。
    child_key = f"{scope}#{tok}" if small_has else f"{scope}#!{tok}"
    # counter 记 0：刚分出来的两组内部还没有反例。把"另一组"记成反例会
    # 把两个子图式的置信度一起压死（实测 0.29 / 0.43），等于刚分完就判死刑。
    cid, _ = _upsert(k, child_key, ssmall, [r["id"] for r in small], 0)
    _upsert(k, scope, sbig, [r["id"] for r in big], 0)
    # v28：显式嵌套——子图式记父指针（名字里的 # 只是约定，指针才是结构）
    k.db.execute("UPDATE schema_node SET parent_id=? WHERE id=?", (row["id"], cid))
    k._journal("schema_split", "schema_node", row["id"],
               after={"token": tok, "child": child_key,
                      "big": len(big), "small": len(small)})
    return {"token": tok, "contrast": round(contrast, 3), "score": score,
            "parent": scope, "parent_support": len(big),
            "child": child_key, "child_id": cid,
            "child_support": len(small)}


def _fixed_set(slots_json: str) -> set:
    try:
        return set(json.loads(slots_json).get("fixed") or {})
    except (ValueError, TypeError):
        return set()


def merge(k, a: str | None = None, b: str | None = None, *,
          min_overlap: float = 0.5, min_group: int = 3) -> dict:
    """把两个同构图式归并成一个（结构学习 L1 的另一半，COBWEB Fisher 1987）。

    背景：split 只会往下分，图式只会增殖不会归并。人脑巩固是双向的——
    例外积累时分两类，共性确认时合一类（整合 vs 分化）。

    开源参考（借算法不引包，同 transitions 的做法）：
      COBWEB 的 merge 算子 + 范畴效用（Gluck & Corter 1985）：
      合并后对两组成员的预测效用不能变差，否则不合。
      现成实现 concept_formation（MacLellan & Harpstead，MIT）是增量逐条建树；
      我们是离线批处理，两个图式已存在，只需两步判据：
        ① 结构重叠：fixed 的 Jaccard ≥ min_overlap（候选门槛）
        ② 效用不降：并集成员重抽的结构对**两组**各 ≥min_group 条成立
           （重抽的 60% 频率门槛天然只留公共骨架——交集）

    迟滞：split 在"区分词"处切（contrast 高 ⇒ Jaccard 低），merge 只在
    Jaccard ≥0.5 处合，两阈值之间是无人区——split/merge 不会互相抵消。
    外加硬禁令：父子（# 前缀或 parent_id 相连）永不合。

    用法：merge(k) 自动扫全库取最相似的一对；merge(k, a) 给 a 找搭档；
    merge(k, a, b) 显式合并指定对。三种模式同一套判据，显式也不放水。
    """
    rows = [dict(r) for r in k.db.execute(
        "SELECT id,scope_key,slots,members,support,counter,parent_id "
        "FROM schema_node")]
    by_key = {r["scope_key"]: r for r in rows}

    def related(x, y) -> bool:
        return (y["scope_key"].startswith(x["scope_key"] + "#") or
                x["scope_key"].startswith(y["scope_key"] + "#") or
                y["parent_id"] == x["id"] or x["parent_id"] == y["id"])

    def sim(x, y) -> float:
        fa, fb = _fixed_set(x["slots"]), _fixed_set(y["slots"])
        if not fa or not fb:
            return 0.0
        return len(fa & fb) / len(fa | fb)

    if a or b:
        ra = by_key.get(a or b or "")
        if not ra:
            return {"skipped": f"找不到图式：{a or b}"}
        rb = by_key.get(b) if b else None
        if b and not rb:
            return {"skipped": f"找不到图式：{b}"}
        if rb is not None:
            if ra["id"] == rb["id"]:
                return {"skipped": "同一个图式"}
            if related(ra, rb):
                return {"skipped": "父子图式不合并（分裂与合并不互相抵消）"}
        else:
            best = None
            for y in rows:
                if y["id"] == ra["id"] or related(ra, y):
                    continue
                s = sim(ra, y)
                if s >= min_overlap and (best is None or s > best[0]):
                    best = y
            if best is None:
                return {"skipped": f"{ra['scope_key']} 没有重叠 ≥{min_overlap} 的搭档"}
            rb = best
    else:
        best = None
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                x, y = rows[i], rows[j]
                if related(x, y):
                    continue
                s = sim(x, y)
                if s >= min_overlap and (best is None or s > best[0]):
                    best = (s, x, y)
        if not best:
            return {"skipped": f"没有 fixed 重叠 ≥{min_overlap} 的图式对",
                    "checked": len(rows)}
        ra, rb = best[1], best[2]
    if sim(ra, rb) < min_overlap:
        return {"skipped": f"结构重叠 {sim(ra, rb):.2f} < {min_overlap}（不是一类，不合）",
                "similarity": round(sim(ra, rb), 3)}

    def _members(r) -> list[str]:
        try:
            return [m for m in json.loads(r["members"]) if m]
        except (ValueError, TypeError):
            return []

    ma, mb = _members(ra), _members(rb)
    union = list(dict.fromkeys(ma + mb))
    ph = ",".join("?" * len(union))
    bodies = {r["id"]: r["body"] for r in k.db.execute(
        f"SELECT id,body FROM raw WHERE id IN ({ph})", union)}
    merged_slots = _structure_map([bodies[i] for i in union if i in bodies])
    if not merged_slots or not merged_slots["fixed"]:
        return {"skipped": "合并后抽不出公共结构（两组其实不同类）"}

    # 效用判据：合并结构必须对两组各 ≥min_group 条仍然成立
    fit_a = [m for m in ma if m in bodies and match(bodies[m], merged_slots) >= 0.4]
    fit_b = [m for m in mb if m in bodies and match(bodies[m], merged_slots) >= 0.4]
    if len(fit_a) < min_group or len(fit_b) < min_group:
        return {"skipped": "合并结构罩不住两组（效用判据不过，不合）",
                "fit": [len(fit_a), len(fit_b)]}

    # 成员全体入册，不合的不撒谎——记成反例（过度归纳监控本来就干这个）
    fit_ids = set(fit_a) | set(fit_b)
    counter = ra["counter"] + rb["counter"] + sum(
        1 for i in union if i not in fit_ids)
    t = now()
    sur, gone = (ra, rb) if ra["support"] >= rb["support"] else (rb, ra)
    k.db.execute(
        "UPDATE schema_node SET slots=?, members=?, support=?, counter=?, "
        "confidence=?, updated_at=? WHERE id=?",
        (json.dumps(merged_slots, ensure_ascii=False),
         json.dumps(union, ensure_ascii=False), len(union), counter,
         _confidence(len(union), counter), t, sur["id"]))
    k.db.execute("DELETE FROM schema_node WHERE id=?", (gone["id"],))
    k.db.execute("UPDATE schema_node SET parent_id=? WHERE parent_id=?",
                 (sur["id"], gone["id"]))
    k._journal("schema_merge", "schema_node", sur["id"],
               after={"merged": [ra["scope_key"], rb["scope_key"]],
                      "absorbed": gone["scope_key"], "support": len(union),
                      "counter": counter,
                      "similarity": round(sim(ra, rb), 3),
                      "before": [ra["support"], rb["support"]]})
    return {"merged": [ra["scope_key"], rb["scope_key"]],
            "kept": sur["scope_key"], "absorbed": gone["scope_key"],
            "support": len(union), "counter": counter,
            "similarity": round(sim(ra, rb), 3),
            "fit": [len(fit_a), len(fit_b)]}


def chain(k, scope: str, *, depth: int = 4) -> list[dict]:
    """从子到父取一串图式 slots（嵌套链，最多 depth 层，防环）。

    split 只造一层，链长通常 ≤2；depth 是防御性上限，不是功能。
    """
    out = []
    row = k.db.execute(
        "SELECT id,slots,parent_id FROM schema_node WHERE scope_key=?",
        (scope,)).fetchone()
    seen: set[str] = set()
    while row is not None and row["id"] not in seen and len(out) < depth:
        seen.add(row["id"])
        try:
            out.append(json.loads(row["slots"]))
        except (ValueError, TypeError):
            break
        if not row["parent_id"]:
            break
        row = k.db.execute(
            "SELECT id,slots,parent_id FROM schema_node WHERE id=?",
            (row["parent_id"],)).fetchone()
    return out


def complete_deep(k, scope: str, partial: list[str]) -> dict:
    """遮槽补全（嵌套版）：子图式缺的槽位由父图式兜底。

    人脑的上位范畴效应：具体图式缺细节时用更抽象的图式补——
    "提前交付"想不起来时，至少知道"开了会"。子的槽位优先，
    父的只补缺（父不覆盖子的证据——更具体的总是更可信）。
    无父节点时行为与 complete 完全一致（嵌套是增益不是依赖）。
    """
    merged: dict = {"fixed": {}, "var": {}, "invariants": []}
    for slots in chain(k, scope):
        for t, c in (slots.get("fixed") or {}).items():
            merged["fixed"].setdefault(t, c)
        for ctx, vals in (slots.get("var") or {}).items():
            merged["var"].setdefault(ctx, list(vals))
        if not merged["invariants"]:
            merged["invariants"] = list(slots.get("invariants") or [])
    return complete(merged, partial)


def generate(k, scope: str, n: int = 1, *, seed: int | None = None,
             evaluator=None) -> dict:
    """从图式造完整的新实例（阶段 26；complete 是"补缺"，这是"着装"）。

    与 divergent.generate 的分工：那边单槽替换（一步一个联想，进候选池）；
    这里**多槽同时换**——成员句里所有 var 值一起重采样，得到一个
    "同类事件下一次可能的样子"。全程只用图式里真实出现过的值，
    fixed 骨架一个字不动。

    不写库：造出来的是想象，不是记忆（voice 的 imagine 通道自行取用）。
    评估借 divergent._evaluate——生成器不许给自己打分，evaluator 可注入
    （测试负对照：全 0 评估器应滤掉一切）。
    ponytail: 字符串 replace 换槽在重复词面时会换错位置——由
    "结果必须不在库里 + 独立评估"兜底；要精确槽位对齐等有 NER 再说。
    """
    import random

    from . import divergent as dv
    row = k.db.execute(
        "SELECT id,scope_key,slots,members FROM schema_node WHERE scope_key=?",
        (scope,)).fetchone()
    if not row:
        return {"skipped": f"没有这个图式：{scope}"}
    try:
        slots = json.loads(row["slots"])
        members = [m for m in json.loads(row["members"]) if m]
    except (ValueError, TypeError):
        return {"skipped": "图式数据损坏（slots/members 不是合法 JSON）"}
    var = {c: [v for v in vs if v]
           for c, vs in (slots.get("var") or {}).items()}
    var_values = {v for vs in var.values() for v in vs}
    # 可换性预检：值必须在**同池**里有一个同型的别的取值才算槽位。
    # 单值池换不出变体——硬编一个"新值"就是撒谎，宁可如实说造不了。
    swappable = {v for vs in var.values() for v in vs
                 if any(dv._compatible(v, x) for x in vs if x != v)}
    if not var_values or not swappable:
        return {"skipped": "var 池不足：没有可换的槽位值（每槽至少两个同型取值）"}
    ph = ",".join("?" * len(members))
    bodies = [r["body"] for r in k.db.execute(
        f"SELECT body FROM raw WHERE id IN ({ph}) "
        "AND deleted_at IS NULL AND valid_until IS NULL", members) if r["body"]]
    if not bodies:
        return {"skipped": "成员都不在了（图式成了空壳）"}
    existing = {r["body"] for r in k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL")}
    rng = random.Random(seed if seed is not None else int(_dt(now()).timestamp()))
    ev = evaluator or dv._evaluate
    pool_vecs = [k._embed(r["body"]) for r in k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL "
        "ORDER BY captured_at DESC LIMIT 60")]
    terms = dv._open_terms(k)
    cat = {"slots": slots, "var": var, "id": row["id"], "scope": scope}

    created: list[dict] = []
    seen: set[str] = set()
    for _ in range(max(40, n * 8)):            # 尝试上限：凑不满 n 就如实少给
        canvas = rng.choice(bodies)
        swap_map: dict[str, str] = {}
        for t in tokenize(canvas):
            if t in swappable and t not in swap_map:
                # 候选 = **所有**含这个词的池的并集（每个值都有真实出现证据）。
                # 只看第一个命中池会把"5"锁死在"西厅"池里换不成"3"——
                # 上下文分组是统计口径，不是类型边界；同型即可互換。
                cands: list[str] = []
                _seen: set[str] = set()
                for vs in var.values():
                    for v in vs:
                        if v in _seen or not dv._compatible(t, v):
                            continue
                        _seen.add(v)
                        cands.append(v)
                if cands:
                    swap_map[t] = rng.choice(cands)
        if not swap_map:
            continue
        new_body = canvas
        for old, new in swap_map.items():
            new_body = new_body.replace(old, new, 1)
        if new_body == canvas or new_body in existing or new_body in seen:
            continue
        seen.add(new_body)
        m = ev(k, new_body, cat, pool_vecs, terms)
        if m.get("score", 0) <= 0:
            continue
        created.append({"claim": new_body,
                        "swap": [f"{o}→{w}" for o, w in swap_map.items() if o != w],
                        "canvas": canvas, "schema_id": row["id"],
                        "members": members[:3], **m})
        if len(created) >= n:
            break
    return {"scope": scope, "created": created, "kept": len(created)}
