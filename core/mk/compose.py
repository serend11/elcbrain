"""组合性与学会学习（阶段 32，发育蓝图待建清单第 6 项，Lake 要素③）。

Lake et al. 2017 的第三要素：**组合性 + learning-to-learn**——
新概念 = 已知原语的组合；少量样本快速泛化靠"把学过的结构搬到新场景"。
人脑对应：Gentner 的结构映射（structure-mapping, 1983）——类比不是
表面相似，是**关系结构的对齐**；而我们能做的最诚实的零 LLM 版本：
  原语     = 在 ≥2 个图式里都出现的**有序**片段（从成员原文 + fixed 骨架挖），
             它证明"这个子结构被复用过"——组合性的最小证据；
  compose  = 跨域借值：A 的骨架 + B 的槽位值 → 新实例（标注[造的]，不写库）；
  transfer = 迁移先验：新域还没长出图式时，用命中原语的**来源图式**
             给它补全——"没学过，但见过同样的结构"。

分工（别和邻居重复）：
  divergent.generate  单槽替换，进候选池（一步联想）
  abstraction.generate 多槽重采样（同类事件的下一个样子）
  本模块 compose       **跨图式**借值 + 报告共享原语（两个概念的杂交）
  本模块 transfer      **跨域**先验补全（少样本新域）

诚实边界：原语是词面有序片段，不是语法结构（无句法分析器）；
compose 借的值必须有真实出现证据（B 的 var 池），transfer 的补全只是
**建议**（provisional，不写 raw、不发规则卡）。
"""
from __future__ import annotations

import json

from .util import now, tokenize

MIN_DF = 2          # 原语至少被两个图式复用
MAXLEN = 3          # 片段最长 3 个 token（再长就不是"原语"是句子了）


# ---------------------------------------------------------------- 原语

def extract(k, *, min_df: int = MIN_DF, maxlen: int = MAXLEN) -> dict:
    """从所有图式里挖结构原语 → primitive 表（可重建层，每次全量重写）。

    片段来源：成员原文的 token 序列（保序）× 该图式的 fixed 集合
    （只保留结构词——var 值不是骨架，不能当原语）。
    df = 出现在几个图式里；support = 成员句覆盖总数（两份证据分开报）。
    """
    rows = [dict(r) for r in k.db.execute(
        "SELECT scope_key,slots,members FROM schema_node")]
    if not rows:
        return {"skipped": "还没有图式（先 abstract）", "primitives": 0}
    frag_scopes: dict[str, set[str]] = {}
    frag_support: dict[str, int] = {}
    for r in rows:
        try:
            fixed = set(json.loads(r["slots"]).get("fixed") or {})
            members = [m for m in json.loads(r["members"]) if m]
        except (ValueError, TypeError):
            continue
        if not fixed or not members:
            continue
        ph = ",".join("?" * len(members))
        bodies = [x["body"] for x in k.db.execute(
            f"SELECT body FROM raw WHERE id IN ({ph}) AND deleted_at IS NULL",
            tuple(members))][:5]                  # 每图式取样 5 条成员——够挖片段
        seen: set[str] = set()
        for b in bodies:
            toks = tokenize(b)
            for n in range(2, maxlen + 1):
                for i in range(len(toks) - n + 1):
                    frag = toks[i:i + n]
                    if all(t in fixed for t in frag) and any(
                            len(t) >= 2 and not t.isdigit() for t in frag):
                        seen.add(" ".join(frag))
        for key in seen:
            frag_scopes.setdefault(key, set()).add(r["scope_key"])
            frag_support[key] = frag_support.get(key, 0) + 1
    prims = [(key, sorted(sc), frag_support[key])
             for key, sc in frag_scopes.items() if len(sc) >= min_df]
    # 极大优先：长片段信息多；同长按 df、key 排（确定性）
    prims.sort(key=lambda x: (-len(x[0].split()), -len(x[1]), x[0]))
    k.db.execute("DELETE FROM primitive")          # 可重建层：全量重写不叠加
    t = now()
    for key, scopes, sup in prims:
        k.db.execute(
            "INSERT INTO primitive(key,tokens,df,scopes,support,updated_at) "
            "VALUES(?,?,?,?,?,?)",
            (key, json.dumps(key.split(), ensure_ascii=False),
             len(scopes), json.dumps(scopes, ensure_ascii=False), sup, t))
    k.db.commit()
    if prims:
        k._journal("primitive_extract", "primitive", None,
                   after={"primitives": len(prims),
                          "top": [p[0] for p in prims[:5]]})
    return {"primitives": len(prims),
            "top": [{"key": p[0], "df": len(p[1])} for p in prims[:8]]}


def list_all(k, limit: int = 20) -> list[dict]:
    return [dict(r) for r in k.db.execute(
        "SELECT * FROM primitive ORDER BY df DESC, length(key) DESC LIMIT ?",
        (limit,))]


def _shared_primitives(k, a: str, b: str) -> list[str]:
    out = []
    for r in k.db.execute("SELECT key,scopes FROM primitive ORDER BY df DESC"):
        try:
            sc = json.loads(r["scopes"])
        except ValueError:
            continue
        if a in sc and b in sc:
            out.append(r["key"])
    return out


# ---------------------------------------------------------------- 组合

def compose(k, a: str, b: str, *, evaluator=None) -> dict:
    """跨图式组合：A 的骨架 + B 的槽位值 → 一条[造的]新实例。

    借值规则（不撒谎的最小版）：
      ① 只借 B 的 **var 池**里的值（B 里真实出现过，不是硬编）；
      ② 与画布里某个非骨架 token **同型**（divergent._compatible：
         数字换数字、同词尾换词尾）才换；
      ③ 结果必须不在库里；fixed 骨架一个字不动。
    没有共享原语、也没有可借的同型值时拒绝——"不硬拼"是能力。
    评估借 divergent._evaluate（生成器不自评分），不写 raw / 不发卡。
    """
    from . import divergent as dv
    from .abstraction import match

    if a == b:
        return {"skipped": "同一个图式（组合需要两个来源）"}
    rows = {r["scope_key"]: dict(r) for r in k.db.execute(
        "SELECT scope_key,slots,members FROM schema_node WHERE scope_key IN (?,?)",
        (a, b))}
    ra, rb = rows.get(a), rows.get(b)
    if not ra or not rb:
        return {"skipped": f"找不到图式：{a if not ra else b}"}
    try:
        slots_a = json.loads(ra["slots"])
        fixed_a = set(slots_a.get("fixed") or {})
        var_b = {c: [v for v in vs if v]
                 for c, vs in (json.loads(rb["slots"]).get("var") or {}).items()}
    except (ValueError, TypeError):
        return {"skipped": "图式数据损坏（slots 不是合法 JSON）"}
    borrowable = []
    seen_v: set[str] = set()
    for vs in var_b.values():
        for v in vs:
            if v in seen_v or v in fixed_a:
                continue
            if not v.isdigit() and len(v) < 2:
                continue                     # 单字值不借：碎片换出去只会弄乱句子
            seen_v.add(v)
            borrowable.append(v)
    # 画布长度守卫要**先**判：组合针对事件级实例（一句话），不针对文章。
    # 真实语料实测：长文画布换一个词就把句子弄坏（"昨晚轻微失眠"→"夜晚…"），
    # 无句法边界无法定位槽。不硬拼是能力——散文主题簇不适合组合，如实拒绝。
    members_a0 = [m for m in json.loads(ra["members"]) if m]
    ph0 = ",".join("?" * len(members_a0))
    bodies0 = [x["body"] for x in k.db.execute(
        f"SELECT body FROM raw WHERE id IN ({ph0}) "
        "AND deleted_at IS NULL AND valid_until IS NULL", tuple(members_a0))]
    if bodies0:
        longest = max(bodies0, key=len)
        if len(longest) > 120:
            return {"skipped": f"画布太长（{len(longest)} 字符）"
                               "——组合只对事件级短句有意义"}
    if not borrowable:
        return {"skipped": f"「{b}」没有可借的槽位值（var 池空）"}

    members_a = [m for m in json.loads(ra["members"]) if m]
    ph = ",".join("?" * len(members_a))
    bodies = [x["body"] for x in k.db.execute(
        f"SELECT body FROM raw WHERE id IN ({ph}) "
        "AND deleted_at IS NULL AND valid_until IS NULL", tuple(members_a))]
    if not bodies:
        return {"skipped": "来源图式的成员都不在了"}
    canvas = max(bodies, key=lambda x: match(x, slots_a))   # 骨架覆盖最全的画布
    # 只借**一个**槽位值：组合的最小诚实单位是一个原语/一个槽。
    # 真实语料实测：全文所有兼容 token 都换会把长文画布换成一团乱码
    #（"月月月，月月月月…"）——组合不是洗牌。
    swap_map: dict[str, str] = {}
    for t in tokenize(canvas):
        if t in fixed_a or (not t.isdigit() and len(t) < 2):
            continue                            # 单字汉字太容易是虚词碎片，不换
        cands = [v for v in borrowable if v != t and dv._compatible(t, v)]
        if cands:
            swap_map[t] = cands[0]              # 确定性：按 B 的池顺序取第一个
            break
    shared = _shared_primitives(k, a, b)
    if not swap_map and not shared:
        return {"skipped": f"「{a}」与「{b}」没有可复用的共同结构，不硬拼"}
    if not swap_map:
        return {"skipped": f"有共享原语（{shared[0]}）但没有可借的同型值"}

    claim = canvas
    for old, new in swap_map.items():
        claim = claim.replace(old, new, 1)
    existing = {r["body"] for r in k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL")}
    if claim in existing:
        return {"skipped": "拼出来的正好在库里（没造出新东西）"}
    ev = evaluator or dv._evaluate
    pool_vecs = [k._embed(r["body"]) for r in k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL "
        "ORDER BY captured_at DESC LIMIT 60")]
    var_a = {c: list(vs) for c, vs in (slots_a.get("var") or {}).items()}
    sc = ev(k, claim, {"slots": slots_a, "var": var_a, "scope": a},
            pool_vecs, dv._open_terms(k))
    k._journal("compose", "hypothesis", None,
               after={"a": a, "b": b, "swaps": len(swap_map),
                      "shared": shared[:3], "plausibility": sc["plausibility"]})
    return {
        "claim": claim, "skeleton": a, "values_from": b,
        "swaps": [f"{o}→{n}" for o, n in swap_map.items()],
        "shared_primitives": shared[:5],
        "plausibility": sc["plausibility"], "novelty": sc["novelty"],
        "why": (f"骨架来自「{a}」，值借自「{b}」"
                + (f"；两者共享原语「{shared[0]}」" if shared else "")),
        "generated": True,
    }


# ---------------------------------------------------------------- 迁移

def transfer(k, text: str, *, limit: int = 2) -> dict:
    """少样本迁移：新域还没长出图式时，用命中原语的来源图式给它补全。

    与 abstraction.complete 的区别：那边只能用自己的图式补；
    这里新域**没有**图式，先验来自"同样的结构在别的域学到过"。
    输出是**建议**（provisional=True）——不写 raw、不发规则卡。
    没有原语命中就拒绝：不硬套是能力。
    """
    from .abstraction import complete, match
    text = (text or "").strip()
    if not text:
        return {"skipped": "空文本"}
    toks = tokenize(text)
    tset = set(toks)
    hits = []
    for r in k.db.execute(
            "SELECT key,tokens,df,scopes,support FROM primitive "
            "ORDER BY df DESC, length(key) DESC"):
        try:
            frag = json.loads(r["tokens"])
        except ValueError:
            continue
        if set(frag) <= tset:
            hits.append(dict(r))
    if not hits:
        return {"skipped": "没有可复用的已知结构（原语），不硬套"}
    best = hits[0]
    scopes = json.loads(best["scopes"])
    ph = ",".join("?" * len(scopes))
    cands = {r["scope_key"]: dict(r) for r in k.db.execute(
        f"SELECT scope_key,slots FROM schema_node WHERE scope_key IN ({ph})",
        tuple(scopes))}
    if not cands:
        return {"skipped": "原语的来源图式都不在了（等下次 abstract 重建）"}
    src = max(cands.values(),
              key=lambda r: match(text, json.loads(r["slots"])))
    slots = json.loads(src["slots"])
    got = complete(slots, toks)
    k._journal("transfer", "schema_node", None,
               after={"primitive": best["key"], "source": src["scope_key"],
                      "missing": len(got["missing_fixed"])})
    return {
        "primitive": best["key"], "source": src["scope_key"],
        "missing_fixed": got["missing_fixed"][:6],
        "var": got["var"],
        "provisional": True,
        "why": (f"先验来自「{src['scope_key']}」——两边共享原语"
                f"「{best['key']}」；这是建议，不是这段文字里有的事"),
    }
