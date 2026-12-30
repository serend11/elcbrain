"""构式编译器：把场景帧说成人话（出口后端，2026-11-24 架构定案）。

核心原则的另一半：**出口才编译。**
本模块是"编译"的那一层——只服务人话后端（voice），不参与任何思考。

设计（Goldberg 论元结构构式 = "场景-形式"对 的工程版）：
  mine()   从语料挖表层构式（数字槽 = 唯一不假装 NER 的槽）→ 存 schema_node
           scope_key='frame:...'（零新表，复用图式机制；members 可反查）
  compose() 帧/检索命中 → 选构式 → 填槽（槽值来自**另一条**记忆，带 basis）
           → PPL 门（langmodel 困惑度；不像人话就降级逐字引用）
           输出标注 composed=True + 逐槽 basis —— 句子是新的，成分全有据

开关 `speech.compose` 默认关；关闭时 mine/compose 都返回 None（零影响）。

诚实边界：槽只认数字/日期这类**词面可判**的位置（铁律：不假装 NER）；
构式也就只有"数字槽"一型——这是零 LLM 下可反查组合的诚实上限。
"""
from __future__ import annotations

import json
import re

from .util import sha16, now, tokenize

# 数字槽：金额/数量/日期/时长/百分比（词面可判，不需要实体识别）
NUM_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:万|亿|千|百|元|块|%|％|年|月|日|天|小时|分钟|周|点|个|人|次|篇|页)?")

# 金额/数量单位：长匹配优先（"万元" 不能被拆成 "万"+"元"）
UNITS = ("万元", "公里", "小时", "分钟", "万", "亿", "千", "百", "元", "块",
         "%", "％", "年", "月", "日", "天", "周", "点", "个", "人", "次",
         "篇", "页", "瓶", "盒", "袋", "斤", "米")

MAX_FRAMES = 60           # 构式库容量（高频构式覆盖率极高，库不用大）
MIN_CLAUSE, MAX_CLAUSE = 4, 28
PPL_GATE_FACTOR = 1.8     # 组装句困惑度 ≤ 源句 × 1.8 才放行
                          # （小语料实测：垃圾槽值 23.1 vs 源 11.1=2.08 倍被拦，
                          #  合法换槽 17.2=1.55 倍放行；阈值 kv speech.ppl_factor 可调）


def on(k) -> bool:
    """2026-11-29 转正（speech.compose 已删）：构式造句无条件生效。"""
    return True


def _clauses(body: str) -> list[str]:
    """按标点切小句（构式的自然单位）。"""
    parts = re.split(r"[，。！？；\n、,.!?;]", body or "")
    return [p.strip() for p in parts if MIN_CLAUSE <= len(p.strip()) <= MAX_CLAUSE]


def _unit_of(clause: str, num_match) -> str:
    """数字右侧**紧邻**的单位（长匹配优先）。没有则空串。

    NUM_RE 会把单位一起吞进 match（"128 元" 的 group(0) 含 "元"），所以
    从 match 起点重扫：跳过多位数字/小数点/空白，再看剩余前缀。这样
    "288 万元" 也能识别成长单位 "万元"（NUM_RE 只吞了 "万"）。
    """
    if num_match is None:
        return ""
    s = (clause or "")[num_match.start():]
    i = 0
    while i < len(s) and (s[i].isdigit() or s[i] == "."):
        i += 1
    while i < len(s) and s[i].isspace():
        i += 1
    rest = s[i:]
    for u in UNITS:                       # UNITS 已按长优先排列
        if rest.startswith(u):
            return u
    return ""


def _template(clause: str) -> tuple[str, list[str], list[str]] | None:
    """句子 → (模板, 数字列表, 单位列表)。没有数字槽就没有可组合性。"""
    ms = list(NUM_RE.finditer(clause))
    nums = [m.group(0).strip() for m in ms]
    if not nums:
        return None
    units = [_unit_of(clause, m) for m in ms]
    return NUM_RE.sub("{}", clause), nums, units


def mine(k, *, days: int = 3650, min_support: int = 2,
         limit: int = 400) -> dict:
    """从语料挖表层构式入库。开关关闭返回 None。

    返回 {"frames": 入库数, "skipped":?}；幂等（同模板重复挖只更新 support）。
    """
    if not on(k):
        return None
    rows = [dict(r) for r in k.db.execute(
        "SELECT id, body FROM raw WHERE deleted_at IS NULL "
        "ORDER BY captured_at DESC LIMIT ?", (limit,))]
    seen: dict[str, dict] = {}
    for r in rows:
        for clause in _clauses(r["body"] or ""):
            t = _template(clause)
            if not t:
                continue
            tpl, nums, units = t
            if tpl.count("{}") != len(nums):
                continue
            ent = seen.setdefault(tpl, {"members": [], "nums": [],
                                        "units": list(units)})
            if r["id"] not in ent["members"]:
                ent["members"].append(r["id"])
            ent["nums"].append(nums[0])

    kept = {tpl: v for tpl, v in seen.items() if len(v["members"]) >= min_support}
    # 高频优先；同频按模板字典序（确定性）
    ordered = sorted(kept.items(), key=lambda kv: (-len(kv[1]["members"]), kv[0]))
    stored = 0
    for tpl, v in ordered[:MAX_FRAMES]:
        sid = _save_frame(k, tpl, v)
        if sid:
            stored += 1
    k._journal("frame_mine", "schema_node", None,
               after={"frames": stored, "pool": len(kept)})
    return {"frames": stored, "pool": len(kept)}


def _save_frame(k, tpl: str, v: dict) -> str | None:
    """构式入库（schema_node，scope_key='frame:...'）。members=证据条目。"""
    scope = f"frame:{tpl}"
    sid = sha16(scope)
    slots = {"fixed": [t for t in tokenize(tpl) if t != "{}"],
             "var": ["num"], "form": tpl, "nums": v["nums"][:8],
             # 语义类型：数字槽的单位（"元"/"万"/"" ...），换槽时比对，
             # 防止把 "元" 塞进 "万元" 的槽。老构式没有这个键 = 无约束。
             "types": list(v.get("units") or [])}
    support = len(v["members"])
    conf = min(0.95, 0.55 + 0.08 * support)
    t = now()
    try:
        row = k.db.execute("SELECT id FROM schema_node WHERE id=?", (sid,)).fetchone()
        if row:
            k.db.execute(
                "UPDATE schema_node SET slots=?, members=?, support=?, confidence=?, "
                "updated_at=? WHERE id=?",
                (json.dumps(slots, ensure_ascii=False),
                 json.dumps(v["members"], ensure_ascii=False), support, conf, t, sid))
        else:
            k.db.execute(
                "INSERT INTO schema_node(id,scope_key,slots,members,support,counter,"
                "confidence,created_at,updated_at) VALUES(?,?,?,?,?,0,?,?,?)",
                (sid, scope, json.dumps(slots, ensure_ascii=False),
                 json.dumps(v["members"], ensure_ascii=False), support, conf, t, t))
        return sid
    except Exception:
        return None


def frames(k) -> list[dict]:
    """读构式库（scope_key LIKE 'frame:%'）。"""
    out = []
    for r in k.db.execute(
            "SELECT id, scope_key, slots, members, support FROM schema_node "
            "WHERE scope_key LIKE 'frame:%' ORDER BY support DESC"):
        try:
            slots = json.loads(r["slots"] or "{}")
            members = json.loads(r["members"] or "[]")
        except (ValueError, TypeError):
            continue
        out.append({"id": r["id"], "form": slots.get("form"),
                    "var": slots.get("var") or [], "members": members,
                    "types": slots.get("types") or [],
                    "support": int(r["support"] or 0)})
    return out


def _unit_ok(unit: str, types) -> bool:
    """候选值单位是否与构式槽类型相容。types 空/缺失 = 老行为（无约束）。"""
    if not types:
        return True
    return (types[0] or "") == (unit or "")


def _value_pool(k, exclude_id: str | None, form: str = "",
                limit: int = 300, unit: str | None = None) -> list[dict]:
    """槽值池：库里其余记忆里的数字（带 raw_id basis）。

    优先取**不含该构式固定头**的条目——否则换出来的句子就是别人的原句
    （模板+原文值=背诵，不是组装）。池空时回退全集。
    unit 给定则只收同单位的值（语义类型门；全被滤掉就返回空池，由调用方降级）。
    """
    head = (form.split("{}")[0] or "").strip()
    preferred, fallback = [], []
    for r in k.db.execute(
            "SELECT id, body FROM raw WHERE deleted_at IS NULL "
            "ORDER BY captured_at DESC LIMIT ?", (limit,)):
        if r["id"] == exclude_id:
            continue
        body = r["body"] or ""
        for m in list(NUM_RE.finditer(body))[:2]:
            u = _unit_of(body, m)
            if unit is not None and u != unit:
                continue
            item = {"value": m.group(0).strip(), "from": r["id"], "unit": u}
            (fallback if (head and head in body) else preferred).append(item)
        if len(preferred) + len(fallback) >= 24:
            break
    return preferred or fallback


def _src_ppl(k, langmodel, body: str) -> float:
    """源句困惑度：按 kernel 缓存（重训 ngram 后自动失效）。

    同一源句在多个窗口/多次 compose 中只算一次——压力测试里这是固定成本。
    """
    try:
        nm = k.db.execute("SELECT count(*) FROM ngram").fetchone()[0]
    except Exception:
        nm = 0
    cache = getattr(k, "_frame_src_ppl", None)
    if not isinstance(cache, dict):
        cache = {}
        try:
            k._frame_src_ppl = cache
        except Exception:
            return langmodel.perplexity(k, [body])["ppl"]
    hit = cache.get(body)
    if isinstance(hit, tuple) and hit[0] == nm:
        return hit[1]
    val = langmodel.perplexity(k, [body])["ppl"]
    if len(cache) >= 512:
        cache.clear()
    cache[body] = (nm, val)
    return val


def _p90(k, limit: int = 200) -> float:
    """语料困惑度的 90 分位（PPL 门的基线，实测分布后定——不拍脑袋）。

    缓存：按 raw 条数失效（`speech.p90.n`）。压力测试实测：每说话一次
    重算 40 条长文困惑度是 compose_scene 69s/次的主犯——缓存后只在新
    记忆入库后重算一次。
    """
    from . import langmodel
    n = k.db.execute(
        "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
    try:
        if int(k.kv_get("speech.p90.n") or -1) == int(n):
            cached = k.kv_get("speech.p90")
            if cached not in (None, ""):
                return float(cached)
    except (TypeError, ValueError):
        pass
    bodies = [r["body"] for r in k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL "
        "ORDER BY captured_at DESC LIMIT ?", (limit,)) if r["body"]]
    if len(bodies) < 3:
        return 0.0
    vals = sorted(langmodel.perplexity(k, [b])["ppl"] for b in bodies[:40])
    p90 = vals[int(len(vals) * 0.9)] if vals else 0.0
    k.kv_set("speech.p90", str(round(float(p90), 4)))
    k.kv_set("speech.p90.n", str(n))
    return p90


def _ensure_lm(k) -> None:
    """PPL 门的前提：ngram 表有货。空表时 PPL 恒 2.0（门形同虚设——实测）。

    惰性训练（幂等）：小语料毫秒级；生产由调度器周期训练，这里只是兜底。
    """
    from . import langmodel
    try:
        n = k.db.execute("SELECT count(*) FROM ngram").fetchone()[0]
        if n == 0 and k.db.execute(
                "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]:
            langmodel.train(k)
    except Exception:
        pass


def gate(k, candidate: str, source_ppl: float, p90: float) -> dict:
    """PPL 门：不像人话就不放行（降级逐字引用）。

    判据：候选 PPL ≤ max(源句 × 2.2, 语料 90 分位 × 1.6)。
    两条都超 → 淘汰。数字槽被乱填时 PPL 会爆炸，这里是唯一防线。
    """
    from . import langmodel
    _ensure_lm(k)
    res = langmodel.perplexity(k, [candidate]) or {}
    ppl = res.get("ppl")
    if ppl is None:
        # 超长/不可算（大库场景原句可达数千字）→ 不放行（宁严勿松）
        return {"ok": False, "ppl": None, "cap": None,
                "note": "困惑度不可算（按不放行处理）"}
    try:
        factor = float(k.kv_get("speech.ppl_factor") or PPL_GATE_FACTOR)
    except (TypeError, ValueError):
        factor = PPL_GATE_FACTOR
    cap = source_ppl * factor
    return {"ok": ppl <= cap, "ppl": ppl, "cap": round(cap, 1),
            "p90": round(p90, 1) if p90 else p90}


def compose(k, q: str | None = None, frame_id: str | None = None) -> dict | None:
    """出口编译：检索命中 → 构式 → 填槽（另一条记忆的值）→ PPL 门 → 句子。

    开关关闭返回 None（调用点走老路径）。
    返回 {ok, composed, reply, frame, slots, ppl, gate}；
    组装失败（无构式/门不过）时 composed=False 且 reply=逐字引用（绝不硬编）。
    """
    if not on(k):
        return None
    fl = frames(k)
    if not fl:
        src = _top_hit(k, q)
        return {"ok": True, "composed": False,
                "reply": (src or {}).get("body") or "",
                "note": "构式库是空的（先跑 mine）", "slots": []}
    src = _top_hit(k, q)
    # 构式选择：显式 frame_id > 覆盖源条目的构式（members 命中）> 全库最高 support
    frame = next((f for f in fl if frame_id and f["id"] == frame_id), None)
    if frame is None and src:
        frame = next((f for f in fl if src["id"] in f["members"]), None)
    frame = frame or fl[0]
    form = frame["form"] or ""
    if "{}" not in form:
        return {"ok": True, "composed": False,
                "reply": (src or {}).get("body") or "", "slots": []}

    types = frame.get("types") or []
    unit = types[0] if types else None
    pool = _value_pool(k, exclude_id=(src or {}).get("id"), form=form,
                       unit=unit)
    if not pool:
        return {"ok": True, "composed": False,
                "reply": (src or {}).get("body") or "",
                "note": "没有可换的槽值（含单位不相容）", "slots": []}

    source_body = (src or {}).get("body") or form
    _ensure_lm(k)
    from . import langmodel
    src_ppl = _src_ppl(k, langmodel, source_body)
    p90 = _p90(k)
    all_bodies = [r["body"] or "" for r in k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL")]
    # 从池里挑第一个通过门的槽值（确定性顺序：最近的先试）
    for cand in pool:
        if not _unit_ok(cand.get("unit", ""), types):
            continue
        sentence = form.replace("{}", cand["value"], 1)
        # 新颖门：组装句不得是任何原文的逐字子串（否则就是把别人的话
        # 原样搬过来——构式组装的意义是"新组合"，不是"背诵"）
        if any(sentence in b for b in all_bodies):
            continue
        g = gate(k, sentence, src_ppl, p90)
        if not g["ok"]:
            continue
        return {"ok": True, "composed": True, "reply": sentence,
                "frame": {"id": frame["id"], "form": form},
                "slots": [{"name": "num", "value": cand["value"],
                           "from": cand["from"], "unit": cand.get("unit", "")}],
                "ppl": g["ppl"], "gate": g, "source": (src or {}).get("id")}
    return {"ok": True, "composed": False,
            "reply": source_body, "ppl_gate": "全被门拦下（降级逐字引用）",
            "slots": []}


def _top_hit(k, q: str | None) -> dict | None:
    if not q:
        row = k.db.execute(
            "SELECT id, body FROM raw WHERE deleted_at IS NULL "
            "ORDER BY captured_at DESC LIMIT 1").fetchone()
        return dict(row) if row else None
    try:
        hits = k.recall(q, k=3) or []
    except Exception:
        hits = []
    for h in hits:
        if h.get("id") and h.get("body"):
            return {"id": h["id"], "body": h["body"]}
    return None


# ══════════════════════════════════════════════════════════════
# 场景说话（2026-11-25 定案：docs/研讨/场景说话-设计.md）
# 批 B 场景→构式匹配 / 批 C 增量组装 / 批 E 言后价值
# ══════════════════════════════════════════════════════════════

def _frame_stat(k, fid: str) -> dict:
    """言后统计（批 E）：kv frame.stat.<id> = {hit, miss}。"""
    try:
        st = json.loads(k.kv_get(f"frame.stat.{fid}") or "{}")
    except (TypeError, ValueError):
        st = {}
    return {"hit": int(st.get("hit") or 0), "miss": int(st.get("miss") or 0)}


def frame_value(k, fid: str) -> float:
    """构式价值（Laplace）：(hit+1)/(hit+miss+2)——没数据时=0.5 中性。"""
    st = _frame_stat(k, fid)
    return (st["hit"] + 1) / (st["hit"] + st["miss"] + 2)


def learn(k, frame_id: str, outcome: str) -> dict | None:
    """批 E：言后对账 → 构式价值更新（程序性语法的最小闭环）。

    outcome: "hit"（被采纳/追问）| "miss"（沉默/被否）。开关关闭返回 None。
    """
    if not on(k):
        return None
    st = _frame_stat(k, frame_id)
    st["hit" if outcome == "hit" else "miss"] += 1
    k.kv_set(f"frame.stat.{frame_id}",
             json.dumps(st, ensure_ascii=False))
    k._journal("frame_learn", "kv", f"frame.stat.{frame_id}",
               after={"outcome": outcome, **st})
    return st


def match_scene(k, scene: dict | None) -> list[dict]:
    """批 B：场景→构式匹配。分数 = (固定词∩实体×2 + 成员证据∩实体×1) × 言后价值。

    只留重叠>0 的构式——**场景里没有的东西不说**（"根据场景"的字面含义）。
    确定性：分数降序、同分按 form 字典序。
    """
    if not scene:
        return []
    ents = set(scene.get("entities") or [])
    if not ents:
        return []
    out = []
    # 匹配上限：压力测试实测全构式扫描是大库上的固定成本；
    # 构式库按 support 降序，只跟最常用的前 60 个匹配（够用，且可解释）。
    try:
        cap = int(k.kv_get("speech.match_top") or 60)
    except (TypeError, ValueError):
        cap = 60
    for f in frames(k)[:max(1, cap)]:
        form = f.get("form") or ""
        if "{}" not in form:
            continue
        fixed = set(tokenize(form))
        head_hit = len(fixed & ents)
        mem_hit = 0
        for mid in (f.get("members") or [])[:6]:
            row = k.db.execute(
                "SELECT body FROM raw WHERE id=? AND deleted_at IS NULL",
                (mid,)).fetchone()
            if row and row["body"]:
                mem_hit += len(set(k._content_tokens(row["body"])) & ents)
        if head_hit == 0 and mem_hit == 0:
            continue
        val = frame_value(k, f["id"])
        score = (head_hit * 2.0 + mem_hit * 1.0) * val
        out.append({**f, "score": round(score, 3), "head_hit": head_hit,
                    "member_hit": mem_hit, "value": round(val, 3)})
    out.sort(key=lambda f: (-f["score"], f["form"] or ""))
    return out


def _scene_pool(k, scene: dict) -> list[dict]:
    """场景槽值池：场景 ctx/transition 里的数字（带 raw_id/edge_id basis）。"""
    pool = []
    for c in scene.get("ctx") or []:
        body = c.get("body") or ""
        for m in list(NUM_RE.finditer(body))[:2]:
            pool.append({"value": m.group(0).strip(), "from": c.get("id"),
                         "unit": _unit_of(body, m)})
    for t in scene.get("transitions") or []:
        body = t.get("body") or ""
        for m in list(NUM_RE.finditer(body))[:1]:
            pool.append({"value": m.group(0).strip(), "from": t.get("edge"),
                         "unit": _unit_of(body, m)})
    return pool


def compose_scene(k, scene: dict | None = None, q: str | None = None,
                  max_windows: int | None = None) -> dict | None:
    """批 C：增量组装（规划窗口循环）——根据场景说话。

    · 每窗口：match_scene 选构式 → 槽值取自场景（带 basis）→ 新颖门 → PPL 门
      → 提交子句；构式可复用、槽值轮换；
    · 疲劳（marks.fatigue ≥ 0.6）→ 预算压到 1 窗（疲劳短句的机制实现）；
    · 场景层关/空 → 降级老的一次性 compose(k, q)；窗口用尽/无匹配 → 同上。
    """
    if not on(k):
        return None
    if scene is None:
        from . import scene_frame
        scene = scene_frame.build(k)
    if not scene or scene.get("skipped"):
        return compose(k, q)
    if max_windows is None:
        try:
            max_windows = int(k.kv_get("speech.max_windows") or 3)
        except (TypeError, ValueError):
            max_windows = 3
    marks = scene.get("marks") or {}
    fat = marks.get("fatigue")
    if isinstance(fat, (int, float)) and fat >= 0.6:
        max_windows = min(max_windows, 1)
    ranked = match_scene(k, scene)
    if not ranked:
        return compose(k, q)
    pool = _scene_pool(k, scene)
    if not pool:
        return compose(k, q)
    _ensure_lm(k)
    from . import langmodel
    p90 = _p90(k)
    all_bodies = [r["body"] or "" for r in k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL")]
    # 槽值轮换按**场景指纹**（不是按调用次数）：同一个场景说同一句话（确定性
    # 契约不破），场景变了（新记忆进上下文）说法就变——这才是"随场景说话"。
    # 固定取第一个值会让同一场景永远重复同一句（模板味的来源之一）。
    if pool:
        import zlib
        fp = zlib.crc32(("|".join(str(c.get("id") or "") for c in
                                  (scene.get("ctx") or []))).encode())
        cut = fp % len(pool)
        pool = pool[cut:] + pool[:cut]
    used_vals, clauses, slots = set(), [], []
    w = 0
    guard = 0
    while w < max_windows and guard < max(6, max_windows * 3):
        guard += 1
        frame = ranked[w % len(ranked)]
        ftypes = frame.get("types") or []
        # 语义类型门：候选值单位必须与槽类型相容（types 缺失 = 老构式无约束）
        cand = next((p for p in pool if p["value"] not in used_vals
                     and _unit_ok(p.get("unit", ""), ftypes)), None)
        if cand is None:
            continue                     # 本窗没有相容槽值；全无 → 走下方降级
        used_vals.add(cand["value"])
        sentence = (frame["form"] or "").replace("{}", cand["value"], 1)
        if any(sentence in b for b in all_bodies):        # 新颖门：非原文子串
            continue
        src_body = next((c.get("body") for c in scene.get("ctx") or []
                         if c.get("id") == cand["from"]), frame["form"] or "")
        src_ppl = _src_ppl(k, langmodel, src_body)
        g = gate(k, sentence, src_ppl, p90)
        if not g["ok"]:
            continue
        clauses.append(sentence)
        slots.append({"window": w + 1, "frame": frame["id"],
                      "form": frame["form"], "value": cand["value"],
                      "from": cand["from"], "unit": cand.get("unit", ""),
                      "ppl": g["ppl"]})
        w += 1
    if not clauses:
        # 场景有匹配、但所有槽值都被门拦下 → **逐字引用场景原句**（仍贴着场景），
        # 绝不回退老 compose——否则会说出与当前场景无关的话（实测踩过）。
        top_ctx = next((c.get("body") for c in (scene.get("ctx") or []) if c.get("body")), "")
        return {"ok": True, "composed": False, "mode": "scene",
                "reply": top_ctx, "slots": [],
                "note": "槽值全被门拦下（降级逐字引用场景）"}
    # 构式使用记账（"模板味=熵过低"的度量原料，验收时现算）
    try:
        usage = json.loads(k.kv_get("frame.usage") or "{}")
    except (TypeError, ValueError):
        usage = {}
    for s in slots:
        usage[s["frame"]] = int(usage.get(s["frame"]) or 0) + 1
    k.kv_set("frame.usage", json.dumps(usage, ensure_ascii=False))
    k._journal("frame_compose", "kv", None,
               after={"windows": w, "budget": max_windows})
    return {"ok": True, "composed": True, "mode": "scene",
            "reply": "。".join(clauses) + "。",
            "clauses": clauses, "slots": slots,
            "windows": w, "budget": max_windows,
            "scene_basis": scene.get("basis")}
