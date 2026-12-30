"""自我模型（路线 E1）：身份五元组，每项可反查出处。

为什么不用 LLM 自述：自我描述必须**能落到库里的表**——人（person_model）、
常做的事（schema_node）、承诺（promise）、身体（body.state）。没有依据的
自我断言一律"还没想清楚"（E3 门在 voice 里接）。

快照存 kv（当前）+ journal（历史）——30 天 diff 从 journal 读，不建新表。
ponytail: 不做价值观推理，"在意的事"先用常处理的图式顶——有真价值观
语料再升级。
"""
import json
import re
from datetime import timedelta

from .util import _dt, now

# 评价式自我（F11）：「我是什么样的人」靠重复行为/兑现率/偏好，不靠自述。
# 三条规则都要求 ≥2 条证据，凑不够就闭嘴——诚实门优先于覆盖率。
_TRAIT_MARKS = ("总是", "常常", "经常", "每次", "老是", "习惯了", "又")
_PREF_RE = re.compile(r"(?:更喜欢|偏爱|偏愛|喜欢|爱)([^\s，。,.；;、！？!?：:]{1,8})")
_PREF_TAIL = ("的", "了", "吧", "啊", "呢")


def _toks(k, body: str) -> set[str]:
    fn = getattr(k, "_content_tokens", None)
    if fn is not None:
        return set(fn(body or ""))
    from .util import tokenize
    return {t for t in tokenize(body or "") if len(t) > 1}


def _raw_rows(k) -> list[dict]:
    try:
        return [dict(r) for r in k.db.execute(
            "SELECT id, body FROM raw WHERE deleted_at IS NULL")]
    except Exception:
        return []


def _trait_from_schema(k, limit: int = 3) -> list[dict]:
    """从图式归纳（abstraction 的 schema_node）提炼"我常做什么"。

    为什么需要（2026-11-26 体检 g9）：`_trait_repeat` 要求记忆里有"总是/每次"
    这类**自述标记**，但实测 372 条记忆里只有 1 条——人不会天天说"我总是"。
    而 schema_node 是他自己行为统计出来的（support=99 就是 99 次经历），
    这才是"我是什么样的人"该有的证据来源（Bem 1972 自我知觉：
    人通过观察自己的行为推断自己是谁）。
    """
    try:
        rows = [dict(r) for r in k.db.execute(
            "SELECT scope_key, support, confidence FROM schema_node "
            "WHERE support >= 5 ORDER BY (support * confidence) DESC LIMIT ?",
            (limit,))]
    except Exception:
        return []
    out = []
    for r in rows:
        scope = (r.get("scope_key") or "").replace("、", "·")
        if not scope:
            continue
        sup = int(r.get("support") or 0)
        out.append({
            "text": f"我常在这件事上打转：「{scope}」（{sup} 次经历里反复出现）",
            "basis": [{"id": f"schema:{r['scope_key']}"}],
            "support": sup,
        })
    return out


def _trait_repeat(k, rows: list[dict]) -> list[dict]:
    """重复行为：带"总是/每次/…"标记，且内容词与另 ≥2 条 raw 交集 ≥2。"""
    toks = {r["id"]: _toks(k, r["body"]) for r in rows}
    out, seen = [], set()
    for r in rows:
        body = r["body"] or ""
        if not any(m in body for m in _TRAIT_MARKS):
            continue
        base = toks.get(r["id"]) or set()
        if len(base) < 2:
            continue
        kin = [o["id"] for o in rows
               if o["id"] != r["id"] and len(base & (toks.get(o["id"]) or set())) >= 2]
        if len(kin) < 2:                       # 证据 <2 条 → 不产出（不编）
            continue
        ids = tuple(sorted([r["id"]] + kin[:2]))
        if ids in seen:
            continue
        seen.add(ids)
        short = min((r["body"] or "" for i in ids
                     for r in rows if r["id"] == i), key=len)[:40]
        out.append({"text": f"我常这样：{short}", "basis": list(ids)})
    return out


def _trait_promises(k) -> list[dict]:
    """承诺兑现率：done/total ≥0.6 → 会办到；≤0.4 → 常拖着。total<2 不说。"""
    try:
        rows = [dict(r) for r in k.db.execute(
            "SELECT id, status FROM promise")]
    except Exception:
        return []                              # 表不存在 → 跳过
    ids = [r["id"] for r in rows]
    total = len(rows)
    done = sum(1 for r in rows if r["status"] == "done")
    if total < 2:
        return []
    rate = done / total
    if rate >= 0.6:
        text = f"我说的事大多会办到（{done}/{total}）"
    elif rate <= 0.4:
        text = f"我答应的事常拖着（{done}/{total}）"
    else:
        return []
    return [{"text": text, "basis": ids}]


def _trait_preference(k, rows: list[dict]) -> list[dict]:
    """偏好：同一"喜欢/偏爱/…"句式的对象词出现 ≥2 次 → 我偏爱 X。"""
    groups: dict[str, list[str]] = {}
    for r in rows:
        body = r["body"] or ""
        m = _PREF_RE.search(body)
        if not m:
            continue
        obj = m.group(1).strip().rstrip("".join(_PREF_TAIL))
        if len(obj) < 1 or len(obj) > 8:
            continue
        groups.setdefault(obj, []).append(r["id"])
    return [{"text": f"我偏爱 {obj}", "basis": ids}
            for obj, ids in groups.items() if len(ids) >= 2]


def _traits(k, limit: int = 5) -> list[dict]:
    rows = _raw_rows(k)
    out = (_trait_from_schema(k)          # 行为统计出来的（证据最硬）
           + _trait_repeat(k, rows) + _trait_promises(k)
           + _trait_preference(k, rows))
    # 诚实门：basis 为空一律不产出（describe 也不该为它编出处）
    return [t for t in out if t.get("basis")][:limit]


def _persons(k, limit: int = 3) -> list[dict]:
    try:
        from . import person
        return [{"text": f"常打交道的人里有「{m['name']}」（{m['based_on']} 条记忆里出现过）",
                 "name": m["name"],           # 供 journal digest 直接用，不再从文本反解
                 "basis": [{"id": f"person:{m['name']}"}]}
                for m in person.models(k)[:limit] if int(m.get("based_on") or 0) > 0]
    except Exception:
        return []


def _values(k, limit: int = 3) -> list[dict]:
    rows = k.db.execute(
        "SELECT scope_key, support, confidence FROM schema_node "
        "WHERE support >= 2 ORDER BY (support * confidence) DESC LIMIT ?",
        (limit,)).fetchall()
    return [{"text": f"经常处理「{r['scope_key']}」这类事（{r['support']} 条经历，"
                     f"把握 {float(r['confidence']):.2f}）",
             "basis": [{"id": f"schema:{r['scope_key']}"}]}
            for r in rows]


def _promises(k, limit: int = 2) -> list[dict]:
    open_rows = [dict(r) for r in k.db.execute(
        "SELECT id, what FROM promise WHERE status='open' "
        "ORDER BY made_at DESC LIMIT ?", (limit,))]
    n_done = k.db.execute(
        "SELECT count(*) c FROM promise WHERE status='done'").fetchone()["c"]
    items = [{"text": f"答应过的还没了结 {len(open_rows)} 件"
                      + (f"，最近的是「{open_rows[0]['what'][:24]}」" if open_rows else ""),
              "basis": [{"id": r["id"]} for r in open_rows]}]
    if n_done:
        items.append({"text": f"兑现过 {n_done} 件承诺",
                      "basis": [{"id": "promise:done"}]})
    return items


def _body(k) -> dict:
    try:
        from . import body
        st = body.state(k)
        return {"text": (f"身体基线：疲劳 {st['fatigue']:.2f}、警觉 {st['alertness']:.2f}"
                         f"、心情 {st.get('valence', 0.0):+.2f}"),
                "basis": []}                     # 读时现算，没有 raw 出处
    except Exception:
        return {"text": "身体状态还没记录", "basis": []}


def snapshot(k) -> dict:
    """身份五元组的当前快照（全部可反查，除身体是现算的）。"""
    n = k.db.execute(
        "SELECT count(*) c, min(captured_at) a, max(captured_at) b "
        "FROM raw WHERE deleted_at IS NULL").fetchone()
    return {
        "at": now(),
        "memory": {"count": n["c"], "span": [n["a"], n["b"]]},
        "persons": _persons(k),
        "values": _values(k),
        "promises": _promises(k),
        "traits": _traits(k),
        "body": _body(k),
    }


def _digest(snap: dict) -> dict:
    """从本轮已算好的快照抽内容级指纹（不重复查询）。

    计数只回答"多了几条"，说不出"换成了谁/什么"；digest 存名字与
    前 30 字，diff 才报得出 removed/added。
    """
    return {
        "persons": [p["name"] for p in snap.get("persons") or [] if p.get("name")][:8],
        "values": [(i.get("text") or "")[:30] for i in snap.get("values") or []][:8],
        "promises": [(i.get("text") or "")[:30] for i in snap.get("promises") or []][:8],
        "traits": [(i.get("text") or "")[:30] for i in snap.get("traits") or []][:8],
    }


def update(k) -> dict:
    """每日快照：kv 存当前，journal 存历史（diff 的原料）。"""
    snap = snapshot(k)
    k.kv_set("self.model", json.dumps(snap, ensure_ascii=False))
    k._journal("self_model", "kv", None,
               after={"persons": len(snap["persons"]),
                      "values": len(snap["values"]),
                      "promises": len(snap["promises"]),
                      "traits": len(snap["traits"]),
                      "digest": _digest(snap)})
    return snap


def load(k) -> dict | None:
    raw = k.kv_get("self.model")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


def diff(k, days: float = 30) -> dict:
    """两个快照之间变了的字段（从 journal 读，可回答"你最近变了什么"）。"""
    cut = (_dt(now()) - timedelta(days=days)).isoformat(timespec="seconds")
    rows = [dict(r) for r in k.db.execute(
        "SELECT at, after FROM journal WHERE op='self_model' AND at >= ? "
        "ORDER BY at", (cut,))]
    if len(rows) < 2:
        return {"changed": [], "snapshots": len(rows)}
    try:
        a = json.loads(rows[0]["after"] or "{}")
        b = json.loads(rows[-1]["after"] or "{}")
    except ValueError:
        return {"changed": [], "snapshots": len(rows)}
    da = a.get("digest") if isinstance(a.get("digest"), dict) else None
    db_ = b.get("digest") if isinstance(b.get("digest"), dict) else None
    changed = [f for f in ("persons", "values", "promises", "traits")
               if a.get(f) != b.get(f)]
    examples: dict[str, dict] = {}
    if da and db_:
        for f in ("persons", "values", "promises", "traits"):
            old, new = da.get(f) or [], db_.get(f) or []
            removed = [x for x in old if x not in set(new)][:3]
            added = [x for x in new if x not in set(old)][:3]
            if (removed or added):
                examples[f] = {"removed": removed, "added": added}
                if f not in changed:       # 条数不变、内容换了也要报
                    changed.append(f)
    return {"changed": changed, "snapshots": len(rows),
            "from": rows[0]["at"], "to": rows[-1]["at"], "examples": examples}


def livelihood(k) -> dict | None:
    """谋生维度 —— 从证据推导，不写死。

    节点由 discovery 并行写入 kv `identity.livelihood`：
        {"activity","strength","evidence_n","evidence":[raw_id],"currency","at"}
    没有节点 / 证据不够（一致性 < 0.55）→ None（身份降级，宁可不说）。
    """
    raw = k.kv_get("identity.livelihood")
    if not raw:
        return None
    try:
        d = raw if isinstance(raw, dict) else json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(d, dict):
        return None
    activity = str(d.get("activity") or "").strip()
    if not activity:
        return None
    try:
        strength = float(d.get("strength") or 0.0)
    except (TypeError, ValueError):
        strength = 0.0
    if strength < 0.55:                    # 身份降级：一致性不足就不认
        return None
    evidence = [str(x) for x in (d.get("evidence") or [])]
    try:
        n = int(d.get("evidence_n") or len(evidence))
    except (TypeError, ValueError):
        n = len(evidence)
    # 活动名在 journal 里是 id（trade），说出口要用人话（做交易）。
    act_label = activity
    try:
        from . import world as _w
        act_label = _w.label(activity) or activity
    except Exception:
        pass
    # 换世界（2026-11-26 迁移）：旧世界的谋生节点不删——降级成"以前"，
    # 带上时间口径说出来；它是一段记忆，不是身份。
    current = True
    try:
        from . import world as _w
        current = str(d.get("world") or _w.DEFAULT_WORLD) == _w.current_id(k)
    except Exception:
        pass
    prefix = "" if current else "以前"
    return {"text": f"我{prefix}靠{act_label}谋生（{n} 条证据，一致性 {strength:.0%}）",
            "basis": [{"id": i} for i in evidence],
            "strength": round(strength, 3), "activity": activity,
            "activity_label": act_label, "current": current}


_ASPECTS = (
    (("什么样的人", "什么人", "性格", "我是个"), "traits"),
    (("朋友", "常和谁", "打交道", "的人"), "persons"),
    (("价值观", "在意", "重要的事", "常做"), "values"),
    (("承诺", "答应"), "promises"),
    (("身体", "累不累", "精神"), "body"),
    (("谋生", "靠什么", "靠啥", "职业", "干什么", "做什么工作"), "livelihood"),
)


def describe(k, text: str = "") -> dict:
    """按问句挑一个侧面；挑不出/没数据 → 空（voice 会诚实说还没想清楚）。"""
    snap = load(k)
    if snap is None:
        snap = update(k)
    liv = livelihood(k)                    # 谋生是独立证据节点，不进快照
    aspect = None
    low = text or ""
    for marks, key in _ASPECTS:
        if any(m in low for m in marks):
            aspect = key
            break
    # "什么样的人"是总问题：没有特质证据时退回全说（老行为，别让新侧面
    # 把已有的人/事/承诺挤掉）。其它侧面保持"没据就空"的诚实门。
    if aspect == "traits" and not snap.get("traits"):
        aspect = None
    if aspect == "livelihood":
        items = [liv] if liv else []
    elif aspect is None:
        # 全说：人/事/承诺/特质/身体/谋生，凑足"是什么样的人"的回答
        items = (snap["persons"] + snap["values"] + snap["promises"]
                 + snap.get("traits", []) + [snap["body"]])
        if liv:                            # 只有"全说"才带谋生，不硬塞单侧面
            items = items + [liv]
    else:
        items = snap.get(aspect, [])
    items = [i for i in items if i.get("text")]
    basis = [b for i in items for b in (i.get("basis") or [])]
    return {"items": items, "basis": basis, "at": snap["at"]}


# ── 闭环 2（2026-11-29）：睡前回顾"今天我改了哪些看法" ─────────────
# "犯错会改正"在自我概念层的体现：改正不只是数据库里的标记（view_changed），
# 还要成为他自己知道的事。人会想"我今天改了什么主意"，想完才睡得着。
# 只读派生（judge 表 → 叙事文本）+ kv/journal 落痕，不建新表、不改 judge。
def review_corrections(k, days: int = 1) -> dict:
    """扫最近 days 天有 ≥2 条判断且结论不同的记忆，产出叙事并落痕。

    · 没有 → text="今天没有改看法。"（诚实门：没改就不编）
    · 有 → "今天我改了 N 个想法：关于「X」我从 A 改成 B；…"
    """
    from datetime import datetime, timedelta, timezone
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(
        timespec="seconds")
    rows = k.db.execute(
        "SELECT raw_id, COUNT(*) c FROM judge WHERE at>=? "
        "GROUP BY raw_id HAVING c>=2", (since,)).fetchall()
    out = []
    for r in rows:
        js = k.db.execute(
            "SELECT stance, reason FROM judge WHERE raw_id=? ORDER BY at",
            (r["raw_id"],)).fetchall()
        if len(js) < 2:
            continue
        prev, last = js[-2], js[-1]
        if ((prev["stance"] or "") == (last["stance"] or "")
                and (prev["reason"] or "") == (last["reason"] or "")):
            continue
        body = k.db.execute("SELECT body FROM raw WHERE id=?",
                            (r["raw_id"],)).fetchone()
        out.append({
            "snippet": ((body["body"] if body else "") or "")[:24],
            "from": (prev["reason"] or prev["stance"] or "")[:20],
            "to": (last["reason"] or last["stance"] or "")[:20],
        })
    if out:
        head = f"我改了 {len(out)} 个想法："
        text = head + "；".join(
            f"关于「{o['snippet']}」从「{o['from']}」改成「{o['to']}」"
            for o in out[:3])
    else:
        text = "今天没有改看法。"
    k.kv_set("self.review.latest", text)
    k._journal("self_review", "kv", None,
               after={"changed": len(out), "text": text[:200]})
    return {"changed": len(out), "text": text}
