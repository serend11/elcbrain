"""命题层（M1/M2，2026-12-01）—— 把经历行变成可比较、可推理的结构。

为什么需要它：
  `voice` 现在回答"换前灯花了多少"靠检索 + 模板，比较/因果/时间各自一段
  特判；同一件事换个说法就可能答不上。命题层把**事实**先固定成
  `Predicate + 角色绑定 + Literal（数值 + 单位）`，语言层只做表层实现，
  不再从原文里临场猜数字。

边界（与路线图 M2 一致）：
  · 零 LLM、零新依赖：只用标准库；
  · 不生成新事实：数值/单位/实体只能来自 `experience` 行或调用方给的
    `causal_edge`；缺证据就如实拒答；
  · 不写身份/偏好/DNA：只读经历账本；
  · 写者唯一：本模块不写库（`load` 只读）。

对外 API：
  - `from_experience(row)` / `extract(rows)` / `load(k)`：行 → Prop
  - `compare(k, a, b, ...)`：同单位才比较，异单位拒答
  - `cause(k, subject, ...)`：需 causal_edge 或经历里的因果文本
  - `time(k, a, b, ...)`：before / after / as_of
  - `answer(k, query, ...)`：统一入口，返回
    {"text", "basis", "ops", "confidence", "refused", "reason", "props"}

文献：
  · Fodor & Pylyshyn 1988：思维需要结构化的组合符号，不是词袋；
  · Gentner 1983：比较映射的是关系与量，不是字面相似；
  · Harnad 1990：符号必须接回经验，否则是空转——这里接的是 experience 行。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

# 数字 + 单位（长单位优先，避免「万元」被拆成「万」+「元」）
_UNITS = ("万元", "公里", "小时", "分钟", "秒钟", "秒", "元", "块",
          "万", "亿", "千", "百", "%", "％", "年", "月", "日", "天",
          "周", "点", "个", "人", "次", "篇", "页", "瓶", "盒", "袋",
          "斤", "米", "步", "倍")
NUM_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(" + "|".join(_UNITS) + r")?")
DATE_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z)?)?")
_DATE_ONLY = re.compile(r"\d{4}-\d{1,2}-\d{1,2}")

_ALIAS = {"块钱": "元", "块": "元", "％": "%"}
_MONEY = {"元", "万元"}
_DURATION = {"秒", "秒钟", "分钟", "小时", "天", "周", "月", "年", "日"}
_COUNT = {"个", "人", "次", "篇", "页", "瓶", "盒", "袋", "步"}
_DISTANCE = {"米", "公里"}
_SCALE = {"万", "亿", "千", "百", "倍", "点"}

CAUSE_MARKS = ("因为", "所以", "由于", "导致", "于是", "结果", "才")

_HIGH = ("贵", "多", "大", "高", "长", "远", "重", "快")
_LOW = ("便宜", "少", "小", "低", "短", "近", "轻", "慢")
_COMPARE_MARKS = ("哪个更", "谁更", "谁贵", "谁便宜", "哪个贵", "哪个便宜",
                  "哪个多", "哪个少", "哪个大", "哪个小", "哪个高", "哪个低",
                  "比较", "相比", "对比", "差多少", "贵多少", "便宜多少",
                  "多多少", "少多少")
_TIME_MARKS = ("谁先", "哪个先", "先后", "时间顺序", "什么时候", "哪天",
               "之前", "之后", "截至", "截止", "as of")
_ASOF_RE = re.compile(
    r"(?:截至|截止|到)\s*(\d{4}-\d{1,2}-\d{1,2})(?:\s*为止)?"
    r"|as of\s*(\d{4}-\d{1,2}-\d{1,2})", re.I)


# ---------------------------------------------------------------- 本体
@dataclass(frozen=True)
class Entity:
    """世界里的一个东西（活动/对象/原因句）。"""
    name: str
    kind: str = "thing"


@dataclass(frozen=True)
class Predicate:
    """谓词；`attr` 是比较维度（money/duration/count/...）。"""
    name: str
    attr: str = "value"


@dataclass(frozen=True)
class Role:
    """角色名；用常量 SUBJECT/ACTION/VALUE 等。"""
    name: str


SUBJECT = Role("subject")
ACTION = Role("action")
VALUE = Role("value")
TIME = Role("time")
CAUSE = Role("cause")
EFFECT = Role("effect")


@dataclass(frozen=True)
class Unit:
    """计量单位；`dim` 是维度，比较时先看单位名是否相同。"""
    name: str = ""
    dim: str = "value"


@dataclass(frozen=True)
class Literal:
    """字面量：数值（带单位）或一段证据文本。"""
    value: float | str | None = None
    unit: Unit | None = None
    raw: str = ""

    @property
    def number(self) -> float | None:
        if isinstance(self.value, (int, float)) and not isinstance(
                self.value, bool):
            return float(self.value)
        return None


@dataclass(frozen=True)
class Prop:
    """一条命题：谓词 + 角色绑定 + 证据。"""
    predicate: Predicate
    bindings: tuple[tuple[Role, Entity | Literal], ...] = ()
    literal: Literal | None = None
    evidence: tuple[str, ...] = ()
    confidence: float = 0.5
    at: str = ""
    text: str = ""
    why: str = ""

    def get(self, role_name: str) -> Entity | Literal | None:
        for role, val in self.bindings:
            if role.name == role_name:
                return val
        return None

    @property
    def subject(self) -> Entity | None:
        got = self.get("subject")
        return got if isinstance(got, Entity) else None

    @property
    def entity_names(self) -> tuple[str, ...]:
        out = []
        for _role, val in self.bindings:
            if (isinstance(val, Entity) and val.name
                    and val.kind != "action" and val.name not in out):
                out.append(val.name)
        return tuple(out)

    def view(self) -> dict:
        lit = self.literal
        num = lit.number if lit else None
        return {
            "entity": self.subject.name if self.subject else "",
            "predicate": self.predicate.name,
            "attr": self.predicate.attr,
            "value": num,
            "unit": lit.unit.name if lit and lit.unit else "",
            "raw": lit.raw if lit else "",
            "at": self.at,
            "why": self.why,
            "text": self.text,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
            "entities": list(self.entity_names),
        }


# ---------------------------------------------------------------- 抽取
def _clean(v) -> str:
    return str(v).strip() if v is not None else ""


def _unit(name: str | None) -> Unit | None:
    if not name:
        return None
    n = _ALIAS.get(name, name)
    if n in _MONEY:
        dim = "money"
    elif n in _DURATION:
        dim = "duration"
    elif n in _COUNT:
        dim = "count"
    elif n in _DISTANCE:
        dim = "distance"
    elif n == "%":
        dim = "ratio"
    elif n in _SCALE:
        dim = "number"
    else:
        dim = "value"
    return Unit(n, dim)


def _parse_literal(text: str | None) -> Literal | None:
    """从一段文本里取第一个带单位的数；没有带单位的再取第一个数。"""
    s = str(text or "")
    if not s.strip():
        return None
    s = _DATE_ONLY.sub(" ", s)          # 日期不是量
    first = None
    for m in NUM_RE.finditer(s):
        num, unit = m.group(1), m.group(2)
        lit = Literal(float(num), _unit(unit),
                      raw=m.group(0).strip())
        if unit:
            return lit
        if first is None:
            first = lit
    return first


def _fmt_num(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return str(int(f)) if f.is_integer() else str(f)


def from_experience(row: dict) -> Prop | None:
    """一条 experience 行 → 命题；没有活动/动作就返回 None（不硬造）。"""
    if not isinstance(row, dict):
        return None
    activity = _clean(row.get("activity"))
    action = _clean(row.get("action"))
    if not activity and not action:
        return None
    subject = activity or action
    lit = _parse_literal(row.get("outcome"))
    if lit is None:
        lit = _parse_literal(row.get("observation"))
    if lit is None:
        lit = _parse_literal(row.get("situation"))
    if lit is None:
        # 账本自己的数值字段（reward/actual）也是事实，但 actual=0/1 是输赢
        for key in ("reward", "actual"):
            v = row.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if key == "actual" and float(v) in (0.0, 1.0):
                    continue
                raw = _fmt_num(v)
                lit = Literal(float(v), Unit("", "value"), raw)
                break
    dim = lit.unit.dim if lit and lit.unit else "text"
    if action:
        pred_name = action
    elif dim == "money":
        pred_name = "花费"
    else:
        pred_name = subject
    bindings = [(SUBJECT, Entity(subject))]
    if action and action != subject:
        bindings.append((ACTION, Entity(action, kind="action")))
    if lit is not None:
        bindings.append((VALUE, lit))
    conf = row.get("confidence")
    try:
        conf = float(conf) if conf is not None else 0.5
    except (TypeError, ValueError):
        conf = 0.5
    eid = _clean(row.get("id"))
    return Prop(
        predicate=Predicate(pred_name, dim),
        bindings=tuple(bindings),
        literal=lit,
        evidence=(eid,) if eid else (),
        confidence=max(0.0, min(1.0, conf)),
        at=_clean(row.get("at")),
        text=(_clean(row.get("outcome")) or _clean(row.get("observation"))
              or _clean(row.get("situation"))),
        why=_clean(row.get("why")),
    )


def extract(rows) -> list[Prop]:
    out = []
    for row in rows or []:
        p = from_experience(row)
        if p is not None:
            out.append(p)
    return out


def load(k, *, limit: int = 500, activity: str | None = None) -> list[Prop]:
    """只读 experience 表（表不存在时返回空，不建表、不写库）。"""
    sql = ("SELECT * FROM experience")
    args: list = []
    if activity:
        sql += " WHERE activity=?"
        args.append(activity)
    sql += " ORDER BY at ASC, rowid ASC LIMIT ?"
    args.append(max(0, int(limit)))
    try:
        rows = [dict(r) for r in k.db.execute(sql, tuple(args)).fetchall()]
    except Exception:
        return []
    return extract(rows)


def load_causal(k, *, limit: int = 200) -> list[dict]:
    """读 causal_edge（有 raw 正文就一起取；没有表返回空）。"""
    try:
        rows = k.db.execute(
            "SELECT e.id, e.src_id, e.dst_id, e.marker, e.kind, e.confidence,"
            " s.body AS src_text, d.body AS dst_text"
            " FROM causal_edge e"
            " LEFT JOIN raw s ON s.id=e.src_id"
            " LEFT JOIN raw d ON d.id=e.dst_id"
            " ORDER BY e.confidence DESC LIMIT ?",
            (max(0, int(limit)),)).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


# ---------------------------------------------------------------- 实体匹配
def _bigrams(name: str) -> set[str]:
    if len(name) <= 2:
        return {name} if name else set()
    return {name[i:i + 2] for i in range(len(name) - 1)}


def _name_score(name: str, text: str) -> float:
    if not name or not text:
        return 0.0
    if name in text:
        return 1.0
    bg = _bigrams(name)
    hit = sum(1 for g in bg if g in text)
    return hit / max(1, len(bg))


def _match_names(text: str, props: list[Prop],
                 min_score: float = 0.34) -> list[str]:
    """按在问句里出现的先后，取能对上的实体名（最多保留互不包含的）。"""
    names: list[str] = []
    for p in props:
        for n in p.entity_names:
            if n and n not in names:
                names.append(n)
    scored = []
    for n in names:
        s = _name_score(n, text)
        if s < min_score:
            continue
        pos = text.find(n)
        if pos < 0:
            hits = [text.find(g) for g in _bigrams(n) if g in text]
            pos = min(hits) if hits else 10 ** 6
        scored.append((pos, -s, n))
    scored.sort()
    out: list[str] = []
    for _pos, _neg, n in scored:
        if any(n in m for m in out):
            continue
        out.append(n)
    return out


def _entity_props(props: list[Prop], name: str) -> list[Prop]:
    out = []
    for p in props:
        for n in p.entity_names:
            if n == name or _name_score(name, n) >= 0.34 \
                    or _name_score(n, name) >= 0.99:
                out.append(p)
                break
    return out


def _pick_literal(props: list[Prop], *, attr: str | None = None):
    cands = [p for p in props if p.literal and p.literal.number is not None]
    if not cands:
        return None, None
    cands.sort(key=lambda p: (
        0 if (attr and p.literal and p.literal.unit
              and p.literal.unit.dim == attr) else 1,
        -p.confidence, p.at))
    p = cands[0]
    return p, p.literal


def _basis(props) -> list[dict]:
    out = []
    for p in props:
        for eid in p.evidence:
            out.append({"id": eid, "kind": "experience"})
    return out


def _result(text: str, props=(), *, ops=(), confidence: float = 0.0,
            refused: bool = False, reason: str = "",
            extra_entities=(), allowed_dates=(), query: str = "") -> dict:
    props = list(props)
    entities = []
    for p in props:
        for n in p.entity_names:
            if n and n not in entities:
                entities.append(n)
    for n in extra_entities:
        if n and n not in entities:
            entities.append(n)
    # 证据文本里本来就有的数字（如因果句）也算「命题里的数字」，表层可引用
    allowed_numbers = []
    for s in extra_entities:
        clean = _DATE_ONLY.sub(" ", str(s or ""))
        for m in NUM_RE.finditer(clean):
            allowed_numbers.append(m.group(1))
    dates = list(allowed_dates)
    for p in props:
        if p.at:
            dates.extend([p.at, p.at[:10]])
    return {
        "text": text,
        "basis": _basis(props),
        "ops": list(ops),
        "confidence": round(float(confidence or 0.0), 4),
        "refused": bool(refused),
        "reason": reason,
        "props": [p.view() for p in props],
        "entities": entities,
        "allowed_entities": list(entities),
        "allowed_numbers": allowed_numbers,
        "allowed_dates": dates,
        "query": query,
    }


def _refuse(text: str, op: str, *, reason: str, props=(),
            entities=(), query: str = "") -> dict:
    return _result(text, props, ops=(op,), confidence=0.0, refused=True,
                   reason=reason, extra_entities=entities, query=query)


# ---------------------------------------------------------------- 比较
def _direction(query: str) -> str:
    q = query or ""
    high = any(w in q for w in _HIGH)
    low = any(w in q for w in _LOW)
    return "min" if low and not high else "max"


def _adj(dim: str, high: bool) -> str:
    if dim == "money":
        return "贵" if high else "便宜"
    if dim == "duration":
        return "长" if high else "短"
    if dim == "distance":
        return "远" if high else "近"
    if dim == "ratio":
        return "高" if high else "低"
    return "多" if high else "少"


def compare(k, a: str, b: str, *, attr: str | None = None,
            direction: str = "max", rows=None, props=None,
            query: str = "") -> dict:
    """比较两个实体同一维度的量；单位不同直接拒答（不换算、不硬比）。"""
    props = _resolve_props(k, rows, props)
    pa, la = _pick_literal(_entity_props(props, a),
                           attr=attr)
    pb, lb = _pick_literal(_entity_props(props, b),
                           attr=attr)
    if pa is None and pb is None:
        return _refuse(f"我没有「{a}」和「{b}」可比的记录。", "CMP",
                       reason="no_record", entities=(a, b))
    if pa is None:
        return _refuse(f"我只找到「{b}」的 {lb.raw}，没有「{a}」可比的记录。",
                       "CMP", reason="no_record", props=[pb],
                       entities=(a, b))
    if pb is None:
        return _refuse(f"我只找到「{a}」的 {la.raw}，没有「{b}」可比的记录。",
                       "CMP", reason="no_record", props=[pa],
                       entities=(a, b))
    ua = la.unit.name if la.unit else ""
    ub = lb.unit.name if lb.unit else ""
    if ua != ub:
        return _refuse(
            f"「{pa.subject.name}」是 {la.raw}，「{pb.subject.name}」是 "
            f"{lb.raw}——单位不同，不能直接比。",
            "CMP", reason="unit_mismatch", props=[pa, pb],
            entities=(a, b))
    va, vb = la.number, lb.number
    if va == vb:
        text = f"「{pa.subject.name}」和「{pb.subject.name}」都是 {la.raw}，一样。"
        return _result(text, [pa, pb], ops=("CMP",),
                       confidence=min(pa.confidence, pb.confidence),
                       query=query)
    high = direction != "min"
    win, lose = (pa, pb) if ((va > vb) == high) else (pb, pa)
    win_lit = la if win is pa else lb
    lose_lit = lb if win is pa else la
    adj = _adj(win_lit.unit.dim if win_lit.unit else "value", high)
    text = (f"「{win.subject.name}」更{adj}：{win_lit.raw}；"
            f"「{lose.subject.name}」是 {lose_lit.raw}。")
    return _result(text, [pa, pb], ops=("CMP",),
                   confidence=min(pa.confidence, pb.confidence),
                   query=query)


# ---------------------------------------------------------------- 因果
def _edge_texts(e: dict) -> tuple[str, str]:
    src = _clean(e.get("src_text") or e.get("cause") or e.get("src"))
    dst = _clean(e.get("dst_text") or e.get("effect") or e.get("dst"))
    return src, dst


def cause(k, subject: str, *, rows=None, props=None,
          causal_edges=None, query: str = "") -> dict:
    """问「为什么」：优先 causal_edge，其次经历里写明的因果文本；否则拒答。"""
    props = _resolve_props(k, rows, props)
    subj = _clean(subject)
    edges = causal_edges if causal_edges is not None else load_causal(k)
    best = None
    for e in edges or []:
        src, dst = _edge_texts(e)
        s_src = _name_score(subj, src) if subj else 1.0
        s_dst = _name_score(subj, dst) if subj else 1.0
        score = max(s_src, s_dst)
        if score < 0.34:
            continue
        try:
            conf = float(e.get("confidence") or 0.8)
        except (TypeError, ValueError):
            conf = 0.8
        key = (score, conf)
        if best is None or key > best[0]:
            best = (key, e, src, dst, s_src, s_dst)
    if best is not None:
        _key, e, src, dst, s_src, s_dst = best
        if s_dst >= s_src:
            text = f"「{src}」是原因，「{dst}」是结果。"
            focus = (dst, src)
        else:
            text = f"「{src}」导致了「{dst}」。"
            focus = (src, dst)
        res = _result(text, ops=("CAUSE",), confidence=_key[1],
                      extra_entities=focus, query=query)
        eid = _clean(e.get("id"))
        if eid:
            res["basis"].append({"id": eid, "kind": "causal_edge"})
        return res
    # 经历账本里若有写明的因果（why 字段 / outcome 带因果连词），可引原文
    cand = [p for p in props if subj and _name_score(subj, p.subject.name) >= 0.34]
    if not cand and not subj:
        cand = list(props)
    cand.sort(key=lambda p: (p.at, p.confidence), reverse=True)
    for p in cand:
        phrase = p.why.strip()
        if not phrase and any(m in (p.text or "") for m in CAUSE_MARKS):
            phrase = p.text
        if phrase:
            text = f"「{p.subject.name}」的原因记作：{phrase}"
            return _result(text, [p], ops=("CAUSE",),
                           confidence=min(p.confidence, 0.7),
                           extra_entities=(phrase,), query=query)
    return _refuse(f"我没有「{subj or '这件事'}」为什么会这样的记录，这个我不编。",
                   "CAUSE", reason="no_cause", entities=(subj,) if subj else (),
                   query=query)


# ---------------------------------------------------------------- 时间
def _ts(at: str):
    if not at:
        return None
    try:
        return datetime.fromisoformat(str(at).replace("Z", "+00:00"))
    except ValueError:
        return None


def _latest(props: list[Prop], name: str) -> Prop | None:
    rows = [p for p in _entity_props(props, name) if p.at and _ts(p.at)]
    if not rows:
        return None
    rows.sort(key=lambda p: _ts(p.at))
    return rows[-1]


def _at_le(at: str, cut: str) -> bool:
    """时间点 ≤ 截止时间；日期（YYYY-MM-DD）与带时区时间混用时按日期比。"""
    a, b = _ts(at), _ts(cut)
    if a is not None and b is not None:
        if (a.tzinfo is None) != (b.tzinfo is None):
            a, b = a.replace(tzinfo=None), b.replace(tzinfo=None)
        return a <= b
    return str(at)[:len(str(cut))] <= str(cut)


def time(k, a: str | None = None, b: str | None = None, *, mode: str = "order",
         at: str | None = None, rows=None, props=None, query: str = "") -> dict:
    """时间算子：order/before/after/when/as_of；没有时间记录就拒答。"""
    props = _resolve_props(k, rows, props)
    if mode == "as_of":
        if not at:
            return _refuse("你没给截止时间，我没法按时点筛。", "AS_OF",
                           reason="no_time")
        cut = _ts(at)
        if cut is None:
            return _refuse(f"「{at}」不是我能读的时间。", "AS_OF",
                           reason="bad_time", query=query)
        got = [p for p in props if p.at and _at_le(p.at, at)]
        if not got:
            return _refuse(f"截至 {at}，我没有相关记录。", "AS_OF",
                           reason="no_record", allowed_dates=(at,), query=query)
        seen, parts = set(), []
        for p in sorted(got, key=lambda x: x.at):
            n = p.subject.name if p.subject else ""
            if not n or n in seen:
                continue
            seen.add(n)
            parts.append(f"「{n}」（{p.at[:10]}）")
        text = f"截至 {at}，我记着" + "、".join(parts) + "。"
        return _result(text, got, ops=("AS_OF",),
                       confidence=min(p.confidence for p in got),
                       allowed_dates=(at,), query=query)
    if mode == "when":
        p = _latest(props, a or "")
        if p is None:
            return _refuse(f"我没有「{a or '这个'}」的时间记录。", "TIME",
                           reason="no_time", entities=(a,) if a else ())
        text = f"「{p.subject.name}」的记录时间是 {p.at}。"
        return _result(text, [p], ops=("TIME",), confidence=p.confidence,
                       query=query)
    pa = _latest(props, a or "")
    pb = _latest(props, b or "")
    if pa is None or pb is None:
        missing = a if pa is None else b
        return _refuse(f"我没有「{missing or '这个'}」的时间记录，排不了先后。",
                       "BEFORE" if mode == "before" else "AFTER",
                       reason="no_time", entities=(a or "", b or ""))
    ta, tb = _ts(pa.at), _ts(pb.at)
    first, second = (pa, pb) if ta <= tb else (pb, pa)
    if ta == tb:
        text = (f"「{pa.subject.name}」和「{pb.subject.name}」都在 "
                f"{pa.at}，同一时间。")
        op = "SAME_TIME"
    else:
        text = (f"「{pa.subject.name}」在 {pa.at}，「{pb.subject.name}」在 "
                f"{pb.at}；「{first.subject.name}」在前。")
        op = "BEFORE" if first is pa else "AFTER"
    return _result(text, [pa, pb], ops=(op,),
                   confidence=min(pa.confidence, pb.confidence), query=query)


# ---------------------------------------------------------------- 统一入口
def _resolve_props(k, rows, props) -> list[Prop]:
    if props is not None:
        return list(props)
    if rows is not None:
        return extract(rows)
    return load(k)


def _is_cause(q: str) -> bool:
    return any(w in q for w in ("为什么", "为啥", "原因", "怎么会"))


def _is_compare(q: str) -> bool:
    return any(w in q for w in _COMPARE_MARKS)


def _is_time(q: str) -> bool:
    if _ASOF_RE.search(q):
        return True
    if any(w in q for w in _TIME_MARKS):
        return True
    return "先" in q and "还是" in q


def _strip_question(q: str) -> str:
    s = re.sub(r"为什么|为啥|什么原因|原因|怎么会|请问|到底|这个|那个|"
               r"呢|吗|[？?。，,！!]", "", q or "")
    return s.strip()[:16]


def _lookup(k, q: str, props: list[Prop]) -> dict:
    names = _match_names(q, props)
    if not names:
        return _refuse("我在经历里没找到能对上这句话的记录，这个我不编。",
                       "LOOKUP", reason="no_entity")
    name = names[0]
    cands = _entity_props(props, name)
    if not cands:
        return _refuse(f"我没有「{name}」的记录。", "LOOKUP",
                       reason="no_record", entities=(name,))
    attr = None
    if any(w in q for w in ("多久", "多长时间", "时间", "小时", "分钟")):
        attr = "duration"
    elif any(w in q for w in ("多少钱", "花", "成本", "费用", "贵", "元")):
        attr = "money"
    p, lit = _pick_literal(cands, attr=attr)
    if p is None or lit is None:
        # 没有量，但有原文：只引原文，不当成数字答案
        p = sorted(cands, key=lambda x: (-x.confidence, x.at))[0]
        if not p.text:
            return _refuse(f"我没有「{name}」可说的记录。", "LOOKUP",
                           reason="no_record", props=[p], entities=(name,))
        text = f"「{p.subject.name}」的记录是：{p.text}"
        return _result(text, [p], ops=("LOOKUP",), confidence=p.confidence,
                       query=q)
    text = f"「{p.subject.name}」记的是 {lit.raw}。"
    return _result(text, [p], ops=("LOOKUP",), confidence=p.confidence,
                   query=q)


def _answer(k, query: str, *, rows=None, causal_edges=None) -> dict:
    """问句 → {text, basis, ops, confidence, refused, reason, props, ...}。

    顺序：因果 → 比较 → 时间 → 事实查询。缺证据一律拒答，confidence=0。
    """
    props = _resolve_props(k, rows, None)
    q = (query or "").strip()
    if not q:
        return _refuse("你还没问什么。", "LOOKUP", reason="empty")
    if _is_cause(q):
        names = _match_names(q, props)
        subject = names[0] if names else _strip_question(q)
        return cause(k, subject, props=props, causal_edges=causal_edges,
                     query=q)
    if _is_compare(q):
        names = _match_names(q, props)
        if len(names) >= 2:
            return compare(k, names[0], names[1], direction=_direction(q),
                           props=props, query=q)
        return _refuse("比较要两个能对上记录的东西，你给的没凑齐。", "CMP",
                       reason="no_pair", query=q)
    if _is_time(q):
        m = _ASOF_RE.search(q)
        if m:
            when = m.group(1) or m.group(2)
            return time(k, mode="as_of", at=when, props=props, query=q)
        names = _match_names(q, props)
        if any(w in q for w in ("什么时候", "哪天")) and len(names) == 1:
            return time(k, names[0], mode="when", props=props, query=q)
        if len(names) >= 2:
            return time(k, names[0], names[1], props=props, query=q)
    return _lookup(k, q, props)


def answer(k, query: str, *, rows=None, causal_edges=None) -> dict:
    """统一入口；`query` 一定回填，供话语层入 QUD 栈。"""
    res = _answer(k, query, rows=rows, causal_edges=causal_edges)
    res["query"] = (query or "").strip()
    return res


__all__ = [
    "Entity", "Predicate", "Role", "Unit", "Literal", "Prop",
    "SUBJECT", "ACTION", "VALUE", "TIME", "CAUSE", "EFFECT",
    "NUM_RE", "DATE_RE", "CAUSE_MARKS",
    "from_experience", "extract", "load", "load_causal",
    "compare", "cause", "time", "answer",
]
