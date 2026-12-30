"""话语层（M1/M2，2026-12-01）—— QUD、指代与 2–3 句规划。

为什么单独一层：
  `voice` 现在是"一个出口一段话"，没有当前问题栈，也没有"先说结论再说
  依据"的计划；换一个问法，指代就粘上一轮的人。这里把**说什么**（话语
  计划）与**怎么说**（表层实现）分开，表层只允许使用命题里的实体、数字
  和单位——新增即拒绝（`SurfaceViolation`）。

边界：
  · 零 LLM、零新依赖；只消费 `proposition.answer()` 的结果；
  · 不生成新事实：模板只拼接命题文本与固定连接词；
  · 本模块不写库；接线在 `voice._answer` 的命题分支与 `cycle.talk`。

对外 API：
  - `DiscourseState(topic, focus, qud)`：push_qud / pop_qud / resolve_focus
  - `plan(state, result, max_sentences=3)`：answer/elaborate/contrast/
    cause/compare 五种举动
  - `realize(state, result, ...)`：规划 + 校验 + 返回
    {"reply", "moves", "state", "ok"}
  - `assert_surface(text, result)`：表层不变式（数字/单位/实体逐一相等）

依据：
  · Roberts 2012（QUD）：话语结构由当前问题栈决定，答句只解决栈顶问题；
  · Hobbs 1990 / Mann & Thompson 1988：因果与对比是篇章关系，不是内容；
  · 项目《生成机制解剖》：先定命题，再做构式，不让模板从原文里临场取数。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import proposition as P

MAX_QUD = 8
MOVE_NAMES = ("answer", "elaborate", "contrast", "cause", "compare")
_UNIT_ALIAS = {"块钱": "元", "块": "元", "％": "%"}


class SurfaceViolation(ValueError):
    """表层新增了命题里没有的实体/数字/单位 —— 必须拒绝。"""


@dataclass
class DiscourseState:
    """当前话题、焦点与问题栈（最近的问题在栈顶）。"""
    topic: str = ""
    focus: str = ""
    qud: list[str] = field(default_factory=list)

    def push_qud(self, question: str) -> None:
        q = (question or "").strip()
        if not q:
            return
        if self.qud and self.qud[-1] == q:
            return
        self.qud.append(q)
        if len(self.qud) > MAX_QUD:
            del self.qud[:-MAX_QUD]

    def pop_qud(self) -> str:
        return self.qud.pop() if self.qud else ""

    @property
    def current_qud(self) -> str:
        return self.qud[-1] if self.qud else ""

    def resolve_focus(self, candidates) -> str:
        """指代：上一轮焦点仍在候选里就沿用，否则取候选第一个。"""
        cands = [c for c in (candidates or []) if c]
        if self.focus and self.focus in cands:
            return self.focus
        return cands[0] if cands else self.focus

    def to_dict(self) -> dict:
        return {"topic": self.topic, "focus": self.focus, "qud": list(self.qud)}

    @classmethod
    def from_dict(cls, d: dict | None) -> "DiscourseState":
        d = d or {}
        qud = d.get("qud")
        return cls(topic=str(d.get("topic") or ""),
                   focus=str(d.get("focus") or ""),
                   qud=[str(x) for x in qud] if isinstance(qud, list) else [])


# ---------------------------------------------------------------- 表层词汇
def _numkey(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v).strip()
    return str(int(f)) if f.is_integer() else str(f)


def _canon_unit(u: str | None) -> str:
    return _UNIT_ALIAS.get(u or "", u or "")


def _vocab(result: dict):
    ents = set(result.get("allowed_entities") or [])
    nums: set[str] = set(result.get("allowed_numbers") or [])
    pairs: set[tuple[str, str]] = set()
    dates = set(result.get("allowed_dates") or [])
    for p in result.get("props") or []:
        name = p.get("entity")
        if name:
            ents.add(name)
        for n in p.get("entities") or []:
            if n:
                ents.add(n)
        raw = str(p.get("raw") or "")
        for m in P.NUM_RE.finditer(raw):
            num = _numkey(m.group(1))
            unit = _canon_unit(m.group(2))
            nums.add(num)
            pairs.add((num, unit))
        v = p.get("value")
        u = p.get("unit") or ""
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            nums.add(_numkey(v))
            pairs.add((_numkey(v), _canon_unit(u)))
        at = str(p.get("at") or "")
        if at:
            dates.add(at)
            dates.add(at[:10])
    return ents, nums, pairs, dates


def assert_surface(text: str, result: dict) -> None:
    """表层不变式：数字/单位/引号里的实体必须逐个能在命题词汇里找到。"""
    text = str(text or "")
    ents, nums, pairs, dates = _vocab(result or {})
    # 1. 日期：要么是命题里的时间，要么是用户给的截止时间
    for m in P.DATE_RE.finditer(text):
        d = m.group(0)
        if d not in dates and d[:10] not in dates:
            raise SurfaceViolation(f"新增日期：{d}")
    scan = P.DATE_RE.sub(" ", text)
    # 2. 数字 + 单位：成对相等；没单位的数字也要在命题里出现过
    for m in P.NUM_RE.finditer(scan):
        num = _numkey(m.group(1))
        unit = _canon_unit(m.group(2))
        if (num, unit) in pairs:
            continue
        if num in nums:
            continue
        raise SurfaceViolation(f"新增数字：{m.group(0).strip()}")
    # 3. 引号里的实体/证据名必须来自命题
    for q in re.findall(r"[「『]([^」』]+)[」』]", scan):
        if q not in ents:
            raise SurfaceViolation(f"新增实体：{q}")


# ---------------------------------------------------------------- 规划
def _move(name: str, text: str) -> dict:
    return {"move": name if name in MOVE_NAMES else "answer",
            "text": text}


def plan(state: DiscourseState, result: dict, *,
         max_sentences: int = 3) -> dict:
    """结果 → 2–3 句计划；只选举动，不校验（校验在 realize）。"""
    ops = set((result or {}).get("ops") or [])
    reason = (result or {}).get("reason") or ""
    text = (result or {}).get("text") or "我这儿没有记录。"
    moves: list[dict] = []
    if (result or {}).get("refused"):
        moves.append(_move("answer", text))
        if reason == "unit_mismatch":
            moves.append(_move("contrast", "两个单位不同，我没有把它们硬比。"))
    elif "CMP" in ops:
        moves.append(_move("compare", text))
        moves.append(_move("elaborate", "这是账本上的两条记录，不是猜的。"))
    elif "CAUSE" in ops:
        moves.append(_move("answer", text))
        moves.append(_move("cause", "依据是记录里写下的原因，不是我补的。"))
    elif ops & {"BEFORE", "AFTER", "SAME_TIME", "AS_OF", "TIME"}:
        moves.append(_move("answer", text))
        moves.append(_move("elaborate", "先后按记录时间排。"))
    else:
        moves.append(_move("answer", text))
        moves.append(_move("elaborate", "这是记录里的事实，不是我补的。"))
    cap = max(1, min(3, int(max_sentences or 3)))
    return {"moves": moves[:cap], "state": state.to_dict()}


def realize(state: DiscourseState, result: dict, *,
            max_sentences: int = 3, strict: bool = True) -> dict:
    """规划 + 表层校验；校验失败默认抛 `SurfaceViolation`（新增即拒绝）。"""
    state = state or DiscourseState()
    pl = plan(state, result, max_sentences=max_sentences)
    reply = "".join(m["text"] for m in pl["moves"])
    try:
        assert_surface(reply, result)
    except SurfaceViolation:
        if strict:
            raise
        first = pl["moves"][0]["text"] if pl["moves"] else ""
        assert_surface(first, result)
        pl["moves"] = pl["moves"][:1]
        reply = first
    entities = (result or {}).get("entities") or []
    if entities:
        state.focus = state.resolve_focus(entities)
    if not state.topic:
        state.topic = state.focus
    if (result or {}).get("query"):
        state.push_qud(result["query"])
    return {"reply": reply, "moves": pl["moves"],
            "state": state.to_dict(), "ok": True}


__all__ = ["DiscourseState", "SurfaceViolation", "assert_surface",
           "plan", "realize", "MOVE_NAMES"]
