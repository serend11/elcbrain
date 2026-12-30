"""快速映射（D5，2026-11-28）——一次接触就记住「X 是 Y」，之后慢慢修正。

## 依据

- Carey & Bartlett 1978（fast mapping）：儿童只听一次「这是 chromium」就能把
  新词和对象对上号，虽然语义要很久才精确。工程对应：**一次共现即建档**，
  置信度从 0.5 起，不假装已经懂透。
- Markman 1990（约束）：整体对象假设——新词默认指整个东西，不指它的颜色/
  部分。工程对应：只收显式定义式（X 是/叫/就是/指的是 Y），不靠上下文猜。
- 一次定义 = 初步词义；重复定义才缓慢升置信度（0.5 → 0.9 封顶），
  每改一次都记 `fastmap_revise`，旧定义不丢（raw 是证据）。

## 只收陈述

疑问句（？/吗/呢/吧）和否定句（不是/不叫）不建模——那不是定义，是问或否定。
`fastmap.on` 默认 0：关闭时 learn 什么都不写，逐位同旧行为。

## 存储

kv `lang.fastmap` = {term: {"def": y, "at": iso, "n": 次数, "confidence": 0-0.9}}
"""
from __future__ import annotations

import json
import re

from .util import now

KV_MAP = "lang.fastmap"

# 定义式按"关系词"从长到短排：先认"就是/指的是"，再认"是"，最后"叫"。
# X 限 1–6 个汉字/字母（术语通常短），Y 限 2–40 字。
_PATTERNS = (
    re.compile(r"^(?P<x>[\u4e00-\u9fffA-Za-z]{1,6})就是(?P<y>.{2,40})$"),
    re.compile(r"^(?P<x>[\u4e00-\u9fffA-Za-z]{1,6})指的是(?P<y>.{2,40})$"),
    re.compile(r"^(?P<x>[\u4e00-\u9fffA-Za-z]{1,6})是(?P<y>.{2,40})$"),
    re.compile(r"^(?P<x>[\u4e00-\u9fffA-Za-z]{1,6})叫(?P<y>.{2,40})$"),
)
_UNIT_RE = re.compile(r"(?<=[。！？!?；;])|\n+")
_NEGATIONS = ("不是", "不叫")


def on(k) -> bool:
    """快速映射（D5，2026-11-29 转正：fastmap.on 已删）"""
    return True


def _units(text: str) -> list[str]:
    """切句，保留标点——疑问/感叹判断需要看标点。"""
    out = []
    for p in _UNIT_RE.split(text or ""):
        s = (p or "").strip()
        if s:
            out.append(s)
    return out


def _is_question(s: str) -> bool:
    tail = s.rstrip("。！？!?；;，,、 \t\"'”’")
    return ("？" in s or "?" in s or "吗" in s
            or tail.endswith(("呢", "吧")))


def _is_negative(s: str) -> bool:
    return any(n in s for n in _NEGATIONS)


def _parse(s: str):
    """返回 (term, definition) 或 None。"""
    s = (s or "").strip().rstrip("。！？!?；;，,、 \t\"'”’")
    for pat in _PATTERNS:
        m = pat.match(s)
        if m:
            x = m.group("x").strip()
            y = m.group("y").strip()
            if x and len(y) >= 2:
                return x, y[:40]
    return None


def _load(k) -> dict:
    try:
        raw = k.kv_get(KV_MAP)
        return json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}


def learn(k, text: str) -> dict:
    """从一段话里学显式定义。返回本次写入的条目 {term: rec}。"""
    if not on(k):
        return {}
    try:
        book = _load(k)
        wrote: dict[str, dict] = {}
        for unit in _units(text):
            if _is_question(unit) or _is_negative(unit):
                continue
            parsed = _parse(unit)
            if not parsed:
                continue
            term, definition = parsed
            old = book.get(term)
            if old:
                n = int(old.get("n", 1)) + 1
                conf = min(0.9, 0.5 + 0.15 * (n - 1))
                rec = {"def": definition, "at": now(), "n": n,
                       "confidence": round(conf, 4)}
                try:
                    k._journal("fastmap_revise", "kv", None,
                               before=old, after=rec)
                except Exception:                          # noqa: BLE001
                    pass
            else:
                rec = {"def": definition, "at": now(), "n": 1,
                       "confidence": 0.5}
            book[term] = rec
            wrote[term] = rec
        if wrote:
            k.kv_set(KV_MAP, json.dumps(book, ensure_ascii=False, sort_keys=True))
        return wrote
    except Exception as e:                                 # noqa: BLE001
        try:
            k._journal("fastmap_err", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:80]})
        except Exception:                                  # noqa: BLE001
            pass
        raise


def lookup(k, term: str):
    """查一个术语的初步词义；没有返回 None。"""
    try:
        return _load(k).get((term or "").strip())
    except Exception:                                      # noqa: BLE001
        return None


def all(k, limit: int = 50) -> list[dict]:
    """按置信度降序列出已学定义（term 拼进每条）。"""
    book = _load(k)
    items = [{"term": t, **rec} for t, rec in book.items()]
    items.sort(key=lambda r: (-float(r.get("confidence", 0)),
                              str(r.get("term", ""))))
    return items[:max(0, int(limit))]
