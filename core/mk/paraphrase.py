"""局部改写（D3，2026-11-29）——把检索来的话用 n-gram 说得口语一点。

红线（方案 D3 写死）：**只在已检索内容的文本内做局部改写/补全，
绝不生成新事实**。零 LLM 下生成整句就是胡说的入口，所以本模块只有
三类保守算子，每一条都只删/只换、不加：
  1) 冗余开头截除（"嗯，然后我觉得…" → 正文）——会话冗余（ discourse
     markers，Schiffrin 1987）不携带信息；
  2) 同义替换词表（因此→所以、非常→很）——纯同义，指称不变；
  3) 标点折叠（"。。"→"。"）。

n-gram 的用法：改写前后各算一次困惑度（langmodel.perplexity），
改写版**更不顺**就整体回退——流畅度是"换个说法没把话说坏"的客观
标尺（n-gram 只做评分器，永远不做生成器；Ng & Jordan 2002 的
判别式用法）。表为空（没训过）→ 跳过门，只放行纯删除类算子。

开关 `speech.paraphrase` 默认 0：关着时 rewrite 是恒等变换，
全量回归零风险；测试里显式打开。
"""
from __future__ import annotations

import re

from .util import tokenize

# 冗余话语标记（只出现在句首才删——句中的"其实/然后"常承担转折，
# 删了会改信息结构，不动）。
_LEAD_FILLERS = ("嗯，", "嗯,", "嗯 ", "那个，", "那个,", "就是说，",
                 "就是说", "我觉得", "我看", "说实话", "基本上",
                 "然后", "其实", "所以呢", "总之")

# 纯同义替换：两侧都是高频口语对，指称/强度/极性一致。
# 只收确定对；拿不准的不收（宁可不换也不换坏）。
_SYNONYM = {"因此": "所以", "非常": "很", "十分": "很", "特别": "很",
            "刚刚": "刚才", "立刻": "马上", "赶忙": "连忙"}

_PUNCT_DUP = re.compile(r"([。！？，,.!?])\1+")


def enabled(k) -> bool:
    try:
        return str(k.kv_get("speech.paraphrase") or "0").strip() == "1"
    except Exception:
        return False


def _strip_lead(text: str) -> str:
    """截掉句首的冗余话语标记（最多连续三层，防"嗯，然后，其实"）。"""
    t = text.strip()
    for _ in range(3):
        for f in _LEAD_FILLERS:
            if t.startswith(f) and len(t) > len(f) + 4:
                t = t[len(f):].strip()
                break
        else:
            break
    return t


def _synonym(text: str) -> str:
    for a, b in _SYNONYM.items():
        text = text.replace(a, b)
    return text


def keywords(text: str) -> set[str]:
    """内容关键词：bigram 里去掉与冗余词/同义词重叠的 token。

    信息等价性的断言口径（tests/test_v208_paraphrase.py）：
    改写不改变信息 ⇔ 原文的**内容关键词集合**在改写版里全部保留，
    且改写版不引入原文（含词表两侧）之外的新 token。
    """
    exempt = set(_LEAD_FILLERS) | set(_SYNONYM) | set(_SYNONYM.values())
    exempt_chars = set("".join(exempt))
    out = set()
    for tok in tokenize(text):
        if tok in exempt:
            continue
        if set(tok) <= exempt_chars:      # 纯由冗余字/同义字组成的 bigram
            continue
        out.add(tok)
    return out


def _fluency_ok(k, before: str, after: str) -> bool:
    """n-gram 门：改写版的困惑度不能显著高于原文（没把话说坏才放行）。

    表为空（没训过）→ False：替换类算子需要客观标尺，没有就不动
    （宁可不换也不换坏）。纯删除类算子不走这门，仍然放行。
    """
    try:
        from . import langmodel as _lm
        m = _lm.load(k)
        if not m.uni:
            return False
        p0 = _lm.perplexity(k, [before], model=m)
        p1 = _lm.perplexity(k, [after], model=m)
        if p0.get("skipped") or p1.get("skipped"):
            return False
        return p1["ppl"] <= p0["ppl"] * 1.10 + 1.0
    except Exception:
        return False


def rewrite(k, text: str) -> str:
    """入口：开关关着原样返回；开着也只做三类算子。

    · 纯删除类（冗余开头截除 + 标点折叠）：不加一字，直接放行；
    · 替换类（同义词表）：必须过 n-gram 流畅度门，表空就放弃。
    """
    t = (text or "").strip()
    if not t or not enabled(k):
        return text or ""
    out = _PUNCT_DUP.sub(r"\1", _strip_lead(t))
    syn = _synonym(out)
    if syn != out and _fluency_ok(k, t, syn):
        out = syn
    return out if out.strip() else (text or "")
