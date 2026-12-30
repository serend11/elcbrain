"""韵律元数据（D5，2026-11-28）——只产"怎么说"的参数，不合成音频。

## 依据

- Pierrehumbert 1980：语调是一串音高重音 + 边界调，不是一句话一个调。工程
  对应：按标点切成小句，每个边界给一个停顿（边界调），句内/句末两级。
- Ladd 2008：重音落在信息焦点上；程度副词与感叹号是最稳的显式焦点线索。
- Xu 2005：汉语声调与语调交互——我们不做音高曲线（那需要声调模型），只给
  停顿/语速/重音三项**元数据**，交给下游 TTS 或前端。这是诚实的边界：没有
  声学模型就不假装有。

## 参数

- pause_ms：句内边界 120ms 起，句末 300ms 起；小句每多 10 字 +40ms，封顶 600。
- rate：1.0 + 0.15 * clip(arousal-0.5, -0.5, 0.5) * 2，clamp 到 [0.8, 1.2]。
  高唤醒略快，低唤醒略慢（唤醒-语速的经验关系，不是精确律）。
- emphasis：含程度副词（很/太/非常/极）或以感叹号收尾的小句下标。

`prosody.on` 默认 0：关闭时 apply 返回 {"skipped": "prosody.on=off"}，不写
journal，逐位同旧行为。开启后每次 apply 记 `voice_prosody`，便于回放对比。
"""
from __future__ import annotations

import re

from .util import clamp as _clip

# 切小句：标点跟着前一小句走，用于判断句内/句末与感叹。
_CLAUSE_RE = re.compile(r"(?<=[，。！？；,\.!?;])")
_SENT_END = ("。", "！", "？", "；", "!", "?", ";", ".")
_EMPH_MARKS = ("很", "太", "非常", "极")

_MIN_INTERNAL = 120
_MIN_FINAL = 300
_LEN_STEP = 40            # 每 10 字
_LEN_WINDOW = 10
_MAX_PAUSE = 600


def on(k) -> bool:
    """韵律（D5，2026-11-29 转正：prosody.on 已删）"""
    return True



def _clauses(text: str) -> list[str]:
    out = []
    for p in _CLAUSE_RE.split(text or ""):
        s = (p or "").strip()
        if s:
            out.append(s)
    return out


def _is_final(clause: str) -> bool:
    return clause.endswith(_SENT_END)


def _len_chars(clause: str) -> int:
    """计字：去掉标点与空白，只算实际发音单位。"""
    return len(re.sub(r"[\s，。！？；,\.!?;、\"'“”‘’…—]", "", clause))


def plan(k, text: str) -> dict:
    """算一份韵律元数据。确定性：同 text + 同情绪 → 同输出。"""
    try:
        mood = k.mood() if hasattr(k, "mood") else {}
        arousal = float((mood or {}).get("arousal", 0.0) or 0.0)
        rate = 1.0 + 0.15 * _clip(arousal - 0.5, -0.5, 0.5) * 2
        rate = round(_clip(rate, 0.8, 1.2), 4)

        clauses = _clauses(text)
        pause_ms: list[int] = []
        emphasis: list[int] = []
        for i, c in enumerate(clauses):
            base = _MIN_FINAL if _is_final(c) else _MIN_INTERNAL
            pause = base + (_len_chars(c) // _LEN_WINDOW) * _LEN_STEP
            pause_ms.append(min(_MAX_PAUSE, pause))
            if any(m in c for m in _EMPH_MARKS) or c.endswith(("！", "!")):
                emphasis.append(i)

        return {"clauses": len(clauses), "pause_ms": pause_ms,
                "rate": rate, "emphasis": emphasis}
    except Exception as e:                                 # noqa: BLE001
        try:
            k._journal("prosody_err", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:80]})
        except Exception:                                  # noqa: BLE001
            pass
        raise


def apply(k, reply_text: str) -> dict:
    """开关开：算 plan 并记 voice_prosody；关：返回 skipped。"""
    if not on(k):
        return {"skipped": "prosody.on=off"}
    p = plan(k, reply_text)
    try:
        k._journal("voice_prosody", "kv", None, after=p)
    except Exception as e:                                 # noqa: BLE001
        try:
            k._journal("prosody_err", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:80]})
        except Exception:                                  # noqa: BLE001
            pass
        raise
    return p
