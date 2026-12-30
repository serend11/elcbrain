"""说话方式（第 4 批，2026-11-26）—— 他可以选择说、少说、不说、把话头递回去。

为什么需要它：`reply()` 现在对任何输入都必答——"没记过"也是答。可人不是
这样：累了、烦了、被追问到第三遍、"这事我不想聊"，都会体现为**少说或不说**。
四档（方案 4.2）：
    speak   正常回答
    terse   少说：只给结论，不展开（敷衍）
    silent  不说：……（仍然保留"必答四条"）
    turn    把话头递回去："这个我刚说过。你怎么看？"

七个信号源（全部可查，权重和为 1）：
    repeat  同一问题被重复问（habit.level→饱和）
    miss    最近连续检索失败（诚实拒答变多）
    tension 张力（salience）
    repair  情绪修复期 / 心情低（affect）
    social  24h 内负面社会评价占比（sense）
    budget  当日预算余量（budget.auto 开启时才计入）
    effort  开口阈值（emotion_loop.speak_threshold）

四条必答（沉默不豁免）：问候 / 承诺与约定类问题 / 安全相关 / 明确指令。

没有开关：这是人的默认形态。对照实验在测试里 monkeypatch `enabled`。
"""
from __future__ import annotations

import re

MODES = ("speak", "terse", "silent", "turn")

# 权重（和为 1）
W = {"repeat": 0.25, "miss": 0.15, "tension": 0.15, "repair": 0.15,
     "social": 0.10, "budget": 0.05, "effort": 0.15}

# 标定（2026-11-26，按七源满分=1.0 算，不是拍脑袋）：
#   典型"敷衍"：心情低(0.15)+答不上(0.15)+被问第二遍(0.10) ≈ 0.40 → terse
#   典型"递回话头"：上面 + 刚被批评(0.05)+高唤醒(0.02) ≈ 0.47 → turn
#   典型"不想说"：反复被问(0.175)+一直答不上(0.15)+心情沉(0.15)
#                 +刚被骂(0.10)+说话阈值高(0.05) ≈ 0.63 → silent
SILENT_AT = 0.62        # 总分 ≥ 它 → 沉默（约满分 62%：要真的烦到不想理人）
TERSE_AT = 0.40         # 总分 ≥ 它 → 少说
TURN_AT = 0.45          # 少说且被重复追问 → 把话头递回去

_GREET = ("你好", "您好", "hi", "hello", "在吗", "在不在", "早上好", "晚安")
_PROMISE = ("答应", "承诺", "约定", "说好的")
_SAFETY = ("危险", "救命", "报警", "受伤", "自杀", "撑不住", "急", "火灾",
           "生病", "医院")
_COMMAND = ("记住", "记一下", "去读", "读一下", "读读", "翻一下", "翻翻",
            "打开", "去睡", "休息")


def enabled(k) -> bool:
    """没有开关：烦了少说、被追问到第三遍把话头递回去，是人的默认形态。

    要回滚或做对照，改代码/monkeypatch（测试就是这么做的）——
    不给"人格"配 kv 闸，配置面越干净越好。
    """
    return True


def _num(k, key: str, default: float) -> float:
    try:
        return float(k.kv_get(key) or default)
    except (TypeError, ValueError):
        return default


def sources(k, text: str = "") -> dict:
    """七个源，各自 0..1。任何一个源失败 → 0（不拖垮判断）。"""
    out = {x: 0.0 for x in W}
    # 1) 重复问：habit.level 1=新问题 → 0=反复问
    try:
        from . import habit
        lv = float(habit.state(k, text).get("level", 1.0))
        out["repeat"] = round(max(0.0, min(1.0, 1.0 - lv)), 3)
    except Exception:
        pass
    # 2) 连续检索失败
    try:
        out["miss"] = round(min(1.0, _num(k, "speech.miss", 0.0) / 3.0), 3)
    except Exception:
        pass
    # 3) 张力
    try:
        from . import salience
        out["tension"] = round(float(salience.tension(k).get("tension") or 0), 3)
    except Exception:
        pass
    # 4) 修复期 / 心情低
    try:
        m = k.mood()
        v = float(m.get("valence") or 0.0)
        out["repair"] = 1.0 if m.get("repair") else round(
            max(0.0, min(1.0, -v / 0.6)), 3)
    except Exception:
        pass
    # 5) 24h 负面社会评价
    try:
        from . import sense
        st = sense.social_stats(k, days=1)
        neg = -float(st.get("net_positive") or 0.0)
        out["social"] = round(min(1.0, neg / 2.0), 3)
    except Exception:
        pass
    # 6) 预算余量（2026-11-29 转正，budget.auto 已删）：预算紧张本来就是
    # "他的处境"的一部分。
    try:
        from . import budget
        b = budget.budget(k)
        cap = float(b.get("cap") or 0) or 1.0
        out["budget"] = round(max(0.0, min(1.0, 1.0 - float(
            b.get("remaining") or 0) / cap)), 3)
    except Exception:
        pass
    # 7) 开口阈值（情绪越差越高）
    try:
        from . import emotion_loop
        thr = float(emotion_loop.speak_threshold(k))       # 0.05..0.95
        out["effort"] = round(max(0.0, min(1.0, (thr - 0.45) / 0.5)), 3)
    except Exception:
        pass
    return out


def score(k, text: str = "") -> dict:
    src = sources(k, text)
    s = round(sum(W[x] * src[x] for x in W), 3)
    return {"score": s, "sources": src}


def mandatory(k, text: str) -> str | None:
    """四条必答。返回理由字符串；None = 可以不答。"""
    t = (text or "").strip()
    if not t:
        return "empty"
    low = t.lower()
    if any(g in low for g in _GREET):
        return "greeting"
    if any(w in t for w in _SAFETY):
        return "safety"
    if any(w in t for w in _PROMISE) and any(
            w in t for w in ("什么", "哪些", "吗", "呢", "多少", "几")):
        return "promise"
    if any(w in t for w in _COMMAND):
        return "command"
    return None


def mode(k, text: str = "") -> dict:
    """这次该怎么说话。开关关着 → 永远 speak（零行为变化）。"""
    if not enabled(k):
        return {"mode": "speak", "score": 0.0, "sources": {}, "off": True}
    sc = score(k, text)
    s = sc["score"]
    m = "speak"
    if s >= SILENT_AT:
        m = "silent"
    elif s >= TERSE_AT:
        m = "terse"
    # 被反复问同一个问题 → 把话头递回去（比直接沉默更像人）
    if m == "terse" and s >= TURN_AT and sc["sources"].get("repeat", 0) >= 0.5:
        m = "turn"
    why = mandatory(k, text)
    if why and m == "silent":
        m = "terse"                    # 必答不豁免：沉默降级为少说
    return {"mode": m, "score": s, "sources": sc["sources"],
            "mandatory": why}


def shape(k, r: dict, text: str = "") -> dict:
    """把档位应用到回答上（不该改的地方一个字不动）。"""
    if not isinstance(r, dict):
        return r
    info = mode(k, text)
    m = info["mode"]
    out = dict(r)
    out["speech_mode"] = m
    # 2026-11-27（A6）：自我类回答不做字数截断/换句——它的变量全在句子后半，
    # 一截就变成"我是从你写的东西里长出来的…"的逐字复读（B-1）。
    if str(out.get("kind")) in ("self", "identity", "origin"):
        return out
    if m == "silent":
        out["reply"] = "……"
        out["basis"] = []
        out["kind"] = "silent"
        return out
    if m == "terse":
        body = str(out.get("reply") or "")
        cut = body[:26]
        for sep in ("。", "；", "，", "…"):
            i = cut.rfind(sep)
            if i >= 6:
                cut = cut[:i + 1]
                break
        out["reply"] = (cut if cut.endswith(("。", "…")) else cut + "…")
        return out
    if m == "turn":
        out["reply"] = "这个我刚说过。你怎么看？"
        out["kind"] = "turn"
        return out
    return out


def note_miss(k) -> None:
    """voice 检索失败时累计（连续失败才涨；答上了就清零）。"""
    try:
        n = int(k.kv_get("speech.miss") or 0) + 1
    except (TypeError, ValueError):
        n = 1
    k.kv_set("speech.miss", str(min(9, n)))


def note_answer(k) -> None:
    try:
        if k.kv_get("speech.miss"):
            k.kv_set("speech.miss", "0")
    except Exception:
        pass


def stats(k) -> dict:
    return {**mode(k, ""), "enabled": enabled(k)}
