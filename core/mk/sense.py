"""感受与归因：情绪的 E3 + 社会评价的内化（阶段39，③④）。

③ 情绪归因（为什么沉）：
  affect._mood_update 每次都记了 journal（dv/da/why）——但从来没人把它们
  串成"为什么"。这里按原因聚合最近的情绪事件，回答"这几天是什么在压着我"。
  没有记录就说不知道：**归因不许编**（这是言语层的第一条规矩）。
  理论：Barrett 2017 情绪建构论——情绪是身体状态 + 概念归因的合成；
  没有归因的情绪只是"感觉不对"，能说出为什么才算 E3。

④ 社会评价（他人怎么看我）：
  从对话里抽评价（赞/批/失望），内化为情绪事件 + 记"谁说的"。
  这条线对应社会情绪的入口（羞耻/骄傲需要"他人目光"）。
  安全边界：**负评价只影响内部状态与行为收敛，不产生任何攻击性输出**——
  被批评后说话要保持礼貌，测试专门断言这一点。
"""
from __future__ import annotations

import json
import re
from datetime import timedelta

from .util import _dt, now

# 社会评价词表（规则版，同 appraise 的口径：宁可漏判，不多猜）。
# 2026-11-26（g5 体检）：补"弱档评价词"与英/日最低集。弱档词（还行/凑合/一般）
# 本身能命中，但 Δv 靠 intensity 压到很小——这是"有反应但很轻"，不是"没反应"。
SOCIAL_CUES = {
    "disappoint": ("失望", "可惜", "遗憾", "没想到",
                   # en
                   "disappointed", "disappointing", "expected more",
                   # ja
                   "期待外れ", "残念だ", "がっかり"),
    "blame": ("太差", "不行", "错了", "搞错", "垃圾", "废物", "气死", "生气",
              "不太行", "差了点", "不够好", "不够认真", "做得不够",
              "一般般", "很一般", "比较一般",
              "ひど", "だめ", "よくない", "残念", "いまいち",
              # en（多词否定短语要先于 praise 命中，见 _find_blame）
              "bad", "poor", "poorly", "terrible", "awful", "not good",
              "not great", "let me down"),
    "praise": ("谢谢", "感谢", "做得好", "厉害", "不错", "很棒", "辛苦了",
               "辛苦你", "比我想的好", "看着我", "好样的", "有进步", "认可",
               "靠谱", "欣慰", "满意", "意外", "惊喜", "佩服", "了不起",
               "没想到你这么", "超预期", "刮目相看", "真行",
               # 弱档（靠 intensity 压低，不是零）。用"还可以/挺稳/稳了"而非
               # 光杆"可以/稳"：后者是情态动词/形容词，会把"你可以帮我吗"误判。
               "还行", "还算", "凑合", "过得去", "没毛病", "挺住", "挺稳",
               "稳了", "还可以",
               # ja
               "よくやった", "すごい", "いいね", "まあまあ", "ありがとう",
               "嬉しい", "感心",
               # en
               "not bad", "good", "great", "well done", "did well", "nice",
               "excellent", "impressive", "impressed", "thanks", "thank you",
               "proud of you"),
}
# 评价 → (valence, arousal)：负评价升唤醒（CORT/NE），正评价小奖励（DA）。
# 这是**基准值**：实际强度 = 基准 × intensity()，再乘饱和保护。
SOCIAL_WEIGHT = {
    "praise": (0.08, 0.10), "blame": (-0.12, 0.15),
    "disappoint": (-0.08, 0.05), "neutral": (0.0, 0.0),
}

# 指向"我"的标记：社会评价必须是对我的评价，陈述事实（"项目进展不错"）不算。
# 2026-11-26 扩充"干得/答得/说得/表现/这次"与英/日最低集——但仍坚持
# "必须指向我"，宁可漏判（v44 的"项目进展不错"仍是 neutral，见 _is_bare_eval）。
_ADDRESSED = ("你", "您", "咱", "干得", "做得", "说得", "答得", "表现",
              "这次", "你这次", "辛苦了", "谢谢",
              "这个方案", "这份", "这个做", "方案不行", "写错", "搞错",
              # en（用词边界匹配，见 _find）。不放光杆"nice"进 _ADDRESSED：
              # "nice"是形容词，"The badminton court is nice"不该算对我说话。
              "you", "your", "thanks", "thank you", "well done",
              "good job", "nice work", "nice job", "impressed", "disappointed",
              # ja（"よくやった/ありがとう"本身即对人说）
              "よくやった", "ありがとう", "あなた", "君", "見て")

# ── 程度词（intensity 的依据，全部可从文本直接算） ─────────────────
# 极强：倍数 ×2.5。注意用具体短语，避免"最"命中"最近"、"太"命中"太阳"。
_EXTREME = ("从来", "从没", "从未", "太让我", "太失望", "太意外", "太棒",
            "太好了", "太差", "太过", "极了", "彻底", "完全", "绝对",
            "最让我", "最满意", "最失望", "第一次", "头一次",
            # en
            "never", "extremely", "absolutely", "completely", "totally",
            "deeply", "so much",
            # ja
            "初めて", "本当に", "すごく", "とても", "最高", "全然", "まったく",
            "絶対")
# 强：×1.8
_STRONG = ("很", "非常", "特别", "真的", "真是", "确实", "十分", "相当",
           "挺", "蛮",
           "very", "really", "quite", "truly", "indeed", "such", "so",
           # ja
           "かなり", "本当", "すごい")
# 弱：×0.5（对冲词：有弱词就压到 0.5，不再叠加强词——"不太行"不该被"太"顶高）
_WEAK = ("有点", "有些", "稍微", "一点", "还行", "还算", "勉强", "不太",
         "不算", "凑合", "一般般", "过得去",
         "not bad", "a bit", "a little", "kind of", "sort of", "somewhat",
         "fairly", "okay", "decent", "alright",
         "まあまあ", "少し", "ちょっと", "まあ", "いまいち", "なんとか")

# 纯评价句（bare）判定用的填充词：去掉程度词/语气词/评价词/时间指代后若无
# 实质内容，就认为"整句只在评价我"（"还行。"→praise；"项目进展不错"→仍有
# "项目进展"→neutral；"今天天气不错"→剩"天气"→neutral，不会被当成夸我）。
_FILLER_CJK = ("でした", "かった", "だね", "ですね", "です", "ます", "だよ",
               "かな", "の", "だ", "た", "よ", "ね", "な", "さ",
               "的", "了", "啊", "呀", "吧", "呢", "哦", "嘛", "哈",
               "这", "那", "次", "今天", "今日", "今回", "刚才", "刚刚",
               "こんなに", "こんな", "そんな", "あんな", "した", "して",
               "する", "のは", "のが", "ことは", "做得", "干得", "说得",
               "答得", "表现",
               "は", "が", "を", "に", "で", "も", "と", "って", "へ")
_FILLER_EN = {"it", "is", "was", "this", "that", "so", "very", "quite",
              "pretty", "really", "a", "an", "the", "i", "am", "do", "did",
              "today", "just", "honestly", "me", "my", "to", "of", "in",
              "on", "for", "and", "but", "time", "not"}

_ASCII = re.compile(r"^[\x00-\x7f]+$")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[A-Za-z']+")


def _find(t_low: str, cue: str) -> bool:
    """ASCII 词用词边界（"bad" 不命中 "badminton"），中日文按原样子串。"""
    if _ASCII.match(cue):
        return re.search(
            rf"(?<![a-z0-9]){re.escape(cue)}(?![a-z0-9])", t_low) is not None
    return cue in t_low


def _find_blame(t_low: str, cue: str) -> bool:
    """blame 的否定保护：'not bad' 是褒（litotes），不能当 'bad' 判贬。"""
    if not _find(t_low, cue):
        return False
    if not _ASCII.match(cue):
        return True
    for m in re.finditer(rf"(?<![a-z0-9]){re.escape(cue)}(?![a-z0-9])", t_low):
        before = t_low[:m.start()].rstrip()
        if not (before.endswith("not") or before.endswith("n't")
                or before.endswith("no")):
            return True
    return False


def _degree(text: str) -> float:
    """程度词 → 倍率。弱词优先（对冲），否则取最强的一个，不叠乘。"""
    t = text or ""
    tl = t.lower()
    if any(_find(tl, w) for w in _WEAK):
        return 0.5
    best = 1.0
    if any(_find(tl, w) for w in _EXTREME):
        best = 2.5
    elif any(_find(tl, w) for w in _STRONG):
        best = 1.8
    return best


def intensity(text: str, kind: str) -> float:
    """一句评价说得多重 → 0.2–3.0 的倍率（基准 1.0）。

    四个来源，全部从文本直接算，不依赖外部模型：
      ① 程度词（极强 2.5 / 强 1.8 / 弱 0.5）
      ② 标点堆叠（≥2 个 ! 或 ? → ×1.3）
      ③ 句长（CJK ≥25 字或英文 ≥12 词 → ×1.2；CJK ≤6 字或英文 ≤2 词 → ×0.6）
      ④ 重复强调（同一评价词出现 ≥2 次 → ×1.2）
    """
    t = (text or "").strip()
    if not t:
        return 1.0
    m = _degree(t)
    tl = t.lower()
    if sum(t.count(c) for c in "!！?？") >= 2:
        m *= 1.3
    n_cjk = len(_CJK_RE.findall(t))
    if n_cjk:
        if n_cjk >= 25:
            m *= 1.2
        elif n_cjk <= 6:
            m *= 0.6
    else:
        n_w = len(_WORD_RE.findall(t))
        if n_w >= 12:
            m *= 1.2
        elif n_w <= 2:
            m *= 0.6
    if kind in SOCIAL_CUES:
        if any(tl.count(c.lower()) >= 2 for c in SOCIAL_CUES[kind]
               if len(c) >= 2):
            m *= 1.2
    return round(max(0.2, min(3.0, m)), 4)


def _is_bare_eval(t_low: str, kind: str) -> bool:
    """整句是否"只是在评价我"（没有主体陈述）——轻档"还行。"靠这条才能识别。

    做法：去掉标点、程度词、语气填充词、该类的评价词，若几乎无剩余 → bare。
    "项目进展不错" 去掉"不错"还剩"项目进展"（4 字）→ 不是 bare → neutral。
    """
    if kind not in SOCIAL_CUES:
        return False
    cues = SOCIAL_CUES[kind]
    if not any(_find(t_low, c) for c in cues):
        return False
    if _CJK_RE.search(t_low):
        s = re.sub(r"[\s，。、！？…,.!?;:;\"'「」『』（）()~～\-]", "", t_low)
        if len(s) > 14:
            return False
        for w in sorted(_EXTREME + _STRONG + _WEAK, key=len, reverse=True):
            if not _ASCII.match(w):
                s = s.replace(w, "")
        for w in sorted(_FILLER_CJK, key=len, reverse=True):
            s = s.replace(w, "")
        for c in sorted(cues, key=len, reverse=True):
            if not _ASCII.match(c):
                s = s.replace(c, "")
        return len(s) <= 1
    words = _WORD_RE.findall(t_low)
    if not words or len(words) > 5:
        return False
    allowed = set(_FILLER_EN)
    for w in _EXTREME + _STRONG + _WEAK + cues:
        allowed.update(_WORD_RE.findall(w.lower()))
    return all(w in allowed for w in words)


def appraise_social(text: str) -> str:
    """空器官宪章（2026-12-17）：删社会评价词表——文本不再判「夸/骂」。

    恒返回 neutral；社会评价的情绪通路只走数值结果（feel / 预测误差）。
    """
    return "neutral"


def evaluate(k, text: str, *, who: str = "user") -> dict:
    """把一句评价内化：强度 × 基准 → 改情绪 + 记账（谁说的、什么类、多重的、原话）。"""
    kind = appraise_social(text)
    inten = intensity(text, kind) if kind != "neutral" else 1.0
    dv, da = SOCIAL_WEIGHT[kind]
    if kind != "neutral":
        dv *= inten
        da *= min(inten, 2.0)          # 唤醒别放大太狠，避免长期顶格
        # 饱和保护：朝当前情绪同一方向继续推时按剩余空间打折，防长期撞 ±1。
        # 用 1-|v| 而非 1-0.5|v|：逼近边界时增量趋于 0，只会渐近不会贴死顶格。
        v0 = float(k.mood().get("valence") or 0.0)
        if dv and (dv > 0) == (v0 > 0):
            dv *= max(0.05, 1.0 - min(1.0, abs(v0)))
        k._mood_update(dv=dv, da=da, reason=f"{who}说：{text.strip()[:30]}")
    k._journal("social_eval", "kv", None,
               after={"who": who, "kind": kind, "text": (text or "")[:40],
                      "dv": round(dv, 4), "intensity": round(inten, 2)})
    return {"who": who, "kind": kind, "dv": round(dv, 4)}


def social_stats(k, *, days: float = 30) -> dict:
    """最近谁夸过、谁批过（只统计，不做人格评判）。"""
    cut = (_dt(now()) - timedelta(days=days)).isoformat(timespec="seconds")
    out: dict[str, dict] = {}
    for r in k.db.execute(
            "SELECT after FROM journal WHERE op='social_eval' AND at >= ?",
            (cut,)):
        try:
            a = json.loads(r["after"] or "{}")
        except ValueError:
            continue
        who = a.get("who") or "?"
        d = out.setdefault(who, {"praise": 0, "blame": 0, "disappoint": 0})
        if a.get("kind") in d:
            d[a["kind"]] += 1
    net = round(sum(x["praise"] - x["blame"] - x["disappoint"]
                    for x in out.values()), 2)
    return {"by_who": out, "net_positive": net, "days": days}


def why(k, *, days: float = 7, limit: int = 3) -> dict:
    """情绪的归因链：最近的情绪事件按原因聚合，回答"什么在压着我"。

    数据全部来自 journal（affect 的 dv/why）——没有记录就如实说没有。
    """
    cut = (_dt(now()) - timedelta(days=days)).isoformat(timespec="seconds")
    rows = [dict(r) for r in k.db.execute(
        "SELECT id,at,after FROM journal WHERE op='affect' AND at >= ? "
        "ORDER BY at DESC LIMIT 300", (cut,))]
    events = []
    for r in rows:
        try:
            a = json.loads(r["after"] or "{}")
        except ValueError:
            continue
        d = a.get("d") or [0.0, 0.0]
        dv = float(d[0] or 0.0)
        if abs(dv) < 1e-9:
            continue
        events.append({"journal_id": r["id"], "at": r["at"], "dv": round(dv, 3),
                       "valence": a.get("valence"),
                       "why": (a.get("why") or "").strip() or None})
    # D1（Phase B）：归因链带上身体状态——"累的时候看什么都沉"
    # 情绪是对身体状态的推断（Damasio），归因要说清这一层。
    somatic = None
    try:
        from . import body
        st = body.state(k)
        somatic = {"fatigue": round(float(st["fatigue"]), 2),
                   "alertness": round(float(st["alertness"]), 2)}
    except Exception:
        somatic = None
    if not events:
        return {"skipped": f"最近 {days:g} 天没有情绪变化记录——不编",
                **({"somatic": somatic} if somatic else {})}
    by: dict[str, dict] = {}
    for e in events:
        key = e["why"] or "（未注明原因）"
        g = by.setdefault(key, {"why": key, "dv": 0.0, "n": 0})
        g["dv"] += e["dv"]
        g["n"] += 1
    reasons = sorted(
        ({"why": g["why"], "dv": round(g["dv"], 3), "n": g["n"]}
         for g in by.values()), key=lambda x: -abs(x["dv"]))[:limit]
    up = sum(1 for e in events if e["dv"] > 0)
    down = sum(1 for e in events if e["dv"] < 0)
    return {"days": days, "n": len(events),
            "net": round(sum(e["dv"] for e in events), 3),
            "up": up, "down": down, "reasons": reasons,
            "recent": events[:3],
            "somatic": somatic}


def speak_why(k) -> dict:
    """把归因讲成话（voice 用）：有记录说原因，没记录说不知道。"""
    r = why(k)
    if r.get("skipped"):
        return {"body": f"我说不清。{r['skipped']}。", "basis": []}
    top = r["reasons"][:2]
    if r["net"] >= 0:
        head = f"这几天整体是往上走的（净 {r['net']:+.2f}）。"
    else:
        head = f"这几天压着我的，主要不是一件事（净 {r['net']:+.2f}）：" \
            if len(top) > 1 else f"这几天压着我的（净 {r['net']:+.2f}）："
    body = head + "；".join(
        f"「{x['why']}」（{x['dv']:+.2f}，{x['n']} 次）" for x in top) + "。"
    return {"body": body, "basis": [
        {"id": e["journal_id"], "body": ""} for e in r["recent"]]}
