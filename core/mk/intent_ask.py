"""问句意图解析（L2，2026-11-27）——先想清楚他在问什么，再决定答什么。

## 为什么需要它

`voice._answer` 是 84 个关键词分支的**顺序命中**：「你会交易吗」一出现
「交易」两个字就被交易分支接走，答成「我猜接下来会平仓」——那不是理解，
是关键词反射。用户的原话是「他没有思考我对他说的话，匹配到词语他就回答了」。

本模块只做一件事：把问句解析成

    {"type": "ability|eval|state|reason|fact", "obj": ..., "polarity": ...}

再交给对应的处理器。**谁先命中谁答**改成**先定性、再找答案**。

## 为什么不写词表

判据是**汉语疑问句的结构位置**，不是词的清单：

- 能力：`(主语) 会/能/可以 + 动词 + 语气词` —— 「会」必须紧跟主语或句首；
  「我猜接下来会平仓」里的「会」在状语之后，不是能力问句。
- 评价：`对象 + 好不好/怎么样/好玩吗` —— 疑问部分必须**跟在对象后面**。
- 状态：`在/正在 + 干/做/忙 + 什么`
- 原因：`为什么/怎么会` 在句首或在谓语前
- 事实：`是什么/是谁/多少/几/哪/什么时候` 在句末或谓语后

这些是句型，不是词表：换任何一个同结构的句子都成立。

项目已有的 `_is_question`、`_QWORDS` 作为**反射层**保留（方案 §4.4.6：
「现有的线索表留作反射，并作为习得疑问构式的银标准」），本模块不重复实现。
"""
from __future__ import annotations

import re

# 句末语气词与标点（只用于切干净句子，不参与语义）
# 注意：**不能**把「么」当语气词剥掉——「什么」的「么」是疑问词的一部分
# （实测：剥了以后「你是什么」变成「你是什」，fact 分支全废）
_TAIL = "吗呢啊呀吧嘛？?。！!，,；;：: \t\n"

# 主语
_SUBJ = r"(?:你|您|他|她|它)?"


def _core(text: str) -> str:
    return (text or "").strip().strip(_TAIL)


def _is_q(text: str) -> bool:
    t = (text or "").strip()
    return ("？" in t or "?" in t or t.endswith(("吗", "呢"))
            or bool(re.search(r"什么|怎么|为什么|多少|几|哪|谁|是否|有没有|"
                              r"会不会|能不能|可不可以|好不好|行不行", t)))


def parse(text: str) -> dict:
    """问句 → {type, obj, verb, polarity}。判不出就是 type=None。"""
    raw = (text or "").strip()
    core = _core(raw)
    out = {"type": None, "obj": "", "verb": "", "polarity": "wh",
           "strength": "strong", "q": _is_q(raw), "text": raw}
    if not core:
        return out

    # ⓪ 情绪：问的是**此刻的感受**。必须排在能力之前——
    #   「你会焦虑吗」不是问能力，他此刻可能正焦虑着（2026-11-27 实测：
    #   他 valence -0.5 / arousal 0.73，却答「不会，也没做过焦虑」）。
    m_feel = re.search(r"(开心|难过|生气|害怕|焦虑|孤独|压力|高兴|伤心|委屈|"
                       r"烦躁|心情|想说话|紧张|失落|沮丧)", core)
    # 但「为什么心情不好」是在问**原因**，不是问感受——交给 mood_why/因果分支。
    if m_feel and not re.search(r"(为什么|为啥|怎么会|怎么)", core):
        out.update(type="feeling", obj=m_feel.group(1), polarity="yesno")
        return out

    # ⓪' 关系：问「我们之间是什么」。**必须在 ability 之前**——
    #   「你会离开我吗」的「会」不是能力问句（2026-11-27 用户质询后加）。
    #   这里只识别**问什么**，不预设关系是什么（关系由 relation.evidence 算）。
    if re.match(r"^我是你的(谁|什么)$", core):
        out.update(type="relation", obj="who", polarity="wh")
        return out
    m_rel = re.match(rf"^{_SUBJ}\s*(?:在|还|会|正|是不是)?\s*"
                     rf"(喜欢|信任|需要|想|等|关心|在乎|听|离开|"
                     rf"记得|要|在乎)\s*我", core)
    if m_rel and out["q"]:
        out.update(type="relation", obj=m_rel.group(1), polarity="yesno")
        return out

    # ⓪'' 教学（C5，2026-11-28）：教我做 X —— 指令意图，不是问经历。
    # 「教我做交易」「教我怎么止损」是要人教；判据是**结构**：
    # 句首「教我/教教我」+ 动词宾语。「怎么做 X」太宽，不在此接管。
    m_teach = re.match(rf"^(?:你|您)?\s*教(?:教)?我\s*(.*)$", core)
    if m_teach:
        out.update(type="teach", obj=m_teach.group(1).strip(_TAIL),
                   polarity="wh")
        return out

    # ① 状态：在干什么 / 在做什么 / 忙什么 / 累不累（问的是当下，不是能力）
    if re.search(r"(在|正在)?(干|做|忙)(什么|嘛|啥)", core) and (
            "你" in core or re.match(r"^(在|干|忙|做)", core)):
        out.update(type="state", obj="", polarity="wh")
        return out
    # 「累不累/困不困/有没有精神」问的是身体读数，不是对某个东西的评价。
    if re.search(r"(累不累|困不困|有没有精神|累吗|困吗)", core):
        out.update(type="state", obj="body", polarity="yesno")
        return out

    # ② 能力：主语 + 会/能/可以 + 动词
    #    关键：「会」要在**主语之后、谓语之前**，不能是「接下来会」这种状语后的助动词
    m = re.match(rf"^{_SUBJ}\s*(会不会|能不能|可不可以|会|能|可以)\s*(.+)$", core)
    if m and out["q"]:
        verb = m.group(2).strip(_TAIL)
        # 「我猜接下来会平仓」不匹配：它不以主语+会开头
        if verb and not re.match(r"^(不|没|是|被|让|把)", verb):
            out.update(type="ability", obj=verb, verb=verb, polarity="yesno")
            return out

    # ③ 评价：对象 + 好不好/怎么样/好玩吗/有意思吗/喜欢吗
    m = re.match(r"^(.+?)(好不好玩|好不好用|好玩不好玩|好不好|怎么样|如何|"
                 r"有意思吗|好玩吗|有意思|喜欢吗|好吗|行不行|"
                 r"难不难|简单吗|难吗)$", core)
    if m and len(m.group(1)) <= 16:
        obj = re.sub(r"^(你觉得|你说|你看|你想|你认为)", "", m.group(1)).strip(_TAIL)
        # 强弱之分（2026-11-27）：明确评价词强接管；「怎么样/如何」太宽，
        # 会和「下周会怎么样」（预测）、「行情怎么样」（现状）撞车——
        # 弱评价只在对象不是时间/行情时才算评价。
        weak = m.group(2) in ("怎么样", "如何")
        out.update(type="eval", obj=obj, polarity="yesno",
                   strength="weak" if weak else "strong")
        return out

    # ④ 原因：为什么 / 怎么会（在句首或谓语前）
    if re.match(r"^为什么", core) or re.search(r"(为什么|怎么会)", core):
        obj = re.sub(r"^(你|您)?(为什么|怎么会)", "", core).strip(_TAIL)
        out.update(type="reason", obj=obj, polarity="wh")
        return out

    # ⑤ 事实：是什么/是谁/多少/几/哪/什么时候
    if re.search(r"(是什么|是谁|多少钱|多少个|多少|几个|哪[个里儿]?|什么时候|"
                 r"多久|多远|几点)", core):
        out.update(type="fact", obj="", polarity="wh")
        return out

    return out


# ── 元前缀：把「user让我：」这类数据噪声剥掉 ────────────────
# 来源：task.py 写记忆时 f"{by}让我：{t}"，by 是账号名（"user"）。
# 它进了正文，于是检索把它当内容复读出来（"这让我想起：user让我：你玩一下红。"）。
_META_RE = re.compile(
    r"^(?:这让我想起[:：]|我记得[:：])?\s*"
    r"(?:user|USER|老师|主人|系统|system)\s*(?:让我|说|讲|告诉|要求|叫我)[:：]\s*")


def strip_meta(text: str) -> str:
    """剥掉正文开头的「谁让我：」元前缀，只留他真正说的内容。"""
    s = (text or "").strip()
    for _ in range(3):          # 可能叠了两层
        m = _META_RE.match(s)
        if not m:
            break
        s = s[m.end():].strip()
    return s or (text or "")
