"""听进去（2026-12-06）—— 你跟他说的话，能变成他的目标。

为什么需要
----------
用户原话（意识=无时无刻有目标的例子）：
    「我跟他说可以了解一下围棋，一个人听到这些话要不就是记住了没做
     因为此刻有其他目标，如果他听进去了他就会去看看围棋是什么这就是目标，
     然后小目标就是找信息了解」

核查结论（2026-12-06）：这条通路**完全不存在**。
  · 全仓只有 4 处 `INSERT INTO intent`（goal.py:64 / idle.py:400 /
    task.py:143,196 / mind.py:213），**没有一条从 `raw.source='user'` 出发**；
  · 目标栈的五个来源（重复意图晋升 / 覆盖洼地 / 不安分 / drive / 无聊）
    **全是内生的**，没有一条由"别人跟我说的话"触发；
  · `deviation()`（偏离立目标）生产**零调用者**，只有测试在调；
  · 唯一沾边的是 `learn_intent` 的硬编码锚定正则（`^这是X$`），句式稍变
    即失效——「**可以**了解一下围棋」因句首多两字匹配失败，只留记忆。

所以现状是：他能记住你说的话，但**永远不会因为你的话去做事**。

本模块做的事
------------
把「你说了什么」翻译成**目标栈能吃的东西**，而不是自己另造一套目标系统：

  1. `hear(k, text, raw_id)`：从一句话里抽出**值得去做的事**
     （不是句式匹配，是意图线索：建议/请求/疑问/新名词），判断它是不是
     值得立目标——原则是「人不会对每句话都立目标，但听到自己不懂的东西
     会想弄明白」。
  2. 值得 → 调 `goal.deviation()`（幂等、不限频、有 guard 熔断）立大目标，
     falsifier 指向**账本可查的事实**（「我还没弄明白 X」→ 学会了就闭环）。
  3. 不值得 → 只留记忆（他说的话成为记忆，这就是「记住了没做」）。

纪律
----
- **不写句式白名单**：抽取靠意图线索词 + 新异性判断，句式换了照样认；
- **不越过目标栈**：只调 `goal.deviation()`，不自己插 intent 行——
  目标的生命周期（分解/选举/结算/情绪反馈）全归既有栈；
- **幂等**：同一件事反复说不会堆一堆目标（`deviation` 自身按 what 去重）；
- **guard 熔断生效**：自指目标（"为了不安分而找事"）被既有 guard 拒；
- 不改变聊天回复——回复仍由 voice/cycle 出；本模块只在后台立目标。
"""
from __future__ import annotations

import re

# 意图线索：听到这些词，说明对方在**建议/请求我做点什么**（不是闲聊）。
# 只作线索，不作白名单——命中后还要过"值不值得"与"我懂不懂"两道判断。
_SUGGEST = ("可以", "应该", "试试", "不如", "建议你", "你可以", "要不要",
            "去看看", "了解一下", "了解下", "去了解", "了解", "查一下",
            "查查", "学一下", "学习一下", "研究一下", "研究", "读一下",
            "玩一下", "试试看", "帮我", "麻烦你", "你能不能", "能不能帮")
_ASK = ("怎么", "如何", "是什么", "为什么", "什么是", "有哪些", "哪个",
        "多少", "哪里", "什么时候", "吗", "呢", "?", "？")
# 明确的闲聊/寒暄：不立目标（人也不会因为一句"今天天气不错"去做事）
_CHAT_ONLY = ("天气", "你好", "早", "晚安", "谢谢", "辛苦了", "哈哈",
              "在吗", "忙吗", "吃了吗", "再见", "拜拜", "哦", "嗯", "好的",
              "行", "知道了", "明白", "下班", "上班")

# 抽出"那件事"的模式：从线索词之后取名词性片段
_TOPIC_AFTER = re.compile(
    r"(?:了解一下|了解下|去了解|了解|去看看|看看|查一下|查查|学习一下|学一下|"
    r"研究一下|研究|读一下|玩一下|试试看|试试|试着)(?:一下|下)?\s*"
    r"([\u4e00-\u9fa5A-Za-z0-9][\u4e00-\u9fa5A-Za-z0-9_\-·]{0,14})")
_TOPIC_BEFORE = re.compile(
    r"([\u4e00-\u9fa5A-Za-z0-9][\u4e00-\u9fa5A-Za-z0-9_\-·]{1,14}?)"
    r"(?:怎么下|怎么玩|怎么弄|怎么做|是什么|的规则|的玩法|好不好玩)")
# 句首/句尾的虚词不是"那件事"
_STOP = set("的了呢吗吧啊呀哦嘛哈这那个之与和及或者但而就也都还又再"
            "我你他她它们在是有和跟给把被让给对向从到为")


def _clean(t: str) -> str:
    t = str(t or "").strip()
    t = re.sub(r"[，。！？,.!?、；;：:\s\"'“”‘’（）()]+", "", t)
    while t and t[0] in _STOP:
        t = t[1:]
    while t and t[-1] in _STOP:
        t = t[:-1]
    return t


def extract_topic(text: str) -> str | None:
    """一句话里"那件事"是什么；只是闲聊 → None。

    不靠句式白名单：先用**意图线索**判断这句话在不在建议/询问什么，
    再从线索词前后取名词性片段。所以「可以了解一下围棋」「你去了解下围棋」
    「围棋怎么下」都认，句式换了照样认。
    """
    t = str(text or "").strip()
    if not t or len(t) > 80:
        return None
    if any(x in t for x in _CHAT_ONLY):
        return None
    has_suggest = any(x in t for x in _SUGGEST)
    has_ask = any(x in t for x in _ASK)
    if not (has_suggest or has_ask):
        return None
    for pat in (_TOPIC_AFTER, _TOPIC_BEFORE):
        m = pat.search(t)
        if m:
            n = _clean(m.group(1))
            if 2 <= len(n) <= 15:
                return n
    return None


def worth_a_goal(k, topic: str, exclude_raw_id: int | None = None
                 ) -> tuple[bool, str]:
    """这件事值不值得立目标？——人不会对每句话都立目标。

    判据（两条，任一成立即值得）：
      1. **我不懂**：这个主题没在记忆里出现过（检索不到）→ 我想弄明白；
      2. **做过但没做完**：已有相关目标未闭环 → 值得继续（deviation 幂等复用）。

    都不是 → 不立（只留记忆）。这就是「记住了没做」。

    exclude_raw_id（2026-12-07 P0③）：chat_server 先 `k.encode(text)` 再调
    `hear`，刚说的话已经在 raw 里了 → 按 body LIKE 统计必然 ≥1 → 每次都
    判「这个我已经知道了」，线上 `journal op='heard'` 因此恒为 0。
    听过 ≠ 懂了：把这一句本身排除掉，才是"记忆里**此前**有没有这件事"。
    """
    topic = str(topic or "").strip()
    if not topic:
        return False, "没有具体的事"
    # 已经有未闭环的同类目标 → 复用（deviation 自身按 what 幂等）
    row = k.db.execute(
        "SELECT id, what FROM intent WHERE what LIKE ? "
        "AND done_at IS NULL AND cancelled_at IS NULL LIMIT 1",
        (f"%{topic}%",)).fetchone()
    if row:
        return True, f"我已经在做这件事了（目标 #{row['id']}）"
    # 我不懂：记忆里搜不到这个主题。直接查 raw 表（recall 依赖索引，
    # 刚 encode 的内容还没建索引时查不到，会误判成"我不懂"）。
    # 阈值 1：k.encode 对重复内容去重，3 次编码只存 1 行——阈值 2 永远
    # 达不到，等于"只要说过一次就算懂了"，太松；阈值 1 = 记忆里有过
    # 这件事就不再当"我不懂"。
    try:
        if exclude_raw_id:
            known = int(k.db.execute(
                "SELECT count(*) FROM raw WHERE deleted_at IS NULL "
                "AND body LIKE ? AND id<>?", (f"%{topic}%", exclude_raw_id)
            ).fetchone()[0])
        else:
            known = int(k.db.execute(
                "SELECT count(*) FROM raw WHERE deleted_at IS NULL "
                "AND body LIKE ?", (f"%{topic}%",)).fetchone()[0])
    except Exception:                                      # noqa: BLE001
        known = 0
    if known >= 1:
        return False, f"这个我已经知道了（记忆里有 {known} 条）"
    return True, "我还不了解这个"


def hear(k, text: str, raw_id: int | None = None) -> dict:
    """听一句话 → 值得就立目标，否则只留记忆。

    返回 {"ok", "topic", "goal_id", "why", "action"}：
      action ∈ goal / already / skip / none
    """
    out = {"ok": False, "topic": None, "goal_id": None, "why": "",
           "action": "none"}
    topic = extract_topic(text)
    if not topic:
        out["why"] = "这句话里没有要我去做的事"
        return out
    out["topic"] = topic
    worth, why = worth_a_goal(k, topic, exclude_raw_id=raw_id)
    out["why"] = why
    if not worth:
        out["action"] = "skip"
        return out
    try:
        from . import goal as _goal
        what = f"弄明白{topic}是什么"
        falsifier = f"我能在记忆里说出{topic}是什么"
        gid = _goal.deviation(k, what, falsifier)
    except Exception as e:                                  # noqa: BLE001
        out["why"] = f"立目标失败：{type(e).__name__}: {e}"[:120]
        return out
    if gid is None:
        out["action"] = "skip"
        out["why"] = why + "（被 guard 熔断）"
        return out
    out.update({"ok": True, "goal_id": gid, "action": "goal"})
    # 通用语义经验（2026-12-06）：跟你说话也是一种场景。听到自己不懂的
    # 事并立了目标 = 这次"听"有用；听懂了不用立 = 这次没学到新东西。
    # 记到世界无关的语义键 `listen|person`，和读书/上网/游戏同一本账。
    try:
        from . import semantic as _sem
        _sem.record(k, _sem.cog_key("listen", "person"),
                    out["action"] in ("goal", "already"))
    except Exception:                                      # noqa: BLE001
        pass
    # 重复说同一件事：deviation 按 what 幂等返回同一个 id，action 标 already
    # （不是"又立了一个"，而是"我已经在做"）。
    row = k.db.execute("SELECT created_at FROM intent WHERE id=?",
                       (gid,)).fetchone()
    try:
        from .util import now as _now
        if row and str(row["created_at"] or "")[:19] != _now()[:19]:
            out["action"] = "already"
            out["why"] = f"我已经在做这件事了（目标 #{gid}）"
    except Exception as e:                                  # noqa: BLE001
        # 不纯 pass：标 already 失败只影响措辞，不影响目标本身，但留痕。
        try:
            k._journal("hear_err", "kv", None,
                       after={"where": "already", "gid": gid,
                              "err": f"{type(e).__name__}: {e}"[:120]})
        except Exception:                                  # noqa: BLE001
            pass
    try:
        k._journal("heard", "intent", gid,
                   after={"topic": topic, "text": str(text)[:80],
                          "raw_id": raw_id, "why": out["why"],
                          "action": out["action"]})
    except Exception:                                      # noqa: BLE001
        pass
    return out
