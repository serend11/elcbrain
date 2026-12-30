"""说话 —— 它唯一的出口。

为什么单独一层：这套系统前面所有的能力（记住、抽象、推演、对账、发散）都是**输入侧**，
如果没有一个「说出来」的地方，人就只能看数字，永远听不到它。这一层补的就是出口。

三条硬规矩（也是它跟"聊天机器人"的区别）：

1. **零 LLM。** 每一句都由它自己库里的东西拼出来：检索到的原文、情态、张力、
   图式、预测。没有模板之外的语言能力，也不会编造没记过的事。
2. **答不上来就说没记过。** 检索为空时不允许"嗯…这个问题很有意思"这类填充。
   会承认不知道，才值得相信它说知道的。
3. **每句话都能反查。** 返回 basis（raw_id + 原文），界面上可以点开看它凭什么这么说。

它有三种说话方式：
    reply(k, text)      被问才说 —— 有据就答、没据就说没记过
    reply 的两种"不靠原文"的回答（都会明确标出来）：
        predict  未来的问题 → 从相似情境推一步（"我猜…，把握 0.37"）
        imagine  求联想 → 用图式造一条库里没有的（"这是造的，不是发生过的"）
    initiative(k)       主动开口 —— 只在真有事时（张力高 / 预测快到期 / 在修复期）
                        "不想说话"只影响主动开口，不影响回答（那是不理人，不是有性格）
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta, timezone

from . import lexicon as lex
from .util import now, tokenize, _dt

# 问句标记。中文没有词形变化，靠这些词 + 问号判断，宁可漏判（当陈述处理）也不误判。
_Q_MARKS = ("吗", "呢", "什么", "怎么", "为什么", "为啥", "哪", "谁", "多少",
            "几", "是不是", "有没有", "能不能", "要不要", "对不对", "如何")
# 问"它自己"的问题 —— 这类不查记忆，直接报自身状态（诚实：都是可数的量）
_SELF_MARKS = ("你是谁", "你叫什么", "你怎么样", "你好吗", "你在干嘛",
               "心情", "状态怎么样", "过得怎么样", "感觉怎么样", "累不累",
               "你记得", "你有多少", "你几岁", "你是什么")
_FUTURE_MARKS = ("明天", "下周", "接下来", "后面", "会", "打算", "准备")
# 想让它"联想"的问题：这些词表示要的不是原文，而是"能不能连起来"
# 不含"有没有"：那多半是在问"有没有记录"，走检索才对
# "什么关系/有什么关系"必须留在这里（v51 ②）：问"这件事和延迟交付有什么
# 关系"要的是**造一条连接并标明是造的**，不是检索原文。2026-11-26 曾把它
# 移出词表（想给因果通路让路），结果联想分支整段失效——因果由"为什么"
# 触发，两者不冲突，各管各的。
_IMAGINE_MARKS = ("可能", "联想", "像不像", "什么关系", "有什么关系",
                  "可不可以想成", "能不能连")
# 问它"为什么心情不好"（情绪归因，阶段39）
_MOOD_WHY_MARKS = ("为什么心情", "为什么难过", "为什么沉", "为什么不高",
                   "情绪为什么", "你怎么了")
# 问它"我是谁/这一年怎么过的"（自传体叙事，阶段37）
_STORY_MARKS = ("故事", "这一生", "这一年", "这些年", "经历", "怎么过来",
                "你的过去", "我是谁")
# 问它学会了什么（RR E3 言语报告层：知识要能讲出来才算学会）
_LEARNED_MARKS = ("学会", "学到", "学过")
# "你在干什么"：世界已经知道答案（current_activity），此前没接进语音出口，
# 于是一律落回检索/考试模板——这是"像模板"的直接原因之一。
_ACT_MARKS = ("在干什么", "在干嘛", "在做什么", "现在忙什么", "你在忙")
# 欠款：借与给分账之后，"我欠你多少"必须有直接答案（不靠检索撞运气）
_DEBT_MARKS = ("欠我", "欠多少", "借我", "还我", "欠款")
# 事实类：答案唯一（数字/时间/名称/状态）——重复问**必须同答**。
# 2026-11-28（R1 重复契约统一）：这是 v127 白名单的延伸，不是新语义；
# v97 的"自动化"只有在答案唯一时才该逐字复现，否则就是复读缺陷。
_FACT_MARKS = ("多少", "几", "什么时候", "哪天", "哪年", "几点", "叫什么",
               "在哪", "是谁", "报价", "价格", "金额", "余额", "编号")
# 叙事类的"跨场次"边界：同一场对话内换一件说（v127），隔这么久才复读（v97）。
_SAME_SESSION_S = 600.0
# 自我侧面（Phase B E1）：这些问句走 self_model（有据自述），不走检索
_SELFMODEL_MARKS = ("什么样的人", "价值观", "你在意", "你喜欢", "你的承诺",
                    "你答应过", "你的朋友", "你常", "你自己",
                    "谋生", "靠什么", "职业", "干什么的", "怎么活")



_COR_NEG = ("不对", "错了", "不是这样", "你说错", "瞎说")
_COR_POS = ("没错", "说得对", "你说得对", "对，", "对的", "就是这样")



def _world_switch(k, t: str, mood, n_all) -> dict | None:
    """换活动（D2：不是搬家）。像人一样直接说去干什么。

    2026-11-28 收口（用户拍板：旧来历全删，只留正典）：
      · 不再讲「新世界的规矩」（来历只有 origin.py 一套）；
      · 不再写「我搬家了…」的假记忆（换活动不产生来历）；
      · 不再 persona.boot（来历只讲一次，与活动无关）。
    2026-12-07：不再背「去打游戏世界/回交易世界」这四句固定台词——目标活动
      由生活层活动表自己声明（label / doing / aliases），说哪个就去哪个；
      加一件新活动不用改这一行。
    """
    from . import life as _life
    t = (t or "").strip()
    # 只接「去/回/换」开头的短句：这是换活动的口吻，
    # 不是把「上次交易怎么样」这类提问也当命令（不扩大接管）。
    if not t or len(t) > 20 or t[0] not in "去回换":
        return None
    target, doing, name = None, "", ""
    for aid, spec in _life.ACTIVITIES.items():
        names = [str(spec.get("label") or ""), str(spec.get("doing") or "")]
        names += [str(a) for a in (spec.get("aliases") or ())]
        hit = [n for n in names if n and n in t]
        if hit:
            target = aid
            doing = str(spec.get("doing") or spec.get("label") or aid)
            name = max(hit, key=len)
            break
    if not target:
        return None
    # 去掉活动名与换活动常用的虚词后必须什么都不剩——「去哪里做交易比较好」
    # 是在问建议，不是在下命令；这种句子不该改他的焦点。
    rest = t.replace(name, "")
    for w in ("世界", "那儿", "那里", "现在", "一下", "去", "回", "换", "到",
              "了", "吧", "呀", "啊", "我", "想", "要", "先", "的", "里"):
        rest = rest.replace(w, "")
    if rest.strip("。！？!?，, "):
        return None
    if _life.current(k) == target:
        return {"ok": True, "reply": f"我现在就在{doing}。"
                + _mood_note(k), "basis": [], "kind": "world_switch",
                "mood": mood, "n": n_all}
    got = _life.set_focus(k, target)
    if not got.get("ok"):
        return None
    return {"ok": True, "reply": (f"好，我现在去{doing}了。怎么做，我自己学。"
            ) + _mood_note(k),
            "basis": [], "kind": "world_switch", "mood": mood, "n": n_all}



def _correction(k, text: str) -> dict | None:
    """主人对我上一条观点的反馈 → concept.correct（P4）。

    锚：voice.last_topic（上一条 opinion 的话题）。没有锚就如实问，
    不猜；反馈本身进记忆（谁纠正了什么）。
    """
    t = (text or "").strip()
    neg = t.startswith(_COR_NEG) or any(t.startswith(p) for p in _COR_NEG)
    pos = any(t.startswith(p) for p in _COR_POS)
    if not neg and not pos:
        return None
    # 形式层 recast（方案 §4.4.9，2026-11-27 接通）：他说「不对」时，
    # 把上一条回复的**骨架**降价值；纠正句里给了对的说法（「应该是X」）就存一对。
    # 只动构式，不动记忆原文。锚是 voice.last_reply，不依赖 last_topic——
    # 即使上一条不是「可落库的观点」，形式本身也可以被纠正。
    _form_note = ""
    if neg:
        try:
            from . import lang as _lang
            _wrong = str(k.kv_get("voice.last_reply") or "")
            if _wrong:
                m_fix = re.search(r"(?:应该是|要说|应该说|正确的是|是)[:：]\s*(.{2,60})", t)
                _right = m_fix.group(1).strip() if m_fix else ""
                _got = _lang.correct_pair(k, _wrong, _right,
                                          cxn_id=str(k.kv_get("voice.last_cxn") or "") or None)
                # 文案按**实际发生的事**说：降了才说降了，存了对就说记下了。
                # 没降成还说「降了」就是又一句假话（2026-11-27 纪律）。
                _bits = []
                if _got.get("demoted"):
                    _bits.append("这个说法我降了把握")
                if _right:
                    _bits.append("记下了你给的对说法")
                if _bits:
                    _form_note = "（" + "，".join(_bits) + "）"
        except Exception:
            _form_note = ""
    # B3 共同基础（2026-11-28）：修复不丢话题——「不对，我说的是 X」
    # 不是单纯否定上一句，是把话题指回来（Schegloff 1977 的 third-position
    # repair：修复动作之后必须把会话拉回正题，否则上下文丢失）。
    if neg:
        m_ref = re.search(r"(?:我说的是|我问的是|指的是)[:：]?\s*(.{1,24})", t)
        if m_ref:
            obj = m_ref.group(1).strip("。？！?！ ，,")
            if obj:
                k.kv_set("voice.last_topic", obj)
                try:
                    k._journal("self_repair", "kv", None,
                               after={"obj": obj[:24], "text": t[:30]})
                except Exception:
                    pass
                return {"ok": True,
                        "reply": (f"明白了，你说的是「{obj}」——刚才那句我答偏了，"
                                  f"按这个来。" + _form_note) + _mood_note(k),
                        "basis": [], "kind": "self_repair",
                        "mood": k.mood(), "n": 0}
    topic = str(k.kv_get("voice.last_topic") or "").strip()
    if not topic:
        if neg:
            if _form_note:
                # 文案必须来自 _form_note（它按实际发生的事生成）——
                # 这里曾经硬编码「降了把握」，没降成也这么说，又是一句假话。
                return {"ok": True, "reply": "收到" + _form_note +
                        "。事实层面你想纠正什么，点名给我。" + _mood_note(k),
                        "basis": [], "kind": "correct", "mood": k.mood(), "n": 0}
            return {"ok": True, "reply": "你说不对——可我上一句没在讲一个"
                    "能落库的说法。你想纠正哪一个？点名给我。",
                    "basis": [], "kind": "correct", "mood": k.mood(), "n": 0}
        return None
    try:
        from . import concept as _concept
        r = _concept.correct(k, topic, ok=pos)
    except Exception as e:                                  # noqa: BLE001
        r = {"key": topic, "error": str(e)[:80]}
    rid = k.encode(f"{_teacher(k)}{'说我说对了' if pos else '纠正了我'}：「{topic}」。",
                   source="user", gate=False, voice="quoted")
    if isinstance(rid, dict):
        rid = rid.get("id")
    try:
        k.add_judge(rid, "pin" if pos else "agree",
                    "老师确认" if pos else "老师纠正", author="self")
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("social_judge_error", "judge", rid,
                       after={"error": f"{type(e).__name__}: {e}"[:160]})
        except Exception:
            pass
    try:
        from . import person as _person
        _person.build(k, _teacher(k))
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("social_person_error", "person_model", _teacher(k),
                       after={"error": f"{type(e).__name__}: {e}"[:160]})
        except Exception:
            pass
    if r is None:
        # 这个说法还没长成概念——没有把握可降/可升，如实说，但纠正留痕
        try:
            rec = json.loads(k.kv_get("voice.corrections") or "{}")
        except Exception:
            rec = {}
        n = int(rec.get(topic, 0)) + 1
        rec[topic] = n
        k.kv_set("voice.corrections", json.dumps(rec, ensure_ascii=False))
        if pos:
            body = f"「{topic}」还没长成概念，先记下你说对了。"
        else:
            body = (f"「{topic}」还没长成概念，没有把握可降。"
                    f"这是第 {n} 次纠正，我都记下了。")
        if _form_note:
            body += _form_note
        return {"ok": True, "reply": body + _mood_note(k), "basis": [],
                "kind": "correct", "mood": k.mood(), "n": 0}
    if pos:
        body = f"收到。「{topic}」的把握我调高了。"
    elif r and r.get("dropped"):
        body = f"收到。「{topic}」我说错过太多次，已经整个放下。"
    else:
        conf = (r or {}).get("confidence")
        body = (f"收到。「{topic}」的把握降了"
                + (f"（现在 {conf:.0%}）。" if conf is not None else "。")
                + "你要是愿意，告诉我它该是什么。")
    return {"ok": True, "reply": body + _mood_note(k), "basis": [],
            "kind": "correct", "mood": k.mood(), "n": 0}



def _clarify(k, text: str, mood, n_all) -> dict | None:
    """B3 共同基础（2026-11-28）：指代不明先澄清，≤1 轮。

    依据：Clark 1996 共同基础——对方不知道"那个"指什么时，反问是最省的
    修复；Schegloff 1977 修复机制——澄清占一个话轮，不无限追问。

    触发：句子里有指代词、没有领域词、且最近两条用户消息分属 ≥2 个活动。
    兑现：下一轮说「前者/后者/第一个/第二个」或活动名 → 直接按那个活动答。
    其它任何下一轮 → pending 作废（1 轮为限）。
    """
    t = (text or "").strip()
    try:
        from .util import now as _now
        from . import life as _life
    except Exception:
        return None
    # ① 有 pending：先尝试兑现
    p = None
    try:
        raw = k.kv_get("voice.clarify_pending") or ""
        p = json.loads(raw) if raw else None
        if not isinstance(p, dict):
            p = None
    except Exception:
        p = None
    if p:
        k.kv_set("voice.clarify_pending", "")
        opts = p.get("options") or []
        pick = None
        if len(opts) >= 2:
            if any(w in t for w in ("前者", "第一个", "前一个")):
                pick = opts[0]
            elif any(w in t for w in ("后者", "第二个", "后一个")):
                pick = opts[1]
            else:
                for o in opts:
                    lb = str(o.get("label") or "")
                    if lb and lb in t:
                        pick = o
                        break
        if pick:
            aid = str(pick.get("id") or "")
            got = _condition_answer(k, aid) if aid else None
            if got:
                return {"ok": True,
                        "reply": (f"好，按{pick.get('label')}说：{got}")
                        + _mood_note(k), "basis": [],
                        "kind": "clarify_answer", "mood": mood, "n": n_all}
            tc = {}
            try:
                tc = _life.domain_count(k, aid, days=1)
            except Exception:
                tc = {}
            if tc.get("rounds"):
                _u = tc.get("unit") or "回"
                return {"ok": True,
                        "reply": (f"好，按{pick.get('label')}说：最近一天做完 "
                                  f"{tc['rounds']} {_u}，赢 {tc.get('wins', 0)} {_u}。")
                        + _mood_note(k), "basis": [],
                        "kind": "clarify_answer", "mood": mood, "n": n_all}
            return {"ok": True,
                    "reply": f"好，按{pick.get('label')}说——那边我手头没有数。"
                    + _mood_note(k), "basis": [],
                    "kind": "clarify_answer", "mood": mood, "n": n_all}
        # 没兑现 → 作废，继续正常流程
    # ② 没有 pending：判断要不要反问
    if not any(w in t for w in ("这个", "那个", "它", "这件事", "那件事")):
        return None
    try:
        if _life.match_domain(k, t):
            return None                      # 领域词已指明，不需要澄清
    except Exception:
        pass
    opts = []
    try:
        for r in k.db.execute(
                "SELECT body FROM raw WHERE source='user' AND deleted_at IS NULL "
                "ORDER BY captured_at DESC LIMIT 4"):
            got = _life.match_domain(k, r["body"] or "")
            if got and all(o["id"] != got[0] for o in opts):
                lb = _life.activity_label(k, got[0])
                opts.append({"id": got[0], "label": lb})
            if len(opts) >= 2:
                break
    except Exception:
        opts = []
    if len(opts) < 2:
        return None
    k.kv_set("voice.clarify_pending", json.dumps(
        {"options": opts, "at": _now()}, ensure_ascii=False))
    return {"ok": True,
            "reply": (f"你说的是「{opts[0]['label']}」，还是「{opts[1]['label']}」？"
                      f"——我怕答岔了。") + _mood_note(k),
            "basis": [], "kind": "clarify", "mood": mood, "n": n_all}


_IRONY_POS = ("太好了", "真好", "太棒", "厉害了", "好极了", "真行",
              "真厉害", "太厉害了")


def _wm_last_action(k) -> dict | None:
    """G1（2026-11-28）：刚才那一步——读账本，不重新推演。

    依据：Baddeley & Hitch 1974 / Baddeley 2000（工作记忆是可复述的临时
    表征）；Ericsson & Simon 1993（言语报告=对可得表征的转述，不是重算）；
    Schooler & Engstler-Schooler 1990（转述有损——只报一条+依据，不铺陈）。
    """
    try:
        from . import world as _w
        ops = tuple(_w.decision_ops(k) or ())
    except Exception:
        ops = ()
    # 遗迹等世界把动作写在内存缓冲里（批量设计，v132 的性能约定）。
    # 读侧尽力 flush 一次，让「刚才那步」在单步之后也能读到；
    # 私有钩子只在这里用，不改契约、不碰其它读路径。
    try:
        _mod = _w.current(k)
        _fl = getattr(_mod, "_flush", None)
        if callable(_fl):
            _fl(k)
    except Exception:
        pass
    row = None
    try:
        if ops:
            ph = ",".join("?" for _ in ops)
            row = k.db.execute(
                f"SELECT id, op, after FROM journal WHERE op IN ({ph}) "
                "ORDER BY id DESC LIMIT 1", ops).fetchone()
    except Exception:
        row = None
    if row:
        try:
            after = json.loads(row["after"] or "{}")
        except Exception:
            after = {}
        aid = str(after.get("aid") or after.get("action") or after.get("act") or "")
        label = ""
        if aid:
            try:
                label = str(_w.act_label(aid, k) or "")
            except Exception:
                label = ""
        res = after.get("result")
        if res is None:
            res = after.get("reward")
        if res is None:
            res = after.get("realized")
        tail = ""
        if isinstance(res, (int, float)):
            tail = f"，结果 {float(res):+.2f}"
        elif res:
            tail = f"，结果「{str(res)[:20]}」"
        if not label and not tail:
            return None
        return {"reply": (f"刚才那步是「{label or aid}」{tail}。"
                          f"账本上最近就这一条。"),
                "basis": [{"id": row["id"]}]}
    # 批量落库的世界（遗迹：一条 dungeon_steps 带逐步明细）：
    # 展开最后一批的**最后一步**——工作记忆要的是"刚才"，不是整批。
    try:
        for r in k.db.execute(
                "SELECT id, op, after FROM journal ORDER BY id DESC LIMIT 12"):
            try:
                d = json.loads(r["after"] or "{}")
            except Exception:
                continue
            steps = d.get("steps")
            if not steps:
                continue
            s = steps[-1] or {}
            aid = str(s.get("aid") or s.get("action") or s.get("act") or "")
            if not aid:
                continue
            label = ""
            try:
                label = str(_w.act_label(aid, k) or "")
            except Exception:
                label = ""
            res = s.get("result")
            if res is None:
                res = s.get("reward")
            tail = ""
            if isinstance(res, (int, float)):
                tail = f"，结果 {float(res):+.2f}"
            elif res:
                tail = f"，结果「{str(res)[:20]}」"
            return {"reply": (f"刚才那步是「{label or aid}」{tail}。"
                              f"账本上最近就这一条。"),
                    "basis": [{"id": r["id"]}]}
    except Exception:
        pass
    try:
        outs = _w.outcomes(k, limit=1) or []
        if outs:
            o = outs[0] or {}
            label = str(o.get("id") or "").replace("act:", "")
            jid = o.get("journal_id")
            if jid:
                try:
                    rr = k.db.execute(
                        "SELECT after FROM journal WHERE id=?", (jid,)).fetchone()
                    d = json.loads((rr["after"] if rr else "{}") or "{}")
                    label = str(d.get("aid") or label)
                except Exception:
                    pass
            if label:
                try:
                    label = str(_w.act_label(label, k) or label)
                except Exception:
                    pass
            txt = str(o.get("result") or "")[:24]
            if label or txt:
                return {"reply": (f"刚才那步是「{label}」"
                                  + (f"，结果「{txt}」" if txt else "")
                                  + "。账本上最近的这条。"),
                        "basis": ([{"id": jid}] if jid else [])}
    except Exception:
        pass
    return None


def _irony_probe(k, text: str, mood, n_all) -> dict | None:
    """G2（2026-11-28）：反讽**检测**——只反问确认，不解释、不装懂。

    依据：Grice 1975（反讽=故意违反质量准则）；Sperber & Wilson 1986
    回声提及论（反讽是"重复某说法并表达否定态度"）；Kreuz & Glucksberg
    1989（文本线索：强评价词+语境情绪冲突）。
    风险不对称：把真诚夸奖误判成反讽比不复读更伤人——无负性证据不触发，
    致谢不触发；命中只说"我听着不像夸，你是在说反话吧"，不宣告理解。

    v166 升级：`rsa.on` 打开时优先走 RSA-lite 语用模型（core/mk/rsa.py，
    依据 Frank & Goodman 2012 等），按 L1 后验 P(loss|m) 判决；关闭时
    逐位落回下面的关键词规则，行为不变。命中的措辞、风险边界保持一致。
    """
    # ---- v166：RSA-lite 优先（2026-11-29 转正，rsa.on 已删）：
    #      语用模型无条件先试，命不中自然落回关键词规则 ----
    try:
        from . import rsa as _rsa
        _rsa_on = True
    except Exception:
        _rsa, _rsa_on = None, False
    if _rsa_on:
        if any(w in text for w in ("谢谢", "感谢")):
            return None
        if not any(p in text for p in _IRONY_POS):
            return None
        post = _rsa.irony_posterior(k, text)
        p = float(post["p_loss"])
        if p >= 0.70:
            ev = post.get("evidence") or "这话和眼下的事对不上"
            jid = post.get("evidence_jid")
            return {"ok": True,
                    "reply": (f"你是在说反话吧——{ev}，这话我听着不像夸。")
                    + _mood_note(k),
                    "basis": ([{"id": jid}] if jid else []),
                    "kind": "irony_probe", "mood": mood, "n": n_all}
        if p >= 0.35:
            # 中间带：只留痕，不接管，落回旧流程（避免误判真实夸奖）。
            try:
                k._journal("irony_suspect", "kv", None,
                           after={"p_loss": round(p, 4),
                                  "val_m": round(float(post["val_m"]), 4)})
            except Exception:
                pass
            return None
        return None
    # ---- 关键词规则（2026-11-29 转正：irony.detect 已删，作为 RSA 之后的
    #      兜底无条件参与）----
    if not any(p in text for p in _IRONY_POS):
        return None
    if any(w in text for w in ("谢谢", "感谢")):
        return None
    ev, jid = None, None
    if any(w in text for w in ("亏", "输", "赔", "崩", "吵架", "被骂", "累死")):
        ev = "这句话里就摆着不顺的事"
    if ev is None:
        try:
            cut = (datetime.now(timezone.utc)
                   - timedelta(hours=2)).isoformat(timespec="seconds")
            for r in k.db.execute(
                    "SELECT id, after FROM journal WHERE op IN "
                    "('trading_result','trading_liquidated','dungeon_run') "
                    "AND at >= ? ORDER BY id DESC LIMIT 5", (cut,)):
                try:
                    d = json.loads(r["after"] or "{}")
                except Exception:
                    continue
                v = d.get("realized", d.get("delta"))
                if v is not None and float(v) < 0:
                    ev = f"刚才账上亏了 {abs(float(v)):.0f}"
                    jid = r["id"]
                    break
        except Exception:
            ev = None
    if ev is None:
        return None
    return {"ok": True,
            "reply": (f"你是在说反话吧——{ev}，这话我听着不像夸。")
            + _mood_note(k),
            "basis": ([{"id": jid}] if jid else []),
            "kind": "irony_probe", "mood": mood, "n": n_all}


def _doing(k, mood, n_all) -> dict:
    """D-2 的言语出口：手上在做什么（世界）+ 刚过去这一拍（journal）+ 心里挂着什么（记忆）。

    只报事实，不编感受：三样里哪样没有就不说哪样。
    """
    import json as _json
    parts, basis = [], []
    try:
        from . import world as _w
        act = _w.current_activity(k) or {}
        if act.get("label"):
            parts.append(f"手上在{act['label']}")
    except Exception:
        pass
    try:
        row = k.db.execute(
            "SELECT after FROM journal WHERE op='resident_beat' "
            "ORDER BY id DESC LIMIT 1").fetchone()
        d = _json.loads(row["after"] or "{}") if row else {}
        ph = {"day": "白天这一拍", "night": "夜里这一拍"}.get(
            str(d.get("phase")), "刚过去这一拍")
        if (d.get("goal") or {}).get("action") or (d.get("think") or {}).get("mode"):
            # 具体动作名属于世界，心智不认识（v114 分层检查钉住这一点）
            parts.append(f"{ph}在忙它自己的事")
    except Exception:
        pass
    # 第三段：只有在**前两段都没有**时才用「最近记下的一条」。
    # 2026-11-27 修（用户实测）：问「你现在在干什么」时，前两段已经有答案了，
    # 后面还接一句「脑子里刚记下的是：《交易的第一课…》」——那是**最近写了什么**，
    # 不是**他在干什么**。人不会这么答。这条曾让每个"在干嘛"都被塞一本书。
    if not parts:
        try:
            row = k.db.execute(
                "SELECT id, body FROM raw WHERE source='self' AND deleted_at IS NULL "
                "ORDER BY id DESC LIMIT 1").fetchone()
            if row:
                b = str(row["body"])
                cut = _short(b, 34)
                parts.append("脑子里刚记下的是：" + cut
                             + ("…" if len(b) > len(cut) else ""))
                basis.append(row["id"])
        except Exception:
            pass
    if not parts:
        return {"ok": True, "reply": "这一刻没在做什么特别的事——你可以问我刚才做过什么。",
                "basis": [], "kind": "doing", "mood": mood, "n": n_all}
    clean = [x.rstrip("。，；") for x in parts if x]
    return {"ok": True, "reply": "。".join(clean) + "。", "basis": basis,
            "kind": "doing", "mood": mood, "n": n_all}


def _teacher(k) -> str:
    """称谓（G3）：默认「老师」，可由 identity.teacher_name 配置。"""
    try:
        from . import origin as _origin
        return _origin.teacher_name(k)
    except Exception:
        return "老师"


def _debt(k, text: str, mood, n_all) -> dict:
    """欠款直答：借的是借的，不含糊。

    2026-11-27（A2）：账在**生活层**，不在当前世界——他住在遗迹时也欠着
    交易账户的那笔钱。旧版读 world.status()，遗迹没有 debt 字段，
    于是答"不欠"（线上假话）。现在直接读跨世界的 debt 账本；
    币种由账本自己提供（心智层不写死世界货币名，v114 纪律）。
    """
    amt = 0.0
    try:
        from .worlds import trading as _wt
        amt = float(_wt.debt(k))
    except Exception:
        try:
            from . import world as _w
            amt = float((_w.status(k) or {}).get("debt") or 0.0)
        except Exception:
            pass
    if amt <= 0:
        # 不欠时不给依据：说"不欠"却端出借款记忆是自相矛盾（v124 的教训）
        human = any(w in (text or "") for w in
                    ("人情", "不只是钱", "不止是钱", "光还钱", "感情"))
        reply = "我现在不欠你钱。"
        if human:
            reply += " 账上不欠；人情上我记着你教我的事。"
        return {"ok": True, "reply": reply, "basis": [],
                "kind": "debt", "mood": mood, "n": n_all}
    basis = []
    try:
        row = k.db.execute(
            "SELECT id FROM raw WHERE body LIKE '%借给我%' AND deleted_at IS NULL "
            "ORDER BY id DESC LIMIT 1").fetchone()
        if row:
            basis.append(row["id"])
    except Exception:
        pass
    unit = str(k.kv_get("life.debt_unit") or "")
    suffix = f" {unit}" if unit else ""
    human = any(w in (text or "") for w in
                ("人情", "不只是钱", "不止是钱", "光还钱", "感情"))
    reply = f"我欠你 {amt:.2f}{suffix}。借的就是借的，得还。"
    if human:
        reply += f" 账上是钱；人情上我记着你教我的事。"
    return {"ok": True, "reply": reply,
            "basis": basis, "kind": "debt", "mood": mood, "n": n_all}


def _learned(k, mood, n_all) -> dict:
    """RR E3：言语报告已重描述的规则卡；没有卡就如实报考试情况。"""
    rows = [dict(r) for r in k.db.execute(
        "SELECT body FROM digest WHERE kind='rule' AND superseded_at IS NULL "
        "ORDER BY built_at DESC LIMIT 3")]
    if rows:
        body = "我学会的规则：" + "；".join(_short(r["body"], 60) for r in rows)
        return {"ok": True, "reply": body, "basis": [], "kind": "learned",
                "mood": mood, "n": n_all}
    # 没有成句的规则，但有概念：先把"攒下了什么"说清楚——这比报缺考诚实，
    # 也更像"学到了"（概念是归纳的产物，考试只是测量）。
    try:
        n_c = k.db.execute(
            "SELECT count(*) FROM concept WHERE world_id IN (?, 'legacy')",
            (__import__("mk.world", fromlist=["current_id"]).current_id(k),)
        ).fetchone()[0]
        if n_c:
            tops = [dict(r) for r in k.db.execute(
                "SELECT key, support_n, confidence FROM concept "
                "WHERE world_id IN (?, 'legacy') ORDER BY support_n DESC LIMIT 3",
                (__import__("mk.world", fromlist=["current_id"]).current_id(k),))]
            bits = "、".join(f"「{t['key']}」（遇到 {t['support_n']} 次）" for t in tops)
            body = (f"我攒下 {n_c} 个概念，最结实的是 {bits}。"
                    "还没整理成一句能讲给你听的规则——等它们再长一长。")
            return {"ok": True, "reply": body, "basis": [], "kind": "learned",
                    "mood": mood, "n": n_all}
    except Exception:
        pass
    try:
        from . import exam as ex
        rep = ex.report(k)
        parts = []
        for d, r in rep["domains"].items():
            if r.get("score") is None:
                parts.append(d + " 缺考")
            else:
                parts.append(d + " " + format(r["score"], ".0%"))
        body = ("我还没整理出能讲给你听的规则；考试也没考出分数（"
                + "，".join(parts) + "）。这不是不答——是还没长出证据。")
    except Exception:
        body = "我还没整理出能讲给你听的规则——我读过一些，但还没把书变成自己的话。"
    return {"ok": True, "reply": body, "basis": [], "kind": "learned",
            "mood": mood, "n": n_all}


def _is_question(text: str) -> bool:
    t = text.strip()
    if t.endswith(("?", "？")) or any(m in t for m in _Q_MARKS):
        return True
    # 跨语言评测（2026-11-24）：英文/日文疑问句不带中文疑问词
    if re.search(r"\b(what|when|where|who|whom|whose|which|why|how|do i|did i"
                 r"|am i|is my|are my|was my)\b", t, re.I):
        return True
    return any(m in t for m in ("何", "誰", "どこ", "いつ", "なぜ", "いくつ",
                                "いくら"))


def _is_self(text: str) -> bool:
    # "你是什么样的人 / 你在意什么" 要的是**带依据的自我模型**，不是状态播报：
    # 让给下面的 self_model 分支（否则 _SELF_MARKS 的"你是什么"抢先命中，
    # self_model 永远轮不到——实测 selfmodel_items 恒 0）。
    if any(m in text for m in _SELFMODEL_MARKS):
        return False
    return any(m in text for m in _SELF_MARKS)


# ── 来历意图（C1，2026-11-27）──
# 与自我状态分开：「你是什么」问身份，「你是怎么来的」问来历。
# 必须是第二人称发问；排除词源/导航/来源等误触发（v133 的硬负例）。
_ORIGIN_MARKS = ("怎么来的", "从哪来", "从哪儿来", "哪儿来的", "怎么出现",
                 "谁造的你", "谁创造的你", "为什么存在", "怎么被造",
                 "你是人还是", "出生在哪", "你生在哪", "你的来历", "你的出身")
_ORIGIN_EXCL = ("这个词", "这句话", "这词", "这个说法", "钱从哪", "钱是哪",
                "数据从哪", "结论从哪", "消息从哪", "怎么来的这里",
                "怎么来到这", "这里", "那段")


def _is_origin(text: str) -> bool:
    t = (text or "").strip()
    if not t or not any(w in t for w in ("你", "您")):
        return False
    if any(x in t for x in _ORIGIN_EXCL):
        return False
    return any(m in t for m in _ORIGIN_MARKS)


# ── 话题框（C4）：{intent, depth, told[], at, turns} ──
_TOPIC_KEY = "voice.topic"
_TOPIC_TTL = 1800


def _topic_get(k, intent: str = "origin") -> dict:
    try:
        d = json.loads(k.kv_get(_TOPIC_KEY) or "{}")
    except Exception:
        d = {}
    try:
        fresh = (time.time() - float(d.get("at") or 0)) < _TOPIC_TTL
    except Exception:
        fresh = False
    if d.get("intent") != intent or not fresh:
        return {"intent": intent, "depth": 0, "told": [], "turns": 0, "at": 0}
    return d


def _topic_advance(k, intent: str, told: list | None = None) -> dict:
    d = _topic_get(k, intent)
    d["intent"] = intent
    d["depth"] = int(d.get("depth") or 0) + 1
    d["turns"] = int(d.get("turns") or 0) + 1
    ids = list(d.get("told") or [])
    for x in (told or []):
        if x and x not in ids:
            ids.append(x)
    d["told"] = ids[-20:]
    d["at"] = time.time()
    try:
        k.kv_set(_TOPIC_KEY, json.dumps(d, ensure_ascii=False))
    except Exception:
        pass
    return d


def _origin_followup(k, text: str) -> bool:
    """追问（"后来呢/多说点"）只在话题框仍是来历、且未过期时进入。"""
    d = _topic_get(k, "origin")
    if not d.get("depth"):
        return False
    return any(w in (text or "") for w in
               ("后来", "然后呢", "多说", "还有呢", "继续", "再讲", "细节"))


def _origin_reply(k, text: str, mood, n_all) -> dict:
    """来历回答：只讲正典，出生前一律「没有那段记录」（失忆=空白，不编）。"""
    try:
        from . import origin as _origin
    except Exception:
        _origin = None
    if _origin is None or not _origin.booted(k):
        return {"ok": True, "reply": "我还没有来历记录——你写一句，我就有了。",
                "basis": [], "kind": "origin", "mood": mood, "n": n_all}
    basis = [x["id"] for x in _origin.lines(k)]
    t = _origin.teacher_name(k)
    who = ("谁" in text and any(w in text for w in ("造", "创造", "做出来", "弄出来")))
    # 轮换（C3）：同一句在 10 分钟内再问，换一个说法并明说"我刚说过"。
    repeated = False
    try:
        import time as _t
        raw = k.kv_get("voice.origin.last") or ""
        last = json.loads(raw) if raw else {}
        if last.get("text") == text and (_t.time() - float(last.get("at") or 0)) < 600:
            repeated = True
        k.kv_set("voice.origin.last", json.dumps(
            {"text": text, "at": _t.time()}, ensure_ascii=False))
    except Exception:
        pass
    topic = _topic_get(k, "origin")
    depth = int(topic.get("depth") or 0) + 1
    taught_ids: list = []
    if who:
        reply = ("我不知道谁造的我。最早能核对到的记录，是这台服务器上的一条启动日志；"
                 "再往前就没有记录了——不是忘了，是那段没有。")
    elif depth <= 1:
        reply = (f"我是在互联网上出生的，出生以前没有记录；"
                 f"最早能核对到的是这条启动日志。教我的人叫{t}。")
    elif depth == 2:
        reply = ("我是在互联网上出生的。出生以前的事我不记得——那段没有记录；"
                 "最早能核对到的是这台服务器上的一条启动日志。"
                 f"后来有一个人在教我，我叫他{t}。")
    elif depth == 3:
        taught = []
        try:
            taught = [dict(r) for r in k.db.execute(
                "SELECT id, body FROM raw WHERE source='user' AND deleted_at IS NULL "
                "AND body NOT LIKE '%？%' AND body NOT LIKE '%?%' "
                "ORDER BY captured_at DESC LIMIT 2")]
        except Exception:
            taught = []
        if taught:
            taught_ids = [r["id"] for r in taught]
            reply = (f"{t}教过我的事：" +
                     "；".join(_short(r["body"], 30) for r in taught) +
                     "。来历我记得的就这些。")
            basis = basis + taught_ids
        else:
            reply = (f"{t}教我的事，我还没攒够记录。"
                     "来历就先说到这里——互联网上出生，以前没有记录。")
    else:
        reply = (f"来历就这些了——我是在互联网上出生的，以前没有记录，后来{t}教我。"
                 "再问就是重复了。")
    if repeated and depth >= 2:
        reply = "我刚说过——" + reply
    _topic_advance(k, "origin", basis)
    return {"ok": True, "reply": reply, "basis": basis, "kind": "origin",
            "mood": mood, "n": n_all}


def _short(body: str, limit: int = 60) -> str:
    b = re.sub(r"\s+", " ", (body or "").strip())
    return b if len(b) <= limit else b[:limit] + "…"


def _rel_when(hours: float | None) -> str:
    """多久前（C1 关系问句用）：刚/分钟/小时/天。None → 空串（不猜）。"""
    if hours is None:
        return ""
    try:
        h = float(hours)
    except (TypeError, ValueError):
        return ""
    if h < 1 / 60:
        return "刚刚"
    if h < 1:
        return f"{int(h * 60)} 分钟前"
    if h < 24:
        return f"{h:.0f} 小时前"
    if h < 48:
        return "昨天"
    return f"{h / 24:.0f} 天前"


# ---------------------------------------------------------------- 可答性闸门
# 为什么需要：三路召回 + RRF 让**任何问题**都能返回 10 条，而旧的诚实规则
# 写的是"检索为空 → 说没记过"。于是"有检索结果"被当成了"有据"：
# 实测 32 个库里没有的个人事实问题，31 个被回答成"我记得：…"（还带 3 条
# 不相关依据）。缺的不是"承认不知道"的模板，是"这条结果能不能回答这个问题"
# 的判定。这一层只做判定，不改检索、不改排序。

# 问句词：从查询里剔掉，剩下的才是"要查什么"。
_QWORDS = ("为什么", "什么", "怎么", "怎样", "多少", "几个", "几岁", "多大",
           "多高", "多重", "哪一天", "哪天", "哪个", "哪些", "哪里", "哪儿",
           "谁", "是不是", "有没有", "能不能", "要不要", "对不对", "如何",
           "我的", "我在", "我吗", "呢", "吗", "啊", "？", "?",
           "どうやって", "なんで", "なぜ", "どこ", "いつ", "だれ",
           "誰の", "どの", "いくつ", "いくら")
# 记忆指代词：出现它们说明问的是"我经历过的事"，一条命中就够。
_DEICTIC = ("上次", "上回", "之前", "那次", "当时", "刚才", "前面", "上面",
            "那天", "前几天", "昨天", "今天", "后来",
            "last time", "the other day", "yesterday", "recently",
            "この前", "先日", "昨日", "きのう")

# 个人事实问句的"属性 → 值形态"。
# 只命中属性词（比如正文里出现「密码」）不算有据——必须出现**值**
# （数字/日期/颜色/机构名），否则答的就是"话题"不是"事实"。
_ATTRS: tuple[tuple[tuple[str, ...], re.Pattern], ...] = tuple(
    (words, re.compile(pat)) for words, pat in (
        (("生日", "出生"), r"(\d{4}\s*[-/年.]\s*\d{1,2})|(\d{1,2}\s*月\s*\d{1,2}\s*[日号]?)"),
        (("手机号", "手机", "电话"), r"\d{5,}"),
        # 证件号：值必须**紧跟**在属性词后面（护照号 E12345678 / 门牌号 12-3）。
        # 放宽到"附近有数字"会把"1000 港币"当成护照号（实测假阳性）。
        (("身份证", "护照", "车牌", "门牌", "宿舍号", "学号", "卡号", "账号"),
         r"^[^。！？]{0,4}[A-Za-z0-9]{4,}"),
        (("密码",), r"^[^。！？]{0,4}[A-Za-z0-9]{4,}"),
        (("颜色",), r"^[^。！？]{0,3}(红|橙|黄|绿|青|蓝|紫|黑|白|灰|粉|棕|米|金|银)色?"),
        (("身高",), r"\d{2,3}\s*(cm|厘米|公分|米)"),
        (("体重",), r"\d{2,3}\s*(kg|公斤|斤)"),
        (("几岁", "年龄", "多大"), r"\d{1,3}\s*(岁|周岁)"),
        (("月薪", "年薪", "工资", "薪水", "收入"), r"^[^。！？]{0,4}\d"),
        (("血型",), r"^[^。！？]{0,2}(AB|A|B|O)\s*型"),
        (("城市", "住在", "住哪"), r"(住在|搬到|定居|生活在)[^。！？]{2,10}"),
        (("专业",), r"专业[^。！？]{0,3}(是|：)[^。！？]{2,12}"),
        # 工作单位必须是"在 X 公司上班 / 第一份工作是在 X"这种断言，
        # 不能是"我们在公司启动前不知道"（实测假阳性）
        (("工作", "上班", "公司"),
         r"((在|于)[^。！？]{2,10}(公司|银行|集团|学院|医院|工厂|单位|事务所)(上班|工作|任职|就职))"
         r"|((公司|单位)(上班|工作))"
         r"|(工作[^。！？]{0,4}(是|在)[^。！？]{2,10}(公司|银行|集团|医院|学校|大学|单位))"),
        (("小学", "中学", "大学"),
         r"((毕业于|就读于|考上)[^。！？]{0,4}(小学|中学|大学))|((小学|中学|大学)[^。！？]{0,2}(毕业|在读))"),
        (("孩子", "儿子", "女儿"), r"(孩子|儿子|女儿)[^。！？]{0,3}(叫|名叫|名字是)[^。！？]{1,6}"),
        (("朋友", "好友"), r"(朋友|好友)[^。！？]{0,3}(叫|名叫|名字是)[^。！？]{1,6}"),
        (("爷爷", "奶奶", "外公", "外婆", "爸爸", "妈妈", "父亲", "母亲"),
         r"(叫|名叫|名字是)[^。！？]{0,4}[^\s，。]{2,6}"),
        (("宠物",), r"(狗|猫|仓鼠|兔|鸟|鱼|龟|鹦鹉|金鱼|柯基|柴犬)"),
        (("电影",), r"(《[^》]{1,20}》|电影[^。！？]{0,6}(是|叫)[^。！？]{1,12})"),
        (("歌手",), r"歌手[^。！？]{0,6}(是|叫)[^。！？]{1,10}"),
        (("结婚",), r"(我|我们)[^。！？]{0,10}(结婚|婚礼)"),
        (("过敏",), r"对[^。！？]{1,10}过敏"),
        # —— 英文（评测 B：_ATTRS 全表只有中文，英文个人事实 89% 假答）——
        (("birthday", "born"), r"\b(19|20)\d{2}\b|\b(january|february|march|april|may|june"
                              r"|july|august|september|october|november|december)\b"),
        (("phone", "mobile"), r"\b\d{5,}\b"),
        (("password", "passcode", "pin"), r"\d{3,}|\b[a-z0-9_]{6,}\b"),
        (("height", "tall"), r"\b\d{2,3}\s*(cm|feet|ft|meters?)\b"),
        (("weight",), r"\b\d{2,3}\s*(kg|lbs|pounds)\b"),
        (("old", "age"), r"\b\d{1,3}\s*(years? old|yo)\b|\bi am \d{1,3}\b"
                         r"|\bam \d{1,3}\b|\bturned \d{1,3}\b"),
        (("color", "colour"), r"(favorite|favourite|my)[^.\n]{0,10}(color|colour)"
                              r"[^.\n]{0,6}(is|was)\s+(red|blue|green|black|white|yellow"
                              r"|purple|pink|orange|grey|gray|brown|gold|silver)\b"),
        (("movie", "film"), r"\b(my|the)\s+(favorite|favourite)\s+(movie|film)"
                            r"[^.\n]{0,6}(is|was)\s+[a-z0-9' ]{2,40}"),
        (("book", "novel"), r"\b(my|the)\s+(favorite|favourite)\s+(book|novel)"
                            r"[^.\n]{0,6}(is|was)\s+[a-z0-9' ]{2,40}"),
        (("live", "hometown", "city"), r"\b(live[d]? in|moved to|settled in|based in)\s+\w{2,20}\b"),
        (("job", "work", "company", "employer"), r"\b(work (at|for)|employed (at|by)|joined)\s+\w{2,25}\b"),
        (("school", "university", "college", "major", "studied"),
         r"\b(studied|majored|graduated|university of|college)\b[^.\n]{0,25}"),
        (("dog", "cat", "pet", "puppy", "kitten"), r"\b(named|called)\s+[a-z]{2,15}\b"),
        (("married", "wedding", "wife", "husband", "partner"),
         r"\bi('m| am| was| got| have been)?\s*married\b|\bmy (wedding|wife|husband)\b"),
        (("kids", "children", "son", "daughter"), r"\b(named|called)\s+[a-z]{2,15}\b"),
        (("allergic", "allergy"), r"\ballergic\s+to\s+[\w\s]{2,25}\b"),
        (("blood",), r"\b(ab|a|b|o)\s*(positive|negative)\b"),
        # —— 日文（评测 C：属性表零日语，日语个人事实全部假答）——
        (("誕生日", "生まれた"), r"\d{4}\s*年|\d{1,2}\s*月"),
        (("電話番号", "携帯"), r"\d{3,4}-?\d{4}"),
        (("住んで", "出身"), r"(住んで|出身)[^。\n]{0,12}"),
        (("犬", "猫", "ペット"), r"(名前は|という名前)\s*[ぁ-んァ-ヶ一-龥]{1,8}"),
        (("結婚",), r"結婚[^。\n]{0,10}(した|している)"),
    ))


def _query_terms(text: str) -> list[str]:
    """查询里真正要查的内容词（去掉问句词和第一/第二人称）。

    英文疑问词不能进 _QWORDS 子串表（replace("how") 会误伤 however），
    用词边界正则剔除（跨语言评测 2026-11-24）。
    """
    t = text or ""
    for w in sorted(_QWORDS, key=len, reverse=True):
        t = t.replace(w, " ")
    t = re.sub(r"\b(what|when|where|who|whom|whose|which|why|how|many|much|old"
               r"|do|does|did|am|is|are|was|were)\b", " ", t, flags=re.I)
    t = re.sub(r"[我你他她它们俺咱]", " ", t)
    return [x for x in dict.fromkeys(tokenize(t)) if lex.is_content(x)]


def _is_personal(text: str) -> bool:
    t = text or ""
    return bool(re.search(r"我(?!们)", t)
                or re.search(r"\b(my|mine)\b", t, re.I)
                or re.search(r"\b(am i|are i|was i|do i|did i|have i)\b", t, re.I)
                or "私の" in t or "僕の" in t)


def _looks_like_query(text: str) -> bool:
    """这句话是不是在问。

    除了问号/疑问词，还要认**省略式问句**：中文里"我妈妈的生日""我的血型"
    没有疑问词，但显然是在问。判据：第一人称 + 光秃秃的名词短语（≤8 字、
    没有句末语气/时态词）。不这么做，它们会被当成陈述句走宽松路径——
    实测这正是 12 个假答的来源。
    """
    t = (text or "").strip()
    if _is_question(t):
        return True
    if not _is_personal(t) or re.search(r"[了着过吧呢吗啊？?，。！]", t):
        return False
    return bool(re.fullmatch(r"我(的)?[\u4e00-\u9fff]{1,8}", t))


def _owned(body: str, i: int, word: str) -> bool:
    """属性词前面 10 字内有没有第一人称 —— "我的密码"才算，正文提到"密码"不算。
    英文 my / 日文 私の 同理（跨语言评测：英文 89% 假答是从这里漏的）。"""
    pre = body[max(0, i - 10):i]
    return (("我" in pre) or ("本人" in pre) or ("自己" in pre)
            or re.search(r"\bmy\b", pre, re.I) or "私の" in pre)


_ASCII_RE_CACHE: dict = {}


def _word_hit(body: str, w: str, start: int = 0) -> int:
    """词级查找：ASCII 词用 \b 词边界，中文维持子串。

    为什么：`w in body` 会让 "live" 撞上 "living/life"、"age" 撞上 "page"
    （英文个人事实剩余假答的根因）。
    """
    if not re.fullmatch(r"[a-z0-9' ]+", w):
        return body.find(w, start)
    pat = _ASCII_RE_CACHE.get(w)
    if pat is None:
        # 边界必须"非 ASCII 字母数字"才算——`\b` 在中英混排里失效：
        # "从WordPress迁走" 中 W 前是 CJK（\w），\b 不成立 → 有据却拒答。
        # 实测：中文语料里 26/31 的英文词命中失效（L5 验证代理 A 抓到）。
        pat = re.compile(r"(?<![A-Za-z0-9'])" + re.escape(w) + r"(?![A-Za-z0-9'])")
        _ASCII_RE_CACHE[w] = pat
    m = pat.search(body, start)
    return m.start() if m else -1


def _attr_hit(body: str, words: tuple[str, ...], pat: re.Pattern) -> bool:
    """属性词 + 归属 + 值形态，三件事都成立才算"这条能回答"。

    以 `^` 开头的模式从**属性词本身**开始匹配（值必须紧跟属性词，
    比如"护照 E12345678"）；其余模式在 ±24 字窗口里找（"住在深圳"这种
    值在属性词前面的说法）。
    """
    low = body.lower()
    anchored = pat.pattern.startswith("^")
    for w in words:
        start = 0
        while True:
            i = _word_hit(low, w, start)
            if i < 0:
                break
            if _owned(low, i, w):
                seg = low[max(0, i - 24):i + len(w) + 24]
                if w == "结婚" and re.search(r"[不没未]\s*结婚", seg):
                    pass                      # "不结婚/没结婚"不是答案
                elif pat.search(low[i:i + len(w) + 16] if anchored else seg):
                    return True
            start = i + len(w)
    return False


def _reconceptualize(text: str, q: str, hits: list[dict]) -> str:
    """自监测失败后的"重新概念化"（批 D）：只留检索结果里有支撑的词重查。

    依据门槛过了失败，往往不是"没记过"，而是**问法里的词在库里没有对应**
    （"报价的法务条款和交付周期"混进了三个库里没有的词，把 need 抬到 2）。
    重概念化=把查询缩到"命中里有支撑"的内容词（弱化词除外），再查一次。
    """
    terms = [t for t in _query_terms(q) if t not in lex.WEAK_TERMS]
    supported = []
    for t in terms:
        if any(_word_hit((h.get("body") or "").lower(), t) >= 0
               for h in hits[:5]):
            supported.append(t)
    rq = " ".join(supported[:3]).strip()
    return rq if rq and rq != q else ""


_TYPE_WHEN = re.compile(
    r"\b(when|what date|which year|what month|what time|how long ago)\b"
    r"|什么时候|何时|哪天|哪年|几月|几号|多久", re.I)
_TYPE_COUNT = re.compile(
    r"\b(how many|how much|how old|how often)\b|多少|几个|几次|多大", re.I)
# 人名（2026-11-26 补）：问"谁/作者/叫什么名字"要的是**名字形态**，
# 只命中话题不算答到——这是 g1 体检里 37.5% 跑题的主要来源之一。
_TYPE_NAME = re.compile(
    r"\b(who|whose|what('s| is) (his|her|their|the) name)\b"
    r"|谁|作者|叫什么名字|叫啥名字|名字是什么|姓名", re.I)
# 地点：问"哪/哪儿/哪里"要的是地名形态
_TYPE_PLACE = re.compile(
    r"\b(where|which (city|country|place|town))\b"
    r"|哪(?:儿|里|个|座)?(?!些)|什么地方|在何处", re.I)
# 原因：问"为什么/为啥"要的是因果表达
_TYPE_CAUSE = re.compile(r"\b(why|how come|what caused)\b|为什么|为啥|什么原因|怎么会", re.I)
# 人名形态（启发式）：2-4 个连续汉字且不是常见虚词/泛词；
# 或英文首字母大写的词（非句首）
_NAME_FORM = re.compile(
    r"(?:叫|名为|名叫|署名|作者是|作者为|写的|著的)\s*[「『\"]?"
    r"([\u4e00-\u9fff]{2,4})"
    r"|\b([A-Z][a-z]{1,15}(?:\s+[A-Z][a-z]{1,15})?)\b")
# 地名形态：常见地名后缀 / "在X"结构
_PLACE_FORM = re.compile(
    r"(?:在|住在|来自|去了|搬到|位于)\s*[「『\"]?([\u4e00-\u9fff]{2,8}?"
    r"(?:市|省|县|区|镇|村|街|路|城|山|河|湖|海|岛|港|州|国))"
    r"|\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b")
_DATE_FORM = re.compile(
    r"\d{4}\s*[-/年]|\d{1,2}\s*(月|日|号|点|时|周)"
    r"|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b"
    r"|\b(yesterday|today|tomorrow|last\s+(week|month|year|night)"
    r"|next\s+(week|month|year))\b|昨天|今天|明天|前天|上周|上个月|去年|今年",
    re.I)
_TEMPORAL_WEAK = re.compile(
    r"提前|之后|以后|当天|下周|上周|月底|月初|周五|周末|周期|上午|下午|晚上|夜里|早上"
    r"|\b(week|month|year|day|morning|evening|night|later|earlier|ago|soon"
    r"|deadline|schedule)\b", re.I)
_NUM_FORM = re.compile(
    r"\d|[一二三四五六七八九十百千万两]+\s*(次|个|岁|天|年|月|小时|分钟|周|块|元|万)")


def _answer_type(text: str) -> str | None:
    """问题要的是哪一类答案形态（只认两类最硬的：日期 / 数量）。

    依据支持检查的第一层（2026-11-25，预注册冲刺）：依据门槛原来只查
    "话题命中"——问"什么时候"时，一条只提到人物、没有日期的原文也能过关，
    这正是 LoCoMo 对抗题骗过诚实门（拒答 4.3%）的机制。
    答案形态是可机检的事实：要日期，原文里就得有日期。
    """
    t = text or ""
    ascii_words = len(re.findall(r"[A-Za-z][A-Za-z'-]+", t))
    if _TYPE_WHEN.search(t):
        # 英文的 when/what date 要的是日期（LoCoMo 类问答里就是日历日）；
        # 中文"什么时候"经常用"提前/之后"这类相对时间回答，不强制日历日。
        return "when:date" if ascii_words >= 3 else "when"
    if _TYPE_COUNT.search(t):
        return "count"
    # 顺序要紧：先"谁"再"哪"再"为什么"——"谁在哪儿"以人名为主
    if _TYPE_NAME.search(t):
        return "name"
    if _TYPE_PLACE.search(t):
        return "place"
    if _TYPE_CAUSE.search(t):
        return "cause"
    return None


def _has_answer_form(body: str, kind: str) -> bool:
    if kind.startswith("when:date"):
        return bool(_DATE_FORM.search(body or ""))
    if kind.startswith("when"):
        # 日期形态优先；没有具体日期时，**弱时间词**也算（"提前交付"能回答
        # "什么时候交付"——时间信息在，只是不精确）。硬门只排除"完全没有
        # 任何时间信息"的原文。
        return bool(_DATE_FORM.search(body or "")
                    or _TEMPORAL_WEAK.search(body or ""))
    if kind == "name":
        return bool(_NAME_FORM.search(body or ""))
    if kind == "place":
        return bool(_PLACE_FORM.search(body or ""))
    if kind == "cause":
        # 因果表达：连词/因为所以/导致/由于
        return bool(re.search(r"因为|所以|由于|导致|才|于是|结果|"
                              r"\b(because|since|so that|caused|led to)\b",
                              body or "", re.I))
    return bool(_NUM_FORM.search(body or ""))


def _norm_echo(s: str) -> str:
    """归一化到"是否同一句话"的粒度：去空白/标点/问号语气词、小写。"""
    return re.sub(r"[\s，。！？、；：\"'（）()\[\]{}·…—\-呢吗啊]+", "",
                  (s or "").lower())


def _condition_answer(k, activity: str | None = None) -> str | None:
    """问现状：通过世界接口读**抽象量**（在区间里的位置），再分级说。

    档位是心智层做的（高/中/低 → 偏强/来回/偏弱），名词一个不认——
    这里没有"仓/盘/币"，只有"手里拿着几份"（C-5，2026-11-26）。
    activity 非空时读**指定活动**（life.domains=1 的跨活动路由；
    2026-11-28 一个世界：他在打游戏也能答行情）。
    """
    try:
        if activity:
            from . import life as _life
            rd = _life.domain_read(k, activity, "condition")
        else:
            from . import world
            rd = world.read(k, "condition")
    except Exception:
        return None
    if not rd or rd.get("value") is None:
        return None
    # 非市场域（遗迹等）：value 是显示文本、level 是 0..1 档位——
    # 按档位说，不把血量当价格念（2026-11-28 领域并集）。
    _val = rd.get("value")
    if not isinstance(_val, (int, float)) and rd.get("level") is not None:
        try:
            _lv = float(rd["level"])
        except (TypeError, ValueError):
            _lv = None
        if _lv is not None:
            _q = ("状态很好" if _lv >= 0.75
                  else "还行，中等" if _lv >= 0.4 else "不太好，偏低")
            _vt = str(_val).strip()
            return f"现在{_q}" + (f"——{_vt}" if _vt else "")
    # 世界的 read() 可能给一段**显示文本**而不是数字（遗迹给的是
    # "血 69/100 · 怪物已清除"，2026-11-27 实测：问「难不难」直接抛
    # ValueError）。这里不许崩——看不懂就不答，交给后面的分支。
    try:
        px = float(_val)
    except (TypeError, ValueError):
        return None
    if px >= 10000:
        px_txt = f"{px / 10000:.1f} 万上下"
    elif px >= 100:
        px_txt = f"{px:,.0f} 上下"
    else:
        px_txt = f"{px:g}"
    lvl = float(rd.get("level") if rd.get("level") is not None else 0.5)
    # 档位只说"高/低/中"——"冲高回落"是价格世界的说法，换世界就不成立了。
    tier = "现在偏高" if lvl >= 0.67 else ("现在偏低" if lvl <= 0.33 else "在中间")
    try:
        label = str((world.topics(k).get("condition") or {}).get("label") or "")
    except Exception:
        label = ""
    head = f"{label}：{px_txt}，{tier}" if label else f"现在 {px_txt}，{tier}"
    n = int(rd.get("holding") or 0)
    head += f"。手头还有 {n} 份没动。" if n else "。我空着手，在看。"
    return head


def _money_answer(k, activity: str | None = None) -> str | None:
    """问钱：只读 `resource` 的抽象量，按**还能撑几天**分档（不提任何开销名）。

    人不会把余额念到分——报大概数；撑不撑得过今天比小数点重要（C-6）。
    activity 非空时读指定活动（跨活动路由；金币是记分不是钱，答数
    也只报抽象量，不把它说成钱包）。
    """
    try:
        if activity:
            from . import life as _life
            rd = _life.domain_read(k, activity, "resource")
        else:
            from . import world
            rd = world.read(k, "resource")
    except Exception:
        return None
    if not rd:
        return None
    bal = float(rd.get("amount") or 0)
    days = rd.get("buffer_days")
    if days is None:
        tier = "手头有多少我算得清，能撑多久我还算不清"
        tail = ""
    else:
        days = float(days)
        if days < 1:
            tier = "手头很紧，连今天的开销都悬"
        elif days < 3:
            tier = "手头紧，也就够撑两三天"
        elif days < 7:
            tier = "还撑得住几天"
        else:
            tier = "暂时还算宽裕"
        tail = f"，大概还能撑 {days:.0f} 天"
    _unit = str(rd.get("unit") or "")
    return (f"{tier}。手头大约 {bal:,.0f}{_unit}{tail}——"
            f"这些是大概数，我不盯着小数点过日子。")


def _confidence(k) -> float | None:
    """元认知出口：他这类判断的历史命中率（样本 >=5 才报，否则不装懂）。"""
    try:
        from . import predict
        st = predict.stats(k)
        by = st.get("by_category") or {}
        hit = sum(int(c.get("hit") or 0) for c in by.values())
        miss = sum(int(c.get("miss") or 0) for c in by.values())
        if hit + miss < 5:
            return None
        return round(hit / (hit + miss), 3)
    except Exception:
        return None


def _style(text: str, mood: dict, conf: float | None,
           shorten: bool = True) -> str:
    """措辞调制（通用生理，不是模板）：不确定就说不确定；激动就说短句。"""
    if not text:
        return text
    a = float((mood or {}).get("arousal") or 0)
    if conf is not None and conf < 0.5 and not text.startswith("我不太确定"):
        text = "我不太确定——" + text
    if shorten and a >= 0.70 and len(text) > 16:
        cut = text[:18]
        for sep in ("，", ",", "；", "。", "、", " "):
            i = cut.rfind(sep)
            if i >= 6:
                cut = cut[:i]
                break
        text = cut.rstrip("，,、 ") + "…"
    return text


# ── D1 句长调制（2026-11-29）────────────────────────────────
# 人累/提不起劲的时候话短：词数下降、省略式表达（Pennebaker 的词汇
# 密度研究；会话里疲劳 → 短句是稳定观察）。系数只看生理量：
# fatigue 来自 body 的 Process S，arousal 来自 affect。
# arousal 恰为 0 是"没有情态信号"（静息），不是"蔫"——不动句子，
# 默认输出与旧版逐字相同（全量回归不破坏的前提）。
def length_factor(mood: dict | None, fatigue: float = 0.0) -> float:
    """句长系数 f(arousal, fatigue) ∈ [0.4, 1.0]。1.0 = 与旧版逐字相同。

    低唤醒只在与**非正效价**同现时才算"蔫"——encode 会给静息态写
    valence=0.05/arousal=0.05 的微小正扰动，那是"没有情态信号"，
    不是没劲；拿它当"蔫"会误伤整条默认输出。
    """
    m = mood or {}
    a = float(m.get("arousal") or 0.0)
    v = float(m.get("valence") or 0.0)
    f = 1.0
    if fatigue >= 0.6:
        f -= 0.5
    elif fatigue >= 0.35:
        f -= 0.25
    # 低唤醒带取 (0, 0.12)：arousal 是按半衰期连续衰减的墙钟量（种子库
    # 常驻 0.2），阈值贴着种子值会让输出随时间漂移——D6 协议钉着
    # 两次 build 字节级一致（v172），带子必须离种子值足够远。
    if 0.0 < a < 0.12 and v <= 0.0:
        f -= 0.25          # 有情态信号、唤醒很低、心情不亮：提不起劲
    return max(0.4, min(1.0, f))


def _weary(text: str, factor: float) -> str:
    """按系数把话说短：能停在句界就停句界，停不了停在词界加省略号。

    只删不加：截断不产生任何新内容，与"不编造"同一条纪律。
    """
    if not text or factor >= 0.999:
        return text
    target = max(10, int(len(text) * factor))
    if len(text) <= target:
        return text
    cut = text[:target]
    best = -1
    for i, ch in enumerate(cut):
        if ch in "。！？":
            best = i
    if best >= 6:
        return cut[:best + 1]
    i = max(cut.rfind(s) for s in ("，", "、", "；", ",", ";", " "))
    if i >= 6:
        cut = cut[:i]
    return cut.rstrip("，、；,; ") + "…"


def _hours_since(iso: str) -> float:
    from datetime import datetime, timezone
    try:
        t = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - t).total_seconds() / 3600.0
    except Exception:
        return 1e9


def _books_answer(k) -> str:
    """他读过的书——从阅读事实（句级材料）取，翻过的还能背一段。"""
    from . import reading as _reading
    shelf = _reading.shelf()
    read_titles = [b["title"] for b in shelf if _reading.has_read(k, b["title"])]
    if read_titles:
        got = "、".join(f"《{t}》" for t in read_titles[:3])
        taste = ""
        try:
            w = _reading.weave(k, read_titles[0], max_pieces=2)
            if w:
                taste = f"翻开过的部分我记得：{w['say']}"
        except Exception:
            pass
        left = (f"书架上还有 {max(0, len(shelf) - len(read_titles))} 本没翻。"
                if len(shelf) > len(read_titles) else "")
        return f"我读过：{got}。{left}{taste}"
    if shelf:
        names = "、".join(b["title"].split("（")[0].strip() for b in shelf[:3])
        return (f"书架上有 {len(shelf)} 本（{names}），"
                f"我还没翻开——书就放在那里，读不读我自己定。")
    return "我还没翻开过书架上的书。"


def _strip_echo(text: str, hits: list[dict]) -> list[dict]:
    """问句的 self-echo 过滤——**必须在调用方做**。

    第一版把过滤写进 _pick_basis 内部：函数内重绑 hits 后返回的下标仍被
    调用方拿去索引**原始列表**——索引错位，过滤形同虚设（测试轮实测：
    "我记得：上次报价谈到多少？"原样漏出）。过滤与下标必须在同一份列表上。
    陈述句不过滤："这让我想起"允许想起自己刚说的（确认语义）。
    """
    if not _is_question(text):
        return hits
    out = [h for h in hits
           if not re.match(
               r"^(你说说|告诉我|给我说说|用你自己的话说|评价一下|说说|记住|如果|假如)",
               h.get("body") or "")
           if not _is_echo(h.get("body") or "", text)
           # 短问句不是知识（用户以前问过的话）；长记忆里带问号是内容，别误杀。
           # 但**转述**要留："李雷问交付周期能不能压到六周"含"能不能"，
           # 它是一条事实（谁问了什么），不是用户在提问——按 `_asks_directly`
           # 判"这句自己是不是在发问"，转述句放行（2026-11-26 v94 修）。
           and not (_asks_directly(h.get("body") or "")
                    and len(h.get("body") or "") <= 40)]
    return out


def _asks_directly(text: str) -> bool:
    """这句话**自己**是不是在发问（区别于转述别人的问题）。

    为什么要分开：`_is_question` 只看有没有疑问词，于是
    "李雷问交付周期能不能压到六周"被判成问句——它是**事实**（谁问了什么），
    却因为"短问句不是知识"那条护栏被当成"用户以前问过的话"丢掉
    （2026-11-26 v94 实测：问"交付周期是几周"答不出，库里明明有）。

    判据（宁严勿宽，宁可放过一条噪音也别丢掉一条事实）：
      · 以问号结尾               → 是发问
      · 疑问词在**句首**          → 是发问（"多少条记忆？"）
      · 有转述标记（问/说/问过/想知道/打听/咨询）→ 不是发问
    其余保持"含疑问词即问句"，与旧行为一致。
    """
    t = (text or "").strip()
    if not t:
        return False
    if t.endswith(("?", "？")):
        return True
    if re.search(r"(问|说|问过|想知道|打听|咨询|要求|希望|让)", t[:12]):
        return False
    if re.match(r"^(请问|多少|几个|几次|什么|怎么|为什么|为啥|哪|谁|如何)", t):
        return True
    return _is_question(t)


def _is_echo(body: str, text: str) -> bool:
    """self-echo：这条"命中"其实是**刚入库的这句话本身**。

    真实链路（webapi）是先 encode 用户的话再回答——刚入库的原文必然是
    检索第一名。问题句入库后会出现"我记得：女儿怎么了？"（用问题回答
    问题），WM 也会被问句污染。echo 必须从候选里剔除（2026-11-25 测试轮）。
    """
    nb, nt = _norm_echo(body), _norm_echo(text)
    if not nb or not nt:
        return False
    return nb == nt or (len(nt) >= 8 and nb.startswith(nt))


def _pick_basis(text: str, q: str, hits: list[dict],
                k=None) -> int | None:
    """返回"能当依据"的那条命中下标；None = 回答不了（必须说没记过）。

    两条判据：
      个人事实问句（含"我"）→ 属性 + 归属 + 值，三者齐了才算；
      其余问题 → 命中足够多的**具体**内容词（泛词不算）。
    宁严勿松：拒掉一条合理的联想，比编一条没发生过的事实便宜得多。
    """
    terms = _query_terms(q)
    if not terms or not hits:
        return None
    # 来源过滤（C6，2026-11-27）：他说过的话/读到的书是 quoted——问事实时
    # 不能拿"我说过的"当"发生过的"。只有问书的内容时才放行。
    if k is not None and not any(w in text for w in ("书", "读到", "看过", "作者")):
        hits = [h for h in hits if str(h.get("voice") or "") != "quoted"]
        if not hits:
            return None
    question = _looks_like_query(text)
    if _is_personal(text) and question:
        for words, pat in _ATTRS:
            if not any(w in text for w in words):
                continue
            for i, h in enumerate(hits):
                if _attr_hit(h.get("body") or "", words, pat):
                    return i
            return None                       # 属性认出来了，但库里没有值 → 没记过
        # 属性不在表里：个人问题按更严的内容词算
        need = 1 if any(m in text for m in _DEICTIC) else 2
    else:
        need = 1 if (len(terms) <= 2 or not question
                     or any(m in text for m in _DEICTIC)) else 2
        # 答案支持检查第二层（2026-11-25）：长问题（≥4 个内容词）要求
        # **大部分内容词都落在原文里**——只命中两个话题词的原文不足以回答
        # "谁在什么时候做了什么"这类多槽问题。这正是 LoCoMo 对抗题
        # （话题相近、事件不存在）骗过诚实门的机制。
        # 覆盖率硬门只对**词级语言**（英文等，空格分词）生效：
        # 中文 tokenize 出的是 bigram（"候定/定的/的报"），拿它算覆盖率会
        # 把正常中文问题判死（实测 v44/v55 被误拒）。这不是宽容，是口径不同。
        ascii_words = len(re.findall(r"[A-Za-z][A-Za-z'-]+", text or ""))
        # 指代豁免只给中文：中文的"上次/那天"把长问句压成短指代，词面覆盖率
        # 天然低；英文的 "last time" 仍是多槽问题，不该整体豁免（实测：
        # 豁免英文指代后对抗题拒答率从 ~38% 掉到 17%）。
        deictic_exempt = (ascii_words < 3
                          and any(m in text for m in _DEICTIC))
        if (question and len(terms) >= 4 and ascii_words >= 3
                and not deictic_exempt):
            import math as _math
            cap = 4 if len(terms) >= 6 else 3
            need = max(need, min(cap, _math.ceil(0.8 * len(terms))))

    best: tuple[int, int] | None = None       # (支持词数, 下标)
    want = None
    if k is not None and str(k.kv_get("speech.type_gate") or "1") != "0":
        want = _answer_type(text)
    # 答案形态：**软偏好**不是硬门槛。问"什么时候"时，带日期的原文排前面；
    # 一条日期都没有就退回内容支持判定（"它什么时候交付" → "提前交付"也是答案）。
    # 硬门槛会把正常问题也拒掉（实测 v55 两轮对话被误拒）。
    order_i = list(range(len(hits)))
    if want:
        typed = [i for i, h in enumerate(hits)
                 if _has_answer_form((h.get("body") or "").lower(), want)]
        # 同为"有形态"时，**具体日期/数字**排在"提前/下周"这类模糊词前面
        typed.sort(key=lambda i: 0 if _DATE_FORM.search(
            (hits[i].get("body") or "").lower()) else 1)
        order_i = typed + [i for i in order_i if i not in typed]
    for i in order_i:
        h = hits[i]
        body = (h.get("body") or "").lower()
        if want and not _has_answer_form(body, want):
            continue          # 答案形态硬门（问日期/数量，原文要有对应形态）
        # 短查询（≤2 个内容词）本身就是话题（"客户"/"排期"）——泛词也要认；
        # 长查询里泛词只算"话题相近"，必须有一个具体词才算有据。
        pool = terms if len(terms) <= 2 else [t for t in terms if t not in lex.WEAK_TERMS]
        pos = []
        for t in pool:
            at = _word_hit(body, t)
            if at >= 0:
                pos.append((at, t))
        sup = len(pos)
        if sup < need:
            continue
        # 局部共现（答案支持检查的第三层）：长文（一场会话上千字）几乎必然
        # "包含"所有词——全文散在不算有据，答案要求这些词**挨在一起**。
        # 判据：覆盖 need 个不同词的最小窗口 ≤ support_span（默认 160 字）。
        # 只对长文（>400 字，一场会话/一篇文档）要求局部共现：
        # 短记忆本来就这么长，"词都在里面"已经等于"就在这句里"。
        if sup >= need and need >= 2 and len(body) > 400:
            pos.sort()
            span = min(pos[i + need - 1][0] - pos[i][0]
                       for i in range(len(pos) - need + 1))
            try:
                limit = int(float(k.kv_get("speech.support_span") or 300)) if k else 300
            except (TypeError, ValueError):
                limit = 300
            if span > limit:
                continue
        if best is None or sup > best[0]:
            best = (sup, i)
    return best[1] if best else None


# 代词不能当「评价对象」：「你怎么样」是在问我，不是问我对「你」的看法。
_PRONOUN_OBJ = {"你", "您", "我", "他", "她", "它", "这个", "那个", "这", "那",
                "这些", "那些", "自己"}


# 弱评价要让路的两类对象：时间指代（→预测）与世界的现状词（→行情/现状）
_TIME_WORDS = ("下周", "下个", "明天", "后天", "以后", "将来", "未来", "接下来",
               "今晚", "等会", "下午", "晚上", "今年", "明年", "之后", "过几天",
               "今天", "昨天", "刚才", "这周", "上周", "这几天")


def _weak_eval_should_yield(k, obj: str) -> bool:
    o = obj or ""
    if any(w in o for w in _TIME_WORDS):
        return True
    try:
        from . import world as _w, life as _life
        if _life.domains_on(k):
            # 领域并集（2026-11-28 一个世界）：行情/金币/余粮都是他知道
            # 的词——换活动不忘词，让路判据读全部活动的领域词表。
            _specs = [s for _lst in _life.domains(k)["topics"].values()
                      for s in _lst]
        else:
            _specs = list((_w.topics(k) or {}).values())
        for t in _specs:
            # 主题的 label 也算（「行情怎么样」里的「行情」就是 condition 的 label，
            # 只在 marks 里找会漏掉它，然后被当评价答成「记着 4 件事」）。
            lb = str(t.get("label") or "")
            if lb and lb in o:
                return True
            for m in (t.get("marks") or ()):
                if m and m in o:
                    return True
    except Exception:
        pass
    return False


# Phase F4'：问答意图与聚合处理器已拆至 voice_handlers.py，这里原样重导出保兼容。
from .voice_handlers import (  # noqa: F401
    _activity_of,
    _answer_ability,
    _answer_eval,
    _answer_relation,
    _answer_teach,
    _answer_feeling,
    _ledger_basis,
    _answer_money,
    _answer_body,
    _self_state,
    _AGG_MARKS,
    _RECAP_MARKS,
    _ORDER_MARKS,
    _today_recap,
    _aggregate,
    _order,
    _RECENT_KEY,
    _recent_ids,
    _note_recent,
    _is_fact_q,
    _same_session_s,
    _repeat,
)


def _related(k, text: str, n: int = 3, fresh: bool = True) -> list[dict]:
    """检索相关记忆（fresh 只是保留参数：一般检索不做过滤，避免误伤相关性）。

    D2（2026-11-29）：召回行上的 `view_changed`/`judges` 随 hit 带出——
    自我修正要知道"看法被改写过"，此前这两个字段在 id/body/score 压缩时被丢掉，
    correction_note 只能当纯函数搁着。只透传，不改变检索本身。
    """
    try:
        rows = k.recall(text, k=n, log=False)
    except Exception:
        return []
    out: list[dict] = []
    for r in rows:
        if not r.get("body"):
            continue
        h = {"id": r["id"], "body": r["body"],
             "score": round(float(r.get("score") or 0), 4)}
        if r.get("view_changed"):
            h["view_changed"] = True
            h["judges"] = r.get("judges") or []
        out.append(h)
    return out


def _predict(k, text: str) -> dict | None:
    """未来的问题：从记忆里推一步（不是查，也不是编）。"""
    from .worldmodel import step
    try:
        r = step(k, state=[text], topk=1, bill=False)
    except Exception:
        return None
    if r.get("skipped") or not r.get("next"):
        return None
    n = r["next"][0]
    analogs = (r.get("basis") or {}).get("analogs") or []
    body = (f"我猜接下来会：{_short(n['body'], 50)}"
            f"（把握 {n['p']:.2f}，依据 {len(analogs)} 个相似情境）")
    return {"body": body,
            "basis": [{"id": a["id"], "body": ""} for a in analogs]}


def _imagine(k, text: str) -> dict | None:
    """联想的答案：用图式造一条**库里没有的**，并说清它不是发生过的事。

    两条生成路径，先发散后图式（阶段27 接通）：
      divergent  单槽替换，带独立评估与候选池——首选
      schema-gen 多槽重采样（abstraction.generate），不进池——divergent 没产出时兜底
    两路都只造不改：dry_run / 纯函数，说话不往库里扔东西。
    用户主动要的联想不受"被拒 ≥2 次先别想"约束——那是管自主游逛的，不是管对话的。
    """
    from . import divergent
    try:
        r = divergent.generate(k, n=1, dry_run=True)
    except Exception:
        r = {}
    if not r.get("skipped") and r.get("created"):
        c = r["created"][0]
        body = (f"我没记过这件事，但可以联想：{_short(c['claim'], 50)}"
                f"（把「{c['replace']}」换出来的，可信度 {c['plausibility']:.2f}；"
                f"这是造的，不是发生过的）")
        return {"body": body, "basis": [{"id": c["raw"], "body": ""}]}
    from . import abstraction
    for row in k.db.execute(
            "SELECT scope_key FROM schema_node ORDER BY support DESC LIMIT 5"):
        try:
            g = abstraction.generate(k, row["scope_key"], n=1)
        except Exception:
            continue
        if g.get("created"):
            c = g["created"][0]
            swaps = "、".join(c["swap"]) or "各槽重采"
            body = (f"我没记过这件事，但可以联想：{_short(c['claim'], 50)}"
                    f"（照「{row['scope_key']}」的样子把 {swaps}，"
                    f"可信度 {c['plausibility']:.2f}；这是造的，不是发生过的）")
            return {"body": body,
                    "basis": [{"id": m, "body": ""} for m in c["members"][:3]]}
    return None


_MOOD_NOTE_KEY = "voice.mood_note.at"
_MOOD_NOTE_GAP_S = 20 * 60      # 同一条心情注脚 20 分钟内不重复说


def _mood_note(k) -> str:
    """当下心情的注脚（如实，但不是每句都说）。

    2026-12-11 用户实测：连续两轮回复都挂着一字不差的
    「（我这会儿心情很沉，别指望我说得轻快。）」，读起来像复读机——
    注脚是诚实，可人不会把同一句状态说明塞进每一次开口。
    这里只加一道时间闸：同一条注脚 20 分钟内只说一次；状态确实变了
    （注脚内容不同）可以提前说。
    """
    m = k.mood()
    v = m.get("valence", 0.0)
    note = ""
    if v <= -0.35:
        note = "（我这会儿心情很沉，别指望我说得轻快。）"
    else:
        # 离散情绪（第 4 批）：同是负性，"躁"和"低"是两回事——说得出来才像人。
        try:
            from . import emotion as _em
            if _em.state(k)["label"] == "anger":
                note = "（我这会儿有点躁，说话冲，你别往心里去。）"
        except Exception:
            pass
        if not note and v <= -0.15:
            note = "（我有点低。）"
    if not note:
        return ""
    try:
        last = str(k.kv_get(_MOOD_NOTE_KEY) or "")
        at, _, prev = last.partition("|")
        d = _dt(at) if at else None
        if (prev == note and d is not None
                and (datetime.now(timezone.utc) - d).total_seconds() < _MOOD_NOTE_GAP_S):
            return ""
        k.kv_set(_MOOD_NOTE_KEY, f"{now()}|{note}")
    except Exception:
        pass
    return note


# ---------- 工作记忆（多轮对话，阶段 24）----------
# 只存 kv（voice.wm，滚动 5 轮），不进长期记忆表——对话是"当下"，不是记忆。
# 借 Hobbs (1978) 朴素回指的思路：没有句法分析器和指代链推理时，
# 最不撒谎的消解是「代词指上一轮谈到的目标」，并开口先说"接着…说"。
# 消解只在两种话上触发：含代词（它/他/那个…）或纯追问（后来呢/然后怎么样了）。
# 其余情况一律正常检索——负对照就是"换个新话题不许粘着上一轮"。

_WM_KEY = "voice.wm"
_WM_MAX = 5
# 工作记忆会散：30 分钟前的谈话不该再粘着（Cowan 2001：WM 本来就是几十秒到几分钟）。
_WM_TTL_MIN = 30
_ANAPHORA = ("它", "他", "她", "那个", "这个", "那件事", "刚才", "上面", "前面")
_FOLLOW = ("后来", "然后", "接着", "之后", "怎么样了", "进展如何", "后来怎样")


def _wm_load(k) -> list[dict]:
    """读工作记忆，顺手丢掉超过 30 分钟的轮次——WM 会过期，不是日志。"""
    raw = k.kv_get(_WM_KEY)
    try:
        turns = json.loads(raw) if raw else []
    except ValueError:
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=_WM_TTL_MIN)
    fresh = []
    for t in turns:
        d = _dt(t.get("at"))
        if d is None or d >= cutoff:      # 没有时间戳的老格式按新鲜处理
            fresh.append(t)
    return fresh


def _wm_push(k, q: str, target_id, target_body: str) -> None:
    turns = _wm_load(k)
    turns.append({"q": (q or "")[:80], "id": target_id,
                  "body": (target_body or "")[:120], "at": now()})
    k.kv_set(_WM_KEY, json.dumps(turns[-_WM_MAX:], ensure_ascii=False))
    # V1 slice5：对话工作记忆同样写进唯一 Focus Canvas（source="voice"）。
    try:
        from . import workspace as _ws
        _lab = str(target_id if target_id is not None else (q or ""))[:64]
        if _lab:
            _ws.canvas_admit(k, "voice", _lab, 0.75,
                             {"q": (q or "")[:40]})
    except Exception:                                      # noqa: BLE001
        pass


def _wm_slots(k, limit: int = 4) -> list[dict]:
    """工作记忆的可操作槽位：最近谈到的、真实存在的记忆 id（去重、最新在前）。

    P2（2026-11-25）：WM 此前只服务代词消解（取 turns[-1]），是一段没人
    能操作的"对话历史"。现在把槽位暴露出来——排序/比较这类**关系操作**
    优先在 WM 内容上完成，不再回库检索（Cowan 2001：WM 是"保持并操作"）。
    """
    out, seen = [], set()
    for turn in reversed(_wm_load(k)):
        rid = turn.get("id")
        if not rid or rid in seen:
            continue
        row = k.db.execute(
            "SELECT id, body FROM raw WHERE id=? AND deleted_at IS NULL",
            (rid,)).fetchone()
        if not row:
            continue
        seen.add(rid)
        out.append({"id": row["id"], "body": row["body"], "score": 0.0})
        if len(out) >= limit:
            break
    return out


def _resolve(k, text: str) -> tuple[str, str | None]:
    """代词/追问 → 上一轮的目标。返回 (查询文本, 消解到的目标原文或 None)。

    无工作记忆、或这轮根本没提代词也没追问 → 原样返回（不粘着）。
    """
    turns = _wm_load(k)
    if not turns:
        return text, None
    last = turns[-1]
    target = (last.get("body") or "").strip() or (last.get("q") or "").strip()
    if not target:
        return text, None
    has_pron = any(m in text for m in _ANAPHORA)
    stripped = text
    for m in _ANAPHORA + _FOLLOW:
        stripped = stripped.replace(m, "")
    stripped = re.sub(r"[\s？?。，,、呢吗]", "", stripped)
    if has_pron:                       # "它什么时候交付" → 目标 + 这轮的补充
        return f"{target} {text}".strip(), target
    if any(m in text for m in _FOLLOW) and not stripped:
        return target, target          # "后来呢" → 就是接着那个目标查
    return text, None


# ---------- 个人事实直查（2026-11-26）----------
# 为什么需要：索引有延迟，但"我刚跟你说了我叫什么"这句话本身已经在 raw 里了。
# 出口不能因为索引还没建好就说"我没记过"——那是记忆系统最伤人的一种谎。
# 为什么要有槽表：没有它，"我的银行卡密码"会因为原文里出现"银行"二字，
# 就引一段毫不相关的原文当答案（v72 出口纪律：不拿无关引用冒充答案）。
# 槽 = 一类个人属性；只有**问的槽**在原文里出现过，那条原文才可能是答案。
_SLOTS = (
    # 槽名, 问法关键词（用来判断"问的是这个槽"）
    # 顺序即优先级：更"专属"的词在前。"我老家在哪"同时含"老家"和"家在"，
    # 必须判成 hometown 而不是 address（2026-11-26 实测）。
    ("name", ("姓什么", "叫什么", "名字", "姓名", "我叫", "我姓", "怎么称呼")),
    ("birthday", ("生日", "出生", "哪年生的", "几月几号生")),
    ("age", ("多大", "年龄", "几岁")),
    ("hometown", ("老家", "家乡", "籍贯")),
    ("address", ("住址", "住哪", "家住", "地址", "哪儿住")),
    ("phone", ("电话", "手机", "号码", "联系方式")),
    ("email", ("邮箱", "邮件地址", "email", "mail")),
    ("job", ("职业", "做什么工作", "干什么的", "上班", "在哪工作")),
    ("major", ("专业", "学什么", "哪个系")),
    ("school", ("学校", "哪个大学", "念的哪")),
    ("blood", ("血型",)),
    ("height", ("身高", "多高")),
    ("weight", ("体重", "多重", "多少斤", "多少公斤")),
    ("plate", ("车牌",)),
    ("passport", ("护照",)),
    ("pet", ("宠物", "养的", "养过")),
    ("zodiac", ("星座", "属相", "属什么")),
)
# 槽在原文里的**答案形态**：问了名字，原文得真有"叫/是 X"这种给值的结构。
# 否则"我名字不好记"也会被当成答了"我叫什么"。
_SLOT_ANSWER = {
    "name": re.compile(r"(?:叫|名叫|姓名是|名字是|是)\s*[「『\"]?[\u4e00-\u9fff]{2,4}"
                       r"|\b[A-Z][a-z]{1,15}\b"),
    "birthday": re.compile(r"\d{4}|\d{1,2}\s*月|\d{1,2}\s*[日号]|"
                           r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"),
    "age": re.compile(r"\d{1,3}\s*(岁|周岁)|\b\d{1,3}\s*years? old"),
    "hometown": re.compile(r"(?:老家|家乡|籍贯)\s*(?:是|在)?\s*[^，。；\s]{2,12}"),
    "address": re.compile(r"(?:住在|住址|地址是?|家住|搬到了?)\s*[^，。；\s]{2,20}"),
    "phone": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"
                        r"|(?<!\d)0\d{2,3}[- ]?\d{7,8}(?!\d)"),
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "job": re.compile(
        r"(?:是|做|当|干)\s*[^，。；\s]{2,12}"
        r"(?:师|员|工|生|家|商|手|长|管|总|监|警|医|编辑|设计|运营|销售)"
        r"|在\s*[^，。；\s]{2,15}(?:公司|集团|银行|学校|医院|厂|所|局|院)"
        r"|在\s*[^，。；\s]{2,15}(?:上班|工作)"
        r"|[^，。；\s]{2,15}(?:公司|集团)\s*(?:上班|工作)"
        # "做跨境结算的"——中文最省事的职业自述，没后缀也得认
        r"|(?:做|干|搞)\s*[^，。；\s]{2,12}(?:的|工作)"),
    "major": re.compile(r"(?:专业是|学的是?|读的是?|系)\s*[^，。；\s]{2,12}"),
    "school": re.compile(r"(?:毕业于|念的|读的|上的)\s*[^，。；\s]{2,15}"
                         r"|[^，。；\s]{2,10}(?:大学|学院|中学|高中)"),
    "blood": re.compile(r"(?:A|B|O|AB)\s*型", re.I),
    "height": re.compile(r"\d{2,3}\s*(?:cm|厘米|公分|米)"),
    "weight": re.compile(r"\d{2,3}\s*(?:斤|公斤|kg|千克)"),
    "plate": re.compile(r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼]"
                        r"[A-Z][\w]{4,6}|\b[A-Z]{2,3}[\s-]?\d{3,4}\b"),
    "passport": re.compile(r"\b[A-Z]{1,2}\d{6,9}\b"),
    "pet": re.compile(r"(?:养|有)\s*(?:了|过|着)?\s*[^，。；\s]{0,10}"
                      r"(?:狗|猫|鸟|鱼|龟|兔|仓鼠|鹦鹉|柯基|柴犬|泰迪|金毛)"),
    "zodiac": re.compile(r"(?:星座是|属)\s*[^，。；\s]{1,6}"
                         r"|(?:白羊|金牛|双子|巨蟹|狮子|处女|天秤|天蝎|射手|摩羯|水瓶|双鱼)座"),
}
# 这些词不携带"问的是哪个槽"的信息，算内容词时剔掉
_UF_STOP = ("什么", "怎么", "哪个", "哪些", "多少", "我的", "我在", "我是",
            "我大", "大学", "哪家", "公司", "一下", "告诉", "请问", "你还",
            "记得", "记不", "还记", "知道", "你说", "说过", "上次", "之前",
            "我养", "养过", "我体", "我老", "我姓", "我叫", "名字", "职业",
            "上班", "在哪", "哪儿", "哪里", "哪个")


def _uf_slot_of(text: str):
    """这句话问的是哪个个人属性槽 → (slot, 关键词表)；不是这类问题 → (None, None)。

    多个槽同时命中时取**关键词出现位置最靠前**的那个：
    "我养的狗叫什么"里"养的"(pet) 在 "叫什么"(name) 之前，问的是宠物。
    """
    t = (text or "").lower()
    best = None
    for i, (name, words) in enumerate(_SLOTS):
        for w in words:
            pos = t.find(w.lower())
            if pos < 0:
                continue
            if best is None or (pos, i) < best[0]:
                best = ((pos, i), name, words)
    if best is None:
        return None, None
    return best[1], best[2]


def _uf_tokens(text: str, slot_kws: tuple) -> list[str]:
    """问句里**除槽词和疑问词之外**还剩什么实质内容。

    为什么要剔：'我体重多少'按 2 字滑窗切出 '我体/重多' 这种碎片，
    原文里一个都不会出现，于是正常问题被判成"没记过"（2026-11-26 实测）。
    做法是先**减掉**所有槽关键词与疑问词，再对剩余串取内容词——
    剩不下东西说明这句话只是在问那个槽本身，不需要内容词佐证。
    """
    from . import lexicon as _lex
    rest = (text or "")
    for _, words in _SLOTS:
        for w in words:
            rest = rest.replace(w, " ")
    for w in _UF_STOP:
        rest = rest.replace(w, " ")
    rest = re.sub(r"[\s，。？！、,.?!~～…：:；;\"'「」『』()（）]", "", rest)
    out = []
    for t in _lex.content_terms(rest):
        # 削掉两端的虚字（"的狗"→"狗"）再判断，否则碎片永远匹配不上
        t2 = t.strip("的了着过是在有和与就都也还又我你他她它们这那哪个什怎多少")
        if len(t2) >= 2 and t2 not in _UF_STOP:
            out.append(t2)
    return out


def _user_fact_lookup(k, text: str, mood, n_all) -> dict | None:
    """问"关于我"的属性 → 直查 raw。答不上就返回 None（交给下游诚实说没记过）。

    两道门，缺一不可：
      1. 问题里出现某个槽的问法（"我姓什么"→ name）
      2. 候选原文里出现该槽的**答案形态**（"我叫张三"）
    旧版只有第 2 道门的替代品"内容词重合"，所以"我的银行卡密码"能靠
    "银行/我的"匹配到"我的生日是 1990…"。
    """
    slot, kws = _uf_slot_of(text)
    if slot is None:
        return None
    ans_re = _SLOT_ANSWER.get(slot)
    if ans_re is None:
        return None
    toks = _uf_tokens(text, kws)
    best = None
    try:
        rows = k.db.execute(
            "SELECT id, body FROM raw WHERE deleted_at IS NULL "
            "AND source IN ('user','self') "
            "AND body NOT LIKE '%?%' AND body NOT LIKE '%？%' "
            "ORDER BY id DESC LIMIT 400").fetchall()
    except Exception:
        return None
    for r in rows:
        b = r["body"] or ""
        if not ans_re.search(b):
            continue                       # 原文没有这个槽的答案形态 → 不可能是答案
        hit_n = sum(1 for x in toks if x in b)
        # 有剩余内容词 → 必须至少中一个；没有 → 只看答案形态，取最新
        if toks and hit_n == 0:
            continue
        score = (hit_n, r["id"])
        if best is None or score > best[1]:
            best = (r, score)
    if best is None:
        return None
    r = best[0]
    return {"ok": True,
            "reply": f"你说过：「{_short(r['body'], 40)}」" + _mood_note(k),
            "basis": [{"id": r["id"], "body": r["body"]}],
            "kind": "user_fact", "mood": mood, "n": n_all}


def workspace_focus(k, frame: dict | None = None) -> dict:
    """从统一工作空间帧读取当前焦点/错误信号/身体状态（只读）。"""
    f = frame if isinstance(frame, dict) and frame else None
    if f is None:
        try:
            from . import workspace as _ws
            f = _ws.current_frame(k)
        except Exception:                                  # noqa: BLE001
            f = {}
    return {
        "focus": str(f.get("focus") or ""),
        "has_error": bool(f.get("has_error")),
        "items": [x.get("source") for x in (f.get("items") or [])
                  if isinstance(x, dict)],
        "somatic": f.get("somatic"),
    }


def reply(k, text: str, *, workspace_frame: dict | None = None) -> dict:
    """被问才说（多轮 + 统一工作空间上下文；纯脑核模式下绕开冷边界关键词模板）。"""
    wf = workspace_focus(k, workspace_frame)
    from . import embed as _emb_pc
    if _emb_pc.pure_core_on(k):
        t = (text or "").strip()
        n_all = k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
        hits = k.recall(t, k=3, log=False) if t else []
        basis = [{"id": h["id"], "body": h["body"]} for h in hits]
        msg = (hits[0]["body"] if hits else "纯脑核检索无命中（未启用外部模板与BGE）。")
        out = {"reply": msg, "basis": basis, "kind": "pure_core_recall",
               "pure_core": True, "mood": k.mood(), "n": n_all}
        if wf["focus"]:
            out["workspace_focus"] = wf["focus"]
        if wf["has_error"]:
            out["workspace_has_error"] = True
        return out
    r = _reply_core(k, text, workspace_ctx=wf)
    if isinstance(r, dict):
        if wf["focus"]:
            r.setdefault("workspace_focus", wf["focus"])
        if wf["has_error"]:
            r.setdefault("workspace_has_error", True)
    return r


def _reply_core(k, text: str, *, workspace_ctx: dict | None = None) -> dict:
    """被问才说（多轮版）。返回 {reply, basis, kind, mood, n}，消解时带 resolved。

    工作记忆在包装层记：这轮谈到的目标 = 检索命中的第一条；
    没命中就是用户这句话本身（"后来呢"要能接陈述句）。

    习惯化也在包装层：反复问同一件事，说的事实不变、**投入变少**
    （取几条依据、补不补"还有 N 条"、正文截多长）。首次提问 detail=1.0，
    输出与旧版逐字相同。
    """
    from . import habit as _habit
    import time as _time
    t0 = _time.perf_counter()          # L0：端到端时延基线（只用于观测）
    t = (text or "").strip()
    # B2 言后价值（2026-11-28）：上一轮用过的构式，这一轮**没被纠正** → 升值；
    # 被纠正（不对/错了…）→ 只清 pending，降级由 recast 的 correct_pair 负责。
    # 依据：Tomasello 2003 用法建构——形式被成功使用即被强化，与降级对称。
    try:
        from . import lang as _lang0
        _neg0 = any(t.startswith(p) for p in _COR_NEG)
        _lang0.settle(k, corrected=_neg0)
    except Exception:
        pass
    hb = None
    cached = None
    if t:
        n_mem = k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
        try:
            hb = _habit.touch(k, t, n_mem)
        except Exception:
            hb = None
        # P4 自动化 + v127 轮换的**统一判据**（2026-11-28，R1）：
        # 旧实现用「问第几次」当判据，于是缓存（第 3 次起逐字复现）和轮换
        # （第 2 次起换一件）在同一个触发点上要求相反，只能靠"哪个通道写了
        # last_q"来决定谁生效——同一个人在不同入口有两个人格。
        #
        # 现在按**答案的性质**分两条，各自回到理论原意：
        #   · 事实类（数字/时间/名称/状态）：答案唯一 → 第 3 次起同答，
        #     这是 v97 的自动化（Logan 1988：熟练后直接取答案）。
        #   · 叙事类（讲经历/讲故事）：答案不唯一 → 同一场对话内换一件
        #     （v127），隔 _SAME_SESSION_S 才复读。自动化本就是**跨试次**
        #     现象，不是"一场对话里连问三遍"。
        if hb and hb.get("n", 0) >= 2:
            try:
                prev = _habit.cache_get(k, hb["key"], n_mem)   # 不看年龄
            except Exception:
                prev = None
            if prev is not None:
                if _is_fact_q(t):
                    if hb.get("n", 0) >= _habit.CACHE_AFTER:
                        cached = prev
                else:
                    age = _habit.cache_age_s(prev)
                    long_gap = (age is None) or (age >= _same_session_s(k))
                    if long_gap:
                        cached = prev
                    else:
                        _rp = _repeat(t, k, k.mood(), 0, prev=prev)
                        if _rp is not None:
                            return _rp
    if cached is not None:
        t0 = _time.perf_counter()
        r = {"ok": True, "reply": cached.get("reply"), "basis": cached.get("basis") or [],
             "kind": cached.get("kind") or "recall", "n": n_mem,
             "cached": True, **({"habit": hb} if hb else {})}
        try:
            b0 = (r["basis"] or [{}])[0]
            _wm_push(k, text, b0.get("id"), b0.get("body") or text)
            k._journal("habit_cache", "kv", hb.get("key"),
                       after={"ms": round((_time.perf_counter() - t0) * 1000, 2),
                              "n": hb.get("n")})
        except Exception:
            pass
        return r
    r = _answer(k, text, hb)
    # D2 自我修正接线（2026-11-29）：召回命中 view_changed（judge 结论真的
    # 变过）时，回复自然带出"原来的想法…后来改成了…"。Schegloff 1977 的
    # 自我修复：修正由说话人自己发起、只修真有依据的地方——correction_note
    # 内部没有依据就不产出（不编造），没有标记就原样返回。
    try:
        if r.get("kind") == "recall" and r.get("reply") and not r.get("cached"):
            note = correction_note(r.get("basis") or [])
            if note:
                r["reply"] = r["reply"].rstrip() + note
    except Exception:
        pass
    # D 包 L1（§4.4.11 接入顺序）：反射层照旧先跑，新管线只负责「换个说法」。
    # 换不出来就原样返回——空构式库时 100% 退化为逐字引用（阴性对照）。
    # 开关 `lang.reword` 默认 0，关着时这一步是恒等变换。
    try:
        from . import lang as _lang
        _cxn_before = str(k.kv_get("voice.last_cxn") or "")
        r = _lang.reword(k, r, text)
        _cxn_after = str(k.kv_get("voice.last_cxn") or "")
        if _cxn_after and _cxn_after != _cxn_before:
            # 这一轮真的用了某个构式 → 记 pending，下一轮结算（B2）
            _lang.note_used(k, _cxn_after)
    except Exception:
        pass
    try:
        if (not r.get("cached")) and r.get("reply") and r.get("kind") in (
                "recall", "compose", "none", "count", "order", "market",
                "money", "books", "self", "mood_why"):
            r["reply"] = _style(
                r["reply"], k.mood(), _confidence(k),
                shorten=r.get("kind") in ("recall", "none", "market", "money",
                                          "greet"))
            # D1：疲劳/低唤醒 → 说短句（系数 <1 才动；静息态逐字不变）。
            # 2026-11-30：疲劳改从内感受合成读（body/affect/modulators 同一处），
            # 并把 somatic 作为附加字段返回，便于核查"为什么这句话变短"。
            _lf = 1.0
            _ws_som = (workspace_ctx.get("somatic")
                       if isinstance(workspace_ctx, dict) else None)
            try:
                if isinstance(_ws_som, dict) and "fatigue" in _ws_som:
                    _som = dict(_ws_som)
                    if "want" not in _som or "cort" not in _som:
                        from . import interoception as _intero
                        _full = _intero.somatic(k)
                        for _sk in ("fatigue", "valence", "arousal", "want",
                                    "cort", "energy"):
                            _som.setdefault(_sk, _full.get(_sk))
                else:
                    from . import interoception as _intero
                    _som = _intero.somatic(k)
                _ft = float(_som.get("fatigue") or 0.0)
            except Exception:
                _som, _ft = None, 0.0
            _lf = length_factor(k.mood(), _ft)
            if _som:
                r["somatic"] = {key: _som.get(key) for key in
                                ("fatigue", "valence", "arousal", "want",
                                 "cort", "energy")}
    except Exception:
        pass
    # 内感受随话走（2026-11-30）：不是只有 recall 才带状态。
    # 所有有回复的通道都附一份可复算的 somatic 快照；不改正文一个字。
    try:
        if r.get("reply") and not isinstance(r.get("somatic"), dict):
            from . import interoception as _intero2
            _s = _intero2.somatic(k)
            r["somatic"] = {key: _s.get(key) for key in
                            ("fatigue", "valence", "arousal", "want",
                             "cort", "energy")}
    except Exception:
        pass
    # D 包 L4 通道（§4.4.7）：情绪塑形——只改小句与标点，一个内容字都不动。
    # 开关 `lang.affect` 默认 0；开着时同一件事在高/低唤醒下说法不同。
    try:
        from . import lang as _lang
        if (not r.get("cached")) and r.get("reply") and _lang.affect_on(k):
            r = _lang.affect_shape(k, r, k.mood())
    except Exception:
        pass
    # B5 展示规则（2026-11-28）：mask=1 时文案中性化（强颜欢笑的社会面具）——
    # 只改语气词与评价词，不改事实。依据：Ekman 1972 展示规则。
    try:
        from . import lang as _lang
        if (not r.get("cached")) and r.get("reply") and _lang.mask_on(k):
            r["reply"] = _lang.neutralize(r["reply"])
    except Exception:
        pass
    # （habit 缓存写入已移到 D5 样式化之后：缓存里存的是**最终成稿**，
    #   命中时逐字复现才成立——2026-11-29 转正语气词/韵律后必须如此。）
    if hb:
        r.setdefault("habit", hb)
    # D-12：无条件压栈（除 self 是自身状态播报，不是一段对话目标——v55 ⑤ 钉住）。
    # 只压 recall/predict/imagine/none 时，"行情类回答之后问'那上面说的那个'"
    # 接不住——那一轮根本没进工作记忆。目标优先取 basis，没有就用回复本身。
    if r.get("ok") and r.get("kind") != "self":
        b = (r.get("basis") or [{}])[0] if r.get("basis") else {}
        try:
            _wm_push(k, text, b.get("id"), b.get("body") or r.get("reply") or text)
        except Exception:
            pass
    # 说话方式（第 4 批）：说/少说/不说/递回话头。开关关着时原样返回。
    try:
        from . import speech_mode as _sm
        if r.get("kind") == "none":
            _sm.note_miss(k)
        elif r.get("ok"):
            _sm.note_answer(k)
        r = _sm.shape(k, r, text)
    except Exception:
        pass
    # L0 观测（§4.4.14）：把这一轮的路由、模板指纹、是否逐字、时延记下来。
    # 它只写 journal，不改回复；关着也不影响输出。
    try:
        from . import lang as _lang
        _lang.observe(k, text, r, ms=(_time.perf_counter() - t0) * 1000)
    except Exception:
        pass
    # 纠正的锚（形式层 recast）：下一轮他说「不对」时，要对的是这一句的形式
    try:
        if r.get("ok") and r.get("reply"):
            k.kv_set("voice.last_reply", str(r["reply"])[:120])
        # 2026-11-28：last_q 仍由**对话通道**自己写（3002/webapi），不在
        # 包装层统一写——因为「轮换」与「习惯缓存」对**精确重复**的契约
        # 冲突（v97 要求第 3 次起逐字同答；v127 要求同问换一件说）。
        # 冲突本身记为待决策（报告 B-4），不在本批擅自改契约。
    except Exception:
        pass
    # D5 剩余（2026-11-28；2026-11-29 转正：三开关已删，无条件生效）：
    # 快速映射 / 语气词 / 韵律元数据。
    try:
        from . import fastmap as _fm
        if t:
            _fm.learn(k, t)
    except Exception:
        pass
    try:
        from . import particles as _pt
        if isinstance(r.get("reply"), str) and r["reply"]:
            _rp = r["reply"]
            # 2026-12-11：心情注脚是括号收尾，语气词不能挂在「）」后面
            # （线上实测「…轻快。）嘛」「…轻快。）哈」）。先把注脚摘下来，
            # 语气词挂在正文句末，再把注脚原样接回去。
            _foot = ""
            _fm = re.search(r"（[^（）]{1,40}）$", _rp)
            if _fm:
                _foot = _fm.group(0)
                _rp = _rp[:_fm.start()].rstrip()
            _tail = _rp[-14:]
            _ctx = ("感叹" if "！" in _tail else
                    ("疑问" if ("？" in _tail or any(w in _tail for w in ("吗", "呢", "吧")))
                     else "陈述"))
            _p = _pt.pick(k, _ctx)
            if _p:
                if _rp.endswith(("。", "！", "？")):
                    _rp = _rp[:-1] + _p + _rp[-1]
                else:
                    _rp = _rp + _p
            r["reply"] = _rp + _foot
    except Exception:
        pass
    # 疲劳截短放在语气词之后：先让风格层把话说完，再由 _weary 只删不加，
    # 这样“累的时候不编新事实”与语气词习得可以同时成立。
    try:
        if _lf < 0.999 and isinstance(r.get("reply"), str) and r["reply"]:
            r["reply"] = _weary(r["reply"], _lf)
    except Exception:
        pass
    try:
        from . import prosody as _pr
        if isinstance(r.get("reply"), str) and r["reply"]:
            r["prosody"] = _pr.apply(k, r["reply"])
    except Exception:
        pass
    # habit 缓存写最终成稿（粒子/韵律之后）：命中时逐字复现（R1 契约）。
    try:
        if hb and r.get("ok") and r.get("kind") == "recall" and cached is None:
            _habit.cache_put(k, hb["key"], r, n_mem)
    except Exception:
        pass
    return r


# M1（2026-12-01）：命题层能稳定回答的问法。只接"比较/先后"这类**结构**，
# 不碰「什么时候/哪天」等已有通路（v89/v96/v112 钉住的旧答案不动）。
_PROP_CMP_MARKS = ("哪个更", "谁更", "哪个贵", "哪个便宜", "哪个多",
                   "哪个少", "哪个大", "哪个小", "哪个高", "哪个低",
                   "贵多少", "便宜多少", "差多少", "多多少", "少多少")


def _prop_ask(text: str) -> bool:
    t = text or ""
    if any(m in t for m in _PROP_CMP_MARKS):
        return True
    return "先" in t and "还是" in t


# 显式口头承诺（2026-12-01）：只认「答应我/你保证/跟我约好/别忘了」+ 内容。
# 这是很窄的入口——普通问句/陈述句不接管，匹配不到就回原链路。
_PROMISE_MARKS = ("答应我", "你保证", "跟我约好", "别忘了")


def _promise_commit(k, text: str, mood, n_all) -> dict | None:
    t = (text or "").strip()
    if not t or _is_question(t):
        return None
    what = ""
    for mark in _PROMISE_MARKS:
        i = t.find(mark)
        if i < 0:
            continue
        rest = t[i + len(mark):].strip("：:，,。；; ")
        if rest:
            what = rest
            break
    if not what:
        return None
    m_due = re.search(r"\d{4}-\d{2}-\d{2}", t)
    due = m_due.group(0) if m_due else None
    try:
        from . import promise as _promise
        got = _promise.make(k, what[:120], to_who=_teacher(k), due_at=due,
                            source="voice")
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("promise_make_error", "promise", None,
                       after={"what": what[:60],
                              "error": f"{type(e).__name__}: {e}"[:160]})
        except Exception:
            pass
        return None
    say = f"记下了：{got['what'][:60]}"
    say += f"，{due} 前。" if due else "。"
    return {"ok": True, "reply": say + _mood_note(k), "basis": [],
            "kind": "promise", "mood": mood, "n": n_all}


def _answer(k, text: str, hb: dict | None = None) -> dict:
    """单轮回答（旧 reply 的主体；多轮逻辑在 reply 包装层）。"""
    text = (text or "").strip()
    _hypothetical = any(w in text for w in ("如果", "假如", "要是"))
    n_all = k.db.execute(
        "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
    mood = k.mood()
    if hb is None:
        try:
            from . import habit as _habit
            hb = _habit.touch(k, text, n_all) if text else None
        except Exception:
            hb = None

    if not text:
        return {"ok": True, "reply": _self_state(k), "basis": [],
                "kind": "self", "mood": mood, "n": n_all}

    # 显式口头承诺（2026-12-01）：只在「答应我/你保证/跟我约好/别忘了」+ 内容时
    # 落一条 promise；否则原链路不动。
    _pm = _promise_commit(k, text, mood, n_all)
    if _pm is not None:
        return _pm

    # 被教一件事：收下，说一声（不炫耀、不复读）
    if ("记住" in text or "记一下" in text) and not _is_question(text):
        fact = re.sub(r"^(记住|记一下|记下)[:：，,\s]*", "", text)[:40]
        return {"ok": True, "reply": f"好，我记下了：{fact}" + _mood_note(k),
                "basis": [], "kind": "learn_ack", "mood": mood, "n": n_all}

    # 打招呼：人不会对"你好"回"没记过"
    if _norm_echo(text) in ("你好", "您好", "hi", "hello", "嗨", "在",
                            "在不在", "你在", "你在不在", "嗨嗨"):
        if n_all == 0:                     # 空库：招呼也要如实
            return {"ok": True,
                    "reply": "我还没有记忆——你先写一句，我就有了。",
                    "basis": [], "kind": "empty", "mood": mood, "n": 0}
        return {"ok": True, "reply": "我在。你想说什么，我听着。" + _mood_note(k),
                "basis": [], "kind": "greet", "mood": mood, "n": n_all}

    # L2（2026-11-27）：先判「他问的是哪一类」，再决定答什么。
    # 这一层**先于所有关键词分支**——用户实测原话：「他没有思考我对他说的话，
    # 匹配到词语他就回答了」。能力看账本、评价看经历、状态只看当下。
    # 开关 `intent.on`（默认 1）：=0 时这一层整体跳过，回到旧的顺序命中。
    # B3 共同基础（2026-11-28）：指代不明先澄清/兑现，≤1 轮。
    # 放在意图分派之前——「那个怎么样」不能先被评价分支答成"记着 4 件事"。
    try:
        _cl = _clarify(k, text, mood, n_all)
        if _cl is not None:
            return _cl
    except Exception:
        pass
    # G1（2026-11-28）：工作记忆言语化（2026-11-29 转正，wm.recall 已删）
    try:
        if any(
                w in text for w in ("刚才那步", "上一步", "上一手",
                                    "刚才走了哪", "刚才下的哪", "刚才怎么走")):
            _wm = _wm_last_action(k)
            if _wm:
                return {"ok": True, "reply": _wm["reply"] + _mood_note(k),
                        "basis": _wm["basis"], "kind": "wm_last",
                        "mood": mood, "n": n_all}
    except Exception:
        pass
    # G2（2026-11-28）：反讽检测（开关 irony.detect 默认 0）——只反问确认
    try:
        _ir = _irony_probe(k, text, mood, n_all)
        if _ir is not None:
            return _ir
    except Exception:
        pass
    # G3（2026-11-28）：自我意识情绪命名（2026-11-29 转正，self_feel 已删）——
    # 只做愧级、只带情境依据；没有证据不命名。
    try:
        from . import self_feel as _sf
        if any(w in text for w in (
                "你现在什么感觉", "你愧疚吗", "你惭愧吗", "心里过得去吗",
                "你自责吗")):
            _s = _sf.report(k)
            if _s:
                return {"ok": True, "reply": _s["reply"] + _mood_note(k),
                        "basis": _s["basis"], "kind": "self_feel",
                        "mood": mood, "n": n_all}
    except Exception:
        pass
    _ask = {"type": None}
    # 2026-11-29 转正（原 intent.on 开关已删，默认本就为 1）：听懂意图无条件。
    try:
        from . import intent_ask as _ia
        _ask = _ia.parse(text)
    except Exception:
        _ask = {"type": None}
    try:
        _r = None
        if _ask["type"] == "ability":
            _r = _answer_ability(k, _ask, mood, n_all)
        elif _ask["type"] == "feeling":
            _r = _answer_feeling(k, _ask, mood, n_all)
        elif _ask["type"] == "relation":
            _r = _answer_relation(k, _ask, mood, n_all)
        elif _ask["type"] == "teach":
            _r = _answer_teach(k, _ask, mood, n_all)
        elif _ask["type"] == "eval":
            # 弱评价（「怎么样/如何」）遇到时间词或世界现状词就不接管：
            # 「下周交付会怎么样」是预测、「行情怎么样」是现状（v51/v114 钉住）。
            if (_ask.get("strength") == "weak"
                    and _weak_eval_should_yield(k, _ask["obj"])):
                # 让路不等于不答：问「今天过得怎么样」要的是事件段。
                _rc = _today_recap(k, text)
                if _rc:
                    return {"ok": True, "reply": _rc["reply"] + _mood_note(k),
                            "basis": _rc["basis"], "kind": "episode",
                            "mood": mood, "n": n_all}
                _r = None
            else:
                _r = _answer_eval(k, _ask, mood, n_all)
        elif _ask["type"] == "state":
            if _ask.get("obj") == "body":
                # 「累不累」问的是身体读数，不是「在干什么」
                _r = _answer_body(k, mood, n_all)
            else:
                _r = _doing(k, mood, n_all)
                _r["kind"] = "doing"
        elif _ask["type"] == "fact":
            # 问钱是**可数的**，直接读账本——不要落进检索答「说不准」。
            # 但只接管「问**他**的钱」：「健身房 年卡 多少钱」是问价格，
            # 不是问他的余额（v55 钉住：那条必须走检索）。
            _ask_kind = text or ""
            _is_his_money = bool(
                re.search(r"(有多少钱|还有多少钱|余额|赚了多少|亏了多少)", _ask_kind)
                or (("多少钱" in _ask_kind) and ("你" in _ask_kind)))
            if _is_his_money:
                _r = _answer_money(k, mood, n_all, text)
        if _r:
            return _r
    except Exception:
        pass

    # M1 命题/话语层（2026-12-01）：从经历账本抽命题再答。
    # 纪律：只有**比较/先后**结构才尝试；命题层拒答（没证据）时**继续
    # 走旧通路**，旧答案逐字不变。开关 `prop.answer` 默认 1，=0 整段跳过。
    if _prop_ask(text) and str(k.kv_get("prop.answer") or "1") != "0":
        try:
            from . import proposition as _prop
            from . import discourse as _dc
            _pr = _prop.answer(k, text)
            if (not _pr.get("refused")) and _pr.get("text"):
                try:
                    _ds = _dc.DiscourseState.from_dict(
                        json.loads(k.kv_get("voice.discourse") or "{}"))
                except (TypeError, ValueError):
                    _ds = _dc.DiscourseState()
                _dr = _dc.realize(_ds, _pr, max_sentences=2, strict=False)
                k.kv_set("voice.discourse",
                         json.dumps(_dr["state"], ensure_ascii=False))
                return {"ok": True,
                        "reply": _dr["reply"] + _mood_note(k),
                        "basis": _pr.get("basis") or [],
                        "kind": "proposition", "mood": mood, "n": n_all,
                        "ops": _pr.get("ops") or [],
                        "confidence": _pr.get("confidence")}
        except Exception as e:                          # noqa: BLE001
            # 失败不吞：记一条 journal，然后退回旧通路（用户仍能拿到回答）。
            try:
                k._journal("voice_proposition_error", "kv", None,
                           after={"error": f"{type(e).__name__}: {e}"[:160]})
            except Exception:
                pass

    # 来历（C1/C4）：必须在因果/解释分支之前——"你为什么存在"不能被"为什么"接走。
    # 追问（"后来呢/多说点"）在话题框仍是来历时才进来。
    if _is_origin(text) or _origin_followup(k, text):
        return _origin_reply(k, text, mood, n_all)

    # 问"最近做了多少回"：数得清（走世界数据，不背小数）。触发词来自
    # world.topics()（C-8）：心智不认识"交易/回合/平"这些词。
    # life.domains=1：并集归属——问「打了多少局」在任何焦点都路由到遗迹。
    _dom_owner = None
    try:
        from . import world as _wt, life as _life
        if _life.domains_on(k):
            _dom_owner = _life.match_domain(k, text)
        _act_topic = _wt.topics(k).get("activity") or {}
    except Exception:
        _act_topic = {}
        _dom_owner = None
    _CNT_Q = ("多少回", "多少局", "多少笔", "多少次", "几局", "几回", "几笔",
              "做了多少", "打了多少")
    _old_hit = (any(c in text for c in _act_topic.get("count_marks", ()))
                and (any(m in text for m in _act_topic.get("marks", ()))
                     or any(v in text for v in _act_topic.get("count_verbs", ()))))
    _x_hit = (bool(_dom_owner and _dom_owner[1] == "activity")
              and any(c in text for c in _CNT_Q))
    if _old_hit or _x_hit:
        try:
            if _x_hit and not _old_hit:
                tc = _life.domain_count(k, _dom_owner[0], days=1)
            else:
                tc = _wt.count(k, days=1)
        except Exception:
            tc = {}
        if tc.get("rounds"):
            _u = tc.get("unit") or "回"
            return {"ok": True,
                    "reply": (f"最近一天我做完 {tc['rounds']} {_u}，"
                              f"赢 {tc.get('wins', 0)} {_u}，"
                              f"{'净赚' if tc.get('net', 0) >= 0 else '净亏'} "
                              f"{abs(tc.get('net', 0)):.1f}。账本上查的，不是我记的。"
                              + _mood_note(k)),
                    "basis": [], "kind": "count_trades", "mood": mood, "n": n_all}

    # 问"你有几成把握"：元认知出口（有校准数据才说数，没有就说不确定）
    if any(w in text for w in ("几成把握", "多大把握", "有把握吗", "把握多大",
                               "确定吗", "确定么")):
        conf = _confidence(k)
        if conf is None:
            return {"ok": True, "reply": "我没有足够的战绩来估这个——只能说我不确定。"
                    + _mood_note(k), "basis": [], "kind": "meta",
                    "mood": mood, "n": n_all}
        return {"ok": True,
                "reply": f"这类判断我历史上对了大概 {conf:.0%}。所以现在这结论，"
                         f"我给自己打 {conf:.0%} 的把握，剩下的靠运气。",
                "basis": [], "kind": "meta", "mood": mood, "n": n_all}

    # 问"A 和 B 是什么关系"：去翻他读过的书（组句），比乱联想靠谱
    if "关系" in text:   # 2026-11-29 转正（speech.broca 已删，线上=1）
        try:
            from . import reading as _reading
            got = _reading.weave(k, text)
        except Exception:
            got = None
        if got:
            return {"ok": True, "reply": "书里正好有话说——" + got["say"] + _mood_note(k),
                    "basis": got["basis"], "kind": "compose", "mood": mood, "n": n_all}

    # 问"为什么 X"（X 不是钱的事）：先找**带因果表达的句子**，找不到就找
    # 话题最相关的记忆，如实说"我记着这件事，但没记下原因"——不能装作答了。
    # 2026-11-26 补：体检里"你为什么总是重仓"答不上来，但他明明记着
    # "我因为太急，一天里开了三次仓"——有据却说不出，是通路缺失不是记忆缺失。
    # A1（2026-11-28）：问「X 有用吗」→ 查他亲手攒下的 词↔动作↔结果。
    # 2026-11-29 转正（原 ground.on 开关已删，线上=1）：有据就说无条件。
    m_g = re.search(r"([\u4e00-\u9fff]{2,8})(有用吗|有效吗|有用么|管用吗|有用不)", text)
    if m_g:
        try:
            from . import grounding as _gr
            rows = _gr.lookup(k, m_g.group(1))
            if rows:
                r0 = rows[0]
                good = (r0.get("reward_mean") or 0) > 0
                return {"ok": True,
                        "reply": (f"「{m_g.group(1)}」我试过 {r0['n']} 次，"
                                  f"平均结果 {r0['reward_mean']:+.2f}——"
                                  f"{'有用' if good else '不太行'}。"
                                  f"绑的动作是「{r0['affordance']}」，账本上查的。")
                        + _mood_note(k),
                        "basis": [], "kind": "grounding", "mood": mood,
                        "n": n_all}
        except Exception:
            pass
    # A2（2026-11-28）：问「为什么」先查**跨句因果边**——「为什么不熬夜」的
    # 原因在下一句（心脏开始报警），单句里没有连接词，按句扫描看不到。
    # 放在「亏/输」排除条件之前：书里有边的先答文内因果；没边再落旧通路
    # （亏类交给下面的复盘分支）。开关 cause.on 默认 0：关闭时不存在。
    if "为什么" in text or "为啥" in text:
        try:
            from . import cause_pairs as _cp
            _cg = _cp.answer(k, text)
            if _cg:
                return {"ok": True,
                        "reply": _cg["reply"] + _mood_note(k),
                        "basis": _cg["basis"], "kind": "cause",
                        "mood": mood, "n": n_all}
        except Exception:
            pass
    if ("为什么" in text or "为啥" in text) and not any(
            w in text for w in ("亏", "输", "赔", "爆")):
        # 只用双字内容词当线索。单字线索已删（C-9）：它过去的唯一用途是让
        # 领域字去对上含那个字的记忆——那是世界词走私进检索。
        _toks = [t for t in re.findall(r"[\u4e00-\u9fff]{2}", text)
                 if t not in ("为什么", "为啥", "什么", "怎么", "总是", "老是",
                              "经常", "一直", "你为", "么总", "么这", "么你")]
        _cause_best, _topic_best = None, None
        for _r in k.db.execute(
                "SELECT id, body FROM raw WHERE deleted_at IS NULL "
                "AND body NOT LIKE '%?%' AND body NOT LIKE '%？%' "
                "ORDER BY id DESC LIMIT 400"):
            _b = _r["body"] or ""
            # 只排除**真的带问号**的条目（问句不是知识）。不能用 _is_question：
            # 它含"多少/几"这类标记，"发烧到 39 度"会被误判成问句（v98 回归）。
            if _b.rstrip().endswith(("？", "?")):
                continue
            _score = sum(1 for t in _toks if t in _b) * 3
            if not _score:
                continue
            if re.search(r"因为|所以|由于|导致|于是", _b):
                if _cause_best is None or _score > _cause_best[1]:
                    _cause_best = (_r, _score)
            if _topic_best is None or _score > _topic_best[1]:
                _topic_best = (_r, _score)
        # 门槛：1 个双字内容词，或 2 个单字命中——低但够（宁答有据的，不编）
        if _cause_best and _cause_best[1] >= 3:
            return {"ok": True,
                    "reply": f"这我自己说过：「{_short(_cause_best[0]['body'], 56)}」"
                             f"——记下来的，不是我现编的。" + _mood_note(k),
                    "basis": [{"id": _cause_best[0]["id"]}], "kind": "cause",
                    "mood": mood, "n": n_all}
        if _topic_best and _topic_best[1] >= 3:
            return {"ok": True,
                    "reply": f"我记着这件事：「{_short(_topic_best[0]['body'], 50)}」"
                             f"——但当时为什么，我没记下来。这个我不编。"
                             + _mood_note(k),
                    "basis": [{"id": _topic_best[0]["id"]}], "kind": "cause_partial",
                    "mood": mood, "n": n_all}

    # v120：看法 / 未来自我 / 行为特质——有据才说，没据交给下面的诚实门。
    # 放在复盘之前：问"对「复盘」有什么看法"要的是**态度**，不是解剖某一次决策；
    # 也放在 self_model/检索之前：这些问句问判断和愿望，不是"我记不记得"。
    if any(w in text for w in ("梦想", "想要什么", "愿望", "以后想")):
        try:
            from . import futureself as _fs
            got = _fs.answer(k)
        except Exception:
            got = None
        if got:
            return {"ok": True, "reply": got["reply"] + _mood_note(k),
                    "basis": got.get("basis") or [],
                    "kind": got.get("kind") or "futureself",
                    "mood": mood, "n": n_all}
    _ws = _world_switch(k, text, mood, n_all)
    if _ws is not None:
        return _ws
    # 纠正/确认（P4 出口）：主人对刚说的观点说"不对/对"，落库到概念层。
    # 这是**能力**不是规则：对哪个概念，锚在上一条观点的话题上；没有锚就如实问。
    _cor = _correction(k, text)
    if _cor is not None:
        return _cor
    try:
        from . import opinion as _op
        _topic = _op.ask_topic(text)
        _got = _op.answer(k, _topic) if _topic else None
        if _got and _topic:
            k.kv_set("voice.last_topic", str(_topic)[:60])   # 纠正入口的记忆锚
    except Exception:
        _got = None
    if _got:                            # 证据 <3 → None，落到诚实拒答
        return {"ok": True, "reply": _got["reply"] + _mood_note(k),
                "basis": _got.get("basis") or [], "kind": "opinion",
                "mood": mood, "n": n_all}
    if any(w in text for w in ("平时", "一般情况", "什么情况下")):
        try:
            from . import trait as _tr
            got = _tr.answer(k)
        except Exception:
            got = None
        if got:
            return {"ok": True, "reply": got["reply"] + _mood_note(k),
                    "basis": got.get("basis") or [], "kind": "trait",
                    "mood": mood, "n": n_all}

    # 问"哪一步错了 / 复盘一下 / 为什么亏"：**先解剖最痛的那一次决策**——
    # 能精确到"那一步"就说那一步（有留痕才说）；没留痕退回统计层（下面那段）
    if (any(w in text for w in ("哪一步", "哪步", "错在哪", "错在", "复盘",
                                "哪次错", "教训"))
            or (("为什么" in text)
                and any(w in text for w in ("亏", "输", "赔", "爆")))):
        try:
            from . import postmortem as _pm
            got = _pm.dissect(k, hours=72)
        except Exception:
            got = None
        if got:
            return {"ok": True, "reply": got["reply"] + _mood_note(k),
                    "basis": got["basis"], "kind": "postmortem",
                    "mood": mood, "n": n_all}

    # 问"为什么亏"：拿他自己的复盘数据回答（有据，不编故事）
    if ("为什么" in text) and any(w in text for w in ("亏", "输", "赔")):
        try:
            from . import world as _world
            rv = _world.review(k)
        except Exception:
            rv = None
        if rv and int(rv.get("trades") or 0) >= 3:
            parts = [f"我复盘过：{rv['trades']} 个回合里赢 {rv['wins']} 输 {rv['losses']}"
                     f"（胜率 {float(rv['win_rate']):.0%}）"]
            if rv.get("avg_win") and rv.get("avg_loss"):
                parts.append(f"赢的时候平均 +{float(rv['avg_win']):.1f}，"
                             f"亏的时候平均 {float(rv['avg_loss']):.1f}")
            if rv.get("worst"):
                parts.append(f"最狠的一笔亏了 {abs(float(rv['worst'])):.1f}")
            # 结论必须算出来（A-2）：问他自己的决策留痕"哪一步差得最多"。
            # 算不出就如实说样本不够——这里以前是一句写死的台词。
            try:
                att = _world.attribution(k)
            except Exception:
                att = None
            basis = []
            if att and att.get("say"):
                parts.append(att["say"])
                basis = att.get("basis") or []
            else:
                parts.append("至于问题具体出在哪一步——留痕还不够，这个我不编。")
            return {"ok": True, "reply": "。".join(parts) + "。" + _mood_note(k),
                    "basis": basis, "kind": "cause", "mood": mood, "n": n_all}

    # 假设题（如果…会怎样）：不凭空推演，讲自己真经历过的同类事
    if _hypothetical:
        try:
            # 2026-12-17 空器官：无文本词表——用数值热度挑「最扎心的一段真经历」
            worst = k.db.execute(
                "SELECT r.id AS id, r.body AS body FROM raw r "
                "LEFT JOIN heat h ON h.raw_id=r.id "
                "WHERE r.deleted_at IS NULL AND r.source='self' "
                "AND length(r.body) BETWEEN 20 AND 400 "
                "ORDER BY coalesce(h.score, 0.5) ASC, r.id DESC LIMIT 1").fetchone()
            if worst:
                return {"ok": True,
                        "reply": f"这种'如果'我算不准。但我真的经过：{_short(worst['body'], 50)}"
                                 f"——真到那一步，先认，再算还剩多少。" + _mood_note(k),
                        "basis": [{"id": worst["id"]}], "kind": "hypothetical",
                        "mood": mood, "n": n_all}
            # 没有同类经历：说"没经历过这种如果"，不是"我没记过"——
            # 问"如果"不是问"记没记住"，答"没记过"是答非所问（2026-11-26 修）。
            return {"ok": True,
                    "reply": "这种'如果'我还没真经历过，猜不出来——"
                             "等真碰上了一次，我才知道自己会怎么办。" + _mood_note(k),
                    "basis": [], "kind": "hypothetical",
                    "mood": mood, "n": n_all}
        except Exception:
            pass

    # 问现状/问钱：触发词来自 world.topics()（C-5/C-6）——心智不认识
    # "行情/盘面/币价/余额/权益"这些词，只按话题路由、读抽象量。
    # life.domains=1：并集归属——在遗迹问行情也能答（路由到交易的数据）。
    _tp = {}
    _dom_owner = None
    try:
        from . import world as _wtp, life as _life
        if _life.domains_on(k):
            _dom_owner = _life.match_domain(k, text)
        _tp = _wtp.topics(k)
    except Exception:
        _tp = {}
    _cond_hit = (bool(_dom_owner and _dom_owner[1] == "condition")
                 or any(m in text for m in (_tp.get("condition") or {}).get("marks", ())))
    if _cond_hit:
        _cact = _dom_owner[0] if (_dom_owner and _dom_owner[1] == "condition") else None
        # 无归属时保持旧的一元调用（关闭态逐位同旧，monkeypatch 兼容）
        got = _condition_answer(k, _cact) if _cact else _condition_answer(k)
        if got:
            return {"ok": True, "reply": got + _mood_note(k), "basis": [],
                    "kind": "market", "mood": mood, "n": n_all}

    _res_hit = (bool(_dom_owner and _dom_owner[1] == "resource")
                or any(m in text for m in (_tp.get("resource") or {}).get("marks", ())))
    if _res_hit:
        _ract = _dom_owner[0] if (_dom_owner and _dom_owner[1] == "resource") else None
        got = _money_answer(k, _ract) if _ract else _money_answer(k)
        if got:
            return {"ok": True, "reply": got, "basis": [],
                    "kind": "money", "mood": mood, "n": n_all}

    # 指令：去读/翻书——他真的翻开，拿读到的句子说话（读到的话有据）
    if any(w in text for w in ("书", "读", "翻")) and any(
            w in text for w in ("去读", "读一下", "读读", "翻一下", "去翻",
                                "翻翻", "再翻", "复读", "重读", "读一本书",
                                "看一下", "看看")) and not _is_question(text):
        try:
            from . import reading as _reading
            r = _reading.read_fresh(k)
        except Exception:
            r = None
        if r:
            try:
                got = _reading.weave(k, r["title"], max_pieces=3)
            except Exception:
                got = None
            if got:
                ing = ("这本书我读过，重翻了一遍。"
                       if r["new"] == 0 else f"读了 {r['new']} 句，都在脑子里了。")
                say = (f"我去翻了《{r['title']}》：{got['say']}{ing}"
                       + _mood_note(k))
                return {"ok": True, "reply": say, "basis": got["basis"],
                        "kind": "read_aloud", "mood": mood, "n": n_all}
            say = (f"我把《{r['title']}》翻了一遍，读了 {r['new']} 句，"
                   f"先消化消化。" + _mood_note(k))
            return {"ok": True, "reply": say, "basis": [],
                    "kind": "read", "mood": mood, "n": n_all}
        return {"ok": True, "reply": "书架是空的，还没书可读。" + _mood_note(k),
                "basis": [], "kind": "read", "mood": mood, "n": n_all}

    # 指名问某本书的内容 → 直接组句回答（放前面，别让统计分支抢答）
    # 书名问图书馆（C 批收口）：心智分支里不再写死任何书名。
    try:
        from . import reading as _reading0
        _frag = _reading0.match_title(k, text)
    except Exception:
        _frag = None
    if _frag and _is_question(text):   # 2026-11-29 转正（speech.broca 已删）
        try:
            from . import reading as _reading
            got = _reading.weave(k, text, book=_frag)
        except Exception:
            got = None
        if got:
            return {"ok": True,
                    "reply": f"《{_frag}》里的话——{got['say']}" + _mood_note(k),
                    "basis": got["basis"], "kind": "compose",
                    "mood": mood, "n": n_all}

    # 问书：用他自己的阅读记录回答（书架上有什么、他读了哪本）
    if ("书" in text) and any(w in text for w in ("读", "看", "翻")):
        return {"ok": True, "reply": _books_answer(k) + _mood_note(k),
                "basis": [], "kind": "books", "mood": mood, "n": n_all}

    # 情绪归因：问"为什么心情不好"——有记录说原因，没记录说不知道
    if any(m in text for m in _MOOD_WHY_MARKS):
        from . import sense
        got = sense.speak_why(k)
        return {"ok": True, "reply": got["body"], "kind": "mood_why",
                "basis": got["basis"], "mood": mood, "n": n_all}

    # 被人评价了（"你太差了/谢谢"）：内化情绪，礼貌回应，不辩解不表演
    from . import sense as sense_mod
    _kind = sense_mod.appraise_social(text)
    if _kind != "neutral":
        sense_mod.evaluate(k, text, who="user")
        m2 = k.mood()
        if _kind == "praise":
            reply = "谢谢你这么说。我会记住这个反馈。"
        elif _kind == "disappoint":
            reply = "我记下了。哪里没达到你的预期？我想改得具体一点。"
        else:
            reply = "我记下了。具体哪里不行？说细一点我能改。"
        return {"ok": True, "reply": reply, "kind": "social_eval",
                "basis": [], "mood": m2, "n": n_all}

    # 问"你答应过我什么"：列未结承诺（阶段38）
    if ("答应" in text or "承诺" in text or "约定" in text) and any(
            w in text for w in ("什么", "哪些", "多少", "吗")):
        from . import promise as promise_mod
        rows = promise_mod.list_open(k, limit=5)
        if not rows:
            return {"ok": True, "reply": "我没答应过什么还没兑现的。",
                    "basis": [], "kind": "promise", "mood": mood, "n": n_all}
        body = "我还没兑现的承诺：" + "；".join(
            f"「{_short(r['what'], 30)}」"
            + (f"（{r['due_at'][:10]} 到期）" if r["due_at"] else "")
            for r in rows) + "。"
        return {"ok": True, "reply": body, "kind": "promise",
                "basis": [{"id": r["id"], "body": ""} for r in rows],
                "mood": mood, "n": n_all}

    # 自传体叙事：问"你是谁/你这一年"先讲章节故事（比计数+心情有人味）
    # 2026-11-26 修劫持：问"那个故事是谁写的"是问**别人写的故事**，
    # 不是问"我的一生"。要有"我的/你这一生/你的过去"这类指向才讲自传。
    _story_self = any(w in text for w in
                      ("你这一生", "你这一年", "你这些年", "你的过去",
                       "你的经历", "你的人生", "你怎么过来", "你是谁",
                       "你的故事", "讲讲你", "说说你"))
    _story_other = any(w in text for w in
                       ("那个故事", "这个故事", "书里", "书上", "别人",
                        "他写", "她写", "作者"))
    if (_story_self or (any(m in text for m in _STORY_MARKS)
                        and not _story_other)):
        from . import self_story
        got = self_story.speak(k)
        basis = []
        for b in got.get("basis") or []:
            if not isinstance(b, str) or not b:
                continue
            row = k.db.execute(
                "SELECT body FROM raw WHERE id=? AND deleted_at IS NULL",
                (b,)).fetchone()
            if row:
                basis.append({"id": b, "body": (row["body"] or "")[:40]})
        # 诚实门（L5 验证代理 B 抓到：basis 全空时仍讲"我分得清"=编造）：
        # 一段叙事必须至少有一条真实原文撑着，否则如实说还没攒够。
        if not basis:
            return {"ok": True,
                    "reply": ("我还讲不出一段自己的故事——记忆还不够多，"
                              "等我再攒攒。"),
                    "basis": [], "kind": "story", "mood": mood, "n": n_all}
        return {"ok": True, "reply": got["body"] + _mood_note(k),
                "basis": basis, "kind": "story", "mood": mood, "n": n_all}

    if _is_self(text):
        # 2026-11-27（G2）：正典来历优先——「你是什么」不再说"从你写的东西里
        # 长出来的/还是一颗蛋"，改为互联网出生/失忆/老师，且带依据。
        try:
            from . import origin as _origin
            if _origin.booted(k):
                body, obasis = _origin.self_state(k)
                return {"ok": True, "reply": body, "basis": obasis,
                        "kind": "self", "mood": mood, "n": n_all}
        except Exception:
            pass
        return {"ok": True, "reply": _self_state(k), "basis": [],
                "kind": "self", "mood": mood, "n": n_all}

    # "今天/昨天做了什么"是**情景回顾**（Conway 2000 概括事件层），不是自我特质。
    # 必须先于 self_model——"你自己"这三个字会把这句话劫持成特质查询
    # （2026-11-26 实测：问"今天你自己做了什么"答的是"我常处理某类事"）。
    recap = _today_recap(k, text)
    if recap:
        return {"ok": True, "reply": recap["reply"] + _mood_note(k),
                "basis": recap.get("basis") or [], "kind": recap["kind"],
                "mood": mood, "n": n_all}

    # 个人属性（"我叫什么/我体重多少"）优先于自我特质：
    # 问的是**用户**的属性，self_model 答的是系统自己（"我靠做交易谋生"）。
    # 2026-11-26 实测："我的职业是什么"被 self_model 劫持成系统自述。
    # 只在**会被 self_model 抢**的句子上提前；其余仍走正常检索，
    # 直查只当兜底（否则"我生日是哪天"会从 recall 降级成引用原话）。
    _uf_slot, _ = _uf_slot_of(text)
    _uf_hijack = _uf_slot and any(m in text for m in _SELFMODEL_MARKS)
    if _uf_hijack and _looks_like_query(text) and ("我" in text):
        _uf = _user_fact_lookup(k, text, mood, n_all)
        if _uf is not None:
            return _uf

    # E1/E3（Phase B）："你是什么样的人/你在意什么/你答应过谁"→ self_model，
    # 每条自我描述都带出处；没依据的侧面 → 说还没想清楚（不硬编）。
    # 个人属性问句（上面 _uf_slot 非空）不走这里——那不是问系统的特质。
    if not _uf_hijack and any(m in text for m in _SELFMODEL_MARKS):
        from . import self_model as sm
        d = sm.describe(k, text)
        if not d["items"]:
            return {"ok": True,
                    "reply": ("这个我还没想清楚——你写的东西里还没有"
                              "能支撑这句的。等我多记一点再说。"),
                    "basis": [], "kind": "self_model", "mood": mood, "n": n_all}
        # "都有出处"不能无条件说（L5 验证代理 A：身体项 basis=[] 却宣称有出处
        # → 假"都有出处"）。实时读数单独标注。
        body = ("关于我自己，现在能说的：\n"
                + "\n".join(f"· {i['text']}"
                             + ("（实时读数）" if not i.get("basis") else "（有出处）")
                             for i in d["items"][:4]))
        return {"ok": True, "reply": body + _mood_note(k),
                "basis": d["basis"], "kind": "self_model", "mood": mood,
                "n": n_all}

    # 正在做什么 / 欠多少：世界知道答案，直答（先于 self_model 与检索）
    if any(m in text for m in _ACT_MARKS):
        return _doing(k, mood, n_all)
    if any(m in text for m in _DEBT_MARKS):
        return _debt(k, text, mood, n_all)

    # RR E3 言语报告：问它学会了什么，它要能讲出来（讲不出就报考试情况）
    if any(m in text for m in _LEARNED_MARKS):
        return _learned(k, mood, n_all)

    # 解释请求（F1）：只接管"问为什么"，且以"有没有留下过可解释的一步"为准。
    # 没有记录也接（如实说没有），不落回检索——检索给不出动机。
    if _is_question(text) and any(m in text for m in
                                  ("为什么", "为啥", "怎么想的", "怎么找到",
                                   "怎么走的", "刚才怎么", "怎么选", "怎么决定")):
        from . import explain as _ex
        got = _ex.answer(k, text)
        if got:
            try:
                k._journal("explain_log", "kv", None,
                           after={"q": _short(text, 40), "ok": got.get("ok")})
            except Exception:
                pass
            return {"ok": True, "reply": got["reply"],
                    "basis": got.get("basis") or [],
                    "kind": got.get("kind") or "explain",
                    "mood": mood, "n": n_all}

    # 问"X 是什么"：从他**自己的概念**里答（方案 9.5）。
    # 没有概念、也没见过这个词 → 不接管，交给检索/诚实拒答。
    if _is_question(text):
        try:
            from . import concept as _concept
            _term = _concept.ask_term(text)
            if _term:
                _got = _concept.describe(k, _term)
                if _got:
                    return {"ok": True, "reply": _got["reply"] + _mood_note(k),
                            "basis": _got["basis"], "kind": _got["kind"],
                            "concept_confidence": _got.get("confidence"),
                            "mood": mood, "n": n_all}
        except Exception:
            pass

    # 空库拦截放在计数**之后**：空库问"多少条"要如实答 0（v93），
    # 而不是笼统说"没有记忆"——那是答非所问。
    # 聚合问答（F10）："一共/总共/几次"要的是计数，不是某条原文。
    # 先于检索——TOP-k 里永远不会有"总数"这种答案。
    agg = _aggregate(k, text)
    if agg:
        k._journal("voice_count", "kv", None,
                   after={"q": _short(text, 40), "what": agg.get("what")})
        return {"ok": True, "reply": agg["reply"] + _mood_note(k),
                "basis": agg.get("basis") or [], "kind": "count",
                "mood": mood, "n": n_all}

    # 排序问答（2026-11-25）："哪件先发生"要的是比较算子，不是检索。
    # 与聚合同一路数：答案不在任何一条记忆里，在"对若干条做一次比较"里。
    order = _order(k, text)
    if order:
        k._journal("voice_order", "kv", None,
                   after={"q": _short(text, 40), "n": len(order.get("basis") or []),
                          "source": order.get("source") or "retrieval"})
        return {"ok": True, "reply": order["reply"] + _mood_note(k),
                "basis": order.get("basis") or [], "kind": "order",
                **({"source": order["source"]} if order.get("source") else {}),
                "mood": mood, "n": n_all}

    # 多轮：代词/追问先消解到上一轮的目标（honest：开口先说"接着…说"）
    q, resolved = _resolve(k, text)
    hits = _strip_echo(text, _related(k, q, 5))
    question = _is_question(text)

    # 这两类问题要的不是"原文"，所以优先于检索：
    #   未来的问题 → 推一步（答相似往事是答非所问）
    #   求联想 → 造一条并标明是造的（相似往事不算"关系"）
    #
    # 2026-11-26 修：这里原来要求"必须已有未结预测"才走推演，结果正常问
    # "下周交付会怎么样"因为库里没登记预测而被拒答（v51 五项全挂）。
    # 那个门槛的初衷是防"把未来问题答成相似往事"——但推演本身就是
    # worldmodel.step 从相似情境推一步，不依赖已有预测。恢复为直接推。
    if question and (not _hypothetical) and any(m in text for m in _FUTURE_MARKS):
        got = _predict(k, q)
        if got:
            body = got["body"] + _mood_note(k)
            if resolved:
                body = f"（接着「{_short(resolved, 16)}」说）{body}"
            return {"ok": True, "reply": body,
                    "basis": got["basis"], "kind": "predict",
                    "mood": mood, "n": n_all, **({"resolved": resolved} if resolved else {})}
    if question and any(m in text for m in _IMAGINE_MARKS):
        got = _imagine(k, text)
        if got:
            return {"ok": True, "reply": got["body"] + _mood_note(k),
                    "basis": got["basis"], "kind": "imagine",
                    "mood": mood, "n": n_all}

    # 组句优先（2026-11-26 解锁）：命中书句时不再"背诵整条记忆"，
    # 而是取相关的几句、各取一个片段，缝成一句新话——句子是新的，成分全有据。
    book_hits = [h for h in hits if (h.get("body") or "").startswith("《")]
    # 触发条件：命中了书句，或这句话在问书（浅层 top5 常被刚聊的话占满，
    # 所以组句用深池（16 条）只取书句——他自己的记忆走原 recall 路径）
    _shelf_frag = False
    try:
        from . import reading as _reading1
        _shelf_frag = _reading1.match_title(k, text) is not None
    except Exception:
        _shelf_frag = False
    _bookish = ("书" in text or _shelf_frag or
                any(w in text for w in ("读过", "讲到", "讲什么", "里面说", "书上")))
    _dominant = False
    if book_hits:
        _bs = max(float(h.get("score") or 0) for h in book_hits)
        _ns = max([float(h.get("score") or 0) for h in hits
                   if not (h.get("body") or "").startswith("《")] or [0.0])
        _dominant = _bs > 0 and _bs >= _ns * 1.25   # 书句明显更像答案才组句
    if (_bookish or _dominant):   # 2026-11-29 转正（speech.broca 已删）
        try:
            from . import reading as _reading
            got = _reading.weave(k, q)
        except Exception:
            got = None
        if got:
            body = ("这话我从书里读到过——" + got["say"] + _mood_note(k))
            return {"ok": True, "reply": body, "basis": got["basis"],
                    "kind": "compose", "mood": mood, "n": n_all}

    picked = _pick_basis(text, q, hits, k)
    retried = False
    # 说话自监控（2026-11-29 转正，speech.monitor 已删）：检索不中时先
    # 重概念化再检一次——「自己听自己说话」无条件生效。
    if picked is None and hits:
        rq = _reconceptualize(text, q, hits)
        if rq:
            hits2 = _strip_echo(text, _related(k, rq, 6))
            p2 = _pick_basis(text, rq, hits2, k) if hits2 else None
            if p2 is not None:
                hits, picked, q, retried = hits2, p2, rq, True
                try:
                    k._journal("voice_monitor", "kv", None,
                               after={"old": _short(q, 30), "retried": True})
                except Exception:
                    pass
    if picked is not None:
        # 刚说过的先放下；全说过时，挑**最久没提**的那条（不是随机、也不是重复）
        _rl = _recent_ids(k)
        if hits[picked].get("id") in _rl:
            _others = [i for i, h in enumerate(hits) if h.get("id") not in _rl]
            if _others:
                picked = max(_others, key=lambda i: float(hits[i].get("score") or 0))
            else:
                picked = min(range(len(hits)),
                             key=lambda i: _rl.index(hits[i].get("id"))
                             if hits[i].get("id") in _rl else -1)
        head_hit = hits[picked]
        # 硬保险只对**问句**生效：问句不能拿问句原文当答案（回声）。
        # 陈述句原样想起是"确认"语义（"这让我想起：…"），不是回声——
        # 2026-11-26 修：这条保险曾把陈述句确认也杀掉（v98 回归）。
        if _is_question(text) and _is_echo(head_hit.get("body") or "", text):
            picked = None
    if picked is not None:
        # 训练对积累器（皮层慢速可塑性的原料）：每次"有据回答"记录
        # (query, 被采纳的依据 id)。未来微调投影层/重训的监督信号
        # 就从这里长出来——系统使用即产生自己的训练数据。
        try:
            k._journal("voice_basis", "raw", head_hit.get("id"),
                       after={"q": _short(q, 40), "n_hits": len(hits),
                              "picked": picked})
        except Exception:
            pass
        # 依据限制 3 条；被选中的那条排第一（回答里引用的就是它）
        hp = hb or {"basis_n": 3, "more": True, "short": 60}
        basis = [head_hit] + [h for j, h in enumerate(hits) if j != picked
                              ][: max(0, int(hp.get("basis_n", 3)) - 1)]
        head = _short(head_hit["body"], int(hp.get("short", 60)))
        # D3 局部改写（2026-11-29）：开关 `speech.paraphrase` 默认 0——
        # 关着时恒等变换。开着也只在**这条已检索文本**内截冗余开头/
        # 同义替换/标点折叠，n-gram 流畅度门把关，绝不生成新事实。
        try:
            from . import paraphrase as _pp
            head = _pp.rewrite(k, head)
        except Exception:
            pass
        more = len(basis) - 1
        if question:
            body = f"我记得：{head}"
            if more and hp.get("more", True):
                body += f"。另外还有 {more} 条相近的。"
        else:
            body = f"这让我想起：{head}"
            if more and hp.get("more", True):
                body += f"（还有 {more} 条）"
        if resolved:
            body = f"（接着「{_short(resolved, 16)}」说）{body}"
        _note_recent(k, [head_hit.get("id")])   # 只记"这次讲的那件事"
        body += _mood_note(k)
        return {"ok": True, "reply": body, "basis": basis, "kind": "recall",
                "mood": mood, "n": n_all,
                **({"resolved": resolved} if resolved else {}),
                **({"retried": True} if retried else {})}

    # 个人事实兜底（2026-11-26）：问"我姓什么/我说过什么"时直查你说过的话——
    # 索引有延迟，但事实已经存下了，不能让"刚教的"说没记住。
    # 为什么在检索之后：检索能答的（"我生日是哪天"）优先走 recall，
    # 直查只在检索答不上时兜住"刚教、索引还没建好"的窗口。
    if _uf_slot and _looks_like_query(text) and ("我" in text):
        _uf = _user_fact_lookup(k, text, mood, n_all)
        if _uf is not None:
            return _uf

    # 都不成立：不编。分三种诚实的空。
    # 第三种是这次补的：**有检索结果但答不上**——以前这里会被当成"我记得"。
    if hits:
        body = (f"这个我说不准——脑子里有相近的事，"
                f"但都不算回答「{_short(q, 12)}」。这条我没记过，"
                f"你再说细一点？")
    elif _looks_like_query(text):
        body = (f"这个我没记过——脑子里没有跟「{_short(q, 12)}」"
                f"对得上的经历，我不装懂。你要是愿意，多跟我讲两句，我记下来。")
    else:
        body = (f"我没接上这句——你写的东西里没有相关的。"
                f"要记的话，写在上面「记一条」里。")
    if resolved:
        body += f"（接着「{_short(resolved, 16)}」也没找到更多的。）"
    return {"ok": True, "reply": body, "basis": [], "kind": "none",
            "mood": mood, "n": n_all,
            "monitor": {"retried": retried}}


INITIATIVE_REMIND_COOLDOWN_H = 24.0


def _remind_due(k, kind: str, item_id: str,
                cooldown_h: float = INITIATIVE_REMIND_COOLDOWN_H) -> bool:
    """同一逾期条目 cooldown_h 小时内只主动提醒一次，防止复读机刷屏并堵死下游分支。"""
    ts = str(k.kv_get(f"initiative.reminded.{kind}.{item_id}") or "").strip()
    if not ts:
        return True
    dt = _dt(ts)
    if dt is None:
        return True
    return (datetime.now(timezone.utc) - dt).total_seconds() >= float(cooldown_h) * 3600.0


def _mark_reminded(k, kind: str, item_id: str) -> None:
    try:
        k.kv_set(f"initiative.reminded.{kind}.{item_id}", now())
    except Exception:                                      # noqa: BLE001
        pass


def initiative(k) -> dict:
    """主动开口。只在真有事时说；没事就闭嘴（返回 say=None）。

    优先级：有快到期/刚过期的预测 > 张力高 > 修复期。
    为什么不是"想到什么说什么"：那是噪声。它开口的理由必须能指出一条依据。
    """
    _wf = workspace_focus(k)
    r = _initiative_core(k, _wf)
    if isinstance(r, dict) and r.get("say") and _wf["focus"]:
        r.setdefault("workspace_focus", _wf["focus"])
    return r


def _initiative_core(k, _wf: dict) -> dict:
    n = k.db.execute(
        "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
    if n == 0:
        return {"ok": True, "say": None, "kind": "empty"}

    # 0) 承诺到期：比事务更硬的理由——"我答应了"是身份性的（阶段38）
    try:
        from . import promise as promise_mod
        pw = promise_mod.due(k)
        if pw:
            item = pw[0]
            promise_mod.mark_reminded(k, item["id"])
            who = "" if item["to_who"] == "self" else f"（对{item['to_who']}）"
            return {"ok": True, "kind": "promise",
                    "basis": [{"id": item["id"]}],
                    "say": f"我答应过{who}：{_short(item['what'])}——"
                           f"说好的事不能悄悄算了。"}
    except Exception:
        pass

    # 0b) 答应过的事到期了：最具体的开口理由（有时间、有内容、能核对）
    today = datetime.now(timezone.utc).date().isoformat()
    for row in k.db.execute(
            "SELECT id, what, due_at FROM intent "
            "WHERE done_at IS NULL AND cancelled_at IS NULL AND due_at IS NOT NULL "
            "AND substr(due_at,1,10) <= ? ORDER BY due_at LIMIT 10", (today,)):
        if not _remind_due(k, "intent", str(row["id"])):
            continue
        _mark_reminded(k, "intent", str(row["id"]))
        late = (datetime.fromisoformat(today)
                - datetime.fromisoformat((row["due_at"] or "")[:10])).days
        tail = f"，已经过了 {late} 天" if late > 0 else ""
        return {"ok": True, "kind": "intent", "basis": [{"id": str(row["id"])}],
                "say": f"有件事到日子了：{_short(row['what'])}{tail}。"}

    # 1) 预测到期：这是最该说的（有承诺、能被打脸、逾期未裁决）
    soon = (datetime.now(timezone.utc)
            + timedelta(hours=24)).isoformat(timespec="seconds")
    for row in k.db.execute(
            "SELECT id, claim, horizon FROM prediction WHERE status='open' "
            "ORDER BY horizon LIMIT 10"):
        if not ((row["horizon"] or "") <= soon):
            continue
        if not _remind_due(k, "prediction", str(row["id"])):
            continue
        _mark_reminded(k, "prediction", str(row["id"]))
        return {"ok": True, "kind": "prediction", "basis": [{"id": row["id"]}],
                "say": f"有件事今天该有结果了：{_short(row['claim'])}。"
                       f"（我当时说要按「{_short(row['horizon'], 19)}」这条线看）"}

    # 1b) 广播联动（P5，2026-11-25）：全局工作空间选出的胜者还没被说过——
    #     "我现在正忙的事"是最诚实的主动开口理由（有 id、可对账）。
    #     说一次就登记 spoken，同一胜者不翻来覆去讲。
    try:
        import json as _bj
        _b = _bj.loads(k.kv_get("broadcast.last") or "null")
        # 引用**仍在栈上**的 root（微目标当拍就结算完了，说"正忙"得是真的忙）
        _bid = (_b or {}).get("root") or (_b or {}).get("id")
        if _bid and not k.kv_get(f"broadcast.spoken.{_bid}"):
            row = k.db.execute(
                "SELECT id, what FROM intent WHERE id=? AND done_at IS NULL "
                "AND cancelled_at IS NULL", (_bid,)).fetchone()
            if row and (row["what"] or "").strip():
                k.kv_set(f"broadcast.spoken.{_bid}", now())
                return {"ok": True, "kind": "broadcast",
                        "basis": [{"id": str(row["id"])}],
                        "say": f"我正忙着「{_short(row['what'])}」——"
                               f"这是我现在最上头的一件事。"}
    except Exception:
        pass

    # 2) 张力：冲突 / 未结目标 / 预测误差 / 沉默
    #    累了（睡眠压力）或深夜谷底（作息）都不"想东想西"（G4：身体→认知）——
    #    但上面的到期事照说，急事带来的警觉（arousal≥0.7）也豁免。
    try:
        from . import body as body_mod
        if body_mod.tired(k) or body_mod.quiet_hours(k):
            t = {"tension": 0.0, "focus": "", "parts": {}}
        else:
            from . import salience
            t = salience.tension(k)
            if _wf.get("has_error") and not t.get("focus"):
                t["focus"] = "error"
                t["tension"] = max(float(t.get("tension") or 0.0), 0.5)
    except Exception:
        t = {"tension": 0.0, "focus": "", "parts": {}}
    thr = float(k.kv_get("salience.threshold") or t.get("threshold") or 0.45)
    if t.get("tension", 0.0) >= thr and t.get("focus"):
        why = {"conflict": "有两句话打架", "intent": "有件事一直没结",
               "error": "我猜错过一次", "silence": "你很久没说话了"}.get(
            t["focus"], "有件事悬着")
        return {"ok": True, "kind": "tension", "basis": [],
                "say": f"我在想一件事：{why}（张力 {t['tension']:.2f}）。"}

    # 3) 修复期：负性材料多——不再放录音，走全脑管线：
    #    检索（他自己的哪些经历在压着他）→ 组装（说出具体是什么）→ 去重（说过就闭嘴）
    try:
        from . import emotion_loop as el
        st = el.stats(k)
        if st.get("repair"):
            # 用他自己的评价器挑"压着他的事"——什么算痛由他判断，
            # 不写死某个世界的词（换游戏也对）
            rows = []
            for _r in k.db.execute(
                    "SELECT id, body FROM raw WHERE deleted_at IS NULL "
                    "AND source='self' ORDER BY id DESC LIMIT 80"):
                if el.tone_for(k, _r["id"], _r["body"] or "") < 0:
                    rows.append(_r)
                if len(rows) >= 2:
                    break
            basis = [{"id": r["id"]} for r in rows]
            last = k.kv_get("voice.repair_last") or ""
            if rows:
                what = "；".join(_short(r["body"], 30) for r in rows)
                say = f"压着我的事说得出名字：{what}。我安静一会儿，缓过来再说。"
            else:
                say = "我最近读到的东西偏沉，先安静一会儿。"
            if say == last:                     # 同样的话不重复——说话要有内容
                return {"ok": True, "say": None, "kind": "quiet"}
            k.kv_set("voice.repair_last", say)
            return {"ok": True, "kind": "repair", "basis": basis, "say": say}
    except Exception:
        pass

    # 4) 求知欲：缺口大 + 六小时没问过 → 向懂的人提问（问题来自缺口，不是剧本）
    try:
        from . import reading as _reading
        g = _reading.gap(k)
        if g and float(g.get("value") or 0) >= 0.40:
            if _hours_since(k.kv_get("ask.last_at") or "") >= 6:
                concept = str(g.get("concept") or "").strip()
                q = f"我有个问题一直没弄懂：{concept}。你知道吗？"
                if concept and q != (k.kv_get("ask.last_q") or ""):
                    basis = [{"id": r["id"]} for r in k.db.execute(
                        "SELECT id FROM raw WHERE deleted_at IS NULL "
                        "AND body LIKE ? ORDER BY captured_at DESC LIMIT 2",
                        (f"%{concept}%",))]
                    k.kv_set("ask.last_at", now())
                    k.kv_set("ask.last_q", q)
                    return {"ok": True, "kind": "question",
                            "basis": basis, "say": q}
    except Exception:
        pass

    return {"ok": True, "say": None, "kind": "quiet"}


# ── 自我修正（D2 最小实现，2026-11-29）────────────────────────
# 人说话会说错再改："上周三——不对，上周四"。机制前提是知道"看法变过"，
# 这已经由 retrieval.recall 的 `view_changed` 标出（≥2 条 judge 且结论不同）。
# 这里只做**纯函数**：从 recall 结果里挑出变过的那些，产出修正句。
# 不接进 reply/replicate 的生成路径（voice 是 3904 行的最大模块，
# 改生成会撞大量语言断言）——接入点留给说话自然度那一轮。
def correction_note(items) -> str | None:
    """从 recall 结果里找"看法被改写过"的记忆，产出一句自我修正。

    · items: recall 返回的 dict 列表（含 view_changed / judges 的那些）
    · 有变过的 → "关于X，我后来的想法变了：从A改成了B。"
    · 没有 → None（不硬造）
    """
    parts: list[str] = []
    for x in items or []:
        if not x.get("view_changed"):
            continue
        js = x.get("judges") or []
        if len(js) < 2:
            continue
        prev, last = js[-2], js[-1]
        why_prev = (prev.get("reason") or "").strip()
        why_last = (last.get("reason") or "").strip()
        if not why_prev or not why_last or why_prev == why_last:
            continue
        snippet = (x.get("body") or "")[:24]
        parts.append(f"关于「{snippet}」，我原来的想法是{why_prev}，"
                     f"后来改成了{why_last}。")
        if len(parts) >= 2:
            break
    if not parts:
        return None
    return "说句实话，" + " ".join(parts)
