"""聊天里的“学游戏 / 下游戏”（2026-12-06）。

只做意图识别与转交，不在这里写规则、不在这里下棋：
- “这是围棋” / “我教你下围棋” / “学一下围棋” → rule_learn.learn_game
- “下围棋” / “来一盘围棋” → rule_learn.play
- “围棋怎么下” → 有卡就复述卡，没卡就去学

保守匹配：只认短句，不把普通聊天误判成上网。
"""
from __future__ import annotations

import re
import threading

from . import rule_card, rule_compile, rule_learn
from .util import now as _now

_NAME = r"([\u4e00-\u9fa5A-Za-z0-9·]{2,12})"
# “下班了/下午再说/下次吧/下周一” 不是游戏名：名字以这些字开头一律不认。
_BAD_START = set("周月午班次半来去面方")


def _ok_name(raw: str) -> str | None:
    n = str(raw or "").strip("吧啊呀哈哦嘛呢")
    if len(n) < 2 or n[0] in _BAD_START:
        return None
    return n

_TEACH = [
    re.compile(rf"^(?:这是|这个是|这个游戏叫|这游戏叫|游戏名叫?|名字叫)[:：\s]*{_NAME}$"),
    re.compile(rf"^(?:我)?教你(?:下|玩)?[:：\s]*{_NAME}$"),
    re.compile(rf"^(?:学一下|学学|学习一下|了解一下|学会)[:：\s]*{_NAME}$"),
]
_PLAY = [
    re.compile(rf"^(?:下|来一盘|来一局|开始下|玩一局|玩一盘|下一盘)[:：\s]*{_NAME}$"),
]
_ASK = [
    re.compile(rf"^{_NAME}(?:怎么下|怎么玩|规则是什么|的规则)$"),
]
# 「在<某个地方/世界>里，某件事怎么弄」——地名不写死：手上的世界会换，
# 但"在某处怎么弄到某物"这个句式是通用的，捕获的是**要弄明白的那件事**。
# 第二式（不带方位词）要求后半截是"做/得到某物"的动词开头，
# 否则"今天天气怎么这么好"这类也会被当成查攻略。
_GUIDE_ACTIONS = ("造", "做", "合成", "挖", "砍", "种", "养", "捕", "钓",
                  "烤", "烧", "建", "获得", "得到", "弄到", "找到", "升级")
_GUIDE = [
    re.compile(r"^(?:在)?[\u4e00-\u9fa5A-Za-z0-9·]{2,12}(?:里|中)"
               r"(?:怎么|如何)(.+)$"),
    re.compile(r"^[\u4e00-\u9fa5A-Za-z0-9·]{2,12}(?:怎么|如何)"
               r"((?:%s).+)$" % "|".join(_GUIDE_ACTIONS)),
]
# 被纠正：人教人——"你下错了/规则不是这样/不对"。这是经验修正理解最真实的
# 通道（自对弈里引擎就是现实，经验无从反驳理解；只有外部证据能反驳）。
# 名字用非贪婪 + 尾锚定，避免把"围棋你下"整段当成游戏名。
_CORRECT = [
    # 规则句式排最前：否则 `(.+?)...不对$` 会把"围棋的规则"整段当游戏名
    re.compile(rf"^(.+?)的?规则(?:不是这样|不对|错了|有错)$"),
    re.compile(rf"^(?:不是这样|不对|错了)[:：\s]*(.+)$"),
    re.compile(rf"^(.+?)(?:你)?(?:下错|走错|搞错|弄错|错了|不对)了?$"),
    re.compile(rf"^(?:你)?(?:下错|走错|搞错|弄错)了?[:：\s]*(.+)$"),
]
# 纠正句里夹带的第二人称/动词不是游戏名的一部分
_CORRECT_STRIP = ("你", "我", "这", "那", "下", "走", "玩", "的")


def _ok_correct(raw: str) -> str | None:
    """纠正句里的游戏名：剥掉夹带的代词/动词，再走通用校验。"""
    n = str(raw or "").strip()
    while n and n[0] in _CORRECT_STRIP and len(n) > 2:
        n = n[1:]
    while n and n[-1] in _CORRECT_STRIP and len(n) > 2:
        n = n[:-1]
    return _ok_name(n)


def detect(text: str) -> tuple[str, str] | None:
    """返回 (kind, name)：kind ∈ teach/play/ask/guide/correct；不匹配 None。"""
    t = re.sub(r"\s+", "", str(text or ""))
    t = t.strip("。.!！?？")
    # 纠正优先：它和 play/ask 的句式重叠（"围棋你下错了" 也能被 _ASK 吃掉）
    for pat in _CORRECT:
        m = pat.match(t)
        if m:
            n = _ok_correct(m.group(1))
            if n:
                return ("correct", n)
            # 没有可识别的游戏名也算纠正：用户多数时候只说"这步不对"，
            # 对着的是**当前这局**。旧逻辑在这里直接 return None，
            # 于是这类纠正一个字都到不了动作层（2026-12-13 实测）。
            return ("correct", "")
    for pat in _TEACH:
        m = pat.match(t)
        if m:
            n = _ok_name(m.group(1))
            return ("teach", n) if n else None
    for pat in _PLAY:
        m = pat.match(t)
        if m:
            n = _ok_name(m.group(1))
            return ("play", n) if n else None
    for pat in _GUIDE:
        m = pat.match(t)
        if m:
            return ("guide", str(m.group(1) or "").strip())
    for pat in _ASK:
        m = pat.match(t)
        if m:
            n = _ok_name(m.group(1))
            return ("ask", n) if n else None
    return None


def _record_correction(k, text: str, name: str) -> dict:
    """用户当场纠正 → 三件事：短期避让、留教训、进思绪流。

    不管有没有 rule_card 都要做（生产没有 rule_card 表，旧逻辑直接 `no_card`
    返回，等于"用户说了话系统当没听见"）。
    """
    world = str(k.kv_get("world.id") or "")
    act = ""
    try:
        import json as _json
        traj = _json.loads(k.kv_get(f"game.traj.{world}") or "[]")
        if traj and isinstance(traj[-1], dict):
            act = str(traj[-1].get("act") or "")
    except Exception:                                      # noqa: BLE001
        act = ""
    if not act and world:
        # 生活世界没有 game.traj → 退回最近一次真实决策的动作
        try:
            row = k.db.execute(
                "SELECT chosen FROM decision_log WHERE world=? AND chosen<>'' "
                "ORDER BY id DESC LIMIT 1", (world,)).fetchone()
            act = str(row["chosen"] or "") if row else ""
        except Exception:                                  # noqa: BLE001
            act = ""
    if not act:
        # 生活动作既不进 game.traj 也不进 decision_log，只落在 journal goal_step
        try:
            import json as _json
            row = k.db.execute(
                "SELECT after FROM journal WHERE op='goal_step' "
                "ORDER BY id DESC LIMIT 1").fetchone()
            if row:
                act = str((_json.loads(row["after"] or "{}") or {}).get("action") or "")
        except Exception:                                  # noqa: BLE001
            act = ""
    out: dict = {"world": world, "action": act}
    if world and act:
        from .util import sha16
        key = f"action.veto.{sha16(world + '|' + act)}"
        try:
            k.kv_set(key, _now())
            cnt_key = f"correction.count.{sha16(world + '|' + act)}"
            cnt = int(k.kv_get(cnt_key) or 0) + 1
            k.kv_set(cnt_key, str(cnt))
            out.update({"veto_key": key, "count": cnt})
            k._journal("correct_action", "kv", None,
                       after={"world": world, "action": act, "count": cnt,
                              "text": str(text)[:60]})
        except Exception:                                  # noqa: BLE001
            pass
    rid = None
    try:
        rid = k.encode(f"用户纠正：{str(text)[:60]}", gate=False,
                       source="user_correction")
        k.add_judge(rid, "disagree", f"用户说这一步不对（{name}）")
    except Exception:                                      # noqa: BLE001
        rid = None
    out["raw_id"] = rid
    try:
        from . import thought as _th
        t = _th.Thought(op="QUESTION",
                        args=("why_wrong", f"{world}:{act}",
                              {"text": str(text)[:40]}),
                        basis=((f"raw:{rid}" if rid else "user_correction"),),
                        conf=0.8)
        _th.push_stream(k, t)
    except Exception:                                      # noqa: BLE001
        pass
    return out


def handle(k, text: str, *, search_fn=None, fetch_fn=None,
           max_plies: int = 40) -> dict | None:
    """处理“学/下/问规则/查攻略/被纠正”；不是这类话返回 None。"""
    hit = detect(text)
    if hit is None:
        return None
    kind, name = hit
    # 注意：所有 import 放函数顶部 —— 分支里的局部 import 会遮蔽模块级
    # 同名变量（`rule_card`），后续分支就 UnboundLocalError。
    from . import guide_learn, rule_review
    if kind == "teach":
        r = rule_learn.learn_game(k, name, search_fn=search_fn,
                                  fetch_fn=fetch_fn)
        return {"kind": "learn", **r}
    if kind == "guide":
        r = guide_learn.learn_guide(k, name, search_fn=search_fn,
                                    fetch_fn=fetch_fn)
        return {"kind": "guide", **r}
    if kind == "correct":
        # 被纠正：先标疑（他承认自己可能理解错了），到阈值就重新查证。
        card = rule_card.get_card(k, name)
        # 不管有没有卡片，先记下这一下（纠正落到动作层，不再当没听见）。
        noted = _record_correction(k, text, name)
        if card is None:
            _a = noted.get("action") or "这一步"
            return {"kind": "correct", "ok": True, "stage": "no_card_noted",
                    "reply": (f"我还没系统学过{name}，但你说{_a}不对我记下了——"
                              f"接下来一天我不再走它，夜里再看要不要改看法。"),
                    **noted}
        ob = rule_review.observe(k, name, "illegal_move", f"你说：{text}")
        if not (ob or {}).get("need_review"):
            return {"kind": "correct", "ok": True, "stage": "doubted",
                    "doubt": ob,
                    "reply": (f"你是说我{name}下错了？我记下了（第 "
                              f"{(ob or {}).get('n', 1)} 次），"
                              f"再多几次我就回去重新查规则。")}
        r = rule_review.review(k, name, search_fn=search_fn,
                               fetch_fn=fetch_fn)
        return {"kind": "correct", **r}
    if kind == "play":
        if rule_card.get_card(k, name) is None:
            r = rule_learn.learn_game(k, name, search_fn=search_fn,
                                      fetch_fn=fetch_fn)
            if not r.get("ok"):
                return {"kind": "learn", **r}
        r = rule_learn.play(k, name, max_plies=max_plies)
        return {"kind": "play", **r}
    # ask
    card = rule_card.get_card(k, name)
    if card is not None:
        return {"kind": "ask", "ok": True, "card": card,
                "reply": f"{name}：{rule_compile.explain(card)}。"}
    r = rule_learn.learn_game(k, name, search_fn=search_fn,
                              fetch_fn=fetch_fn)
    return {"kind": "learn", **r}


def start_async(k, text: str, append, *, search_fn=None, fetch_fn=None):
    """后台跑 handle，结果用 append(who, text) 写回（聊天日志）。

    联网学习/40 手自对弈可能 20–30 秒；调用方先回一句“我去查/我去下”，
    不让 HTTP 请求线程被占住。返回线程对象（测试可 join）。
    """
    def _run():
        try:
            r = handle(k, text, search_fn=search_fn, fetch_fn=fetch_fn) or {}
            msg = str(r.get("reply") or "").strip()
            if not msg:
                msg = "我去查了，但这次没拿到结果。"
        except Exception as e:                            # noqa: BLE001
            msg = f"我去查的时候出错了：{type(e).__name__}: {e}"[:160]
        try:
            append("他", msg)
        except Exception:                                 # noqa: BLE001
            pass

    t = threading.Thread(target=_run, daemon=True, name="learn-async")
    t.start()
    return t
