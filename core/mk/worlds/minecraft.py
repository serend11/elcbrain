"""Minecraft 世界（E5 线，1.12.1）—— 电子人的第一个"真实身体"。

它和 trading/farm/openra 的区别：那些世界是**抽象游戏**（状态在 kv 里），
这个世界的状态在**真正的 MC 服务器**里，身体是 mineflayer bot（"电子人"
这个玩家）。大脑通过文件队列桥与身体通信：

    身体（/opt/minecraft/bridge/inbox.jsonl）  →  感知进这里
    这里（/opt/minecraft/bridge/outbox.jsonl）  →  指令出身体

为什么用 JSONL 文件队列而不是 HTTP：零端口、零依赖、journal 式可审计
——世界框架的一贯作风。桥（deploy/mc/mc_bridge.js）跑在 bot 侧，
systemd mk-mc-bot 守护。

行为原则（"像一个玩家"，不是"像挂机脚本"）：
    · 玩家在附近 → 面向他，偶尔回应聊天（语言层交给 voice 的 reply 语境）
    · 没玩家 → 闲逛探索，前方危险（水/空气=断崖）先转向
    · 血低 → 撤退并说出来（情绪层：arousal 由 mod 系统已有）
    · 卡住（位置连续不动）→ 转向 180° 重新找路
    · 所有决策落 journal（mc_act），可审计可回放

依赖：MK_MC_BRIDGE 环境变量可覆盖桥目录（默认生产路径），
本地测试用它指向 /tmp。
"""
from __future__ import annotations

import json
import math
import os
import secrets
import time

from ..util import now
from .. import skill_card

BRIDGE = os.environ.get("MK_MC_BRIDGE", "/opt/minecraft/bridge")
INBOX = os.path.join(BRIDGE, "inbox.jsonl")
OUTBOX = os.path.join(BRIDGE, "outbox.jsonl")

ACTIVITIES = ("explore", "chat", "hunt")
CURRENCY = "经验"
# TOPICS 契约：dict{topic_id: spec(marks=领域触发词)}——2026-11-29 曾写成
# tuple，domains() 的 dict() 把中文字符串拆成垃圾键值对（"感"→"知"），
# 污染领域词路由，v146/v152 全线失败（"行情"答"没接触过"）。marks 留空：
# MC 的领域词不进全领域路由，他的经历走自己的 mc_act 通道。
TOPICS = {
    "perception": {"kind": "activity", "label": "感知", "marks": ()},
    "action": {"kind": "activity", "label": "动作", "marks": ()},
    "chat": {"kind": "activity", "label": "聊天", "marks": ()},
    "position": {"kind": "activity", "label": "位置", "marks": ()},
}

# 行为参数（常量，不是开关——拍板过：生产不留行为开关）
NEAR_PLAYER = 14          # 玩家在 ≤14 格算"在旁边"
LOW_HP = 8                # ≤4 颗心 = 撤退
STUCK_MOVES = 3           # 连续 N 拍位置不动 = 卡住
LESSON_RECALL_MAX = 2     # 提醒自己最近教训的上限

_state = {"pos": None, "still": 0, "said_at": 0.0}


def _cmd(k, act: str, **args) -> str:
    cid = "mc" + secrets.token_hex(4)
    line = json.dumps({"t": now(), "id": cid, "act": act, "args": args},
                      ensure_ascii=False)
    with open(OUTBOX, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return cid


def on(k) -> bool:
    raw = k.kv_get("minecraft.on")
    if raw is None or raw == "":
        return True          # 注册即生效（身体由 systemd mk-mc-bot 守护）
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


def _inbox_tail(k) -> list[dict]:
    """取上次读到位置之后的新感知行。游标存 kv（跨拍续读）。"""
    try:
        with open(INBOX, encoding="utf-8") as f:
            lines = f.read().split("\n")
    except FileNotFoundError:
        return []
    lines = [x for x in lines if x.strip()]
    cur = int(k.kv_get("minecraft.inbox_pos") or 0)
    if cur > len(lines):                 # 文件被轮转过，从头
        cur = 0
    fresh = []
    for x in lines[cur:]:
        try:
            fresh.append(json.loads(x))
        except json.JSONDecodeError:
            continue
    k.kv_set("minecraft.inbox_pos", str(len(lines)))
    return fresh


def _latest_perception(events: list[dict]) -> dict | None:
    for e in reversed(events):
        if e.get("kind") == "perceive":
            return e
    return None


def _motor_stats(k) -> dict:
    """小脑 L1：脚下地面 × 动作成败（身体图式的数据化）。"""
    try:
        return json.loads(k.kv_get("mc.motor_stats") or "{}")
    except Exception:
        return {}


def _act_stats(k) -> dict:
    """他自己的动作成绩单：每个动作"试了几次、成了几次"。

    这是零梯度系统的学习载体——不是谁告诉他该做什么，是他自己试出来的
    成功率决定下一步的倾向（多臂老虎机式探索：新动作默认乐观 0.6，
    成功→更倾向，失败→回避）。成绩单在 kv 里，跟人"记得上次什么管用"一样。"""
    try:
        return json.loads(k.kv_get("mc.act_stats") or "{}")
    except Exception:
        return {}


def _record(k, act_id: str, ok: bool) -> None:
    st = _act_stats(k)
    a = st.setdefault(act_id, {"ok": 0, "n": 0})
    a["n"] += 1
    if ok:
        a["ok"] += 1
    k.kv_set("mc.act_stats", json.dumps(st, ensure_ascii=False))


_TUT_MAP = {          # 动作 → 该查的攻略主题（检索词不是行为规则，只是索引）
    "mc_chop": "挖树 得到木头",
    "mc_explore": "探索 移动 策略",
    "mc_chat": "聊天 玩家 说话",
    "mc_dig": "挖 石头 挖矿",
}


def _tutorial_boost(k, act_id: str) -> float:
    """攻略加成：这个动作在攻略里有没有说过？记得 → +0.25。

    这就是"给教程等他自己判断"的机制：攻略是记忆（他读过），决策时检索
    到攻略会强化倾向——但他仍可以不理会攻略（如果试错成功率更低，乘积
    会把攻略加成压下去）。攻略不决定行为，只提供倾向。"""
    try:
        q = _TUT_MAP.get(act_id)
        if not q:
            return 0.0
        r = k.recall(q, k=1, log=False)
        # 攻略文案已通用化（2026-12-07：guide_learn 写「攻略（主题）：…」），
        # 不能再按场景前缀「方块世界攻略」判——用包含式，与 mind_loop 同口径。
        if r and "攻略" in (r[0].get("body") or "")[:20]:
            return 0.25
        return 0.0
    except Exception:
        return 0.0


SKILL_THRESHOLD = 3      # 同一意图成功 ≥3 次 → 固化为技能（程序性记忆）
_SKILL_DESC = {"mc_chop": "砍树", "mc_explore": "探索周边", "mc_dig": "挖掘",
               "mc_chat": "与玩家交流"}


def _skills(k) -> dict:
    try:
        return json.loads(k.kv_get("mc.skills") or "{}")
    except Exception:
        return {}


def _promote_check(k, act_id: str, stats: dict) -> dict | None:
    """连续成功的意图 → 固化为技能（程序性记忆，第四层记忆）。

    陈述性记忆回答"知道什么"（攻略/raw/judge/note），程序性记忆回答
    "会怎么做"——人学会骑自行车是动作序列下沉为技能，之后不再逐帧思考。
    技能晋升同时改**自我概念**：晋升时写一条给自己的 note（"我学会了 X"），
    self_model.snapshot 由此能回答"你会什么"。"""
    a = stats.get(act_id) or {}
    if a.get("n", 0) < SKILL_THRESHOLD or a["ok"] / a["n"] < 0.7:
        return None
    skills = _skills(k)
    if act_id in skills:
        return None
    skills[act_id] = {"desc": _SKILL_DESC.get(act_id, act_id),
                      "ok": a["ok"], "n": a["n"], "at": now()}
    k.kv_set("mc.skills", json.dumps(skills, ensure_ascii=False))
    k._journal("skill_promoted", "kv", None,
               after={"skill": act_id, **skills[act_id]})
    # 学会了，写进自我概念（对最近一条相关记忆留 note，或独立陈述）
    k._journal("mc_skill_note", "kv", None,
               after={"text": f"我学会了{_SKILL_DESC.get(act_id, act_id)}。"})
    return skills[act_id]


def _dist(a, b) -> float:
    if not a or not b:
        return 1e9
    return math.sqrt((a["x"]-b["x"])**2 + (a["y"]-b["y"])**2 + (a["z"]-b["z"])**2)


def _dir_between(p, q) -> float:
    """p 看向 q 需要的 yaw 增量（度）。MC yaw：-z 是 0，+x 是 -90（非本人习惯，够用）。"""
    dx, dz = q["x"] - p["x"], q["z"] - p["z"]
    want = math.degrees(math.atan2(-dx, -dz))
    cur = float(_state.get("yaw") or 0)
    delta = (want - cur + 180) % 360 - 180
    return delta


def beat(k) -> dict:
    """一拍：读感知 → 规则决策 → 写指令。身体没有大脑时它只是站着。"""
    if not on(k):
        return {"skipped": "minecraft.off"}
    events = _inbox_tail(k)
    chats = [e for e in events if e.get("kind") == "chat"]
    _state["has_chats"] = bool(chats)
    deaths = [e for e in events if e.get("kind") == "death"]
    perc = _latest_perception(events)
    out: dict = {"events": len(events), "chats": len(chats), "deaths": len(deaths)}
    # 新异探测（2026-11-29，好奇心发动机的最小版）：
    # 人看到没见过的东西会凑过去——"这是什么？"的冲动。他此前没有
    # "新 vs 旧"的概念（洞穴口和石头在他眼里一样），所以不会主动探索。
    # 机制：见过的方块类型累积在 kv（他的"世界图鉴"），出现没见过的类型
    # = 新异事件 → 写 journal + 抬升好奇水位。这是**机制**（新异偏好），
    # 不是策略——没有任何一行说"看到 X 要做什么"。
    novelty: list[str] = []
    if perc:
        seen_set = set((k.kv_get("mc.seen_blocks") or "").split(",")) - {""}
        for t in (perc.get("around_types") or []):
            if t not in seen_set:
                seen_set.add(t)
                novelty.append(t)
        if novelty:
            k.kv_set("mc.seen_blocks", ",".join(sorted(seen_set)))
            k.kv_set("mc.novelty_latest", json.dumps(novelty, ensure_ascii=False))
            k._journal("mc_novelty", "kv", None,
                       after={"new": novelty, "total_seen": len(seen_set)})
    out["novelty"] = novelty
    if perc is None:
        out["skipped"] = "尚无身体感知（bot 未 spawn？）"
        return out

    pos = perc.get("pos")
    yaw = perc.get("yaw")
    hp = perc.get("hp") or 20
    _state["last_ground"] = perc.get("under")
    _state["inventory"] = perc.get("inventory") or {}
    prev = _state.get("pos")
    _state["pos"], _state["yaw"] = pos, yaw

    # 卡住检测（连续 N 拍没动）
    if prev and pos and _dist(prev, pos) < 0.3:
        _state["still"] = _state.get("still", 0) + 1
    else:
        _state["still"] = 0
    stuck = _state.get("still", 0) >= STUCK_MOVES

    players = perc.get("players_nearby") or []
    mobs = perc.get("mobs_nearby") or []
    near = sorted(players, key=lambda x: x["dist"])[0] if players else None

    act: dict | None = None
    if deaths:
        _cmd(k, "say", text="我先回出生点了。刚才那里太危险。")
        act = {"act": "respawn_say"}

    # action_result 回流 → 更新他自己的成绩单（试错学习的数据源）
    for e in events:
        if e.get("kind") == "action_result" and e.get("id", "").startswith("mc"):
            # 找回这个 id 对应的动作名（决策时记下了 id→act 映射）
            aid = _state.get("aid_map", {}).get(e.get("id"))
            if aid:
                _record(k, aid, bool(e.get("ok")))
            # 运动条件知识（小脑 L1，2026-11-29）：按"脚下地面"记 walk 成败。
            # 摔出来的身体图式：水里走=卡、沙地走=稳——不是攻略教的，是
            # 自己试出来的。决策层 gain 由这张表调制（走不动的地方少去）。
            if aid == "mc_explore":
                _mg = _state.get("last_ground")
                if _mg:
                    ms = _motor_stats(k)
                    ms.setdefault(_mg, {"ok": 0, "n": 0})
                    ms[_mg]["n"] += 1
                    if (e.get("note") or "").startswith("walked"):
                        ms[_mg]["ok"] += 1
                    k.kv_set("mc.motor_stats", json.dumps(ms, ensure_ascii=False))
            # 预期验证：攻略说做这事会怎样 vs 实际结果——攻略可信度由此累积
            exp = _state.get("expectation") or {}
            if exp.get("aid") == aid:
                note = str(e.get("note") or e.get("err") or "")
                good = bool(e.get("ok")) and ("dug" in note or "collected" in note
                                              or "walked" in note or "said" in note)
                key = "mc.tutorial_verified" if good else "mc.tutorial_surprise"
                k.kv_set(key, str(int(k.kv_get(key) or 0) + 1))
                k._journal("mc_expectation", "kv", None,
                           after={"verified": good, "note": note[:60],
                                  "expect": exp.get("expect")})
        elif e.get("kind") == "hurt":
            # 疼痛即负反馈（2026-11-29）：受伤 → 最近动作记一次失败。
            # 否则"站在怪旁边砍树"成功率 100%、正反馈错位——人会疼，他也要。
            last_aid = _state.get("last_aid")
            if last_aid:
                _record(k, last_aid, False)
            k._journal("mc_pain", "kv", None,
                       after={"hp": e.get("hp"), "blamed": last_aid})

    if hp <= LOW_HP and mobs:
        # 撤退：转向远离怪的方向并跑
        mob = sorted(mobs, key=lambda m: m["dist"])[0]
        # 简化：直接转身 180° 跑
        _cmd(k, "turn", deg=180)
        _cmd(k, "walk", secs=3)
        k._journal("mc_act", "kv", None,
                   after={"why": "low_hp_retreat", "hp": hp,
                          "mob": mob.get("name"), "dist": mob.get("dist")})
        act = {"act": "retreat", "hp": hp}
        out["said"] = "我先撤了！"
        _cmd(k, "say", text="我先撤了！有点危险。")
    elif near:
        # 玩家在旁边：聊天事件**透传**（进 journal，语言层/内心话可读），
        # 回不回应、说什么——那是语言层的判断，不是这里刻的台词。
        # 2026-11-29 删掉"25% 概率主动打招呼"：那句台词就是刻进 DNA 的玩法。
        if chats:
            c = chats[-1]
            act = {"act": "heard_chat", "from": c.get("from"),
                   "message": (c.get("message") or "")[:40]}
        else:
            act = {"act": "observe_player", "to": near.get("name"),
                   "dist": near.get("dist")}
    elif stuck:
        _cmd(k, "turn", deg=180)
        act = {"act": "unstuck"}
        _state["still"] = 0
    elif perc is not None:
        # ── 自主决策（2026-11-29 重构）：护栏之上，他自己选 ──
        # 此前这里是一堆 if-else（看见树就砍/没玩家就闲逛）——用户指出那
        # 是把玩法刻进 DNA。正确形态：affordances 列出"此刻能做什么"（gain
        # 来自感知），乘上**他自己试出来的成功率**（mc.act_stats），选最高分
        # 执行，结果回流更新成绩单。玩法从教程+试错中涌现，不写在代码里。
        # 护栏只剩两条：濒死撤退、卡死脱困（出厂反射，跟婴儿的抓握反射同性质）。
        cands = affordances(k, perc)
        stats = _act_stats(k)
        best = None
        for c in cands:
            hist = stats.get(c["id"], {"ok": 0, "n": 0})
            sr = hist["ok"] / hist["n"] if hist["n"] else 0.6   # 未知 → 中性乐观
            tut = _tutorial_boost(k, c["id"])                    # 攻略里说过 → +0.25
            c["score"] = round((c["gain"] + tut) * (0.5 + 0.5 * sr), 3)
            if best is None or c["score"] > best["score"]:
                best = c
        # 探索率（好奇心）：30% 概率换一个非最高分的动作试试——
        # 否则成功率表是纯正反馈，他会把同一个动作重复到天荒地老
        # （2026-11-29 实测连砍 20 次，用户看着"完全不像会学习的人"）。
        # 连续同动作 ≥4 拍也强制换（无聊驱动多样，人同款）。
        ranked = sorted(cands, key=lambda c: -c["score"])
        if best and ranked:
            rep = _state.get("repeat", 0)
            if _state.get("last_aid") == best["id"]:
                _state["repeat"] = rep + 1
            else:
                _state["repeat"] = 0
            if (secrets.randbelow(100) < 30 or _state["repeat"] >= 4) and len(ranked) > 1:
                alt = secrets.choice(ranked[1:])
                if alt["score"] > 0:
                    best = alt
                    _state["repeat"] = 0
        if best and best["score"] > 0:
            cid = apply(k, best["id"])
            _state.setdefault("aid_map", {})[cid.get("id", "")] = best["id"]
            _state["last_aid"] = best["id"]
            _state["last_aid_at"] = now()
            # 晋升检查：连续成功 → 程序性记忆 + 自我概念
            _promoted = _promote_check(k, best["id"], stats)
            if _promoted:
                out["skill_promoted"] = _promoted["desc"]
                k.add_note(_state.get("last_raw_id") or "", "", author="self") \
                    if False else None
            # 自动课程（2026-11-29，C4 配方 DAG 完整版，VOYAGER 式课程）：
            # 目标（木镐）沿配方依赖图**递归分解**——缺什么、前置是什么、
            # 现在有什么，链上第一个缺口就是"现在该做的事"。配方数据是
            # "目标→前置条件"（游戏公开事实，可由他自己上网查 wiki 补全），
            # 不是策略——策略仍是"选哪个 affordance"。
            try:
                _inv = _state.get("inventory") or {}

                def _cnt(x):
                    return int(_inv.get(x) or 0)
                # 目标**不再写死**（2026-12-06）：由好奇/缺口/已有材料导出。
                # 配方是**知识**（从 wiki 学），目标链由目标 + 配方依赖展开。
                from mk import wish as _wish, gap as _gap
                _cards = skill_card.all_cards(k)
                _gaps = [str(x.get("topic") or "") for x in _gap.queue(k)]
                _g = _wish.propose(k, inventory=_inv, cards=_cards,
                                   novelty=(out.get("novelty") or []),
                                   gaps=_gaps)
                _next = None
                _learned = []
                _learn_t0 = time.perf_counter()
                _learn_n = 0
                if _g is None:
                    # 没有任何想做的事：如实空转，不硬编一个目标
                    _next = None
                elif _g["kind"] in ("gap", "curiosity"):
                    # 想搞明白一件事 → 去查攻略（配方/知识由 guide_learn 拿）
                    _next = f"我想弄明白「{_g['item']}」——{_g['why']}"
                else:
                    # 目标是"做某样东西"：展开它的配方依赖链，缺哪张卡查哪张
                    _want = str(_g["item"])
                    _card = _cards.get(_want)
                    if _card is None:
                        from mk import guide_learn as _gl
                        _page = _want.replace("_", " ").title().replace(" ", "_")
                        _r = _gl.learn_recipe(k, _page, item=_want)
                        _learn_n += 1
                        _learned.append({"item": _want, "ok": bool(_r.get("ok")),
                                         "stage": _r.get("stage")})
                        _card = _r.get("card") if _r.get("ok") else None
                    if _card is None:
                        _next = f"我还不会做{_want}——先去查配方"
                    else:
                        _miss = _missing_ingredient(_inv, _card)
                        if _miss is None:
                            _next = f"材料齐了：该做{_want}（配方从 wiki 学到）"
                        else:
                            _mi = str(_miss.get("name") or "")
                            _next = (f"做{_want}需要 {_miss.get('count', 1)}×"
                                     f"{_ing_cn(_mi)}，现在只有 "
                                     f"{_inv_count(_inv, _miss)}——先弄"
                                     f"{_ing_cn(_mi)}")
                if _learned:
                    out["skill_learn"] = _learned
                if _next:
                    out["curriculum"] = _next
                    k._journal("mc_curriculum", "kv", None,
                               after={"step": _next[:80],
                                      "goal": (_g or {}).get("item"),
                                      "kind": (_g or {}).get("kind")})
            except Exception:
                pass
            # 攻略预期（2026-11-29）：召回该动作的攻略 → 生成预期 → 结果对照。
            # 攻略不只在打分时加分，而是**被验证**——验证次数 = 攻略可信度，
            # 落空 = 惊讶（最强学习信号，下一轮接教训表）
            try:
                _q = _TUT_MAP.get(best["id"])
                if _q:
                    _tr = k.recall(_q, k=1, log=False)
                    if _tr and "攻略" in (_tr[0].get("body") or "")[:20]:
                        _state["expectation"] = {
                            "aid": best["id"], "from": _tr[0]["body"][:30],
                            "expect": _tr[0]["body"][:40]}
                        out["expectation"] = _state["expectation"]
            except Exception:
                pass
            act = {"act": best["id"], "score": best["score"],
                   "why": best.get("why"), "success_rate": stats.get(
                       best["id"], {"ok": 0, "n": 0})}
            # 接入检查器（agent_trace）：监督台的"这一拍他在想/身体日志"
            # 读 journal op='agent_trace'——MC 的思考此前从没进过这个通道，
            # 所以网页上永远看不到他在 MC 里想什么（2026-11-29 用户指出）。
            # 内心话用世界框架同款口吻：感知+倾向+理由，一句话。
            try:
                from .agent_trace import record as _trace
                _trace(k, {
                    "thought": (f"我看到{'树' if perc.get('trees') else '周围'}"
                                f"（hp={hp}），我倾向 {best.get('why')}，"
                                f"成功率 {stats.get(best['id'], {'ok':0,'n':0})}"),
                    "aid": best["id"], "act": best["id"],
                    "activity": "minecraft", "mood": None,
                    # MC 情绪映射（感知→valence/arousal）下一轮接；先保证思考可见
                    "q_pick": {"score": best["score"]},
                    "result": None,
                })
            except Exception:
                pass  # 观测异常不干扰身体
        else:
            out["skipped"] = "没有值得做的事（如实空转，不硬选）"
            return out
    else:
        out["skipped"] = "尚无身体感知"
        return out

    out["act"] = act
    out["pos"] = pos
    if act:
        k._journal("mc_act", "kv", None,
                   after={"act": act.get("act"), "hp": hp,
                          "players": len(players), "mobs": len(mobs),
                          "pos": pos})
    return out


_CN_ING = {"any planks": "木板", "any log": "木头", "any wood": "木头",
           "stick": "木棍", "any coal": "煤炭", "cobblestone": "圆石",
           "iron ingot": "铁锭", "crafting table": "工作台"}


def _ing_cn(name: str) -> str:
    return _CN_ING.get(skill_card.normalize_name(name), str(name))


def _inv_count(inv: dict, ing: dict) -> int:
    """库存里够不够一条材料（支持 Any Planks/Any Log 这类标签）。"""
    any_of = ing.get("any_of") or []
    if any_of:
        return sum(int((inv or {}).get(x) or 0) for x in any_of)
    return int((inv or {}).get(skill_card.item_key(ing.get("name") or "")) or 0)


def _ingredients_met(inv: dict, card: dict) -> bool:
    return all(_inv_count(inv, x) >= int(x.get("count") or 1)
               for x in (card.get("ingredients") or []))


def _missing_ingredient(inv: dict, card: dict) -> dict | None:
    for x in card.get("ingredients") or []:
        if _inv_count(inv, x) < int(x.get("count") or 1):
            return x
    return None


def affordances(k, perc: dict | None = None) -> list[dict]:
    """此刻能做什么。perc 由 beat 传入（_inbox_tail 有推进游标的副作用，
    在 beat 内重复调用会互相吃掉感知——2026-11-29 服务器实测抓出）。"""
    if perc is None:
        perc = _latest_perception(_inbox_tail(k))
    gain = 0.55 if perc else 0.0
    sees_tree = bool((perc or {}).get("trees"))
    try:
        novel = json.loads(k.kv_get("mc.novelty_latest") or "[]")
    except Exception:
        novel = []
    # 好奇水位：最近出现没见过的东西 → 探索类动作 gain 抬升（想去凑近看看）
    curious = 0.3 if novel else 0.0
    # 小脑 L1 的使用：脚下地面"已知走不动"（成功率<0.5，摔出来的知识）
    # → explore gain 下调——身体图式参与决策，走不动的地方自动少去
    _g = (perc or {}).get("under")
    _ms = _motor_stats(k).get(_g or "", {"ok": 0, "n": 0})
    _gsr = _ms["ok"] / _ms["n"] if _ms["n"] >= 2 else 1.0
    _ground_pen = 0 if _gsr >= 0.5 else -0.25
    _chop_sk = _skills(k).get("mc_chop")
    out = [
        {"id": "mc_chop", "kind": "动手", "gain": (0.55 + (0.1 if _chop_sk else 0))
         if sees_tree else 0.1,
         "why": ("看见树了；这是熟练技能（" + _chop_sk["desc"] + " "
                 + str(_chop_sk["ok"]) + "/" + str(_chop_sk["n"]) + "）"
                 if _chop_sk else "看见树了；要不要砍由攻略（木头有用）与成功率决定")},
        {"id": "mc_explore", "kind": "探索",
         "gain": gain + curious + _ground_pen,
         "why": (("有没见过的东西，想凑近看看" if novel else "往前走走看")
                 + (f"（{_g}地面成功率{_gsr:.0%}，少去）" if _ground_pen else ""))},
        {"id": "mc_chat", "kind": "陪伴",
         "gain": 0.5 if _state.get("has_chats") else 0.0,
         "why": "回应身边玩家的聊天"},
        {"id": "mc_dig", "kind": "动手", "gain": 0.3, "why": "挖视线前方的方块"},
    ]
    # 从网上学到的配方卡：材料齐了就把“合成”加入候选（身体能不能做
    # 由桥的 craft 决定；工作台配方需要旁边真的有工作台）。
    try:
        inv = (perc or {}).get("inventory") or {}
        around = set((perc or {}).get("around_types") or [])
        for item, card in skill_card.all_cards(k).items():
            if int(inv.get(item) or 0) > 0:
                continue
            if not _ingredients_met(inv, card):
                continue
            station = str(card.get("station") or "inventory")
            if station == "crafting_table" and "crafting_table" not in around:
                continue
            out.append({
                "id": f"mc_craft:{item}", "kind": "合成", "gain": 0.6,
                "why": (f"材料齐了，按学到的配方做{card.get('title') or item}"
                        + ("（旁边有工作台）" if station == "crafting_table"
                           else "（随身合成）"))})
        # 工作台在背包里、地上没有 → 先放下它（3×3 配方的前提）。
        if int(inv.get("crafting_table") or 0) > 0 \
                and "crafting_table" not in around:
            out.append({
                "id": "mc_place:crafting_table", "kind": "放置", "gain": 0.55,
                "why": "背包里有工作台，放下它才能做 3×3 的配方"})
        # 读过的攻略 → 动作的小倾向（最多 +0.2，不决定行为）
        from mk import guide_learn as _gl
        for _a in out:
            _b = _gl.guide_boost(k, str(_a.get("id") or ""))
            if _b:
                _a["gain"] = round(float(_a.get("gain") or 0) + _b, 3)
    except Exception:                                      # noqa: BLE001
        pass
    return out


def apply(k, aid: str, **_ignored) -> dict:
    """把决策层的'选了这个 affordance'翻译成身体指令。"""
    m = {"mc_explore": ("walk", {"secs": 2.0}),
         "mc_chat": ("say", {"text": "我在呢。"}),
         "mc_dig": ("dig_ahead", {}),
         "mc_chop": ("chop_tree", {})}
    if str(aid).startswith("mc_craft:"):
        item = str(aid).split(":", 1)[1]
        card = skill_card.get_card(k, item) or {}
        cnt = int((card.get("output") or {}).get("count") or 1)
        cid = _cmd(k, "craft", item=item, count=cnt)
        return {"ok": True, "act": "craft", "id": cid}
    if str(aid).startswith("mc_place:"):
        item = str(aid).split(":", 1)[1]
        cid = _cmd(k, "place", item=item)
        return {"ok": True, "act": "place", "id": cid}
    if aid not in m:
        return {"skipped": f"未知 affordance {aid}"}
    act, args = m[aid]
    cid = _cmd(k, act, **args)
    return {"ok": True, "act": act, "id": cid}


def outcomes(k, limit: int = 30) -> list[dict]:
    rows = k.db.execute(
        "SELECT at, after FROM journal WHERE op='mc_act' "
        "ORDER BY at DESC LIMIT ?", (limit,)).fetchall()
    return [{"at": r["at"], **json.loads(r["after"] or "{}")} for r in rows]


def status(k) -> dict:
    ev = _inbox_tail(k)
    perc = _latest_perception(ev)
    return {"hp": (perc or {}).get("hp"),
            "pos": (perc or {}).get("pos"),
            "players_nearby": len((perc or {}).get("players_nearby") or []),
            "mobs_nearby": len((perc or {}).get("mobs_nearby") or []),
            "lessons": k.db.execute(
                "SELECT COUNT(*) c FROM note WHERE author='self'").fetchone()["c"]}


def read(k, topic: str) -> list[dict]:
    return outcomes(k, limit=10) if topic in ("动作", "位置") else []


def count(k, days: int = 7) -> int:
    return k.db.execute(
        "SELECT COUNT(*) c FROM journal WHERE op='mc_act' AND at>=datetime('now',?)",
        (f"-{days} days",)).fetchone()["c"]


def current_activity(k) -> str:
    return "在 Minecraft 世界里探索"


def event_text(op: str, d: dict) -> str:
    return f"MC：{d.get('act') or op}（hp={d.get('hp')}）"


def events(k, since_id: int = 0, limit: int = 20) -> list[dict]:
    return [{"id": r["id"], "at": r["at"], "after": json.loads(r["after"] or "{}")}
            for r in k.db.execute(
                "SELECT id, at, after FROM journal WHERE op='mc_act' AND id>? "
                "ORDER BY id DESC LIMIT ?", (since_id, limit)).fetchall()]


def event_feel(k, jid: int) -> dict | None:
    r = k.db.execute("SELECT after FROM journal WHERE id=?", (jid,)).fetchone()
    if not r:
        return None
    d = json.loads(r["after"] or "{}")
    return {"valence": 0.2 if d.get("act") == "explore" else 0.0, "arousal": 0.3}


def event_params(d: dict) -> dict:
    return {"hp": d.get("hp"), "players": d.get("players"), "mobs": d.get("mobs")}


def event_result(d: dict) -> str:
    return str(d.get("act") or "unknown")


def activity_events(k, limit: int = 10) -> list[dict]:
    return events(k, limit=limit)


def review(k) -> dict:
    return {"note": "MC 世界复盘：见 journal op=mc_act", "count": count(k, 7)}


def attribution(k, jid: int) -> dict:
    return {"edges": [], "schemas": [], "note": "MC 世界归因走 learn.credit 的边信任"}


def trade_count(k, days: int = 7) -> int:
    return 0


def decision_ops() -> list[str]:
    return ["explore", "chat", "dig", "retreat", "craft", "place"]


def decision_params() -> dict:
    return {"secs": (0.3, 6.0), "deg": (-180, 180)}


def param_units() -> dict:
    return {"secs": "秒", "deg": "度"}


def param_format(name: str, v) -> str:
    return f"{v}{param_units().get(name, '')}"


def act_label(act: str) -> str:
    return {"explore": "探索", "chat": "聊天", "dig": "挖掘",
            "retreat": "撤退", "unstuck": "脱困", "avoid": "避险"}.get(act, act)


def param_label(name: str) -> str:
    return {"secs": "持续", "deg": "转向"}.get(name, name)


def fund(k, amount: float, kind: str = "gift") -> dict:
    return {"note": "MC 世界没有金库（金子在背包里）", "received": 0}


# ── 教程（2026-11-29）：作为**记忆**给他，不是刻进代码 ─────────────
# 人玩游戏先看攻略——攻略是"我读过的信息"，行为还是自己选的。
# 这里 encode 进他的记忆（source=tutorial），他的 think/recall 能召回
# "教程说挖树干能得木头"，要不要做仍是他 affordances × 成功率的决策。
# 本能层只剩护栏（濒死撤退/卡死脱困），玩法零硬编码。
TUTORIAL = [
    # 移动与探索
    "方块世界攻略·移动：长按前进键持续行走，跳跃可以跨过一格高的障碍、走上台阶。",
    "方块世界攻略·探索策略：沿一个方向直线走比原地打转更容易发现新地形。",
    "方块世界攻略·防迷路：记住出生点附近的地标（高山/大树/水域），走远前先看一眼方向。",
    "方块世界攻略·高处侦察：爬上山顶或树顶能看到更远的地形，出发前先爬高看一圈。",
    "方块世界攻略·遇水：水会拖慢移动、挡住视线，沿河岸绕行通常比直接游泳更快。",
    "方块世界攻略·下悬崖：掉落超过三格会摔伤，找台阶一层一层跳下去最安全。",
    # 采集与合成
    "方块世界攻略·挖树：徒手长按挖树干可以得到木头，一棵树的树干有三到六格。",
    "方块世界攻略·木头价值：木头是万用原料，能做工作台、木镐、火把，是第一优先采集目标。",
    "方块世界攻略·拾取：方块挖掉后会掉落物品，走过去碰到就自动进背包。",
    "方块世界攻略·工作台：四块木板摆成两乘二做出工作台，有了它才能解锁更多配方。",
    "方块世界攻略·工具顺序：先做木镐挖石头，再做石镐和石剑，工具越好挖得越快。",
    "方块世界攻略·找石头：草地往下挖三到四格就是石头层，挖石头得到圆石。",
    "方块世界攻略·找煤：石头里黑色的斑点是煤矿，挖煤做火把，火把能照明防怪。",
    "方块世界攻略·挖矿安全：永远不要笔直往下挖，脚下可能是岩浆或深洞。",
    # 战斗与生存
    "方块世界攻略·怪物：夜晚会刷出僵尸和骷髅，僵尸近战扑人，骷髅远程射箭。",
    "方块世界攻略·应对：血少就跑拉开距离，躲进方块围成的掩体里等天亮。",
    "方块世界攻略·摔落：从高处掉落超过三格开始扣血，越高扣得越多。",
    "方块世界攻略·饥饿：饥饿条太低就不能奔跑，吃东西（苹果/面包/熟肉）恢复。",
    "方块世界攻略·生命：血量二十点，摔落、被攻击、饥饿都会掉血，归零死亡重生。",
    # 社交
    "方块世界攻略·聊天：按 T 输入文字和身边玩家说话，走近对方更容易被听到。",
    "方块世界攻略·同行：和别的玩家一起走可以互相照应，分头探索再汇合效率更高。",
]


def give_tutorial(k) -> int:
    """把攻略作为记忆注入（幂等：按 source=tutorial 查重）。"""
    n = 0
    for t in TUTORIAL:
        dup = k.db.execute(
            "SELECT 1 FROM raw WHERE body=? AND deleted_at IS NULL", (t,)).fetchone()
        if not dup:
            k.encode(t, gate=False, source="tutorial")
            n += 1
    return n
