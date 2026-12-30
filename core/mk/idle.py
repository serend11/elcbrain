"""
空闲三模式（阶段 8）+ 议程驱动（自主性 P0）。

三种走神方式，每种都有止损：

  diverge     发散：结构像、表面不像的记忆 → 候选（recombine / divergent）
  consolidate 整理：衰减/归档/去重/建边/摘要
  ruminate    反刍：对同一个簇反复想 —— **同簇 ≤3 次硬止损**

为什么反刍要单列：它不是"更深入地想"，是"卡住"。人卡住时会一直想同一件事；
系统的对应物必须有上限，否则空闲时间全被一个念头吃掉。

自主性的关键改动（v23）：`run()` 是无脑跑三种模式（日程表），
`think()` 才是注意力 —— 从议程里挑**一件**最该想的，只为它花预算。
tick 默认仍走 run()（向后兼容）；`idle.agenda=1` 时走 think()。

每一次运行都落 idle_run（mode/cluster/target/seconds/produced/stop_reason）——
没有账本，"想了一整晚"和"想了两分钟"无法区分，也无法去重。
"""
from __future__ import annotations

import json
import random
import time
from datetime import timedelta

from .util import _dt, now

MODES = ("diverge", "consolidate", "ruminate")
RUMINATE_MAX = 3          # 同簇硬止损（对接方案：同簇 ≤3 次）

# 说话冲动（批 2 · B4 L3）：四因子权重，和为 1。粗糙是有意的——
# 没有标注数据之前，细调就是假精度（同 salience.W 的取舍）。
W_SPEAK = {"tension": 0.35, "unfinished": 0.25, "surprise": 0.20, "silence": 0.20}
# 冲动过这个分数才留痕（不是"真的开口"：开口入口在 voice/initiative，
# 这里只产生"想说"的信号，供主循环读取）。
SPEAK_WANT_LOG = 0.5
# 沉默因子中性值：没有"他上次说话"的记录时，不猜"很久没说了"，
# 也不猜"刚说过"——按 0.5 计（缺失不等于极端）。
SILENCE_NEUTRAL = 0.5
SPEAK_DRIVE_ERR = "speak_drive_err"

# 议程种类 → 用哪种想法处理。这是手写的路线图，不是学出来的（等有数据再谈）。
_KIND_MODE = {"prediction": "ruminate", "intent": "ruminate",
              "conflict": "consolidate", "schema": "diverge", "error": "diverge",
              "game": "diverge"}


def _log(k, mode: str, cluster: str | None, seconds: float,
         produced: int, stop_reason: str, target: str | None = None) -> int:
    cur = k.db.execute(
        "INSERT INTO idle_run(at,mode,cluster,target,seconds,produced,accepted,stop_reason) "
        "VALUES(?,?,?,?,?,?,0,?)",
        (now(), mode, cluster, target, round(seconds, 3), produced, stop_reason))
    k._journal("idle", "idle_run", cur.lastrowid,
               after={"mode": mode, "cluster": cluster, "target": target,
                      "produced": produced, "stop": stop_reason[:60]})
    return cur.lastrowid


def ruminate(k, cluster: str, *, max_runs: int = RUMINATE_MAX,
             target: str | None = None) -> dict:
    """对同一个簇想一次。超过 max_runs 次 → 硬止损（写日志，换簇）。

    2026-11-26（方案 9.3）：`concept:<id>` 簇不再是空转计数器——
    跑概念反刍四步（反例回收/补关系/因果测试/重算置信），produced 记真实产出。
    其它簇（prediction/schema）保持原行为：想一次、落账、硬止损。
    """
    cluster = (cluster or "").strip() or "(未命名)"
    t0 = time.time()
    cutoff = (_dt(now()) - timedelta(days=1)).isoformat(timespec="seconds")
    used = k.db.execute(
        "SELECT count(*) FROM idle_run WHERE mode='ruminate' AND cluster=? "
        "AND at >= ?", (cluster, cutoff)).fetchone()[0]
    if used >= max_runs:
        # impasse（批 2；Ohlsson RCT）：僵局是表征重构的前提——卡住的时刻
        # 不再被当垃圾丢掉，留键给 divergent 的松弛算子认领（fixed 解冻/降层）。
        k.kv_set(f"impasse:{cluster}", now())
        rid = _log(k, "ruminate", cluster, time.time() - t0, 0,
                   f"同簇已想 {used} 次 ≥{max_runs}，硬止损 → 换簇", target)
        return {"run": rid, "cluster": cluster, "stopped": True,
                "stop_reason": f"同簇已想 {used} 次 ≥{max_runs}，硬止损"}

    produced, steps = 0, {}
    if cluster.startswith("concept:"):
        try:
            from . import concept as _concept
            rr = _concept.ruminate(k, cluster.split(":", 1)[1])
            produced = int(rr.get("produced") or 0)
            steps = rr.get("steps") or {}
        except Exception as e:                      # noqa: BLE001
            steps = {"error": str(e)[:60]}
    stop = (f"四步：成员+{steps.get('members_added', 0)}，"
            f"反例+{steps.get('counter_added', 0)}，"
            f"关系 {steps.get('rels', 0)}，产出 {produced}"
            if cluster.startswith("concept:") else "正常一次")
    rid = _log(k, "ruminate", cluster, time.time() - t0, produced, stop, target)
    return {"run": rid, "cluster": cluster, "stopped": False,
            "used": used + 1, "stop_reason": stop,
            "produced": produced, "steps": steps}


def _pick_cluster(k) -> str | None:
    """反刍对象：未结预测分类 / 最没把握的概念 / 张力主因。

    概念排在预测之后：预测有时限（更急），概念是"长期没想明白"的沉淀。
    """
    row = k.db.execute(
        "SELECT category FROM prediction WHERE status='open' "
        "ORDER BY horizon LIMIT 1").fetchone()
    if row and row["category"]:
        return f"prediction:{row['category']}"
    try:
        from . import concept as _concept
        if _concept.enabled(k):
            row = k.db.execute(
                "SELECT id FROM concept WHERE world_id=? "
                "ORDER BY confidence ASC, support_n DESC LIMIT 1",
                (_concept._wid(k),)).fetchone()
            if row:
                return f"concept:{row['id']}"
    except Exception:
        pass
    # 语言构式（cxn:…）是带 {0}/{1} 占位符的骨架，不是可以"想透"的话题；
    # 直接拿来当议题会生成 "把「cxn:{0}：{1}这个在{2}。」想透" 这种
    # 未格式化的意图，并且会反复重写（线上 notebook 每 4 分钟一条）。
    row = k.db.execute(
        "SELECT scope_key FROM schema_node "
        "WHERE scope_key NOT LIKE 'cxn:%' AND scope_key NOT LIKE '%{%' "
        "ORDER BY confidence DESC LIMIT 1").fetchone()
    return f"schema:{row['scope_key']}" if row else None


def _one(k, mode: str, target: str | None = None,
         cluster: str | None = None, breadth: int | None = None) -> dict:
    """跑一种模式，落一条账。run() 和 think() 共用这一段。"""
    from . import recombine
    t0 = time.time()
    if mode == "diverge":
        if (k.kv_get("diverge.mode") or "pair") == "generate":
            from . import divergent
            # schema 类议程（"把图式想透/补证据"）走探索模式 roam=True：
            # 检验门对"新句子"打分恒 0 → 不过 roam 永远 kept=0
            # （L5 验证实测：图式已立、agenda 有项，think 仍 produced=0）。
            r = divergent.generate(k, breadth_level=breadth,
                                   roam=str(target or "").startswith("schema:"))
            # 批 2 降层重构：反例多的 impasse schema 不该换词，该换表征
            # （abstraction.split=把错误表征拆开重抽；失败静默——重构是尝试不是义务）
            for rs in (r.get("restructure") or []):
                try:
                    from . import abstraction
                    abstraction.split(k, rs["scope"])
                except Exception:
                    pass
        else:
            r = recombine.generate(k)
        produced = len(r.get("created") or [])
        stop = r.get("skipped") or "候选已生成"
        rid = _log(k, mode, cluster, time.time() - t0, produced, str(stop), target)
        return {"mode": mode, "run": rid, "produced": produced, "stop": stop}
    if mode == "consolidate":
        st = k.consolidate()
        produced = int(st.get("digests") or 0)
        rid = _log(k, mode, cluster, time.time() - t0, produced,
                   f"edges={st.get('edges')} dedupe={st.get('deduped')}", target)
        return {"mode": mode, "run": rid, "produced": produced}
    # ruminate
    cluster = cluster or _pick_cluster(k)
    if not cluster:
        rid = _log(k, mode, None, time.time() - t0, 0,
                   "没有可反刍的对象（无未结预测/无 schema）", target)
        return {"mode": mode, "run": rid, "produced": 0,
                "stop": "没有可反刍的对象"}
    r = ruminate(k, cluster, target=target)
    return {"mode": mode, "run": r["run"], "produced": 0,
            "cluster": cluster, "stop": r["stop_reason"]}


def run(k, minutes: int = 10, modes: tuple[str, ...] = MODES) -> dict:
    """无脑跑一遍（日程表）。保留给兼容/手动触发；注意力走 think()。"""
    out = [_one(k, mode) for mode in modes]
    return {"minutes": minutes, "modes": out,
            "runs": k.db.execute("SELECT count(*) FROM idle_run").fetchone()[0]}


def think(k, *, charge: bool | None = None, fatigue: float | None = None) -> dict:
    """只为议程里最该想的那一件花预算。没有该想的就什么都不做（闭嘴也是能力）。

    charge=None 时看 `budget.auto`（2026-11-29 起无条件：预算纪律是设计核心）。
    fatigue=None（G4 默认）从身体状态读入（body.state，Borbély 双过程）；
    显式传值则用显式值（测试/手动覆盖，身体不接管）。
    （课程优先的 curriculum 练习已随 curriculum.on 删除（2026-11-29 清点）：
     从未开启、无测试钉；exam.py 保留给 drive/cli 使用。）
    """
    from . import agenda, budget, policy
    # 说话冲动（批 2 · B4 L3）：开关关时**完全不动**（不计算、不写账）。
    # 开关开时每拍算一次"现在有多想说话"——只留信号，不真的开口。
    sw = None
    if str(k.kv_get("speak.drive") or "0") == "1":
        sw = _speak_drive_tick(k)
    if fatigue is None:
        from . import body
        fatigue = body.state(k)["fatigue"]
    # Phase C2：每拍闲思同步推进一次无编译内部思维步（Thought S-表达式流）
    try:
        from . import thought as _thought
        _thought.think_step(k)
    except Exception:                                      # noqa: BLE001
        pass
    a = agenda.top(k)
    if not a:
        # 漫游通道（批 2；Sio & Ormerod 2009 孵化效应的低负荷填充任务等价物）：
        # 没议程时以 30% 概率拿随机记忆当种子自由联想。"没人问也在想"的那条
        # 通道——DMN 自由采样 vs ECN 定向检索的分野（研讨 A 文档第三节）。
        # produced 记 0：漫游是做梦不是产出，不许污染 p_change 校准。
        # 漫游（2026-11-29 转正，wander.on 已删）：30% 概率就是它的形态——
        # DMN 自由采样的低负荷填充，不是配置。
        if random.random() < 0.3:
            row = k.db.execute(
                "SELECT id, body FROM raw WHERE deleted_at IS NULL "
                "AND body NOT LIKE '刚才走神%' "
                "ORDER BY random() LIMIT 1").fetchone()
            if row:
                from . import divergent
                r = divergent.generate(k, roam=True,
                                       seed=abs(hash(row["id"])) % (2 ** 31))
                # 联想结果可能为空（还没立图式）——那就退回种子本身，
                # 至少让"他在走神"这件事看得见。
                created = r.get("created") or []
                text = (created[0].get("claim") if created else row["body"]) or ""
                rid = _log(k, "diverge", "wander", 0.0, 0,
                           f"漫游 seed={row['id'][:8]}（produced=0 不污染校准）")
                # 每 3 次留 1 条痕迹：只写审计 journal，绝不再写回 raw（防止走神套娃回声室）。
                try:
                    n_w = int(k.kv_get("wander.n") or 0) + 1
                except (TypeError, ValueError):
                    n_w = 1
                k.kv_set("wander.n", str(n_w))
                if n_w % 3 == 1 and text:
                    try:
                        k._journal("idle_wander", "raw", row["id"],
                                   after={"seed": row["id"], "text": text[:40]})
                    except Exception:
                        pass
                return {"mode": "wander", "run": rid, "produced": 0,
                        "wander": {"seed": row["id"], "text": text[:40]},
                        "stop": str(r.get("skipped") or "漫游候选已生成")}
        rid = _log(k, "quiet", None, 0.0, 0, "议程空：没有值得想的（或 24h 内都想过了）")
        return {"skipped": "议程空", "run": rid}

    # 预算纪律（2026-11-29 转正，budget.auto 已删）：想法要花钱无条件；
    # 显式传 charge 仍可覆盖（测试/手动）。
    auto = True if charge is None else bool(charge)
    # impulse lane（批 3）：want≥0.6 的项插队——跳过预算余量检查（仍 charge
    # 记账，透支在 journal 上看得见），容量 1 / 冷却 2h / STN 刹车不豁免
    # （辩论轮定案：绕过规划走"独立小车道"，不突破总预算上限）。
    impulse = False
    # 冲动车道（2026-11-29 转正，impulse.on 已删）：want≥0.6 的插队条件
    # 本来就是状态量。
    if a.get("want", 0) >= 0.6:
        try:
            n_conf = len(k.conflicts(limit=20))
        except Exception:
            n_conf = 0
        lane = k.kv_get("impulse.lane")
        try:
            lane = json.loads(lane) if lane else {}
        except ValueError:
            lane = {}
        lane_age = 1e9
        if lane.get("at"):
            try:
                lane_age = (_dt(now()) - _dt(lane["at"])).total_seconds()
            except (TypeError, ValueError):
                lane_age = 1e9
        if n_conf < 5 and lane_age >= 7200:
            k.kv_set("impulse.lane", json.dumps(
                {"target": a["target"], "at": now()}))
            k._journal("impulse_lane", "kv", None,
                       after={"target": a["target"], "want": a.get("want")})
            impulse = True
    # 策略臂无条件（2026-11-29 转正，policy.on 已删）：「怎么想」本身也由
    # 臂选择学出来（bandit over think modes）。
    arm = policy.choose(k)
    if arm:
        # 策略学习接管"想多深"：深度来自被选中的臂，而不是手写的 plan_depth。
        cost = round(budget.STEP_COST * int(arm["depth"]), 3)
        d = {"depth": int(arm["depth"]), "cost": cost,
             "allowed": budget.budget(k)["remaining"] >= cost,
             "why": f"策略臂「{arm['arm']}」"}
    else:
        # M5（任务书）：W 有近期置信时，uncertainty 用 1−confidence；
        # 开关 predictor.budget 默认关（§8），关着时逐位等于原逻辑。
        _u = a.get("uncertainty", 0.5)
        try:
            if str(k.kv_get("predictor.budget") or "0") == "1":
                from . import predictor as _pred
                _c = _pred.last_confidence()
                if _c is not None:
                    _u = max(0.0, min(1.0, 1.0 - float(_c)))
        except Exception:
            pass
        d = budget.plan_depth(k, _u, a.get("impact", 0.5),
                              fatigue=fatigue)
    if auto:
        paid = budget.charge(k, "think", d["cost"])
        if not paid["ok"] and not impulse:
            rid = _log(k, "quiet", None, 0.0, 0,
                       f"预算不足：{paid['reason']}", a["target"])
            if arm:
                policy.record(k, arm["arm"], rid)      # 想不起也算这个臂的一次
            return {"skipped": paid["reason"], "run": rid, "agenda": a}
        if not paid["ok"] and impulse:
            # 冲动透支：预算拒绝但车道放行——账面留痕（透支要在下次还）。
            k._journal("impulse_overdraft", "kv", None,
                       after={"target": a["target"], "reason": paid["reason"][:60]})

    # 点亮时刻 = NE 释放（批 1；Sridharan 2008：突显网络先动 → 蓝斑）。
    # "被选中想"本身有生理后果：下游 encode_floor_mod / 检索偏置自动受益。
    # 预算不足的路径在上面已提前 return——不白放。
    # 点亮时刻无条件（2026-11-29 转正，salience.urge 已删）：
    # 被选中想本身有生理后果（Sridharan 2008：突显网络先动 → 蓝斑）。
    if True:
        try:
            k.mod_release("NE", 0.2, reason="salience_light_up",
                          extra={"lit_target": a["target"]})
        except Exception:
            pass
    mode = _KIND_MODE.get(a["kind"], "consolidate")
    # S1/S2 分床（批 1；Kahneman 2011 + Sio & Ormerod 2009 孵化效应）：
    # 疲劳时深想（ruminate/consolidate）降级为浅联想——低负荷弥散态恰是
    # 孵化的最优条件，困着硬想反而两头空。
    # S1/S2 分床无条件（2026-11-29 转正，idle.s1s2 已删）：
    # 疲劳>0.65 的降级条件本来就是身体状态量（Kahneman 2011）。
    if fatigue > 0.65 \
            and mode in ("ruminate", "consolidate"):
        mode = "diverge"
    res = _one(k, mode, target=a["target"],
               cluster=a["target"] if mode == "ruminate" else None,
               breadth=arm.get("breadth") if arm else None)
    if arm:
        policy.record(k, arm["arm"], res.get("run"))
        res["arm"] = arm["arm"]
    res.update({"agenda": a, "depth": d["depth"],
                "cost": d["cost"] if auto else 0.0, "impulse": impulse})
    # F3（评测 D 修正）：意图挂在**议程项**上，不挂在 produced 上——
    # ruminate 模式的 produced 恒为 0，挂在它上面 = 真实语料上意图永不产出。
    # 议程项本身就是"张力说值得想"的证据；去重由 _ensure_intent 负责。
    if a:
        _ensure_intent(k, a)
    if sw is not None:
        res["speak_want"] = sw
    return res


def _ensure_intent(k, a: dict) -> int | None:
    """F3 意图生成（路线 2026-11-24）：真想出了东西 → 登记成 intent。

    为什么在 think 里而不是 EV 里：意图必须背书一次真实产出（produced>0），
    否则是空想。去重：同一 what 的未结意图只有一条。
    voice/initiative 本来就会提醒到期的 intent——闭环到此自动接通。
    批 3：drive 项的意图是**自我实验**，不是复述——focus 域最旧的未结
    预测取材（检验它），没有就给该域出题。
    """
    what = (a.get("why") or a.get("target") or "").strip()
    if not what:
        return None
    # 意图类议程项不再生成"弄明白这条意图"——否则 what 套娃
    # （L5 验证实测："弄明白 「弄明白 「弄明白 …"，自我引用无限嵌套）。
    if a.get("kind") == "intent":
        return None
    if a.get("kind") == "drive":
        row = k.db.execute(
            "SELECT claim FROM prediction WHERE status='open' "
            "ORDER BY created_at LIMIT 1").fetchone()
        what = (f"检验：{row['claim'][:60]}" if row
                else f"给 {a.get('target', '')[:30]} 出一道可证伪的考题")
    elif a.get("kind") == "schema":
        # 图式项：问"把这条想透/补证据"，不照抄 why（why 是带数字的解释句，
        # 直接拼出"弄明白 「…」刚立起来（7 条证据…"这种不像人话的意图）
        scope = ""
        try:
            tid = str(a.get("target") or "").split(":", 1)[-1]
            row = k.db.execute("SELECT scope_key FROM schema_node WHERE id=?",
                               (tid,)).fetchone()
            scope = (row["scope_key"] if row else "") or ""
        except Exception:
            scope = ""
        # 占位符骨架（{0}/{1}）不是成品文本：宁可这条不生成，也不写半成品。
        if "{" in scope:
            return None
        what = (f"把「{scope[:30]}」想透、补上证据" if scope
                else f"把「{what[:40]}」想透")
    else:
        what = f"弄明白 {what}"[:80]
    # 去重按**前缀**而非全文（2026-12-07 P0①）：what 里嵌着动态数字
    # （「近 24 小时 2251 负」），按全文去重等于每天新建一条，线上 12-07
    # 已堆积 17 条 level=0 kind='check'。同一议程线（前 12 字相同）只留一条。
    dup = k.db.execute(
        "SELECT 1 FROM intent WHERE done_at IS NULL AND cancelled_at IS NULL "
        "AND substr(what,1,12)=?", (what[:12],)).fetchone()
    if dup:
        return None
    # L5 验证代理 A 抓到：不写 due_at → initiative 的到期查询永远查不到
    # （"自动 intent 永不开口"）。意图是"现在就想去弄明白"，due 即当下。
    # 2026-12-07 P0①：显式写 level=0/kind='check'（schema 默认值本来就是它，
    # 但写出来才不用猜；'check' 是"待核查的议程项"，不是可结算目标）。
    cur = k.db.execute(
        "INSERT INTO intent(what,on_topic,due_at,created_at,level,kind) "
        "VALUES(?,?,?,?,0,'check')",
        (what, (a.get("target") or "")[:60], now(), now()))
    k._journal("self_intent", "intent", cur.lastrowid, after={"what": what})
    return cur.lastrowid


def _last_spoke_hours(k) -> tuple[float | None, str]:
    """最近一次**他说话**距今多少小时；返回 (hours|None, 来源说明)。

    锚只认现成的账，不新造状态：
      1) journal 里的 voice 操作（voice_count/order/monitor/basis、
         persona_speak）——这些只在真的生成过一次回复后落账，UTC 一致；
      2) kv `chat.log` 里 who=="他" 的条目（chat_server._chat_append 写）。
    两条都没有 → (None, "无记录")，调用方按中性 0.5 计，绝不编一个数。
    """
    cands: list = []
    try:
        row = k.db.execute(
            "SELECT max(at) t FROM journal WHERE op IN "
            "('voice_count','voice_order','voice_monitor','voice_basis',"
            "'persona_speak')").fetchone()
        if row and row["t"]:
            cands.append((_dt(row["t"]), "journal voice 操作"))
    except Exception as e:                              # noqa: BLE001
        k._journal(SPEAK_DRIVE_ERR, "kv", None,
                   after={"factor": "silence", "where": "journal",
                          "err": str(e)[:80]})
    try:
        log = json.loads(k.kv_get("chat.log") or "[]")
        for e in (log if isinstance(log, list) else []):
            if str(e.get("who")) == "他" and e.get("at"):
                d = _dt(str(e["at"]))
                if d:
                    cands.append((d, "chat.log"))
    except Exception as e:                              # noqa: BLE001
        k._journal(SPEAK_DRIVE_ERR, "kv", None,
                   after={"factor": "silence", "where": "chat.log",
                          "err": str(e)[:80]})
    cands = [(d, src) for d, src in cands if d is not None]
    if not cands:
        return None, "无记录"
    d, src = max(cands, key=lambda x: x[0])
    hours = (_dt(now()) - d).total_seconds() / 3600.0
    return max(0.0, hours), src


def speech_want(k) -> dict:
    """现在有多想说话：0..1 的驱动量 + 四因子明细（全来自账本/现算）。

    依据：
      · Bickhard 2001（互动本能）——说话不是"输出模块被调用"，而是一种
        社会 affordance 的互动本能；"想说"是系统对可互动对象的趋近量。
      · Levelt 1989（言语产出）——发声之前存在概念准备阶段的驱动量，
        不是先有句子再找理由开口。
    工程上刻意只产出**信号**：真正的开口入口在 voice/initiative，idle
    不碰它（避免夜班自己对外说话）。

    四因子（权重见 W_SPEAK，和为 1）：
      tension    |valence| 与 arousal（情绪张力）        0.35
      unfinished goal.py 的未结目标数（取不到按 0.2 兜底） 0.25
      surprise   预测误差（salience/predict 的现成读数）  0.20
      silence    距上次他说话的小时数（无记录按中性 0.5）  0.20
    返回 {"score": 0..1, "why": {因子: {"v","w","src"}}}
    """
    why: dict = {}
    # ── 1) 情绪张力：读 mood()，不写库、不改情绪 ──
    try:
        m = k.mood()
        v = max(0.0, min(1.0, 0.6 * abs(float(m["valence"]))
                          + 0.4 * float(m["arousal"])))
        why["tension"] = {"v": round(v, 4), "w": W_SPEAK["tension"],
                          "src": f"mood |v|={m['valence']} a={m['arousal']}"}
    except Exception as e:                              # noqa: BLE001
        k._journal(SPEAK_DRIVE_ERR, "kv", None,
                   after={"factor": "tension", "err": str(e)[:80]})
        why["tension"] = {"v": 0.0, "w": W_SPEAK["tension"],
                          "src": "mood 读取失败，按 0 计"}
    # ── 2) 未结目标：goal.py 现成 API（_active：未 done、未 cancelled）──
    try:
        from . import goal as _goal
        n = len(_goal._active(k))
        why["unfinished"] = {"v": round(min(1.0, n / 5.0), 4),
                             "w": W_SPEAK["unfinished"],
                             "src": f"goal.intent 未结 {n} 件（n/5 归一）"}
    except Exception as e:                              # noqa: BLE001
        k._journal(SPEAK_DRIVE_ERR, "kv", None,
                   after={"factor": "unfinished", "err": str(e)[:80]})
        why["unfinished"] = {"v": 0.2, "w": W_SPEAK["unfinished"],
                             "src": "goal 不可用，兜底 0.2"}
    # ── 3) 预测误差：salience 的现成归一（样本少按比例缩），取不到用 predict.stats ──
    surprise, src = 0.0, "无读数（按 0 计）"
    try:
        from . import salience as _sal
        c = _sal.components(k)
        settled = int(c["hit"]) + int(c["miss"])
        if settled:
            surprise = (int(c["miss"]) / settled) * min(1.0, settled / 10.0)
            src = f"salience miss={c['miss']}/{settled}（样本 {settled}/10 折算）"
        else:
            src = "salience 无已裁决预测"
    except Exception as e:                              # noqa: BLE001
        k._journal(SPEAK_DRIVE_ERR, "kv", None,
                   after={"factor": "surprise", "where": "salience",
                          "err": str(e)[:80]})
        try:
            from . import predict as _pred
            t = _pred.stats(k)["total"]
            settled = int(t["hit"]) + int(t["miss"])
            if settled:
                surprise = (int(t["miss"]) / settled) * min(1.0, settled / 10.0)
                src = f"predict.stats miss={t['miss']}/{settled}"
            else:
                src = "predict 无已裁决预测"
        except Exception as e2:                         # noqa: BLE001
            k._journal(SPEAK_DRIVE_ERR, "kv", None,
                       after={"factor": "surprise", "where": "predict",
                              "err": str(e2)[:80]})
    why["surprise"] = {"v": round(max(0.0, min(1.0, surprise)), 4),
                       "w": W_SPEAK["surprise"], "src": src}
    # ── 4) 沉默：距上次他说话的小时数；24h 归一封顶 ──
    try:
        hours, src = _last_spoke_hours(k)
        if hours is None:
            why["silence"] = {"v": SILENCE_NEUTRAL, "w": W_SPEAK["silence"],
                              "src": "无记录（中性 0.5）"}
        else:
            why["silence"] = {"v": round(min(1.0, hours / 24.0), 4),
                              "w": W_SPEAK["silence"],
                              "src": f"{src} 最近发声 {hours:.1f}h 前（/24 归一）"}
    except Exception as e:                              # noqa: BLE001
        k._journal(SPEAK_DRIVE_ERR, "kv", None,
                   after={"factor": "silence", "err": str(e)[:80]})
        why["silence"] = {"v": SILENCE_NEUTRAL, "w": W_SPEAK["silence"],
                          "src": "沉默读取失败，按中性 0.5 计"}
    score = sum(why[x]["w"] * why[x]["v"] for x in W_SPEAK)
    return {"score": round(max(0.0, min(1.0, score)), 4), "why": why}


def _speak_drive_tick(k) -> dict:
    """think 一拍里的说话冲动：算分，≥0.5 才落 journal（op=speak_want）。

    只写信号，不调 voice/chat——开口是 initiative 的事，不在 idle。
    异常一律留痕（speak_drive_err），不静默吞掉。
    """
    try:
        sw = speech_want(k)
    except Exception as e:                              # noqa: BLE001
        k._journal(SPEAK_DRIVE_ERR, "kv", None,
                   after={"where": "think", "err": str(e)[:120]})
        return {"score": None, "why": {}, "err": str(e)[:120]}
    if sw["score"] >= SPEAK_WANT_LOG:
        try:
            k._journal("speak_want", "kv", None,
                       after={"score": sw["score"], "why": sw["why"]})
        except Exception as e:                          # noqa: BLE001
            k._journal(SPEAK_DRIVE_ERR, "kv", None,
                       after={"where": "journal", "err": str(e)[:120]})
    return sw


def stats(k, days: int = 7) -> dict:
    cutoff = (_dt(now()) - timedelta(days=max(1, days))).isoformat(timespec="seconds")
    rows = [dict(r) for r in k.db.execute(
        "SELECT mode, count(*) n, sum(produced) prod, sum(accepted) acc "
        "FROM idle_run WHERE at >= ? GROUP BY mode", (cutoff,))]
    out = {"by_mode": {r["mode"]: {"runs": r["n"], "produced": r["prod"] or 0,
                                   "accepted": r["acc"] or 0} for r in rows},
           "runs": sum(r["n"] for r in rows)}
    # 说话冲动观测（批 2 · B4 L3）：沉默要能被看见，不能只靠"感觉最近没说话"。
    # 全部按 journal 现算，n=0 时给 None——不许编 0 冒充"测过了"。
    scores: list[float] = []
    for r in k.db.execute(
            "SELECT after FROM journal WHERE op='speak_want' AND at >= ?",
            (cutoff,)):
        try:
            v = json.loads(r["after"] or "{}").get("score")
            if v is not None:
                scores.append(float(v))
        except (ValueError, TypeError):
            continue
    out["speak_want_n"] = len(scores)
    out["speak_want_avg"] = (round(sum(scores) / len(scores), 4)
                             if scores else None)
    # 沉默占比粗估：分母优先用 resident_beat 拍数（真正的"在场时长"），
    # 没有常驻账就退到 chat.log 条数；两者都空 → None（无数据不编）。
    denom = 0
    try:
        denom = int(k.db.execute(
            "SELECT count(*) FROM journal WHERE op='resident_beat' AND at >= ?",
            (cutoff,)).fetchone()[0])
    except Exception as e:                              # noqa: BLE001
        k._journal(SPEAK_DRIVE_ERR, "kv", None,
                   after={"where": "stats.beat", "err": str(e)[:80]})
    if denom <= 0:
        try:
            log = json.loads(k.kv_get("chat.log") or "[]")
            for e in (log if isinstance(log, list) else []):
                d = _dt(str(e.get("at") or ""))
                if d and d.isoformat(timespec="seconds") >= cutoff:
                    denom += 1
        except Exception as e:                          # noqa: BLE001
            k._journal(SPEAK_DRIVE_ERR, "kv", None,
                       after={"where": "stats.chat", "err": str(e)[:80]})
    out["silence_share"] = (None if denom <= 0 else
                            round(max(0.0, min(1.0, 1.0 - len(scores) / denom)), 3))
    return out


def runs(k, limit: int = 20) -> list[dict]:
    return [dict(r) for r in k.db.execute(
        "SELECT * FROM idle_run ORDER BY id DESC LIMIT ?", (limit,))]


def _launch_task_train_async(k) -> dict:
    """Phase F4'：把耗时 20–35 分钟的夜班 ranker 重训拆到独立低优先级后台进程，
    避免阻塞 resident 心跳撞上 30 分钟看门狗红线。

    - 内存库（`:memory:`）或显式设 `MK_SYNC_TRAIN=1` → 保持同步调用（兼容全部单测）；
    - 磁盘库 → 检查已有 worker PID 是否存活（防重复拉起），未存活则以
      `start_new_session=True` 后台拉起，并写 kv `night.train.worker` 审计。
    """
    import os as _os
    import subprocess as _sp
    import sys as _sys

    db_path = str(getattr(k, "path", "") or "")
    if (not db_path or db_path == ":memory:"
            or _os.environ.get("MK_SYNC_TRAIN") == "1"
            or not _os.path.exists(db_path)):
        from .scheduler import Scheduler as _Sched
        return _Sched(k).task_train()

    # 检查是否已有活着的训练子进程（去重，防止并发抢锁）
    try:
        prev = json.loads(k.kv_get("night.train.worker") or "{}")
        pid = int(prev.get("pid") or 0)
        if pid > 0 and prev.get("status") == "running":
            try:
                _os.kill(pid, 0)
                return {"async": True, "skipped": "worker_already_running", "pid": pid}
            except OSError:
                pass
    except Exception:                                      # noqa: BLE001
        pass

    core_dir = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    worker_code = (
        "import json, os, sys; "
        f"sys.path.insert(0, {core_dir!r}); "
        "from mk.kernel import MiniKernel; "
        "from mk.scheduler import Scheduler; "
        "from mk.util import now; "
        "p = sys.argv[1]; "
        "k = MiniKernel(p); "
        "try:\n"
        "  try: os.nice(10)\n"
        "  except Exception: pass\n"
        "  r = Scheduler(k).task_train()\n"
        "  k.kv_set('night.train.worker', json.dumps({'pid': os.getpid(), 'status': 'done', 'at': now(), 'result': r}, ensure_ascii=False))\n"
        "except Exception as e:\n"
        "  k.kv_set('night.train.worker', json.dumps({'pid': os.getpid(), 'status': 'error', 'at': now(), 'err': f'{type(e).__name__}: {e}'[:120]}, ensure_ascii=False))\n"
        "finally:\n"
        "  k.close()\n"
    )
    proc = _sp.Popen(
        [_sys.executable, "-c", worker_code, db_path],
        stdout=_sp.DEVNULL,
        stderr=_sp.DEVNULL,
        start_new_session=True,
    )
    info = {"async": True, "status": "running", "pid": int(proc.pid), "started_at": now()}
    try:
        k.kv_set("night.train.worker", json.dumps(info, ensure_ascii=False))
    except Exception:                                      # noqa: BLE001
        pass
    return info


def _analogy_pass(k, *, max_targets: int = 2) -> dict:
    """夜班跨域迁移：把证据最多的世界的强因果边，按**世界无关类型**迁到数据最少的世界。

    产物是 `conf<=0.35` 的假设（进 reasoning.hypotheses 等干预检验），不是规则。
    只在"目标世界几乎没数据"时做，且最多迁两条——迁移是先验，不该刷屏。
    """
    from .world import load as _load
    from .worlds import REGISTRY
    from . import reasoning as _rsn

    # 用 sum(hits) 而不是边条数：一个世界通常只有两三条边，条数看不出证据量。
    counts = {r["world"]: int(r["n"] or 0) for r in k.db.execute(
        "SELECT world, sum(hits) n FROM journal_cause GROUP BY world")}
    info: dict[str, dict[str, str]] = {}
    for w in REGISTRY:
        try:
            fn = getattr(_load(w), "affordances", None)
            affs = fn(k) if callable(fn) else None
        except Exception:                                  # noqa: BLE001
            continue
        kinds = {str(a.get("id")): str(a.get("kind") or "")
                 for a in (affs or []) if a.get("id")}
        if kinds:
            info[w] = kinds
    if len(info) < 2:
        return {"skipped": "not_enough_worlds"}
    src = max(info, key=lambda w: counts.get(w, 0))
    if counts.get(src, 0) < 20:
        return {"skipped": "no_source"}

    proposed: list[dict] = []
    for tgt, tgt_kinds in info.items():
        if tgt == src or counts.get(tgt, 0) > 50:
            continue                       # 目标已有足够数据 → 不需要迁移
        merged = dict(info[src])           # 源边也要按源世界的类型解释
        merged.update(tgt_kinds)
        try:
            hyps = _rsn.propose_from_analogy(
                k, source_world=src, target_world=tgt,
                kind_of=lambda a, m=merged: m.get(a, ""),
                target_actions=list(tgt_kinds), limit=1)
        except Exception as e:                             # noqa: BLE001
            k._journal("analogy_error", "kv", None,
                       after={"target": tgt, "err": f"{type(e).__name__}: {e}"[:100]})
            continue
        for h in hyps:
            proposed.append({"target": tgt, "action": h.action,
                             "expected": str(h.expected), "conf": h.conf})
        if len(proposed) >= max_targets:
            break
    if proposed:
        k._journal("analogy_transfer", "kv", None,
                   after={"source": src, "hyps": proposed[:4]})
    return {"source": src, "proposed": proposed}


def escalate_corrections(k, *, threshold: int = 3, days: int = 7) -> dict:
    """夜班升级：同一动作被用户纠正 >=3 次 → 避让延长到 7 天 + 进思绪流等复盘。

    为什么不直接生成 `action→loss` 假设：一局只能给 win/lose，用整局输赢去检验
    "这一步不对"必然混淆（错的可能在别处）。所以这里只做两件**不会撒谎**的事：
    延长避让、写一条 QUESTION 让步骤级复盘去接。
    """
    from .util import sha16
    out = {"escalated": [], "checked": 0}
    try:
        rows = k.db.execute("SELECT k, v FROM kv WHERE k LIKE 'correction.count.%'").fetchall()
    except Exception:                                      # noqa: BLE001
        return out
    for r in rows:
        try:
            n = int(r["v"] or 0)
        except (TypeError, ValueError):
            n = 0
        out["checked"] += 1
        if n < int(threshold):
            continue
        key = f"action.veto.long.{r['k'].split('.')[-1]}"
        prev = k.kv_get(key)
        if prev:
            now_dt = _dt(now())
            ts = _dt(str(prev))
            if now_dt is not None and ts is not None and (
                    now_dt - ts).total_seconds() / 86400.0 < float(days):
                continue
        try:
            k.kv_set(key, now())
            from . import thought as _th
            t = _th.Thought(op="QUESTION",
                            args=("why_repeat_corrected", str(r["k"]),
                                  {"times": n}),
                            basis=(str(r["k"]),), conf=0.7)
            _th.push_stream(k, t)
            k._journal("correction_escalated", "kv", None,
                       after={"key": r["k"], "count": n, "long": key})
            out["escalated"].append({"key": r["k"], "count": n})
        except Exception:                                  # noqa: BLE001
            continue
    return out


def micro_consolidate(k, tick_n: int = 0, *, every_h: float = 2.0) -> dict:
    """微巩固：**不等天黑**（人必须睡，它不必）。

    夜班那套（重训 20~35 分钟）只能一夜一次；而"过期假设/重复失败/技能宏"这些
    便宜工件每两小时就能做一次。生产实测夜班 12-09→12-12 断了三天，那三天
    巩固全丢——把便宜的那部分从昼夜相位上解绑，就不会再被一次卡死带走。
    """
    from datetime import datetime, timezone
    now_ts = now()
    try:
        raw = str(k.kv_get("micro.at") or "")
        if raw:
            gap_h = (datetime.now(timezone.utc)
                     - datetime.fromisoformat(raw)).total_seconds() / 3600.0
            if gap_h < float(every_h):
                return {"skipped": "recent", "gap_h": round(gap_h, 2)}
    except Exception:                                      # noqa: BLE001
        pass
    out: dict = {"at": now_ts, "tick": int(tick_n)}
    try:
        from . import reasoning as _rsn
        out["hyp_expire"] = _rsn.expire_stale(k)
    except Exception as e:                                 # noqa: BLE001
        out["hyp_expire"] = {"error": str(e)[:60]}
    # M3：离线推演（用**上一拍候选**做一步反事实）+ 对账；不做深搜
    try:
        import json as _json3
        from . import reasoning as _rsn3
        from . import thought as _th3
        _raw_cands = _json3.loads(k.kv_get("mind.last_cands") or "[]")
        _valid_cands = [c for c in _raw_cands if isinstance(c, dict) and c.get("aid")]
        _cands = [c.get("aid") for c in _valid_cands]
        _w = next((str(c.get("world") or "") for c in _valid_cands if c.get("world")), "")
        if not _w:
            _w = str(k.kv_get("world.id") or "")
        out["simulate"] = _rsn3.simulate(k, _w, _cands[:3]) if _cands else {"sims": [], "unknown": []}
        out["sim_settle"] = _rsn3.settle_sims(k)
        out["recall_probe"] = _th3.recall_probe(k, _cands[:3]) if _cands else {}
    except Exception as e:                                 # noqa: BLE001
        out["simulate"] = {"error": str(e)[:60]}
    try:
        from . import reasoning as _rsn_rp
        out["repair_priors"] = _rsn_rp.repair_priors(k)
    except Exception as e:                                 # noqa: BLE001
        out["repair_priors"] = {"error": str(e)[:60]}
    try:
        from . import reasoning as _rsn_rc
        out["reconcile"] = _rsn_rc.reconcile(k)
    except Exception as e:                                 # noqa: BLE001
        out["reconcile"] = {"error": str(e)[:60]}
    try:
        out["corrections"] = escalate_corrections(k)
    except Exception as e:                                 # noqa: BLE001
        out["corrections"] = {"error": str(e)[:60]}
    try:
        from . import goal as _G
        out["review"] = _G.review_cancelled(k, hours=6, min_fails=3)
    except Exception as e:                                 # noqa: BLE001
        out["review"] = {"error": str(e)[:60]}
    # 技能宏：只对有真实轨迹的世界做，最多 3 个（这是"从做过的动作里抽手法"）
    try:
        from . import reasoning as _rsn2
        if hasattr(k, "flush"):
            k.flush()
        rows = k.db.execute("SELECT k FROM kv WHERE k LIKE 'game.traj.%' "
                            "ORDER BY length(v) DESC LIMIT 3").fetchall()
        got = []
        for r in rows:
            w = str(r["k"]).split("game.traj.", 1)[-1]
            ms = _rsn2.stitch_from_traj(k, w)
            got.extend([{"world": w, "mid": m.mid, "support": m.support} for m in ms])
        out["skills"] = got
    except Exception as e:                                 # noqa: BLE001
        out["skills"] = {"error": str(e)[:60]}
    try:
        k.kv_set("micro.at", now_ts)
        k._journal("micro_consolidate", "kv", None, after=out)
    except Exception:                                      # noqa: BLE001
        pass
    return out


def night_shift(k) -> dict:
    """夜班合同（合议第 7 项）：睡眠期做**有产出的**巩固，不是只跑维护。

    四件工件，每件都要留下可核查的产物（不是"跑过了"）：
      calib    Brier/ECE 校准表        → kv calib.table
      schema   图式归纳（有就更新）    → schema_node
      frame    构式挖掘                → schema_node(scope_key='frame:*')
      defeat   打败链裁决              → journal defeat_chain
    开关 idle.night 已转正（2026-11-29 清点，线上=1）：夜里开工无条件——
    夜班合同就是他每晚的睡眠巩固，不是可选项。
    返回每件的产出计数；任一件失败不拖垮其它（try 各自独立）。
    """
    out: dict = {"at": now()}
    # 闭环 2（2026-11-29）：睡前想想"今天我改了哪些看法"——自我修正的叙事。
    # 只读派生 + journal 留痕，失败不拖垮夜班其它工件。
    try:
        from . import self_model as _sm
        out["self_review"] = _sm.review_corrections(k, days=1)
    except Exception as e:
        out["self_review_error"] = f"{type(e).__name__}: {e}"[:120]
    # D4（2026-11-28）：账本夜间归档（开关 archive.journal.on 默认 0）。
    # 放在夜班最前：先搬冷战，后面的工件都写新行，链尾不受影响。
    try:
        from . import journal_archive as _ja
        out["journal_arc"] = _ja.archive_old(k)
    except Exception as e:                                  # noqa: BLE001
        out["journal_arc"] = {"error": str(e)[:80]}
    try:
        from . import calib
        out["calib"] = {x: calib.run(k).get(x) for x in ("n", "brier", "ece")}
    except Exception as e:                                  # noqa: BLE001
        out["calib"] = {"error": str(e)[:60]}
    try:
        from . import abstraction
        r = abstraction.register_candidates(k, days=3650, min_count=2)
        out["schema"] = r.get("registered")
    except Exception as e:                                  # noqa: BLE001
        out["schema"] = {"error": str(e)[:60]}
    try:
        from . import episode
        out["episode"] = episode.save_episode(k)     # 把今天讲成一段，落成记忆
    except Exception as e:                                  # noqa: BLE001
        out["episode"] = {"error": str(e)[:60]}
    try:
        from . import postmortem
        out["postmortem"] = postmortem.save_lesson(k)  # 最痛那一步写成教训
    except Exception as e:                                  # noqa: BLE001
        out["postmortem"] = {"error": str(e)[:60]}
    try:
        from . import frames_lang
        r = frames_lang.mine(k) or {}
        out["frame"] = r.get("frames")
    except Exception as e:                                  # noqa: BLE001
        out["frame"] = {"error": str(e)[:60]}
    try:
        from . import defeater
        out["defeat"] = defeater.resolve(k).get("resolved")
    except Exception as e:                                  # noqa: BLE001
        out["defeat"] = {"error": str(e)[:60]}
    # （goal_dyna 工件已随 goalspace.consolidate 删除：goal.V 无消费者，
    #   夜班 7 天 journal 全是 skip 留痕——2026-11-29 开关清点判定为死器官。）
    # 概念层（2026-11-26，方案 9.4）：夜里把新经历归纳成概念、结关系、
    # 跑因果扫描。三件都是"可重建层"，失败不拖垮其它工件。
    try:
        from . import concept as _concept
        out["concept"] = _concept.induce(k)
    except Exception as e:                                  # noqa: BLE001
        out["concept"] = {"error": str(e)[:60]}
    try:
        from . import concept as _concept
        out["concept_rel"] = _concept.relate(k)
    except Exception as e:                                  # noqa: BLE001
        out["concept_rel"] = {"error": str(e)[:60]}
    try:
        from . import cause as _cause
        out["cause_scan"] = _cause.scan(k)
    except Exception as e:                                  # noqa: BLE001
        out["cause_scan"] = {"error": str(e)[:60]}
    # journal 因果边（P1⑤，2026-12-11）：把散在 experience / decision_log /
    # goal_step / trading_result / dungeon_steps 里的「动作→结果」聚成一张
    # 统计因果图（lift/conf），供 think_trace 的「因果一步」算子查询。
    try:
        from . import cause_journal as _cj
        out["cause_journal"] = _cj.mine(k)
    except Exception as e:                                  # noqa: BLE001
        out["cause_journal"] = {"error": str(e)[:60]}
    # 阅读自举（2026-11-26）：夜里没人下指令，也自己翻开第一本书。
    # 幂等——库里有书句就跳过，不会每晚重复吞。
    try:
        from . import reading
        out["reading_seed"] = reading.ensure_seeded(k)
    except Exception as e:                                  # noqa: BLE001
        out["reading_seed"] = {"error": str(e)[:60]}
    # 偶然性发现（2026-11-26）：夜班统计"哪种活动系统性地决定资源变化"——
    # 身份由证据推导，不由代码写死。失败不拖垮其它工件。
    try:
        from . import discovery
        out["discovery"] = discovery.discover(k)
    except Exception as e:                                  # noqa: BLE001
        out["discovery"] = {"error": str(e)[:60]}
    # 夜间重组（2026-11-26）：另模块并行实现——缺了就降级，不影响夜班其它件。
    try:
        from . import consolidation
        out["night"] = consolidation.night_reorganize(k)
    except Exception as e:                                  # noqa: BLE001
        out["night"] = {"error": str(e)[:60]}
    # 策略结算（2026-12-08）：settle 早就写好，但唯一调用者是 cli 手动命令
    # 和从未跑过的 Scheduler → 生产 103 条 run 全未结算、17 条超 7 天。
    # 与 task_train 同路径：夜班是 resident 每拍真实走到的睡眠巩固。
    try:
        from . import policy as _policy
        out["policy"] = _policy.settle(k)
    except Exception as e:                                  # noqa: BLE001
        out["policy"] = {"error": str(e)[:60]}
    # 自传重写（2026-12-08）：self_chapter 停在 11-28，停更 10 天——
    # self_story.rebuild 同样只因 Scheduler 未部署而无人调用。
    try:
        from . import self_story as _story
        r = _story.rebuild(k)
        out["self_story"] = ({"skipped": r["skipped"]} if r.get("skipped")
                             else {"chapters": len(r.get("chapters") or []),
                                   "turning": len(r.get("turning") or [])})
    except Exception as e:                                  # noqa: BLE001
        out["self_story"] = {"error": str(e)[:60]}
    # 到期清扫（2026-12-08）：预测到期未裁决 → void（不判卷，但也不许静默挂着）；
    # 候选假设过 TTL → expired（烂在池子里比没有更糟）。
    try:
        from . import predict as _predict
        out["predict_expire"] = _predict.expire(k)
    except Exception as e:                                  # noqa: BLE001
        out["predict_expire"] = {"error": str(e)[:60]}
    try:
        from . import recombine as _rc
        out["hyp_expire"] = _rc.expire(k)
    except Exception as e:                                  # noqa: BLE001
        out["hyp_expire"] = {"error": str(e)[:60]}
    # 洞察结算（2026-12-08）：自省留下的"这条洞察 7 天内会被用到"要有人对账，
    # 否则 reflect.pending 永远挂着、prediction 表永远空。
    try:
        from . import recreation as _rec
        out["insights"] = _rec.settle_insights(k)
    except Exception as e:                                  # noqa: BLE001
        out["insights"] = {"error": str(e)[:60]}
    # 转移表一致性（2026-12-08）：wm_transition 是 experience 的投影，
    # 夜班抽查最近若干条经历是否都能在表里找到对应的 (s,a)→s'。
    # 只校验、不重建：全量 rebuild 会 DELETE 整表，不该在活库上顺手做。
    try:
        from . import transition as _tr
        v = _tr.verify(k, sample=300)
        v["cells"] = int((_tr.stats(k) or {}).get("cells") or 0)
        out["transition"] = v
    except Exception as e:                                  # noqa: BLE001
        out["transition"] = {"error": str(e)[:60]}
    # 排序器重训（2026-12-07）：库里攒够新记忆就重新练一次"该信哪一路召回"。
    # 为什么挂在夜班：生产三服务都没有跑 Scheduler 的 due()，task_train 在
    # 调度表里形同虚设（实测 last_run.train 从未写入、rank.n_at_train=None）。
    # 夜班是 resident 每拍真实走到的睡眠巩固，才是"活着在积累经验"的那条路。
    # 立场不变：复用 task_train 的门槛与"只进影子模式、永不自动上线"——
    # 练好权重、备好对照数据，开不开由人决定。
    # 顺序（2026-12-10）：全天最贵的一件（实测 20~35 分钟）**放在最后**。
    # 看门狗按「30 分钟无 beat」判卡死会重启进程；排最后，被杀最多丢重训，
    # 概念/策略/自传等便宜工件已经落库；夜班键已由 resident 先行落盘，不会重跑。
    # Phase C3：夜班关系压缩（Stitch）与高置信因果假设生成
    try:
        from . import reasoning as _rsn
        out["reasoning"] = _rsn.night_consolidate(k)
    except Exception as e:                                  # noqa: BLE001
        out["reasoning"] = {"error": str(e)[:60]}


    # 过期假设标 stale（不参与明天的干预选型，也不假装有结论）
    try:
        from . import reasoning as _rsn_exp
        out["hyp_expire"] = _rsn_exp.expire_stale(k)
    except Exception as e:                                  # noqa: BLE001
        out["hyp_expire"] = {"error": str(e)[:60]}
    # 夜班跨域迁移（结构同构 → 低置信假设，等明天干预检验）
    try:
        out["analogy"] = _analogy_pass(k)
    except Exception as e:                                  # noqa: BLE001
        out["analogy"] = {"error": str(e)[:60]}
    try:
        from . import goal as _G
        out["review"] = _G.review_cancelled(k)
    except Exception as e:                                  # noqa: BLE001
        out["review"] = {"error": str(e)[:60]}
    try:
        out["ranker"] = _launch_task_train_async(k)
    except Exception as e:                                  # noqa: BLE001
        out["ranker"] = {"error": str(e)[:60]}
    k._journal("night_shift", "kv", None, after=out)
    return out
