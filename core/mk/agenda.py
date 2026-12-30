"""议程（自主性 P0）—— 决定「想哪一件」，而不是「想不想」。

张力只回答"现在该不该想"，回答不了"想哪一件"。没有议程时，空闲会把三种模式
平均跑一遍：那是日程表，不是注意力。

候选五类，全部查表现算，零新状态：
  prediction  未结预测：越近到期、越没把握，越该想
  conflict    两件互相打架的事都点了头
  intent      答应过还没做的事（逾期越久越该想）
  schema      反例占比高 / 置信低的图式（该重新抽象）
  error       最近判错的预测（同类反复错）

gain = 影响 × 不确定度。**成本不在这里算** —— 由 budget.plan_depth 单独负责，
本模块不扣费（扣费只在真正开想的那一刻，见 idle.think）。

同一 target 24 小时内想过就不再提：不然一整天都在绕同一件事（反刍的工程版）。
"""
from __future__ import annotations

import json
from datetime import timedelta

from .util import _dt, clamp as _clamp, now


def curiosity_gap(conf: float) -> float:
    """信息缺口倒 U（Loewenstein 1994；Kang 2009 "learning 的烛芯"）：
    半知半解处峰值（conf=0.5 → 1.0），全知/全不知为零。Kang 的 fMRI 证据：
    好奇评分与尾状核（奖赏预期区）激活相关——好奇在神经层面**就是**奖赏
    预期，所以它有权进 gain 公式。"""
    c = max(0.0, min(1.0, float(conf)))
    return round(4.0 * c * (1.0 - c), 3)


def _want_for(k, item: dict) -> tuple[float, str]:
    """want 键查找（批 1 敏化的消费端）：prediction/schema 项查 target 的 id，
    整串 target 兜底再试一次。找不到 → 0.0。上限 0.6（= WANT_CAP）。

    D-9（2026-11-26）：另接 affect 的 want 轴（此前 _mood_update 的 dw 无人消费，
    want 恒 0）。两路取大，affect 折半且封顶 0.6——线索敏化仍优先，
    但整体情绪够渴时也能抬高同一项。返回 (值, 来源)。
    """
    ids: list[str] = []
    tgt = item.get("target") or ""
    if tgt.startswith(("prediction:", "schema:")):
        ids.append(tgt.split(":", 1)[1])
    ids.append(tgt)
    best = 0.0
    for i in ids:
        try:
            v = float(k.kv_get(f"want:{i}") or 0.0)
        except (TypeError, ValueError):
            v = 0.0
        best = max(best, v)
    kv_want = min(0.6, max(0.0, best))
    try:
        aw = min(0.6, 0.5 * float(k.mood().get("want", 0.0)))
    except Exception:
        aw = 0.0
    if aw > kv_want:
        return round(aw, 4), "affect"
    if kv_want > 0:
        return round(kv_want, 4), "kv"
    return 0.0, "none"


def _recent(k, target: str, hours: int = 24) -> bool:
    cutoff = (_dt(now()) - timedelta(hours=hours)).isoformat(timespec="seconds")
    row = k.db.execute(
        "SELECT 1 FROM idle_run WHERE target=? AND at>=? LIMIT 1",
        (target, cutoff)).fetchone()
    return bool(row)


def items(k, limit: int = 20) -> list[dict]:
    """按期望增益排序的「该想什么」。已被想过（24h 内）的不再出现。"""
    out: list[dict] = []
    t = now()
    # episteme 统一 gain 公式（2026-11-29 转正，agenda.episteme 已删）。
    epi_on = True

    # 0) 到期承诺：身份性的硬理由，优先级最高（先兑现答应过的事）
    try:
        from . import promise as promise_mod
        for r in promise_mod.due(k)[:3]:
            item = promise_mod.agenda_item(k, r)
            if item:
                out.append(item)
    except Exception:
        pass

    # 1) 未结预测
    for r in k.db.execute(
            "SELECT id,claim,horizon,confidence FROM prediction "
            "WHERE status='open' ORDER BY horizon LIMIT 10"):
        try:
            left = (_dt(r["horizon"]) - _dt(t)).total_seconds() / 86400.0
        except (TypeError, ValueError):
            left = 7.0
        urgency = _clamp(1.0 - max(0.0, left) / 7.0)
        conf = float(r["confidence"] or 0.5)
        if epi_on:
            # 统一 gain 公式（批 1；Loewenstein 1994 / Kang 2009 信息缺口倒 U）：
            # episteme 定价条目——半知半解处缺口峰值。"想不想"和"想什么"
            # 从此共用一张竞技场（期望自由能的工程近似）。
            epi = curiosity_gap(conf)
            gain = 0.5 * epi + 0.3 * urgency + 0.2 * (1.0 - conf)
            out.append({"kind": "prediction", "target": f"prediction:{r['id']}",
                        "gain": round(gain, 3), "impact": round(urgency, 3),
                        "uncertainty": round(1.0 - conf, 3), "episteme": epi,
                        "why": f"「{r['claim'][:24]}」{max(0, round(left))} 天后见分晓"})
        else:
            gain = 0.6 * urgency + 0.4 * (1.0 - conf)
            out.append({"kind": "prediction", "target": f"prediction:{r['id']}",
                        "gain": round(gain, 3), "impact": round(urgency, 3),
                        "uncertainty": round(1.0 - conf, 3),
                        "why": f"「{r['claim'][:24]}」{max(0, round(left))} 天后见分晓"})

    # 2) 冲突：两句都点了头，不能同时成立
    try:
        conf = k.conflicts(limit=20)
    except Exception:
        conf = []
    if conf:
        first = conf[0]
        key = "conflict:" + ":".join(str(x) for x in
                                     (first if isinstance(first, (list, tuple))
                                      else [first]))[:40]
        if epi_on:
            # 冲突 = 现成的信息缺口：两个都信的答案打架。similarity 越高越
            # "意外地矛盾"，缺口越大（0.4+0.6·sim；sim≥min_sim≈0.8 → epi≥0.88）。
            sim = float(first.get("similarity", 0.8)) if isinstance(first, dict) else 0.8
            epi = _clamp(0.4 + 0.6 * sim)
            gain = 0.5 * epi + 0.3 * 0.7 + 0.2 * 0.8
            out.append({"kind": "conflict", "target": key,
                        "gain": round(gain, 3), "impact": 0.7,
                        "uncertainty": 0.8, "episteme": epi,
                        "why": f"{len(conf)} 对判断互相打架"})
        else:
            out.append({"kind": "conflict", "target": key,
                        "gain": round(0.55 + 0.1 * min(2, len(conf) - 1), 3),
                        "impact": 0.7, "uncertainty": 0.8,
                        "why": f"{len(conf)} 对判断互相打架"})

    # 3) 逾期/未结目标
    for r in k.db.execute(
            "SELECT id,what,due_at FROM intent "
            "WHERE done_at IS NULL AND cancelled_at IS NULL AND due_at IS NOT NULL "
            "ORDER BY due_at LIMIT 5"):
        try:
            late = (_dt(t) - _dt(r["due_at"])).total_seconds() / 86400.0
        except (TypeError, ValueError):
            late = 0.0
        if late < 0:
            continue
        out.append({"kind": "intent", "target": f"intent:{r['id']}",
                    "gain": round(0.45 + 0.1 * min(3, late), 3),
                    "impact": _clamp(late / 7.0), "uncertainty": 0.5,
                    "why": f"「{r['what'][:24]}」已逾期 {round(late)} 天"})

    # 4) 该重抽的图式：反例多 / 置信低
    for r in k.db.execute(
            "SELECT id,scope_key,support,counter,confidence FROM schema_node "
            "ORDER BY confidence LIMIT 5"):
        s, c = int(r["support"] or 0), int(r["counter"] or 0)
        ratio = c / max(1, s + c)
        cf = float(r["confidence"] or 0)
        if epi_on:
            # episteme = 反例占比：重构可消解的矛盾量（"该重新抽象"的理由）。
            epi = _clamp(ratio)
            gain = 0.5 * epi + 0.3 * ratio + 0.2 * (1.0 - cf)
        else:
            gain = _clamp(0.5 * ratio + 0.5 * (1.0 - cf))
        if gain < 0.25:
            continue
        item = {"kind": "schema", "target": f"schema:{r['id']}",
                "gain": round(gain, 3), "impact": round(ratio, 3),
                "uncertainty": round(1.0 - cf, 3),
                "why": f"「{r['scope_key']}」反例 {c}/{s + c}、置信 {cf:.2f}"}
        if epi_on:
            item["episteme"] = round(_clamp(ratio), 3)
        out.append(item)

    # 4b) 新立的图式（证据少）：继续想/补证据——平淡语料上自主的启动项。
    #     只在高置信图式身上没有议程项（gain<0.25），冷启动时议程永远空
    #     （L5 验证代理 A："图式刚立 → 议程 0 → think 产出 0"）。开关 epi_on
    #     才生效：老行为（关闭态）逐位不变。
    if epi_on:
        for r in k.db.execute(
                "SELECT id, scope_key, support FROM schema_node "
                "WHERE support < 8 ORDER BY id DESC LIMIT 3"):
            out.append({"kind": "schema", "target": f"schema:{r['id']}",
                        "gain": 0.32, "impact": 0.3, "uncertainty": 0.7,
                        "episteme": 0.5,
                        "why": f"「{(r['scope_key'] or '')[:24]}」刚立起来"
                               f"（{r['support']} 条证据，还在积累），值得再想"})

    # 5) 最近判错的类目：同类反复错
    cutoff = (_dt(t) - timedelta(days=30)).isoformat(timespec="seconds")
    for r in k.db.execute(
            "SELECT coalesce(nullif(category,''),'(未分类)') cat, count(*) n "
            "FROM prediction WHERE status='miss' AND settled_at>=? "
            "GROUP BY cat HAVING n >= 2 ORDER BY n DESC LIMIT 3", (cutoff,)):
        out.append({"kind": "error", "target": f"error:{r['cat']}",
                    "gain": round(0.4 + 0.1 * min(3, int(r["n"])), 3),
                    "impact": 0.6, "uncertainty": 0.7,
                    "why": f"「{r['cat']}」类已判错 {r['n']} 次"})

    # 6) 内生驱力（批 3）：从学习进展生成议程——五类候选全靠**存量异常**
    #    （冲突/判错/逾期），平淡语料上算不出"值得想的事"（自主 5-6 分的根因）；
    #    drive 是唯一能从"学习进展"里长出议程项的来源。与五类同表竞争 top1：
    #    两个注意力来源打架才是自主（不设第二个排行榜）。
    # 内生驱力（2026-11-29 转正，drive.on 已删）：唯一从"学习进展"里
    # 长出议程项的来源——与五类同表竞争，两个注意力来源打架才是自主。
    if True:
        try:
            from . import drive as _drive_mod
            d = _drive_mod.drive(k)
        except Exception:
            d = {}
        if d.get("drive", 0) > 0.15:
            focus = d.get("focus") or "open_predictions"
            why = (f"「{d['focus']}」域学习进度 {d['lp']:+.2f}、"
                   f"缺口 {d['info_gap']:.2f}——继续练或出题"
                   if d.get("focus") else
                   f"未结预测缺口 {d['info_gap']:.0%}——先出题再等待")
            out.append({"kind": "drive", "target": f"drive:{focus}",
                        "gain": round(min(1.0, d["drive"]), 3), "impact": 0.6,
                        "uncertainty": 0.5, "why": why})

    # 7) 游戏卡点（2026-11-30）：近 24h 同一游戏失败 ≥2 次。
    #    事实来自 journal op='game_result'；失败多/胜率低 → 信息缺口大。
    #    这条让"他在游戏里卡住"进入议程，由既有 idle.think → intent 闭环
    #    变成"弄明白卡在哪"，不是写死"必须玩游戏"。
    try:
        cutoff_g = (_dt(t) - timedelta(hours=24)).isoformat(timespec="seconds")
        stat: dict[str, dict] = {}
        for r in k.db.execute(
                "SELECT after FROM journal WHERE op='game_result' AND at>=?",
                (cutoff_g,)):
            try:
                d = json.loads(r["after"] or "{}")
            except (TypeError, ValueError):
                continue
            gid = str(d.get("game") or "").strip()
            if not gid:
                continue
            # 胜负三态（2026-12-07 P0②）：won=None 表示这个世界没有胜负
            # 概念（跑完一局而已），不计入失败——否则每局跑完都被当成
            # "又输一次"，议程就会立「卡在哪一步」的假卡点目标。
            if d.get("won") is None:
                continue
            s = stat.setdefault(gid, {"w": 0, "f": 0})
            s["w" if d.get("won") else "f"] += 1
        for gid, s in stat.items():
            n = int(s["f"])
            if n < 2:
                continue
            rate = s["w"] / max(1, s["w"] + n)
            gain = min(1.0, 0.35 + 0.1 * min(3, n) + 0.2 * (1.0 - rate))
            out.append({"kind": "game", "target": f"game:{gid}",
                        "gain": round(gain, 3),
                        "impact": round(min(1.0, n / 5.0), 3),
                        "uncertainty": round(1.0 - rate, 3),
                        "why": f"「{gid}」近 24 小时 {n} 负、胜率 {rate:.0%}"
                               f"——卡在哪一步？"})
    except Exception:
        pass

    # G-Want 乘数（批 1；Berridge）：want 是状态不是分数——乘数放大既有动机，
    # 不是再加一条证据。"忍不住"在数学上就是乘子突破了其他项的预算制衡。
    # 封顶 ×1.6（WANT_CAP=0.6），防乘数失控。
    # 2026-11-29 转正（want.on 已删）。
    if True:
        for x in out:
            wv, src = _want_for(k, x)
            if wv > 0:
                x["want"] = wv
                x["want_src"] = src
                x["gain"] = round(min(2.0, x["gain"] * (1.0 + wv)), 3)
                k._journal("want_use", "kv", x["target"],
                           after={"want": wv, "want_src": src})

    fresh = [x for x in out if not _recent(k, x["target"])]
    fresh.sort(key=lambda x: (-x["gain"], x["kind"], x["target"]))
    return fresh[:limit]


def top(k) -> dict | None:
    got = items(k, limit=1)
    return got[0] if got else None
