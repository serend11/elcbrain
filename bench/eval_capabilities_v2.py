"""第二轮能力验收（2026-11-25 晚）——固定顺序、每项留观察记录。

顺序：①思考（21 点）②自足性 ③学习 ④情绪 ⑤新句 ⑥各类人的能力 + "我"的概念
与第一轮（5×5 网格）的区别：换成**21 点**——信息不全（只看庄家明牌）、有风险（爆牌）、
有 streak（连赢连输），更接近人日常的决策，而不是空间导航。
运行：PYTHONPATH=core python3 bench/eval_capabilities_v2.py
输出：bench/external/results_capabilities_v2.json + docs/评测-能力-第二轮-2026-11-25.md
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                          # noqa: E402
from mk.scheduler import Scheduler                        # noqa: E402
from mk import (cards, voice, goal, recreation as rec,    # noqa: E402
                predict, homeostasis, frames_lang as FL, scene_frame as SF,
                self_story, self_model, langmodel, explain, modulators)

OUT: dict = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def fresh(name: str) -> MiniKernel:
    return MiniKernel(os.path.join(tempfile.mkdtemp(), f"{name}.db"))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def on_all(k) -> None:
    for key in ("autonomy.goal", "want.on", "salience.urge", "agenda.episteme",
                "idle.s1s2", "wander.on", "drive.on", "salience.ev",
                "budget.auto", "hypothesis.autoregister", "impulse.on",
                "diverge.mmr", "diverge.relax", "replay.sample",
                "scene.frame", "speech.compose", "homeo.on", "recreation.on"):
        k.kv_set(key, "1")
    k.kv_set("recreation.threshold", "0.05")


# ── ① 思考：21 点，记录推理与决策 ──────────────────────────────
def t_thinking():
    k = fresh("think")
    fixed = cards.baseline(k, 800, seed=11)
    rnd = cards.baseline(k, 800, seed=11, policy="random")
    r = cards.play(k, hands=800, seed=11)
    # 学到的策略表（人看得懂的"想法"）
    b = cards.Brain()
    # 从 trace 反推几个关键状态的实际 Q（用同一 seed 重跑一次并取 q）
    table = {}
    for t in (r.get("trace_tail") or []) + []:
        table[f"T{t['pv']}_vs_{t['up']}"] = {"q": t["q"], "chose": t["chose"]}
    # 重新训练一遍拿策略表（确定性同 seed）
    import random
    tr = cards.Table(11)
    br = cards.Brain(lr=0.15, eps=0.40, seed=11)
    for h in range(800):
        br.eps = max(0.03, 0.40 * (1 - h / 800))
        p, d = tr.deal()
        up = d[0]
        pv, soft = cards._value(p)
        dec = []
        while pv < 21:
            if pv < 12:
                tr.hit(p)
                pv, soft = cards._value(p)
                continue
            s_ = (pv, up, 0)
            a = br.act(s_)
            if a == 1:
                dec.append((s_, 1, s_, True))
                break
            tr.hit(p)
            pv2, _ = cards._value(p)
            dec.append((s_, 0, (pv2, up, 0), pv2 > 21))
            pv = pv2
            if pv > 21:
                break
        if pv <= 21:
            tr.dealer_play(d)
        out = tr.settle(p, d)
        if tr.bankroll < cards.BET:
            break
        ret = 1.0 if out == "win" else -1.0 if out == "lose" else 0.0
        for s_, a, s2_, done_ in reversed(dec):
            tgt = ret if done_ else (-0.02 + br.gamma * max(br._q(s2_, x) for x in (0, 1)))
            br.q[(s_, a)] = br._q(s_, a) + br.lr * (tgt - br._q(s_, a))
    for total, up in ((16, 10), (12, 6), (17, 10), (20, 10), (13, 2)):
        q = {a: round(br._q((total, up, 0), a), 2) for a in (0, 1)}
        table[f"{total}_vs_{up}"] = {"要": q[0], "停": q[1],
                                    "decided": "要" if q[0] > q[1] else "停"}
    # 让它自己记得这盘牌
    k.encode(f"今天我打了 {r['hands']} 手 21 点，胜率 {r['win_rate']:.0%}，"
             f"筹码从 1000 变成 {r['bankroll']:.0f}，最大回撤 {r['drawdown']:.0%}。",
             source="自述", gate=False, captured_at=now_iso())
    Scheduler(k).task_index()
    k.consolidate()
    k.rebuild_index()
    try:
        self_story.rebuild(k)
    except Exception:
        pass
    # 加几条"人格"语料（让 traits 有东西可抽）
    base = datetime.now(timezone.utc) - timedelta(days=2)
    for i, b_ in enumerate(["我每次输了都喜欢马上再来一手，不太服气。",
                            "输了以后又马上再下一手，根本停不下来。",
                            "又是这样：输了就马上再来一手。",
                            "和王强谈报价 288 万，等他反馈。",
                            "李雷问交付周期能不能压到六周。"]):
        k.encode(b_, source="日记", gate=False,
                 captured_at=(base + timedelta(hours=i * 6)).isoformat())
    k.consolidate()
    k.rebuild_index()
    try:
        self_model.update(k)
        self_story.rebuild(k)
    except Exception:
        pass
    ans = {q: voice.reply(k, q) for q in
           ("你是谁", "你刚才做了什么", "你是什么样的人", "李雷是谁",
            "你为什么这么走", "我一共打了多少手牌")}
    return {"hands": r["hands"], "win_rate": r["win_rate"],
            "bust_rate": r["bust_rate"], "bankroll": r["bankroll"],
            "drawdown": r["drawdown"], "tilt": r["tilt"],
            "fixed": fixed, "random": rnd,
            "trace_n": r["trace_n"], "trace_tail": r["trace_tail"],
            "policy_table": table,
            "self_answer": ans["你是谁"].get("reply"),
            "self_kind": ans["你是谁"].get("kind"),
            "self_basis": len(ans["你是谁"].get("basis") or []),
            "did_answer": ans["你刚才做了什么"].get("reply"),
            "did_kind": ans["你刚才做了什么"].get("kind"),
            "trait_answer": ans["你是什么样的人"].get("reply"),
            "trait_kind": ans["你是什么样的人"].get("kind"),
            "other_answer": ans["李雷是谁"].get("reply"),
            "why_answer": ans["你为什么这么走"].get("reply"),
            "why_kind": ans["你为什么这么走"].get("kind"),
            "count_answer": ans["我一共打了多少手牌"].get("reply"),
            "count_kind": ans["我一共打了多少手牌"].get("kind")}, k


# ── ② 自足性：40 拍，看它自己安排 ─────────────────────────────
def t_autonomy():
    k = fresh("auto")
    base = datetime(2026, 11, 24, 9, 0, tzinfo=timezone.utc)
    for i, b in enumerate(["和王强谈报价 288 万。", "王强说周五给反馈。",
                           "补了报价单，六周交付。", "李雷问能不能压到六周。",
                           "晚上整理资料看了会儿书。", "今天有点累，早点睡。"]):
        k.encode(b, gate=False, captured_at=(base + timedelta(hours=i * 3)).isoformat())
    k.consolidate()
    on_all(k)
    ticks = [goal.tick(k) for _ in range(40)]
    q = lambda s: k.db.execute(s).fetchone()[0]
    acts = [t.get("action") for t in ticks if t.get("action")]
    return {"ticks": 40,
            "empty": sum(1 for t in ticks if t.get("stack_empty")),
            "kinds": {x: acts.count(x) for x in set(acts)},
            "goals": q("SELECT count(*) FROM intent WHERE kind='goal'"),
            "house": q("SELECT count(*) FROM intent WHERE kind='goal' AND what LIKE '%维持运转%'"),
            "free": q("SELECT count(*) FROM journal WHERE op='recreation'"),
            "free_ok": q("SELECT count(*) FROM journal WHERE op='recreation' AND after LIKE '%\"ok\": true%'"),
            "diary": q("SELECT count(*) FROM journal WHERE op='diary_write'"),
            "reflect": q("SELECT count(*) FROM journal WHERE op='reflect_run'"),
            "cards": q("SELECT count(*) FROM journal WHERE op='cards_run'"),
            "recreation_stats": rec.stats(k),
            "goal_stats": goal.stats(k)}, k


# ── ③ 学习 ───────────────────────────────────────────────────
def t_learning():
    k = fresh("learn")
    for i, b in enumerate(["和王强谈报价 288 万。", "补了报价单，六周交付。",
                           "王强说可以推进，要法务过合同。"]):
        k.encode(b, gate=False,
                 captured_at=(datetime(2026, 11, 25, 9 + i, tzinfo=timezone.utc)).isoformat())
    k.consolidate()
    edges = [dict(r) for r in k.db.execute(
        "SELECT id, trust FROM idx_edge WHERE pred='temporal' LIMIT 2")]
    k.kv_set("learn.on", "1")
    pids = []
    for i, e in enumerate(edges):
        got = predict.register(k, f"第{i}条会兑现", horizon="2026-11-30",
                               falsifier="到日子没兑现", basis=[e["id"]])
        pids.append(got["id"] if isinstance(got, dict) else got)
    predict.settle(k, pids[0], "hit")
    predict.settle(k, pids[1], "miss")
    after = {r["id"]: r["trust"] for r in k.db.execute(
        "SELECT id, trust FROM idx_edge WHERE pred='temporal' LIMIT 2")}
    from mk import learn as L
    L.pulse(k, {"edges": [edges[0]["id"]]})
    no_trace = L.credit(k, {"edges": [edges[0]["id"]]}, -0.8)
    k.kv_set("learn.trace", "1")
    L.pulse(k, {"edges": [edges[0]["id"]]})
    with_trace = L.credit(k, {"edges": [edges[0]["id"]]}, -0.8)
    # 游戏学习曲线：前 200 手 vs 后 200 手（同一次运行内分段）
    return {"trust_before": {e["id"]: e["trust"] for e in edges},
            "trust_after": after,
            "miss_down": after[edges[1]["id"]] <= edges[1]["trust"],
            "credit_no_trace": no_trace, "credit_with_trace": with_trace,
            "trace_used": with_trace.get("trace_used")}, k


# ── ④ 情绪 ───────────────────────────────────────────────────
def t_emotion():
    k = fresh("emo")
    k.kv_set("homeo.on", "1")
    v0 = k.mood()["valence"]

    def feed(bodies):
        for b in bodies:
            k.encode(b, gate=False)

    feed(["今天很开心，项目顺利上线了。", "心里踏实，圆满搞定。"])
    v1 = k.mood()["valence"]
    feed(["项目黄了，赔了三十万。"])
    v2 = k.mood()["valence"]
    feed(["被领导批评了一顿。", "谈判失败，很失望。", "合同也黄了。"])
    v3 = k.mood()["valence"]
    lv1 = dict(k.mod_state()["levels"])
    sat1 = k.mod_state().get("saturated")
    a0 = homeostasis.affect(k)
    homeostasis.on_outcome(k, False, reason="eval")
    a1 = homeostasis.affect(k)
    gap0 = abs(homeostasis.state(k)["drive"]["CORT"])
    for _ in range(4):
        homeostasis.tick(k)
    gap1 = abs(homeostasis.state(k)["drive"]["CORT"])
    return {"valence": [round(v, 3) for v in (v0, v1, v2, v3)],
            "pos": v1 > v0, "neg": v3 < v2,
            "levels": lv1, "saturated": sat1,
            "affect": [a0, a1], "cort_gap": [round(gap0, 3), round(gap1, 3)],
            "homeo": gap1 < gap0}, k


# ── ⑤ 新句 ───────────────────────────────────────────────────
def t_speech():
    k = fresh("speech")
    seeds = ["给车买了 128 元的灯。", "给车买了 156 元的灯。", "给车买了 168 元的灯。",
             "超市买了 92 元的菜。", "和王强谈了 288 万。", "和王强谈了 296 万。",
             "报价 310 万，王强周五给反馈。"]
    base = datetime(2026, 11, 25, 9, 0, tzinfo=timezone.utc)
    for i, b in enumerate(seeds):
        k.encode(b, gate=False, captured_at=(base + timedelta(minutes=i)).isoformat())
    k.consolidate()
    k.kv_set("speech.compose", "1")
    k.kv_set("scene.frame", "1")
    k.kv_set("speech.ppl_factor", "2.4")
    langmodel.train(k)
    mined = FL.mine(k) or {}
    ids = [r["id"] for r in k.db.execute("SELECT id FROM raw ORDER BY captured_at")]
    outs = []
    for i in range(4):
        ctx = ids[max(0, len(ids) - 3 - i):len(ids) - i] or ids[-3:]
        r = FL.compose_scene(k, scene=SF.build(k, ctx_ids=ctx))
        if r:
            outs.append(r)
    slots = [s for o in outs for s in (o.get("slots") or [])]
    corpus = seeds
    novel = [o for o in outs if o.get("reply") and
             not any(o["reply"] in b or b in o["reply"] for b in corpus)]
    bad_unit = [o for o in outs if "谈了" in (o.get("reply") or "") and "元" in (o.get("reply") or "")]

    def of():
        return None

    of()
    k.kv_set("speech.compose", "0")
    off = FL.compose_scene(k, scene=SF.build(k))
    return {"mined": mined, "outputs": len(outs), "novel": len(novel),
            "distinct": len({o.get("reply") for o in outs}),
            "sample": [o.get("reply") for o in outs][:3],
            "slots": len(slots),
            "slots_with_basis": sum(1 for s in slots if s.get("from")),
            "unit_violations": len(bad_unit),
            "units": sorted({s.get("unit") for s in slots if s.get("unit")}),
            "off": off}, k


# ── ⑥ 各类人的能力（情景/聚合/社会/习惯/工作记忆） ─────────────
def t_human():
    k = fresh("human")
    base = datetime(2026, 11, 25, 9, 0, tzinfo=timezone.utc)
    for i, b in enumerate(["和王强谈了 288 万，他说周五给反馈。",
                           "李雷问交付周期能不能压到六周。",
                           "法务把合同退回来了，说要改三条。"]):
        k.encode(b, gate=False, captured_at=(base + timedelta(hours=i)).isoformat())
    Scheduler(k).task_index()
    k.consolidate()
    k.rebuild_index()
    # 情景记忆：记得自己做过的事
    k.encode("今天我把报价单重写了一遍。", source="自述", gate=False, captured_at=now_iso())
    Scheduler(k).task_index()
    ep = voice.reply(k, "我今天做了什么")
    # 聚合
    ag = voice.reply(k, "我一共立过多少目标")
    # 社会边界
    other = voice.reply(k, "李雷是谁")
    # 习惯化：同一刺激连发 5 次，第 5 次的 NE 释放应小于第 1 次
    import json as _j
    ne = []
    for _ in range(5):
        before = float(k.mod_state()["levels"]["NE"])
        k.encode("又看到那条推送了，还是同样的内容。", gate=False)
        ne.append(round(float(k.mod_state()["levels"]["NE"]) - before, 3))
    # 工作记忆/多步：三件事的先后
    wm = voice.reply(k, "报价、法务、交付周期，哪件先发生")
    return {"episodic_kind": ep.get("kind"), "episodic": (ep.get("reply") or "")[:80],
            "count_kind": ag.get("kind"), "count": (ag.get("reply") or "")[:60],
            "other_kind": other.get("kind"), "other": (other.get("reply") or "")[:60],
            "ne_deltas": ne,
            "habit": (ne[0] > ne[-1]) if ne and ne[0] is not None else None,
            "wm_kind": wm.get("kind"), "wm": (wm.get("reply") or "")[:80]}, k


def main():
    print("① 思考（21 点 800 手）…")
    OUT["thinking"], k1 = t_thinking()
    t = OUT["thinking"]
    print(f"   胜率 {t['win_rate']:.1%}（固定 {t['fixed']['win_rate']:.1%} / 随机 {t['random']['win_rate']:.1%}）"
          f" · 爆牌 {t['bust_rate']:.1%} · 决策记录 {t['trace_n']}")
    print("② 自足性（40 拍）…")
    OUT["autonomy"], k2 = t_autonomy()
    a = OUT["autonomy"]
    print(f"   空栈 {a['empty']}/40 · house {a['house']}/{a['goals']} · 自由活动 {a['free']} 次")
    print("③ 学习…")
    OUT["learning"], k3 = t_learning()
    print(f"   miss↓ {OUT['learning']['miss_down']} · 迹生效 {OUT['learning']['trace_used']}")
    print("④ 情绪…")
    OUT["emotion"], k4 = t_emotion()
    print(f"   valence {OUT['emotion']['valence']} · 饱和 {OUT['emotion']['saturated']}")
    print("⑤ 新句…")
    OUT["speech"], k5 = t_speech()
    print(f"   产出 {OUT['speech']['outputs']} · 新颖 {OUT['speech']['novel']} · "
          f"槽 {OUT['speech']['slots']} · 单位违规 {OUT['speech']['unit_violations']}")
    print("⑥ 各类人的能力…")
    OUT["human"], k6 = t_human()
    print(f"   习惯化 {OUT['human']['habit']} · 情景 {OUT['human']['episodic_kind']} · "
          f"聚合 {OUT['human']['count_kind']}")
    path = os.path.join(ROOT, "bench", "external", "results_capabilities_v2.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n原始数据 -> {path}")
    for kk in (k1, k2, k3, k4, k5, k6):
        kk.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
