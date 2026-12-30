"""五项能力验收（2026-11-25）——把系统当一个人来测。

  ① 思考能力：让它玩一局 5×5 找食物的游戏，逐步记录它"想到了什么"
     （Q 值、TD 误差、选了什么、为什么），最后问它"刚才做了什么"
  ② 自足性：无人类输入，连续 tick，看它自己找事、做完、换岗
  ③ 学习能力：结果 → RPE → 边权/价值的方向性变化（含资格迹）
  ④ 情绪反应：正负刺激的区分度 + 内稳态回落
  ⑤ 说出没见过的话：构式组装的新颖率 + 逐槽可反查

运行：PYTHONPATH=core python3 bench/eval_capabilities.py
输出：docs/评测-五项能力-2026-11-25.md（+ 终端摘要）
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                        # noqa: E402
from mk.scheduler import Scheduler                      # noqa: E402
from mk import (arcade, voice, goal, idle, predict,     # noqa: E402
                modulators, homeostasis, frames_lang as FL,
                scene_frame as SF, self_story, self_model, langmodel)

OUT = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def fresh(name: str) -> MiniKernel:
    return MiniKernel(os.path.join(tempfile.mkdtemp(), f"{name}.db"))


def on_all(k) -> None:
    for key in ("autonomy.goal", "want.on", "salience.urge", "agenda.episteme",
                "idle.s1s2", "wander.on", "drive.on", "salience.ev",
                "budget.auto", "hypothesis.autoregister", "impulse.on",
                "diverge.mmr", "diverge.relax", "replay.sample",
                "scene.frame", "speech.compose", "homeo.on"):
        k.kv_set(key, "1")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ══════════════════════════════════════════════════════════════
# ① 思考能力：玩游戏 + 思考记录 + "我"的概念
# ══════════════════════════════════════════════════════════════
def test_thinking() -> dict:
    """让它玩 120 局，逐步记录思考；再给它一段"日子"，测"我"的概念。"""
    k = fresh("think")
    env, brain = arcade.Grid(), arcade.Brain(lr=0.25, gamma=0.95, eps=0.30, seed=11)
    trace, episodes = [], 120
    wins = pains = 0
    first10, last10, first_moves = [], [], []
    for ep in range(episodes):
        brain.eps = 0.30 + (0.05 - 0.30) * (ep / max(1, episodes - 1))
        s, done, steps, kind = env.reset(), False, 0, None
        while not done and steps < 30:
            q = {a: round(brain.q.get((s, a), 0.0), 3) for a in range(4)}
            a = brain.act(s)
            s2, r, done, kind = env.step(s, a)
            td = brain.learn(s, a, r, s2, done)
            trace.append({"ep": ep + 1, "step": steps + 1, "at": list(s),
                          "q": q, "chose": arcade.ACTIONS[a],
                          "gain": round(r, 3), "td": round(td, 3), "kind": kind})
            if steps == 0:
                first_moves.append(arcade.ACTIONS[a])
            s, steps = s2, steps + 1
        if kind == "food":
            wins += 1
        if kind == "hazard":
            pains += 1
        (last10 if ep >= episodes - 10 else first10 if ep < 10 else []).append(steps)

    # 给它一段"日子"（含这盘棋 + 工作与生活），"我"才有可讲的材料
    base = datetime(2026, 11, 16, 9, 0, tzinfo=timezone.utc)
    life = [
        ("今天第一次玩找食物的游戏，输了，老是撞进陷阱。", 0),
        ("练了几局，开始知道要贴着下边走。", 0),
        ("游戏里又踩了陷阱，记下来：第 3 行第 1 列不能走。", 1),
        ("和王强谈报价 288 万，他说周五给反馈。", 2),
        ("游戏最好成绩 8 步到食物，比昨天快。", 2),
        ("补了报价单，交付周期六周。", 3),
        ("李雷问能不能压到六周，我说要问法务。", 3),
        ("今天游戏赢了 5 局，终于稳定了。", 4),
        ("王强说可以推进，但要法务过合同。", 4),
        ("晚上整理资料，看了会儿书。", 4),
        ("报价这条线快闭环了，等法务。", 5),
        ("游戏记录：连续赢 8 局，陷阱只踩了 1 次。", 5),
        ("今天有点累，早点睡。", 6),
        ("把游戏策略写成了三条：先下、贴边、避开两个陷阱。", 6),
        ("复盘：报价和游戏其实是一回事——先探路，再压节奏。", 7),
        ("明天想把报价收尾。", 7),
    ]
    for body, day in life:
        k.encode(body, source="日记", gate=False,
                 captured_at=(base + timedelta(days=day, hours=len(body) % 5)).isoformat())
    k.encode(f"今天我玩了 {episodes} 局找食物的游戏，成功 {wins} 局，"
             f"踩到陷阱 {pains} 次，后十局平均 {sum(last10)/max(1,len(last10)):.1f} 步到食物。",
             source="自述", gate=False, captured_at=(base + timedelta(days=7, hours=9)).isoformat())
    Scheduler(k).task_index()
    k.consolidate()
    k.rebuild_index()
    try:
        self_story.rebuild(k)
    except Exception:
        pass

    early_td = sum(abs(t["td"]) for t in trace[:40]) / 40
    late_td = sum(abs(t["td"]) for t in trace[-40:]) / 40
    early_steps = sum(first10) / max(1, len(first10))
    late_steps = sum(last10) / max(1, len(last10))
    late_first = first_moves[-10:]
    # 最优起手是"右"（第 0 行走到头再下，避开两个陷阱），次优"下"
    first_stable = sum(1 for m in late_first if m == "右") / max(1, len(late_first))

    # "我"的概念：五问
    a_self = voice.reply(k, "你是谁")
    a_play = voice.reply(k, "你玩游戏赢了几局")
    a_trait = voice.reply(k, "你是什么样的人")
    a_other = voice.reply(k, "李雷是谁")
    a_same = voice.reply(k, "你叫什么，是什么东西")
    sm = self_model.describe(k, "我是什么样的人")
    story = self_story.speak(k)
    return {
        "episodes": episodes, "win_rate": round(wins / episodes, 3), "pains": pains,
        "early_steps": round(early_steps, 1), "late_steps": round(late_steps, 1),
        "early_td": round(early_td, 3), "late_td": round(late_td, 3),
        "first_stable": round(first_stable, 3), "first_moves_tail": late_first,
        "trace_sample": trace[:5] + trace[-5:],
        "trace_ep1": [t for t in trace if t["ep"] == 1],
        "trace_epN": [t for t in trace if t["ep"] == episodes],
        "self_answer": a_self.get("reply"), "self_kind": a_self.get("kind"),
        "self_basis": len(a_self.get("basis") or []),
        "play_answer": a_play.get("reply"), "play_kind": a_play.get("kind"),
        "play_basis": len(a_play.get("basis") or []),
        "trait_answer": a_trait.get("reply"), "trait_kind": a_trait.get("kind"),
        "other_answer": a_other.get("reply"), "other_kind": a_other.get("kind"),
        "same_answer": a_same.get("reply"), "same_kind": a_same.get("kind"),
        "selfmodel_items": len(sm.get("items") or []),
        "selfmodel_basis": len(sm.get("basis") or []),
        "story_lines": len((story.get("body") or "").splitlines()),
        "story_basis": len(story.get("basis") or []),
        "memories": k.db.execute("SELECT count(*) FROM raw").fetchone()[0],
        "first_person": sum(1 for a in (a_self, a_play, a_trait, a_same)
                            if "我" in (a.get("reply") or "")),
    }, k


# ══════════════════════════════════════════════════════════════
# ② 自足性：无人输入也能过下去
# ══════════════════════════════════════════════════════════════
def test_autonomy() -> dict:
    k = fresh("auto")
    seeds = [("和王强谈报价 288 万，等他反馈。", 0), ("报价单交付周期改成六周。", 0),
             ("王强说可以推进，但要法务过合同。", 0), ("晚上整理资料看了会儿书。", 0),
             ("和李雷核对了 320 万的第二版报价。", 1), ("李雷问能不能压到六周。", 1)]
    for body, day in seeds:
        k.encode(body, gate=False,
                 captured_at=datetime(2026, 11, 16 + day, 9, 0,
                                      tzinfo=timezone.utc).isoformat())
    k.consolidate()
    on_all(k)
    ticks = [goal.tick(k) for _ in range(40)]
    empty = sum(1 for t in ticks if t.get("stack_empty"))
    kinds = {}
    for t in ticks:
        kinds[t.get("tick")] = kinds.get(t.get("tick"), 0) + 1
    q = lambda s: k.db.execute(s).fetchone()[0]          # noqa: E731
    res = {"ticks": len(ticks), "empty": empty, "kinds": kinds,
           "goals": q("SELECT count(*) FROM intent WHERE kind='goal'"),
           "goals_done": q("SELECT count(*) FROM intent WHERE kind='goal' AND done_at IS NOT NULL"),
           "micros": q("SELECT count(*) FROM intent WHERE level=2"),
           "micros_done": q("SELECT count(*) FROM intent WHERE level=2 AND done_at IS NOT NULL"),
           "intents": q("SELECT count(*) FROM intent"),
           "journal_ops": [dict(r) for r in k.db.execute(
               "SELECT op, count(*) n FROM journal GROUP BY op ORDER BY n DESC LIMIT 8")],
           "initiative": voice.initiative(k).get("kind"),
           "stats": goal.stats(k),
           "sample_goals": [r["what"][:34] for r in k.db.execute(
               "SELECT what FROM intent ORDER BY id LIMIT 8")],
           "unique_goals": k.db.execute(
               "SELECT count(DISTINCT what) FROM intent WHERE kind='goal'"
           ).fetchone()[0],
           "house_goals": k.db.execute(
               "SELECT count(*) FROM intent WHERE kind='goal' AND what LIKE '%维持运转%'"
           ).fetchone()[0],
           "actions": {r["op"]: r["n"] for r in k.db.execute(
               "SELECT op, count(*) n FROM journal WHERE op LIKE 'goal%' "
               "GROUP BY op")}}
    k.close()
    return res


# ══════════════════════════════════════════════════════════════
# ③ 学习能力：RPE 方向性 + 资格迹 + 价值
# ══════════════════════════════════════════════════════════════
def test_learning() -> dict:
    k = fresh("learn")
    for i, body in enumerate(["和王强谈报价 288 万。", "补了报价单，六周交付。",
                              "王强说可以推进，要法务过合同。"]):
        k.encode(body, gate=False,
                 captured_at=datetime(2026, 11, 16, 9 + i, 0, tzinfo=timezone.utc).isoformat())
    k.consolidate()
    edges = [dict(r) for r in k.db.execute(
        "SELECT id, trust FROM idx_edge WHERE pred='temporal' LIMIT 2")]
    k.kv_set("learn.on", "1")
    before = {e["id"]: e["trust"] for e in edges}
    pids = []
    for i, e in enumerate(edges):
        pid = predict.register(k, f"第{i}条会兑现", horizon="2026-11-20",
                              falsifier="到日子没兑现", basis=[e["id"]])
        pids.append(pid["id"] if isinstance(pid, dict) else pid)
    # 一条 hit、一条 miss（经 _apply_rpe 消费链）
    predict.settle(k, pids[0], "hit")
    predict.settle(k, pids[1], "miss")
    after = {r["id"]: r["trust"] for r in k.db.execute(
        "SELECT id, trust FROM idx_edge WHERE pred='temporal' LIMIT 2")}
    # 资格迹：同一 RPE 下，有迹的边改得更多
    from mk import learn as learn_mod
    tr = learn_mod.pulse(k, {"edges": [edges[0]["id"]]})
    tr2 = learn_mod.credit(k, {"edges": [edges[0]["id"]]}, -0.8)
    k.kv_set("learn.trace", "1")
    learn_mod.pulse(k, {"edges": [edges[0]["id"]]})
    tr3 = learn_mod.credit(k, {"edges": [edges[0]["id"]]}, -0.8)
    from mk import transitions as T
    sr = T.sr(k, "不存在的状态", states=["a", "b"])
    out = {"edges": len(edges),
           "trust_before": before, "trust_after": after,
           "hit_up": after[edges[0]["id"]] >= before[edges[0]["id"]],
           "miss_down": after[edges[1]["id"]] <= before[edges[1]["id"]],
           "trace_pulsed": tr, "trace_credit": tr2, "trace_on_credit": tr3,
           "sr_unknown_state_empty": sr == {},
           "calib": None, "defeat": None}
    try:
        from mk import calib
        out["calib"] = calib.run(k)
    except Exception as e:                              # noqa: BLE001
        out["calib"] = {"error": str(e)[:60]}
    k.close()
    return out


# ══════════════════════════════════════════════════════════════
# ④ 情绪反应：正负区分 + 内稳态回落
# ══════════════════════════════════════════════════════════════
def test_emotion() -> dict:
    k = fresh("emo")
    k.kv_set("homeo.on", "1")
    v0 = k.mood()["valence"]
    for b in ["今天很开心，项目顺利上线了。", "心里踏实，圆满搞定。", "很满意，大家都很高兴。"]:
        k.encode(b, gate=False)
    v1 = k.mood()["valence"]
    for b in ["项目黄了，赔了三十万。", "被领导批评了一顿。", "谈判失败，很失望。"]:
        k.encode(b, gate=False)
    v2 = k.mood()["valence"]
    lv = k.mod_state()["levels"]
    # 批量编码会把递质顶到天花板（实测缺陷，见报告）；先让内稳态拉几拍再读
    for _ in range(6):
        homeostasis.tick(k)
    a0 = homeostasis.affect(k)
    # 一次明确失败 → CORT 上升 → tick 回落
    homeostasis.on_outcome(k, False, reason="eval")
    a1 = homeostasis.affect(k)
    gap_before = abs(homeostasis.state(k)["drive"]["CORT"])
    for _ in range(4):
        homeostasis.tick(k)
    gap_after = abs(homeostasis.state(k)["drive"]["CORT"])
    res = {"valence": [round(v0, 3), round(v1, 3), round(v2, 3)],
           "pos_effect": v1 > v0, "neg_effect": v2 < v1,
           "modulators": lv, "affect_before": a0, "affect_after_bad": a1,
           "cort_gap": [round(gap_before, 3), round(gap_after, 3)],
           "homeo_return": gap_after < gap_before,
           "outcomes": homeostasis.stats(k)["outcomes"]}
    k.close()
    return res


# ══════════════════════════════════════════════════════════════
# ⑤ 说出没见过的话：构式组装 + 新颖率 + 逐槽可反查
# ══════════════════════════════════════════════════════════════
def test_novel_speech() -> dict:
    k = fresh("speech")
    seeds = ["给车买了 128 元的灯。", "给车买了 156 元的灯。",
             "给车买了 168 元的灯。", "超市买了 92 元的菜。",
             "和王强谈了 288 万。", "和王强谈了 296 万。", "报价 310 万，王强周五给反馈。"]
    for i, b in enumerate(seeds):
        k.encode(b, gate=False,
                 captured_at=datetime(2026, 11, 16, 9 + i, 0, tzinfo=timezone.utc).isoformat())
    k.consolidate()
    k.kv_set("speech.compose", "1")
    k.kv_set("scene.frame", "1")          # 场景说话要母语层开着（否则退回一次性组装）
    k.kv_set("speech.ppl_factor", "2.4")
    langmodel.train(k)
    mined = FL.mine(k) or {}
    scene = SF.build(k)
    ids = [r["id"] for r in k.db.execute(
        "SELECT id FROM raw ORDER BY captured_at")]
    outs = []
    for i in range(4):
        # 每一"轮"上下文不同（模拟新消息进来）：场景变 → 说法变（确定性按场景）
        ctx = ids[max(0, len(ids) - 3 - i):len(ids) - i] or ids[-3:]
        scene = SF.build(k, ctx_ids=ctx)
        r = FL.compose_scene(k, scene=scene)
        if r:
            outs.append(r)
    corpus = [b for b in seeds]
    novel = [o for o in outs if o.get("reply") and
             not any(o["reply"] in b or b in o["reply"] for b in corpus)]
    slots = [s for o in outs for s in (o.get("slots") or [])]
    basis_ok = all(s.get("from") for s in slots) and bool(slots)
    # 负对照：关掉开关 → 零产出
    k.kv_set("speech.compose", "0")
    off = FL.compose_scene(k, scene=scene)
    res = {"mined": mined, "frames": len(FL.frames(k)),
           "outputs": len(outs), "novel": len(novel),
           "sample": [o.get("reply") for o in outs][:3],
           "modes": [o.get("mode") or "single" for o in outs],
           "distinct": len({o.get("reply") for o in outs}),
           "slot_count": len(slots), "slots_with_basis": sum(1 for s in slots if s.get("from")),
           "basis_ok": basis_ok,
           "off_output": off,
           "usage": k.kv_get("frame.usage")}
    k.close()
    return res


def main() -> int:
    print("① 思考能力（玩 5×5 找食物，60 局）…")
    OUT["thinking"], k_th = test_thinking()
    print(f"   胜率 {OUT['thinking']['win_rate']:.0%} · 步数 "
          f"{OUT['thinking']['early_steps']}→{OUT['thinking']['late_steps']} · "
          f"|TD| {OUT['thinking']['early_td']}→{OUT['thinking']['late_td']}")
    print("② 自足性（无人类输入 40 拍）…")
    OUT["autonomy"] = test_autonomy()
    print(f"   空栈 {OUT['autonomy']['empty']}/40 · 闭环 "
          f"{OUT['autonomy']['goals_done']}/{OUT['autonomy']['goals']}")
    print("③ 学习能力…")
    OUT["learning"] = test_learning()
    print(f"   hit↑ {OUT['learning']['hit_up']} · miss↓ {OUT['learning']['miss_down']}")
    print("④ 情绪反应…")
    OUT["emotion"] = test_emotion()
    print(f"   valence {OUT['emotion']['valence']} · 回落 {OUT['emotion']['homeo_return']}")
    print("⑤ 说出没见过的话…")
    OUT["speech"] = test_novel_speech()
    print(f"   产出 {OUT['speech']['outputs']} · 新颖 {OUT['speech']['novel']} · "
          f"槽 {OUT['speech']['slot_count']}")

    path = os.path.join(ROOT, "bench", "external", "results_capabilities.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n原始数据 -> {path}")
    k_th.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
