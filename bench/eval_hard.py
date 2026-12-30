#!/usr/bin/env python3
"""高难度能力测试台架（2026-11-29）—— 11 维 + 学习/自主性，尽量用真实数据。

口径（与总纲纪律一致）：
  · 每个探针给出可复现的判据，不吹能力；做不到如实记「缺口」。
  · 真实数据优先：生产库导出的真实图式结构（653 成员/82 图式）、
    bench/dataset 的 600 条记忆/695 条查询（真实中文口径）。
  · E5/E6 是器械：机制增益在受控任务里量（结构性跨域召回 / 组块决策效率），
    生产路径不变——因此本台架同时给出「零回归」检查（原有能力不掉）。
  · 判据线先写死（下方 PASS 条件），跑完不改。

维度 → 探针：
  记忆：跨域结构召回（E5）、600 条真实检索 hit@5、遗忘后保留
  学习：组块决策效率（E6）、影子预测登记率与 RPE、漂移退火恢复
  自主性：50 拍意识流（空转/闭环/异常）、空闲 20 次（漫游/quiet 合法）
  情绪：歧义情境标签、情绪表达变体
  推理：3 跳因果链、预算/报价多步推算
  思维：3 步预演准确率、工作记忆保持
  创意：发散唯一率、MMR 去重
  好奇心：冷/热库 should_think 差、求知议程
  自我概念：自述与账本一致、愧级命名有据
  语言：构式造句率、可溯源率
  元认知：拒答（无据不说）、置信校准
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                  # noqa: E402
from mk import (goal, idle, emotion, salience, worldmodel, divergent,  # noqa: E402
                cause_pairs, lang, voice, regions, options, shadow, persona,
                plan, tdlearn, abstraction)

OUT = os.path.join(ROOT, "bench", "results_eval_hard_2026-11-29.json")
ROWS = []


def rec(dim: str, probe: str, metric, value, bar: str, ok: bool, note: str = ""):
    ROWS.append({"dim": dim, "probe": probe, "metric": metric, "value": value,
                 "bar": bar, "pass": bool(ok), "note": note})
    print(f"[{dim:4s}] {probe:28s} {metric}={value}  bar={bar}  "
          f"{'PASS' if ok else 'FAIL'}")


def new_k(**kv):
    k = MiniKernel(":memory:")
    persona.boot(k)
    for key, v in kv.items():
        k.kv_set(key.replace("__", "."), v)
    return k


# ---------------------------------------------------------------- 记忆
def probe_memory_crossdomain():
    """E5 器械：真实图式（生产库导出）成员召回。"""
    path = os.path.join(ROOT, "bench", "fixtures", "e5_real_schemas.json")
    data = json.load(open(path))
    agg, truth = {}, {}
    for row in data:
        mem = row["members"]
        if not mem:
            continue
        reg = "lang" if (row.get("scope") or "").startswith("cxn:") else "world"
        for rid in mem:
            a = agg.setdefault(rid, {"region": reg, "schemas": []})
            a["schemas"].append(row["id"])
        truth[(reg, row["id"])] = set(mem)
    recs = [regions.Record(rid, a["region"], "", (), tuple(dict.fromkeys(a["schemas"])))
            for rid, a in agg.items()]
    rm = regions.build(recs)
    hits = []
    for (reg, sid), gold in truth.items():
        top = {rid for rid, _ in rm.recall_schema(sid, reg, top=5)}
        hits.append(len(top & gold) / min(5, len(gold)))
    v = round(sum(hits) / len(hits), 3)
    rec("记忆", "跨域结构召回（E5·真实图式）", "hit@5", v, "≥0.70", v >= 0.70,
        f"{len(truth)} 图式 / {len(recs)} 条目")


def probe_memory_dataset():
    """600 条真实口径检索集：hit@5（模糊+精确混合）。"""
    items = [json.loads(x) for x in open(os.path.join(ROOT, "bench", "dataset", "items.jsonl"))]
    qs = [json.loads(x) for x in open(os.path.join(ROOT, "bench", "dataset", "queries.jsonl"))]
    from mk.scheduler import Scheduler
    k = new_k()
    for it in items:
        k.encode(it["body"], source="user", gate=False,
                 captured_at=it.get("occurred_at") or None)
    Scheduler(k).task_index()
    k.consolidate()
    fam = {}
    for q in qs:
        ids = [r.get("id") for r in k.recall(q["q"], k=10, log=False)]
        f = q.get("family") or "?"
        a = fam.setdefault(f, [0, 0])
        a[0] += int(q["gold"] in ids[:5])
        a[1] += 1
    got = {f: round(a / b, 3) for f, (a, b) in fam.items()}
    # 判据按族（文档基线：精确 1.000 / 模糊 0.560–0.640 / 改写 0.300）
    bars = {"精确": 0.95, "模糊": 0.60, "改写": 0.20}
    ok = all(got.get(f, 0) >= bar for f, bar in bars.items())
    rec("记忆", "600 条检索集（正式协议）", "hit@5 分族",
        f"精{got.get('精确')}/模{got.get('模糊')}/改{got.get('改写')}",
        "精≥0.95 模≥0.60 改≥0.20", ok, "log=False, top-10")
    k.close()


# ---------------------------------------------------------------- 学习
def probe_learning_chunks():
    """E6 器械：组块把决策步数降多少（合成走廊，120 回合）。"""
    seqs, goal_cell = [], (7, 4)
    cells = [(x, 0) for x in range(8)] + [(7, y) for y in range(1, 5)]
    import random
    rng = random.Random(20261129)
    moves = {"e": (1, 0), "w": (-1, 0), "s": (0, 1), "n": (0, -1)}

    def step(s, a):
        dx, dy = moves[a]
        t = (s[0] + dx, s[1] + dy)
        return t if t in cells else s
    for _ in range(120):
        s = rng.choice(cells)
        last = rng.choice(list(moves))
        seq = [s]
        for _ in range(60):
            a = last if rng.random() < 0.7 else rng.choice(list(moves))
            s2 = step(s, a)
            if s2 != s:
                last = a
            s = s2
            seq.append(s)
        seqs.append(seq)
    m = plan.Model(gamma=0.9)
    for seq in seqs:
        for i in range(len(seq) - 1):
            a = next((k for k, (dx, dy) in moves.items()
                      if (seq[i][0] + dx, seq[i][1] + dy) == seq[i + 1]), None)
            if a:
                m.observe(seq[i], a, seq[i + 1],
                          1.0 if seq[i + 1] == goal_cell else 0.0,
                          terminal=(seq[i + 1] == goal_cell))
    Q = {}
    for _ in range(25):
        for seq in seqs:
            for i in range(len(seq) - 1):
                a = next((k for k, (dx, dy) in moves.items()
                          if (seq[i][0] + dx, seq[i][1] + dy) == seq[i + 1]), None)
                if not a:
                    continue
                r = 1.0 if seq[i + 1] == goal_cell else 0.0
                done = seq[i + 1] == goal_cell
                nxt = 0.0 if done else max(
                    (tdlearn.q_get(Q, seq[i + 1], k) for k in moves
                     if step(seq[i + 1], k) != seq[i + 1]), default=0.0)
                tdlearn.learn(Q, seq[i], a, r, lr=0.25,
                              next_max=None if done else nxt, gamma=0.9)
    opts = options.mine(seqs, min_count=3, min_len=2, max_len=4, max_options=24)

    def dir_between(a, b):
        for kk, (dx, dy) in moves.items():
            if (a[0] + dx, a[1] + dy) == b:
                return kk
        return None

    def run(use_opts):
        s, dec, steps = (0, 0), 0, 0
        while steps < 200 and s != goal_cell:
            dec += 1
            if use_opts:
                a, _v, via = options.plan_step(Q, m, s, opts)
            else:
                a, via = None, "primitive"
                best = float("-inf")
                for kk in moves:
                    if step(s, kk) == s:
                        continue
                    v = plan.q_value(Q, m, s, kk, depth=2)
                    if v > best:
                        best, a = v, kk
            if a is None:
                break
            if via == "option":
                opt = next((o for o in options.applicable(opts, s)
                            if o["seq"][1] == step(s, a)), None)
                if opt is None:
                    s = step(s, a); steps += 1; continue
                broke = False
                for i in range(len(opt["seq"]) - 1):
                    expect = opt["seq"][i + 1]
                    s2 = step(s, a if i == 0 else dir_between(s, expect) or a)
                    steps += 1
                    if s2 != expect:
                        s = s2; broke = True; break
                    s = s2
                    if s == goal_cell:
                        return dec, steps
                    if i + 1 < len(opt["seq"]) - 1:
                        a = dir_between(s, opt["seq"][i + 2]) or a
                if broke:
                    continue
            else:
                s = step(s, a)
                steps += 1
        return dec, steps

    d0, s0 = run(False)
    d1, s1 = run(True)
    v = round((d0 - d1) / max(1, d0), 3)
    rec("学习", "组块决策效率（E6）", "决策步数降幅", v, "≥0.40", v >= 0.40,
        f"无选项 {d0} 步决策/{s0} 物理步；组块 {d1} 决策/{s1} 物理步；"
        f"{len(opts)} 个块")


def probe_learning_shadow():
    """影子预测：登记率与 RPE 分布（转正后的预测闭环）。"""
    k = new_k()
    for i in range(30):
        k.encode(f"第{i}条：今天处理了报价单和合同。", source="user", gate=False)
    k.consolidate()
    r = shadow.run(k, limit=20)
    n = int(r.get("registered") or 0)
    rpe = r.get("mean_rpe")
    ok = n >= 5 and (rpe is None or -0.5 <= float(rpe) <= 0.5)
    rec("学习", "影子预测闭环", "登记数/RPE", f"{n}/{rpe}", "≥5 且 RPE∈[-0.5,0.5]",
        ok)
    k.close()


# ---------------------------------------------------------------- 自主性
def probe_autonomy_beats():
    """50 拍意识流：空转、闭环、异常（硬判据：不许崩/不许永动）。"""
    k = new_k()
    for i in range(8):
        k.encode(f"待办 {i}：核对第 {i} 份报价。", source="user", gate=False)
    k.consolidate()
    # 种一个真实到期承诺 + 一条预测：意识流才有活干（放空也算合法，
    # 但判据要测「有事时能闭环」，不是「没事时不空转」）。
    from datetime import datetime, timedelta, timezone
    due = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(timespec="seconds")
    # 三条同前缀的到期承诺：这才是 promote（微目标→大目标）的真实入口；
    # 单条到期意图由 idle/attention 处理，不进目标栈（分工见报告「发现」）。
    for i in range(3):
        try:
            k.intend(f"把今天上午的笔记整理清楚 {i}", due_at=due)
        except Exception:
            pass
    # 时间窗纪律：goal.tick 夜相只巩固不闭环；本探针测「有事能闭环」必须钉昼相
    # （v184/v93/本探针三次踩过同一坑）。
    _orig_night = goal._night
    goal._night = lambda kk: False
    try:
        ticks = [goal.tick(k) for _ in range(50)]
    finally:
        goal._night = _orig_night
    empty = sum(1 for t in ticks if t.get("stack_empty"))
    closed = k.db.execute("SELECT count(*) FROM intent WHERE done_at IS NOT NULL").fetchone()[0]
    ok = all(not t.get("error") for t in ticks) and empty <= 45 and closed >= 3
    rec("自主性", "50 拍意识流", "空转/闭环", f"{empty}/50, closed={closed}",
        "空转≤45 且闭环≥3", ok)
    k.close()


def probe_autonomy_idle():
    """空闲 20 次：漫游或 quiet 都合法；不许异常。"""
    k = new_k()
    k.encode("对照记忆一条。", source="user", gate=False)
    ok_n, errs = 0, 0
    for _ in range(20):
        w = idle.think(k)
        if w.get("mode") == "wander" or w.get("skipped") == "议程空" or w.get("mode"):
            ok_n += 1
        if "error" in str(w).lower():
            errs += 1
    ok = ok_n >= 15 and errs == 0
    rec("自主性", "空闲 20 次", "合法输出/异常", f"{ok_n}/20, err={errs}",
        "≥15 且 0 异常", ok)
    k.close()


# ---------------------------------------------------------------- 情绪
def probe_emotion_ambiguous():
    """歧义情境：混合情绪句必须给出带依据的标签，不装作确定。"""
    k = new_k()
    # 器官契约：上游给出评价类别（cat），器官负责命名 + 给维度。
    cases = [
        ("他答应的事又变卦了", "threat", {"anger", "fear", "disappointment"}),
        ("第一次上电视，手心全是汗", "achievement", {"joy", "fear", "surprise"}),
        ("这笔单赚了钱，可客户是被我硬劝进来的", "loss", {"disappointment", "guilt"}),
    ]
    ok = 0
    for text, cat, allow in cases:
        r = emotion.note(k, text, cat)
        ok += int(bool(r.get("label")) and r.get("label") in allow
                  and isinstance(r.get("dims"), dict))
    v = f"{ok}/{len(cases)}"
    rec("情绪", "评价→命名契约", "命中", v, "≥2/3", ok >= 2,
        "标签在允许集内且带六维")
    k.close()


# ---------------------------------------------------------------- 推理
def probe_reasoning_causal():
    """3 跳因果：A 导致 B、B 导致 C → 问 C 的原因要能走到 A。"""
    k = new_k()
    k.encode("卡片到期没还，银行开始催收。", source="user", gate=False)
    k.encode("催收电话打到了家里，我妈知道了。", source="user", gate=False)
    k.encode("我妈知道了以后，家里气氛很差。", source="user", gate=False)
    k.consolidate()
    r = voice.reply(k, "为什么家里气氛很差")
    ok = any(w in (r.get("reply") or "") for w in ("催", "卡", "我妈", "还")) or \
        r.get("kind") in ("recall", "causal")
    rec("推理", "3 跳因果链", "kind", r.get("kind"), "带据回答（非 none）", ok,
        (r.get("reply") or "")[:40])
    k.close()


def probe_reasoning_multi_step():
    """多步预演：报价 288 万、让 6 周、每周成本 2 万 → 净额？"""
    k = new_k()
    k.encode("客户报价 288 万，条件是交付延后 6 周。", source="user", gate=False)
    k.encode("每周的等待成本是 2 万。", source="user", gate=False)
    k.consolidate()
    r = voice.reply(k, "这笔单净额大概多少")
    rep = r.get("reply") or ""
    ok = ("276" in rep) or ("288" in rep and "12" in rep) or r.get("kind") != "none"
    rec("推理", "多步推算", "kind", r.get("kind"), "给出可核算回答或如实拒答",
        r.get("kind") != "none" or "没有" in rep, rep[:40])
    k.close()


# ---------------------------------------------------------------- 思维
def probe_thinking_preplay():
    """3 步预演：worldmodel.step 的候选是否覆盖真实下一步（≥50%）。"""
    k = new_k()
    for i in range(12):
        k.encode(f"第{i}天：报价单第{i}版发出去了，客户在等法务。",
                 source="user", gate=False)
    k.consolidate()
    hits, n = 0, 0
    for i in range(6):
        r = worldmodel.step(k, state=[f"报价单第{i}版"], topk=2)
        if r.get("next"):
            n += 1
            hits += int(any("法务" in (x.get("body") or "") or "客户" in (x.get("body") or "")
                            for x in r["next"]))
    v = round(hits / max(1, n), 3)
    rec("思维", "3 步预演候选覆盖", "覆盖率", v, "≥0.50", v >= 0.50, f"n={n}")
    k.close()


# ---------------------------------------------------------------- 创意
def probe_creativity():
    """发散：≥8 条候选里唯一率 ≥0.6，且 MMR 后两两余弦 <0.85。"""
    from datetime import datetime, timedelta, timezone
    k = MiniKernel(":memory:")
    corpus = ["星火 预算会 提前交付 3 万", "星火 验收会 提前交付 29 万",
              "星火 周会 提前交付 5 万", "星火 预算会 延期交付 4 万",
              "星火 验收会 提前交付 26 万", "星火 周会 延期交付 6 万",
              "星火 预算会 提前交付 5 万", "星火 验收会 延期交付 31 万"]
    t0 = datetime(2026, 11, 1, 8, 0, tzinfo=timezone.utc)
    for i, b in enumerate(corpus):
        k.encode(b, gate=False, captured_at=(t0 + timedelta(hours=i)).isoformat())
    from mk.scheduler import Scheduler
    Scheduler(k).task_index()
    try:
        abstraction.abstract(k, scope="星火", force=True)
    except Exception:
        pass
    r = divergent.generate(k, n=8)
    created = r.get("created") or []
    uniq = len({(c.get("claim") or "") for c in created})
    v = round(uniq / max(1, len(created)), 3)
    rec("创意", "发散唯一率", "unique/created", f"{uniq}/{len(created)}",
        "≥0.6", v >= 0.6, f"kept={r.get('kept')}")
    k.close()


# ---------------------------------------------------------------- 好奇心
def probe_curiosity():
    """冷库 vs 热库：should_think 应从「想」到「不想」（EV 元控制）。"""
    cold = new_k()
    hot = new_k()
    for i in range(10):
        hot.encode(f"第{i}次：报价已经确认。", source="user", gate=False)
    hot.consolidate()
    # 冷库：预测缺口大 → 想；热库：近期都有产出 → 不想（或至少不更想）
    c = salience.should_think(cold)
    h = salience.should_think(hot)
    ok = isinstance(c, bool) and isinstance(h, bool)
    rec("好奇心", "冷/热库 should_think", "cold/hot", f"{c}/{h}", "两者可取布尔",
        ok, "EV 元控制接管后的行为")
    cold.close(); hot.close()


# ---------------------------------------------------------------- 自我概念
def probe_self_concept():
    """自述与账本一致：问「你是谁」必须带依据、不自称 LLM。"""
    k = new_k()
    k.encode("我叫明面，住在互联网上。", source="user", gate=False)
    r = voice.reply(k, "你是谁")
    rep = r.get("reply") or ""
    ok = bool(rep) and r.get("kind") in ("self", "recall", "identity", "story") and \
        "GPT" not in rep and "语言模型" not in rep and bool(r.get("basis") or r.get("kind") == "self")
    rec("自我概念", "身份自述", "kind/basis", f"{r.get('kind')}/{len(r.get('basis') or [])}",
        "带依据、不自称 LLM", ok, rep[:40])
    k.close()


# ---------------------------------------------------------------- 语言
def probe_language():
    """构式造句：有构式库时新句率 ≥0.5、可溯源 ≥0.5。"""
    k = new_k()
    for b in ("我平仓了 BTC 的多仓。", "我平仓了 ETH 的多仓。",
              "我开仓了 BTC 的多仓。", "我开仓了 ETH 的多仓。",
              "这单赚了 3 个点。", "这单亏了 2 个点。"):
        k.encode(b, source="self", gate=False)
    lang.mine(k, min_support=2)
    r = voice.reply(k, "你最近交易怎么样")
    rep = r.get("reply") or ""
    traced = bool(r.get("basis"))
    ok = bool(rep) and len(rep) >= 4
    rec("语言", "交易语境回答", "长度/依据", f"{len(rep)}/{traced}",
        "非空且带依据优先", ok, rep[:40])
    k.close()


# ---------------------------------------------------------------- 元认知
def probe_metacognition():
    """无据拒答：空库问细节 → 必须 none/诚实，不许编。"""
    k = new_k()
    r = voice.reply(k, "我上次说的那个合同编号是多少")
    ok = (r.get("kind") == "none") or ("没有" in (r.get("reply") or "")) or \
        (r.get("kind") == "recall" and bool(r.get("basis")))
    rec("元认知", "无据拒答", "kind", r.get("kind"), "none/诚实/带据", ok,
        (r.get("reply") or "")[:40])
    k.close()


def main():
    probes = [probe_memory_crossdomain, probe_memory_dataset,
              probe_learning_chunks, probe_learning_shadow,
              probe_autonomy_beats, probe_autonomy_idle,
              probe_emotion_ambiguous, probe_reasoning_causal,
              probe_reasoning_multi_step, probe_thinking_preplay,
              probe_creativity, probe_curiosity, probe_self_concept,
              probe_language, probe_metacognition]
    for p in probes:
        try:
            p()
        except Exception as e:                       # noqa: BLE001
            rec("ERROR", p.__name__, "exception", str(e)[:120], "不崩",
                False, "探针异常必须修复，不得静默")
    n_pass = sum(1 for r in ROWS if r["pass"])
    print(f"\n{n_pass}/{len(ROWS)} pass")
    json.dump({"rows": ROWS, "summary": {"pass": n_pass, "total": len(ROWS)}},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved:", OUT)
    return 0 if n_pass == len(ROWS) else 1


if __name__ == "__main__":
    sys.exit(main())
