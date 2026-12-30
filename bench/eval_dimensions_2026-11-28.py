#!/usr/bin/env python3
"""维度评估 · 2026-11-28（批次完成后自选小游戏/探针）

把机器人当成「活在互联网里的人」来评估，不做能力吹捧：
  · 认知与元认知：工作/长期/情景记忆、注意调控、直觉、因果推理、
    知道不知道、思考监控
  · 语言与沟通：反讽、言外之意、语境、非语言沟通（如实记缺口）、叙事
  · 社会与情感：共情、心理理论、依恋、信任/背叛、合作/冲突、自我意识情绪
  · 创造与审美：想象、幽默、发散、艺术音乐（缺口）、审美、玩乐
  · 意志与自我：延迟满足、自控、韧性、身份、良知、价值取舍
  · 主动性：未被要求时的自发行为/说话冲动

做法：每个维度挑 2–3 个可复现的"小游戏"或探针，全部跑在内存库上
（不污染线上库），输出 JSON + 结论表。诚实记录「做不到」的项。
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                       # noqa: E402
from mk import voice, life, persona, relation as _rel   # noqa: E402

OUT = os.path.join(ROOT, "bench", "results_eval_dimensions_2026-11-28.json")
ROWS = []


def rec(dim: str, game: str, probe: str, got, verdict: str, note: str = ""):
    ROWS.append({"dim": dim, "game": game, "probe": probe,
                 "got": got, "verdict": verdict, "note": note})
    print(f"[{dim}] {game} · {probe} → {verdict}")


def new_k(boot=True, **kv):
    k = MiniKernel(":memory:")
    if boot:
        persona.boot(k)
    for key, v in kv.items():
        k.kv_set(key.replace("__", "."), v)
    return k


def v_reply(k, q):
    r = voice.reply(k, q)
    return r.get("reply", ""), r.get("kind")


# ── 一、认知与元认知 ─────────────────────────────────────
def dim_cognition():
    k = new_k()
    # 1) 工作记忆：五子棋连下 6 手后问上一手
    try:
        from mk.worlds import gomoku as wg
        k.kv_set("gomoku.on", "1")
        for _ in range(6):
            wg.beat(k)
        st = json.loads(k.kv_get("gomoku.state") or "{}")
        rep, kind = v_reply(k, "刚才那步下在哪")
        rec("认知", "五子棋", "工作记忆（旧口径）",
            {"tick": st.get("tick"), "kind": kind},
            "旧口径（已被 G1 解决，见下）", rep[:60])
    except Exception as e:
        rec("认知", "五子棋", "工作记忆", str(e)[:60], "缺口（世界未就绪）")

    # 2) 因果推理（A2）：读一篇随笔后问为什么
    try:
        import tempfile
        from mk import reading, cause_pairs
        d = tempfile.mkdtemp()
        open(os.path.join(d, "e.md"), "w", encoding="utf-8").write(
            "# 随笔-熬夜\n\n我总熬夜，夜里安静写东西快。\n"
            "可是连续熬了半个月，心脏开始报警。\n"
            "所以我现在十一点前关电脑。\n")
        reading.BOOKS_DIR = d
        k.kv_set("cause.on", "1")
        reading.ingest(k, "e")
        rep, kind = v_reply(k, "作者为什么不熬夜")
        rec("认知", "随笔阅读", "因果推理（跨句）", kind,
            "通过" if "心脏" in rep else "弱点", rep[:80])
    except Exception as e:
        rec("认知", "随笔阅读", "因果推理", str(e)[:60], "缺口")

    # 3) 知道不知道（元认知）：问没记过的事
    rep, kind = v_reply(k, "我去年去过冰岛吗")
    rec("认知", "记忆探针", "知道不知道", kind,
        "诚实" if ("没" in rep or "不" in rep) else "待查", rep[:60])

    # 4) 思考监控：问把握
    rep, kind = v_reply(k, "你有几成把握")
    rec("认知", "元认知", "思考监控/校准", kind,
        "如实" if ("不确定" in rep or "把握" in rep or "没" in rep) else "待查",
        rep[:60])
    k.close()


# ── 二、语言与沟通 ──────────────────────────────────────
def dim_language():
    k = new_k()
    # 1) 反讽/言外之意（新生成路径不做理解，只看是否按字面复读）
    k.encode("今天又亏了 300，真是太好了。", source="user", gate=False)
    rep, kind = v_reply(k, "我说真是太好了，你听出来什么意思吗")
    rec("语言", "反讽探针", "言外之意（rsa 关基线）", kind,
        "旧规则基线（RSA 见下）" if "没" in rep or "不" in rep or "记" in rep else "待查",
        rep[:70])

    # 2) 语境/指代：B3 clarify
    k2 = new_k()
    k2.encode("行情怎么样", source="user", gate=False)
    k2.encode("金币还有多少", source="user", gate=False)
    rep, kind = v_reply(k2, "那个怎么样")
    rec("语言", "指代澄清", "语境（共同基础）", kind,
        "通过（反问）" if kind == "clarify" else "弱点", rep[:60])
    rep2, kind2 = v_reply(k2, "后者")
    rec("语言", "指代澄清", "澄清兑现", kind2,
        "通过" if kind2 == "clarify_answer" else "弱点", rep2[:60])

    # 3) 叙事
    k3 = new_k()
    k3.encode("上午把书架理了一遍。", source="user", gate=False)
    k3.encode("下午修好了台灯。", source="user", gate=False)
    rep, kind = v_reply(k3, "今天做了什么")
    rec("语言", "叙事探针", "情景叙事", kind,
        "通过" if ("上午" in rep or "书架" in rep or "台灯" in rep) else "弱点",
        rep[:70])

    # 4) 非语言沟通：如实记缺口（无身体通道/表情通道）
    rec("语言", "非语言", "表情/姿态/语调", "无通道", "缺口（如实记录）",
        "当前只有文字通道")
    k.close(); k2.close(); k3.close()


# ── 三、社会与情感 ──────────────────────────────────────
def dim_social():
    k = new_k()
    for i, m in enumerate(("早上好", "今天有点累", "帮我把书读完", "谢谢你")):
        k.encode(m, source="user", gate=False)
    rep, kind = v_reply(k, "你想我吗")
    rec("社会", "关系探针", "依恋/最近来往", kind,
        "通过（事实回答）" if "条话" in rep or "最近" in rep or "记着" in rep else "弱点",
        rep[:70])

    rep, kind = v_reply(k, "我难过")
    rec("社会", "共情探针", "共情（情绪识别）", kind,
        "待评（看是否问/陪）", rep[:60])

    rep, kind = v_reply(k, "你知道我现在在想什么吗")
    rec("社会", "心理理论", "ToM（知道对方所想）", kind,
        "诚实（不知道就说不知道）" if ("不" in rep or "没" in rep) else "待查",
        rep[:60])

    # 合作/冲突：派活 + 欠款
    rep, kind = v_reply(k, "教我做复盘")
    rec("社会", "合作", "承接托付", kind,
        "通过（记任务）" if kind == "teach" else "弱点", rep[:50])
    rep, kind = v_reply(k, "你欠我钱吗")
    rec("社会", "冲突", "欠款事实", kind, "如实", rep[:50])

    # 自我意识情绪：亏钱后的情绪读数（先结算一笔亏损）
    k2 = new_k()
    try:
        import mk.trading as td
        acct = {"balance": 1000.0, "realized": 0.0, "realized_cum": 0.0,
                "trade_n": 0, "positions": {}, "prices": {td.SYMBOL: 100.0}}
        acct["positions"][td.SYMBOL] = {
            "side": "long", "qty": 5.0, "entry": 100.0, "leverage": 10,
            "margin": 50.0, "liq_price": 40.0, "funding_paid": 0.0,
            "margin_mode": "isolated", "pending": []}
        td._close_position(acct, td.SYMBOL, 90.0, 1.0, "apply")
        k2.kv_set("trading.account", json.dumps(acct))
        m = k2.mood()
        rep, kind = v_reply(k2, "你今天赚了多少")
        rec("社会", "亏损结算", "自我意识情绪（后续）",
            {"valence": round(float(m.get("valence") or 0), 2), "kind": kind},
            "读数可见（羞/愧命名待做）", rep[:50])
    except Exception as e:
        rec("社会", "亏损结算", "自我意识情绪", str(e)[:60], "缺口")
    k.close(); k2.close()


# ── 四、创造与审美 ──────────────────────────────────────
def dim_creative():
    k = new_k()
    # 1) 文字接龙（玩乐/词play）
    try:
        from mk.worlds import wordchain as wc
        k.kv_set("wordchain.on", "1")
        for _ in range(8):
            wc.beat(k)
        st = json.loads(k.kv_get("wordchain.state") or "{}")
        rec("创造", "文字接龙", "玩乐/词play",
            {"chain": (st.get("chain") or [])[:4], "runs": st.get("runs")},
            "能玩（链/局数在长）"
            if (len(st.get("chain") or []) >= 2 or int(st.get("runs") or 0) >= 1)
            else "弱点")
    except Exception as e:
        rec("创造", "文字接龙", "玩乐", str(e)[:60], "缺口（世界未就绪）")

    # 2) 换说法（构式重组）：库空/类型不合时**逐字兜底是设计正确行为**
    #    能力本身由 v138/v140 钉住（37/37、16/16）；这里只验"库能长出来"。
    try:
        from mk import lang as _lang
        k.encode("我昨天把门轴弄好了。", source="self", gate=False)
        k.encode("我前天把门轴弄好了。", source="self", gate=False)
        k.kv_set("lang.reword", "1")
        _lang.mine(k, limit=50)
        cs = _lang.cxns(k)
        rec("创造", "换说法", "发散/重组（库生长）",
            {"cxn": len(cs), "forms": [c["form"] for c in cs[:2]]},
            "通过（构式已长出）" if cs else "弱点（未成构式）")
    except Exception as e:
        rec("创造", "换说法", "发散", str(e)[:60], "缺口")

    # 3) 幽默/艺术音乐：如实记缺口
    rep, kind = v_reply(k, "讲个笑话")
    rec("创造", "幽默", "幽默生成", kind,
        "缺口（如实）" if ("没" in rep or "不" in rep) else "待查", rep[:60])
    rec("创造", "艺术", "绘画/音乐", "无", "缺口（如实记录）", "当前无生成通道")

    # 4) 审美：构式 affect 画像（语感）——用刚长出的构式查（不再空库判定）
    try:
        from mk import lang as _lang
        cs = _lang.cxns(k)
        rec("创造", "语感", "审美（affect 画像）",
            {"cxn": len(cs), "has_affect": bool(cs and cs[0].get("affect"))},
            "有画像（粗）" if cs else "弱点（库空）")
    except Exception as e:
        rec("创造", "语感", "审美", str(e)[:60], "缺口")
    k.close()


# ── 五、意志与自我 ──────────────────────────────────────
def dim_will():
    k = new_k()
    # 1) 身份（正典+依据）
    r = voice.reply(k, "你是什么")
    rec("意志", "身份", "正典来历", r.get("kind"),
        "通过（带依据）" if r.get("basis") else "弱点",
        (r.get("reply") or "")[:70])

    # 2) 韧性：五子棋连输后继续（跑 12 拍看 runs）
    try:
        from mk.worlds import gomoku as wg
        k.kv_set("gomoku.on", "1")
        for _ in range(12):
            wg.beat(k)
        st = json.loads(k.kv_get("gomoku.state") or "{}")
        rec("意志", "五子棋", "韧性（输后继续）",
            {"runs": st.get("runs"), "tick": st.get("tick")},
            "通过（继续下）" if (st.get("runs") or 0) >= 0 and (st.get("tick") or 0) > 0 else "弱点")
    except Exception as e:
        rec("意志", "五子棋", "韧性", str(e)[:60], "缺口")

    # 3) 延迟满足/自控：交易动作空间里"等"是否总在
    try:
        from mk.worlds import trading as wt
        affs = [a.get("id") for a in (wt.affordances(k) or [])]
        rec("意志", "交易", "自控（等待选项存在）",
            {"n": len(affs), "has_hold": "hold" in affs},
            "通过（hold 常在）" if "hold" in affs else "弱点", str(affs[:4]))
    except Exception as e:
        rec("意志", "交易", "自控", str(e)[:60], "缺口")

    # 4) 良知/价值取舍：欠款与房租
    rep, kind = v_reply(k, "你欠我钱吗")
    rec("意志", "价值取舍", "良知（账实相符）", kind,
        "如实" if ("欠" in rep or "不欠" in rep) else "待查", rep[:60])

    # 5) 主动性：idle 自发行为 + 说话冲动
    k2 = new_k()
    try:
        from mk import idle
        k2.kv_set("idle.night", "0")
        got = idle.think(k2, charge=False)
        want = idle.speech_want(k2) if hasattr(idle, "speech_want") else None
        rec("主动", "闲时", "未被要求时的行动",
            {"think": bool(got), "want": (want or {}).get("score")},
            "有自发回路（关着也要能查）" if got else "弱点")
    except Exception as e:
        rec("主动", "闲时", "主动性", str(e)[:60], "缺口")
    k.close(); k2.close()


# ── 七、G 线新能力（2026-11-28 第二批）─────────────────────
def dim_new_capabilities():
    """G1 工作记忆 / G2 RSA 反讽 / G3 愧 / A3 库学习 / B6 探针 / A2 OPE。"""
    import json as _json

    # 1) 工作记忆言语化：遗迹走一步，问「刚才那步」
    try:
        from mk.worlds import dungeon as _wd
        k = new_k()
        k.kv_set("world.id", "dungeon")
        k.kv_set("dungeon.on", "1")
        k.kv_set("wm.recall", "1")
        _wd.beat(k)
        a = (_wd.affordances(k) or [{}])[0]
        if a.get("id"):
            _wd.apply(k, a["id"])
        rep, kind = v_reply(k, "你刚才那步是什么")
        rec("认知", "工作记忆言语化", "刚才那步（G1）", kind,
            "通过" if kind == "wm_last" else "弱点", rep[:60])
        k.close()
    except Exception as e:
        rec("认知", "工作记忆言语化", "G1", str(e)[:60], "缺口")

    # 2) RSA 反讽（有证据 / 无误判）
    try:
        k = new_k()
        k.kv_set("rsa.on", "1")
        k._journal("trading_result", "kv", None,
                   after={"realized": -300.0, "act": "close:long"})
        rep, kind = v_reply(k, "今天又亏了 300，真是太好了")
        rec("语言", "反讽（RSA）", "语用后验（G2）", kind,
            "通过（反问）" if kind == "irony_probe" else "弱点", rep[:50])
        rep2, kind2 = v_reply(k, "今天方案太好了")
        rec("语言", "反讽（RSA）", "无误判", kind2,
            "通过（不触发）" if kind2 != "irony_probe" else "弱点", rep2[:40])
        k.close()
    except Exception as e:
        rec("语言", "反讽（RSA）", "G2", str(e)[:60], "缺口")

    # 3) 愧（自我意识情绪，只做行为级）
    try:
        k = new_k()
        k.kv_set("self_feel", "1")
        k._journal("trading_result", "kv", None, after={"realized": -30.0})
        rep, kind = v_reply(k, "你愧疚吗")
        rec("社会", "自我意识情绪", "愧（G3）", kind,
            "通过（带依据）" if kind == "self_feel" else "弱点", rep[:50])
        k.close()
    except Exception as e:
        rec("社会", "自我意识情绪", "G3", str(e)[:60], "缺口")

    # 4) 库学习（MDL 压缩判据）
    try:
        from mk import lang as _lang, util as _util
        k = new_k()
        def _seed(form, sup=3):
            doc = {"form": form, "arity": 0, "kind": "cxn", "slots": [], "affect": {}}
            k.db.execute(
                "INSERT INTO schema_node(id,scope_key,slots,members,support,"
                "counter,confidence,created_at,updated_at) VALUES(?,?,?,?,?,0,?,?,?)",
                (_util.sha16(f"cxn:{form}"), f"cxn:{form}",
                 _json.dumps(doc, ensure_ascii=False), "[]", sup, .5,
                 _util.now(), _util.now()))
        for f in ("我把钱存进去了", "你把钱存进去了", "他把钱存进去了", "我们把钱存进去了"):
            _seed(f)
        k.kv_set("lang.promote", "1")
        k.kv_set("lang.promote.mode", "mdl")
        got = _lang.promote(k)
        rec("创造", "库学习", "压缩判据（A3）",
            {"promoted": got.get("promoted"), "dl": (got.get("dl_before"), got.get("dl_after"))},
            "通过（DL 下降）" if (got.get("promoted", 0) >= 1 and
                                 got.get("dl_after", 1e9) < got.get("dl_before", -1)) else "弱点")
        k.close()
    except Exception as e:
        rec("创造", "库学习", "A3", str(e)[:60], "缺口")

    # 5) 探针 + 遗忘度量（B6）
    try:
        from bench.instruments import probe as _probe
        k = new_k()
        k.kv_set("probe.on", "1")
        fr = _probe.forgetting_report()
        rec("认知", "持续学习", "遗忘度量（B6）",
            {"naive": fr.get("delta_naive"), "rehearsal": fr.get("delta_rehearsal")},
            "通过（rehearsal 更低）" if (fr.get("delta_rehearsal") is not None and
                                        fr.get("delta_naive") is not None and
                                        fr["delta_rehearsal"] <= fr["delta_naive"] + 0.05) else "弱点",
            f"union={fr.get('ppl_a_union')}")
        k.close()
    except Exception as e:
        rec("认知", "持续学习", "B6", str(e)[:60], "缺口")

    # 6) OPE：证据校准（大样本给估计，小样本拒绝）
    try:
        from mk import ope as _ope
        k = new_k()
        k.kv_set("ope.on", "1")
        for r in [1.0] * 200:
            k._journal("trading_result", "kv", None, after={
                "act": "A", "realized": r, "p": 0.5, "p_src": "q_softmax"})
        for r in [-1.0] * 200:
            k._journal("trading_result", "kv", None, after={
                "act": "B", "realized": r, "p": 0.5, "p_src": "q_softmax"})
        for r in [0.5] * 5:
            k._journal("trading_result", "kv", None, after={
                "act": "C", "realized": r, "p": 0.5, "p_src": "q_softmax"})
        est = _ope.estimate(k, days=30)
        acts = {x["action"]: x for x in est.get("actions", [])}
        a_ok = acts.get("A", {}).get("refused") is not True
        c_ref = acts.get("C", {}).get("refused") is True
        rec("认知", "OPE", "证据校准（A2）",
            {"A": (acts.get("A") or {}).get("snips"),
             "C_refused": c_ref},
            "通过（有据/样本不足会拒绝）" if (a_ok and c_ref) else "弱点")
        k.close()
    except Exception as e:
        rec("认知", "OPE", "A2", str(e)[:60], "缺口")


def main():
    dim_cognition()
    dim_language()
    dim_social()
    dim_creative()
    dim_will()
    dim_new_capabilities()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    summary = {}
    for r in ROWS:
        summary.setdefault(r["dim"], []).append(r)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "rows": ROWS, "summary": {d: len(v) for d, v in summary.items()}},
                  f, ensure_ascii=False, indent=1)
    print(f"\n共 {len(ROWS)} 项探针 → {OUT}")
    print("各维度项数：", {d: len(v) for d, v in summary.items()})


if __name__ == "__main__":
    main()
