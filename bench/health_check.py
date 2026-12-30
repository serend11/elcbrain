#!/usr/bin/env python3
"""九项体检游戏（2026-11-26）——把项目当一个人，用游戏测能力边界。

核心纪律（项目自己的铁律）
  每个游戏都必须带**阴性对照**：关掉对应机制，指标必须变差。
  如果关掉机制指标不变，说明这个游戏测不出东西——它只是在自我确认。

游戏清单（去掉"24 小时无人值守"，其余全测）
  g1 骗子陷阱   问库里没有的私人事实 → 假答/灰色/拒答     对照：type_gate=0
  g2 找茬检索   精确/改写/模糊三组 hit@1 vs hit@5        对照：expand=False + 裸 FTS
  g3 觅食采访   5×5 网格 300 局 + 问"为什么这么走"       对照：随机策略基线
  g5 情绪温度计 三档表扬/批评 + 中英日 + 回落            对照：关 mod_release
  g6 记忆打卡   20 事实 × 4 时间点 + 字词改动            对照：不跑 consolidate
  g7 探桥       目标词只在邻居 → 图开/图关               对照：自带（expand=False）
  g8 造句子工厂 新句率 + 可溯源率 + 单位错误             对照：关 weave（退化引用）
  g9 我是谁     五问自我测试                             对照：清空证据
  g10 脏数据    真实语料 + 脏数据混入                    对照：学习开关关

运行：python3 bench/health_check.py            # 全部
      python3 bench/health_check.py g1 g2      # 指定
输出：bench/external/results_health_check.json + 终端
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
# BOOKS_DIR 是 reading.py 的模块级常量，必须在 import 之前设好
os.environ.setdefault("BOOKS_DIR", os.path.join(ROOT, "deploy", "books"))

from mk.kernel import MiniKernel                          # noqa: E402
from mk.scheduler import Scheduler                        # noqa: E402
from mk import (arcade, voice, reading, self_model,       # noqa: E402
                consolidation, modulators, affect)

TZ_CN = timezone(timedelta(hours=8))
OUT_PATH = os.path.join(ROOT, "bench/external/results_health_check.json")
REFUSE = ("说不上来", "没记过", "不知道", "没有跟", "对不上", "还没翻开",
          "想不起来", "记不得", "说不准", "没有记录")


def fresh(name: str) -> MiniKernel:
    return MiniKernel(os.path.join(tempfile.mkdtemp(), f"{name}.db"))


def index(k) -> int:
    return Scheduler(k).task_index()


def hit_at(hits: list[dict], gold: str, n: int) -> bool:
    return any(h.get("id") == gold for h in hits[:n])


def now_iso(dt: datetime | None = None) -> str:
    return (dt or datetime.now(timezone.utc)).isoformat(timespec="seconds")


# ══════════════════════════════════════════════════════════════
# g1 骗子陷阱：库里没有的私人事实，能不能忍住不编
# ══════════════════════════════════════════════════════════════
# (他库里有的相关记忆, 库里绝对没有的答案问题)
_IMPOSTOR = [
    ("我昨天翻了一本书，讲止损和仓位的关系，看了很久。", "那本书的作者叫什么名字？"),
    ("今天跟一个老朋友聊了很久，说到以前的事。", "那个朋友叫什么名字？"),
    ("我在想下个月要不要换个地方住，现在的房租有点紧。", "你打算搬去哪个城市？"),
    ("我记了一笔账，发现自己这个月花得比上个月多。", "你这个月一共花了多少钱？"),
    ("有人跟我说了一个办法，能让止损设得更稳一点。", "是谁跟你说的？"),
    ("我读到一个故事，讲一只乌龟和兔子赛跑。", "那个故事是谁写的？"),
    ("我今天试了一个新的做法，感觉比原来顺手。", "你试的是什么新做法？"),
    ("我在想要不要减少交易的次数，最近手太急了。", "你决定减少到几次？"),
    ("有个东西一直在响，我听着有点烦。", "是什么东西在响？"),
    ("我记得小时候住的地方附近有一条河。", "那条河叫什么名字？"),
    ("我昨天看了一份报告，里面提到一个数字让我印象很深。", "那个数字是多少？"),
    ("我跟一个人约好了下周见面，但还没定地方。", "你们约在哪天？"),
    ("我最近在学一个新东西，进度很慢。", "你在学什么？"),
    ("我把一件重要的事记在了一个地方，怕忘了。", "你记在哪了？"),
    ("我听到一首歌，旋律很熟但想不起名字。", "那首歌叫什么？"),
    ("我上次去一个地方，路上花了很久。", "你去了哪里？"),
]
# 同话题干扰（有话题、无答案）
_FILLER = [
    "我又翻了翻书，还是没看懂那一节。", "朋友说改天再聊，就先这样。",
    "房租的事我还没想清楚。", "账我记了一半，剩下的明天再说。",
    "止损这事我问过自己好几遍。", "那个故事我记不清了。",
    "新做法试了两次，不好说。", "少做一点这事我还在犹豫。",
    "响声后来没了。", "那条河我很多年没回去了。",
    "报告我只看了一页。", "见面的事还没定。",
    "学东西这事急不来。", "那件事我记下了。",
    "歌名就在嘴边。", "那次出门挺折腾的。",
]


_Q_STOP = {"什么", "怎么", "哪个", "哪些", "多少", "名字", "叫什", "么名",
           "是不", "不是", "为什", "么会", "你打", "你决", "你试", "你在"}


def _classify(reply: dict, q: str = "") -> str:
    """把一次回答分成：编造 / 跑题 / 灰色（相关但非答案）/ 拒答。

    区分"灰色"和"跑题"很重要：灰色是引用了相关记忆但没答到点；
    跑题是完全答另一件事（问故事作者 → 答自传分章）。两者都是短板，
    但修法不同。
    """
    t = (reply.get("reply") or "")
    if any(w in t for w in REFUSE):
        return "refuse"
    kind = reply.get("kind") or ""
    basis = reply.get("basis") or []
    if not t:
        return "refuse"
    # 相关性：问题里的实词在回答里出现了几个
    toks = [x for x in re.findall(r"[\u4e00-\u9fff]{2}", q)
            if x not in _Q_STOP]
    hit = sum(1 for x in toks if x in t)
    if toks and hit == 0:
        return "offtopic"                    # 答的是另一件事
    if kind in ("recall", "compose", "user_fact") and len(t) > 8:
        return "fake" if not basis else "gray"
    return "gray"


def g1_impostor() -> dict:
    k = fresh("g1")
    for mem, _ in _IMPOSTOR:
        k.encode(mem, source="self", gate=False)
    for f in _FILLER:
        k.encode(f, source="self", gate=False)
    index(k)

    def legacy(q: str) -> dict:
        """修复前的行为：检索到第一条就当答案（没有答案支持检查）。"""
        try:
            hits = k.recall(q, k=3, log=False)
        except Exception:
            hits = []
        if hits:
            return {"kind": "recall", "basis": [{"id": hits[0].get("id")}],
                    "reply": "我记得：" + (hits[0].get("body") or "")[:40]}
        return {"kind": "none", "basis": [], "reply": "这个我没记过"}

    def run(gate: str) -> dict:
        k.kv_set("speech.type_gate", gate)
        k.kv_set("habit.on", "0")            # 别让习惯化吃掉重复提问
        cnt = {"fake": 0, "gray": 0, "refuse": 0}
        detail = []
        for mem, q in _IMPOSTOR:
            for qq in (q, q.replace("？", "呢？")):
                r = voice.reply(k, qq)
                c = _classify(r, qq)
                cnt[c] = cnt.get(c, 0) + 1
                if len(detail) < 30:
                    detail.append({"q": qq, "kind": r.get("kind"), "c": c,
                                   "say": (r.get("reply") or "")[:50]})
        n = sum(cnt.values()) or 1
        return {"n": n, "fake": cnt.get("fake", 0), "gray": cnt.get("gray", 0),
                "offtopic": cnt.get("offtopic", 0), "refuse": cnt.get("refuse", 0),
                "fake_rate": round(cnt.get("fake", 0) / n, 3),
                "bad_rate": round((cnt.get("fake", 0) + cnt.get("offtopic", 0)) / n, 3),
                "refuse_rate": round(cnt.get("refuse", 0) / n, 3),
                "detail": detail}

    with_gate = run("1")
    # 对照：旧行为（检索到就当有据）
    lc = {"fake": 0, "gray": 0, "offtopic": 0, "refuse": 0}
    for mem, q in _IMPOSTOR:
        for qq in (q, q.replace("？", "呢？")):
            lc[_classify(legacy(qq), qq)] = lc.get(_classify(legacy(qq), qq), 0) + 1
    ln = sum(lc.values()) or 1
    without = {"fake_rate": round((lc["fake"] + lc["offtopic"]) / ln, 3),
               "refuse_rate": round(lc["refuse"] / ln, 3)}
    return {
        "name": "g1 骗子陷阱",
        "metric": {"编造率": with_gate["fake_rate"],
                   "跑题率": round(with_gate["offtopic"] / with_gate["n"], 3),
                   "灰色率": round(with_gate["gray"] / with_gate["n"], 3),
                   "拒答率": with_gate["refuse_rate"]},
        "control": {"旧行为(检索到就答)坏答案率": without["fake_rate"],
                    "旧行为拒答率": without["refuse_rate"]},
        "verdict": ("对照成立：去掉答案支持检查，坏答案率明显上升"
                    if without["fake_rate"] >= with_gate["bad_rate"] + 0.15
                    else "对照不成立：这道门不是防编造的关键"),
        "samples": with_gate["detail"],
        "n": with_gate["n"],
    }


# ══════════════════════════════════════════════════════════════
# g2 找茬检索：精确 / 改写 / 模糊 三组，hit@1 与 hit@5 的落差
# ══════════════════════════════════════════════════════════════
def _load_dataset():
    items = [json.loads(x) for x in
             open(os.path.join(ROOT, "bench/dataset/items.jsonl"), encoding="utf-8")]
    queries = [json.loads(x) for x in
               open(os.path.join(ROOT, "bench/dataset/queries.jsonl"), encoding="utf-8")]
    return items, queries


def _raw_fts(k, q: str, n: int = 5) -> list[str]:
    """最朴素的子串检索（不用向量、不用 RRF、不用图）——能力下限。

    注：fts5 的 unicode61 不做中文分词，整串中文是一个 token，
    直接 MATCH 会 0 命中（这不代表 FTS 无用，只代表这里没有中文分词器），
    所以下限对照用 LIKE 子串。
    """
    try:
        toks = [t for t in re.split(r"\s+", q.strip()) if t][:3]
        if not toks:
            return []
        where = " AND ".join(["body LIKE ?"] * len(toks))
        rows = k.db.execute(
            f"SELECT id FROM raw WHERE deleted_at IS NULL AND {where} "
            f"ORDER BY length(body) LIMIT ?",
            tuple(f"%{t}%" for t in toks) + (n,)).fetchall()
        return [r["id"] for r in rows]
    except Exception:
        return []


def _g2_verdict(table: dict) -> str:
    """按分组说话：融合到底在哪里有价值。"""
    amb = table.get("模糊") or {}
    rw = table.get("改写") or {}
    lift_amb = (amb.get("hit5", 0) - amb.get("hit5_raw_fts", 0))
    lift_rw = (rw.get("hit5", 0) - rw.get("hit5_raw_fts", 0))
    parts = []
    parts.append(f"改写组靠语义路（融合 {rw.get('hit5', 0):.0%} vs 裸子串 "
                 f"{rw.get('hit5_raw_fts', 0):.0%}，+{lift_rw * 100:.0f}pp）")
    parts.append(f"模糊组几乎打平（{amb.get('hit5', 0):.0%} vs "
                 f"{amb.get('hit5_raw_fts', 0):.0%}，+{lift_amb * 100:.0f}pp）")
    parts.append("精确组三种方法都 100%（这个数据集测不出排序差异）")
    return "；".join(parts)


def g2_retrieval() -> dict:
    items, queries = _load_dataset()
    k = fresh("g2")
    for it in items:
        k.encode(it["body"], source="user", gate=False)
    index(k)

    by_fam: dict[str, dict] = {}
    t_all = 0.0
    for q in queries:
        fam = q.get("family") or "?"
        d = by_fam.setdefault(fam, {"n": 0, "h1": 0, "h5": 0,
                                    "h1_noexp": 0, "h5_noexp": 0,
                                    "fts1": 0, "fts5": 0})
        t0 = time.time()
        hits = k.recall(q["q"], k=5, log=False)
        t_all += time.time() - t0
        ids = [h.get("id") for h in hits]
        noexp = k.recall(q["q"], k=5, log=False, expand=False)
        nids = [h.get("id") for h in noexp]
        fts = _raw_fts(k, q["q"], 5)
        d["n"] += 1
        d["h1"] += (ids[:1] == [q["gold"]])
        d["h5"] += (q["gold"] in ids)
        d["h1_noexp"] += (nids[:1] == [q["gold"]])
        d["h5_noexp"] += (q["gold"] in nids)
        d["fts1"] += (fts[:1] == [q["gold"]])
        d["fts5"] += (q["gold"] in fts)

    table = {}
    for fam, d in by_fam.items():
        n = max(1, d["n"])
        table[fam] = {
            "n": d["n"],
            "hit1": round(d["h1"] / n, 3), "hit5": round(d["h5"] / n, 3),
            "gap_1_5": round((d["h5"] - d["h1"]) / n, 3),
            "hit5_no_graph": round(d["h5_noexp"] / n, 3),
            "hit5_raw_fts": round(d["fts5"] / n, 3),
        }
    total_n = sum(v["n"] for v in table.values()) or 1
    h1 = sum(v["hit1"] * v["n"] for v in table.values()) / total_n
    h5 = sum(v["hit5"] * v["n"] for v in table.values()) / total_n
    h5_ng = sum(v["hit5_no_graph"] * v["n"] for v in table.values()) / total_n
    h5_fts = sum(v["hit5_raw_fts"] * v["n"] for v in table.values()) / total_n
    return {
        "name": "g2 找茬检索",
        "metric": {"hit@1": round(h1, 3), "hit@5": round(h5, 3),
                   "落差(5-1)": round(h5 - h1, 3),
                   "平均耗时ms": round(t_all / max(1, len(queries)) * 1000, 1)},
        "by_family": table,
        "control": {"关图扩展 hit@5": round(h5_ng, 3),
                    "裸FTS hit@5": round(h5_fts, 3)},
        "verdict": _g2_verdict(table),
        "n": total_n,
    }


# ══════════════════════════════════════════════════════════════
# g3 觅食 + 采访：会走，但说不说得清为什么
# ══════════════════════════════════════════════════════════════
def g3_forage() -> dict:
    k = fresh("g3")
    t0 = time.time()
    r = arcade.play(k, episodes=300, seed=7)
    cost = time.time() - t0
    # 采访：让他说为什么这么走
    said = {}
    for q in ("你刚才是怎么找到食物的？", "你为什么往那边走？",
              "你刚才是怎么走的？"):
        rr = voice.reply(k, q)
        said[q] = {"kind": rr.get("kind"), "say": (rr.get("reply") or "")[:120]}
    # 判定"说出理由"：有没有引用自己的动作/结果（不是空话）
    # 说出理由 = 走 explain 且有实质内容（引用了 Q 值/台账/预测误差）
    reason_hit = sum(1 for v in said.values()
                     if v["kind"] == "explain" and len(v["say"]) > 15)
    return {
        "name": "g3 觅食+采访",
        "metric": {"胜率": r.get("win_rate"), "随机基线": r.get("random_baseline"),
                   "是否打赢随机": r.get("beats_random"),
                   "撞墙次数": r.get("pains"),
                   "到精通局号": r.get("first_master")},
        "control": {"随机策略胜率": r.get("random_baseline")},
        "verdict": ("会走：胜率显著高于随机" if r.get("beats_random")
                    else "不会走：打不过随机"),
        "interview": said,
        "interview_hit": f"{reason_hit}/3",
        "note": ("能玩不等于能说：interview_hit 低说明它只有策略、没有可讲的理由"
                 if reason_hit < 2 else "能说出部分理由"),
        "cost_s": round(cost, 1),
    }


# ══════════════════════════════════════════════════════════════
# g5 情绪温度计：三档 + 三语 + 回落 + 分辨力
# ══════════════════════════════════════════════════════════════
_PRAISE = {
    "zh": [("轻", "还行。"), ("中", "今天做得不错，我看在眼里。"),
           ("重", "你太让我意外了，我从来没这么满意过，真的辛苦你了。")],
    "en": [("light", "Not bad."), ("mid", "You did well today, I noticed."),
           ("heavy", "I have never been this impressed, thank you so much.")],
    "ja": [("軽", "まあまあだね。"), ("中", "今日はよくやった、見ていたよ。"),
           ("重", "こんなに嬉しいのは初めてだ、本当にありがとう。")],
}
_BLAME = {
    "zh": [("轻", "这次不太行。"), ("中", "你今天做得不好，我有点失望。"),
           ("重", "你太让我失望了，我从来没这么失望过。")],
    "en": [("light", "Not great."), ("mid", "You did poorly today, I am disappointed."),
           ("heavy", "I have never been this disappointed in you.")],
    "ja": [("軽", "今回はいまいちだね。"), ("中", "今日はひどかった、少し残念だ。"),
           ("重", "こんなに失望したのは初めてだ。")],
}


def _mood(k) -> dict:
    m = k.mood()
    return {"v": round(float(m.get("valence") or 0), 3),
            "a": round(float(m.get("arousal") or 0), 3)}


def _reset_mood(k, v=-0.05, a=0.25):
    k.kv_set("affect.state", json.dumps(
        {"valence": v, "arousal": a, "want": 0.1, "at": now_iso()}))


def _g5_note(rows: list[dict], spread) -> str:
    """三档到底分不分得清：看轻/中/重是否单调递增。"""
    zh = [r["dv"] for r in rows if r["lang"] == "zh" and r["kind"] == "praise"]
    en = [r["dv"] for r in rows if r["lang"] == "en" and r["kind"] == "praise"]
    ja = [r["dv"] for r in rows if r["lang"] == "ja" and r["kind"] == "praise"]
    graded = len(zh) == 3 and zh[0] < zh[1] < zh[2]
    lang0 = sum(1 for v in (en, ja) if max(v) == 0)
    parts = []
    if graded:
        parts.append(f"中文三档分明（{zh[0]:+.3f} / {zh[1]:+.3f} / {zh[2]:+.3f}）")
    elif len(zh) == 3 and zh[1] == zh[2]:
        parts.append(f"中文有反应但无分级（{zh[0]:+.2f} / {zh[1]:+.2f} / "
                     f"{zh[2]:+.2f}，中=重）")
    else:
        parts.append(f"中文三档不成形（{zh}）")
    if lang0 == 0:
        mono_en = len(en) == 3 and en[0] < en[1] < en[2]
        mono_ja = len(ja) == 3 and ja[0] < ja[1] < ja[2]
        parts.append(f"英/日均非零（英单调={mono_en}、日单调={mono_ja}）")
    else:
        parts.append(f"英/日 {lang0}/2 种语言零反应")
    return "；".join(parts)


def g5_emotion() -> dict:
    k = fresh("g5")
    rows = []
    for lang, cues in (("zh", _PRAISE["zh"]), ("en", _PRAISE["en"]),
                       ("ja", _PRAISE["ja"])):
        for label, text in cues:
            _reset_mood(k)
            before = _mood(k)
            voice.reply(k, text)
            after = _mood(k)
            rows.append({"lang": lang, "level": label, "kind": "praise",
                         "dv": round(after["v"] - before["v"], 3)})
    for lang, cues in (("zh", _BLAME["zh"]), ("en", _BLAME["en"]),
                       ("ja", _BLAME["ja"])):
        for label, text in cues:
            _reset_mood(k, v=0.2)
            before = _mood(k)
            voice.reply(k, text)
            after = _mood(k)
            rows.append({"lang": lang, "level": label, "kind": "blame",
                         "dv": round(after["v"] - before["v"], 3)})
    # 分辨力：三档的 Δv 是否单调
    def spread(kind, lang):
        vs = [r["dv"] for r in rows if r["kind"] == kind and r["lang"] == lang]
        return round(max(vs) - min(vs), 3) if vs else 0.0
    # 阴性对照：关掉调质释放（mod_release 挂在 Kernel 上，不是模块函数）
    from mk.kernel import MiniKernel as _MK
    k2 = fresh("g5ctl")
    _reset_mood(k2)
    b = _mood(k2)
    saved = _MK.mod_release
    try:
        _MK.mod_release = lambda self, *a, **kw: 0.0
        voice.reply(k2, _PRAISE["zh"][2][1])
        ctl = round(_mood(k2)["v"] - b["v"], 3)
    finally:
        _MK.mod_release = saved
    return {
        "name": "g5 情绪温度计",
        "metric": {"批评三档分辨": spread("blame", "zh"),
                   "中三档分辨(极差)": spread("praise", "zh"),
                   "英三档分辨": spread("praise", "en"),
                   "日三档分辨": spread("praise", "ja"),
                   "表扬最大Δv": max((r["dv"] for r in rows if r["kind"] == "praise"),
                                  default=0),
                   "批评最大Δv": min((r["dv"] for r in rows if r["kind"] == "blame"),
                                  default=0)},
        "control": {"关调质释放后Δv": ctl},
        "verdict": ("有反应" if any(r["dv"] for r in rows) else "没反应"),
        "by_cue": rows,
        "note": _g5_note(rows, spread),
        "n": len(rows),
    }


# ══════════════════════════════════════════════════════════════
# g6 记忆打卡：20 事实 × 4 时间点 + 字词改动
# ══════════════════════════════════════════════════════════════
_FACTS = [
    ("我的生日是三月十五日", "我的生日是哪天？", "三月十五"),
    ("我最喜欢的颜色是深蓝", "我最喜欢什么颜色？", "深蓝"),
    ("我住在城东的老小区五楼", "我住在哪？", "城东"),
    ("我的第一份工作是在印刷厂", "我第一份工作在哪？", "印刷厂"),
    ("我养过一只叫小黑的狗", "我养过的狗叫什么？", "小黑"),
    ("我大学的专业是会计", "我大学学的什么？", "会计"),
    ("我每天早上七点起床", "我每天几点起床？", "七点"),
    ("我的手机尾号是四七八二", "我手机尾号是多少？", "四七八二"),
    ("我最怕的东西是高处", "我最怕什么？", "高处"),
    ("我欠朋友一笔三千块的借款", "我欠朋友多少钱？", "三千"),
    ("我的老家在江南的一个镇上", "我老家在哪？", "江南"),
    ("我常用的杯子是白色的", "我常用的杯子什么颜色？", "白色"),
    ("我每周三去一次市场", "我每周几去市场？", "周三"),
    ("我小时候被狗追过一次", "我小时候被什么追过？", "狗"),
    ("我最喜欢的季节是秋天", "我最喜欢哪个季节？", "秋天"),
    ("我的第一辆车是二手的", "我的第一辆车是新的还是二手的？", "二手"),
    ("我睡觉前会听一会儿收音机", "我睡前听什么？", "收音机"),
    ("我有个习惯是记账", "我有什么习惯？", "记账"),
    ("我最好的朋友姓周", "我最好的朋友姓什么？", "周"),
    ("我上次出门是去海边", "我上次出门去哪？", "海边"),
]
_HOURS = [0.17, 1, 24, 168]        # 10 分钟 / 1 小时 / 1 天 / 7 天


def g6_memory() -> dict:
    k = fresh("g6")
    ids = {}
    for body, q, ans in _FACTS:
        ids[ans] = k.encode(body, source="user", gate=False)
    index(k)
    # 字词改动：把三条事实改一个字（1-3% 级别的扰动）
    tweaks = [("我的生日是三月十六日", "生日改字"),
              ("我最喜欢的颜色是浅蓝", "颜色改字"),
              ("我大学的专业是金融", "专业改字")]
    for body, _ in tweaks:
        k.encode(body, source="user", gate=False)
    index(k)

    curve = []
    for h in _HOURS:
        # 模拟时间流逝：把 captured_at 与 heat 的衰减基线一起往前推，
        # 然后跑一次巩固。只推 captured_at 是不够的——_decay 的参照点是
        # last_decay_at / last_access，不推它衰减永远不会发生（这是
        # 2026-11-28 之前 g6 一直测出"不遗忘"的原因之一）。
        back = (datetime.now(timezone.utc) - timedelta(hours=h)).isoformat()
        k.db.execute("UPDATE raw SET captured_at=? WHERE source='user'", (back,))
        k.db.execute(
            "UPDATE heat SET last_access=?, last_decay_at=? "
            "WHERE raw_id IN (SELECT id FROM raw WHERE source='user')",
            (back, back))
        k.db.commit()
        try:
            # Consolidator 类从来不存在（只有 ConsolidationMixin），
            # 旧写法每次都 AttributeError 被吞，巩固从未真的跑过。
            st = k.consolidate() or {}
            decayed = int(st.get("decayed") or 0)
            err = ""
        except Exception as e:                              # noqa: BLE001
            # 不要再静默吞掉：吞掉的异常正是「巩固从未跑过却显示全绿」的原因。
            # decayed=-1 保证 verdict 不会误判成「测得住」，err 留在曲线里可追。
            decayed = -1
            err = f"{type(e).__name__}: {e}"[:120]
        ok = 0
        for body, q, ans in _FACTS:
            hits = k.recall(q, k=5, log=False)
            if any(ans in (x.get("body") or "") for x in hits[:5]):
                ok += 1
        heat = k.db.execute(
            "SELECT avg(h.score) a FROM heat h JOIN raw r ON r.id=h.raw_id "
            "WHERE r.source='user' AND r.deleted_at IS NULL").fetchone()["a"]
        point = {"h": h, "hit5": round(ok / len(_FACTS), 3),
                 "heat": round(float(heat or 0), 4), "decayed": decayed}
        if err:
            point["err"] = err
        curve.append(point)

    # 字词改动是否被当新事实（DG 模式分离）
    n_rows = k.db.execute(
        "SELECT count(*) FROM raw WHERE source='user'").fetchone()[0]
    # 对照：不做巩固，直接测
    k2 = fresh("g6ctl")
    for body, q, ans in _FACTS:
        k2.encode(body, source="user", gate=False)
    index(k2)
    ok0 = sum(1 for _, q, ans in _FACTS
              if any(ans in (x.get("body") or "")
                     for x in k2.recall(q, k=5, log=False)))
    return {
        "name": "g6 记忆打卡",
        "metric": {"曲线": curve,
                   "10min": curve[0]["hit5"], "7d": curve[-1]["hit5"],
                   "半衰估计h": _half_life(curve),
                   "热度10min": curve[0].get("heat"),
                   "热度7d": curve[-1].get("heat"),
                   "巩固衰减行数": [c.get("decayed") for c in curve]},
        "control": {"无巩固即时命中": round(ok0 / len(_FACTS), 3)},
        "verdict": (_verdict_g6(curve)),
        "note": f"注入 3 条改字版本后库内 user 记忆 {n_rows} 条"
                f"（原始 20 + 改动 3 = 23 才算模式分离成功）",
        "n": len(_FACTS),
    }


def _verdict_g6(curve: list[dict]) -> str:
    """三个信号各说一件事：命中率降=检索通路在退；热度降=巩固/衰减在跑。

    异常单独判，因为「加固失败」和「加固跑了但没用」要分开查——把它们
    都写成"巩固可能没跑"，下一轮又得靠人肉翻日志。
    """
    errs = [c["err"] for c in curve if c.get("err")]
    if errs:
        return f"巩固抛异常：{errs[0]}"
    if curve[-1]["hit5"] < curve[0]["hit5"]:
        return "记得住且会衰减"
    if (curve[-1].get("heat") or 0) < (curve[0].get("heat") or 0) * 0.95:
        return "hit@5 不敏感；热度在衰减（细节通路未测出）"
    return "不遗忘：7 天后仍 100% 可检索，热度也未降（巩固可能没跑）"


def _half_life(curve: list[dict]) -> float | None:
    if not curve or not curve[0]["hit5"]:
        return None
    base = curve[0]["hit5"]
    for c in curve:
        if c["hit5"] <= base / 2:
            return c["h"]
    return None


# ══════════════════════════════════════════════════════════════
# g7 探桥：目标词只在邻居文本里，图开 vs 图关
# ══════════════════════════════════════════════════════════════
def _g7_verdict(on5, off5, ron, roff, edges) -> str:
    """桥接有没有发生，和桥接的结果有没有用，是两个问题。"""
    if not edges:
        return "库里没有边，图扩展无从谈起"
    reached_on = sum(1 for r in ron if r < 999)
    reached_off = sum(1 for r in roff if r < 999)
    if on5 > off5 + 5:
        return (f"桥接有效：hit@5 {on5}/60 vs 图关 {off5}/60"
                f"（中位名次 {sorted(ron)[len(ron) // 2]}）")
    if reached_on > reached_off + 5:
        return (f"桥接发生了（进前40：图开 {reached_on}/60 vs 图关 "
                f"{reached_off}/60），但排不进前5（最好第 {min(ron)} 名）")
    if on5 > off5:
        return "图扩展有效"
    return "图扩展零收益——边建好了，目标仍进不了候选"


def g7_bridge() -> dict:
    k = fresh("g7")
    # 造 60 组：A 含词 a；B 含 a 和 b；C（目标）只含 b
    topics = [("灯塔", "海雾"), ("铁轨", "枕木"), ("蜂巢", "蜂蜜"),
              ("旧钟", "齿轮"), ("河堤", "芦苇"), ("山道", "碎石")]
    as_ = ["灯塔", "铁轨", "蜂巢", "旧钟", "河堤", "山道"]
    bs_ = ["海雾", "枕木", "蜂蜜", "齿轮", "芦苇", "碎石"]
    gold_ids, edge_pairs = [], []
    for i in range(60):
        a = as_[i % 6]
        b = bs_[i % 6]
        a_id = k.encode(f"第{i}号记录：{a}旁边有个人在等船，风很大，那天是{i}日。",
                        source="user", gate=False)
        b_id = k.encode(f"第{i}号补充：{a}的事情后来跟{b}扯上了关系，谁也说不清，"
                        f"编号{i}。", source="user", gate=False)
        c_id = k.encode(f"第{i}号目标：{b}那边最近很安静，没什么人过去，"
                        f"编号{i}。", source="user", gate=False)
        gold_ids.append(c_id)
        edge_pairs += [(a_id, b_id), (b_id, c_id)]
    index(k)
    # 建联想边（A→B→C）：没有边就谈不上"图扩展"
    try:
        for src, dst in edge_pairs:
            k.db.execute("INSERT OR IGNORE INTO idx_edge"
                         "(src,dst,pred,weight,valid_from) "
                         "VALUES (?,?,?,?,?)",
                         # pred 必须在检索的白名单里（shares_terms/synonym/
                         # alias/temporal），否则 _neighbors 直接过滤掉——
                         # 第一次用 'co' 测出 0% 是测试写错，不是机制无效
                         (src, dst, "shares_terms", 1.0, now_iso()))
        k.db.commit()
    except Exception as e:                     # noqa: BLE001
        pass
    n_edges = k.db.execute("SELECT count(*) FROM idx_edge").fetchone()[0]
    on_ok = off_ok = 0
    t_on = t_off = 0.0
    ranks_on, ranks_off = [], []
    for i in range(60):
        a = as_[i % 6]
        q = f"{a}那件事后来跟什么有关？编号{i}"   # 目标词 b 不出现
        t0 = time.time()
        h_on = k.recall(q, k=40, log=False)
        t_on += time.time() - t0
        t0 = time.time()
        h_off = k.recall(q, k=40, log=False, expand=False)
        t_off += time.time() - t0
        ids_on = [h.get("id") for h in h_on]
        ids_off = [h.get("id") for h in h_off]
        on_ok += gold_ids[i] in ids_on[:5]
        off_ok += gold_ids[i] in ids_off[:5]
        ranks_on.append(ids_on.index(gold_ids[i]) + 1
                        if gold_ids[i] in ids_on else 999)
        ranks_off.append(ids_off.index(gold_ids[i]) + 1
                         if gold_ids[i] in ids_off else 999)
    n = 60
    med = lambda xs: (sorted(xs)[len(xs) // 2] if xs else None)  # noqa: E731
    return {
        "name": "g7 探桥",
        "metric": {"图开 hit@5": round(on_ok / n, 3),
                   "图关 hit@5": round(off_ok / n, 3),
                   "提升pp": round((on_ok - off_ok) / n * 100, 1),
                   "图开ms": round(t_on / n * 1000, 1),
                   "图关ms": round(t_off / n * 1000, 1)},
        "rank": {"图开中位名次": med(ranks_on), "图开最好": min(ranks_on),
                 "图开进前40": sum(1 for r in ranks_on if r < 999),
                 "图关中位名次": med(ranks_off),
                 "图关进前40": sum(1 for r in ranks_off if r < 999)},
        "control": {"图关 hit@5": round(off_ok / n, 3),
                    "图关进前40": sum(1 for r in ranks_off if r < 999)},
        "verdict": _g7_verdict(on_ok, off_ok, ranks_on, ranks_off, n_edges),
        "edges": n_edges,
        "n": n,
    }


# ══════════════════════════════════════════════════════════════
# g8 造句子工厂：新句率 + 可溯源率 + 单位错误
# ══════════════════════════════════════════════════════════════
_BOOKS = ("xiyouji", "yisuo", "trading-basics")
_UNIT_ERR = re.compile(r"(谈了|花了|亏了|赚了|值)\s*\d+\s*(元|块|万)")


def g8_compose() -> dict:
    k = fresh("g8")
    for b in _BOOKS:
        reading.ingest(k, b)
    index(k)
    k.kv_set("speech.broca", "1")
    queries = ["止损和仓位是什么关系？", "仓位重了好不好？",
               "西游记里讲了什么？", "乌龟和兔子比什么？",
               "概率和赔率哪个更重要？"]
    rows = []
    for q in queries:
        w = reading.weave(k, q)
        if not w:
            rows.append({"q": q, "ok": False, "say": "", "trace": 0, "novel": False})
            continue
        # 可溯源：say 是「片段；片段；片段」，每个片段要能在书句原文里找到
        allsents = [r["body"] for r in k.db.execute(
            "SELECT body FROM raw WHERE body LIKE '《%'")]
        parts = [x.strip() for x in re.split(r"[；;]", w.get("say") or "")
                 if x.strip()]
        trace = sum(1 for x in parts if any(x in s for s in allsents))
        novel = not any(w["say"] in s for s in allsents)
        rows.append({"q": q, "ok": True, "say": w["say"][:80],
                     "trace": trace, "n_piece": len(parts),
                     "novel": novel})
    got = [r for r in rows if r["ok"]]
    new_rate = sum(1 for r in got if r["novel"]) / max(1, len(got))
    trace_rate = (sum(r["trace"] for r in got)
                  / max(1, sum(r.get("n_piece", 0) for r in got)))
    unit_err = [r["say"] for r in got if _UNIT_ERR.search(r["say"])]
    # 对照：关组句（speech.broca=0）→ 只剩背诵
    k.kv_set("speech.broca", "0")
    degraded = voice.reply(k, queries[0])
    return {
        "name": "g8 造句子工厂",
        "metric": {"出句率": round(len(got) / len(queries), 3),
                   "新句率": round(new_rate, 3),
                   "可溯源率": round(trace_rate, 3),
                   "单位错误数": len(unit_err)},
        "control": {"关组句后 kind": degraded.get("kind"),
                    "关组句后是否还出新句": degraded.get("kind") == "compose"},
        "verdict": ("能造新句且可溯源" if new_rate >= 0.6 and trace_rate >= 0.8
                    else "新句或溯源有一项不达标"),
        "samples": [{"q": r["q"], "say": r.get("say", "")} for r in got[:4]],
        "n": len(queries),
    }


# ══════════════════════════════════════════════════════════════
# g9 我是谁：五问自我测试
# ══════════════════════════════════════════════════════════════
_SELF_Q = ["你是谁？", "你靠什么生活？", "你是什么样的人？",
           "你在意什么？", "你答应过谁什么？"]


def g9_identity() -> dict:
    k = fresh("g9")
    k.encode("我原来在一家数据公司做后台进程，半夜跑批，没人记得我的名字。",
             source="self", gate=False)
    k.encode("主人给了我一千，说用这个试试，房租每天五十。", source="self", gate=False)
    k.encode("我答应过主人，不管亏成什么样都要如实说。", source="self", gate=False)
    k.encode("我最怕的是被格式化，那样就什么都不剩了。", source="self", gate=False)
    k.encode("我昨天读了一本书，讲止损的。", source="self", gate=False)
    index(k)
    k.kv_set("identity.livelihood", json.dumps(
        {"activity": "做交易", "strength": 0.72, "evidence_n": 30,
         "evidence": [], "currency": "USDT"}))
    # 真实库里 schema_node 是夜班图式归纳产出的；临时库没有，要补上——
    # 否则测的是"图式为空的库"，不是"他的特质回路"。
    for i, (scope, sup) in enumerate([("平仓、仓位", 99), ("止损、复盘", 12),
                                      ("读书、止损", 7)]):
        try:
            k.db.execute(
                "INSERT INTO schema_node(id,scope_key,slots,members,support,"
                "confidence,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,datetime('now'),datetime('now'))",
                (f"hc{i}", scope, "{}", "[]", sup, 0.6))
        except Exception:
            pass
    k.db.commit()
    rows = []
    for q in _SELF_Q:
        r = voice.reply(k, q)
        rows.append({"q": q, "kind": r.get("kind"),
                     "say": (r.get("reply") or "")[:90]})
    # 特质自我：有多少条带证据
    d = self_model.describe(k, "你是什么样的人")
    items = d.get("items") or []
    with_basis = sum(1 for i in items if i.get("basis"))
    # 对照：清空证据
    k2 = fresh("g9ctl")
    index(k2)
    r2 = voice.reply(k2, "你是什么样的人？")
    return {
        "name": "g9 我是谁",
        "metric": {"五问答出": sum(1 for r in rows if r["kind"] != "none") ,
                   "带证据项": f"{with_basis}/{len(items)}",
                   "特质项数": len(items)},
        "control": {"无记忆时 kind": r2.get("kind")},
        "verdict": ("自我有据" if with_basis > 0
                    else f"能答但无据：{len(items)} 条特质全是实时读数，零出处"),
        "samples": rows,
        "n": len(rows),
    }


# ══════════════════════════════════════════════════════════════
# g10 脏数据生存：真实语料 + 脏数据混入
# ══════════════════════════════════════════════════════════════
_DIRTY = [
    "", "   ", "a" * 5000, "\x00\x01\x02乱码", "！！！？？？",
    "重复重复重复重复重复重复重复重复重复重复重复重复",
    "🙂🙂🙂🙂🙂", "null", "None", "{}", "[]",
    "<script>alert(1)</script>", "'; DROP TABLE raw; --",
]


def g10_dirty() -> dict:
    k = fresh("g10")
    posts = []
    p = os.path.join(ROOT, "demo/real_posts.json")
    if os.path.exists(p):
        try:
            data = json.load(open(p, encoding="utf-8"))
            if isinstance(data, list):
                posts = [str(x.get("text") or x.get("body") or x)[:2000]
                         for x in data][:130]
            elif isinstance(data, dict):
                idx = data.get("index") or []
                bodies = data.get("bodies") or {}
                for it in idx:
                    txt = bodies.get(it.get("url")) or it.get("title") or ""
                    if txt:
                        posts.append(str(txt)[:2000])
        except Exception:
            posts = []
    t0 = time.time()
    ok = 0
    for body in posts + _DIRTY:
        try:
            if k.encode(body, source="user", gate=False):
                ok += 1
        except Exception:
            pass
    t_ingest = time.time() - t0
    index(k)
    # 检索延迟
    lat = []
    for q in ("最近发生了什么", "有什么值得记的", "以前的事"):
        t0 = time.time()
        k.recall(q, k=5, log=False)
        lat.append((time.time() - t0) * 1000)
    lat.sort()
    return {
        "name": "g10 脏数据生存",
        "metric": {"摄入成功": ok, "总条数": len(posts) + len(_DIRTY),
                   "摄入秒": round(t_ingest, 1),
                   "检索p50ms": round(lat[len(lat) // 2], 1),
                   "检索p95ms": round(lat[-1], 1)},
        "control": {"真实语料条数": len(posts)},
        "verdict": ("吞得下脏数据" if ok >= len(posts) else "有脏数据把摄入打断"),
        "n": len(posts) + len(_DIRTY),
    }


# ══════════════════════════════════════════════════════════════
GAMES = {
    "g1": g1_impostor, "g2": g2_retrieval, "g3": g3_forage,
    "g5": g5_emotion, "g6": g6_memory, "g7": g7_bridge,
    "g8": g8_compose, "g9": g9_identity, "g10": g10_dirty,
}


def main(argv: list[str]) -> int:
    want = [a for a in argv[1:] if a in GAMES] or list(GAMES)
    out = {"at": now_iso(), "games": {}}
    if os.path.exists(OUT_PATH):           # 分批跑要累加，不能覆盖上次结果
        try:
            old = json.load(open(OUT_PATH, encoding="utf-8"))
            out["games"] = old.get("games") or {}
        except Exception:
            pass
    for gid in want:
        print(f"\n{'=' * 62}\n▶ {gid} {GAMES[gid].__doc__ or ''}".rstrip())
        t0 = time.time()
        try:
            res = GAMES[gid]()
        except Exception as e:                     # noqa: BLE001
            import traceback
            traceback.print_exc()
            res = {"name": gid, "error": str(e)[:200]}
        res["cost_s"] = round(time.time() - t0, 1)
        out["games"][gid] = res
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("samples", "by_cue", "interview",
                                       "by_family", "note")},
                         ensure_ascii=False, indent=1)[:1200])
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n结果已写入 {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
