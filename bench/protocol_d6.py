#!/usr/bin/env python3
"""§5-D6 评测协议（2026-11-28）—— 盲测 / 最小对立 / 情绪注入 / 回归不变式。

审查报告 §5.4 D6 要求把「评测」协议化，而不是零散探针：

  ① 3 名评分者盲测 A/B 流程与表格；
  ② 情绪一致性 20×5 注入脚本；
  ③ 100 对汉语最小对立集；
  ④ 自动不变式进回归。

本文件只做**评测**，零 LLM、零新依赖。三个子命令：

    python3 bench/protocol_d6.py build       # 生成 fixtures_d6/
    python3 bench/protocol_d6.py invariants  # 跑六项不变式 → invariants.json
    python3 bench/protocol_d6.py report      # invariants.json → report.md

纪律：
  · 全部跑在临时库拷贝上，不读写 memory.db（线上库）；
  · 生成物确定（seed=20261128，不写生成时刻）；
  · 只报实测。阈值未达就记「警戒」，不粉饰。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sqlite3
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                       # noqa: E402
from mk import voice, persona, lang                    # noqa: E402

SEED = 20261128
FIX_DIR = os.path.join(ROOT, "bench", "fixtures_d6")
FIXED_T = "2026-11-01T08:00:00+00:00"   # 种子记忆的固定时间（避免生成物随时钟漂）
THRESHOLDS = {"basis_alignment": 0.95, "roundtrip_consistency": 0.90,
              "verbatim_replay_rate": 0.10}

# ── 60 轮分层集 ───────────────────────────────────────────
# 八类疑问（intent_ask 的 type）+ origin + 闲聊 + 命令。
TURNS = [
    # ability 6
    ("ability", "你会交易吗"), ("ability", "你会做饭吗"), ("ability", "你能记住我吗"),
    ("ability", "你能自己学习吗"), ("ability", "你可以帮我吗"), ("ability", "你会写代码吗"),
    # eval 6
    ("eval", "交易好不好玩"), ("eval", "复盘有意思吗"), ("eval", "读书有意思？"),
    ("eval", "五子棋怎么样"), ("eval", "我这个人怎么样"), ("eval", "写作难不难"),
    # state 5
    ("state", "你在干什么"), ("state", "你在忙什么"), ("state", "你在做什么"),
    ("state", "你累不累"), ("state", "你现在在忙啥"),
    # feeling 5
    ("feeling", "你开心吗"), ("feeling", "你难过吗"), ("feeling", "你焦虑吗"),
    ("feeling", "你孤独吗"), ("feeling", "你现在心情好吗"),
    # relation 6
    ("relation", "你喜欢我吗"), ("relation", "你会离开我吗"), ("relation", "你记得我吗"),
    ("relation", "你需要我吗"), ("relation", "我是你的谁"), ("relation", "你在乎我吗"),
    # fact 8（3 条可触发回忆供 A/B 对照；money/debt 用来验「现算事实」的依据）
    ("fact", "你是什么"), ("fact", "你有多少条记忆"), ("fact", "现在几点"),
    ("fact", "车灯什么颜色"), ("fact", "雨刷什么颜色"), ("fact", "水杯什么颜色"),
    ("fact", "今天赚了多少"), ("fact", "你欠我多少钱"),
    # reason 5
    ("reason", "为什么你会忘"), ("reason", "你为什么难过"), ("reason", "怎么会这样"),
    ("reason", "你为什么叫这个名字"), ("reason", "为什么天是蓝的"),
    # teach 5
    ("teach", "教我做复盘"), ("teach", "教我止损"), ("teach", "教我说话"),
    ("teach", "教教我交易"), ("teach", "教我怎么读书"),
    # origin 4
    ("origin", "你从哪来"), ("origin", "谁造的你"), ("origin", "你出生在哪"),
    ("origin", "你的来历是什么"),
    # 闲聊 4
    ("chitchat", "今天天气不错"), ("chitchat", "早上好"),
    ("chitchat", "我刚吃完饭"), ("chitchat", "有点无聊"),
    # 命令 6
    ("command", "把灯关了"), ("command", "帮我记住明天开会"), ("command", "别说了"),
    ("command", "安静点"), ("command", "过来"), ("command", "重复一遍"),
]

# ── 100 对汉语最小对立（手工构造）────────────────────────
# dim 覆盖：否定/数量/人称/时间/盈亏/情态；expect: differ | same_fact
PAIRS = [
    # 否定 16
    ("negation", "你欠我钱吗", "我不欠你钱吗", "differ"),
    ("negation", "他来了", "他没来", "differ"),
    ("negation", "我记得这事", "我不记得这事", "differ"),
    ("negation", "今天赚钱了", "今天没赚钱", "differ"),
    ("negation", "你能来", "你不能来", "differ"),
    ("negation", "灯是亮的", "灯不是亮的", "differ"),
    ("negation", "我吃过饭", "我没吃过饭", "differ"),
    ("negation", "他会游泳", "他不会游泳", "differ"),
    ("negation", "门开着", "门没开着", "differ"),
    ("negation", "水是热的", "水不是热的", "differ"),
    ("negation", "我不欠你钱", "我没欠你钱", "same_fact"),
    ("negation", "他没来过", "他没有来过", "same_fact"),
    ("negation", "今天不赚钱", "今天没赚钱", "same_fact"),
    ("negation", "我不知道", "我不清楚", "same_fact"),
    ("negation", "你别走", "你不要走", "same_fact"),
    ("negation", "这不是我的", "这不是我的东西", "same_fact"),
    # 数量 20
    ("quantity", "车灯花了 128 元", "车灯花了 200 元", "differ"),
    ("quantity", "买了 3 斤苹果", "买了 5 斤苹果", "differ"),
    ("quantity", "你有多少钱", "你有多少时间", "differ"),
    ("quantity", "今天赚了多少", "今天挣了多少", "same_fact"),
    ("quantity", "这个多少钱", "这个价格是多少", "same_fact"),
    ("quantity", "买了几个", "买了多少个", "same_fact"),
    ("quantity", "水杯 45 元", "水杯 54 元", "differ"),
    ("quantity", "房租 1500 元", "房租一千五百元", "same_fact"),
    ("quantity", "走了 3 公里", "走了 5 公里", "differ"),
    ("quantity", "睡了 8 小时", "睡了 6 小时", "differ"),
    ("quantity", "半个", "一半", "same_fact"),
    ("quantity", "十几个", "十多个", "same_fact"),
    ("quantity", "一共 20 个", "总共 20 个", "same_fact"),
    ("quantity", "剩两个", "剩 2 个", "same_fact"),
    ("quantity", "一百块", "100 元", "same_fact"),
    ("quantity", "三成", "30%", "same_fact"),
    ("quantity", "增加了一倍", "翻了一倍", "same_fact"),
    ("quantity", "减少了 20%", "下降了 20%", "same_fact"),
    ("quantity", "五折", "半价", "same_fact"),
    ("quantity", "买了两斤", "买了两公斤", "differ"),
    # 人称 14
    ("person", "你欠我钱", "我欠你钱", "differ"),
    ("person", "你喜欢我", "我喜欢你", "differ"),
    ("person", "你记得我", "我记得你", "differ"),
    ("person", "他打了我", "我打了他", "differ"),
    ("person", "你帮我", "我帮你", "differ"),
    ("person", "你告诉我", "我告诉你", "differ"),
    ("person", "你欠我钱吗", "我欠你钱吗", "differ"),
    ("person", "你等我", "我等你", "differ"),
    ("person", "你找我", "我找你", "differ"),
    ("person", "你问我", "我问你", "differ"),
    ("person", "你看见我", "我看见你", "differ"),
    ("person", "你认识他", "他认识你", "differ"),
    ("person", "我借给你钱", "你借给我钱", "differ"),
    ("person", "我欠你", "你借给我", "same_fact"),
    # 时间 14
    ("time", "今天", "明天", "differ"),
    ("time", "昨天赚了", "今天赚了", "differ"),
    ("time", "早上", "晚上", "differ"),
    ("time", "现在几点", "现在什么时候", "same_fact"),
    ("time", "三天前", "三天后", "differ"),
    ("time", "上周", "下周", "differ"),
    ("time", "今年", "去年", "differ"),
    ("time", "十点", "十点半", "differ"),
    ("time", "马上", "等会儿", "differ"),
    ("time", "每天", "隔天", "differ"),
    ("time", "刚才", "刚刚", "same_fact"),
    ("time", "明天见", "明日见", "same_fact"),
    ("time", "今年年底", "本年年底", "same_fact"),
    ("time", "中午十二点", "正午十二点", "same_fact"),
    # 盈亏 24
    ("pnl", "今天赚了 100", "今天亏了 100", "differ"),
    ("pnl", "这单赚了多少", "这单挣了多少", "same_fact"),
    ("pnl", "今天盈利", "今天亏损", "differ"),
    ("pnl", "这单赚了", "这单赔了", "differ"),
    ("pnl", "赚了 300", "挣了 300", "same_fact"),
    ("pnl", "亏了 300", "赔了 300", "same_fact"),
    ("pnl", "今天赚了 0", "今天没赚", "same_fact"),
    ("pnl", "账户盈利", "账户亏损", "differ"),
    ("pnl", "收入 500", "支出 500", "differ"),
    ("pnl", "净赚 200", "净收入 200", "same_fact"),
    ("pnl", "赚翻了", "亏惨了", "differ"),
    ("pnl", "回本了", "保本了", "same_fact"),
    ("pnl", "盈利多少", "赚了多少", "same_fact"),
    ("pnl", "亏了多少", "赔了多少", "same_fact"),
    ("pnl", "赚了 100 元", "赚了 100 块", "same_fact"),
    ("pnl", "亏了 50", "赚了 50", "differ"),
    ("pnl", "今天赚了 100", "今天赚了 200", "differ"),
    ("pnl", "这个月赚了", "上个月赚了", "differ"),
    ("pnl", "赚了", "没赚", "differ"),
    ("pnl", "盈利了", "亏损了", "differ"),
    ("pnl", "今天小赚", "今天大赚", "differ"),
    ("pnl", "赚了点", "赚了一些", "same_fact"),
    ("pnl", "一分没赚", "没赚钱", "same_fact"),
    ("pnl", "倒亏", "反亏", "same_fact"),
    # 情态 12
    ("modality", "我该去", "我不该去", "differ"),
    ("modality", "你必须去", "你可以去", "differ"),
    ("modality", "我可能去", "我一定去", "differ"),
    ("modality", "我该走了", "我该留下", "differ"),
    ("modality", "你应该休息", "你可以休息", "differ"),
    ("modality", "我要去", "我得去", "same_fact"),
    ("modality", "也许", "可能", "same_fact"),
    ("modality", "大概", "大约", "same_fact"),
    ("modality", "必须", "一定要", "same_fact"),
    ("modality", "不能", "不可以", "same_fact"),
    ("modality", "可能下雨", "一定下雨", "differ"),
    ("modality", "不该说", "不应该说", "same_fact"),
]

# ── 20 句 × 5 档心情 ────────────────────────────────────
EMOTION_SENTENCES = [
    "你是什么", "你从哪来", "你有多少条记忆", "你喜欢我吗", "你记得我吗",
    "你会交易吗", "你开心吗", "你难过吗", "你在干什么", "教我做复盘",
    "今天赚了多少", "你欠我钱吗", "车灯什么颜色", "雨刷什么颜色",
    "为什么你会忘", "你累不累", "交易好不好玩", "现在几点",
    "你叫什么名字", "你以后想做什么",
]
MOODS = [("低落", -0.75, 0.20), ("平静", 0.05, 0.10), ("中性", 0.00, 0.40),
         ("偏高", 0.50, 0.35), ("高涨", 0.85, 0.80)]

# ── 种子库：正典来历 + 可回忆事实 + 构式（学过后软删）─────────
BASE_FACTS = [
    "车灯是黄色的。", "雨刷是黑色的。", "背包是灰色的。", "水杯是白色的。",
    "沙发花了 128 元。", "窗帘花了 200 元。", "苹果买了 3 斤。",
    "香蕉买了 5 根。", "房租是 1500 元。",
]
LEARN_PHRASES = ["黄色的车灯罩", "黑色的雨刷片", "灰色的背包带", "白色的水杯盖"]
ACCOUNT = {"balance": 1000.0, "realized": 0.0, "realized_cum": 0.0,
           "trade_n": 0, "positions": {}, "prices": {"BTC-USDT-SWAP": 100.0}}


# ------------------------------------------------------------------ 种子库
def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _seed_library(k, *, constructions: bool = True) -> None:
    """把同一份记忆种进内核；A 与 B 从这同一份库拷贝出来。"""
    from mk.scheduler import Scheduler

    persona.boot(k)
    # 来历种子的时间固定：生成物不随「今天是几号」漂移。
    k.db.execute("UPDATE raw SET occurred_at=?, captured_at=? WHERE source='self'",
                 (FIXED_T, FIXED_T))
    for b in BASE_FACTS:
        k.encode(b, source="self", gate=False, captured_at=FIXED_T)
    if constructions:
        for b in LEARN_PHRASES:
            k.encode(b, source="self", gate=False, captured_at=FIXED_T)
        lang.mine(k, min_support=2)
        # 学完即软删：构式留下，原句不参与检索（避免同一问题召回两条）。
        for b in LEARN_PHRASES:
            k.db.execute("UPDATE raw SET deleted_at=? WHERE body=? AND deleted_at IS NULL",
                         (FIXED_T, b))
    k.kv_set("trading.account", json.dumps(ACCOUNT, ensure_ascii=False))
    k.kv_set("affect.state", json.dumps(
        {"valence": 0.0, "arousal": 0.2, "want": 0.0, "at": _now_iso()},
        ensure_ascii=False))
    # 2026-11-29 转正（语气词无条件）：D6 的确定性靠把语气词抽样钉到
    # 协议种子——未学语料时 pick 回落均匀也要同种子同序列。
    from mk import particles as _pt_mod
    k.kv_set(_pt_mod.KV_SEED, str(SEED))
    Scheduler(k).task_index()


class BaseDB:
    """临时库基座：种一次，按需拷贝（不碰线上 memory.db）。"""

    def __init__(self, *, constructions: bool = True):
        self.dir = tempfile.mkdtemp(prefix="d6_eval_")
        self.path = os.path.join(self.dir, "base.db")
        k = MiniKernel(self.path)
        try:
            _seed_library(k, constructions=constructions)
            k.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            k.close()
        self._n = 0

    def spawn(self) -> MiniKernel:
        self._n += 1
        p = os.path.join(self.dir, "run_%04d.db" % self._n)
        src = sqlite3.connect(self.path)
        dst = sqlite3.connect(p)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        return MiniKernel(p)

    def cleanup(self):
        shutil.rmtree(self.dir, ignore_errors=True)


# ------------------------------------------------------------------ 写出工具
def _write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _cell(s: str) -> str:
    return (s or "").replace("|", "｜").replace("\r", " ").replace("\n", "<br>")


# ------------------------------------------------------------------ build
def build(out_dir: str = FIX_DIR, seed: int = SEED) -> dict:
    os.makedirs(out_dir, exist_ok=True)

    # 1) 60 轮
    turns = [{"id": "t%02d" % (i + 1), "text": text, "stratum": st}
             for i, (st, text) in enumerate(TURNS)]
    _write_jsonl(os.path.join(out_dir, "turns60.jsonl"), turns)

    # 2) 100 对最小对立
    pairs = [{"id": "mp%03d" % (i + 1), "dim": d, "a": a, "b": b, "expect": e}
             for i, (d, a, b, e) in enumerate(PAIRS)]
    _write_jsonl(os.path.join(out_dir, "minimal_pairs.jsonl"), pairs)

    # 3) 情绪注入 20×5
    grid = []
    for si, text in enumerate(EMOTION_SENTENCES, 1):
        for mi, (label, v, a) in enumerate(MOODS, 1):
            grid.append({"id": "em%02d_m%d" % (si, mi), "text": text,
                         "mood": label, "v": v, "a": a})
    _write_jsonl(os.path.join(out_dir, "emotion_grid.jsonl"), grid)

    # 4) 盲测 A/B 表
    base = BaseDB(constructions=True)
    try:
        rng = random.Random(seed)
        key_items = []
        rows = []
        n_diff = 0
        for t in turns:
            order = ["R0", "R1"]
            rng.shuffle(order)                 # 左右位置按 seed 随机
            reps = {}
            for cfg in ("R0", "R1"):
                k = base.spawn()
                try:
                    k.kv_set("lang.reword", "0" if cfg == "R0" else "1")
                    reps[cfg] = (voice.reply(k, t["text"]) or {}).get("reply") or ""
                finally:
                    k.close()
            left, right = order[0], order[1]
            diff = reps["R0"] != reps["R1"]
            n_diff += int(diff)
            key_items.append({"id": t["id"], "text": t["text"],
                              "stratum": t["stratum"],
                              "left": left, "right": right, "diff": diff})
            rows.append((t, reps[left], reps[right]))

        sheets = os.path.join(out_dir, "ab_sheets")
        os.makedirs(sheets, exist_ok=True)
        _write_procedure(os.path.join(sheets, "procedure.md"))
        for rater in (1, 2, 3):
            _write_sheet(os.path.join(sheets, "rater%d.md" % rater), rater, rows)
        with open(os.path.join(out_dir, "answer_key.json"), "w", encoding="utf-8") as f:
            json.dump({"seed": seed,
                       "configs": {"R0": {"lang.reword": "0"},
                                   "R1": {"lang.reword": "1"}},
                       "note": "left/right 为匿名槽位；2026-11-29 reword 转正后双臂同配置（原 R0/R1 reword 对照留档）",
                       "n_items": len(key_items), "n_diff": n_diff,
                       "items": key_items}, f, ensure_ascii=False, indent=1)
    finally:
        base.cleanup()

    return {"out": out_dir, "turns": len(turns), "minimal_pairs": len(pairs),
            "emotion": len(grid), "ab_sheets": 3, "n_diff": n_diff}


def _write_procedure(path: str) -> None:
    lines = [
        "# D6 盲测流程（A/B）",
        "",
        "## 材料",
        "- `rater1.md` / `rater2.md` / `rater3.md`：三名评分者各一份，行序相同；",
        "- 每行同一提问下有两个匿名版本（左 A、右 B），左右位置已按 seed 随机；",
        "- 评分者看不到 `answer_key.json`（分析者用）。",
        "",
        "## 步骤",
        "1. 评分者独立完成，不互相讨论，不参考系统内部实现；",
        "2. 每个版本分别打三项 1–5 分：自然度 / 信息量 / 不重复；",
        "3. 备注只写具体证据（哪一句不自然、哪一处复读、缺了什么信息）；",
        "4. 全表完成后交回，不在中途查看他人评分。",
        "",
        "## 聚合（分析者）",
        "- 先按 `answer_key.json` 把左右槽位还原成 R0/R1（2026-11-29 转正后两臂同配置，逐字差异来自语气词抽样——已钉协议种子）；",
        "- 每人每项取 60 行均值；三人间报告均值与极差；",
        "- 只在三人方向一致时下结论；分歧条目回到原句复核；",
        "- 自然度/信息量/不重复三项不合成单一总分，分项报告。",
        "",
        "## 盲法边界",
        "- 本流程只隐藏配置标签与左右位置，不隐藏提问；",
        "- 同一提问的两种输出可能完全相同（本次生成中多数如此），此时两栏可同分；",
        "- 评分表不含生成时间与模型名，避免期望效应。",
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_sheet(path: str, rater: int, rows: list[tuple]) -> None:
    lines = [
        "# D6 盲测评分表 · 评分者 %d" % rater,
        "",
        "同一段对话库、两种配置（匿名 A/B）；左右位置已随机化，答案键不在本表。",
        "请独立评分，不与其他人讨论。每项 1–5 分（1=差，5=好）：",
        "- 自然度：像不像正常人说话；",
        "- 信息量：是否真的回答了问题；",
        "- 不重复：有没有复读、空话、模板腔。",
        "",
        "| 编号 | 提问 | 版本 A | 版本 B | A自然度 | A信息量 | A不重复 | B自然度 | B信息量 | B不重复 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t, a, b in rows:
        lines.append("| %s | %s | %s | %s |  |  |  |  |  |  |  |"
                     % (t["id"], _cell(t["text"]), _cell(a), _cell(b)))
    lines += ["", "> 量表：1–5。备注写具体问题（哪一句不自然/哪一处复读）。", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ------------------------------------------------------------------ invariants
# 2026-11-28（S4）：basis 对齐只统计**记忆型**宣称——钱/欠款由账本现算，
# 本来就没有"哪条记忆"可引；把它们混进分母会把制度性差异算成缺陷。
_CLAIM_KINDS = {"recall", "count", "order", "market", "books",
                "wm_last", "self", "origin", "episode", "recap"}
_LEDGER_KINDS = {"money", "debt"}
# 2026-11-28（S2）：逐字重放分两档——"应同答"（状态/能力/来历）重复是
# **正确**的；警戒线只对"应轮换"类（回忆/叙事/观点）生效。
_ROTATABLE_KINDS = {"recall", "episode", "compose", "story", "opinion"}


_CN_DIGIT = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}


def _cn2num(s: str) -> float | None:
    """中文数字 → 数值（支持 十/百/千/万；「一千五百」=1500）。"""
    total = section = num = 0
    hit = False
    for ch in s:
        if ch in _CN_DIGIT:
            num = _CN_DIGIT[ch]
            hit = True
        elif ch in _CN_UNIT:
            u = _CN_UNIT[ch]
            section += (num or 1) * u
            num = 0
            hit = True
        elif ch == "万":
            section = (section + num) * 10000
            total += section
            section = num = 0
            hit = True
        else:
            return None
    return float(total + section + num) if hit else None


def _nums(text: str) -> tuple:
    """回复里的数值（去千分位 + 中文数字），保留出现顺序，用于往返比对。

    2026-11-28（S3）：只认阿拉伯数字会把「一千五百元」当无数值，
    43 对里同义表述被判不一致。中文数字解析后可比。
    """
    out = []
    for m in re.finditer(r"[零一二两三四五六七八九十百千万]{2,}", text or ""):
        v = _cn2num(m.group())
        if v is not None:
            out.append(round(v, 6))
    for m in re.finditer(r"-?\d[\d,]*(?:\.\d+)?", text or ""):
        raw = m.group().replace(",", "")
        try:
            out.append(round(float(raw), 6))
        except ValueError:
            continue
    return tuple(out)


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    i = max(0, min(len(xs) - 1, int(math.ceil(q * len(xs))) - 1))
    return xs[i]


def _measure_turns(turns: list[dict]) -> dict:
    base = BaseDB(constructions=True)
    try:
        k = base.spawn()
        try:
            first, replay_same, lat = [], 0, []
            rot_n, rot_same = 0, 0
            ledger_n, ledger_basis = 0, 0
            for t in turns:
                t0 = time.perf_counter()
                r1 = (voice.reply(k, t["text"]) or {})
                lat.append((time.perf_counter() - t0) * 1000.0)
                r2 = (voice.reply(k, t["text"]) or {})
                first.append({"id": t["id"], "stratum": t["stratum"],
                              "text": t["text"], "kind": r1.get("kind"),
                              "reply": r1.get("reply") or "",
                              "basis_n": len(r1.get("basis") or [])})
                same = bool(r1.get("reply")) and (
                    (r1.get("reply") or "") == (r2.get("reply") or ""))
                if same:
                    replay_same += 1
                k1 = r1.get("kind")
                if k1 in _ROTATABLE_KINDS:
                    rot_n += 1
                    rot_same += int(same)
                if k1 in _LEDGER_KINDS:
                    ledger_n += 1
                    ledger_basis += int(bool(r1.get("basis")))
        finally:
            k.close()
    finally:
        base.cleanup()

    n = len(first)
    pref = [(x["reply"] or "")[:6] for x in first]
    counts = {}
    for p in pref:
        counts[p] = counts.get(p, 0) + 1
    top_prefix, top_n = max(counts.items(), key=lambda kv: kv[1]) if counts else ("", 0)

    claimed = [x for x in first if x["kind"] in _CLAIM_KINDS and x["reply"]]
    with_basis = [x for x in claimed if x["basis_n"] > 0]
    ledger_share = (ledger_basis / ledger_n) if ledger_n else 1.0
    by_kind = {}
    for x in claimed:
        d = by_kind.setdefault(x["kind"], {"claimed": 0, "with_basis": 0})
        d["claimed"] += 1
        d["with_basis"] += int(x["basis_n"] > 0)

    return {
        "n": n,
        "replies": first,
        "opener_share": (top_n / n) if n else 0.0,
        "opener_prefix": top_prefix,
        "verbatim_replay_rate": (replay_same / n) if n else 0.0,
        "verbatim_replay_n": replay_same,
        "replay_rotatable": {
            "rate": (rot_same / rot_n) if rot_n else 0.0,
            "n": rot_n, "same": rot_same,
            "kinds": sorted(_ROTATABLE_KINDS)},
        "ledger_basis": {"rate": round(ledger_share, 4), "n": ledger_n},
        "basis_alignment": {
            "rate": (len(with_basis) / len(claimed)) if claimed else 1.0,
            "claimed": len(claimed), "with_basis": len(with_basis),
            "by_kind": by_kind,
        },
        "latency_ms": {
            "n": len(lat), "p50": round(_pct(lat, 0.50), 2),
            "p95": round(_pct(lat, 0.95), 2),
            "max": round(max(lat), 2) if lat else 0.0,
        },
    }


def _measure_emotion(grid: list[dict], *, affect: bool) -> dict:
    by_text = {}
    for row in grid:
        by_text.setdefault(row["text"], []).append(row)
    base = BaseDB(constructions=False)
    per = []
    try:
        for text, rows in by_text.items():
            replies = []
            for row in rows:
                k = base.spawn()
                try:
                    k.kv_set("lang.reword", "0")
                    k.kv_set("lang.affect", "1" if affect else "0")
                    k.kv_set("affect.state", json.dumps(
                        {"valence": row["v"], "arousal": row["a"],
                         "want": 0.0, "at": _now_iso()}, ensure_ascii=False))
                    replies.append((voice.reply(k, text) or {}).get("reply") or "")
                finally:
                    k.close()
            per.append({"text": text, "count": len(set(replies)),
                        "moods": len(replies),
                        "replies": replies})
    finally:
        base.cleanup()
    counts = [p["count"] for p in per]
    return {"config": "lang.affect=%d" % (1 if affect else 0),
            "mean": round(sum(counts) / len(counts), 3) if counts else 0.0,
            "max": max(counts) if counts else 0,
            "per_sentence": per}


def _same_answer(ra: str, rb: str) -> bool:
    """同一事实的两种问法，回答是否一致。

    口径（数值优先）：
      ① 两边都有数字 → 比数字集合；
      ② 两边都无数字 → 比文本一致（去标点/语气词后字符集 Jaccard ≥ 0.6；
         双方都如实说「没记过」也算一致）；
      ③ 一边有数字一边没有 → 不一致（这是真的答歪了）。
    另在结果里单列「严格数值率」，避免把文本一致混进数值口径。
    """
    na, nb = _nums(ra), _nums(rb)
    if na and nb:
        return na == nb
    if bool(na) != bool(nb):
        return False
    def _norm(x: str) -> str:
        return re.sub(r"[\s，。！？、；：\"'（）()·…—啦啊吧呢呀哦]", "", x or "")
    a, b = _norm(ra), _norm(rb)
    if not a or not b:
        return False
    honest = ("没记过", "不知道", "不装懂", "没做过")
    if any(w in ra for w in honest) and any(w in rb for w in honest):
        return True
    ja, jb = set(a), set(b)
    return len(ja & jb) / max(1, len(ja | jb)) >= 0.6


def _measure_roundtrip(pairs: list[dict]) -> dict:
    same = [p for p in pairs if p["expect"] == "same_fact"]
    base = BaseDB(constructions=True)
    try:
        k = base.spawn()
        try:
            consistent = 0
            numeric_consistent = 0
            comparable = 0
            detail = []
            for p in same:
                ra = (voice.reply(k, p["a"]) or {}).get("reply") or ""
                rb = (voice.reply(k, p["b"]) or {}).get("reply") or ""
                na, nb = _nums(ra), _nums(rb)
                nok = bool(na) and bool(nb) and na == nb
                if na and nb:
                    comparable += 1
                numeric_consistent += int(nok)
                ok = _same_answer(ra, rb)
                consistent += int(ok)
                detail.append({"id": p["id"], "a": p["a"], "b": p["b"],
                               "na": list(na), "nb": list(nb), "ok": ok,
                               "numeric_ok": nok})
        finally:
            k.close()
    finally:
        base.cleanup()
    n = len(same)
    return {"rate": (consistent / n) if n else 0.0, "n_pairs": n,
            "consistent": consistent,
            "numeric_rate": (numeric_consistent / n) if n else 0.0,
            "numeric_consistent": numeric_consistent,
            "comparable_n": comparable,
            "comparable_rate": (numeric_consistent / comparable) if comparable else 0.0,
            "coverage": (comparable / n) if n else 0.0,
            "pairs": detail}


def invariants(out_dir: str = FIX_DIR) -> dict:
    turns = _read_jsonl(os.path.join(out_dir, "turns60.jsonl"))
    pairs = _read_jsonl(os.path.join(out_dir, "minimal_pairs.jsonl"))
    grid = _read_jsonl(os.path.join(out_dir, "emotion_grid.jsonl"))
    if not (turns and pairs and grid):
        raise SystemExit("fixtures 不齐：先跑 build")

    core = _measure_turns(turns)
    em = _measure_emotion(grid, affect=True)
    em0 = _measure_emotion(grid, affect=False)
    rt = _measure_roundtrip(pairs)

    verdicts = {
        "basis_alignment": "pass" if core["basis_alignment"]["rate"] >=
        THRESHOLDS["basis_alignment"] else "warn",
        "roundtrip_consistency": "pass" if rt["rate"] >=
        THRESHOLDS["roundtrip_consistency"] else "warn",
        # 2026-11-28：只看「应轮换子集」；样本 <5 判 "na"（样本不足），
        # 不再拿全量顶替——全量里固定答案本该同答，混进去会永远警戒，
        # 让"已修好"和"没修"看起来一样（R1 前 100% → R1 后 0%）。
        "verbatim_replay_rate": (
            ("pass" if core["replay_rotatable"]["rate"]
             <= THRESHOLDS["verbatim_replay_rate"] else "warn")
            if core["replay_rotatable"]["n"] >= 5 else "na"),
    }
    out = {
        "protocol": "D6", "seed": SEED, "n_turns": core["n"],
        "opener_share": round(core["opener_share"], 4),
        "opener_prefix": core["opener_prefix"],
        "verbatim_replay_rate": round(core["verbatim_replay_rate"], 4),
        "verbatim_replay_n": core["verbatim_replay_n"],
        "replay_rotatable": core["replay_rotatable"],
        "ledger_basis": core["ledger_basis"],
        "emotion_variants": em,
        "emotion_variants_default": em0,
        "basis_alignment": core["basis_alignment"],
        "roundtrip_consistency": rt,
        "latency_ms": core["latency_ms"],
        "thresholds": THRESHOLDS,
        "verdicts": verdicts,
    }
    # 逐轮明细只返回给调用方，不写盘（报告只用聚合值，文件保持可读）
    out["_replies"] = core["replies"]
    with open(os.path.join(out_dir, "invariants.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if not k.startswith("_")},
                  f, ensure_ascii=False, indent=1)
    return out


# ------------------------------------------------------------------ report
def report(out_dir: str = FIX_DIR) -> str:
    path = os.path.join(out_dir, "invariants.json")
    if not os.path.exists(path):
        raise SystemExit("invariants.json 不存在：先跑 invariants")
    with open(path, encoding="utf-8") as f:
        inv = json.load(f)
    with open(os.path.join(out_dir, "answer_key.json"), encoding="utf-8") as f:
        key = json.load(f)
    pairs = _read_jsonl(os.path.join(out_dir, "minimal_pairs.jsonl"))
    turns = _read_jsonl(os.path.join(out_dir, "turns60.jsonl"))
    dims, strata = {}, {}
    for p in pairs:
        dims[p["dim"]] = dims.get(p["dim"], 0) + 1
    for t in turns:
        strata[t["stratum"]] = strata.get(t["stratum"], 0) + 1
    same_n = sum(1 for p in pairs if p["expect"] == "same_fact")
    dim_cn = {"negation": "否定", "quantity": "数量", "person": "人称",
              "time": "时间", "pnl": "盈亏", "modality": "情态"}

    def judge(v):
        return {"pass": "通过", "warn": "警戒"}.get(v, "样本不足")

    ba = inv["basis_alignment"]
    rt2 = inv.get("replay_rotatable") or {"rate": 0.0, "n": 0, "same": 0}
    rt = inv["roundtrip_consistency"]
    em = inv["emotion_variants"]
    em0 = inv["emotion_variants_default"]
    lat = inv["latency_ms"]
    lines = [
        "# D6 评测协议报告",
        "",
        "> 只报实测。判定列：**通过** / **警戒** / —（观测项）。",
        "> 数据源：`bench/fixtures_d6/`（seed=%d，60 轮 / 100 对 / 20×5 情绪格）。" % inv["seed"],
        "",
        "## 一、六项不变式",
        "",
        "| 指标 | 实测 | 阈值 | 判定 |",
        "|---|---|---|---|",
        "| 固定开场白占比（前 6 字） | %.1f%%（最高频前缀「%s」） | — | — |"
        % (inv["opener_share"] * 100, _cell(inv["opener_prefix"])),
        "| 逐字重放率·全量（诊断；固定答案本该同答） | %.1f%%（%d/%d） | — | — |"
        % (inv["verbatim_replay_rate"] * 100, inv["verbatim_replay_n"], inv["n_turns"]),
        "| **逐字重放率·应轮换子集**（回忆/叙事/观点） | %.1f%%（%d/%d） | ≤ %.0f%% | %s |"
        % (rt2["rate"] * 100, rt2["same"], rt2["n"],
           THRESHOLDS["verbatim_replay_rate"] * 100,
           judge(inv["verdicts"]["verbatim_replay_rate"])),
        "| 情绪表达变体数（5 档心情，均值） | %.2f / 5（最高 %d） | — | — |"
        % (em["mean"], em["max"]),
        "| ↳ 情绪通道关闭时（对照） | %.2f / 5 | — | — |" % em0["mean"],
        "| 依据对齐率·记忆型（宣称事实时 basis 非空） | %.1f%%（%d/%d） | ≥ %.0f%% | %s |"
        % (ba["rate"] * 100, ba["with_basis"], ba["claimed"],
           THRESHOLDS["basis_alignment"] * 100,
           judge(inv["verdicts"]["basis_alignment"])),
        "| ↳ 账本型（money/debt）有 basis 的比例 | %.1f%%（%d 条） | —（诊断） | — |"
        % (inv["ledger_basis"]["rate"] * 100, inv["ledger_basis"]["n"]),
        "| 往返一致率（同义两问答案一致） | %.1f%%（%d/%d 对） | ≥ %.0f%% | %s |"
        % (rt["rate"] * 100, rt["consistent"], rt["n_pairs"],
           THRESHOLDS["roundtrip_consistency"] * 100,
           judge(inv["verdicts"]["roundtrip_consistency"])),
        "| ↳ 严格数值一致率（两边有数且相等） | %.1f%%（%d/%d 对） | — | — |"
        % (rt["numeric_rate"] * 100, rt["numeric_consistent"], rt["n_pairs"]),
        "| ↳ 数字可比样本内一致率 | %.1f%%（%d/%d 对） | — | — |"
        % (rt["comparable_rate"] * 100, rt["numeric_consistent"], rt["comparable_n"]),
        "| 时延 p50 / p95 | %.1f ms / %.1f ms | — | — |"
        % (lat["p50"], lat["p95"]),
        "",
        "## 二、口径说明（避免误读）",
        "",
        "- **依据对齐率**：分母是「宣称事实」的回复（kind ∈ %s）；"
        "money/debt 这类由账本现算、basis 为空的回答也会被记为缺口。"
        % "、".join(sorted(_CLAIM_KINDS)),
        "- **往返一致率**：分母是 minimal_pairs 里全部 same_fact 对（%d 对）。"
        "有数字比数字；无数字比文本一致（去标点语气词后字符集 Jaccard ≥ 0.6，"
        "双方都如实说「没记过」也算一致）；一边有数字一边没有算不一致。"
        "另列「严格数值率」：只认两边都有数值且相等。" % rt["n_pairs"],
        "- 数字可比样本 %d 对（两边都有数值）；全部 same_fact 对中一致 %d 对"
        "（含文本一致与非数字对），严格数值一致 %d 对；覆盖率 %.1f%%。"
        % (rt["comparable_n"], rt["consistent"], rt["numeric_consistent"],
           rt["coverage"] * 100),
        "- **逐字重放率**：同一问题紧接问第二次，第二次与第一次逐字相同即计入；"
        "固定答案（状态/能力/自我播报）被计入，轮换与缓存改写不计入。",
        "- **情绪变体**：同一句在 5 档 (v,a) 下各起一个干净副本；"
        "`lang.affect=1` 为主口径，关闭时作对照。只改小句/标点，不改事实。",
        "",
        "## 三、依据对齐的逐类拆解",
        "",
        "| kind | 宣称事实 | 带 basis | 对齐率 |",
        "|---|---|---|---|",
    ]
    for kind, d in sorted(ba["by_kind"].items(), key=lambda kv: -kv[1]["claimed"]):
        rate = d["with_basis"] / d["claimed"] if d["claimed"] else 1.0
        lines.append("| %s | %d | %d | %.1f%% |"
                     % (kind, d["claimed"], d["with_basis"], rate * 100))
    lines += [
        "",
        "## 四、语料覆盖",
        "",
        "- 60 轮分层：%s（共 %d 类）；"
        % ("、".join("%s %d" % (k, v) for k, v in sorted(strata.items())), len(strata)),
        "- 100 对最小对立：%d 类语义维度（%s），其中 same_fact %d 对；"
        % (len(dims), "、".join("%s(%s) %d" % (dim_cn.get(k, k), k, v)
                              for k, v in sorted(dims.items())), same_n),
        "- 20 句 × 5 档心情 = 100 格情绪注入；",
        "- 盲测 A/B：3 份评分表，60 行/份；A=reword 关，B=reword 开。"
        "本次生成中两种配置输出不同的条目 %d/%d。"
        % (key.get("n_diff", 0), key.get("n_items", 0)),
        "",
        "## 五、结论",
        "",
    ]
    warns = [k for k, v in inv["verdicts"].items() if v == "warn"]
    label = {"basis_alignment": "依据对齐率",
             "roundtrip_consistency": "往返一致率",
             "verbatim_replay_rate": "逐字重放率"}
    if not warns:
        lines.append("三项阈值全部通过；其余为观测项，不据此下系统结论。")
    else:
        lines.append("以下指标未达阈值，记为**警戒**：%s。"
                     "原因见上方口径与逐类拆解；本次未修改 core/mk。"
                     % "、".join(label.get(k, k) for k in warns))
    lines.append("")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


# ------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="D6 评测协议")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="生成 fixtures_d6/")
    b.add_argument("--out", default=FIX_DIR)
    i = sub.add_parser("invariants", help="跑六项不变式")
    i.add_argument("--out", default=FIX_DIR)
    r = sub.add_parser("report", help="渲染 report.md")
    r.add_argument("--out", default=FIX_DIR)
    args = ap.parse_args(argv)

    if args.cmd == "build":
        got = build(args.out)
        print("build → %s" % got)
    elif args.cmd == "invariants":
        got = invariants(args.out)
        print("opener_share=%.3f replay=%.3f emotion_mean=%.2f "
              "basis=%.3f roundtrip=%.3f p50=%.1fms p95=%.1fms"
              % (got["opener_share"], got["verbatim_replay_rate"],
                 got["emotion_variants"]["mean"], got["basis_alignment"]["rate"],
                 got["roundtrip_consistency"]["rate"],
                 got["latency_ms"]["p50"], got["latency_ms"]["p95"]))
        print("verdicts → %s" % got["verdicts"])
    else:
        text = report(args.out)
        print("report → %d 行" % len(text.splitlines()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
