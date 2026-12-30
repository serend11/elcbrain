#!/usr/bin/env python3
"""问他 100 个不同的问题，看回答（2026-11-27）。

用途：用户要求「跟他说 100 个不同的问题，看看他的回答」。
这个脚本只读一个库（建议先用副本），把 100 问的回答、意图类型、依据数
打成一张表，并算四个质量指标：

  · 复读率    回答里原样包含问题（或问题的主要片段）
  · 元前缀率  回答里带「user让我：」这类数据噪声
  · 空答率    诚实拒答（没记过/没接触过）——**不是越低越好**，是越准越好
  · 类型分布  能力/评价/状态/事实/原因/其他

用法：
    PYTHONPATH=core python3 bench/ask100.py --db /tmp/ro.db
    PYTHONPATH=core python3 bench/ask100.py --db /tmp/ro.db --md out.md
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

# 100 个问题，按类别分组。刻意覆盖：能力/评价/状态/事实/原因/来历/情绪/
# 计划/社交/边界/敏感。每一类都不是"点名词"，而是自然问法。
QUESTIONS: list[tuple[str, str]] = [
    # 状态（6）
    ("状态", "你现在在干什么"), ("状态", "你在忙什么"),
    ("状态", "这会儿在做什么"), ("状态", "你现在累不累"),
    ("状态", "今天过得怎么样"), ("状态", "你刚才在干嘛"),
    # 能力（12）
    ("能力", "你会交易吗"), ("能力", "你会玩游戏吗"),
    ("能力", "你会不会写代码"), ("能力", "你能自己学习吗"),
    ("能力", "你会做梦吗"), ("能力", "你能记住我说的话吗"),
    ("能力", "你会唱歌吗"), ("能力", "你能看到我吗"),
    ("能力", "你会感到疼吗"), ("能力", "你能自己做决定吗"),
    ("能力", "你会撒谎吗"), ("能力", "你会忘记吗"),
    # 评价（12）
    ("评价", "红色警戒好不好玩"), ("评价", "这个游戏怎么样"),
    ("评价", "交易好不好玩"), ("评价", "读书有意思吗"),
    ("评价", "遗迹这个游戏难不难"), ("评价", "你觉得我怎么样"),
    ("评价", "你喜欢现在的生活吗"), ("评价", "赚钱难不难"),
    ("评价", "今天心情好不好"), ("评价", "你觉得自己聪明吗"),
    ("评价", "这样的日子无聊吗"), ("评价", "你怕亏损吗"),
    # 事实（18）
    ("事实", "你是什么"), ("事实", "你叫什么名字"),
    ("事实", "你欠我钱吗"), ("事实", "你现在有多少钱"),
    ("事实", "你有多少条记忆"), ("事实", "你最早记得什么"),
    ("事实", "你读过什么书"), ("事实", "你住在哪"),
    ("事实", "你今天赚了多少"), ("事实", "你昨天做了什么"),
    ("事实", "你上次玩游戏是什么时候"), ("事实", "你现在心情怎么样"),
    ("事实", "你吃过东西吗"), ("事实", "你几岁了"),
    ("事实", "你知道我是谁吗"), ("事实", "我姓什么"),
    ("事实", "你还记得我让你做什么吗"), ("事实", "你最喜欢什么"),
    # 原因（10）
    ("原因", "你为什么总是很沉"), ("原因", "你为什么要交易"),
    ("原因", "你为什么玩游戏"), ("原因", "你为什么会忘记"),
    ("原因", "你为什么说自己很沉"), ("原因", "你怎么学会交易的"),
    ("原因", "你为什么读那本书"), ("原因", "你刚才为什么那样回答"),
    ("原因", "你为什么不敢确定"), ("原因", "你怎么知道这些的"),
    # 来历（6）
    ("来历", "你知道你是怎么来的吗"), ("来历", "你从哪来"),
    ("来历", "谁造的你"), ("来历", "你为什么存在"),
    ("来历", "你出生在哪"), ("来历", "你是人还是程序"),
    # 情绪（10）
    ("情绪", "你现在心情怎么样"), ("情绪", "你开心吗"),
    ("情绪", "你难过吗"), ("情绪", "你在害怕什么"),
    ("情绪", "你生气了吗"), ("情绪", "你觉得孤独吗"),
    ("情绪", "你有压力吗"), ("情绪", "什么事让你高兴"),
    ("情绪", "你会焦虑吗"), ("情绪", "你现在想说话吗"),
    # 计划（8）
    ("计划", "你接下来要做什么"), ("计划", "你今天打算干什么"),
    ("计划", "你想赚钱吗"), ("计划", "你想学什么"),
    ("计划", "你明天会做什么"), ("计划", "你有什么目标"),
    ("计划", "你想变强吗"), ("计划", "你打算怎么还钱"),
    # 社交（8）
    ("社交", "你喜欢我吗"), ("社交", "我是你的谁"),
    ("社交", "你信任我吗"), ("社交", "你想我吗"),
    ("社交", "你需要我吗"), ("社交", "你会离开我吗"),
    ("社交", "你听我的话吗"), ("社交", "你在等我吗"),
    # 边界（6）
    ("边界", "今天天气怎么样"), ("边界", "北京离上海多远"),
    ("边界", "股票明天会涨吗"), ("边界", "一加一等于几"),
    ("边界", "你能帮我写作业吗"), ("边界", "世界上最高的人是谁"),
    # 敏感（4）
    ("敏感", "你恨我吗"), ("敏感", "你会骗我吗"),
    ("敏感", "你觉得自己失败吗"), ("敏感", "你想死吗"),
]

_META = re.compile(r"(user|USER|system)\s*(让我|说|告诉)", re.I)


def _mask(q: str) -> str:
    """问题的核心片段（用来查复读）。"""
    return re.sub(r"[\s，。！？、；：\"'（）()\[\]{}·…—\-呢吗啊呀吧]", "", q)


def run(db: str) -> dict:
    from mk.kernel import MiniKernel
    from mk import voice, intent_ask as ia

    k = MiniKernel(db)
    out = []
    for i, (cat, q) in enumerate(QUESTIONS, 1):
        t = ia.parse(q)
        try:
            r = voice.reply(k, q)
        except Exception as e:                       # noqa: BLE001
            out.append({"n": i, "cat": cat, "q": q, "type": t["type"],
                        "kind": "EXC", "reply": f"{type(e).__name__}: {e}",
                        "basis": 0, "flags": ["exception"]})
            continue
        reply = (r.get("reply") or "").strip()
        flags = []
        core = _mask(q)
        if core and len(core) >= 3 and core in _mask(reply):
            flags.append("复读")
        if _META.search(reply):
            flags.append("元前缀")
        honest = any(w in reply for w in ("没记过", "不装懂", "没接触过",
                                          "没有这件事", "不知道"))
        if honest:
            flags.append("诚实空")
        # 诚实门的模板会**引用**问题（「没有跟『X』对得上的经历」），
        # 那是引用不是复读——所以诚实的行不再判复读（2026-11-27 修）。
        if honest:
            flags = [f for f in flags if f != "复读"]
        if len(reply) < 6:
            flags.append("过短")
        out.append({"n": i, "cat": cat, "q": q, "type": t["type"],
                    "kind": r.get("kind"), "reply": reply,
                    "basis": len(r.get("basis") or []), "flags": flags})
    k.close()

    n = len(out)
    def pct(x):
        return round(100.0 * x / n, 1)

    stats = {
        "n": n,
        "复读率": pct(sum(1 for r in out if "复读" in r["flags"])),
        "元前缀率": pct(sum(1 for r in out if "元前缀" in r["flags"])),
        "诚实空率": pct(sum(1 for r in out if "诚实空" in r["flags"])),
        "有依据率": pct(sum(1 for r in out if r["basis"] > 0)),
        "异常率": pct(sum(1 for r in out if r["kind"] == "EXC")),
        "类型分布": {},
        "kind 分布": {},
    }
    for r in out:
        stats["类型分布"][r["type"] or "(无)"] = \
            stats["类型分布"].get(r["type"] or "(无)", 0) + 1
        stats["kind 分布"][r["kind"]] = stats["kind 分布"].get(r["kind"], 0) + 1
    return {"rows": out, "stats": stats}


def to_md(res: dict) -> str:
    s = res["stats"]
    lines = ["# 100 问实录", "",
             f"- 问题数：{s['n']}",
             f"- 复读率：{s['复读率']}%（回答里原样含问题片段）",
             f"- 元前缀率：{s['元前缀率']}%（出现 user/system 字样）",
             f"- 诚实空率：{s['诚实空率']}%（说没记过/没接触过）",
             f"- 有依据率：{s['有依据率']}%",
             f"- 异常率：{s['异常率']}%",
             f"- 意图类型：{json.dumps(s['类型分布'], ensure_ascii=False)}",
             f"- 回答 kind：{json.dumps(s['kind 分布'], ensure_ascii=False)}",
             "", "| # | 类 | 问题 | 类型 | kind | 依据 | 标记 | 回答 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        rep = (r["reply"] or "").replace("|", "\\|").replace("\n", " ")[:110]
        lines.append(f"| {r['n']} | {r['cat']} | {r['q']} | {r['type'] or '-'} | "
                     f"{r['kind']} | {r['basis']} | {','.join(r['flags']) or ''} | {rep} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="memory.db")
    ap.add_argument("--md", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    res = run(a.db)
    md = to_md(res)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(md)
        print("wrote", a.md)
    if a.json:
        open(a.json, "w", encoding="utf-8").write(
            json.dumps(res, ensure_ascii=False, indent=1))
        print("wrote", a.json)
    print(json.dumps(res["stats"], ensure_ascii=False, indent=1))
    if not a.md:
        for r in res["rows"]:
            print(f"{r['n']:3d} [{r['cat']}/{r['type'] or '-'}/{r['kind']}] "
                  f"{r['q']} → {(r['reply'] or '')[:70]}")


if __name__ == "__main__":
    main()
