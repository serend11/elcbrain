"""知识缺口（2026-12-06）—— 他自己发现"我不懂这个"。

为什么需要
----------
人不是被告知"你该学什么"才去学的。人是**撞墙之后发现自己不懂**：
  · 同一件事反复失败 → "我对这件事的理解有问题"
  · 见到没见过的对象/事件 → "这是什么？"
  · 想做一件事但没有任何可用动作 → "我缺一个能力"

此前系统只有三条被动通路（说"这是X"/"下X"/"X怎么下"），其余一律不问。
本模块把"缺口"做成**数据**（kv 里的队列），由三个探测器产生：
  1. `from_failures`：同一动作族成功率低且样本够 → 缺口（缺"怎么做"）
  2. `from_novelty`：观测到没见过的类型 → 缺口（缺"这是什么"）
  3. `from_blocked`：想做但没有可用 affordance → 缺口（缺"能力"）

纪律
----
- 缺口是**待办**，不是行为：它只进队列，由学习通道（rule_learn /
  guide_learn / 未来的通用查证）按预算消费；不写任何"看到 X 就做 Y"；
- 每类缺口有冷却（同一主题 N 拍内不重复提），不制造噪声风暴；
- 队列有上限（默认 12 条），满了丢最旧的；
- 没有开关：探测器常驻，缺口是否被消费取决于预算与查得到与否。
"""
from __future__ import annotations

import json

from .util import now

QUEUE_KEY = "gap.queue"
SEEN_KEY = "gap.seen"
MAX_QUEUE = 12
FAIL_MIN_N = 6            # 同一动作族至少试过这么多次才谈"我不懂"
FAIL_MAX_RATE = 0.34      # 成功率低于它算"撞墙"
COOLDOWN_KEY = "gap.cooldown"


def _load(k, key: str, default):
    try:
        v = json.loads(k.kv_get(key) or "")
        return v if isinstance(v, type(default)) else default
    except Exception:                                      # noqa: BLE001
        return default


def queue(k) -> list[dict]:
    """待查的知识缺口（最新的在最后）。"""
    return _load(k, QUEUE_KEY, [])


def _cooled(k, topic: str, *, every: int = 20) -> bool:
    """同一主题在冷却期内不重复入队（不制造噪声风暴）。"""
    cd = _load(k, COOLDOWN_KEY, {})
    try:
        last = int(cd.get(topic) or -10 ** 9)
    except (TypeError, ValueError):
        last = -10 ** 9
    try:
        cur = int(k.kv_get("gap.tick") or 0)
    except (TypeError, ValueError):
        cur = 0
    return (cur - last) >= int(every)


def _push(k, topic: str, why: str, kind: str, query: str = "") -> dict | None:
    """入队一条缺口；冷却期内/已在队里 → None。

    query（可选）：给上网用的可检索通名。缺口本身只记"哪个世界的哪件事"，
    检索词由生活层派生（世界名去场景后缀），这里只负责带上。
    """
    topic = str(topic or "").strip()
    if not topic or not _cooled(k, topic):
        return None
    q = queue(k)
    if any(str(x.get("topic") or "") == topic for x in q):
        return None
    item = {"topic": topic, "why": str(why)[:160], "kind": str(kind),
            "at": now(), "n": 1}
    if query:
        item["query"] = str(query)[:80]
    q.append(item)
    del q[:-MAX_QUEUE]
    k.kv_set(QUEUE_KEY, json.dumps(q, ensure_ascii=False))
    cd = _load(k, COOLDOWN_KEY, {})
    try:
        cur = int(k.kv_get("gap.tick") or 0)
    except (TypeError, ValueError):
        cur = 0
    cd[topic] = cur
    k.kv_set(COOLDOWN_KEY, json.dumps(cd, ensure_ascii=False))
    try:
        k._journal("gap", "kv", None,
                   after={"topic": topic, "kind": kind, "why": why[:80]})
    except Exception:                                      # noqa: BLE001
        pass
    return item


def tick(k) -> int:
    """推进缺口时钟（每拍 +1）。"""
    try:
        n = int(k.kv_get("gap.tick") or 0) + 1
    except (TypeError, ValueError):
        n = 1
    k.kv_set("gap.tick", str(n))
    return n


def from_failures(k, world: str, stats: dict) -> list[dict]:
    """同一动作族反复失败 → 缺口（"我不懂怎么做这件事"）。"""
    out = []
    for aid, h in (stats or {}).items():
        if not isinstance(h, dict):
            continue
        try:
            n = int(h.get("n") or 0)
            ok = int(h.get("ok") or 0)
        except (TypeError, ValueError):
            continue
        if n < FAIL_MIN_N:
            continue
        rate = ok / n
        if rate > FAIL_MAX_RATE:
            continue
        fam = str(aid).split(":", 1)[0]
        topic = f"{world}:{fam}"
        item = _push(k, topic, f"在{world}里{fam}试了{n}次只成{ok}次"
                                f"（{rate:.0%}）——我不懂怎么做", "how")
        if item:
            out.append(item)
    return out


def from_novelty(k, world: str, kinds: list[str]) -> list[dict]:
    """见到没见过的类型 → 缺口（"这是什么"）。"""
    out = []
    for t in kinds or []:
        if not str(t or "").strip():
            continue          # 空类型不是"东西"，不入队
        item = _push(k, f"{world}:{t}", f"在{world}里见到没见过的东西：{t}",
                     "what")
        if item:
            out.append(item)
    return out


def from_blocked(k, world: str, why: str = "") -> list[dict]:
    """想做但没有任何可用动作 → 缺口（"我缺一个能力"）。"""
    item = _push(k, f"{world}:capability",
                 f"在{world}里没有任何可用的动作（{why}）——我缺一个能力",
                 "capability")
    return [item] if item else []


# 显示名尾部的场景词：去掉后才是能拿去搜的通名（"五子棋世界"→"五子棋"）。
_SCENE_SUFFIX = ("探索世界", "方块世界", "世界", "小径", "残局", "竞技场")


def searchable(label: str) -> str:
    """世界/活动的显示名 → 可检索的通名。

    不写死任何游戏名表：只剥掉场景后缀，剩下的就是人们平时说的那个名字。
    """
    s = str(label or "").strip()
    for suf in _SCENE_SUFFIX:
        if len(s) > len(suf) and s.endswith(suf):
            return s[:-len(suf)].strip()
    return s


def from_outcomes(k, world: str, won, *, query: str = "",
                  note: str = "") -> list[dict]:
    """一局结束 → 没赢就是缺口（"我不懂怎么赢"）。

    与 from_failures 的分工：后者看**动作执行**成功率（`apply.ok`，几乎恒真，
    实测 124 个动作 0 个低于阈值），这里看**终局胜负**——真正有后果的证据
    （生产库 memory_pair 输 10795 局、minesweeper/gomoku 也大量输）。
    赢了说明这关已经会了 → 把对应缺口撤掉，不再追问。
    """
    topic = f"{world}:rule"
    if won is True:
        resolve(k, topic)
        return []
    if won is not False:
        return []
    q = searchable(query or world)
    item = _push(k, topic,
                 f"在{world}里一直赢不了（{note or '终局失败'}）——我不懂怎么赢",
                 "how", query=q)
    return [item] if item else []


def bump(k, topic: str) -> bool:
    """记一次「我去查过它了」（只加次数，不撤销）。

    为什么不在查过之后就 resolve：读过一段规则不等于会赢（生产实测
    记忆翻牌输 10795 局）。真学会了是**赢了**那一刻（from_outcomes 里
    `won is True` 才 resolve）。这里只记尝试次数，让 _web_query 下次
    换一条没查过的，不反复烧预算查同一件事。
    """
    q = queue(k)
    hit = False
    for x in q:
        if str(x.get("topic") or "") == str(topic):
            try:
                x["n"] = int(x.get("n") or 1) + 1
            except (TypeError, ValueError):
                x["n"] = 2
            x["tried_at"] = now()
            hit = True
            break
    if hit:
        k.kv_set(QUEUE_KEY, json.dumps(q, ensure_ascii=False))
    return hit


def resolve(k, topic: str) -> bool:
    """缺口已查清 → 出队（并记进 seen，冷却期内不再提）。"""
    q = [x for x in queue(k) if str(x.get("topic") or "") != str(topic)]
    changed = len(q) != len(queue(k))
    if changed:
        k.kv_set(QUEUE_KEY, json.dumps(q, ensure_ascii=False))
        seen = _load(k, SEEN_KEY, [])
        seen.append({"topic": str(topic), "at": now()})
        k.kv_set(SEEN_KEY, json.dumps(seen[-200:], ensure_ascii=False))
    return changed


def status(k) -> dict:
    q = queue(k)
    return {"n": len(q), "queue": [x.get("topic") for x in q],
            "kinds": sorted({str(x.get("kind") or "") for x in q}),
            "tick": int(k.kv_get("gap.tick") or 0)}
