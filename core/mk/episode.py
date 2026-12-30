"""情景记忆：把连续的活动流切成「事件」，再讲成「今天」。

为什么需要这个模块（2026-11-26）
  他此前只有两种自我叙述：
    · 语义层（self_model）："我常处理平仓、usdt 这类事"——这是**跨情境概括**
    · 细节层（raw 流水）："我平仓了 BTC…（a1b2c3）"——这是**原始条目**
  人被问"今天做了什么"答的是**中间那一层**："上午一直在盯盘，下午翻了会儿书，
  傍晚爆了一次仓"。这一层此前是空的，所以他的回答要么是特质、要么是流水账。

理论依据
  Tulving (2002, Annual Review of Psychology)：情景记忆 vs 语义记忆——
    前者带"我当时在场"的自我觉知（autonoetic consciousness），是**时间索引**的；
    答"今天做了什么"走的是情景通路，不是语义检索。
  Conway & Pleydell-Pearce (2000, Psychological Review)：自传体记忆三层——
    人生阶段（lifetime periods）→ **概括事件（general events）** →
    事件细节（event-specific knowledge）。本模块负责中间层。
  Zacks, Speer, Swallow, Braver & Reynolds (2007, Psychological Bulletin)
    事件分割理论：人脑在线把连续活动切成事件，切点在**预测误差突变**处
    （当前模型预测不了接下来发生什么 = 新事件开始）。本模块用两个可计算的
    代理：时间间隙（活动中断）与主题漂移（内容不再可预期）。
  Eichenbaum (2014, Nature Reviews Neuroscience)：海马时间细胞按序列位置放电
    ——记忆按时间线组织是生理事实，不是我们为了方便加的表结构。
  Kahneman, Krueger, Schkade, Schwarz & Stone (2004, Science) 日重现法（DRM）：
    人类回顾一天时按**活动段**回忆（与谁、做什么），不按条目。

设计红线
  零游戏知识：不出现"交易/开仓/杠杆/房租"。活动只用**通用动词/主题词**标注
  （读、想、算、动手、说……），换任何世界都成立。
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

from . import lexicon as lex
from .util import now

TZ_CN = timezone(timedelta(hours=8))     # 他的作息按北京时间（与 resident 一致）

GAP_MIN = 25          # 活动中断超过这么久 = 新事件（时间间隙代理）
MIN_JACCARD = 0.08    # 主题与当前段漂移到这个程度 = 新事件（预测误差代理）
MIN_ITEMS = 2         # 少于这么多条不单独成段（并到邻段）
MAX_SEGMENTS = 5      # 讲"今天"最多讲几段（工作记忆容量，Miller 1956 量级）

# 通用活动形态（只含人类日常动词，无任何游戏词汇）
# 判定顺序即优先级：信息摄入 > 思量 > 动手 > 交往 > 状态
_SHAPES = (
    ("翻书", ("读", "翻", "看书", "读到", "读了", "书里")),
    ("琢磨事", ("想", "琢磨", "算", "考虑", "复盘", "怀疑", "担心", "回忆",
                "觉得", "拿不准")),
    ("动手做事", ("做", "改", "弄", "整", "试", "开始", "停", "换")),
    ("跟人说话", ("说", "问", "答", "聊", "告诉", "回复")),
    ("歇着", ("累", "困了", "歇", "睡了", "心情", "发呆", "没劲")),
)

_DAY_PARTS = ((0, 5, "深夜"), (5, 8, "清早"), (8, 11, "上午"), (11, 13, "中午"),
              (13, 17, "下午"), (17, 19, "傍晚"), (19, 23, "晚上"),
              (23, 24, "深夜"))


def day_bounds(day_offset: int = 0) -> tuple[datetime, datetime]:
    """自然日边界（北京时间）：今天/昨天/前天的 00:00–24:00。

    人的"今天"是自然日，不是"最近 24 小时"——问"今天做了什么"却把昨晚
    算进来，是机器口径（2026-11-26 线上实测踩到）。
    """
    d0 = (datetime.now(TZ_CN) + timedelta(days=day_offset)).replace(
        hour=0, minute=0, second=0, microsecond=0)
    return (d0.astimezone(timezone.utc),
            (d0 + timedelta(days=1)).astimezone(timezone.utc))


def _span_label(a: datetime, b: datetime) -> str:
    """时段说法：短段说"上午"，长段说"从深夜到上午"。"""
    if (b - a).total_seconds() >= 3.5 * 3600:
        pa, pb = _day_part(a), _day_part(b)
        return f"从{pa}到{pb}" if pa != pb else pa
    return _day_part(a)


def _day_part(dt: datetime) -> str:
    h = dt.astimezone(TZ_CN).hour
    for a, b, name in _DAY_PARTS:
        if a <= h < b:
            return name
    return "深夜"


def _parse(ts: str) -> datetime | None:
    try:
        d = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d
    except Exception:
        return None


def _topics(body: str) -> set[str]:
    """一条记忆的主题词（有信息量的，去代词开头）。"""
    out = set()
    for t in lex.content_terms(body[:120]):
        if len(t) < 2 or not lex.is_specific(t):
            continue
        if t[0] in "我你他她它这那":
            continue
        out.add(t)
        if len(out) >= 8:
            break
    return out


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _shape(bodies: list[str]) -> str:
    """这一段主要在干什么（通用活动形态）。"""
    q = sum(1 for b in bodies if str(b).rstrip().endswith(("？", "?")))
    if len(bodies) >= 2 and q >= 2 and q / len(bodies) >= 0.5:
        return "跟人说话"           # 问句为主的段 = 对话，不是做事
    best, best_n = "忙自己的事", 0
    for name, marks in _SHAPES:
        n = sum(1 for b in bodies if any(m in str(b) for m in marks))
        if n > best_n:
            best, best_n = name, n
    if bodies and best_n / len(bodies) < 0.30:
        return "忙自己的事"          # 少数几条不算这一段的形态
    return best


MAX_SPAN_H = 3.0      # 单段最长跨度：超过就切（11 小时挤成一段，人不会这么回忆）


def segments(k, hours: float = 24, gap_min: float = GAP_MIN,
             max_segments: int = MAX_SEGMENTS,
             offset_hours: float = 0.0,
             day_offset: int | None = None) -> list[dict]:
    """把最近 hours 小时的活动流切成事件段（按时间升序）。

    返回 [{"start","end","n","ids","topics","shape","bodies"}]
    失败返回 []（调用方降级，不抛）。
    """
    try:
        if day_offset is not None:
            since, end = day_bounds(day_offset)       # 自然日
        else:
            end = (datetime.now(timezone.utc)
                   - timedelta(hours=max(0.0, float(offset_hours))))
            since = end - timedelta(hours=max(1.0, float(hours)))
        rows = [dict(r) for r in k.db.execute(
            "SELECT id, body, captured_at FROM raw "
            "WHERE deleted_at IS NULL "
            "AND datetime(captured_at) >= datetime(?) "
            "AND datetime(captured_at) <= datetime(?) "
            "AND body NOT LIKE '《%' "          # 书句本身不是"我做了什么"
            "ORDER BY datetime(captured_at)", (since.isoformat(), end.isoformat()))]
    except Exception:
        return []
    if not rows:
        return []

    segs: list[dict] = []
    cur: list[dict] = []
    cur_topics: set[str] = set()
    last_dt: datetime | None = None

    def flush():
        if cur:
            segs.append({"rows": list(cur), "topics": set(cur_topics)})
            cur.clear()
            cur_topics.clear()

    for r in rows:
        dt = _parse(r["captured_at"])
        if dt is None:
            continue
        tp = _topics(r["body"] or "")
        if cur:
            gap = (dt - last_dt).total_seconds() / 60.0 if last_dt else 0.0
            span_h = (dt - cur[0]["_dt"]).total_seconds() / 3600.0
            drift = _jaccard(cur_topics, tp)
            if (gap > gap_min or span_h > MAX_SPAN_H
                    or (len(cur) >= MIN_ITEMS and drift < MIN_JACCARD and tp)):
                flush()
        cur.append({**r, "_dt": dt})
        cur_topics |= tp
        last_dt = dt
    flush()

    # 太碎且**主题相近**的段才并到前一段（主题不同的是另一件事，不能吞）
    merged: list[dict] = []
    for s in segs:
        if (merged and len(s["rows"]) < MIN_ITEMS
                and _jaccard(merged[-1]["topics"], s["topics"]) >= 0.10):
            merged[-1]["rows"].extend(s["rows"])
            merged[-1]["topics"] |= s["topics"]
        else:
            merged.append(s)

    # 超量：把最早的几段并成"早些时候"
    while len(merged) > max_segments:
        head = merged.pop(0)
        merged[0]["rows"] = head["rows"] + merged[0]["rows"]
        merged[0]["topics"] |= head["topics"]

    out = []
    for s in merged:
        rs = s["rows"]
        bodies = [r["body"] or "" for r in rs]
        # 段标签：主题词里最有代表性的两个（按出现次数）
        cnt: dict[str, int] = {}
        for b in bodies:
            for t in _topics(b):
                cnt[t] = cnt.get(t, 0) + 1
        topics = [t for t, _ in sorted(cnt.items(), key=lambda x: -x[1])[:2]]
        # 段内主题是否高度重复（流水账段：一整晚都在做同一件事）
        sigs = {tuple(sorted(_topics(b))[:3]) for b in bodies[:24]}
        uniform = len(bodies) >= 6 and len(sigs) <= 3
        out.append({
            "uniform": uniform,
            "start": rs[0]["_dt"].isoformat(),
            "end": rs[-1]["_dt"].isoformat(),
            "n": len(rs),
            "ids": [r["id"] for r in rs][:12],
            "topics": topics,
            "shape": _shape(bodies),
            "bodies": bodies,
        })
    return out


def _delta_in(k, start: datetime, end: datetime) -> float | None:
    """这一段的资源净变化（走世界接口；世界不给就 None，绝不编）。

    2026-11-28（一个世界，life.domains=1）：汇**全部活动**的账——
    「今天过得怎么样」跨活动算净变化，不是只算当前焦点那个活动。
    关（默认）逐位同旧：只读当前世界的 activity_events。
    """
    try:
        from . import world
        from . import life as _life
        if _life.domains_on(k):
            from .worlds import REGISTRY
            evs: list = []
            for wid in REGISTRY:
                try:
                    mod = world.load(wid)
                    evs.extend(mod.activity_events(k, limit=600) or [])
                except Exception:
                    pass
        else:
            evs = world.activity_events(k, limit=600)
    except Exception:
        return None
    tot, hit = 0.0, 0
    for e in evs:
        dt = _parse(e.get("at") or "")
        if dt and start <= dt <= end:
            tot += float(e.get("delta") or 0.0)
            hit += 1
    return round(tot, 2) if hit else None


def narrate(k, hours: float = 24, max_segments: int = MAX_SEGMENTS,
            offset_hours: float = 0.0,
            day_offset: int | None = None) -> dict | None:
    """把最近 hours 小时讲成"我这一天"（3-5 段，每段一句，带依据）。

    返回 {"reply","basis","segments","kind"}；无内容返回 None（调用方降级）。
    """
    segs = segments(k, hours=hours, max_segments=max_segments,
                    offset_hours=offset_hours, day_offset=day_offset)
    if not segs:
        return None
    lines: list[str] = []
    basis: list[dict] = []
    worst_i, worst_v = -1, 0.0
    totals: list[float | None] = []
    for i, s in enumerate(segs):
        a, b = _parse(s["start"]), _parse(s["end"])
        span = f"{_span_label(a, b)}{a.astimezone(TZ_CN):%H:%M}"
        if (b - a).total_seconds() >= 1800:
            span += f"–{b.astimezone(TZ_CN):%H:%M}"
        if s["shape"] == "跟人说话":
            _qs = [b for b in s["bodies"]
                   if str(b).rstrip().endswith(("？", "?"))]
            _full = (max(_qs, key=len) if _qs
                     else max(s["bodies"], key=len)).strip().rstrip("，。、 ")
        else:
            _full = max(s["bodies"], key=len).strip().rstrip("，。、 ")
        rep = _full[:26] + ("…" if len(_full) > 26 else "")
        if s.get("uniform"):
            rep = ""                      # 一直在做同一件事，不拿某一条当代表
        dv = _delta_in(k, a, b) if s["n"] >= 2 else None
        totals.append(dv)
        tail = ""
        if dv is not None and abs(dv) >= 0.2:
            tail = f"，这一段净{'赚' if dv > 0 else '亏'} {abs(dv):.1f}"
            if dv < worst_v:
                worst_i, worst_v = i, dv
        if rep:
            lines.append(f"· {span}，{s['shape']}——「{rep}」（{s['n']} 条{tail}）")
        else:
            lines.append(f"· {span}，一直在{s['shape']}（{s['n']} 条{tail}）")
        for rid in s["ids"][:2]:
            basis.append({"id": rid})
    day_word = ("这阵子" if day_offset is None
                else "今天" if day_offset == 0
                else "昨天" if day_offset == -1 else "那一天")
    head = f"{day_word}大概这么过的："
    if len(segs) == 1:
        head = f"{day_word}基本就一件事："
    body = head + "\n" + "\n".join(lines)
    if worst_i >= 0:
        body += f"\n落得最重的是第 {worst_i + 1} 段。"
    return {"reply": body, "basis": basis, "segments": segs, "kind": "episode"}


def save_episode(k) -> dict | None:
    """夜班用：把今天讲成一段，写进记忆（明天的"昨天"就有据可查）。

    与 narrate 的区别：narrate 是即时回答，这个落库成**概括事件**记忆——
    对应 Conway 三层里的 general events（人记住的是段，不是条目）。
    """
    got = narrate(k, hours=24)
    if not got:
        return None
    try:
        k.encode(f"（{now()[:10]} 这一天）{got['reply']}", source="self", gate=False,
                 voice="quoted")
        out = {"segments": len(got["segments"]), "basis": len(got["basis"])}
    except Exception as e:                       # noqa: BLE001
        return {"error": str(e)[:80]}
    # 落库的段也进 kv，方便第二天问"昨天"
    try:
        k.kv_set("episode.last", json.dumps(
            {"at": now(), "reply": got["reply"][:600],
             "ids": [b["id"] for b in got["basis"]][:20]}, ensure_ascii=False))
    except Exception:
        pass
    return out
