"""经验三元组（A1，2026-11-28）——词↔动作↔结果：让词真正接地。

## 依据

- Harnad 1990（符号接地问题）：词的意义来自它参与过的感知运动经验，
  只靠词与词之间的定义关系永远悬空。
- Barsalou 2008（情境模拟）：概念在具体情境（动作 + 结果）中被激活，
  脱离情境的共现只是噪声。
- 因此这里不做全库共现，只做**结算窗口**内的三元绑定：他（老师）最近
  说过的词、他刚执行的动作、动作带来的结果——三者在同一窗口才计一分。

## 存储

表 `word_act_result(term, affordance, world, reward_sum, n, updated_at)`：
`reward_mean = reward_sum / n` 查询时算（避免浮点漂移）。
可重建层：删表不丢原文。

## 开关

`ground.on` 已于 2026-11-29 转正（`on()` 恒为 True，旧开关已删）。
现在收哪些来源由 `grounding.sources` 白名单决定：默认
`user,world,tutorial,teacher`，**不含 web**（网页不是"他说过的话"）。

## 用法

- `bind(k, affordance, reward, world=)`：结算点调用（dungeon 的
  `_learn_transition`、trading 的平仓结算）。窗口内没有白名单来源
  （`grounding.sources`，默认 user/world/tutorial/teacher）的词就跳过
  ——web 等外部语料不冒充「他说过的词」。
- `lookup(k, term)`：查这个词绑过哪些动作与平均结果（按样本数排序）。
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

from .util import now

SOURCES_KV = "grounding.sources"   # 可配来源白名单（逗号分隔）
# 默认只收"对我说的话"：用户 + 世界里的老师/教程。
# web 不默认收——网页是外部语料，不是「他说过的词」，要收得显式配置。
DEFAULT_SOURCES = ("user", "world", "tutorial", "teacher")
WINDOW_MIN = 30          # 结算窗口（分钟）：只绑最近这一段时间里他说过的词
MAX_TERMS = 4            # 每次最多绑几个词（宁少不滥）
MIN_LEN = 2

# 不当经验词的二元组（疑问/指代/功能碎片）
_STOP_T = ("什么", "怎么", "为什", "么样", "这个", "那个", "一个", "我们",
           "你们", "他们", "自己", "现在", "今天", "可以", "是不", "不是",
           "就是", "还是", "然后", "因为", "所以", "但是", "如果")


def on(k) -> bool:
    """落地证据（2026-11-29 转正：ground.on 已删，线上=1，无条件）。"""
    return True


def _sources(k) -> list[str]:
    """当前参与绑定的来源白名单（kv `grounding.sources`，逗号分隔）。

    默认 `user,world,tutorial,teacher`——老师的话按设计稿以
    `source='world', voice='other'` 落库，必须收进来；`web` 不收。
    只有显式配置才会改变；配置为空/读不到时回退默认（不静默变成"全收"）。
    """
    try:
        raw = k.kv_get(SOURCES_KV)
    except Exception:
        raw = None
    out: list[str] = []
    for s in str(raw or "").split(","):
        s = s.strip()
        if s and s not in out:
            out.append(s)
    return out or list(DEFAULT_SOURCES)


def _user_terms(k) -> list[str]:
    """最近窗口内他说过的内容词（双字组，去停用，最多 MAX_TERMS 个）。

    「他」不只有用户：老师/世界的命名（source='world'）与教程
    （source='tutorial'）同样算数——词-动作-结果的绑定本来就要靠
    教师示范，只认 source='user' 会让老师的话永远进不了窗口。
    来源范围由 `grounding.sources` 白名单决定（默认不含 web）。
    """
    try:
        cut = (datetime.now(timezone.utc)
               - timedelta(minutes=WINDOW_MIN)).isoformat(timespec="seconds")
        srcs = _sources(k)
        marks = ",".join("?" * len(srcs))
        rows = k.db.execute(
            f"SELECT body FROM raw WHERE source IN ({marks}) AND deleted_at IS NULL "
            "AND captured_at >= ? ORDER BY captured_at DESC LIMIT 3",
            (*srcs, cut)).fetchall()
    except Exception:
        return []
    out: list[str] = []
    for r in rows:
        for t in re.findall(r"[\u4e00-\u9fff]{%d}" % MIN_LEN, r["body"] or ""):
            if t in _STOP_T or any(s in t for s in ("为什", "么样", "是不")):
                continue
            if t not in out:
                out.append(t)
            if len(out) >= MAX_TERMS:
                return out
    return out


def bind(k, affordance: str, reward: float, world: str | None = None) -> dict:
    """结算点绑定：窗口内的用户词 × 刚执行的动作 × 结果。

    开关关闭 / 没有词 / 没有动作 → {"bound": 0}（不猜、不编）。
    """
    if not on(k):
        return {"skipped": "ground.on=off"}
    aff = str(affordance or "").strip()[:40]
    if not aff:
        return {"bound": 0, "why": "无动作"}
    terms = _user_terms(k)
    if not terms:
        return {"bound": 0, "why": "窗口内没有他说过的词"}
    wid = world or "trading"
    at = now()
    n_ok = 0
    for t in terms:
        try:
            k.db.execute(
                "INSERT INTO word_act_result"
                "(term, affordance, world, reward_sum, n, updated_at) "
                "VALUES(?,?,?,?,1,?) "
                "ON CONFLICT(term, affordance, world) DO UPDATE SET "
                "reward_sum=reward_sum+excluded.reward_sum, "
                "n=n+1, updated_at=excluded.updated_at",
                (t, aff, wid, float(reward or 0.0), at))
            n_ok += 1
        except Exception as e:                               # noqa: BLE001
            try:
                k._journal("ground_err", "kv", None,
                           after={"err": f"{type(e).__name__}: {e}"[:80]})
            except Exception:
                pass
    if n_ok:
        try:
            k._journal("ground_bind", "kv", None,
                       after={"n": n_ok, "affordance": aff,
                              "reward": round(float(reward or 0.0), 4),
                              "world": wid})
        except Exception:
            pass
    return {"bound": n_ok, "terms": terms}


def lookup(k, term: str, limit: int = 3) -> list[dict]:
    """这个词绑过的动作与平均结果（按样本数降序）。没有 → []。"""
    t = (term or "").strip()
    if not t:
        return []
    try:
        rows = k.db.execute(
            "SELECT term, affordance, world, reward_sum, n, updated_at "
            "FROM word_act_result WHERE term=? ORDER BY n DESC, updated_at DESC "
            "LIMIT ?", (t, int(limit))).fetchall()
    except Exception:
        return []
    out = []
    for r in rows:
        d = dict(r)
        d["reward_mean"] = round(float(d["reward_sum"]) / max(1, int(d["n"])), 4)
        out.append(d)
    return out


def stats(k) -> dict:
    """观测：绑了多少词/动作（面板与体检可查）。"""
    try:
        n = k.db.execute("SELECT count(*) FROM word_act_result").fetchone()[0]
        terms = k.db.execute(
            "SELECT count(DISTINCT term) FROM word_act_result").fetchone()[0]
        return {"rows": int(n), "terms": int(terms)}
    except Exception:
        return {"rows": 0, "terms": 0}
