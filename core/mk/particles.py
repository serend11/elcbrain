"""句末语气词习得（D5，2026-11-28）——从用户输入里长出自己的口癖。

## 依据

- Tomasello 2003 用法建构：句末语气词不是可自由拼接的词汇，而是**构式的一
  部分**——"好啊""走吧""是这样呢"是整块从输入里切出来学的。频率决定先学
  哪一个，不是先学"语气词"再套语法。
- 方梅 2006《北京话语气词》：语气词的分布由**语境**决定（陈述/疑问/感叹各有
  自己的高频词），同一句话里换语气词，语气就散了。所以本模块按 context 分开
  统计，pick 也按 context 取，不混用一个总分布。

## 只学不编

开关 `particles.on` 默认 0。关闭时 pick 直接返回 ""（不学、不写 kv），逐位
同旧行为。学的对象只有 `source='user'` 且未删除的句子——别人说的话、我自己的
回复不算口癖。

## 存储

kv `lang.particles` =
    {"n": 句数,
     "by_particle": {词: 次数},
     "by_context": {语境: {词: 次数}},
     "at": iso}
kv `particles.seed`（可选）：固定随机种子，让 pick 在测试/回放里确定。

## 用法

    particles.learn(k, days=7)
    particles.pick(k, ctx="陈述")     # -> "啊" / ""（无数据回落均匀）
    particles.stats(k)                # -> 摘要（null 安全）
"""
from __future__ import annotations

import json
import random
import re
from datetime import datetime, timedelta, timezone

from .util import now

KV_DIST = "lang.particles"
KV_SEED = "particles.seed"

# 句末语气词集合。只认"整句最后一个字"，见 _final_particle。
PARTICLES = ("啊", "吧", "呢", "嘛", "哦", "呀", "啦", "呗", "哈", "嗯", "么")

# 「么」的假阳性护栏：这些词以么结尾但不是语气词（什么/怎么/那么/这么）。
_NOT_PARTICLE_BIGRAMS = ("什么", "怎么", "那么", "这么", "多么", "要么")

# 句子切分：保留标点，句末语气词靠标点后的最后一个字判断。
_UNIT_RE = re.compile(r"(?<=[。！？!?；;])|\n+")


def on(k) -> bool:
    """具身粒子（2026-11-29 转正：particles.on 已删，无条件生效）"""
    return True


def _units(body: str) -> list[str]:
    """把一段原文切成句子单元（标点跟着前一句走）。"""
    out = []
    for p in _UNIT_RE.split(body or ""):
        s = (p or "").strip()
        if s:
            out.append(s)
    return out


def _context(unit: str) -> str:
    """语境分类。感叹优先（！），其次疑问（？/吗/呢/吧），否则陈述。"""
    s = unit or ""
    if "！" in s or "!" in s:
        return "感叹"
    if "？" in s or "?" in s or "吗" in s or s.rstrip("。！？!?；;，, ").endswith(("呢", "吧")):
        return "疑问"
    return "陈述"


def _final_particle(unit: str) -> str:
    """取句末语气词；不是语气词返回 ""。"""
    s = (unit or "").rstrip("。！？!?；;，,、 \t\"'”’")
    if not s:
        return ""
    ch = s[-1]
    if ch not in PARTICLES:
        return ""
    if len(s) >= 2 and s[-2:] in _NOT_PARTICLE_BIGRAMS:
        return ""
    return ch


def learn(k, days: int = 7) -> dict:
    """扫最近 `days` 天的用户句，更新语气词分布。返回新分布。"""
    try:
        cutoff = (datetime.now(timezone.utc)
                  - timedelta(days=max(0, int(days)))).isoformat(timespec="seconds")
        rows = k.db.execute(
            "SELECT body FROM raw WHERE source='user' AND deleted_at IS NULL "
            "AND captured_at >= ?", (cutoff,)).fetchall()

        n = 0
        by_particle: dict[str, int] = {}
        by_context: dict[str, dict[str, int]] = {}
        for row in rows:
            for unit in _units(row["body"]):
                n += 1
                word = _final_particle(unit)
                if not word:
                    continue
                by_particle[word] = by_particle.get(word, 0) + 1
                ctx = _context(unit)
                slot = by_context.setdefault(ctx, {})
                slot[word] = slot.get(word, 0) + 1

        dist = {"n": n, "by_particle": by_particle,
                "by_context": by_context, "at": now()}
        k.kv_set(KV_DIST, json.dumps(dist, ensure_ascii=False, sort_keys=True))
        return dist
    except Exception as e:                                 # noqa: BLE001
        try:
            k._journal("particles_err", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:80]})
        except Exception:                                  # noqa: BLE001
            pass
        raise


def _load(k) -> dict:
    try:
        raw = k.kv_get(KV_DIST)
        return json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}


def pick(k, ctx: str = "陈述", rng=None) -> str:
    """按 ctx 的分布抽样一个句末语气词。开关关 → ""。"""
    if not on(k):
        return ""
    try:
        dist = _load(k)
        table = (dist.get("by_context") or {}).get(ctx) or {}
        words = [w for w, c in table.items() if int(c or 0) > 0]
        weights = [int(table[w]) for w in words]
        if not words:
            # 无该语境数据：回落均匀（仍受开关约束）。
            words = list(PARTICLES)
            weights = [1] * len(words)
        if rng is None:
            seed = k.kv_get(KV_SEED)
            rng = random.Random(int(seed)) if seed not in (None, "") else random
        return rng.choices(words, weights=weights, k=1)[0]
    except Exception as e:                                 # noqa: BLE001
        try:
            k._journal("particles_err", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:80]})
        except Exception:                                  # noqa: BLE001
            pass
        raise


def stats(k) -> dict:
    """分布摘要（null 安全）。top 为按次数降序的前 3。"""
    dist = _load(k) or {}
    by_particle = {w: int(c) for w, c in (dist.get("by_particle") or {}).items()}
    top = sorted(by_particle.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    return {"n": int(dist.get("n", 0)),
            "by_particle": by_particle,
            "by_context": dist.get("by_context") or {},
            "top": top,
            "at": dist.get("at")}
