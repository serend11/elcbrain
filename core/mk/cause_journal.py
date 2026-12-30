"""journal 因果边挖掘（P1⑤，2026-12-11）——「动作 → 结果」的统计因果图。

## 为什么要它

书里的因果对（`cause_pairs`）只覆盖带「因为/所以」的句子；真正贴着身体
经历的，是**做过什么 → 发生了什么**。这些事实散在几张"结果账本"里：
游戏决策（`decision_log`/`mind_decision`）、结构化经历（`experience`）、
目标执行（`journal goal_step`）、交易平仓（`journal trading_result`）、
遗迹逐步（`journal dungeon_steps`）。它们从没被聚成一张可查询的因果图。

本模块把这些账本里的 (动作, 结果) 计数聚合成边，给出：
  · `p`      P(结果 | 动作, 上下文) —— 拉普拉斯平滑（Laplace 1774）；
  · `base_p` 该结果在该世界的基线发生率；
  · `lift`   p / base_p —— 这个动作是不是把该结果推高/压低（Sheps 1959 lift）；
  · `conf`   Wilson 下界（Wilson 1927，95%）—— 样本越少越低，防止小样本瞎断言；
  · `hits/n` 支持度：一个「动作→结果」至少被观察到 MIN_HITS 次才算一条边。

**诚实边界**：这是**观察性关联**，不是干预因果（Pearl L2 见 `cause.py` 的
`do`/`settle_natural`）。`lift>1` 只说"这个动作时这个结果更常出现"，不说
"做它就会导致这个结果"。声称因果必须另走干预实验。

## 「结果」的粒度（关键设计）

不同来源的结果语义不同，本模块**保留各自的语义**并用 `src` 区分来源：
  · experience → 转移级结果：moved / mine / blocked / reveal / lose / win / …
    （把坐标级 outcome 文本归并成少量结果类，避免单例噪声）；
  · decision   → 局级结果：win / loss / draw（该决策所在这一局的胜负）；
  · goal       → ok / fail；
  · trading    → profit / loss / flat；
  · dungeon    → good / bad / flat（逐步 reward 符号）。
同一条动作会同时出现在 experience（转移级）与 decision（局级）里——那是
**两种结果范围**的两条边，不是重复：前者说"这一步走到了哪/撞了什么"，
后者说"这个决策所在的局赢没赢"。RL 里转移模型与回报本就是两本账。

## 存储

表 `journal_cause(id, src, world, stage, action, outcome, n, hits, p, base_p,
lift, conf, mean_r, first_at, last_at, updated_at)`，UNIQUE(src,world,stage,
action,outcome)。派生层：可整表 DELETE 重建（不读原文的派生数据，丢了能重算）。

## 用法

    mine(k)                         重算全表（幂等，夜班跑）
    stats(k)                        边数/上下文数/各来源分布/最强边
    edges(k, world=..., action=...) 查询边
    explain(k, world, action)       某动作在某世界的因果画像
    predict(k, world, stage, action) 给 think_trace「因果一步」算子用：这动作会带来哪些结果
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from .util import now, sha16

TABLE = "journal_cause"
MIN_HITS = 2          # 一条「动作→结果」至少被观察到这么多次才立边
WILSON_Z = 1.96       # 95% Wilson 置信区间

# 允许的结果取值范围（只用于文档/校验，不做硬约束——各源语义不同）
SOURCES = ("experience", "decision", "goal", "trading", "dungeon")


# ---------------------------------------------------------------- 建表

def _ensure(k) -> None:
    if getattr(k, "_cause_journal_ready", False):
        return
    k.db.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE}("
        "id TEXT PRIMARY KEY,"
        "src TEXT NOT NULL,"
        "world TEXT NOT NULL DEFAULT '',"
        "stage INTEGER NOT NULL DEFAULT 0,"
        "action TEXT NOT NULL DEFAULT '',"
        "outcome TEXT NOT NULL DEFAULT '',"
        "n INTEGER NOT NULL DEFAULT 0,"
        "hits INTEGER NOT NULL DEFAULT 0,"
        "p REAL,"
        "base_p REAL,"
        "lift REAL,"
        "conf REAL,"
        "mean_r REAL,"
        "first_at TEXT,"
        "last_at TEXT,"
        "updated_at TEXT,"
        "UNIQUE(src, world, stage, action, outcome))")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_wa ON {TABLE}(world, action)")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_conf ON {TABLE}(conf DESC)")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_lift ON {TABLE}(lift DESC)")
    try:
        setattr(k, "_cause_journal_ready", True)
    except Exception:                                       # noqa: BLE001
        pass


# ---------------------------------------------------------------- 结果归类

def _sign(r) -> str:
    try:
        v = float(r)
    except (TypeError, ValueError):
        v = 0.0
    # 词表统一：experience 侧 `_cat_exp` 一直写 "lose"，这里原先写 "loss"，
    # 同一个语义被劈成两条边（生产实测 lose 76 条 / loss 147 条），支持度对半砍、
    # 假设也永远对不上观测。统一到 "lose"（cards.py 也按它判输）。
    return "win" if v > 0 else ("lose" if v < 0 else "draw")


def _cat_exp(s, reward) -> str:
    """experience 的自由文本 outcome → 少量转移级结果类。

    顺序要紧：先认「撞墙/踩雷/死」这类**强结果**，再认「走到/移动到」这类
    **移动**——因为 "走到(1,0)；踩雷了" 同时含两者，真正的结果是踩雷。
    坐标级文本（"走到(3,0)"）必须归并，否则每个坐标一条边，全是 n=1 噪声。
    """
    s = s or ""
    low = s.lower()
    if "排雷" in s or "扫雷" in s:
        return "sweep"
    if "踩雷" in s or "地雷" in s or "雷" in s:
        return "mine"
    if "撞墙" in s or "墙" in s:
        return "blocked"
    if "血尽" in s or "死" in s or "败" in s or "输" in s or "loss" in low:
        return "lose"
    if "win" in low or "赢" in s or "胜" in s:
        return "win"
    if "翻开" in s or "翻" in s:
        return "reveal"
    if "移动到" in s or s.startswith("走到") or low.startswith("move"):
        return "moved"
    if "观棋" in s:
        return "spectate"
    if "想词" in s:
        return "think"
    if "继续" in s:
        return "continue"
    if "观察" in s:
        return "observe"
    if low == "ok":
        return "ok"
    return _sign(reward)


def _cat_trade(r) -> str:
    try:
        v = float(r)
    except (TypeError, ValueError):
        v = 0.0
    return "profit" if v > 0 else ("loss" if v < 0 else "flat")


# ---------------------------------------------------------------- 聚合

class _Agg:
    """(动作,结果) 计数累加器。hits=该结果出现次数；ctx/watch 用 hits 求和得 n。"""

    def __init__(self):
        self.cells: dict[tuple, dict] = {}

    def add(self, src, world, stage, action, outcome, reward, at):
        world = str(world or "")
        action = str(action or "")
        if not action or not outcome:
            return
        key = (src, world, int(stage or 0), action, str(outcome))
        c = self.cells.get(key)
        if c is None:
            c = {"hits": 0, "sum_r": 0.0, "first": at, "last": at}
            self.cells[key] = c
        c["hits"] += 1
        try:
            c["sum_r"] += float(reward) if reward is not None else 0.0
        except (TypeError, ValueError):
            pass
        if at:
            if not c["first"] or at < c["first"]:
                c["first"] = at
            if not c["last"] or at > c["last"]:
                c["last"] = at


def _cutoff(days):
    if not days:
        return None
    return (datetime.now(timezone.utc)
            - timedelta(days=float(days))).isoformat(timespec="seconds")


def _collect(k, days=None) -> _Agg:
    agg = _Agg()
    cut = _cutoff(days)
    # ① experience：结构化经历账本（转移级结果）
    try:
        sql = ("SELECT world,stage,action,outcome,reward,at FROM experience "
               "WHERE action IS NOT NULL AND action<>'' AND reward IS NOT NULL")
        args: tuple = ()
        if cut:
            sql += " AND at >= ?"
            args = (cut,)
        for x in k.db.execute(sql, args):
            agg.add("experience", x["world"], x["stage"], x["action"],
                    _cat_exp(x["outcome"], x["reward"]), x["reward"], x["at"])
    except Exception:                                       # noqa: BLE001
        pass
    # ② decision_log：局级结果（该决策所在这一局的胜负）
    try:
        from . import decision as _d
        _d._ensure(k)
        sql = ("SELECT world,stage,chosen,reward,at FROM decision_log "
               "WHERE settled_at IS NOT NULL AND chosen<>'' AND world<>'goal'")
        args = ()
        if cut:
            sql += " AND at >= ?"
            args = (cut,)
        for x in k.db.execute(sql, args):
            if x["reward"] is None:
                continue
            agg.add("decision", x["world"], x["stage"], x["chosen"],
                    _sign(x["reward"]), x["reward"], x["at"])
    except Exception:                                       # noqa: BLE001
        pass
    # ③ goal_step：目标执行成败
    try:
        sql = "SELECT at, after FROM journal WHERE op='goal_step'"
        args = ()
        if cut:
            sql += " AND at >= ?"
            args = (cut,)
        for x in k.db.execute(sql, args):
            try:
                d = json.loads(x["after"] or "{}")
            except Exception:                               # noqa: BLE001
                continue
            a = str(d.get("action") or "")
            if not a or a == "rehearse":        # 心智演练：不是真实决策
                continue
            ok = bool(d.get("ok"))
            agg.add("goal", "goal", 0, a, "ok" if ok else "fail",
                    1.0 if ok else -1.0, x["at"])
    except Exception:                                       # noqa: BLE001
        pass
    # ④ trading_result：平仓盈亏
    try:
        sql = "SELECT at, after FROM journal WHERE op='trading_result'"
        args = ()
        if cut:
            sql += " AND at >= ?"
            args = (cut,)
        for x in k.db.execute(sql, args):
            try:
                d = json.loads(x["after"] or "{}")
            except Exception:                               # noqa: BLE001
                continue
            a = str(d.get("act") or "")
            if not a:
                continue
            agg.add("trading", "trading", 0, a, _cat_trade(d.get("realized")),
                    d.get("realized"), x["at"])
    except Exception:                                       # noqa: BLE001
        pass
    # ⑤ dungeon_steps：逐步动作，配对同 aid 的 reward
    try:
        sql = "SELECT at, after FROM journal WHERE op='dungeon_steps'"
        args = ()
        if cut:
            sql += " AND at >= ?"
            args = (cut,)
        for x in k.db.execute(sql, args):
            try:
                d = json.loads(x["after"] or "{}")
            except Exception:                               # noqa: BLE001
                continue
            cur = None
            for s in (d.get("steps") or []):
                op = (s.get("op") or "dungeon_act")
                if op == "dungeon_act":
                    cur = str(s.get("aid") or "")
                elif op == "dungeon_reward":
                    aid = str(s.get("aid") or "")
                    if cur and aid == cur:
                        rw = s.get("reward")
                        agg.add("dungeon", "dungeon", 0, aid,
                                _cat_trade(rw).replace("profit", "good")
                                .replace("loss", "bad").replace("flat", "flat"),
                                rw, x["at"])
                        cur = None
    except Exception:                                       # noqa: BLE001
        pass
    return agg


# ---------------------------------------------------------------- 统计量

def _wilson(hits: int, n: int, z: float = WILSON_Z) -> float:
    """Wilson 得分区间下界（95%）。样本少 → 下界低 → conf 低（不瞎断言）。"""
    n = int(n)
    hits = int(hits)
    if n <= 0:
        return 0.0
    phat = hits / n
    denom = 1.0 + z * z / n
    centre = phat + z * z / (2 * n)
    margin = z * ((phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5)
    lo = (centre - margin) / denom
    return round(max(0.0, min(1.0, lo)), 4)


def mine(k, *, days=None, min_hits: int = MIN_HITS) -> dict:
    """重算因果边全表（幂等：先 DELETE 再 INSERT）。返回统计摘要。"""
    _ensure(k)
    agg = _collect(k, days)
    cells = agg.cells
    # 由 cells 反推各层分母
    ctx_n: dict = defaultdict(int)           # (src,world,stage,action) → 总观测
    ctx_outcomes: dict = defaultdict(set)    # 同上 → 见过的结果集合
    world_n: dict = defaultdict(int)         # (src,world) → 总观测
    world_out: dict = defaultdict(int)       # (src,world,outcome) → 该结果次数
    world_outcomes: dict = defaultdict(set)  # (src,world) → 结果集合
    for (src, world, stage, action, outcome), c in cells.items():
        h = c["hits"]
        ctx = (src, world, stage, action)
        ctx_n[ctx] += h
        ctx_outcomes[ctx].add(outcome)
        world_n[(src, world)] += h
        world_out[(src, world, outcome)] += h
        world_outcomes[(src, world)].add(outcome)

    ts = now()
    k.db.execute(f"DELETE FROM {TABLE}")
    written = 0
    wctx: set = set()                        # 已落库边覆盖的 (world,stage,action)
    for (src, world, stage, action, outcome), c in cells.items():
        hits = c["hits"]
        if hits < min_hits:
            continue
        wctx.add((world, int(stage or 0), action))
        ctx = (src, world, stage, action)
        n = ctx_n[ctx]
        k_out = len(ctx_outcomes[ctx]) or 1
        p = (hits + 1) / (n + k_out)                       # Laplace 平滑
        wn = world_n[(src, world)]
        k_w = len(world_outcomes[(src, world)]) or 1
        base_p = (world_out[(src, world, outcome)] + 1) / (wn + k_w)
        lift = p / max(base_p, 1e-9)
        # 经验贝叶斯（2026-12-13）：先从"本世界同一结果的基线"借 4 条等效证据，
        # 再算 Wilson 下界。为什么：纯计数要 5 次才敢用，而人看 2 次就敢猜——
        # 差别不在胆量，在于**先验也带样本量**（base_p 来自本世界全部观测，
        # 不是拍脑袋 0.9）。先验弱（K 小）→ 假阳性不升；先验强（本世界见过
        # 上千次同类结果）→ 新动作 2 次就能立边。
        _K = 4.0
        prior_hits = base_p * _K
        conf = _wilson(hits + prior_hits, n + _K)
        mean_r = (c["sum_r"] / hits) if hits else None
        rid = sha16(f"jc|{src}|{world}|{stage}|{action}|{outcome}")
        k.db.execute(
            f"INSERT OR REPLACE INTO {TABLE}(id,src,world,stage,action,outcome,"
            "n,hits,p,base_p,lift,conf,mean_r,first_at,last_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (rid, src, world, int(stage), action, outcome, int(n), int(hits),
             round(p, 4), round(base_p, 4), round(lift, 4), conf,
             (round(mean_r, 4) if mean_r is not None else None),
             c["first"], c["last"], ts))
        written += 1
    try:
        k.db.commit()
    except Exception:                                       # noqa: BLE001
        pass
    summ = {"edges": written, "cells": len(cells),
            "contexts": len(wctx), "min_hits": int(min_hits)}
    try:
        k._journal("cause_journal_mine", TABLE, None, after=summ)
    except Exception:                                       # noqa: BLE001
        pass
    return summ


# ---------------------------------------------------------------- 查询

def stats(k, *, top: int = 8) -> dict:
    """边数 / 上下文数 / 各来源分布 / 支持度分层 / 最强边。"""
    _ensure(k)
    rows = [dict(r) for r in k.db.execute(f"SELECT * FROM {TABLE}")]
    total = len(rows)
    by_sup = {f"hits>={t}": sum(1 for r in rows if (r["hits"] or 0) >= t)
              for t in (1, 2, 3, 5, 10)}
    by_src: dict = defaultdict(int)
    by_world: dict = defaultdict(int)
    contexts = set()
    for r in rows:
        by_src[r["src"]] += 1
        by_world[r["world"]] += 1
        contexts.add((r["world"], r["stage"], r["action"]))
    # 排序用 conf 而非裸 lift：lift 的分母 base_p 取自「整世界边际」，稀有终局
    # 结果（如 gomoku win 每步占比 <1%）会把 base_p 拉得极小、lift 撑到几百倍，
    # 即使 hits=2 也能排第一——那是"假强"。用 Wilson 下界排，并要求 hits≥3、
    # conf≥0.15，才让"这个动作确实更常带来这个结果"站得住。
    strong = [r for r in rows
              if (r["hits"] or 0) >= 3 and (r["conf"] or 0) >= 0.15
              and (r["lift"] or 0) > 1.0]
    strong.sort(key=lambda r: (-(r["conf"] or 0), -(r["lift"] or 0)))
    return {
        "edges": total,
        "contexts": len(contexts),
        "by_support": by_sup,
        "by_src": dict(by_src),
        "by_world": dict(sorted(by_world.items(), key=lambda kv: -kv[1])),
        "top": [{"src": r["src"], "world": r["world"], "stage": r["stage"],
                 "action": r["action"], "outcome": r["outcome"],
                 "n": r["n"], "hits": r["hits"], "p": r["p"],
                 "base_p": r["base_p"], "lift": r["lift"], "conf": r["conf"]}
                for r in strong[:top]],
    }


def edges(k, *, world: str | None = None, action: str | None = None,
          outcome: str | None = None, src: str | None = None,
          min_hits: int = MIN_HITS, min_conf: float = 0.0,
          min_lift: float = 0.0, order: str = "lift", limit: int = 100) -> list[dict]:
    """按条件查边，默认按 lift 降序。"""
    _ensure(k)
    where = ["hits >= ?", "conf >= ?", "lift >= ?"]
    args: list = [int(min_hits), float(min_conf), float(min_lift)]
    if world is not None:
        where.append("world = ?")
        args.append(str(world))
    if action is not None:
        where.append("action = ?")
        args.append(str(action))
    if outcome is not None:
        where.append("outcome = ?")
        args.append(str(outcome))
    if src is not None:
        where.append("src = ?")
        args.append(str(src))
    col = {"lift": "lift", "conf": "conf", "n": "n", "hits": "hits",
           "p": "p"}.get(order, "lift")
    args.append(max(1, int(limit)))
    return [dict(r) for r in k.db.execute(
        f"SELECT * FROM {TABLE} WHERE {' AND '.join(where)} "
        f"ORDER BY {col} DESC, hits DESC LIMIT ?", tuple(args))]


def explain(k, world: str, action: str) -> dict:
    """某动作在某世界的因果画像：它最常带来哪些结果、lift 各是多少。"""
    rows = edges(k, world=world, action=action, min_hits=1, limit=50)
    outs = sorted(rows, key=lambda r: (-(r["p"] or 0), -r["hits"]))
    return {
        "world": world, "action": action,
        "n": (outs[0]["n"] if outs else 0),
        "outcomes": [{"outcome": r["outcome"], "p": r["p"],
                      "base_p": r["base_p"], "lift": r["lift"],
                      "conf": r["conf"], "hits": r["hits"], "src": r["src"]}
                     for r in outs],
    }


def predict(k, world: str, action: str, stage: int | None = None,
            *, limit: int = 6) -> list[dict]:
    """给 think_trace「因果一步」算子用：这动作在 (world,stage) 下会带来哪些结果。

    按 p 降序取前几条（含 conf 判可信度）。stage=None 时聚合该世界全部 stage。
    """
    rows = edges(k, world=world, action=action, min_hits=MIN_HITS, limit=200)
    if stage is not None:
        rows = [r for r in rows if int(r["stage"]) == int(stage)] or rows
    rows.sort(key=lambda r: (-(r["p"] or 0), -r["hits"]))
    return [{"outcome": r["outcome"], "p": r["p"], "base_p": r["base_p"],
             "lift": r["lift"], "conf": r["conf"], "hits": r["hits"],
             "n": r["n"], "src": r["src"]} for r in rows[:limit]]
