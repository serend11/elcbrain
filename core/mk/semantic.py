"""语义层经验（2026-12-06）—— 让经验能换个场景用。

为什么需要
----------
用户的要求：他在游戏里学到的经验，换个场景也要适用；不能针对一个场景
训练与固定参数。

核查结论（2026-12-06）：四本经验账本**全部按世界隔离**——
  · `wm_transition`        主键 (world, state_key, action)
  · `mind.stats.{world}`   动作成功率
  · `mind.fstats.{world}`  特征族成功率
  · `strategy_arm`         feature_key 以 world 打头
每进一个新游戏，经验归零 —— 这就是"针对一个场景训练"。

但有一层东西本来就是世界无关的：`core/world/action.py` 的动作语义
(effect, selector) —— place/coord、translate/dir、remove/coord、
toggle/cell……身体把动作声明成这层词汇，器官只认这层词汇。所以经验
也该在这层词汇上**再记一本**。

机制（Beta-Binomial 共轭，不是硬切换）
--------------------------------------
    ok' = ok_本世界 + W · p_语义
    n'  = n_本世界  + W

本世界没经验（n=0）→ 读数就是语义先验 p_语义（"我在别处见过这类动作"）；
本世界经验越多 → 语义先验被淹没，收敛到本世界的真实成功率；
两者冲突 → 随 n 增长自动改口。这就是"先找类似记忆，再面对陌生场景"，
也是"参数不断成长"：经验越多，先验越准。

为什么不搞"分级回退"（本世界没有才查别处）：
硬切换会在边界上抖动——本世界刚攒 1 条经验就先验全丢。共轭形式把
"陌生 → 熟悉"做成连续的，同一个公式在两头都对。

纪律
----
- 语义键由**身体自己声明**（`world.semantics()`），本模块不认任何具体游戏；
- 语义层只是**先验**，权重 W 很小（默认 2 次等效样本）：本世界试 2 次就压过它；
- 没有任何 kv 开关：经验在哪一层可用由样本量决定，不靠人拨；
- 语义层**不写进经历账本**：账本只记本世界的真实成败（不撒谎），
  融合只发生在决策打分时。
"""
from __future__ import annotations

import json

SEM_PRIOR_N = 2.0                 # 语义先验的等效样本数
STATS_KEY = "mind.sem.stats"      # {"place|coord": {"ok": n, "n": n}}

# ── A/B 历程（2026-12-06，两轮）───────────────────────────────
# 首轮 FAIL 的原因是**台架口径错**，不是机制错：
#   · 源阶段被强制 w=0 → 源世界在"不用任何先验"的状态下攒经验，攒出来的
#     语义分布是随机游走，不是"他会玩之后的经验"。已改为两臂源阶段都开着。
#   · 判据用了 `ON >= OFF`，逐位相同时恒真 → 零效应也 PASS。已改严格大于。
#   · 语义层原记 `apply.ok`（执行成功）→ 恒真 → 融合后同偏移排序不变。
#     已改 `useful()`：只在有收益信号/终局时记。
# 燃料实测（120 拍/世界）：`translate|agent` 成功率 0.34（移动常撞墙）、
# `place|coord` 0.60（落子多数有效）——**有区分度**，不是没数据。
#
# 用户要求（2026-12-06 再次强调）：「他能在游戏学到经验，这些经验换个场景
# 也是要适用的……我们要有不断成长的参数就像是人类一样」——这就是要这种机制。
# 因此默认开启（W=2）。


def key_of(sem) -> str | None:
    """动作语义 → 世界无关的语义键 `effect|selector`；没声明语义返回 None。

    `sem` 是身体 `semantics(aid)` 的返回值（ActionSem 或等价对象）。
    只有名字形式才认；纯数字 id 不猜（猜错会把两个不同动作混成一家）。
    """
    if sem is None:
        return None
    eff = getattr(sem, "effect", None)
    sel = getattr(sem, "selector", None)
    eff, sel = str(eff or "none"), str(sel or "none")
    if eff == "none" and sel == "none":
        return None          # 没声明语义的动作不产生跨场景经验
    return f"{eff}|{sel}"


# ── 通用经验语义（2026-12-06，用户澄清后扩）─────────────────────
# 用户原话：「游戏只是一个场景，他可以在各种地方学到各种东西，就像人一样
# 读书、上网、玩游戏都可以学到东西，所以不能针对一个场景训练与固定参数」。
#
# 核查结论：`candidate.field.<world>` 也按世界隔离；读书/上网/聊天**不写
# 任何经验账本**——他读 100 本书，经验账本一条都不记。
#
# 所以语义键不只属于"游戏动作"。任何场景的**认知动作**都归到同一本账：
#   动作语义（游戏/身体）   place|coord、translate|agent …
#   认知动作（读书/上网/说） read|book、search|web、ask|person …
# 键的形状统一是 `动词|对象类`，这样"上网查攻略"和"问你"和"移动一步"
# 在同一本账里平权——这才是"经验换个场景也适用"。
#
# 纪律：不写具体场景名进键；动词/对象类由调用方声明，语义层只管记账与融合。
COGNITIVE_VERBS = ("read", "search", "ask", "listen", "watch", "recall",
                   "think", "try", "make", "give", "say", "learn")
COGNITIVE_OBJECTS = ("book", "page", "web", "person", "memory", "self",
                     "tool", "thing", "rule", "guide")


def cog_key(verb: str, obj: str) -> str | None:
    """认知动作 → 世界无关的语义键（与动作语义同一本账）。

    未知动词/对象类返回 None（不猜——猜错会把不同的事混成一家）。
    """
    v, o = str(verb or "").strip(), str(obj or "").strip()
    if v not in COGNITIVE_VERBS or o not in COGNITIVE_OBJECTS:
        return None
    return f"{v}|{o}"


def stats(k) -> dict:
    """语义层账本（世界无关）。"""
    try:
        d = json.loads(k.kv_get(STATS_KEY) or "{}")
        return d if isinstance(d, dict) else {}
    except Exception:                                      # noqa: BLE001
        return {}


def record(k, sem_key: str | None, ok: bool) -> dict | None:
    """记一次语义层结果（世界层照旧由 `mind_loop.record_result` 写）。"""
    if not sem_key:
        return None
    d = stats(k)
    a = d.setdefault(sem_key, {"ok": 0, "n": 0})
    a["n"] = int(a.get("n") or 0) + 1
    if ok:
        a["ok"] = int(a.get("ok") or 0) + 1
    try:
        k.kv_set(STATS_KEY, json.dumps(d, ensure_ascii=False))
    except Exception:                                      # noqa: BLE001
        return None
    return {"sem_key": sem_key, "ok": bool(ok), "n": a["n"],
            "rate": round(a["ok"] / a["n"], 4)}


def useful(result: dict) -> bool | None:
    """这次动作**带来了好处吗**（不是"执行成功了吗"）。

    为什么必须区分：落子/移动在执行层面几乎永远 `ok=True`——拿它当语义经验
    会让所有候选的成功率都是 1.0，融合后全体同偏移，排序不变（2026-12-06
    A/B 实测：`translate|agent` 580/580、`place|coord` 537/537，三对世界
    逐位相同，零效应）。

    语义层要记的是"这类动作有没有用"：
      · 世界给了收益信号（`signal`/`delta`）→ 用了按符号判（>0 算有用）；
      · 终局 → 赢了算有用；
      · 什么都没给 → None（**不记**：不知道有没有用，就不该当经验）。
    """
    if not isinstance(result, dict):
        return None
    if result.get("run_done"):
        # 无胜负的终局（won 缺失/None）不给信号——"跑完"不等于"有用"
        # 也不等于"没用"（2026-12-07 P0②）。
        w = result.get("won")
        return None if w is None else bool(w)
    for key in ("signal", "delta", "reward"):
        v = result.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v) > 0.0
    return None


def prior(k, sem_key: str | None) -> tuple[float, int]:
    """语义先验 (p, n)；没有样本返回 (None, 0)。"""
    if not sem_key:
        return None, 0
    a = stats(k).get(sem_key) or {}
    n = int(a.get("n") or 0)
    if n <= 0:
        return None, 0
    return float(a.get("ok") or 0) / n, n


def fuse(k, world_stats: dict, sem_keys: dict, affordances,
         *, w: float | None = None) -> dict:
    """把语义先验融进世界层账本（返回**新** dict，不改传入的）。

    只对有语义键的候选注入；本世界已有经验时先验被 n 淹没。
    `w=0` 或没有语义键 → 逐位同传入（守卫，供消融对照）。
    `w=None` → 用模块默认 `SEM_PRIOR_N`（当前 0 = 未转正）。
    """
    base = dict(world_stats or {})
    w = SEM_PRIOR_N if w is None else float(w)
    if not sem_keys or not w:
        return base
    sem = stats(k)
    for c in affordances or []:
        aid = str(c.get("id") or "")
        sk = sem_keys.get(aid)
        if not aid or not sk:
            continue
        s = sem.get(sk) or {}
        sn = int(s.get("n") or 0)
        if sn <= 0:
            continue
        p = float(s.get("ok") or 0) / sn
        h = base.get(aid) or {}
        base[aid] = {"ok": float(h.get("ok") or 0) + float(w) * p,
                     "n": float(h.get("n") or 0) + float(w),
                     "sem_n": sn, "sem_p": round(p, 4)}
    return base


def status(k) -> dict:
    """体检：语义层攒了多少经验（每个语义键的成功率）。"""
    d = stats(k)
    out = {}
    for sk, a in sorted(d.items()):
        n = int((a or {}).get("n") or 0)
        if n <= 0:
            continue
        out[sk] = {"n": n, "ok": int((a or {}).get("ok") or 0),
                   "rate": round(int((a or {}).get("ok") or 0) / n, 4)}
    return {"keys": out, "n_keys": len(out),
            "n_samples": sum(v["n"] for v in out.values()),
            "prior_w": SEM_PRIOR_N, "enabled": SEM_PRIOR_N > 0}
