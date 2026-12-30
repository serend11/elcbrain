"""策略臂（2026-11-30，C7）—— 在 plan/skill/bandit 之间做 UCB 选择。

不是「他喜欢哪种玩法」，而是**哪种策略在这类局面里赢得多**：
  · 每个 feature_key 一组臂；pulls/wins/steps 来自真实 game.result；
  · 无数据时默认 plan（保持旧行为，不拿没验证的策略开刀）；
  · UCB1 让冷门臂有探索机会（Auer 2002）；
  · 只存机制计数，不存内容/偏好。

文献：Daw, Niv & Dayan 2005（model-based 与 model-free 并行竞争）；
Sutton & Barto 2018（bandit/UCB）。
"""
from __future__ import annotations

import math

from .util import now

TABLE = "strategy_arm"
MODES = ("plan", "skill", "bandit")
# 跨场景先验（2026-12-07）：本场景还没账时，拿别处攒的胜负当起步顺序。
# 两道闸：别处至少试过这么多次；且至少高出 plan 这么多。
# 门槛存在的理由与 semantic 的 W 一样——先验只是先验，不能凭 3 局就把
# 整个新场景交给另一个臂。
MIN_PRIOR_PULLS = 20
PRIOR_MARGIN = 0.10


def _ensure(k) -> None:
    k.db.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE} ("
        "  feature_key TEXT NOT NULL,"
        "  mode        TEXT NOT NULL,"
        "  pulls       INTEGER DEFAULT 0,"
        "  wins        INTEGER DEFAULT 0,"
        "  steps       INTEGER DEFAULT 0,"
        "  updated_at  TEXT NOT NULL,"
        "  PRIMARY KEY(feature_key, mode))")


def _rows(k, feature_key: str) -> dict[str, dict]:
    _ensure(k)
    out = {m: {"pulls": 0, "wins": 0, "steps": 0} for m in MODES}
    try:
        for r in k.db.execute(
                f"SELECT mode,pulls,wins,steps FROM {TABLE} WHERE feature_key=?",
                (feature_key,)):
            if r["mode"] in out:
                out[r["mode"]] = {"pulls": int(r["pulls"] or 0),
                                  "wins": int(r["wins"] or 0),
                                  "steps": int(r["steps"] or 0)}
    except Exception as e:                                  # noqa: BLE001
        _journal(k, "strategy_read_error", e)
    return out


def _modes(k, feature_key: str) -> tuple[str, ...]:
    """skill 臂只有在该特征族已有成功技能时才进入候选。"""
    try:
        from . import skill
        if skill.has(k, feature_key):
            return MODES
    except Exception:                                      # noqa: BLE001
        pass
    return tuple(m for m in MODES if m != "skill")


def _global(k) -> dict[str, dict]:
    """跨场景的臂账：所有 feature_key 的 pulls/wins 求和。

    「哪种做法在这类局面里赢得多」本身是可迁移的经验：换了游戏，身体动作
    和局面结构都变了，但"先规划还是先试错"的胜负倾向不是每个场景从零开始。
    只读、只作先验，不写回任何账本（账本永远只记本场景的真实成败）。
    """
    _ensure(k)
    out = {m: {"pulls": 0, "wins": 0} for m in MODES}
    try:
        for r in k.db.execute(
                f"SELECT mode,SUM(pulls) AS p,SUM(wins) AS w FROM {TABLE} "
                "GROUP BY mode"):
            if r["mode"] in out:
                out[r["mode"]] = {"pulls": int(r["p"] or 0),
                                  "wins": int(r["w"] or 0)}
    except Exception as e:                                  # noqa: BLE001
        _journal(k, "strategy_read_error", e)
    return out


def choose(k, feature_key: str) -> str:
    """UCB1 选策略臂；全无数据 → "plan"（旧行为）。

    本场景还没账时，先看别处攒的经验：只有当某个臂在**别处**赢过足够多次、
    且明显好过 plan 时才借用；证据不够就仍是 plan（不拿没验证的策略开刀）。
    """
    rows = _rows(k, feature_key)
    modes = _modes(k, feature_key)
    total = sum(v["pulls"] for m, v in rows.items() if m in modes)
    if total <= 0:
        g = _global(k)
        gp = g["plan"]["pulls"]
        # 别处连 plan 都没试够 → 没有可比基线，用"过半"当基线（不猜他偏好什么）。
        base = (g["plan"]["wins"] / gp) if gp >= MIN_PRIOR_PULLS else 0.5
        best, best_mean = "plan", base
        for m in modes:
            if m == "plan" or g[m]["pulls"] < MIN_PRIOR_PULLS:
                continue
            mean = g[m]["wins"] / g[m]["pulls"]
            if mean >= base + PRIOR_MARGIN and mean > best_mean:
                best, best_mean = m, mean
        return best
    best_mode, best_score = "plan", float("-inf")
    for mode in modes:
        v = rows[mode]
        if v["pulls"] <= 0:
            score = float("inf")          # 未试过的臂优先探索
        else:
            mean = v["wins"] / v["pulls"]
            score = mean + math.sqrt(2.0 * math.log(max(2, total)) / v["pulls"])
        if score > best_score:
            best_mode, best_score = mode, score
    return best_mode


def record(k, feature_key: str, mode: str, won: bool, steps: int = 0) -> dict:
    mode = str(mode or "plan")
    if mode not in MODES:
        return {"ok": False, "why": f"未知策略臂 {mode}"}
    _ensure(k)
    ts = now()
    k.db.execute(
        f"INSERT INTO {TABLE}(feature_key,mode,pulls,wins,steps,updated_at) "
        "VALUES(?,?,1,?,?,?) ON CONFLICT(feature_key,mode) DO UPDATE SET "
        "pulls=pulls+1, wins=wins+excluded.wins, "
        "steps=steps+excluded.steps, updated_at=excluded.updated_at",
        (feature_key, mode, 1 if won else 0, max(0, int(steps or 0)), ts))
    return {"ok": True, "mode": mode, "won": bool(won)}


def stats(k, feature_key: str | None = None) -> dict:
    try:
        _ensure(k)
        if feature_key is None:
            rows = k.db.execute(
                f"SELECT feature_key,mode,pulls,wins,steps FROM {TABLE} "
                "ORDER BY feature_key, mode").fetchall()
        else:
            rows = k.db.execute(
                f"SELECT feature_key,mode,pulls,wins,steps FROM {TABLE} "
                "WHERE feature_key=? ORDER BY mode", (feature_key,)).fetchall()
        return {"arms": [dict(r) for r in rows]}
    except Exception as e:                                  # noqa: BLE001
        return {"arms": [], "error": f"{type(e).__name__}: {e}"[:120]}


def on_result(k, ev: dict) -> dict:
    """bus 订阅：game.result → 记录这一臂的胜负与步数。

    只有「选中的臂实际做了决定」（effective_mode == mode）才记胜；
    选中 skill 但每拍都回退 plan 的局，对 skill 臂记负——这是信用分配，
    不是把 plan 的胜利算到 skill 头上。
    """
    p = (ev or {}).get("payload") or {}
    # 胜负三态（2026-12-07 P0②）：won=None 是"这个世界没有胜负概念"（跑完
    # 一局而已）。它既不是胜也不是负，不能记成 pulls+1/wins+0 的负局。
    if p.get("won") is None:
        return {"skipped": "no_verdict"}
    fk = str(p.get("feature_key") or p.get("game") or "")
    arm = str(p.get("mode") or "plan")
    eff = str(p.get("effective_mode") or arm)
    won = bool(p.get("won")) and eff == arm
    return record(k, fk, arm, won, int(p.get("steps") or 0))


def _journal(k, op: str, e) -> None:
    try:
        k._journal(op, "kv", None,
                   after={"err": f"{type(e).__name__}: {e}"[:160]})
    except Exception:                                      # noqa: BLE001
        pass
