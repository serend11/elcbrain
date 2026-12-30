"""进度层（2026-11-29）—— "闯关"逻辑唯一真正新的东西。

管四件事，与具体游戏无关（游戏自己解释"关卡难度"的含义）：
    · 当前第几关（stage 1..18，>18 循环回 1 且 round+1——无限套娃）
    · 尝试次数（attempts）
    · 连续达标计数（streak，连续通过 → 升关）
    · 种子签名去重（sig：同一关两次刷新不许同一布局——"随机刷新"的保证）
    · 失败换种子（失败 → 同关但签名必须变化——刷新重来）；
      连败 DOWN_AFTER 局 → 回退一档（挫败保护，2026-12-10）

kv 布局：stages.<game> = {"stage": 1..18, "round": 1, "attempts": n,
                          "wins": n, "fails": n, "streak": n, "last_sig": ""}
与 DNA 纪律的关系：进度/统计是**机制**（闯关结构），不含玩法——
玩法的价值判断仍在各游戏与他的记忆里。
"""
from __future__ import annotations

import json

MAX_STAGE = 18        # 17 个游戏 + 遗迹（第 18 关），轮完难度全升
DOWN_AFTER = 5        # 连败多少局回退一档（挫败保护，2026-12-10）
# 回退语义：stage>1 → stage-1；已在第 1 关且有轮次 → round-1 并停在第 1 关。
# 不跨轮回退到上一轮第 18 关：mul 是乘积，那样反而更难。


def state(k, game: str) -> dict:
    try:
        d = json.loads(k.kv_get(f"stages.{game}") or "")
    except Exception:
        d = {}
    d.setdefault("stage", 1)
    d.setdefault("round", 1)
    d.setdefault("attempts", 0)
    d.setdefault("wins", 0)
    d.setdefault("fails", 0)
    d.setdefault("streak", 0)
    d.setdefault("lose_streak", 0)
    d.setdefault("last_sig", "")
    return d


def _save(k, game: str, st: dict) -> None:
    k.kv_set(f"stages.{game}", json.dumps(st, ensure_ascii=False))


def stage_params(k, game: str, stage: int, rnd: int) -> dict:
    """关卡难度参数：每关 +15%、每轮 +50%、按游戏自己的自适应等级再加成。
    游戏拿这个乘数去缩放自己的难度参数（雷数/步数/棋力）。"""
    try:
        from .adaptive import state as _adstate
        lvl = _adstate(k, game)["level"]
    except Exception:
        lvl = 1
    return {"level": lvl,
            "mul": round((1.0 + 0.15 * (stage - 1)) * (1.0 + 0.5 * (rnd - 1))
                         * (1.0 + 0.3 * (lvl - 1)), 3)}


def attempt(k, game: str, new_sig: str) -> dict:
    """开一局：尝试+1；若种子签名与上次相同 → 视为未刷新（调用方须换种子）。
    返回当前进度与 sig_ok（签名是否通过去重）。"""
    st = state(k, game)
    st["attempts"] += 1
    sig_ok = new_sig != st.get("last_sig")
    st["last_sig"] = new_sig
    _save(k, game, st)
    return {"stage": st["stage"], "round": st["round"],
            "attempts": st["attempts"], "sig_ok": sig_ok,
            "params": stage_params(k, game, st["stage"], st["round"])}


def report(k, game: str, won) -> dict:
    """一局结束：**每通过一次小关就升关**（用户设计："每通过一次小关，
    下次轮到的难度会提升"），>18 循环轮次+1（无限套娃）；
    败 → streak 清零（同关刷新由调用方换种子完成）；
    **连败 DOWN_AFTER 局 → 回退一档**（挫败保护，2026-12-10）。

    为什么必须能回退：生成器一旦产出"数学不可赢"的关卡（第 12 关第 2 轮
    步数 25 < 最短路 26），只升不降 = 永久锁死。生产实测连续 42 小时 0 胜。

    won=None：这一局没有胜负概念（跑完固定步数即结束）——不算通过也不算
    失败，课程不推进（2026-12-07 P0②）。
    """
    st = state(k, game)
    if won is None:
        return {"stage": st["stage"], "round": st["round"],
                "streak": st["streak"], "wins": st["wins"],
                "fails": st["fails"], "skipped": "no_verdict"}
    if won:
        st["wins"] += 1
        st["streak"] += 1
        st["lose_streak"] = 0
        st["stage"] += 1
        if st["stage"] > MAX_STAGE:
            st["stage"] = 1
            st["round"] += 1
    else:
        st["fails"] += 1
        st["streak"] = 0
        st["lose_streak"] = int(st.get("lose_streak") or 0) + 1
        if st["lose_streak"] >= DOWN_AFTER:
            st["lose_streak"] = 0
            if st["stage"] > 1:
                st["stage"] -= 1
            elif st["round"] > 1:
                st["round"] -= 1
                # 停第 1 关：回退到上一轮第 18 关会让 mul 反而变大
    _save(k, game, st)
    return {"stage": st["stage"], "round": st["round"], "streak": st["streak"],
            "wins": st["wins"], "fails": st["fails"],
            "lose_streak": st["lose_streak"]}


def on_event(k, ev: dict) -> dict:
    """bus 订阅：一局结束 → 推进 18 关课程账本。"""
    p = (ev or {}).get("payload") or {}
    return report(k, "games", p.get("won"))


def summary(k) -> dict:
    """一页进度视图（2026-11-30 P0）。

    两套账本各司其职，但监督台只读这一处，避免"UI 读 games、游戏写
    per-game"造成的空进度：
        global  = stages.games：18 关课程（stage/round/attempts/wins/fails）
        per_game= stages.<game>：各游戏自己的难度等级与统计
    totals 是 per_game 的求和，不含 global（否则 attempt 双计）。
    """
    g = state(k, "games")
    per = {}
    try:
        rows = k.db.execute(
            "SELECT k, v FROM kv WHERE k LIKE 'stages.%'").fetchall()
    except Exception:
        rows = []
    for r in rows:
        key = r["k"] if isinstance(r, dict) or hasattr(r, "keys") else r[0]
        raw = r["v"] if isinstance(r, dict) or hasattr(r, "keys") else r[1]
        if not str(key).startswith("stages.") or key == "stages.games":
            continue
        gid = str(key)[len("stages."):]
        try:
            d = json.loads(raw or "{}")
        except Exception:
            d = {}
        if isinstance(d, dict) and gid:
            per[gid] = d
    totals = {"attempts": 0, "wins": 0, "fails": 0}
    for d in per.values():
        for f in totals:
            try:
                totals[f] += int(d.get(f) or 0)
            except (TypeError, ValueError):
                pass
    return {"global": g, "per_game": per, "totals": totals}
