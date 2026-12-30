"""策略学习（L3）—— 学会"怎么想"，而不是一直用手写的阈值。

现在"何时想、想多深、跳多远"全是人拍的数：threshold=0.35、depth 1–3、breadth 1–2。
这一层把"怎么想"变成可选择的臂，用 UCB1 选出**实际有产出**的那一档：

  省   threshold 0.60 / 深度 1 / 近联想
  中   threshold 0.35 / 深度 2 / 远联想
  猛   threshold 0.15 / 深度 3 / 远联想

为什么是离散三档、不是连续调参：几十个样本上连续调参必然过拟合；
三档先能分出"哪种性格在你这儿更管用"，再谈细调（Daw 2006 的探索-利用；
UCB1 见 Auer 2002）。

奖励是**迟到的**：一次思考 7 天内产出的候选被采纳（或预测命中）→ 1，否则 0。
迟到的奖励意味着早期均值不可信，所以 UCB 的探索项在这里不是装饰。
"""
from __future__ import annotations

import math
from datetime import timedelta

from .util import _dt, now

ARMS: dict[str, dict] = {
    "省": {"threshold": 0.60, "depth": 1, "breadth": 1,
           "desc": "门槛高、想得浅，只在真有必要时动"},
    "中": {"threshold": 0.35, "depth": 2, "breadth": 2,
           "desc": "默认档：普通门槛、想两步"},
    "猛": {"threshold": 0.15, "depth": 3, "breadth": 2,
           "desc": "门槛低、想得深，容易钻牛角尖"},
}


def enabled(k) -> bool:
    """策略器官（2026-11-29 转正：policy.on 已删，无条件生效）。"""
    return True


def _init(k) -> None:
    for name in ARMS:
        k.db.execute("INSERT OR IGNORE INTO policy_arm(name,pulls,reward) "
                     "VALUES(?,0,0)", (name,))


def _rows(k) -> list[dict]:
    _init(k)
    return [dict(r) for r in k.db.execute(
        "SELECT name,pulls,reward FROM policy_arm")]


def choose(k) -> dict:
    """UCB1：冷启动每个臂先各抽一次；之后 mean + sqrt(2 ln N / n)。"""
    rows = _rows(k)
    for r in rows:                      # 没试过的先试
        if int(r["pulls"]) == 0:
            return {"arm": r["name"], **ARMS[r["name"]], "why": "冷启动：没试过"}
    total = sum(int(r["pulls"]) for r in rows)
    best = None
    for r in rows:
        n = int(r["pulls"])
        mean = float(r["reward"]) / n
        ucb = mean + math.sqrt(2.0 * math.log(total) / n)
        if best is None or ucb > best[0]:
            best = (ucb, r["name"], mean)
    ucb, name, mean = best
    return {"arm": name, **ARMS[name],
            "why": f"UCB {ucb:.3f}（均值 {mean:.2f}，抽了 "
                   f"{next(int(r['pulls']) for r in rows if r['name'] == name)} 次）"}


def record(k, arm: str, run_id: int | None = None) -> int:
    """记一次"抽了这个臂"，等 7 天后结算奖励。"""
    if arm not in ARMS:
        raise ValueError(f"没有这个策略臂：{arm}")
    _init(k)
    k.db.execute("UPDATE policy_arm SET pulls=pulls+1 WHERE name=?", (arm,))
    cur = k.db.execute(
        "INSERT INTO policy_run(at,arm,run_id,reward,settled_at) VALUES(?,?,?,NULL,NULL)",
        (now(), arm, run_id))
    return cur.lastrowid


def settle(k, days: int = 7) -> dict:
    """结算到期的策略运行：7 天内有没有候选被采纳（或预测命中）。"""
    cutoff = (_dt(now()) - timedelta(days=days)).isoformat(timespec="seconds")
    rows = [dict(r) for r in k.db.execute(
        "SELECT id,at,arm FROM policy_run WHERE settled_at IS NULL AND at <= ?",
        (cutoff,))]
    rewarded = 0
    for r in rows:
        end = (_dt(r["at"]) + timedelta(days=days)).isoformat(timespec="seconds")
        ok = k.db.execute(
            "SELECT 1 FROM hypothesis WHERE status='accepted' "
            "AND created_at >= ? AND created_at <= ? LIMIT 1",
            (r["at"], end)).fetchone()
        if not ok:
            ok = k.db.execute(
                "SELECT 1 FROM prediction WHERE status='hit' "
                "AND settled_at >= ? AND settled_at <= ? LIMIT 1",
                (r["at"], end)).fetchone()
        reward = 1.0 if ok else 0.0
        k.db.execute("UPDATE policy_run SET reward=?, settled_at=? WHERE id=?",
                     (reward, now(), r["id"]))
        k.db.execute("UPDATE policy_arm SET reward=reward+? WHERE name=?",
                     (reward, r["arm"]))
        rewarded += 1
    if rewarded:
        k._journal("policy_settle", "policy_run", None,
                   after={"settled": rewarded})
    return {"settled": rewarded}


def stats(k) -> dict:
    rows = _rows(k)
    out = []
    for r in rows:
        n = int(r["pulls"])
        out.append({"arm": r["name"], "pulls": n,
                    "reward": round(float(r["reward"]), 2),
                    "mean": round(float(r["reward"]) / n, 3) if n else None})
    best = max((x for x in out if x["pulls"]), key=lambda x: x["mean"] or 0,
               default=None)
    return {"arms": out, "best": best["arm"] if best else None,
            "open": k.db.execute(
                "SELECT count(*) FROM policy_run WHERE settled_at IS NULL"
            ).fetchone()[0]}
