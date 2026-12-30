"""
认知预算（阶段 9）—— 每个认知动作都要扣费，超支就降级，不偷偷透支。

为什么需要：没有成本，预演会无限展开（"想得越多越显得努力"）；
有了预算，多想的每一步都得先说明值不值。

  think_cost = 不确定性 × 后果        （Jensen 2024 的 meta-control 工程版）
  depth      = 1 / 2 / 3             （按 think_cost 分档；不是无条件多步）
  疲劳       = 压深度                 （G4 的接口：fatigue 由调用方从身体读入）

三条硬规则：
  ① **从不超支**：charge 超了就不扣、返回 ok=False，账上永远 spent ≤ cap。
  ② 预算不够时先降深度（1 步总能想），不够 1 步才拒绝。
  ③ 每一笔都进 breakdown，按动作分开记 —— 只报总花费等于没记账。
"""
from __future__ import annotations

import json

from .util import now

CAP_DEFAULT = 50.0
STEP_COST = 0.5       # 一步预演的成本


def _day(day: str | None = None) -> str:
    return day or now()[:10]


def _cap(k) -> float:
    return float(k.kv_get("budget.cap", str(CAP_DEFAULT)) or CAP_DEFAULT)


def _row(k, day: str | None = None) -> dict:
    day = _day(day)
    cap = _cap(k)
    k.db.execute(
        "INSERT OR IGNORE INTO budget_day(day,spent,cap,breakdown) VALUES(?,0,?, '{}')",
        (day, cap))
    r = dict(k.db.execute("SELECT * FROM budget_day WHERE day=?", (day,)).fetchone())
    r["breakdown"] = json.loads(r["breakdown"] or "{}")
    return r


def budget(k, day: str | None = None) -> dict:
    r = _row(k, day)
    return {"day": r["day"], "spent": round(r["spent"], 3),
            "cap": round(r["cap"], 3),
            "remaining": round(max(0.0, r["cap"] - r["spent"]), 3),
            "breakdown": r["breakdown"]}


def charge(k, action: str, cost: float = 1.0, day: str | None = None) -> dict:
    """扣一笔认知成本。超了不扣、返回 ok=False —— 从不超支是硬规则。"""
    action = (action or "misc").strip() or "misc"
    try:
        cost = float(cost)
    except (TypeError, ValueError):
        raise ValueError("cost 必须是数字")
    if cost < 0:
        raise ValueError("cost 不能为负（想退款请改设计）")
    r = _row(k, day)
    if r["spent"] + cost > r["cap"] + 1e-9:
        return {"ok": False, "reason": f"预算不足（{r['spent']:.1f}+{cost:.1f} > {r['cap']:.1f}）",
                "spent": round(r["spent"], 3), "cap": r["cap"],
                "remaining": round(max(0.0, r["cap"] - r["spent"]), 3)}
    bd = r["breakdown"]
    bd[action] = round(float(bd.get(action, 0.0)) + cost, 3)
    k.db.execute("UPDATE budget_day SET spent=?, breakdown=? WHERE day=?",
                 (round(r["spent"] + cost, 3),
                  json.dumps(bd, ensure_ascii=False), r["day"]))
    k._journal("budget", "budget_day", r["day"],
               after={"action": action, "cost": cost,
                      "spent": round(r["spent"] + cost, 3)})
    return {"ok": True, "action": action, "cost": cost,
            "spent": round(r["spent"] + cost, 3), "cap": r["cap"],
            "remaining": round(max(0.0, r["cap"] - r["spent"] - cost), 3)}


def plan_depth(k, uncertainty: float, consequence: float,
               fatigue: float = 0.0, day: str | None = None) -> dict:
    """该多想几步？高不确定 × 高后果 → 3 步；低 → 1 步；累 → 减步。

    fatigue ∈ 0..1（G4 内感受接口：调用方从身体状态读入，本模块不耦合 creature）。
    """
    u = max(0.0, min(1.0, float(uncertainty)))
    c = max(0.0, min(1.0, float(consequence)))
    f = max(0.0, min(1.0, float(fatigue)))
    tc = round(u * c, 3)
    base = 1 if tc < 0.30 else (2 if tc < 0.70 else 3)
    depth = max(1, base - int(round(f * 2)))     # 疲劳 0.5 → -1 步；0.9 → -2 步
    rem = budget(k, day)["remaining"]
    cost = round(STEP_COST * depth, 3)
    while depth > 1 and rem < cost:              # 预算不够先降深度
        depth -= 1
        cost = round(STEP_COST * depth, 3)
    return {"think_cost": tc, "depth": depth, "cost": cost,
            "allowed": rem >= cost, "remaining": rem,
            "why": ("低不确定 × 低后果，一步足够" if base == 1 else
                    "值得多想一步" if base == 2 else
                    "高不确定 × 高后果，值得想三步") +
                   ("；疲劳压深度" if f > 0 else "")}
