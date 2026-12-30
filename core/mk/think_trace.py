"""带类型的少步思维轨迹（P1⑥，2026-12-11）—— 把事情"想清楚"的少步算子账。

为什么需要
----------
P2⑧ 给了有界模拟（transition.plan）与密集惊喜剪枝，但"为什么这么想、
走了哪几步、每一步读到什么"没有一本可审计的账。本模块把"少步思考"拆成
**带类型的算子**，每次思考落一条 `think_trace`，回答四类问题：
  读了什么数（取数）、谁大谁小（比较）、是不是这样（否定）、
  这个动作会带来什么（因果一步）、不做会怎样（反事实）。

五个算子（都是纯函数/只读；因果两步读 cause 派生账本）
------------------------------------------------------
  fetch          取数：从具名来源读一个值（如 bandit 里某动作的 Q）
  compare        比较：两值按 gt/lt/ge/le/eq/ne 得布尔
  negate         否定：把命题取反
  causal         因果一步：cause_journal.predict —— 这动作会带来哪些结果
  counterfactual 反事实：cause.counterfactual —— 不做它会怎样（模型推演）

门控（budget + surprise/efe：先算"该不该想"，再算"想几步"）
----------------------------------------------------------
  启动门：surprise ≥ SURPRISE_MIN 或 efe ≥ EFE_MIN 才想；否则如实空转
          —— 没有惊讶、没有信息价值，多想一步就是浪费。（V1：无 kv 开关，常开
          但受门控；只在仲裁僵局等有由头时启动。）
  步数门：budget.plan_depth(uncertainty, consequence) 给 1/2/3 步（疲劳、
          预算不足会压步；一步都想不起时如实返回 started=False）。
  每一步都 budget.charge（从不超支：charge 失败即停步）。

纪律
----
  · 零 LLM、零训练、零新依赖（只用标准库 + 本仓派生层）；
  · 只读派生账本（cause_journal / cause / budget），不写 raw；
  · 缺数据如实标 known=False，绝不编一个结果；
  · 同输入同输出（不含墙钟/随机量；记录带 at 只为审计）。

接线
----
  V1：推演**前置**到 `mind_loop.decide` 仲裁之前（`_pre_arbitrate_think`，
  只在分差 < margin 的僵局触发，受 budget/惊讶门控；无 kv 开关）。
  `snap_from_thought` 保留为拍后可调用的纯函数/测试入口，不再由
  agent_trace.snap 默认调用（避免"想在行动之后"）。落账 op='think_trace'。
"""
from __future__ import annotations

import json

from .util import now

SWITCH = "think.trace"        # 已删的旧 kv 键名，仅留作迁移对照
SURPRISE_MIN = 0.25           # 预测误差到这个量级才值得想（模块常量，非开关）
EFE_MIN = 0.05                # 信息价值（EFE）到这个量级才值得想


# ═══════════════════════════════════════════════════════════
#  基础
# ═══════════════════════════════════════════════════════════
def _num(x):
    """尽量转 float；拿不到就 None（缺数据不猜）。"""
    try:
        if x is None:
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def on(k) -> bool:
    """V1：思考常开（`think.trace` kv 开关已删）；想几步由 budget/惊讶门控决定。"""
    return True


_RELS = {
    "gt": lambda a, b: a > b,
    "lt": lambda a, b: a < b,
    "ge": lambda a, b: a >= b,
    "le": lambda a, b: a <= b,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
}


# ═══════════════════════════════════════════════════════════
#  五个带类型的算子（纯函数/只读）
# ═══════════════════════════════════════════════════════════
def op_fetch(src, key=None, value=None) -> dict:
    """取数：从具名来源读一个值（读的动作在上游完成，这里只登记）。"""
    return {"type": "fetch", "src": str(src or ""), "key": key,
            "value": value, "known": value is not None}


def op_compare(a, b, rel="gt") -> dict:
    """比较：两值按 rel 得布尔；任一侧缺失或关系未知 → known=False。"""
    va, vb = _num(a), _num(b)
    fn = _RELS.get(str(rel or "gt").lower())
    if va is None or vb is None or fn is None:
        return {"type": "compare", "a": a, "b": b, "rel": rel,
                "result": None, "known": False}
    return {"type": "compare", "a": va, "b": vb, "rel": rel,
            "result": bool(fn(va, vb)), "known": True}


def op_negate(p) -> dict:
    """否定：把命题取反；输入 None → known=False（不知道就别假装否定）。"""
    if p is None:
        return {"type": "negate", "input": None, "result": None, "known": False}
    return {"type": "negate", "input": bool(p), "result": not bool(p),
            "known": True}


def op_causal(k, world, action, stage=None) -> dict:
    """因果一步：这动作在 (world,stage) 下会带来哪些结果（cause_journal.predict）。"""
    try:
        from . import cause_journal as _cj
        outs = _cj.predict(k, str(world or ""), str(action or ""), stage=stage)
    except Exception:                                       # noqa: BLE001
        outs = []
    top = outs[0] if outs else None
    return {"type": "causal", "world": world, "action": action,
            "outcomes": outs, "top": top, "known": bool(outs)}


def op_counterfactual(k, act=None) -> dict:
    """反事实：不做它会怎样（cause.counterfactual，模型推演，非事实）。"""
    try:
        from . import cause as _cause
        cf = _cause.counterfactual(k, act=act)
    except Exception:                                       # noqa: BLE001
        cf = {"skipped": "读取失败"}
    known = not (isinstance(cf, dict) and cf.get("skipped"))
    return {"type": "counterfactual", "act": act, "estimate": cf,
            "known": bool(known)}


def _dispatch(k, step) -> dict:
    """按 step['op'] 调对应算子。"""
    op = str((step or {}).get("op") or "")
    if op == "fetch":
        return op_fetch(step.get("src"), step.get("key"), step.get("value"))
    if op == "compare":
        return op_compare(step.get("a"), step.get("b"), step.get("rel", "gt"))
    if op == "negate":
        return op_negate(step.get("input"))
    if op == "causal":
        return op_causal(k, step.get("world"), step.get("action"),
                         step.get("stage"))
    if op == "counterfactual":
        return op_counterfactual(k, step.get("act"))
    return {"type": "unknown", "op": op, "known": False}


# ═══════════════════════════════════════════════════════════
#  门控：budget + surprise/efe
# ═══════════════════════════════════════════════════════════
def should_think(surprise=0.0, efe=0.0) -> bool:
    """该不该想：惊讶够大或信息价值够高。两个都低 → 如实空转。"""
    s = _num(surprise) or 0.0
    e = _num(efe) or 0.0
    return s >= SURPRISE_MIN or e >= EFE_MIN


def gate(k, *, surprise=0.0, efe=0.0, uncertainty=0.5, consequence=0.5,
         day=None) -> dict:
    """先算"该不该想"，再算"想几步"（budget.plan_depth 给深度并校验预算）。"""
    s = float(_num(surprise) or 0.0)
    e = float(_num(efe) or 0.0)
    if not should_think(s, e):
        return {"started": False, "surprise": s, "efe": e,
                "why": "无惊讶、无信息价值 —— 不值得想（如实空转）"}
    from . import budget as _budget
    pd = _budget.plan_depth(k, uncertainty, consequence, day=day)
    if not pd.get("allowed"):
        return {"started": False, "surprise": s, "efe": e, "budget": pd,
                "why": "预算不足 —— 一步都负担不起"}
    return {"started": True, "depth": int(pd["depth"]),
            "think_cost": pd["think_cost"], "surprise": s, "efe": e,
            "budget": pd, "why": pd.get("why", "")}


def _summary(trace) -> str:
    """把已执行的步子压成一句话（监督台可见）。"""
    parts = []
    for s in trace.get("steps", []):
        t = s.get("type")
        if t == "fetch" and s.get("known"):
            parts.append(f"取数[{s.get('src')}:{s.get('key')}]={s.get('value')}")
        elif t == "compare" and s.get("known"):
            parts.append(
                f"比较({s.get('a')}{s.get('rel')}{s.get('b')})={s.get('result')}")
        elif t == "negate" and s.get("known"):
            parts.append(f"否定({s.get('input')})={s.get('result')}")
        elif t == "causal" and s.get("known"):
            top = s.get("top") or {}
            parts.append(f"因果一步[{s.get('action')}]→"
                         f"{top.get('outcome')}(p={top.get('p')})")
        elif t == "counterfactual" and s.get("known"):
            est = s.get("estimate") or {}
            parts.append(f"反事实[{est.get('act')}]效应={est.get('ate')}")
    if not parts:
        return "（无可读的步子）"
    return "；".join(parts) + f"（{trace.get('executed', 0)}步）"


# ═══════════════════════════════════════════════════════════
#  执行：门控 → 逐步计费运行 → 落账
# ═══════════════════════════════════════════════════════════
def run(k, steps, *, world="", surprise=0.0, efe=0.0,
        uncertainty=0.5, consequence=0.5, day=None, charge=True) -> dict:
    """门控后的少步思考：深度由 budget 定，逐步计费，跑完落账。

    未启动（惊讶/信息价值不足，或一步都负担不起）→ 直接返回，不写 journal
    （避免每拍空转刷屏）。启动但中途预算耗尽 → stopped='预算不足'。
    """
    steps = [s for s in (steps or []) if isinstance(s, dict)]
    g = gate(k, surprise=surprise, efe=efe, uncertainty=uncertainty,
             consequence=consequence, day=day)
    trace = {"started": bool(g.get("started")), "why": g.get("why"),
             "surprise": g.get("surprise"), "efe": g.get("efe"),
             "depth": g.get("depth", 0), "world": world,
             "steps": [], "executed": 0, "at": now()}
    if not g.get("started"):
        return trace
    from . import budget as _budget
    n = min(int(g.get("depth", 0)), len(steps))
    for step in steps[:n]:
        op = str(step.get("op") or "think")
        if charge:
            ch = _budget.charge(k, f"think:{op}", _budget.STEP_COST, day=day)
            if not ch.get("ok"):
                trace["stopped"] = "预算不足"
                break
        trace["steps"].append(_dispatch(k, step))
    trace["executed"] = len(trace["steps"])
    trace["summary"] = _summary(trace)
    record(k, trace, day=day)
    return trace


# ═══════════════════════════════════════════════════════════
#  记录 / 读取（journal op='think_trace'）
# ═══════════════════════════════════════════════════════════
def record(k, trace, day=None) -> None:
    """落一条思考轨迹（审计通道；异常不干扰拍）。"""
    if not trace:
        return
    try:
        k._journal("think_trace", "think", None, after=trace)
    except Exception:                                       # noqa: BLE001
        pass


def since(k, n: int = 20) -> list[dict]:
    rows = k.db.execute(
        "SELECT after FROM journal WHERE op='think_trace' "
        "ORDER BY id DESC LIMIT ?", (int(n),)).fetchall()
    out = []
    for r in rows:
        try:
            out.append(json.loads(r[0] or "{}"))
        except (ValueError, TypeError):
            continue
    return out


def last(k) -> dict | None:
    s = since(k, 1)
    return s[0] if s else None


# ═══════════════════════════════════════════════════════════
#  决策→思考 的 canonical 少步程序 + 拍尾接线
# ═══════════════════════════════════════════════════════════
def build_decision_steps(k, world, act, q_pick=None, q_next=None,
                         stage=None) -> list[dict]:
    """把一次决策拼成一条 canonical 少步程序（取数/比较/因果/反事实/否定）。"""
    steps = [{"op": "fetch", "src": "bandit", "key": str(act),
              "value": q_pick}]
    if q_next is not None:
        steps.append({"op": "compare", "a": q_pick, "b": q_next, "rel": "gt"})
    steps.append({"op": "causal", "world": world, "action": str(act),
                  "stage": stage})
    steps.append({"op": "counterfactual", "act": str(act)})
    if q_next is not None:
        prop = (q_next > q_pick) if (q_pick is not None) else None
        # 命题「次选更好吗」→ 否定即「没有更好的替代」
        steps.append({"op": "negate", "input": prop})
    return steps


def snap_from_thought(k, thought) -> dict | None:
    """agent_trace.snap 拍尾调用：一拍决策 → 一条带类型的少步思考并落账。

    surprise 用「实际结果 vs 选中动作的预期 Q」的差（真实预测误差）；
    没有 result 或 q_pick 就不伪造 surprise（=0，多半不启动）。仅在确实
    启动时返回 trace（否则返回 None，不干扰 agent_trace 的落账）。
    """
    if not on(k):
        return None
    t = thought or {}
    act = t.get("act")
    if not act:
        return None
    q_pick = _num(t.get("q_pick"))
    q_next = _num(t.get("q_next"))
    result = _num(t.get("result"))
    surprise = (abs(result - q_pick)
                if (result is not None and q_pick is not None) else 0.0)
    uncertainty = min(1.0, surprise)               # 越惊讶越不定
    consequence = 1.0 if q_next is not None else 0.5  # 有次选要权衡 → 后果更重
    world = t.get("activity") or ""
    steps = build_decision_steps(k, world, act, q_pick, q_next)
    tr = run(k, steps, world=world, surprise=surprise, efe=0.0,
             uncertainty=uncertainty, consequence=consequence)
    return tr if tr.get("started") else None
