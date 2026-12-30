"""内稳态闭环（情绪的最小动力学）—— 递质有 setpoint，偏离即回拉。

为什么要有这一层（2026-11-25 双代理合议第 5 项）：
`modulators.py` 里的五递质是**标量阶跃**：释放一次，半衰期衰减，没有"目标值"。
真实调质系统是内稳态的（Sterling & Eyer 1988 的 allostasis；Damasio 1994 的
躯体标记都以"维持在一个可活区间"为前提）：低了往上补，高了往下压。
没有 setpoint，情绪只有"被事件推着走"，没有"自己回到基线"——这就是
评测抓到的"无身体的日程表"。

三条设计约束：
  ① **零新表**：状态沿用 `modulators.state` 的 levels，setpoint 存 kv；
  ② **无条件**（2026-11-29 转正，原 homeo.on 已删，线上=1）：恒稳动力学
     是情绪系统的一部分；开发期的"不能偷偷开"已由两轮全量+阴性对照兑现；
  ③ **可证伪**：`affect(k)` 是由 levels 算出来的价/唤醒，不是另写一套；
     `on_outcome` 之后 valence 的变化必须与结果好坏正相关（测试断言 ≥0.3）。

与既有模块的关系：只管"往回拉"和"结果→递质"，不碰 mood 的显式打分
（那条线在 modulators.mod_on_encode / emotion_loop）。
"""
from __future__ import annotations

import math

from .modulators import TONIC

# setpoint：静息时的目标水平。5HT 偏高（平静基线），CORT/NE 低。
# 与 modulators.TONIC 同源——基线只能有一份定义，否则又是一处"两套数"。
SETPOINTS = TONIC
RATE = 0.25          # 每次 tick 往 setpoint 拉回的比例（一阶弛豫）

# 结果来源 → 中文短语：mod journal 的 reason 不该是 outcome_ok:market 这种机器码。
_ACT_WHY = {"settle": "结清了一件事", "judge": "做了一个判断", "mine": "挖了一条线索",
            "index": "整理了索引", "rehearse": "复习了一会", "free": "自由活动",
            "market": "市场有动静", "learn": "读了一点书", "house": "照看系统",
            "goal": "一个目标", "test": "一次测试"}


# （homeo.on 开关已转正（2026-11-29 清点，线上=1）——恒稳层无条件生效。）


def _levels(k) -> dict:
    try:
        return dict(k.mod_state().get("levels") or {})
    except Exception:
        return {}


def _tonus(k) -> dict:
    """紧张性基线；拿不到就退回 setpoint（等价于"没有相位证据时是中性"）。"""
    try:
        return dict(k.mod_tonus() or {})
    except Exception:
        return dict(SETPOINTS)


def _clamp(x: float) -> float:
    return round(max(0.0, min(1.0, float(x))), 3)


def state(k) -> dict:
    """当前水平 + 距 setpoint 的缺口（drive）。缺口>0 = 身体在要。"""
    lv = _levels(k)
    drive = {n: round(SETPOINTS[n] - float(lv.get(n, 0.0)), 3) for n in SETPOINTS}
    return {"levels": {n: round(float(lv.get(n, 0.0)), 3) for n in SETPOINTS},
            "drive": drive}   # （homeo.on 已删，2026-11-29 转正）


def tick(k, rate: float = RATE) -> dict:
    """一阶弛豫：level ← level + rate×(setpoint − level)。无条件（已转正）。"""
    lv = _levels(k)
    moved = {}
    for n, sp in SETPOINTS.items():
        cur = float(lv.get(n, 0.0))
        new = _clamp(cur + rate * (sp - cur))
        if abs(new - cur) >= 1e-4:
            moved[n] = round(new - cur, 4)
            k.mod_release(n, round(new - cur, 4), reason="homeostasis")
    if moved:
        k._journal("homeo_tick", "kv", None, after={"moved": moved})
    return {"moved": moved}


def affect(k) -> dict:
    """由"紧张性基线 + 相位性偏移"算出的价/唤醒（同一套数的读法，不是另一套打分）。

    价 = 5HT 与 DA 高于基线 − CORT 高于基线；唤醒 = DA/NE/CORT 的绝对激活加权。
    这对应 Thayer & Lane 2000 的"energetic vs tense arousal"两分。

    关键：基线取 `mod_tonus()`（静息=setpoint，慢回拉），**不是**常数 setpoint。
    早期版本拿 `levels`（相位量、从 0 累加）直接减 setpoint，等于假设
    "静息时 5HT 应该在 0.5"，而 5HT 极少释放 → 空核 valence 恒为 −0.74。
    """
    lv = _levels(k)
    tn = _tonus(k)
    get = lambda n: float(lv.get(n, 0.0))                       # noqa: E731
    # 绝对水平 = 基线 + 相位，**钳到 1.0**：浓度不能超过 100%。
    # 不钳的话 tonus 与 levels 会叠加出 1.27，价被推到 −1.17 又撞边——
    # 那就等于把刚拆掉的天花板从后门装回去。
    absv = lambda n: min(1.0, tn.get(n, SETPOINTS[n]) + get(n))  # noqa: E731
    dev = lambda n: absv(n) - SETPOINTS[n]                      # noqa: E731
    val = (0.60 * dev("5HT")
           + 0.40 * dev("DA")
           - 0.50 * dev("CORT"))
    ar = 0.40 * absv("DA") + 0.35 * absv("NE") + 0.25 * absv("CORT")
    sat = any(v >= 0.999 for v in lv.values())
    raw = round(val * 2, 3)
    # arousal 校准（2026-11-25 测试轮发现）：×2 增益是"levels 从 0 起步"时代的
    # 残留。两层模型下绝对激活上限恰为 1.0（三项全满 ar=1.0），×2 后强唤
    # 恒为截断的 1.0（评测实测 raw=2.0）——读数失去分辨力。改增益 1.0：
    # 静息 0.215、三项全满 1.0，clipped 理论上不再触发（保留作防御标记）。
    ar_raw = round(ar, 3)
    # 贴边标记：raw 超出 ±1 时，读数是**截断值**而不是强度。
    # 分两层后撞边应当变少（价的上限要 dev 全部顶满才到），但保留标记：
    # 只要还撞边，调用方就不该把 -1.0 当"情绪极强"。
    clipped = bool(raw < -1.0 or raw > 1.0)
    return {"valence": round(max(-1.0, min(1.0, raw)), 3),
            "raw": raw,
            "clipped": clipped,
            "arousal": round(max(0.0, min(1.0, ar_raw)), 3),
            "arousal_raw": ar_raw,
            "arousal_clipped": bool(ar_raw > 1.0),
            # 天花板标记：批量释放会把递质顶到 1.0，此时读数是**截断值**，
            # 不是真实强度（评测实测：6 条连续编码后 DA/NE/CORT 全 1.0）。
            "saturated": sat}


def on_outcome(k, ok: bool, reason: str = "goal") -> dict:
    """一次结果 → 递质反应（内稳态版 RPE）。

    成功：DA↑（Schultz 的奖赏预测误差）、5HT↑（平静/满足）、CORT↓（压力解除）。
    失败：CORT↑（HPA 轴）、NE↑（警觉）、DA↓（动机下修）。
    幅度小而固定——情绪强度该由事件频率累积，不该由单次数值拍出来。
    """
    why = _ACT_WHY.get(str(reason), str(reason))
    if ok:
        k.mod_release("DA", 0.12, reason=f"做成了：{why}")
        k.mod_release("5HT", 0.05, reason=f"做成了：{why}")
        k.mod_release("CORT", -0.06, reason=f"做成了：{why}")
    else:
        k.mod_release("CORT", 0.10, reason=f"没做成：{why}")
        k.mod_release("NE", 0.06, reason=f"没做成：{why}")
        k.mod_release("DA", -0.05, reason=f"没做成：{why}")
    a = affect(k)
    k._journal("homeo_outcome", "kv", None,
               after={"ok": bool(ok), "reason": reason, **a})
    return a


def stats(k) -> dict:
    s = state(k)
    s["affect"] = affect(k)
    n = k.db.execute(
        "SELECT count(*) FROM journal WHERE op='homeo_outcome'").fetchone()[0]
    return {**s, "outcomes": n}


def _corr(xs: list[float], ys: list[float]) -> float:
    """点二列相关的通用式（测试与验收用；n<3 返回 0）。"""
    n = min(len(xs), len(ys))
    if n < 3:
        return 0.0
    mx, my = sum(xs[:n]) / n, sum(ys[:n]) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs[:n]))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys[:n]))
    return round(num / (dx * dy), 3) if dx and dy else 0.0
