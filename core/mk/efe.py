"""期望自由能（EFE）的常数版 —— 主动推断的打分器。

对应《融合任务书》§4.5 / M15。**不新增任何数据结构**：数据早就在
`affordances()` 里了（dungeon/gomoku 已返回 info_gain / exposure /
reversible / latency）。

公式（常数版，不做变分）：

    risk   = exposure × (0.5 if reversible else 1.0)
    score  = info_gain − λ·risk − μ·latency

- `info_gain`：问一句/探一步能降多少不确定（已由世界给出）；
- `exposure`：这一步的暴露程度（风险）；
- `reversible`：可逆的打对折（能撤回来的风险不算真风险）；
- `latency`：时间成本（默认 μ=0，先不启用，避免改变现有排序）。

默认关闭；调用方需显式 import 并传 `on=True`。
"""
from __future__ import annotations

LAMBDA_RISK = 0.5
LAMBDA_LAT = 0.0


def _f(d: dict, key: str, default: float = 0.0) -> float:
    try:
        v = d.get(key, default)
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _reversible(aff: dict) -> float:
    """读取 0..1 浮点可逆度（1=完全可撤回 / 0=不可逆；兼容 bool）。"""
    raw = aff.get("reversible")
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if raw is None:
        return 0.0
    try:
        return max(0.0, min(1.0, float(raw)))
    except (TypeError, ValueError):
        return 0.0


def risk(aff: dict) -> float:
    r = max(0.0, min(1.0, _f(aff, "exposure", 0.0)))
    return r * (1.0 - 0.5 * _reversible(aff))


def score(aff: dict, *, lam: float = LAMBDA_RISK, mu: float = LAMBDA_LAT,
          lp_factor: float = 1.0) -> float:
    """一条 affordance 的 EFE 近似分（越大越值得做）。

    lp_factor（Phase C1 · 学习进步率调制）：
      - 1.0（默认）：与旧公式逐位一致；
      - >1.0（interesting，误差正在下降）：抬高求知项，促深挖；
      - <1.0（boring/noise，防噪声电视）：压低无效求知项。
    """
    ig = _f(aff, "info_gain") * max(0.0, float(lp_factor))
    return round(ig - lam * risk(aff) - mu * max(0.0, _f(aff, "latency")), 6)


def rank(affs, *, lam: float = LAMBDA_RISK, mu: float = LAMBDA_LAT) -> list:
    """按 EFE 降序；不打乱入参，返回新列表。"""
    scored = [dict(a, efe=score(a, lam=lam, mu=mu)) for a in (affs or [])]
    return sorted(scored, key=lambda a: -a["efe"])


def explain(aff: dict, *, lam: float = LAMBDA_RISK, mu: float = LAMBDA_LAT) -> dict:
    """给解释层用：把三个分项摊开，便于说"为什么选这个"。"""
    return {"id": aff.get("id"), "info_gain": _f(aff, "info_gain"),
            "risk": round(risk(aff), 4), "latency": _f(aff, "latency"),
            "efe": score(aff, lam=lam, mu=mu)}
