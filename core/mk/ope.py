"""离线策略评估（OPE）基础：propensity 日志 + 估计器骨架（A2，2026-11-28）。

## 为什么做这件事

历史 journal（50.9 万行 / 3 天）里每一个「有结果的决策」都记下了动作与结果，
**但从没记过「当时选中这个动作的概率」**（propensity）。没有 p，就只能做
相关统计（`grounding.py` 的 running mean），不能谈因果。这里补上 p 的日志，
并给出三个最常用的反事实估计器（IPS / SNIPS / DR）的骨架——样本不够时
**拒绝给数**，而不是把相关均值硬说成因果效应。

## 依据

- Bottou et al. 2013（JMLR, Counterfactual Reasoning and Learning Systems）：
  从日志学策略 = 用行为策略的分布给目标策略做重要性加权。
- Dudík et al. 2011（ICML, Doubly Robust）：直接建模 + 重要性加权的双重稳健。
- Swaminathan & Joachims 2015（NeurIPS, Self-Normalized）：
  SNIPS = Σ(w·r)/Σw，抵消 p 的等比例缩放，方差更小。
- Thomas & Brunskill 2016（ICML, High-Confidence OPE）：样本不足时必须说
  「不知道」——ESS（有效样本量）低就别报数。
- Li et al. 2011（Exploration Scavenging）：只要日志里带探索，就能回收评估。

## 公式

    IPS   V̂ = (1/n) Σ (π(a|x)/π0(a|x)) · r
    SNIPS V̂ = Σ(w·r) / Σw,          w = π/π0
    DR    V̂ = (1/n) Σ [ m̂(x,π) + (π/π0)(r − m̂(x,a)) ]
    ESS       (Σw)² / Σw²

评估「某个动作 a」时，目标策略是确定性的（π(a|x)=1），于是 w = 1/p。
本模块的报告值用 **SNIPS**（自归一化，方差小、对 p 的等比例缩放不敏感），
同时给出 IPS 与 ESS 作为诊断；DR 的骨架留在这里（需要 m̂ 才能算，暂不实现）。

## propensity 的假设（**有偏，必须说清**）

决策当时没有记录真实的选择概率。写进 journal 的 `p` 是**假设的选择策略**
`π0(a) = (1−ε)·softmax(Q/τ)[a] + ε/|A|`，取 ε = 0.1、τ = 1.0（下面常量）。
**真实选择器是 ε-greedy（trading eps≈0.25、dungeon 由 choice 层决定），
与这个假设并不相同**——所以历史/新增日志里的 p 都不是真值，只适合作
敏感性分析。要把估计变成可信的因果量，必须让选择器在决策时把真实 p 落库，
并替换本文件的假设。取不到 Q 时退化为 `p = 1/|A|`（`p_src="uniform_assumed"`）。

## 开关与产物

- `ope.on` 默认 0：关闭时 `estimate` 直接 skipped（不读库、不算）。
- `estimate` 的结果摘要落到 kv `ope.last`；异常记 journal `ope_err`。
- `judge` 给 grounding/voice 一行结论：能估就给「因果效应 X±Y」，
  否则只给「样本不够，只能给相关均值」——**拒绝时绝不出现数字**。
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np

from .util import now

# ── 假设的选择策略（见模块 docstring）──
# 真实选择器若不同，**改这里**并把决策时的真 p 落库；否则估计一直有偏。
EPS = 0.10          # 探索率 ε
TAU = 1.0           # softmax 温度 τ

ESS_MIN = 20        # 有效样本量下限：低于它拒绝给数（Thomas & Brunskill 2016）
BOOTSTRAP_B = 1000  # bootstrap 重采样次数
BOOTSTRAP_SEED = 20261128   # 固定种子：同 seed 的 CI 必须逐位一致
P_FLOOR = 1e-6      # p 的下限（避免 1/p 爆炸）

_CAVEAT_ASSUMED = (
    "历史 journal 没有真实 propensity；本估计把 p 当作「假设的选择策略」"
    "（ε-greedy softmax，ε=0.1、τ=1.0，或取不到 Q 时的 1/|A| 均匀），"
    "只用于敏感性分析，不是日志记录的真值——估计有偏。")


# ───────────────────────── 开关 ─────────────────────────
def on(k) -> bool:
    """OPE（前沿升级④，2026-11-29 转正：ope.on 已删）。"""
    return True


# ────────────────────── propensity ──────────────────────
def p_from_values(vals: dict | None, aid: str, *, n_actions: int | None = None
                  ) -> tuple[float, str]:
    """由某状态下的 Q 估值算**假设** propensity。

    vals: {动作名: Q值}（`world.action_values(k, state)` 的返回）。
    aid:  日志里实际执行的动作名。
    返回 (p, p_src)；p ∈ (0, 1]。
      · aid 在该状态有 Q → softmax 混合 ε 探索，p_src="q_softmax"；
      · 没有 Q（状态/动作没估过）→ 1/|A|，p_src="uniform_assumed"。
    """
    vals = vals or {}
    aid = str(aid or "")
    if aid and aid in vals:
        try:
            xs = [float(v) for v in vals.values()]
            m = max(xs)
            z = sum(math.exp((x - m) / TAU) for x in xs)
            pi = (math.exp((float(vals[aid]) - m) / TAU) / z) if z > 0 else 0.0
        except Exception:
            pi, z = 0.0, 0.0
        n = len(vals) or 1
        p = (1.0 - EPS) * pi + EPS / n
        return max(P_FLOOR, min(1.0, p)), "q_softmax"
    n = int(n_actions or (len(vals) if vals else 1) or 1)
    n = max(1, n)
    return 1.0 / n, "uniform_assumed"


# ─────────────────────── 读日志 ───────────────────────
def _load_rows(k, days: int) -> list[dict]:
    """从 journal 读「有结果的决策」行，展开 dungeon_steps。**只读**。"""
    cut = (datetime.now(timezone.utc)
           - timedelta(days=max(1, int(days)))).isoformat(timespec="seconds")
    try:
        rows = k.db.execute(
            "SELECT id, at, op, after FROM journal "
            "WHERE op IN ('trading_result','trading_liquidated','dungeon_steps') "
            "AND at >= ? ORDER BY id ASC", (cut,)).fetchall()
    except Exception:
        return []
    out: list[dict] = []
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except Exception:
            continue
        op = r["op"]
        if op == "dungeon_steps":
            # 一批动作压成一条：展开成逐步（只取真正的动作步，不重复计 reward 行）
            for s in (d.get("steps") or []):
                if (s.get("op") or "dungeon_act") != "dungeon_act":
                    continue
                out.append(_row(s, "dungeon", "dungeon_act"))
        else:
            out.append(_row(d, "trading", op))
    return out


def _row(d: dict, world: str, op: str) -> dict:
    """一条 journal after → 统一决策样本 {action, reward, p, p_src, world}。"""
    params = d.get("params") or {}
    aid = str(d.get("aid") or params.get("act") or d.get("act") or "")
    r = d.get("realized")
    if r is None:
        r = d.get("reward")
    if r is None:
        r = d.get("delta")
    if r is None and op == "trading_liquidated":
        # 强平没有 realized：按学习口径记 -1（与 trading.cycle 的 reward0 一致）
        ml = d.get("margin_lost")
        r = -float(ml) if ml is not None else -1.0
    try:
        r = float(r) if r is not None else None
    except (TypeError, ValueError):
        r = None
    try:
        p = float(d["p"]) if d.get("p") is not None else None
    except (TypeError, ValueError):
        p = None
    return {"action": aid, "reward": r, "p": p,
            "p_src": str(d.get("p_src") or ""), "world": world}


def _fill_p(rows: list[dict]) -> None:
    """缺 p 的行按 1/|A| 补齐（|A| = 该世界里用过的不同动作数），标 assumed。"""
    acts: dict[str, set] = {}
    for x in rows:
        acts.setdefault(x["world"], set()).add(x["action"])
    for x in rows:
        p = x["p"]
        if p is None or not (P_FLOOR < p <= 1.0):
            x["p"] = 1.0 / max(1, len(acts[x["world"]]))
            x["assumed"] = True
        else:
            x["assumed"] = (x["p_src"] == "uniform_assumed")


# ────────────────────── 估计器 ──────────────────────
def _bootstrap_ci(w: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    """SNIPS 的 bootstrap 95% CI（固定 seed → 确定性）。"""
    n = len(w)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, n, size=(BOOTSTRAP_B, n))
    ww = w[idx]
    rr = r[idx]
    denom = ww.sum(axis=1)
    vals = np.divide((ww * rr).sum(axis=1), denom,
                     out=np.zeros_like(denom), where=denom > 0)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _estimate_action(action: str, xs: list[dict]) -> dict:
    """单个动作：SNIPS + ESS + bootstrap CI；ESS<20 → 拒绝给数。"""
    w = np.array([1.0 / max(P_FLOOR, float(x["p"])) for x in xs], dtype=float)
    r = np.array([float(x["reward"]) for x in xs], dtype=float)
    sw = float(w.sum())
    sw2 = float((w * w).sum())
    ess = (sw * sw / sw2) if sw2 > 0 else 0.0
    snips = (float((w * r).sum()) / sw) if sw > 0 else 0.0
    ips = float((w * r).mean())          # 未归一化 IPS：(1/n)Σ w·r
    out = {
        "action": action,
        "n": len(xs),
        "ess": round(ess, 6),
        "mean": round(float(r.mean()), 6),   # 相关均值（不作因果解读）
        "snips": round(snips, 6),
        "ips": round(ips, 6),
        "p_assumed": any(x.get("assumed") for x in xs),
    }
    if ess < ESS_MIN:
        # 样本不足：只报「不知道」，不给点估计/CI（Thomas & Brunskill 2016）
        out["refused"] = True
        out["reason"] = "样本不足"
        return out
    lo, hi = _bootstrap_ci(w, r)
    out["value"] = round(snips, 6)
    out["ci"] = [round(lo, 6), round(hi, 6)]
    return out


def _caveats(acts: list[dict]) -> list[str]:
    c = [_CAVEAT_ASSUMED]
    if any(x.get("p_assumed") for x in acts):
        c.append("部分决策行没有 p，按 1/|A| 均匀假设补齐（p_src=uniform_assumed）。")
    c.append("SNIPS 对 p 的整体等比例缩放不敏感（自归一化）；"
             "p 随样本变化时偏差才显形——见 ips 与 ESS。")
    if any(x.get("refused") for x in acts):
        c.append(f"ESS<{ESS_MIN} 的动作拒绝给数：样本不足，只报相关均值。")
    return c


def estimate(k, *, days: int = 30, target_action: str | None = None) -> dict:
    """按动作 estimate 反事实价值。**开关关 → skipped；样本不足 → 拒绝。**

    返回:
      {"actions": [{action, n, ess, mean, snips, ips, p_assumed,
                    value?, ci?, refused?, reason?}],
       "global": {"n", "actions", "ess_min"},
       "caveats": [...]}
    """
    if not on(k):
        return {"skipped": "ope.on=off"}
    try:
        rows = _load_rows(k, days)
        rows = [x for x in rows if x["action"] and x["reward"] is not None]
        _fill_p(rows)                       # |A| 用全部动作算，再按 target 过滤
        if target_action:
            rows = [x for x in rows if x["action"] == str(target_action)]
        groups: dict[str, list[dict]] = {}
        for x in rows:
            groups.setdefault(x["action"], []).append(x)
        acts = [_estimate_action(a, xs)
                for a, xs in sorted(groups.items(), key=lambda kv: -len(kv[1]))]
        ess_vals = [x["ess"] for x in acts]
        out = {
            "actions": acts,
            "global": {
                "n": sum(x["n"] for x in acts),
                "actions": len(acts),
                "ess_min": round(min(ess_vals), 3) if ess_vals else 0.0,
            },
            "caveats": _caveats(acts),
        }
        _store_last(k, out)
        return out
    except Exception as e:                                # noqa: BLE001
        try:
            k._journal("ope_err", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:160]})
        except Exception:
            pass
        return {"error": f"{type(e).__name__}: {e}"[:160]}


def _store_last(k, out: dict) -> None:
    """摘要落 kv `ope.last`（面板/体检可查，不含原始样本）。"""
    try:
        summ = {"at": now(), "n": out["global"]["n"],
                "actions": [{"action": x["action"], "n": x["n"],
                             "value": x.get("value"), "ess": x.get("ess"),
                             "refused": bool(x.get("refused"))}
                            for x in out["actions"]]}
        k.kv_set("ope.last", json.dumps(summ, ensure_ascii=False))
    except Exception:
        pass


def judge(k, term_action: str) -> str:
    """给 grounding/voice 的一行结论。

    有估计且不 refused → 「因果效应 X±Y（n=…，ESS=…）」；
    否则 → 「样本不够，只能给相关均值」（**不含任何数字**，绝不编）。
    """
    try:
        est = estimate(k)
    except Exception:
        return "样本不够，只能给相关均值"
    if not isinstance(est, dict) or est.get("skipped") or est.get("error"):
        return "样本不够，只能给相关均值"
    a = str(term_action or "")
    row = next((x for x in est.get("actions", []) if x.get("action") == a), None)
    if not row or row.get("refused") or row.get("value") is None:
        return "样本不够，只能给相关均值"
    lo, hi = row.get("ci") or [row["value"], row["value"]]
    half = (hi - lo) / 2.0
    return (f"因果效应 {row['value']:+.2f}±{half:.2f}"
            f"（n={row['n']}，ESS={row['ess']:.0f}）")
