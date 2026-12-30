"""
情绪接回（阶段 10）—— 让情态真的改变三处行为，而不是躺在 kv 里。

  absorb          把最近一段材料的评价写回情态（valence），外部事件 → 内部状态
  valenced_recall 情绪一致性回忆：心情差时更容易想起同类的事（Bower 1981）
  speak_threshold 开口阈值：心情越差越不想说话（退缩，不是表演）

两条稳态（否则系统就是抑郁放大器）：
  · repair 模式由 affect 自己负责（valence ≤ -0.30 时优先想起温和的事）
  · 情绪偏置只在显式 `--emotional` 时启用，老 recall 一个字节不动

负性判定用 modulators.appraise 的规则类别（threat/loss），不是猜情绪词：
"这件事很棘手" 不该被当成"很难过"。
"""
from __future__ import annotations

from datetime import timedelta

from .affect import _STANCE_V
from .util import _dt, now

TONE = {"threat": -1.0, "loss": -1.0, "achievement": 1.0,
        "challenge": 0.5, "neutral": 0.0}


def entry_tone(body: str) -> float:
    """2026-12-17 空器官：删文本情绪词表 —— 文本不再给情绪价（恒 0.0）。

    记忆的情绪价只来自数值：judge 的 stance × (1−detach)（见 `tone_for`）。
    """
    return 0.0


def tone_for(k, rid: str, body: str | None = None) -> float:
    """这条记忆**现在**的情绪价：有判断就用判断色 ×(1−detach)；否则用评价类别。

    G3 的接线点：detach 越大，同一件事的电荷越弱 —— 内容还在，不再扎人。
    """
    j = k.db.execute(
        "SELECT stance FROM judge WHERE raw_id=? AND valid_until IS NULL "
        "ORDER BY at DESC LIMIT 1", (rid,)).fetchone()
    if not j:
        return entry_tone(body or "")
    d = k.db.execute("SELECT detach FROM heat WHERE raw_id=?", (rid,)).fetchone()
    detach = float(d["detach"]) if d and d["detach"] is not None else 0.0
    return round(_STANCE_V.get(j["stance"], 0.0) * (1.0 - detach), 3)


def decouple(k, rounds: int = 1, step: float = 0.15, cap: float = 0.8) -> dict:
    """REM 相脱钩：judge 染过色的条目 detach += step（上限 cap）。

    篆刻/传承豁免；不碰 raw；只改 heat 这一列。
    """
    total = 0
    for _ in range(max(1, int(rounds))):
        cur = k.db.execute(
            "UPDATE heat SET detach = CASE WHEN detach + ? > ? THEN ? "
            "ELSE round(detach + ?, 2) END "
            "WHERE detach < ? AND raw_id IN "
            "(SELECT raw_id FROM judge WHERE valid_until IS NULL) "
            "AND raw_id NOT IN (SELECT id FROM raw WHERE visibility IN ('engraved','legacy'))",
            (step, cap, cap, step, cap))
        total += cur.rowcount
    row = k.db.execute(
        "SELECT avg(detach) m, max(detach) mx FROM heat WHERE detach > 0").fetchone()
    mean = round(float(row["m"] or 0.0), 3)
    if total:
        k._journal("decouple", "heat", None,
                   after={"updated": total, "mean_detach": mean})
    return {"updated": total, "mean_detach": mean,
            "max_detach": round(float(row["mx"] or 0.0), 2)}


def effective_valence(k) -> dict[str, float]:
    """当前所有被判断过的条目的有效情绪价（供调试/统计）。"""
    out = {}
    for r in k.db.execute(
            "SELECT j.raw_id, j.stance, coalesce(h.detach,0) d FROM judge j "
            "LEFT JOIN heat h ON h.raw_id=j.raw_id WHERE j.valid_until IS NULL"):
        out[r["raw_id"]] = round(_STANCE_V.get(r["stance"], 0.0) * (1.0 - float(r["d"])), 3)
    return out


def absorb(k, days: int = 7, strength: float = 0.6) -> dict:
    """把这几天材料的平均评价写回情态。一周负面材料 → valence 变负。

    strength 是"材料影响心情"的系数：0.6 意味着一周全是 threat 会把
    valence 拉到 -0.6 左右（不会一次到底——人对坏消息也有缓冲）。
    """
    cutoff = (_dt(now()) - timedelta(days=max(1, days))).isoformat(timespec="seconds")
    rows = [dict(r) for r in k.db.execute(
        "SELECT id, body FROM raw WHERE deleted_at IS NULL AND captured_at >= ?", (cutoff,))]
    if not rows:
        return {"skipped": "窗口里没有材料"}
    # 2026-12-17 空器官：情绪价来自数值（judge stance × detach），不来自文本词表
    tones = [tone_for(k, r["id"], r["body"]) for r in rows]
    mean = sum(tones) / len(tones)
    dv = round(strength * mean, 3)
    before = k.mood()["valence"]
    if abs(dv) >= 0.005:
        k._mood_update(dv=dv, da=round(0.1 * abs(mean), 3), reason="这几天读到的东西")
    return {"n": len(rows), "mean_tone": round(mean, 3), "dv": dv,
            "valence_before": round(before, 3),
            "valence_after": round(k.mood()["valence"], 3)}


def valenced_recall(k, q: str, n: int = 5, *, pool: int | None = None,
                    alpha: float = 1.0) -> list[dict]:
    """情绪一致性回忆：名次分 × (1 + α × mood × tone)。

    在名次空间加权（同 context.py 的理由）：没有情绪时严格保序。
    mood 与 tone 同号（都负）→ 加分；异号 → 减分。
    alpha=1.0 是实测定的：0.6 只能把负性占比从 40% 提到 50%（刚好压线），
    1.0 提到 60% —— 离"回音室"还有距离（它仍按名次加权，不是过滤）。
    """
    base = k.recall(q, k=pool or max(12, n * 3), log=False)
    if not base:
        return []
    v = k.mood()["valence"]
    scored = []
    for i, r in enumerate(base):
        tone = tone_for(k, r.get("id"), r.get("body", ""))
        f = 1.0 + alpha * v * tone
        scored.append(((1.0 / (i + 1)) * max(0.2, f), i, r, tone))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out = []
    for _s, _i, r, tone in scored[:n]:
        r = dict(r)
        r["tone"] = tone
        out.append(r)
    return out


def negative_share(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    return round(sum(1 for r in rows if float(r.get("tone") or 0.0) < 0) / len(rows), 3)


def speak_threshold(k) -> float:
    """开口阈值：静息 0.45；valence 每负 0.1，阈值 +0.025（最多 +0.25）。"""
    v = k.mood()["valence"]
    return round(min(0.95, max(0.05, 0.45 - 0.25 * v)), 3)


def want_to_speak(k, urge: float) -> bool:
    """有冲动（urge ∈ 0..1）时会不会开口。心情差 → 更少开口（退缩）。"""
    return float(urge) >= speak_threshold(k)


def stats(k) -> dict:
    m = k.mood()
    cutoff = (_dt(now()) - timedelta(days=7)).isoformat(timespec="seconds")
    rows = [dict(r) for r in k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL AND captured_at >= ?", (cutoff,))]
    det = k.db.execute("SELECT avg(detach) a FROM heat WHERE detach > 0").fetchone()["a"]
    return {"valence": m["valence"], "arousal": m["arousal"], "repair": m["repair"],
            "negative_share_7d": negative_share(rows),
            "speak_threshold": speak_threshold(k), "n_7d": len(rows),
            "mean_detach": round(float(det or 0.0), 3)}
