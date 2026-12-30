"""G2 → RSA-lite 语用模型（2026-11-28）。

一维效价的 Rational Speech Acts（RSA）：把「反讽」从关键词规则升级成
有生成过程支撑的概率推断。

依据：
  - Frank & Goodman 2012, Science —— 经典 RSA：听者按「说话人为什么这么说」
    反推世界状态。
  - Goodman & Frank 2016, TiCS —— RSA 综述，L0/S1/L1 三层递进。
  - Kao, Wu, Bergen & Goodman 2014, PNAS —— 非字面理解（夸张/近似）可由
    带代价的 S1 解释。
  - Degen 2023, Annu. Rev. Linguist. —— RSA 的小规模参数（α、τ）可以在
    几十句标注集上拟合，不必上大规模语料。

模型（状态 w ∈ {loss:-1, flat:0, gain:+1}）：
    L0(w | m) ∝ exp(-|val(m) - val(w)| / τ) · P(w)
    S1(m | w) ∝ exp(α · U),  U = log L0(w | m) - cost(m)
    L1(w | m) ∝ S1(m | w) · P(w)

  反讽判据：话语里带**正评价词**（praise），但据证据推出的世界状态是
  负性（P(loss) 高）；L1 后验 P(loss|m) 高 → 疑为反讽。
  注意 val(m) 是**净字面效价**：反讽句里「太好了(+0.8)」常与「亏(-0.8)」
  相抵，净效价≈0，真正让它变成反讽的是**评价词为正**叠加**证据为负**。

先验 P(w) 由**证据**给（不是拍脑袋）：
  - 句内负性事件词（亏/输/赔/崩/吵架/被骂）→ P(loss)=0.7。
  - 近 2h 账本负性（journal op ∈ trading_result / trading_liquidated /
    dungeon_run，realized|delta < 0）→ P(loss)=0.65。
  - 盈利证据（赚/盈利/翻倍/回本/大赚/挣，或账本正性）→ P(gain)=0.65。
  - 无证据 → 均匀。

参数默认 α=4.0、τ=0.5，可用 kv `rsa.alpha` / `rsa.tau` 覆盖。
纯 numpy + 标准库；任何异常都写 journal op=`rsa_err` 后**重新抛出**（不吞）。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np

ALPHA_KEY = "rsa.alpha"
IRONY_PRIOR_KEY = "rsa.p_irony_prior"
IRONY_PRIOR = 0.30          # 反讽先验（π，校准自 36 句夹具）
IRONY_COST = 0.10           # 说反话的额外代价（校准自 36 句夹具）
TAU_KEY = "rsa.tau"
DEFAULT_ALPHA = 6.0
DEFAULT_TAU = 1.2

# 状态与状态效价（顺序固定：loss, flat, gain）。
STATES = ("loss", "flat", "gain")
VAL_W = np.array([-1.0, 0.0, 1.0], dtype=float)

# 句内「事件」负性词——驱动先验 P(loss)=0.7。
NEG_EVIDENCE = ("亏", "输", "赔", "崩", "吵架", "被骂", "爆仓", "止损",
                "缩水", "强平", "回撤", "割肉", "断崖")
# 句内「事件」盈利词——驱动先验 P(gain)=0.65。
POS_EVIDENCE = ("赚", "盈利", "翻倍", "回本", "大赚", "挣", "落袋", "新高",
                "赢了", "赚到", "盈利了")

# 字面效价词表：正评价 +0.8 / 负词 -0.8（净和截断 [-1,1]）。
POS_VAL = ("真好意思", "太厉害了", "厉害了", "太好了", "好极了",
           "真厉害", "太棒", "真棒", "棒极了", "真好", "真行", "好耶")
# 字面效价只吃**评价词**（说话人对事物的态度）；事件词（亏/输/崩…）
# 归先验证据，不进字面义——否则「亏了 300，太好了」会被算成中性，
# 反讽的"字面义与事实冲突"就消失了（2026-11-28 实测踩过）。
EVAL_NEG = ("差劲", "倒霉", "难受", "糟", "烂", "疼", "气人", "烦")
EVENT_NEG = ("吵架", "被骂", "亏", "输", "赔", "崩")
NEG_VAL = EVENT_NEG

# 夸张标记：每个 +0.08 的说话代价（cost 对 w 恒定，归一化后抵消，
# 只在 params 里留痕，用于解释「为什么这句听起来更用力」）。
EXAG = ("好一个", "真是", "太", "真", "可", "极")

LEDGER_OPS = ("trading_result", "trading_liquidated", "dungeon_run")


# ---------------------------------------------------------------- 开关 / 参数
def on(k) -> bool:
    """语用反讽（2026-11-29 转正：rsa.on 已删，无条件先试）"""
    return True


def _kv_float(k, key: str, default: float) -> float:
    try:
        v = k.kv_get(key)
        return float(v) if v is not None else float(default)
    except (TypeError, ValueError):
        return float(default)


# ---------------------------------------------------------------- 词表命中
def _hit_span(text: str, words) -> list[str]:
    """长词优先命中，命中后用空字符抹掉跨度，避免「太厉害了」被
    「厉害了」「太」等短词重复计数。返回命中的词。"""
    t = text
    hits: list[str] = []
    for w in sorted(words, key=len, reverse=True):
        if w and w in t:
            hits.append(w)
            t = t.replace(w, "\u0000" * len(w))
    return hits


def _literal_valence(text: str) -> tuple[float, list[str], list[str]]:
    """净字面效价 val(m)，并返回正/负命中词（供解释）。"""
    pos = _hit_span(text, POS_VAL)
    neg = _hit_span(text, EVAL_NEG)
    val = 0.8 * len(pos) - 0.8 * len(neg)
    val = float(np.clip(val, -1.0, 1.0))
    return val, pos, neg


def _cost(text: str) -> float:
    """夸张标记代价：每个标记 +0.08。"""
    return 0.08 * float(sum(text.count(m) for m in EXAG))


# ---------------------------------------------------------------- 证据 → 先验
def _scan_ledger(k, hours: int = 2):
    """近 N 小时账本里最有信息量的一笔：返回 (sign, value, jid) 或 None。

    sign ∈ {-1.0, +1.0}。负性优先（亏了比赚了更能解释「夸」的违和）。
    读账本异常直接上抛，由 irony_posterior 统一记 rsa_err。
    """
    cut = (datetime.now(timezone.utc)
           - timedelta(hours=hours)).isoformat(timespec="seconds")
    ph = ",".join("?" for _ in LEDGER_OPS)
    # 读账本失败不在这里吞：交给 irony_posterior 统一写 rsa_err 并上抛。
    rows = k.db.execute(
        "SELECT id, after FROM journal WHERE op IN (" + ph + ") "
        "AND at >= ? ORDER BY id DESC LIMIT 8", (*LEDGER_OPS, cut)
    ).fetchall()
    best_pos = None
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except (TypeError, ValueError):
            continue
        v = d.get("realized", d.get("delta"))
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv < 0:
            return (-1.0, fv, r["id"])
        if fv > 0 and best_pos is None:
            best_pos = (1.0, fv, r["id"])
    return best_pos


def _prior(k, text: str) -> dict:
    """按证据构造先验分布。返回 {loss, flat, gain, kind, evidence, jid}。"""
    if any(w in text for w in NEG_EVIDENCE):
        return {"loss": 0.9, "flat": 0.02, "gain": 0.08,
                "kind": "in_sentence_neg",
                "evidence": "这句话里就摆着不顺的事", "jid": None}

    led = _scan_ledger(k)
    if led is not None and led[0] < 0:
        return {"loss": 0.85, "flat": 0.03, "gain": 0.12,
                "kind": "ledger_neg",
                "evidence": f"刚才账上亏了 {abs(led[1]):.0f}", "jid": led[2]}

    if any(w in text for w in POS_EVIDENCE) or (led is not None and led[0] > 0):
        jid = None
        if led is not None and led[0] > 0:
            jid = led[2]
        return {"loss": 0.1, "flat": 0.05, "gain": 0.85,
                "kind": "profit", "evidence": "眼下的结果是正的", "jid": jid}

    return {"loss": 1.0 / 3, "flat": 1.0 / 3, "gain": 1.0 / 3,
            "kind": "uniform", "evidence": "", "jid": None}


# ---------------------------------------------------------------- 数值工具
def _logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    if not np.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(a - m))))


# ---------------------------------------------------------------- 主入口
def irony_posterior(k, text: str) -> dict:
    """算 L1 后验。返回 p_loss / p_gain / val_m / prior / params 等。

    异常：写 journal op=`rsa_err` 后原样抛出，绝不静默。
    """
    try:
        alpha = _kv_float(k, ALPHA_KEY, DEFAULT_ALPHA)
        tau = max(1e-6, _kv_float(k, TAU_KEY, DEFAULT_TAU))

        pinfo = _prior(k, text)
        prior = np.array([pinfo["loss"], pinfo["flat"], pinfo["gain"]],
                         dtype=float)
        val_m, pos_hits, neg_hits = _literal_valence(text)
        cost = _cost(text)

        # 说话人类型边际化（2026-11-28 修，依据 Kao et al. 2014 的非字面
        # 说话人 / Goodman & Stuhlmüller 2013 的说话人知识模型）：
        #   字面型：说他所信，U = -|val_m - val_w|/τ - cost
        #   反讽型：说反话，  U = -|val_m + val_w|/τ - cost - IRONY_COST
        # L1(w|m) ∝ P(w)·[(1-π)·S_lit(m|w) + π·S_iron(m|w)]，π 为反讽先验。
        # 只报先验是不够的——旧实现把"亏 0.7"直接当反讽概率（实测 p_loss
        # 由先验主导，机制是假的）。S 对 m 归一化：m' 取 {负, 中性, 正}。
        p_iron = float(np.clip(_kv_float(k, IRONY_PRIOR_KEY, IRONY_PRIOR), 0.01, 0.9))
        m_vals = np.array([-1.0, 0.0, 1.0])
        s_lit = np.zeros(3)
        s_iron = np.zeros(3)
        for wi in range(3):
            vw = float(VAL_W[wi])
            all_lit = alpha * (-np.abs(m_vals - vw) / tau)
            all_iron = alpha * (-np.abs(m_vals + vw) / tau - IRONY_COST)
            obs_lit = alpha * (-abs(val_m - vw) / tau - cost)
            obs_iron = alpha * (-abs(val_m + vw) / tau - cost - IRONY_COST)
            s_lit[wi] = np.exp(obs_lit - _logsumexp(all_lit))
            s_iron[wi] = np.exp(obs_iron - _logsumexp(all_iron))
        num_lit = prior * (1.0 - p_iron) * s_lit
        num_iron = prior * p_iron * s_iron
        tot = num_lit + num_iron
        z = float(tot.sum())
        p_irony = float(num_iron.sum() / max(z, 1e-12))
        l1 = tot / max(z, 1e-12)

        return {
            "p_irony": p_irony,
            "p_loss": float(l1[0]),
            "p_flat": float(l1[1]),
            "p_gain": float(l1[2]),
            "val_m": float(val_m),
            "prior": {"loss": float(prior[0]),
                      "flat": float(prior[1]),
                      "gain": float(prior[2])},
            "params": {"alpha": float(alpha), "tau": float(tau),
                       "cost": float(cost), "p_iron_prior": p_iron,
                       "prior_kind": pinfo["kind"]},
            "evidence": pinfo["evidence"],
            "evidence_jid": pinfo["jid"],
            "pos_hits": pos_hits,
            "neg_hits": neg_hits,
        }
    except Exception as e:                       # noqa: BLE001
        try:
            k._journal("rsa_err", "kv", None,
                       after={"where": "irony_posterior", "err": repr(e)})
        except Exception:
            pass
        raise
