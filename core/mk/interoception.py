"""内感受（interoception）—— 把身体、情态、调质合成一个可读的当前状态。

定位：这是一个**读数层**，不是感受层。它只做三件事：
  1) 把三处既有状态（body.state / affect.mood / modulators.state）合成一个向量；
  2) 给检索/表达一个温和的 [-0.1, 0.1] 偏置；
  3) 用事实句子报告当前数值（"疲劳 0.72，唤醒 0.31"），不写"我感觉……"。

边界（工程纪律）：
  · 零 LLM、零新增情绪词表打分；所有数值都来自既有 kv 状态；
  · 输入缺失时用中性值填充，并在 basis 里写明"哪一项缺失"；
  · 异常不留黑洞：读失败的器官写 organ_error / 返回 *_error 字段；
  · 不声称主观感受——describe 只陈述数值事实。

字段口径：
  fatigue   Process S 睡眠压力（body.state，0..1）
  valence   情绪价（affect.mood，-1..1）
  arousal   唤醒度（affect.mood，0..1）
  want      激励显著性/欲求（affect.mood，0..1）
  cort      皮质醇相位水平（modulators.state.levels.CORT，0..1）
  energy    能量 = clamp(0.7×alertness + 0.3×(1−cort))；
            alertness 是 body.state 的 Process S × Process C 合成警觉。
  vector    [fatigue, valence, arousal, want, cort, energy]
  basis     每个分量的来源/公式（可反查 kv 键）
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from . import body as _body
from .util import clamp as _clamp

VECTOR_KEYS = ("fatigue", "valence", "arousal", "want", "cort", "energy")

# 缺失字段的中性填充：中间值，不冒充"平静"或"兴奋"。
_NEUTRAL = {"fatigue": 0.5, "valence": 0.0, "arousal": 0.0,
            "want": 0.0, "cort": 0.0, "energy": 0.5}


def _num(v, default: float) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float(default)
    if math.isnan(f) or math.isinf(f):
        return float(default)
    return f


def _safe(k, tag: str, fn) -> tuple[dict, str | None]:
    """调用一个既有读数函数；失败时留痕并返回空 dict（调用方填中性值）。"""
    try:
        out = fn()
        if isinstance(out, dict):
            return out, None
        return {}, f"{tag}: 返回 {type(out).__name__}，不是 dict"
    except Exception as e:                              # noqa: BLE001
        err = f"{type(e).__name__}: {e}"[:120]
        try:
            k._journal("organ_error", "kv", None,
                       after={"organ": tag, "err": err})
        except Exception as je:                          # noqa: BLE001
            return {}, f"{err} | journal: {type(je).__name__}: {je}"[:160]
        return {}, err


def somatic(k) -> dict:
    """当前内感受向量（读时现算，不写库）。

    每项都标注来源；缺失的器官用中性值并写进 basis。
    """
    basis: list[str] = []
    errs: dict[str, str] = {}

    b, be = _safe(k, "interoception.body", lambda: _body.state(k))
    m, me = _safe(k, "interoception.affect", k.mood)
    ms, moe = _safe(k, "interoception.modulators", k.mod_state)
    levels = ms.get("levels") or {}
    if be:
        errs["body_error"] = be
    if me:
        errs["affect_error"] = me
    if moe:
        errs["modulators_error"] = moe

    has_body = bool(b)
    has_affect = bool(m)
    has_mod = bool(ms)

    fatigue = _clamp(_num(b.get("fatigue"), _NEUTRAL["fatigue"]), 0.0, 1.0)
    valence = _clamp(_num(m.get("valence"), _NEUTRAL["valence"]), -1.0, 1.0)
    arousal = _clamp(_num(m.get("arousal"), _NEUTRAL["arousal"]), 0.0, 1.0)
    want = _clamp(_num(m.get("want"), _NEUTRAL["want"]), 0.0, 1.0)
    cort = _clamp(_num(levels.get("CORT"), _NEUTRAL["cort"]), 0.0, 1.0)
    alertness = (_clamp(_num(b.get("alertness"), _NEUTRAL["energy"]), 0.0, 1.0)
                 if has_body else _NEUTRAL["energy"])
    energy = _clamp(0.7 * alertness + 0.3 * (1.0 - cort), 0.0, 1.0)

    basis.append(f"fatigue={fatigue:.3f} ← body.state"
                 f"(source={b.get('source', '缺失')})")
    basis.append(f"valence={valence:.3f} / arousal={arousal:.3f} / "
                 f"want={want:.3f} ← affect.mood")
    basis.append(f"cort={cort:.3f} ← modulators.state.levels.CORT"
                 f"(phase={ms.get('phase', '缺失')})")
    basis.append(f"energy=clamp(0.7*alertness+0.3*(1-cort))={energy:.3f}"
                 f"，alertness={alertness:.3f} ← body.state")
    if not has_body:
        basis.append("body.state 缺失：fatigue/alertness 用中性 0.5")
    if not has_affect:
        basis.append("affect.mood 缺失：valence/arousal/want 用中性 0")
    if not has_mod:
        basis.append("modulators.state 缺失：cort 用中性 0")
    basis.append("vector=" + ",".join(VECTOR_KEYS))

    out = {
        "fatigue": round(fatigue, 4),
        "valence": round(valence, 4),
        "arousal": round(arousal, 4),
        "want": round(want, 4),
        "cort": round(cort, 4),
        "energy": round(energy, 4),
        "vector": [round(fatigue, 4), round(valence, 4), round(arousal, 4),
                   round(want, 4), round(cort, 4), round(energy, 4)],
        "basis": basis,
    }
    out.update(errs)
    return out


def _item_valence(item_affect) -> float:
    """条目情绪价：只接受数值或带数值键的 dict。

    字符串不查词表——那会引入一套新的情绪打分，本模块刻意不干。
    """
    if item_affect is None:
        return 0.0
    if isinstance(item_affect, dict):
        for key in ("valence", "v", "affect"):
            if key in item_affect:
                return _clamp(_num(item_affect.get(key), 0.0), -1.0, 1.0)
        return 0.0
    if isinstance(item_affect, bool):
        return 0.0
    if isinstance(item_affect, (int, float)):
        return _clamp(float(item_affect), -1.0, 1.0)
    return 0.0


def bias_from(s: dict, item_affect=None) -> float:
    """用已算好的 somatic 向量算偏置（检索热路径复用，避免重复读数）。"""
    if not isinstance(s, dict):
        return 0.0
    item_v = _item_valence(item_affect)
    congruence = 0.06 * float(s.get("valence") or 0.0) * item_v
    fatigue_term = -0.04 * (float(s.get("fatigue") or 0.5) - 0.5)
    arousal_term = 0.02 * (float(s.get("arousal") or 0.0) - 0.5)
    return round(_clamp(congruence + fatigue_term + arousal_term, -0.1, 0.1), 4)


def bias(k, item_affect=None) -> float:
    """检索/表达的温和偏置，范围 [-0.1, 0.1]。

    公式（三项都可解释、都可从 somatic 反查）：
      情绪一致性  0.06 × valence × item_valence
                  心情与条目同号 → 正向；反号 → 负向（mood-congruent recall）。
      疲劳压缩    −0.04 × (fatigue − 0.5)
                  越累越保守（减少表达/探索的推力）；清醒时轻微正向。
      唤醒项      0.02 × (arousal − 0.5)
                  高唤醒略微抬高优先级，静息时略降。
    上界 0.06+0.02+0.01=0.09，仍在 [-0.1, 0.1] 内；最后再夹一次防越界。
    """
    return bias_from(somatic(k), item_affect)


def describe(k) -> str:
    """事实描述：只报数值，不写"我感觉……"。"""
    s = somatic(k)
    return (f"疲劳 {s['fatigue']:.2f}，唤醒 {s['arousal']:.2f}，"
            f"情绪价 {s['valence']:+.2f}，want {s['want']:.2f}，"
            f"皮质醇 {s['cort']:.2f}，能量 {s['energy']:.2f}")


@dataclass(frozen=True)
class BrainGain:
    """脑干标量调质总线（Phase F2）：把生理/情态/递质映射成决策元参数。

    基线（空系统 / 未写入 body.state）与 `neutral()` 下所有调节量恒为零，
    确保冷启动逐位兼容既有行为；只有在出现真实生理偏离或调质释放时才平移
    探索率、仲裁门槛、规划深度与风险权重（无任何新增行为开关）。
    """

    da: float = 0.30
    ne: float = 0.20
    sht: float = 0.50
    cort: float = 0.0
    fatigue: float = 0.50
    valence: float = 0.0
    arousal: float = 0.0
    energy: float = 0.50
    has_body: bool = False
    has_affect: bool = False
    has_mod: bool = False
    active: bool = True
    emo_label: str = "neutral"
    emo_weights: tuple[tuple[str, float], ...] = ()

    @classmethod
    def neutral(cls) -> BrainGain:
        """阴性对照 / 中性基线：所有元参数均退回未调制默认值。"""
        return cls(active=False)

    def plan_fatigue(self) -> float:
        """传给 budget.plan_depth 的有效疲劳度（仅在有身体压力且 >0.5 时压缩深度）。"""
        if not self.active or not self.has_body or self.fatigue <= 0.50:
            return 0.0
        return round(_clamp((self.fatigue - 0.50) * 2.0, 0.0, 1.0), 4)

    def explore_rate(self, base: float) -> int:
        """调制探索率（DA/NE 推高探索，疲劳/应激 CORT 压低探索）。"""
        if not self.active:
            return int(round(float(base)))
        if float(base) <= 0:
            return 0
        delta = (8.0 * (self.da - 0.30)
                 + 10.0 * (self.ne - 0.20)
                 - 10.0 * max(0.0, self.fatigue - 0.50)
                 - 8.0 * self.cort)
        if abs(delta) < 1e-9:
            return int(round(float(base)))
        return int(round(_clamp(float(base) + delta, 2.0, 35.0)))

    def arb_margin(self, base: float = 0.10) -> float:
        """调制仲裁超越门槛（高 NE 降低切臂门槛，高 CORT/疲劳抬高保守门槛）。"""
        if not self.active:
            return round(float(base), 4)
        delta = (-0.08 * (self.ne - 0.20)
                 + 0.08 * self.cort
                 + 0.06 * max(0.0, self.fatigue - 0.50))
        if abs(delta) < 1e-9:
            return round(float(base), 4)
        return round(_clamp(float(base) + delta, 0.03, 0.25), 4)

    def risk_penalty(self) -> float:
        """负情绪价 + 高 CORT + 高疲劳 → 风险厌恶惩罚 [0, 0.45]。"""
        if not self.active:
            return 0.0
        p = (0.22 * max(0.0, -self.valence)
             + 0.20 * self.cort
             + 0.12 * max(0.0, self.fatigue - 0.55) / 0.45)
        return round(_clamp(p, 0.0, 0.45), 4)

    def score_adjust(self, score: float, aff: dict | None,
                     *, workspace_error: bool = False) -> float:
        """按候选风险暴露与离散情绪轴（Lerner & Keltner）调制候选分。

        Phase F3'：
          · 保留原有暴露/不可逆风险惩罚（`reversible` 按 0..1 浮点解读）；
          · 接入 `emotion.weights(k)`：愤怒（exposure=+0.8）偏好进取且衰减
            `-valence` 风险压制，恐惧（exposure=-0.8, reversible=+0.9）强化避险，
            焦虑（info_gain=+0.7）推高信息增益动作——消除“愤怒和恐惧一样避险”的倒挂。
        """
        if not self.active:
            return score
        a = aff if isinstance(aff, dict) else {}
        ew = dict(self.emo_weights) if self.emo_weights else {}
        rp = self.risk_penalty() + (0.08 if workspace_error else 0.0)
        # 愤怒/喜悦等正暴露倾向情绪不应被纯标量 -valence 压成避险
        if ew.get("exposure", 0.0) > 0.2:
            rp = max(0.0, rp * (1.0 - 0.75 * min(1.0, float(ew["exposure"]))))
        exp = _clamp(_num(a.get("exposure"), 0.0), 0.0, 1.0)
        rev = a.get("reversible")
        rev_val = 0.0 if rev is None else _clamp(_num(rev, 1.0), 0.0, 1.0)
        irrev = 1.0 if rev is None else _clamp(1.0 - rev_val, 0.0, 1.0)
        risk = max(exp, 0.5 * irrev)
        out_s = float(score)
        if rp > 1e-9 and risk > 1e-9:
            out_s = max(0.0, out_s * (1.0 - _clamp(rp, 0.0, 0.55) * risk))
        if ew:
            axes = {
                "exposure": exp,
                "reversible": rev_val if rev is not None else 0.5,
                "info_gain": _clamp(_num(a.get("info_gain"), 0.0), 0.0, 1.0),
                "urgency": _clamp(_num(a.get("urgency"), 0.0), 0.0, 1.0),
            }
            emo_bias = 0.0
            for ax, wt in ew.items():
                if ax in axes and wt:
                    emo_bias += float(wt) * (axes[ax] - 0.5) * 0.20
            emo_bias = _clamp(emo_bias, -0.25, 0.25)
            if abs(emo_bias) > 1e-9:
                out_s = max(0.0, out_s * (1.0 + emo_bias))
        return round(out_s, 3)

    def to_dict(self) -> dict:
        d = {
            "active": bool(self.active),
            "da": round(self.da, 3),
            "ne": round(self.ne, 3),
            "sht": round(self.sht, 3),
            "cort": round(self.cort, 3),
            "fatigue": round(self.fatigue, 3),
            "valence": round(self.valence, 3),
            "arousal": round(self.arousal, 3),
            "energy": round(self.energy, 3),
            "plan_fatigue": self.plan_fatigue(),
            "risk_penalty": self.risk_penalty(),
        }
        if self.emo_label and self.emo_label != "neutral":
            d["emo_label"] = self.emo_label
        return d


def brain_gain(k) -> BrainGain:
    """从内感受与调质状态机读取本拍的 BrainGain（只读、异常安全）。"""
    b, _be = _safe(k, "gain.body", lambda: _body.state(k))
    m, _me = _safe(k, "gain.affect", k.mood)
    ms, _moe = _safe(k, "gain.modulators", k.mod_state)
    levels = (ms.get("levels") or {}) if isinstance(ms, dict) else {}
    tonus = (ms.get("tonus") or {}) if isinstance(ms, dict) else {}

    src = str(b.get("source") or "") if isinstance(b, dict) else ""
    try:
        has_body_kv = bool(k.kv_get("body.state"))
    except Exception:                                      # noqa: BLE001
        has_body_kv = False
    has_body = bool(b) and (src not in ("", "缺失", "baseline") or has_body_kv)

    fatigue = _clamp(_num(b.get("fatigue"), _NEUTRAL["fatigue"]), 0.0, 1.0)
    valence = _clamp(_num(m.get("valence"), _NEUTRAL["valence"]), -1.0, 1.0)
    arousal = _clamp(_num(m.get("arousal"), _NEUTRAL["arousal"]), 0.0, 1.0)

    da = _clamp(_num(tonus.get("DA"), 0.30) + _num(levels.get("DA"), 0.0), 0.0, 1.0)
    ne = _clamp(_num(tonus.get("NE"), 0.20) + _num(levels.get("NE"), 0.0), 0.0, 1.0)
    sht = _clamp(_num(tonus.get("5HT"), 0.50) + _num(levels.get("5HT"), 0.0), 0.0, 1.0)
    cort = _clamp(_num(levels.get("CORT"), 0.0) + max(0.0, _num(tonus.get("CORT"), 0.10) - 0.10),
                  0.0, 1.0)

    alertness = (_clamp(_num(b.get("alertness"), _NEUTRAL["energy"]), 0.0, 1.0)
                 if b else _NEUTRAL["energy"])
    energy = _clamp(0.7 * alertness + 0.3 * (1.0 - cort), 0.0, 1.0)

    has_affect = bool(m.get("at")) or abs(valence - 0.05) > 1e-6 or arousal > 0.0
    has_mod = bool(ms.get("released_at")) or any(
        _num(levels.get(key), 0.0) > 1e-6 for key in ("DA", "NE", "5HT", "CORT"))

    if not has_affect and has_mod:
        # V1（断轴突）：homeostasis.affect（由递质基线+相位算出的价/唤醒）此前只
        # 记 journal、无消费者。mood 无显式情态而递质有释放时用它兜底 →
        # risk_penalty / score_adjust 真正读到（无递质释放时基线逐位同旧）。
        try:
            from . import homeostasis as _homeo
            _ha, _he = _safe(k, "gain.homeostasis", lambda: _homeo.affect(k))
        except Exception:                                  # noqa: BLE001
            _ha = {}
        if _ha:
            valence = _clamp(_num(_ha.get("valence"), valence), -1.0, 1.0)
            arousal = _clamp(_num(_ha.get("arousal"), arousal), 0.0, 1.0)
            has_affect = True

    emo_label = "neutral"
    emo_weights: tuple[tuple[str, float], ...] = ()
    try:
        from . import emotion as _emo
        _es = _emo.state(k) or {}
        _lab = str(_es.get("label") or "neutral")
        if _lab != "neutral":
            _ew = _emo.weights(k) or {}
            if _ew:
                emo_label = _lab
                emo_weights = tuple(sorted(
                    (str(ax), round(float(wv), 4)) for ax, wv in _ew.items()
                ))
    except Exception:                                      # noqa: BLE001
        pass

    return BrainGain(
        da=round(da, 4),
        ne=round(ne, 4),
        sht=round(sht, 4),
        cort=round(cort, 4),
        fatigue=round(fatigue, 4),
        valence=round(valence, 4),
        arousal=round(arousal, 4),
        energy=round(energy, 4),
        has_body=has_body,
        has_affect=has_affect,
        has_mod=has_mod,
        active=True,
        emo_label=emo_label,
        emo_weights=emo_weights,
    )
