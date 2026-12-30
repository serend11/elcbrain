"""离散情绪（第 4 批，2026-11-26）—— 从评价维度派生出**可命名**的情绪。

为什么需要它（方案 4.3）：
  affect 只有 valence/arousal/want 三根连续轴——它能说"我有点低"，说不出
  "我是气的"还是"我是怕的"。而这两者的**行为倾向相反**（Lerner & Keltner
  2001 评价倾向框架：愤怒→风险寻求；恐惧→风险规避）。没有离散标签，
  情绪就只能改变措辞，改变不了选择。

理论依据：
  · Smith & Ellsworth (1985)：情绪由少数评价维度区分——愉悦度、唤醒、
    注意活动、**确定性**、**责任归属（谁造成的）**、**可控性**。
  · Barrett (2017) 建构论：情绪 = 身体状态 + 概念归因；本模块的"标签"
    就是那层归因（零 LLM 版：维度阈值的合取表）。
  · Lerner & Keltner (2001)：愤怒与恐惧同属负性但风险倾向相反——
    所以 weights() 必须按标签分开给，不能只看 valence。

诚实边界（与 affect.py 同一立场）：这是可命名的**控制状态**，不是感受。
派不出来的（维度不全/太弱）一律 neutral——不硬安一个情绪。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from .util import _dt, now

# 11 个标签（方案 4.3 的清单；仅作冷边界可读标签，内部不再由中文词表触发）
LABELS = ("neutral", "joy", "sadness", "anger", "fear", "anxiety",
          "relief", "gratitude", "hope", "disappointment", "guilt")

_LABEL_CN = {"neutral": "平静", "joy": "高兴", "sadness": "难过", "anger": "生气",
             "fear": "害怕", "anxiety": "焦虑", "relief": "松了口气",
             "gratitude": "感激", "hope": "有盼头", "disappointment": "失望",
             "guilt": "自责"}

LAST_KEY = "emotion.last"        # 最近一次评价事件（数值处境/结果写，这里读）
LABEL_KEY = "emotion.label"      # 派生结果的写回（带衰减时间戳）
HL_HOURS = 3.0                   # 情绪标签的半衰：3 小时后回到中性

# 理念防偏移（2026-12-18）：彻底删除全部中文情绪词表
# （_AGENCY_SELF / _AGENCY_OTHER / _CTRL_LOW / _CTRL_HIGH / _CERT_HIGH /
#  _CERT_LOW / _NOVEL / _RELIEF 及 label_from 中的 "谢谢"/"打算" 文本匹配）。
# 情绪维度 100% 由内部数值态（mood / body.fatigue / B4 场 / 处境 RPE·SPE·可控度）派生。

# ---- 行为倾向权重（axis → [-1,1]，正=偏好该方向）----
# 轴名与 intent_contract.AXES 一致；消费方（选择/计划）按自己的口径换算。
# 这里是**出厂先验**，不是终点：经验会通过 learn() 把它长成自己的样子。
_WEIGHTS = {
    "anger":          {"exposure": 0.8, "urgency": 0.6, "reversible": -0.4},
    "fear":           {"exposure": -0.8, "reversible": 0.9},
    "anxiety":        {"exposure": -0.5, "info_gain": 0.7, "reversible": 0.4},
    "sadness":        {"exposure": -0.6, "urgency": -0.7},
    "joy":            {"info_gain": 0.5, "exposure": 0.3},
    "relief":         {"exposure": -0.3, "reversible": 0.3},
    "gratitude":      {"info_gain": 0.3},
    "hope":           {"info_gain": 0.6, "urgency": 0.3},
    "disappointment": {"urgency": -0.4, "info_gain": 0.2},
    "guilt":          {"exposure": -0.5, "info_gain": 0.3},
    "neutral":        {},
}

# ---- 可成长层（P1④，2026-12-07）----
# _WEIGHTS 只是**出厂先验**。真实倾向由经历覆盖：kv emotion.w 存
# {label: {axis: value}} 的实测偏移，learn() 写、weights() 读。
# 判据只有账本事实：某个情绪标签下做了某类事 → 结果好坏 → 该倾向微调。
# 不新增标签、不新增轴；步长小、上下钳死，所以一次结果改不了性格。
W_KEY = "emotion.w"
LEARN_LR = 0.03


def enabled(k) -> bool:
    """情绪命名（2026-11-29 转正：emotion.on 已删，默认本就为 1）。"""
    return True


def label_cn(label: str) -> str:
    return _LABEL_CN.get(label, label)


def dims(
    k,
    text: str = "",
    cat: str = "neutral",
    *,
    agency: float | None = None,
    control: float | None = None,
    certainty: float | None = None,
    novelty: float | None = None,
) -> dict:
    """六维评价（0..1，缺证据给 0.5=不知道）。100% 由内部数值态算出，零文本词表。"""
    del text  # 保留参数签名兼容，严禁文本关键词匹配
    m = k.mood()
    v = float(m.get("valence") or 0.0)
    a = float(m.get("arousal") or 0.0)
    cat_p = {"loss": 0.30, "threat": 0.28, "achievement": 0.72,
             "cost": 0.40, "relief": 0.70, "gratitude": 0.72,
             "hope": 0.70}.get(cat)
    pleasant = 0.5 + 0.5 * max(-1.0, min(1.0, v))
    if cat_p is not None:
        if cat in ("achievement", "loss", "relief", "gratitude", "hope") or abs(v) < 0.12:
            pleasant = cat_p
    cat_a = {"loss": 0.35, "threat": 0.55, "achievement": 0.50}.get(cat)
    if cat_a is not None and a < cat_a:
        a = cat_a

    # 内部物理源：从 B4 体液场与身体疲劳读入可控度/唤醒度（零词表）
    ag = 0.5
    ctrl = 0.5
    cert = 0.5
    nov = 0.0
    try:
        from . import kernel_homeo as _kh, underwater as _uw
        raw_b4 = _kh.b4_of(k)
        if raw_b4 is not None:
            bf = _uw.decode_b4(raw_b4)
            # tau_control ∈ [-1,1] 越大越失控 → control 越低
            ctrl = max(0.0, min(1.0, 0.5 - 0.45 * float(bf.tau_control)))
            a = max(a, min(1.0, 0.5 * max(0.0, float(bf.tau_cost))))
    except Exception:                                      # noqa: BLE001
        pass
    try:
        from . import body as _body
        fat = float((_body.state(k) or {}).get("fatigue") or 0.0)
        if fat > 0.65:
            ctrl = max(0.0, ctrl - 0.35 * (fat - 0.65))
    except Exception:                                      # noqa: BLE001
        pass

    if agency is not None:
        ag = max(0.0, min(1.0, float(agency)))
    if control is not None:
        ctrl = max(0.0, min(1.0, float(control)))
    if certainty is not None:
        cert = max(0.0, min(1.0, float(certainty)))
    if novelty is not None:
        nov = max(0.0, min(1.0, float(novelty)))
    return {"pleasant": round(pleasant, 3),
            "arousal": round(min(1.0, a), 3),
            "agency": round(ag, 3), "control": round(ctrl, 3),
            "certainty": round(cert, 3), "novelty": round(nov, 3),
            "cat": cat}


def label_from(d: dict, text: str = "") -> str:
    """派生表（纯数值维度阈值合取，零文本关键词匹配）。"""
    del text  # 保留签名兼容
    p, a = float(d["pleasant"]), float(d["arousal"])
    ctrl, ag, cert = float(d["control"]), float(d["agency"]), float(d["certainty"])
    nov = float(d.get("novelty", 0.0))
    cat = str(d.get("cat") or "neutral")
    # 正性
    if p >= 0.62:
        if cat == "relief":
            return "relief"
        if cat == "gratitude" or ag <= 0.2:
            return "gratitude"
        if cat == "hope" or (nov >= 0.6 and ctrl >= 0.6):
            return "hope"
        return "joy"
    # 负性
    if p <= 0.40:
        if cat == "threat":
            if a >= 0.55 and ctrl <= 0.4:
                return "fear"
            if ctrl <= 0.4:
                return "anxiety"
            if a >= 0.5 and cert >= 0.5:
                return "anger"            # 可控 + 确定 + 高唤醒 = 愤怒（不是焦虑）
            return "anxiety"
        if cat == "loss":
            if ag >= 0.8:
                return "guilt"
            if ctrl <= 0.4:
                return "sadness"
            if a >= 0.5 and cert >= 0.5:
                return "anger"
            return "disappointment"
        if cat == "relief":
            return "relief"
        return "sadness" if a < 0.4 else "disappointment"
    return "neutral"


def _record(k, rec: dict) -> dict:
    """把一条派生结果写回（当前情绪 + journal）。note 与 note_outcome 共用。"""
    rec = dict(rec)
    rec["at"] = now()
    try:
        k.kv_set(LAST_KEY, json.dumps(rec, ensure_ascii=False))
        k.kv_set(LABEL_KEY, json.dumps({"label": rec["label"], "at": rec["at"]},
                                      ensure_ascii=False))
        k._journal("emotion", "kv", None,
                   after={"label": rec["label"], "cat": rec.get("cat"),
                          "pleasant": rec["dims"]["pleasant"],
                          "arousal": rec["dims"]["arousal"]})
    except Exception:                                       # noqa: BLE001
        pass
    return rec


def note(
    k,
    text: str = "",
    cat: str = "neutral",
    *,
    agency: float | None = None,
    control: float | None = None,
    certainty: float | None = None,
    novelty: float | None = None,
) -> dict:
    """记下最近一次评价 → 纯数值维度派生标签并写回（零文本词表）。"""
    if not enabled(k):
        return {"skipped": "emotion.on=off"}
    d = dims(k, text, cat, agency=agency, control=control,
             certainty=certainty, novelty=novelty)
    return _record(k, {"label": label_from(d), "dims": d, "cat": cat,
                       "text": (text or "")[:60]})


def note_outcome(k, ok: bool, text: str = "") -> dict:
    """把一次结果当评价事件记下（P1④）。

    为什么需要它：生产实测（12-07）`emotion` journal 近 3h 46 条**全是
    neutral**——情绪命名只由 encode 的文本评价驱动，而他的 encode 文本是
    "整理索引""看一眼系统"这类日常，词表永远不触发。结果（做成/没做成）
    是最直接的评价事实，却从未进入情绪器官。

    走 note() 而不是另造一套派生：cat 只在情态接近中性时作为先验生效
    （dims 的既有规则）——心情本来就很差时，做成一件小事不会把标签刷成
    "高兴"，这是对的；情态无证据时，结果本身给出褒贬。
    """
    if not enabled(k):
        return {"skipped": "emotion.on=off"}
    return note(k, text, "achievement" if ok else "loss")


def dims_from_situation(
    k,
    *,
    rpe: float | None = None,
    spe: float | None = None,
    affordances: list[dict] | None = None,
    certainty: float | None = None,
    agency: str | float | None = None,
    goal_progress: float | None = None,
    text: str = "",
    cat: str = "neutral",
) -> dict:
    """处境评价（Phase C1 · Scherer CPM / Lazarus / Moerland 2018）。

    直接由真实内部量计算六维评价（零词表也可派生离散情绪），词表仅在对应
    处境量缺席时作回退：
      - pleasant  ← RPE / goal_progress（合意度）
      - novelty   ← SPE 状态预测误差（新奇度）
      - control   ← affordances 可选自由度与平均可逆度，并受 body.fatigue 应对资源调制
      - certainty ← 模型预测置信度 / 校准度
      - agency    ← 反事实归因（self=1.0 / other|env=0.0）
      - arousal   ← max(|RPE|, SPE) 与背景唤醒融合
    """
    import math as _math

    base = dims(k, text, cat)
    p = float(base["pleasant"])
    a = float(base["arousal"])
    ctrl = float(base["control"])
    ag = float(base["agency"])
    cert = float(base["certainty"])
    nov = float(base["novelty"])
    eff_cat = str(base.get("cat") or "neutral")

    # 1. 合意度（Goal Congruence）：真实 RPE / 目标进度优先于词表
    sig_val = None
    if rpe is not None and goal_progress is not None:
        sig_val = 0.6 * float(rpe) + 0.4 * float(goal_progress)
    elif rpe is not None:
        sig_val = float(rpe)
    elif goal_progress is not None:
        sig_val = float(goal_progress)
    if sig_val is not None:
        p = max(0.0, min(1.0, 0.5 + 0.48 * _math.tanh(sig_val * 1.6)))
        a = max(a, min(1.0, 0.25 + 0.70 * min(1.0, abs(sig_val))))
        if eff_cat == "neutral":
            if sig_val <= -0.25:
                eff_cat = "loss"
            elif sig_val >= 0.25:
                eff_cat = "achievement"

    # 2. 新奇度（SPE）
    if spe is not None:
        s_val = max(0.0, min(1.0, float(spe)))
        nov = s_val
        a = max(a, min(1.0, 0.20 + 0.75 * s_val))
        if eff_cat == "neutral" and s_val >= 0.65 and p <= 0.42:
            eff_cat = "threat"

    # 3. 可控性（Control + Lazarus 二次应对资源 body.fatigue）
    if affordances is not None:
        n_aff = len(affordances)
        if n_aff == 0:
            ctrl = 0.05
        else:
            revs = []
            for af in affordances:
                if isinstance(af, dict):
                    rv = af.get("reversible", 0.5)
                    if isinstance(rv, bool):
                        revs.append(1.0 if rv else 0.0)
                    else:
                        try:
                            revs.append(max(0.0, min(1.0, float(rv))))
                        except (TypeError, ValueError):
                            revs.append(0.5)
            mean_rev = sum(revs) / len(revs) if revs else 0.5
            # 自由度（1 步无退路=0.2，≥4 步=0.9）与平均可逆度合成
            freedom = min(1.0, n_aff / 4.0)
            ctrl = max(0.0, min(1.0, 0.55 * freedom + 0.45 * mean_rev))
    try:
        from . import body as _body
        _fat = float((_body.state(k) or {}).get("fatigue") or 0.0)
        if _fat > 0.65:
            ctrl = max(0.0, ctrl - 0.35 * (_fat - 0.65))
    except Exception:                                      # noqa: BLE001
        pass

    # 4. 确定性（Certainty）
    if certainty is not None:
        cert = max(0.0, min(1.0, float(certainty)))

    # 5. 归因（Agency）
    if agency is not None:
        if isinstance(agency, str):
            low = agency.strip().lower()
            if low in ("self", "me", "agent"):
                ag = 1.0
            elif low in ("other", "env", "world", "external"):
                ag = 0.0
            else:
                ag = 0.5
        else:
            ag = max(0.0, min(1.0, float(agency)))

    # 处境高威胁特征：低可控 + 高新奇/负向 → 归为 threat，利于区分 fear / anger / anxiety
    if eff_cat == "loss" and ctrl <= 0.35 and nov >= 0.55 and ag < 0.8:
        eff_cat = "threat"

    return {
        "pleasant": round(p, 3),
        "arousal": round(min(1.0, a), 3),
        "agency": round(ag, 3),
        "control": round(ctrl, 3),
        "certainty": round(cert, 3),
        "novelty": round(nov, 3),
        "cat": eff_cat,
        "source": "situation",
    }


def note_situation(
    k,
    *,
    rpe: float | None = None,
    spe: float | None = None,
    affordances: list[dict] | None = None,
    certainty: float | None = None,
    agency: str | float | None = None,
    goal_progress: float | None = None,
    text: str = "",
    cat: str = "neutral",
) -> dict:
    """按真实处境量派生并写回离散情绪（不依赖任何情绪词表）。"""
    d = dims_from_situation(
        k, rpe=rpe, spe=spe, affordances=affordances, certainty=certainty,
        agency=agency, goal_progress=goal_progress, text=text, cat=cat,
    )
    lab = label_from(d, text)
    return _record(k, {"label": lab, "dims": d, "cat": d["cat"],
                       "source": "situation", "text": (text or "")[:60]})


def state(k) -> dict:
    """当前情绪（带半衰）：3 小时没有新评价 → 回 neutral。"""
    if not enabled(k):
        return {"label": "neutral", "cn": "平静", "dims": {}, "age_h": None}
    raw = k.kv_get(LABEL_KEY)
    lab, at = "neutral", None
    try:
        d = json.loads(raw) if raw else {}
        lab, at = str(d.get("label") or "neutral"), d.get("at")
    except (ValueError, TypeError):
        pass
    age_h = None
    if at:
        try:
            age_h = (datetime.now(timezone.utc) - _dt(at)).total_seconds() / 3600.0
        except Exception:
            age_h = None
    if lab not in LABELS:
        lab = "neutral"
    if age_h is not None and age_h > HL_HOURS:
        lab = "neutral"
    rec = {}
    try:
        rec = json.loads(k.kv_get(LAST_KEY) or "{}")
    except (ValueError, TypeError):
        rec = {}
    return {"label": lab, "cn": label_cn(lab),
            "dims": (rec.get("dims") or {}) if lab != "neutral" else {},
            "age_h": round(age_h, 2) if age_h is not None else None}


def _clamp_w(x: float) -> float:
    return round(max(-1.0, min(1.0, float(x))), 4)


def _overrides(k) -> dict:
    """kv 里学到的偏移（label → {axis: 偏移量}）。读不到 → {}（等于没有经历）。"""
    raw = k.kv_get(W_KEY)
    if not raw:
        return {}
    try:
        d = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return d if isinstance(d, dict) else {}


def weights(k) -> dict:
    """当前情绪的行为倾向（axis → [-1,1]）。neutral → 空 dict（不干预）。

    先验来自 _WEIGHTS（出厂）；经历通过 learn() 写进 kv 覆盖层，这里把
    两者相加再钳位。所以"怕"可以先验地回避暴露，也可以因为「每次回避都
    错过机会」被磨弱——出厂值只是起点，不是终点。
    """
    lab = state(k)["label"]
    if lab == "neutral":
        return {}
    out = dict(_WEIGHTS.get(lab, {}))
    for axis, dv in (_overrides(k).get(lab) or {}).items():
        try:
            out[axis] = _clamp_w(float(out.get(axis, 0.0)) + float(dv))
        except (TypeError, ValueError):
            continue
    return out


def learn(k, label: str, deltas: dict, reason: str = "") -> dict:
    """一次经历 → 该情绪标签的倾向微调（P1④）。

    只由账本事实驱动：调用方把"这次结果好坏、动到了哪些轴"算好递进来，
    这里只负责累加、钳位、留痕（零 LLM、可审计、可回滚）。
    步长由调用方按 LEARN_LR 缩放——一次结果改不了性格。
    """
    lab = str(label or "neutral")
    if lab == "neutral" or lab not in LABELS or not deltas:
        return {"skipped": "neutral/unknown", "label": lab}
    ov = _overrides(k)
    cur = dict(ov.get(lab) or {})
    changed = {}
    for axis, dv in deltas.items():
        try:
            x = float(dv)
        except (TypeError, ValueError):
            continue
        if not x:
            continue
        before = float(cur.get(axis, 0.0))
        after = round(max(-2.0, min(2.0, before + x)), 4)
        if after != before:
            cur[axis] = after
            changed[axis] = {"from": round(before, 4), "to": after}
    if not changed:
        return {"changed": {}}
    ov[lab] = cur
    try:
        k.kv_set(W_KEY, json.dumps(ov, ensure_ascii=False))
        k._journal("emotion_learn", "kv", None,
                   after={"label": lab, "changed": changed,
                          "why": str(reason or "")[:80]})
    except Exception:                                       # noqa: BLE001
        pass
    return {"label": lab, "changed": changed, "weights": weights(k)}


def stats(k) -> dict:
    rows = [dict(r) for r in k.db.execute(
        "SELECT after FROM journal WHERE op='emotion' ORDER BY id DESC LIMIT 50")]
    out: dict[str, int] = {}
    for r in rows:
        try:
            lab = json.loads(r["after"] or "{}").get("label")
        except ValueError:
            continue
        if lab:
            out[lab] = out.get(lab, 0) + 1
    return {"now": state(k)["label"], "recent": out, "n": len(rows)}
