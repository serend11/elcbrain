"""
调质状态机 —— 神经系统的 P1+P2（docs/情绪与调质研究.md）。

理论依据（Doya 2002）：调质 = 学习的**元参数控制器**——
每种调质是一个"分泌-衰减"的标量状态，实时覆盖记忆系统的全局参数：

  DA   奖励/探索    → 编码地板、resurface 优先级
  NE   意外/新颖    → 编码增强（延迟巩固由 tick 执行）
  5HT  平静驱动     → 全局衰减率乘数（平静期"打扫房子"）
  ACh  存储与更新   → 编码期高、重放期低（与 SWR 反相，Hasselmo）
  CORT 应激双模式   → 30 分钟形成模式 → 数小时存储模式（Diamond 2007）

诚实边界：这是情绪的**调制效果**（功能层），不是情绪的**感受**（体验层）。
触发词表是规则不是模型——错了只影响调制幅度，不影响正确性。
"""
from __future__ import annotations

import json
import time
from datetime import timedelta

from .util import _dt, now

# 调质注册表：半衰期（分钟）与说明
MODULATORS = {
    "DA":   {"hl_min": 45,  "desc": "奖励/探索 → 编码地板与 resurface"},
    "NE":   {"hl_min": 25,  "desc": "意外/新颖 → 编码增强"},
    "5HT":  {"hl_min": 240, "desc": "平静驱动 → 全局衰减乘数"},
    "ACh":  {"hl_min": 12,  "desc": "编码期高、重放期低（反相）"},
    "CORT": {"hl_min": 90,  "desc": "应激双模式 → 检索偏置/巩固"},
}

# 紧张性基线（tonic）—— 与 levels 的相位性（phasic）分开。
#
# 为什么必须分（2026-11-25 轮末）：`levels` 是**事件驱动、从 0 累加**的相位量，
# 但 `affect()` 拿 SETPOINTS 当基线去减它，等于假设"静息时 5HT 应该在 0.5"。
# 而 5HT 只有 calm_tick/replay_calm/结果达成 三条释放路径，评测里一条都没走，
# 于是 5HT=0 恒贡献 −0.60，空核 valence 就是 −0.74——只要 CORT 偏高就撞 −1.0。
# 真实调质系统是"紧张性基线 + 相位性叠加"（Schultz 1997 的 tonic/phasic 二分），
# 所以把基线做成一个**慢变量**：初值=静息值，相位释放漏一点进来，随后慢慢回拉。
TONIC = {"5HT": 0.50, "DA": 0.30, "NE": 0.20, "ACh": 0.25, "CORT": 0.10}
TONIC_LEAK = 0.20       # 一次相位释放有多大比例沉淀进基线
TONIC_HL = 90           # 基线回拉半衰期（分钟）：比任何相位半衰期都慢

# 同拍习惯化：同一递质在 2 秒内的第 n 次重复释放按 MERGE_DECAY^n 打折。
# 0.60 是实测取值：6 条 0.7 的 CORT → 累计 ≈0.867。
#   · 远不到顶格（v90 "6 条 < 0.999"、"saturated=False" 都成立）；
#   · 又能分辨强度：1 条 0.70 vs 6 条 0.867，差 0.167 ≥ 0.15 门槛。
# 0.55 只剩 0.149（差一点不过），0.7 会到 0.904（分辨变钝）。
MERGE_DECAY = 0.60

# 分泌源（规则触发，不是模型）
RELEASE = {
    # G6（Schultz 1997）：DA 是**奖励预测误差**，不是"有人点赞"。
    # 阶段2 起 DA 主要由对账的 RPE 驱动；社会反馈的权重压到 0.15，
    # 否则学出来的是马屁精（对接方案·风险表"讨好化"）。
    "judge_agree": ("DA", 0.15),
    "gate_novel": ("NE", 0.40),
    "encode": ("ACh", 0.35),
    "explore": ("DA", 0.15),
    "replay_done": ("ACh", -0.30),
    "calm_tick": ("5HT", 0.10),
}

# 空器官宪章（2026-12-17）：删除文本情绪词表（STRESS_CUES / APPRAISAL_CUES /
# _APPRAISAL_EXTRA / _APPRAISAL_WHY / _cue_hit）。情绪不再来自关键词匹配——
# 只来自数值事件（feel 的代价/收益、预测误差 surprise、T 三判据）。
# `appraise()` 保留签名作兼容，恒返回 "neutral"（下游评价类别分支自然静音）。
NEUTRAL_APPRAISAL = "neutral"


def appraise(body: str) -> str:
    """兼容签名（已废）：文本不再触发情绪评价；恒 neutral。"""
    return NEUTRAL_APPRAISAL


# 评价类别 → 调质组合（保留结构；cat 恒 neutral → 不触发；等数值评价源接入）
APPRAISAL_COMBO = {
    "threat": {"CORT": 0.7, "NE": 0.3},
    "loss": {"CORT": 0.5, "NE": 0.2},
    "achievement": {"DA": 0.5},
    "challenge": {"DA": 0.3, "NE": 0.3},
    "cost": {"CORT": 0.2},
}


FORMATION_MIN = 30      # 形成模式时长（Diamond：应激后约 30 分钟）
STORAGE_HOURS = 3       # 存储模式时长
FORM_REL_BOOST = 1.3    # 形成模式：应激相关检索增强
FORM_UNREL_SUP = 0.6    # 形成模式：无关检索抑制（Diamond 的"检索受损"）
STOR_ENC_SUP = 0.7      # 存储模式：新编码抑制


class ModulatorMixin:
    """调质状态机。状态存 kv（跨进程存活），衰减在**读取时**计算（不写库）——
    与 affect.mood 同一手法：状态 = 写入值 × 时间衰减。"""

    # ---------- 状态读写 ----------
    def _mod_raw(self) -> dict:
        raw = self.kv_get("modulators.state")
        try:
            return json.loads(raw) if raw else {}
        except ValueError:
            return {}

    def mod_reset(self) -> None:
        """清空调质状态（标定用）。全局状态会横跨测试序列——
        半衰期分钟级的调质在秒级测试里不衰减，会把习惯化信号淹没。"""
        self.kv_set("modulators.state", json.dumps(
            {"levels": {k: 0.0 for k in MODULATORS}, "at": now()},
            ensure_ascii=False))
        self.kv_set("modulators.tonus", json.dumps(
            {"levels": dict(TONIC), "at": now()}, ensure_ascii=False))

    # ---------- 紧张性基线（tonic）----------
    def mod_tonus(self) -> dict:
        """衰减后的紧张性基线：慢变量，向 TONIC 回拉（半衰期 TONIC_HL）。

        没写过 kv 就是静息值本身（**不是 0**）——这一条决定了"空系统是不是中性"。
        """
        raw = self.kv_get("modulators.tonus")
        try:
            st = json.loads(raw) if raw else {}
        except ValueError:
            st = {}
        at = _dt(st.get("at")) if st.get("at") else None
        age_min = (max(0.0, (_dt(now()) - at).total_seconds() / 60.0)
                   if at else 0.0)
        out = {}
        for name, sp in TONIC.items():
            v = float(st.get("levels", {}).get(name, sp))
            out[name] = round(max(0.0, min(1.0,
                                sp + (v - sp) * (0.5 ** (age_min / TONIC_HL)))), 4)
        return out

    def _tonus_bump(self, name: str, amount: float) -> None:
        """把一次相位释放的一小部分沉淀进基线（TONIC_LEAK）。

        负向回落同样沉淀（CORT 减压会让基线跟着降），否则
        "一次坏消息"会在基线上留下永久的印子。
        """
        if abs(amount) < 1e-6:
            return
        cur = self.mod_tonus()
        cur[name] = round(max(0.0, min(1.0, cur[name] + TONIC_LEAK * amount)), 4)
        self.kv_set("modulators.tonus", json.dumps(
            {"levels": cur, "at": now()}, ensure_ascii=False))

    def mod_state(self) -> dict:
        """衰减后的当前水平 + CORT 相位 + 触发痕迹。"""
        st = self._mod_raw()
        at = _dt(st.get("at")) if st.get("at") else None
        now_dt = _dt(now())
        age_min = max(0.0, (now_dt - at).total_seconds() / 60.0) if at else 0.0
        levels = {}
        for name, spec in MODULATORS.items():
            v = float(st.get("levels", {}).get(name, 0.0))
            hl = spec["hl_min"]
            levels[name] = round(max(0.0, min(1.0, v * (0.5 ** (age_min / hl)))), 3)
        return {"levels": levels,
                # 紧张性基线：静息时的绝对水平（初值=TONIC，慢回拉）。
                # 情绪读数必须用它做基线，不能拿 levels 直接减 setpoint。
                "tonus": self.mod_tonus(),
                # 顶格诊断（P0-1）：批量编码后五递质齐顶 → 一条坏消息和十条一样。
                # 调用方（eval/daily）据此判断"这次读数还有分辨力吗"。
                "saturated": any(v >= 0.999 for v in levels.values()),
                "age_min": round(age_min, 1),
                "phase": self._cort_phase(levels.get("CORT", 0.0), age_min, st),
                "stress_terms": st.get("stress_terms") or [],
                "released_at": st.get("at")}

    def _mod_write(self, levels: dict, extra: dict | None = None) -> None:
        st = self._mod_raw()
        cur = st.get("levels", {})
        cur.update({k: round(max(0.0, min(1.0, v)), 3) for k, v in levels.items()})
        # 附带信息（如应激特征词）**合并保留**——否则一次普通释放
        # 会把上一次 CORT 的触发痕迹抹掉，形成模式的检索偏置就失效了。
        merged = {k: v for k, v in st.items() if k not in ("levels", "at")}
        merged.update(extra or {})
        self.kv_set("modulators.state", json.dumps(
            {"levels": cur, "at": now(), **merged}, ensure_ascii=False))

    def mod_decay_write(self) -> dict:
        """把"读时半衰"的值写回存储（2026-11-26 饱和修复）。

        mod_state() 按 hl_min 算衰减但只算不写：raw levels 被一夜评价顶到
        0.99 后，占用率门控永远满仓——新释放全被 (1-cur)^1.2 压没，
        第 1 条和第 100 条读数一样（没有强度分辨）。写回后门控重新有牙。
        各递质半衰期在 MODULATORS[...]["hl_min"]，生理参数不动。
        """
        decayed = self.mod_state()["levels"]
        self._mod_write(decayed)
        self._journal("mod_decay", "kv", None, after={"levels": decayed})
        return decayed

    def mod_release(self, name: str, amount: float, reason: str = "",
                    extra: dict | None = None) -> float:
        """释放 = 只作用于**未被占用的受体**（occupancy gating，P0-1）。

        旧实现 `cur + amount` 夹到 1.0：批量 6 条情绪材料后五递质齐顶，
        第 1 条和第 6 条读数完全一样（没有强度分辨）。

        正向：effective = amount × (1 − cur)^1.2。从 0 起首条不打折
        （threat 的 CORT 0.7 → 0.7，仍过 v12 的 0.5 形成模式门槛），
        之后按剩余受体递减（0.7 → 0.87 → 0.93 …），渐近 1 而永不触顶。
        指数 1.2 是 Hill 系数（受体不是独立位点：已占用越多，剩余位点的
        可及性下降越快）。纯一次方在 6 条 0.7 后到 0.9994——按 3 位小数
        取整后**恰好等于 0.999**，saturated 仍会误判为顶格，等于没修。
        负向：不占用受体，保持线性（homeostasis 的 CORT −0.06、
        replay 的 ACh −0.30 都靠它回落；按占用率打折会让低压失效）。
        """
        st = self._mod_raw()
        cur = float(st.get("levels", {}).get(name, 0.0))
        # 同拍习惯化（2026-11-26）：**同一递质**在 2 秒内的重复正释放按
        # MERGE_DECAY 逐次打折——重复刺激生理上会习惯化。
        # 一夜 459 个"亏了"把 NE 顶死的根因就是没有这一层。
        #
        # 为什么是"打折"不是"清零"（v90 的教训）：清零让"1 条"和"6 条"
        # 完全一样（都是 0.7），强度分辨信息被彻底抹掉——那正是 P0-1 要
        # 修的病，用清零去修等于换了个姿势复发。打折后 1 条 0.7、6 条
        # ≈0.88，既远不到顶格（<0.999），又能区分强度。
        #
        # 时间戳必须**按递质分开**。旧实现用一个全局 last_pos_at：
        # achievement 先释放 DA（0.5）后，同一拍内 threat 的 CORT 0.7
        # 被当成"重复刺激"整个吞掉（v15 的 "threat 触发 CORT" 失败、
        # v16 的 RPE→DA 失败、v12 的形成模式失败都是这一条造成的）。
        # 生理上习惯化是**受体级**的，不是全脑级的。
        extra_out = dict(extra or {})
        decay = 1.0
        if amount > 0:
            ts = time.time()
            marks = dict(st.get("pos_marks") or {})
            last = float(marks.get(name) or 0.0)
            if ts - last < 2.0:
                merged = int(st.get("merged") or 0) + 1
                decay = MERGE_DECAY ** merged
                # 习惯化只削**量**，不削**标记**（extra）。
                # 应激特征词 stress_terms 就挂在这条 extra 上：threat 的
                # 组合释放先给 NE 0.3，紧接着 arousal 那次 NE 0.1 带着
                # stress_terms——若把 extra 一起丢掉，形成模式的检索偏置
                # 就永远拿不到词（terms=[]，v12 检索抑制失败）。
                extra_out["merged"] = merged
                self._journal("mod_merged", "kv", name,
                              after={"merged": merged, "decay": round(decay, 3),
                                     "since": round(ts - last, 3),
                                     "kept": sorted(k for k in extra_out
                                                    if k != "merged")})
            else:
                marks[name] = ts
                extra_out["merged"] = 0
            extra_out["pos_marks"] = marks
        effective = amount * (1.0 - cur) ** 1.2 * decay if amount >= 0 else amount
        new = max(0.0, min(1.0, cur + effective))
        self._mod_write({name: new}, extra_out)
        self._tonus_bump(name, effective)
        self._journal("modulator", "kv", name,
                      after={"amount": amount, "effective": round(effective, 4),
                             "decay": round(decay, 3),
                             "level": round(new, 3), "reason": reason[:60]})
        return new

    # ---------- CORT 双模式（P2） ----------
    def _cort_phase(self, cort: float, age_min: float, st: dict) -> str:
        """Diamond 2007：形成模式（30 分钟）→ 存储模式（数小时）→ 基线。"""
        if cort < 0.5:
            return "baseline"
        rel = _dt(st.get("at")) if st.get("at") else None
        if not rel:
            return "baseline"
        since = age_min
        if since <= FORMATION_MIN:
            return "formation"
        if since <= STORAGE_HOURS * 60:
            return "storage"
        return "baseline"

    def cort_phase(self) -> dict:
        st = self.mod_state()
        return {"phase": st["phase"], "level": st["levels"]["CORT"],
                "terms": st["stress_terms"], "age_min": st["age_min"]}

    # ---------- 检索偏置（形成模式） ----------
    def _cort_bias(self, rid: str, body_hint: str | None = None) -> float:
        """形成模式的检索偏置：应激相关 ×1.3，无关 ×0.6，基线 1.0。

        "应激相关" = 条目正文包含触发事件的特征词（词面判定——
        需要语义相关就得调模型，这里刻意保持零模型）。
        """
        ph = self.cort_phase()
        if ph["phase"] != "formation" or not ph["terms"]:
            return 1.0
        body = body_hint or ""
        if not body:
            row = self.db.execute("SELECT body FROM raw WHERE id=?", (rid,)).fetchone()
            body = row["body"] if row else ""
        related = any(t in (body or "") for t in ph["terms"])
        return FORM_REL_BOOST if related else FORM_UNREL_SUP

    # ---------- 其他调质的参数覆盖 ----------
    def decay_multiplier(self) -> float:
        """5-HT：平静期衰减加速（该放下了）。1.0 = 无调制。"""
        lv = self.mod_state()["levels"]["5HT"]
        return round(1.0 + 0.8 * lv, 3)

    def replay_rate_mod(self, rate: float) -> float:
        """ACh 低 → SWR 重放更强（Hasselmo：ACh 低允许反馈回放）。
        基线（ACh=0）恒为 1.0——调制只在该有信号时起作用。"""
        ach = self.mod_state()["levels"]["ACh"]
        return round(rate * max(0.5, 1.0 - 0.5 * ach), 3)

    def encode_floor_mod(self) -> float:
        """DA/NE 高 → 编码地板抬升（刚激活过 + 意外 = 三因子可塑性）。
        基线（全 0）恒为 1.0。"""
        lv = self.mod_state()["levels"]
        return round(1.0 + 0.15 * lv["DA"] + 0.15 * lv["NE"], 3)

    def encode_strength_mod(self) -> float:
        """存储模式：新编码受损（Diamond）。"""
        ph = self.cort_phase()
        return STOR_ENC_SUP if ph["phase"] == "storage" else 1.0

    # ---------- 触发入口 ----------
    def mod_on_encode(self, body: str, surprise: float, novelty: bool) -> None:
        """encode 时分泌：ACh（编码期）+ appraisal 分类决定调质组合。"""
        self.mod_release("ACh", RELEASE["encode"][1], reason="encode")
        if novelty:
            self.mod_release("NE", RELEASE["gate_novel"][1], reason="novel")
            # Schultz 1997 (Science 275:1593) × Sutton 1988（图灵奖 2024）：
            # DA 是**预测误差**信号，不是"发生了新事"的开关——gate 的 surprise
            # 就是 RPE 代理，分泌量应随误差成比例（意外→爆发；有点新→少量）。
            self.mod_release("DA", round(min(0.5, 0.10 + 0.25 * surprise), 3),
                             reason="rpe")
        # 2026-12-17 空器官：无文本情绪词表 → 文本不产生评价类别（恒 neutral）
        cat = NEUTRAL_APPRAISAL
        # 离散情绪（第 4 批）：把这次评价交给 emotion 派生可命名的标签。
        # 只读不写回调制——它影响的是"怎么说/倾向什么"，不是递质本身。
        try:
            from . import emotion as _emotion
            # 2026-11-27（A1）：这里原来写的是 `_emotion.note(k, …)`，但本方法
            # 没有 k 参数（只有 self）——NameError 被下面的 except 吞掉，
            # 离散情绪标注在生产路径上从未执行。self 就是 kernel。
            _emotion.note(self, body, cat)
        except Exception as e:                             # noqa: BLE001
            # 不再静默：器官级失败要留痕（约 366 处吞异常的教训）
            try:
                self._journal("organ_error", "kv", None,
                              after={"organ": "emotion.note",
                                     "err": f"{type(e).__name__}: {e}"[:120]})
            except Exception:
                pass
        combo = APPRAISAL_COMBO.get(cat)
        if combo:
            for name, amt in combo.items():
                self.mod_release(name, amt, reason=f"appraisal:{cat}")
        if surprise > 0.5:
            # 无文本词表：高惊奇（数值）直接抬 NE
            self.mod_release("NE", 0.15, reason="surprise")
        # D3 收尾（Phase B；评测 E 的发现："词表认得、mood 不动"）：
        # 评价的**价**写进 valence——loss/threat 下沉、achievement 上浮。
        # 小幅、journal 留痕（mood-why 可归因到评价类别，念出的是中文短语）。
        # 长文（>300 字）不在内——那条护栏是刻意防协议文档误触发，
        # 长材料的情绪走 emotion_loop 的 absorb 路径（外部材料改写）。
        dv = {"loss": -0.12, "threat": -0.08, "achievement": 0.10,
              "cost": -0.04}.get(cat, 0.0)
        # D-9（2026-11-26）：want 轴的**生产端**——评价也给"渴"一个增量，与 dv
        # 同一次调用写入（之前 dw 零调用方，want 恒 0）。幅度小于 dv，且
        # _mood_update 的正向饱和会让它随 w0 打折。
        dw = {"achievement": 0.15, "loss": -0.10, "threat": 0.05,
              "cost": -0.03, "challenge": 0.08}.get(cat, 0.0)
        if dv or dw:                                      # cat=neutral → 恒 0（不更新）
            self._mood_update(dv=dv, dw=dw, reason=cat)

    def mod_on_judge(self, stance: str) -> None:
        if stance == "agree":
            self.mod_release("DA", RELEASE["judge_agree"][1], reason="judge_agree")

    def mod_on_replay(self) -> None:
        """重放结束：ACh 回落（SWR 期），5-HT 微升（平静巩固）。"""
        self.mod_release("ACh", RELEASE["replay_done"][1], reason="replay")
        self.mod_release("5HT", RELEASE["calm_tick"][1], reason="replay_calm")
