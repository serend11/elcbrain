"""
情态 —— 一个会改变行为的内部状态，不是一个仪表盘。

设计前提（用户明确过）：情态是**为了让行为更像人**，不是为了让用户相信它有感觉。
所以它必须落在可观察的三处，否则就是没人读的变量：

  1. 检索偏好：情绪一致性回忆（心情差时更容易想起同类的事）
  2. 编码强度：唤醒度抬高写入时的权重（杏仁核调制）
  3. 遗忘速度：负性消退更快（fading affect bias，健康人的偏向）

外加一条稳态：心情差到一定程度会切到"自我修复"——优先想起温和的事，
而不是继续反刍。没有这一条，系统就是个抑郁放大器。

不做什么：
  · 不声称它"感到"。这是控制状态，和 heat 一样是隐喻。
  · 不做可视化仪表盘。状态隐藏，表达可读。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from .util import _dt, clamp as _clamp, now

# 基线略偏正：人的静息情绪不是零，是轻微的正向偏移（positivity offset）。
BASELINE = 0.05
# 可成长层（P1④，2026-12-07）：BASELINE 只是**出厂静息点**。长期经历会把它
# 挪动——日子过得顺，静息点微微上抬；长期受挫，微微下沉。挪动受两个约束：
# 步长极小（一次结果改不了性情）、钳在 [BASE_LO, BASE_HI]（抑郁放大器与
# 盲目乐观两头都堵死），且每次学习都朝出厂值缓慢回归（没有新经历就会回到
# 自己本来的样子，而不是被某段坏日子永久改写）。
BASE_KEY = "affect.baseline"
BASE_LR = 0.004
BASE_LO, BASE_HI = -0.15, 0.20
# 三个半衰期：唤醒最快，负性情绪比正性消退快（FAB）。
HL_AROUSAL = 6.0
HL_POS = 30.0
HL_NEG = 18.0
# v80 批 1（Robinson & Berridge 激励显著性）：want 是第三根轴，不是 valence 的
# 别名——6-OHDA 耗尽 DA 的大鼠 liking 完好、wanting 崩溃：两套底物两套时间常数。
# want 比唤醒慢（6h）、比 DA 释放快（45min）：线索触发的"渴"，2h 内自然冷却。
HL_WANT = 2.0
WANT_CAP = 0.6   # 敏化封顶：有界棘轮。无界 = 成瘾模型（辩论轮 aiarch 坚持的边界）
# 低于这个值切"修复模式"：不再往伤口上找，转去找温和的。
REPAIR_AT = -0.30

_STANCE_V = {"agree": 1.0, "pin": 0.6, "disagree": -1.0, "unsure": -0.2}



class AffectMixin:
    def baseline(self) -> float:
        """当前静息点（学到的）。没有经历 → 出厂值 BASELINE。"""
        try:
            v = float(self.kv_get(BASE_KEY) or BASELINE)
        except (TypeError, ValueError):
            v = BASELINE
        return round(_clamp(v, BASE_LO, BASE_HI), 4)

    def learn_baseline(self, ok: bool, reason: str = "") -> dict:
        """一次结果 → 静息点微调（P1④）。

        成功把静息点往上推一点、失败往下压一点，同时**朝出厂值回归**
        ——回归项保证一段坏日子不会永久改写性情。步长 BASE_LR 很小，
        且钳在 [BASE_LO, BASE_HI]。
        """
        b = self.baseline()
        drift = (1.0 if ok else -1.0) * BASE_LR
        pull = (BASELINE - b) * 0.05            # 无新经历就慢慢回到出厂值
        nb = round(_clamp(b + drift + pull, BASE_LO, BASE_HI), 4)
        try:
            self.kv_set(BASE_KEY, f"{nb}")
            self._journal("affect_baseline", "kv", None,
                          after={"from": b, "to": nb, "ok": bool(ok),
                                 "why": str(reason or "")[:60]})
        except Exception:                                       # noqa: BLE001
            pass
        return {"from": b, "to": nb}

    def mood(self) -> dict:
        """当前情态（已按流逝时间衰减，但不写库）。"""
        raw = self.kv_get("affect.state")
        try:
            st = json.loads(raw) if raw else {}
        except ValueError:
            st = {}
        base = self.baseline()
        v = float(st.get("valence", base))
        a = float(st.get("arousal", 0.0))
        w = float(st.get("want", 0.0))
        at = _dt(st.get("at"))

        if at:
            age_h = (datetime.now(timezone.utc) - at).total_seconds() / 3600.0
            if age_h > 0:
                hl_v = HL_NEG if v < base else HL_POS
                v = base + (v - base) * (0.5 ** (age_h / hl_v))
                a = a * (0.5 ** (age_h / HL_AROUSAL))
                w = w * (0.5 ** (age_h / HL_WANT))
        return {"valence": round(v, 4), "arousal": round(a, 4),
                "want": round(w, 4), "baseline": base,
                "repair": v <= REPAIR_AT, "at": st.get("at")}

    def decay_write(self) -> dict:
        """把"读时衰减"的值写回存储（2026-11-26 死锁修复）。

        mood() 按半衰期（HL_NEG=18h 等）算衰减但只算不写——存储态永远停在
        事件叠加值（实测 -0.9975 贴死一整夜），新事件还在旧值上叠加。
        写回后存储=感知，半衰期才真正生效。纯生理回归，无策略。
        """
        m = self.mood()
        t = now()
        st = {"valence": m["valence"], "arousal": m["arousal"],
              "want": m["want"], "at": t}
        self.kv_set("affect.state", json.dumps(st, ensure_ascii=False))
        self._journal("affect_decay", "kv", None,
                      after={"valence": m["valence"], "arousal": m["arousal"]})
        return st

    def _mood_update(self, dv: float = 0.0, da: float = 0.0, reason: str = "",
                     dw: float = 0.0):
        st = self.mood()
        v0, a0, w0 = st["valence"], st["arousal"], st.get("want", 0.0)
        # 饱和：越贴边增量越小（保留 5% 地板），回拉方向不打折——纯加法会贴死 ±1。
        # 同一条也修了 encode 的 da=0.05*surprise 连续累加 20 次贴到 1.0 的问题（B-2）。
        if dv * v0 > 0:
            dv *= max(0.05, 1.0 - abs(v0))
        if da > 0 and a0 > 0:
            da *= max(0.05, 1.0 - a0)
        if dw > 0 and w0 > 0:
            dw *= max(0.05, 1.0 - w0)
        v = _clamp(v0 + dv, -1.0, 1.0)
        a = _clamp(a0 + da, 0.0, 1.0)
        w = _clamp(w0 + dw, 0.0, 1.0)
        t = now()
        self.kv_set("affect.state", json.dumps(
            {"valence": v, "arousal": a, "want": w, "at": t}, ensure_ascii=False))
        self._journal("affect", "kv", None,
                      after={"valence": round(v, 3), "arousal": round(a, 3),
                             "want": round(w, 3),
                             "d": [round(dv, 3), round(da, 3)],
                             "dw": round(dw, 3), "why": reason})

    def _entry_valence(self) -> dict[str, float]:
        """每条记忆的"情绪价"，来自你写下的判断。

        这是 judge 的第二个用途：它不只记录立场，还给记忆染色。
        没有判断的条目是中性的（0），不猜。
        """
        return {r["raw_id"]: _STANCE_V.get(r["stance"], 0.0)
                for r in self.db.execute(
                    "SELECT raw_id, stance FROM judge WHERE valid_until IS NULL")}
