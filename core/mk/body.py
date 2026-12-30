"""
身体状态合成（阶段 23）—— budget/mood/arousal 三座孤岛合成一个身体向量。

缺口：fatigue 只是 plan_depth 的一个参数，全系统**没有生产者**——
idle.think 默认 0.0，voice/divergent/retrieval 各自读 k.mood()。
G4（身体→认知）有接口、没身体。

模型（借算法不引包；Borbély 1982 / Daan 1984 双过程模型）：
  Process S  睡眠压力：醒着 S(t) = S_max − (S_max−S0)·exp(−t/τ_w)，τ_w=18.2h；
             睡着 S(t) = S_min + (S−S_min)·exp(−t/τ_s)，τ_s=4.2h。
             恢复比积累快 4 倍——睡一觉能清掉一天的账（工程版取 16h/8h 一天）。
  Process C  昼夜节律：余弦，警觉谷底 ~5 点、峰 ~17 点（T=24h 整，已是
             跟墙钟同步的简化；自由运转 24.2h 属于没有授时的场景，不需要）。
  开源参考：twoprocessmodel（PyPI, MIT）/ yasa#80 的 R→Python 版 /
  SleepArchitect 都带 numpy/scipy；我们只要两个 exp 一个 cos，math 标准库够。

状态只存 kv（body.state = {S, at}），与 affect.mood() 同款做法：
读时按流逝时间现算、不写库。没有 kv = 刚睡醒基线 0.18（不猜数据）。

消费方（G4 真正接通的两条，其余保持各读 mood 不动）：
  idle.think        fatigue 不再默认 0.0，从身体读入（策略臂接管深度时除外）
  voice.initiative  累了不再"想东想西"（张力闲聊层被压）；但到期的事照说
                    （答应过的事不因困而闭嘴）；警觉（arousal≥0.7）豁免。
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone

from . import daynight as _daynight
from .util import _dt, clamp as _clamp, now

TAU_W = 18.2     # 清醒期时间常数（小时）——Daan 1984 的工程值
TAU_S = 4.2      # 睡眠期时间常数：恢复约快 4 倍
S_MAX = 1.0
S_MIN = 0.18     # 醒来时的基线（16h/8h 一天的工程稳态）
TIRED_AT = 0.6   # 主动开口的"困线"：醒 13 小时左右到达
ALERT_EXEMPT = 0.7  # arousal 豁免线（与 consolidation 的 NE 保护同一族）

# 睡/醒判据（2026-12-06）：睡眠是生理事实，不是时间表、不是开关。
# 线上事故：body.rest() 全系统零调用者 → 他从不睡觉，睡压单调顶到 1.0；
# 而 goal._night 用「circadian<0.25 或 fatigue>=0.8」独立判定，与 resident
# 的墙钟相位打架（phase=day 但 tick=night），意识流整夜卡在 digest。
# 现在只有一处判据：睡压过线 + （到了夜里，或白天也扛不住了）→ 睡着；
# 睡到睡压放电回基线以下才醒。迟滞是必须的，否则阈值附近每拍翻转。
SLEEP_AT = 0.65      # 入睡线：醒 15.5 小时左右（自然落在夜里）
WAKE_AT = 0.27       # 醒来线：τ_s=4.2h 放电到这条线约 7 小时
NAP_AT = 0.85        # 白天也扛不住的线：连续醒着 ~32 小时直接睡
SLEEPING_KEY = "body.sleeping"   # 状态标记（不是开关：由判据写，不供人拨）



def _hours_between(a, b) -> float:
    return max(0.0, (b - a).total_seconds() / 3600.0)


def _awake_curve(s0: float, hours: float) -> float:
    return _clamp(S_MAX - (S_MAX - s0) * math.exp(-hours / TAU_W), 0.0, 1.0)


def _sleep_curve(s0: float, hours: float, quality: float) -> float:
    # quality<1 = 浅睡：同样时长清得更慢（τ_s 变相拉长）
    return _clamp(S_MIN + (s0 - S_MIN) * math.exp(-hours * quality / TAU_S),
                  0.0, 1.0)


def _circadian(at_iso: str | None, nadir: int = 5) -> float:
    """Process C：本地钟点的警觉余弦，谷底在 nadir 点（默认 5 点）。"""
    dt = _dt(at_iso) if at_iso else datetime.now(timezone.utc)
    h = dt.astimezone().hour
    return round(0.5 - 0.5 * math.cos(2 * math.pi * (h - nadir) / 24), 3)


def nadir_hour(k) -> int:
    """用户的作息谷底：从最近 30 天 encode 时刻分布估（≥10 条才估，否则默认 5 点）。

    进食的隐喻 = 写记忆（shell："我最近没喂它"）。人的警觉谷底在自己
    睡觉的钟点附近；没有睡眠数据，最不撒谎的估计是"活跃峰的对面"
    （循环均值 +12h）。夜猫子凌晨 1 点写日记 → 谷底 ≈ 下午 1 点，
    而不是标准 5 点。

    2026-11-30 性能修复：谷底是慢变量，缓存 6 小时。此前每次 encode 都
    扫最近 500 条 raw，库越大编码越慢（实测 5.5ms/条，C1 预算 5ms）。
    """
    try:
        c = json.loads(k.kv_get("body.nadir.cache") or "null")
        if c and c.get("at") and c.get("hour") is not None:
            age_h = (_dt(now()) - _dt(c["at"])).total_seconds() / 3600.0
            if 0 <= age_h < 6:
                return int(c["hour"])
    except Exception:
        pass
    from datetime import timedelta
    cutoff = (_dt(now()) - timedelta(days=30)).isoformat(timespec="seconds")
    sy = cx = 0.0
    n = 0
    for (c,) in k.db.execute(
            "SELECT captured_at FROM raw WHERE deleted_at IS NULL AND captured_at >= ? "
            "LIMIT 500", (cutoff,)):
        dt = _dt(c)
        if not dt:
            continue
        loc = dt.astimezone()
        ang = math.radians((loc.hour + loc.minute / 60.0) * 15.0)
        sy += math.sin(ang)
        cx += math.cos(ang)
        n += 1
    if n < 10 or (sy == 0 and cx == 0):
        return 5
    peak = (math.degrees(math.atan2(sy, cx)) / 15.0) % 24
    hour = int(round((peak + 12) % 24)) % 24
    try:
        k.kv_set("body.nadir.cache", json.dumps(
            {"at": now(), "hour": hour, "n": n}))
    except Exception:
        pass
    return hour


def _feed(k, at_iso: str | None) -> tuple[int, float]:
    """进食信号：今天喂了几条、距上次喂食几小时（encode = 喂记忆）。"""
    dt = _dt(at_iso) if at_iso else datetime.now(timezone.utc)
    day = dt.astimezone().date().isoformat()
    rows = [r[0] for r in k.db.execute(
        "SELECT captured_at FROM raw WHERE deleted_at IS NULL "
        "ORDER BY captured_at DESC LIMIT 200")]
    if not rows:
        return 0, -1.0
    fed = sum(1 for c in rows
              if (d := _dt(c)) and d.astimezone().date().isoformat() == day)
    age = _hours_between(_dt(rows[0]), dt)
    return fed, round(age, 2)


def _fatigue(k, at: str | None = None) -> tuple[float, str]:
    """未舍入的睡压与来源（state/advance 共用）。

    为什么必须留全精度：advance() 每拍写回睡压，单拍放电量只有约 5e-4。
    若拿展示层 round(s,3) 的值去算下一拍，5e-4 会被 1e-3 的精度直接抹掉，
    睡压就再也降不到醒来线以下——线上实测：从 15:00 起 S 卡在 0.306 整整
    9.5 小时醒不过来，goal.tick 每拍只返回 night/digest，意识流完全停摆。
    舍入只属于展示层（state），累积必须走这里。
    """
    raw = k.kv_get("body.state")
    m_at = at or now()
    try:
        st = json.loads(raw) if raw else None
    except ValueError:
        st = None
    if st and st.get("at"):
        s0 = _clamp(float(st.get("S", S_MIN)), 0.0, 1.0)
        age = _hours_between(_dt(st["at"]), _dt(m_at))
        if _sleep_mark(k):
            # 睡着：按 τ_s 放电（rest 同一条曲线），醒来才重新累积
            return _sleep_curve(s0, age, 1.0), "body.sleep"
        return _awake_curve(s0, age), "body.state"
    return S_MIN, "baseline"          # 没有记录 = 刚睡醒，不猜


def state(k, at: str | None = None) -> dict:
    """合成的身体向量（读时现算，不写库）。

    fatigue    Process S 睡眠压力 0..1
    circadian  Process C 昼夜警觉 0..1（谷底相位按用户作息个性化）
    alertness  合成警觉 = (1−S)×(0.5+0.5C)——困且到了谷底就最差
    fed_today / hours_since_feed  进食信号（encode = 喂记忆，shell 同款隐喻）
    valence/arousal/repair        透传 affect.mood()（情绪不在这里重算）
    """
    m_at = at or now()
    s, src = _fatigue(k, m_at)
    m = k.mood()
    fed, since_feed = _feed(k, m_at)
    c = _circadian(at, nadir=nadir_hour(k))
    return {"fatigue": round(s, 3), "circadian": c,
            "alertness": round((1.0 - s) * (0.5 + 0.5 * c), 3),
            "fed_today": fed, "hours_since_feed": since_feed,
            "valence": m["valence"], "arousal": m["arousal"],
            "repair": m["repair"], "source": src}


def tired(k) -> bool:
    """该不该压住"想东想西"：睡眠压力过线，且没有急事带来的警觉。"""
    b = state(k)
    return b["fatigue"] >= TIRED_AT and b["arousal"] < ALERT_EXEMPT


def quiet_hours(k) -> bool:
    """深夜谷底时段（circadian ≤0.15）：不是困，是"这个钟点不该聊闲天"。

    作息信号接行为的落点：半夜不该被它找着聊张力。急事（arousal）豁免同 tired。
    """
    b = state(k)
    return b["circadian"] <= 0.15 and b["arousal"] < ALERT_EXEMPT


def _sleep_mark(k) -> dict | None:
    """睡着标记：{"since": 入睡时刻, "S0": 入睡时睡压, "kind": night|nap}。

    只由判据写（advance），不供人拨——它不是开关，是"他现在确实在睡"这一
    生理事实的记录。读失败一律当醒着（不猜）。
    """
    raw = k.kv_get(SLEEPING_KEY)
    if not raw:
        return None
    try:
        m = json.loads(raw)
    except ValueError:
        return None
    return m if isinstance(m, dict) and m.get("since") else None


def asleep(k) -> bool:
    """他此刻是不是睡着——全系统唯一的睡/醒判据。

    睡眠是生理事实，不是时间表：睡压过线 +（到了夜里，或白天也扛不住了）
    才入睡；睡到睡压放电回基线以下才醒。goal 的夜相、resident 的拍分支都
    认这一个函数，不许再各自看墙钟或各自看 circadian——线上就是两套判据
    打架，白天判 day、tick 判 night，意识流卡死在 digest。
    """
    m = _sleep_mark(k)
    if not m:
        return False
    # 标记在但已经放电到醒线以下 = 该醒了（下个 advance 会清标记）
    return state(k)["fatigue"] > WAKE_AT


def advance(k, at: str | None = None) -> dict:
    """每拍把睡眠压力写回（A3），并在这里执行**唯一的**睡/醒判据。

    以前 body.state 只有 rest() 会写，常驻循环从不调用 → fatigue 恒为基线
    0.18、tired() 永真、夜晚只是墙钟；接上 advance 之后又矫枉过正——只累积
    不放电，睡压单调顶到 1.0，夜里也永远睡不着（线上 body_rest 0 行）。
    现在：醒着按清醒曲线累积，睡着按 τ_s 放电；入睡/醒来各写一条账。
    """
    t = at or now()
    m = _sleep_mark(k)
    s, _src = _fatigue(k, at=t)          # 全精度：写回要用未舍入值（见 _fatigue 注释）
    sleeping = bool(m)
    if m:
        if s <= WAKE_AT:                      # 睡够了：清标记，落一条休息账
            hours = _hours_between(_dt(m["since"]), _dt(t))
            k.kv_set(SLEEPING_KEY, "")
            sleeping = False
            try:
                k._journal("body_rest", "kv", None,
                           after={"before": m.get("S0"), "after": round(s, 3),
                                  "hours": round(hours, 2), "quality": 1.0,
                                  "kind": m.get("kind")})
            except Exception:                 # noqa: BLE001
                pass
    else:
        night = _daynight.is_night(_dt(t), k)
        line = SLEEP_AT if night else NAP_AT
        if s >= line:                         # 扛不住了：入睡
            k.kv_set(SLEEPING_KEY, json.dumps(
                {"since": t, "S0": round(s, 4),
                 "kind": "night" if night else "nap"}, ensure_ascii=False))
            sleeping = True
            try:
                k._journal("body_sleep", "kv", None,
                           after={"S": round(s, 3),
                                  "kind": "night" if night else "nap"})
            except Exception:                 # noqa: BLE001
                pass
    # 6 位小数：单拍放电约 5e-4，4 位小数会被逐步舍入卡死（线上睡死的直接原因）
    k.kv_set("body.state", json.dumps({"S": round(s, 6), "at": t},
                                      ensure_ascii=False))
    return {"fatigue": round(s, 3), "at": t, "sleeping": sleeping}


def rest(k, hours: float = 8.0, quality: float = 1.0, at: str | None = None) -> dict:
    """睡一觉（或小憩）：Process S 按 τ_s 放电，写回 kv，进 journal 可反查。

    quality∈0..1：睡眠质量（浅睡 = 放电更慢）。hours=0 或 quality=0 不算休息。
    """
    hours = max(0.0, float(hours))
    quality = _clamp(float(quality), 0.0, 1.0)
    if hours <= 0 or quality <= 0:
        return {"skipped": "hours/quality 必须大于 0 才算休息"}
    before = state(k)["fatigue"]
    after = _sleep_curve(before, hours, quality)
    t = now()
    k.kv_set("body.state", json.dumps({"S": round(after, 4), "at": t},
                                      ensure_ascii=False))
    k._journal("body_rest", "kv", None,
               after={"before": round(before, 3), "after": round(after, 3),
                      "hours": hours, "quality": quality})
    return {"before": round(before, 3), "after": round(after, 3),
            "hours": hours, "quality": quality}
