"""daynight —— 昼夜（墙钟）兼容观察层（V5 2026-12-17）。

睡眠的**判据**已转为事件驱动（`kernel_homeo.should_sleep`：快权重饱和 / 高惊奇缓冲 /
空闲且过冷却，OR 逻辑；resident.beat 已接，判据成立即切 night）。这里的 23:00–07:00
墙钟相位只作**兼容观察层**（展示/调度兼容），不再是睡眠的判据。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

NIGHT_START = 23
NIGHT_END = 7
CYCLE_MIN = 120       # 夜内周期：2 小时
SWS_MIN = 90          # 前 90 分钟 SWS，后 30 分钟 REM → 3:1
TZ = timezone(timedelta(hours=8))   # 他的作息按北京时间（用户定）


def bounds(k=None) -> tuple[int, int]:
    """夜窗 (start, end)。kv 可覆盖；start==end 视为没有夜窗。"""
    s, e = NIGHT_START, NIGHT_END
    if k is not None:
        try:
            s = int(k.kv_get("sleep.night_start") or s)
        except (TypeError, ValueError):
            pass
        try:
            e = int(k.kv_get("sleep.night_end") or e)
        except (TypeError, ValueError):
            pass
    return int(s) % 24, int(e) % 24


def _loc(dt: datetime) -> datetime:
    # 无时区视为北京时间；带时区换算到北京时间。测试不随机器时区漂移。
    return dt.replace(tzinfo=TZ) if dt.tzinfo is None else dt.astimezone(TZ)


def is_night(dt: datetime | None = None, k=None) -> bool:
    dt = dt or datetime.now(TZ)
    h = _loc(dt).hour
    s, e = bounds(k)
    if s == e:
        return False
    if s < e:
        return s <= h < e
    return h >= s or h < e


def clock_phase(dt: datetime | None = None, k=None) -> str:
    """墙钟观察相位。夜内按 2h 周期：前 90min SWS、后 30min REM。"""
    dt = dt or datetime.now(TZ)
    if not is_night(dt, k):
        return "awake"
    loc = _loc(dt)
    s, _e = bounds(k)
    elapsed = ((loc.hour - s) % 24) * 60 + loc.minute
    return "sws" if (elapsed % CYCLE_MIN) < SWS_MIN else "rem"
