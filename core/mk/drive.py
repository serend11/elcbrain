"""内生驱力（批 3）——"drive 造钱、want 存钱、gain 花钱"（研讨收敛版终局公式）。

三个分量，全部查表现算（lp 走 24h 缓存——exam.report 每次调用都会覆盖
exam.last，直接调会让第二次 lp 恒 0，副作用必须节流）：
  lp        压缩进展（Schmidhuber 1990/2010）——"哪个域正在进步"（时间维度，选域）
  info_gap  信息缺口（Loewenstein 1994 / Kang 2009）——未结预测处于缺口峰值区
            （4c(1-c)≥0.3，即 conf∈[0.09,0.91]）的占比
  bored_gap 空虚放大器（Eastwood 2012：无聊是驱动不是空）
身体乘子（辩论轮 neuro 的批评：drive 不接内感受 = 无身体的日程表）：
  drive = drive_raw × (0.5+0.5·arousal) × (1−0.6·fatigue)
防线：noisy-TV（Schmidhuber 教训）——同域 lp 连续 3 次为负 → gain ×0.5：
误差不降是能力问题不是好奇问题，换域。
开关 drive.on=1（默认关，不改老行为）。
"""
from __future__ import annotations

import json

from .util import _dt, now

_LP_TTL_H = 24.0     # lp 缓存时长（小时）


def _lp_by_domain(k) -> dict[str, float]:
    """per-domain lp，带 24h 缓存。

    生产防死锁（2026-12-12 实测）：4,460+ 条大库上 `exam.report(k)` 跑 30 路 BGE 召回
    需 5+ 分钟，若在 `resident` 主循环同步执行，24h 缓存过期后会被 5 分钟看门狗反复
    击杀形成死循环。对磁盘大库（`raw > 1000`）改走异步后台刷新 + 返回旧缓存，
    小库与内存单测保持同步行为不变。
    """
    import os as _os
    import subprocess as _sp
    import sys as _sys

    stale_lps: dict[str, float] = {}
    cached = k.kv_get("drive.lp")
    if cached:
        try:
            st = json.loads(cached)
            stale_lps = {d: float(v) for d, v in (st.get("lps") or {}).items()}
            if st.get("at"):
                age = (_dt(now()) - _dt(st["at"])).total_seconds() / 3600.0
                if age < _LP_TTL_H:
                    return stale_lps
        except (ValueError, TypeError, KeyError):
            pass

    db_path = str(getattr(k, "path", "") or "")
    use_async = False
    if db_path and db_path != ":memory:" and _os.path.exists(db_path) and _os.environ.get("MK_SYNC_EXAM") != "1":
        try:
            n_raw = int(k.db.execute("SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0])
            use_async = n_raw > 1000
        except Exception:                                  # noqa: BLE001
            use_async = False

    if use_async:
        try:
            prev = json.loads(k.kv_get("drive.lp.worker") or "{}")
            pid = int(prev.get("pid") or 0)
            if pid > 0 and prev.get("status") == "running":
                try:
                    _os.kill(pid, 0)
                    return stale_lps
                except OSError:
                    pass
        except Exception:                                  # noqa: BLE001
            pass
        core_dir = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        worker_code = (
            "import json, os, sys; "
            f"sys.path.insert(0, {core_dir!r}); "
            "from mk.kernel import MiniKernel; "
            "from mk import exam; "
            "from mk.util import now; "
            "k = MiniKernel(sys.argv[1]); "
            "try:\n"
            "  try: os.nice(10)\n"
            "  except Exception: pass\n"
            "  rep = exam.report(k)\n"
            "  lps = {d: float(r['lp']) for d, r in rep.get('domains', {}).items() if r.get('lp') is not None}\n"
            "  k.kv_set('drive.lp', json.dumps({'at': now(), 'lps': lps}))\n"
            "  k.kv_set('drive.lp.worker', json.dumps({'pid': os.getpid(), 'status': 'done', 'at': now()}))\n"
            "except Exception as e:\n"
            "  k.kv_set('drive.lp.worker', json.dumps({'pid': os.getpid(), 'status': 'error', 'at': now(), 'err': f'{type(e).__name__}: {e}'[:120]}))\n"
            "finally:\n"
            "  k.close()\n"
        )
        try:
            proc = _sp.Popen(
                [_sys.executable, "-c", worker_code, db_path],
                stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, start_new_session=True,
            )
            k.kv_set("drive.lp.worker", json.dumps(
                {"pid": int(proc.pid), "status": "running", "started_at": now()}))
        except Exception:                                  # noqa: BLE001
            pass
        return stale_lps

    from . import exam
    rep = exam.report(k)
    lps = {d: float(r["lp"]) for d, r in rep.get("domains", {}).items()
           if r.get("lp") is not None}
    k.kv_set("drive.lp", json.dumps({"at": now(), "lps": lps}))
    return lps


def noisy_tv(k, domain: str, lp: float, hour: str | None = None) -> float:
    """noisy-TV 防线：同域 lp 连续 3 次为负 → gain ×0.5。

    计数按小时粗桶去重——drive() 一个 tick 会被 agenda/expected_value 调
    多次，不去重就会重复计数。hour 参数供测试注入。"""
    key = f"drive.neg:{domain}"
    hour = hour or now()[:13]
    try:
        st = json.loads(k.kv_get(key) or "{}")
    except ValueError:
        st = {}
    n = int(st.get("n", 0))
    if lp < 0:
        if st.get("at") != hour:
            n += 1
            k.kv_set(key, json.dumps({"n": n, "at": hour}))
    else:
        if n:
            k.kv_set(key, json.dumps({"n": 0, "at": hour}))
        n = 0
    return 0.5 if n >= 3 else 1.0


def drive(k, lps: dict[str, float] | None = None) -> dict:
    """内生驱力。lps 供测试注入（绕开 exam 缓存与副作用）。"""
    from . import body, salience
    if lps is None:
        lps = _lp_by_domain(k)
    if lps:
        domain = max(lps, key=lambda d: abs(lps[d]))
        lp = abs(lps[domain])
        gate = noisy_tv(k, domain, lps[domain])
    else:
        domain, lp, gate = None, 0.0, 1.0
    rows = k.db.execute(
        "SELECT confidence FROM prediction WHERE status='open'").fetchall()
    gaps = [4.0 * float(r["confidence"] or 0.5) * (1.0 - float(r["confidence"] or 0.5))
            for r in rows]
    info_gap = (sum(1 for g in gaps if g >= 0.3) / len(gaps)) if gaps else 0.0
    bored_gap = round(1.0 - salience.boredom_discount(k), 3)   # 0..0.75
    drive_raw = 0.4 * min(1.0, lp) * gate + 0.4 * info_gap + 0.2 * bored_gap
    m = body.state(k)
    drive_v = drive_raw * (0.5 + 0.5 * m["arousal"]) * (1.0 - 0.6 * m["fatigue"])
    return {"drive": round(drive_v, 3), "focus": domain, "lp": round(lp, 3),
            "info_gap": round(info_gap, 3), "bored_gap": bored_gap,
            "gate": gate}
