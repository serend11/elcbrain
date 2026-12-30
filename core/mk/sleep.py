"""睡眠相位（SWS / REM）—— 机制，不是"必须睡"的排班。

两个口径，各管一件事：
  phase_for(dt)        墙钟观察：本地 23:00-07:00 是夜间窗口；夜内按
                       2 小时一个周期，前 90 分钟 SWS、后 30 分钟 REM（3:1）。
  night_tick(k, tick_n) 执行口径：由夜内拍号决定这一拍是 SWS 还是 REM
                       （每 4 拍里 3 拍 SWS、1 拍 REM），因此测试与补跑不受
                       "现在几点"影响。

夜间做两件不同的事（都复用既有器官，不新造机制）：
  SWS  consolidate → replay → digest → renorm → reconcile
       （慢波睡眠：重放/巩固/摘要/缩放；最后对一次账：calib 校准表 +
        surprise 报告，只读 prediction、每夜一次、不改任何行为）
  REM  recombine → abstraction，并把高唤醒条目的 temporal 边 ×0.95
       （内容不删：raw 一行不动，边只降权、不作废）

异常纪律：
  · 每个器官单独调用；函数不存在或抛异常 → 输出 `<器官>_error` 并写
    journal(op='sleep_error')，不伪造计数、不中断其它器官。
  · 相位状态存 kv('sleep.state')，可反查；同时写 maintain.phase，
    供 consolidation.replay 的采样式重放识别 REM（既有键，不新增语义）。
"""
from __future__ import annotations

import importlib
import json
from datetime import datetime

from . import daynight as _daynight
from .util import now

# 夜窗与相位节律统一由 daynight 提供（2026-11-30）：resident 与 sleep
# 不再各存一份 23:00–07:00。SWS_EVERY 只是拍号口径，不是墙钟。
SWS_EVERY = 3         # tick 口径：每 4 拍里 3 拍 SWS


def phase_for(dt: datetime | None = None, k=None) -> str:
    """返回 "sws" | "rem" | "awake"。墙钟只做观察，不决定执行。"""
    return _daynight.clock_phase(dt, k)


def _tick_phase(tick_n) -> str:
    """夜内拍号 → 相位。1..3 SWS，4 REM，5..7 SWS，8 REM……"""
    try:
        n = int(tick_n)
    except (TypeError, ValueError):
        n = 0
    return "rem" if n > 0 and n % (SWS_EVERY + 1) == 0 else "sws"


def _journal(k, op: str, after: dict) -> str | None:
    try:
        k._journal(op, "kv", None, after=after)
        return None
    except Exception as e:                              # noqa: BLE001
        return f"{type(e).__name__}: {e}"[:120]


def _note_error(k, part: str, err: str) -> str:
    je = _journal(k, "sleep_error", {"part": part, "err": err})
    return err if not je else f"{err} | journal: {je}"[:160]


def _call(k, tag: str, fn, *args, **kw):
    """调用一个既有器官：返回 (结果, 错误)。不存在也算错误，不伪装成功。"""
    if not callable(fn):
        return None, _note_error(k, tag, f"{tag}: 函数不存在")
    try:
        return fn(*args, **kw), None
    except Exception as e:                              # noqa: BLE001
        return None, _note_error(k, tag, f"{type(e).__name__}: {e}"[:120])


def _module_fn(name: str, attr: str):
    try:
        mod = importlib.import_module(f"{__package__}.{name}")
    except Exception as e:                              # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"[:120]
    return getattr(mod, attr, None), None


def _load_state(k) -> dict:
    raw = k.kv_get("sleep.state")
    try:
        st = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    return st if isinstance(st, dict) else {}


def _reconcile(k) -> dict:
    """A4 影子心跳（2026-12-03）：每夜对一次账——校准表 + 惊讶报告。

    只**读** prediction 表，写既有 kv（calib.table / surprise.report）与
    journal；不产生任何决策，不落任何行为开关（无 *.on 键）。
    整夜只跑一次：kv('sleep.reconcile.day') 记日期去重（记账标记，不是开关）；
    两件都成功才记账，失败则下一拍重试。每件 try 各自独立，失败只在
    journal 留一行 sleep_error，绝不拖垮 SWS 其余步骤。
    """
    out: dict = {}
    day = datetime.now(_daynight.TZ).date().isoformat()
    try:
        if k.kv_get("sleep.reconcile.day") == day:
            return out
    except Exception:                                   # noqa: BLE001
        pass                                            # 读不到标记 → 照跑
    ok = True
    try:
        from . import calib as _calib
        tbl = _calib.run(k)                             # 每夜一次，勿在推导里重复调用
        out["calib"] = {x: tbl.get(x) for x in ("n", "brier", "ece")}
    except Exception as e:                              # noqa: BLE001
        ok = False
        out["calib_error"] = _note_error(
            k, "calib", f"{type(e).__name__}: {e}"[:120])
    try:
        from . import surprise as _surprise
        rep = _surprise.reconcile(k) or {}
        out["surprise"] = {x: rep.get(x) for x in ("n", "brier", "ece")}
    except Exception as e:                              # noqa: BLE001
        ok = False
        out["surprise_error"] = _note_error(
            k, "surprise", f"{type(e).__name__}: {e}"[:120])
    if ok:
        try:
            k.kv_set("sleep.reconcile.day", day)
        except Exception:                               # noqa: BLE001
            pass                                        # 标记写不进去只多跑一次
    return out


def _sws_experience_replay(k, *, limit: int = 40) -> dict:
    """Phase F4' 双轨 SWS：消费 `experience.learn='1'` 高显著经历 + `surprise.consume()` 调制。

    修补最后一条断轴突：
      - 白天 `cycle._learn_gate` 写下的 `experience.learn='1'` 此前全仓 0 读者；
      - `surprise.consume(k)` 此前全仓 0 消费。
    这里读取最近高惊讶度均值 → 计算有界可塑性增益 `lr_gain ∈ [0.5, 1.8]`，
    按惊讶/奖励幅值优先抽样 `learn='1'` 经历，回放进 `curiosity` 误差曲线与
    `thought.stream` 供夜班 Stitch 压缩（零新表、零 LLM、可重建）。
    """
    surp_mean = 0.0
    surp_trend = 0.0
    try:
        from . import surprise as _surp
        sc = _surp.consume(k, 20) or {}
        surp_mean = float(sc.get("mean") or 0.0)
        surp_trend = float(sc.get("trend") or 0.0)
    except Exception:                                   # noqa: BLE001
        pass
    lr_gain = round(max(0.5, min(1.8, 1.0 + 1.5 * surp_mean)), 3)

    try:
        has_tbl = k.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='experience'"
        ).fetchone()
        if has_tbl is None:
            return {"n_replayed": 0, "surp_mean": round(surp_mean, 4),
                    "lr_gain": lr_gain, "skipped": "no_experience_table"}
        rows = k.db.execute(
            "SELECT id, world, activity, action, outcome, predicted, actual, "
            "surprise, reward, at FROM experience "
            "WHERE learn='1' ORDER BY coalesce(surprise, 0) DESC, at DESC LIMIT ?",
            (int(limit),)).fetchall()
    except Exception as e:                              # noqa: BLE001
        return {"n_replayed": 0, "surp_mean": round(surp_mean, 4),
                "lr_gain": lr_gain, "error": f"{type(e).__name__}: {e}"[:120]}

    if not rows:
        return {"n_replayed": 0, "surp_mean": round(surp_mean, 4),
                "surp_trend": round(surp_trend, 4), "lr_gain": lr_gain}

    replayed_worlds: set[str] = set()
    thought_count = 0
    try:
        from . import curiosity as _cur
    except Exception:                                   # noqa: BLE001
        _cur = None
    try:
        from . import thought as _th
    except Exception:                                   # noqa: BLE001
        _th = None

    for idx, r in enumerate(rows):
        w = str(r["world"] or r["activity"] or "life")
        act = str(r["action"] or "")
        oc = str(r["outcome"] or "")
        replayed_worlds.add(w)
        try:
            err = (abs(float(r["actual"]) - float(r["predicted"]))
                   if r["actual"] is not None and r["predicted"] is not None
                   else abs(float(r["surprise"] or 0.0)))
        except (TypeError, ValueError):
            err = 0.0
        if _cur is not None and act:
            try:
                _cur.record_error(k, f"sws:{w}", min(1.0, err))
            except Exception:                           # noqa: BLE001
                pass
        # 把前 6 条最高显著的 learn='1' 经历压入内部思维流供夜班 Stitch 压缩
        if _th is not None and idx < 6 and act:
            try:
                t_exp = _th.compose(
                    "CAUSE",
                    _th.atom("action", f"{w}:{act}"),
                    _th.atom(oc or ("win" if float(r["reward"] or 0.0) > 0 else "loss")),
                    basis=(str(r["id"]),),
                    conf=min(0.95, round(0.55 * lr_gain, 4)),
                )
                _th.push_stream(k, t_exp)
                thought_count += 1
            except Exception:                           # noqa: BLE001
                pass

    summary = {
        "n_replayed": len(rows),
        "worlds": sorted(replayed_worlds),
        "thoughts_emitted": thought_count,
        "surp_mean": round(surp_mean, 4),
        "surp_trend": round(surp_trend, 4),
        "lr_gain": lr_gain,
        "at": now(),
    }
    try:
        k.kv_set("sleep.sws_learn_replay", json.dumps(summary, ensure_ascii=False))
        _journal(k, "sws_learn_replay", summary)
    except Exception:                                   # noqa: BLE001
        pass
    return summary


def _sws(k) -> dict:
    out: dict = {}
    cons, err = _call(k, "consolidate", getattr(k, "consolidate", None))
    if err:
        out["consolidate_error"] = err
    else:
        out["consolidate"] = cons
    # digest 在 consolidate 内部完成（_build_digests）。consolidate 失败时
    # 才单独尝试摘要器官；能复用就不重复跑。
    if isinstance(cons, dict) and "digests" in cons:
        out["digest"] = {"count": cons.get("digests"),
                         "levels": cons.get("digest_levels") or {},
                         "source": "consolidate._build_digests"}
    else:
        dig, derr = _call(k, "digest", getattr(k, "_build_digests", None))
        if derr:
            out["digest_error"] = derr
        else:
            out["digest"] = {"count": sum((dig or {}).values())
                             if isinstance(dig, dict) else dig,
                             "levels": dig, "source": "_build_digests"}
    rep, rerr = _call(k, "replay", getattr(k, "replay", None), days=1)
    if rerr:
        out["replay_error"] = rerr
    else:
        out["replay"] = rep
    rn, nerr = _call(k, "renorm", getattr(k, "renorm", None))
    if nerr:
        out["renorm_error"] = nerr
    else:
        out["renorm"] = rn
    # 慢皮层（2026-11-30）：SWS 里把当天的共现/边权蒸馏成词权重。
    # 表可 DROP 重建；检索侧是否读它由 slow_cortex.on 决定。
    try:
        from . import slow_cortex as _sc
        lim = int(k.kv_get("slow_cortex.night_limit") or 2000)
        out["slow_cortex"] = _sc.distill(k, limit=lim)
    except Exception as e:                              # noqa: BLE001
        out["slow_cortex_error"] = _note_error(
            k, "slow_cortex", f"{type(e).__name__}: {e}"[:120])
    # 技能巩固（C7）：SWS 里修剪长期低胜率技能；技能库可 DROP 重建。
    try:
        from . import skill as _skill
        out["skill"] = _skill.consolidate(k)
    except Exception as e:                              # noqa: BLE001
        out["skill_error"] = _note_error(
            k, "skill", f"{type(e).__name__}: {e}"[:120])
    # 参数巩固（M3.4）：把当晚经历喂给已有的线性候选场权重（局部 TD），
    # 锚集掉 >2pp 自动回滚。无经历 → skipped，不改变既有行为。
    try:
        from . import param_consolidate as _pcon
        out["param_consolidate"] = _pcon.consolidate(k, days=1)
    except Exception as e:                              # noqa: BLE001
        out["param_consolidate_error"] = _note_error(
            k, "param_consolidate", f"{type(e).__name__}: {e}"[:120])
    # Phase F4' 双轨 SWS：优先回放白天标记的 experience.learn='1' + surprise.consume 调制
    try:
        out["sws_learn_replay"] = _sws_experience_replay(k, limit=40)
    except Exception as e:                              # noqa: BLE001
        out["sws_learn_replay_error"] = _note_error(
            k, "sws_learn_replay", f"{type(e).__name__}: {e}"[:120])
    # 深度巩固（刀3）：夜班真的动权重。快权重蒸馏 + 读出层受限微调 +
    # 抗可塑性丧失（Dohare 2024）。锚集掉 >2pp 自动回滚。无料 → skipped。
    # 必须在 _reconcile 之前：先学、再对账（否则对账会把刚学的当误差）。
    try:
        from . import deep_consolidate as _deep
        out["deep_consolidate"] = _deep.run(k)
    except Exception as e:                              # noqa: BLE001
        out["deep_consolidate_error"] = _note_error(
            k, "deep_consolidate", f"{type(e).__name__}: {e}"[:120])
    # A4 影子心跳（2026-12-03）：夜里对一次账——校准表 + 惊讶报告。
    # 纯观察：不改任何决策、不写行为开关；内部每件独立 try，失败只记一行。
    out.update(_reconcile(k))
    return out


def _rem_decay_high_arousal_edges(k) -> tuple[int | None, str | None]:
    """REM 情绪脱钩：src 高唤醒（raw.arousal≥0.5）的 temporal 边 ×0.95。

    与 consolidation.renorm 的 C3 同口径（van der Helm & Walker 2009）：
    内容保留，电荷下降。只降权、不作废 `invalidated_at`，raw 一行不动。
    """
    try:
        cur = k.db.execute(
            "UPDATE idx_edge SET weight=round(weight*0.95, 4) "
            "WHERE invalidated_at IS NULL AND pred='temporal' AND replay_count=0 "
            "  AND EXISTS(SELECT 1 FROM raw r WHERE r.id=idx_edge.src "
            "             AND r.deleted_at IS NULL AND r.arousal >= 0.5)")
        return cur.rowcount, None
    except Exception as e:                              # noqa: BLE001
        err = _note_error(k, "rem_edges", f"{type(e).__name__}: {e}"[:120])
        return None, err


def _rem(k) -> dict:
    out: dict = {}
    fn, merr = _module_fn("recombine", "generate")
    if merr:
        out["recombine_error"] = _note_error(k, "recombine", merr)
    else:
        rec, rerr = _call(k, "recombine", fn, k)
        if rerr:
            out["recombine_error"] = rerr
        else:
            out["recombine"] = rec
    fn2, merr2 = _module_fn("abstraction", "abstract")
    if merr2:
        out["abstraction_error"] = _note_error(k, "abstraction", merr2)
    else:
        ab, aerr = _call(k, "abstraction", fn2, k)
        if aerr:
            out["abstraction_error"] = aerr
        else:
            out["abstraction"] = ab
    n, eerr = _rem_decay_high_arousal_edges(k)
    if eerr:
        out["edges_decayed_error"] = eerr
    else:
        out["edges_decayed"] = n
    return out


def night_tick(k, tick_n) -> dict:
    """夜间一拍：按拍号选相位，调用该相位的既有器官，落状态与审计。

    返回：{"phase", "tick", "previous", "counts", ...器官结果}
    """
    phase = _tick_phase(tick_n)
    try:
        n = int(tick_n)
    except (TypeError, ValueError):
        n = 0

    st = _load_state(k)
    prev = st.get("phase") if st.get("phase") in ("sws", "rem") else None
    counts = st.get("counts") if isinstance(st.get("counts"), dict) else {}
    counts = {"sws": int(counts.get("sws") or 0),
              "rem": int(counts.get("rem") or 0)}
    counts[phase] += 1

    # 既有键：consolidation.replay 用它决定采样式重放的走数（REM=2）。
    k.kv_set("maintain.phase", "REM" if phase == "rem" else "SWS")

    out: dict = {"phase": phase, "tick": n, "previous": prev,
                 "counts": dict(counts), "at": now()}
    # C6：相位切换广播（默认没有订阅者，但事件目录里可见、可审计）。
    try:
        from . import bus as _bus
        _bus.publish(k, "sleep.phase", {"phase": phase, "tick": n},
                     source="sleep", priority=40)
    except Exception as e:                              # noqa: BLE001
        out["bus_error"] = _note_error(
            k, "sleep.bus", f"{type(e).__name__}: {e}"[:120])
    out.update(_rem(k) if phase == "rem" else _sws(k))

    new_state = {"phase": phase, "previous": prev,
                 "counts": counts, "tick": n, "at": out["at"]}
    k.kv_set("sleep.state", json.dumps(new_state, ensure_ascii=False))
    je = _journal(k, "sleep_night", {
        "phase": phase, "tick": n,
        "parts": sorted(key for key in out if key not in
                        ("phase", "tick", "previous", "counts", "at")),
        "counts": counts,
    })
    if je:
        out["journal_error"] = je
    return out


def state(k) -> dict:
    """当前相位 / 最近一次相位 / 计数。

    有 night_tick 记录时 phase=最近一次执行的相位（source="tick"）；
    从未跑过夜拍时退回墙钟相位（source="clock"）。
    """
    st = _load_state(k)
    counts = st.get("counts") if isinstance(st.get("counts"), dict) else {}
    counts = {"sws": int(counts.get("sws") or 0),
              "rem": int(counts.get("rem") or 0)}
    last = st.get("phase") if st.get("phase") in ("sws", "rem") else None
    return {
        "phase": last or phase_for(datetime.now(_daynight.TZ), k),
        "last_phase": last,
        "previous": st.get("previous"),
        "counts": counts,
        "tick": st.get("tick"),
        "at": st.get("at"),
        "source": "tick" if last else "clock",
    }
