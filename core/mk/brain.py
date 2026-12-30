"""脑内回路装配与体检（2026-11-30，C6）。

boot(k)：把默认器官按事件订阅接上（每库一次，幂等）。
status(k)：器官/分支/孤儿事件/总线丢包一页体检。
beat(k)：常驻一拍的统一入口——先跑既有 resident.beat，再广播 beat.end。

纪律：
  · 接入 = 注册；新增器官不需要改 resident/game_loop 的调用点；
  · 默认 enabled=True；只有危险动作才用 safety.<name>.off；
  · 死器官/死分支/孤儿事件在测试里失败，而不是上线后才发现。
"""
from __future__ import annotations

import importlib

from . import bus, circuits


def _resolve(k, owner: str, attr: str):
    try:
        if owner == "kernel":
            return getattr(k, attr, None)
        mod = importlib.import_module(f"mk.{owner}")
        return getattr(mod, attr, None)
    except Exception:                                      # noqa: BLE001
        return None


def boot(k) -> dict:
    """注册默认器官订阅。重复调用只覆盖同名器官，不叠加。"""
    if getattr(k, "_brain_booted", False):
        return {"ok": True, "already": True}

    def _sub(organ, events, handler, priority, budget):
        bus.subscribe(k, organ, events, handler, priority=priority,
                      budget_ms=budget)

    from . import (adaptive, agent_trace, autonomy, skill, stages, strategy,
                   workspace)
    _sub("adaptive", ["game.result"], adaptive.on_event,
         priority=65, budget=10)
    _sub("stages", ["game.result"], stages.on_event,
         priority=64, budget=10)
    _sub("autonomy", ["game.result"], autonomy.on_event,
         priority=60, budget=15)
    _sub("skill", ["game.result"], skill.on_result,
         priority=55, budget=20)
    _sub("strategy", ["game.result"], strategy.on_result,
         priority=50, budget=10)
    _sub("agent_trace", ["state.changed"], agent_trace.on_workspace,
         priority=30, budget=5)
    _sub("workspace", ["beat.end"], workspace.on_beat_end,
         priority=35, budget=20)
    k._brain_booted = True
    return {"ok": True, "organs": [s["organ"] for s in bus.subscriptions(k)]}


def publish(k, etype: str, payload=None, **kw) -> dict:
    boot(k)
    return bus.publish(k, etype, payload, **kw)


def beat(k, phase: str, tick_n: int) -> dict:
    """常驻一拍的统一入口：行为仍由 resident.beat 决定，之后广播。"""
    bus.begin_beat(k)
    from . import resident
    out = resident.beat(k, phase, tick_n)
    try:
        publish(k, "beat.end", {
            "phase": phase, "tick": int(tick_n),
            "sections": sorted((out or {}).keys())[:20],
        }, source="resident", priority=bus._PRIORITY["state"])
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("brain_beat_error", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:160]})
        except Exception:                                  # noqa: BLE001
            pass
    return out


def status(k) -> dict:
    """一页体检：死器官、孤儿事件、死分支、丢弃/超时/异常计数。"""
    boot(k)
    st = bus.stats(k)
    subs = bus.subscriptions(k)
    published = st["published"]
    handled = st["handled"]
    errors = st["errors"]
    dead_organs, unobserved = [], []
    for s in subs:
        if not s.get("enabled"):
            continue
        if not callable(s.get("handler")):
            dead_organs.append({"organ": s["organ"], "why": "handler_missing"})
            continue
        since = s.get("since") or {}
        seen = any(int(published.get(e, 0)) - int(since.get(e, 0)) > 0
                   for e in s.get("events", ()))
        if not seen:
            unobserved.append(s["organ"])
            continue
        if int(handled.get(s["organ"], 0)) == 0 and \
                not any(str(key).startswith(s["organ"]) for key in errors):
            dead_organs.append({"organ": s["organ"], "why": "never_handled"})

    orphan_events = sorted(t for t in published if t not in circuits.EVENTS)

    dead_branches = []
    for cname in circuits.names():
        c = circuits.circuit(cname) or {}
        for branch, probe in (c.get("probes") or {}).items():
            if not callable(_resolve(k, probe[0], probe[1])):
                dead_branches.append(f"{cname}.{branch}")
        if cname == "memory_retrieval":
            totals = getattr(k, "_branch_totals", None)
            if isinstance(totals, dict) and totals:
                for branch in c.get("required") or []:
                    if int(totals.get(branch, 0)) == 0:
                        dead_branches.append(f"{cname}.{branch}")

    return {
        "ok": not dead_organs and not orphan_events and not dead_branches,
        "organs": [s["organ"] for s in subs],
        "unobserved_organs": sorted(unobserved),
        "dead_organs": dead_organs,
        "orphan_events": orphan_events,
        "dead_branches": sorted(set(dead_branches)),
        "bus": st,
        "circuits": circuits.names(),
        "retrieval_branches": dict(getattr(k, "_branch_totals", {}) or {}),
        # M0：周期开关与最近一拍（只读；关闭态 last 为空）。
        "cycle": _cycle_status(k),
    }


def _cycle_status(k) -> dict:
    try:
        from . import cycle
        return cycle.status(k)
    except Exception as e:                                 # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:120]}
