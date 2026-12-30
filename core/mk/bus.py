"""同步事件总线（2026-11-30，C6）—— 回路内/回路间的通信层，不是大脑本身。

约束（与 docs/架构-全局工作空间与器官接线-2026-11-30.md 一致）：
  · 同步、确定性：按 priority 降序、注册顺序升序分发；
  · 订阅按事件类型显式声明，不是全连接；
  · 深度上限、每拍事件上限、单器官超时、异常隔离；
  · 幂等：(event_id, organ) 只执行一次；
  · 不吞异常：器官异常写 journal(op='bus_organ_error')，继续其它器官。

总线只做传输与记账。整体性来自 circuits.py 的回路拓扑。
"""
from __future__ import annotations

import hashlib
import json
import time

from .util import now

MAX_DEPTH = 4                 # 事件链最多 4 层
MAX_EVENTS_PER_BEAT = 200     # 每拍事件上限（背压）
MAX_HANDLED_MEMORY = 2000     # 幂等表上限（内存 LRU）

_PRIORITY = {"critical": 100, "result": 60, "learning": 50,
             "progress": 40, "state": 30, "noise": 10}


def _reg(k) -> list[dict]:
    reg = getattr(k, "_bus_subs", None)
    if reg is None:
        reg = []
        k._bus_subs = reg
    return reg


def _stats(k) -> dict:
    st = getattr(k, "_bus_stats", None)
    if st is None:
        st = {"published": {}, "handled": {}, "errors": {},
              "overflow": 0, "depth_exceeded": 0, "events": 0,
              "beat_events": 0}
        k._bus_stats = st
    return st


def begin_beat(k) -> None:
    """每拍开始重置事件预算；总计数保留（供体检）。"""
    _stats(k)["beat_events"] = 0


def _done(k) -> dict:
    d = getattr(k, "_bus_done", None)
    if d is None:
        d = {}
        k._bus_done = d
    return d


def subscribe(k, organ: str, events, handler, *, priority: int = 50,
              budget_ms: float = 5.0, enabled: bool = True,
              idempotent: bool = True) -> dict:
    """注册一个器官订阅。同名器官重复注册 = 覆盖（boot 可重复调用）。"""
    spec = {
        "organ": str(organ),
        "events": tuple(str(e) for e in (events or ())),
        "handler": handler,
        "priority": int(priority),
        "budget_ms": float(budget_ms),
        "enabled": bool(enabled),
        "idempotent": bool(idempotent),
        # 订阅时刻的已发布计数基线：早于订阅的历史事件不算"该器官看见过"
        # （否则晚注册的订阅者会被误判为 never_handled 死器官）。
        "since": dict(_stats(k)["published"]),
    }
    reg = _reg(k)
    reg[:] = [s for s in reg if s["organ"] != spec["organ"]]
    reg.append(spec)
    return spec


def subscriptions(k) -> list[dict]:
    return list(_reg(k))


def _new_event(etype: str, payload, *, source: str, priority: int,
               subject: str | None, correlation_id: str | None,
               causation_id: str | None, event_id: str | None,
               salt: str = "") -> dict:
    body = {"type": str(etype), "source": str(source or ""),
            "subject": subject, "payload": payload or {}}
    if event_id is None:
        blob = json.dumps(body, sort_keys=True, ensure_ascii=False, default=str)
        # 同一秒内两个完全相同的合法事件不能得到同一个 id（否则会被幂等吞掉）。
        event_id = "evt_" + hashlib.sha1(
            (blob + now() + str(salt)).encode()).hexdigest()[:16]
    return {
        "id": event_id,
        "type": str(etype),
        "at": now(),
        "source": str(source or ""),
        "subject": subject,
        "payload": payload or {},
        "priority": int(priority),
        "causation_id": causation_id,
        "correlation_id": correlation_id,
        "depth": 0,
    }


def publish(k, etype: str, payload=None, *, source: str = "",
            priority: int | None = None, subject: str | None = None,
            correlation_id: str | None = None,
            causation_id: str | None = None,
            event_id: str | None = None) -> dict:
    """发布一个事件并同步分发。返回分发摘要（不含 payload 大字段）。"""
    pr = int(priority if priority is not None else _PRIORITY.get(str(etype), 30))
    seq = int(getattr(k, "_bus_seq", 0)) + 1
    k._bus_seq = seq
    ev = _new_event(etype, payload, source=source, priority=pr,
                    subject=subject, correlation_id=correlation_id,
                    causation_id=causation_id, event_id=event_id,
                    salt=str(seq))
    # 处理器内部再发布时，深度自动 +1（A→B→A 链会在 dispatch 处被上限截断）。
    ev["depth"] = int(getattr(k, "_bus_depth", 0))
    return dispatch(k, ev)


def dispatch(k, ev: dict) -> dict:
    """同步分发：高优先级先、同优先级按注册顺序；异常隔离且留痕。"""
    st = _stats(k)
    etype = str(ev.get("type") or "")
    st["events"] += 1
    st["beat_events"] = int(st.get("beat_events", 0)) + 1
    st["published"][etype] = int(st["published"].get(etype, 0)) + 1
    if st["beat_events"] > MAX_EVENTS_PER_BEAT:
        st["overflow"] += 1
        return {"event": ev.get("id"), "type": etype, "dropped": "overflow"}
    depth = int(ev.get("depth") or 0)
    if depth > MAX_DEPTH:
        st["depth_exceeded"] += 1
        return {"event": ev.get("id"), "type": etype, "dropped": "depth"}

    reg = _reg(k)
    subs = [s for _, s in sorted(
        enumerate(reg), key=lambda t: (-int(t[1]["priority"]), t[0]))]
    done = _done(k)
    handled, skipped, errors = [], [], {}
    prev_depth = int(getattr(k, "_bus_depth", 0))
    k._bus_depth = depth + 1
    try:
        for s in subs:
            if not s.get("enabled") or etype not in s.get("events", ()):
                continue
            organ = s["organ"]
            key = f"{ev.get('id')}|{organ}"
            if s.get("idempotent") and key in done:
                skipped.append(organ)
                continue
            fn = s.get("handler")
            if not callable(fn):
                errors[organ] = "handler_missing"
                st["errors"][organ] = int(st["errors"].get(organ, 0)) + 1
                _journal(k, "bus_organ_error", {
                    "organ": organ, "type": etype, "error": "handler_missing"})
                continue
            t0 = time.perf_counter()
            try:
                fn(k, ev)
                handled.append(organ)
                st["handled"][organ] = int(st["handled"].get(organ, 0)) + 1
            except Exception as e:                          # noqa: BLE001
                msg = f"{type(e).__name__}: {e}"[:160]
                errors[organ] = msg
                st["errors"][organ] = int(st["errors"].get(organ, 0)) + 1
                _journal(k, "bus_organ_error", {
                    "organ": organ, "type": etype, "error": msg})
            finally:
                ms = (time.perf_counter() - t0) * 1000.0
                if ms > float(s.get("budget_ms") or 0.0):
                    st["errors"].setdefault(f"{organ}:timeout", 0)
                    st["errors"][f"{organ}:timeout"] += 1
                    _journal(k, "bus_organ_timeout", {
                        "organ": organ, "type": etype, "ms": round(ms, 2),
                        "budget_ms": s.get("budget_ms")})
            if s.get("idempotent"):
                done[key] = 1
    finally:
        k._bus_depth = prev_depth
    # 幂等表封顶：只保留最近的一半，避免长跑无限增长。
    if len(done) > MAX_HANDLED_MEMORY:
        for key in list(done)[:len(done) - MAX_HANDLED_MEMORY // 2]:
            done.pop(key, None)
    return {"event": ev.get("id"), "type": etype,
            "handled": handled, "skipped": skipped, "errors": errors}


def _journal(k, op: str, after: dict) -> None:
    """总线自己的留痕：journal 失败不能再抛（否则会打断分发）。"""
    try:
        k._journal(op, "kv", None, after=after)
    except Exception:                                      # noqa: BLE001
        pass


def stats(k) -> dict:
    st = _stats(k)
    return {"published": dict(st["published"]), "handled": dict(st["handled"]),
            "errors": dict(st["errors"]), "overflow": st["overflow"],
            "depth_exceeded": st["depth_exceeded"], "events": st["events"],
            "beat_events": st.get("beat_events", 0)}
