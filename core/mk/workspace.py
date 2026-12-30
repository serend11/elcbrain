"""有限容量工作空间 + 显著性门（2026-11-30，C6+）。

这不是"所有器官互相广播"，而是：
  · 每拍收集少量候选（身体 / 目标 / 游戏 / 活动 / 睡眠 / 错误）；
  · 按显著度排序，只放行 top-k 进入工作空间（丘脑门）；
  · 只广播一条摘要事件 `state.changed`，供下游按需订阅。

文献：Baars 1988（全局工作空间）；Dehaene et al. 2014（意识接入的
有限容量）；Franklin et al. 2006（LIDA 的 codelet 竞争与广播）；
Sherman & Guillery 2006（丘脑是门控/路由，不是全连接中继）。
"""
from __future__ import annotations

import json
from datetime import timedelta

from . import bus
from . import ws_codec as _ws
from .util import _dt, now

CAPACITY = 4


def on(k) -> bool:
    """工作空间门控（2026-12-11 转正：workspace.on 已删，无条件启用）。"""
    return True


def _item(source: str, label: str, salience: float, detail=None) -> dict:
    return {"source": source, "label": label,
            "salience": round(float(salience), 3), "detail": detail or {}}


def _error_item(k) -> dict | None:
    """错误/安全事件：显著度最高，闸门必须放行。"""
    try:
        cutoff = (_dt(now()) - timedelta(minutes=10)).isoformat(
            timespec="seconds")
        rows = k.db.execute(
            "SELECT op, count(*) AS n FROM journal WHERE at>=? AND op IN "
            "('organ_error','bus_organ_error','sleep_error','game_episode_error') "
            "GROUP BY op ORDER BY n DESC", (cutoff,)).fetchall()
    except Exception:                                      # noqa: BLE001
        return None
    if not rows:
        return None
    total = sum(int(r["n"]) for r in rows)
    if total <= 0:
        return None
    ops = {r["op"]: int(r["n"]) for r in rows}
    return _item("error", f"错误 {total} 条", 1.0, {"ops": ops})


def _somatic_item(k) -> dict | None:
    try:
        from . import interoception
        s = interoception.somatic(k)
    except Exception:                                      # noqa: BLE001
        return None
    sal = 0.35 + 0.35 * float(s.get("fatigue") or 0.0) + \
        0.10 * abs(float(s.get("valence") or 0.0))
    return _item("body", "身体状态", min(0.9, sal), {
        "fatigue": s.get("fatigue"), "valence": s.get("valence"),
        "arousal": s.get("arousal"), "energy": s.get("energy")})


def _goal_item(k) -> dict | None:
    try:
        tick_n = int(k.kv_get("goal.tick_n") or 0)
    except (TypeError, ValueError):
        tick_n = 0
    if tick_n <= 0:
        return None
    empty = str(k.kv_get("goal.stack_empty") or "")
    sal = 0.30 if empty == "1" else 0.55
    return _item("goal", "目标栈空" if empty == "1" else "目标在跑", sal,
                 {"tick_n": tick_n, "stack_empty": empty == "1"})


def _game_item(k) -> dict | None:
    try:
        from . import stages
        st = stages.state(k, "games")
        stage = int(st.get("stage") or 1)
    except Exception:                                      # noqa: BLE001
        return None
    return _item("game", f"游戏第 {stage} 关", 0.50, {"stage": stage})


def _activity_item(k) -> dict | None:
    """只读当前活动：直接读 kv，绝不调带迁移写副作用的 life.current(k)。"""
    try:
        from . import life
        act = str(k.kv_get(getattr(life, "FOCUS_KEY", "life.focus")) or "").strip()
        if not act:
            wid = str(k.kv_get("world.id") or "").strip()
            if wid in getattr(life, "ACTIVITIES", ()):
                act = wid
            elif wid:
                act = "stage_world"
            else:
                act = str(life.default_activity(k) or "idle")
    except Exception:                                      # noqa: BLE001
        return None
    return _item("activity", f"活动 {act}", 0.30, {"activity": act})


def _sleep_item(k) -> dict | None:
    raw = k.kv_get("sleep.state")
    if not raw:
        return None
    try:
        st = json.loads(raw)
    except (TypeError, ValueError):
        return None
    phase = str(st.get("phase") or "")
    if phase not in ("sws", "rem"):
        return None
    return _item("sleep", f"睡眠 {phase.upper()}", 0.45,
                 {"phase": phase, "tick": st.get("tick")})


def _wm_focus_item(k) -> dict | None:
    """工作记忆焦点（broadcast.last 仍在栈上的目标）：接入统一工作空间帧。"""
    try:
        raw = k.kv_get("broadcast.last")
        b = json.loads(raw or "null") if raw else None
    except Exception:                                      # noqa: BLE001
        return None
    if not isinstance(b, dict):
        return None
    what = str(b.get("what") or "").strip()
    bid = str(b.get("root") or b.get("id") or "").strip()
    if not what or not bid:
        return None
    try:
        row = k.db.execute(
            "SELECT id, what FROM intent WHERE id=? AND done_at IS NULL "
            "AND cancelled_at IS NULL", (bid,)).fetchone()
    except Exception:                                      # noqa: BLE001
        return None
    if not row:
        return None
    return _item("focus", f"焦点 {what[:24]}", 0.58,
                 {"id": str(row["id"]), "what": str(row["what"] or what)[:60]})


def _capacity(k) -> int:
    try:
        n = int(k.kv_get("workspace.capacity") or CAPACITY)
    except (TypeError, ValueError):
        n = CAPACITY
    return max(3, min(5, n))          # 4±1 常规槽（V2b' clamp 3..5）


def gate(items: list[dict], capacity: int, *, k=None
         ) -> tuple[list[dict], list[dict]]:
    """显著性门（V1 → V2b' 共用持久 Canvas）：error 异常走 PINNED Ring 0。

    - 无 k（旧调用/纯函数测试）：本拍临时 Canvas 计算 top-k，行为与旧门逐位一致。
    - 有 k（build_frame 路径）：共用持久 Canvas（kv `focus.canvas`）：
      * 当前拍候选按来源刷新（清掉同源旧标签）；wm/voice 等其它来源保留竞争；
      * PINNED 只经 `PROBE` 实证或 `SUSPEND` 释放——当前拍无 error 项时仍保留
        既有 PINNED（journal 窗口过期也不消失）；
      * 常规槽 4±1（capacity clamp 3..5）；PINNED 占 1 个总名额，keep ≤ capacity。
    """
    from . import kernel_focus as _kf
    ordered = sorted(items, key=lambda x: (-float(x.get("salience") or 0.0),
                                           str(x.get("source") or "")))
    cap = max(0, int(capacity))
    if cap == 0 or not ordered:
        return [], list(ordered)
    err = next((x for x in ordered if str(x.get("source")) == "error"), None)
    if k is not None:
        c = canvas_of(k)
        ccap = max(_kf.MIN_CAPACITY, min(_kf.MAX_CAPACITY, cap))
        if int(c.capacity) != ccap:
            c = _kf.FocusCanvas.from_state(
                {**c.to_state(), "capacity": ccap})
            try:
                setattr(k, "_focus_canvas", c)
            except Exception:                              # noqa: BLE001
                pass
        before = c.to_state()
        srcs = {str(x.get("source") or "") for x in ordered}
        for s in list(c.regular()):
            if s.source in srcs:
                try:
                    c.inhibit(s.slot_id)
                except Exception:                          # noqa: BLE001
                    pass
        # PINNED：同 (error,label) 才更新；别的 error 不抢占；无 error 不释放。
        existing = c.pinned()
        same_pin = (err is not None and existing is not None
                    and existing.slot_id == _kf.slot_id_of(
                        "error", str(err.get("label") or "")))
        if err is not None and (existing is None or same_pin):
            try:
                c.pin("error", str(err.get("label") or ""),
                      float(err.get("salience") or 0.0), err.get("detail"))
            except _kf.PinnedOccupiedError:
                pass
        rest = [x for x in ordered if x is not err]
        for x in rest:
            try:
                c.admit(str(x.get("source") or ""), str(x.get("label") or ""),
                        float(x.get("salience") or 0.0), x.get("detail"))
            except Exception:                              # noqa: BLE001
                pass
        pin_slot = c.pinned()
        pinned_item = None
        if pin_slot is not None:
            pinned_item = {"source": pin_slot.source, "label": pin_slot.label,
                           "salience": pin_slot.salience,
                           "detail": dict(pin_slot.detail)}
        reg_budget = max(0, ccap - (1 if pinned_item is not None else 0))
        kept_reg = []
        for x in rest:
            if len(kept_reg) >= reg_budget:
                break
            if c.has(_kf.slot_id_of(str(x.get("source") or ""),
                                     str(x.get("label") or ""))):
                kept_reg.append(x)
        kept_ids = {id(x) for x in kept_reg}
        drop = [x for x in rest if id(x) not in kept_ids]
        if err is not None and not same_pin:
            drop.append(err)                 # 另一个 error：PINNED 已被占，候选落 drop
        keep = ([pinned_item] if pinned_item is not None else []) + kept_reg
        if c.to_state() != before:
            save_canvas(k, c)
        return keep, drop
    # ── 无 k：临时 Canvas（旧调用/单测；4±1 canvas 容量钳制）──
    if err is not None and cap == 1:
        return [err], [x for x in ordered if x is not err]
    reg_budget = max(0, cap - (1 if err is not None else 0))
    canvas = _kf.FocusCanvas(max(_kf.MIN_CAPACITY,
                                 min(_kf.MAX_CAPACITY,
                                     reg_budget if reg_budget > 0
                                     else _kf.MIN_CAPACITY)))
    if err is not None:
        canvas.pin("error", str(err.get("label") or ""),
                   float(err.get("salience") or 0.0), err.get("detail"))
        rest = [x for x in ordered if x is not err]
    else:
        rest = ordered
    for x in rest:
        canvas.admit(str(x.get("source") or ""), str(x.get("label") or ""),
                     float(x.get("salience") or 0.0), x.get("detail"))
    kept_reg = []
    for x in rest:
        if len(kept_reg) >= reg_budget:
            break
        if canvas.has(_kf.slot_id_of(str(x.get("source") or ""),
                                     str(x.get("label") or ""))):
            kept_reg.append(x)
    kept_ids = {id(x) for x in kept_reg}
    drop = [x for x in rest if id(x) not in kept_ids]
    keep = ([err] if err is not None else []) + kept_reg
    return keep, drop


def _normalize_frame(st: dict) -> dict:
    items = list(st.get("items") or [])
    out = dict(st)
    out.setdefault("capacity", len(items) or CAPACITY)
    out.setdefault("focus", str(items[0].get("source") or "") if items else "")
    out.setdefault("has_error", any(x.get("source") == "error" for x in items))
    if "somatic" not in out:
        out["somatic"] = next((x.get("detail") for x in items
                               if x.get("source") == "body"), None)
    return out


def build_frame(k, *, phase: str = "", tick_n: int = 0,
                extra_items: list[dict] | None = None) -> dict:
    """合成一拍的统一工作空间帧（与持久 Focus Canvas 同步；不主动发总线事件）。

    在认知循环起点（cycle.Context.buffers）每拍安全调用，保证后续各区拿到
    最新四槽上下文；仅在 Canvas 状态变化时落 kv（无变化不写，避免事件风暴）。
    """
    items = [x for x in (_error_item(k), _somatic_item(k), _wm_focus_item(k),
                         _goal_item(k), _game_item(k), _activity_item(k),
                         _sleep_item(k))
             if x]
    for ex in (extra_items or ()):
        if isinstance(ex, dict) and ex.get("source"):
            items.append(_item(str(ex["source"]), str(ex.get("label") or ""),
                               float(ex.get("salience") or 0.0),
                               ex.get("detail")))
    cap = _capacity(k)
    keep, drop = gate(items, cap, k=k)
    return {
        "at": now(),
        "beat": int(tick_n or 0),
        "phase": str(phase or ""),
        "capacity": cap,
        "items": keep,
        "dropped": [x["source"] for x in drop],
        "focus": str(keep[0].get("source") or "") if keep else "",
        "has_error": any(x.get("source") == "error" for x in keep),
        "pinned": "error" if any(x.get("source") == "error" for x in keep) else "",
        "somatic": next((x.get("detail") for x in keep
                         if x.get("source") == "body"), None),
    }


def tick(k, *, phase: str = "", tick_n: int = 0,
         extra_items: list[dict] | None = None) -> dict:
    """一拍的工作空间刷新：收集 → 门控 → 落 kv → 广播摘要。"""
    if not on(k):
        return {"skipped": "workspace.on=0"}
    state = build_frame(k, phase=phase, tick_n=tick_n, extra_items=extra_items)
    try:
        k.kv_set("workspace.state", _ws.encode_state(state))
    except Exception as e:                                 # noqa: BLE001
        state["kv_error"] = f"{type(e).__name__}: {e}"[:120]
    try:
        bus.publish(k, "state.changed", {
            "beat": state["beat"], "phase": state["phase"],
            "focus": state["focus"],
            "has_error": state["has_error"],
            "items": [{"source": x["source"], "label": x["label"],
                       "salience": x["salience"]} for x in state["items"]],
            "dropped": state["dropped"],
        }, source="workspace", priority=30)
    except Exception as e:                                 # noqa: BLE001
        state["bus_error"] = f"{type(e).__name__}: {e}"[:120]
    return state


def state(k) -> dict:
    """读回本拍工作空间（`WS1:` 二进制；旧 JSON 值兼容；坏数据 → {}）。"""
    try:
        return _ws.decode_state(k.kv_get("workspace.state"))
    except Exception:                                      # noqa: BLE001
        return {}


# ── V1 slice5：唯一 Focus Canvas 的跨拍持久镜像（one-shot 进程每拍重建）──
# 旧 `wm` 表（mind）与 `voice.wm` kv 暂留为兼容镜像（C 类测试迁移在闸门后）。
FOCUS_KEY = "focus.canvas"


def canvas_of(k):
    """取本拍的唯一 Focus Canvas（内存缓存 → kv 重建 → 空画布）。"""
    c = getattr(k, "_focus_canvas", None)
    if c is not None:
        return c
    from . import kernel_focus as _kf
    st = None
    try:
        raw = k.kv_get(FOCUS_KEY)
        st = json.loads(raw) if raw else None
    except Exception:                                      # noqa: BLE001
        st = None
    if st is None:
        c = _kf.FocusCanvas(_capacity(k))
    else:
        c = _kf.FocusCanvas.from_state(st if isinstance(st, dict) else None)
    try:
        k._focus_canvas = c
    except Exception:                                      # noqa: BLE001
        pass
    return c


def save_canvas(k, c=None) -> bool:
    c = c if c is not None else canvas_of(k)
    try:
        k.kv_set(FOCUS_KEY, json.dumps(c.to_state(), ensure_ascii=False))
        return True
    except Exception:                                      # noqa: BLE001
        return False


def canvas_admit(k, source, label, salience, detail=None):
    """常规槽竞争入唯一 Canvas 并落 kv；返回留在画布里的槽或 None。"""
    c = canvas_of(k)
    try:
        slot = c.admit(source, label, salience, detail)
    except Exception:                                      # noqa: BLE001
        slot = None
    save_canvas(k, c)
    return slot


def canvas_clear_source(k, source) -> int:
    """清掉某来源的全部常规槽（如 wm 重排/voice 清空）。"""
    c = canvas_of(k)
    removed = 0
    for s in list(c.regular()):
        if s.source == str(source):
            try:
                if c.inhibit(s.slot_id):
                    removed += 1
            except Exception:                              # noqa: BLE001
                pass
    save_canvas(k, c)
    return removed


def canvas_snapshot(k) -> dict:
    return canvas_of(k).snapshot()


def resolve_pinned(k, method: str = "PROBE", *, evidence=None,
                   e_int: int = 0, cost: int = 0, tau_dom: int = 255):
    """唯一出口：PINNED 只能经 PROBE（须带实证）或 SUSPEND 释放并落 kv。"""
    c = canvas_of(k)
    r = c.resolve_pinned(method, evidence=evidence, e_int=e_int,
                         cost=cost, tau_dom=tau_dom)
    save_canvas(k, c)
    return r


def current_frame(k, *, phase: str = "", tick_n: int = 0) -> dict:
    """优先返回本拍已落库的统一帧；若尚未刷新则只读现算一帧。"""
    st = state(k)
    if isinstance(st, dict) and st.get("items"):
        return _normalize_frame(st)
    return build_frame(k, phase=phase, tick_n=tick_n)


def top_item(frame: dict | None, source: str) -> dict | None:
    """从工作空间帧取指定 source 的最高显著项。"""
    for it in ((frame or {}).get("items") or ()):
        if isinstance(it, dict) and it.get("source") == source:
            return it
    return None


def on_beat_end(k, ev: dict) -> dict:
    p = (ev or {}).get("payload") or {}
    phase = str(p.get("phase") or "")
    tick_n = int(p.get("tick") or 0)
    st = state(k)
    # Phase F2：resident.beat 在拍首已刷新过同一拍 workspace 时不重复广播。
    if (tick_n > 0 and isinstance(st, dict) and st.get("items")
            and int(st.get("beat") or 0) == tick_n
            and str(st.get("phase") or "") == phase):
        return _normalize_frame(st)
    return tick(k, phase=phase, tick_n=tick_n)
