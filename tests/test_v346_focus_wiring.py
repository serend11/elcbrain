#!/usr/bin/env python3
"""v346 · V1 slice 2：workspace 门 → 唯一 Focus Canvas + state.changed 真实订阅者。

钉住：
  1. workspace.gate 走 kernel_focus.FocusCanvas（top-k 结果与旧门一致；error 走 PINNED）；
  2. build_frame 带 pinned 标记、total ≤ capacity、dropped 可审计；
  3. brain.boot 注册了 state.changed 的订阅者（agent_trace），workspace.tick 后
     订阅者侧收到焦点摘要（k._ws_event）。

运行：python3 tests/test_v346_focus_wiring.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))

from mk import brain, workspace                                     # noqa: E402
from mk.kernel import MiniKernel                                    # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" :: {detail}" if detail != "" else ""))


def _items():
    return [{"source": "goal", "label": "g", "salience": 0.55, "detail": {}},
            {"source": "game", "label": "gm", "salience": 0.50, "detail": {}},
            {"source": "sleep", "label": "s", "salience": 0.45, "detail": {}},
            {"source": "body", "label": "b", "salience": 0.40, "detail": {}},
            {"source": "activity", "label": "a", "salience": 0.30, "detail": {}}]


def test_gate_via_canvas() -> None:
    print("\n─── gate → FocusCanvas ───")
    keep, drop = workspace.gate(_items(), 4)
    check("top-4 与旧门一致（按 -salience, source）",
          [x["source"] for x in keep] == ["goal", "game", "sleep", "body"])
    check("drop 为余下项（可审计）", [x["source"] for x in drop] == ["activity"])

    err = {"source": "error", "label": "错误 2 条", "salience": 1.0, "detail": {"ops": {}}}
    keep, drop = workspace.gate(_items() + [err], 4)
    check("error 走 PINNED 且排首位，总数仍 ≤ capacity",
          keep[0]["source"] == "error" and len(keep) == 4
          and [x["source"] for x in keep] == ["error", "goal", "game", "sleep"])
    check("被 PINNED 占名额后余下两个最弱常规槽落 drop",
          [x["source"] for x in drop] == ["body", "activity"])

    keep, drop = workspace.gate(_items() + [err], 1)
    check("capacity=1 时只留 PINNED error", [x["source"] for x in keep] == ["error"]
          and len(drop) == 5)
    keep, drop = workspace.gate(_items(), 0)
    check("capacity=0 时全落 drop 不崩", keep == [] and len(drop) == 5)


def test_build_frame_pinned_flag() -> None:
    print("\n─── build_frame.pinned / total ≤ capacity ───")
    k = MiniKernel(":memory:")
    try:
        k.kv_set("workspace.capacity", "3")
        st = workspace.build_frame(k, phase="day", tick_n=1)
        check("无 error 时 pinned='' 且 items ≤ 3",
              st.get("pinned") == "" and len(st["items"]) <= 3, st.get("pinned"))
        k._journal("organ_error", "kv", None, after={"organ": "x"})
        st2 = workspace.build_frame(k, phase="day", tick_n=2)
        check("有 error 时 pinned='error' 且 error 居首",
              st2.get("pinned") == "error" and st2["items"][0]["source"] == "error"
              and len(st2["items"]) <= 3, st2.get("pinned"))
    finally:
        k.close()


def test_state_changed_subscriber() -> None:
    print("\n─── state.changed 真实订阅者 ───")
    k = MiniKernel(":memory:")
    try:
        info = brain.boot(k)
        subs = [s for s in __import__("mk.bus", fromlist=["bus"]).subscriptions(k)
                if "state.changed" in (s.get("events") or ())]
        check("brain.boot 后 state.changed 订阅者 > 0",
              len(subs) >= 1 and "agent_trace" in info.get("organs", []), info.get("organs"))
        st = workspace.tick(k, phase="day", tick_n=7)
        ev = getattr(k, "_ws_event", {}) or {}
        check("事件经订阅者落到 agent_trace 内存快照（focus/beat/n_items）",
              ev.get("focus") == st.get("focus") and ev.get("beat") == 7
              and ev.get("n_items") == len(st.get("items") or ()), ev)
        check("发布计数 state.changed ≥ 1",
              brain.status(k)["bus"]["published"].get("state.changed", 0) >= 1)
    finally:
        k.close()


def main() -> int:
    for fn in (test_gate_via_canvas, test_build_frame_pinned_flag,
               test_state_changed_subscriber):
        fn()
    print(f"\nv346 Focus 接线（workspace→Canvas / 订阅者）: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
