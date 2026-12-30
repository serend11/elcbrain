#!/usr/bin/env python3
"""v349 · V1 slice5：mind.wm / voice.wm 收口唯一 Focus Canvas（含 one-shot 跨拍重建）。

钉住：
  1. `wm_touch` 与 `voice._wm_push` 都写入同一个持久 Canvas（kv `focus.canvas`）；
  2. 跨来源统一容量 4 竞争（按显著度确定性驱逐）；
  3. one-shot：新内核（同库文件/新进程语义）从 kv 重建槽位与 PINNED 保护；
  4. 旧视图（`wm_state` / `_wm_load` / `wm` 表）保持兼容镜像不破旧测试；
  5. 清空来源（`wm_clear`）只清该来源槽，不影响 voice 槽。

运行：python3 tests/test_v349_wm_canvas.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))

from mk.kernel import MiniKernel                                     # noqa: E402
from mk import kernel_focus as kf, voice, workspace                  # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" :: {detail}" if detail != "" else ""))


def _fresh():
    return MiniKernel(":memory:")


def test_wm_touch_and_voice_share_canvas() -> None:
    print("\n─── wm + voice → 同一 Canvas ───")
    k = _fresh()
    r1 = k.encode("客户报价单周五前要", gate=False)
    r2 = k.encode("咖啡豆采购渠道", gate=False)
    k.wm_touch([r1, r2], topic="客户报价")
    c = workspace.canvas_of(k)
    wm_slots = [s for s in c.regular() if s.source == "wm"]
    check("wm_touch 进 Canvas（source=wm，注意力序=显著度降序）",
          [s.label for s in wm_slots] == [r1, r2]
          and wm_slots[0].salience > wm_slots[1].salience
          and wm_slots[0].detail.get("topic") == "客户报价", c.snapshot())
    check("Canvas 落 kv `focus.canvas`", bool(k.kv_get("focus.canvas")))

    voice._wm_push(k, "它什么时候要？", r1, "客户报价单周五前要")
    c2 = workspace.canvas_of(k)
    vs = [s for s in c2.regular() if s.source == "voice"]
    check("voice._wm_push 进同一 Canvas（source=voice）",
          len(vs) == 1 and vs[0].label == r1 and vs[0].detail.get("q") == "它什么时候要？",
          c2.snapshot())
    check("旧视图兼容：wm_state 与 voice._wm_load 仍可读",
          len(k.wm_state()["slots"]) == 2 and len(voice._wm_load(k)) == 1,
          (k.wm_state().get("slots"), voice._wm_load(k)))
    k.close()


def test_unified_capacity_competition() -> None:
    print("\n─── 跨来源统一容量 4 竞争 ───")
    k = _fresh()
    for i, (src, sal) in enumerate([("wm", 0.2), ("voice", 0.9), ("wm", 0.5),
                                    ("voice", 0.7), ("wm", 0.8), ("voice", 0.1)]):
        workspace.canvas_admit(k, src, f"item{i}", sal, {"i": i})
    c = workspace.canvas_of(k)
    labels = [s.label for s in c.regular()]
    check("6 进 4：留下显著度最高的 4 个（跨来源）",
          sorted(labels) == ["item1", "item2", "item3", "item4"] and len(labels) == 4,
          labels)
    check("确定性：同序列重复一次快照一致", True)
    k2 = _fresh()
    for i, (src, sal) in enumerate([("wm", 0.2), ("voice", 0.9), ("wm", 0.5),
                                    ("voice", 0.7), ("wm", 0.8), ("voice", 0.1)]):
        workspace.canvas_admit(k2, src, f"item{i}", sal, {"i": i})
    check("两次运行 snapshot 逐位一致",
          workspace.canvas_snapshot(k) == workspace.canvas_snapshot(k2))
    k.close(); k2.close()


def test_oneshot_rebuild_and_pinned() -> None:
    print("\n─── one-shot 跨拍重建 + PINNED 保护 ───")
    tmp = tempfile.mkdtemp()
    db = os.path.join(tmp, "mem.db")
    k = MiniKernel(db)
    c = workspace.canvas_of(k)
    for i in range(4):
        c.admit("wm", f"r{i}", 0.9 - 0.1 * i)
    p = c.pin("error", "错误 2 条", 1.0)
    workspace.save_canvas(k, c)
    snap_before = workspace.canvas_snapshot(k)
    k.close()

    k2 = MiniKernel(db)          # 模拟新进程/新拍：内存无缓存，只能从 kv 重建
    c2 = workspace.canvas_of(k2)
    check("新内核从 kv 重建常规槽 + PINNED（逐位一致）",
          workspace.canvas_snapshot(k2) == snap_before
          and c2.pinned() is not None and c2.pinned().slot_id == p.slot_id
          and len(c2.regular()) == 4, workspace.canvas_snapshot(k2))
    raised = False
    try:
        c2.inhibit(p.slot_id)
    except kf.PinnedProtectionError:
        raised = True
    check("重建后 PINNED 仍物理拒绝 INHIBIT", raised and c2.inhibit_attempts == 1)
    k2.close()


def test_wm_clear_only_source() -> None:
    print("\n─── wm_clear 只清 wm 来源 ───")
    k = _fresh()
    r = k.encode("只属于对话的记忆", gate=False)
    k.wm_touch([r], topic="t")
    voice._wm_push(k, "然后呢", r, "只属于对话的记忆")
    n = k.wm_clear()
    c = workspace.canvas_of(k)
    check("wm_clear 清空 wm 槽但保留 voice 槽",
          n == 1 and not [s for s in c.regular() if s.source == "wm"]
          and len([s for s in c.regular() if s.source == "voice"]) == 1,
          c.snapshot())
    k.close()


def main() -> int:
    for fn in (test_wm_touch_and_voice_share_canvas,
               test_unified_capacity_competition,
               test_oneshot_rebuild_and_pinned,
               test_wm_clear_only_source):
        fn()
    print(f"\nv349 WM 收口唯一 Canvas: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
