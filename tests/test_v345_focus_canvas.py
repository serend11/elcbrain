#!/usr/bin/env python3
"""v345 · V1 slice 1：唯一 Focus Canvas（4±1 常规槽 + 1 Ring 0 PINNED 异常槽）。

对齐 SSOT §2/§4/§5/§7 V1 与 v4.1 §5.2：
  1. 常规槽容量默认 4（4±1：允许 3..5，超界拒绝），按显著度竞争、确定性驱逐最弱；
  2. PINNED 异常槽物理拒绝 INHIBIT 驱逐；只能 PROBE（带实证）消解，或 SUSPEND
     挂起并产出一条 12 B B5 事件（dt/focus_hash/tau_dom 正确）；
  3. 同 (source,label) 重复 admit 是更新不占新槽；slot_id / focus_hash 跨调用稳定；
  4. 确定性：同样输入序列 → 同样 snapshot；无墙钟/随机；
  5. 零文本白名单：kernel_focus.py 无 json/pickle import，无 encode_/decode_ 文本化。

运行：python3 tests/test_v345_focus_canvas.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))

from mk import kernel_focus as kf                                      # noqa: E402
from mk import underwater as uw                                       # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" :: {detail}" if detail != "" else ""))


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def test_capacity() -> None:
    print("\n─── 4±1 容量 ───")
    c = kf.FocusCanvas()
    check("默认容量 4", c.capacity == 4 and kf.CAPACITY == 4)
    check("容量允许 3..5（4±1）",
          kf.FocusCanvas(3).capacity == 3 and kf.FocusCanvas(5).capacity == 5)
    check("容量 0 / 2 / 6 / 9 拒绝", raises(lambda: kf.FocusCanvas(0), ValueError)
          and raises(lambda: kf.FocusCanvas(2), ValueError)
          and raises(lambda: kf.FocusCanvas(6), ValueError)
          and raises(lambda: kf.FocusCanvas(9), ValueError))


def test_competition() -> None:
    print("\n─── 常规槽竞争（显著度 top-k）───")
    c = kf.FocusCanvas()
    for i, s in enumerate([0.2, 0.9, 0.4, 0.8, 0.1, 0.7]):
        c.admit("src", "item%d" % i, s)
    labels = sorted(x.label for x in c.regular())
    check("6 进 4：留下显著度最高的 4 个", labels == ["item1", "item2", "item3", "item5"], labels)
    check("淘汰 2 个（evictions=2）", c.evictions == 2)
    check("全部为常规槽 ring=1", all(x.ring == 1 for x in c.regular()))
    check("画布长度 = 4", len(c) == 4)

    r = c.admit("src", "low", 0.05)
    check("低于最低者入槽被拒（返回 None）", r is None and len(c) == 4)

    r2 = c.admit("src", "top", 0.99)
    check("高于最低者入槽并驱逐最弱", r2 is not None and c.has(r2.slot_id)
          and not c.has(kf.slot_id_of("src", "item2")))

    c2 = kf.FocusCanvas()
    c2.admit("a", "x", 0.5)
    c2.admit("b", "y", 0.5)
    old = kf.slot_id_of("a", "x")
    c2.admit("c", "z", 0.5)
    c2.admit("d", "w", 0.5)
    c2.admit("e", "v", 0.5)
    check("同显著度平票：先驱逐最早入槽者", not c2.has(old), c2.snapshot()["regular"])


def test_update_same_key() -> None:
    print("\n─── 同 key 更新不占新槽 ───")
    c = kf.FocusCanvas()
    s1 = c.admit("src", "alpha", 0.3, {"k": 1})
    s2 = c.admit("src", "alpha", 0.8, {"j": 2})
    check("同 slot_id", s1.slot_id == s2.slot_id)
    check("显著度更新、长度仍 1", len(c.regular()) == 1 and c.regular()[0].salience == 0.8)
    check("detail 合并", c.regular()[0].detail == {"k": 1, "j": 2})
    check("slot_id 跨调用稳定且 12 位 hex",
          len(kf.slot_id_of("src", "alpha")) == 12
          and kf.slot_id_of("src", "alpha") == s1.slot_id)
    check("非有限显著度拒绝", raises(lambda: c.admit("s", "l", float("nan")), ValueError))


def test_pinned_ring0() -> None:
    print("\n─── PINNED 异常槽（Ring 0）───")
    c = kf.FocusCanvas()
    for i in range(4):
        c.admit("src", "r%d" % i, 0.5)
    p = c.pin("err", "contradiction", 0.95)
    check("PINNED 另占 1 槽（4 常规 + 1 PINNED = 5）",
          c.pinned() is not None and p.ring == kf.PINNED_RING
          and len(c) == 5 and len(c.regular()) == 4)
    r = c.admit("src", "huge", 100.0)
    check("高显著度常规入槽不驱逐 PINNED", r is not None and c.pinned().slot_id == p.slot_id
          and len(c.regular()) == 4)
    check("INHIBIT 对 PINNED 物理拒绝（抛 PinnedProtectionError）",
          raises(lambda: c.inhibit(p.slot_id), kf.PinnedProtectionError)
          and c.pinned() is not None and c.inhibit_attempts == 1)
    rid = c.regular()[0].slot_id
    check("INHIBIT 常规槽正常驱逐", c.inhibit(rid) is True and not c.has(rid))
    check("INHIBIT 不存在槽返回 False", c.inhibit("nope") is False)
    check("PINNED 被占用时再 pin 另一个异常拒绝",
          raises(lambda: c.pin("err2", "other", 0.9), kf.PinnedOccupiedError))
    p2 = c.pin("err", "contradiction", 0.99)
    check("同 key 再 pin = 更新", p2.slot_id == p.slot_id and c.pinned().salience == 0.99)

    check("INHIBIT 后 PINNED 仍在 + 快照含 pinned",
          c.snapshot()["pinned"]["slot_id"] == p.slot_id)


def test_resolve_pinned() -> None:
    print("\n─── PROBE 实证消解 / SUSPEND 挂起 → B5 ───")
    c = kf.FocusCanvas()
    p = c.pin("err", "contradiction", 0.95)
    check("无 PINNED 时 resolve 拒绝",
          raises(lambda: kf.FocusCanvas().resolve_pinned("PROBE", evidence="x"),
                 kf.InvalidResolveError))
    check("PROBE 缺实证拒绝（不释放）",
          raises(lambda: c.resolve_pinned("PROBE"), kf.InvalidResolveError)
          and c.pinned() is not None)
    check("未知方法拒绝", raises(lambda: c.resolve_pinned("INHIBIT"), kf.InvalidResolveError))
    ok = c.resolve_pinned("PROBE", evidence="probe:3")
    check("PROBE 带实证可释放", ok is True and c.pinned() is None and len(c) == 0)

    c2 = kf.FocusCanvas()
    p2 = c2.pin("err", "contradiction", 1.0)
    c2.tick(9)
    ev = c2.resolve_pinned("SUSPEND", e_int=-3, cost=5, tau_dom=uw.TAU_DOM_RELATION)
    check("SUSPEND 释放 PINNED 并返回 B5Event", c2.pinned() is None
          and isinstance(ev, uw.B5Event) and c2.suspends == 1)
    check("B5 事件字段：dt=悬挂拍数 / flags / focus_hash / e_int / cost / tau_dom",
          ev.dt == 9 and ev.flags == kf.B5_FLAG_PINNED_SUSPEND
          and ev.focus_hash == kf.focus_hash_of(p2.slot_id)
          and ev.e_int == -3 and ev.cost == 5 and ev.tau_dom == uw.TAU_DOM_RELATION
          and ev.op == kf.B5_OP_SUSPEND_PINNED)
    raw = uw.encode_b5(ev)
    check("B5 事件 12 B 且往返一致", len(raw) == 12 and uw.decode_b5(raw) == ev)
    check("冻结在时间里的 dt 可被冷边界读出",
          uw.cold_decode("b5", raw)["tau_dom"] == "relation")
    check("focus_hash 为 u32 且确定", 0 <= kf.focus_hash_of("abc") < (1 << 32)
          and kf.focus_hash_of("abc") == kf.focus_hash_of("abc"))


def test_determinism() -> None:
    print("\n─── 确定性回放 ───")
    ops = [("admit", "src", "a", 0.2), ("admit", "src", "b", 0.7),
           ("admit", "src", "c", 0.4), ("admit", "src", "d", 0.9),
           ("admit", "src", "e", 0.1), ("pin", "err", "x", 0.8),
           ("admit", "err", "x", 0.6), ("inhibit", "missing")]
    snaps = []
    for _ in range(2):
        c = kf.FocusCanvas()
        c.tick(3)
        for op in ops:
            if op[0] == "admit":
                c.admit(op[1], op[2], op[3])
            elif op[0] == "pin":
                c.pin(op[1], op[2], op[3])
            else:
                c.inhibit(op[1])
        snaps.append(c.snapshot())
    check("同样输入序列 → 同样 snapshot（含 seq/evictions/attempts）", snaps[0] == snaps[1])
    check("PINNED 同 key 的 admit 只更新显著度、不产生常规槽",
          len(snaps[0]["regular"]) == 4 and snaps[0]["pinned"]["salience"] == 0.6)
    check("snapshot 不含 json/文本序列化痕迹（纯 dict）", isinstance(snaps[0], dict))


def test_zero_text_whitelist_scan() -> None:
    print("\n─── 零文本白名单（含 kernel_focus）───")
    import ast
    path = ROOT / "core/mk/kernel_focus.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            if n.module:
                mods.add(n.module.split(".")[0])
            elif n.level == 1:
                mods |= {a.name for a in n.names}
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                and n.func.attr in ("dumps", "loads", "dump", "load"):
            bad.append(n.func.attr)
    check("kernel_focus 不 import json/pickle/yaml", not (mods & {"json", "pickle", "yaml"}), sorted(mods))
    check("kernel_focus 无 dumps/loads 调用", not bad, bad)
    check("模块顶层只 import 标准库 + underwater（无加载期环）",
          mods <= {"__future__", "hashlib", "zlib", "dataclasses", "underwater"},
          sorted(mods))


def main() -> int:
    for fn in (test_capacity, test_competition, test_update_same_key,
               test_pinned_ring0, test_resolve_pinned, test_determinism,
               test_zero_text_whitelist_scan):
        fn()
    print(f"\nv345 Focus Canvas（4±1 + PINNED）: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
