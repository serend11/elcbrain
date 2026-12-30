#!/usr/bin/env python3
"""v343 · V0 水下暗网五条二进制总线（B1–B5 编解码 / 字节规格 / 冷边界 / 零文本白名单）。

对齐：v4 契约 §4 · v4.1 §5.0 · 第二轮校准（B3 12 B `<BBHHHBBH>`、B4 q7/q8 位图）。
钉住：
  1. 字节数逐条等于规格（B1 2+4k≤62、B2 144、B3 12、B4 64、B5 12、B5 环 48 KiB）；
  2. 往返 100% 精确（合法帧 decode→encode 逐字节相同；空脉冲 = b"" 静默）；
  3. 越界/截断 raise BusFormatError，不静默截断；
  4. 零文本：白名单模块不 import json/pickle 等，encode_*/decode_* 内无 f-string/str()；
  5. 加载期只依赖标准库（无运行时模块导入，环 0）。

运行：python3 tests/test_v343_underwater.py
"""
from __future__ import annotations

import ast
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))

from mk import underwater as uw                                      # noqa: E402

PASS, FAIL = [], []
HERE = Path(__file__).resolve().parent.parent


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


# ─────────────────────────── 规格与依赖 ───────────────────────────

def test_specs() -> None:
    print("\n─── 规格常量 ───")
    check("B1 max = 15 脉冲 / 62 B", uw.B1_MAX_PULSES == 15 and uw.B1_MAX_BYTES == 62)
    check("B2 = 8 槽 + 16×u64 = 1024 bit = 144 B",
          uw.B2_SLOTS == 8 and uw.B2_HDC_WORDS == 16 and uw.B2_HDC_BITS == 1024
          and uw.B2_BYTES == 144)
    check("B3 = 12 B（第二轮 <BBHHHBBH>）", uw.B3_BYTES == 12 and uw.B3_STRUCT.size == 12)
    check("B4 = 64 B（10 字段 + 54 保留）",
          uw.B4_BYTES == 64 and uw.B4_FIELDS == 10 and uw.B4_RESERVED_BYTES == 54
          and uw.B4_STRUCT.size == 10)
    check("B5 = 12 B", uw.B5_BYTES == 12 and uw.B5_STRUCT.size == 12)
    check("B5 环 4096 拍 = 49,152 B = 48 KiB",
          uw.B5_RING_CAPACITY == 4096 and uw.B5_RING_BYTES == 49152)

    tree = ast.parse((HERE / "core/mk/underwater.py").read_text(encoding="utf-8"))
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    check("加载期零环：只依赖标准库（__future__/struct/dataclasses）",
          mods <= {"__future__", "struct", "dataclasses"}, sorted(mods))


# ─────────────────────────── B1 ───────────────────────────

def test_b1() -> None:
    print("\n─── B1 感官增量包 ───")
    pulses = [uw.Pulse(1, 300, -5), (2, 65535, 127), (0, 0, -128)]
    b = uw.encode_b1(pulses, flags=7)
    check("B1 帧长 = 2 + 4k", len(b) == 2 + 4 * 3 == 14, len(b))
    f = uw.decode_b1(b)
    check("B1 flags 保留", f.flags == 7)
    check("B1 脉冲逐字段一致（含 delta 有符号边界 -128/127）",
          f.pulses == (uw.Pulse(1, 300, -5), uw.Pulse(2, 65535, 127),
                       uw.Pulse(0, 0, -128)))
    check("B1 decode→encode 逐字节相同", uw.encode_b1(f.pulses, flags=f.flags) == b)

    many = [(i % 256, i * 1000, i - 7) for i in range(15)]
    bmax = uw.encode_b1(many)
    check("B1 15 脉冲 = 62 B", len(bmax) == 62 and uw.decode_b1(bmax).pulses == tuple(
        uw.Pulse(*p) for p in many))
    check("B1 16 脉冲拒绝", raises(lambda: uw.encode_b1(many + [(0, 0, 0)]), uw.BusFormatError))

    check("B1 无脉冲无 flags = b''（静默）", uw.encode_b1([], 0) == b"" and uw.encode_b1() == b"")
    check("B1 空帧解码为空", uw.decode_b1(b"") == uw.B1Frame(0, ()))
    bflag = uw.encode_b1([], flags=3)
    check("B1 仅 flags 的 2 B 帧往返", len(bflag) == 2 and uw.decode_b1(bflag) == uw.B1Frame(3, ())
          and uw.encode_b1([], flags=3) == bflag)

    rng = random.Random(20261215)
    ok = True
    for _ in range(120):
        n = rng.randint(0, 15)
        ps = [uw.Pulse(rng.randint(0, 255), rng.randint(0, 65535),
                       rng.randint(-128, 127)) for _ in range(n)]
        fl = rng.randint(0, 255)
        enc = uw.encode_b1(ps, flags=fl)
        dec = uw.decode_b1(enc)
        if uw.encode_b1(dec.pulses, flags=dec.flags) != enc or dec.flags != fl:
            ok = False
            break
    check("B1 随机 120 帧往返逐字节一致", ok)

    check("B1 截断/错长/越界拒绝",
          raises(lambda: uw.decode_b1(b"\x01\x00\x00"), uw.BusFormatError)
          and raises(lambda: uw.decode_b1(b"\x00"), uw.BusFormatError)
          and raises(lambda: uw.decode_b1(b"\x10\x00"), uw.BusFormatError)
          and raises(lambda: uw.decode_b1(b"\x01\x00\x00\x00\x00"), uw.BusFormatError)
          and raises(lambda: uw.encode_b1([(256, 0, 0)]), uw.BusFormatError)
          and raises(lambda: uw.encode_b1([(0, 70000, 0)]), uw.BusFormatError)
          and raises(lambda: uw.encode_b1([(0, 0, 128)]), uw.BusFormatError))


# ─────────────────────────── B2 ───────────────────────────

def test_b2() -> None:
    print("\n─── B2 槽与 HDC 帧 ───")
    h = (1 << 1024) - 1
    b = uw.encode_b2([1, 0x7FFF, 0x8000, 0xFFFF], h)
    check("B2 帧长 144 B", len(b) == 144)
    f = uw.decode_b2(b)
    check("B2 槽位 8 个、尾部补 0 空槽",
          len(f.slots) == 8 and f.slots[:4] == (1, 0x7FFF, 0x8000, 0xFFFF)
          and f.slots[4:] == (0, 0, 0, 0))
    check("B2 1024-bit HDC 全 1 往返", f.hdc == h)
    check("B2 decode→encode 逐字节相同", uw.encode_b2(f.slots, f.hdc) == b)
    check("B2 空槽帧（全 0）往返", uw.decode_b2(uw.encode_b2([], 0)) == uw.B2Frame((0,) * 8, 0))
    check("B2 9 个槽 / HDC 越界拒绝",
          raises(lambda: uw.encode_b2([0] * 9), uw.BusFormatError)
          and raises(lambda: uw.encode_b2([], 1 << 1024), uw.BusFormatError)
          and raises(lambda: uw.encode_b2([], -1), uw.BusFormatError))
    check("B2 错长拒绝", raises(lambda: uw.decode_b2(b"\x00" * 143), uw.BusFormatError))

    rng = random.Random(20261215)
    ok = True
    for _ in range(120):
        raw = bytes(rng.randrange(256) for _ in range(144))
        if uw.encode_b2(uw.decode_b2(raw)) != raw:
            ok = False
            break
    check("B2 随机 120 帧任意字节往返逐字节一致", ok)


# ─────────────────────────── B3 ───────────────────────────

def test_b3() -> None:
    print("\n─── B3 Focus 字节码（12 B）───")
    ins = uw.B3Instr(opcode=uw.OP_SUBST,
                     flags=uw.FLAG_PINNED | uw.FLAG_INHIBIT,
                     dst=0x1234, src_a=0x0001, src_b=0x8001,
                     f=200, c=128, imm=0xBEEF)
    b = uw.encode_b3(ins)
    check("B3 帧长 12 B", len(b) == 12)
    check("B3 逐字段往返", uw.decode_b3(b) == ins)
    check("B3 decode→encode 逐字节相同", uw.encode_b3(uw.decode_b3(b)) == b)
    check("B3 关键字编码与 B3Instr 等价",
          uw.encode_b3(uw.OP_SUBST, uw.FLAG_PINNED | uw.FLAG_INHIBIT, 0x1234,
                       0x0001, 0x8001, 200, 128, 0xBEEF) == b)
    check("B3 默认 NOP 全 0 帧",
          uw.encode_b3(uw.OP_NOP) == b"\x00" * 12
          and uw.decode_b3(b"\x00" * 12).opcode == uw.OP_NOP)
    check("B3 保留 NOP + 9 原语齐（PACK/UNPACK/DIFF/ABSTRACT/SUBST/FETCH/ROLLOUT/PIN/HALT）",
          set(uw.OP_NAMES) == {uw.OP_NOP, uw.OP_PACK, uw.OP_UNPACK, uw.OP_DIFF,
                               uw.OP_ABSTRACT, uw.OP_SUBST, uw.OP_FETCH,
                               uw.OP_ROLLOUT, uw.OP_PIN, uw.OP_HALT}
          and len(uw.OP_NAMES) == 10)

    rng = random.Random(20261215)
    ok = True
    for _ in range(200):
        raw = bytes(rng.randrange(256) for _ in range(12))
        if uw.encode_b3(uw.decode_b3(raw)) != raw:
            ok = False
            break
    check("B3 随机 200 帧任意字节往返逐字节一致", ok)

    check("B3 越界/错长拒绝",
          raises(lambda: uw.encode_b3(256), uw.BusFormatError)
          and raises(lambda: uw.encode_b3(0, 0, 0, 0, 0, 256), uw.BusFormatError)
          and raises(lambda: uw.encode_b3(0, 0, 0, 0, 0, 0, 0, 70000), uw.BusFormatError)
          and raises(lambda: uw.decode_b3(b"\x00" * 11), uw.BusFormatError))


# ─────────────────────────── B4 ───────────────────────────

def test_b4() -> None:
    print("\n─── B4 全局体液场（64 B）───")
    fr = uw.B4Frame(tau_cost=-1.0, tau_control=0.5, tau_relation=0.25,
                    slow_cost=-0.125, slow_control=0.9921875,
                    slow_relation=-0.5, temperature=1.0,
                    cancel_threshold=0.5, lr=0.25, energy=0.75,
                    reserved=b"\x01\x02")
    b = uw.encode_b4(fr)
    check("B4 帧长 64 B", len(b) == 64)
    f = uw.decode_b4(b)
    check("B4 q7 端点：-1.0 可精确表示、+1.0 饱和 127/128",
          f.tau_cost == -1.0 and abs(f.temperature - 255 / 256) < 1e-12)
    check("B4 q7/q8 解码精确到 1/128、1/256",
          f.tau_control == 0.5 and f.tau_relation == 0.25
          and f.slow_cost == -0.125 and f.slow_control == 127 / 128
          and f.slow_relation == -0.5 and f.cancel_threshold == 0.5
          and f.lr == 0.25 and f.energy == 0.75)
    check("B4 保留区原样带回（补零到 54 B）",
          f.reserved[:2] == b"\x01\x02" and f.reserved[2:] == b"\x00" * 52)
    check("B4 decode→encode 逐字节相同", uw.encode_b4(f) == b)

    check("B4 越界饱和：±5 → -1.0 / 127/128；负数 q8 → 0",
          uw.decode_b4(uw.encode_b4(tau_cost=-5.0)).tau_cost == -1.0
          and uw.decode_b4(uw.encode_b4(tau_cost=5.0)).tau_cost == 127 / 128
          and uw.decode_b4(uw.encode_b4(energy=-3.0)).energy == 0.0)
    check("B4 保留区超长/非有限值拒绝",
          raises(lambda: uw.encode_b4(reserved=b"\x00" * 55), uw.BusFormatError)
          and raises(lambda: uw.encode_b4(tau_cost=float("nan")), uw.BusFormatError)
          and raises(lambda: uw.encode_b4(lr=float("inf")), uw.BusFormatError)
          and raises(lambda: uw.decode_b4(b"\x00" * 63), uw.BusFormatError))

    rng = random.Random(20261215)
    ok = True
    for _ in range(200):
        raw = bytes(rng.randrange(256) for _ in range(64))
        dec = uw.decode_b4(raw)
        if uw.encode_b4(dec) != raw:
            ok = False
            break
    check("B4 随机 200 帧任意字节 decode→encode 逐字节一致（含 -128）", ok)


# ─────────────────────────── B5 ───────────────────────────

def test_b5() -> None:
    print("\n─── B5 自指轨迹（12 B / 拍）───")
    ev = uw.B5Event(dt=65535, op=6, flags=1, focus_hash=0xDEADBEEF,
                    e_int=-128, cost=200, tau_dom=uw.TAU_DOM_RELATION, pad=0)
    b = uw.encode_b5(ev)
    check("B5 帧长 12 B", len(b) == 12)
    check("B5 逐字段往返（含 e_int=-128 / dt=65535 / hash=u32 满值）",
          uw.decode_b5(b) == ev)
    check("B5 decode→encode 逐字节相同", uw.encode_b5(uw.decode_b5(b)) == b)
    check("B5 关键字编码等价",
          uw.encode_b5(65535, 6, 1, 0xDEADBEEF, -128, 200,
                       uw.TAU_DOM_RELATION, 0) == b)

    rng = random.Random(20261215)
    ok = True
    for _ in range(200):
        raw = bytes(rng.randrange(256) for _ in range(12))
        if uw.encode_b5(uw.decode_b5(raw)) != raw:
            ok = False
            break
    check("B5 随机 200 帧任意字节往返逐字节一致", ok)

    check("B5 越界/错长拒绝",
          raises(lambda: uw.encode_b5(dt=70000), uw.BusFormatError)
          and raises(lambda: uw.encode_b5(focus_hash=1 << 32), uw.BusFormatError)
          and raises(lambda: uw.encode_b5(e_int=128), uw.BusFormatError)
          and raises(lambda: uw.decode_b5(b"\x00" * 13), uw.BusFormatError))


# ─────────────────────────── 冷边界 ───────────────────────────

def test_cold_decode() -> None:
    print("\n─── 冷边界反译（单向）───")
    d1 = uw.cold_decode("b1", uw.encode_b1([(1, 300, -5)], flags=2))
    check("cold_decode B1", d1["bus"] == "B1" and d1["pulses"] == [[1, 300, -5]]
          and d1["flags"] == 2)
    d2 = uw.cold_decode("B2", uw.encode_b2([1, 2], 5))
    check("cold_decode B2（hdc_hex 256 字符 = 1024 bit）",
          d2["bus"] == "B2" and len(d2["hdc_hex"]) == 256 and d2["slots"][:2] == [1, 2])
    b3 = uw.encode_b3(uw.OP_SUBST, uw.FLAG_PINNED, 1, 2, 3, 200, 128, 9)
    d3 = uw.cold_decode("b3", b3)
    check("cold_decode B3（op 名 / flags 名 / f,c 还原 0..1）",
          d3["op"] == "SUBST" and d3["flags"] == ["PINNED"]
          and abs(d3["f"] - 200 / 255) < 1e-9 and abs(d3["c"] - 128 / 255) < 1e-9
          and d3["imm"] == 9)
    d4 = uw.cold_decode("b4", uw.encode_b4(tau_cost=0.5, energy=0.5))
    check("cold_decode B4", d4["bus"] == "B4" and d4["tau_cost"] == 0.5
          and d4["energy"] == 0.5 and d4["reserved_len"] == 54)
    d5 = uw.cold_decode("b5", uw.encode_b5(dt=3, op=1, tau_dom=2))
    check("cold_decode B5（tau_dom 名）",
          d5["bus"] == "B5" and d5["tau_dom"] == "relation" and d5["dt"] == 3)
    check("cold_decode 未知总线拒绝", raises(lambda: uw.cold_decode("b9", b""), uw.BusFormatError))


# ─────────────────────────── 零文本白名单 ───────────────────────────

HOTPATH_WHITELIST = (
    "underwater.py", "kernel_pred.py", "kernel_focus.py", "kernel_homeo.py",
    "slot_bridge.py", "trace_relational.py", "reflexive.py", "wso_views.py",
)
FORBIDDEN_MODULES = {"json", "pickle", "yaml", "marshal", "shelve"}
FORBIDDEN_CALLS = {"dumps", "loads", "dump", "load"}
FORBIDDEN_STR_CALLS = {"str", "repr", "format", "ascii"}


def _scan_zero_text(path: Path) -> list:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in FORBIDDEN_MODULES:
                    bad.append("import " + a.name)
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in FORBIDDEN_MODULES:
                bad.append("from " + str(node.module))
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in FORBIDDEN_CALLS:
                bad.append("call ." + fn.attr)
        if isinstance(node, ast.FunctionDef) and (
                node.name.startswith("encode_") or node.name.startswith("decode_")):
            for sub in ast.walk(node):
                if isinstance(sub, ast.JoinedStr):
                    bad.append(node.name + ": f-string")
                if isinstance(sub, ast.Call):
                    fn = sub.func
                    if isinstance(fn, ast.Name) and fn.id in FORBIDDEN_STR_CALLS:
                        bad.append(node.name + ": " + fn.id + "()")
                    if isinstance(fn, ast.Attribute) and fn.attr == "format":
                        bad.append(node.name + ": .format()")
    return bad


def test_zero_text() -> None:
    print("\n─── 热路径零文本（白名单）───")
    base = ROOT / "core/mk"
    present = [base / n for n in HOTPATH_WHITELIST if (base / n).exists()]
    check("白名单首项 underwater.py 已存在", any(p.name == "underwater.py" for p in present),
          [p.name for p in present])
    for p in present:
        bad = _scan_zero_text(p)
        check(f"零文本扫描 {p.name}", not bad, bad[:4])
    # 白名单外存量（voice.py/cli.py 等）不在本闸门扫描范围——显式声明边界。
    check("白名单外文件不在此闸门范围（避免误伤存量 JSON）",
          "voice.py" not in HOTPATH_WHITELIST and "cli.py" not in HOTPATH_WHITELIST)


def main() -> int:
    for fn in (test_specs, test_b1, test_b2, test_b3, test_b4, test_b5,
               test_cold_decode, test_zero_text):
        fn()
    print(f"\nv343 水下暗网总线 B1–B5: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
