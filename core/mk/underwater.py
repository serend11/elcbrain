"""水下暗网五条二进制总线（v4 契约 §4 / v4.1 §5.0 / 第二轮校准）—— 热路径零文本。

本模块只做编解码与冷边界反译：不 import json / 字符串序列化，不 import 运行时其它
模块（加载期环 0，只依赖标准库）。全部结构小端、标准大小（`<`）。

| 总线 | 布局 | 字节 |
|---|---|---|
| B1 感官增量包 | `struct("<BB")` 头 + k×`struct("<BHb")` 脉冲 | 2+4k；k≤15（≤62 B）。k=0 且 flags=0 时发 `b""`（静默，95% 常规拍） |
| B2 槽与 HDC 帧 | `struct("<8H16Q")`：u16[8] 原型槽 + u64[16] 1024-bit BSC | 固定 144 B |
| B3 Focus 字节码 | `struct("<BBHHHBBH")`（第二轮 12 B 校准） | 固定 12 B / 步 |
| B4 全局体液场 | `struct("<6b4B")` + 54 B 保留 | 固定 64 B（1 条 cache line） |
| B5 自指轨迹 | `struct("<HBBIbBBB")` | 固定 12 B / 拍；4096 拍环 = 48 KiB |

V0 冻结约定（要改走反重力 SSOT 接口单）：
- **B2**：`0x0000` = 空槽（保留）；实体码本 `0x0001–0x7FFF`，算子码本 `0x8000–0xFFFF`。
  `hdc` 以 Python `int`（0 ≤ v < 2^1024）表示 1024-bit 二进制向量。
- **B3**：opcode：0 NOP（保留空指令）/ 1 PACK / 2 UNPACK / 3 DIFF / 4 ABSTRACT / 5 SUBST / 6 FETCH / 7 ROLLOUT / 8 PIN / 9 HALT（9 原语）。
  flags：`0x01 PINNED`、`0x02 INHIBIT`（其余位保留、原样往返）。
  `f/c` 为 u8 NARS 证据（0..255；冷边界 /255 还原 0..1）；`imm` u16。
- **B4** 定点：`int8 q7 = raw/128.0`（[-1.0, 0.9921875]）、`uint8 q8 = raw/256.0`
  （[0.0, 0.99609375]），1.0 饱和到最大码。槽位：`[0..2]` T=(τ_cost, τ_control, τ_relation)
  瞬时态、`[3..5]` 三条慢基线、`[6]` 温度、`[7]` 抵消/点火阈、`[8]` 学习率、`[9]` 能量、
  `[10..63]` 保留（编码写 0；解码原样带回，任意 64 B 帧 `encode(decode(x)) == x`）。
- **B5**：`tau_dom` 0=cost/1=control/2=relation/255=none；`e_int` 为有符号 int8。
- 所有 `decode_*` 只读字节、不写共享状态；`cold_decode` 是唯一允许输出人话文本的
  冷边界出口（单向，永不反写回内部）。
"""
from __future__ import annotations

import struct
from dataclasses import dataclass


class BusFormatError(ValueError):
    """帧长不符 / 字段越界 / 非有限值。"""


# ═══════════════════════════════════════════════════════════
#  边界与校验
# ═══════════════════════════════════════════════════════════

def _u8(value, name: str) -> int:
    v = int(value)
    if v < 0 or v > 255:
        raise BusFormatError(name + " out of u8 range")
    return v


def _i8(value, name: str) -> int:
    v = int(value)
    if v < -128 or v > 127:
        raise BusFormatError(name + " out of i8 range")
    return v


def _u16(value, name: str) -> int:
    v = int(value)
    if v < 0 or v > 0xFFFF:
        raise BusFormatError(name + " out of u16 range")
    return v


def _u32(value, name: str) -> int:
    v = int(value)
    if v < 0 or v > 0xFFFFFFFF:
        raise BusFormatError(name + " out of u32 range")
    return v


def _finite(value, name: str) -> float:
    v = float(value)
    if v != v or v in (float("inf"), float("-inf")):
        raise BusFormatError(name + " must be finite")
    return v


def _q7(value, name: str) -> int:
    """float → int8 q7（raw/128，[-1, 0.9921875]）。"""
    v = _finite(value, name)
    if v < -1.0:
        v = -1.0
    elif v > 1.0:
        v = 1.0
    q = int(round(v * 128.0))
    if q < -128:
        q = -128
    elif q > 127:
        q = 127
    return q


def _q8(value, name: str) -> int:
    """float → uint8 q8（raw/256，[0, 0.99609375]）。"""
    v = _finite(value, name)
    if v < 0.0:
        v = 0.0
    elif v > 1.0:
        v = 1.0
    q = int(round(v * 256.0))
    if q < 0:
        q = 0
    elif q > 255:
        q = 255
    return q


# ═══════════════════════════════════════════════════════════
#  B1 · 感官增量包
# ═══════════════════════════════════════════════════════════

B1_MAX_PULSES = 15
B1_MAX_BYTES = 62
B1_HEADER = struct.Struct("<BB")
B1_PULSE = struct.Struct("<BHb")


@dataclass(frozen=True)
class Pulse:
    channel: int
    patch: int
    delta: int


@dataclass(frozen=True)
class B1Frame:
    flags: int = 0
    pulses: tuple[Pulse, ...] = ()


def encode_b1(pulses=(), flags: int = 0) -> bytes:
    """脉冲序列 → B1 帧。无脉冲且 flags=0 → b""（静默；预测抵消的常规拍）。"""
    flags = _u8(flags, "flags")
    items = []
    for p in pulses:
        if isinstance(p, Pulse):
            ch, patch, delta = p.channel, p.patch, p.delta
        else:
            ch, patch, delta = p
        items.append(Pulse(_u8(ch, "channel"), _u16(patch, "patch"), _i8(delta, "delta")))
    n = len(items)
    if n > B1_MAX_PULSES:
        raise BusFormatError("B1 count > 15")
    if n == 0 and flags == 0:
        return b""
    out = bytearray(B1_HEADER.pack(n, flags))
    for p in items:
        out += B1_PULSE.pack(p.channel, p.patch, p.delta)
    return bytes(out)


def decode_b1(buf: bytes) -> B1Frame:
    data = bytes(buf)
    if not data:
        return B1Frame(flags=0, pulses=())
    if len(data) < 2:
        raise BusFormatError("B1 truncated header")
    count, flags = B1_HEADER.unpack_from(data, 0)
    if count > B1_MAX_PULSES:
        raise BusFormatError("B1 count > 15")
    if len(data) != 2 + 4 * count:
        raise BusFormatError("B1 length mismatch")
    pulses = tuple(B1_PULSE.unpack_from(data, 2 + 4 * i) for i in range(count))
    return B1Frame(flags=flags,
                   pulses=tuple(Pulse(c, p, d) for c, p, d in pulses))


# ═══════════════════════════════════════════════════════════
#  B2 · 槽与 HDC 帧
# ═══════════════════════════════════════════════════════════

B2_SLOTS = 8
B2_HDC_WORDS = 16
B2_HDC_BITS = B2_HDC_WORDS * 64          # 1024
B2_BYTES = 144
EMPTY_SLOT = 0x0000
B2_STRUCT = struct.Struct("<8H16Q")


@dataclass(frozen=True)
class B2Frame:
    slots: tuple[int, ...]              # 恒 8 个 u16（空槽 = 0x0000）
    hdc: int                            # 1024-bit 整数


def encode_b2(slots=(), hdc: int = 0) -> bytes:
    """B2Frame 或（活跃原型槽 ≤8 + 1024-bit HDC）→ 144 B。"""
    if isinstance(slots, B2Frame):
        slots, hdc = slots.slots, slots.hdc
    items = [_u16(s, "slot") for s in slots]
    if len(items) > B2_SLOTS:
        raise BusFormatError("B2 slots > 8")
    items += [EMPTY_SLOT] * (B2_SLOTS - len(items))
    h = int(hdc)
    if h < 0 or h >= (1 << B2_HDC_BITS):
        raise BusFormatError("HDC out of 1024-bit range")
    words = [(h >> (64 * i)) & 0xFFFFFFFFFFFFFFFF for i in range(B2_HDC_WORDS)]
    return B2_STRUCT.pack(*items, *words)


def decode_b2(buf: bytes) -> B2Frame:
    data = bytes(buf)
    if len(data) != B2_BYTES:
        raise BusFormatError("B2 frame must be 144 bytes")
    vals = B2_STRUCT.unpack(data)
    slots = tuple(int(v) for v in vals[:B2_SLOTS])
    hdc = 0
    for i, w in enumerate(vals[B2_SLOTS:]):
        hdc |= int(w) << (64 * i)
    return B2Frame(slots=slots, hdc=hdc)


# ═══════════════════════════════════════════════════════════
#  B3 · Focus 字节码（12 B，第二轮校准）
# ═══════════════════════════════════════════════════════════

B3_BYTES = 12
B3_STRUCT = struct.Struct("<BBHHHBBH")

OP_NOP = 0x00
OP_PACK = 0x01
OP_UNPACK = 0x02
OP_DIFF = 0x03
OP_ABSTRACT = 0x04
OP_SUBST = 0x05
OP_FETCH = 0x06
OP_ROLLOUT = 0x07
OP_PIN = 0x08
OP_HALT = 0x09

OP_NAMES = {
    OP_NOP: "NOP",
    OP_PACK: "PACK",
    OP_UNPACK: "UNPACK",
    OP_DIFF: "DIFF",
    OP_ABSTRACT: "ABSTRACT",
    OP_SUBST: "SUBST",
    OP_FETCH: "FETCH",
    OP_ROLLOUT: "ROLLOUT",
    OP_PIN: "PIN",
    OP_HALT: "HALT",
}

FLAG_PINNED = 0x01
FLAG_INHIBIT = 0x02


@dataclass(frozen=True)
class B3Instr:
    opcode: int = OP_NOP
    flags: int = 0
    dst: int = 0
    src_a: int = 0
    src_b: int = 0
    f: int = 0
    c: int = 0
    imm: int = 0


def encode_b3(opcode=OP_NOP, flags: int = 0, dst: int = 0, src_a: int = 0,
              src_b: int = 0, f: int = 0, c: int = 0, imm: int = 0) -> bytes:
    """B3Instr 或 8 个字段 → 12 B。字段顺序与 `<BBHHHBBH` 一致。"""
    if isinstance(opcode, B3Instr):
        ins = opcode
        opcode, flags, dst, src_a, src_b, f, c, imm = (
            ins.opcode, ins.flags, ins.dst, ins.src_a, ins.src_b,
            ins.f, ins.c, ins.imm)
    return B3_STRUCT.pack(
        _u8(opcode, "opcode"), _u8(flags, "flags"), _u16(dst, "dst"),
        _u16(src_a, "src_a"), _u16(src_b, "src_b"),
        _u8(f, "f"), _u8(c, "c"), _u16(imm, "imm"))


def decode_b3(buf: bytes) -> B3Instr:
    data = bytes(buf)
    if len(data) != B3_BYTES:
        raise BusFormatError("B3 instruction must be 12 bytes")
    return B3Instr(*B3_STRUCT.unpack(data))


# ═══════════════════════════════════════════════════════════
#  B4 · 全局体液场（64 B）
# ═══════════════════════════════════════════════════════════

B4_BYTES = 64
B4_RESERVED_BYTES = 54
B4_FIELDS = 10
B4_STRUCT = struct.Struct("<6b4B")

TAU_DOM_COST = 0
TAU_DOM_CONTROL = 1
TAU_DOM_RELATION = 2
TAU_DOM_NONE = 255


@dataclass(frozen=True)
class B4Frame:
    tau_cost: float = 0.0
    tau_control: float = 0.0
    tau_relation: float = 0.0
    slow_cost: float = 0.0
    slow_control: float = 0.0
    slow_relation: float = 0.0
    temperature: float = 0.0
    cancel_threshold: float = 0.0
    lr: float = 0.0
    energy: float = 0.0
    reserved: bytes = b""


def encode_b4(tau_cost=0.0, tau_control: float = 0.0, tau_relation: float = 0.0,
              slow_cost: float = 0.0, slow_control: float = 0.0,
              slow_relation: float = 0.0, temperature: float = 0.0,
              cancel_threshold: float = 0.0, lr: float = 0.0,
              energy: float = 0.0, reserved: bytes = b"") -> bytes:
    """B4Frame 或逐字段 → 64 B；前 6 个走 q7（int8），后 4 个走 q8（uint8）。"""
    if isinstance(tau_cost, B4Frame):
        fr = tau_cost
        tau_cost, tau_control, tau_relation = fr.tau_cost, fr.tau_control, fr.tau_relation
        slow_cost, slow_control, slow_relation = fr.slow_cost, fr.slow_control, fr.slow_relation
        temperature = fr.temperature
        cancel_threshold = fr.cancel_threshold
        lr, energy, reserved = fr.lr, fr.energy, fr.reserved
    head = B4_STRUCT.pack(
        _q7(tau_cost, "tau_cost"), _q7(tau_control, "tau_control"),
        _q7(tau_relation, "tau_relation"), _q7(slow_cost, "slow_cost"),
        _q7(slow_control, "slow_control"), _q7(slow_relation, "slow_relation"),
        _q8(temperature, "temperature"), _q8(cancel_threshold, "cancel_threshold"),
        _q8(lr, "lr"), _q8(energy, "energy"))
    tail = bytes(reserved)
    if len(tail) > B4_RESERVED_BYTES:
        raise BusFormatError("B4 reserved > 54 bytes")
    return head + tail + b"\x00" * (B4_RESERVED_BYTES - len(tail))


def decode_b4(buf: bytes) -> B4Frame:
    data = bytes(buf)
    if len(data) != B4_BYTES:
        raise BusFormatError("B4 field must be 64 bytes")
    vals = B4_STRUCT.unpack_from(data, 0)
    return B4Frame(
        tau_cost=vals[0] / 128.0, tau_control=vals[1] / 128.0,
        tau_relation=vals[2] / 128.0, slow_cost=vals[3] / 128.0,
        slow_control=vals[4] / 128.0, slow_relation=vals[5] / 128.0,
        temperature=vals[6] / 256.0, cancel_threshold=vals[7] / 256.0,
        lr=vals[8] / 256.0, energy=vals[9] / 256.0,
        reserved=data[B4_FIELDS:B4_BYTES])


# ═══════════════════════════════════════════════════════════
#  B5 · 自指轨迹环（12 B / 拍）
# ═══════════════════════════════════════════════════════════

B5_BYTES = 12
B5_RING_CAPACITY = 4096
B5_RING_BYTES = B5_RING_CAPACITY * B5_BYTES        # 49,152 B = 48 KiB
B5_STRUCT = struct.Struct("<HBBIbBBB")


@dataclass(frozen=True)
class B5Event:
    dt: int = 0
    op: int = 0
    flags: int = 0
    focus_hash: int = 0
    e_int: int = 0
    cost: int = 0
    tau_dom: int = TAU_DOM_NONE
    pad: int = 0


def encode_b5(dt=0, op: int = 0, flags: int = 0, focus_hash: int = 0,
              e_int: int = 0, cost: int = 0, tau_dom: int = TAU_DOM_NONE,
              pad: int = 0) -> bytes:
    """B5Event 或逐字段 → 12 B。"""
    if isinstance(dt, B5Event):
        ev = dt
        dt, op, flags, focus_hash = ev.dt, ev.op, ev.flags, ev.focus_hash
        e_int, cost, tau_dom, pad = ev.e_int, ev.cost, ev.tau_dom, ev.pad
    return B5_STRUCT.pack(
        _u16(dt, "dt"), _u8(op, "op"), _u8(flags, "flags"),
        _u32(focus_hash, "focus_hash"), _i8(e_int, "e_int"),
        _u8(cost, "cost"), _u8(tau_dom, "tau_dom"), _u8(pad, "pad"))


def decode_b5(buf: bytes) -> B5Event:
    data = bytes(buf)
    if len(data) != B5_BYTES:
        raise BusFormatError("B5 event must be 12 bytes")
    return B5Event(*B5_STRUCT.unpack(data))


# ═══════════════════════════════════════════════════════════
#  冷边界反译（唯一允许产出文本的出口；单向，永不反写回内部）
# ═══════════════════════════════════════════════════════════

def _b3_flag_names(flags: int) -> list:
    names = []
    if flags & FLAG_PINNED:
        names.append("PINNED")
    if flags & FLAG_INHIBIT:
        names.append("INHIBIT")
    rest = flags & ~(FLAG_PINNED | FLAG_INHIBIT)
    if rest:
        names.append("RESERVED_" + hex(rest))
    return names


def _b3_op_name(opcode: int) -> str:
    name = OP_NAMES.get(opcode)
    return name if name is not None else "OP_" + hex(opcode)


def _b5_tau_name(tau_dom: int) -> str:
    if tau_dom == TAU_DOM_COST:
        return "cost"
    if tau_dom == TAU_DOM_CONTROL:
        return "control"
    if tau_dom == TAU_DOM_RELATION:
        return "relation"
    if tau_dom == TAU_DOM_NONE:
        return "none"
    return "raw_" + hex(tau_dom)


def cold_decode(bus: str, buf: bytes) -> dict:
    """冷边界：字节帧 → 审计/人话字典。只读，单向；热路径不得调用。"""
    kind = str(bus).strip().lower()
    if kind == "b1":
        f = decode_b1(buf)
        return {"bus": "B1", "flags": f.flags,
                "pulses": [[p.channel, p.patch, p.delta] for p in f.pulses]}
    if kind == "b2":
        f = decode_b2(buf)
        return {"bus": "B2", "slots": list(f.slots),
                "hdc_hex": f.hdc.to_bytes(B2_HDC_WORDS * 8, "little").hex()}
    if kind == "b3":
        ins = decode_b3(buf)
        return {"bus": "B3", "opcode": ins.opcode, "op": _b3_op_name(ins.opcode),
                "flags": _b3_flag_names(ins.flags), "dst": ins.dst,
                "src_a": ins.src_a, "src_b": ins.src_b,
                "f": ins.f / 255.0, "c": ins.c / 255.0, "imm": ins.imm}
    if kind == "b4":
        f = decode_b4(buf)
        return {"bus": "B4", "tau_cost": f.tau_cost, "tau_control": f.tau_control,
                "tau_relation": f.tau_relation, "slow_cost": f.slow_cost,
                "slow_control": f.slow_control, "slow_relation": f.slow_relation,
                "temperature": f.temperature, "cancel_threshold": f.cancel_threshold,
                "lr": f.lr, "energy": f.energy,
                "reserved_len": len(f.reserved)}
    if kind == "b5":
        ev = decode_b5(buf)
        return {"bus": "B5", "dt": ev.dt, "op": ev.op, "flags": ev.flags,
                "focus_hash": ev.focus_hash, "e_int": ev.e_int, "cost": ev.cost,
                "tau_dom": _b5_tau_name(ev.tau_dom), "pad": ev.pad}
    raise BusFormatError("unknown bus kind: " + kind)


__all__ = [
    "BusFormatError",
    "Pulse", "B1Frame", "encode_b1", "decode_b1", "B1_MAX_PULSES", "B1_MAX_BYTES",
    "B2Frame", "encode_b2", "decode_b2", "B2_SLOTS", "B2_HDC_BITS", "B2_BYTES",
    "EMPTY_SLOT",
    "B3Instr", "encode_b3", "decode_b3", "B3_BYTES",
    "OP_NOP", "OP_PACK", "OP_UNPACK", "OP_DIFF", "OP_ABSTRACT", "OP_SUBST",
    "OP_FETCH", "OP_ROLLOUT", "OP_PIN", "OP_HALT",
    "OP_NAMES", "FLAG_PINNED", "FLAG_INHIBIT",
    "B4Frame", "encode_b4", "decode_b4", "B4_BYTES",
    "TAU_DOM_COST", "TAU_DOM_CONTROL", "TAU_DOM_RELATION", "TAU_DOM_NONE",
    "B5Event", "encode_b5", "decode_b5", "B5_BYTES",
    "B5_RING_CAPACITY", "B5_RING_BYTES",
    "cold_decode",
]
