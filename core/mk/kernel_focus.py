"""内核 ② · 唯一 Focus Canvas（V1 slice 1，2026-12-15，纯新增）。

对齐 SSOT §2 / §4 / §5 / §7 V1 与 v4.1 §5.2：
  · **4±1 常规竞争槽**（capacity 默认 4；允许 3..5，4±1）：按显著度竞争，满员时驱逐最弱
    常规槽（同显著度先驱逐更早入槽者，确定性）；
  · **1 个 Ring 0 保护的 PINNED 异常槽**：物理禁止 `INHIBIT` 驱逐（抛
    `PinnedProtectionError`）；必须靠 `PROBE` 实证消解，或显式 `SUSPEND` 挂起并
    产出一条 B5 自指轨迹事件（12 B，交 ④ 审视回避行为）；
  · 同 `(source, label)` 重复 admit = 更新显著度/详情，不占新槽；
  · 全部确定性：同样输入序列 → 同样 `snapshot()`；无墙钟、无随机、无 json 文本。

V1 范围说明：本文件是纯新增，不接线、不写库；`workspace` / `mind.wm` / `voice.wm`
的合并接线在 V1 slice 2（`cycle`/`resident` 接 `kernel_focus` 的 `admit/pin/tick`）。
"""
from __future__ import annotations

import hashlib
import zlib
from dataclasses import dataclass, field, replace

from . import underwater as _uw

CAPACITY = 4
MIN_CAPACITY = 3
MAX_CAPACITY = 5
REGULAR_RING = 1
PINNED_RING = 0

# B5 op/flags（V4 冻结前的占位码；冷边界可辨）
B5_OP_SUSPEND_PINNED = 0x05
B5_FLAG_PINNED_SUSPEND = 0x01


class PinnedProtectionError(RuntimeError):
    """试图 INHIBIT 驱逐 Ring 0 的 PINNED 异常槽。"""


class PinnedOccupiedError(RuntimeError):
    """PINNED 槽已被另一个异常占用（只能先 PROBE 或 SUSPEND 释放）。"""


class InvalidResolveError(ValueError):
    """非法消解：未知方法 / 无 PINNED / PROBE 缺实证。"""


def slot_id_of(source, label) -> str:
    """稳定槽 ID：sha1(source|label)[:12]（跨进程确定）。"""
    raw = (str(source) + "|" + str(label)).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def focus_hash_of(slot_id) -> int:
    """B5.focus_hash：u32 稳定哈希（crc32）。"""
    return zlib.crc32(str(slot_id).encode("utf-8")) & 0xFFFFFFFF


def _finite_salience(value) -> float:
    v = float(value)
    if v != v or v in (float("inf"), float("-inf")):
        raise ValueError("salience must be finite")
    return v


@dataclass(frozen=True)
class FocusSlot:
    slot_id: str
    source: str
    label: str
    salience: float
    ring: int
    seq: int
    detail: dict = field(default_factory=dict)


class FocusCanvas:
    """唯一焦点画布：常规槽 ≤capacity 个 + PINNED 异常槽 1 个。"""

    def __init__(self, capacity: int = CAPACITY):
        cap = int(capacity)
        if cap < MIN_CAPACITY or cap > MAX_CAPACITY:
            raise ValueError("capacity must be within 3..5")
        self.capacity = cap
        self._regular: list[FocusSlot] = []
        self._pinned: FocusSlot | None = None
        self._seq = 0
        self._tick = 0
        self._pin_tick = 0
        self.evictions = 0
        self.inhibit_attempts = 0
        self.suspends = 0

    # ── 内部 ────────────────────────────────────────────────
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    @staticmethod
    def _rec(s: FocusSlot | None) -> dict | None:
        if s is None:
            return None
        return {"slot_id": s.slot_id, "source": s.source, "label": s.label,
                "salience": s.salience, "ring": s.ring, "seq": s.seq}

    # ── 时间 ────────────────────────────────────────────────
    def tick(self, n: int = 1) -> int:
        """推进内部拍计数（只用于 PINNED 挂起时的 dt）。"""
        self._tick += int(n)
        return self._tick

    # ── 竞争入槽 ────────────────────────────────────────────
    def admit(self, source, label, salience, detail: dict | None = None) -> FocusSlot | None:
        """常规槽竞争入槽。返回最终留在画布里的槽；被淘汰/没入槽返回 None。"""
        sal = _finite_salience(salience)
        sid = slot_id_of(source, label)
        det = dict(detail) if detail else {}
        if self._pinned is not None and self._pinned.slot_id == sid:
            merged = dict(self._pinned.detail)
            merged.update(det)
            self._pinned = replace(self._pinned, salience=sal, detail=merged)
            return self._pinned
        for i, s in enumerate(self._regular):
            if s.slot_id == sid:
                merged = dict(s.detail)
                merged.update(det)
                ns = replace(s, salience=sal, detail=merged)
                self._regular[i] = ns
                return ns
        slot = FocusSlot(sid, str(source), str(label), sal, REGULAR_RING,
                         self._next_seq(), det)
        self._regular.append(slot)
        if len(self._regular) > self.capacity:
            victim = min(self._regular, key=lambda x: (x.salience, x.seq))
            self._regular.remove(victim)
            self.evictions += 1
        return slot if slot in self._regular else None

    # ── PINNED 异常槽（Ring 0）────────────────────────────────
    def pin(self, source, label, salience: float = 1.0,
            detail: dict | None = None) -> FocusSlot:
        """占用 PINNED 异常槽（同 key 可更新；被别的异常占用则拒绝）。"""
        sid = slot_id_of(source, label)
        if self._pinned is not None and self._pinned.slot_id != sid:
            raise PinnedOccupiedError("pinned slot already occupied")
        self._regular = [s for s in self._regular if s.slot_id != sid]
        self._pinned = FocusSlot(sid, str(source), str(label),
                                 _finite_salience(salience), PINNED_RING,
                                 self._next_seq(), dict(detail) if detail else {})
        self._pin_tick = self._tick
        return self._pinned

    def inhibit(self, slot_id) -> bool:
        """驱逐常规槽；对 PINNED 物理拒绝（先计数再抛）。"""
        sid = str(slot_id)
        if self._pinned is not None and self._pinned.slot_id == sid:
            self.inhibit_attempts += 1
            raise PinnedProtectionError("INHIBIT refused on PINNED slot")
        for i, s in enumerate(self._regular):
            if s.slot_id == sid:
                del self._regular[i]
                return True
        return False

    def resolve_pinned(self, method: str = "PROBE", *, evidence=None,
                       op: int = B5_OP_SUSPEND_PINNED,
                       tau_dom: int = _uw.TAU_DOM_NONE,
                       cost: int = 0, e_int: int = 0):
        """消解 PINNED：`PROBE`（必须带实证，返回 True）或 `SUSPEND`（返回 B5Event）。"""
        if self._pinned is None:
            raise InvalidResolveError("no pinned slot")
        m = str(method).upper()
        slot = self._pinned
        if m == "PROBE":
            if evidence is None or evidence == "" or evidence == []:
                raise InvalidResolveError("PROBE resolution requires evidence")
            self._pinned = None
            return True
        if m == "SUSPEND":
            self._pinned = None
            self.suspends += 1
            dt = max(0, min(65535, self._tick - self._pin_tick))
            return _uw.B5Event(
                dt=dt, op=int(op), flags=B5_FLAG_PINNED_SUSPEND,
                focus_hash=focus_hash_of(slot.slot_id),
                e_int=max(-128, min(127, int(e_int))),
                cost=max(0, min(255, int(cost))),
                tau_dom=max(0, min(255, int(tau_dom))), pad=0)
        raise InvalidResolveError("method must be PROBE or SUSPEND")

    # ── 只读视图 ────────────────────────────────────────────
    def regular(self) -> tuple:
        return tuple(self._regular)

    def pinned(self) -> FocusSlot | None:
        return self._pinned

    def __len__(self) -> int:
        return len(self._regular) + (1 if self._pinned is not None else 0)

    def has(self, slot_id) -> bool:
        sid = str(slot_id)
        return any(s.slot_id == sid for s in self._regular) or (
            self._pinned is not None and self._pinned.slot_id == sid)

    def snapshot(self) -> dict:
        """确定性快照（字典，供审计/测试；不含 json 序列化）。"""
        return {"capacity": self.capacity, "tick": self._tick,
                "evictions": self.evictions,
                "inhibit_attempts": self.inhibit_attempts,
                "suspends": self.suspends,
                "regular": [self._rec(s) for s in self._regular],
                "pinned": self._rec(self._pinned)}

    # ── 持久化（V1 slice5：one-shot 跨拍重建；纯 dict，不含文本序列化）──
    def to_state(self) -> dict:
        """可落 kv 的完整状态（常规槽 + PINNED + 计数 + seq/pin_tick）。"""
        def _row(s: FocusSlot):
            return {"source": s.source, "label": s.label,
                    "salience": s.salience, "seq": s.seq,
                    "detail": dict(s.detail)}
        return {"capacity": self.capacity, "tick": self._tick,
                "seq": self._seq, "pin_tick": self._pin_tick,
                "evictions": self.evictions,
                "inhibit_attempts": self.inhibit_attempts,
                "suspends": self.suspends,
                "regular": [_row(s) for s in self._regular],
                "pinned": None if self._pinned is None else _row(self._pinned)}

    @classmethod
    def from_state(cls, state: dict | None) -> "FocusCanvas":
        """从 `to_state()` 的 dict 重建（坏数据安全退回空画布）。"""
        st = state if isinstance(state, dict) else {}
        try:
            cap = int(st.get("capacity") or CAPACITY)
            c = cls(cap)
        except (TypeError, ValueError):
            c = cls(CAPACITY)
        try:
            c._tick = max(0, int(st.get("tick") or 0))
            c._seq = max(0, int(st.get("seq") or 0))
            c._pin_tick = max(0, int(st.get("pin_tick") or 0))
            c.evictions = max(0, int(st.get("evictions") or 0))
            c.inhibit_attempts = max(0, int(st.get("inhibit_attempts") or 0))
            c.suspends = max(0, int(st.get("suspends") or 0))
            reg = []
            for row in (st.get("regular") or ()):
                if not isinstance(row, dict) or not row.get("source"):
                    continue
                src, lab = str(row["source"]), str(row.get("label") or "")
                reg.append(FocusSlot(slot_id_of(src, lab), src, lab,
                                     _finite_salience(row.get("salience") or 0.0),
                                     REGULAR_RING, int(row.get("seq") or 0),
                                     dict(row.get("detail") or {})))
            c._regular = reg[-c.capacity:] if c.capacity else []
            pin = st.get("pinned")
            if isinstance(pin, dict) and pin.get("source"):
                src, lab = str(pin["source"]), str(pin.get("label") or "")
                c._pinned = FocusSlot(slot_id_of(src, lab), src, lab,
                                      _finite_salience(pin.get("salience") or 0.0),
                                      PINNED_RING, int(pin.get("seq") or 0),
                                      dict(pin.get("detail") or {}))
        except Exception:                                   # noqa: BLE001
            pass
        return c


def run_b3(program, regs=None, *, max_steps: int = 3,
           rollout_fn=None, canvas=None) -> dict:
    """B3 最小执行器（无语义代数原语，确定性，最多 max_steps 步）。

    program 可为 `B3Instr` 序列或 12 B 对齐字节串。寄存器是 `dict[int,int]`
    （u16 槽号 → 整数），纯代数运算不携带任何人类语义：
      PACK:  (a&0xFFFF)<<16 | (b&0xFFFF)
      UNPACK: imm 低位 0 → 高 16 位；1 → 低 16 位
      DIFF:  a ^ b
      ABSTRACT: a >> 4（丢弃低位细粒度）
      SUBST: a == 0 时取 b，否则取 a（空槽代换）
      FETCH: dst = imm
      ROLLOUT: 调用 rollout_fn(a, imm)（无回调则恒等；记录分支数）
      PIN: 把 src_a 钉入 FocusCanvas PINNED（需要 canvas）
      HALT: 停止
    """
    if isinstance(program, (bytes, bytearray)):
        data = bytes(program)
        if len(data) % _uw.B3_BYTES:
            raise ValueError("B3 program must be 12-byte aligned")
        instrs = [_uw.decode_b3(data[i:i + _uw.B3_BYTES])
                  for i in range(0, len(data), _uw.B3_BYTES)]
    else:
        instrs = list(program or ())
    R = dict(regs or {})
    steps = 0
    halted = False
    branches = 0
    limit = max(0, int(max_steps))
    for ins in instrs:
        if steps >= limit:
            break
        steps += 1
        op = ins.opcode
        a = int(R.get(ins.src_a, 0))
        b = int(R.get(ins.src_b, 0))
        if op == _uw.OP_NOP:
            pass
        elif op == _uw.OP_PACK:
            R[ins.dst] = ((a & 0xFFFF) << 16) | (b & 0xFFFF)
        elif op == _uw.OP_UNPACK:
            R[ins.dst] = ((a >> 16) & 0xFFFF) if (ins.imm & 1) == 0 else (a & 0xFFFF)
        elif op == _uw.OP_DIFF:
            R[ins.dst] = (a ^ b) & 0xFFFFFFFF
        elif op == _uw.OP_ABSTRACT:
            R[ins.dst] = (a >> 4) & 0xFFFF
        elif op == _uw.OP_SUBST:
            R[ins.dst] = b if a == 0 else a
        elif op == _uw.OP_FETCH:
            R[ins.dst] = int(ins.imm)
        elif op == _uw.OP_ROLLOUT:
            branches += 1
            R[ins.dst] = ((int(rollout_fn(a, ins.imm)) if callable(rollout_fn)
                           else a) & 0xFFFF)
        elif op == _uw.OP_PIN:
            if canvas is None:
                raise ValueError("PIN requires a FocusCanvas")
            canvas.pin("b3", str(ins.src_a),
                       max(0.0, min(1.0, float(ins.f) / 255.0)),
                       {"imm": int(ins.imm)})
        elif op == _uw.OP_HALT:
            halted = True
            break
        else:
            raise ValueError(f"unknown B3 opcode {op}")
    return {"regs": R, "steps": steps, "halted": halted, "branches": branches}


__all__ = [
    "CAPACITY", "MIN_CAPACITY", "MAX_CAPACITY", "REGULAR_RING", "PINNED_RING",
    "B5_OP_SUSPEND_PINNED", "B5_FLAG_PINNED_SUSPEND",
    "PinnedProtectionError", "PinnedOccupiedError", "InvalidResolveError",
    "slot_id_of", "focus_hash_of", "FocusSlot", "FocusCanvas", "run_b3",
]
