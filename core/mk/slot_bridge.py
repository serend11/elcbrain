"""V2a · 槽桥最小版（SSOT §7 / §7.1，纯 numpy + stdlib）。

职责（只做 SSOT 要求的四件事，无新抽象层）：
  1. FSQ 有限标量量化：`M=16` 连续对象槽 [16,64] → 低比特整数 + 去量化槽；
  2. 原型码本 PrototypeBook（叠层不删库）：ACTIVE/SPLIT 状态 + parent_id；
     分裂只把父标 SPLIT、加两个 ACTIVE 子原型（父质心保留 → 旧边界不掉分）；
  3. 双峰招魂软分裂：对一个原型的样本做确定性 2-means，峰距/簇内比 ≥ 阈值时
     软分裂为两个子原型（合成双峰单测见 v350）；
  4. B2 帧：显著性 Top-8 离散原型 ID → `u16[8]` + 1024-bit HDC（`underwater.encode_b2`）。
持久化走 schema v45 的 `v4_prototype` 表；模块内零 json/pickle 文本。
"""
from __future__ import annotations

import numpy as np

from . import hdc as _hdc
from . import underwater as _uw

SLOT_DIM = 64
M_SLOTS = 16
TOP_K = 8
FSQ_LEVELS = 5
FSQ_HALF = FSQ_LEVELS // 2
BIMODAL_SEP_RATIO = 2.0      # between/within 距离比 ≥ 该值才算双峰
BIMODAL_MIN_CLUSTER = 3

# B2 槽号双通道（B2 约定：0x0000 空槽；实体 0x0001–0x7FFF；算子 0x8000–0xFFFF）
ENT_MIN, ENT_MAX = 0x0001, 0x7FFF
OP_MIN, OP_MAX = 0x8000, 0xFFFF
# 四信号阈值（工程要求链路 6；阈值先冻结为常量，后续可由 B4/配置覆盖）
NARS_MIN_EVIDENCE = 20
NARS_CONFLICT_C = 0.65
O_FEEDBACK_TRIGGER = 0.75
MI_TRIGGER = 0.10


def fsq_quantize(slots, mask=None, levels: int = FSQ_LEVELS) -> dict:
    """逐维 FSQ：tanh 压到 (-1,1) → 均匀 L 级取整；返回整数码与去量化槽。"""
    lv = int(levels)
    if lv < 3 or lv % 2 == 0:
        raise ValueError("FSQ levels must be an odd integer >= 3")
    half = lv // 2
    x = np.asarray(slots, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != SLOT_DIM:
        raise ValueError(f"slots must be [N,{SLOT_DIM}]")
    m = np.ones((x.shape[0],), dtype=bool) if mask is None else (
        np.asarray(mask, dtype=np.float32).reshape(-1)[:x.shape[0]] > 0.5)
    bounded = np.tanh(np.where(np.isfinite(x), x, 0.0))
    codes = np.clip(np.rint(bounded * half), -half, half).astype(np.int8)
    codes[~m] = 0
    deq = (codes.astype(np.float32) / float(half)).astype(np.float32)
    return {"codes": codes, "dequant": deq, "levels": lv, "mask": m}


def _unit(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(a))
    return (a / n).astype(np.float32) if n > 1e-8 else a


def bimodal_split(samples, *, min_cluster: int = BIMODAL_MIN_CLUSTER,
                  sep_ratio: float = BIMODAL_SEP_RATIO,
                  iters: int = 5):
    """确定性 2-means：样本显著双峰时返回 (centroid_a, centroid_b)，否则 None。"""
    X = np.asarray(samples, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != SLOT_DIM:
        raise ValueError(f"samples must be [N,{SLOT_DIM}]")
    n = int(X.shape[0])
    if n < 2 * max(1, int(min_cluster)):
        return None
    d0 = np.sum((X - X[0]) ** 2, axis=1)
    j = int(np.argmax(d0))
    if float(d0[j]) < 1e-12:
        return None
    c0, c1 = X[0].copy(), X[j].copy()
    labels = None
    for _ in range(max(1, int(iters))):
        d_a = np.sum((X - c0) ** 2, axis=1)
        d_b = np.sum((X - c1) ** 2, axis=1)
        new = (d_b < d_a).astype(np.int32)       # 平票归 a → 确定性
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        m0, m1 = labels == 0, labels == 1
        if not np.any(m0) or not np.any(m1):
            return None
        c0 = X[m0].mean(axis=0).astype(np.float32)
        c1 = X[m1].mean(axis=0).astype(np.float32)
    if labels is None:
        return None
    m0, m1 = labels == 0, labels == 1
    if int(m0.sum()) < min_cluster or int(m1.sum()) < min_cluster:
        return None
    between = float(np.linalg.norm(c0 - c1))
    within0 = float(np.linalg.norm(X[m0] - c0, axis=1).mean())
    within1 = float(np.linalg.norm(X[m1] - c1, axis=1).mean())
    within = max(1e-8, 0.5 * (within0 + within1))
    if between / within < float(sep_ratio):
        return None
    return _unit(c0), _unit(c1)


class PrototypeBook:
    """原型码本（双通道，叠层不删库）：

    - 实体属性码本 id ∈ 0x0001–0x7FFF；
    - 因果算子码本 id ∈ 0x8000–0xFFFF；
    - 状态 ACTIVE / SUSPECT / SPLIT（分裂保留父条目 + scope_scar，不删库）。
    """

    def __init__(self):
        self.protos: dict[int, dict] = {}
        self._next_ent = ENT_MIN
        self._next_op = OP_MIN

    def add(self, centroid, *, kind: str = "ent", parent_id: int = 0,
            state: str = "ACTIVE", meta: str = "",
            scope_scar: str = "") -> int:
        c = np.asarray(centroid, dtype=np.float32).reshape(-1).copy()
        if c.shape[0] != SLOT_DIM:
            raise ValueError(f"centroid must have dim {SLOT_DIM}")
        kk = "op" if str(kind).lower() in ("op", "operator", "opcode") else "ent"
        if kk == "op":
            pid = self._next_op
            if pid > OP_MAX:
                raise ValueError("op prototype id space exhausted")
            self._next_op += 1
        else:
            pid = self._next_ent
            if pid > ENT_MAX:
                raise ValueError("ent prototype id space exhausted")
            self._next_ent += 1
        self.protos[pid] = {
            "id": pid, "kind": kk, "parent_id": int(parent_id or 0),
            "state": str(state), "centroid": c, "meta": str(meta or ""),
            "scope_scar": str(scope_scar or ""), "suspect_signals": [],
        }
        return pid

    @staticmethod
    def is_op_id(pid: int) -> bool:
        return OP_MIN <= int(pid) <= OP_MAX

    def active_ids(self, kind: str | None = None) -> list[int]:
        want = None if kind is None else (
            "op" if str(kind).lower() in ("op", "operator", "opcode") else "ent")
        return sorted(pid for pid, p in self.protos.items()
                      if p["state"] == "ACTIVE"
                      and (want is None or p["kind"] == want))

    def suspect(self, pid: int, *, residual_bimodal: bool = False,
                nars=None, o_feedback=None, high_precision_mi=None) -> list[str]:
        """四信号判定：任一命中 → 标 SUSPECT（等待招魂/软分裂）。

        1) 残差稳定双峰；2) NARS 高证据强矛盾（n≥20 且 c>0.65）；
        3) 高可靠度 O 反向反馈（≥0.75）；4) 高精度招魂互信息（≥0.10）。
        返回命中信号名列表（未命中返回 []，状态不变）。
        """
        p = self.protos.get(int(pid))
        if p is None:
            raise KeyError(f"unknown prototype {pid}")
        if p["state"] != "ACTIVE":
            return []
        sig = []
        if residual_bimodal:
            sig.append("residual_bimodal")
        if nars is not None:
            try:
                n_ev, c_ev = int(nars[0]), float(nars[1])
            except (TypeError, ValueError, IndexError):
                n_ev, c_ev = 0, 0.0
            if n_ev >= NARS_MIN_EVIDENCE and c_ev > NARS_CONFLICT_C:
                sig.append("nars_conflict")
        if o_feedback is not None:
            try:
                of = 1.0 if o_feedback is True else float(o_feedback)
            except (TypeError, ValueError):
                of = 0.0
            if of >= O_FEEDBACK_TRIGGER:
                sig.append("o_feedback")
        if high_precision_mi is not None:
            try:
                mi = float(high_precision_mi)
            except (TypeError, ValueError):
                mi = 0.0
            if mi >= MI_TRIGGER:
                sig.append("high_precision_mi")
        if not sig:
            return []
        p["state"] = "SUSPECT"
        p["suspect_signals"] = list(sig)
        return sig

    def assign(self, slots, mask=None, top_k: int = TOP_K, *,
               kind: str | None = None) -> np.ndarray:
        """显著度 Top-K 离散原型 ID（u16[8]，空槽补 0）；可按 kind 分通道。"""
        out = np.zeros((max(0, int(top_k)),), dtype=np.uint16)
        S = np.asarray(slots, dtype=np.float32).reshape(-1, SLOT_DIM)
        m = np.ones((S.shape[0],), dtype=bool) if mask is None else (
            np.asarray(mask, dtype=np.float32).reshape(-1)[:S.shape[0]] > 0.5)
        act = self.active_ids(kind)
        if not np.any(m) or not act:
            return out
        Sm = S[m]
        sn = np.maximum(1e-8, np.linalg.norm(Sm, axis=1))
        scored = []
        for pid in act:
            cen = _unit(self.protos[pid]["centroid"])
            sims = (Sm @ cen) / sn
            scored.append((float(np.max(sims)), pid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        pick = [pid for _s, pid in scored[:len(out)]]
        out[:len(pick)] = np.asarray(pick, dtype=np.uint16)
        return out

    def split_if_bimodal(self, pid: int, samples, *,
                         min_cluster: int = BIMODAL_MIN_CLUSTER,
                         sep_ratio: float = BIMODAL_SEP_RATIO,
                         scope_scar: str = ""):
        """双峰招魂软分裂：父 → SPLIT + scope_scar，新增两个 ACTIVE 子原型。"""
        parent = self.protos.get(int(pid))
        if parent is None:
            raise KeyError(f"unknown prototype {pid}")
        if parent["state"] in ("SPLIT", "DEAD"):
            return None                   # 已分裂/退役：不重复分裂
        got = bimodal_split(samples, min_cluster=min_cluster, sep_ratio=sep_ratio)
        if got is None:
            return None
        ca, cb = got
        parent["state"] = "SPLIT"
        parent["scope_scar"] = str(scope_scar or "bimodal_residual")
        a = self.add(ca, kind=parent["kind"], parent_id=int(pid))
        b = self.add(cb, kind=parent["kind"], parent_id=int(pid))
        return a, b


def b2_frame(slots, mask=None, *, book: PrototypeBook | None = None,
             top_k: int = TOP_K, kind: str | None = None) -> dict:
    """槽桥输出 → (proto_ids u16[8], hdc bits, B2 144B 帧)。

    无码本时退化为槽下标映射（masked slot index+1，仍在 0x0001..0x7FFF）。
    """
    S = np.asarray(slots, dtype=np.float32).reshape(-1, SLOT_DIM)
    m = np.ones((S.shape[0],), dtype=bool) if mask is None else (
        np.asarray(mask, dtype=np.float32).reshape(-1)[:S.shape[0]] > 0.5)
    k = max(1, int(top_k))
    if book is not None and book.active_ids(kind):
        ids = book.assign(S, m, top_k=k, kind=kind)
    else:
        ids = np.zeros((k,), dtype=np.uint16)
        idx = np.where(m)[0]
        if idx.size:
            norms = np.linalg.norm(S[idx], axis=1)
            order = np.lexsort((idx, -norms))[:k]
            ids[:len(order)] = (idx[order] + 1).astype(np.uint16)
    nz = [int(x) for x in ids if int(x) != 0]
    bits = _hdc.bsc_bundle([_hdc.bsc_atom(f"proto:{p}") for p in nz]) if nz else 0
    raw = _uw.encode_b2(slots=[int(x) for x in ids], hdc=bits)
    return {"proto_ids": ids, "hdc": int(bits), "b2": raw}


def save_book(k, book: PrototypeBook, at: str = "") -> int:
    """原型码本落 schema v45 `v4_prototype`（叠层不删库，UPSERT 覆盖）。"""
    n = 0
    for pid, p in sorted(book.protos.items()):
        k.db.execute(
            "INSERT OR REPLACE INTO v4_prototype"
            "(slot_id,kind,parent_id,state,centroid,meta,born_at,updated_at,"
            "scope_scar) VALUES(?,?,?,?,?,?,?,?,?)",
            (str(pid), p["kind"], str(p["parent_id"] or ""), p["state"],
             np.asarray(p["centroid"], dtype=np.float32).tobytes(),
             str(p.get("meta") or ""),
             str(p.get("born_at") or at), str(at),
             str(p.get("scope_scar") or "")))
        n += 1
    k.db.commit()
    return n


def load_book(k) -> PrototypeBook:
    """从 `v4_prototype` 重建码本（保留 SPLIT 父条目与 parent_id）。"""
    book = PrototypeBook()
    try:
        rows = k.db.execute(
            "SELECT slot_id,kind,parent_id,state,centroid,meta,born_at,scope_scar "
            "FROM v4_prototype ORDER BY CAST(slot_id AS INTEGER)").fetchall()
    except Exception:                                      # 老 v45 库尚未补列
        rows = k.db.execute(
            "SELECT slot_id,kind,parent_id,state,centroid,meta,born_at,'' "
            "AS scope_scar FROM v4_prototype ORDER BY CAST(slot_id AS INTEGER)"
        ).fetchall()
    max_ent, max_op = 0, 0
    for r in rows:
        try:
            pid = int(r["slot_id"])
        except (TypeError, ValueError):
            continue
        raw = r["centroid"]
        if not raw:
            continue
        c = np.frombuffer(bytes(raw), dtype=np.float32)
        if c.shape[0] != SLOT_DIM:
            continue
        book.protos[pid] = {
            "id": pid, "kind": str(r["kind"] or "ent"),
            "parent_id": int(r["parent_id"] or 0) if str(r["parent_id"] or "").isdigit() else 0,
            "state": str(r["state"] or "ACTIVE"),
            "centroid": c.astype(np.float32).copy(),
            "meta": str(r["meta"] or ""),
            "born_at": str(r["born_at"] or ""),
            "scope_scar": str(r["scope_scar"] or ""),
            "suspect_signals": [],
        }
        if OP_MIN <= pid <= OP_MAX:
            max_op = max(max_op, pid)
        else:
            max_ent = max(max_ent, pid)
    book._next_ent = max(ENT_MIN, max_ent + 1)
    book._next_op = max(OP_MIN, max_op + 1)
    return book


__all__ = ["SLOT_DIM", "M_SLOTS", "TOP_K", "FSQ_LEVELS", "FSQ_HALF",
           "BIMODAL_SEP_RATIO", "BIMODAL_MIN_CLUSTER",
           "ENT_MIN", "ENT_MAX", "OP_MIN", "OP_MAX",
           "NARS_MIN_EVIDENCE", "NARS_CONFLICT_C",
           "O_FEEDBACK_TRIGGER", "MI_TRIGGER",
           "fsq_quantize", "bimodal_split", "PrototypeBook",
           "b2_frame", "save_book", "load_book"]
