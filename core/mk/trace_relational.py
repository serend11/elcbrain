"""V2a · 关系底座 + EncoderProtocol（SSOT §7.1 冻结实现，纯 numpy）。

契约（G0 冻结，训练侧直接 import 同一实现做 golden 校验）：
    EncoderProtocol
        dim        = 128     # z = [z_ent(64) || z_rel(64)]
        max_slots  = 16      # 连续对象槽 M=16（→ 显著性 Top-8 → B2 u16[8]）
        encode(obs) -> {"z": f32[128], "slots": f32[16,64],
                        "slot_mask": bool[16], "delta_hat": f32[128],
                        "proto_ids": u16[8]}
        step(z, action_sem, delta_hat=None) -> {"z_next_hat": f32[128],
                                                "sigma_hat": f32[128]}

`DeterministicRelationalEncoder` 是 V2a 的保底实现（`encoder_impl="z_det"`）：
  · 观测实体（数值特征）经固定随机投影成 64 维对象槽（无语义先验、零训练）；
  · `z_ent` = 掩码槽均值；`z_rel` = 槽两两逐元素乘积均值再经固定投影（关系绑定）；
  · `delta_hat` = 固定线性头的 tanh 残差预测（V2a 线性/快权重口径）；
  · `proto_ids` = 掩码槽显著度（范数）Top-8 下标，补 0 到 8（u16）。
全部确定性：同输入 → 逐位同输出；无文本、无 torch、无加载期环。
"""
from __future__ import annotations

import numpy as np

DIM = 128
Z_ENT = 64
Z_REL = 64
MAX_SLOTS = 16
SLOT_DIM = 64
A_SEM = 32
PROTO_TOP_K = 8

# 动作语义 one-hot 分段：9 动词 + 7 效果 + 6 选择器 + 9 参数 + 1 零填充 = 32
N_VERB, N_EFF, N_SEL, N_ARG = 9, 7, 6, 9

_CACHE: dict = {}


def _mat(key: str, rows: int, cols: int, scale: float = 1.0) -> np.ndarray:
    name = (key, int(rows), int(cols))
    m = _CACHE.get(name)
    if m is None:
        # 固定种子：跨进程一致（不依赖 Python hash 随机化——用字符和）
        seed = sum(ord(c) * (i + 1) for i, c in enumerate(key)) + rows * 97 + cols
        rng = np.random.default_rng(seed & 0x7FFFFFFF)
        m = (rng.standard_normal((int(rows), int(cols)))
             / np.sqrt(max(1, int(rows))) * float(scale)).astype(np.float32)
        _CACHE[name] = m
    return m


def _proj_in(features: int) -> np.ndarray:
    return _mat(f"in{features}", int(features), SLOT_DIM)


def _rel_proj() -> np.ndarray:
    return _mat("rel", SLOT_DIM, Z_REL)


def _delta_map() -> np.ndarray:
    return _mat("delta", DIM, DIM, scale=0.5)


def _step_z_map() -> np.ndarray:
    return _mat("step_z", DIM, DIM, scale=0.25)


def _step_a_map() -> np.ndarray:
    return _mat("step_a", A_SEM, DIM, scale=0.25)


def _logvar_map() -> np.ndarray:
    return _mat("logvar", DIM, DIM, scale=0.25)


def _as_entities(obs) -> tuple[np.ndarray, np.ndarray]:
    """从 obs 取 (实体特征 [N,F], 掩码 [N])；支持 `s/m` 适配器格式或 `entities`。"""
    if not isinstance(obs, dict):
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=bool)
    if "s" in obs:
        s = np.asarray(obs["s"], dtype=np.float32)
        if s.ndim == 3:
            s = s[0]
        if s.ndim != 2:
            s = s.reshape(-1, s.shape[-1]) if s.size else np.zeros((0, 1), np.float32)
        if "m" in obs and obs["m"] is not None:
            m = np.asarray(obs["m"], dtype=np.float32).reshape(-1)
            m = (m[:s.shape[0]] > 0.5)
        else:
            m = np.ones((s.shape[0],), dtype=bool)
        return s.astype(np.float32), m
    ent = obs.get("entities")
    if ent is None:
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=bool)
    arr = np.asarray(ent, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        arr = arr.reshape(arr.shape[0], -1)
    mask = obs.get("entity_mask")
    if mask is None:
        m = np.ones((arr.shape[0],), dtype=bool)
    else:
        m = np.asarray(mask, dtype=np.float32).reshape(-1)[:arr.shape[0]] > 0.5
    return arr, m


def encode_relational(obs) -> dict:
    """V2a 确定性关系编码：任意实体特征矩阵 → 128d z + 16 槽 + Top-8 下标。"""
    ent, mask = _as_entities(obs)
    slots = np.zeros((MAX_SLOTS, SLOT_DIM), dtype=np.float32)
    slot_mask = np.zeros((MAX_SLOTS,), dtype=bool)
    n = min(int(ent.shape[0]), MAX_SLOTS) if ent.size else 0
    if n > 0:
        feats = int(ent.shape[1])
        proj = _proj_in(feats)
        rows = ent[:n]
        # 非有限值不进槽（不造 NaN 表征）
        ok = mask[:n] & np.isfinite(rows).all(axis=1)
        vec = rows @ proj if feats else np.zeros((n, SLOT_DIM), dtype=np.float32)
        vec = np.where(np.isfinite(vec), vec, 0.0).astype(np.float32)
        slots[:n] = vec
        slot_mask[:n] = ok
        if not np.any(slot_mask):
            slots[:n] = 0.0

    masked = slots[slot_mask]
    if masked.shape[0] > 0:
        z_ent = masked.mean(axis=0).astype(np.float32)
    else:
        z_ent = np.zeros((Z_ENT,), dtype=np.float32)

    if masked.shape[0] >= 2:
        # 关系绑定：掩码槽两两逐元素乘积的均值（类似 HDC bind 的实数版本）
        g = masked @ masked.T
        pair_sum = masked.sum(axis=0) ** 2 - (masked ** 2).sum(axis=0)
        pair = (pair_sum / max(1, masked.shape[0] * (masked.shape[0] - 1))).astype(np.float32)
        z_rel = (pair @ _rel_proj()).astype(np.float32)
    else:
        z_rel = np.zeros((Z_REL,), dtype=np.float32)

    z = np.concatenate([z_ent, z_rel]).astype(np.float32)
    delta_hat = np.tanh(z @ _delta_map()).astype(np.float32)

    proto = np.zeros((PROTO_TOP_K,), dtype=np.uint16)
    if masked.shape[0] > 0:
        idx = np.where(slot_mask)[0]
        norms = np.linalg.norm(slots[idx], axis=1)
        order = np.lexsort((idx, -norms))[:PROTO_TOP_K]
        # 槽下标映射到实体槽 ID 范围 0x0001..0x7FFF（0x0000 为 B2 空槽）
        proto[:len(order)] = (idx[order].astype(np.uint16) + 1)

    return {"z": z, "slots": slots, "slot_mask": slot_mask,
            "delta_hat": delta_hat, "proto_ids": proto}


def action_sem(verb: int = 0, eff: int = 0, sel: int = 0, arg: int = 0) -> np.ndarray:
    """动作语义 32 维 one-hot（与 training 侧 `build_a_sem` 同序同布局）。"""
    out = np.zeros((A_SEM,), dtype=np.float32)
    v = max(0, min(N_VERB - 1, int(verb)))
    e = max(0, min(N_EFF - 1, int(eff)))
    s = max(0, min(N_SEL - 1, int(sel)))
    a = max(0, min(N_ARG - 1, int(arg)))
    out[v] = 1.0
    out[N_VERB + e] = 1.0
    out[N_VERB + N_EFF + s] = 1.0
    out[N_VERB + N_EFF + N_SEL + a] = 1.0
    return out


def step_relational(z, action_sem, delta_hat=None) -> dict:
    """V2a 线性/快权重潜步进：返回 z_next_hat 与 sigma_hat（同形状）。"""
    zz = np.asarray(z, dtype=np.float32)
    squeeze = zz.ndim == 1
    zb = zz.reshape(1, -1) if squeeze else zz
    if zb.ndim != 2 or zb.shape[1] != DIM:
        raise ValueError(f"z must have dim {DIM}")
    aa = np.asarray(action_sem, dtype=np.float32).reshape(-1)
    if aa.shape[0] != A_SEM:
        raise ValueError(f"action_sem must have dim {A_SEM}")
    ab = np.broadcast_to(aa, (zb.shape[0], A_SEM)) if zb.shape[0] > 1 else aa.reshape(1, A_SEM)
    delta = np.zeros_like(zb) if delta_hat is None else np.asarray(delta_hat, dtype=np.float32)
    if delta.ndim == 1:
        delta = delta.reshape(1, -1)
    if delta.shape != zb.shape:
        raise ValueError("delta_hat shape mismatch")
    nxt = zb + delta + np.tanh(zb @ _step_z_map() + ab @ _step_a_map())
    logvar = 2.0 * np.tanh(zb @ _logvar_map())
    sigma = np.exp(0.5 * logvar).astype(np.float32)
    nxt = nxt.astype(np.float32)
    if squeeze:
        return {"z_next_hat": nxt[0], "sigma_hat": sigma[0]}
    return {"z_next_hat": nxt, "sigma_hat": sigma}


class EncoderProtocol:
    """SSOT §7.1 冻结协议（V2a z_det / V2b jepa 共用返回字段）。"""

    dim: int = DIM
    max_slots: int = MAX_SLOTS
    encoder_impl: str = "abstract"

    def encode(self, obs: dict) -> dict:
        raise NotImplementedError

    def step(self, z, action_sem, delta_hat=None) -> dict:
        raise NotImplementedError


class DeterministicRelationalEncoder(EncoderProtocol):
    encoder_impl = "z_det"

    def encode(self, obs: dict) -> dict:
        return encode_relational(obs)

    def step(self, z, action_sem, delta_hat=None) -> dict:
        return step_relational(z, action_sem, delta_hat)


__all__ = [
    "DIM", "Z_ENT", "Z_REL", "MAX_SLOTS", "SLOT_DIM", "A_SEM", "PROTO_TOP_K",
    "encode_relational", "action_sem", "step_relational",
    "EncoderProtocol", "DeterministicRelationalEncoder",
]
