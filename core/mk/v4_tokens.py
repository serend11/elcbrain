"""V2b · v4 实体令牌编码（四 ONNX 契约 §5；纯 numpy，零世界 ID / 零网格尺寸门）。

与 `training/trace/scripts/v4/tok_v4.py` **逐位同一实现**（v353 对拍）：
  X_t   : float32[N,32] = [几何/数值 8 ‖ 一阶差分 8 ‖ 拓扑结构位 8 ‖ 内容哈希 8]
  mask  : float32[N]    有效位（1=有效，0=padding）
  Delta_O: float32[N]   视角可见位（1=当前视角可见）
  c_a   : float32[64]   = [原语 16 ‖ 效果 8 ‖ 选择器 8 ‖ 参数类型 8 ‖ 连续参数 8 ‖ 保留 16]

硬约束（宪章/规范 §1.2）：
  * 不出现世界 ID / 场景名 / 网格尺寸门 / MAX_ENT=12；`size` 只做坐标归一化；
  * 同一物理动作跨世界映射到同一 `c_a`；哈希用 blake2b，不查词表；
  * 确定性：同输入两次编码逐位相同；无 torch / 无 json。

过渡脚手架（不是终态）：`X[N,32]` 的人工固定特征排布与 blake2b **有损哈希键**是 v4
契约的脚手架；母语转码器 v5（持久身份指针 + 可学习可生长编码器）立项后整体替换。
本模块只做「与 v4 训练逐位对齐」，**不要在这里继续加语义/词表/世界知识**。
"""
from __future__ import annotations

import hashlib

import numpy as np

X_DIM = 32
CA_DIM = 64
N_MIN, N_MAX = 2, 256
MAX_ARTIFACTS = 4
ARTIFACT_TYPE_ID = 15

PRIMS = ("move", "select", "place", "query", "commit", "cancel", "trade", "wait",
         "act", "observe", "link", "remove", "stack", "swap", "toggle", "none")
PRIM_ID = {k: i for i, k in enumerate(PRIMS)}

EFFECTS = ("none", "move", "place", "remove", "add", "change", "reveal", "other")
SEL_NAMES = ("none", "self", "target", "cell", "item", "agent", "global", "other")
PARAM_TYPES = ("none", "index", "delta", "coord", "amount", "price", "strength", "duration")
PARAM_ID = {k: i for i, k in enumerate(PARAM_TYPES)}

# 旧 9 动词 → 通用原语（与 core 语义表同序：0..8）
_VERB_TO_PRIM = (0, 1, 2, 3, 4, 5, 6, 7, 8)


def _hash8(key: str) -> list[float]:
    b = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return [v / 255.0 for v in b]


def encode_entities(ents: list[dict], size: float = 7.0,
                    prev: dict | None = None,
                    visible: set[str] | None = None) -> dict:
    """实体帧 → X[N,32] / mask / keys / Delta_O / geom。

    ents: [{key, type, pos:(x,y), vals:(a1,a2,a3), depth}]（与领域无关）。
    prev: 上一帧 {key: geom8}（一阶差分；新实体差分置 0）。
    visible: 可见 key 集合（None=全可见）。
    """
    n = min(len(ents), N_MAX)
    X = np.zeros((n, X_DIM), np.float32)
    mask = np.ones((n,), np.float32)
    keys: list[str] = []
    delta_o = np.ones((n,), np.float32)
    if n == 0:
        return {"X": np.zeros((1, X_DIM), np.float32), "mask": np.zeros((1,), np.float32),
                "keys": [""], "Delta_O": np.ones((1,), np.float32), "geom": {}}
    sizes = max(1.0, float(size) - 1.0)
    geoms = []
    for i, e in enumerate(ents[:n]):
        x, y = e.get("pos", (0.0, 0.0))
        a1, a2, a3 = e.get("vals", (0.0, 0.0, 0.0))
        depth = float(e.get("depth", 0.0))
        geom = [2.0 * x / sizes - 1.0, 2.0 * y / sizes - 1.0,
                float(a1), float(a2), float(a3), depth, 0.0, 0.0]
        geoms.append(geom)
        keys.append(str(e.get("key", f"e{i}")))
    g = np.asarray(geoms, np.float32)
    X[:, 0:8] = g
    if prev:
        for i, k in enumerate(keys):
            p = prev.get(k)
            if p is not None:
                X[i, 8:16] = g[i] - np.asarray(p, np.float32)
    a1 = g[:, 2]
    # 拓扑结构位：向量化成对比较（与逐行写法逐位等价；n=256 时 O(n²) 一步算完）
    gx, gy = g[:, 0], g[:, 1]
    dup = ((np.abs(gx[:, None] - gx[None, :]) <= 1e-6)
           & (np.abs(gy[:, None] - gy[None, :]) <= 1e-6))
    np.fill_diagonal(dup, False)
    has_dup = dup.any(axis=1)
    a1_max, a1_min = a1.max(), a1.min()
    moved = np.abs(X[:, 8:16]).sum(axis=1) > 0
    in_prev = [bool(prev) and k in prev for k in keys]     # type: ignore[operator]
    for i in range(n):
        bits = [0.0] * 8
        bits[0] = 1.0 if in_prev[i] else 0.0
        bits[1] = 1.0 if has_dup[i] else 0.0
        bits[2] = 1.0 if a1[i] == a1_max else 0.0
        bits[3] = 1.0 if a1[i] == a1_min else 0.0
        bits[4] = 0.0 if in_prev[i] else 1.0
        bits[5] = 1.0 if moved[i] else 0.0
        bits[6] = 1.0 if i == 0 else 0.0
        X[i, 16:24] = bits
        X[i, 24:32] = _hash8(keys[i])
        if visible is not None and keys[i] not in visible:
            delta_o[i] = 0.0
    return {"X": X, "mask": mask, "keys": keys, "Delta_O": delta_o,
            "geom": {k: g[i] for i, k in enumerate(keys)}}


def encode_action(*, prim: str | int = "none", effect: str = "none",
                  selector: str = "none", param_type: str = "none",
                  cont: tuple[float, ...] = (), delta_t: int = 1) -> np.ndarray:
    """动作 → c_a[64]（16 原语 + 8 效果 + 8 选择器 + 8 参数类型 + 8 连续 + 16 保留）。

    delta_t == 1 时后 16 维保持全 0（与旧协议逐位一致）；
    delta_t > 1 时写入多时间尺度保留位：c_a[48] = log2(Δt)/4.0，c_a[49] = 1.0。
    """
    ca = np.zeros((CA_DIM,), np.float32)
    p = PRIM_ID.get(prim, 15) if isinstance(prim, str) else int(prim) % 16
    ca[p] = 1.0
    ca[16 + EFFECTS.index(effect) if effect in EFFECTS else 16] = 1.0
    ca[24 + SEL_NAMES.index(selector) if selector in SEL_NAMES else 24] = 1.0
    ca[32 + PARAM_ID.get(param_type, 0)] = 1.0
    for i, v in enumerate(list(cont)[:8]):
        ca[40 + i] = float(np.clip(v, -1.0, 1.0))
    dt = max(1, int(delta_t))
    if dt > 1:
        ca[48] = float(np.clip(np.log2(float(dt)) / 4.0, 0.0, 1.0))
        ca[49] = 1.0
    return ca


def action_cont_v2(aid: str) -> tuple[float, ...]:
    """无折叠连续动作参数（填入 c_a[41:48]，最多 7 维，零世界 ID / 零词表）。

    修复原 `float(p)/8.0` 经 `clip(-1,1)` 把 bid:45/90/135 与大坐标全截断为 1.0
    以及 `v4_action_ca` 丢失非数值子段导致方向/出价/落子折叠的问题：
      - 数值段：signed-log `sign(v) * tanh(log1p(|v|) / 3.0)`，全实数域严格单调无饱和；
      - 非数值段：blake2b 确定性双通道投影到 (-1, 1)，保证方向/子动作高区分度。
    """
    parts = [p for p in str(aid or "").split(":")[1:] if p != ""]
    out: list[float] = []
    for p in parts:
        if len(out) >= 7:
            break
        try:
            v = float(p)
            if np.isfinite(v):
                s = float(np.tanh(np.log1p(abs(v)) / 3.0))
                out.append(0.0 if v == 0.0 else float(np.copysign(s, v)))
                continue
        except (TypeError, ValueError):
            pass
        d = hashlib.blake2b(p.encode("utf-8"), digest_size=4).digest()
        u0 = (int.from_bytes(d[:2], "big") / 32767.5) - 1.0
        u1 = (int.from_bytes(d[2:], "big") / 32767.5) - 1.0
        out.append(float(u0))
        if len(out) < 7:
            out.append(float(u1))
    return tuple(out[:7])


def c_a_from_legacy(verb: int, eff: int, sel: int, arg: int,
                    cont: tuple[float, ...] = ()) -> np.ndarray:
    """旧 (verb, eff, sel, arg) → c_a（跨世界单表，供世界适配器复用）。"""
    prim = _VERB_TO_PRIM[int(verb) % 9]
    effect = EFFECTS[min(7, max(0, int(eff)))]
    selector = SEL_NAMES[min(7, max(0, int(sel)))]
    ca = np.zeros((CA_DIM,), np.float32)
    ca[prim] = 1.0
    ca[16 + EFFECTS.index(effect)] = 1.0
    ca[24 + SEL_NAMES.index(selector)] = 1.0
    ca[32 + (1 if int(arg) else 0)] = 1.0
    ca[40] = float(np.clip(int(arg) / 8.0, -1.0, 1.0))
    for i, v in enumerate(list(cont)[:7]):
        ca[41 + i] = float(np.clip(v, -1.0, 1.0))
    return ca


def entities_from_tuples(ents) -> list[dict]:
    """实体元组 `(type, x, y, a1, a2, a3)` → 实体 dict（键口径 = 训练 `gen_stream_v4._f1_one`）。

    键：`f"{t[0]}:{t[5]}"`（`a3` 非零时当身份槽，如 memory_pair/wordchain 的 id），
    否则 `f"{t[0]}:{x:.0f}:{y:.0f}"`；`vals=(a1,a2,a3)`、`depth=0`。
    """
    out: list[dict] = []
    for raw in ents or []:
        t = tuple(raw)
        t5 = t[5] if len(t) > 5 else 0.0
        key = (f"{t[0]}:{t5}" if (len(t) > 5 and t[5])
               else f"{t[0]}:{t[1]:.0f}:{t[2]:.0f}")
        out.append({
            "key": key, "type": int(t[0]),
            "pos": (float(t[1]), float(t[2])),
            "vals": (float(t[3]) if len(t) > 3 else 0.0,
                     float(t[4]) if len(t) > 4 else 0.0,
                     float(t5)),
            "depth": 0.0,
        })
    return out


def pad_min_n(frame: dict, n_min: int = N_MIN):
    """契约 N∈[2,256]：N < n_min 时尾部补零 token（mask=0，Delta_O=1）。

    返回 (X[N,32], mask[N], Delta_O[N]) float32；不修改入参。
    """
    X = np.asarray(frame["X"], dtype=np.float32)
    M = np.asarray(frame["mask"], dtype=np.float32)
    D = np.asarray(frame["Delta_O"], dtype=np.float32)
    k = int(X.shape[0])
    if k >= n_min:
        return X, M, D
    pad = int(n_min) - k
    X = np.concatenate([X, np.zeros((pad, X_DIM), np.float32)], axis=0)
    M = np.concatenate([M, np.zeros((pad,), np.float32)], axis=0)
    D = np.concatenate([D, np.ones((pad,), np.float32)], axis=0)
    return X, M, D


def pack(frames: list[dict]) -> dict:
    """把若干帧 pad 成 batch：X[B,N,32] / mask[B,N] / Delta_O[B,N]。"""
    n = max(1, max(len(f["X"]) for f in frames))
    b = len(frames)
    X = np.zeros((b, n, X_DIM), np.float32)
    M = np.zeros((b, n), np.float32)
    D = np.zeros((b, n), np.float32)
    for i, f in enumerate(frames):
        k = len(f["X"])
        X[i, :k] = f["X"]
        M[i, :k] = f["mask"]
        D[i, :k] = f["Delta_O"]
    return {"X": X, "mask": M, "Delta_O": D}


def artifact_entities(artifacts) -> list[dict]:
    """生态位建构（外部可写人工物槽，最多 4 槽）→ 标准 v4 实体 dict 列表。

    每条人工物记录形如 {"slot": 0..3, "vals": (v0, v1, v2), "pos": (x, y)}，
    无世界 ID / 无人类语义词表，直接拼入 X_t 交由同一 EncoderV4 感知。
    """
    out: list[dict] = []
    seen: set[int] = set()
    for raw in (artifacts or ()):
        if not isinstance(raw, dict):
            continue
        try:
            sid = int(raw.get("slot", len(out)))
        except (TypeError, ValueError):
            continue
        if not (0 <= sid < MAX_ARTIFACTS) or sid in seen:
            continue
        seen.add(sid)
        pos = raw.get("pos") or (0.0, 0.0)
        vals = raw.get("vals") or (0.0, 0.0, 0.0)
        p2 = tuple(float(x) for x in (list(pos) + [0.0, 0.0])[:2])
        v3 = tuple(float(x) for x in (list(vals) + [0.0, 0.0, 0.0])[:3])
        out.append({
            "key": f"artifact:{sid}",
            "type": ARTIFACT_TYPE_ID,
            "pos": p2,
            "vals": v3,
            "depth": 1.0,
        })
    return out


__all__ = ["X_DIM", "CA_DIM", "N_MIN", "N_MAX", "MAX_ARTIFACTS", "ARTIFACT_TYPE_ID",
           "PRIMS", "EFFECTS", "SEL_NAMES", "PARAM_TYPES",
           "encode_entities", "entities_from_tuples", "artifact_entities",
           "pad_min_n", "encode_action", "action_cont_v2", "c_a_from_legacy", "pack"]
