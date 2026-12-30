"""V3 · 下一拍实体/位置读出（契约 §10；纯 numpy，只为运行时读出不改四 ONNX）。

`readout_next_v1.npz`（48,516 参数，新增辅助文件）：1 层 cross-attention 三头
  `present[N]`（下一拍该实体还在不在）· `move[N]`（是否位移）· `dpos[N,2]`（Δx,Δy 归一化坐标）
前向口径与训练 `train_readout_next_v4.forward_numpy` **逐位一致**（GELU 用 erf 精确形式；
`attn_in_w` 是 Q/K/V 堆叠、Q 与 K/V 序列长度不同必须分开乘）。

用法（运行时）：`ReadoutNext().forward(X, S_next, z_pred)` →
  `{"present","move","dpos","pos_next","move_thr"}`；`X` 为当前拍实体令牌 `[N,32]`、
  `S_next = S + dS`、`z_pred` = 预测潜向量（离线训练 M_t=0 → `z+dz`；运行时口径差见契约 §10.7.3）。
`p_move <= move_thr` 时 `dpos` 退回 0（`pos_next = X[:,0:2]`）—— 这是契约 §10.3 的门控口径。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from numpy import load as _npz_load

FILE = "readout_next_v1.npz"
MOVE_THR = 0.5
D_THR = 0.1                     # 命中阈值：归一化坐标 L∞ ≤ 0.1（约半格）


def _ln(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


_W_CACHE: dict = {}
_erf_v = np.vectorize(math.erf, otypes=[np.float32])


def _gelu(u):
    # 与 torch nn.GELU() 同口径（精确 erf 形式）
    return (0.5 * u * (1.0 + _erf_v(u / np.float32(np.sqrt(2.0))))).astype(np.float32)


class ReadoutNext:
    """`readout_next_v1.npz` 的纯 numpy 前向（懒加载；文件缺失 → available()=False）。"""

    def __init__(self, path: Path | str | None = None, *, move_thr: float = MOVE_THR):
        if path is None:
            from . import trace_runtime as _tr
            path = Path(_tr.V4_DIR) / FILE
        self.path = Path(path)
        self.move_thr = float(move_thr)
        self._w: dict | None = None

    def available(self) -> bool:
        return self.path.exists()

    def load(self) -> dict | None:
        """懒加载权重（模块级缓存按 path+mtime；热路径不重复解 npz）。"""
        if self._w is not None:
            return self._w
        try:
            key = (str(self.path), self.path.stat().st_mtime_ns)
        except OSError:
            return None
        cached = _W_CACHE.get(key)
        if cached is None:
            with _npz_load(self.path) as z:
                w = {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
            for k in ("q_w", "ks_w", "kz_w", "attn_in_w", "head_w", "meta_d"):
                if k not in w:
                    return None
            _W_CACHE[key] = w
            cached = w
        self._w = cached
        return cached

    def forward(self, X, S_next, z_pred) -> dict | None:
        """X[N,32] / S_next[16,64] / z_pred[128] → 下一拍实体读出（B=1）。"""
        w = self.load()
        if w is None:
            return None
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 3:
            X = X[0]
        if X.ndim != 2 or X.shape[1] != 32:
            raise ValueError(f"X shape {X.shape} != (N,32)")
        S = np.asarray(S_next, dtype=np.float32)
        if S.ndim == 2:
            S = S[None, ...]
        z = np.asarray(z_pred, dtype=np.float32).reshape(1, -1)
        N = int(X.shape[0])
        B = 1
        d = int(w["meta_d"][0])
        hd = int(w["meta_heads"][0])
        Xb = X[None, ...]
        q = _ln(Xb @ w["q_w"].T + w["q_b"], w["lnq_w"], w["lnq_b"])
        mem = np.concatenate([S @ w["ks_w"].T + w["ks_b"],
                              (z @ w["kz_w"].T + w["kz_b"])[:, None, :]], axis=1)
        mem = _ln(mem, w["lnm_w"], w["lnm_b"])
        Ms = int(mem.shape[1])
        wq, wk, wv = np.split(w["attn_in_w"], 3, axis=0)
        bq, bk, bv = np.split(w["attn_in_b"], 3, axis=0)
        Q = (q @ wq.T + bq).reshape(B, N, hd, d // hd).transpose(0, 2, 1, 3)
        K = (mem @ wk.T + bk).reshape(B, Ms, hd, d // hd).transpose(0, 2, 1, 3)
        V = (mem @ wv.T + bv).reshape(B, Ms, hd, d // hd).transpose(0, 2, 1, 3)
        sc = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(d // hd)
        sc = sc - sc.max(-1, keepdims=True)
        at = np.exp(sc)
        at = at / at.sum(-1, keepdims=True)
        a = (at @ V).transpose(0, 2, 1, 3).reshape(B, N, d)
        a = a @ w["attn_out_w"].T + w["attn_out_b"]
        h = _ln(q + a, w["ln1_w"], w["ln1_b"])
        f = _gelu(h @ w["ffn1_w"].T + w["ffn1_b"]) @ w["ffn2_w"].T + w["ffn2_b"]
        h = _ln(h + f, w["ln2_w"], w["ln2_b"])
        o = h @ w["head_w"].T + w["head_b"]
        p_present = 1.0 / (1.0 + np.exp(-o[..., 0]))
        p_move = 1.0 / (1.0 + np.exp(-o[..., 1]))
        dpos = o[..., 2:2 + int(w["meta_n_pos"][0])]
        gate = (p_move > self.move_thr).astype(np.float32)
        dpos_gated = dpos * gate[..., None]
        cur = X[:, 0:2]
        pos_next = cur + dpos_gated[0]
        return {
            "present": p_present[0].astype(np.float32),
            "move": p_move[0].astype(np.float32),
            "dpos": dpos_gated[0].astype(np.float32),
            "pos_next": pos_next.astype(np.float32),
            "move_thr": float(self.move_thr),
        }


__all__ = ["FILE", "MOVE_THR", "D_THR", "ReadoutNext"]
