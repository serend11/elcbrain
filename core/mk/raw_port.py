"""Unified silicon-native raw sensory port for open-domain perception (pure NumPy + stdlib).

Zero hardcoded world IDs, zero BGE/text embedding imports, zero json imports,
zero lexical cue tables. Provides structural 2D retina rendering/patching,
orthogonal byte-stream patching, continuous body encoding, stream fusion,
and online self-supervised motor babbling.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence

import numpy as np

RAW_PATCH_DIM = 48


def _clean_float(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    return np.nan_to_num(a, nan=0.0, posinf=1e4, neginf=-1e4)


def _key_signature(key: str) -> np.ndarray:
    """Stable 3-channel color signature derived solely from key bytes."""
    h = hashlib.blake2b(str(key).encode("utf-8", errors="ignore"), digest_size=6).digest()
    vals = np.array([h[0] + h[3], h[1] + h[4], h[2] + h[5]], dtype=np.float32) / 510.0
    return (0.2 + 0.8 * vals).astype(np.float32)


def _key_slot(key: str, n_slots: int) -> int:
    h = hashlib.blake2b(str(key).encode("utf-8", errors="ignore"), digest_size=4).digest()
    return int.from_bytes(h, "big") % max(1, int(n_slots))


def _bilinear_resize(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize for (H, W, C) float32 array."""
    src = _clean_float(img)
    if src.ndim == 2:
        src = src[:, :, None]
    h, w, c = src.shape
    if h == 0 or w == 0 or out_h <= 0 or out_w <= 0:
        return np.zeros((max(0, out_h), max(0, out_w), c), dtype=np.float32)
    if h == out_h and w == out_w:
        return src.copy()
    ys = np.linspace(0.0, max(0.0, float(h - 1)), out_h, dtype=np.float32)
    xs = np.linspace(0.0, max(0.0, float(w - 1)), out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = src[y0][:, x0] * (1.0 - wx) + src[y0][:, x1] * wx
    bot = src[y1][:, x0] * (1.0 - wx) + src[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _to_3ch_canvas(grid: np.ndarray, grid_size: int) -> np.ndarray:
    g = _clean_float(grid)
    if g.ndim == 0:
        g = g.reshape(1, 1, 1)
    elif g.ndim == 1:
        g = g.reshape(1, g.shape[0], 1)
    elif g.ndim == 2:
        g = g[:, :, None]
    elif g.ndim > 3:
        g = g.reshape(g.shape[0], g.shape[1], -1)
    c = g.shape[2]
    if c == 1:
        g3 = np.repeat(g, 3, axis=2)
    elif c == 2:
        g3 = np.concatenate([g, np.zeros_like(g[:, :, :1])], axis=2)
    else:
        g3 = g[:, :, :3]
    return _bilinear_resize(g3, grid_size, grid_size)


def _pos_enc_2d(ny: float, nx: float) -> np.ndarray:
    return np.array([
        ny, nx,
        math.sin(math.pi * ny), math.cos(math.pi * ny),
        math.sin(math.pi * nx), math.cos(math.pi * nx),
        math.sin(2.0 * math.pi * ny), math.cos(2.0 * math.pi * nx),
    ], dtype=np.float32)


def encode_2d_retina(grid: np.ndarray, prev_grid: np.ndarray | None = None,
                     grid_size: int = 32, patch_size: int = 4) -> np.ndarray:
    """Resample 2D array to (grid_size, grid_size, 3) and encode patches as (N, 48)."""
    gs = max(1, int(grid_size))
    ps = max(1, min(gs, int(patch_size)))
    ny_p = max(1, gs // ps)
    nx_p = max(1, gs // ps)
    cur = _to_3ch_canvas(grid, ny_p * ps)
    prv = _to_3ch_canvas(prev_grid, ny_p * ps) if prev_grid is not None else cur
    has_prev = prev_grid is not None
    # Signed-log compression keeps uint8/ID values separated without saturating tanh.
    cur_c = np.tanh(np.sign(cur) * np.log1p(np.abs(cur)) / 3.0)
    prv_c = np.tanh(np.sign(prv) * np.log1p(np.abs(prv)) / 3.0)
    if has_prev:
        d_raw = cur - prv
        delta_c = np.tanh(np.sign(d_raw) * np.log1p(np.abs(d_raw)) / 3.0)
    else:
        delta_c = np.zeros_like(cur_c)

    out = np.zeros((ny_p * nx_p, RAW_PATCH_DIM), dtype=np.float32)
    tag = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    idx = 0
    for py in range(ny_p):
        y0, y1 = py * ps, (py + 1) * ps
        ny = (py / max(1.0, float(ny_p - 1))) * 2.0 - 1.0 if ny_p > 1 else 0.0
        for px in range(nx_p):
            x0, x1 = px * ps, (px + 1) * ps
            nx = (px / max(1.0, float(nx_p - 1))) * 2.0 - 1.0 if nx_p > 1 else 0.0
            p_cur = cur_c[y0:y1, x0:x1, :]
            p_del = delta_c[y0:y1, x0:x1, :]
            flat_c = p_cur.reshape(-1, 3)
            flat_d = p_del.reshape(-1, 3)
            gx_c = np.diff(p_cur, axis=1).mean(axis=(0, 1)) if ps > 1 else np.zeros(3, np.float32)
            gy_c = np.diff(p_cur, axis=0).mean(axis=(0, 1)) if ps > 1 else np.zeros(3, np.float32)
            gx_d = np.diff(p_del, axis=1).mean(axis=(0, 1)) if ps > 1 else np.zeros(3, np.float32)
            gy_d = np.diff(p_del, axis=0).mean(axis=(0, 1)) if ps > 1 else np.zeros(3, np.float32)

            vec = out[idx]
            # 21 dims: current patch stats (3 channels * 7 stats)
            vec[0:3] = flat_c.mean(axis=0)
            vec[3:6] = flat_c.std(axis=0)
            vec[6:9] = flat_c.min(axis=0)
            vec[9:12] = flat_c.max(axis=0)
            vec[12:15] = np.sqrt(np.mean(flat_c * flat_c, axis=0))
            vec[15:18] = gx_c
            vec[18:21] = gy_c
            # 15 dims: temporal delta stats (3 channels * 5 stats)
            if has_prev:
                vec[21:24] = flat_d.mean(axis=0)
                vec[24:27] = np.abs(flat_d).mean(axis=0)
                vec[27:30] = np.abs(flat_d).max(axis=0)
                vec[30:33] = gx_d
                vec[33:36] = gy_d
            # 8 dims: sinusoidal patch coords + 4 dims: modality tag
            vec[36:44] = _pos_enc_2d(ny, nx)
            vec[44:48] = tag
            idx += 1
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float, bool, np.number)) and not isinstance(x, complex)


def _is_2d_numeric(val: Any) -> bool:
    if isinstance(val, np.ndarray):
        return val.ndim == 2 and val.size >= 4 and np.issubdtype(val.dtype, np.number)
    if not isinstance(val, (list, tuple)) or len(val) < 2:
        return False
    row0 = val[0]
    if not isinstance(row0, (list, tuple)) or len(row0) < 2:
        return False
    w = len(row0)
    return all(isinstance(r, (list, tuple)) and len(r) == w and all(_is_num(v) for v in r)
               for r in val)


def _is_pair(val: Any) -> bool:
    if isinstance(val, np.ndarray):
        return val.ndim == 1 and val.size == 2 and (np.issubdtype(val.dtype, np.number) or val.dtype == np.bool_)
    return isinstance(val, (list, tuple)) and len(val) == 2 and _is_num(val[0]) and _is_num(val[1])


def render_dict_2d(obs: dict, size: int = 32) -> np.ndarray:
    """World-agnostic structural renderer mapping any dict to (size, size, 3) float32."""
    sz = max(4, int(size))
    canvas = np.zeros((sz, sz, 3), dtype=np.float32)
    if not isinstance(obs, dict) or not obs:
        return canvas

    points: list[tuple[float, float, np.ndarray]] = []
    scalars: list[tuple[str, float]] = []
    grids: list[tuple[np.ndarray, np.ndarray]] = []

    def _walk(obj: Any, path: str, depth: int = 0) -> None:
        if depth > 5:
            return
        if isinstance(obj, dict):
            for k in sorted(obj.keys(), key=lambda x: str(x)):
                kp = f"{path}.{k}" if path else str(k)
                _walk(obj[k], kp, depth + 1)
        elif _is_2d_numeric(obj):
            arr = _clean_float(np.asarray(obj, dtype=np.float32))
            if arr.shape[1] == 2 and arr.shape[0] > 0:
                sig = _key_signature(path)
                for r in arr[:128]:
                    points.append((float(r[0]), float(r[1]), sig))
            else:
                grids.append((arr, _key_signature(path)))
        elif _is_pair(obj):
            x, y = float(obj[0]), float(obj[1])
            if math.isfinite(x) and math.isfinite(y):
                points.append((x, y, _key_signature(path)))
        elif isinstance(obj, np.ndarray) and obj.ndim == 1 and (np.issubdtype(obj.dtype, np.number) or obj.dtype == np.bool_):
            arr = _clean_float(obj)
            for i, v in enumerate(arr[:64]):
                fv = float(v)
                if math.isfinite(fv):
                    scalars.append((f"{path}[{i}]", fv))
        elif isinstance(obj, (list, tuple)):
            if obj and all(_is_pair(it) for it in obj[:256]):
                sig = _key_signature(path)
                for it in obj[:256]:
                    x, y = float(it[0]), float(it[1])
                    if math.isfinite(x) and math.isfinite(y):
                        points.append((x, y, sig))
            else:
                for i, it in enumerate(obj[:64]):
                    _walk(it, f"{path}[{i}]", depth + 1)
        elif _is_num(obj):
            v = float(obj)
            if math.isfinite(v):
                scalars.append((path, v))

    _walk(obs, "")

    # 1. Paint resized 2D numeric grids weighted by key signature.
    for g, sig in grids:
        gn = np.tanh(g / (float(np.std(g)) + 1.0))
        rz = _bilinear_resize(gn[:, :, None], sz, sz)
        canvas += rz * sig[None, None, :] * 0.5

    # 2. Plot extracted (x, y) structural coordinates across normalized bounds.
    if points:
        xs = np.array([p[0] for p in points], dtype=np.float32)
        ys = np.array([p[1] for p in points], dtype=np.float32)
        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())
        for x, y, sig in points:
            xn = ((x - x_min) / (x_max - x_min)) if x_max > x_min else (0.5 + 0.5 * math.tanh(x / 8.0))
            yn = ((y - y_min) / (y_max - y_min)) if y_max > y_min else (0.5 + 0.5 * math.tanh(y / 8.0))
            cx = max(0, min(sz - 1, int(round(xn * (sz - 1)))))
            cy = max(0, min(sz - 1, int(round(yn * (sz - 1)))))
            canvas[cy, cx] += sig

    # 3. Encode scalar leaves along the bottom deterministic strip (last 2 rows).
    if scalars:
        strip_w = sz * 2
        for path, val in scalars:
            slot = _key_slot(path, strip_w)
            ry = sz - 1 - (slot // sz)
            rx = slot % sz
            comp = math.tanh(math.copysign(math.log1p(abs(val)), val) / 4.0)
            canvas[ry, rx] += _key_signature(path) * float(comp)

    return np.clip(np.nan_to_num(canvas, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0).astype(np.float32)


def _dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    k = np.arange(n_out, dtype=np.float32)[:, None]
    n = np.arange(n_in, dtype=np.float32)[None, :]
    m = np.cos(math.pi * (n + 0.5) * k / max(1.0, float(n_in)))
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.maximum(norms, 1e-6)).astype(np.float32)


def _dct4_matrix(n_out: int, n_in: int) -> np.ndarray:
    k = np.arange(n_out, dtype=np.float32)[:, None] + 0.5
    n = np.arange(n_in, dtype=np.float32)[None, :] + 0.5
    m = np.cos(math.pi * n * k / max(1.0, float(n_in)))
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.maximum(norms, 1e-6)).astype(np.float32)


def _dst4_matrix(n_out: int, n_in: int) -> np.ndarray:
    k = np.arange(n_out, dtype=np.float32)[:, None] + 0.5
    n = np.arange(n_in, dtype=np.float32)[None, :] + 0.5
    m = np.sin(math.pi * n * k / max(1.0, float(n_in)))
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.maximum(norms, 1e-6)).astype(np.float32)


def encode_1d_bytes(data: bytes | bytearray | str, max_patches: int = 64,
                    patch_bytes: int = 8) -> np.ndarray:
    """Encode raw byte stream into (N, 48) patches using analytical orthogonal basis."""
    if isinstance(data, str):
        raw = data.encode("utf-8", errors="ignore")
    else:
        raw = bytes(data or b"")
    pb = max(1, int(patch_bytes))
    mp = max(1, int(max_patches))
    if not raw:
        return np.zeros((1, RAW_PATCH_DIM), dtype=np.float32)

    n_total = (len(raw) + pb - 1) // pb
    if n_total <= mp:
        starts = [i * pb for i in range(n_total)]
    else:
        idxs = np.linspace(0, n_total - 1, mp).round().astype(np.int32)
        starts = [int(i) * pb for i in idxs]

    dct_b = _dct_matrix(8, pb)
    dct4_b = _dct4_matrix(8, pb)
    dst4_b = _dst4_matrix(8, pb)
    tag = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    out = np.zeros((len(starts), RAW_PATCH_DIM), dtype=np.float32)
    prev_v: np.ndarray | None = None
    for i, s in enumerate(starts):
        chunk = raw[s:s + pb]
        arr = np.zeros((pb,), dtype=np.float32)
        if chunk:
            arr[:len(chunk)] = np.frombuffer(chunk, dtype=np.uint8).astype(np.float32)
        norm = (arr - 127.5) / 127.5
        vec = out[i]
        vec[0:8] = dct_b @ norm
        vec[8:16] = dct4_b @ norm
        vec[16:24] = dst4_b @ norm
        diffs = np.diff(norm) if pb > 1 else np.zeros(1, dtype=np.float32)
        ascii_frac = float(np.mean((arr >= 32) & (arr <= 126)))
        zero_frac = float(np.mean(arr == 0))
        uniq_frac = float(len(set(chunk)) / max(1, len(chunk))) if chunk else 0.0
        vec[24:32] = np.array([
            float(norm.mean()), float(norm.std()),
            float(norm.min()), float(norm.max()),
            uniq_frac, ascii_frac,
            float(np.sqrt(np.mean(diffs * diffs))), zero_frac,
        ], dtype=np.float32)
        if prev_v is not None:
            dv = norm - prev_v
            vec[32:36] = np.array([
                float(dv.mean()), float(dv.std()),
                float(np.abs(dv).max()), float(np.linalg.norm(dv) / math.sqrt(pb)),
            ], dtype=np.float32)
        prev_v = norm
        np_pos = (i / max(1.0, float(len(starts) - 1))) * 2.0 - 1.0 if len(starts) > 1 else 0.0
        vec[36:44] = _pos_enc_2d(np_pos, float(len(chunk)) / float(pb))
        vec[44:48] = tag
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def encode_body_raw(metrics: np.ndarray | Sequence[float]) -> np.ndarray:
    """Pack continuous proprioceptive/interoceptive vector into (1, 48) float32."""
    arr = _clean_float(np.asarray(metrics if metrics is not None else [], dtype=np.float32)).reshape(-1)
    out = np.zeros((1, RAW_PATCH_DIM), dtype=np.float32)
    vec = out[0]
    vec[44:48] = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    if arr.size == 0:
        return out
    comp = np.tanh(np.sign(arr) * np.log1p(np.abs(arr)) / 3.0).astype(np.float32)
    dct_m = _dct_matrix(24, int(comp.size))
    vec[0:24] = dct_m @ comp
    q10, q25, q50, q75, q90 = np.percentile(comp, [10.0, 25.0, 50.0, 75.0, 90.0])
    mu = float(comp.mean())
    sd = float(comp.std())
    l2 = float(np.sqrt(np.mean(comp * comp)))
    max_abs = float(np.abs(comp).max())
    skew = float(np.mean((comp - mu) ** 3) / max(sd ** 3, 1e-4))
    mad_diff = float(np.abs(np.diff(comp)).mean()) if comp.size > 1 else 0.0
    vec[24:44] = np.array([
        math.tanh(math.log1p(float(arr.size)) / 4.0),
        mu, sd, float(comp.min()), float(comp.max()),
        float(np.abs(comp).mean()),
        l2,
        float(np.mean(arr > 0)), float(np.mean(arr < 0)), float(np.mean(arr == 0)),
        max_abs,
        math.tanh(skew / 3.0),
        float(np.mean(arr * arr) / (1.0 + float(np.mean(arr * arr)))),
        float(q25), float(q50), float(q75),
        math.tanh(float(q75 - q25)),
        math.tanh(mad_diff),
        (l2 / max_abs) if max_abs > 1e-6 else 0.0,
        float(q90 - q10) * 0.5,
    ], dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def _as_2d_tokens(x: np.ndarray | None) -> np.ndarray | None:
    if x is None:
        return None
    a = _clean_float(np.asarray(x, dtype=np.float32))
    if a.size == 0:
        return None
    if a.ndim == 1:
        a = a[None, :]
    elif a.ndim > 2:
        a = a.reshape(-1, a.shape[-1])
    if a.shape[1] != RAW_PATCH_DIM:
        buf = np.zeros((a.shape[0], RAW_PATCH_DIM), dtype=np.float32)
        k = min(RAW_PATCH_DIM, a.shape[1])
        buf[:, :k] = a[:, :k]
        a = buf
    return a


def fuse_raw_stream(retina: np.ndarray | None = None,
                    byte_stream: np.ndarray | None = None,
                    body: np.ndarray | None = None,
                    max_tokens: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Fuse modality token arrays into (X[max_tokens, 48], mask[max_tokens])."""
    mt = max(1, int(max_tokens))
    X = np.zeros((mt, RAW_PATCH_DIM), dtype=np.float32)
    mask = np.zeros((mt,), dtype=np.float32)
    parts = [p for p in (_as_2d_tokens(body), _as_2d_tokens(retina), _as_2d_tokens(byte_stream))
             if p is not None and p.shape[0] > 0]
    if not parts:
        return X, mask
    total = sum(int(p.shape[0]) for p in parts)
    if total <= mt:
        cat = np.concatenate(parts, axis=0)
    else:
        # Water-filling budget allocation: small modalities keep all tokens,
        # large modalities share remaining budget evenly with zero wasted slots.
        order = sorted(range(len(parts)), key=lambda idx: parts[idx].shape[0])
        alloc = [0] * len(parts)
        rem = mt
        for pos, idx in enumerate(order):
            left = len(parts) - pos
            share = max(1, rem // left) if rem >= left else rem
            take = min(int(parts[idx].shape[0]), share)
            alloc[idx] = take
            rem -= take
        if rem > 0:
            for idx in order:
                cap = int(parts[idx].shape[0]) - alloc[idx]
                if cap > 0:
                    add = min(cap, rem)
                    alloc[idx] += add
                    rem -= add
                    if rem <= 0:
                        break
        kept: list[np.ndarray] = []
        for p, take in zip(parts, alloc):
            if take <= 0:
                continue
            if take >= p.shape[0]:
                kept.append(p)
            else:
                sel = np.linspace(0, p.shape[0] - 1, take).round().astype(np.int32)
                kept.append(p[sel])
        cat = np.concatenate(kept, axis=0)[:mt]
    n = int(cat.shape[0])
    X[:n] = np.nan_to_num(cat, nan=0.0, posinf=1.0, neginf=-1.0)
    mask[:n] = 1.0
    return X, mask


class MotorBabbler:
    """Online self-supervised action-effect learner discovering semantics from latent deltas."""

    def __init__(self, latent_dim: int = 32, lr: float = 0.4) -> None:
        self.latent_dim = max(1, int(latent_dim))
        self.lr = float(np.clip(lr, 1e-4, 1.0))
        self._mu: dict[Any, np.ndarray] = {}
        self._cnt: dict[Any, int] = {}

    def _vec(self, z: np.ndarray) -> np.ndarray:
        a = _clean_float(np.asarray(z, dtype=np.float32)).reshape(-1)
        if a.shape[0] == self.latent_dim:
            return a
        out = np.zeros((self.latent_dim,), dtype=np.float32)
        k = min(self.latent_dim, a.shape[0])
        out[:k] = a[:k]
        return out

    def update(self, z_prev: np.ndarray, z_next: np.ndarray, action_id: Any) -> np.ndarray:
        delta = self._vec(z_next) - self._vec(z_prev)
        cnt = self._cnt.get(action_id, 0) + 1
        self._cnt[action_id] = cnt
        if action_id not in self._mu:
            self._mu[action_id] = delta.copy()
        else:
            alpha = max(self.lr, 1.0 / float(cnt))
            self._mu[action_id] = ((1.0 - alpha) * self._mu[action_id] + alpha * delta).astype(np.float32)
        return self._mu[action_id].copy()

    def predict_delta(self, action_id: Any) -> np.ndarray:
        mu = self._mu.get(action_id)
        if mu is None:
            return np.zeros((self.latent_dim,), dtype=np.float32)
        return mu.copy()

    def action_embedding(self, action_id: Any) -> np.ndarray:
        mu = self.predict_delta(action_id)
        norm = float(np.linalg.norm(mu))
        if norm <= 1e-8:
            return np.zeros((self.latent_dim,), dtype=np.float32)
        return (mu / norm).astype(np.float32)

    def best_action(self, z_cur: np.ndarray, z_goal: np.ndarray,
                    legal_actions: Sequence[Any]) -> Any:
        acts = list(legal_actions or ())
        if not acts:
            return None
        zc = self._vec(z_cur)
        zg = self._vec(z_goal)
        best_a = acts[0]
        best_dist = float("inf")
        for a in acts:
            d = float(np.linalg.norm((zc + self.predict_delta(a)) - zg))
            if d < best_dist:
                best_dist = d
                best_a = a
        return best_a


__all__ = [
    "RAW_PATCH_DIM",
    "encode_2d_retina",
    "render_dict_2d",
    "encode_1d_bytes",
    "encode_body_raw",
    "fuse_raw_stream",
    "MotorBabbler",
]
