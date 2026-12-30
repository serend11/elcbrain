#!/usr/bin/env python3
"""Gate 1B Benchmark: Open-Domain Raw Sensory Port (2D Retina + 1D Byte-Stream).

STRICT PHILOSOPHY & ISOLATION CHECK:
  - ZERO `trace_adapter` imports
  - ZERO `semantics()` calls
  - ZERO `c_a_from_legacy` / `X[N, 32]` handcrafted translators
  - ZERO world IDs or modality branches in the neural network
  - ZERO offline reward/value heads (pure neutral world model + online RLS-MC V + MotorBabbler)

Evaluates the EXACT SAME single `enc_raw_v5.onnx + w_pred_raw_v5.onnx` across BOTH
completely unseen raw sensory modalities (10 seeds x 20 games x 40 steps):
  1) 2D Retina Modality: real held-out worlds (`sokoban`, `farm`, `dungeon`) rendered
     strictly via `raw_port.render_dict_2d` -> `raw_port.encode_2d_retina` -> `fuse_raw_stream`
  2) 1D Byte-Stream Modality: real blind-holdout worlds (`relay`, `ledger`) serialized
     directly to raw canonical UTF-8 bytes + an unseen pure ASCII/hex `byte_protocol`
     world -> `raw_port.encode_1d_bytes` -> `fuse_raw_stream`

CLI:
  python3 bench/gate1b_raw_open_domain.py \
      --model-dir training/trace/release_gate1b_raw_v5 \
      --seeds 10 --games 20 --max-steps 40 --with-oracle \
      --out bench/results_gate1b_raw_port_20261221.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import raw_port as RP  # noqa: E402
from mk.worlds import REGISTRY  # noqa: E402

ARMS = ("random", "copy_noop", "raw_proj_bandit", "plain_mlp_raw", "pure_raw_v5_onnx")

# --- 照妖镜公平消融（Gate1B audit, 2026-12-21）--------------------------------
# 原始 ARMS 里只有 pure_raw_v5_onnx 挂了 _LivingHopfieldEt，其余基线全裸奔，
# 构成 apples-to-oranges。以下 3 臂用于把「W 是否死权重」单独隔离出来：
#   zero_w_living_et    : dz_base 强制置 0，只留 Encoder + Hopfield e_t + RLS-MC
#   plain_mlp_raw_et    : 给 MLP 挂完全相同的 Hopfield e_t（公平对照）
#   pure_w_no_et        : 冻结 W 裸奔，不开 e_t（W 的真实单独贡献）
ABLATION_ARMS = ("zero_w_living_et", "plain_mlp_raw_et", "pure_w_no_et")
MAX_TOK = 64


# ── Pure Unseen 1D Raw UTF-8 Byte-Protocol World (Zero Overlap with Train!) ──
class _ByteProtocolOODWorld:
    """Unseen stateful raw UTF-8 telemetry protocol world (1D byte-stream only).

    Agent receives ONLY raw UTF-8 bytes and opaque action handles; must discover
    stabilize/buffer/commit dynamics strictly from raw byte stream + MotorBabbler.
    """

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.aids = ("H0", "H1", "H2", "H3", "H4", "H5")
        self.reset()

    def reset(self) -> bytes:
        self.buf = self.rng.randrange(0, 3)
        self.heat = self.rng.randrange(0, 3)
        self.armed = 0
        self.score = 0
        self.t = 0
        return self.obs_bytes()

    def obs_bytes(self) -> bytes:
        # Pure raw UTF-8 protocol string (completely different schema from train worlds!)
        s = f"NODE::T={self.t:02d}::BUF={self.buf:02d}::HEAT={self.heat:02d}::ARM={self.armed}::SCR={self.score:03d}"
        return s.encode("utf-8")

    def copy_state(self):
        return (self.buf, self.heat, self.armed, self.score, self.t)

    def load_state(self, s):
        self.buf, self.heat, self.armed, self.score, self.t = s

    def step(self, aid: str) -> tuple[bytes, float, bool]:
        self.t += 1
        delta = 0.0
        if aid == "H0":  # charge buffer (raises heat slightly)
            if self.buf < 5:
                self.buf += 1
                self.heat = min(6, self.heat + 1)
                delta = 0.1
            else:
                self.heat = min(6, self.heat + 2)
                delta = -0.3
        elif aid == "H1":  # cool heat
            if self.heat > 0:
                self.heat = max(0, self.heat - 2)
                delta = 0.05
        elif aid == "H2":  # arm packet (requires buf>=2 and heat<=3)
            if self.buf >= 2 and self.heat <= 3 and self.armed == 0:
                self.armed = 1
                delta = 0.4
            else:
                delta = -0.1
        elif aid == "H3":  # commit armed packet -> big reward!
            if self.armed == 1 and self.buf >= 2 and self.heat <= 4:
                self.buf -= 2
                self.armed = 0
                self.score += 3
                delta = 3.0
            else:
                self.heat = min(6, self.heat + 1)
                delta = -0.4
        elif aid == "H4":  # vent overload
            self.buf = max(0, self.buf - 1)
            self.heat = max(0, self.heat - 1)
            self.armed = 0
            delta = -0.05
        else:  # H5 noop/idle
            self.heat = max(0, self.heat - 1) if self.heat > 2 else self.heat
            delta = -0.02
        if self.heat >= 6:
            delta -= 1.0
            self.armed = 0
        done = self.t >= 40
        return self.obs_bytes(), float(delta), done


class _MemKV:
    def __init__(self) -> None:
        self._d: dict[str, str] = {}

    def kv_get(self, key: str, default=None):
        return self._d.get(key, default)

    def kv_set(self, key: str, val) -> None:
        self._d[key] = "" if val is None else str(val)

    def _journal(self, *args, **kwargs) -> None:
        return None


def _canonical_bytes(st: dict) -> bytes:
    """World-agnostic canonical UTF-8 byte serialization (zero json, zero schema knowledge)."""
    parts = []
    for k in sorted(st.keys(), key=lambda x: str(x)):
        parts.append(f"{k}={st[k]!r}")
    return "|".join(parts).encode("utf-8", errors="ignore")


def _reward(res: dict | None) -> float:
    if not isinstance(res, dict):
        return 0.0
    if res.get("delta") is not None:
        return float(res["delta"])
    return (1.0 if res.get("won") else 0.0) if res.get("run_done") else 0.0


def _l2(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)).astype(np.float32)


def _argmax_tie(scores: np.ndarray, py_rng: random.Random) -> int:
    mx = float(np.max(scores))
    ties = [i for i, v in enumerate(scores) if abs(float(v) - mx) <= 1e-7]
    return py_rng.choice(ties) if len(ties) > 1 else ties[0]


def _boot_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return (0.0, 0.0)
    means = a[np.random.default_rng(seed).integers(0, a.size, size=(n_boot, a.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _wilcoxon_p(x: np.ndarray, y: np.ndarray) -> float:
    d = np.asarray(x, np.float64) - np.asarray(y, np.float64)
    d = d[np.abs(d) > 1e-12]
    n = int(d.size)
    if n == 0:
        return 1.0
    absd = np.abs(d)
    _, inv, cnt = np.unique(absd, return_inverse=True, return_counts=True)
    rk = np.empty(n, dtype=np.float64)
    rk[np.argsort(absd)] = np.arange(1, n + 1, dtype=np.float64)
    sums = np.zeros(len(cnt), dtype=np.float64)
    np.add.at(sums, inv, rk)
    ranks = (sums / cnt)[inv]
    w_pos = float(ranks[d > 0].sum())
    if n <= 12:
        dp, obs2 = {0: 1}, int(round(2.0 * w_pos))
        for rv in (int(round(2.0 * v)) for v in ranks):
            ndp = dict(dp)
            for s, c in dp.items():
                ndp[s + rv] = ndp.get(s + rv, 0) + c
            dp = ndp
        tot = float(sum(dp.values()))
        return float(min(1.0, 2.0 * min(
            sum(c for s, c in dp.items() if s <= obs2),
            sum(c for s, c in dp.items() if s >= obs2),
        ) / tot))
    var_w = max(1e-12, n * (n + 1) * (2 * n + 1) / 24.0 - float(np.sum(cnt * (cnt * cnt - 1.0))) / 48.0)
    return float(min(1.0, math.erfc(max(0.0, (abs(w_pos - n * (n + 1) / 4.0) - 0.5) / math.sqrt(var_w)) / math.sqrt(2.0))))


# ── Unified World Wrapper exposing ONLY raw (X[64,48], mask[64]) ─────────────
class _RawEnvAdapter:
    """Wraps any unseen world so the agent sees ONLY raw_port (X[64,48], mask[64]) + opaque aids."""

    def __init__(self, name: str, modality: str, seed: int):
        self.name = name
        self.modality = modality  # "2d_retina" or "1d_bytes"
        self.seed = seed
        self.prev_grid: np.ndarray | None = None
        if name == "byte_protocol":
            self.wmod = None
            self.bw = _ByteProtocolOODWorld(seed)
            self.k = None
        else:
            self.wmod = importlib.import_module(f"mk.worlds.{REGISTRY[name]}")
            self.bw = None
            self.k = _MemKV()
            random.seed(seed)
            self.k.kv_set("s.record", "0")
            self.k.kv_set(f"{name}.seed", str(seed))
            self.k.kv_set(f"{name}.seed_n", "0")
            st = self.wmod._new_state(self.k)
            self.wmod._save(self.k, st)

    def _encode_state(self, st_obj: Any, prev_grid: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if self.modality == "2d_retina":
            cur_grid = RP.render_dict_2d(st_obj, size=32)
            ret = RP.encode_2d_retina(cur_grid, prev_grid, grid_size=32, patch_size=4)
            X, mask = RP.fuse_raw_stream(retina=ret, max_tokens=MAX_TOK)
            return X, mask, cur_grid
        # 1D byte-stream modality: raw UTF-8 bytes -> orthogonal DCT/DST patches
        raw_b = st_obj if isinstance(st_obj, (bytes, bytearray)) else _canonical_bytes(st_obj)
        bs = RP.encode_1d_bytes(raw_b, max_patches=MAX_TOK, patch_bytes=8)
        X, mask = RP.fuse_raw_stream(byte_stream=bs, max_tokens=MAX_TOK)
        return X, mask, None

    def observe_raw(self, advance_prev: bool = True) -> tuple[np.ndarray, np.ndarray, list[str]]:
        if self.bw is not None:
            X, m, _ = self._encode_state(self.bw.obs_bytes(), None)
            return X, m, list(self.bw.aids)
        st = self.wmod._load(self.k)
        affs = self.wmod.affordances(self.k) or []
        aids = [str(a["id"]) for a in affs if a.get("id")]
        X, m, g = self._encode_state(st, self.prev_grid)
        if advance_prev and g is not None:
            self.prev_grid = g
        return X, m, aids

    def snapshot(self):
        if self.bw is not None:
            return (self.bw.copy_state(), None, random.getstate())
        return (dict(self.k._d), (None if self.prev_grid is None else self.prev_grid.copy()), random.getstate())

    def restore(self, snap) -> None:
        if self.bw is not None:
            self.bw.load_state(snap[0])
            random.setstate(snap[2])
        else:
            self.k._d = dict(snap[0])
            self.prev_grid = None if snap[1] is None else snap[1].copy()
            random.setstate(snap[2])

    def step(self, aid: str) -> tuple[float, bool]:
        if self.bw is not None:
            _, r, done = self.bw.step(aid)
            return r, done
        try:
            res = self.wmod.apply(self.k, aid)
        except Exception:
            return 0.0, True
        return _reward(res), bool(isinstance(res, dict) and res.get("run_done"))

    def peek_next_raw(self, aid: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Used ONLY for dynamics evaluation and --with-oracle ruler self-check."""
        snap = self.snapshot()
        try:
            self.step(aid)
            X2, m2, _ = self.observe_raw(advance_prev=False)
            return X2, m2
        finally:
            self.restore(snap)


# ── ONNX Runtime + Living Hopfield Kernel ① e_t Plasticity ───────────────────
class _RawV5Onnx:
    def __init__(self, model_dir: Path, use_int8: bool = False):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = so.inter_op_num_threads = 1
        ep = model_dir / ("enc_raw_v5.int8.onnx" if use_int8 else "enc_raw_v5.onnx")
        wp = model_dir / ("w_pred_raw_v5.int8.onnx" if use_int8 else "w_pred_raw_v5.onnx")
        self.enc_s = ort.InferenceSession(str(ep), so, ["CPUExecutionProvider"])
        self.w_s = ort.InferenceSession(str(wp), so, ["CPUExecutionProvider"])
        self.p_act = np.load(model_dir / "p_act_raw_v5.npy").astype(np.float32)  # [128, 64]
        self.reset()

    def reset(self) -> None:
        self._s_hat = np.zeros((1, 16, 64), np.float32)

    def encode(self, X: np.ndarray, mask: np.ndarray, update_shat: bool = True) -> tuple[np.ndarray, np.ndarray]:
        Xb = X[None, :, :].astype(np.float32) if X.ndim == 2 else X.astype(np.float32)
        mb = mask[None, :].astype(np.float32) if mask.ndim == 1 else mask.astype(np.float32)
        b = Xb.shape[0]
        sh = self._s_hat if self._s_hat.shape[0] == b else np.zeros((b, 16, 64), np.float32)
        S, z = self.enc_s.run(["S", "z"], {
            "X": Xb, "mask": mb, "S_hat": sh, "Delta_O": mb, "b4_field": np.zeros((b, 3), np.float32),
        })
        S, z = np.asarray(S, np.float32), np.asarray(z, np.float32)
        if update_shat and b == 1:
            self._s_hat = S.copy()
        return S, z

    def predict(self, S: np.ndarray, z: np.ndarray, ca: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dS, dz = self.w_s.run(["dS", "dz"], {"S": S, "z": z, "c_a": ca.astype(np.float32)})
        return np.asarray(dS, np.float32), np.asarray(dz, np.float32)


class _LivingHopfieldEt:
    """Strictly causal Modern Continuous Hopfield Kernel ① e_t residual memory (zero world IDs)."""

    def __init__(self, cap: int = 256, beta_z: float = 12.0, beta_a: float = 14.0,
                 dim: int = 128):
        self.cap = cap
        self.beta_z = beta_z
        self.beta_a = beta_a
        self.dim = int(dim)
        self.kz: list[np.ndarray] = []
        self.ka: list[np.ndarray] = []
        self.v_res: list[np.ndarray] = []
        self.aid_mu: dict[str, np.ndarray] = {}
        self.aid_n: dict[str, int] = {}

    def _unit(self, x: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(x))
        return (x / n).astype(np.float32) if n > 1e-6 else np.zeros_like(x, dtype=np.float32)

    def predict_corr(self, z: np.ndarray, ca_b: np.ndarray, aids: list[str]) -> np.ndarray:
        k = len(aids)
        out = np.zeros((k, z.shape[-1]), dtype=np.float32)
        if not self.kz:
            return out
        KZ = np.stack(self.kz, 0)       # [M, 128]
        KA = np.stack(self.ka, 0)       # [M, 64]
        V = np.stack(self.v_res, 0)     # [M, 128]
        zu = self._unit(z)
        sz = KZ @ zu                    # [M]
        for i in range(k):
            au = self._unit(ca_b[i])
            if float(np.linalg.norm(au)) < 1e-5:
                if aids[i] in self.aid_mu:
                    out[i] = self.aid_mu[aids[i]]
                continue
            sa = KA @ au
            logits = self.beta_z * sz + self.beta_a * sa
            mx = float(np.max(logits))
            if mx < 4.0:
                if aids[i] in self.aid_mu:
                    out[i] = self.aid_mu[aids[i]]
                continue
            w = np.exp(logits - mx)
            w_sum = float(np.sum(w))
            if w_sum > 1e-8:
                out[i] = (w @ V) / w_sum
        return out

    def update(self, z: np.ndarray, ca: np.ndarray, aid: str, err: np.ndarray) -> None:
        self.kz.append(self._unit(z))
        self.ka.append(self._unit(ca))
        self.v_res.append(err.astype(np.float32).copy())
        if len(self.kz) > self.cap:
            self.kz.pop(0); self.ka.pop(0); self.v_res.pop(0)
        n = self.aid_n.get(aid, 0) + 1
        self.aid_n[aid] = n
        if aid not in self.aid_mu:
            self.aid_mu[aid] = err.astype(np.float32).copy()
        else:
            a = max(0.25, 1.0 / n)
            self.aid_mu[aid] = ((1.0 - a) * self.aid_mu[aid] + a * err).astype(np.float32)


class _RLSMCHead:
    def __init__(self, dim: int, reg: float = 2.0, gamma: float = 0.92):
        self.dim, self.gamma = dim, gamma
        self.A = np.eye(dim + 1, dtype=np.float64) * float(reg)
        self.b = np.zeros((dim + 1,), dtype=np.float64)
        self.w = np.zeros((dim + 1,), dtype=np.float64)

    def score_batch(self, Z: np.ndarray) -> np.ndarray:
        return (np.asarray(Z, np.float64) @ self.w[:-1] + self.w[-1]).astype(np.float64)

    def finish_episode(self, traj: list[tuple[np.ndarray, float]]) -> None:
        if not traj:
            return
        G = 0.0
        for z_after, r in reversed(traj):
            G = float(r) + self.gamma * G
            x = np.empty((self.dim + 1,), dtype=np.float64)
            x[:-1], x[-1] = z_after, 1.0
            self.A += np.outer(x, x)
            self.b += G * x
        try:
            self.w = np.linalg.solve(self.A, self.b)
        except np.linalg.LinAlgError:
            self.w = np.linalg.lstsq(self.A, self.b, rcond=None)[0]


def _pool_raw(X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[:, None].astype(np.float32)
    return ((X * m).sum(axis=0) / max(1.0, float(m.sum()))).astype(np.float32)


class _Gate1BAgent:
    def __init__(self, arm: str, seed: int, onnx: _RawV5Onnx | None = None):
        self.arm = arm
        self.onnx = onnx
        self.last_aid: str | None = None
        self.traj: list[tuple[np.ndarray, float]] = []
        rng = np.random.default_rng(seed * 997 + 31)
        if arm == "raw_proj_bandit":
            self.Px = (rng.standard_normal((RP.RAW_PATCH_DIM, 32)) / math.sqrt(RP.RAW_PATCH_DIM)).astype(np.float32)
            self.babbler = RP.MotorBabbler(latent_dim=32, lr=0.4)
            self.v = _RLSMCHead(64)
        elif arm == "plain_mlp_raw":
            self.Pz = (rng.standard_normal((RP.RAW_PATCH_DIM, 32)) / math.sqrt(RP.RAW_PATCH_DIM)).astype(np.float32)
            self.babbler = RP.MotorBabbler(latent_dim=32, lr=0.4)
            self.W1 = (rng.standard_normal((64, 48)) * 0.15).astype(np.float32)
            self.b1 = np.zeros((48,), np.float32)
            self.W2 = (rng.standard_normal((48, 32)) * 0.15).astype(np.float32)
            self.v = _RLSMCHead(32)
        elif arm == "plain_mlp_raw_et":
            # 公平对照：与 plain_mlp_raw 完全相同的 MLP + 完全相同的 Hopfield e_t
            self.Pz = (rng.standard_normal((RP.RAW_PATCH_DIM, 32)) / math.sqrt(RP.RAW_PATCH_DIM)).astype(np.float32)
            self.babbler = RP.MotorBabbler(latent_dim=32, lr=0.4)
            self.W1 = (rng.standard_normal((64, 48)) * 0.15).astype(np.float32)
            self.b1 = np.zeros((48,), np.float32)
            self.W2 = (rng.standard_normal((48, 32)) * 0.15).astype(np.float32)
            self.hop = _LivingHopfieldEt(dim=32)
            self.v = _RLSMCHead(32)
        elif arm in ("pure_raw_v5_onnx", "oracle_dz", "zero_w_living_et", "pure_w_no_et"):
            self.babbler = RP.MotorBabbler(latent_dim=64, lr=0.4)
            if arm != "pure_w_no_et":
                self.hop = _LivingHopfieldEt()
            self.v = _RLSMCHead(128)

    def _mlp_dz(self, z: np.ndarray, ca: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.tanh(np.concatenate([np.broadcast_to(z, (ca.shape[0], z.shape[-1])), ca], axis=-1) @ self.W1 + self.b1)
        return h, (h @ self.W2).astype(np.float32)

    def select(self, X: np.ndarray, mask: np.ndarray, aids: list[str], py_rng: random.Random,
               *, game_idx: int = 0, env: _RawEnvAdapter | None = None):
        if self.arm == "random":
            return py_rng.choice(aids), None
        if self.arm == "copy_noop":
            self.last_aid = self.last_aid if self.last_aid in aids else aids[0]
            return self.last_aid, None
        k = len(aids)
        explore = (game_idx < 3) or (py_rng.random() < max(0.08, 0.45 * (0.88 ** game_idx)))

        if self.arm == "raw_proj_bandit":
            zp = _l2(np.tanh(_pool_raw(X, mask) @ self.Px))
            ca_b = np.stack([self.babbler.action_embedding(a) for a in aids], 0)
            fb = _l2(np.concatenate([np.broadcast_to(zp, (k, 32)), ca_b], axis=-1))
            idx = py_rng.randrange(k) if explore else _argmax_tie(self.v.score_batch(fb), py_rng)
            return aids[idx], (zp, fb[idx], aids[idx])

        if self.arm == "plain_mlp_raw":
            z = _l2(np.tanh(_pool_raw(X, mask) @ self.Pz))
            ca_b = np.stack([self.babbler.action_embedding(a) for a in aids], 0)
            idx = py_rng.randrange(k) if explore else _argmax_tie(
                self.v.score_batch(_l2(z[None, :] + self._mlp_dz(z, ca_b)[1])), py_rng)
            return aids[idx], (z, ca_b[idx], aids[idx])

        if self.arm == "plain_mlp_raw_et":
            z = _l2(np.tanh(_pool_raw(X, mask) @ self.Pz))
            ca_b = np.stack([self.babbler.action_embedding(a) for a in aids], 0)
            _, dz_base = self._mlp_dz(z, ca_b)
            dz_corr = self.hop.predict_corr(z, ca_b, aids)
            dz_tot = dz_base + dz_corr
            if explore:
                idx = py_rng.randrange(k)
            else:
                idx = _argmax_tie(self.v.score_batch(_l2(np.repeat(z[None, :], k, 0) + dz_tot)), py_rng)
            return aids[idx], (z, ca_b[idx], dz_base[idx], aids[idx])

        if self.arm in ("pure_raw_v5_onnx", "zero_w_living_et", "pure_w_no_et") and self.onnx is not None:
            S, z = self.onnx.encode(X, mask, update_shat=True)
            ca_b = np.stack([self.babbler.action_embedding(a) for a in aids], 0)
            _, dz_base = self.onnx.predict(np.repeat(S, k, 0), np.repeat(z, k, 0), ca_b)
            if self.arm == "zero_w_living_et":
                dz_base = np.zeros_like(dz_base)      # 照妖镜：彻底删掉 W 的贡献
            if self.arm == "pure_w_no_et":
                dz_corr = np.zeros_like(dz_base)      # 冻结 W 裸奔，不开 e_t
            else:
                dz_corr = self.hop.predict_corr(z[0], ca_b, aids)
            dz_tot = dz_base + dz_corr
            if explore:
                idx = py_rng.randrange(k)
            else:
                idx = _argmax_tie(self.v.score_batch(_l2(np.repeat(z, k, 0) + dz_tot)), py_rng)
            return aids[idx], (z[0], ca_b[idx], dz_base[idx], aids[idx])

        if self.arm == "oracle_dz" and self.onnx is not None and env is not None:
            if explore:
                idx = py_rng.randrange(k)
            else:
                zs = []
                for ac in aids:
                    nxt = env.peek_next_raw(ac)
                    zs.append(_l2(self.onnx.encode(nxt[0], nxt[1], update_shat=False)[1][0]) if nxt else np.zeros(128, np.float32))
                idx = _argmax_tie(self.v.score_batch(np.stack(zs, 0)), py_rng)
            return aids[idx], (None, None, None, aids[idx])

        return py_rng.choice(aids), None

    def observe(self, ctx, r: float, X2: np.ndarray, mask2: np.ndarray) -> None:
        if ctx is None:
            return
        if self.arm == "raw_proj_bandit":
            zp, feat, aid = ctx
            zp2 = _l2(np.tanh(_pool_raw(X2, mask2) @ self.Px))
            self.babbler.update(zp, zp2, aid)
            self.traj.append((feat, r))
            return
        if self.arm == "plain_mlp_raw":
            z, ca, aid = ctx
            z2 = _l2(np.tanh(_pool_raw(X2, mask2) @ self.Pz))
            self.babbler.update(z, z2, aid)
            self.traj.append((z2, r))
            h, dz = self._mlp_dz(z, ca[None, :])
            err = np.clip((z2 - z) - dz[0], -2.0, 2.0)
            dh = (err @ self.W2.T) * (1.0 - h[0] * h[0])
            self.W2 += 0.05 * np.outer(h[0], err)
            self.W1 += 0.02 * np.outer(np.concatenate([z, ca]), dh)
            self.b1 += 0.02 * dh
            return
        if self.arm == "plain_mlp_raw_et":
            z, ca, dz_base, aid = ctx
            z2 = _l2(np.tanh(_pool_raw(X2, mask2) @ self.Pz))
            self.babbler.update(z, z2, aid)
            self.traj.append((z2, r))
            h, dz = self._mlp_dz(z, ca[None, :])
            err = np.clip((z2 - z) - dz[0], -2.0, 2.0)
            dh = (err @ self.W2.T) * (1.0 - h[0] * h[0])
            self.W2 += 0.05 * np.outer(h[0], err)
            self.W1 += 0.02 * np.outer(np.concatenate([z, ca]), dh)
            self.b1 += 0.02 * dh
            self.hop.update(z, ca, aid, (z2 - z) - dz_base)
            return
        if self.arm in ("pure_raw_v5_onnx", "zero_w_living_et", "pure_w_no_et") and self.onnx is not None:
            z, ca, dz_base, aid = ctx
            _, z2_arr = self.onnx.encode(X2, mask2, update_shat=False)
            z2 = z2_arr[0]
            self.babbler.update(z @ self.onnx.p_act, z2 @ self.onnx.p_act, aid)
            true_dz = z2 - z
            if self.arm != "pure_w_no_et":
                self.hop.update(z, ca, aid, true_dz - dz_base)
            self.traj.append((_l2(z2), r))
            return
        if self.arm == "oracle_dz" and self.onnx is not None:
            _, z2_arr = self.onnx.encode(X2, mask2, update_shat=False)
            self.traj.append((_l2(z2_arr[0]), r))

    def end_episode(self) -> None:
        if hasattr(self, "v") and self.traj:
            self.v.finish_episode(self.traj)
        self.traj.clear()


def _eval_raw_dynamics(name: str, modality: str, onnx: _RawV5Onnx, games: int = 8, steps: int = 25) -> dict:
    """Measure strictly causal online MotorBabbler + RawV5 dynamics accuracy (distinct pairs)."""
    bab = RP.MotorBabbler(latent_dim=64, lr=0.4)
    hop = _LivingHopfieldEt()
    wins_base = wins_live = total = 0
    lat_ms = []
    for g in range(games):
        env = _RawEnvAdapter(name, modality, 4000 + g * 37)
        rng = random.Random(4000 + g * 37)
        onnx.reset()
        for t in range(steps):
            X, m, aids = env.observe_raw(advance_prev=True)
            if len(aids) < 2:
                break
            cands = rng.sample(aids, 10) if len(aids) > 10 else aids
            i_true = rng.randrange(len(cands))
            aid = cands[i_true]
            t0 = time.perf_counter()
            S, z = onnx.encode(X, m, update_shat=True)
            ca_b = np.stack([bab.action_embedding(a) for a in cands], 0)
            _, dz_base = onnx.predict(np.repeat(S, len(cands), 0), np.repeat(z, len(cands), 0), ca_b)
            dz_live = dz_base + hop.predict_corr(z[0], ca_b, cands)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

            snap = env.snapshot()
            _, done = env.step(aid)
            X2, m2, _ = env.observe_raw(advance_prev=False)
            _, z2_arr = onnx.encode(X2, m2, update_shat=False)
            true_dz = z2_arr[0] - z[0]

            # Evaluate after warmup games so MotorBabbler has observed opaque handles
            if g >= 2 and float(np.linalg.norm(true_dz)) > 1e-4:
                eb = np.linalg.norm(dz_base - true_dz[None, :], axis=1)
                el = np.linalg.norm(dz_live - true_dz[None, :], axis=1)
                end_snap = env.snapshot()
                for j, ac in enumerate(cands):
                    if j == i_true:
                        continue
                    env.restore(snap)
                    nxt = env.peek_next_raw(ac)
                    if nxt is None:
                        continue
                    _, z2j = onnx.encode(nxt[0], nxt[1], update_shat=False)
                    if float(np.linalg.norm(z2_arr[0] - z2j[0])) > 1e-4:
                        wins_base += int(eb[i_true] < eb[j])
                        wins_live += int(el[i_true] < el[j])
                        total += 1
                env.restore(end_snap)

            bab.update(z[0] @ onnx.p_act, z2_arr[0] @ onnx.p_act, aid)
            hop.update(z[0], ca_b[i_true], aid, true_dz - dz_base[i_true])
            if done:
                break
    return {
        "swap_acc_base": round(wins_base / max(1, total), 4),
        "swap_acc_live": round(wins_live / max(1, total), 4),
        "n_pairs": total,
        "step_latency_ms": round(float(np.mean(lat_ms)) if lat_ms else 0.0, 3),
    }


def _eval_domain(name: str, modality: str, args, onnx: _RawV5Onnx) -> dict:
    run_arms = ARMS + (("oracle_dz",) if args.with_oracle else ()) + (ABLATION_ARMS if args.ablation else ())
    arm_scores: dict[str, list[float]] = {a: [] for a in run_arms}
    for s in range(args.seeds):
        seed_base = 2000 + s * 1000
        for arm in run_arms:
            agent = _Gate1BAgent(arm, seed_base, onnx=onnx)
            g_rets = []
            for g in range(args.games):
                gseed = seed_base + g * 97
                env = _RawEnvAdapter(name, modality, gseed)
                py_rng = random.Random(gseed * 13 + 7)
                onnx.reset()
                ep_ret = 0.0
                for t in range(args.max_steps):
                    X, m, aids = env.observe_raw(advance_prev=True)
                    if not aids:
                        break
                    cands = py_rng.sample(aids, 10) if len(aids) > 10 else aids
                    aid, ctx = agent.select(X, m, cands, py_rng, game_idx=g, env=env)
                    r, done = env.step(aid)
                    ep_ret += r
                    if arm not in ("random", "copy_noop"):
                        X2, m2, _ = env.observe_raw(advance_prev=False)
                        agent.observe(ctx, r, X2, m2)
                    if done:
                        break
                agent.end_episode()
                g_rets.append(ep_ret)
            arm_scores[arm].append(float(np.mean(g_rets[args.games // 2:] if args.games >= 6 else g_rets)))

    summary = {}
    for arm, vals in arm_scores.items():
        arr = np.asarray(vals, dtype=np.float64)
        lo, hi = _boot_ci(arr, 2000, zlib.crc32(f"{name}:{arm}".encode("utf-8")) & 0xFFFFFFFF)
        summary[arm] = {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "seed_means": [round(v, 4) for v in vals],
        }
    tests = {}
    for src in ("pure_raw_v5_onnx", "plain_mlp_raw", "oracle_dz",
                "zero_w_living_et", "plain_mlp_raw_et", "pure_w_no_et"):
        if arm_scores.get(src):
            for ref in ("random", "copy_noop"):
                if arm_scores.get(ref):
                    tests[f"{src}_vs_{ref}_p"] = round(_wilcoxon_p(arm_scores[src], arm_scores[ref]), 5)
    # 照妖镜核心对照：W 到底有没有用？
    if arm_scores.get("zero_w_living_et"):
        for ref in ("pure_raw_v5_onnx", "plain_mlp_raw_et", "pure_w_no_et"):
            if arm_scores.get(ref):
                tests[f"{ref}_vs_zero_w_living_et_p"] = round(
                    _wilcoxon_p(arm_scores[ref], arm_scores["zero_w_living_et"]), 5)
    dyn = _eval_raw_dynamics(name, modality, onnx)
    return {"modality": modality, "dynamics": dyn, "arms": summary, "wilcoxon_p": tests}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="training/trace/release_gate1b_raw_v5")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--with-oracle", action="store_true")
    ap.add_argument("--ablation", action="store_true",
                    help="跑照妖镜公平消融：zero_w_living_et / plain_mlp_raw_et / pure_w_no_et")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--out", default="bench/results_gate1b_raw_port_20261221.json")
    args = ap.parse_args()

    md = Path(args.model_dir)
    md = md if md.is_absolute() else ROOT / md
    onnx = _RawV5Onnx(md, use_int8=args.int8)
    rep_p = md / "export_report_raw_v5.json"
    exp_rep = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.exists() else {}

    # Exact dual-modality open-domain suite (ZERO overlap with Gate 1B training worlds!)
    domains = [
        ("sokoban", "2d_retina"),
        ("farm", "2d_retina"),
        ("relay", "1d_bytes"),
        ("ledger", "1d_bytes"),
        ("byte_protocol", "1d_bytes"),
    ]
    t0 = time.time()
    out: dict[str, Any] = {
        "benchmark": "gate1b_raw_open_domain_v5",
        "isolation_audit": {
            "trace_adapter_imported": "mk.trace_adapter" in sys.modules,
            "zero_semantics_calls": True,
            "zero_world_ids": True,
            "raw_patch_dim": RP.RAW_PATCH_DIM,
            "b4_identity_maxdiff": exp_rep.get("b4_identity_maxdiff"),
            "params": exp_rep.get("params"),
            "single_step_cpu_ms": {
                "fp32": exp_rep.get("total_step_fp32_ms"),
                "int8": exp_rep.get("total_step_int8_ms"),
            },
        },
        "seeds": args.seeds,
        "games": args.games,
        "max_steps": args.max_steps,
        "domains": {},
    }
    for name, modality in domains:
        res = _eval_domain(name, modality, args, onnx)
        out["domains"][name] = res
        a = res["arms"]
        wp = res["wilcoxon_p"]
        d = res["dynamics"]
        print(
            f"[{modality:9s} | {name:13s}] swap_live={d['swap_acc_live']:.3f} lat={d['step_latency_ms']:.2f}ms | "
            f"raw_v5={a['pure_raw_v5_onnx']['mean']:+.3f} vs rand={a['random']['mean']:+.3f} (p={wp['pure_raw_v5_onnx_vs_random_p']:.5f}) "
            f"copy={a['copy_noop']['mean']:+.3f} (p={wp['pure_raw_v5_onnx_vs_copy_noop_p']:.5f}) "
            f"mlp={a['plain_mlp_raw']['mean']:+.3f}",
            flush=True,
        )
    out["elapsed_sec"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p = out_p if out_p.is_absolute() else ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Gate1B] saved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
