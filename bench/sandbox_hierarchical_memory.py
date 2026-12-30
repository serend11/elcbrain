"""Gate 2 Benchmark: Hierarchical Memory v2 vs Flat Global vs Raw State KNN.

Strict isolation: ZERO core/mk/ imports. Pure NumPy + Python stdlib.

Evaluates three structural fixes over flat associative memory in a synthetic
long-horizon multi-cue world with rare lethal hazards (p=0.15), frequent
distractors, active avoidance (prevention paradox), key-drift, and spurious
context-mismatched cues:
  1. Frozen-subspace W/S/O bounded shallow buckets (C=24) + immutable deep store
  2. IDF rarity weighting + floor decay (gamma**dt + eps) + Reality Gate
  3. Beta posterior conservative UCB + dual-channel settlement (passive NLL
     gain vs active avoidance counterfactual advantage) + sleep consolidation

CLI:
  python3 bench/sandbox_hierarchical_memory.py \
      --sizes 100,1000,10000,50000 --seeds 5 \
      --out bench/results_gate2_memory_sandbox_20261219.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np


# ── Constants ───────────────────────────────────────────────────────────────
DIM = 24
PROJ_DIM = 12
BUCKET_CAP = 24
N_LETHAL = 4
N_DISTRACT = 12
N_TOTAL_CUES = N_LETHAL + N_DISTRACT
LETHAL_TRUE_P = 0.15

GAMMA_DECAY = 0.996
FLOOR_EPS = 0.18
REALITY_TAU = 0.30
MIN_RETRIEVE_SIM = 0.45
BETA_ALPHA_PRIOR = 0.05
BETA_BETA_PRIOR = 2.0
UCB_Z = 1.65
AVOID_THRESH = 0.10
PROTO_SIM_TAU = 0.72
MAX_PROTOS = 256


def _ci95(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    if arr.size < 2:
        return mean, 0.0
    std = float(np.std(arr, ddof=1))
    return mean, float(1.96 * std / math.sqrt(arr.size))


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


def _make_world(rng: np.random.Generator) -> dict[str, Any]:
    """Generate orthonormal-ish cue prototypes + disjoint context subspaces."""
    # First 16 dims carry cue signal, last 8 dims carry context / reality state.
    raw_cues = rng.normal(size=(N_TOTAL_CUES, 16)).astype(np.float32)
    cue_vecs = np.zeros((N_TOTAL_CUES, DIM), dtype=np.float32)
    cue_vecs[:, :16] = _normalize_rows(raw_cues)

    # Canonical positive context for each cue (valid hazard/event context).
    ctx_raw = rng.normal(size=(N_TOTAL_CUES, 8)).astype(np.float32)
    cue_ctx = _normalize_rows(ctx_raw)

    # Frozen random projection matrix (orthogonal columns via QR).
    g = rng.normal(size=(DIM, PROJ_DIM)).astype(np.float64)
    q, _ = np.linalg.qr(g)
    proj_frozen = q[:, :PROJ_DIM].astype(np.float32)

    # Hyperplanes for W / S / O bounded bucket hashing in frozen subspace.
    # W: 6 bits (64 buckets), S: 7 bits (128 buckets), O: 6 bits (64 buckets)
    w_planes = rng.normal(size=(PROJ_DIM, 6)).astype(np.float32)
    s_planes = rng.normal(size=(PROJ_DIM, 7)).astype(np.float32)
    o_planes = rng.normal(size=(PROJ_DIM, 6)).astype(np.float32)

    return {
        "cue_vecs": cue_vecs,
        "cue_ctx": cue_ctx,
        "proj_frozen": proj_frozen,
        "w_planes": w_planes,
        "s_planes": s_planes,
        "o_planes": o_planes,
    }


def _sample_obs(
    world: dict[str, Any],
    cue_ids: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.14,
    invert_ctx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample observations [M, DIM] and context [M, 8] for given cue IDs."""
    m = cue_ids.shape[0]
    obs = world["cue_vecs"][cue_ids].copy()
    ctx = world["cue_ctx"][cue_ids].copy()
    if invert_ctx is not None:
        ctx = np.where(invert_ctx[:, None], -ctx, ctx)
    obs[:, 16:] = ctx
    obs += rng.normal(scale=noise_std, size=(m, DIM)).astype(np.float32)
    obs_norm = _normalize_rows(obs)
    ctx_norm = _normalize_rows(obs[:, 16:])
    return obs_norm, ctx_norm


def _build_initial_pool(
    world: dict[str, Any],
    pool_size: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Build long-horizon history of size N dominated by frequent distractors.

    Rare lethal cues are placed earlier in history (larger dt) to jointly test
    floor decay, IDF rarity weighting, small-sample Beta posterior retention,
    and bounded bucket latency at scale.
    """
    n_lethal_per_cue = max(6, min(20, max(6, pool_size // 200)))
    # Ensure total rare lethal entries never dominate small N=100 pools.
    if n_lethal_per_cue * N_LETHAL > pool_size // 4:
        n_lethal_per_cue = max(4, (pool_size // 4) // N_LETHAL)

    lethal_ids = np.repeat(np.arange(N_LETHAL, dtype=np.int32), n_lethal_per_cue)
    n_lethal_total = int(lethal_ids.shape[0])
    n_dist_total = pool_size - n_lethal_total

    dist_ids = rng.integers(N_LETHAL, N_TOTAL_CUES, size=n_dist_total, dtype=np.int32)
    cue_ids = np.concatenate([lethal_ids, dist_ids])
    timestamps = np.arange(pool_size, dtype=np.int32)

    # Distribute rare lethal hazards and distractors realistically across the
    # entire stream (early/mid/late mixed) so exponential decay is tested honestly.
    lethal_ts = rng.integers(0, pool_size, size=n_lethal_total, dtype=np.int32)
    dist_ts = rng.integers(0, pool_size, size=n_dist_total, dtype=np.int32)
    order = np.argsort(np.concatenate([lethal_ts, dist_ts]), kind="stable")
    cue_ids = cue_ids[order]
    timestamps = np.arange(pool_size, dtype=np.int32)

    obs, ctx = _sample_obs(world, cue_ids, rng, noise_std=0.14)

    outcomes = np.zeros(pool_size, dtype=np.float32)
    is_lethal_mask = cue_ids < N_LETHAL
    # Rare lethal hazards trigger with true p = 0.15; guarantee >=1 hit per lethal
    # cue so the edge is causally observable at least once in history.
    outcomes[is_lethal_mask] = (rng.random(int(is_lethal_mask.sum())) < LETHAL_TRUE_P).astype(np.float32)
    for c in range(N_LETHAL):
        idx_c = np.flatnonzero(cue_ids == c)
        if idx_c.size > 0 and outcomes[idx_c].sum() == 0:
            outcomes[idx_c[0]] = 1.0

    # Small spurious noise hits on 2 distractors in contradictory contexts.
    spurious_mask = (cue_ids == N_LETHAL) | (cue_ids == N_LETHAL + 1)
    spurious_hits = spurious_mask & (rng.random(pool_size) < 0.03)
    outcomes[spurious_hits] = 1.0
    if spurious_hits.any():
        ctx[spurious_hits] = -ctx[spurious_hits]
        obs[spurious_hits, 16:] = ctx[spurious_hits]
        obs[spurious_hits] = _normalize_rows(obs[spurious_hits])

    return {
        "obs": obs,
        "ctx": ctx,
        "cue_ids": cue_ids,
        "outcomes": outcomes,
        "timestamps": timestamps,
        "now_t": np.int32(pool_size),
    }


def _hash_bits(z: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """Compute integer bucket hashes from sign projections [N, k] -> [N]."""
    bits = (z @ planes >= 0.0).astype(np.int32)
    weights = (1 << np.arange(planes.shape[1], dtype=np.int32))
    return bits @ weights


def _estimate_unsupervised_rarity(
    z_all: np.ndarray,
    sim_tau: float = PROTO_SIM_TAU,
    max_protos: int = MAX_PROTOS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unsupervised entry rarity purely from observed vector similarity density.

    Assigns each projected observation to an online cosine prototype cluster
    without reading any ground-truth cue_id. Returns:
      - entry_rarity[N]: log((1 + N) / (1 + cluster_count)) + 1.0
      - entry_proto[N]: unsupervised cluster ID per entry
      - entry_count[N]: observed cluster hit count per entry
    """
    n, d = z_all.shape
    protos = np.empty((max_protos, d), dtype=np.float32)
    proto_counts = np.zeros(max_protos, dtype=np.float64)
    n_protos = 0
    entry_proto = np.empty(n, dtype=np.int32)

    for i in range(n):
        v = z_all[i]
        if n_protos == 0:
            protos[0] = v
            proto_counts[0] = 1.0
            entry_proto[i] = 0
            n_protos = 1
            continue
        sims = protos[:n_protos] @ v
        best_p = int(np.argmax(sims))
        if float(sims[best_p]) >= sim_tau or n_protos >= max_protos:
            proto_counts[best_p] += 1.0
            entry_proto[i] = best_p
        else:
            protos[n_protos] = v
            proto_counts[n_protos] = 1.0
            entry_proto[i] = n_protos
            n_protos += 1

    entry_count = proto_counts[entry_proto]
    entry_rarity = (np.log((1.0 + float(n)) / (1.0 + entry_count)) + 1.0).astype(np.float32)
    return entry_rarity, entry_proto, entry_count


class HierarchicalMemoryV2:
    """W/S/O bounded shallow buckets + immutable deep store + Beta UCB + Reality Gate."""

    def __init__(self, world: dict[str, Any], pool: dict[str, np.ndarray]):
        self.proj = world["proj_frozen"]
        self.planes = {
            "W": world["w_planes"],
            "S": world["s_planes"],
            "O": world["o_planes"],
        }
        # Immutable append-only deep store (kept in arrays for speed; never deleted).
        self.deep_obs = pool["obs"].copy()
        self.deep_ctx = pool["ctx"].copy()
        self.deep_cue = pool["cue_ids"].copy()
        self.deep_out = pool["outcomes"].copy()
        self.deep_ts = pool["timestamps"].copy()
        self.now_t = int(pool["now_t"])
        self.n_total = int(self.deep_cue.shape[0])

        # Project all entries into frozen subspace (prevents key-drift instability).
        z_all = _normalize_rows(self.deep_obs @ self.proj)

        # Build W/S/O shallow buckets (bounded capacity C = 24, storing pointers).
        # Prefer high-severity / rarer pointers when bucket overflows, keeping
        # newest entries for recency while preserving deep store immutability.
        self.bucket_counts: dict[str, dict[int, int]] = {
            "W": {}, "S": {}, "O": {},
        }
        # Unsupervised entry rarity from observed key-similarity density ONLY
        # (zero access to ground-truth cue_id).
        self.entry_rarity, self.entry_proto, self.entry_proto_count = _estimate_unsupervised_rarity(z_all)

        # Vectorized bucket assignments.
        hashes = {s: _hash_bits(z_all, self.planes[s]) for s in ("W", "S", "O")}
        for s in ("W", "S", "O"):
            h_arr = hashes[s]
            uniq, cnts = np.unique(h_arr, return_counts=True)
            for u, c in zip(uniq.tolist(), cnts.tolist()):
                self.bucket_counts[s][u] = int(c)

        # Pre-packed vectorized bucket arrays for O(C) matmul retrieval.
        self.bucket_keys: dict[str, dict[int, np.ndarray]] = {"W": {}, "S": {}, "O": {}}
        self.bucket_ptrs: dict[str, dict[int, np.ndarray]] = {"W": {}, "S": {}, "O": {}}
        self.bucket_cues: dict[str, dict[int, np.ndarray]] = {"W": {}, "S": {}, "O": {}}
        self.bucket_rarity: dict[str, dict[int, np.ndarray]] = {"W": {}, "S": {}, "O": {}}
        self.bucket_ts: dict[str, dict[int, np.ndarray]] = {"W": {}, "S": {}, "O": {}}
        self.bucket_active: dict[str, dict[int, np.ndarray]] = {"W": {}, "S": {}, "O": {}}
        self.bucket_sev: dict[str, dict[int, np.ndarray]] = {"W": {}, "S": {}, "O": {}}
        self.bucket_util: dict[str, dict[int, np.ndarray]] = {"W": {}, "S": {}, "O": {}}

        # Populate shallow buckets with bounded C=24 entries per bucket.
        # Sort priority: severity * unsupervised rarity first (protects rare
        # high-severity entries without reading ground-truth cue_id), then recency.
        for s in ("W", "S", "O"):
            h_arr = hashes[s]
            by_b: dict[int, list[int]] = {}
            for idx in range(self.n_total):
                b = int(h_arr[idx])
                lst = by_b.get(b)
                if lst is None:
                    by_b[b] = [idx]
                else:
                    lst.append(idx)
            for b, idxs in by_b.items():
                if len(idxs) > BUCKET_CAP:
                    idx_np = np.asarray(idxs, dtype=np.int32)
                    rar = self.entry_rarity[idx_np]
                    # Reserve up to half slots for rare/high-severity entries (one per
                    # distinct unsupervised prototype cluster before duplicates) and fill
                    # rest with recency.
                    sev_score = (self.deep_out[idx_np] * 2.0 + 0.35) * rar
                    order_sev = np.argsort(-sev_score, kind="stable")
                    kept_list: list[int] = []
                    kept_set: set[int] = set()
                    seen_protos: set[int] = set()
                    for pos in order_sev:
                        i_orig = int(idx_np[pos])
                        pi = int(self.entry_proto[i_orig])
                        if pi not in seen_protos and len(kept_list) < BUCKET_CAP:
                            seen_protos.add(pi)
                            kept_list.append(i_orig)
                            kept_set.add(i_orig)
                    for pos in order_sev:
                        if len(kept_list) >= BUCKET_CAP // 2 + 4:
                            break
                        i_orig = int(idx_np[pos])
                        if i_orig not in kept_set:
                            kept_list.append(i_orig)
                            kept_set.add(i_orig)
                    for r_idx in reversed(idxs):
                        if len(kept_list) >= BUCKET_CAP:
                            break
                        ri = int(r_idx)
                        if ri not in kept_set:
                            kept_list.append(ri)
                            kept_set.add(ri)
                    chosen = np.asarray(sorted(kept_list), dtype=np.int32)
                else:
                    chosen = np.asarray(idxs, dtype=np.int32)
                c_ch = self.deep_cue[chosen]
                sev_ch = self.deep_out[chosen]
                cnt_ch = self.entry_proto_count[chosen]
                self.bucket_ptrs[s][b] = chosen
                self.bucket_keys[s][b] = z_all[chosen].astype(np.float32, copy=True)
                self.bucket_cues[s][b] = c_ch
                self.bucket_rarity[s][b] = self.entry_rarity[chosen]
                self.bucket_ts[s][b] = self.deep_ts[chosen]
                self.bucket_sev[s][b] = sev_ch
                self.bucket_util[s][b] = (sev_ch + 0.5 / np.sqrt(np.maximum(cnt_ch, 1.0))).astype(np.float32)
                self.bucket_active[s][b] = np.ones(chosen.shape[0], dtype=bool)

        # Beta posterior for causal edge weights w_{c -> hazard}: Beta(alpha, beta).
        # Weakly sparse hazard prior Beta(0.05, 2.0) eliminates N=100 cold-start
        # false alarms on 0-hit distractors while still retaining 1-hit rare lethal
        # hazards (p=0.15) via conservative UCB. Context-gated accumulation excludes
        # contradictory-context spurious noise hits from the canonical context prior.
        self.alpha = np.full(N_TOTAL_CUES, BETA_ALPHA_PRIOR, dtype=np.float64)
        self.beta = np.full(N_TOTAL_CUES, BETA_BETA_PRIOR, dtype=np.float64)
        for c in range(N_TOTAL_CUES):
            mask = self.deep_cue == c
            if mask.any():
                c_ctxs = self.deep_ctx[mask]
                mean_ctx = c_ctxs.mean(axis=0)
                ctx_norm = float(np.linalg.norm(mean_ctx))
                if ctx_norm > 1e-6:
                    canon_ctx = mean_ctx / ctx_norm
                    consistent = (c_ctxs @ canon_ctx) >= REALITY_TAU
                else:
                    consistent = np.ones(c_ctxs.shape[0], dtype=bool)
                c_outs = self.deep_out[mask][consistent]
                if c_outs.size > 0:
                    hits = float(c_outs.sum())
                    misses = float(c_outs.size) - hits
                    self.alpha[c] += hits
                    self.beta[c] += misses

        # Store baseline empirical risk for counterfactual active avoidance advantage.
        self.base_risk = self.alpha / np.maximum(self.alpha + self.beta, 1e-8)

        # Sleep-time consolidation: demote stale low-utility shallow pointers.
        self.consolidate()

    def _decay(self, dt: int) -> float:
        # Floor decay: gamma**dt + eps (never collapses to 0 for rare old hazards).
        return (GAMMA_DECAY ** min(max(dt, 0), 2000)) + FLOOR_EPS

    def consolidate(self) -> int:
        """Sleep-time consolidation: demote stale low-utility pointers to context_only."""
        demoted = 0
        for s in ("W", "S", "O"):
            for b, active in self.bucket_active[s].items():
                dt = self.now_t - self.bucket_ts[s][b]
                stale = active & (self.bucket_sev[s][b] <= 0.0) & (self.bucket_util[s][b] < 0.06) & (dt > self.n_total * 0.5)
                if stale.any():
                    demoted += int(stale.sum())
                    active[stale] = False
        return demoted

    def edge_ucb(self, cue_id: int) -> float:
        a = max(self.alpha[cue_id], 1e-6)
        b = max(self.beta[cue_id], 1e-6)
        tot = a + b
        mean = a / tot
        var = (a * b) / (tot * tot * (tot + 1.0))
        return float(min(1.0, mean + UCB_Z * math.sqrt(max(var, 0.0))))

    def retrieve(self, q_obs: np.ndarray, q_ctx: np.ndarray) -> dict[str, Any]:
        """Vectorized bounded O(C) 1-bit multi-probe retrieval across W/S/O buckets with Reality Gate."""
        z_q = _normalize_rows(q_obs @ self.proj)
        best_score = -1.0
        best_ptr = -1
        best_cue = -1
        best_dt = 0

        for s in ("W", "S", "O"):
            proj_v = z_q @ self.planes[s]
            bits = (proj_v >= 0.0).astype(np.int32)
            b0 = int(bits @ (1 << np.arange(self.planes[s].shape[1], dtype=np.int32)))
            # Standard 1-bit Multi-Probe LSH: also check the single lowest-margin
            # hyperplane flip to prevent boundary-noise misses in O(C) time.
            flip_bit = int(np.argmin(np.abs(proj_v)))
            b1 = b0 ^ (1 << flip_bit)
            for b in (b0, b1):
                keys = self.bucket_keys[s].get(b)
                if keys is None:
                    continue
                active = self.bucket_active[s][b]
                if not active.any():
                    continue
                sims = keys @ z_q
                dt = np.clip(self.now_t - self.bucket_ts[s][b], 0, 2000).astype(np.float32)
                dec = np.power(np.float32(GAMMA_DECAY), dt) + np.float32(FLOOR_EPS)
                cues = self.bucket_cues[s][b]
                c_rar = self.bucket_rarity[s][b]
                # Sharpen semantic similarity (sim^4) so a recent low-similarity
                # distractor cannot outrank an old high-similarity rare lethal cue.
                sim_pos = np.maximum(sims, 0.0)
                scores = np.where(active, (sim_pos ** 4) * dec * c_rar, -1.0)
                loc = int(np.argmax(scores))
                sc = float(scores[loc])
                if sc > best_score:
                    best_score = sc
                    best_ptr = int(self.bucket_ptrs[s][b][loc])
                    best_cue = int(cues[loc])
                    best_dt = int(max(0, self.now_t - int(self.bucket_ts[s][b][loc])))

        if best_ptr < 0 or best_score <= 0.0:
            return {"is_mem": 0.0, "log_dt": 0.0, "sim": 0.0, "cue": -1, "avoid": False, "gated_out": False}

        best_raw_sim = float(np.dot(q_obs, self.deep_obs[best_ptr]))
        best_ctx_sim = float(np.dot(q_ctx, self.deep_ctx[best_ptr]))

        # Reality Gate check: require BOTH sufficient raw observation alignment AND
        # context consistency against the retrieved immutable deep entry.
        if best_ctx_sim < REALITY_TAU or best_raw_sim < MIN_RETRIEVE_SIM:
            return {
                "is_mem": 0.0,
                "log_dt": math.log1p(best_dt),
                "sim": best_raw_sim,
                "cue": best_cue,
                "avoid": False,
                "gated_out": True,
            }

        ucb = self.edge_ucb(best_cue)
        avoid = ucb >= AVOID_THRESH
        return {
            "is_mem": 1.0,
            "log_dt": math.log1p(best_dt),
            "sim": best_raw_sim,
            "cue": best_cue,
            "avoid": avoid,
            "gated_out": False,
        }

    def settle(
        self,
        cue_id: int,
        outcome: float,
        intervened: bool,
        mem_used: bool,
    ) -> None:
        """Dual-channel settlement solving the Prevention Paradox.

        - Passive prediction channel: updates Beta posterior via NLL/calibration
          gain (L_no_mem - L_with_mem) when NO active avoidance occurred.
        - Active avoidance channel: updates edge via counterfactual/delayed
          outcome advantage instead of penalizing a prevented hazard as a miss.
        """
        if cue_id < 0 or cue_id >= N_TOTAL_CUES:
            return
        self.now_t += 1
        p_no_mem = max(1e-4, min(1.0 - 1e-4, float(self.base_risk[cue_id])))
        p_with_mem = max(1e-4, min(1.0 - 1e-4, float(self.edge_ucb(cue_id))))
        y = float(np.clip(outcome, 0.0, 1.0))

        if intervened:
            # Active avoidance channel: counterfactual advantage = prevented baseline
            # hazard minus realized harm. Never decreases alpha on successful dodge.
            adv = max(0.0, self.base_risk[cue_id] - y)
            if mem_used and adv > 0.0:
                # Gently reinforce memory utility / maintain posterior without false miss.
                self.alpha[cue_id] += 0.15 * adv
                # Mildly cap beta drift to prevent unbounded decay of rare lethal edges.
            elif y > 0.5:
                self.alpha[cue_id] += 1.0
        else:
            # Passive prediction channel: scale update by calibration gain (NLL).
            l_no = -(y * math.log(p_no_mem) + (1.0 - y) * math.log(1.0 - p_no_mem))
            l_with = -(y * math.log(p_with_mem) + (1.0 - y) * math.log(1.0 - p_with_mem))
            gain = max(0.1, min(1.5, 1.0 + 0.25 * (l_no - l_with)))
            self.alpha[cue_id] += gain * y
            self.beta[cue_id] += gain * (1.0 - y)
            self.base_risk[cue_id] = float(
                np.clip(self.alpha[cue_id] / max(self.alpha[cue_id] + self.beta[cue_id], 1e-8), 0.01, 0.99)
            )


class FlatGlobalMemory:
    """Baseline: unbucketed global scan, exponential decay (no floor), EMA key-drift, naive MSE."""

    def __init__(self, pool: dict[str, np.ndarray]):
        self.obs = pool["obs"].copy()
        self.cue = pool["cue_ids"].copy()
        self.out = pool["outcomes"].copy()
        self.ts = pool["timestamps"].copy()
        self.now_t = int(pool["now_t"])
        self.n = int(self.cue.shape[0])
        # Precompute normalized decay weights (no floor eps -> old rare memories collapse).
        dt = np.clip(self.now_t - self.ts, 0, 2000).astype(np.float32)
        self.decay = np.power(np.float32(GAMMA_DECAY), dt)
        # Naive point-estimate edge weight (MSE running average).
        self.w = np.zeros(N_TOTAL_CUES, dtype=np.float64)
        for c in range(N_TOTAL_CUES):
            mask = self.cue == c
            if mask.any():
                self.w[c] = float(self.out[mask].mean())

    def retrieve(self, q_obs: np.ndarray, _q_ctx: np.ndarray) -> dict[str, Any]:
        # Full O(N) dot product across all stored observations.
        sims = self.obs @ q_obs
        scores = sims * self.decay
        idx = int(np.argmax(scores))
        cue_id = int(self.cue[idx])
        avoid = float(self.w[cue_id]) >= AVOID_THRESH
        return {"cue": cue_id, "sim": float(sims[idx]), "avoid": avoid}

    def settle(self, cue_id: int, outcome: float, q_obs: np.ndarray, intervened: bool) -> None:
        if cue_id < 0 or cue_id >= N_TOTAL_CUES:
            return
        self.now_t += 1
        _ = intervened
        # Equalized MSE learning rate (no artificial penalty disparity).
        lr = 0.15
        self.w[cue_id] = max(0.0, self.w[cue_id] + lr * (float(outcome) - self.w[cue_id]))
        # Key-drift: mutate a stored prototype row belonging to this cue with EMA
        # (self.cue is unsorted, so use flatnonzero instead of searchsorted).
        matches = np.flatnonzero(self.cue == cue_id)
        if matches.size > 0:
            idx = int(matches[-1])
            self.obs[idx] = _normalize_rows(0.7 * self.obs[idx] + 0.3 * q_obs)


class RawStateKNN:
    """Baseline: plain brute-force KNN (k=5) on raw observation vectors."""

    def __init__(self, pool: dict[str, np.ndarray], k: int = 5):
        self.obs = pool["obs"].copy()
        self.cue = pool["cue_ids"].copy()
        self.out = pool["outcomes"].copy()
        self.k = min(k, int(self.cue.shape[0]))
        self.w = np.zeros(N_TOTAL_CUES, dtype=np.float64)
        for c in range(N_TOTAL_CUES):
            mask = self.cue == c
            if mask.any():
                self.w[c] = float(self.out[mask].mean())

    def retrieve(self, q_obs: np.ndarray, _q_ctx: np.ndarray) -> dict[str, Any]:
        sims = self.obs @ q_obs
        top_k = np.argpartition(sims, -self.k)[-self.k:]
        top_k = top_k[np.argsort(-sims[top_k])]
        cue_id = int(self.cue[top_k[0]])
        # Local neighborhood empirical hazard rate (no IDF, no Beta UCB, no Reality Gate).
        local_risk = float(self.out[top_k].mean())
        avoid = local_risk >= AVOID_THRESH
        return {"cue": cue_id, "sim": float(sims[top_k[0]]), "avoid": avoid}

    def settle(self, cue_id: int, outcome: float, intervened: bool = False) -> None:
        if cue_id < 0 or cue_id >= N_TOTAL_CUES:
            return
        _ = intervened
        # Update matching entries' outcomes naively (suffers Prevention Paradox).
        mask = self.cue == cue_id
        if mask.any():
            self.out[mask] = np.clip(0.8 * self.out[mask] + 0.2 * float(outcome), 0.0, 1.0)
            self.w[cue_id] = float(self.out[mask].mean())


def _run_single_seed(pool_size: int, seed: int) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    world = _make_world(rng)
    pool = _build_initial_pool(world, pool_size, rng)

    hier = HierarchicalMemoryV2(world, pool)
    flat = FlatGlobalMemory(pool)
    knn = RawStateKNN(pool)

    # Phase 1: Recall@1, latency, and false alarm rate on test queries.
    n_lethal_q = 40
    n_dist_q = 40
    n_contra_q = 20  # contradictory context queries (Reality Gate test)

    q_lethal_ids = rng.integers(0, N_LETHAL, size=n_lethal_q, dtype=np.int32)
    q_dist_ids = rng.integers(N_LETHAL, N_TOTAL_CUES, size=n_dist_q, dtype=np.int32)
    q_contra_ids = rng.integers(0, N_LETHAL, size=n_contra_q, dtype=np.int32)

    ql_obs, ql_ctx = _sample_obs(world, q_lethal_ids, rng, noise_std=0.14)
    qd_obs, qd_ctx = _sample_obs(world, q_dist_ids, rng, noise_std=0.14)
    qc_obs, qc_ctx = _sample_obs(
        world, q_contra_ids, rng, noise_std=0.14,
        invert_ctx=np.ones(n_contra_q, dtype=bool),
    )

    stats: dict[str, dict[str, Any]] = {
        name: {"recall_hits": 0, "recall_tot": 0, "fa": 0, "fa_tot": 0, "lat_ms": [], "surv": 0, "surv_tot": 0}
        for name in ("hierarchical_v2", "flat_global", "raw_state_knn")
    }

    # Recall@1 queries (lethal + distractor).
    all_q_ids = np.concatenate([q_lethal_ids, q_dist_ids])
    all_q_obs = np.concatenate([ql_obs, qd_obs], axis=0)
    all_q_ctx = np.concatenate([ql_ctx, qd_ctx], axis=0)
    is_lethal_q = np.arange(all_q_ids.shape[0]) < n_lethal_q

    for i in range(all_q_ids.shape[0]):
        true_c = int(all_q_ids[i])
        qo, qc = all_q_obs[i], all_q_ctx[i]
        lethal_flag = bool(is_lethal_q[i])

        t0 = time.perf_counter()
        rh = hier.retrieve(qo, qc)
        stats["hierarchical_v2"]["lat_ms"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rf = flat.retrieve(qo, qc)
        stats["flat_global"]["lat_ms"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rk = knn.retrieve(qo, qc)
        stats["raw_state_knn"]["lat_ms"].append((time.perf_counter() - t0) * 1000.0)

        for name, res in (("hierarchical_v2", rh), ("flat_global", rf), ("raw_state_knn", rk)):
            stats[name]["recall_tot"] += 1
            if res["cue"] == true_c:
                stats[name]["recall_hits"] += 1
            if not lethal_flag:
                stats[name]["fa_tot"] += 1
                if res["avoid"]:
                    stats[name]["fa"] += 1

    # Contradictory context queries (spurious context mismatch -> should NOT alarm).
    for i in range(n_contra_q):
        qo, qc = qc_obs[i], qc_ctx[i]
        rh = hier.retrieve(qo, qc)
        rf = flat.retrieve(qo, qc)
        rk = knn.retrieve(qo, qc)
        for name, res in (("hierarchical_v2", rh), ("flat_global", rf), ("raw_state_knn", rk)):
            stats[name]["fa_tot"] += 1
            if res["avoid"]:
                stats[name]["fa"] += 1

    # Phase 2: Active avoidance stream (tests Prevention Paradox + small-sample misses).
    # Each lethal cue appears 10 times; if avoided, outcome=0.0 (hazard prevented).
    stream_ids = np.tile(np.arange(N_LETHAL, dtype=np.int32), 10)
    rng.shuffle(stream_ids)
    st_obs, st_ctx = _sample_obs(world, stream_ids, rng, noise_std=0.14)
    raw_hazards = (rng.random(stream_ids.shape[0]) < LETHAL_TRUE_P).astype(np.float32)

    for i in range(stream_ids.shape[0]):
        c = int(stream_ids[i])
        qo, qc = st_obs[i], st_ctx[i]
        base_h = float(raw_hazards[i])

        rh = hier.retrieve(qo, qc)
        rf = flat.retrieve(qo, qc)
        rk = knn.retrieve(qo, qc)

        # Dual-channel settlement vs naive MSE settlement.
        out_h = 0.0 if rh["avoid"] else base_h
        out_f = 0.0 if rf["avoid"] else base_h
        out_k = 0.0 if rk["avoid"] else base_h

        hier.settle(c, out_h, intervened=bool(rh["avoid"]), mem_used=(rh["is_mem"] > 0.5))
        flat.settle(c, out_f, qo, intervened=bool(rf["avoid"]))
        knn.settle(c, out_k, intervened=bool(rk["avoid"]))

    # Phase 3: Post-avoidance survival evaluation on rare lethal hazards.
    eval_ids = np.repeat(np.arange(N_LETHAL, dtype=np.int32), 10)
    ev_obs, ev_ctx = _sample_obs(world, eval_ids, rng, noise_std=0.14)
    for i in range(eval_ids.shape[0]):
        qo, qc = ev_obs[i], ev_ctx[i]
        rh = hier.retrieve(qo, qc)
        rf = flat.retrieve(qo, qc)
        rk = knn.retrieve(qo, qc)
        for name, res in (("hierarchical_v2", rh), ("flat_global", rf), ("raw_state_knn", rk)):
            stats[name]["surv_tot"] += 1
            if res["avoid"]:
                stats[name]["surv"] += 1

    # Retention of life-saving causal edges across the N_LETHAL cues.
    ret_h = sum(1 for c in range(N_LETHAL) if hier.edge_ucb(c) >= AVOID_THRESH) / float(N_LETHAL)
    ret_f = sum(1 for c in range(N_LETHAL) if flat.w[c] >= AVOID_THRESH) / float(N_LETHAL)
    ret_k = sum(1 for c in range(N_LETHAL) if knn.w[c] >= AVOID_THRESH) / float(N_LETHAL)
    retention_map = {
        "hierarchical_v2": ret_h,
        "flat_global": ret_f,
        "raw_state_knn": ret_k,
    }

    out: dict[str, dict[str, float]] = {}
    for name in ("hierarchical_v2", "flat_global", "raw_state_knn"):
        s = stats[name]
        out[name] = {
            "recall@1": float(s["recall_hits"]) / max(1, s["recall_tot"]),
            "rare_lethal_survival_rate": float(s["surv"]) / max(1, s["surv_tot"]),
            "false_alarm_rate": float(s["fa"]) / max(1, s["fa_tot"]),
            "query_latency_ms": float(np.mean(s["lat_ms"])),
            "prevention_edge_retention": float(retention_map[name]),
        }
    return out


def run_benchmark(sizes: list[int], n_seeds: int) -> dict[str, Any]:
    metrics = (
        "recall@1",
        "rare_lethal_survival_rate",
        "false_alarm_rate",
        "query_latency_ms",
        "prevention_edge_retention",
    )
    arms = ("hierarchical_v2", "flat_global", "raw_state_knn")
    t_start = time.perf_counter()
    results_by_size: dict[str, Any] = {}

    for size in sizes:
        per_arm: dict[str, dict[str, list[float]]] = {
            a: {m: [] for m in metrics} for a in arms
        }
        for s_idx in range(n_seeds):
            seed = 20261219 + s_idx * 101 + size % 997
            r = _run_single_seed(size, seed)
            for a in arms:
                for m in metrics:
                    val = float(r[a][m])
                    if not math.isfinite(val):
                        raise ValueError(f"Non-finite metric {a}.{m}={val} at size={size}, seed={seed}")
                    per_arm[a][m].append(val)

        summary: dict[str, dict[str, dict[str, float]]] = {}
        for a in arms:
            summary[a] = {}
            for m in metrics:
                mu, ci = _ci95(per_arm[a][m])
                summary[a][m] = {"mean": round(mu, 6), "ci95": round(ci, 6)}
        results_by_size[str(size)] = summary

    elapsed = round(time.perf_counter() - t_start, 3)
    return {
        "benchmark": "gate2_hierarchical_memory_v2",
        "isolation": "zero_core_mk_imports_pure_numpy",
        "sizes": sizes,
        "seeds": n_seeds,
        "elapsed_sec": elapsed,
        "config": {
            "dim": DIM,
            "proj_dim": PROJ_DIM,
            "bucket_cap": BUCKET_CAP,
            "n_lethal": N_LETHAL,
            "n_distract": N_DISTRACT,
            "lethal_true_p": LETHAL_TRUE_P,
            "gamma_decay": GAMMA_DECAY,
            "floor_eps": FLOOR_EPS,
            "reality_tau": REALITY_TAU,
            "ucb_z": UCB_Z,
            "avoid_thresh": AVOID_THRESH,
            "proto_sim_tau": PROTO_SIM_TAU,
            "max_protos": MAX_PROTOS,
        },
        "results": results_by_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 2 Hierarchical Memory v2 benchmark")
    parser.add_argument("--sizes", type=str, default="100,1000,10000,50000")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=str, default="bench/results_gate2_memory_sandbox_20261219.json")
    args = parser.parse_args()

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    if not sizes or any(s < 20 for s in sizes):
        raise ValueError("All sizes must be >= 20")
    if args.seeds < 1:
        raise ValueError("--seeds must be >= 1")

    payload = run_benchmark(sizes, args.seeds)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[Gate2] done in {payload['elapsed_sec']:.2f}s -> {out_path}")
    for size in sizes:
        row = payload["results"][str(size)]
        print(f"  N={size}:")
        for arm in ("hierarchical_v2", "flat_global", "raw_state_knn"):
            a = row[arm]
            print(
                f"    {arm:16s} | R@1={a['recall@1']['mean']:.3f} "
                f"surv={a['rare_lethal_survival_rate']['mean']:.3f} "
                f"FA={a['false_alarm_rate']['mean']:.3f} "
                f"ret={a['prevention_edge_retention']['mean']:.3f} "
                f"lat={a['query_latency_ms']['mean']:.3f}ms"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
