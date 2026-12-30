#!/usr/bin/env python3
"""Gate 2 Real-Backbone Validation: HierarchicalMemoryV2 on Frozen V78 enc_v4 Subspace.

Validates that Gate 2's frozen-subspace W/S/O bounded buckets + sparse Beta UCB +
Reality Gate + dual-channel settlement work on REAL 128-d `enc_v4.onnx` latent states
collected from real unseen worlds (NOT just synthetic Gaussian vectors!).

Zero core/mk imports except minimal trace_adapter for collecting real enc_v4 states.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import trace_adapter as TA  # noqa: E402
from mk.worlds import REGISTRY  # noqa: E402
import bench.sandbox_hierarchical_memory as G2  # noqa: E402


class _MemKV:
    def __init__(self) -> None:
        self._d: dict[str, str] = {}
    def kv_get(self, k, default=None): return self._d.get(k, default)
    def kv_set(self, k, v): self._d[k] = "" if v is None else str(v)
    def _journal(self, *a, **kw): return None


def _collect_real_v78_latents(model_dir: Path, worlds: list[str], n_per_world: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Roll real worlds through frozen V78 enc_v4.onnx -> real (Z[M,128], world_idx[M])."""
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = so.inter_op_num_threads = 1
    enc_s = ort.InferenceSession(str(model_dir / "enc_v4.onnx"), so, ["CPUExecutionProvider"])
    zs, wids = [], []
    for wi, world in enumerate(worlds):
        wmod = importlib.import_module(f"mk.worlds.{REGISTRY[world]}")
        sem_fn = getattr(wmod, "semantics", None)
        got = 0
        g = 0
        while got < n_per_world:
            k = _MemKV()
            seed = 7000 + wi * 500 + g * 31
            random.seed(seed)
            k.kv_set("s.record", "0"); k.kv_set(f"{world}.seed", str(seed)); k.kv_set(f"{world}.seed_n", "0")
            st = wmod._new_state(k); wmod._save(k, st)
            TA.v4_reset_tokens()
            s_hat = np.zeros((1, 16, 64), np.float32)
            rng = random.Random(seed)
            for t in range(30):
                st = wmod._load(k); affs = wmod.affordances(k) or []
                aids = [str(a["id"]) for a in affs if a.get("id")]
                if not aids:
                    break
                aid = rng.choice(aids)
                enc = TA.encode(st, aid, world=world, sem=(sem_fn(aid) if callable(sem_fn) else None),
                                affordances=affs, step=t, include_cont=True)
                if "X" not in enc:
                    break
                X, M = np.asarray(enc["X"], np.float32), np.asarray(enc["mask"], np.float32)
                dO = np.asarray(enc.get("Delta_O", np.ones_like(M)), np.float32)
                S, z = enc_s.run(["S", "z"], {"X": X, "mask": M, "S_hat": s_hat, "Delta_O": dO,
                                              "b4_field": np.zeros((1, 3), np.float32)})
                s_hat = np.asarray(S, np.float32)
                zs.append(np.asarray(z, np.float32)[0])
                wids.append(wi)
                got += 1
                if got >= n_per_world:
                    break
                try:
                    res = wmod.apply(k, aid)
                except Exception:
                    break
                if isinstance(res, dict) and res.get("run_done"):
                    break
            g += 1
    return np.stack(zs, 0).astype(np.float32), np.asarray(wids, np.int32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="training/trace/release_v78_p2")
    ap.add_argument("--sizes", default="100,1000,10000")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="bench/results_gate2_real_v78_20261221.json")
    args = ap.parse_args()

    md = Path(args.model_dir)
    md = md if md.is_absolute() else ROOT / md
    worlds = ["sokoban", "farm", "dungeon", "relay", "ledger"]
    t0 = time.perf_counter()
    Z_real, _ = _collect_real_v78_latents(md, worlds, n_per_world=100)
    # Extract 16 real well-separated physical state prototypes from Z_real via farthest-point sampling
    Z_norm = G2._normalize_rows(Z_real - Z_real.mean(axis=0, keepdims=True))
    # Frozen QR basis reducing real 128-d V78 latents -> 16-d cue subspace (zero online drift)
    u_svd, _, vt_svd = np.linalg.svd(Z_norm, full_matrices=False)
    basis_16 = vt_svd[:16].T.astype(np.float32)  # [128, 16] orthonormal rows of V^T
    Z16 = G2._normalize_rows(Z_norm @ basis_16)

    # Farthest-point select 16 real V78 latent anchors as cue prototypes
    chosen = [0]
    for _ in range(G2.N_TOTAL_CUES - 1):
        sims = np.max(Z16 @ Z16[chosen].T, axis=1)
        chosen.append(int(np.argmin(sims)))
    real_cue_16 = Z16[chosen]

    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    results = {}
    for size in sizes:
        buf = {m: [] for m in ("recall@1", "rare_lethal_survival_rate", "false_alarm_rate",
                               "prevention_edge_retention", "query_latency_ms")}
        for s_idx in range(args.seeds):
            rng = np.random.default_rng(20261221 + s_idx * 97 + size)
            world = G2._make_world(rng)
            # Replace synthetic cue vectors with REAL V78 enc_v4 16-d frozen-subspace prototypes!
            cue_vecs = np.zeros((G2.N_TOTAL_CUES, G2.DIM), dtype=np.float32)
            cue_vecs[:, :16] = real_cue_16
            world["cue_vecs"] = cue_vecs
            pool = G2._build_initial_pool(world, size, rng)
            hier = G2.HierarchicalMemoryV2(world, pool)

            # Evaluate recall, FA (distractors + contradictory ctx), and post-avoidance survival
            q_l = rng.integers(0, G2.N_LETHAL, size=40, dtype=np.int32)
            q_d = rng.integers(G2.N_LETHAL, G2.N_TOTAL_CUES, size=40, dtype=np.int32)
            q_c = rng.integers(0, G2.N_LETHAL, size=20, dtype=np.int32)
            ql_o, ql_c = G2._sample_obs(world, q_l, rng, noise_std=0.14)
            qd_o, qd_c = G2._sample_obs(world, q_d, rng, noise_std=0.14)
            qc_o, qc_c = G2._sample_obs(world, q_c, rng, noise_std=0.14, invert_ctx=np.ones(20, dtype=bool))

            rhits = fa = 0
            lats = []
            for i in range(40):
                ts = time.perf_counter()
                r = hier.retrieve(ql_o[i], ql_c[i])
                lats.append((time.perf_counter() - ts) * 1000.0)
                rhits += int(r["cue"] == int(q_l[i]))
            for i in range(40):
                ts = time.perf_counter()
                r = hier.retrieve(qd_o[i], qd_c[i])
                lats.append((time.perf_counter() - ts) * 1000.0)
                rhits += int(r["cue"] == int(q_d[i]))
                fa += int(r["avoid"])
            for i in range(20):
                r = hier.retrieve(qc_o[i], qc_c[i])
                fa += int(r["avoid"])

            # Phase 2: Active avoidance stream (Prevention Paradox test)
            st_ids = np.tile(np.arange(G2.N_LETHAL, dtype=np.int32), 10)
            rng.shuffle(st_ids)
            so, sc = G2._sample_obs(world, st_ids, rng, noise_std=0.14)
            hz = (rng.random(st_ids.shape[0]) < G2.LETHAL_TRUE_P).astype(np.float32)
            for i in range(st_ids.shape[0]):
                r = hier.retrieve(so[i], sc[i])
                out_h = 0.0 if r["avoid"] else float(hz[i])
                hier.settle(int(st_ids[i]), out_h, intervened=bool(r["avoid"]), mem_used=(r["is_mem"] > 0.5))

            ev_ids = np.repeat(np.arange(G2.N_LETHAL, dtype=np.int32), 10)
            eo, ec = G2._sample_obs(world, ev_ids, rng, noise_std=0.14)
            surv = sum(int(hier.retrieve(eo[i], ec[i])["avoid"]) for i in range(ev_ids.shape[0]))
            ret = sum(1 for c in range(G2.N_LETHAL) if hier.edge_ucb(c) >= G2.AVOID_THRESH) / float(G2.N_LETHAL)

            buf["recall@1"].append(rhits / 80.0)
            buf["false_alarm_rate"].append(fa / 60.0)
            buf["rare_lethal_survival_rate"].append(surv / float(ev_ids.shape[0]))
            buf["prevention_edge_retention"].append(ret)
            buf["query_latency_ms"].append(float(np.mean(lats)))

        results[str(size)] = {m: {"mean": round(G2._ci95(buf[m])[0], 6), "ci95": round(G2._ci95(buf[m])[1], 6)} for m in buf}
        r = results[str(size)]
        print(f"[Gate2-RealV78 N={size:5d}] R@1={r['recall@1']['mean']:.3f} surv={r['rare_lethal_survival_rate']['mean']:.3f} "
              f"FA={r['false_alarm_rate']['mean']:.3f} ret={r['prevention_edge_retention']['mean']:.3f} "
              f"lat={r['query_latency_ms']['mean']:.3f}ms", flush=True)

    payload = {
        "benchmark": "gate2_real_v78_frozen_subspace",
        "model_dir": str(md),
        "real_worlds_sampled": worlds,
        "n_real_latents": int(Z_real.shape[0]),
        "prototype_max_offdiag_cos": round(float(np.max(real_cue_16 @ real_cue_16.T - np.eye(16))), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "results": results,
    }
    out_p = Path(args.out)
    out_p = out_p if out_p.is_absolute() else ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Gate2-RealV78] saved -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
