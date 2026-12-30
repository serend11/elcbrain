#!/usr/bin/env python3
"""Gate 4 Real-Backbone Validation: Zero-BGE Path A+B Grounded on Real V78 Z_phys.

Verifies that zero-BGE / zero-Transformers Path A (physical anchors) + Path B
(CSLS-debiased PPMI graph + harmonic boundary propagation) bootstraps 0%-overlap
Family B symbols directly onto REAL V78 `enc_v4.onnx` physical latent prototypes
`Z_phys[14, 128]` extracted from real unseen worlds, and runs real nearest-Z_phys
grounding + compositional hazard avoidance.
"""
from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import trace_adapter as TA  # noqa: E402
from mk.worlds import REGISTRY  # noqa: E402
import bench.sandbox_gate4_ab_language as G4  # noqa: E402


class _MemKV:
    def __init__(self) -> None:
        self._d: dict[str, str] = {}
    def kv_get(self, k, default=None): return self._d.get(k, default)
    def kv_set(self, k, v): self._d[k] = "" if v is None else str(v)
    def _journal(self, *a, **kw): return None


def _extract_real_z_phys(model_dir: Path, n_concepts: int) -> np.ndarray:
    """Extract n_concepts distinct real V78 enc_v4.onnx latent prototypes Z_phys[14, 128]."""
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = so.inter_op_num_threads = 1
    enc_s = ort.InferenceSession(str(model_dir / "enc_v4.onnx"), so, ["CPUExecutionProvider"])
    zs = []
    for wi, world in enumerate(("sokoban", "farm", "dungeon", "relay", "ledger")):
        wmod = importlib.import_module(f"mk.worlds.{REGISTRY[world]}")
        sem_fn = getattr(wmod, "semantics", None)
        k = _MemKV()
        seed = 8100 + wi * 137
        random.seed(seed)
        k.kv_set("s.record", "0"); k.kv_set(f"{world}.seed", str(seed)); k.kv_set(f"{world}.seed_n", "0")
        st = wmod._new_state(k); wmod._save(k, st)
        TA.v4_reset_tokens()
        s_hat = np.zeros((1, 16, 64), np.float32)
        rng = random.Random(seed)
        for t in range(40):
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
            try:
                res = wmod.apply(k, aid)
            except Exception:
                break
            if isinstance(res, dict) and res.get("run_done"):
                break
    Z = np.stack(zs, 0).astype(np.float64)
    Z = Z - Z.mean(axis=0, keepdims=True)
    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    chosen = [0]
    for _ in range(n_concepts - 1):
        sims = np.max(Z @ Z[chosen].T, axis=1)
        chosen.append(int(np.argmin(sims)))
    return Z[chosen]  # [14, 128]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="training/trace/release_v78_p2")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="bench/results_gate4_real_v78_zphys_20261221.json")
    args = ap.parse_args()

    md = Path(args.model_dir)
    md = md if md.is_absolute() else ROOT / md
    t0 = time.perf_counter()
    Z_phys = _extract_real_z_phys(md, G4.N_CONCEPTS)  # [14, 128] real V78 latent anchors

    # Ground Family A tokens directly into continuous Z_phys[14, 128] (NOT one-hot IDs!),
    # propagate continuous 128-d physical vectors to 0%-overlap Family B via harmonic
    # Laplacian equilibrium, then read back physical concepts via nearest Z_phys prototype!
    hit_ab, hit_1nn, avoid_ab, comp_ab = [], [], [], []
    for s_idx in range(args.seeds):
        rng = np.random.default_rng(20261221 + s_idx * 313)
        env = G4._build_environment(rng)
        y_seed, _, seed_tok_ids, seed_cids = G4._build_seed_anchors_from_train_rules(env)
        l_sym, sim, adj = G4._ppmi_and_laplacian(env["cooc"], k_nn=3)

        m_tok = 2 * G4.N_CONCEPTS
        # Continuous 128-d physical grounding matrix Z_tok[28, 128] on REAL V78 Z_phys!
        z_seed = y_seed @ Z_phys  # [28, 128] (strictly 0 on all Family B rows)
        l_unnorm = np.diag(adj.sum(axis=1)) - adj
        labeled = np.zeros(m_tok, dtype=bool)
        labeled[seed_tok_ids] = True
        unlab = np.flatnonzero(~labeled)
        z_prop = z_seed.copy()
        l_uu = l_unnorm[np.ix_(unlab, unlab)] + 1e-3 * np.eye(unlab.size, dtype=np.float64)
        l_ul = l_unnorm[np.ix_(unlab, seed_tok_ids)]
        z_prop[unlab] = np.linalg.solve(l_uu, -l_ul @ z_seed[seed_tok_ids])
        z_prop_n = z_prop / np.maximum(np.linalg.norm(z_prop, axis=1, keepdims=True), 1e-8)

        tok2id = env["tok2id"]; fam_b = env["fam_b"]
        h_ab = h_nn = 0
        for c in range(G4.N_CONCEPTS):
            tid_b = tok2id[fam_b[c]]
            pred_c = int(np.argmax(Z_phys @ z_prop_n[tid_b]))
            h_ab += int(pred_c == c)
            nn_i = int(np.argmax(sim[tid_b, seed_tok_ids]))
            h_nn += int(int(seed_cids[nn_i]) == c)

        av = cp = 0
        for rule in env["test_rules"]:
            m_t, o_t, a_t = rule
            tids = [tok2id[fam_b[m_t]], tok2id[fam_b[G4.N_MOD + o_t]], tok2id[fam_b[G4.N_MOD + G4.N_OBJ + a_t]]]
            cs = [int(np.argmax(Z_phys @ z_prop_n[tid])) for tid in tids]
            rh = G4._concepts_to_rule(cs[0], cs[1], cs[2])
            act = G4._best_safe_action(rh, o_t) if rh is not None else int(rng.integers(0, G4.N_ACT))
            cp += int(rh == rule)
            av += int(G4._world_rollout_hazard(rule, o_t, act) < 0.30)

        hit_ab.append(h_ab / float(G4.N_CONCEPTS))
        hit_1nn.append(h_nn / float(G4.N_CONCEPTS))
        avoid_ab.append(av / float(len(env["test_rules"])))
        comp_ab.append(cp / float(len(env["test_rules"])))

    res = {
        "benchmark": "gate4_real_v78_zphys_continuous_harmonic",
        "isolation": "zero_bge_zero_transformers_real_v78_enc_v4_128d",
        "model_dir": str(md),
        "seeds": args.seeds,
        "z_phys_shape": list(Z_phys.shape),
        "ab_zphys_hit1": {"mean": round(G4._ci95(hit_ab)[0], 6), "ci95": round(G4._ci95(hit_ab)[1], 6)},
        "ppmi_1nn_hit1": {"mean": round(G4._ci95(hit_1nn)[0], 6), "ci95": round(G4._ci95(hit_1nn)[1], 6)},
        "ab_zphys_comp_acc": {"mean": round(G4._ci95(comp_ab)[0], 6), "ci95": round(G4._ci95(comp_ab)[1], 6)},
        "ab_zphys_avoid": {"mean": round(G4._ci95(avoid_ab)[0], 6), "ci95": round(G4._ci95(avoid_ab)[1], 6)},
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_p = Path(args.out)
    out_p = out_p if out_p.is_absolute() else ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Gate4-RealV78-Zphys] hit@1={res['ab_zphys_hit1']['mean']:.3f} (vs 1nn={res['ppmi_1nn_hit1']['mean']:.3f}) "
          f"comp={res['ab_zphys_comp_acc']['mean']:.3f} avoid={res['ab_zphys_avoid']['mean']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
