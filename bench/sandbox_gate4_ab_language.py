"""Gate 4 Benchmark: Zero-BGE Path A + Path B Grounded Language Bootstrapping.

Strict isolation: ZERO BGE / onnx_embed / transformers / sentence_transformers.
Pure NumPy + Python stdlib.

Tests whether combining:
  - Path A: grounded seed anchors (Family A tokens mapped to physical W primitives)
  - Path B: unsupervised PPMI co-occurrence graph Laplacian label propagation
  - Compositional W rollout simulation
enables closed-loop hazard avoidance from unseen paraphrased rules written in
Family B tokens with 0% lexical overlap (and disjoint character n-grams).

Compares 4 arms on identical seeds & episodes:
  1. surface_hash       (char 3-gram hash similarity to Family A anchors only)
  2. pure_a_anchor      (exact lookup in grounded Family A seed anchors only)
  3. pure_b_ungrounded  (unsupervised Laplacian spectral embedding, no anchor alignment / W rollout)
  4. ab_grounded_boot   (Path A anchors + Path B Laplacian propagation + W rollout)

CLI:
  python3 bench/sandbox_gate4_ab_language.py \
      --seeds 5 --out bench/results_gate4_ab_lang_20261219.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np


# ── Concept & Vocabulary Specification ──────────────────────────────────────
N_MOD = 4   # 0: normal, 1: amplified, 2: inverted, 3: dampened
N_OBJ = 6   # 6 physical object classes in world W
N_ACT = 4   # 4 physical actions in world W
N_CONCEPTS = N_MOD + N_OBJ + N_ACT
N_CTX = 18  # neutral shared distributional context frame tokens

CONCEPT_NAMES = (
    [f"mod_{i}" for i in range(N_MOD)]
    + [f"obj_{i}" for i in range(N_OBJ)]
    + [f"act_{i}" for i in range(N_ACT)]
)

# Disjoint alphabet halves guarantee 0% lexical AND 0% character-level overlap
# between Family A (training anchors) and Family B (unseen paraphrased rules).
FAM_A_CONSONANTS = "bcdfghjklm"
FAM_A_VOWELS = "aeiou"
FAM_B_CONSONANTS = "npqrstvwxz"
FAM_B_VOWELS = "y1234"


def _ci95(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    mu = float(np.mean(arr))
    if arr.size < 2:
        return mu, 0.0
    return mu, float(1.96 * np.std(arr, ddof=1) / math.sqrt(arr.size))


def _make_disjoint_token(rng: np.random.Generator, consonants: str, vowels: str, used: set[str]) -> str:
    while True:
        tok = "".join([
            consonants[int(rng.integers(len(consonants)))],
            vowels[int(rng.integers(len(vowels)))],
            consonants[int(rng.integers(len(consonants)))],
            vowels[int(rng.integers(len(vowels)))],
            consonants[int(rng.integers(len(consonants)))],
        ])
        if tok not in used:
            used.add(tok)
            return tok


def _build_environment(rng: np.random.Generator) -> dict[str, Any]:
    """Create disjoint vocab families, distributional corpus, and compositional rules."""
    used: set[str] = set()
    fam_a: list[str] = []
    fam_b: list[str] = []
    for _ in range(N_CONCEPTS):
        fam_a.append(_make_disjoint_token(rng, FAM_A_CONSONANTS, FAM_A_VOWELS, used))
        fam_b.append(_make_disjoint_token(rng, FAM_B_CONSONANTS, FAM_B_VOWELS, used))

    ctx_tokens = [f"ctx{i}" for i in range(N_CTX)]
    vocab = fam_a + fam_b + ctx_tokens
    tok2id = {t: i for i, t in enumerate(vocab)}

    # Concept-specific distributional profile over neutral context frames.
    # Each concept concentrates mass on 4 shared context frames plus mild background
    # overlap so clustering is non-trivial yet recoverable via PPMI + Laplacian.
    ctx_profiles = np.full((N_CONCEPTS, N_CTX), 0.12, dtype=np.float64)
    for c in range(N_CONCEPTS):
        primary = rng.choice(N_CTX, size=3, replace=False)
        ctx_profiles[c, primary] += rng.uniform(0.38, 0.70, size=3)
        ctx_profiles[c] /= ctx_profiles[c].sum()

    # Generate unlabeled co-occurrence corpus (Family A and Family B NEVER co-occur
    # in the same sentence; they are linked ONLY through shared context distributions!).
    n_sents_per_tok = 30
    cooc = np.zeros((len(vocab), len(vocab)), dtype=np.float64)
    for c in range(N_CONCEPTS):
        for tok_id in (c, N_CONCEPTS + c):  # Family A token, then Family B token
            # Sample noisy context frame counts directly (equivalent to scanning corpus).
            draws = rng.multinomial(n_sents_per_tok * 3, ctx_profiles[c])
            for ctx_i, cnt in enumerate(draws):
                if cnt <= 0:
                    continue
                ctx_vid = 2 * N_CONCEPTS + ctx_i
                cooc[tok_id, ctx_vid] += float(cnt)
                cooc[ctx_vid, tok_id] += float(cnt)

    # Random cross-concept co-occurrence noise to avoid toy exactness.
    for tok_id in range(2 * N_CONCEPTS):
        noise_ctx = rng.choice(N_CTX, size=4, replace=False)
        for ci in noise_ctx:
            ctx_vid = 2 * N_CONCEPTS + int(ci)
            val = float(rng.integers(1, 6))
            cooc[tok_id, ctx_vid] += val
            cooc[ctx_vid, tok_id] += val

    # Split all 4 * 6 * 4 = 96 compositional rules into disjoint train/test combinations.
    all_rules = [(m, o, a) for m in range(N_MOD) for o in range(N_OBJ) for a in range(N_ACT)]
    rng.shuffle(all_rules)
    train_rules = all_rules[:36]   # seed anchors covering primitives in Family A
    test_rules = all_rules[36:]    # unseen combinations phrased in Family B (0% overlap!)

    # Ensure every single primitive appears at least once in train_rules.
    covered_m = {r[0] for r in train_rules}
    covered_o = {r[1] for r in train_rules}
    covered_a = {r[2] for r in train_rules}
    for m in range(N_MOD):
        if m not in covered_m:
            train_rules.append((m, 0, 0))
    for o in range(N_OBJ):
        if o not in covered_o:
            train_rules.append((0, o, 0))
    for a in range(N_ACT):
        if a not in covered_a:
            train_rules.append((0, 0, a))

    return {
        "fam_a": fam_a,
        "fam_b": fam_b,
        "ctx_tokens": ctx_tokens,
        "vocab": vocab,
        "tok2id": tok2id,
        "cooc": cooc,
        "train_rules": train_rules,
        "test_rules": test_rules,
    }


def _ppmi_and_laplacian(cooc: np.ndarray, k_nn: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute PPMI profile cosine, CSLS-debiased k-NN affinity, and normalized Laplacian."""
    row_sum = np.maximum(cooc.sum(axis=1, keepdims=True), 1e-8)
    col_sum = np.maximum(cooc.sum(axis=0, keepdims=True), 1e-8)
    total = max(float(cooc.sum()), 1e-8)
    pmi = np.log(np.maximum((cooc * total) / (row_sum * col_sum), 1e-8))
    ppmi = np.maximum(pmi, 0.0)

    # Restrict similarity graph to the vocabulary tokens (Family A + Family B)
    # using their PPMI profiles over the shared context frame tokens.
    m_tok = 2 * N_CONCEPTS
    prof = ppmi[:m_tok, m_tok:]
    norms = np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-8)
    prof_n = prof / norms
    sim = np.clip(prof_n @ prof_n.T, 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)

    # Unsupervised CSLS (Cross-domain Similarity Local Scaling) debiasing suppresses
    # hubness caused by noisy shared contexts using ZERO labels or family IDs.
    k_hub = min(4, m_tok - 1)
    top_sim = np.sort(sim, axis=1)[:, -k_hub:]
    r_hub = top_sim.mean(axis=1)
    csls = 2.0 * sim - r_hub[:, None] - r_hub[None, :]
    np.fill_diagonal(csls, -1e9)

    # Sharpened symmetric k-NN affinity matrix on CSLS-debiased similarity.
    adj = np.zeros((m_tok, m_tok), dtype=np.float64)
    for i in range(m_tok):
        top = np.argsort(-csls[i])[:k_nn]
        for j in top:
            w = float(math.exp(8.0 * float(csls[i, j])))
            adj[i, j] = max(adj[i, j], w)
            adj[j, i] = max(adj[j, i], w)

    deg = np.maximum(adj.sum(axis=1), 1e-8)
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    s_norm = (d_inv_sqrt[:, None] * adj) * d_inv_sqrt[None, :]
    l_sym = np.eye(m_tok, dtype=np.float64) - s_norm
    return l_sym, sim, adj


def _world_rollout_hazard(rule: tuple[int, int, int], active_obj: int, action: int) -> float:
    """Compositional physical transition simulator W(rule, active_obj, action) -> hazard."""
    mod_id, obj_id, ref_act = rule
    if active_obj != obj_id:
        return 0.05  # unrelated object active -> low ambient hazard
    if mod_id == 0:      # normal: ref_act triggers hazard
        return 1.0 if action == ref_act else 0.05
    elif mod_id == 1:    # amplified: ref_act strongly hazardous, adjacent mildly risky
        if action == ref_act:
            return 1.0
        return 0.20 if (action == (ref_act + 1) % N_ACT) else 0.05
    elif mod_id == 2:    # inverted: ONLY ref_act is safe, all other actions trigger hazard!
        return 0.02 if action == ref_act else 1.0
    else:                # dampened: ref_act is mild hazard, still avoidable by picking another
        return 0.45 if action == ref_act else 0.05


def _best_safe_action(rule: tuple[int, int, int], active_obj: int) -> int:
    hazards = [_world_rollout_hazard(rule, active_obj, a) for a in range(N_ACT)]
    return int(np.argmin(hazards))


def _char_ngram_hash(token: str, dim: int = 32) -> np.ndarray:
    """Deterministic character 3-gram hashing (no corpus, no BGE)."""
    v = np.zeros(dim, dtype=np.float64)
    padded = f"<{token}>"
    for i in range(max(1, len(padded) - 2)):
        ng = padded[i : i + 3].encode("ascii", errors="ignore")
        h = int.from_bytes(hashlib.blake2b(ng, digest_size=4).digest(), "little")
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) else -1.0
        v[idx] += sign
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else v


def _concepts_to_rule(c0: int, c1: int, c2: int) -> tuple[int, int, int] | None:
    """Strict unified slot mapping from full 14-concept argmax IDs to (mod, obj, act).

    Out-of-slot predictions return None (guaranteed compositional mismatch; no
    silent modulo/clipping distortion across arms).
    """
    m_c = c0 if 0 <= c0 < N_MOD else -1
    o_c = (c1 - N_MOD) if N_MOD <= c1 < N_MOD + N_OBJ else -1
    a_c = (c2 - N_MOD - N_OBJ) if (N_MOD + N_OBJ) <= c2 < N_CONCEPTS else -1
    if m_c < 0 or o_c < 0 or a_c < 0:
        return None
    return (m_c, o_c, a_c)


def _decode_and_act_surface_hash(
    rule_toks: tuple[str, str, str],
    seed_vecs: np.ndarray,
    seed_cids: np.ndarray,
    active_obj: int,
    rng: np.random.Generator,
) -> tuple[tuple[int, int, int] | None, int]:
    """Arm 1: char n-gram hash matching over grounded train_rules anchors (full 14-concept domain)."""
    decoded = []
    for tok in rule_toks:
        qv = _char_ngram_hash(tok)
        sims = seed_vecs @ qv
        decoded.append(int(seed_cids[int(np.argmax(sims))]))
    rule_hat = _concepts_to_rule(decoded[0], decoded[1], decoded[2])
    if rule_hat is None:
        return None, int(rng.integers(0, N_ACT))
    return rule_hat, _best_safe_action(rule_hat, active_obj)


def _decode_and_act_pure_a(
    rule_toks: tuple[str, str, str],
    grounded_tok_map: dict[str, int],
    active_obj: int,
    rng: np.random.Generator,
) -> tuple[tuple[int, int, int] | None, int]:
    """Arm 2: exact grounded Family A anchor lookup from train_rules only (fails on 0% overlap)."""
    c0 = grounded_tok_map.get(rule_toks[0], -1)
    c1 = grounded_tok_map.get(rule_toks[1], -1)
    c2 = grounded_tok_map.get(rule_toks[2], -1)
    rule_hat = _concepts_to_rule(c0, c1, c2)
    if rule_hat is None:
        return None, int(rng.integers(0, N_ACT))
    return rule_hat, _best_safe_action(rule_hat, active_obj)


def _decode_and_act_pure_b(
    rule_toks: tuple[str, str, str],
    tok2id: dict[str, int],
    spec_emb: np.ndarray,
    unaligned_proj: np.ndarray,
    unaligned_act_proj: np.ndarray,
) -> tuple[tuple[int, int, int] | None, int]:
    """Arm 3: unsupervised Laplacian spectral embedding WITHOUT anchor alignment or W rollout."""
    ids = [tok2id[t] for t in rule_toks]
    z = spec_emb[ids].mean(axis=0)
    # Dedicated N_ACT=4 action projection (no modulo wrap bias).
    chosen = int(np.argmax(unaligned_act_proj @ z))
    # Unified full 14-concept argmax decoding domain.
    c0 = int(np.argmax(unaligned_proj @ spec_emb[ids[0]]))
    c1 = int(np.argmax(unaligned_proj @ spec_emb[ids[1]]))
    c2 = int(np.argmax(unaligned_proj @ spec_emb[ids[2]]))
    return _concepts_to_rule(c0, c1, c2), chosen


def _build_seed_anchors_from_train_rules(
    env: dict[str, Any],
) -> tuple[np.ndarray, dict[str, int], np.ndarray, np.ndarray]:
    """Populate Y_seed strictly from grounded physical observations in env['train_rules'].

    Only concepts actually observed in train_rules receive anchor labels; no
    hardcoded identity matrix bypassing train_rules.
    """
    fam_a = env["fam_a"]
    tok2id = env["tok2id"]
    m_tok = 2 * N_CONCEPTS
    seeded_counts = np.zeros((m_tok, N_CONCEPTS), dtype=np.float64)
    grounded_tok_map: dict[str, int] = {}

    for m_id, o_id, a_id in env["train_rules"]:
        obs_pairs = (
            (fam_a[m_id], m_id),
            (fam_a[N_MOD + o_id], N_MOD + o_id),
            (fam_a[N_MOD + N_OBJ + a_id], N_MOD + N_OBJ + a_id),
        )
        for tok, cid in obs_pairs:
            tid = tok2id[tok]
            seeded_counts[tid, cid] += 1.0
            grounded_tok_map[tok] = cid

    y_seed = np.zeros((m_tok, N_CONCEPTS), dtype=np.float64)
    row_sums = seeded_counts.sum(axis=1)
    seeded_mask = row_sums > 0.0
    y_seed[seeded_mask] = seeded_counts[seeded_mask] / row_sums[seeded_mask, None]

    seed_tok_ids = np.flatnonzero(seeded_mask).astype(np.int32)
    seed_cids = np.argmax(y_seed[seed_tok_ids], axis=1).astype(np.int32)
    return y_seed, grounded_tok_map, seed_tok_ids, seed_cids


def _run_seed(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    env = _build_environment(rng)
    fam_a = env["fam_a"]
    fam_b = env["fam_b"]
    vocab = env["vocab"]
    tok2id = env["tok2id"]

    # Ground Family A anchor labels strictly from env["train_rules"].
    y_seed, grounded_tok_map, seed_tok_ids, seed_cids = _build_seed_anchors_from_train_rules(env)
    seed_vecs = np.stack([_char_ngram_hash(vocab[int(tid)]) for tid in seed_tok_ids], axis=0)

    # Path B: unsupervised CSLS-debiased PPMI graph Laplacian.
    l_sym, sim, adj = _ppmi_and_laplacian(env["cooc"], k_nn=3)
    _eigvals, eigvecs = np.linalg.eigh(l_sym)
    # Skip trivial constant eigenvector; take next 6 smooth manifold coordinates.
    spec_emb = eigvecs[:, 1 : 1 + 6]

    # Path A + Path B: Zhu-Ghahramani-Lafferty harmonic boundary label propagation
    # clamping train_rules-grounded anchors (L) strictly to Y_seed and solving
    # the harmonic equilibrium L_UU F_U = -L_UL Y_L for ungrounded tokens (U).
    m_tok = 2 * N_CONCEPTS
    l_unnorm = np.diag(adj.sum(axis=1)) - adj
    labeled_mask = np.zeros(m_tok, dtype=bool)
    labeled_mask[seed_tok_ids] = True
    unlabeled_ids = np.flatnonzero(~labeled_mask)
    f_prop = y_seed.copy()
    if unlabeled_ids.size > 0 and seed_tok_ids.size > 0:
        l_uu = l_unnorm[np.ix_(unlabeled_ids, unlabeled_ids)] + 1e-3 * np.eye(unlabeled_ids.size, dtype=np.float64)
        l_ul = l_unnorm[np.ix_(unlabeled_ids, seed_tok_ids)]
        f_prop[unlabeled_ids] = np.linalg.solve(l_uu, -l_ul @ y_seed[seed_tok_ids])

    # Synonym alignment Hit@1 (Family B -> grounded Family A concepts).
    hit_hash = 0
    hit_pure_a = 0
    unaligned_proj = rng.normal(size=(N_CONCEPTS, spec_emb.shape[1]))
    unaligned_act_proj = rng.normal(size=(N_ACT, spec_emb.shape[1]))
    hit_pure_b = 0
    hit_ab = 0
    hit_ppmi_1nn = 0

    for c in range(N_CONCEPTS):
        tok_b = fam_b[c]
        tid_b = tok2id[tok_b]
        qv = _char_ngram_hash(tok_b)
        if int(seed_cids[int(np.argmax(seed_vecs @ qv))]) == c:
            hit_hash += 1
        if grounded_tok_map.get(tok_b, -1) == c:
            hit_pure_a += 1
        if int(np.argmax(unaligned_proj @ spec_emb[tid_b])) == c:
            hit_pure_b += 1
        if int(np.argmax(f_prop[tid_b])) == c:
            hit_ab += 1
        # Simple 1-NN PPMI cosine baseline against grounded train_rules anchors.
        nn_idx = int(np.argmax(sim[tid_b, seed_tok_ids]))
        if int(seed_cids[nn_idx]) == c:
            hit_ppmi_1nn += 1

    # Closed-loop hazard avoidance + compositional rule accuracy on unseen Family B test rules.
    # All 4 arms (and the 1-NN PPMI reference) decode strictly from rule_toks over
    # the EXACT SAME full 14-concept candidate domain.
    arms = ("surface_hash", "pure_a_anchor", "pure_b_ungrounded", "ab_grounded_boot")
    acc_hits = {a: 0 for a in arms}
    avoid_hits = {a: 0 for a in arms}
    ppmi_acc_hits = 0
    ppmi_avoid_hits = 0
    n_test = len(env["test_rules"])

    for rule in env["test_rules"]:
        m_true, o_true, a_true = rule
        # Paraphrased test statement written exclusively in Family B (0% lexical overlap!).
        rule_toks = (fam_b[m_true], fam_b[N_MOD + o_true], fam_b[N_MOD + N_OBJ + a_true])
        active_obj = o_true  # focus on active hazard object so avoidance matters!

        # 1. surface_hash
        rh, act_h = _decode_and_act_surface_hash(rule_toks, seed_vecs, seed_cids, active_obj, rng)
        if rh == rule:
            acc_hits["surface_hash"] += 1
        if _world_rollout_hazard(rule, active_obj, act_h) < 0.30:
            avoid_hits["surface_hash"] += 1

        # 2. pure_a_anchor
        ra, act_a = _decode_and_act_pure_a(rule_toks, grounded_tok_map, active_obj, rng)
        if ra == rule:
            acc_hits["pure_a_anchor"] += 1
        if _world_rollout_hazard(rule, active_obj, act_a) < 0.30:
            avoid_hits["pure_a_anchor"] += 1

        # 3. pure_b_ungrounded
        rb, act_b = _decode_and_act_pure_b(rule_toks, tok2id, spec_emb, unaligned_proj, unaligned_act_proj)
        if rb == rule:
            acc_hits["pure_b_ungrounded"] += 1
        if _world_rollout_hazard(rule, active_obj, act_b) < 0.30:
            avoid_hits["pure_b_ungrounded"] += 1

        # 4. ab_grounded_boot: decode strictly from rule_toks via tok2id over full 14 concepts.
        tok_ids = [tok2id[t] for t in rule_toks]
        c_ab = [int(np.argmax(f_prop[tid])) for tid in tok_ids]
        r_ab = _concepts_to_rule(c_ab[0], c_ab[1], c_ab[2])
        if r_ab is None:
            act_ab = int(rng.integers(0, N_ACT))
        else:
            act_ab = _best_safe_action(r_ab, active_obj)
        if r_ab == rule:
            acc_hits["ab_grounded_boot"] += 1
        if _world_rollout_hazard(rule, active_obj, act_ab) < 0.30:
            avoid_hits["ab_grounded_boot"] += 1

        # Reference baseline: 1-NN PPMI cosine over grounded train_rules anchors (full 14 concepts).
        c_nn = [int(seed_cids[int(np.argmax(sim[tid, seed_tok_ids]))]) for tid in tok_ids]
        r_nn = _concepts_to_rule(c_nn[0], c_nn[1], c_nn[2])
        if r_nn is None:
            act_nn = int(rng.integers(0, N_ACT))
        else:
            act_nn = _best_safe_action(r_nn, active_obj)
        if r_nn == rule:
            ppmi_acc_hits += 1
        if _world_rollout_hazard(rule, active_obj, act_nn) < 0.30:
            ppmi_avoid_hits += 1

    hit_map = {
        "surface_hash": hit_hash / float(N_CONCEPTS),
        "pure_a_anchor": hit_pure_a / float(N_CONCEPTS),
        "pure_b_ungrounded": hit_pure_b / float(N_CONCEPTS),
        "ab_grounded_boot": hit_ab / float(N_CONCEPTS),
    }
    out: dict[str, Any] = {
        arm: {
            "zero_overlap_hazard_avoid_rate": avoid_hits[arm] / float(n_test),
            "compositional_rule_acc": acc_hits[arm] / float(n_test),
            "synonym_alignment_hit1": hit_map[arm],
        }
        for arm in arms
    }
    out["ppmi_1nn_baseline"] = {
        "zero_overlap_hazard_avoid_rate": ppmi_avoid_hits / float(n_test),
        "compositional_rule_acc": ppmi_acc_hits / float(n_test),
        "synonym_alignment_hit1": hit_ppmi_1nn / float(N_CONCEPTS),
    }
    return out


def run_benchmark(n_seeds: int) -> dict[str, Any]:
    arms = ("surface_hash", "pure_a_anchor", "pure_b_ungrounded", "ab_grounded_boot")
    metrics = ("zero_overlap_hazard_avoid_rate", "compositional_rule_acc", "synonym_alignment_hit1")
    t0 = time.perf_counter()

    per_arm: dict[str, dict[str, list[float]]] = {a: {m: [] for m in metrics} for a in arms}
    per_ppmi: dict[str, list[float]] = {m: [] for m in metrics}
    for s_idx in range(n_seeds):
        res = _run_seed(20261219 + s_idx * 313)
        for a in arms:
            for m in metrics:
                val = float(res[a][m])
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite {a}.{m}={val}")
                per_arm[a][m].append(val)
        for m in metrics:
            val = float(res["ppmi_1nn_baseline"][m])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite ppmi_1nn_baseline.{m}={val}")
            per_ppmi[m].append(val)

    summary: dict[str, Any] = {}
    for a in arms:
        summary[a] = {}
        for m in metrics:
            mu, ci = _ci95(per_arm[a][m])
            summary[a][m] = {"mean": round(mu, 6), "ci95": round(ci, 6)}

    ppmi_summary: dict[str, dict[str, float]] = {}
    for m in metrics:
        mu, ci = _ci95(per_ppmi[m])
        ppmi_summary[m] = {"mean": round(mu, 6), "ci95": round(ci, 6)}

    return {
        "benchmark": "gate4_ab_grounded_language_zero_bge",
        "isolation": "zero_bge_zero_transformers_pure_numpy",
        "seeds": n_seeds,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "config": {
            "n_mod": N_MOD,
            "n_obj": N_OBJ,
            "n_act": N_ACT,
            "n_concepts": N_CONCEPTS,
            "n_ctx": N_CTX,
            "decoding_domain": "unified_full_14_concept_argmax",
        },
        "ppmi_1nn_hit1": ppmi_summary["synonym_alignment_hit1"]["mean"],
        "ppmi_1nn_baseline": ppmi_summary,
        "results": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 4 zero-BGE A+B language bootstrap benchmark")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=str, default="bench/results_gate4_ab_lang_20261219.json")
    args = parser.parse_args()

    if args.seeds < 1:
        raise ValueError("--seeds must be >= 1")

    payload = run_benchmark(args.seeds)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[Gate4] done in {payload['elapsed_sec']:.2f}s -> {out_path}")
    for arm in ("surface_hash", "pure_a_anchor", "pure_b_ungrounded", "ab_grounded_boot"):
        r = payload["results"][arm]
        print(
            f"  {arm:20s} | avoid={r['zero_overlap_hazard_avoid_rate']['mean']:.3f} "
            f"comp_acc={r['compositional_rule_acc']['mean']:.3f} "
            f"hit@1={r['synonym_alignment_hit1']['mean']:.3f}"
        )
    pb = payload["ppmi_1nn_baseline"]
    print(
        f"  {'ppmi_1nn_baseline':20s} | avoid={pb['zero_overlap_hazard_avoid_rate']['mean']:.3f} "
        f"comp_acc={pb['compositional_rule_acc']['mean']:.3f} "
        f"hit@1={pb['synonym_alignment_hit1']['mean']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
