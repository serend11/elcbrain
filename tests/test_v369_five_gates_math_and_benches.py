#!/usr/bin/env python3
"""v369 · Gate 0-4 regression suite & Neon-audit math invariants.

Fast, deterministic (<15s, no GPU) regression lock covering:
  1. Hot-path whitelist hygiene (zero json/pickle/yaml, no scalarization, zero world hardcodes)
  2. Gate 0 real-stream cancel & implicit ruleflip baselines
  3. Gate 1 pure-brain isolation, symmetry, rolling S_hat, crc32 determinism
  4. Gate 1B raw_port signed-log retina, dict renderer, orthogonal bytes, body, fusion, babbler
  5. Kernel math (empowerment, barrier, dominant_criterion, arbitrate, residual, CusumGate,
     top_slot_pulses, o_agency_gate, Reflexive healing/decay/cf_source, ViewBoard, mind_loop)
  6. Gate 2-4 sandbox isolation & contracts

Run: python3 tests/test_v369_five_gates_math_and_benches.py
"""
from __future__ import annotations

import ast
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core"), str(ROOT / "bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import kernel_homeo as kh                          # noqa: E402
from mk import kernel_pred as kp                           # noqa: E402
from mk import mind_loop as ml                             # noqa: E402
from mk import o_gate as og                                # noqa: E402
from mk import raw_port as rp                              # noqa: E402
from mk import reflexive as rx                             # noqa: E402
from mk import wso_views as wv                             # noqa: E402
from mk.kernel import MiniKernel                           # noqa: E402
from dev_bench import experiments_real as er               # noqa: E402
import pure_brain_gate1 as g1                              # noqa: E402
import sandbox_hierarchical_memory as g2                   # noqa: E402
import crucible_gate3 as g3                                # noqa: E402
import sandbox_gate4_ab_language as g4                     # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def _imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                found.add(node.module)
                found.add(node.module.split(".")[0])
                found.add(node.module.split(".")[-1])
            for alias in node.names:
                found.add(alias.name)
    return found


def test_hotpath_whitelist_and_hygiene() -> None:
    print("\n─── 1. Hot-path whitelist & hygiene ───")
    whitelist = (
        "core/mk/raw_port.py",
        "core/mk/kernel_homeo.py",
        "core/mk/kernel_pred.py",
        "core/mk/o_gate.py",
        "core/mk/reflexive.py",
        "core/mk/wso_views.py",
    )
    banned = {"json", "pickle", "yaml"}
    for rel in whitelist:
        imps = _imported_names(ROOT / rel)
        hit = sorted(imps & banned)
        check(f"no json/pickle/yaml in {rel}", not hit, hit)

    kh_src = (ROOT / "core/mk/kernel_homeo.py").read_text(encoding="utf-8")
    bad_scalar = re.search(
        r"(tau_(?:cost|control|relation)\s*\*\s*[0-9.]+|"
        r"[0-9.]+\s*\*\s*tau_(?:cost|control|relation)|"
        r"tau_(?:cost|control|relation)\s*\+\s*(?:[0-9.]+\s*\*\s*)?tau_)",
        kh_src,
    )
    check("kernel_homeo has zero scalarization violations",
          bad_scalar is None, "" if bad_scalar is None else bad_scalar.group(0))

    rp_src = (ROOT / "core/mk/raw_port.py").read_text(encoding="utf-8").lower()
    world_ids = (
        "dungeon", "sokoban", "gomoku", "auction", "farm", "relay",
        "ledger", "trading", "openra", "minesweeper", "blackjack", "wordchain",
    )
    rp_hits = [w for w in world_ids if re.search(rf"\b{w}\b", rp_src)]
    check("raw_port has zero hardcoded world IDs", not rp_hits, rp_hits)


def test_gate0_experiments_real() -> None:
    print("\n─── 2. Gate 0 experiments_real ───")
    r0 = er.exp1_real_cancel(80, 0.10, seed=0)
    legacy_keys = (
        "n_ticks", "regular", "mutation", "cancel_rate", "mutation_recall",
        "theta_final", "z_auc", "slot_auc", "slot_cancel_rate",
        "slot_mutation_recall", "slot_theta_final",
    )
    trivial_keys = ("trivial_chamfer_auc", "trivial_mean_x_auc", "trivial_key_jaccard_auc")
    check("exp1_real_cancel preserves legacy keys",
          all(k in r0 for k in legacy_keys), [k for k in legacy_keys if k not in r0])
    check("exp1_real_cancel trivial AUCs in [0,1]",
          all(k in r0 and math.isfinite(float(r0[k])) and 0.0 <= float(r0[k]) <= 1.0
              for k in trivial_keys),
          {k: r0.get(k) for k in trivial_keys})

    r1 = er.exp1_implicit_ruleflip(80, 0.10, seed=0)
    check("exp1_implicit_ruleflip returns model_loaded bool and finite AUCs",
          isinstance(r1.get("model_loaded"), bool)
          and all(math.isfinite(float(r1[k])) and 0.0 <= float(r1[k]) <= 1.0 for k in trivial_keys)
          and (not r1["model_loaded"] or (
              math.isfinite(float(r1["z_auc"])) and 0.0 <= float(r1["z_auc"]) <= 1.0
              and math.isfinite(float(r1["slot_auc"])) and 0.0 <= float(r1["slot_auc"]) <= 1.0)),
          {k: r1.get(k) for k in ("model_loaded", "regular", "flips", *trivial_keys)})
    er_src = (ROOT / "bench/dev_bench/experiments_real.py").read_text(encoding="utf-8")
    check("exp1_implicit_ruleflip filters pairs by prev_was_move",
          "prev_was_move" in er_src and (r1["regular"] + r1["flips"]) <= 79,
          (r1["regular"], r1["flips"]))


def test_gate1_pure_brain() -> None:
    print("\n─── 3. Gate 1 pure_brain_gate1 ───")
    g1_path = ROOT / "bench/pure_brain_gate1.py"
    g1_src = g1_path.read_text(encoding="utf-8")
    n_lines = len(g1_src.splitlines())
    check("pure_brain_gate1 line count <= 300", n_lines <= 300, n_lines)

    forbidden = {
        "mind_loop", "action_circuit", "voice", "life",
        "episodic_hopfield", "kernel_homeo", "embed", "onnx_embed",
    }
    imps = _imported_names(g1_path)
    hit = sorted(imps & forbidden)
    check("pure_brain_gate1 zero forbidden brain imports", not hit, hit)

    ag_mlp = g1._ArmAgent("plain_mlp_w", seed=0)
    ag_onnx = g1._ArmAgent("pure_onnx_w", seed=0)
    ag_ora = g1._ArmAgent("oracle_dz", seed=0)
    check("plain_mlp_w / pure_onnx_w / oracle_dz symmetric RLS-MC afterstate V(z_{t+1}), zero ca_b@r.w",
          ag_mlp.depth == 1 and ag_onnx.depth == 1
          and not hasattr(ag_mlp, "r") and not hasattr(ag_onnx, "r")
          and isinstance(ag_mlp.v, g1._RLSMCHead)
          and isinstance(ag_onnx.v, g1._RLSMCHead)
          and isinstance(ag_ora.v, g1._RLSMCHead)
          and ag_mlp.v.dim == 32 and ag_onnx.v.dim == 128 and ag_ora.v.dim == 128
          and ag_mlp.v.gamma == ag_onnx.v.gamma == ag_ora.v.gamma,
          (ag_mlp.v.dim, ag_onnx.v.dim, ag_ora.v.dim, ag_onnx.v.gamma))

    # Random tie-breaking on tied/zero scores prevents cold-start argmax(0) deadlock
    import random as _rnd
    tie_rng = _rnd.Random(7)
    picks = {g1._argmax_tie(np.zeros(5, np.float64), tie_rng) for _ in range(40)}
    check("_argmax_tie breaks tied zero scores uniformly (no argmax(0) deadlock)",
          len(picks) >= 4, sorted(picks))

    # action_cont_v2 zero folding + monotonic signed-log + backward-compatible include_cont
    from mk import trace_adapter as ta, v4_tokens as tk
    c45, c90, c135 = tk.action_cont_v2("bid:45"), tk.action_cont_v2("bid:90"), tk.action_cont_v2("bid:135")
    cn, cs, ce, cw = (tk.action_cont_v2(f"move:{d}") for d in ("n", "s", "e", "w"))
    check("action_cont_v2 strictly separates bid:45<90<135 (no clip saturation) & 4 dirs",
          0.0 < c45[0] < c90[0] < c135[0] < 1.0
          and len({cn, cs, ce, cw}) == 4
          and float(np.linalg.norm(np.array(cn) - np.array(cs))) > 0.2
          and tk.action_cont_v2("place:9:10") != tk.action_cont_v2("place:10:11"),
          (round(c45[0], 4), round(c90[0], 4), round(c135[0], 4)))
    ca_old = ta.v4_action_ca("bid:45", None, world="auction", include_cont=False)
    ca_new45 = ta.v4_action_ca("bid:45", None, world="auction", include_cont=True)
    ca_new90 = ta.v4_action_ca("bid:90", None, world="auction", include_cont=True)
    check("v4_action_ca include_cont=False legacy compat & include_cont=True separates bids",
          float(np.abs(ca_old[41:48]).sum()) == 0.0
          and float(np.linalg.norm(ca_new45 - ca_new90)) > 0.01,
          round(float(np.linalg.norm(ca_new45 - ca_new90)), 4))

    seen_shat = []

    class _FakeEnc:
        def run(self, _outs, feeds):
            seen_shat.append(np.asarray(feeds["S_hat"], np.float32).copy())
            step_val = float(len(seen_shat))
            S = np.full((1, 16, 64), step_val, dtype=np.float32)
            z = np.full((1, 128), step_val, dtype=np.float32)
            return S, z

    ox = g1._OnnxV4(ROOT / "__missing_models_dir__")
    ox.enc_sess = _FakeEnc()
    ox.ok = True
    ox.reset()
    enc = {"X": np.zeros((1, 4, 48), np.float32), "mask": np.ones((1, 4), np.float32)}
    ox.encode(enc, update_shat=True)
    ox.encode(enc, update_shat=False)
    ox.encode(enc, update_shat=True)
    check("_OnnxV4 rolls S_hat (no permanent zeros) and respects update_shat=False",
          np.allclose(seen_shat[0], 0.0)
          and np.allclose(seen_shat[1], 1.0)
          and np.allclose(seen_shat[2], 1.0)
          and np.allclose(ox._s_hat, 3.0),
          (float(seen_shat[0].mean()), float(seen_shat[1].mean()), float(ox._s_hat.mean())))

    check("pure_brain_gate1 uses crc32 and exposes distinct-only _eval_dynamics + tie_equiv_ratio",
          "crc32" in g1_src and "hash((world, arm))" not in g1_src
          and hasattr(g1, "_eval_dynamics") and "same_state_swap_acc" in g1_src
          and "tie_equiv_ratio" in g1_src and "n_ties" in g1_src)


def test_gate1b_raw_port() -> None:
    print("\n─── 4. Gate 1B raw_port ───")
    g5 = np.full((8, 8), 5, dtype=np.uint8)
    g200 = np.full((8, 8), 200, dtype=np.uint8)
    r5 = rp.encode_2d_retina(g5)
    r200 = rp.encode_2d_retina(g200)
    rd = rp.encode_2d_retina(g200, prev_grid=g5)
    sep = float(np.linalg.norm(r200[:, :3] - r5[:, :3]))
    check("encode_2d_retina shape (64,48), finite, separates uint8 5 vs 200, handles delta",
          r5.shape == (64, 48) and r200.shape == (64, 48)
          and bool(np.isfinite(r5).all() and np.isfinite(r200).all() and np.isfinite(rd).all())
          and sep > 0.5
          and float(np.abs(r5[:, 21:36]).sum()) == 0.0
          and float(np.abs(rd[:, 21:36]).sum()) > 0.1,
          f"sep={sep:.3f}, delta={float(np.abs(rd[:, 21:36]).sum()):.3f}")

    canvas = rp.render_dict_2d({"pos": np.array([3, 4]), "vec": np.array([1.0, 2.0, 3.0])})
    canvas_vec = rp.render_dict_2d({"vec": np.array([1.0, 2.0, 3.0])})
    check("render_dict_2d produces non-zero (32,32,3) finite canvas (incl. 1D ndarray)",
          canvas.shape == (32, 32, 3) and bool(np.isfinite(canvas).all())
          and float(np.abs(canvas).sum()) > 0.1
          and float(np.abs(canvas_vec).sum()) > 0.1,
          f"sum={float(np.abs(canvas).sum()):.3f}, vec_sum={float(np.abs(canvas_vec).sum()):.3f}")

    # Orthonormal DCT-II / DCT-IV / DST-IV blocks
    for name, mat in (
        ("dct2", rp._dct_matrix(8, 8)),
        ("dct4", rp._dct4_matrix(8, 8)),
        ("dst4", rp._dst4_matrix(8, 8)),
    ):
        err = float(np.max(np.abs(mat @ mat.T - np.eye(8, dtype=np.float32))))
        min_std = float(np.min(np.std(mat, axis=1)))
        check(f"{name} basis orthonormal (no dead rows)",
              err < 1e-5 and (name == "dct2" or min_std > 0.05),
              f"err={err:.2e}, min_std={min_std:.3f}")
    b_empty = rp.encode_1d_bytes(b"")
    b_long = rp.encode_1d_bytes(bytes((i * 37) % 256 for i in range(512)), max_patches=16)
    row_vars = np.var(b_long[:, :24], axis=0)
    check("encode_1d_bytes handles empty & long bytes with live basis cols",
          b_empty.shape == (1, 48) and b_long.shape == (16, 48)
          and bool(np.isfinite(b_empty).all() and np.isfinite(b_long).all())
          and bool(np.all(row_vars > 1e-6)),
          f"min_col_var={float(row_vars.min()):.2e}")

    body = rp.encode_body_raw([1e6, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 2.0])
    check("encode_body_raw populates 40:44, clips extreme skewness, finite",
          body.shape == (1, 48) and bool(np.isfinite(body).all())
          and float(np.abs(body[0, 40:44]).sum()) > 1e-4
          and abs(float(body[0, 35])) <= 1.0,
          f"tail={np.round(body[0, 40:44], 4).tolist()}, skew={float(body[0, 35]):.4f}")

    # Water-filling fusion
    X_f, m_f = rp.fuse_raw_stream(
        retina=np.ones((64, 48), np.float32),
        byte_stream=np.ones((40, 48), np.float32),
        body=np.full((1, 48), 2.0, np.float32),
        max_tokens=20,
    )
    check("fuse_raw_stream preserves water-filling budget & mask sum",
          X_f.shape == (20, 48) and int(m_f.sum()) == 20
          and float(X_f[0, 0]) == 2.0 and bool(np.isfinite(X_f).all()),
          f"mask_sum={int(m_f.sum())}, body_tok0={float(X_f[0, 0])}")

    mb = rp.MotorBabbler(latent_dim=4, lr=0.5)
    z0 = np.zeros(4, np.float32)
    mb.update(z0, np.array([1.0, 0.0, 0.0, 0.0], np.float32), "right")
    mb.update(z0, np.array([0.0, 1.0, 0.0, 0.0], np.float32), "up")
    mb.update(z0, np.array([-1.0, 0.0, 0.0, 0.0], np.float32), "left")
    best = mb.best_action(z0, np.array([3.0, 0.1, 0.0, 0.0], np.float32), ["left", "up", "right"])
    check("MotorBabbler updates & ranks goal-approaching action",
          best == "right" and abs(float(np.linalg.norm(mb.action_embedding("right"))) - 1.0) < 1e-5,
          best)


def test_kernel_math() -> None:
    print("\n─── 5. Kernel math invariants ───")
    # empowerment
    z_same = np.tile(np.array([1.0, -2.0, 0.5, 3.0]), (5, 1))
    e_same = kh.empowerment(z_same, sigma_ends=np.full_like(z_same, 0.05))
    z_diff = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    e_none = kh.empowerment(z_diff, sigma_ends=None)
    e_ones = kh.empowerment(z_diff, sigma_ends=np.ones_like(z_diff))
    check("empowerment identical endpoints with sigma=0.05 <= 1e-9", e_same <= 1e-9, e_same)
    check("empowerment sigma_ends=None matches ones (<1e-3)",
          abs(e_none - e_ones) < 1e-3, (e_none, e_ones))

    # viability_barrier
    vb0 = kh.viability_barrier((0.0, 0.0, 0.0))
    vb_corner = kh.viability_barrier((0.9, 0.0, 0.0))
    vb_bal = kh.viability_barrier((0.3, 0.3, 0.3))
    vb_100 = kh.viability_barrier((1.00, 0.0, 0.0))
    vb_105 = kh.viability_barrier((1.05, 0.0, 0.0))
    vb_150 = kh.viability_barrier((1.50, 0.0, 0.0))
    check("viability_barrier origin==0, corner>balanced, strictly increasing past bounds",
          abs(vb0) < 1e-12 and vb_corner > vb_bal and vb_150 > vb_105 > vb_100,
          (round(vb0, 6), round(vb_bal, 3), round(vb_corner, 3),
           round(vb_100, 2), round(vb_105, 2), round(vb_150, 2)))

    # dominant_criterion
    d_low = kh.dominant_criterion((0.5, 0.4, 0.0), (0.0, 0.2, 0.0), dt_scale=0.1)
    d_hi = kh.dominant_criterion((0.5, 0.4, 0.0), (0.0, 0.2, 0.0), dt_scale=2.0)
    d_hold = kh.dominant_criterion((0.50, 0.52, 0.0), prev_dom=0, hysteresis=0.05)
    d_flip = kh.dominant_criterion((0.50, 0.60, 0.0), prev_dom=0, hysteresis=0.05)
    check("dominant_criterion dt_scale shifts urgency & hysteresis holds tiny gap only",
          d_low == 0 and d_hi == 1 and d_hold == 0 and d_flip == 1,
          (d_low, d_hi, d_hold, d_flip))

    # arbitrate(mode="barrier")
    cands = [
        {"id": "corner", "T": (0.95, 0.0, 0.0)},
        {"id": "balanced", "T": (0.4, 0.4, 0.4)},
    ]
    r_bar = kh.arbitrate(cands, T=(0.2, 0.2, 0.2), mode="barrier")
    cands_td = [
        {"id": "risky0", "T": (0.6, 0.0, 0.0)},
        {"id": "safe0", "T": (0.0, 0.7, 0.0)},
    ]
    r_td0 = kh.arbitrate(cands_td, T=(0.0, 0.0, 0.0), Tdot=(0.45, 0.0, 0.0), mode="barrier")
    r_td1 = kh.arbitrate(cands_td, T=(0.0, 0.0, 0.0), Tdot=(0.0, 0.35, 0.0), mode="barrier")
    check("arbitrate(mode='barrier') picks lower barrier & responds to Tdot",
          r_bar["choice"]["id"] == "balanced" and r_bar["reason"] == "barrier"
          and r_td0["choice"]["id"] == "safe0" and r_td1["choice"]["id"] == "risky0",
          (r_bar["choice"]["id"], r_td0["choice"]["id"], r_td1["choice"]["id"]))

    # residual()
    zt = np.array([1.0, 2.0, -1.0, 0.5], np.float32)
    zh = np.array([0.8, 2.3, -1.1, 0.2], np.float32)
    r_vec = kp.residual(zt, zh, np.full(4, 0.5, np.float32))
    r_sca = kp.residual(zt, zh, 0.5)
    z_sp = np.zeros(8, np.float32)
    z_sp[0] = 5.0
    sig_h = np.array([0.05, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], np.float32)
    r_spike = kp.residual(z_sp, np.zeros(8, np.float32), sig_h)
    none_raised = False
    try:
        kp.residual(zt, zh, None)
    except ValueError:
        none_raised = True
    check("residual homoscedastic vec==scalar, catches 100σ spike, None raises ValueError",
          abs(r_vec - r_sca) < 1e-6 and r_spike > 0.99 and none_raised,
          (round(r_vec, 6), round(r_sca, 6), round(r_spike, 6), none_raised))

    # CusumGate
    rng = np.random.default_rng(42)
    cg = kp.CusumGate(k=0.5, h=5.0, warm=32)
    alarms = 0
    for x in rng.normal(0.0, 1.0, size=500):
        al, _ = cg.update(float(x))
        if al:
            alarms += 1
    fpr = alarms / 500.0
    cg_step = kp.CusumGate(k=0.5, h=5.0, warm=32)
    for x in rng.normal(0.0, 1.0, size=32):
        cg_step.update(float(x))
    step_hit = any(cg_step.update(float(x))[0] for x in rng.normal(2.0, 1.0, size=40))
    cg_ramp = kp.CusumGate(k=0.5, h=5.0, warm=32)
    for x in rng.normal(0.0, 1.0, size=32):
        cg_ramp.update(float(x))
    ramp_hit = any(cg_ramp.update(float(0.03 * i + rng.normal(0.0, 1.0)))[0] for i in range(1, 200))
    cg_rt = kp.CusumGate.from_state(cg_step.to_state())
    same_step = cg_rt.update(1.2) == cg_step.update(1.2)
    cg_step.rebaseline()
    check("CusumGate FPR<0.05 on 500 N(0,1), alarms on +2 step & ramp, round-trips & rebaseline",
          fpr < 0.05 and step_hit and ramp_hit and same_step
          and cg_step.n == 0 and not cg_step.alarm,
          f"fpr={fpr:.3f}, step={step_hit}, ramp={ramp_hit}, rt={same_step}")

    # top_slot_pulses
    s_ref = np.zeros((16, 64), np.float32)
    s_cur = s_ref.copy()
    s_cur[3, 0] = 2.0
    s_cur[7, 5] = -1.0
    p2 = kp.top_slot_pulses(s_cur, s_ref, max_pulses=4)
    p3 = kp.top_slot_pulses(s_cur[None, ...], s_ref[None, ...], max_pulses=4)
    check("top_slot_pulses handles 2D & 3D with valid B1 ranges",
          p2 == p3 and len(p2) == 2 and p2[0][1] == 3 and p2[1][1] == 7
          and all(ch == 1 and 0 <= idx < 16 and 1 <= abs(d) <= 127 for ch, idx, d in p2),
          p2)

    # o_agency_gate
    arng = np.random.default_rng(7)
    n_t = 96
    acts = arng.integers(0, 4, size=n_t).astype(np.float64)
    ds = np.zeros((n_t, 4), np.float64)
    for i in range(1, n_t):
        ds[i, 0] = -0.85 * ds[i - 1, 0] + arng.normal(0.0, 0.25)   # autonomous lag-1
        ds[i, 1] = 1.0 * (acts[i] - 1.5) + arng.normal(0.0, 0.1)   # self-controlled
        ds[i, 2] = 0.5                                             # constant
        ds[i, 3] = arng.normal(0.0, 0.5)                           # i.i.d. noise
    res_ag = og.o_agency_gate(ds, acts, p_ctrl=[0.0, 0.95, 0.0, 0.0], n_perm=99, alpha=0.05, seed=7)
    og_src = (ROOT / "core/mk/o_gate.py").read_text(encoding="utf-8")
    check("o_agency_gate fires on autonomous slot, low on self/const, excludes shifts 0,1,n-1",
          res_ag["fired"] and 0 in res_ag["slots"]
          and 1 not in res_ag["slots"] and 2 not in res_ag["slots"]
          and "min_shift = max(2," in og_src and "high = n - min_shift" in og_src,
          {"fired": res_ag["fired"], "slots": res_ag["slots"], "p_max": res_ag["p_max"]})

    # Reflexive
    rxf = rx.Reflexive()
    rxf.settle("s1", actual=0.0, potential=1.0, tick=1)
    r2 = rxf.settle("s1", actual=0.0, potential=1.0, tick=2)
    scar_set = r2["scar"] and not rxf.should_insist("s1")
    for i in range(rx.RECOVER_RUN):
        rh = rxf.settle("s1", actual=1.0, potential=0.0, tick=3 + i)
    healed_ok = (not rh["scar"]) and rh["healed"] and rh["ema_gap"] <= 0.0 and rh["good_run"] == 0
    rxf2 = rx.Reflexive()
    rxf2.settle("s2", actual=0.0, potential=1.0, tick=1)
    rxf2.settle("s2", actual=0.0, potential=1.0, tick=2)
    heal_tick = None
    for step in range(1, 251):
        rxf2.decay_step()
        if not rxf2.scopes["s2"]["scar"]:
            heal_tick = step
            break
    # settle_decide cf_source="alt_action"
    km = MiniKernel(":memory:")
    try:
        out_dec = {"act": "a1", "predicted": 0.4, "cf_potential": 0.8}
        rx.settle_decide(km, "w_test", 1, out_dec)
        cf_ok = (out_dec.get("cf_source") == "alt_action"
                 and km._v4_prev_pick["cf_source"] == "alt_action")
    finally:
        km.close()
    # pack_state / unpack_state backward compat
    legacy_line = "S\tlegacy:act\t3\t0.25\t2\t1\nF\tlegacy:act\t1"
    unp_leg = rx.unpack_state(legacy_line)
    unp_new = rx.unpack_state(rx.pack_state(rxf.to_state()))
    check("Reflexive scar/heal/decay<=250/cf_source/pack-unpack compat",
          scar_set and healed_ok and (heal_tick is not None and heal_tick <= 250)
          and cf_ok
          and unp_leg["scopes"]["legacy:act"]["scar"] is True
          and unp_leg["scopes"]["legacy:act"]["good_run"] == 0
          and "s1" in unp_new["scopes"],
          {"scar": scar_set, "healed": healed_ok, "heal_tick": heal_tick, "cf_ok": cf_ok})

    # ViewBoard CusumGate persistence & observed dS_obs
    class _StubRT:
        def available(self):
            return False
        def validation(self):
            return False, "stub", {}

    vb = wv.ViewBoard(runtime=_StubRT(), shat_mode="roll", kappa=0.65, horizon=32)
    vb._cusum_z.update(1.0)
    vb._cusum_z.update(2.0)
    vb._cusum_s.update(0.5)
    vb._cusum_s.update(0.7)
    vb2 = wv.ViewBoard.from_state(vb.to_state(), runtime=_StubRT())
    wv_src = (ROOT / "core/mk/wso_views.py").read_text(encoding="utf-8")
    check("ViewBoard persists CusumGate & feeds observed dS_obs to _o_gate_tick",
          vb2._cusum_z.n == vb._cusum_z.n and vb2._cusum_s.n == vb._cusum_s.n
          and vb2._cusum_z.to_state() == vb._cusum_z.to_state()
          and vb2._cusum_s.to_state() == vb._cusum_s.to_state()
          and "self._o_gate_tick(ca, dS_obs," in wv_src,
          (vb2._cusum_z.n, vb2._cusum_s.n))

    # mind_loop per-world maps, _o_detect_of o_agency, _cf_potential w_val
    k_ml = MiniKernel(":memory:")
    try:
        tm = ml._per_world_map(k_ml, "_v4_prev_T")
        dm = ml._per_world_map(k_ml, "_v4_prev_dom")
        tm["world_a"] = (0.1, 0.2, 0.3)
        tm["world_b"] = (0.9, 0.8, 0.7)
        dm["world_a"] = 0
        dm["world_b"] = 2
        ml_src = (ROOT / "core/mk/mind_loop.py").read_text(encoding="utf-8")
        iso_ok = (ml._per_world_map(k_ml, "_v4_prev_T")["world_a"] != ml._per_world_map(k_ml, "_v4_prev_T")["world_b"]
                  and ml._per_world_map(k_ml, "_v4_prev_dom")["world_a"] != ml._per_world_map(k_ml, "_v4_prev_dom")["world_b"]
                  and '_per_world_map(k, "_v4_prev_T")' in ml_src
                  and '_per_world_map(k, "_v4_prev_dom")' in ml_src)
        k_ml._v4_board = SimpleNamespace(
            o_cmi={"fired": False, "p_gate": 0.4, "sig": [], "tick": 64},
            o_agency={"fired": True, "p_gate": 0.01, "slots": [2], "tick": 64},
        )
        old_vb = ml._v4_board
        try:
            ml._v4_board = lambda _k: getattr(_k, "_v4_board", None)
            od = ml._o_detect_of(k_ml)
        finally:
            ml._v4_board = old_vb
        o_ok = isinstance(od, dict) and od.get("fired") is True and od.get("o_agency", {}).get("slots") == [2]
    finally:
        k_ml.close()

    props = [SimpleNamespace(aid="a1", score=0.9), SimpleNamespace(aid="a2", score=0.1)]
    cfp = ml._cf_potential(props, "a1", {"a1": 0.0, "a2": 1.0})
    exp_cfp = round(0.5 + 0.5 * math.tanh(1.0), 4)
    check("mind_loop per-world _v4_prev_T/_v4_prev_dom, _o_detect_of o_agency, _cf_potential w_val",
          iso_ok and o_ok and cfp == exp_cfp,
          {"iso": iso_ok, "o_ok": o_ok, "cfp": cfp, "exp": exp_cfp})


def test_gate2_to_4_sandboxes() -> None:
    print("\n─── 6. Gate 2-4 sandbox isolation & contracts ───")
    # Gate 2
    g2_path = ROOT / "bench/sandbox_hierarchical_memory.py"
    g2_src = g2_path.read_text(encoding="utf-8")
    g2_imps = _imported_names(g2_path)
    g2_tree = ast.parse(g2_src, filename=str(g2_path))
    has_searchsorted_call = any(
        (isinstance(n, ast.Attribute) and n.attr == "searchsorted")
        or (isinstance(n, ast.Name) and n.id == "searchsorted")
        for n in ast.walk(g2_tree)
    )
    check("Gate 2 zero core/mk imports, AVOID_THRESH < LETHAL_TRUE_P, no np.searchsorted",
          not (g2_imps & {"core", "mk"})
          and g2.AVOID_THRESH < g2.LETHAL_TRUE_P
          and not has_searchsorted_call,
          (g2.AVOID_THRESH, g2.LETHAL_TRUE_P, has_searchsorted_call))

    # Gate 3
    frl = g3.FixedScalarRLAgent(np.random.default_rng(0))
    obs0 = {"hazard": 0.1, "trust": 0.8}
    obs1 = {"hazard": 0.8, "trust": 0.2}
    act0 = frl.act(obs0)
    prev_s0 = frl.prev_s
    frl.observe(act0, obs1, {"d_cost": 0.01, "d_hazard": 0.5, "d_trust_loss": 0.5})
    no_betray_cfg = dict(g3.REGIMES["in_distribution"], betray_prob=0.0)
    ep_res = g3._run_episode(g3.CrucibleEnv(no_betray_cfg, np.random.default_rng(0)),
                             g3.RandomAgent(np.random.default_rng(1)))
    # Autonomous betrayal triggers o_agency_gate
    b_cfg = dict(g3.REGIMES["in_distribution"], betray_prob=1.0, betray_dur_min=80, betray_dur_max=80)
    b_env = g3.CrucibleEnv(b_cfg, np.random.default_rng(3))
    b_env.reset()
    b_ds, b_acts = [], []
    b_rng = np.random.default_rng(4)
    for _ in range(64):
        aa = int(b_rng.integers(0, g3.N_ACTIONS))
        no, _, _, _ = b_env.step(aa)
        b_acts.append(float(aa))
        b_ds.append([no["other_delta"]])
    b_gate = og.o_agency_gate(np.asarray(b_ds), np.asarray(b_acts), n_perm=99, alpha=0.05, seed=3)
    check("Gate 3 FixedScalarRL prev_s+gamma>0, 0-betrayal returns None, betrayal triggers o_agency_gate",
          frl.gamma > 0.0 and prev_s0 == 0 and frl.q[0, act0] != 0.0
          and ep_res["betrayal_recovery_steps"] is None
          and b_gate["fired"] is True,
          {"prev_s": prev_s0, "gamma": frl.gamma, "rec": ep_res["betrayal_recovery_steps"],
           "agency_fired": b_gate["fired"], "p_max": b_gate["p_max"]})

    # Gate 4
    g4_path = ROOT / "bench/sandbox_gate4_ab_language.py"
    g4_src = g4_path.read_text(encoding="utf-8")
    g4_imps = _imported_names(g4_path)
    g4_banned = {"onnx_embed", "transformers", "sentence_transformers", "FlagEmbedding", "bge"}
    g4_res = g4.run_benchmark(1)
    all_finite = True
    for arm in ("surface_hash", "pure_a_anchor", "pure_b_ungrounded", "ab_grounded_boot"):
        for m in ("zero_overlap_hazard_avoid_rate", "compositional_rule_acc", "synonym_alignment_hit1"):
            v = float(g4_res["results"][arm][m]["mean"])
            if not math.isfinite(v):
                all_finite = False
    for m in ("zero_overlap_hazard_avoid_rate", "compositional_rule_acc", "synonym_alignment_hit1"):
        if not math.isfinite(float(g4_res["ppmi_1nn_baseline"][m]["mean"])):
            all_finite = False
    check("Gate 4 zero BGE/transformers, ppmi_1nn_baseline, unaligned_act_proj(N_ACT), smoke finite",
          not (g4_imps & g4_banned)
          and "ppmi_1nn_baseline" in g4_res
          and "unaligned_act_proj = rng.normal(size=(N_ACT," in g4_src
          and "% 4" not in g4_src
          and all_finite,
          {"ppmi_hit1": g4_res["ppmi_1nn_hit1"], "finite": all_finite})


def main() -> int:
    test_hotpath_whitelist_and_hygiene()
    test_gate0_experiments_real()
    test_gate1_pure_brain()
    test_gate1b_raw_port()
    test_kernel_math()
    test_gate2_to_4_sandboxes()
    print(f"\n═══ v369 合计：{len(PASS)} passed, {len(FAIL)} failed ═══")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
