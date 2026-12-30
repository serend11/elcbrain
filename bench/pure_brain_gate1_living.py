#!/usr/bin/env python3
"""Gate 1A v2 isolated pure-brain benchmark + 活体 e_t 臂复现（纯 NumPy + stdlib；ORT 可选）。

相对 `pure_brain_gate1.py` 只做**新增**，原文件一个字节未动：
  - 新增 `pure_onnx_w_living_et` 臂（Kernel ① 严格因果 Modern Hopfield 残差记忆）
  - 新增 `dynamics_living_et` 动力学口径（含 tie_equiv_ratio 均值/中位数）
  - 新增 `--with-ruleflip`（复用 `bench/dev_bench/experiments_real.exp1_implicit_ruleflip`）
用于复现 `results_gate1a_v78_ep3_10s_20261221.json` 里那批**生成脚本已丢失**的指标。

Zero mind_loop/action_circuit/voice/life/episodic_hopfield/kernel_homeo/embed/
onnx_embed/plan() deps and zero ca_b@r.w bypass (distinct-only swap + RLS-MC V).
"""
from __future__ import annotations
import argparse, importlib, json, math, random, sys, time, zlib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path: sys.path.insert(0, _p)
from mk import trace_adapter as TA  # noqa: E402
from mk.worlds import REGISTRY  # noqa: E402
ARMS = ("random", "copy_noop", "rand_proj_bandit", "plain_mlp_w", "pure_onnx_w")
LIVING_ARM = "pure_onnx_w_living_et"
DEFAULT_WORLDS = ("dungeon", "sokoban", "auction", "farm", "gomoku")
HOLDOUT_WORLDS = ("relay", "ledger")


class _MemKV:
    def __init__(self) -> None: self._d: dict[str, str] = {}
    def kv_get(self, key: str, default=None): return self._d.get(key, default)
    def kv_set(self, key: str, val) -> None: self._d[key] = "" if val is None else str(val)
    def _journal(self, *args, **kwargs) -> None: return None

def _init_world(k: _MemKV, wmod, world: str, seed: int):
    random.seed(seed)
    k.kv_set("s.record", "0"); k.kv_set(f"{world}.seed", str(seed)); k.kv_set(f"{world}.seed_n", "0")
    st = wmod._new_state(k); wmod._save(k, st); return st

def _reward(res: dict | None, sparse: bool = False) -> float:
    if not isinstance(res, dict): return 0.0
    if sparse: return (1.0 if res.get("won") else 0.0) if res.get("run_done") else 0.0
    if res.get("delta") is not None: return float(res["delta"])
    return (1.0 if res.get("won") else 0.0) if res.get("run_done") else 0.0

def _l2(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)).astype(np.float32)
def _pool_x(enc: dict) -> np.ndarray:
    X, m = np.asarray(enc["X"], np.float32)[0], np.asarray(enc["mask"], np.float32)[0]
    return ((X * m[:, None]).sum(axis=0) / max(1.0, float(m.sum()))).astype(np.float32)
def _argmax_tie(scores: np.ndarray, py_rng: random.Random) -> int:
    mx = float(np.max(scores))
    ties = [i for i, v in enumerate(scores) if abs(float(v) - mx) <= 1e-7]
    return py_rng.choice(ties) if len(ties) > 1 else ties[0]


class _OnnxV4:
    def __init__(self, model_dir: Path) -> None:
        self.ok, self.reason, self.enc_sess, self.w_sess, self.action_cont_v2 = False, "onnx_files_missing", None, None, False
        ep, wp, mp = model_dir / "enc_v4.onnx", model_dir / "w_pred_v4.onnx", model_dir / "enc_v4.manifest.json"
        if mp.exists():
            try: self.action_cont_v2 = bool(json.loads(mp.read_text(encoding="utf-8")).get("action_cont_v2", False))
            except Exception: self.action_cont_v2 = False  # noqa: BLE001
        self.reset()
        if not (ep.exists() and wp.exists()): return
        try:
            import onnxruntime as ort
            so = ort.SessionOptions(); so.intra_op_num_threads = so.inter_op_num_threads = 1
            self.enc_sess = ort.InferenceSession(str(ep), so, ["CPUExecutionProvider"])
            self.w_sess = ort.InferenceSession(str(wp), so, ["CPUExecutionProvider"])
            self.ok, self.reason = True, "ok"
        except Exception as exc: self.reason = f"ort_error:{type(exc).__name__}"  # noqa: BLE001

    def reset(self) -> None: self._s_hat = np.zeros((1, 16, 64), np.float32)
    def encode(self, enc: dict, update_shat: bool = True) -> tuple[np.ndarray, np.ndarray]:
        X, M = np.asarray(enc["X"], np.float32), np.asarray(enc["mask"], np.float32)
        b = X.shape[0]; sh = self._s_hat if self._s_hat.shape[0] == b else np.zeros((b, 16, 64), np.float32)
        S, z = self.enc_sess.run(["S", "z"], {"X": X, "mask": M, "Delta_O": np.asarray(enc.get("Delta_O", np.ones_like(M)), np.float32), "S_hat": sh, "b4_field": np.zeros((b, 3), np.float32)})
        S, z = np.asarray(S, np.float32), np.asarray(z, np.float32)
        if update_shat and b == 1: self._s_hat = S.copy()
        return S, z
    def predict(self, S: np.ndarray, z: np.ndarray, ca: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dS, dz = self.w_sess.run(["dS", "dz"], {"S": S, "z": z, "c_a": ca})
        return np.asarray(dS, np.float32), np.asarray(dz, np.float32)


class _RLSMCHead:
    def __init__(self, dim: int, reg: float = 2.0, gamma: float = 0.92) -> None:
        self.dim, self.gamma = dim, gamma
        self.A = np.eye(dim + 1, dtype=np.float64) * float(reg)
        self.b = np.zeros((dim + 1,), dtype=np.float64); self.w = np.zeros((dim + 1,), dtype=np.float64)

    def score_batch(self, Z: np.ndarray) -> np.ndarray:
        return (np.asarray(Z, np.float64) @ self.w[:-1] + self.w[-1]).astype(np.float64)

    def finish_episode(self, traj: list[tuple[np.ndarray, float]]) -> None:
        if not traj: return
        G = 0.0
        for z_after, r in reversed(traj):
            G = float(r) + self.gamma * G
            x = np.empty((self.dim + 1,), dtype=np.float64); x[:-1], x[-1] = z_after, 1.0
            self.A += np.outer(x, x); self.b += G * x
        try: self.w = np.linalg.solve(self.A, self.b)
        except np.linalg.LinAlgError: self.w = np.linalg.lstsq(self.A, self.b, rcond=None)[0]


class _LivingHopfieldEt:
    """Kernel ① 严格因果 Modern Continuous Hopfield 残差记忆 e_t（零世界 ID、零离线奖励头）。

    移植自 `bench/gate1b_raw_open_domain.py::_LivingHopfieldEt`，算法逐行一致，
    只把维度参数化以适配 v4 的 z=128 / c_a=64。
    """

    def __init__(self, cap: int = 256, beta_z: float = 12.0, beta_a: float = 14.0, dim: int = 128) -> None:
        self.cap, self.beta_z, self.beta_a, self.dim = cap, beta_z, beta_a, int(dim)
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
        if not self.kz: return out
        KZ, KA, V = np.stack(self.kz, 0), np.stack(self.ka, 0), np.stack(self.v_res, 0)
        sz = KZ @ self._unit(z)
        for i in range(k):
            au = self._unit(ca_b[i])
            if float(np.linalg.norm(au)) < 1e-5:
                if aids[i] in self.aid_mu: out[i] = self.aid_mu[aids[i]]
                continue
            logits = self.beta_z * sz + self.beta_a * (KA @ au)
            mx = float(np.max(logits))
            if mx < 4.0:
                if aids[i] in self.aid_mu: out[i] = self.aid_mu[aids[i]]
                continue
            w = np.exp(logits - mx); ws = float(np.sum(w))
            if ws > 1e-8: out[i] = (w @ V) / ws
        return out

    def update(self, z: np.ndarray, ca: np.ndarray, aid: str, err: np.ndarray) -> None:
        self.kz.append(self._unit(z)); self.ka.append(self._unit(ca)); self.v_res.append(err.astype(np.float32).copy())
        if len(self.kz) > self.cap: self.kz.pop(0); self.ka.pop(0); self.v_res.pop(0)
        n = self.aid_n.get(aid, 0) + 1; self.aid_n[aid] = n
        if aid not in self.aid_mu: self.aid_mu[aid] = err.astype(np.float32).copy()
        else:
            a = max(0.25, 1.0 / n)
            self.aid_mu[aid] = ((1.0 - a) * self.aid_mu[aid] + a * err).astype(np.float32)


class _ArmAgent:
    def __init__(self, arm: str, seed: int, onnx: _OnnxV4 | None = None, depth: int = 1) -> None:
        self.arm, self.depth, self.onnx, self.last_aid = arm, depth, onnx, None
        self.include_cont = bool(onnx is not None and onnx.action_cont_v2); self.traj: list[tuple[np.ndarray, float]] = []
        rng = np.random.default_rng(seed * 997 + 17)
        if arm == "rand_proj_bandit":
            self.Px = (rng.standard_normal((32, 32)) / math.sqrt(32)).astype(np.float32)
            self.Pa = (rng.standard_normal((64, 32)) / math.sqrt(64)).astype(np.float32); self.v = _RLSMCHead(64)
        elif arm == "plain_mlp_w":
            self.Pz = (rng.standard_normal((32, 32)) / math.sqrt(32)).astype(np.float32)
            self.W1 = (rng.standard_normal((96, 48)) * 0.15).astype(np.float32); self.b1 = np.zeros((48,), np.float32)
            self.W2 = (rng.standard_normal((48, 32)) * 0.15).astype(np.float32); self.v = _RLSMCHead(32)
        elif arm in ("pure_onnx_w", "oracle_dz", LIVING_ARM):
            self.v = _RLSMCHead(128)
            if arm == LIVING_ARM: self.hop = _LivingHopfieldEt(dim=128)

    def _mlp_dz(self, z: np.ndarray, ca: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.tanh(np.concatenate([np.broadcast_to(z, (ca.shape[0], z.shape[-1])), ca], axis=-1) @ self.W1 + self.b1)
        return h, (h @ self.W2).astype(np.float32)

    def _encode_cands(self, st, world, sem_fn, affs, aids, t: int):
        enc0 = TA.encode(st, aids[0], world=world, sem=(sem_fn(aids[0]) if callable(sem_fn) else None), affordances=affs, step=t, include_cont=self.include_cont)
        if "X" not in enc0: return None, None
        cas = [np.asarray(enc0["c_a"], np.float32).reshape(-1)] + [
            np.asarray(TA.encode(st, aid, world=world, sem=(sem_fn(aid) if callable(sem_fn) else None), affordances=affs, step=t, tokens_advance=False, include_cont=self.include_cont)["c_a"], np.float32).reshape(-1) for aid in aids[1:]]
        return enc0, np.stack(cas, axis=0)

    def select(self, st, world, sem_fn, affs, aids: list[str], t: int, py_rng: random.Random, *, game_idx: int = 0, k_state: _MemKV | None = None, wmod=None):
        if self.arm == "random": return py_rng.choice(aids), None
        if self.arm == "copy_noop": self.last_aid = self.last_aid if self.last_aid in aids else aids[0]; return self.last_aid, None
        enc0, ca_b = self._encode_cands(st, world, sem_fn, affs, aids, t)
        if enc0 is None: return py_rng.choice(aids), None
        k, explore = len(aids), (game_idx < 3) or (py_rng.random() < max(0.08, 0.50 * (0.90 ** game_idx)))
        if self.arm == "rand_proj_bandit":
            fb = _l2(np.concatenate([np.tanh(np.broadcast_to(_pool_x(enc0), (k, 32)) @ self.Px), np.tanh(ca_b @ self.Pa)], axis=-1))
            idx = py_rng.randrange(k) if explore else _argmax_tie(self.v.score_batch(fb), py_rng); return aids[idx], (fb[idx],)
        if self.arm == "plain_mlp_w":
            z = _l2(np.tanh(_pool_x(enc0) @ self.Pz))
            idx = py_rng.randrange(k) if explore else _argmax_tie(self.v.score_batch(_l2(z[None, :] + self._mlp_dz(z, ca_b)[1])), py_rng); return aids[idx], (z, ca_b[idx])
        if self.arm == "pure_onnx_w" and self.onnx is not None and self.onnx.ok:
            S, z = self.onnx.encode(enc0, update_shat=True)
            idx = py_rng.randrange(k) if explore else _argmax_tie(self.v.score_batch(_l2(np.repeat(z, k, 0) + self.onnx.predict(np.repeat(S, k, 0), np.repeat(z, k, 0), ca_b)[1])), py_rng)
            return aids[idx], (z[0], ca_b[idx])
        if self.arm == LIVING_ARM and self.onnx is not None and self.onnx.ok:
            # W 预测 + Kernel ① 在线 e_t 残差修正（严格因果：只用 t 之前观察到的残差）
            S, z = self.onnx.encode(enc0, update_shat=True)
            dz_w = self.onnx.predict(np.repeat(S, k, 0), np.repeat(z, k, 0), ca_b)[1]
            dz_corr = self.hop.predict_corr(z[0], ca_b, aids)
            idx = py_rng.randrange(k) if explore else _argmax_tie(self.v.score_batch(_l2(np.repeat(z, k, 0) + dz_w + dz_corr)), py_rng)
            return aids[idx], (z[0], ca_b[idx], dz_w[idx], aids[idx])
        if self.arm == "oracle_dz" and self.onnx is not None and self.onnx.ok and k_state is not None and wmod is not None:
            if explore: idx = py_rng.randrange(k)
            else:
                zs = []
                for ac in aids:
                    kc = _MemKV(); kc._d = dict(k_state._d)
                    try: wmod.apply(kc, ac)
                    except Exception: pass  # noqa: BLE001
                    sc2, ac2 = wmod._load(kc), (wmod.affordances(kc) or [])
                    ec = TA.encode(sc2, str(ac2[0]["id"]), world=world, sem=(sem_fn(str(ac2[0]["id"])) if callable(sem_fn) else None), affordances=ac2, step=t + 1, tokens_advance=False, include_cont=self.include_cont) if (sc2 and ac2) else {}
                    zs.append(_l2(self.onnx.encode(ec, update_shat=False)[1][0]) if "X" in ec else np.zeros(128, np.float32))
                idx = _argmax_tie(self.v.score_batch(np.stack(zs, axis=0)), py_rng)
            return aids[idx], (None, ca_b[idx])
        return py_rng.choice(aids), None

    def observe(self, ctx, r: float, st2, world, sem_fn, affs2, t: int, done: bool) -> None:
        if ctx is None: return
        if self.arm == "rand_proj_bandit": self.traj.append((ctx[0], r)); return
        z_next, has_next = np.zeros(32 if self.arm == "plain_mlp_w" else 128, np.float32), False
        if isinstance(st2, dict) and st2 and affs2:
            aid2 = str(affs2[0]["id"])
            enc2 = TA.encode(st2, aid2, world=world, sem=(sem_fn(aid2) if callable(sem_fn) else None), affordances=affs2, step=t + 1, tokens_advance=False, include_cont=self.include_cont)
            if "X" in enc2:
                if self.arm == "plain_mlp_w": z_next, has_next = _l2(np.tanh(_pool_x(enc2) @ self.Pz)), True
                elif self.arm in ("pure_onnx_w", "oracle_dz", LIVING_ARM) and self.onnx is not None and self.onnx.ok: z_next, has_next = _l2(self.onnx.encode(enc2, update_shat=False)[1][0]), True
        self.traj.append((z_next, r))
        if self.arm == LIVING_ARM and has_next:
            # 严格因果：用「W 预测」与「真实 z_next」之差作为残差 e_t 写入活体记忆
            z, ca, dz_w, aid_taken = ctx
            self.hop.update(z, ca, str(aid_taken), np.clip(z_next - z - dz_w, -2.0, 2.0))
        if self.arm == "plain_mlp_w" and has_next:
            z, ca = ctx; h, dz = self._mlp_dz(z, ca[None, :]); err = np.clip((z_next - z) - dz[0], -2.0, 2.0)
            dh = (err @ self.W2.T) * (1.0 - h[0] * h[0])
            self.W2 += 0.05 * np.outer(h[0], err); self.W1 += 0.02 * np.outer(np.concatenate([z, ca]), dh); self.b1 += 0.02 * dh

    def end_episode(self) -> None:
        if hasattr(self, "v") and self.traj: self.v.finish_episode(self.traj)
        self.traj.clear()


def _eval_dynamics(world: str, wmod, sem_fn, onnx: _OnnxV4, games: int = 5, steps: int = 25, use_living: bool = False) -> dict:
    if not onnx.ok: return {"available": False, "reason": onnx.reason}
    wins = total = n_ties = 0; cos_raw, dz_l, dt_l, sp_ratios, tie_ratios = [], [], [], [], []
    hop = _LivingHopfieldEt(dim=128) if use_living else None
    for g in range(games):
        k = _MemKV(); _init_world(k, wmod, world, 3000 + g * 31); rng = random.Random(3000 + g * 31); TA.v4_reset_tokens(); onnx.reset()
        for t in range(steps):
            st, affs = wmod._load(k), (wmod.affordances(k) or []); aids = [str(a["id"]) for a in affs if a.get("id")]
            if len(aids) < 2: break
            cands = rng.sample(aids, 12) if len(aids) > 12 else aids; i_true = rng.randrange(len(cands)); aid = cands[i_true]
            enc0 = TA.encode(st, cands[0], world=world, sem=(sem_fn(cands[0]) if callable(sem_fn) else None), affordances=affs, step=t, include_cont=onnx.action_cont_v2)
            if "X" not in enc0: break
            cas = [np.asarray(enc0["c_a"], np.float32).reshape(-1)] + [
                np.asarray(TA.encode(st, a, world=world, sem=(sem_fn(a) if callable(sem_fn) else None), affordances=affs, step=t, tokens_advance=False, include_cont=onnx.action_cont_v2)["c_a"], np.float32).reshape(-1) for a in cands[1:]]
            S, z = onnx.encode(enc0, update_shat=True); _, dz_b = onnx.predict(np.repeat(S, len(cands), 0), np.repeat(z, len(cands), 0), np.stack(cas, 0))
            if hop is not None: dz_b = dz_b + hop.predict_corr(z[0], np.stack(cas, 0), cands)
            snap_d, snap_r = dict(k._d), random.getstate()
            res = wmod.apply(k, aid); done = bool(isinstance(res, dict) and res.get("run_done")); st2, affs2 = wmod._load(k), (wmod.affordances(k) or [])
            if st2 and affs2:
                a2 = str(affs2[0]["id"])
                ec2 = TA.encode(st2, a2, world=world, sem=(sem_fn(a2) if callable(sem_fn) else None), affordances=affs2, step=t + 1, tokens_advance=False, include_cont=onnx.action_cont_v2)
                if "X" in ec2:
                    _, z2 = onnx.encode(ec2, update_shat=False); true_dz = z2[0] - z[0]; dz_p = dz_b[i_true]
                    if hop is not None: hop.update(z[0], cas[i_true], aid, np.clip(true_dz - dz_p, -2.0, 2.0))
                    ndp, ndt = float(np.linalg.norm(dz_p)), float(np.linalg.norm(true_dz))
                    if ndt > 1e-4:
                        errs = np.linalg.norm(dz_b - true_dz[None, :], axis=1)
                        end_r = random.getstate()
                        for j, ac in enumerate(cands):
                            if j == i_true: continue
                            kc = _MemKV(); kc._d = dict(snap_d); random.setstate(snap_r)
                            try: wmod.apply(kc, ac)
                            except Exception: pass  # noqa: BLE001
                            sc2, ac2 = wmod._load(kc), (wmod.affordances(kc) or [])
                            ec_j = TA.encode(sc2, str(ac2[0]["id"]), world=world, sem=(sem_fn(str(ac2[0]["id"])) if callable(sem_fn) else None), affordances=ac2, step=t + 1, tokens_advance=False, include_cont=onnx.action_cont_v2) if (sc2 and ac2) else {}
                            z2_j = onnx.encode(ec_j, update_shat=False)[1][0] if "X" in ec_j else None
                            if z2_j is not None and float(np.linalg.norm(z2[0] - z2_j)) <= 1e-4:
                                n_ties += 1; tie_ratios.append(float(np.linalg.norm(dz_p - dz_b[j]) / (ndp + 1e-8)))
                            else:
                                wins += int(errs[i_true] < errs[j]); total += 1
                        random.setstate(end_r)
                        cos_raw.append(float(np.dot(dz_p, true_dz) / (ndp * ndt + 1e-8))); dz_l.append(dz_p); dt_l.append(true_dz)
                        sp_ratios.append(float(np.linalg.norm(dz_b - dz_b.mean(0, keepdims=True), axis=1).mean()) / max(float(np.linalg.norm(dz_b, axis=1).mean()), 1e-8))
            if done: break
    cos_ctr = 0.0
    if len(dz_l) >= 2:
        DZ, DT = np.asarray(dz_l), np.asarray(dt_l); dc, tc = DZ - DZ.mean(0, keepdims=True), DT - DT.mean(0, keepdims=True)
        cos_ctr = float(np.mean(np.sum(dc * tc, 1) / (np.linalg.norm(dc, axis=1) * np.linalg.norm(tc, axis=1) + 1e-8)))
    nr = float(np.mean(np.linalg.norm(dz_l, axis=1)) / max(float(np.mean(np.linalg.norm(dt_l, axis=1))), 1e-8)) if dz_l else 0.0
    return {"available": True, "same_state_swap_acc": round(wins / max(1, total), 4), "n_pairs": total, "n_ties": n_ties, "tie_equiv_ratio": round(float(np.mean(tie_ratios)) if tie_ratios else 0.0, 4), "cos_raw": round(float(np.mean(cos_raw)) if cos_raw else 0.0, 4), "cos_centered": round(cos_ctr, 4), "norm_ratio": round(nr, 4), "dz_spread_ratio": round(float(np.mean(sp_ratios)) if sp_ratios else 0.0, 4)}

def _boot_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0: return (0.0, 0.0)
    means = a[np.random.default_rng(seed).integers(0, a.size, size=(n_boot, a.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def _wilcoxon_p(x: np.ndarray, y: np.ndarray) -> float:
    d = np.asarray(x, np.float64) - np.asarray(y, np.float64); d = d[np.abs(d) > 1e-12]; n = int(d.size)
    if n == 0: return 1.0
    absd = np.abs(d); _, inv, cnt = np.unique(absd, return_inverse=True, return_counts=True)
    rk = np.empty(n, dtype=np.float64); rk[np.argsort(absd)] = np.arange(1, n + 1, dtype=np.float64)
    sums = np.zeros(len(cnt), dtype=np.float64); np.add.at(sums, inv, rk); ranks = (sums / cnt)[inv]; w_pos = float(ranks[d > 0].sum())
    if n <= 12:
        dp, obs2 = {0: 1}, int(round(2.0 * w_pos))
        for rv in (int(round(2.0 * v)) for v in ranks):
            ndp = dict(dp)
            for s, c in dp.items(): ndp[s + rv] = ndp.get(s + rv, 0) + c
            dp = ndp
        tot = float(sum(dp.values()))
        return float(min(1.0, 2.0 * min(sum(c for s, c in dp.items() if s <= obs2), sum(c for s, c in dp.items() if s >= obs2)) / tot))
    var_w = max(1e-12, n * (n + 1) * (2 * n + 1) / 24.0 - float(np.sum(cnt * (cnt * cnt - 1.0))) / 48.0)
    return float(min(1.0, math.erfc(max(0.0, (abs(w_pos - n * (n + 1) / 4.0) - 0.5) / math.sqrt(var_w)) / math.sqrt(2.0))))

def _eval_world(world: str, args, onnx: _OnnxV4) -> dict:
    wmod = importlib.import_module(f"mk.worlds.{REGISTRY[world]}"); sem_fn = getattr(wmod, "semantics", None)
    run_arms = ARMS + (("oracle_dz",) if args.with_oracle else ()) + ((LIVING_ARM,) if not args.no_living else ())
    arm_scores: dict[str, list[float]] = {a: [] for a in run_arms}
    for s in range(args.seeds):
        seed_base = 1000 + s * 1000
        for arm in run_arms:
            if arm in ("pure_onnx_w", "oracle_dz", LIVING_ARM) and not onnx.ok: continue
            agent, g_rets = _ArmAgent(arm, seed_base, onnx=onnx), []
            for g in range(args.games):
                k, gseed = _MemKV(), seed_base + g * 97; _init_world(k, wmod, world, gseed)
                py_rng, ep_ret = random.Random(gseed * 13 + 7), 0.0; TA.v4_reset_tokens()
                if onnx.ok: onnx.reset()
                for t in range(args.max_steps):
                    st, affs = wmod._load(k), (wmod.affordances(k) or []); aids = [str(a["id"]) for a in affs if a.get("id")]
                    if not aids: break
                    cands = py_rng.sample(aids, 12) if len(aids) > 12 else aids
                    aid, ctx = agent.select(st, world, sem_fn, affs, cands, t, py_rng, game_idx=g, k_state=k, wmod=wmod)
                    try: res = wmod.apply(k, aid)
                    except Exception: break  # noqa: BLE001
                    r, done = _reward(res, sparse=args.sparse), bool(isinstance(res, dict) and res.get("run_done")); ep_ret += r
                    if arm not in ("random", "copy_noop"): agent.observe(ctx, r, wmod._load(k), world, sem_fn, wmod.affordances(k) or [], t, done)
                    if done: break
                agent.end_episode(); g_rets.append(ep_ret)
            arm_scores[arm].append(float(np.mean(g_rets[args.games // 2:] if args.games >= 6 else g_rets)))
    summary = {}
    for arm, vals in arm_scores.items():
        if not vals: summary[arm] = {"available": False, "reason": onnx.reason}; continue
        arr = np.asarray(vals, dtype=np.float64); lo, hi = _boot_ci(arr, 2000, zlib.crc32(f"{world}:{arm}".encode("utf-8")) & 0xFFFFFFFF)
        summary[arm] = {"available": True, "mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 4), "ci95": [round(lo, 4), round(hi, 4)], "seed_means": [round(v, 4) for v in vals]}
    tests = {f"{src}_vs_{ref}_p": round(_wilcoxon_p(arm_scores[src], arm_scores[ref]), 5) for src in ("pure_onnx_w", "plain_mlp_w", "oracle_dz", LIVING_ARM) if arm_scores.get(src) for ref in ("random", "copy_noop")}
    dyn_live = _eval_dynamics(world, wmod, sem_fn, onnx, use_living=True) if (not args.no_living and onnx.ok) else {"available": False, "reason": "disabled"}
    return {"dynamics": _eval_dynamics(world, wmod, sem_fn, onnx), "dynamics_living_et": dyn_live, "arms": summary, "wilcoxon_p": tests}

def _eval_ruleflip(seeds: int = 12, n_ticks: int = 150, model_dir: Path | None = None) -> dict:
    """复现 Gate 0(b) 的 `exp1_implicit_ruleflip`：z_auc 相对零参 chamfer 的净增。

    `exp1_implicit_ruleflip` 内部自建 `wv.ViewBoard()`，只读 `trace_runtime.V4_DIR`。
    这里在**内存里**把该模块常量指向 `--model-dir`（不落盘、不改文件），
    让 ViewBoard 加载我们指定的 bundle 而不是默认 `models/`。
    """
    try:
        from dev_bench.experiments_real import exp1_implicit_ruleflip
    except ImportError:
        import sys as _s
        _s.path.insert(0, str(ROOT / "bench"))
        from dev_bench.experiments_real import exp1_implicit_ruleflip
    from mk import trace_runtime as _tr
    _saved = _tr.V4_DIR
    if model_dir is not None:
        _tr.V4_DIR = Path(model_dir)
    try:
        zs, chs = [], []
        for sd in range(int(seeds)):
            try:
                r = exp1_implicit_ruleflip(n_ticks=n_ticks, seed=sd)
            except Exception as exc:                         # noqa: BLE001
                return {"available": False, "reason": f"{type(exc).__name__}:{exc}"}
            if r.get("z_auc") is None:
                return {"available": False, "reason": "z_auc_none"}
            zs.append(float(r["z_auc"])); chs.append(float(r["trivial_chamfer_auc"]))
    finally:
        _tr.V4_DIR = _saved
    z_m, c_m = float(np.mean(zs)), float(np.mean(chs))
    return {"available": True, "seeds": int(seeds), "n_ticks": int(n_ticks),
            "z_auc_mean": round(z_m, 4), "trivial_chamfer_auc": round(c_m, 4),
            "net_z_auc": round(z_m - c_m, 4), "pass": bool((z_m - c_m) >= 0.25),
            "z_auc_all": [round(v, 4) for v in zs], "chamfer_all": [round(v, 4) for v in chs]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default=",".join(DEFAULT_WORLDS)); ap.add_argument("--sparse", action="store_true")
    ap.add_argument("--blind-holdout", action="store_true"); ap.add_argument("--with-oracle", action="store_true")
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=40); ap.add_argument("--out", default="")
    ap.add_argument("--model-dir", default="models", help="ONNX 目录（相对仓库根或绝对路径）")
    ap.add_argument("--no-living", action="store_true", help="关闭活体 e_t 臂与 dynamics_living_et")
    ap.add_argument("--with-ruleflip", action="store_true", help="补跑 exp1_implicit_ruleflip（复现 1A 的 ruleflip_12s）")
    ap.add_argument("--ruleflip-seeds", type=int, default=12)
    args = ap.parse_args(); worlds = [w.strip() for w in args.worlds.split(",") if w.strip()]
    if args.blind_holdout: worlds += [w for w in HOLDOUT_WORLDS if w in REGISTRY and w not in worlds]
    md = Path(args.model_dir); onnx, t0 = _OnnxV4(md if md.is_absolute() else ROOT / md), time.time()
    out = {"version": "v2_rls_mc_afterstate+living_et", "sparse": bool(args.sparse), "with_oracle": bool(args.with_oracle), "action_cont_v2": onnx.action_cont_v2, "seeds": args.seeds, "games": args.games, "max_steps": args.max_steps, "model_dir": str(args.model_dir), "onnx_available": onnx.ok, "onnx_reason": onnx.reason, "worlds": {}}
    for w in worlds:
        if w not in REGISTRY: continue
        out["worlds"][w] = _eval_world(w, args, onnx); dyn = out["worlds"][w]["dynamics"]
        row = " ".join(f"{a}={out['worlds'][w]['arms'][a]['mean']:+.3f}" for a in out["worlds"][w]["arms"] if out["worlds"][w]["arms"][a].get("available"))
        dstr = f"swap={dyn['same_state_swap_acc']:.3f} spr={dyn['dz_spread_ratio']:.3f}" if dyn.get("available") else "dyn=NA"
        dl = out["worlds"][w].get("dynamics_living_et", {})
        lstr = f" swap_live={dl['same_state_swap_acc']:.3f} tie_live={dl.get('tie_equiv_ratio', 0):.3f}" if dl.get("available") else ""
        print(f"[{w:10s}] {dstr}{lstr} | {row}", flush=True)
    if args.with_ruleflip:
        out["ruleflip"] = _eval_ruleflip(args.ruleflip_seeds, model_dir=(md if md.is_absolute() else ROOT / md))
        rf = out["ruleflip"]
        print(f"[ruleflip] z_auc={rf.get('z_auc_mean')} net={rf.get('net_z_auc')} pass={rf.get('pass')}", flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 2)
    if args.out: Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8"); print(f"saved -> {args.out}", flush=True)
    return 0

if __name__ == "__main__": raise SystemExit(main())
