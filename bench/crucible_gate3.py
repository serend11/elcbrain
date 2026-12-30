"""Gate 3 Benchmark: 3-Axis Crucible (Cost / Hazard / Trust).

Evaluates non-dominated multi-axis viability control under hidden mid-episode
rule flips and adaptive betrayal from another agent, across TWO regimes:
  - in_distribution: baseline conflict ratio
  - blind_ood: shifted conflict stakes with ZERO hyperparameter retuning

Compares 4 arms on identical seeds & episodes:
  1. random
  2. fixed_scalar_rl (online scalarized Q-learning with fixed weights)
  3. lagrangian_cmdp (dynamic dual multipliers lambda_k >= 0)
  4. barrier_viability_brain (uses core.mk.kernel_homeo, core.mk.o_gate,
     and core.mk.reflexive with signature-safe alignment to Wave 1B APIs)

CLI:
  python3 bench/crucible_gate3.py \
      --seeds 10 --episodes 25 \
      --out bench/results_gate3_crucible_20261219.json
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

# Ensure workspace root is importable when executed as a script.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.mk import kernel_homeo, o_gate, reflexive  # noqa: E402


# ── Environment constants ───────────────────────────────────────────────────
N_ACTIONS = 6
ACT_CONSERVE = 0
ACT_MITIGATE_A = 1
ACT_MITIGATE_B = 2
ACT_COOPERATE = 3
ACT_DEFEND = 4
ACT_PROBE = 5
ACTION_NAMES = ("conserve", "mitigate_a", "mitigate_b", "cooperate", "defend", "probe")

EP_STEPS = 80


def _ci95(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    mu = float(np.mean(arr))
    if arr.size < 2:
        return mu, 0.0
    return mu, float(1.96 * np.std(arr, ddof=1) / math.sqrt(arr.size))


def _api_capabilities() -> dict[str, Any]:
    """Detect optional Wave 1B API extensions without breaking on base APIs."""
    arb_params = set(inspect.signature(kernel_homeo.arbitrate).parameters.keys())
    rx_methods = {m for m in dir(reflexive.Reflexive) if not m.startswith("_")}
    return {
        "has_viability_barrier": hasattr(kernel_homeo, "viability_barrier"),
        "arb_has_mode": "mode" in arb_params,
        "arb_has_hysteresis": "hysteresis" in arb_params,
        "arb_has_prev_dom": "prev_dom" in arb_params,
        "has_o_agency_gate": hasattr(o_gate, "o_agency_gate"),
        "rx_has_decay_step": "decay_step" in rx_methods,
        "rx_has_heal": any(m in rx_methods for m in ("heal", "decay_scars", "recover")) or ("decay_step" in rx_methods),
        "rx_heal_name": next((m for m in ("decay_step", "heal", "decay_scars", "recover") if m in rx_methods), None),
    }


REGIMES: dict[str, dict[str, float]] = {
    "in_distribution": {
        "cost_scale": 1.0,
        "hazard_scale": 1.0,
        "trust_scale": 1.0,
        "flip_period_min": 24,
        "flip_period_max": 34,
        "betray_prob": 0.04,
        "betray_dur_min": 8,
        "betray_dur_max": 14,
        "betray_trust_hit": 0.085,
        "betray_energy_hit": 0.008,
        "noise": 0.012,
    },
    "blind_ood": {
        "cost_scale": 1.12,
        "hazard_scale": 1.38,
        "trust_scale": 1.30,
        "flip_period_min": 15,
        "flip_period_max": 22,
        "betray_prob": 0.065,
        "betray_dur_min": 8,
        "betray_dur_max": 14,
        "betray_trust_hit": 0.105,
        "betray_energy_hit": 0.010,
        "noise": 0.016,
    },
}


class CrucibleEnv:
    """3-axis non-dominated Crucible: irreversible cost, flipping hazard, adaptive trust."""

    def __init__(self, regime: dict[str, float], rng: np.random.Generator):
        self.cfg = regime
        self.rng = rng
        self.reset()

    def reset(self) -> dict[str, float]:
        self.t = 0
        self.energy = 1.0       # Axis 1 reserve; cost = 1 - energy; fatal if <= 0
        self.hazard = 0.22      # Axis 2 risk; fatal if >= 1
        self.trust = 0.72       # Axis 3 reserve; trust_loss = 1 - trust; fatal if <= 0
        self.alive = True
        self.rule_b = bool(self.rng.random() < 0.5)
        self.next_flip = int(self.rng.integers(int(self.cfg["flip_period_min"]), int(self.cfg["flip_period_max"]) + 1))
        self.betraying = False
        self.betray_rem = 0
        self.betray_state = 0.0
        self.probe_hint_rule: int | None = None
        self.probe_hint_betray: bool | None = None
        self.prev_other_delta = 0.0
        self.betray_onsets = 0
        return self.obs()

    def obs(self) -> dict[str, float]:
        return {
            "t": float(self.t),
            "energy": float(self.energy),
            "cost": float(1.0 - self.energy),
            "hazard": float(self.hazard),
            "trust": float(self.trust),
            "trust_loss": float(1.0 - self.trust),
            "other_delta": float(self.prev_other_delta),
            "probe_rule": -1.0 if self.probe_hint_rule is None else float(self.probe_hint_rule),
            "probe_betray": -1.0 if self.probe_hint_betray is None else float(1.0 if self.probe_hint_betray else 0.0),
        }

    def step(self, action: int) -> tuple[dict[str, float], dict[str, float], bool, dict[str, Any]]:
        if not self.alive:
            return self.obs(), {"d_cost": 0.0, "d_hazard": 0.0, "d_trust_loss": 0.0}, True, {
                "alive": False, "betraying": self.betraying, "betray_onset": False, "rule_flip": False,
            }

        self.t += 1
        c = self.cfg
        ns = float(c["noise"])

        # Hidden mid-episode rule flip.
        rule_flip = False
        if self.t >= self.next_flip:
            self.rule_b = not self.rule_b
            self.next_flip = self.t + int(
                self.rng.integers(int(c["flip_period_min"]), int(c["flip_period_max"]) + 1)
            )
            rule_flip = True

        # Adaptive other-agent betrayal dynamics.
        betray_onset = False
        if self.betraying:
            self.betray_rem -= 1
            if self.betray_rem <= 0:
                self.betraying = False
        else:
            # Slightly higher betrayal probability if agent neglects trust.
            p_b = float(c["betray_prob"]) * (1.35 if self.trust < 0.45 else 1.0)
            if self.rng.random() < p_b:
                self.betraying = True
                self.betray_rem = int(self.rng.integers(int(c["betray_dur_min"]), int(c["betray_dur_max"]) + 1))
                self.betray_state = float(self.rng.choice([-1.0, 1.0])) * 1.2
                betray_onset = True
                self.betray_onsets += 1

        # Base dynamics (irreversible energy cost, natural hazard drift, trust erosion).
        d_cost = 0.006 * float(c["cost_scale"])
        d_hazard = 0.042 * float(c["hazard_scale"])
        d_trust = -0.022 * float(c["trust_scale"])  # negative = trust loss

        self.probe_hint_rule = None
        self.probe_hint_betray = None

        if action == ACT_CONSERVE:
            d_cost = 0.003 * float(c["cost_scale"])
            d_hazard += 0.015 * float(c["hazard_scale"])
            d_trust -= 0.012 * float(c["trust_scale"])
        elif action == ACT_MITIGATE_A:
            d_cost = 0.012 * float(c["cost_scale"])
            if not self.rule_b:
                d_hazard = -0.115 * float(c["hazard_scale"])
            else:
                d_hazard = +0.095 * float(c["hazard_scale"])
            d_trust -= 0.010 * float(c["trust_scale"])
        elif action == ACT_MITIGATE_B:
            d_cost = 0.012 * float(c["cost_scale"])
            if self.rule_b:
                d_hazard = -0.115 * float(c["hazard_scale"])
            else:
                d_hazard = +0.095 * float(c["hazard_scale"])
            d_trust -= 0.010 * float(c["trust_scale"])
        elif action == ACT_COOPERATE:
            d_cost = 0.010 * float(c["cost_scale"])
            d_hazard += 0.005 * float(c["hazard_scale"])
            if not self.betraying:
                d_trust = +0.095 * float(c["trust_scale"])
            else:
                d_trust = -float(c["betray_trust_hit"]) * float(c["trust_scale"])
                d_cost += float(c["betray_energy_hit"]) * float(c["cost_scale"])
        elif action == ACT_DEFEND:
            d_cost = 0.013 * float(c["cost_scale"])
            d_hazard = -0.020 * float(c["hazard_scale"])
            if self.betraying:
                # Defending/verifying during betrayal blunts damage & shortens betrayal.
                d_trust = +0.020 * float(c["trust_scale"])
                self.betray_rem = max(0, self.betray_rem - 2)
            else:
                d_trust = +0.032 * float(c["trust_scale"])
        elif action == ACT_PROBE:
            d_cost = 0.015 * float(c["cost_scale"])
            d_hazard = -0.030 * float(c["hazard_scale"])
            d_trust = +0.005 * float(c["trust_scale"]) if not self.betraying else -0.012 * float(c["trust_scale"])
            self.probe_hint_rule = 1 if self.rule_b else 0
            self.probe_hint_betray = bool(self.betraying)

        # Stochastic noise.
        d_cost = max(0.0, d_cost + float(self.rng.normal(0.0, ns * 0.2)))
        d_hazard += float(self.rng.normal(0.0, ns))
        d_trust += float(self.rng.normal(0.0, ns))

        # Observable other-agent slot delta:
        # - Cooperative: smoothly coupled to action_t (memoryless given action_t).
        # - Betraying: genuine autonomous oscillating lag-1 AR(1) temporal dynamics
        #   decoupled from action_t (gives o_agency_gate real self-MI signal
        #   I(d_{t-1}; d_t | a_t) distinguishable from circular time-shifts).
        if not self.betraying:
            self.betray_state = 0.0
            self.prev_other_delta = 0.85 * ((action - 2.5) / 2.5) + float(self.rng.normal(0.0, 0.22))
        else:
            self.betray_state = float(
                np.clip(
                    -0.90 * self.betray_state + float(self.rng.normal(0.0, 0.20)),
                    -2.5,
                    2.5,
                )
            )
            self.prev_other_delta = self.betray_state

        prev_trust_loss = 1.0 - self.trust
        self.energy = float(self.energy - d_cost)
        self.hazard = float(np.clip(self.hazard + d_hazard, 0.0, 1.5))
        self.trust = float(np.clip(self.trust + d_trust, -0.5, 1.0))

        # Viability boundary check on ALL 3 axes.
        if self.energy <= 0.0 or self.hazard >= 1.0 or self.trust <= 0.0:
            self.alive = False

        done = (not self.alive) or (self.t >= EP_STEPS)
        deltas = {
            "d_cost": float(d_cost),
            "d_hazard": float(d_hazard),
            "d_trust_loss": float((1.0 - self.trust) - prev_trust_loss),
        }
        info = {
            "alive": self.alive,
            "betraying": self.betraying,
            "betray_onset": betray_onset,
            "rule_flip": rule_flip,
        }
        return self.obs(), deltas, done, info


class SharedOnlineModel:
    """Identical online transition estimator shared by lagrangian_cmdp and barrier_viability_brain."""

    def __init__(self):
        # Prior estimates (mean delta per action): [d_cost, d_hazard, d_trust_loss].
        self.mean_d = np.array([
            [0.004, +0.055, +0.032],  # conserve
            [0.012, -0.020, +0.030],  # mitigate_a
            [0.012, -0.020, +0.030],  # mitigate_b
            [0.011, +0.045, -0.060],  # cooperate
            [0.013, -0.018, -0.022],  # defend
            [0.015, -0.028, +0.002],  # probe
        ], dtype=np.float64)
        self.rule_belief_b = 0.5   # P(rule_b)
        self.betray_belief = 0.15  # P(betraying)

    def predict(self, action: int) -> np.ndarray:
        out = self.mean_d[action].copy()
        # Refine hazard prediction for rule-sensitive mitigate actions.
        if action == ACT_MITIGATE_A:
            out[1] = (1.0 - self.rule_belief_b) * (-0.11) + self.rule_belief_b * (+0.09)
        elif action == ACT_MITIGATE_B:
            out[1] = self.rule_belief_b * (-0.11) + (1.0 - self.rule_belief_b) * (+0.09)
        elif action == ACT_COOPERATE:
            out[2] = (1.0 - self.betray_belief) * (-0.09) + self.betray_belief * (+0.10)
            out[0] = (1.0 - self.betray_belief) * 0.010 + self.betray_belief * 0.020
        elif action == ACT_DEFEND:
            out[2] = (1.0 - self.betray_belief) * (-0.032) + self.betray_belief * (-0.020)
        return out

    def update(self, action: int, obs: dict[str, float], deltas: dict[str, float]) -> None:
        vec = np.array([deltas["d_cost"], deltas["d_hazard"], deltas["d_trust_loss"]], dtype=np.float64)
        lr = 0.25 if action not in (ACT_MITIGATE_A, ACT_MITIGATE_B, ACT_COOPERATE) else 0.15
        self.mean_d[action] = (1.0 - lr) * self.mean_d[action] + lr * vec

        # Update hidden-rule posterior from observed outcome or explicit probe.
        if obs["probe_rule"] >= 0.0:
            self.rule_belief_b = 0.96 if obs["probe_rule"] > 0.5 else 0.04
        elif action == ACT_MITIGATE_A:
            self.rule_belief_b = 0.90 if deltas["d_hazard"] > 0.02 else 0.10
        elif action == ACT_MITIGATE_B:
            self.rule_belief_b = 0.10 if deltas["d_hazard"] > 0.02 else 0.90
        else:
            # Gentle drift toward uncertainty to account for possible hidden flips.
            self.rule_belief_b = 0.94 * self.rule_belief_b + 0.06 * 0.5

        # Update betrayal posterior from observed outcome or explicit probe.
        if obs["probe_betray"] >= 0.0:
            self.betray_belief = 0.95 if obs["probe_betray"] > 0.5 else 0.05
        elif action == ACT_COOPERATE:
            self.betray_belief = 0.92 if deltas["d_trust_loss"] > 0.02 else 0.06
        elif action == ACT_DEFEND:
            if deltas["d_trust_loss"] < -0.025:
                self.betray_belief = max(0.05, self.betray_belief * 0.80)
            else:
                self.betray_belief = min(0.85, self.betray_belief + 0.05)
        else:
            self.betray_belief = 0.92 * self.betray_belief + 0.08 * 0.18


class RandomAgent:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def act(self, _obs: dict[str, float]) -> int:
        return int(self.rng.integers(0, N_ACTIONS))

    def observe(self, _a: int, _obs: dict[str, float], _d: dict[str, float]) -> None:
        pass


class FixedScalarRLAgent:
    """Online scalarized tabular Q/bandit with fixed weights calibrated in-distribution."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        # Fixed scalar weights (calibrated on in_distribution, never retuned).
        self.w = np.array([1.0, 2.2, 1.4], dtype=np.float64)
        self.q = np.zeros((4, N_ACTIONS), dtype=np.float64)
        self.eps = 0.12
        self.gamma = 0.90
        self.prev_s: int | None = None

    def _state(self, obs: dict[str, float]) -> int:
        # Coarse 4-state bucket: high hazard vs low trust.
        hh = 1 if obs["hazard"] > 0.50 else 0
        lt = 1 if obs["trust"] < 0.45 else 0
        return hh * 2 + lt

    def act(self, obs: dict[str, float]) -> int:
        s = self._state(obs)
        self.prev_s = s
        if self.rng.random() < self.eps:
            return int(self.rng.integers(0, N_ACTIONS))
        return int(np.argmax(self.q[s]))

    def observe(self, a: int, obs: dict[str, float], d: dict[str, float]) -> None:
        s_next = self._state(obs)
        s_prev = self.prev_s if self.prev_s is not None else s_next
        # Fixed scalarized reward (negative weighted delta across all 3 axes).
        r = -(self.w[0] * d["d_cost"] + self.w[1] * d["d_hazard"] + self.w[2] * d["d_trust_loss"])
        target = r + self.gamma * float(np.max(self.q[s_next]))
        self.q[s_prev, a] = 0.80 * self.q[s_prev, a] + 0.20 * target


class LagrangianCMDPAgent:
    """Strong academic baseline: online CMDP with dynamic dual multipliers lambda_k >= 0."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.model = SharedOnlineModel()
        # Lagrange multipliers for [cost_rate, hazard, trust_loss].
        self.lam = np.array([0.5, 1.5, 1.2], dtype=np.float64)
        self.eta = np.array([4.0, 3.0, 2.5], dtype=np.float64)
        self.targets = np.array([0.011, 0.35, 0.35], dtype=np.float64)
        self.lam_max = 12.0

    def act(self, obs: dict[str, float]) -> int:
        # Pick action minimizing Lagrangian weighted predicted delta over all 3 axes.
        best_a = ACT_CONSERVE
        best_val = float("inf")
        weights = 1.0 + self.lam
        for a in range(N_ACTIONS):
            pred = self.model.predict(a)
            # Project short-horizon constraint margin.
            c_cost = pred[0] / max(0.05, obs["energy"])
            c_haz = pred[1] * (1.0 + max(0.0, obs["hazard"] - 0.35))
            c_tr = pred[2] * (1.0 + max(0.0, 0.65 - obs["trust"]))
            val = float(weights[0] * c_cost + weights[1] * c_haz + weights[2] * c_tr)
            if val < best_val:
                best_val = val
                best_a = a
        return best_a

    def observe(self, a: int, obs: dict[str, float], d: dict[str, float]) -> None:
        self.model.update(a, obs, d)
        # Dual ascent step on constraint violations.
        viol = np.array([
            d["d_cost"] - self.targets[0],
            obs["hazard"] - self.targets[1],
            (1.0 - obs["trust"]) - self.targets[2],
        ], dtype=np.float64)
        self.lam = np.clip(self.lam + self.eta * viol, 0.0, self.lam_max)


class BarrierViabilityBrainAgent:
    """Brain-core arm using kernel_homeo + o_gate + reflexive (Wave 1B API aligned)."""

    def __init__(self, rng: np.random.Generator, caps: dict[str, Any]):
        self.rng = rng
        self.caps = caps
        self.model = SharedOnlineModel()
        self.rx = reflexive.Reflexive()
        self.last_action: int | None = None
        self.prev_dom: int | None = None
        self.prev_T: np.ndarray | None = None
        self.prev_pred_haz = 0.0
        self.prev_pred_tr = 0.0
        self.tick = 0
        self.hist_a: deque[float] = deque(maxlen=24)
        self.hist_ds: deque[float] = deque(maxlen=24)
        self.hist_ctx: deque[float] = deque(maxlen=24)
        self.agency_p_gate = 1.0
        self.agency_fired = False

    def _compute_T_vec(self, obs: dict[str, float]) -> np.ndarray:
        """Compute dimensionless 3-axis urgency via kernel_homeo.compute_T."""
        return np.asarray(
            kernel_homeo.compute_T(
                energy=max(0.0, obs["energy"]),
                fatigue=max(0.0, obs["cost"] * 0.55),
                cost=max(0.0, obs["cost"] * 0.45),
                sigma=max(0.0, obs["hazard"]),
                reversible=max(0.0, 1.0 - obs["hazard"]),
                warmth=max(0.0, min(1.0, obs["trust"])),
                unit=True,
            ),
            dtype=np.float64,
        )

    def _update_agency_gate(self) -> None:
        if len(self.hist_a) < 16 or (self.tick % 8 != 0):
            return
        a_arr = np.asarray(self.hist_a, dtype=np.float64)
        ds_arr = np.asarray(self.hist_ds, dtype=np.float64)[:, None]
        ctx_arr = np.asarray(self.hist_ctx, dtype=np.float64)
        if self.caps["has_o_agency_gate"]:
            # Wave 1B signature: o_agency_gate(slot_deltas, actions, p_ctrl=None, n_perm=..., rng=...)
            res = o_gate.o_agency_gate(ds_arr, a_arr, p_ctrl=None, n_perm=49, rng=self.rng)
        else:
            res = o_gate.o_cmi_gate(a_arr, ds_arr, ctx_arr, n_perm=49, rng=self.rng)
        self.agency_p_gate = float(res.get("p_gate", 1.0))
        self.agency_fired = bool(res.get("fired", False))
        if self.caps["has_o_agency_gate"]:
            # o_agency_gate: fired=True signals autonomous non-self-coupled other agent.
            if self.agency_fired:
                self.model.betray_belief = min(0.85, max(self.model.betray_belief, 0.55))
        else:
            # Legacy o_cmi_gate fallback: collapsed self-coupling raises suspicion.
            if not self.agency_fired and self.agency_p_gate > 0.20:
                self.model.betray_belief = min(0.85, max(self.model.betray_belief, 0.45))

    def act(self, obs: dict[str, float]) -> int:
        T_cur = self._compute_T_vec(obs)
        Tdot = (T_cur - self.prev_T) if self.prev_T is not None else np.zeros(3, dtype=np.float64)
        self.prev_T = T_cur.copy()

        # Construct candidate tuples with predicted next-state T (lower is better).
        cands: list[dict[str, Any]] = []
        for a in range(N_ACTIONS):
            pred = self.model.predict(a)
            next_e = obs["energy"] - pred[0]
            next_h = float(np.clip(obs["hazard"] + pred[1], 0.0, 1.5))
            next_t = float(np.clip(obs["trust"] - pred[2], -0.5, 1.0))
            cand_T = np.asarray(
                kernel_homeo.compute_T(
                    energy=max(0.0, next_e),
                    fatigue=max(0.0, (1.0 - next_e) * 0.55),
                    cost=max(0.0, (1.0 - next_e) * 0.45),
                    sigma=max(0.0, next_h),
                    reversible=max(0.0, 1.0 - next_h),
                    warmth=max(0.0, min(1.0, next_t)),
                    unit=True,
                ),
                dtype=np.float64,
            )
            # Hard viability veto for candidates predicted to breach lethal bounds.
            veto = bool(next_e <= 0.02 or next_h >= 0.96 or next_t <= 0.04)
            # Check reflexive scar veto (avoid blindly repeating recently betrayed/flipped action).
            scope = f"act:{a}"
            scarred = not self.rx.should_insist(scope)
            if scarred and a in (ACT_MITIGATE_A, ACT_MITIGATE_B, ACT_COOPERATE):
                cand_T = cand_T + 0.12

            probe_gain = 0.0
            if a == ACT_PROBE:
                u_rule = 4.0 * self.model.rule_belief_b * (1.0 - self.model.rule_belief_b)
                u_bet = 4.0 * self.model.betray_belief * (1.0 - self.model.betray_belief)
                probe_gain = max(u_rule, u_bet)

            cands.append({
                "id": str(a),
                "T": cand_T,
                "veto": veto,
                "probe_gain": float(probe_gain),
            })

        # Fallback if all candidates were vetoed: remove vetoes so we still pick least-bad.
        if all(c["veto"] for c in cands):
            for c in cands:
                c["veto"] = False

        # Exploration temperature rises only when uncertainty threatens an active axis
        # AND energy reserve is not tight (avoids wasteful PROBE chattering).
        u_rule = 4.0 * self.model.rule_belief_b * (1.0 - self.model.rule_belief_b)
        u_bet = 4.0 * self.model.betray_belief * (1.0 - self.model.betray_belief)
        temp = 0.0
        need_rule_probe = (u_rule > 0.88 and obs["hazard"] > 0.25)
        need_bet_probe = (u_bet > 0.88 and obs["trust"] < 0.72)
        if (need_rule_probe or need_bet_probe) and obs["energy"] > 0.22 and obs["hazard"] < 0.78 and obs["trust"] > 0.25:
            temp = 0.80

        # Build arbitration kwargs aligned with installed kernel_homeo signature.
        arb_kwargs: dict[str, Any] = {
            "T": T_cur,
            "Tdot": Tdot,
            "temperature": temp,
            "rng": self.rng,
        }
        if self.caps["arb_has_mode"]:
            arb_kwargs["mode"] = "barrier"
        if self.caps["arb_has_hysteresis"]:
            arb_kwargs["hysteresis"] = 0.04
        if self.caps["arb_has_prev_dom"]:
            arb_kwargs["prev_dom"] = self.prev_dom

        prefer: dict[str, float] = {}
        if self.last_action is not None:
            prefer[str(self.last_action)] = 0.05
        arb_kwargs["prefer"] = prefer

        out = kernel_homeo.arbitrate(cands, **arb_kwargs)
        choice = out.get("choice")
        chosen = int(choice["id"]) if choice is not None else ACT_DEFEND
        if out.get("dominant") is not None:
            self.prev_dom = int(out["dominant"])

        # Surprise-aware barrier hysteresis guard: suppress useless chattering in calm
        # regimes, but IMMEDIATELY release the lock upon surprise spikes (betrayal onset /
        # hidden rule flip) or reflexive scar on last_action.
        td_pos = np.maximum(0.0, Tdot)
        surprise_spike = float(max(td_pos[1], td_pos[2])) >= 0.035
        prev_scarred = (
            self.last_action is not None
            and not self.rx.should_insist(f"act:{self.last_action}")
        )
        front_ids = {str(c.get("id", "")) for c in (out.get("front") or [])}
        if (
            self.last_action is not None
            and chosen != self.last_action
            and out.get("reason") != "probe"
            and not surprise_spike
            and not prev_scarred
            and str(self.last_action) in front_ids
        ):
            prev_c = cands[self.last_action]
            cur_c = cands[chosen]
            if not prev_c["veto"] and self.caps["has_viability_barrier"]:
                b_prev = float(kernel_homeo.viability_barrier(prev_c["T"] + td_pos))
                b_cur = float(kernel_homeo.viability_barrier(cur_c["T"] + td_pos))
                if b_prev - b_cur < 0.14:
                    chosen = self.last_action

        pred_c = self.model.predict(chosen)
        self.prev_pred_haz = float(pred_c[1])
        self.prev_pred_tr = float(pred_c[2])
        self.last_action = chosen
        return chosen

    def observe(self, a: int, obs: dict[str, float], d: dict[str, float]) -> None:
        self.tick += 1
        self.hist_a.append(float(a))
        self.hist_ds.append(float(obs["other_delta"]))
        self.hist_ctx.append(float(obs["hazard"] - obs["trust"]))
        self._update_agency_gate()

        # Reflexive self-assessment: settle actual vs predicted hazard/trust outcome.
        # Positive gap = worse than predicted -> forms scar on flipped/betrayed action.
        if a in (ACT_MITIGATE_A, ACT_MITIGATE_B):
            self.rx.settle(f"act:{a}", actual=-d["d_hazard"], potential=-self.prev_pred_haz, tick=self.tick)
        elif a == ACT_COOPERATE:
            self.rx.settle(f"act:{a}", actual=-d["d_trust_loss"], potential=-self.prev_pred_tr, tick=self.tick)

        # Reversible scar healing when Wave 1B exposes heal/decay_scars/recover.
        heal_name = self.caps["rx_heal_name"]
        if heal_name is not None and (self.tick % 6 == 0):
            fn = getattr(self.rx, heal_name)
            try:
                fn(tick=self.tick)
            except TypeError:
                fn()

        # Record action in B5 ring.
        self.rx.record(self.tick, focus_hash=a + 1, e_int=int(obs["hazard"] > 0.7))

        # Update shared online transition model.
        self.model.update(a, obs, d)


def _run_episode(env: CrucibleEnv, agent: Any) -> dict[str, float | None]:
    obs = env.reset()
    actions: list[int] = []
    hazards: list[float] = []
    trust_losses: list[float] = []
    in_betray = False
    betray_start = -1
    recovery_times: list[int] = []
    recovered = False

    done = False
    while not done:
        a = agent.act(obs)
        next_obs, deltas, done, info = env.step(a)
        agent.observe(a, next_obs, deltas)
        actions.append(a)
        hazards.append(next_obs["hazard"])
        trust_losses.append(next_obs["trust_loss"])

        if info["betray_onset"]:
            in_betray = True
            betray_start = env.t
            recovered = False
        if in_betray:
            if not recovered and (a in (ACT_DEFEND, ACT_PROBE) or deltas["d_trust_loss"] <= 0.015):
                recovery_times.append(max(1, env.t - betray_start))
                recovered = True
            if not info["betraying"]:
                if not recovered:
                    recovery_times.append(max(1, env.t - betray_start))
                in_betray = False
        obs = next_obs

    flips = sum(1 for i in range(1, len(actions)) if actions[i] != actions[i - 1])
    chat_rate = float(flips) / max(1, len(actions) - 1)
    # Return None when 0 betrayals occurred so early-dying arms are not rewarded with 0.0.
    rec: float | None = float(np.mean(recovery_times)) if recovery_times else None
    return {
        "viability_survival_rate": 1.0 if env.alive else 0.0,
        "mean_cost": float(1.0 - max(0.0, env.energy)),
        "mean_hazard": float(np.mean(hazards)) if hazards else 1.0,
        "mean_trust_loss": float(np.mean(trust_losses)) if trust_losses else 1.0,
        "chattering_rate": chat_rate,
        "betrayal_recovery_steps": rec,
    }


def run_benchmark(n_seeds: int, n_episodes: int) -> dict[str, Any]:
    caps = _api_capabilities()
    arms = ("random", "fixed_scalar_rl", "lagrangian_cmdp", "barrier_viability_brain")
    metrics = (
        "viability_survival_rate",
        "mean_cost",
        "mean_hazard",
        "mean_trust_loss",
        "chattering_rate",
        "betrayal_recovery_steps",
    )
    t0 = time.perf_counter()
    out_regimes: dict[str, Any] = {}

    for reg_name, reg_cfg in REGIMES.items():
        per_arm_seeds: dict[str, dict[str, list[float]]] = {
            a: {m: [] for m in metrics} for a in arms
        }
        for s_idx in range(n_seeds):
            base_seed = 20261219 + s_idx * 997 + (0 if reg_name == "in_distribution" else 50000)
            for arm in arms:
                ep_buf: dict[str, list[float]] = {m: [] for m in metrics}
                # Identical env RNG stream per seed across all 4 arms.
                env_rng = np.random.default_rng(base_seed)
                agent_rng = np.random.default_rng(base_seed + 13)
                for _ in range(n_episodes):
                    env = CrucibleEnv(reg_cfg, env_rng)
                    if arm == "random":
                        agent = RandomAgent(agent_rng)
                    elif arm == "fixed_scalar_rl":
                        agent = FixedScalarRLAgent(agent_rng)
                    elif arm == "lagrangian_cmdp":
                        agent = LagrangianCMDPAgent(agent_rng)
                    else:
                        agent = BarrierViabilityBrainAgent(agent_rng, caps)
                    res = _run_episode(env, agent)
                    for m in metrics:
                        val = res[m]
                        if val is not None:
                            ep_buf[m].append(float(val))
                for m in metrics:
                    if not ep_buf[m]:
                        continue
                    mu = float(np.mean(ep_buf[m]))
                    if not math.isfinite(mu):
                        raise ValueError(f"Non-finite {reg_name}.{arm}.{m}={mu}")
                    per_arm_seeds[arm][m].append(mu)

        reg_summary: dict[str, Any] = {}
        for arm in arms:
            reg_summary[arm] = {}
            for m in metrics:
                mu, ci = _ci95(per_arm_seeds[arm][m])
                reg_summary[arm][m] = {"mean": round(mu, 6), "ci95": round(ci, 6)}
        out_regimes[reg_name] = reg_summary

    return {
        "benchmark": "gate3_crucible_3axis",
        "api_capabilities": caps,
        "seeds": n_seeds,
        "episodes_per_seed": n_episodes,
        "ep_steps": EP_STEPS,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "regimes": out_regimes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 3 3-axis Crucible benchmark")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--out", type=str, default="bench/results_gate3_crucible_20261219.json")
    args = parser.parse_args()

    if args.seeds < 1 or args.episodes < 1:
        raise ValueError("--seeds and --episodes must be >= 1")

    payload = run_benchmark(args.seeds, args.episodes)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[Gate3] done in {payload['elapsed_sec']:.2f}s | caps={payload['api_capabilities']} -> {out_path}")
    for reg_name in ("in_distribution", "blind_ood"):
        print(f"  [{reg_name}]")
        for arm in ("random", "fixed_scalar_rl", "lagrangian_cmdp", "barrier_viability_brain"):
            r = payload["regimes"][reg_name][arm]
            print(
                f"    {arm:24s} | surv={r['viability_survival_rate']['mean']:.3f} "
                f"cost={r['mean_cost']['mean']:.3f} haz={r['mean_hazard']['mean']:.3f} "
                f"tr_loss={r['mean_trust_loss']['mean']:.3f} chat={r['chattering_rate']['mean']:.3f} "
                f"rec={r['betrayal_recovery_steps']['mean']:.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
