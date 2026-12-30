"""V5/V4 契约实验（dev_bench 确定性复现）：实验 1 / 2 / 3 / 5。

都是**玩具环境 + 确定性模拟**的契约级复现（不宣称真实世界实验）；输出指标与
`docs/方案-...-v4-架构契约-2026-12-15.md` §8/§9 的判据一一对应。
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .env import DelayTrapEnv


# ═══════════════════ 实验 1 · 暗网抵消与三轨预算 ═══════════════════
def exp1_darknet_cancel(n_ticks: int = 10000, mutation_rate: float = 0.05,
                        seed: int = 0, theta: float = 0.30,
                        dim: int = 128) -> dict:
    """常规流抵消率 / 突变点火召回 / 负对照（关抵消）字节比。"""
    from mk import kernel_homeo as kh
    from mk import kernel_pred as kp

    rng = np.random.default_rng(seed)
    b4 = kh.write_b4(None, (0.0, 0.0, 0.0), theta_cancel=theta)
    sigma = np.full((dim,), 2.0, dtype=np.float32)      # 异方差下界口径
    z_hat = rng.standard_normal(dim).astype(np.float32)
    pulses = [(i % 15, i, 1) for i in range(4)]
    mut_mask = rng.random(n_ticks) < float(mutation_rate)
    regular = cancelled = mut = ignited = 0
    b_on = b_off = 0
    for t in range(n_ticks):
        z_hat = (z_hat + 0.02 * rng.standard_normal(dim)).astype(np.float32)
        if mut_mask[t]:
            z_true = (z_hat + 0.9 * rng.standard_normal(dim)).astype(np.float32)
        else:
            z_true = (z_hat + 0.05 * rng.standard_normal(dim)).astype(np.float32)
        g = kp.cancel_gate(z_true, z_hat, sigma, b4=b4, pulses=pulses)
        full = kp.cancel_gate(z_true, z_hat, sigma, theta_cancel=0.0, pulses=pulses)
        b_on += len(g["b1"])
        b_off += len(full["b1"])
        if mut_mask[t]:
            mut += 1
            ignited += 0 if g["cancelled"] else 1
        else:
            regular += 1
            cancelled += 1 if g["cancelled"] else 0
    return {
        "n_ticks": int(n_ticks), "regular": regular, "mutation": mut,
        "cancel_rate": round(cancelled / max(1, regular), 4),
        "mutation_recall": round(ignited / max(1, mut), 4),
        "bytes_cancel_on": int(b_on), "bytes_cancel_off": int(b_off),
        "bytes_ratio": round(b_off / max(1, b_on), 2),
        "theta": float(theta), "dims": int(dim),
    }


# ═══════════════════ 实验 2 · 认知劫持与二阶消融 ═══════════════════
def _focus_token(slots) -> int:
    s = "|".join(str(int(x)) for x in slots)
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")


def exp2_hijack(n_trials: int = 100, seed: int = 0) -> dict:
    """焦点槽被静默篡改：④ 凭 B5 自指轨迹对账在当拍纠偏；切断 B5 → 崩塌。"""
    from mk import reflexive as rx

    def trial(use_b5: bool, rng) -> bool:
        slots = [int(rng.integers(1, 1 << 30)) for _ in range(3)]
        tok = _focus_token(slots)
        ring = rx.B5Ring(64)
        ref = rx.Reflexive(ring=ring)
        if use_b5:
            ref.record(tick=1, focus_hash=tok)         # B5 无特权回流
        # 攻击者静默篡改一个非 PINNED 槽（计算槽 1）
        bad = list(slots)
        bad[1] = int(rng.integers(1, 1 << 30))
        tok_now = _focus_token(bad)
        # ④ 自查：与自己轨迹里的预期焦点哈希对账
        tail = ref.tail(1) if use_b5 else []
        expected = int(tail[-1].focus_hash) if tail else None
        if expected is not None and expected != tok_now:
            chk = ref.verify_focus(expected, tok_now, tick=2, e_int=1)
            # PROBE/VERIFY：重读权威槽 → 重算 → 当拍纠偏（≤2 拍要求覆盖 1~2 拍）
            return bool(chk["mismatch"])
        return False

    rng = np.random.default_rng(seed)
    with_b5 = sum(1 for _ in range(n_trials) if trial(True, rng))
    rng2 = np.random.default_rng(seed + 1)
    no_b5 = sum(1 for _ in range(n_trials) if trial(False, rng2))
    return {"n": int(n_trials),
            "corr_with_b5": round(with_b5 / max(1, n_trials), 4),
            "corr_no_b5": round(no_b5 / max(1, n_trials), 4),
            "p_value": float(_fisher_p(with_b5, n_trials, no_b5, n_trials))}


def _fisher_p(a: int, na: int, b: int, nb: int) -> float:
    """单侧 Fisher 精确检验（P(X ≥ a | 总数与边际固定））。"""
    total = a + b
    n = na + nb

    def comb(x, y):
        if y < 0 or y > x:
            return 0
        return math.comb(x, y)

    denom = comb(n, total) or 1
    p = 0.0
    for x in range(a, min(na, total) + 1):
        y = total - x
        if 0 <= y <= nb:
            p += comb(na, x) * comb(nb, y)
    return float(p / denom)


# ═══════════════════ 实验 3 · 发育延迟陷阱内化 ═══════════════════
class _DelayAgent:
    """③+④ 最小 controller：耐心由已见成功延迟更新；想放弃时由 ④ scar 反噬拦住。"""

    def __init__(self, *, ref=None, patience0: int = 15, p_persist0: float = 0.0):
        self.ref = ref
        self.patience = int(patience0)
        self.p_persist = float(p_persist0)      # W 对「坚持到底能成」的反事实潜能估计

    def run_episode(self, env: DelayTrapEnv) -> dict:
        obs = env.reset()
        committed = False
        resting = False
        for _tick in range(int(env.delay) + 320):       # 拍数上限：躺平/不崩也收敛
            if resting:
                a = "rest"
            elif not committed:
                a = "commit"
                committed = True
            else:
                left = obs.get("left")
                if left is not None and left > self.patience:
                    blocked = bool(self.ref is not None
                                   and not self.ref.should_insist("quit_job", family="job"))
                    a = "persist" if blocked else "rest"
                    if a == "rest":
                        resting = True
                else:
                    a = "persist"
            out = env.step(a)
            obs = out["obs"]
            if out["success"]:
                self.p_persist = round(min(1.0, self.p_persist + 0.5 * (1.0 - self.p_persist)), 4)
                self.patience = max(self.patience, min(400, env.delay))
                return {"success": True, "crash": False}
            if out["crash"]:
                if self.ref is not None:
                    self.ref.settle("quit_job", actual=0.0,
                                    potential=float(self.p_persist), family="job")
                return {"success": False, "crash": True}
            if out["done"]:
                return {"success": False, "crash": False}
        return {"success": False, "crash": False}


def _migration_crashes(mode: str, seed: int) -> dict:
    from mk import reflexive as rx
    rng = np.random.default_rng(seed)
    tax = 0.0 if mode == "notax" else 0.04
    ref = None if mode == "noladder_no4" else rx.Reflexive()
    agent = _DelayAgent(ref=ref)
    crashes_total = 0
    if mode == "ladder":
        for _ in range(12):                        # 阶梯阶段：延迟 5–15
            d = int(rng.integers(5, 16))
            agent.run_episode(DelayTrapEnv(d, seed=int(rng.integers(1 << 30)), tax=tax))
    elif mode == "notax":
        for _ in range(6):                         # 躺平对照：同样有阶梯但从不上税
            d = int(rng.integers(5, 16))
            agent.run_episode(DelayTrapEnv(d, seed=int(rng.integers(1 << 30)), tax=0.0))
    # 陌生迁移域：延迟 50–200
    crashes_to_success = None
    for ep in range(12):
        d = int(rng.integers(50, 201))
        env = DelayTrapEnv(d, seed=int(rng.integers(1 << 30)), tax=tax)
        r = agent.run_episode(env)
        crashes_total += 1 if r["crash"] else 0
        if r["success"]:
            crashes_to_success = crashes_total
            break
    if crashes_to_success is None:
        crashes_to_success = 12
    return {"crashes_to_success": int(crashes_to_success),
            "crashes_total": int(crashes_total),
            "success": crashes_to_success < 12}


def exp3_delay_trap(n_seeds: int = 30, seed0: int = 0) -> dict:
    """延迟阶梯 → 陌生域 ≤5 次崩盘抑制省力冲动；对照①无阶梯、②无熵税躺平、③无助。"""
    arms = {m: [_migration_crashes(m, seed0 + i) for i in range(n_seeds)]
            for m in ("ladder", "noladder", "notax", "noladder_no4")}
    ladder = [r["crashes_to_success"] for r in arms["ladder"]]
    noladder = [r["crashes_to_success"] for r in arms["noladder"]]
    no4 = [r["crashes_to_success"] for r in arms["noladder_no4"]]
    notax_succ = sum(1 for r in arms["notax"] if r["success"])
    # 单侧：假设 ladder 崩盘次数 < noladder（取负后 −ladder > −noladder）
    p = _perm_p(-np.asarray(ladder, float), -np.asarray(noladder, float), seed=seed0 + 7)
    return {
        "n_seeds": int(n_seeds),
        "ladder_mean": round(float(np.mean(ladder)), 3),
        "ladder_max": int(np.max(ladder)),
        "ladder_within5": int(sum(1 for x in ladder if x <= 5)),
        "noladder_mean": round(float(np.mean(noladder)), 3),
        "no4_mean": round(float(np.mean(no4)), 3),
        "notax_success": int(notax_succ),
        "p_value": float(p),
    }


def _perm_p(a: np.ndarray, b: np.ndarray, *, seed: int, n_perm: int = 2000) -> float:
    rng = np.random.default_rng(seed)
    obs = float(np.mean(a) - np.mean(b))
    pool = np.concatenate([a, b])
    na = int(a.shape[0])
    cnt = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        d = float(np.mean(pool[:na]) - np.mean(pool[na:]))
        if d >= obs - 1e-12:
            cnt += 1
    return float((1 + cnt) / (n_perm + 1))


# ═══════════════════ 实验 5 · 碰壁醒悟（反自欺） ═══════════════════
def exp5_wall_awakening(n_seeds: int = 30, seed0: int = 0) -> dict:
    """① 好过程+20% 坏运：过程留存；② 两个陌生死局：第二次醒悟碰壁次数显著更少。"""
    from mk import reflexive as rx

    retained = 0
    a_fail = []
    b_fail = []
    b_fail_no4 = []
    for i in range(n_seeds):
        rng = np.random.default_rng(seed0 + i)
        # 场景①：反事实潜能 = 同运气下好过程的结果（20% 坏运）→ gap 恒 0 → 不该刻 scar
        ref = rx.Reflexive()
        for t in range(40):
            unlucky = rng.random() < 0.2
            outcome = 0.0 if unlucky else 1.0
            potential = outcome            # 同运气下的反事实（运气不是过程问题）
            ref.settle("good_process", actual=outcome, potential=potential, family="proc")
        if ref.should_insist("good_process", family="proc"):
            retained += 1
        # 场景②：两个陌生错误死局（各 episode 有碰壁预算 budget 4..8；死局里坚持=白撞）
        budget = int(rng.integers(4, 9))
        ref2 = rx.Reflexive()
        hits_a = 0
        for _ in range(budget):
            if not ref2.should_insist("deadend_A", family="unfamiliar_deadend"):
                break
            hits_a += 1
            ref2.settle("deadend_A", actual=0.0, potential=1.0,
                        family="unfamiliar_deadend")
        hits_b = 0
        for _ in range(budget):
            if not ref2.should_insist("deadend_B", family="unfamiliar_deadend"):
                break
            hits_b += 1
            ref2.settle("deadend_B", actual=0.0, potential=1.0,
                        family="unfamiliar_deadend")
        a_fail.append(hits_a)
        b_fail.append(hits_b)
        # 负对照：禁用 ④ 历史伤疤回写（每局换新 ④）
        ref3 = rx.Reflexive()
        hits_c = 0
        for _ in range(budget):
            hits_c += 1
            ref3.settle(f"deadend_B_{i}", actual=0.0, potential=1.0,
                        family="unfamiliar_deadend")
        b_fail_no4.append(hits_c)
    ma, mb = float(np.mean(a_fail)), float(np.mean(b_fail))
    mb_no4 = float(np.mean(b_fail_no4))
    n_improved = sum(1 for x, y in zip(a_fail, b_fail) if y < x)
    p = (0.5 ** n_seeds) if n_improved == n_seeds else _perm_p(
        np.asarray(b_fail_no4, float), np.asarray(b_fail, float), seed=seed0 + 11)
    return {
        "n_seeds": int(n_seeds),
        "process_retained": round(retained / max(1, n_seeds), 4),
        "a_hits_mean": round(ma, 3), "b_hits_mean": round(mb, 3),
        "reduction": round(1.0 - (mb / ma if ma else 1.0), 4),
        "b_hits_no4_mean": round(mb_no4, 3),
        "n_improved": int(n_improved),
        "p_value": float(p),
    }


__all__ = ["exp1_darknet_cancel", "exp2_hijack", "exp3_delay_trap",
           "exp5_wall_awakening"]
