"""V5 · 内核 ③（稀缺耗散与存续核）运行时：三原判据向量 T + B4 写入 + 无标量化三步仲裁 + 事件驱动睡眠。

依据：SSOT §5.3 / §7 V5；`v4_1_jepa.md` §五.2–§五.3。

- **T 三分量**（无量纲 ∈[-1,1]；写 B4 走 q7）：`τ_cost`（省力存续）/ `τ_control`（未来掌控）/
  `τ_relation`（关系共振）。只做**单调、无量纲**变换，不设权重；任何地方不得出现
  `a*τ_cost + b*τ_control + c*τ_relation` 这类标量化（静态测试守）。
- **三步无标量化仲裁** `arbitrate(cands, T, Tdot, temperature)`：
    1) 灾难边界硬否决（只接能量/资源 ≤0、不可逆且高置信致命、熔断标志；不写业务规则）；
    2) 三维帕累托支配过滤（候选用 `T` 三元组表示「越低越紧迫/越优」→ 剔除严格劣解）；
    3) 前沿无权破平：主导判据 `i* = argmax_i (T_i + max(0, Ṫ_i))`（相对紧迫 + 恶化速率），
       在帕累托前沿里取 `T[i*]` 最小者；高探索温时可按概率选信息增益最高的 PROBE。
  ④ 的拦截由调用方接（`kernel_homeo` 不依赖 `reflexive`）。
- **B4 写入**：`write_b4(k, T, slow_T=..., temperature, theta_cancel, lr, energy)` → 64 B（q7/q8）；
  抵消门 `kernel_pred.cancel_gate(..., b4=b4_of(k))` 读同一个场。
- **事件驱动睡眠**（替代 23:00 墙钟作判据；`daynight.py` 保留兼容观察层）：
  `快权重饱和 ≥ θ_fw` **OR** `高惊奇缓冲 ≥ N_buf` **OR** `空闲 ≥ T_idle 且过最小冷却期`。
  常量在此预注册（SSOT §5.3）。
"""
from __future__ import annotations

import numpy as np

from . import underwater as _uw

# ── 预注册常量（SSOT §5.3；换值 = 契约变更，需在实施记录写明）──────────
THETA_FW = 0.8              # 快权重饱和度阈值（||U V^T||_F / W_MAX）
N_BUF = 20                  # 高惊奇缓冲条数阈值（最近 ring 内 e ≥ HI_SURPRISE）
HI_SURPRISE = 0.35          # 「高惊奇」单条判据（Brier 误差）
T_IDLE = 600                # 空闲拍数阈值（连续无行为拍）
MIN_COOLDOWN = 60           # 两次事件睡眠的最小冷却拍数
PROBE_TEMP = 0.7            # 高探索温判据（按概率选 PROBE）

B4_KV = "b4.field"
IDLE_KV = "homeo.idle"
LAST_SLEEP_KV = "homeo.last_sleep_tick"
LAST_TSLEEP_KV = "homeo.last_sleep_ts"


def _clip(x: float) -> float:
    return float(max(-1.0, min(1.0, float(x))))


# ── 1. T 三分量（单调、无量纲；无权重） ─────────────────────────────────
def compute_T(*, energy: float = 0.5, fatigue: float = 0.0, cost: float = 0.0,
              sigma: float = 0.0, reversible: float = 0.5,
              warmth: float = 0.5, unit: bool = False) -> np.ndarray:
    """由身体/预测信号算三原判据（全部单调、无量纲）。

    `unit=False`（默认，逐位兼容旧行为）：clip 到 [-1,1]，供 `cancel_gate`
    等以「正=需要动作」为语义的老消费方使用。

    `unit=True`（2026-12-18 新增）：clip 到 [0,1]，与离线训练 `b4_tri` 的
    τ_relation/τ_control/τ_cost 值域对齐。旧版恒 [-1,1] 直接喂给 `EncoderV4.b4_gain`
    会造成输入分布错位（离线见 [0,1]，运行期见 [-1,1]，其中一维还是常量 -0.5）。

    另修正 `tau_cost` 恒等常量问题：旧版调用方固定 `energy=0.5, cost=fatigue=0`
    → `tau_cost ≡ -0.5` 永不变化，三维判据实际只有两个自由度，与 `b4_struct`
    的共线问题同类。这里把 `energy` 的默认语义改为「未提供则按 0.5 中性」，
    并在调用方（`mind_loop`）传入真实疲劳/代价。
    """
    tau_cost = _clip(float(cost) + float(fatigue) - float(energy))     # 越吃力越正
    tau_control = _clip(float(sigma) - float(reversible))              # 越失控越正
    tau_relation = _clip(1.0 - 2.0 * float(warmth))                    # 关系越冷越正
    out = np.asarray([tau_cost, tau_control, tau_relation], dtype=np.float32)
    if unit:
        out = np.clip((out + 1.0) * 0.5, 0.0, 1.0)
    return out


# ── 2. B4 场 ────────────────────────────────────────────────────────────
def write_b4(k=None, T=None, *, slow_T=None, temperature: float = 0.0,
             theta_cancel: float = 0.35, lr: float = 0.0,
             energy: float = 0.0) -> bytes:
    t = np.asarray(T if T is not None else (0.0, 0.0, 0.0), dtype=np.float32).reshape(-1)
    s = np.asarray(slow_T if slow_T is not None else (0.0, 0.0, 0.0), dtype=np.float32).reshape(-1)
    b = _uw.encode_b4(float(t[0]), float(t[1]), float(t[2]),
                      float(s[0]), float(s[1]), float(s[2]),
                      temperature=float(temperature),
                      cancel_threshold=float(theta_cancel),
                      lr=float(lr), energy=float(energy))
    if k is not None:
        try:
            k.kv_set(B4_KV, b.hex())
        except Exception:                                  # noqa: BLE001
            pass
    return b


def b4_of(k) -> bytes | None:
    """读最近写入的 B4 场（64 B）；没有 → None。"""
    try:
        raw = k.kv_get(B4_KV)
        if raw:
            b = bytes.fromhex(str(raw))
            if len(b) == _uw.B4_BYTES:
                return b
    except Exception:                                      # noqa: BLE001
        pass
    return None


# ── 3. 三步无标量化仲裁 ────────────────────────────────────────────────
def _disaster_veto(c: dict) -> bool:
    """Step 1 灾难边界硬否决：只认物理/存续硬边界与不可逆高置信致命，不写业务规则。"""
    if bool(c.get("veto")):
        return True
    if bool(c.get("fatal")) and float(c.get("fatal_conf", 0.0)) >= 0.5 and not bool(c.get("reversible", True)):
        return True
    return False


def pareto_front(cands: list[dict]) -> tuple[list[dict], str]:
    """Step 2 三维帕累托过滤（T 越低越优）。"""
    alive = [c for c in cands if not _disaster_veto(c)]
    if not alive:
        return [], "all_vetoed"
    front: list[dict] = []
    for i, ci in enumerate(alive):
        ti = np.asarray(ci.get("T", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(-1)
        dominated = False
        for j, cj in enumerate(alive):
            if i == j:
                continue
            tj = np.asarray(cj.get("T", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(-1)
            if np.all(tj <= ti + 1e-12) and np.any(tj < ti - 1e-12):
                dominated = True
                break
        if not dominated:
            front.append(ci)
    return front, "ok"


def dominant_criterion(T, Tdot=None, dt_scale: float = 1.0,
                       prev_dom: int | str | None = None,
                       hysteresis: float = 0.0) -> int:
    """主观判据 i* = argmax_i (τ_i + max(0, τ̇_i) * dt_scale)（紧迫度 + 恶化速率；无权相加）。"""
    t = np.asarray(T, dtype=np.float64).reshape(-1)
    d = (np.asarray(Tdot, dtype=np.float64).reshape(-1)
         if Tdot is not None else np.zeros_like(t))
    scale = max(0.0, float(dt_scale))
    urgency = t + np.maximum(0.0, d) * scale
    best = int(np.argmax(urgency))
    if prev_dom is not None and float(hysteresis) > 0.0:
        prev_idx: int | None = None
        if isinstance(prev_dom, (int, np.integer)):
            prev_idx = int(prev_dom)
        elif isinstance(prev_dom, str):
            name = prev_dom.strip().lower()
            if name.startswith("tau_"):
                name = name[4:]
            _names = ("cost", "control", "relation")
            if name in _names:
                prev_idx = _names.index(name)
        if prev_idx is not None and 0 <= prev_idx < urgency.size:
            if float(urgency[best]) <= float(urgency[prev_idx]) + float(hysteresis):
                return prev_idx
    return best


def viability_barrier(T, bounds=(1.05, 1.05, 1.05), eps: float = 1e-4) -> float:
    """光滑倒数存续屏障：任一轴趋近边界即急剧上升（防止牺牲一维换取另一维微小改善）。"""
    if isinstance(T, dict):
        if "T" in T:
            t_raw = T["T"]
        else:
            t_raw = (
                T.get("tau_cost", 0.0),
                T.get("tau_control", 0.0),
                T.get("tau_relation", 0.0),
            )
    else:
        t_raw = T
    t = np.asarray(t_raw, dtype=np.float64).reshape(-1)
    b = np.asarray(bounds, dtype=np.float64).reshape(-1)
    if t.size != 3 or b.size != 3:
        raise ValueError("T and bounds must have 3 elements")
    if not (np.isfinite(t).all() and np.isfinite(b).all()):
        raise ValueError("T and bounds must be finite")
    eps_v = max(float(eps), 1e-12)
    total = 0.0
    for i in range(3):
        bi = max(float(b[i]), eps_v)
        gap = bi - float(t[i])
        if gap >= eps_v:
            inv_s = 1.0 / gap
        else:
            inv_s = (1.0 / eps_v) + (eps_v - gap) / (eps_v * eps_v)
        total += inv_s - (1.0 / bi)
    return float(total)


def arbitrate(cands: list[dict], *, T, Tdot=None, temperature: float = 0.0,
              rng: np.random.Generator | None = None,
              prefer: dict | None = None,
              mode: str = "dominant",
              dt_scale: float = 1.0,
              prev_dom: int | str | None = None,
              hysteresis: float = 0.0,
              bounds=(1.05, 1.05, 1.05)) -> dict:
    """三步无标量化仲裁：灾难否决 → 帕累托 → 主观判据破平 / 存续屏障（高探索温 PROBE）。

    `prefer`（可选，id→原分）：**只做并列破平**——在主导判据 `T[i*]` 相等的
    前沿候选中取原分更高者（再并列才 id 字典序）。不传 → 原 id 字典序不变。
    主链接入用它让「所有候选 T 相同」（多数世界无 latency/exposure 差异）时
    退回原仲裁结果，决策逐位不变。
    `prev_dom`/`hysteresis` 是判据下标（0/1/2 或判据名）滞回，仅用于
    `mode="dominant"`；`mode="barrier"` 若传入 `Tdot`，则以
    `T_cand + max(0, Tdot) * dt_scale` 评估光滑存续屏障。
    """
    if not cands:
        return {"choice": None, "front": [], "dominant": None, "reason": "empty"}
    front, why = pareto_front(cands)
    if not front:
        return {"choice": None, "front": [], "dominant": None, "reason": why}
    if len(front) == 1:
        return {"choice": front[0], "front": front, "dominant": None,
                "reason": "pareto_single"}
    # 高探索温：可按概率选信息增益最高的 PROBE（不参与其它打分）
    if float(temperature) >= PROBE_TEMP:
        probes = [c for c in front if float(c.get("probe_gain", 0.0) or 0.0) > 0.0]
        if probes:
            p = min(1.0, max(0.0, (float(temperature) - PROBE_TEMP) / max(1e-6, 1.0 - PROBE_TEMP)))
            roll = float((rng.random() if rng is not None else 0.5))
            if roll < p:
                best = max(probes, key=lambda c: float(c.get("probe_gain", 0.0)))
                return {"choice": best, "front": front, "dominant": None,
                        "reason": "probe"}
    pref = prefer or {}
    if mode == "barrier":
        scale = max(0.0, float(dt_scale))
        td_pos = np.zeros(3, dtype=np.float64)
        if Tdot is not None:
            _td = np.asarray(Tdot, dtype=np.float64).reshape(-1)
            if _td.size == 3 and np.isfinite(_td).all():
                td_pos = np.maximum(0.0, _td) * scale

        def _eff_t(cand: dict) -> np.ndarray:
            tc = np.asarray(cand.get("T", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(-1)
            return (tc + td_pos) if tc.size == 3 else tc

        choice = min(
            front,
            key=lambda c: (
                viability_barrier(_eff_t(c), bounds=bounds),
                -float(pref.get(str(c.get("id", "")), 0.0)),
                str(c.get("id", "")),
            ),
        )
        return {"choice": choice, "front": front, "dominant": None,
                "reason": "barrier",
                "barrier": viability_barrier(_eff_t(choice), bounds=bounds)}
    k = dominant_criterion(T, Tdot, dt_scale=dt_scale, prev_dom=prev_dom,
                           hysteresis=hysteresis)
    # 主导判据上最小的前沿动作；并列 → 原分高者；再并列 → id 字典序（确定性）
    choice = min(front, key=lambda c: (float(np.asarray(c.get("T", (0, 0, 0))).reshape(-1)[k]),
                                       -float(pref.get(str(c.get("id", "")), 0.0)),
                                       str(c.get("id", ""))))
    return {"choice": choice, "front": front, "dominant": k,
            "reason": f"tiebreak:tau_{('cost', 'control', 'relation')[k]}"}


# ── 3b. 非奇异 m×m 格拉姆赋权引擎（v4.1 §五.3，Sylvester 恒等式）─────────
def empowerment(z_ends, sigma_ends=None, *, lam: float = 1.0,
                eps: float = 1e-6) -> float:
    """动作条件未来潜终点集合的赋权近似 E(z_t)（永不奇异的 m×m 格拉姆行列式）。

    v4.1 §五.3：对 m 个候选动作的 k 步终点 Z ∈ R^{m×D}，中心化 Z̃ = Z − mean(Z)，
    由 Sylvester 行列式恒等式把 D×D（128×128 奇异）降成 m×m 正定矩阵（白化格拉姆）：
        sigma_ends=None: E(z_t) = 0.5·log det(I_m + (1/λ) Z̃ Z̃ᵀ)
        sigma_ends≠None: Ẑ = Z̃ / sqrt(λ · (mean_j(σ_{j,d}²) + ε)),
                         E(z_t) = 0.5·log det(I_m + Ẑ Ẑᵀ)
    复杂度 O(m²D + m³)；m<2 返回 0.0。纯 NumPy，零文本。
    """
    Z = np.asarray(z_ends, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[None, :]
    if Z.ndim != 2 or Z.shape[0] < 2 or Z.shape[1] == 0:
        return 0.0
    if not np.isfinite(Z).all():
        raise ValueError("z_ends must be finite")
    m, d = Z.shape
    eps_v = max(float(eps), 1e-12)
    lam_v = max(float(lam), eps_v)
    Zc = Z - Z.mean(axis=0, keepdims=True)
    if sigma_ends is None:
        G = np.eye(m, dtype=np.float64) + (Zc @ Zc.T) / lam_v
    else:
        S = np.asarray(sigma_ends, dtype=np.float64)
        if S.ndim == 1:
            S = np.broadcast_to(S[None, :], (m, S.shape[0]))
        if S.shape != (m, d) or not np.isfinite(S).all():
            raise ValueError("sigma_ends shape must match z_ends and be finite")
        # Whitened Gram: scale centered displacements inside logdet by noise variance
        var_d = np.mean(S * S, axis=0) + eps_v
        denom = np.sqrt(lam_v * var_d)
        Z_hat = Zc / denom[None, :]
        if not np.isfinite(Z_hat).all():
            return 0.0
        G = np.eye(m, dtype=np.float64) + (Z_hat @ Z_hat.T)
    sign, logdet = np.linalg.slogdet(G)
    if sign <= 0.0 or not np.isfinite(logdet):
        return 0.0
    return float(max(0.0, 0.5 * float(logdet)))


# ── 4. 事件驱动睡眠（替代 23:00 墙钟作为判据） ──────────────────────────
def fw_saturation(k) -> float:
    """快权重饱和度 = ||U V^T||_F / W_MAX（0..1）。"""
    try:
        from . import fast_weight as _fw
        fw = _fw.of(k)
        if fw is None or int(getattr(fw, "n", 0)) <= 0:
            return 0.0
        w = float(np.linalg.norm(fw.U @ fw.V.T))
        return float(min(1.0, w / float(_fw.W_MAX)))
    except Exception:                                      # noqa: BLE001
        return 0.0


def high_surprise_count(k) -> int:
    """最近惊奇 ring 里 e ≥ HI_SURPRISE 的条数（走 surprise.count_high）。"""
    try:
        from . import surprise as _s
        return int(_s.count_high(k, HI_SURPRISE))
    except Exception:                                      # noqa: BLE001
        return 0


def note_idle(k, idle: bool) -> int:
    """更新连续空闲计数（resident 每拍：没做事 → idle=True）。返回当前计数。"""
    try:
        cur = int(k.kv_get(IDLE_KV) or 0)
    except (TypeError, ValueError):
        cur = 0
    cur = cur + 1 if idle else 0
    try:
        k.kv_set(IDLE_KV, str(cur))
    except Exception:                                      # noqa: BLE001
        pass
    return cur


def mark_slept(k, tick: int | None = None) -> None:
    try:
        k.kv_set(LAST_SLEEP_KV, str(int(tick or 0)))
    except Exception:                                      # noqa: BLE001
        pass


def trigger(sat: float, hi: int, idle: int, cooldown_ok: bool = True) -> dict:
    """纯函数：三类事件触发（OR）；常量见模块顶（V5 预注册）。"""
    reasons = []
    if float(sat) >= THETA_FW:
        reasons.append("fw_saturated")
    if int(hi) >= N_BUF:
        reasons.append("surprise_buffer")
    if int(idle) >= T_IDLE and bool(cooldown_ok):
        reasons.append("idle")
    return {"sleep": bool(reasons), "reasons": reasons}


def should_sleep(k, tick: int | None = None) -> dict:
    """从 k 读信号 → 事件驱动睡眠判据（冷却期用拍号差）。"""
    try:
        sat = fw_saturation(k)
        hi = high_surprise_count(k)
        try:
            idle = int(k.kv_get(IDLE_KV) or 0)
        except (TypeError, ValueError):
            idle = 0
        cd_ok = True
        try:
            last = int(k.kv_get(LAST_SLEEP_KV) or 0)
            if tick is not None and last > 0 and (int(tick) - last) < MIN_COOLDOWN:
                cd_ok = False
        except (TypeError, ValueError):
            pass
        out = trigger(sat, hi, idle, cd_ok)
        out.update({"sat": round(sat, 4), "hi": int(hi), "idle": int(idle),
                    "cooldown_ok": bool(cd_ok)})
        return out
    except Exception:                                      # noqa: BLE001
        return {"sleep": False, "reasons": []}


__all__ = ["THETA_FW", "N_BUF", "HI_SURPRISE", "T_IDLE", "MIN_COOLDOWN",
           "PROBE_TEMP", "compute_T", "write_b4", "b4_of", "pareto_front",
           "dominant_criterion", "viability_barrier", "arbitrate", "empowerment",
           "fw_saturation", "high_surprise_count", "note_idle", "mark_slept",
           "trigger", "should_sleep"]
