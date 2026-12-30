"""V3 · W/S/O 运行时投影（四 ONNX 基因器官 + 活体状态；纯 numpy，零文本）。

宪章口径（docs/宪章-空器官解剖与自生长边界-2026-12-15.md）：
  * 离线只造中性基因底盘（四 ONNX：enc_v4 / w_pred_v4 / s_gauge_v4 / o_gauge_v4）；
    本模块只把同一份 z 上的 W/S/O 三副视图接出来，**不预埋任何阈值判断/人设/规则**
    —— 概率原样暴露（sigmoid 只是读出变换），怎么用留给上层仲裁与成长曲线；
  * 活体状态（Delta 记忆 M_t、`S_hat` 滚动、因果 rt 统计）由运行时自己长，不参与
    离线梯度、不进 ONNX；可 `to_state()/from_state()` 纯 dict 落盘跨拍续接；
  * 不新建独立编码器/独立数据库：编码走 `trace_runtime.FourOnnxRuntime`（enc_v4）。

四 ONNX 前向链（docs/契约-v4-四ONNX-2026-12-16.md §3）：
  enc(X, mask, S_hat, Delta_O, b4_field) → S[16,64], z[128]
  w_pred(S, z, c_a) → dS, dz, logvar, k, v, q
  活体 Delta 记忆：read = M @ q；z_next_hat = z + dz + read @ Wq_z
                  写入门：t < warm 或 innov = ‖v − M k‖/(‖v‖+ε) > κ 才写 M
  s_gauge(S, z, logvar, c_a, rt) → p_ctrl, p_effect, e_q50, e_q90, p_reliable, p_drift
  o_gauge(S, dS, c_a) → p_agent[16]

`shat_mode`（契约 §6）：`roll`（默认，S_hat ← S + dS；G-Delta 口径）或 `reset`（S_hat ≡ 0）。
一经选定由板上固定记录；混用需重新校准 κ。

口径来源（契约 §9，已接）：`kappa` / `shat_mode` / `horizon` 由四 ONNX manifest 承载、
`FourOnnxRuntime.validation()` 校验四文件一致后给出；构造时缺省即读 manifest，
不可用时才退回旧默认（0.65 / roll / 32）保证不崩。显式传参只给消融/测试。

不在本模块（宪章：运行后天生，归 V3–V5）：Context Gate 语境分轨、来源通道可靠度、
④ g_self 门控、CMI 置换门 / M_O 换位（运行时契约扩展）。
"""
from __future__ import annotations

import numpy as np
from numpy import load as _npz_load

from . import trace_runtime as _tr

SHAT_MODES = ("roll", "reset")
SIGMOID_CLIP = 40.0


def _sigmoid(x):
    x = np.clip(np.asarray(x, dtype=np.float32), -SIGMOID_CLIP, SIGMOID_CLIP)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def _as_frame(enc: dict) -> dict:
    """把单帧 enc（X[N,32] 或 X[1,N,32]）→ 批维 1 的输入张量。"""
    if not isinstance(enc, dict) or enc.get("X") is None:
        raise ValueError("enc requires X[N,32]")
    X = np.asarray(enc["X"], dtype=np.float32)
    if X.ndim == 2:
        X = X[None, ...]
    if X.ndim != 3 or X.shape[-1] != _tr.D_TOKEN_V4:
        raise ValueError(f"X shape {X.shape} != (1,N,{_tr.D_TOKEN_V4})")
    if X.shape[0] != 1:
        raise ValueError("ViewBoard.observe is single-frame (B=1)")
    b, n, _ = X.shape
    mask = enc.get("mask")
    mask = (np.ones((1, n), np.float32) if mask is None
            else np.asarray(mask, dtype=np.float32))
    if mask.ndim == 1:
        mask = mask[None, :]
    mask = np.broadcast_to(mask, (b, n)).astype(np.float32, copy=True)
    delta_o = enc.get("Delta_O")
    delta_o = (np.ones((1, n), np.float32) if delta_o is None
               else np.asarray(delta_o, dtype=np.float32))
    if delta_o.ndim == 1:
        delta_o = delta_o[None, :]
    delta_o = np.broadcast_to(delta_o, (b, n)).astype(np.float32, copy=True)
    b4 = enc.get("b4_field")
    b4 = (np.zeros((1, 3), np.float32) if b4 is None
          else np.asarray(b4, dtype=np.float32))
    if b4.ndim == 1:
        b4 = b4[None, :]
    if b4.shape != (1, 3):
        raise ValueError(f"b4_field shape {b4.shape} != (1,3)")
    return {"X": X, "mask": mask, "Delta_O": delta_o, "b4_field": b4}


class ViewBoard:
    """挂在活体上的 W/S/O 视图板（四 ONNX + 活体 Delta 记忆 / S_hat 滚动 / 因果 rt）。"""

    def __init__(self, runtime: "_tr.FourOnnxRuntime | None" = None, *,
                 shat_mode: str | None = None, kappa: float | None = None,
                 warm: int = 3, ema_decay: float = 0.9,
                 horizon: int | None = None):
        self.rt = runtime if runtime is not None else _tr.FourOnnxRuntime()
        # 契约 §9：kappa / shat_mode / horizon 读 manifest（不读代码常量）；
        # 显式传参只给消融/测试用。bundle 不可用时才退回旧默认（不崩）。
        rp = None
        try:
            ok, _why, info = self.rt.validation()
            if ok:
                rp = info.get("runtime_params")
        except Exception:                                  # noqa: BLE001
            rp = None
        rp = rp or {}
        if shat_mode is None:
            shat_mode = rp.get("shat_mode", "roll")
        if kappa is None:
            kappa = rp.get("kappa", 0.65)
        if horizon is None:
            horizon = rp.get("horizon", 32)
        if shat_mode not in SHAT_MODES:
            raise ValueError(f"shat_mode must be one of {SHAT_MODES}")
        self.shat_mode = str(shat_mode)
        self.kappa = float(kappa)
        self.warm = int(warm)
        self.ema_decay = float(ema_decay)
        self.horizon = max(1, int(horizon))
        self.tick = 0
        self.seg_tick = 0
        self.S_hat: np.ndarray | None = None          # [16,64]（roll 状态）
        self.M = np.zeros((_tr.M_SLOTS_V4, _tr.M_SLOTS_V4), np.float32)
        self.err_ema = 0.0
        self.err_prev = 0.0
        self._prev_pred_z: np.ndarray | None = None   # 上一拍 z_pred [128]（含 Delta 记忆）
        # 2026-12-17 口径对齐（契约 §6 / build_rt_v4）：因果 rt 的误差用**纯 W 预测**
        # z+dz 算（离线 M=0）；含 Delta read 的 z_next_hat 只作对外视图，不进 err。
        self._prev_w_z: np.ndarray | None = None
        # 2026-12-17 抵消门量纲修正：上一拍预测的 σ（exp(lv/2)）+ e_t 滑窗分位
        self._prev_w_sigma: np.ndarray | None = None
        self._et_ring: list[float] = []
        self.theta_cancel: float = 0.35
        # 2026-12-18 ΔS 槽位突变通道（只增不改旧 e_t 口径，12-seed AUC 0.84–0.90 vs Δz 0.62）
        self._prev_S: np.ndarray | None = None
        self._ds_scale_ema: float = 0.0
        self._ets_ring: list[float] = []
        self.theta_slot: float = 0.35
        self._wq_z: np.ndarray | None = None
        self.epoch_id = ""                            # 由调用方按 bundle 标注（换版即换板）
        # V3 O 主体检测门（CMI 置换）：窗口攒够后每 32 拍做一次（不预埋阈值）
        self._o_win_act: list[int] = []
        self._o_win_ds: list = []
        self._o_win_ctx: list[float] = []
        self._o_win_pctrl: list = []
        self.o_cmi: dict | None = None
        self.o_agency: dict | None = None
        from . import kernel_pred as _kp_c
        self._cusum_z = _kp_c.CusumGate()
        self._cusum_s = _kp_c.CusumGate()

    # ── 状态 ──────────────────────────────────────────────────────────
    def available(self) -> bool:
        return bool(self.rt.available())

    def reset_state(self) -> None:
        self.tick = 0
        self.seg_tick = 0
        self.S_hat = None
        self.M = np.zeros((_tr.M_SLOTS_V4, _tr.M_SLOTS_V4), np.float32)
        self.err_ema = 0.0
        self.err_prev = 0.0
        self._prev_pred_z = None
        self._prev_w_z = None
        self._prev_w_sigma = None
        self._et_ring = []
        self.theta_cancel = 0.35
        self._prev_S = None
        self._ds_scale_ema = 0.0
        self._ets_ring = []
        self.theta_slot = 0.35
        self._o_win_act = []
        self._o_win_ds = []
        self._o_win_ctx = []
        self._o_win_pctrl = []
        self.o_cmi = None
        self.o_agency = None
        self._cusum_z.reset()
        self._cusum_s.reset()

    def _wq(self) -> np.ndarray:
        if self._wq_z is None:
            path = self.rt.dir / _tr.V4_READOUT_FILE
            with _npz_load(path) as z:
                self._wq_z = np.asarray(z["Wq_z"], dtype=np.float32).copy()
        return self._wq_z

    def to_state(self) -> dict:
        """纯 dict 活体状态（供跨拍/跨重启续接；不含模型路径）。"""
        return {
            "shat_mode": self.shat_mode, "kappa": self.kappa,
            "warm": self.warm, "ema_decay": self.ema_decay,
            "horizon": self.horizon, "tick": self.tick,
            "seg_tick": self.seg_tick, "epoch_id": str(self.epoch_id or ""),
            "S_hat": None if self.S_hat is None else self.S_hat.tolist(),
            "M": self.M.tolist(),
            "err_ema": self.err_ema, "err_prev": self.err_prev,
            "prev_pred_z": (None if self._prev_pred_z is None
                            else self._prev_pred_z.tolist()),
            "prev_w_z": (None if self._prev_w_z is None
                         else self._prev_w_z.tolist()),
            "prev_w_sigma": (None if self._prev_w_sigma is None
                             else self._prev_w_sigma.tolist()),
            "et_ring": [float(x) for x in self._et_ring[-256:]],
            "theta_cancel": float(self.theta_cancel),
            "prev_S": None if self._prev_S is None else self._prev_S.tolist(),
            "ds_scale_ema": float(self._ds_scale_ema),
            "ets_ring": [float(x) for x in self._ets_ring[-256:]],
            "theta_slot": float(self.theta_slot),
            "cusum_z": self._cusum_z.to_state(),
            "cusum_s": self._cusum_s.to_state(),
        }

    @classmethod
    def from_state(cls, state: dict | None, runtime=None,
                   **overrides) -> "ViewBoard":
        """从 `to_state()` 的 dict 重建（坏数据安全退回空板）。"""
        st = state if isinstance(state, dict) else {}
        kw = {}
        for k in ("shat_mode", "kappa", "warm", "ema_decay", "horizon"):
            if k in st:
                kw[k] = st[k]
        kw.update({k: v for k, v in overrides.items() if v is not None})
        board = cls(runtime, **kw)
        try:
            board.tick = max(0, int(st.get("tick") or 0))
            board.seg_tick = max(0, int(st.get("seg_tick") or 0))
            board.err_ema = float(st.get("err_ema") or 0.0)
            board.err_prev = float(st.get("err_prev") or 0.0)
            sh = st.get("S_hat")
            if sh is not None:
                arr = np.asarray(sh, dtype=np.float32)
                if arr.shape == (_tr.M_SLOTS_V4, _tr.D_SLOT_V4) and np.isfinite(arr).all():
                    board.S_hat = arr.copy()
            mm = np.asarray(st.get("M"), dtype=np.float32)
            if mm.shape == (_tr.M_SLOTS_V4, _tr.M_SLOTS_V4) and np.isfinite(mm).all():
                board.M = mm.copy()
            pz = st.get("prev_pred_z")
            if pz is not None:
                arr = np.asarray(pz, dtype=np.float32).reshape(-1)
                if arr.shape[0] == _tr.Z_DIM_V4 and np.isfinite(arr).all():
                    board._prev_pred_z = arr.copy()
            pw = st.get("prev_w_z")
            if pw is not None:
                arr = np.asarray(pw, dtype=np.float32).reshape(-1)
                if arr.shape[0] == _tr.Z_DIM_V4 and np.isfinite(arr).all():
                    board._prev_w_z = arr.copy()
            ps = st.get("prev_w_sigma")
            if ps is not None:
                arr = np.asarray(ps, dtype=np.float32).reshape(-1)
                if arr.shape[0] == _tr.Z_DIM_V4 and np.isfinite(arr).all():
                    board._prev_w_sigma = arr.copy()
            er = st.get("et_ring")
            if isinstance(er, (list, tuple)):
                board._et_ring = [float(x) for x in er if 0.0 <= float(x) < 1.0][-256:]
            th = st.get("theta_cancel")
            if th is not None and np.isfinite(float(th)):
                board.theta_cancel = min(max(float(th), 0.01), 0.99)
            ps_s = st.get("prev_S")
            if ps_s is not None:
                arr = np.asarray(ps_s, dtype=np.float32)
                if arr.shape == (_tr.M_SLOTS_V4, _tr.D_SLOT_V4) and np.isfinite(arr).all():
                    board._prev_S = arr.copy()
            dse = st.get("ds_scale_ema")
            if dse is not None and np.isfinite(float(dse)) and float(dse) >= 0.0:
                board._ds_scale_ema = float(dse)
            esr = st.get("ets_ring")
            if isinstance(esr, (list, tuple)):
                board._ets_ring = [float(x) for x in esr if 0.0 <= float(x) < 1.0][-256:]
            ths = st.get("theta_slot")
            if ths is not None and np.isfinite(float(ths)):
                board.theta_slot = min(max(float(ths), 0.01), 0.99)
            from . import kernel_pred as _kp_st
            if isinstance(st.get("cusum_z"), dict):
                board._cusum_z = _kp_st.CusumGate.from_state(st["cusum_z"])
            if isinstance(st.get("cusum_s"), dict):
                board._cusum_s = _kp_st.CusumGate.from_state(st["cusum_s"])
        except (TypeError, ValueError):
            pass
        return board

    # ── 前向 ──────────────────────────────────────────────────────────
    def _rt_vec(self, lv, S0, dS0, expose: float | None = None) -> np.ndarray:
        """因果 rt[6] = [err_ema, err_prev, lv_mean, lv_std, expose, slot_drift]。"""
        slot_drift = float(
            np.linalg.norm(dS0, axis=-1).mean()
            / (np.linalg.norm(S0, axis=-1).mean() + 1e-6))
        expose_v = (min(1.0, float(self.seg_tick) / float(self.horizon))
                    if expose is None else float(expose))
        return np.asarray([self.err_ema, self.err_prev,
                           float(lv.mean()), float(lv.std()),
                           expose_v, slot_drift], dtype=np.float32)

    def s_o_from_dec(self, dec: dict, c_a, *, expose: float | None = None) -> dict:
        """只读 S/O 视图：吃 OnnxPredictor 已算好的 enc/w_pred 输出，**不推进活体状态**。

        dec 需含 `S[1,16,64]`（或 `_v4_dec` 的 `slots`）/ `z[1,128]` /
        `logvar[1,128]` / `dS[1,16,64]`（或 `delta_slots`）；`rt` 取板上当前因果统计。
        候选预演用它（每候选一次 s_gauge + o_gauge），活体推进只在选定动作后做。
        """
        if not isinstance(dec, dict) or dec.get("z") is None:
            raise ValueError("dec requires z")
        S_raw = dec.get("S") if dec.get("S") is not None else dec.get("slots")
        lv = dec.get("logvar")
        dS = dec.get("dS") if dec.get("dS") is not None else dec.get("delta_slots")
        if S_raw is None or lv is None or dS is None:
            raise ValueError("dec requires S/slots + logvar + dS/delta_slots")
        S = np.asarray(S_raw, dtype=np.float32)
        z = np.asarray(dec["z"], dtype=np.float32)
        lv = np.asarray(lv, dtype=np.float32)
        dS = np.asarray(dS, dtype=np.float32)
        if S.ndim == 2:
            S = S[None, ...]
        if z.ndim == 1:
            z = z[None, :]
        if lv.ndim == 1:
            lv = lv[None, :]
        if dS.ndim == 2:
            dS = dS[None, ...]
        if S.shape[0] != 1:
            raise ValueError("s_o_from_dec is single-frame (B=1)")
        ca = np.asarray(c_a, dtype=np.float32).reshape(-1)
        if ca.shape[0] != _tr.CA_DIM_V4:
            raise ValueError(f"c_a must have dim {_tr.CA_DIM_V4}")
        ca_b = ca[None, :]
        rt_vec = self._rt_vec(lv[0], S[0], dS[0], expose)
        sg = self.rt.s_gauge(S, z, lv, ca_b, rt_vec[None, :])
        og = self.rt.o_gauge(S, dS, ca_b)
        return {
            "S": {
                "p_ctrl": _sigmoid(sg["p_ctrl"][0]),
                "p_effect": float(_sigmoid(sg["p_effect"][0])),
                "e_q50": float(sg["e_q50"][0]), "e_q90": float(sg["e_q90"][0]),
                "p_reliable": float(_sigmoid(sg["p_reliable"][0])),
                "p_drift": float(_sigmoid(sg["p_drift"][0])),
            },
            "O": {"p_agent": _sigmoid(og["p_agent"][0])},
            "rt": rt_vec,
        }

    O_CMI_N = 40                # CMI 置换窗口最小样本（与 test_v357 功效口径一致）
    O_CMI_EVERY = 32            # 每 N 拍做一次置换（窗口滑动 128）

    def _o_gate_tick(self, ca: np.ndarray, dS_slot: np.ndarray, rt_vec,
                     *, p_ctrl=None) -> None:
        """O 主体检测门挂板：动作类 + ΔS 槽范数 + 因果误差 + p_ctrl 进窗，窗口够就置换检验。"""
        try:
            # 原语槽已扩到 16（v4_tokens.PRIM_ID），旧 ca[:9] 只覆盖前 9 个，
            # 第 9-15 号原语（如 trade/link/query/commit）会全部塌到 argmax=0 → act 恒 0。
            act = int(np.argmax(ca[:16])) * 10 + int(np.argmax(ca[16:24]))
            ds_norm = np.linalg.norm(np.asarray(dS_slot, np.float32), axis=-1)
            self._o_win_act.append(act)
            self._o_win_ds.append(ds_norm)
            self._o_win_ctx.append(float(rt_vec[0]))
            if p_ctrl is not None:
                self._o_win_pctrl.append(np.asarray(p_ctrl, np.float32).reshape(-1).copy())
            else:
                self._o_win_pctrl.append(np.zeros_like(ds_norm, dtype=np.float32))
            if len(self._o_win_act) > 128:
                self._o_win_act.pop(0)
                self._o_win_ds.pop(0)
                self._o_win_ctx.pop(0)
                self._o_win_pctrl.pop(0)
            if (len(self._o_win_act) >= self.O_CMI_N
                    and self.tick % self.O_CMI_EVERY == 0):
                from . import o_gate as _og
                ds_mat = np.stack([np.asarray(x, np.float32) for x in self._o_win_ds], axis=0)
                rr = _og.o_cmi_gate(
                    self._o_win_act, ds_mat, self._o_win_ctx,
                    rng=np.random.default_rng(self.tick))
                self.o_cmi = {
                    "fired": bool(rr["fired"]),
                    "p_gate": float(rr["p_gate"]),
                    "sig": [int(x) for x in np.where(rr["sig"])[0]],
                    "tick": int(self.tick),
                }
                pc_mean = (
                    np.mean(np.stack([np.asarray(x, np.float32) for x in self._o_win_pctrl], axis=0), axis=0)
                    if self._o_win_pctrl else None
                )
                ra = _og.o_agency_gate(
                    ds_mat, self._o_win_act, p_ctrl=pc_mean,
                    n_perm=100, alpha=0.05, seed=int(self.tick))
                self.o_agency = {
                    "fired": bool(ra["fired"]),
                    "p_gate": float(ra["p_gate"]),
                    "slots": list(ra["slots"]),
                    "score": [float(x) for x in ra["score"]],
                    "tick": int(self.tick),
                }
        except Exception:                                  # noqa: BLE001
            pass

    def observe(self, enc: dict, c_a=None, *, expose: float | None = None) -> dict:
        """一帧观测 → W/S/O 三视图 + 活体状态推进（确定性；B=1）。

        enc: {X[N,32], mask[N], Delta_O[N], b4_field[3]?}
        c_a: float32[64]（或 enc["c_a"]）
        expose: 本段暴露度（缺省 = seg_tick / horizon，对应离线 t/L 口径）
        """
        if c_a is None and isinstance(enc, dict):
            c_a = enc.get("c_a")
        if c_a is None:
            raise ValueError("c_a is required")
        frame = _as_frame(enc)
        ca = np.asarray(c_a, dtype=np.float32).reshape(-1)
        if ca.shape[0] != _tr.CA_DIM_V4:
            raise ValueError(f"c_a must have dim {_tr.CA_DIM_V4}")
        ca_b = ca[None, :]

        s_hat_in = (np.zeros((1, _tr.M_SLOTS_V4, _tr.D_SLOT_V4), np.float32)
                    if self.shat_mode == "reset" or self.S_hat is None
                    else self.S_hat[None].astype(np.float32))
        e = self.rt.encode({"X": frame["X"], "mask": frame["mask"],
                            "Delta_O": frame["Delta_O"], "S_hat": s_hat_in,
                            "b4_field": frame["b4_field"]})
        S, z = e["S"], e["z"]
        w = self.rt.predict(S, z, ca_b)
        dS, dz, logvar = w["dS"], w["dz"], w["logvar"]
        k, v, q = w["k"][0], w["v"][0], w["q"][0]

        # 因果残差：上一拍**纯 W 预测**（z+dz，离线 M=0 口径）与本拍实际 z 的距离
        err_t = (float(np.linalg.norm(z[0] - self._prev_w_z))
                 if self._prev_w_z is not None else 0.0)
        lv = logvar[0]
        sig_cur = np.exp(0.5 * lv).astype(np.float32)
        # 抵消门归一化残差 e_t ∈ [0,1)（用上一拍 σ；与训练 logvar 语义同源）
        e_t = 0.0
        if self._prev_w_z is not None and self._prev_w_sigma is not None:
            try:
                from . import kernel_pred as _kp
                e_t = float(_kp.residual(z[0], self._prev_w_z, self._prev_w_sigma))
            except Exception:                                  # noqa: BLE001
                e_t = 0.0
        # 槽位空间突变残差 e_t_slot ∈ [0,1)（因果 EMA 尺度归一，只用 <t 历史）
        ds_obs_norm = 0.0
        e_t_slot = 0.0
        if self._prev_S is not None:
            ds_obs_norm = float(np.linalg.norm(S[0] - self._prev_S))
            try:
                from . import kernel_pred as _kps
                scale_s = self._ds_scale_ema if self._ds_scale_ema > 1e-6 else None
                e_t_slot = float(_kps.slot_residual(S[0], self._prev_S, scale=scale_s))
            except Exception:                                  # noqa: BLE001
                e_t_slot = 0.0
        rt_vec = self._rt_vec(lv, S[0], dS[0], expose)

        sg = self.rt.s_gauge(S, z, logvar, ca_b, rt_vec[None, :])
        og = self.rt.o_gauge(S, dS, ca_b)

        # Delta 记忆（契约 §3.2 / eval_delta_v4 同口径）
        M = self.M
        read = (M @ q).astype(np.float32)                 # [16]
        delta_read = (read @ self._wq()).astype(np.float32)  # [128]
        z_pred = (z[0] + dz[0] + delta_read).astype(np.float32)
        mk = (M @ k).astype(np.float32)
        innov = float(np.linalg.norm(v - mk) / (np.linalg.norm(v) + 1e-6))
        wrote = bool(self.seg_tick < self.warm or innov > self.kappa)
        if wrote:
            self.M = (M + np.outer(v - mk, k)).astype(np.float32)

        # 活体状态推进
        self.S_hat = ((S[0] + dS[0]).astype(np.float32)
                      if self.shat_mode == "roll"
                      else np.zeros((_tr.M_SLOTS_V4, _tr.D_SLOT_V4), np.float32))
        self.err_ema = self.ema_decay * self.err_ema + (1.0 - self.ema_decay) * err_t
        self.err_prev = err_t
        self._prev_pred_z = z_pred
        # tick=0 没有「上一拍」可比，e_t 是占位 0，不能当真实观测推进环形缓冲。
        # 旧版先赋值 _prev_w_z 再判断 `is not None`，if 恒真 → 假 0 必进 ring，
        # 污染 adaptive_theta 的窗口统计（首拍被当「完美预测」）。
        _has_prev = self._prev_w_z is not None
        _has_prev_s = self._prev_S is not None
        dS_obs = (S[0] - self._prev_S).copy() if _has_prev_s else None
        self._prev_w_z = (z[0] + dz[0]).astype(np.float32)
        self._prev_w_sigma = sig_cur.copy()
        self._prev_S = S[0].copy()
        if _has_prev_s:
            self._ds_scale_ema = (ds_obs_norm if self._ds_scale_ema <= 1e-6
                                  else self.ema_decay * self._ds_scale_ema
                                  + (1.0 - self.ema_decay) * ds_obs_norm)
            self._ets_ring.append(float(e_t_slot))
            if len(self._ets_ring) > 256:
                self._ets_ring = self._ets_ring[-256:]
            try:
                from . import kernel_pred as _kp3
                self.theta_slot = float(_kp3.adaptive_theta(self._ets_ring))
            except Exception:                                  # noqa: BLE001
                pass
        if _has_prev:
            self._et_ring.append(float(e_t))
            if len(self._et_ring) > 256:
                self._et_ring = self._et_ring[-256:]
            try:
                from . import kernel_pred as _kp2
                self.theta_cancel = float(_kp2.adaptive_theta(self._et_ring))
            except Exception:                                  # noqa: BLE001
                pass
        cusum_alarm_z, cusum_stat_z = False, 0.0
        cusum_alarm_s, cusum_stat_s = False, 0.0
        if _has_prev:
            cusum_alarm_z, cusum_stat_z = self._cusum_z.update(float(e_t))
        if _has_prev_s:
            cusum_alarm_s, cusum_stat_s = self._cusum_s.update(float(e_t_slot))
        self.tick += 1
        self.seg_tick += 1

        sigma = np.exp(0.5 * logvar[0]).astype(np.float32)
        w_view = {
            "z": z[0].copy(), "S": S[0].copy(),
            "dS": dS[0].copy(), "dz": dz[0].copy(),
            "logvar": lv.copy(), "sigma_hat": sigma,
            "z_next_hat": z_pred, "z_plus_dz": (z[0] + dz[0]).astype(np.float32),
            "k": k.copy(), "v": v.copy(), "q": q.copy(),
            "read": read, "delta_read": delta_read,
            "innov": innov, "wrote": wrote, "residual": err_t,
            "e_t": float(e_t), "theta_cancel": float(self.theta_cancel),
            "e_t_slot": float(e_t_slot), "theta_slot": float(self.theta_slot),
            "slot_obs_delta": float(ds_obs_norm),
            "cusum_alarm_z": bool(cusum_alarm_z),
            "cusum_stat_z": float(cusum_stat_z),
            "cusum_alarm_s": bool(cusum_alarm_s),
            "cusum_stat_s": float(cusum_stat_s),
        }
        p_ctrl_sig = _sigmoid(sg["p_ctrl"][0])
        s_view = {
            "p_ctrl": p_ctrl_sig,
            "p_effect": float(_sigmoid(sg["p_effect"][0])),
            "e_q50": float(sg["e_q50"][0]), "e_q90": float(sg["e_q90"][0]),
            "p_reliable": float(_sigmoid(sg["p_reliable"][0])),
            "p_drift": float(_sigmoid(sg["p_drift"][0])),
        }
        o_view = {"p_agent": _sigmoid(og["p_agent"][0])}
        _ok, _why, info = self.rt.validation()
        if dS_obs is not None:
            self._o_gate_tick(ca, dS_obs, rt_vec, p_ctrl=p_ctrl_sig)
        return {
            "W": w_view, "S": s_view, "O": o_view,
            "rt": rt_vec, "tick": self.tick,
            "o_cmi": self.o_cmi,
            "o_agency": self.o_agency,
            "shat_mode": self.shat_mode,
            "epoch_id": str(info.get("epoch_id") or ""),
        }


__all__ = ["SHAT_MODES", "ViewBoard"]
