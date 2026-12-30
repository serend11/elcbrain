"""预测器官：可替换的一步世界模型。

设计约束：
- 调用方只认 `predict_step()`，不认具体实现；
- 顺序是「神经优先，规则兜底」：ONNX 可用就走 TRACE，否则退回 worldmodel.step；
- 任何异常/超时都降级，不让预测失败影响主循环；
- 不写事实，只返回 Prediction，由调用方决定要不要进 prediction 表。

运行时细节（session / schema / done 校准 / 扣费 / 稀疏槽位）在
`trace_runtime.py`；本文件只管“用哪个预测器、怎么降级、怎么统计”
（Brooks-Lint W1 的职责拆分）。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
from pathlib import Path
from typing import Any, Protocol

from .trace_runtime import (MODEL_PATH, TraceRuntime, charge, schema_ok,
                            shift_prob, sparse)

TIMEOUT_MS = 20.0          # 旧 v3 遗留路径（SSOT §9；M4 单步超时即降级）
# V2b 双轨预算（SSOT §9）：轨道 A 水下静默 ≤10ms；轨道 B 水上点火 ≤25ms；
# 独立计时、独立统计、独立告警，不计入 P0 的 predictor 超时告警。
TRACK_A_TIMEOUT_MS = 10.0
TRACK_B_TIMEOUT_MS = 25.0
TRACK_TIMEOUT_MS = {"A": TRACK_A_TIMEOUT_MS, "B": TRACK_B_TIMEOUT_MS}

# 进程内统计（任务书 §17.1）。只保留最近 500 次前向的延迟。
_STATS: dict = {"n": 0, "ok": 0, "degraded": 0, "timeout": 0, "error": 0,
                "lat": [], "conf_by_world": {},
                "tracks": {"A": {"n": 0, "ok": 0, "degraded": 0,
                                 "timeout": 0, "error": 0, "lat": []},
                           "B": {"n": 0, "ok": 0, "degraded": 0,
                                 "timeout": 0, "error": 0, "lat": []}}}


def _budget_ms(track: str | None) -> float:
    if track is None:
        return TIMEOUT_MS
    return float(TRACK_TIMEOUT_MS.get(str(track).upper(), TIMEOUT_MS))


def _stat(*, ok: bool = False, degraded: bool = False, timeout: bool = False,
          error: bool = False, ms: float | None = None,
          conf: float | None = None, world: str | None = None,
          track: str | None = None) -> None:
    if track is not None:
        tk = _STATS.setdefault("tracks", {}).setdefault(
            str(track).upper(), {"n": 0, "ok": 0, "degraded": 0,
                                 "timeout": 0, "error": 0, "lat": []})
        tk["n"] += 1
        if ok:
            tk["ok"] += 1
        if degraded:
            tk["degraded"] += 1
        if timeout:
            tk["timeout"] += 1
        if error:
            tk["error"] += 1
        if ms is not None:
            tk["lat"].append(float(ms))
            del tk["lat"][:-500]
        return                      # 独立账本：不进 P0 predictor 全局计数
    _STATS["n"] += 1
    if ok:
        _STATS["ok"] += 1
    if degraded:
        _STATS["degraded"] += 1
    if timeout:
        _STATS["timeout"] += 1
    if error:
        _STATS["error"] += 1
    if ms is not None:
        _STATS["lat"].append(float(ms))
        del _STATS["lat"][:-500]
    if conf is not None:
        _STATS["conf_by_world"][str(world or "")] = float(conf)


def last_confidence(world: str | None = None) -> float | None:
    """最近一次成功前向的置信度（任务书 M5）。

    按世界分开存：多世界并发时**不猜**（返回 None），调用方回到原 uncertainty。
    """
    d = _STATS.get("conf_by_world") or {}
    if world is not None:
        return d.get(str(world))
    if len(d) == 1:
        return next(iter(d.values()))
    return None


def _pct(vals: list, q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return round(float(s[min(len(s) - 1, int(q * len(s)))]), 3)


@dataclass
class Prediction:
    entities: Any = None
    reward: float = 0.0
    done: bool | None = None
    confidence: float = 0.0
    source: str = ""
    degraded: bool = False
    payload: dict = field(default_factory=dict)
    # 世界与分布标记：上层按 world 分组评估，越界的世界不许拉低全局健康度。
    world: str = ""
    in_distribution: bool = False
    quantized: bool = False


class Predictor(Protocol):
    name: str

    def available(self) -> bool: ...

    def step(self, k=None, state=None, action=None, **kw) -> Prediction | None: ...


class HeuristicPredictor:
    """规则/检索版：包装已有的 worldmodel.step，永远是最后一道兜底。"""

    name = "heuristic"

    def available(self) -> bool:
        return True

    def step(self, k=None, state=None, action=None, **kw) -> Prediction | None:
        if k is None:
            return None
        from . import worldmodel

        out = worldmodel.step(k, state=state, action=getattr(action, "name", action), **kw)
        return Prediction(entities=out.get("next"),
                          confidence=float(out.get("p") or 0.0),
                          source=self.name,
                          payload=out)


def _v4_dec(out: dict, impl: str) -> dict:
    """v4 四 ONNX / z_det 输出 → OnnxPredictor 读侧统一的 dec 字典。

    四 ONNX 只出中性潜空间输出（S/z/dS/dz/logvar/...，无 reward/done 头）：
    这里给中性 reward=0 / done=0.5，置信度由 sigma=exp(0.5*logvar) 导出
    （calibration 之前保持确定）；S/O 视图由 `wso_views.ViewBoard` 读取。
    """
    z = np.asarray(out.get("z"), dtype=np.float32).reshape(-1)
    zn = np.asarray(out.get("z_next_hat"), dtype=np.float32).reshape(-1)
    sig = out.get("sigma_hat")
    if sig is None and out.get("logvar") is not None:
        sig = np.exp(0.5 * np.asarray(out["logvar"], dtype=np.float32))
    sig = np.zeros((0,), np.float32) if sig is None else np.asarray(sig, np.float32).reshape(-1)
    conf = (float(np.exp(-float(np.mean(np.abs(sig)))))
            if sig.size else 0.0)
    conf = max(0.0, min(1.0, conf))
    return {
        "entities": None, "agent": None, "reward": 0.0, "done": 0.5,
        "confidence": conf, "next": zn, "z": z,
        "sigma_hat": sig,
        "logvar": out.get("logvar"),
        "delta_hat": out.get("dz") if out.get("dz") is not None else out.get("delta_hat"),
        "slots": out.get("S") if out.get("S") is not None else out.get("slots"),
        "delta_slots": out.get("dS"),
        "slot_mask": out.get("slot_mask"),
        "proto_ids": out.get("proto_ids"),
        "world": "", "primitive": str(impl or "v4"),
        "encoder_impl": str(out.get("encoder_impl") or impl or ""),
        "epoch_id": str(out.get("epoch_id") or ""),
    }


class _DispatcherRuntime:
    """把 PredictorDispatcher 包成 OnnxPredictor 期望的 rt 接口。

    - 默认路径（path=None）：v4 校验通过 → v4；否则 v3；否则 z_det；
      与 trace_runtime.model_z_dim() 同源（_resolve_impl）。
    - 显式 path（旧 API）：只当 v3 路径用（v4 禁用），保持旧测试/调用兼容。
    - infer(enc, k=..., world=...) 返回 (dec, latency_ms)；FakeRT 等旧 rt
      不支持 k/world（supports_kw 缺省 False），调用方会退回 infer(enc)。
    """

    supports_kw = True

    def __init__(self, path=None):
        from .trace_runtime import PredictorDispatcher
        if path is not None:
            p = Path(path)
            self.dispatcher = PredictorDispatcher(
                model_dir=p.with_name("__no_v4_bundle__"), v3_path=p)
        else:
            self.dispatcher = PredictorDispatcher()
        self.path = self.dispatcher.v3.path

    def available(self) -> bool:
        return self.dispatcher.resolve()["impl"] in ("v4", "v3")

    def prepare(self) -> None:
        d = self.dispatcher
        impl = d.resolve()["impl"]
        try:
            if impl == "v4":
                # 四个 ONNX 会话 + readout_next 权重都进预热：首拍建会话的
                # 冷耗时不算进 `TIMEOUT_MS`（否则首拍必判超时降级 → None）。
                for _nm in ("enc", "w_pred", "s_gauge", "o_gauge"):
                    try:
                        d.v4.session(_nm)
                    except Exception:                  # noqa: BLE001
                        pass
                try:
                    from . import readout_next as _rn
                    _rn.ReadoutNext().load()
                except Exception:                      # noqa: BLE001
                    pass
            elif impl == "v3":
                d.v3.prepare()
        except Exception:                                  # noqa: BLE001
            pass

    def session(self):
        impl = self.dispatcher.resolve()["impl"]
        if impl == "v4":
            return self.dispatcher.v4.session("enc")
        return self.dispatcher.v3.session()

    def done_shift(self) -> float:
        if self.dispatcher.resolve()["impl"] == "v3":
            try:
                return float(self.dispatcher.v3.done_shift())
            except Exception:                              # noqa: BLE001
                return 0.0
        return 0.0

    def infer(self, enc: dict, *, k=None, world: str = ""):
        t0 = time.perf_counter()
        r = self.dispatcher.infer(enc, k=k, world=world)
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        impl = r.get("impl")
        out = r.get("out")
        if impl in ("v4", "z_det") and isinstance(out, dict):
            return _v4_dec(out, str(impl)), ms
        return out, ms


_RN_SINGLETON: dict = {}


def _readout_next_out(enc: dict, dec: dict) -> dict | None:
    """v4 dec + 令牌帧 → 下一拍实体/位置读出（契约 §10；失败/缺文件 → None）。

    `z_pred` 用 `z+dz`（离线训练 M=0 口径）；契约 §10.7.3 的 Delta 记忆项
    （+ read@Wq_z）尚未纳入——加它会与训练口径不一致，待契约修订，不擅自改。
    """
    try:
        from . import readout_next as _rn
        S = dec.get("slots")
        dS = dec.get("delta_slots")
        zn = dec.get("next")
        if S is None or dS is None or zn is None:
            return None
        r = _RN_SINGLETON.get("r")
        if r is None or str(r.path) != str(_rn.ReadoutNext().path):
            r = _rn.ReadoutNext()
            _RN_SINGLETON["r"] = r
        if not r.available():
            return None
        out = r.forward(enc["X"], np.asarray(S, np.float32) + np.asarray(dS, np.float32), zn)
        if out is None:
            return None
        keys = list(enc.get("v4_keys") or [])
        mask = np.asarray(enc.get("mask"), np.float32).reshape(-1)
        n = int(np.asarray(out["pos_next"]).shape[0])
        if len(keys) < n:
            keys += [""] * (n - len(keys))
        return {
            "keys": keys[:n],
            "mask": [float(x) for x in mask[:n]],
            "present": [float(x) for x in out["present"][:n]],
            "move": [float(x) for x in out["move"][:n]],
            "pos_next": [[float(a), float(b)] for a, b in out["pos_next"][:n]],
            "cur_pos": [[float(a), float(b)]
                        for a, b in np.asarray(enc["X"], np.float32)[0, :n, 0:2]],
            "move_thr": float(out["move_thr"]),
            "d_thr": 0.1,
        }
    except Exception:                                      # noqa: BLE001
        return None


class OnnxPredictor:
    """TRACE W 的位置：模型产物与 onnxruntime 都在才启用。

    参与判定是**能力制**（`trace_adapter.supports`）：只要这个世界能被投影成
    实体槽，W/S/O 就参与；不是「在不在白名单里」。文本/记忆类调用没有实体
    状态，这里返回 None，由 heuristic 接手——不做“半个预测”。

    不认世界：`TraceRuntime.infer` 的 gid 恒为 -1（零世界嵌入）。一次前向同时
    给出 next/reward/done 与共享 latent z，S/O 直接用同一个 z（见 v289）。

    done 校准：只有 `trace_eval.json` 记录的 `model_sha256` 与当前 onnx
    一致时才应用（见 trace_runtime），模型换了自动失效。
    """

    name = "trace-onnx"

    def __init__(self, path: Path | None = None):
        self.rt = _DispatcherRuntime(path)

    @property
    def path(self) -> Path:
        return self.rt.path

    def available(self) -> bool:
        return self.rt.available()

    def applicable(self, state=None, world=None, **kw) -> bool:
        """这条调用是否真的该由 W 接手（文本/无实体投影的世界不算降级）。"""
        from . import trace_adapter as ta
        return bool(isinstance(state, dict) and state and ta.supports(world))

    def prepare(self) -> None:
        """预热 session：首次建会话的耗时不算进 20ms 超时。"""
        self.rt.prepare()

    def _apply_readouts(self, k, dec: dict, off, done_prob: float,
                        agent_world, readout: bool = True,
                        world: str = "") -> tuple:
        """共用读侧后处理：fast_weight 在线修正与 latent_readout。

        readout=False 时跳过 latent_readout：它会把这一步的预测**写进检索库**
        （`latent_readout.bank`），只对"真实发生的一步"成立。候选预演
        （precompute）是假设，不许入账，否则库里全是没发生的状态。
        """
        next_latent = None
        _w_eff = str(world or dec.get("world") or "")
        if k is not None:
            try:
                from . import fast_weight
                fw = fast_weight.of(k)
                if fw is not None and dec.get("next") is not None:
                    base_next = np.asarray(dec["next"], dtype=np.float32)
                    # Phase F3' + P1.4：先施加潜空间/分桶慢修正；仅当快权重与当前慢权重同纪元时才叠加（防双重计数）
                    W_proto, _pver = None, None
                    try:
                        from . import latent_readout as _lrp
                        W_proto, _pver = _lrp.deep_readout(
                            k, _w_eff or None, z=base_next)
                        if W_proto is not None:
                            bb = base_next.reshape(-1)[:_lrp.ZDIM]
                            if bb.shape[0] == _lrp.ZDIM:
                                base_next = (bb + bb @ W_proto).astype(np.float32)
                            else:
                                W_proto = None
                    except Exception:
                        W_proto, _pver = None, None
                    if W_proto is not None:
                        if _pver is not None and fw.epoch_id == _pver:
                            next_latent = fw.apply(base_next)
                        else:
                            next_latent = base_next
                    else:
                        next_latent = fw.apply(base_next)
            except Exception:
                next_latent = None
        ents, agent_crop, agent_world_out, reward, done_out, ro_info = (
            dec["entities"], dec["agent"], agent_world, float(dec["reward"]),
            done_prob, None)
        # Phase F3'（破 B1 + L0.5/L3 死锁）：外置纯 NumPy 双时标价值读出头 V(z)。
        # 纯读不写检索库（readout=False 的候选预演同样生效），且冷启动 n < VH_MIN_N
        # 时返回 None 保持逐位零漂移；一旦积累真实步骤经验，立刻让快权重与
        # 慢巩固改变下一拍候选打分。
        if k is not None and next_latent is not None:
            try:
                from . import fast_weight as _fwv
                vh = _fwv.value_head_of(k)
                v_est = vh.predict(next_latent)
                if v_est is not None:
                    alpha = min(0.75, float(vh.n) / (float(vh.n) + 12.0))
                    if bool(np.any(vh.w_slow)):
                        alpha = max(0.50, alpha)
                    reward = float((1.0 - alpha) * reward + alpha * float(v_est))
            except Exception:
                pass
        if readout and k is not None:
            vh_reward = reward
            dec_ro = dec if (not _w_eff or dec.get("world")) else {**dec, "world": _w_eff}
            try:
                from . import latent_readout as _lr
                (ents, agent_crop, agent_world_out, lr_reward, done_out,
                 ro_info) = _lr.apply_to_prediction(
                    k, dec_ro, off, done_prob, agent_world)
                if isinstance(ro_info, dict) and ro_info.get("applied"):
                    reward = lr_reward
                else:
                    reward = vh_reward
            except Exception:
                ents, agent_crop, agent_world_out, reward, done_out, ro_info = (
                    dec["entities"], dec["agent"], agent_world,
                    vh_reward, done_prob, None)
        return (next_latent, ents, agent_crop, agent_world_out, reward,
                done_out, ro_info)

    def infer_encoded(self, enc: dict, *, k=None, world: str = "",
                      action: str = "", readout: bool = True,
                      track: str | None = None) -> dict | None:
        """对已编码输入走统一 ONNX 前向通道（含 fast_weight 与统计账本，不重复扣预算）。

        readout=False：候选预演用，不写读侧检索库（见 `_apply_readouts`）。
        """
        if not self.available() or not isinstance(enc, dict):
            return None
        try:
            self.prepare()
        except Exception:
            pass
        t0 = time.perf_counter()
        err = False
        dec = None
        latency_ms = 0.0
        try:
            if getattr(self.rt, "supports_kw", False):
                dec, latency_ms = self.rt.infer(enc, k=k, world=world)
            else:
                dec, latency_ms = self.rt.infer(enc)
        except Exception:
            dec = None
            err = True
        ms = (time.perf_counter() - t0) * 1000.0
        timed = ms > _budget_ms(track)
        conf = (float(dec.get("confidence"))
                if isinstance(dec, dict) and dec.get("confidence") is not None
                else None)
        _stat(ok=(dec is not None and not timed),
              degraded=(dec is None and not timed and not err),
              timeout=timed, error=err, ms=ms, conf=conf, world=world,
              track=track)
        if timed or dec is None:
            return None
        done_raw = float(dec["done"])
        done_prob = shift_prob(done_raw, self.rt.done_shift())
        off = enc.get("offset")
        agent_world = dec["agent"]
        if dec.get("agent") is not None and off is not None:
            from . import trace_adapter as ta
            agent_world = ta.crop_to_world(dec["agent"], off)
        next_latent, _ents, _acrop, _aw, reward, done_out, ro_info = \
            self._apply_readouts(k, dec, off, done_prob, agent_world,
                                 readout=readout,
                                 world=str(world or dec.get("world") or ""))
        return {
            "reward": float(reward),
            "done_prob": float(done_out),
            "confidence": float(dec.get("confidence") or 0.0),
            "latency_ms": latency_ms,
            "next_latent": next_latent,
            "ro_info": ro_info,
            "dec": dec,
        }

    def infer_encoded_batch(self, encs: list[dict], *, k=None, world: str = "",
                            actions: list[str] | None = None,
                            readout: bool = False,
                            chunk_size: int = 16,
                            track: str | None = None) -> list[dict | None]:
        """分块批量前向（P0.2）：单条或无 infer_batch 时退回 infer_encoded。"""
        if not encs:
            return []
        if len(encs) <= 1 or not hasattr(self.rt, "infer_batch"):
            return [
                self.infer_encoded(
                    e, k=k, world=world,
                    action=(actions[i] if actions and i < len(actions) else ""),
                    readout=readout, track=track,
                )
                for i, e in enumerate(encs)
            ]
        if not self.available():
            return [None] * len(encs)
        try:
            self.prepare()
        except Exception:
            pass
        step = max(1, int(chunk_size))
        out: list[dict | None] = []
        done_shift: float | None = None
        for start in range(0, len(encs), step):
            sub_encs = encs[start:start + step]
            t0 = time.perf_counter()
            err = False
            decs = None
            latency_ms = 0.0
            try:
                decs, latency_ms = self.rt.infer_batch(sub_encs, decode_full=readout)
            except Exception:
                decs = None
                err = True
            ms = (time.perf_counter() - t0) * 1000.0
            timed = ms > _budget_ms(track)
            per_ms = ms / len(sub_encs)
            if timed or decs is None:
                for _ in sub_encs:
                    _stat(ok=False, degraded=(decs is None and not timed and not err),
                          timeout=timed, error=err, ms=per_ms, conf=None,
                          world=world, track=track)
                    out.append(None)
                continue
            if done_shift is None:
                done_shift = self.rt.done_shift()
            per_lat = float(latency_ms) / len(sub_encs)
            for enc, dec in zip(sub_encs, decs):
                conf = (float(dec.get("confidence"))
                        if isinstance(dec, dict) and dec.get("confidence") is not None
                        else None)
                _stat(ok=isinstance(dec, dict),
                      degraded=(dec is None),
                      timeout=False, error=False, ms=per_ms, conf=conf,
                      world=world, track=track)
                if not isinstance(dec, dict):
                    out.append(None)
                    continue
                done_raw = float(dec["done"])
                done_prob = shift_prob(done_raw, done_shift)
                off = enc.get("offset")
                agent_world = dec.get("agent")
                if agent_world is not None and off is not None:
                    from . import trace_adapter as ta
                    agent_world = ta.crop_to_world(agent_world, off)
                next_latent, _ents, _acrop, _aw, reward, done_out, ro_info = \
                    self._apply_readouts(k, dec, off, done_prob, agent_world,
                                         readout=readout,
                                         world=str(world or dec.get("world") or ""))
                out.append({
                    "reward": float(reward),
                    "done_prob": float(done_out),
                    "confidence": float(dec.get("confidence") or 0.0),
                    "latency_ms": per_lat,
                    "next_latent": next_latent,
                    "ro_info": ro_info,
                    "dec": dec,
                })
        return out

    def step(self, k=None, state=None, action=None, world=None, sem=None,
             **kw) -> Prediction | None:
        from . import trace_adapter as ta

        if not self.available() or not ta.supports(world):
            return None
        # 模型层不认识任何具体世界：语义由调用方（世界）传入。
        # 缺 sem 就退回 heuristic，而不是在这里 import 具体世界（DIP）。
        if sem is None or not isinstance(state, dict):
            return None
        try:
            enc = ta.encode(state, str(action or ""), world=str(world), sem=sem,
                            affordances=kw.get("affordances"))
        except ta.AdapterError:
            return None
        ok, why = ta.gate(str(world), enc["stats"]["n_kept"],
                          (int(enc["sz"][0]), int(enc["sz"][0])))
        if not ok:
            return None
        try:
            # 一次前向：next/reward/done 与共享 z 都出自 gid=-1 的同一口径
            # （器官不认世界，见 trace_runtime.infer）。
            dec, latency_ms = self.rt.infer(enc)
        except Exception:
            return None

        done_raw = float(dec["done"])
        done_prob = shift_prob(done_raw, self.rt.done_shift())
        off = enc.get("offset")           # gomoku 全盘编码：没有裁剪窗口
        agent_world = (ta.crop_to_world(dec["agent"], off)
                       if dec["agent"] is not None and off is not None
                       else dec["agent"])
        # “下一格在哪”：15×15 空间头 → 用 g 的空位掩码后取 argmax（(x, y) 世界坐标）。
        # 没有 agent 的世界（gomoku/sudoku）用这条口径进 predict 台账。
        pred_cell = None
        cp = dec.get("cell_pred") if isinstance(dec, dict) else None
        if cp is not None:
            logits = np.array(cp, dtype=np.float32)
            g0 = enc.get("g")
            if g0 is not None:
                occ = np.asarray(g0)[0, 0] > 0.5
                if occ.shape == logits.shape:
                    logits = np.where(occ, -1e9, logits)
            y, x = np.unravel_index(int(np.argmax(logits)), logits.shape)
            pred_cell = (int(x), int(y))
        charge(k)
        # 刀2/刀3 读侧后处理：fast_weight 修正 + latent_readout。
        next_latent, ents, agent_crop, agent_world, reward, done_prob, ro_info = \
            self._apply_readouts(k, dec, off, done_prob, agent_world,
                                 world=str(world or dec.get("world") or ""))
        # 逐候选「预测状态变化」读数已随刀5 删除（决策不再读 W）。
        payload = {"world": str(world), "action": str(action or ""),
                   "primitive": dec["primitive"],
                   "done_prob": done_prob,
                   "done_prob_raw": done_raw,
                   "agent_crop": agent_crop,
                   "agent_world": agent_world,
                   "pred_cell": pred_cell,
                   "offset": off,
                   "slots_in": sparse(enc["s"], enc["m"]),
                   "sem": [int(enc["eff"][0]), int(enc["sel"][0]),
                           int(enc["arg"][0])],
                   "latency_ms": latency_ms,
                   "next_latent": next_latent,
                   **enc["stats"]}
        # 共享 latent：S/O 两个头的输入。z 与上面的 next/reward 出自同一次
        # 前向（gid=-1，器官不认世界），这里只是把它带出去，不改既有字段语义。
        if dec.get("z") is not None:
            payload["z"] = dec["z"]
            payload["z_gid"] = dec.get("z_gid", -1)
        # V3 契约 §10：下一拍实体/位置读出（仅 v4 令牌帧 + 权在岗；不加载则逐位不变）
        if dec.get("encoder_impl") == "enc_v4" and enc.get("X") is not None:
            rn = _readout_next_out(enc, dec)
            if rn is not None:
                payload["readout_next"] = rn
        if ro_info is not None:            # 只在读侧真的介入时加键（默认关 → 无键）
            payload["latent_readout"] = ro_info
        return Prediction(
            entities={"entities": ents, "agent": agent_world},
            reward=reward,
            done=bool(done_prob >= 0.5),
            confidence=float(dec["confidence"]),
            source=self.name,
            world=str(world),
            in_distribution=True,
            quantized=True,
            payload=payload,
        )


def resolve() -> list[Predictor]:
    return [OnnxPredictor(), HeuristicPredictor()]


def predict_step(state=None, action=None, *, k=None, predictors=None, **kw) -> Prediction:
    """按顺序尝试；第一个给出结果的就是本次预测。

    M4：单次调用 >20ms → 丢弃并计数，继续下一个（不让一拍被拖死）。
    只有**适用**的预测器才计入 degraded_rate；文本状态不算 W 失败。
    """
    world = kw.get("world")
    for p in predictors if predictors is not None else resolve():
        if not p.available():
            continue
        if hasattr(p, "applicable") and not p.applicable(state=state, world=world):
            continue
        if hasattr(p, "prepare"):
            try:
                p.prepare()
            except Exception:
                pass
        if p.name == "heuristic":
            try:
                out = p.step(k=k, state=state, action=action, **kw)
            except Exception:
                out = None
            if out is not None:
                return out
            continue
        t0 = time.perf_counter()
        err = False
        try:
            out = p.step(k=k, state=state, action=action, **kw)
        except Exception:
            out = None
            err = True
        ms = (time.perf_counter() - t0) * 1000.0
        timed = ms > TIMEOUT_MS
        _stat(ok=out is not None, degraded=(out is None and not timed and not err),
              timeout=timed, error=err, ms=ms,
              conf=(out.confidence if out is not None else None), world=world)
        if timed:
            continue
        if out is not None:
            return out
    return Prediction(source="none", degraded=True)


def trace_step(state=None, action=None, *, k=None, world=None, sem=None,
               predictors=None) -> Prediction | None:
    """只问神经器官；不可用/越界/异常 → None（**绝不**回退 heuristic）。

    第 3 步的世界闭环用它：世界转移必须由 W 自己的预测对账，混进规则预测
    会把“模型误差”和“规则复制”搅在一起。
    """
    for p in (predictors if predictors is not None else resolve()):
        if p.name == "heuristic" or not p.available():
            continue
        if hasattr(p, "applicable") and not p.applicable(state=state, world=world):
            continue
        if hasattr(p, "prepare"):
            try:
                p.prepare()
            except Exception:
                pass
        t0 = time.perf_counter()
        err = False
        try:
            out = p.step(k=k, state=state, action=action, world=world, sem=sem)
        except Exception:
            out = None
            err = True
        ms = (time.perf_counter() - t0) * 1000.0
        timed = ms > TIMEOUT_MS
        _stat(ok=out is not None, degraded=(out is None and not timed and not err),
              timeout=timed, error=err, ms=ms,
              conf=(out.confidence if out is not None else None), world=world)
        if timed:
            continue
        if out is not None:
            return out
    return None


def status(predictors=None, k=None) -> dict:
    """给 /api/diag 用：谁在岗、延迟、降级率、schema 是否对齐（§17.1）。

    k 给出时附带影子对照裁决（kv `trace.eval`）：精度不达标 → degraded。
    """
    ps = predictors if predictors is not None else resolve()
    n = int(_STATS["n"])
    out = {"active": next((p.name for p in ps if p.available()), "none"),
           "candidates": [{"name": p.name, "available": p.available()} for p in ps],
           "degraded": not any(p.available() and p.name != "heuristic" for p in ps),
           "schema_ok": schema_ok(),
           "latency_p50": _pct(_STATS["lat"], 0.50),
           "latency_p95": _pct(_STATS["lat"], 0.95),
           "degraded_rate": round(_STATS["degraded"] / n, 4) if n else 0.0,
           "stats": {"n": n, "ok": int(_STATS["ok"]),
                     "degraded": int(_STATS["degraded"]),
                     "timeout": int(_STATS["timeout"]),
                     "error": int(_STATS["error"])},
           "tracks": {
               tk: {"n": int(v.get("n") or 0), "ok": int(v.get("ok") or 0),
                    "degraded": int(v.get("degraded") or 0),
                    "timeout": int(v.get("timeout") or 0),
                    "error": int(v.get("error") or 0),
                    "latency_p50": _pct(v.get("lat") or [], 0.50),
                    "latency_p95": _pct(v.get("lat") or [], 0.95),
                    "budget_ms": TRACK_TIMEOUT_MS.get(tk)}
               for tk, v in (_STATS.get("tracks") or {}).items()}}
    if not out["schema_ok"]:
        out["degraded"] = True
    if k is not None:
        try:
            ev = json.loads(k.kv_get("trace.eval") or "null")
        except Exception:
            ev = None
    else:
        ev = None
    if not isinstance(ev, dict):        # 没有 kv 时读基准落盘的裁决
        try:
            p = MODEL_PATH.parent / "trace_eval.json"
            ev = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        except Exception:
            ev = None
    if isinstance(ev, dict):
        out["trace_eval"] = ev
        if ev.get("degraded"):
            out["degraded"] = True
    return out
