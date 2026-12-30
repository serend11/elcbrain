"""快权重层：W 表征上的分钟级在线可塑（刀2 / FST 快慢双通道）。

定位
----
· 慢权重 = models/trace_w.onnx（1.33 MB），**只在夜班动**，带版本与锚集；
· 快权重 = 本模块的秩 r 低秩旁路，**在线 LMS**，不落盘、不回放、进程内有效；
· 交错而非串行：白天快权重吸收当下分布，夜班把"被反复验证的增量"蒸馏进慢权重。

为什么是低秩
------------
全量微调需要梯度 + 回放 = 那是"训练"，不是"在世可塑"。
秩 r=8 的 z→z 旁路只有 2*64*8 = 1024 参数，可纯 LMS 闭式更新：
    err = z_target − z_pred          # 预测与实际的差（由惊奇对账提供）
    A += lr * (err ⊗ z_pred) 的低秩投影
不需要反向传播，不需要损失函数，不需要 optimizer。

硬边界（不可越）
----------------
· 只改 z（64 维）上的线性修正，不碰 ONNX 权重、不碰 schema；
· 进程内有效：进程退出即丢弃（这是"在世"，不是"记忆"）；
· 有界：||A||_F 上界 W_MAX，超出按比例缩放（防单次异常经历把表征打飞）；
· 可关：kv `fast_weight.on`（默认 1）—— 生产不留行为开关的纪律见总纲 §2 #1，
  **开发期允许挂，全量通过后必须二选一：转正（删 flag）或连代码删掉。**
"""
from __future__ import annotations

import base64
import json
import math
import time

import numpy as np

RANK = 8                 # 低秩
ZDIM = 64                # 与 trace_w.schema.json 的 z/next 一致
LR = 0.02                # LMS 步长
W_MAX = 2.0              # ||A||_F 上界（防打飞）
DECAY = 0.995            # 每步遗忘：快权重不该长期保留（那是慢权重的活）
MIN_N = 16               # 少于这个样本数不更新（噪声期不动）
SNAPSHOT_KEY = "fast_weight.snapshot"
SNAPSHOT_TTL_S = 1800    # 派生缓存 TTL：30 分钟；跨世界自动失效
VH_MIN_N = 4             # 外置双时标价值头冷启动门槛（<4 保持零漂移）
VH_LR = 0.08
VH_DECAY = 0.995
VH_W_MAX = 2.5


class FastWeight:
    """z → z 的低秩在线修正。U:(ZDIM,RANK) V:(ZDIM,RANK)，修正 = U @ V.T。"""

    def __init__(self, rank: int = RANK, zdim: int = ZDIM, lr: float = LR,
                 seed: int = 20261204):
        self.rank, self.zdim, self.lr = rank, zdim, lr
        rs = np.random.default_rng(seed)
        # 小非零初始化：全零会让 LMS 永远起不来（同 E2 候选场冷启动的教训）
        self.U = (rs.standard_normal((zdim, rank)) * 1e-3).astype(np.float32)
        self.V = (rs.standard_normal((zdim, rank)) * 1e-3).astype(np.float32)
        self.n = 0                       # 累计更新次数
        self.err_ema = None              # 误差 EMA（诊断用）
        self.epoch_id: int | None = None

    def reset_for_epoch(self, epoch_id: int, *, seed: int = 20261204) -> None:
        """新慢权重纪元切换：重置在线快权重残差并绑定纪元号（防双重计数）。"""
        rs = np.random.default_rng(seed)
        self.U = (rs.standard_normal((self.zdim, self.rank)) * 1e-3).astype(np.float32)
        self.V = (rs.standard_normal((self.zdim, self.rank)) * 1e-3).astype(np.float32)
        self.n = 0
        self.err_ema = None
        self.epoch_id = int(epoch_id)

    # ── 读：把修正加到 z 上 ──────────────────────────────────
    def apply(self, z: np.ndarray) -> np.ndarray:
        """z: (B, ZDIM) → 修正后的 z。**不改输入**（返回新数组）。"""
        if self.n < MIN_N:               # 冷启动：原样返回，零干扰
            return z
        # 与 delta() 的 A = U Vᵀ 同向：z @ A = (z @ U) @ Vᵀ。
        # 原实现 (z @ V) @ Uᵀ 等于作用 Aᵀ，蒸馏进慢权重时会转置（审查发现）。
        return z + (z @ self.U) @ self.V.T

    # ── 写：一次经历改一点 ───────────────────────────────────
    def update(self, z_pred: np.ndarray, z_true: np.ndarray) -> float:
        """z_pred/z_true: (B, ZDIM)。返回本批平均误差（供惊奇对账复用）。

        纯 LMS、无反向传播：
            err  = z_true − z_pred
            低秩投影后按 lr 累加到 U/V（等价于对 A=UV^T 做一步 rank-r 近似梯度）
        """
        if len(z_pred) == 0:
            return 0.0
        err = (z_true - z_pred).astype(np.float32)
        e = float(np.linalg.norm(err, axis=1).mean())
        self.err_ema = e if self.err_ema is None else 0.9 * self.err_ema + 0.1 * e

        # A = U V.T 上的梯度 g = err.T @ z_pred（与"修正加到 z 上"同向）。
        # 因子按各自范数归一化步长，避免小范数初始化下 LMS 起不来；
        # 偏置全部放在 V 里（U 保持单位范数），尺度不影响 A。
        # 读侧是 z@A，故 dL/dA = zᵀ·err（不是 errᵀ·z；转置会让 LMS 学反方向）。
        g = (z_pred.T @ err) / max(1, len(z_pred))
        self.U += self.lr * (g @ self.V) / max(1e-6, float(np.linalg.norm(self.V)))
        self.V += self.lr * (g.T @ self.U) / max(1e-6, float(np.linalg.norm(self.U)))

        self.n += len(z_pred)
        self._decay()
        self._balance()
        self._clip()
        return e

    def _decay(self) -> None:
        self.U *= DECAY
        self.V *= DECAY

    def _balance(self) -> None:
        """把尺度从 U 挪到 V：A=UV^T 不变，但更新步长不再随因子范数塌缩。"""
        nu = float(np.linalg.norm(self.U))
        if nu > 1e-9:
            self.U /= nu
            self.V *= nu

    def _clip(self) -> None:
        """||A||_F 上界。A = UV^T，||A||_F ≤ ||U||_F * ||V||_F，用后者做便宜上界。

        Phase F2.5 修复（B3）：U 与 V 各乘 sqrt(W_MAX / nrm)，使 A=UV^T 按
        W_MAX / nrm 线性缩放而非平方压缩。
        """
        nrm = float(np.linalg.norm(self.U) * np.linalg.norm(self.V))
        if nrm > W_MAX:
            s = math.sqrt(W_MAX / nrm)
            self.U *= s
            self.V *= s

    # ── 蒸馏导出：给夜班用 ──────────────────────────────────
    def delta(self) -> np.ndarray:
        """当前修正矩阵 A = U @ V.T（夜班蒸馏的输入）。"""
        return self.U @ self.V.T

    def stats(self) -> dict:
        return {"n": self.n, "rank": self.rank, "lr": self.lr,
                "err_ema": None if self.err_ema is None else round(self.err_ema, 5),
                "frob": round(float(np.linalg.norm(self.U) *
                                    np.linalg.norm(self.V)), 5),
                "warm": self.n >= MIN_N}

    def to_dict(self, *, world: str = "") -> dict:
        """导出紧致可重建快照（float16 + base64；仅供短 TTL 在线延续）。"""
        u16 = np.asarray(self.U, dtype=np.float16).tobytes()
        v16 = np.asarray(self.V, dtype=np.float16).tobytes()
        return {
            "v": 1,
            "rank": int(self.rank),
            "zdim": int(self.zdim),
            "lr": float(self.lr),
            "n": int(self.n),
            "err_ema": None if self.err_ema is None else float(self.err_ema),
            "epoch_id": None if self.epoch_id is None else int(self.epoch_id),
            "world": str(world or ""),
            "at": float(time.time()),
            "u_b64": base64.b64encode(u16).decode("ascii"),
            "v_b64": base64.b64encode(v16).decode("ascii"),
        }

    @classmethod
    def from_dict(cls, data: dict) -> FastWeight | None:
        if not isinstance(data, dict):
            return None
        try:
            rank = int(data.get("rank") or RANK)
            zdim = int(data.get("zdim") or ZDIM)
            lr = float(data.get("lr") or LR)
            u_raw = base64.b64decode(str(data["u_b64"]).encode("ascii"))
            v_raw = base64.b64decode(str(data["v_b64"]).encode("ascii"))
            U = np.frombuffer(u_raw, dtype=np.float16).astype(np.float32).reshape(zdim, rank).copy()
            V = np.frombuffer(v_raw, dtype=np.float16).astype(np.float32).reshape(zdim, rank).copy()
        except Exception:                                  # noqa: BLE001
            return None
        if not (np.isfinite(U).all() and np.isfinite(V).all()):
            return None
        fw = cls(rank=rank, zdim=zdim, lr=lr)
        fw.U = U
        fw.V = V
        fw.n = max(0, int(data.get("n") or 0))
        err = data.get("err_ema")
        fw.err_ema = float(err) if err is not None else None
        ep_raw = data.get("epoch_id")
        try:
            fw.epoch_id = int(ep_raw) if ep_raw is not None else None
        except (TypeError, ValueError):
            fw.epoch_id = None
        fw._clip()
        return fw


class ValueHead:
    """外置纯 NumPy 双时标价值读出头（Phase F3'）：V(z) = (w_slow + w_fast)^T φ(z) + b。

    为什么必须外置：
      `models/trace_w.onnx` 内部直出 reward 且无 z 输入端口，导致 fast_weight
      与 deep_consolidate 修改后的 `next_latent` 在 `readout=False`（候选预演）
      时完全无法改变 `wval[aid]`（L0.5 / L3 长期红灯的直接结构死锁）。
    设计纪律：
      · 零 ONNX 修改、零在线反传、零检索库写副作用（候选预演纯读）；
      · 冷启动 n < VH_MIN_N 时 predict() 返回 None（零行为漂移）；
      · 每步真实结算后做一步有界 TD(0)/LMS 更新，立刻影响下一拍候选打分。
    """

    def __init__(self, zdim: int = ZDIM, lr: float = VH_LR,
                 decay: float = VH_DECAY, w_max: float = VH_W_MAX):
        self.zdim = int(zdim)
        self.lr = float(lr)
        self.decay = float(decay)
        self.w_max = float(w_max)
        self.w_slow = np.zeros((self.zdim,), dtype=np.float32)
        self.w_fast = np.zeros((self.zdim,), dtype=np.float32)
        self.bias = 0.0
        self.n = 0
        self._probes: list[tuple[np.ndarray, float]] = []

    def _phi(self, z: np.ndarray) -> np.ndarray | None:
        v = np.asarray(z, dtype=np.float32).reshape(-1)
        if v.shape[0] < self.zdim or not np.isfinite(v[:self.zdim]).all():
            return None
        v = v[:self.zdim]
        nrm = float(np.linalg.norm(v))
        if nrm < 1e-8:
            return v
        return (v / nrm).astype(np.float32)

    def predict(self, z: np.ndarray) -> float | None:
        """纯读预测；冷启动（n < VH_MIN_N 且 w_slow 为零）返回 None。"""
        has_slow = bool(np.any(self.w_slow))
        if self.n < VH_MIN_N and not has_slow:
            return None
        phi = self._phi(z)
        if phi is None:
            return None
        w = self.w_slow + self.w_fast
        val = float(np.dot(w, phi) + self.bias)
        return float(np.clip(val, -2.0, 2.0))

    def update(self, z: np.ndarray, target_reward: float,
               gamma_v_next: float = 0.0) -> float | None:
        """真实一步结算后的有界 TD(0)/LMS 在线更新。返回误差 δ。"""
        phi = self._phi(z)
        if phi is None:
            return None
        try:
            tgt = float(np.clip(float(target_reward) + float(gamma_v_next),
                                -2.0, 2.0))
        except (TypeError, ValueError):
            return None
        cur = float(np.dot(self.w_slow + self.w_fast, phi) + self.bias)
        err = tgt - cur
        self.w_fast = (self.decay * self.w_fast
                       + self.lr * err * phi).astype(np.float32)
        nrm = float(np.linalg.norm(self.w_fast))
        if nrm > self.w_max:
            self.w_fast *= (self.w_max / nrm)
        self.bias = float(np.clip(self.bias + 0.25 * self.lr * err, -1.5, 1.5))
        self.n += 1
        self._probes.append((phi.copy(), float(tgt)))
        if len(self._probes) > 50:
            del self._probes[:-50]
        return round(float(err), 6)

    def anchor_mse(self, probes=None) -> float | None:
        """计算当前价值头在最近探针集上的均方误差（无有效预测返回 None）。"""
        items = self._probes if probes is None else probes
        if not items:
            return None
        sq_errs: list[float] = []
        for item in items:
            try:
                z_p, tgt = item[0], float(item[1])
            except (TypeError, ValueError, IndexError):
                continue
            pred = self.predict(z_p)
            if pred is None:
                continue
            d = float(pred) - tgt
            sq_errs.append(d * d)
        if not sq_errs:
            return None
        return float(sum(sq_errs) / len(sq_errs))

    def snapshot_state(self) -> dict:
        return {
            "zdim": int(self.zdim),
            "w_slow": self.w_slow.copy(),
            "w_fast": self.w_fast.copy(),
            "bias": float(self.bias),
            "n": int(self.n),
        }

    def restore_state(self, snap: dict) -> None:
        if not isinstance(snap, dict):
            return
        if "w_slow" in snap:
            self.w_slow = np.asarray(snap["w_slow"], dtype=np.float32).reshape(self.zdim).copy()
        if "w_fast" in snap:
            self.w_fast = np.asarray(snap["w_fast"], dtype=np.float32).reshape(self.zdim).copy()
        if "bias" in snap:
            self.bias = float(snap["bias"])
        if "n" in snap:
            self.n = max(0, int(snap["n"]))

    def slow_blob(self) -> dict:
        return {
            "zdim": int(self.zdim),
            "bias": round(float(self.bias), 6),
            "w_slow": np.round(self.w_slow, 6).tolist(),
        }

    def load_slow_from_blob(self, blob: dict | None) -> bool:
        if not isinstance(blob, dict) or blob.get("w_slow") is None:
            return False
        try:
            zdim = int(blob.get("zdim") or self.zdim)
            if zdim != self.zdim:
                return False
            ws = np.asarray(blob["w_slow"], dtype=np.float32).reshape(self.zdim).copy()
            bias = float(blob.get("bias") or 0.0)
        except (TypeError, ValueError):
            return False
        if not (np.isfinite(ws).all() and math.isfinite(bias)):
            return False
        nrm = float(np.linalg.norm(ws))
        if nrm > self.w_max:
            ws *= (self.w_max / nrm)
        self.w_slow = ws
        self.bias = float(np.clip(bias, -1.5, 1.5))
        return True

    def consolidate_to_slow(self, alpha: float = 0.25) -> None:
        """夜班巩固：把快价值残差按比例蒸馏进慢权重并衰减快权重。"""
        a = max(0.0, min(1.0, float(alpha)))
        self.w_slow = (self.w_slow + a * self.w_fast).astype(np.float32)
        nrm = float(np.linalg.norm(self.w_slow))
        if nrm > self.w_max:
            self.w_slow *= (self.w_max / nrm)
        self.w_fast *= (1.0 - a)

    def stats(self) -> dict:
        return {
            "n": self.n,
            "warm": self.n >= VH_MIN_N or bool(np.any(self.w_slow)),
            "fast_norm": round(float(np.linalg.norm(self.w_fast)), 5),
            "slow_norm": round(float(np.linalg.norm(self.w_slow)), 5),
            "bias": round(float(self.bias), 5),
        }

    def to_dict(self) -> dict:
        return {
            "zdim": self.zdim,
            "n": int(self.n),
            "bias": float(self.bias),
            "ws_b64": base64.b64encode(
                np.asarray(self.w_slow, dtype=np.float16).tobytes()
            ).decode("ascii"),
            "wf_b64": base64.b64encode(
                np.asarray(self.w_fast, dtype=np.float16).tobytes()
            ).decode("ascii"),
        }

    @classmethod
    def from_dict(cls, data: dict) -> ValueHead | None:
        if not isinstance(data, dict):
            return None
        try:
            zdim = int(data.get("zdim") or ZDIM)
            ws = np.frombuffer(
                base64.b64decode(str(data["ws_b64"]).encode("ascii")),
                dtype=np.float16,
            ).astype(np.float32).reshape(zdim).copy()
            wf = np.frombuffer(
                base64.b64decode(str(data["wf_b64"]).encode("ascii")),
                dtype=np.float16,
            ).astype(np.float32).reshape(zdim).copy()
        except Exception:                                  # noqa: BLE001
            return None
        if not (np.isfinite(ws).all() and np.isfinite(wf).all()):
            return None
        vh = cls(zdim=zdim)
        vh.w_slow = ws
        vh.w_fast = wf
        vh.bias = float(data.get("bias") or 0.0)
        vh.n = max(0, int(data.get("n") or 0))
        return vh


# ── 进程级单例（与 shadow._world_buf 同风格：挂在 kernel 上，不做全局变量）──
def _cur_zdim() -> int:
    """当前生效 latent 维度（v4 manifest 通过 → 128，否则 64；V2b 版本隔离）。"""
    try:
        from . import trace_runtime as _tr
        return int(_tr.model_z_dim())
    except Exception:                                  # noqa: BLE001
        return ZDIM


def of(k) -> FastWeight:
    """取（或建）挂在 kernel 上的快权重（2026-12-11 转正：fast_weight.on 已删）。

    V2b：维度跟当前模型版本（v3=64 / v4=128）；换版即新建实例，旧快照由
    `load_snapshot` 的 zdim 校验拒绝（版本隔离）。
    """
    zdim = _cur_zdim()
    fw = getattr(k, "_fast_weight", None)
    if fw is None or int(getattr(fw, "zdim", 0) or 0) != zdim:
        fw = FastWeight(zdim=zdim)
        setattr(k, "_fast_weight", fw)
    return fw


def value_head_of(k) -> ValueHead:
    """取（或建）挂在 kernel 上的外置双时标价值读出头；首次建时从生效版本加载慢权重。"""
    zdim = _cur_zdim()
    vh = getattr(k, "_value_head", None)
    if vh is None or int(getattr(vh, "zdim", 0) or 0) != zdim:
        vh = ValueHead(zdim=zdim)
        try:
            db = getattr(k, "db", None)
            if db is not None:
                has_tbl = (
                    k._table_exists("param_version")
                    if hasattr(k, "_table_exists")
                    else db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='param_version'"
                    ).fetchone() is not None
                )
                if has_tbl:
                    row = db.execute(
                        "SELECT blob FROM param_version "
                        "WHERE name='trace_w_deep' AND coalesce(rolled_back, 0)=0 "
                        "ORDER BY cast(version AS integer) DESC LIMIT 1"
                    ).fetchone()
                    if row and row[0]:
                        blob = json.loads(row[0])
                        if isinstance(blob, dict) and isinstance(blob.get("value_head"), dict):
                            vh.load_slow_from_blob(blob["value_head"])
        except Exception:                                  # noqa: BLE001
            pass
        setattr(k, "_value_head", vh)
    return vh


def reset(k) -> None:
    """跨世界切换时调用：清空快权重、外置价值头与派生快照（防场景污染）。"""
    setattr(k, "_fast_weight", None)
    setattr(k, "_value_head", None)
    if hasattr(k, "kv_set"):
        try:
            k.kv_set(SNAPSHOT_KEY, "")
        except Exception:                                  # noqa: BLE001
            pass


def save_snapshot(k, world: str = "") -> bool:
    """把已积累的快权重与价值读出头作为可重建派生缓存落 kv（one-shot 进程退出前用）。"""
    if not hasattr(k, "kv_set"):
        return False
    fw = getattr(k, "_fast_weight", None)
    vh = getattr(k, "_value_head", None)
    fw_n = int(getattr(fw, "n", 0) or 0) if fw is not None else 0
    vh_n = int(getattr(vh, "n", 0) or 0) if vh is not None else 0
    has_vh_slow = bool(vh is not None and np.any(vh.w_slow))
    has_fw_epoch = bool(fw is not None and getattr(fw, "epoch_id", None) is not None)
    if fw_n <= 0 and vh_n <= 0 and not has_vh_slow and not has_fw_epoch:
        return False
    try:
        obj = (fw or FastWeight()).to_dict(world=str(world or ""))
        if vh is not None and (vh_n > 0 or bool(np.any(vh.w_slow))):
            obj["vh"] = vh.to_dict()
        payload = json.dumps(obj, ensure_ascii=False)
        k.kv_set(SNAPSHOT_KEY, payload)
        return True
    except Exception:                                      # noqa: BLE001
        return False


def load_snapshot(k, world: str = "") -> FastWeight | None:
    """从派生快照恢复在线快权重与外置价值头（过期或跨世界切换自动作废清零）。"""
    if not hasattr(k, "kv_get"):
        return None
    try:
        raw = k.kv_get(SNAPSHOT_KEY)
        if not raw:
            return None
        data = json.loads(raw)
    except Exception:                                      # noqa: BLE001
        return None
    if not isinstance(data, dict):
        return None
    try:
        age = time.time() - float(data.get("at") or 0.0)
    except (TypeError, ValueError):
        age = float("inf")
    if age < 0 or age > SNAPSHOT_TTL_S:
        reset(k)
        return None
    saved_world = str(data.get("world") or "")
    cur_world = str(world or "")
    if cur_world and saved_world and saved_world != cur_world:
        reset(k)
        return None
    fw = FastWeight.from_dict(data)
    if fw is None or int(fw.zdim) != _cur_zdim():
        reset(k)                       # 旧版维度快照（64d ↔ 128d）失效
        return None
    setattr(k, "_fast_weight", fw)
    if isinstance(data.get("vh"), dict):
        vh = ValueHead.from_dict(data["vh"])
        if vh is not None and int(vh.zdim) == _cur_zdim():
            setattr(k, "_value_head", vh)
    return fw
