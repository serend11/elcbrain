"""S（自我模型）的适配层：dungeon 状态 + 动作 → S.forward 的 7 个输入。

S 与 W 共用实体编码（`trace_adapter.encode_dungeon`），额外需要：
  a[1,3]    [verb, arg, arg2] —— verb 走 core.world.schema.ACTIONS
  avail[1,9] 当前可用 ACTIONS 掩码（**不是全 0**；S 训练时靠它识别新世界）
  persp=0（self）、gate=0、sz=7

`p_success = sigmoid(conf)`。SRuntime 只做 ONNX 前向，不做决策。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    from core.world.schema import ACTION_ID
except ImportError:                       # 测试里 core/ 直接在 sys.path 上
    from world.schema import ACTION_ID    # type: ignore

from . import trace_adapter as ta
from .humility import DomainHumility

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "legacy" / "trace_s.onnx"  # 2026-12-17 归档

# effect → ACTIONS 下标用的 verb 名；none 归 wait（S 训练里的“无动作”）
_EFFECT_VERB = {"translate": "move", "remove": "remove", "toggle": "toggle",
                "place": "place", "swap": "swap", "stack": "place",
                "none": "wait"}


def _affordance_mask(affordances) -> np.ndarray:
    """dungeon affordances → ACTIONS 9 维可用掩码。"""
    mask = np.zeros(9, dtype=np.float32)
    for a in affordances or []:
        base = str(a.get("id") or "").split(":")[0]
        if base == "move":
            mask[ACTION_ID["move"]] = 1.0
        elif base == "pick":
            mask[ACTION_ID["remove"]] = 1.0
        elif base == "attack":
            mask[ACTION_ID["toggle"]] = 1.0
        elif base in ("rest", "exit"):
            mask[ACTION_ID["wait"]] = 1.0
    return mask


def encode(st: dict, sem, aid: str = "", affordances=None,
           offset: tuple[int, int] | None = None) -> dict:
    """dungeon 状态 → S 的 7 路输入（含 W 的 s/m）。"""
    enc = ta.encode_dungeon(st, sem, aid, offset=offset)
    verb = _EFFECT_VERB.get(getattr(sem, "effect", "none"), "wait")
    arg = max(0, min(8, int(round(float(getattr(sem, "arg1", 0.0) or 0.0)))))
    return {
        "s": enc["s"], "m": enc["m"],
        "a": np.array([[ACTION_ID[verb], arg, 0]], dtype=np.int64),
        "avail": _affordance_mask(affordances)[None, :],
        "persp": np.zeros(1, dtype=np.int64),
        "gate": np.zeros((1, 1), dtype=np.float32),
        "sz": np.array([ta.WINDOW], dtype=np.int64),
        "offset": enc["offset"], "meta": enc["meta"], "stats": enc["stats"],
        "verb": verb,
    }


class SRuntime:
    """S 的 ONNX 前向（单线程）。不可用/异常 → None。"""

    _sessions: dict = {}

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else MODEL_PATH
        self.humility = DomainHumility()      # 机制④：进新领域先谦虚（默认 k=50）

    def available(self) -> bool:
        import importlib.util
        return (self.path.exists()
                and importlib.util.find_spec("onnxruntime") is not None)

    def session(self):
        key = (str(self.path), self.path.stat().st_mtime_ns)
        sess = SRuntime._sessions.get(key)
        if sess is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(self.path), sess_options=so,
                                        providers=["CPUExecutionProvider"])
            SRuntime._sessions[key] = sess
        return sess

    def predict(self, enc: dict, n_exposure: float | None = None,
                base: float | None = None) -> dict | None:
        """n_exposure 给了就做机制④收缩（见 humility.py）；不给则原样返回。"""
        if not self.available():
            return None
        try:
            sess = self.session()
            feed = {n: enc[n] for n in ("s", "m", "a", "avail", "persp",
                                        "gate", "sz")}
            raw = sess.run(None, feed)
            out = {o.name: v for o, v in zip(sess.get_outputs(), raw)}
            conf = float(out["conf"].reshape(-1)[0])
            p = 1.0 / (1.0 + np.exp(-conf))
            if n_exposure is not None:
                p = float(self.humility.adjust(p, n_exposure, base))
            return {"p_success": float(p), "conf": conf,
                    "verb_probs": out["verb"][0].tolist(),
                    "effect_prob": float(1.0 / (1.0 + np.exp(-float(
                        out["eff"].reshape(-1)[0])))),
                    "z": out["z"][0].astype(np.float32).tolist()}
        except Exception:
            return None


def bump_exposure(k, world: str) -> int:
    """该世界的暴露次数 +1（机制④的 n）。kv 持久化，失败不影响主流程。"""
    key = f"s.exposure.{world}"
    try:
        n = int(float(k.kv_get(key) or 0)) + 1
        k.kv_set(key, str(n))
        return n
    except Exception:
        return 0


def log_sample(k, aid: str, got: dict, delta: float, world: str | None = None) -> None:
    """把一次 (p_success, 实际 success) 记进 prediction（用于校准）。

    modulate=False：只记账，不释放 DA/NE——这是观测样本，不是决策。
    每 `s.every` 步记一条（默认 5），避免每拍两次 DB 写。
    """
    try:
        every = max(1, int(float(k.kv_get("s.every") or 5)))
    except (TypeError, ValueError):
        every = 5
    n = int(getattr(k, "_s_n", 0)) + 1
    setattr(k, "_s_n", n)
    if world:
        bump_exposure(k, world)
    if n % every:
        return
    try:
        from . import predict
        from .util import now
        r = predict.register(k, f"S: 做「{aid}」会成功", horizon=now(),
                             falsifier="reward<=0 即错",
                             confidence=float(got["p_success"]), basis=[],
                             category="s_world")
        predict.settle(k, r["id"], "hit" if float(delta) > 0 else "miss",
                       note=f"delta={float(delta):+.3f}", modulate=False)
    except Exception:
        pass
