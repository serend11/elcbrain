"""TRACE W 的运行时：session、schema 校验、done 校准、扣费、稀疏槽位。

与 `predictor.py` 的分工（Brooks-Lint W1）：
- 本模块负责“怎么把张量送进模型、怎么把输出变成可信数字”；
- `predictor.py` 负责“什么时候用哪个预测器、怎么降级、怎么统计”。

这样换模型/改 schema/改校准只动这里，策略层不动。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "trace_w.onnx"
SCHEMA_PATH = MODEL_PATH.with_name("trace_w.schema.json")

# (kind, path, mtime_ns) -> 结果；schema 与 eval 各一份
_CACHE: dict = {}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shift_prob(p: float, shift: float) -> float:
    """在 logit 空间平移概率：只改水平、不改排序（done 校准的唯一操作）。"""
    p = max(1e-6, min(1.0 - 1e-6, float(p)))
    z = math.log(p / (1.0 - p)) + float(shift or 0.0)
    return 1.0 / (1.0 + math.exp(-z))


def schema_ok(path: Path | None = None) -> bool:
    """运行时 schema 常量与导出时记录的是否一致（任务书 R2/M2）。

    文件缺失 → True（无法核对，不误伤）；任何不一致 → False，调用方停用。
    """
    p = Path(path) if path is not None else SCHEMA_PATH
    if not p.exists():
        return True
    try:
        key = ("schema", str(p), p.stat().st_mtime_ns)
    except OSError:
        return True
    ok = _CACHE.get(key)
    if ok is not None:
        return bool(ok)
    try:
        from .trace_adapter import DIRS, FEAT, MAX_ENT, MAXC, TYPES
        want = {"TYPES": list(TYPES), "MAX_ENT": MAX_ENT, "MAXC": MAXC,
                "FEAT": FEAT, "DIRS": [list(d) for d in DIRS]}
        got = json.loads(p.read_text(encoding="utf-8")).get("constants") or {}
        ok = {k: got.get(k) for k in want} == want
    except Exception:
        ok = True                     # 读不了就不阻断主循环
    _CACHE[key] = ok
    return bool(ok)


def sparse(s, m) -> list:
    """编码张量 → 稀疏槽位（唯一逆变换在 trace_adapter.decode_slots）。"""
    try:
        from . import trace_adapter as ta
        return ta.decode_slots(s, m)
    except Exception:
        return []


def charge(k) -> None:
    """神经路同样扣预算（任务书 M2 / 错误清单 #11），默认开，可 kv 关。"""
    if k is None:
        return
    try:
        if str(k.kv_get("predictor.charge") if hasattr(k, "kv_get") else "1") == "0":
            return
        from . import budget
        budget.charge(k, "simulate")
    except Exception:
        pass


class TraceRuntime:
    """一份模型产物的运行时。session/eval 都按 path+mtime 缓存。"""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else MODEL_PATH

    def available(self) -> bool:
        return (self.path.exists()
                and importlib.util.find_spec("onnxruntime") is not None
                and schema_ok(self.path.with_name("trace_w.schema.json")))

    def prepare(self) -> None:
        """预热：建会话 **并跑一次零输入前向**。

        只建 session 不够：onnxruntime 的**首次** forward 还要 ~25ms 图初始化，
        而一次拍在一个新进程里跑（mk-game-loop 是 3s one-shot），于是每一步都
        撞 20ms 超时被判 degraded → W 永远不出预测 → 影子只走批处理、LP/情绪/
        快权重全空。预热放在计时之前，账才算得清。
        """
        if not self.available():
            return
        sess = self.session()
        if getattr(self, "_warmed", False):
            return
        try:
            feed = {}
            for inp in sess.get_inputs():
                dims = [d if isinstance(d, int) and d > 0 else 1
                        for d in (inp.shape or [1])]
                if inp.name == "gid":
                    feed[inp.name] = np.full(dims, -1, dtype=np.int64)
                elif inp.name == "sz":
                    feed[inp.name] = np.full(dims, 7, dtype=np.int64)
                elif "int64" in str(inp.type):
                    feed[inp.name] = np.zeros(dims, dtype=np.int64)
                else:
                    feed[inp.name] = np.zeros(dims, dtype=np.float32)
            sess.run(None, feed)
            self._warmed = True
        except Exception:                                  # noqa: BLE001
            pass                    # 预热失败不阻断：真调用仍会自己报错/降级

    def session(self):
        key = ("sess", str(self.path), self.path.stat().st_mtime_ns)
        sess = _CACHE.get(key)
        if sess is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            # 错误清单 #7：默认吃满核会让 resident 拍长抖动
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(self.path), sess_options=so,
                                        providers=["CPUExecutionProvider"])
            _CACHE[key] = sess
        return sess

    def eval(self) -> dict:
        p = self.path.with_name("trace_eval.json")
        if not p.exists():
            return {}
        key = ("eval", str(p), p.stat().st_mtime_ns)
        ev = _CACHE.get(key)
        if ev is None:
            try:
                ev = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                ev = {}
            _CACHE[key] = ev
        return ev if isinstance(ev, dict) else {}

    def done_shift(self) -> float:
        ev = self.eval()
        try:
            if ev.get("model_sha256") != sha256(self.path):
                return 0.0          # 校准不是这份权重的 → 不用
            return float(ev.get("done_cal_shift") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def infer(self, enc: dict):
        """编码结果 → (decode dict, latency_ms)。异常交给调用方降级。

        器官**不认世界**（2026-12-06）：`gid` 恒为 -1（零世界嵌入），没有
        「按世界条件化」的分支，也没有参数能打开它。理由不是省事：
          · 实测世界 gid 与 -1 的 next cos 0.95–0.97、reward 差 0.06–0.15
            （dungeon/sokoban/minesweeper/hanoi/gomoku），世界身份对预测
            几乎没有信息；
          · S/O 训练时走 `encode(s,m,g)` ≡ `forward(gid=-1)`（逐位相同），
            只有 -1 口径与 S/O 同源；
          · 器官一旦认世界，就退化成按场景插拔的模块——那不是通用器官。
        编码结果里即使带了 `gid` 也**不读**（见 v289 的断言）。
        """
        from . import trace_adapter as ta
        sess = self.session()
        # 按图的真实输入喂：新图有 sz（网格边长）；enc 缺 sz 时按 7×7 裁剪窗口。
        # g（全分辨率视网膜）不在导出图里——W.forward 走槽位回退，见 schema.not_inputs。
        feed = {}
        for inp in sess.get_inputs():
            n = inp.name
            if n == "gid":
                feed[n] = np.array([-1], dtype=np.int64)
            elif n in enc:
                feed[n] = enc[n]
            elif n == "sz":
                feed[n] = np.array([ta.WINDOW], dtype=np.int64)
            elif n == "g":
                # 视网膜缺省 → 槽位回退（与 model._retina 同构；≤12 实体时无损）
                feed[n] = ta.grid_from_slots(enc["s"][0], enc["m"][0])[None, ...]
            else:
                raise KeyError(f"trace_w.onnx 需要输入 {n}，编码结果里没有")
        t0 = time.perf_counter()
        raw = sess.run(None, feed)
        out = {o.name: v for o, v in zip(sess.get_outputs(), raw)}
        sz = int(feed["sz"][0]) if "sz" in feed else ta.WINDOW
        dec = ta.decode(out, enc["s"], enc["m"],
                        int(enc["eff"][0]), int(enc["sel"][0]),
                        int(enc["arg"][0]), sz=sz)
        # 共享 latent z：S/O 两个头的输入。ONNX 图一直有 z 输出，但 decode()
        # 从不取它——所以生产侧的 W 至今没有把 z 交给过任何器官。
        # z 与 next/reward 出自**同一次前向**（同一个 gid=-1 口径），S/O 同源。
        if "z" in out:
            dec["z"] = np.asarray(out["z"], dtype=np.float32)
            dec["z_gid"] = -1
        return dec, round((time.perf_counter() - t0) * 1000.0, 3)

    def infer_batch(self, encs: list[dict], *, decode_full: bool = False) -> tuple[list[dict], float]:
        """批量前向（P0.2）：将多条同构编码堆叠为 B-batch，单次 ORT session.run 推理。"""
        if not encs:
            return [], 0.0
        from . import trace_adapter as ta
        sess = self.session()
        b = len(encs)

        def _row(arr_like, dtype):
            a = np.asarray(arr_like, dtype=dtype)
            return a[0] if a.ndim >= 2 and a.shape[0] == 1 else a

        s_arr = np.stack([_row(e["s"], np.float32) for e in encs], axis=0)
        m_arr = np.stack([_row(e["m"], np.float32) for e in encs], axis=0)
        avail_arr = np.stack([_row(e["avail"], np.float32) for e in encs], axis=0)
        eff_arr = np.array([int(np.asarray(e["eff"]).reshape(-1)[0]) for e in encs], dtype=np.int64)
        sel_arr = np.array([int(np.asarray(e["sel"]).reshape(-1)[0]) for e in encs], dtype=np.int64)
        arg_arr = np.array([int(np.asarray(e["arg"]).reshape(-1)[0]) for e in encs], dtype=np.int64)
        sz_arr = np.array(
            [int(np.asarray(e["sz"]).reshape(-1)[0]) if e.get("sz") is not None else ta.WINDOW
             for e in encs],
            dtype=np.int64,
        )
        gid_arr = np.full((b,), -1, dtype=np.int64)
        g_list = []
        for i, e in enumerate(encs):
            g_i = e.get("g")
            if g_i is None:
                g_list.append(ta.grid_from_slots(s_arr[i], m_arr[i]))
            else:
                ga = np.asarray(g_i, dtype=np.float32)
                g_list.append(ga[0] if ga.ndim == 4 and ga.shape[0] == 1 else ga)
        g_arr = np.stack(g_list, axis=0)

        by_name = {
            "s": s_arr, "m": m_arr, "g": g_arr, "gid": gid_arr,
            "eff": eff_arr, "sel": sel_arr, "arg": arg_arr,
            "avail": avail_arr, "sz": sz_arr,
        }
        feed = {}
        for inp in sess.get_inputs():
            n = inp.name
            if n in by_name:
                feed[n] = by_name[n]
            elif all(n in e for e in encs):
                feed[n] = np.concatenate([np.asarray(e[n]) for e in encs], axis=0)
            else:
                raise KeyError(f"trace_w.onnx 需要输入 {n}，编码结果里没有")

        t0 = time.perf_counter()
        raw = sess.run(None, feed)
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        out = {o.name: v for o, v in zip(sess.get_outputs(), raw)}

        if decode_full:
            res: list[dict] = []
            for i in range(b):
                out_i = {k: np.asarray(v)[i:i + 1] for k, v in out.items()}
                dec = ta.decode(
                    out_i, s_arr[i:i + 1], m_arr[i:i + 1],
                    int(eff_arr[i]), int(sel_arr[i]), int(arg_arr[i]),
                    sz=int(sz_arr[i]),
                )
                if "z" in out_i:
                    dec["z"] = np.asarray(out_i["z"], dtype=np.float32)
                    dec["z_gid"] = -1
                res.append(dec)
            return res, ms

        rew_arr = np.asarray(out["rew"], dtype=np.float32).reshape(b)
        done_arr = np.asarray(out["done"], dtype=np.float32).reshape(b)
        ptr_arr = np.asarray(out["ptr"], dtype=np.float32) if "ptr" in out else None
        next_arr = np.asarray(out["next"], dtype=np.float32) if "next" in out else None
        z_arr = np.asarray(out["z"], dtype=np.float32) if "z" in out else None
        me = int(s_arr.shape[1])

        res = []
        for i in range(b):
            conf = 0.0
            if ptr_arr is not None:
                ptr_i = ptr_arr[i, :me + 1]
                p = int(np.argmax(ptr_i))
                _pv = ta._softmax(ptr_i[:me])
                conf = float(_pv[p]) if p < me else float(_pv.max())
            done_logit = max(-40.0, min(40.0, float(done_arr[i])))
            dec = {
                "entities": None,
                "agent": None,
                "reward": float(rew_arr[i]),
                "done": float(1.0 / (1.0 + math.exp(-done_logit))),
                "confidence": conf,
                "primitive": "neural",
                "next": next_arr[i] if next_arr is not None else None,
            }
            if z_arr is not None:
                dec["z"] = z_arr[i:i + 1]
                dec["z_gid"] = -1
            res.append(dec)
        return res, ms



# ═══════════════════════════════════════════════════════════════════════
#  V2b · v4 四 ONNX 基因器官（契约 docs/契约-v4-四ONNX-2026-12-16.md）
#  enc_v4 → w_pred_v4 → (s_gauge_v4, o_gauge_v4)；旧两 ONNX 契约
#  （trace_w_v4 / trace_so_v4）已废止（commit 53300bf），不再是运行时契约。
# ═══════════════════════════════════════════════════════════════════════
V4_DIR = MODEL_PATH.parent          # 默认 models/（四 ONNX + 四 manifest + readout）
Z_DIM_V3 = 64
Z_DIM_V4 = 128
M_SLOTS_V4 = 16
D_SLOT_V4 = 64
D_TOKEN_V4 = 32
CA_DIM_V4 = 64
RT_DIM_V4 = 6
V4_READOUT_FILE = "readout_proj_v5.npz"

V4_SPEC = {
    "enc": {
        "file": "enc_v4.onnx", "manifest": "enc_v4.manifest.json",
        "inputs": ("X", "mask", "S_hat", "Delta_O", "b4_field"),
        "outputs": ("S", "z"),
    },
    "w_pred": {
        "file": "w_pred_v4.onnx", "manifest": "w_pred_v4.manifest.json",
        "inputs": ("S", "z", "c_a"),
        "outputs": ("dS", "dz", "logvar", "k", "v", "q"),
    },
    "s_gauge": {
        "file": "s_gauge_v4.onnx", "manifest": "s_gauge_v4.manifest.json",
        "inputs": ("S", "z", "logvar", "c_a", "rt"),
        "outputs": ("p_ctrl", "p_effect", "e_q50", "e_q90",
                    "p_reliable", "p_drift"),
    },
    "o_gauge": {
        "file": "o_gauge_v4.onnx", "manifest": "o_gauge_v4.manifest.json",
        "inputs": ("S", "dS", "c_a"),
        "outputs": ("p_agent",),
    },
}
V4_MODELS = tuple(V4_SPEC)

_V4_CACHE: dict = {}


def _name_list(x) -> list[str]:
    """manifest inputs/outputs 兼容 [str] 与 [{name,shape,dtype}] 两种写法。"""
    out: list[str] = []
    if isinstance(x, list):
        for it in x:
            if isinstance(it, dict):
                out.append(str(it.get("name") or ""))
            else:
                out.append(str(it))
    return [n for n in out if n]


def _v4_session(path: Path):
    """单线程 ORT 会话（契约 §7 延迟验收口径：intra=1, inter=1）。"""
    key = ("v4sess", str(path), path.stat().st_mtime_ns)
    sess = _CACHE.get(key)
    if sess is None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), sess_options=so,
                                    providers=["CPUExecutionProvider"])
        _CACHE[key] = sess
    return sess


def _v4_files(model_dir: Path) -> list[Path]:
    files: list[Path] = []
    for spec in V4_SPEC.values():
        files.append(model_dir / spec["file"])
        files.append(model_dir / spec["manifest"])
    files.append(model_dir / V4_READOUT_FILE)
    return files


def v4_validate(model_dir: Path | str | None = None) -> tuple[bool, str, dict]:
    """校验四 ONNX 基因包：manifest 字段 + sha256 + epoch 一致 + IO 名 + readout。

    结论按 (目录 + 各文件 mtime) 缓存（热路径不重复哈希）。任何一项不符 →
    (False, why, {})；调用方必须回退 v3 / V2a（不崩）。

    candidate 语义（契约 §4/§9.4）：`contract_pending=true` 的包内容仍可校验
    （ok=True, info["contract_pending"]=True），但**不激活**——`_resolve_impl`
    与 `PredictorDispatcher.infer` 见 pending 即按 `why="contract_pending"`
    回退 v3 / z_det。进 `models/` 前须由入库流程置 false。
    """
    d = Path(model_dir or V4_DIR)
    try:
        key = ("v4val", str(d), tuple(
            (str(p), p.stat().st_mtime_ns if p.exists() else -1)
            for p in _v4_files(d)))
    except OSError:
        return False, "stat_error", {}
    hit = _V4_CACHE.get(key)
    if hit is not None:
        return hit
    res = _v4_validate_uncached(d)
    _V4_CACHE[key] = res
    return res


def _v4_validate_uncached(d: Path) -> tuple[bool, str, dict]:
    for name, spec in V4_SPEC.items():
        if not (d / spec["file"]).exists():
            return False, "missing_model", {"which": name}
        if not (d / spec["manifest"]).exists():
            return False, "missing_manifest", {"which": name}
    manifests: dict[str, dict] = {}
    for name, spec in V4_SPEC.items():
        try:
            man = json.loads((d / spec["manifest"]).read_text(encoding="utf-8"))
        except Exception as e:                             # noqa: BLE001
            return False, f"bad_manifest:{type(e).__name__}", {"which": name}
        if not isinstance(man, dict):
            return False, "bad_manifest", {"which": name}
        try:
            if int(man.get("schema_version") or 0) != 4:
                return False, "schema_version", {"which": name}
            if str(man.get("file") or "") != spec["file"]:
                return False, "file", {"which": name}
            for _k, _want in (("z_dim", Z_DIM_V4), ("m_slots", M_SLOTS_V4),
                              ("d_slot", D_SLOT_V4), ("d_token", D_TOKEN_V4),
                              ("ca_dim", CA_DIM_V4), ("rt_dim", RT_DIM_V4)):
                if int(man.get(_k) or 0) != _want:
                    return False, _k, {"which": name}
        except (TypeError, ValueError):
            return False, "manifest_field", {"which": name}
        if not man.get("sha256") or str(man["sha256"]) != sha256(d / spec["file"]):
            return False, "sha256", {"which": name}
        if not str(man.get("epoch_id") or ""):
            return False, "epoch_id", {"which": name}
        # 契约 §9：活体状态口径（kappa / shat_mode / horizon）由 manifest 承载，必填
        try:
            _k = float(man.get("kappa"))
            _h = int(man.get("horizon"))
        except (TypeError, ValueError):
            return False, "runtime_params", {"which": name}
        if not (_k > 0.0 and _k == _k):
            return False, "manifest_kappa", {"which": name}
        if str(man.get("shat_mode") or "") not in ("roll", "reset"):
            return False, "manifest_shat_mode", {"which": name}
        if _h <= 0:
            return False, "manifest_horizon", {"which": name}
        man["_kappa"] = _k
        man["_horizon"] = _h
        if not set(spec["inputs"]) <= set(_name_list(man.get("inputs"))):
            return False, "inputs_manifest", {"which": name}
        if not set(spec["outputs"]) <= set(_name_list(man.get("outputs"))):
            return False, "outputs_manifest", {"which": name}
        manifests[name] = man
    epochs = {str(m.get("epoch_id")) for m in manifests.values()}
    if len(epochs) != 1:
        return False, "epoch_mismatch", {}
    # 契约 §9.3：四文件 kappa / shat_mode / horizon 必须一致（不一致视为契约违规）
    for _f in ("_kappa", "_horizon"):
        if len({m.get(_f) for m in manifests.values()}) != 1:
            return False, f"runtime_params_mismatch:{_f}", {}
    if len({str(m.get("shat_mode")) for m in manifests.values()}) != 1:
        return False, "runtime_params_mismatch:shat_mode", {}
    rp = d / V4_READOUT_FILE
    if not rp.exists():
        return False, "missing_readout", {}
    try:
        with np.load(rp) as _z:
            wq = np.asarray(_z["Wq_z"], dtype=np.float32)
        if wq.shape != (M_SLOTS_V4, Z_DIM_V4) or not np.isfinite(wq).all():
            return False, "readout_shape", {}
    except Exception:                                      # noqa: BLE001
        return False, "bad_readout", {}
    if importlib.util.find_spec("onnxruntime") is None:
        return False, "no_onnxruntime", {}
    for name, spec in V4_SPEC.items():
        try:
            sess = _v4_session(d / spec["file"])
            si = {i.name for i in sess.get_inputs()}
            so = {o.name for o in sess.get_outputs()}
        except Exception as e:                             # noqa: BLE001
            return False, f"session:{type(e).__name__}", {"which": name}
        if not set(spec["inputs"]) <= si:
            return False, "inputs_onnx", {"which": name}
        if not set(spec["outputs"]) <= so:
            return False, "outputs_onnx", {"which": name}
    _m0 = manifests["enc"]
    info = {
        "dir": str(d),
        "epoch_id": next(iter(epochs)),
        "encoder_impl": str(_m0.get("encoder_impl") or "enc_v4"),
        "contract_pending": any(bool(m.get("contract_pending"))
                                for m in manifests.values()),
        "runtime_params": {"kappa": float(_m0["_kappa"]),
                           "shat_mode": str(_m0.get("shat_mode")),
                           "horizon": int(_m0["_horizon"])},
        "manifests": manifests,
    }
    return True, "ok", info


def _resolve_impl(model_dir=None, v3_path=None) -> tuple[str, str, int]:
    """唯一解析口径（resolve/model_z_dim 同源）：四 ONNX 通过（且非 candidate）→ v3 可用 → z_det。"""
    ok, why, _info = v4_validate(model_dir)
    if ok and _info.get("contract_pending"):
        ok, why = False, "contract_pending"
    if ok:
        return "v4", "ok", Z_DIM_V4
    try:
        v3_ok = TraceRuntime(Path(v3_path) if v3_path else MODEL_PATH).available()
    except Exception:                                      # noqa: BLE001
        v3_ok = False
    if v3_ok:
        return "v3", why, Z_DIM_V3
    return "z_det", why + "/no_v3", Z_DIM_V4


def model_z_dim(model_dir=None) -> int:
    """当前生效 latent 维度（与 PredictorDispatcher.resolve 同源）：
    四 ONNX 通过 → 128；否则 v3 可用 → 64；否则 z_det 兜底 → 128。"""
    return _resolve_impl(model_dir)[2]


def active_model_version(model_dir=None) -> str:
    """当前生效版本：v4 / v3 / z_det（与 resolve 同源）。"""
    return _resolve_impl(model_dir)[0]


def _log_fallback(k, impl: str, why: str, world: str = "") -> None:
    """v4 产物存在但校验失败/推理异常 → 回退时记入黑匣子（journal，哈希链）。"""
    if k is None:
        return
    try:
        k._journal("predictor_fallback", "kv", None,
                   after={"impl": str(impl), "why": str(why),
                          "world": str(world or "")})
    except Exception:                                      # noqa: BLE001
        pass


def _flat1(a, b: int) -> np.ndarray:
    """把 [B] 或 [B,1] 归一成 [B] float32。"""
    v = np.asarray(a, dtype=np.float32).reshape(int(b), -1)
    if v.shape[1] != 1:
        raise RuntimeError(f"expected scalar per batch, got {v.shape}")
    return v[:, 0]


def _ca_batch(c_a, b: int) -> np.ndarray:
    ca = np.asarray(c_a, dtype=np.float32)
    if ca.ndim == 1:
        ca = ca[None, :]
    if ca.shape == (1, CA_DIM_V4) and b > 1:
        ca = np.repeat(ca, b, axis=0)
    if ca.shape != (b, CA_DIM_V4):
        raise ValueError(f"c_a shape {ca.shape} != ({b},{CA_DIM_V4})")
    if not np.isfinite(ca).all():
        raise ValueError("c_a has non-finite values")
    return ca


class FourOnnxRuntime:
    """v4 四 ONNX 运行时（契约 docs/契约-v4-四ONNX-2026-12-16.md）。

    只做确定性 I/O 与形状/有限性校验；活体状态（M_t、S_hat 滚动、rt 因果统计、
    Delta 写入门）在 `wso_views.ViewBoard`。无活体 Delta 记忆时
    `z_next_hat = z + dz`（不带 read@Wq_z 那一项）。
    """

    def __init__(self, model_dir: Path | str | None = None):
        self.dir = Path(model_dir or V4_DIR)

    def validation(self) -> tuple[bool, str, dict]:
        """激活口径：内容校验通过且非 candidate（contract_pending=true → 不激活）。"""
        ok, why, info = v4_validate(self.dir)
        if ok and info.get("contract_pending"):
            return False, "contract_pending", info
        return ok, why, info

    def available(self) -> bool:
        return bool(self.validation()[0])

    def session(self, name: str = "enc"):
        return _v4_session(self.dir / V4_SPEC[name]["file"])

    def _run(self, name: str, feed: dict) -> dict:
        sess = self.session(name)
        raw = sess.run(None, feed)
        return {o.name: v for o, v in zip(sess.get_outputs(), raw)}

    def encode(self, enc: dict) -> dict:
        ok, why, _info = self.validation()
        if not ok:
            raise RuntimeError(f"v4 bundle invalid: {why}")
        if not isinstance(enc, dict) or "X" not in enc:
            raise ValueError("v4 enc requires X[N,32]")
        X = np.asarray(enc["X"], dtype=np.float32)
        if X.ndim == 2:
            X = X[None, ...]
        if X.ndim != 3 or X.shape[-1] != D_TOKEN_V4:
            raise ValueError(f"X shape {X.shape} != (B,N,{D_TOKEN_V4})")
        b, n, _ = X.shape
        if not np.isfinite(X).all():
            raise ValueError("X has non-finite values")
        mask = enc.get("mask")
        mask = (np.ones((b, n), np.float32) if mask is None
                else np.asarray(mask, dtype=np.float32))
        if mask.ndim == 1:
            mask = np.broadcast_to(mask[None, :], (b, n)).copy()
        if mask.shape != (b, n):
            raise ValueError(f"mask shape {mask.shape} != ({b},{n})")
        delta_o = enc.get("Delta_O")
        delta_o = (np.ones((b, n), np.float32) if delta_o is None
                   else np.asarray(delta_o, dtype=np.float32))
        if delta_o.ndim == 1:
            delta_o = np.broadcast_to(delta_o[None, :], (b, n)).copy()
        if delta_o.shape != (b, n):
            raise ValueError(f"Delta_O shape {delta_o.shape} != ({b},{n})")
        s_hat = enc.get("S_hat")
        s_hat = (np.zeros((b, M_SLOTS_V4, D_SLOT_V4), np.float32)
                 if s_hat is None else np.asarray(s_hat, dtype=np.float32))
        if s_hat.ndim == 2:
            s_hat = s_hat[None, ...]
        if s_hat.shape != (b, M_SLOTS_V4, D_SLOT_V4):
            raise ValueError(f"S_hat shape {s_hat.shape} != ({b},{M_SLOTS_V4},{D_SLOT_V4})")
        b4 = enc.get("b4_field")
        b4 = (np.zeros((b, 3), np.float32) if b4 is None
              else np.asarray(b4, dtype=np.float32))
        if b4.ndim == 1:
            b4 = b4[None, :]
        if b4.shape != (b, 3):
            raise ValueError(f"b4_field shape {b4.shape} != ({b},3)")
        out = self._run("enc", {"X": X, "mask": mask, "S_hat": s_hat,
                                "Delta_O": delta_o, "b4_field": b4})
        S = np.asarray(out["S"], dtype=np.float32)
        z = np.asarray(out["z"], dtype=np.float32)
        if S.shape != (b, M_SLOTS_V4, D_SLOT_V4) or z.shape != (b, Z_DIM_V4):
            raise RuntimeError(f"enc output shape S{S.shape} z{z.shape}")
        if not (np.isfinite(S).all() and np.isfinite(z).all()):
            raise RuntimeError("enc output non-finite")
        return {"S": S, "z": z}

    def predict(self, S, z, c_a) -> dict:
        ok, why, _info = self.validation()
        if not ok:
            raise RuntimeError(f"v4 bundle invalid: {why}")
        S = np.asarray(S, dtype=np.float32)
        z = np.asarray(z, dtype=np.float32)
        if S.ndim == 2:
            S = S[None, ...]
        if z.ndim == 1:
            z = z[None, :]
        if S.ndim != 3 or S.shape[1:] != (M_SLOTS_V4, D_SLOT_V4):
            raise ValueError(f"S shape {S.shape}")
        b = int(S.shape[0])
        if z.shape != (b, Z_DIM_V4):
            raise ValueError(f"z shape {z.shape} != ({b},{Z_DIM_V4})")
        ca = _ca_batch(c_a, b)
        out = self._run("w_pred", {"S": S, "z": z, "c_a": ca})
        dS = np.asarray(out["dS"], dtype=np.float32)
        dz = np.asarray(out["dz"], dtype=np.float32)
        logvar = np.asarray(out["logvar"], dtype=np.float32)
        k = np.asarray(out["k"], dtype=np.float32)
        v = np.asarray(out["v"], dtype=np.float32)
        q = np.asarray(out["q"], dtype=np.float32)
        if dS.shape != (b, M_SLOTS_V4, D_SLOT_V4) or dz.shape != (b, Z_DIM_V4) \
                or logvar.shape != (b, Z_DIM_V4) \
                or k.shape != (b, M_SLOTS_V4) or v.shape != (b, M_SLOTS_V4) \
                or q.shape != (b, M_SLOTS_V4):
            raise RuntimeError("w_pred output shape mismatch")
        for _arr in (dS, dz, logvar, k, v, q):
            if not np.isfinite(_arr).all():
                raise RuntimeError("w_pred output non-finite")
        return {"dS": dS, "dz": dz, "logvar": logvar, "k": k, "v": v, "q": q}

    def s_gauge(self, S, z, logvar, c_a, rt) -> dict:
        ok, why, _info = self.validation()
        if not ok:
            raise RuntimeError(f"v4 bundle invalid: {why}")
        S = np.asarray(S, dtype=np.float32)
        z = np.asarray(z, dtype=np.float32)
        lv = np.asarray(logvar, dtype=np.float32)
        if S.ndim == 2:
            S = S[None, ...]
        if z.ndim == 1:
            z = z[None, :]
        if lv.ndim == 1:
            lv = lv[None, :]
        if S.ndim != 3 or S.shape[1:] != (M_SLOTS_V4, D_SLOT_V4):
            raise ValueError(f"S shape {S.shape}")
        b = int(S.shape[0])
        if z.shape != (b, Z_DIM_V4) or lv.shape != (b, Z_DIM_V4):
            raise ValueError("z/logvar shape mismatch")
        ca = _ca_batch(c_a, b)
        r = np.asarray(rt, dtype=np.float32)
        if r.ndim == 1:
            r = r[None, :]
        if r.shape == (1, RT_DIM_V4) and b > 1:
            r = np.repeat(r, b, axis=0)
        if r.shape != (b, RT_DIM_V4):
            raise ValueError(f"rt shape {r.shape} != ({b},{RT_DIM_V4})")
        out = self._run("s_gauge", {"S": S, "z": z, "logvar": lv,
                                    "c_a": ca, "rt": r})
        p_ctrl = np.asarray(out["p_ctrl"], dtype=np.float32)
        if p_ctrl.shape != (b, M_SLOTS_V4):
            raise RuntimeError(f"p_ctrl shape {p_ctrl.shape}")
        res = {
            "p_ctrl": p_ctrl,
            "p_effect": _flat1(out["p_effect"], b),
            "e_q50": _flat1(out["e_q50"], b),
            "e_q90": _flat1(out["e_q90"], b),
            "p_reliable": _flat1(out["p_reliable"], b),
            "p_drift": _flat1(out["p_drift"], b),
        }
        for _arr in res.values():
            if not np.isfinite(_arr).all():
                raise RuntimeError("s_gauge output non-finite")
        return res

    def o_gauge(self, S, dS, c_a) -> dict:
        ok, why, _info = self.validation()
        if not ok:
            raise RuntimeError(f"v4 bundle invalid: {why}")
        S = np.asarray(S, dtype=np.float32)
        dS = np.asarray(dS, dtype=np.float32)
        if S.ndim == 2:
            S = S[None, ...]
        if dS.ndim == 2:
            dS = dS[None, ...]
        if S.ndim != 3 or S.shape[1:] != (M_SLOTS_V4, D_SLOT_V4):
            raise ValueError(f"S shape {S.shape}")
        b = int(S.shape[0])
        if dS.shape != (b, M_SLOTS_V4, D_SLOT_V4):
            raise ValueError(f"dS shape {dS.shape}")
        ca = _ca_batch(c_a, b)
        out = self._run("o_gauge", {"S": S, "dS": dS, "c_a": ca})
        p_agent = np.asarray(out["p_agent"], dtype=np.float32)
        if p_agent.shape != (b, M_SLOTS_V4):
            raise RuntimeError(f"p_agent shape {p_agent.shape}")
        if not np.isfinite(p_agent).all():
            raise RuntimeError("o_gauge output non-finite")
        return {"p_agent": p_agent}

    def forward(self, enc: dict, c_a=None, rt=None, *,
                with_so: bool = True) -> dict:
        """一次完整前向：enc → w_pred（→ s_gauge, o_gauge）。

        无活体 Delta 记忆：`z_next_hat = z + dz`、`sigma_hat = exp(0.5*logvar)`。
        需要 Delta 读写/`S_hat` 滚动/因果 rt 时用 `wso_views.ViewBoard`。
        """
        if c_a is None and isinstance(enc, dict):
            c_a = enc.get("c_a")
        if c_a is None:
            raise ValueError("c_a is required")
        e = self.encode(enc)
        w = self.predict(e["S"], e["z"], c_a)
        _ok, _why, info = self.validation()
        res = {
            "S": e["S"], "z": e["z"],
            "dS": w["dS"], "dz": w["dz"], "logvar": w["logvar"],
            "k": w["k"], "v": w["v"], "q": w["q"],
            "z_next_hat": (e["z"] + w["dz"]).astype(np.float32),
            "sigma_hat": np.exp(0.5 * w["logvar"]).astype(np.float32),
            "epoch_id": str(info.get("epoch_id") or ""),
            "encoder_impl": str(info.get("encoder_impl") or "enc_v4"),
        }
        if with_so:
            b = int(e["z"].shape[0])
            r = np.zeros((b, RT_DIM_V4), np.float32) if rt is None else rt
            res.update(self.s_gauge(e["S"], e["z"], w["logvar"], c_a, r))
            res.update(self.o_gauge(e["S"], w["dS"], c_a))
        return res


def _zdet_infer(enc: dict) -> dict:
    """V2a 兜底：确定性关系编码 + 线性 Δ̂z（不依赖任何模型文件）。

    enc 同时带旧 `s/m` 与 v4 令牌帧时，**优先旧 `s/m`**（保持 v3 之前逐位不变）；
    只有令牌帧（无 `s`）才用 `X/mask`。动作始终取 enc 的 eff/sel/arg（有则用）。
    """
    from . import trace_relational as _tr
    if isinstance(enc, dict) and enc.get("s") is not None:
        obs = {"s": enc.get("s"), "m": enc.get("m")}
    elif isinstance(enc, dict) and enc.get("X") is not None:
        X = np.asarray(enc["X"], dtype=np.float32)
        if X.ndim == 3:
            X = X[0]
        m = enc.get("mask")
        obs = {"entities": X}
        if m is not None:
            mm = np.asarray(m, dtype=np.float32).reshape(-1)
            if mm.shape[0] == X.shape[0]:
                obs["entity_mask"] = mm
    else:
        obs = {}
    r = _tr.encode_relational(obs)
    a = _tr.action_sem()
    if isinstance(enc, dict):
        eff = int(np.asarray(enc.get("eff", [0])).reshape(-1)[0])
        sel = int(np.asarray(enc.get("sel", [0])).reshape(-1)[0])
        arg = int(np.asarray(enc.get("arg", [0])).reshape(-1)[0])
        a = _tr.action_sem(0, eff, sel, arg)
    st = _tr.step_relational(r["z"], a, r["delta_hat"])
    return {"z": r["z"][None, :], "slots": r["slots"][None, ...],
            "slot_mask": r["slot_mask"][None, :],
            "delta_hat": r["delta_hat"][None, :],
            "proto_ids": r["proto_ids"][None, :],
            "z_next_hat": st["z_next_hat"][None, :],
            "sigma_hat": st["sigma_hat"][None, :],
            "encoder_impl": "z_det", "epoch_id": ""}


class PredictorDispatcher:
    """多版本分发：四 ONNX（校验通过且输入是 v4 令牌帧）→ v3 → V2a z_det；
    任何失败自动回滚不崩。

    注意：旧 `s/m/a_sem` 网格 enc 不能喂 `enc_v4`（需 `v4_tokens` 令牌帧），
    此时即使四 ONNX 校验通过也回退 v3 并记 `why=v4_enc_mismatch`。
    """

    def __init__(self, *, model_dir=None, v3_path=None):
        self.v4 = FourOnnxRuntime(model_dir)
        self.v3 = TraceRuntime(Path(v3_path) if v3_path else MODEL_PATH)
        self._v3_path = self.v3.path

    def resolve(self) -> dict:
        impl, why, zdim = _resolve_impl(self.v4.dir, self._v3_path)
        runtime = self.v4 if impl == "v4" else (self.v3 if impl == "v3" else None)
        return {"impl": impl, "runtime": runtime, "why": why, "z_dim": zdim}

    def infer(self, enc: dict, *, c_a=None, rt=None, k=None,
              world: str = "") -> dict:
        """返回 {"impl", "out", "why"}；v4/v3 异常时自动降级，不向上抛。

        k 非空且四 ONNX 产物存在但校验失败/推理异常/输入不匹配 → 回退记黑匣子。
        why 按原因链拼接（如 "sha256;v3_error:KeyError"），便于排障。
        """
        b_ok, b_why, _info = self.v4.validation()
        v4_present = any((self.v4.dir / s["file"]).exists()
                         for s in V4_SPEC.values())
        reasons: list[str] = []
        if not b_ok and v4_present:
            reasons.append(str(b_why))
        if b_ok:
            if isinstance(enc, dict) and "X" in enc:
                try:
                    out = self.v4.forward(enc, c_a=c_a, rt=rt, with_so=False)
                    return {"impl": "v4", "out": out, "why": "ok"}
                except Exception as e:                     # noqa: BLE001
                    reasons.append(f"v4_error:{type(e).__name__}")
            else:
                reasons.append("v4_enc_mismatch")
        if self.v3.available():
            try:
                dec, _ms = self.v3.infer(enc)
                why = ";".join(reasons) if reasons else str(b_why)
                if k is not None and (reasons or v4_present):
                    _log_fallback(k, "v3", why, world)
                return {"impl": "v3", "out": dec, "why": why}
            except Exception as e:                         # noqa: BLE001
                reasons.append(f"v3_error:{type(e).__name__}")
        try:
            out = _zdet_infer(enc)
            why = (";".join(reasons) if reasons
                   else ("no_v3" if not v4_present else str(b_why)))
            if k is not None and v4_present:
                _log_fallback(k, "z_det", why, world)
            return {"impl": "z_det", "out": out, "why": why}
        except Exception as e:                             # noqa: BLE001
            reasons.append(f"z_det_error:{type(e).__name__}")
            why = ";".join(reasons)
            if k is not None and v4_present:
                _log_fallback(k, "none", why, world)
            return {"impl": "none", "out": None, "why": why}
