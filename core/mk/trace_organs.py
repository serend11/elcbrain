"""
V3 退役审计（2026-12-17）：四 ONNX 在岗时 S/O 读数由 `wso_views`（s_gauge/o_gauge）
给出，旧 `trace_s.onnx` / `trace_o_play.onnx` 仅在 legacy 环境（V4_DIR 指向不存在）
与单测中被直接调用；主链 `precompute_organ_values` 在 v4 下会覆盖其读数。文件与
测试保留（不删除），后续若清档再统一移到 legacy 目录。
W/S/O 三头的生产侧运行时（2026-12-06）。

与 `trace_runtime.py` 的分工：
- `trace_runtime.py` 管 W（怎么把张量送进模型、怎么把输出变成可信数字）；
- 本模块管 S/O（**什么时候该问它们、问了怎么用、不可用怎么降级**）。

为什么单独一个模块
------------------
S 寄生在 W 上（`self_model.S(w)` 冻结 W、吃 `w.encode()` 的 z），O 博弈是独立
CNN（不吃 z）。两者的输入形态、可用条件、失败模式都不同，硬塞进 `predictor.py`
会让「W 的降级链」和「S/O 的降级链」纠缠在一起（Brooks-Lint W1：职责拆分）。

硬约束（已由 verify_z_consistency.py 实测）
--------------------------------------------
S 训练时走 `w.encode(s, m, g)`——**第 3 个位置参数是 g，不是 gid**，等价于
`forward(gid=-1)`（逐位相同），而 `gid=0` 时 z 的 min cos 只有 0.887。
所以喂给 S 的 z **必须**是 gid=-1 口径——`TraceRuntime.infer` 现在恒为 -1。

没有开关
--------
三个器官是常驻的：模型文件在就读、就参与，不在就降级成中性读数。
没有 `organs.*.on` 这类 kv 开关——器官不是一个可以拔掉的模块。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parents[2] / "models"
# 2026-12-17 退役归档：旧 trace_s / trace_o_play（64d/15x15 时代）已移入 models/legacy/；
# 生产主链在四 ONNX 在岗时由 wso_views（s_gauge/o_gauge）出 S/O 读数，这些文件只供
# legacy 环境单测与对照。新产物不要写回 models/ 顶层。
LEGACY = MODELS / "legacy"
S_PATH = LEGACY / "trace_s.onnx"
OPLAY_PATH = LEGACY / "trace_o_play.onnx"
MANIFEST = LEGACY / "trace_so.manifest.json"

_CACHE: dict = {}

# S 的动作 verb 顺序（与 trace_p1.schema.ACTIONS 同序）。
ACTIONS = ("move", "pick", "attack", "rest", "use", "talk", "buy", "sell", "wait")


def _session(path: Path):
    """按 path+mtime 缓存的 ONNX session（与 trace_runtime 同构）。"""
    if not path.exists():
        return None
    try:
        key = ("organ", str(path), path.stat().st_mtime_ns)
    except OSError:
        return None
    sess = _CACHE.get(key)
    if sess is None:
        try:
            import onnxruntime as ort
        except Exception:                                  # noqa: BLE001
            return None
        so = ort.SessionOptions()
        # 与 trace_runtime 一致：默认吃满核会让 resident 拍长抖动。
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        try:
            sess = ort.InferenceSession(str(path), sess_options=so,
                                        providers=["CPUExecutionProvider"])
        except Exception:                                  # noqa: BLE001
            return None
        _CACHE[key] = sess
    return sess


def manifest() -> dict:
    """导出时记的指纹与数值自检结果（人工核对用）。"""
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except Exception:                                      # noqa: BLE001
        return {}


def s_available() -> bool:
    return _session(S_PATH) is not None


def oplay_available() -> bool:
    return _session(OPLAY_PATH) is not None


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def s_readout(enc: dict, aid: str, *, verb: str | None = None) -> dict | None:
    """S 头的一次读数：**我有多大把握选这个动作、它会不会改变局面**。

    enc  : `trace_adapter.encode()` 的结果（含 s/m/avail/sz/g）
    aid  : 候选动作 id（用于在 avail 里定位 verb 槽）
    verb : 动作 verb；缺省按 aid 的前缀推断

    返回 {"conf": 0..1, "effect": 0..1, "verb": str, "verb_p": 0..1,
          "progress": [6 桶], "z": (64,)}；不可用返回 None（调用方降级）。
    """
    sess = _session(S_PATH)
    if sess is None:
        return None
    try:
        from . import trace_runtime as _tr
        if int(_tr.model_z_dim()) != 64:
            return None            # V2b：旧 S 头绑 64d；v4 z=128 下停用（V3 同源 S 替换）
    except Exception:                                  # noqa: BLE001
        pass
    try:
        s = np.asarray(enc["s"], dtype=np.float32)
        m = np.asarray(enc["m"], dtype=np.float32)
        avail = np.asarray(enc["avail"], dtype=np.float32)
        sz = np.asarray(enc["sz"], dtype=np.int64)
        g = enc.get("g")
        if g is None:
            from . import trace_adapter as ta
            g = ta.grid_from_slots(s[0], m[0])[None, ...]
        g = np.asarray(g, dtype=np.float32)
        v = str(verb or str(aid).split(":")[0])
        vi = ACTIONS.index(v) if v in ACTIONS else 0
        # a = (verb, arg, arg2)：arg/arg2 由适配器给（eff/sel/arg 已归一）
        arg = int(np.clip(int(np.asarray(enc["arg"]).ravel()[0]), 0, 8))
        a = np.asarray([[vi, arg, arg]], dtype=np.int64)
        feed = {"s": s, "m": m, "a": a, "avail": avail, "sz": sz, "g": g}
        outs = sess.run(None, feed)
        names = [o.name for o in sess.get_outputs()]
        got = dict(zip(names, outs))
        logits = np.asarray(got["verb_logits"], np.float32)[0]
        # verb 概率只在**可用动作**上归一（与训练同口径：masked_fill(avail<-1e9)）
        av = np.asarray(avail, np.float32)[0]
        masked = np.where(av > 0.5, logits, -1e9)
        if float(av.sum()) > 0:
            ex = np.exp(masked - masked.max())
            p = ex / max(1e-12, float(ex.sum()))
        else:
            ex = np.exp(logits - logits.max())
            p = ex / max(1e-12, float(ex.sum()))
        return {
            "conf": float(_sigmoid(got["conf"])[0]),
            "effect": float(_sigmoid(got["logit_eff"])[0]),
            "verb": v,
            "verb_p": float(p[vi]),
            "progress": np.asarray(got["progress"], np.float32)[0].tolist(),
            "z": np.asarray(got["z"], np.float32)[0],
        }
    except Exception:                                      # noqa: BLE001
        return None


def s_readout_batch(encs: list[dict], aids: list[str], *, chunk_size: int = 16) -> list[dict | None]:
    """S 头分块批量前向（P0.2）：单次 session.run 处理最多 chunk_size 个候选。"""
    if not encs:
        return []
    sess = _session(S_PATH)
    if sess is None:
        return [None] * len(encs)
    try:
        from . import trace_runtime as _tr
        if int(_tr.model_z_dim()) != 64:
            return [None] * len(encs)
    except Exception:                                  # noqa: BLE001
        pass
    step = max(1, int(chunk_size))
    out: list[dict | None] = []
    for start in range(0, len(encs), step):
        sub_encs = encs[start:start + step]
        sub_aids = [str(aids[i]) if i < len(aids) else "" for i in range(start, start + len(sub_encs))]
        try:
            from . import trace_adapter as ta
            s_list, m_list, av_list, sz_list, g_list, a_list, verbs, vis = (
                [], [], [], [], [], [], [], [])
            for enc, aid in zip(sub_encs, sub_aids):
                s_i = np.asarray(enc["s"], dtype=np.float32)
                m_i = np.asarray(enc["m"], dtype=np.float32)
                s0 = s_i[0] if s_i.ndim >= 3 and s_i.shape[0] == 1 else s_i
                m0 = m_i[0] if m_i.ndim >= 2 and m_i.shape[0] == 1 else m_i
                av_i = np.asarray(enc["avail"], dtype=np.float32)
                av0 = av_i[0] if av_i.ndim >= 2 and av_i.shape[0] == 1 else av_i
                sz_i = int(np.asarray(enc["sz"]).ravel()[0])
                g_raw = enc.get("g")
                if g_raw is None:
                    g0 = ta.grid_from_slots(s0, m0)
                else:
                    ga = np.asarray(g_raw, dtype=np.float32)
                    g0 = ga[0] if ga.ndim == 4 and ga.shape[0] == 1 else ga
                v = str(aid).split(":")[0]
                vi = ACTIONS.index(v) if v in ACTIONS else 0
                arg = int(np.clip(int(np.asarray(enc["arg"]).ravel()[0]), 0, 8))
                s_list.append(s0)
                m_list.append(m0)
                av_list.append(av0)
                sz_list.append(sz_i)
                g_list.append(g0)
                a_list.append([vi, arg, arg])
                verbs.append(v)
                vis.append(vi)

            feed = {
                "s": np.stack(s_list, axis=0),
                "m": np.stack(m_list, axis=0),
                "a": np.asarray(a_list, dtype=np.int64),
                "avail": np.stack(av_list, axis=0),
                "sz": np.asarray(sz_list, dtype=np.int64),
                "g": np.stack(g_list, axis=0),
            }
            outs = sess.run(None, feed)
            got = dict(zip([o.name for o in sess.get_outputs()], outs))
            verb_logits = np.asarray(got["verb_logits"], np.float32)
            confs = _sigmoid(np.asarray(got["conf"]).reshape(-1))
            effs = _sigmoid(np.asarray(got["logit_eff"]).reshape(-1))
            progs = np.asarray(got["progress"], np.float32)
            zs = np.asarray(got["z"], np.float32)
            avail_arr = feed["avail"]
            for j in range(len(sub_encs)):
                logits = verb_logits[j]
                av = avail_arr[j]
                masked = np.where(av > 0.5, logits, -1e9)
                if float(av.sum()) > 0:
                    ex = np.exp(masked - masked.max())
                    p = ex / max(1e-12, float(ex.sum()))
                else:
                    ex = np.exp(logits - logits.max())
                    p = ex / max(1e-12, float(ex.sum()))
                out.append({
                    "conf": float(confs[j]),
                    "effect": float(effs[j]),
                    "verb": verbs[j],
                    "verb_p": float(p[vis[j]]),
                    "progress": progs[j].tolist(),
                    "z": zs[j],
                })
        except Exception:                                  # noqa: BLE001
            out.extend(s_readout(e, aid) for e, aid in zip(sub_encs, sub_aids))
    return out


def oplay_readout(board: np.ndarray, avail: np.ndarray) -> dict | None:
    """O 博弈头的一次读数：**对手最可能落在哪、他有没有把我当威胁**。

    board : (3, 15, 15) float32 —— own / opp / last 三通道
    avail : (225,) float32 —— 可落点掩码
    返回 {"cell", "cell_p", "threat", "probs"(225,)}；不可用返回 None。
    probs 是掩码后的全盘概率——决策层按候选落点取值，才能做到「逐动作」。
    """
    sess = _session(OPLAY_PATH)
    if sess is None:
        return None
    try:
        x = np.asarray(board, dtype=np.float32)[None, ...]
        av = np.asarray(avail, dtype=np.float32).reshape(1, -1)
        got = dict(zip([o.name for o in sess.get_outputs()],
                       sess.run(None, {"x": x, "av": av})))
        lg = np.asarray(got["move_logits"], np.float32)[0]
        lg = np.where(av[0] > 0.5, lg, -1e9)
        cell = int(np.argmax(lg))
        ex = np.exp(lg - lg.max())
        p = ex / max(1e-12, float(ex.sum()))
        return {"cell": cell,
                "cell_p": float(p[cell]),
                "threat": float(_sigmoid(got["threat"])[0]),
                "probs": p.astype(np.float32)}
    except Exception:                                      # noqa: BLE001
        return None


def status(k=None) -> dict:
    """体检：三个器官的可用性。**没有开关**——器官常驻，缺模型才是降级。"""
    try:
        from . import trace_runtime as _tr
        w_ok = bool(_tr.TraceRuntime().available())
    except Exception:                                      # noqa: BLE001
        w_ok = False
    return {
        "s": {"available": s_available(), "path": str(S_PATH)},
        "o_play": {"available": oplay_available(), "path": str(OPLAY_PATH)},
        "w": {"available": w_ok},
        "manifest": bool(manifest()),
    }
