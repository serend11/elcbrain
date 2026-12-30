"""夜班第八阶段：深度权重微调 + 快权重蒸馏 + 抗可塑性丧失（刀3）。

为什么需要
----------
`sleep._sws()` 的七个阶段没有任何训练调用，ONNX 权重永远不变。全系统是
"开发期训练 → 部署期只读"，结构上就是一次性模型，不是持续学习者。

三条硬纪律
----------
1. **预算约束**：≤5 分钟墙钟、≤5000 条（与 param_consolidate 对齐），
   超时按已处理条数截断，不半途丢版本。
2. **锚集回滚**：50 条留出探针掉 >2pp → 回滚上一版（硬约束，不是建议）。
   版本表直接复用 `param_consolidate` 的 `param_version`。
3. **抗可塑性丧失**（Dohare 2024）：每 7 夜追踪隐藏单元效用，
   休眠/趋同单元按 2% 比例重初始化。没有这条，跑几百夜后网络会自己僵死。
   路线由 kv `deep_consolidate.plasticity` 选：`reinit`（默认）/ `l2init`
   （Lyle 2023，每夜向初始化收缩 1%）/ `off`。

真实口径（与方案 §4.2 的伪代码不同之处）
----------------------------------------
· 影子表是 `shadow_prediction`（不是 `shadow`），列
  `prev_slots/next_slots/action/world/source`；只取 `source='w'`。
· `param_consolidate._record(k, name, version, blob, refs, sha, metrics,
  supersedes, rolled_back)` —— 9 个位置参数，伪代码少了 supersedes/rolled_back。
· 快权重 `fast_weight` 由刀2 并行落盘；本模块用 try/except 导入，缺失时
  `delta = 零矩阵`（不影响其余步骤）。
· 槽位→latent 走 `trace_adapter.encode_slots`（刀2 新增）；若尚未落盘，
  退回适配层既有 `encode_entities` + 固定投影（只保证可跑，不冒充 W 的 z）。

不做的事
--------
· 不在生产机做全量重训：只做**读出层受限微调 + 快权重蒸馏**；
  全量重训永远在开发机/实例（零 LLM 纪律 + 4GB 服务器装不下）。
· 不写 DNA、不改 schema.sql（复用 param_version）。
· 不写 `models/trace_eval.json`、不碰 ONNX 权重。
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

NAME = "trace_w_deep"
ZDIM = 64                      # trace_w.schema.json：z/next 都是 64 维
ANCHOR_N = 50
DROP_PP = 0.02
# 读出拟合的样本量下限：64×64 最小二乘在 ~76 条上 ‖W‖≈12–36（§11.4 实测），
# 卷出来的修正会把 next latent 从 cos 0.986 拉到 0.57。少于 300 条不落版本。
MIN_FIT_SAMPLES = 300
# ridge 随样本数缩放：λ = RIDGE_REL·n。每行 latent 近似单位范数，
# trace(XᵀX)≈n，所以这是「10% 收缩」的固定口径，不随夜班数据量漂移。
RIDGE_REL = 0.1
BUDGET_MS = 300_000
MAX_ITEMS = 5_000
UTILITY_EVERY = 7              # 每 7 夜做一次效用追踪
REINIT_FRAC = 0.02             # 每次重初始化 2% 的低效用单元
DORMANT_THRESH = 1e-3          # 效用低于此 = 休眠
LAST_KEY = "deep_consolidate.last_day"
NIGHTS_KEY = "deep_consolidate.nights"
SHADOW_TABLE = "shadow_prediction"   # 真实表名（伪代码写的 shadow 不存在）
PLASTICITY_KEY = "deep_consolidate.plasticity"   # reinit（默认）/ l2init / off
PLASTICITY_MODES = ("reinit", "l2init", "off")
L2INIT_LAMBDA = 0.01           # L2-Init：每夜向初始化（零）收缩 1%


def _skip(reason: str) -> dict:
    return {"ok": True, "skipped": reason}


def _journal(k, op: str, after: dict) -> None:
    """夜班留痕（尽力而为）：核没有 journal 也不阻断。"""
    try:
        k._journal(op, "kv", None, after=after)
    except Exception:                                   # noqa: BLE001
        pass


def _table_exists(k, name: str) -> bool:
    try:
        return k.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (name,)).fetchone() is not None
    except Exception:                                   # noqa: BLE001
        return False


def _ref(prev) -> int:
    """稳定引用：跨进程不变（不用 Python 的 hash()，它每个进程都换盐）。"""
    raw = json.dumps(prev, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "big") % 65536


def _fetch_pairs(k, limit: int) -> list[dict]:
    """从 shadow_prediction 取 (prev_slots, next_slots, action, world, sem) 配对。

    只取 source='w' 的行——预测必须来自 W，不取 heuristic 的（错误清单 #9）。
    `sem` 是写行时已落库的动作语义 [eff,sel,arg]；夜班会直接用它跑
    `encode_slots(out="next")`，不再回头 import 世界模块（避免维护层反向依赖
    世界层，也避免两套「动作→语义」实现漂移）。
    """
    if not _table_exists(k, SHADOW_TABLE):
        return []
    try:
        rows = k.db.execute(
            f"SELECT prev_slots,next_slots,action,world,sem FROM {SHADOW_TABLE} "
            "WHERE source='w' AND next_slots IS NOT NULL AND next_slots != '[]' "
            "ORDER BY created_at DESC LIMIT ?", (max(1, int(limit)),)).fetchall()
    except Exception:                                   # noqa: BLE001
        return []
    out = []
    for prev, nxt, act, world, sem in rows:
        try:
            p = json.loads(prev or "[]")
            n = json.loads(nxt or "[]")
            s = json.loads(sem or "[]") if sem else []
        except (TypeError, ValueError):
            continue
        if isinstance(p, list) and isinstance(n, list) and p and n:
            out.append({"prev": p, "next": n, "action": act, "world": world,
                        "sem": s if isinstance(s, list) and len(s) >= 3 else None})
    return out


_PROJ: dict[int, np.ndarray] = {}


def _projection(dim: int) -> np.ndarray:
    """固定投影矩阵（进程内缓存）。仅在 encode_slots 缺失时作回退用。"""
    m = _PROJ.get(dim)
    if m is None:
        rs = np.random.default_rng(20261204)
        m = (rs.standard_normal((dim, ZDIM))
             / np.sqrt(max(1, dim))).astype(np.float32)
        _PROJ[dim] = m
    return m


def _fallback_encode(slots, ta) -> np.ndarray | None:
    """槽位 → (1, 64)：适配层编码 + 固定投影。

    刀2 的 `encode_slots` 落盘前用它保证夜班能跑通；落盘后自动走真编码。
    这不是 W 的 z（无 ONNX 前向），只用于让最小二乘/锚集有输入，不冒充。
    """
    if not isinstance(slots, list) or not slots or len(slots) > ta.MAX_ENT:
        return None
    ents = []
    for r in slots:
        if not isinstance(r, (list, tuple)) or len(r) < 3:
            return None
        t = int(r[0])
        if not (0 <= t < len(ta.TYPES)):
            return None
        a = [float(r[3 + i]) if len(r) > 3 + i else 0.0
             for i in range(ta.N_ATTR)]
        ents.append((t, float(r[1]), float(r[2]), *a))
    s, m = ta.encode_entities(ents)
    v = np.concatenate([np.ravel(s), np.ravel(m)]).astype(np.float32)
    z = v @ _projection(v.shape[0])
    n = float(np.linalg.norm(z))
    return ((z / n) if n > 1e-8 else z)[None, :]


def _encode(slots, world=None, sem=None, out: str = "z") -> np.ndarray | None:
    """槽位 → (1, 64) latent。优先真编码器；缺失则回退固定投影。

    out="next" 时按 `sem` 给出的动作语义跑 W 的**动作条件化** next 输出；
    夜班读出的训练输入必须是它（z→z_next 的线性映射打不过 W 自己的 next，
    实测 holdout cos 0.84 vs 0.96，见 §11.21）。回退投影只支持 out="z"。
    """
    try:
        from . import trace_adapter as ta
    except Exception:                                   # noqa: BLE001
        return None
    fn = getattr(ta, "encode_slots", None)
    if callable(fn):
        try:
            z = fn(slots, world=world, sem=sem, out=out)
        except Exception:                               # noqa: BLE001
            z = None
        if z is not None:
            arr = np.asarray(z, dtype=np.float32).reshape(1, -1)
            if arr.shape[1] == ZDIM:
                return arr
            return None                  # 维度不符（如 v4 128d）不静默截断
    if out != "z":
        return None
    try:
        return _fallback_encode(slots, ta)
    except Exception:                                   # noqa: BLE001
        return None


def _utility(z_batch: np.ndarray) -> np.ndarray:
    """隐藏单元效用 = 该单元在批次上的激活方差（Dohare 口径的廉价代理）。

    方差≈0 = 休眠（恒定输出）；方差极小且彼此高度相关 = 趋同。
    """
    return z_batch.var(axis=0)


def _reinit_dormant(w: np.ndarray, util: np.ndarray, frac: float,
                    rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """把效用最低的 frac 比例单元重初始化（小随机），返回 (新权重, 重置数)。"""
    n = len(util)
    if n == 0:
        return w, 0
    kk = max(1, int(n * frac))
    idx = np.argsort(util)[:kk]
    dormant = idx[util[idx] < DORMANT_THRESH]
    if len(dormant) == 0:
        return w, 0
    w = w.copy()
    w[dormant] = (rng.standard_normal((len(dormant), w.shape[1]))
                  .astype(w.dtype) * 1e-3)
    return w, int(len(dormant))


def _plasticity_mode(k) -> str:
    """抗可塑性丧失的路线：reinit（默认）/ l2init / off；未知值退回 reinit。"""
    try:
        m = str(k.kv_get(PLASTICITY_KEY) or "reinit").strip().lower()
    except Exception:                                   # noqa: BLE001
        m = "reinit"
    return m if m in PLASTICITY_MODES else "reinit"


def _l2init_shrink(w: np.ndarray, lam: float = L2INIT_LAMBDA,
                   init: np.ndarray | None = None) -> np.ndarray:
    """L2-Init（Lyle 2023）：把权重向初始化收缩 lam 比例。

    读出权重的初始化就是零矩阵（无版本时 `_load_prev` 返回零），所以默认
    等价于 `w ← (1-λ)·w`：每夜把上一夜学到的修正往回拉一点，给新分布留出
    可塑空间——与"每 7 夜重初始化 2% 单元"是两条互补的抗僵死路线。
    """
    base = np.zeros_like(w) if init is None \
        else np.asarray(init, dtype=w.dtype)
    return (base + (1.0 - float(lam)) * (w - base)).astype(w.dtype)


def _anchor_hit(ZP: np.ndarray, ZT: np.ndarray, W: np.ndarray) -> float | None:
    """锚集命中率：修正后与真值的余弦相似度 > 0.9 记一次命中。"""
    if len(ZP) == 0:
        return None
    pred = ZP + ZP @ W
    num = (pred * ZT).sum(1)
    den = np.maximum(np.linalg.norm(pred, axis=1) *
                     np.linalg.norm(ZT, axis=1), 1e-8)
    return float(((num / den) > 0.9).mean())


def _load_prev_map(k) -> tuple[dict, int | None]:
    """上一版未回滚的读出权重，按世界分桶：{world: (64,64)}。

    兼容旧格式：`blob["W"]` 是 list 时视为全局（`"*"` 桶，对全世界生效）。
    新格式按世界分桶——全局 W 在别的世界是负迁移（2026-12-05 实测 sokoban −4.9pp、
    auction −8.8pp），分桶是唯一能同时满足「本世界提升」与「不伤别人」的形态。
    """
    try:
        from . import param_consolidate as pcon
        pcon._ensure(k)
        prev = pcon.active(k, NAME)
    except Exception:                                   # noqa: BLE001
        return {}, None
    if not prev:
        return {}, None
    try:
        ver = int(prev["version"])
    except (KeyError, TypeError, ValueError):
        ver = None
    blob = prev.get("blob") or {}
    W = blob.get("W") if isinstance(blob, dict) else None
    out: dict = {}
    if isinstance(W, list):
        try:
            out["*"] = np.asarray(W, dtype=np.float32).reshape(ZDIM, ZDIM)
        except (TypeError, ValueError):
            pass
    elif isinstance(W, dict):
        for world, mat in W.items():
            try:
                arr = np.asarray(mat, dtype=np.float32).reshape(ZDIM, ZDIM)
                if np.isfinite(arr).all() and arr.any():
                    out[str(world)] = arr
            except (TypeError, ValueError):
                continue
    return out, ver


def _fit_prototypes(ZP_all: np.ndarray, ZT_all: np.ndarray,
                    *, max_k: int = 6, min_cluster: int = 24) -> dict | None:
    """Phase F3'：世界无关的潜空间原型聚类与分段岭回归（零 world 名依赖）。

    按单位化潜向量做确定性 farthest-first + 4 轮 Lloyd 聚类，每簇独立拟合
    64×64 残差读出矩阵。未见世界靠 `latent_readout.route_prototype` 软路由，
    同时避免全局单矩阵负迁移（理念 #2 + L2 零样本迁移）。
    """
    n = int(len(ZP_all))
    if n < min_cluster:
        return None
    norms = np.maximum(np.linalg.norm(ZP_all, axis=1, keepdims=True), 1e-8)
    Zhat = (ZP_all / norms).astype(np.float32)
    k = max(1, min(int(max_k), n // min_cluster))
    # 确定性初始化中心：从第 0 点起逐次选最远样本
    idxs = [0]
    for _ in range(1, k):
        C_cur = Zhat[idxs]
        d2 = np.min(np.sum((Zhat[:, None, :] - C_cur[None, :, :]) ** 2, axis=2),
                    axis=1)
        idxs.append(int(np.argmax(d2)))
    C = Zhat[idxs].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(4):
        d2 = np.sum((Zhat[:, None, :] - C[None, :, :]) ** 2, axis=2)
        labels = np.argmin(d2, axis=1).astype(np.int32)
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                mu = Zhat[mask].mean(axis=0)
                mn = float(np.linalg.norm(mu))
                C[j] = (mu / mn) if mn > 1e-8 else mu
    centroids, mats = [], []
    for j in range(k):
        mask = labels == j
        cnt = int(mask.sum())
        if cnt < min_cluster:
            continue
        P = ZP_all[mask].astype(np.float32)
        T = ZT_all[mask].astype(np.float32)
        A = P.T @ P + max(1e-3, RIDGE_REL * cnt) * np.eye(ZDIM, dtype=np.float32)
        B = P.T @ (T - P)
        try:
            W_j = np.linalg.solve(A, B).astype(np.float32)
        except np.linalg.LinAlgError:
            W_j = np.linalg.lstsq(A, B, rcond=None)[0].astype(np.float32)
        if np.isfinite(W_j).all() and W_j.any():
            centroids.append(np.round(C[j], 5).tolist())
            mats.append(np.round(W_j, 5).tolist())
    if not centroids:
        return None
    return {"k": len(centroids), "centroids": centroids, "W": mats}


def _zeros() -> np.ndarray:
    return np.zeros((ZDIM, ZDIM), dtype=np.float32)


def _sha(W: np.ndarray) -> str:
    return hashlib.blake2b(
        np.round(W, 5).tobytes(), digest_size=8).hexdigest()[:16]


def _proto_anchor_hit(ZP: np.ndarray, ZT: np.ndarray,
                      protos: dict | None) -> float | None:
    """在留出锚集上评估潜空间原型路由读出命中率（复用 _anchor_hit 便于单测桩）。"""
    if len(ZP) == 0:
        return None
    if not isinstance(protos, dict):
        return _anchor_hit(ZP, ZT, _zeros())
    from . import latent_readout as _lr

    blob = {"prototypes": protos}
    hits: list[float] = []
    for i in range(len(ZP)):
        W_i = _lr.route_prototype(blob, ZP[i])
        if W_i is None:
            W_i = _zeros()
        h = _anchor_hit(ZP[i:i + 1], ZT[i:i + 1], W_i)
        if h is not None:
            hits.append(float(h))
    return float(sum(hits) / len(hits)) if hits else None


def run(k, *, budget_ms: int = BUDGET_MS, max_items: int = MAX_ITEMS,
        now_ts=None) -> dict:
    """夜班入口。幂等：无料 → skipped；同日重复 → skipped。"""
    # V2b 版本隔离：64d 残差读出只在 v3 生效；v4 激活（128d）时跳过不崩溃。
    try:
        from . import trace_runtime as _tr
        if int(_tr.model_z_dim()) != ZDIM:
            return _skip("z_dim_mismatch_v4")
    except Exception:                                   # noqa: BLE001
        pass
    ts = time.time() if now_ts is None else now_ts
    day = time.strftime("%Y-%m-%d", time.gmtime(ts))
    try:
        if k.kv_get(LAST_KEY) == day:
            return _skip("already_consolidated_today")
    except Exception:                                   # noqa: BLE001
        pass                                            # 读不到标记 → 照跑

    pairs = _fetch_pairs(k, max_items)
    if not pairs:
        return _skip("no_shadow_pairs")                 # 无料不空转、不建表

    t0 = time.perf_counter()
    by_world: dict[str, dict] = {}
    for r in pairs:
        if (time.perf_counter() - t0) * 1000.0 > budget_ms:
            break
        # ZP 必须是 W 的动作条件化 next（不是状态 z）；没有 sem 的旧行跳过
        # （动作未知 → next 退化成 noop，训练目标会错）。
        if not r.get("sem"):
            continue
        world = str(r.get("world") or "unknown")
        zp = _encode(r["prev"], world, sem=r["sem"], out="next")
        zt = _encode(r["next"], world, out="z")
        if zp is not None and zt is not None:
            d = by_world.setdefault(world, {"p": [], "t": [], "refs": []})
            d["p"].append(zp[0])
            d["t"].append(zt[0])
            d["refs"].append(_ref(r["prev"]))
    if not by_world:
        return _skip("no_encodable_pairs")

    # ── 1. 快权重诊断：刀2 的在线修正**不叠加**到读出 W ──
    # 2026-12-05 实测：LS 读出 |W|=1.67、锚集 1.00、留出 cos 0.975；
    # 叠加 delta（|delta|=1.40）后锚集 0.84、留出 0.944——delta 是运行时
    # 另一条消费者（latent_readout 的 fw 路径）已经在线施加的修正，
    # 再折进 W 等于双重计数且量纲不同。这里只记录范数供审计。
    delta = np.zeros((ZDIM, ZDIM), dtype=np.float32)
    try:
        from . import fast_weight as fwm
        fw = fwm.of(k)
        if fw is not None:
            d = np.asarray(fw.delta(), dtype=np.float32)
            if d.shape == (ZDIM, ZDIM):
                delta = d
    except Exception:                                   # noqa: BLE001
        pass
    distilled = float(np.linalg.norm(delta))

    # ── 2. 读出层受限微调（按世界分桶；纯最小二乘，不用反传）──
    #    W 学"变化量"而非"下一状态"：ZP + ZP@W ≈ ZT。
    #    每个世界留前 50 条作锚集（不参与训练）；样本 < MIN_FIT_SAMPLES 的桶跳过。
    nights = int(k.kv_get(NIGHTS_KEY) or 0) + 1
    mode = _plasticity_mode(k)
    tracked = nights % UTILITY_EVERY == 0
    W_prev_map, prev_v = _load_prev_map(k)
    prev_row = None
    try:
        from . import param_consolidate as pcon
        prev_row = pcon.active(k, NAME)
    except Exception:                                   # noqa: BLE001
        prev_row = None
    prev_blob = (prev_row.get("blob")
                 if isinstance(prev_row, dict) and isinstance(prev_row.get("blob"), dict)
                 else None)
    new_map: dict[str, list] = {}
    per_world: dict[str, dict] = {}
    refs_all: list = []
    W_list: list = []
    acc_train_p: list[np.ndarray] = []
    acc_train_t: list[np.ndarray] = []
    acc_anchor_p: list[np.ndarray] = []
    acc_anchor_t: list[np.ndarray] = []
    fitted = 0
    rolled_all = True
    n_reinit_total = 0
    lam = 0.0
    for idx, world in enumerate(sorted(by_world)):
        d = by_world[world]
        ZP = np.stack(d["p"]).astype(np.float32)
        ZT = np.stack(d["t"]).astype(np.float32)
        n_w = int(len(ZP))
        if n_w < MIN_FIT_SAMPLES:
            per_world[world] = {"n": n_w, "skipped": "insufficient_samples"}
            continue
        fitted += 1
        refs_all += d["refs"]
        if n_w > ANCHOR_N:
            A_P, A_T = ZP[:ANCHOR_N], ZT[:ANCHOR_N]
            T_P, T_T = ZP[ANCHOR_N:], ZT[ANCHOR_N:]
        else:
            A_P, A_T = ZP, ZT
            T_P, T_T = ZP, ZT
        A = (T_P.T @ T_P
             + max(1e-3, RIDGE_REL * n_w) * np.eye(ZDIM, dtype=np.float32))
        B = T_P.T @ (T_T - T_P)
        try:
            W_new = np.linalg.solve(A, B).astype(np.float32)
        except np.linalg.LinAlgError:                   # 极端退化 → 不硬算
            W_new = np.linalg.lstsq(A, B, rcond=None)[0].astype(np.float32)

        # 抗可塑性丧失：逐桶做，rng 由 (nights, 桶序号) 固定，可复现。
        util = _utility(T_P)
        n_reinit = 0
        if mode == "reinit" and tracked:
            rng = np.random.default_rng(nights * 1000 + idx)
            W_new, n_reinit = _reinit_dormant(W_new, util, REINIT_FRAC, rng)
        elif mode == "l2init":
            W_new = _l2init_shrink(W_new, L2INIT_LAMBDA)
            lam = L2INIT_LAMBDA
        n_reinit_total += n_reinit

        # 锚集门控：只比这个桶自己的「新 vs 旧」。
        W_prev = W_prev_map.get(world, W_prev_map.get("*", _zeros()))
        before = _anchor_hit(A_P, A_T, W_prev)
        after = _anchor_hit(A_P, A_T, W_new)
        drop = (before - after) if (before is not None
                                    and after is not None) else 0.0
        rolled = bool(drop > DROP_PP + 1e-9)
        if rolled:
            _journal(k, "deep_consolidate_rollback",
                     {"reason": "anchor_drop", "world": world,
                      "drop": round(float(drop), 5), "limit": DROP_PP,
                      "anchor_before": before, "anchor_after": after,
                      "n": n_w, "prev_version": prev_v})
            if world in W_prev_map:
                new_map[world] = np.round(W_prev, 5).tolist()
        else:
            new_map[world] = np.round(W_new, 5).tolist()
            W_list.append(W_new)
            acc_train_p.append(T_P)
            acc_train_t.append(T_T)
            acc_anchor_p.append(A_P)
            acc_anchor_t.append(A_T)
        rolled_all = rolled_all and rolled
        per_world[world] = {
            "n": n_w, "fitted": True, "rolled": bool(rolled),
            "anchor_before": before,
            "anchor_after": after if not rolled else before,
            "anchor_after_raw": after, "drop": round(float(drop), 5),
            "n_reinit": n_reinit,
            "util_mean": round(float(util.mean()), 6)}
    if not fitted:
        _journal(k, "deep_consolidate_skip",
                 {"reason": "insufficient_samples_all_worlds",
                  "need": MIN_FIT_SAMPLES,
                  "worlds": {w: v.get("n") for w, v in per_world.items()}})
        return _skip(f"insufficient_samples_all_worlds(<{MIN_FIT_SAMPLES})")

    if rolled_all:
        new_map = {}
    else:
        # 没有新样本的旧桶原样保留（夜班不能因为今天没玩某个世界就忘掉它）。
        for world, mat in W_prev_map.items():
            if world != "*" and world not in new_map and world not in per_world:
                new_map[world] = np.round(mat, 5).tolist()

    # ── 2.5 世界无关潜空间原型路由（Phase F3' + P1.4 去锚泄漏 + 锚门控）──
    prototypes = None
    if not rolled_all and acc_train_p and acc_train_t:
        prev_prototypes = (prev_blob.get("prototypes")
                           if isinstance(prev_blob, dict)
                           and isinstance(prev_blob.get("prototypes"), dict)
                           else None)
        try:
            prototypes = _fit_prototypes(
                np.concatenate(acc_train_p, axis=0),
                np.concatenate(acc_train_t, axis=0),
            )
        except Exception:                               # noqa: BLE001
            prototypes = None
        if prototypes is not None and acc_anchor_p and acc_anchor_t:
            A_P_all = np.concatenate(acc_anchor_p, axis=0)
            A_T_all = np.concatenate(acc_anchor_t, axis=0)
            p_before = _proto_anchor_hit(A_P_all, A_T_all, prev_prototypes)
            p_after = _proto_anchor_hit(A_P_all, A_T_all, prototypes)
            if (p_before is not None and p_after is not None
                    and (p_before - p_after) > DROP_PP + 1e-9):
                _journal(k, "deep_consolidate_proto_rollback",
                         {"drop": round(float(p_before - p_after), 5),
                          "limit": DROP_PP,
                          "anchor_before": p_before,
                          "anchor_after": p_after})
                prototypes = prev_prototypes

    # ── 2.6 夜班把外置快价值头向慢权重蒸馏并经探针 MSE 门控持久化 ──
    _vh = None
    vh_snap = None
    vh_modified = False
    vh_blob = None
    try:
        from . import fast_weight as _fw_c
        has_prev_vh = (isinstance(prev_blob, dict)
                       and isinstance(prev_blob.get("value_head"), dict))
        if getattr(k, "_value_head", None) is not None or has_prev_vh:
            _vh = _fw_c.value_head_of(k)
            vh_snap = _vh.snapshot_state()
            if (not rolled_all
                    and (_vh.n > 0 or bool(np.any(_vh.w_fast))
                         or bool(np.any(_vh.w_slow)))):
                mse0 = _vh.anchor_mse()
                _vh.consolidate_to_slow(alpha=0.25)
                vh_modified = True
                mse1 = _vh.anchor_mse()
                if mse0 is not None and mse1 is not None and (mse1 - mse0) > 0.02:
                    _vh.restore_state(vh_snap)
                    vh_modified = False
                    if has_prev_vh:
                        vh_blob = prev_blob["value_head"]
                else:
                    vh_blob = _vh.slow_blob()
    except Exception:                                   # noqa: BLE001
        vh_blob = None

    rolled = bool(rolled_all)
    primary = max((v for v in per_world.values() if v.get("fitted")),
                  key=lambda v: v["n"], default={})
    before = primary.get("anchor_before")
    after = primary.get("anchor_after")
    drop = primary.get("drop", 0.0)
    n = int(sum(v.get("n", 0) for v in per_world.values()))
    blob = {"W": new_map,
            "n": {w: v.get("n", 0) for w, v in per_world.items()},
            "per_world": per_world,
            "delta_frob": round(distilled, 5)}
    if prototypes is not None:
        blob["prototypes"] = prototypes
    if vh_blob is not None:
        blob["value_head"] = vh_blob
    metrics = {"anchor_before": before, "anchor_after": after,
               "anchor_after_raw": primary.get("anchor_after_raw"),
               "drop": drop, "n": n, "n_worlds": fitted,
               "n_reinit": n_reinit_total,
               "utility_tracked": bool(tracked),
               "plasticity": mode, "l2init_lambda": lam,
               "delta_frob": round(distilled, 5),
               "per_world": per_world}
    sha_vec = (np.concatenate([np.asarray(m, dtype=np.float32).reshape(-1)
                               for m in W_list])
               if W_list else _zeros().reshape(-1))
    try:
        from .contracts import OrganVariant
        from . import evolution_gate as egate

        anchor_delta = (1.0 if (rolled and (before is None or after is None))
                        else float(drop))
        if before is not None and rolled:
            gate_after = float(before) - max(float(drop), DROP_PP + 1e-4)
        else:
            gate_after = after
        variant = OrganVariant(
            organ_id=NAME,
            parent_epoch=int(prev_v or 0),
            blob=blob,
            train_refs_sha=_sha(sha_vec),
            anchor_delta=anchor_delta,
        )

        def _on_commit(new_ver: int) -> None:
            fw_inst = getattr(k, "_fast_weight", None)
            if fw_inst is not None:
                fw_inst.reset_for_epoch(new_ver)
                try:
                    from . import fast_weight as _fw_m
                    _fw_m.save_snapshot(k)
                except Exception:                       # noqa: BLE001
                    pass

        def _on_rollback() -> None:
            if vh_modified and _vh is not None and vh_snap is not None:
                _vh.restore_state(vh_snap)

        gate_res = egate.propose_and_commit(
            k,
            variant,
            anchor_before=before,
            anchor_after=gate_after,
            drop_pp=DROP_PP,
            train_refs=refs_all,
            algo="deep_consolidate",
            metrics_extra=metrics,
            on_commit=_on_commit,
            on_rollback=_on_rollback,
        )
        ver = gate_res["version"]
        rolled = bool(gate_res["rolled_back"])
    except Exception:                                   # noqa: BLE001
        raise                                           # 交给 sleep 记 sleep_error

    k.kv_set(LAST_KEY, day)
    k.kv_set(NIGHTS_KEY, str(nights))
    return {"ok": True, "skipped": None, "name": NAME, "version": ver,
            "nights": nights, "n": n,
            "anchor_before": before, "anchor_after": after,
            "drop": round(float(drop), 5), "rolled_back": rolled,
            "n_reinit": n_reinit_total, "utility_tracked": bool(tracked),
            "plasticity": mode, "l2init_lambda": lam,
            "delta_frob": round(distilled, 5),
            "per_world": per_world,
            "sec": round(time.perf_counter() - t0, 2)}
