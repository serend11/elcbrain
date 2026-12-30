"""快权重 / 夜班读出的运行时消费者（刀2 读侧 + 刀3 读出加载器）。

为什么需要
----------
`fast_weight`（刀2）与 `deep_consolidate`（刀3）都已实现，但**运行时没有消费者**：

· 刀2 只把修正后的 latent 写进 `payload["next_latent"]`，不改 entities/reward/done；
· 刀3 把读出矩阵 W 写进 `param_version`，没有任何地方读它。

学得再好也不影响行为——这是上轮代码审查的两条 major。本模块就是那两个消费者。

读侧怎么接（架构事实，2026-12-05 实测）
--------------------------------------
`models/trace_w.onnx` 的所有头（type/dx/dy/attr/ptr/rew/done）都在**图内**由 z
算出，导出图的输入里**没有 z**。所以"把修正后的 latent 喂回图里重新解码"在不改
`models/` 的前提下做不到（硬约束禁止改 models/），零训练的读出只剩一条路：
**latent 空间检索**——用修正后的 next latent 去查"自己过去的预测"（`ReadoutBank`），
命中条目的 entities/reward/done 就是本次预测。这是"检索 top1"口径，不是新解码器。

三条硬纪律
----------
1. 默认全关：kv `fast_weight.apply` / `deep_consolidate.apply` 默认 0。关着时
   **不检索、不读库、不写 payload 键**，返回的 Prediction 逐位同旧行为；
2. 修正为零（快权重冷启动 / 无生效版本 / 零矩阵）→ 不检索，逐位同旧行为；
3. 只读产物：不动 `models/`、不动训练脚本、不联网。

口径（与训练侧逐字对齐）
------------------------
· 刀2：`next_corrected = fast_weight.apply(next)`——与既有 `payload["next_latent"]`
  同一口径；
· 刀3：`next_corrected = next + next @ W`——与 `deep_consolidate` 的最小二乘
  训练口径 `ZP + ZP@W ≈ ZT` 一致（ZP = W 的动作条件化 next，ZT = 真实下一
  状态的 z；2026-12-05 从 `z + z@W` 改正）；W 取 `param_version` 里**未回滚的
  当前生效版本**；
· 两者同开时刀3 覆盖（它学的是完整的 z→z_next 映射，叠上去是双重计数）。
"""
from __future__ import annotations

import json

import numpy as np

ZDIM = 64                     # trace_w.schema.json：z/next 都是 64 维
BANK_N = 256                  # 检索库容量（环形，进程内有效）
FW_APPLY_KEY = "fast_weight.apply"
DEEP_APPLY_KEY = "deep_consolidate.apply"
DEEP_NAME = "trace_w_deep"    # deep_consolidate.NAME
_KEEP = 7                     # param_consolidate.KEEP_VERSIONS


def _flag(k, key: str) -> bool:
    try:
        return str(k.kv_get(key) or "0") == "1"
    except Exception:                                   # noqa: BLE001
        return False


# ───────────────────────── 检索库 ─────────────────────────
class ReadoutBank:
    """自己过去预测的环形库：(next latent → entities/reward/done/agent)。

    检索是**非参数读出**：查询向量是修正后的 next latent，返回余弦最近的条目。
    库只在读侧开关打开时才写（默认关 → 零开销、零内存增长）。
    """

    def __init__(self, n: int = BANK_N, zdim: int = ZDIM):
        self.n, self.zdim = int(n), int(zdim)
        self.Z = np.zeros((self.n, self.zdim), dtype=np.float32)
        self.items: list = [None] * self.n
        self.i = 0
        self.count = 0

    def add(self, z, entities, reward: float, done_prob: float,
            agent=None) -> bool:
        zz = np.asarray(z, dtype=np.float32).reshape(-1)
        if zz.shape[0] < self.zdim or not np.isfinite(zz[:self.zdim]).all():
            return False
        self.Z[self.i] = zz[:self.zdim]
        self.items[self.i] = {
            "entities": np.asarray(entities, dtype=np.float32),
            "reward": float(reward),
            "done_prob": float(done_prob),
            "agent": None if agent is None
            else tuple(int(round(float(v))) for v in agent),
        }
        self.i = (self.i + 1) % self.n
        self.count = min(self.n, self.count + 1)
        return True

    def query(self, z) -> dict | None:
        """余弦 top1；空库 → None。"""
        if self.count == 0:
            return None
        zz = np.asarray(z, dtype=np.float32).reshape(-1)[:self.zdim]
        if zz.shape[0] != self.zdim or not np.isfinite(zz).all():
            return None
        Zs = self.Z[:self.count]
        den = np.maximum(np.linalg.norm(Zs, axis=1) *
                         max(1e-12, float(np.linalg.norm(zz))), 1e-12)
        sim = (Zs @ zz) / den
        j = int(np.argmax(sim))
        it = self.items[j]
        if it is None:
            return None
        out = dict(it)
        out["cos"] = float(sim[j])
        out["idx"] = j
        return out

    def stats(self) -> dict:
        return {"n": self.count, "cap": self.n, "zdim": self.zdim}


def _cur_zdim() -> int:
    """当前生效 latent 维度（v4 manifest 通过 → 128，否则 64）。"""
    try:
        from . import trace_runtime as _tr
        return int(_tr.model_z_dim())
    except Exception:                                   # noqa: BLE001
        return ZDIM


def bank_of(k) -> ReadoutBank:
    zdim = _cur_zdim()
    b = getattr(k, "_latent_bank", None)
    if b is None or int(getattr(b, "zdim", 0) or 0) != zdim:
        b = ReadoutBank(zdim=zdim)      # 换版即新库（旧 64d 条目隔离）
        setattr(k, "_latent_bank", b)
    return b


def reset(k) -> None:
    """清空检索库（跨世界切换 / 测试用）。"""
    setattr(k, "_latent_bank", None)


# ───────────────────────── 刀3：读出加载器 ─────────────────────────
def _active_version(k) -> int | None:
    """`param_version` 里 trace_w_deep 当前生效（未回滚）的版本号。

    与 `param_consolidate.active` 同一口径，但只取 (version, rolled_back) 两列，
    不解析 blob/metrics——预测路径上每步都要问一次，不能每次反序列化 64×64。
    """
    try:
        rows = k.db.execute(
            "SELECT version, rolled_back FROM param_version WHERE name=? "
            "ORDER BY cast(version AS integer) DESC LIMIT ?",
            (DEEP_NAME, _KEEP)).fetchall()
    except Exception:                                   # noqa: BLE001
        return None                                    # 表还没建 = 无版本
    for r in rows:
        try:
            if not int(r["rolled_back"] or 0):
                return int(r["version"])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _load_blob(k, ver: int) -> dict | None:
    try:
        row = k.db.execute(
            "SELECT blob FROM param_version WHERE name=? AND version=?",
            (DEEP_NAME, str(ver))).fetchone()
    except Exception:                                   # noqa: BLE001
        return None
    if not row:
        return None
    try:
        blob = json.loads(row["blob"] or "null")
    except (TypeError, ValueError):
        return None
    return blob if isinstance(blob, dict) else None


def route_prototype(blob: dict | None, z, *, tau: float = 0.35) -> np.ndarray | None:
    """Phase F3'：世界无关的潜空间原型软路由 g_k(z) = softmax(-||ẑ - μ_k||² / τ)。

    不读取任何 world 名称：按潜空间动力学向量距离软混合 K 个结构原型矩阵，
    使未见世界开局前几拍即获得正迁移（同时守住理念 #2 与 L2 零样本目标）。
    """
    if not isinstance(blob, dict) or z is None:
        return None
    protos = blob.get("prototypes")
    if not isinstance(protos, dict):
        return None
    cents = protos.get("centroids")
    mats = protos.get("W")
    if not isinstance(cents, list) or not isinstance(mats, list) or not cents:
        return None
    if len(cents) != len(mats):
        return None
    try:
        zv = np.asarray(z, dtype=np.float32).reshape(-1)
        dim = int(zv.shape[0])
        if dim not in (ZDIM, 128) or not np.isfinite(zv).all():
            return None
        zn = float(np.linalg.norm(zv))
        zhat = zv / zn if zn > 1e-8 else zv
        C = np.asarray(cents, dtype=np.float32).reshape(len(cents), dim)
        d2 = np.sum((C - zhat[None, :]) ** 2, axis=1)
        logits = -d2 / max(1e-4, float(tau))
        logits = logits - float(np.max(logits))
        w = np.exp(logits)
        w = w / max(1e-12, float(np.sum(w)))
        acc = np.zeros((dim, dim), dtype=np.float32)
        for wk, mk in zip(w, mats):
            arr = np.asarray(mk, dtype=np.float32).reshape(dim, dim)
            if np.isfinite(arr).all():
                acc += float(wk) * arr
        if not np.isfinite(acc).all() or not acc.any():
            return None
        return acc
    except Exception:                                   # noqa: BLE001
        return None


def _load_W(k, ver: int, world: str | None = None,
            z=None) -> np.ndarray | None:
    """按版本取读出矩阵：优先潜空间原型路由（当提供 z 且存在 prototypes），
    否则回退兼容按世界分桶或全局矩阵（保证历史测试与旧版本逐位兼容）。
    """
    blob = _load_blob(k, ver)
    if blob is None:
        return None
    if z is not None and isinstance(blob.get("prototypes"), dict):
        Wp = route_prototype(blob, z)
        if Wp is not None:
            return Wp
    W = blob.get("W")
    if isinstance(W, dict):
        W = W.get(str(world or "")) if world else None
    if not isinstance(W, list):
        return None
    try:
        arr = np.asarray(W, dtype=np.float32)
        if arr.ndim == 1:
            d = int(round(arr.size ** 0.5))
            if d * d != arr.size:
                return None
            arr = arr.reshape(d, d)
        elif arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            return None
    except (TypeError, ValueError):
        return None
    if arr.shape[0] != _cur_zdim():
        return None              # 旧版 64d 读出在 v4(128d) 下不适用（版本隔离）
    if not np.isfinite(arr).all() or not arr.any():
        return None                                    # 零矩阵 = 无修正
    return arr.astype(np.float32)


def deep_readout(k, world: str | None = None,
                 z=None) -> tuple[np.ndarray | None, int | None]:
    """当前生效版本的读出矩阵 W（未回滚那版）。

    提供 z 且生效版本含世界无关 `prototypes` 时，按潜空间原型软路由返回混合矩阵；
    否则按 (版本号, 世界) 缓存读取（向后兼容旧版）。
    """
    if k is None:
        return None, None
    ver = _active_version(k)
    if ver is None:
        setattr(k, "_deep_readout_cache", None)
        return None, None
    if z is not None:
        bcache = getattr(k, "_deep_blob_cache", None)
        if isinstance(bcache, dict) and bcache.get("version") == ver:
            blob = bcache.get("blob")
        else:
            blob = _load_blob(k, ver)
            setattr(k, "_deep_blob_cache", {"version": ver, "blob": blob})
        Wp = route_prototype(blob, z)
        if Wp is not None:
            return Wp, ver
    cache = getattr(k, "_deep_readout_cache", None)
    if (isinstance(cache, dict) and cache.get("version") == ver
            and cache.get("world") == str(world or "")):
        return cache.get("W"), ver
    W = _load_W(k, ver, world)
    setattr(k, "_deep_readout_cache",
            {"version": ver, "world": str(world or ""), "W": W})
    return W, ver


# ───────────────────────── 读侧主流程 ─────────────────────────
def read(k, dec: dict) -> dict:
    """dec（`trace_adapter.decode` 的返回）→ 修正后的 next latent。

    返回 {"next", "changed", "fw", "deep_version", "why"}：
    · 开关全关 → why="flags_off"，changed=False（默认路径，零副作用）；
    · 修正为零 → why="zero_correction"，changed=False;
    · 有修正 → next=(ZDIM,) float32，changed=True。
    """
    out = {"next": None, "changed": False, "fw": False,
           "deep_version": None, "why": None}
    if k is None or not isinstance(dec, dict):
        out["why"] = "no_kernel"
        return out
    fw_on = _flag(k, FW_APPLY_KEY)
    deep_on = _flag(k, DEEP_APPLY_KEY)
    if not fw_on and not deep_on:
        out["why"] = "flags_off"
        return out

    base = dec.get("next")
    base = None if base is None else np.asarray(base, dtype=np.float32)
    cur = base
    applied_deep = False
    if deep_on:
        W, ver = deep_readout(k, dec.get("world"), z=base)
        if W is not None and ver is not None and base is not None:
            # 2026-12-05：读出作用在 W 的 next（动作条件化），不是状态 z。
            # z→z_next 的线性映射永远打不过 W 自己的 next（实测 cos 0.84 vs
            # 0.96）；夜班拟合的口径也是 `next + next@W ≈ z2`。
            _dim = _cur_zdim()
            bb = base.reshape(-1)[:_dim]
            if bb.shape[0] == _dim and W.shape == (_dim, _dim):
                cur = (bb + bb @ W).astype(np.float32)   # 训练口径 ZP + ZP@W
                out["deep_version"] = ver
                applied_deep = True
    if fw_on and cur is not None:
        try:
            from . import fast_weight as fwm
            fw = fwm.of(k)
        except Exception:                               # noqa: BLE001
            fw = None
        if (fw is not None and fw.n >= fwm.MIN_N
                and (not applied_deep or fw.epoch_id == out["deep_version"])):
            cur = np.asarray(fw.apply(cur), dtype=np.float32)
            out["fw"] = True

    if cur is None:
        out["why"] = "no_latent"
        return out
    out["next"] = cur
    out["changed"] = bool(base is None or not np.array_equal(cur, base))
    if not out["changed"]:
        # 开着深读出但没有生效版本（被回滚/样本不足）与「修正为零」要分开，
        # 否则 30 夜排障时分不清「无需变」和「回滚了」。
        out["why"] = "no_active_version" if (deep_on and not out["fw"]) \
            else "zero_correction"
    return out


def apply_to_prediction(k, dec: dict, off, done_prob: float, agent_world):
    """把修正后的 latent 落到 Prediction 的字段上。

    返回 (entities, agent_crop, agent_world, reward, done_prob, info)：
    · 开关关 / 修正为零 → 原样返回，info=None（**不写 payload 键**，逐位同旧行为）;
    · 有修正 → 在检索库里查 top1，命中即替换 entities/reward/done；info 记口径。
    """
    ro = read(k, dec)
    if not ro["changed"]:
        return (dec["entities"], dec["agent"], agent_world,
                float(dec["reward"]), done_prob, None)

    bank = bank_of(k)
    hit = bank.query(ro["next"])
    # 本步自己的预测入库（在检索之后：不让当前步检索到自己）
    bank.add(dec.get("next"), dec["entities"], float(dec["reward"]),
             float(done_prob), dec.get("agent"))
    info = {"applied": False, "mode": "retrieval", "fw": bool(ro["fw"]),
            "deep_version": ro["deep_version"], "bank": bank.count,
            "cos": None, "why": None}
    if hit is None:
        info["why"] = "empty_bank"
        return (dec["entities"], dec["agent"], agent_world,
                float(dec["reward"]), done_prob, info)

    from . import trace_adapter as ta
    crop = hit.get("agent")
    world = ta.crop_to_world(crop, off) if (crop is not None and off is not None) \
        else (crop if crop is not None else agent_world)
    info["applied"] = True
    info["cos"] = round(float(hit["cos"]), 6)
    return (hit["entities"], crop, world, float(hit["reward"]),
            float(hit["done_prob"]), info)
