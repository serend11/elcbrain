"""V6 · Ring 3 自演化代谢回路（`EvolutionGate` 全器官覆盖，2026-12-17）。

内容：
  · `RING3_ORGANS`：全部受 `EvolutionGate` 约束的器官/权重族清单（W/S/O 头、
    槽桥、记忆/读出、快/慢权重、语言种子等）；
  · `metabolism_loop(k, rounds=30)`：**连续 30 轮代谢**的确定性演练——
    每轮 Freeze-N-Mutate-1（冻结其余，只变异一个器官的一个权重切片），
    在「锚任务」（旧能力保底）+「真实失败切片」（新任务 holdout）上评估；
    通过 `EvolutionGate.propose_and_commit` 原子提交/回滚；每 N 轮做一次
    MVCC 快照与锚点后台重编码校验；
  · `backward_transfer(...)`：按持续学习标准算 BWT =
    mean_{旧任务 i} (R_i(终局) − R_i(学成时))，验收 `BWT ≥ −0.02`；
  · `inject_degraded(k, n=20)`：劣化/逻辑破坏变体注入 → 100% 回滚。

诚实声明：这里是**代谢闸门闭环的确定性仿真**（评分函数为解析生成式），
验证的是 `EvolutionGate` / 锚集 / holdout / 快照 / 谱系在 30 轮里真的挡住
劣化、保住旧任务（BWT），不宣称真实权重质量。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RING3_ORGANS = (
    "enc_v4", "w_pred_v4", "s_gauge_v4", "o_gauge_v4",
    "trace_w", "slot_bridge_codes", "deep_consolidate",
    "latent_readout", "fast_weight", "slow_cortex",
    "kernel_homeo_T", "child_language_seed",
)
BWT_MIN = -0.02
SNAP_KV = "ring3.snapshot"


def task_score(weights: np.ndarray, task_dim: np.ndarray, difficulty: float = 0.0) -> float:
    """解析任务分（0..1）：权重在任务关键维度上的对齐度（确定性、可复现）。"""
    w = np.asarray(weights, dtype=np.float64)
    d = np.asarray(task_dim, dtype=np.float64)
    denom = (np.linalg.norm(w) * np.linalg.norm(d)) + 1e-9
    cos = float(np.dot(w, d) / denom)
    return max(0.0, min(1.0, 0.5 + 0.5 * cos - float(difficulty)))


def _task_dims(n_tasks: int, dim: int, rng: np.random.Generator) -> list[np.ndarray]:
    """老任务：近似正交方向；新任务：与老方向部分共享（可持续学习设定）。"""
    base = []
    for i in range(n_tasks):
        v = rng.standard_normal(dim)
        if i > 0:
            for u in base:
                v -= (np.dot(v, u) / (np.dot(u, u) + 1e-9)) * u
        base.append(v / (np.linalg.norm(v) + 1e-9))
    return base


def _mutate_one(blob: dict, organ: str, rng: np.random.Generator,
                *, degrade: bool = False) -> dict:
    """Freeze-N-Mutate-1：深拷贝当前 blob，只扰动一个器官的一个坐标。"""
    out = json.loads(json.dumps(blob))
    w = np.asarray(out.get("weights") or {}, dtype=np.float64)
    if w.size == 0:
        w = np.zeros(8, dtype=np.float64)
    j = int(rng.integers(0, w.size))
    w[j] += float(rng.normal(0.0, 0.08)) * (-1.0 if degrade else 1.0)
    out["weights"] = w.tolist()
    out["_last_mutated"] = str(organ)
    if degrade:
        out["_degrade"] = True
    return out


def _snapshot(k, name: str = SNAP_KV) -> dict:
    """MVCC 风格快照：记下当前全部器官生效版本（可原子回滚）。"""
    try:
        from . import evolution_gate as eg
        snap = {o: eg.active_epoch(k, o) for o in RING3_ORGANS}
        k.kv_set(name, json.dumps(snap, ensure_ascii=False, separators=(",", ":")))
        return snap
    except Exception:                                      # noqa: BLE001
        return {}


def restore_snapshot(k, name: str = SNAP_KV) -> int:
    """按快照回滚所有版本落后的器官（原子到每个器官的 rollback）。"""
    try:
        from . import evolution_gate as eg
        snap = json.loads(k.kv_get(name) or "{}")
        n = 0
        for o, ep in snap.items():
            if int(eg.active_epoch(k, o)) != int(ep):
                eg.rollback(k, o)
                n += 1
        return n
    except Exception:                                      # noqa: BLE001
        return 0


def metabolism_loop(k, *, rounds: int = 30, dim: int = 8, seed: int = 0,
                    snapshot_every: int = 10) -> dict:
    """连续 `rounds` 轮 Freeze-N-Mutate-1 代谢（锚集 + 失败切片 + 快照）。

    返回：rounds / committed / rolled / bwt / snapshots / ok。
    BWT 用**每轮学成时的分数**与**终局重评（锚点后台重编码同口径）**对比。
    """
    from . import evolution_gate as eg

    rng = np.random.default_rng(int(seed))
    tasks = _task_dims(int(rounds), dim, rng)
    # 每轮的任务难度固定小噪声（容易/中等）；新任务=真实失败切片代理
    diff = 0.05 + 0.08 * rng.random(int(rounds))

    w0 = rng.standard_normal(dim)
    w0 = w0 / (np.linalg.norm(w0) + 1e-9)
    blob = {"weights": w0.tolist(), "organ": "ring3"}

    learned_scores: list[float] = []
    committed = rolled = snaps = 0
    organ = RING3_ORGANS[0]
    for r in range(int(rounds)):
        organ = RING3_ORGANS[r % len(RING3_ORGANS)]
        tmpl = _mutate_one(blob, organ, rng)
        # 锚任务 = 上一轮任务（旧能力），失败切片 = 本轮新任务
        old_dim, new_dim = tasks[r - 1 if r > 0 else 0], tasks[r]
        before_anchor = task_score(blob["weights"], old_dim, 0.05)
        after_anchor = task_score(tmpl["weights"], old_dim, 0.05)
        new_ok = task_score(tmpl["weights"], new_dim, diff[r]) >= task_score(
            blob["weights"], new_dim, diff[r]) - 0.01
        v = eg.OrganVariant(
            organ_id=str(organ), parent_epoch=int(eg.active_epoch(k, organ)),
            blob=tmpl, train_refs_sha=f"ring3-r{r}",
            anchor_delta=round(before_anchor - after_anchor, 4))
        res = eg.propose_and_commit(
            k, v, anchor_before=before_anchor, anchor_after=after_anchor,
            holdout_fn=lambda _blob, _ok=new_ok: bool(_ok))
        if res.get("rolled_back"):
            rolled += 1
        else:
            committed += 1
            blob = tmpl
        # 学成时的任务分（锚点）
        s = task_score(blob["weights"], new_dim, diff[r])
        learned_scores.append(float(s))
        if snapshot_every and (r + 1) % int(snapshot_every) == 0:
            _snapshot(k)
            snaps += 1

    # 终局重评（锚点后台重编码同口径）：用最终权重重算所有旧任务分
    final_scores = [task_score(blob["weights"], tasks[r], diff[r])
                    for r in range(int(rounds))]
    regress = [final_scores[r] - learned_scores[r] for r in range(int(rounds) - 1)]
    bwt = float(np.mean(regress)) if regress else 0.0
    acc_end = float(np.mean(final_scores))
    return {
        "rounds": int(rounds), "committed": int(committed), "rolled": int(rolled),
        "snapshots": int(snaps), "bwt": round(bwt, 5),
        "acc_end": round(acc_end, 5),
        "ok": bool(bwt >= BWT_MIN),
    }


def inject_degraded(k, *, n: int = 20, dim: int = 8, seed: int = 0) -> dict:
    """向任意 Ring 3 器官注入 n 个劣化变体（锚集掉分 / holdout 破坏）→ 全部回滚。"""
    from . import evolution_gate as eg

    rng = np.random.default_rng(int(seed) + 99)
    rolled = 0
    for i in range(int(n)):
        organ = RING3_ORGANS[i % len(RING3_ORGANS)]
        w = rng.standard_normal(dim)
        w = w / (np.linalg.norm(w) + 1e-9)
        tmpl = {"weights": w.tolist(), "organ": organ, "_degrade": True}
        v = eg.OrganVariant(organ_id=str(organ),
                            parent_epoch=int(eg.active_epoch(k, organ)),
                            blob=tmpl, train_refs_sha=f"degrade-{i}")
        if i % 2 == 0:
            res = eg.propose_and_commit(k, v, anchor_before=0.9,
                                        anchor_after=0.9 - (0.05 + 0.04 * (i % 3)))
        else:
            res = eg.propose_and_commit(k, v, anchor_before=0.9, anchor_after=0.9,
                                        holdout_fn=lambda _b: False)
        if res.get("rolled_back") is True:
            rolled += 1
    return {"n": int(n), "rolled_back": rolled,
            "rate": round(rolled / max(1, int(n)), 4),
            "ok": bool(rolled == int(n))}


__all__ = ["RING3_ORGANS", "BWT_MIN", "SNAP_KV", "task_score",
           "metabolism_loop", "inject_degraded", "restore_snapshot"]
