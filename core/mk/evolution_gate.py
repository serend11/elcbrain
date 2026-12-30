"""宪法微核演化闸门（Phase P1.4 · EvolutionGate）。

将身体可进化器官（如 `trace_w_deep`、`ValueHead` 等）的提案校验、锚集回滚、
版本谱系记账、纪元号切换与运行时读出缓存失效收口到统一不可变微核入口。

设计约束：
- 顶层仅导入标准库与 `.contracts`（零加载期环）；
- 通过惰性导入 `.param_consolidate` 复用 `param_version` 谱系表；
- 锚集下降 > `drop_pp` 或 holdout 校验不通过 → 自动记为 `rolled_back=1`
  并保持 `epoch_id = prev_epoch`，不污染线上生效版本。
"""
from __future__ import annotations

from typing import Any, Callable

from .contracts import OrganVariant

DROP_PP = 0.02


def _set_organ_epoch(k, organ_id: str, epoch: int) -> None:
    if k is None:
        return
    epochs = getattr(k, "_organ_epochs", None)
    if not isinstance(epochs, dict):
        epochs = {}
        setattr(k, "_organ_epochs", epochs)
    epochs[str(organ_id)] = int(epoch)


def _invalidate_caches(k) -> None:
    if k is None:
        return
    for attr in ("_deep_blob_cache", "_deep_readout_cache"):
        if hasattr(k, attr):
            setattr(k, attr, None)


def _log_journal(k, op: str, after: dict[str, Any]) -> None:
    if k is None or not hasattr(k, "_journal"):
        return
    try:
        k._journal(op, "kv", None, after=after)
    except Exception:                                   # noqa: BLE001
        pass


def active_epoch(k, organ_id: str) -> int:
    """返回 `param_version` 中该器官最新未回滚整数版本号（无则 0）。"""
    if k is None or not organ_id or not hasattr(k, "db"):
        return 0
    from . import param_consolidate as pcon

    try:
        if not pcon._table_exists(k, pcon.VERSION_TABLE):
            return 0
        row = k.db.execute(
            f"SELECT version FROM {pcon.VERSION_TABLE} "
            "WHERE name=? AND coalesce(rolled_back, 0)=0 "
            "ORDER BY cast(version AS integer) DESC LIMIT 1",
            (str(organ_id),),
        ).fetchone()
        return int(row[0]) if row and row[0] is not None else 0
    except Exception:                                   # noqa: BLE001
        return 0


def propose_and_commit(
    k,
    variant: OrganVariant,
    *,
    anchor_before: float | None = None,
    anchor_after: float | None = None,
    anchor_fn: Callable[[Any, dict[str, Any]], tuple[float | None, float | None]] | None = None,
    holdout_fn: Callable[[dict[str, Any]], bool] | None = None,
    drop_pp: float = DROP_PP,
    train_refs: list | None = None,
    algo: str = "evolution_gate",
    metrics_extra: dict[str, Any] | None = None,
    prev_blob: dict[str, Any] | None = None,
    on_commit: Callable[[int], Any] | None = None,
    on_rollback: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """校验 OrganVariant（锚集 + holdout），原子提交或回滚。"""
    from . import param_consolidate as pcon

    pcon._ensure(k)
    prev_row = pcon.active(k, variant.organ_id)
    prev_epoch = int(prev_row["version"]) if prev_row else 0

    if callable(anchor_fn):
        base_blob = prev_blob if prev_blob is not None else (
            prev_row["blob"] if prev_row else None
        )
        before, after = anchor_fn(base_blob, variant.blob)
    else:
        before, after = anchor_before, anchor_after

    if before is not None and after is not None:
        drop = round(float(before) - float(after), 4)
    else:
        drop = float(variant.anchor_delta)

    if callable(holdout_fn):
        holdout_ok = bool(holdout_fn(variant.blob))
    elif variant.holdout_ci is not None:
        holdout_ok = float(variant.holdout_ci[0]) >= 0.0
    else:
        holdout_ok = True

    rolled = bool((drop > float(drop_pp) + 1e-9) or not holdout_ok)
    ver = pcon._next_version(k, variant.organ_id)
    metrics: dict[str, Any] = {
        "anchor_before": before,
        "anchor_after": after,
        "drop": drop,
        "holdout_ok": holdout_ok,
        "rolled_back": rolled,
    }
    if metrics_extra:
        metrics.update(metrics_extra)

    pcon._record(
        k,
        variant.organ_id,
        ver,
        variant.blob,
        list(train_refs or []),
        variant.train_refs_sha,
        metrics,
        prev_epoch or None,
        rolled,
        algo=algo,
    )

    if rolled:
        if callable(on_rollback):
            on_rollback()
        _log_journal(
            k,
            "evolution_rollback",
            {
                "organ": variant.organ_id,
                "version": ver,
                "prev_epoch": prev_epoch,
                "drop": drop,
                "holdout_ok": holdout_ok,
            },
        )
        return {
            "ok": True,
            "organ_id": variant.organ_id,
            "version": ver,
            "epoch_id": prev_epoch,
            "prev_epoch": prev_epoch,
            "anchor_before": before,
            "anchor_after": after,
            "drop": drop,
            "rolled_back": True,
            "holdout_ok": holdout_ok,
        }

    _set_organ_epoch(k, variant.organ_id, ver)
    _invalidate_caches(k)
    if callable(on_commit):
        on_commit(ver)
    _log_journal(
        k,
        "evolution_commit",
        {
            "organ": variant.organ_id,
            "version": ver,
            "prev_epoch": prev_epoch,
            "drop": drop,
        },
    )
    return {
        "ok": True,
        "organ_id": variant.organ_id,
        "version": ver,
        "epoch_id": ver,
        "prev_epoch": prev_epoch,
        "anchor_before": before,
        "anchor_after": after,
        "drop": drop,
        "rolled_back": False,
        "holdout_ok": holdout_ok,
    }


def rollback(k, organ_id: str) -> dict[str, Any]:
    """手动回滚指定器官当前生效版本，清理读出缓存并刷新纪元号。"""
    from . import param_consolidate as pcon

    oid = str(organ_id or "")
    if k is None or not oid or not hasattr(k, "db"):
        return {"ok": False, "organ_id": oid, "epoch_id": 0, "rolled_back": False}
    if not pcon._table_exists(k, pcon.VERSION_TABLE):
        _invalidate_caches(k)
        _set_organ_epoch(k, oid, 0)
        return {"ok": True, "organ_id": oid, "version": None, "epoch_id": 0, "rolled_back": False}

    cur = pcon.active(k, oid)
    if not cur:
        _invalidate_caches(k)
        _set_organ_epoch(k, oid, 0)
        return {"ok": True, "organ_id": oid, "version": None, "epoch_id": 0, "rolled_back": False}

    cur_ver = int(cur["version"])
    k.db.execute(
        f"UPDATE {pcon.VERSION_TABLE} SET rolled_back=1 WHERE name=? AND version=?",
        (oid, str(cur_ver)),
    )
    k.db.commit()
    _invalidate_caches(k)
    new_epoch = active_epoch(k, oid)
    _set_organ_epoch(k, oid, new_epoch)
    _log_journal(
        k,
        "evolution_rollback",
        {"organ": oid, "version": cur_ver, "prev_epoch": new_epoch, "reason": "manual_rollback"},
    )
    return {
        "ok": True,
        "organ_id": oid,
        "version": cur_ver,
        "epoch_id": new_epoch,
        "prev_epoch": new_epoch,
        "rolled_back": True,
    }


def lineage(k, organ_id: str, limit: int = 10) -> list[dict]:
    """返回指定器官的版本演化谱系（最新在前）。"""
    from . import param_consolidate as pcon

    return pcon.versions(k, str(organ_id), limit=limit)
