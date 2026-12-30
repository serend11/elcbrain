"""睡眠第三档：参数巩固（M3.4，2026-12-01）。

SWS 末尾把当晚的经历批次喂给**已有的局部线性模型**（candidate.Field 的线性
TD 权重），不重训 BGE、不做反传、不写 raw。这是 R2 提案 P4 的最小现实版：
数据来自 experience 账本，学习规则是 candidate 既有的 `td`（局部 LMS），
产物是版本化的权重 checkpoint。

三件事，各有硬边界
------------------
· **只动局部线性权重**：训练对象是 `candidate.Field.w`（每动作一个 float32
  向量）。embedding、ranker 的查询特征、raw 一律不碰；不调 BGE 微调。
· **新旧交错 1:2**：新 = 窗口内的经历；旧 = 早于窗口、按 id 稳定哈希抽的
  可重放经历。只喂新的会把旧分布冲掉（CLS / Shin 2017 的遗忘对照）。
· **锚集门控**：固定 50 条留出探针（不参与当晚训练），夜训后命中率掉超过
  2pp → 回滚上一版。回滚是硬约束，不是建议。

可审计
------
版本写 `param_version`（本模块自建，不改 schema.sql）：name / version /
blob / train_refs / train_refs_sha / metrics / created_at / supersedes /
rolled_back。`versions(k, name)` 可回答"这版权重从哪些经历学的"。

预算
----
默认 ≤5 分钟墙钟、≤5000 条样本；超时按已处理条数截断，不半途丢版本。
`param_consolidate.last_day` 做每日幂等：同一晚重复触发直接 skipped。
无经历 → `{"ok": True, "skipped": "no_experience"}`，不空转、不报错、不落盘。
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timedelta, timezone

import numpy as np

from . import candidate
from .tdlearn import OPTIMISTIC_INIT

ANCHOR_N = 50                 # 锚集条数
DROP_PP = 0.02                # 锚集掉超过 2pp → 回滚
NEW_PER_OLD = (1, 2)          # 新:旧 = 1:2
DEFAULT_BUDGET_MS = 300_000   # 每晚 ≤5 分钟
DEFAULT_MAX_ITEMS = 5_000
FETCH_LIMIT = 2_000           # 单夜最多看多少行经历
KEEP_VERSIONS = 7             # 每个模型保留最近 7 版
VERSION_TABLE = "param_version"
HIT_TOL = 0.34                # |读出 − 目标| ≤ 0.34 记一次命中（0/1 目标时≈分类正确）


# ───────────────────────── 表 / 工具 ─────────────────────────
def _ensure(k) -> None:
    k.db.execute(
        f"CREATE TABLE IF NOT EXISTS {VERSION_TABLE} ("
        "name TEXT NOT NULL, version TEXT NOT NULL, algo TEXT, blob TEXT,"
        "train_refs TEXT, train_refs_sha TEXT, train_ref_count INTEGER,"
        "metrics TEXT, created_at TEXT, supersedes TEXT,"
        "rolled_back INTEGER NOT NULL DEFAULT 0,"
        "PRIMARY KEY(name, version))")
    k.db.commit()


def _table_exists(k, name: str) -> bool:
    return k.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,)).fetchone() is not None


def _dt(s):
    if not s:
        return None
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _h(rid) -> bytes:
    """稳定哈希：跨进程、跨版本不变（不用 Python 的 hash()）。"""
    return hashlib.blake2b(str(rid or "").encode("utf-8"), digest_size=8).digest()


def _target(row) -> float | None:
    """经历行 → 监督目标。actual 优先（0/1），退 reward 符号，再无则跳过。"""
    if row.get("target") is not None:
        return float(row["target"])
    a = row.get("actual")
    if a is not None:
        return float(a)
    r = row.get("reward")
    if r is not None and float(r) != 0.0:
        return 1.0 if float(r) > 0 else 0.0
    return None


def _norm(rows) -> list[dict]:
    """过滤出可训练的 (situation, action, target)；确定性保持输入顺序。"""
    out = []
    for r in rows:
        t = _target(r)
        s = str(r.get("situation") or "")
        a = str(r.get("action") or "")
        if t is None or not s or not a:
            continue
        out.append({"id": r.get("id"), "at": r.get("at"),
                    "situation": s, "action": a, "target": float(t)})
    return out


def _skip(reason: str) -> dict:
    return {"ok": True, "skipped": reason, "n": 0, "used": 0,
            "rolled_back": False}


# ───────────────────────── 批次 ─────────────────────────
def _fetch(k, limit: int = FETCH_LIMIT) -> list[dict]:
    if not _table_exists(k, "experience"):
        return []
    rows = k.db.execute(
        "SELECT id,at,activity,action,outcome,situation,actual,reward,predicted"
        " FROM experience ORDER BY at DESC, id DESC LIMIT ?",
        (max(1, int(limit)),)).fetchall()
    return [dict(r) for r in rows]


def _prepare(k, days: int, now_dt: datetime):
    """取经历 → 分锚集/新/旧。返回 (new, old, anchors) 或 None（无数据）。"""
    valid = _norm(_fetch(k))
    if not valid:
        return None
    older, recent = [], []
    for r in valid:
        d = _dt(r.get("at"))
        (older if (d is not None and d < now_dt - timedelta(days=max(0, int(days))))
         else recent).append(r)
    # 锚集优先从"更早、已学过"的经历里抽：那才是检验遗忘的探针。
    # 但锚集**至少给今晚留一条**：经历还少（<50）时若把当天全当锚，
    # 训练集恒为空，睡眠会永远 skipped（2026-12-01 整人验收发现）。
    cap = max(0, min(ANCHOR_N, len(valid) - 1))
    anchors = sorted(older, key=lambda r: _h(r["id"]))[:cap]
    if len(anchors) < cap:
        taken = {r["id"] for r in anchors}
        anchors += [r for r in sorted(recent, key=lambda r: _h(r["id"]))
                    if r["id"] not in taken][:cap - len(anchors)]
    aid = {r["id"] for r in anchors}
    new = [r for r in recent if r["id"] not in aid]
    old_pool = [r for r in older if r["id"] not in aid]
    cap = NEW_PER_OLD[1] * len(new)
    old = sorted(old_pool, key=lambda r: _h(r["id"]))[:cap]
    return new, old, anchors


def interleave(new, old, ratio=NEW_PER_OLD) -> list:
    """新:旧按 ratio 交错。旧不足时按实际条数走，不循环复制同一行。"""
    a, b = ratio
    out, oi = [], 0
    for item in new:
        for _ in range(a):
            out.append(item)
        for _ in range(b):
            if oi < len(old):
                out.append(old[oi])
                oi += 1
    out.extend(old[oi:])
    return out


# ───────────────────────── 训练 / 评估 ─────────────────────────
def _apply(f: candidate.Field, samples, budget_ms: int | None) -> tuple[int, bool]:
    """按顺序做局部线性 TD。返回 (实际处理条数, 是否超时截断)。"""
    t0 = time.monotonic()
    used = 0
    for i, s in enumerate(samples):
        if (i and i % 25 == 0 and budget_ms
                and (time.monotonic() - t0) * 1000.0 > budget_ms):
            return used, True
        f.td(s["situation"], s["action"], s["target"])
        used += 1
    return used, False


def _anchor_hit(f: candidate.Field, anchors) -> float | None:
    """锚集命中率：只用线性读出（value 里的 Q 表不参与），未见给乐观初值。"""
    if not anchors:
        return None
    hit = n = 0
    for r in anchors:
        t = _target(r)
        if t is None:
            continue
        v = f._readout(r["situation"], r["action"])
        v = OPTIMISTIC_INIT if v is None else v
        n += 1
        if abs(float(v) - float(t)) <= HIT_TOL:
            hit += 1
    return round(hit / n, 4) if n else None


def _snapshot(f: candidate.Field) -> dict:
    return {"dim": f.dim,
            "w": {a: [round(float(x), 5) for x in v] for a, v in f.w.items()},
            "touched": {a: sorted(t) for a, t in f.touched.items()}}


def _restore(f: candidate.Field, snap: dict) -> None:
    f.w = {a: np.array(v, dtype=np.float32) for a, v in (snap.get("w") or {}).items()}
    f.touched = {a: set(t) for a, t in (snap.get("touched") or {}).items()}


# ───────────────────────── 版本 ─────────────────────────
def _next_version(k, name: str) -> int:
    row = k.db.execute(
        f"SELECT max(cast(version AS integer)) FROM {VERSION_TABLE} WHERE name=?",
        (name,)).fetchone()
    return int((row[0] if row else 0) or 0) + 1


def _record(k, name: str, version: int, blob: dict, refs: list, sha: str,
            metrics: dict, supersedes, rolled_back: bool,
            *, algo: str = "candidate.field.td") -> None:
    k.db.execute(
        f"INSERT INTO {VERSION_TABLE}(name,version,algo,blob,train_refs,"
        "train_refs_sha,train_ref_count,metrics,created_at,supersedes,"
        "rolled_back) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (name, str(version), str(algo),
         json.dumps(blob, ensure_ascii=False),
         json.dumps(refs, ensure_ascii=False), sha, len(refs),
         json.dumps(metrics, ensure_ascii=False), _now_iso(),
         None if supersedes is None else str(supersedes),
         1 if rolled_back else 0))
    # 只保留最近 KEEP_VERSIONS 版（回滚窗口有限，磁盘有界）
    k.db.execute(
        f"DELETE FROM {VERSION_TABLE} WHERE name=? AND cast(version AS integer) "
        f"<= (SELECT max(cast(version AS integer)) FROM {VERSION_TABLE} "
        f"WHERE name=?) - ?", (name, name, KEEP_VERSIONS))
    k.db.commit()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def versions(k, name: str | None = None, limit: int = 10) -> list[dict]:
    """可回查：版本、权重 blob、train_refs、指标。新的在前。"""
    _ensure(k)
    sql = (f"SELECT * FROM {VERSION_TABLE}"
           + (" WHERE name=?" if name else "")
           + " ORDER BY name, cast(version AS integer) DESC LIMIT ?")
    args = ((name, limit) if name else (limit,))
    out = []
    for r in k.db.execute(sql, args):
        d = dict(r)
        for fld in ("blob", "train_refs", "metrics"):
            try:
                d[fld] = json.loads(d.get(fld) or "null")
            except (TypeError, ValueError):
                d[fld] = None
        d["rolled_back"] = bool(d.get("rolled_back"))
        out.append(d)
    return out


def active(k, name: str | None = None) -> dict | None:
    """当前生效版本：最近一版未回滚的；没有就返回 None。"""
    for d in versions(k, name, limit=KEEP_VERSIONS):
        if not d["rolled_back"]:
            return d
    return None


# ───────────────────────── 主流程 ─────────────────────────
def _run(k, new, old, anchors, *, field=None,
         budget_ms: int | None = DEFAULT_BUDGET_MS,
         max_items: int = DEFAULT_MAX_ITEMS) -> dict:
    """给定新/旧/锚集跑一夜。公开函数 consolidate 负责取数，测试可直接调。"""
    _ensure(k)
    name = candidate._key(k)
    f = field if field is not None else candidate.get(k)
    before = _anchor_hit(f, anchors)
    backup = _snapshot(f)
    prev = active(k, name)
    prev_v = int(prev["version"]) if prev else 0

    samples = interleave(new, old)
    truncated = False
    if max_items and len(samples) > int(max_items):
        samples = samples[:int(max_items)]
    used, truncated = _apply(f, samples, budget_ms)
    after = _anchor_hit(f, anchors)
    drop = round(float(before) - float(after), 4) if (
        before is not None and after is not None) else 0.0
    rolled = bool(drop > DROP_PP + 1e-9)

    refs = sorted({s["id"] for s in samples[:used] if s.get("id")})
    sha = hashlib.blake2b(",".join(refs).encode("utf-8"),
                          digest_size=8).hexdigest()[:16]
    metrics = {"anchor_before": before,
               "anchor_after": after if not rolled else before,
               "anchor_after_raw": after, "drop": drop,
               "new": len(new), "old": len(old), "anchors": len(anchors),
               "used": used, "truncated": bool(truncated),
               "rolled_back": rolled}
    if rolled:
        _restore(f, backup)                    # 回滚到上一版权重
    candidate.save(k, f)
    ver = _next_version(k, name)
    _record(k, name, ver, _snapshot(f), refs, sha, metrics,
            prev_v or None, rolled)
    try:
        k._journal("param_consolidate", "kv", None, after={
            "name": name, "version": ver, "used": used,
            "drop": drop, "rolled_back": rolled, "truncated": bool(truncated)})
    except Exception:                                     # noqa: BLE001
        pass
    return {"ok": True, "skipped": None, "name": name, "version": ver,
            "new": len(new), "old": len(old), "anchors": len(anchors),
            "used": used, "anchor_before": before,
            "anchor_after": metrics["anchor_after"], "drop": drop,
            "rolled_back": rolled, "truncated": bool(truncated),
            "train_refs": refs, "train_refs_sha": sha}


def consolidate(k, days: int = 1, *, now_ts=None,
                budget_ms: int | None = DEFAULT_BUDGET_MS,
                max_items: int = DEFAULT_MAX_ITEMS,
                field=None) -> dict:
    """睡眠第三档入口：取 batch → 交错 → 局部线性更新 → 锚集门控。"""
    day = _now_iso()[:10]
    if k.kv_get("param_consolidate.last_day") == day:
        return _skip("already_consolidated_today")
    # 先判"有没有料"再建表：无经历时一行都不写（不空转）。
    if not _table_exists(k, "experience"):
        return _skip("no_experience")
    now_dt = _dt(now_ts) or datetime.now(timezone.utc)
    prep = _prepare(k, days, now_dt)
    if prep is None:
        return _skip("no_experience")
    new, old, anchors = prep
    if not new:
        return _skip("no_recent_experience")
    out = _run(k, new, old, anchors, field=field,
               budget_ms=budget_ms, max_items=max_items)
    k.kv_set("param_consolidate.last_day", day)
    return out
