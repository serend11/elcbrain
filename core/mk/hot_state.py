"""L1 有界内存热状态缓存与可选 write-back 检查点（Phase P1.2 · 2026-12-14）。

将高频读写热键（调质 / 工作空间 / 思绪流 / 快权重快照 / 门控 EMA / 候选 /
广播 / 动作统计 / 游戏轨迹与访问）收进 `MK_HOT_MAX_MB`（默认 64 MB）约束的
LRU 缓存：默认 read-cache + write-through（凭 `PRAGMA data_version` 跨进程
失效），单写者常驻进程可开启 `write_back=True` 并在 checkpoint / flush / LRU
脏淘汰时原子批量落盘。

约束：顶层仅导入标准库 `collections`、`os`、`time`（零加载期环）。
"""
from __future__ import annotations

from collections import OrderedDict
import os
import time

HOT_EXACT = frozenset({
    "modulators.state",
    "workspace.state",
    "thought.stream",
    "fast_weight.snapshot",
    "gate.ema",
    "mind.last_cands",
    "broadcast.last",
})

HOT_PREFIXES = (
    "mind.stats.",
    "mind.fstats.",
    "game.traj.",
    "game_loop.visited.",
)

_MISS = object()


def is_hot_key(key: str) -> bool:
    return key in HOT_EXACT or key.startswith(HOT_PREFIXES)


def _resolve_max_mb(max_mb: float | None) -> float:
    if max_mb is not None:
        return float(max_mb)
    raw = os.environ.get("MK_HOT_MAX_MB", "64")
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 64.0


class HotState:
    """字节上界受控的 LRU 热键缓存，支持 write-through 与批量 write-back。"""

    def __init__(
        self,
        max_mb: float | None = None,
        *,
        write_back: bool = False,
        checkpoint_s: float = 60.0,
    ) -> None:
        mb = _resolve_max_mb(max_mb)
        self.max_bytes = max(1024, int(mb * 1024 * 1024))
        self.write_back = bool(write_back)
        self.checkpoint_s = max(0.0, float(checkpoint_s))
        self._cache: OrderedDict[str, tuple[str, int]] = OrderedDict()
        self._dirty: set[str] = set()
        self._total_bytes: int = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._checkpoints = 0
        self._last_checkpoint = time.monotonic()

    def get(self, key: str):
        item = self._cache.get(key)
        if item is None:
            self._misses += 1
            return _MISS
        self._cache.move_to_end(key)
        self._hits += 1
        return item[0]

    def put(self, key: str, val: str, *, dirty: bool = False, flush_cb=None) -> None:
        s = str(val)
        nbytes = len(key.encode("utf-8")) + len(s.encode("utf-8"))
        old = self._cache.pop(key, None)
        if old is not None:
            self._total_bytes -= old[1]
        self._cache[key] = (s, nbytes)
        self._total_bytes += nbytes
        if dirty:
            self._dirty.add(key)
        else:
            self._dirty.discard(key)

        evicted_dirty: list[tuple[str, str]] = []
        while self._total_bytes > self.max_bytes and self._cache:
            ek, (ev, eb) = self._cache.popitem(last=False)
            self._total_bytes -= eb
            self._evictions += 1
            if ek in self._dirty:
                self._dirty.discard(ek)
                evicted_dirty.append((ek, ev))
        if evicted_dirty and flush_cb is not None:
            flush_cb(evicted_dirty)

    def invalidate_clean(self) -> int:
        if len(self._dirty) == len(self._cache):
            return 0
        removed = 0
        for k in list(self._cache.keys()):
            if k not in self._dirty:
                _, eb = self._cache.pop(k)
                self._total_bytes -= eb
                removed += 1
        return removed

    @staticmethod
    def _write_pairs(db, pairs: list[tuple[str, str]]) -> int:
        if not pairs:
            return 0
        locked = False
        for attempt in range(3):
            try:
                db.execute("BEGIN IMMEDIATE")
                locked = True
                break
            except Exception as exc:
                msg = str(exc).lower()
                if "within a transaction" in msg:
                    break
                if ("locked" in msg or "busy" in msg) and attempt < 2:
                    time.sleep(0.05 * (attempt + 1))
                    continue
                raise
        try:
            db.executemany(
                "INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                pairs,
            )
        except Exception:
            if locked:
                try:
                    db.execute("ROLLBACK")
                except Exception:
                    pass
            raise
        if locked:
            db.execute("COMMIT")
        return len(pairs)

    def checkpoint(self, db) -> int:
        if not self._dirty:
            return 0
        pairs = [(k, self._cache[k][0]) for k in sorted(self._dirty) if k in self._cache]
        n = self._write_pairs(db, pairs)
        self._dirty.clear()
        self._checkpoints += 1
        self._last_checkpoint = time.monotonic()
        return n

    def maybe_checkpoint(self, db) -> int:
        if self._dirty and (time.monotonic() - self._last_checkpoint) >= self.checkpoint_s:
            return self.checkpoint(db)
        return 0

    def stats(self) -> dict:
        return {
            "keys": len(self._cache),
            "dirty": len(self._dirty),
            "bytes": self._total_bytes,
            "max_bytes": self.max_bytes,
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "checkpoints": self._checkpoints,
            "write_back": self.write_back,
        }
