"""单写者异步黑匣子落盘器（Phase P1.1 · 2026-12-14）。

将高频 `journal` 审计写入从调用线程解耦到唯一后台 daemon 写线程，
以 `flush_ms` / `max_batch` 批量合并为单次 `BEGIN IMMEDIATE ... COMMIT`
事务并严格串行接续哈希链（零分叉），通过同步屏障 `flush()` 与背压保证
绝不静默丢行。

约束：顶层仅导入标准库 + `.integrity` + `.util`（零加载期环）。
"""
from __future__ import annotations

import json
import os
import queue
import sqlite3
import threading
import time

from . import integrity
from .util import now

_J_SQL = ("INSERT INTO journal(at,op,tbl,row_id,before,after,actor,prev_hash,hash) "
          "VALUES(?,?,?,?,?,?,?,?,?)")


def _as_json(val) -> str | None:
    if val is None or isinstance(val, str):
        return val
    return json.dumps(val, ensure_ascii=False)


class BlackboxWriter:
    """单写者守护线程批量写 `journal` 哈希链与可选 SQL 语句。"""

    def __init__(self, db_path: str, *, flush_ms: int = 100,
                 max_queue: int = 4096, max_batch: int = 256) -> None:
        self._db_path = os.fspath(db_path)
        self._flush_s = max(0.001, float(flush_ms) / 1000.0)
        self._max_queue = max(1, int(max_queue))
        self._max_batch = max(1, int(max_batch))
        self._q: queue.Queue = queue.Queue(maxsize=self._max_queue)
        self._lock = threading.Lock()
        self._flush_now = threading.Event()
        self._flush_pending = 0
        self._closed = False
        self._enqueued = 0
        self._flushed_rows = 0
        self._flushed_batches = 0
        self._errors = 0
        self._thread = threading.Thread(
            target=self._run, name="mk-blackbox-writer", daemon=True)
        self._thread.start()

    def _put(self, item: tuple) -> None:
        if self._closed:
            raise RuntimeError("BlackboxWriter is closed")
        try:
            self._q.put_nowait(item)
        except queue.Full:
            if threading.current_thread() is self._thread:
                raise RuntimeError("BlackboxWriter queue full inside writer thread")
            self._flush_now.set()
            self.flush()
            self._q.put(item, timeout=10.0)
        with self._lock:
            self._enqueued += 1
        if self._q.qsize() >= self._max_batch:
            self._flush_now.set()

    def enqueue_journal(self, op: str, tbl: str, row_id=None,
                        before_json: str | None = None,
                        after_json: str | None = None,
                        actor: str = "kernel", at: str | None = None) -> None:
        rid = None if row_id is None else str(row_id)
        self._put(("journal", (
            at or now(), str(op or ""), tbl, rid,
            _as_json(before_json), _as_json(after_json), actor or "kernel",
        )))

    def enqueue_journal_batch(self, entries) -> int:
        rows = list(entries or ())
        for e in rows:
            rid = e.get("row_id")
            b, a = e.get("before"), e.get("after")
            self._put(("journal", (
                e.get("at") or now(), str(e.get("op") or ""), e.get("tbl"),
                None if rid is None else str(rid),
                None if b is None else json.dumps(b, ensure_ascii=False),
                None if a is None else json.dumps(a, ensure_ascii=False),
                e.get("actor") or "kernel",
            )))
        return len(rows)

    def enqueue_sql(self, sql: str, params=()) -> None:
        self._put(("sql", (str(sql), () if params is None else params)))

    def flush(self, timeout: float = 10.0) -> int:
        if self._closed or not self._thread.is_alive():
            with self._lock:
                return self._flushed_rows
        ev, box = threading.Event(), [0]
        deadline = time.monotonic() + max(0.01, float(timeout))
        with self._lock:
            self._flush_pending += 1
            self._flush_now.set()
        try:
            self._q.put(("barrier", (ev, box)), timeout=max(0.01, deadline - time.monotonic()))
            self._flush_now.set()
            if not ev.wait(timeout=max(0.01, deadline - time.monotonic())):
                raise TimeoutError(f"BlackboxWriter.flush timed out after {timeout}s")
            return int(box[0])
        finally:
            with self._lock:
                self._flush_pending -= 1

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._thread.is_alive():
                self.flush()
        finally:
            self._closed = True
            if self._thread.is_alive():
                self._flush_now.set()
                try:
                    self._q.put(("stop", None), timeout=5.0)
                except queue.Full:
                    pass
                self._thread.join(timeout=5.0)

    def stats(self) -> dict:
        with self._lock:
            return {
                "enqueued": self._enqueued,
                "flushed_rows": self._flushed_rows,
                "flushed_batches": self._flushed_batches,
                "queue_size": self._q.qsize(),
                "errors": self._errors,
            }

    def _signal_barriers(self, barriers: list[tuple]) -> None:
        if not barriers:
            return
        with self._lock:
            flushed = self._flushed_rows
        for ev, box in barriers:
            box[0] = flushed
            ev.set()

    def _drain_into(self, data_items: list[tuple], barriers: list[tuple], limit: int | None) -> bool:
        stop = False
        while limit is None or len(data_items) < limit:
            try:
                nxt = self._q.get_nowait()
            except queue.Empty:
                break
            nk, npay = nxt
            if nk == "stop":
                stop = True
                if limit is not None:
                    break
            elif nk == "barrier":
                barriers.append(npay)
            else:
                data_items.append(nxt)
        return stop

    def _commit_batch(self, conn: sqlite3.Connection, items: list[tuple]) -> None:
        for attempt in range(4):
            locked = False
            try:
                conn.execute("BEGIN IMMEDIATE")
                locked = True
                prev: str | None = None
                jrows: list[tuple] = []
                written = 0
                for kind, payload in items:
                    if kind == "journal":
                        if prev is None:
                            row = conn.execute("SELECT hash FROM journal ORDER BY id DESC LIMIT 1").fetchone()
                            prev = row[0] if row and row[0] else integrity.GENESIS
                        at, op, tbl, rid, b, a, actor = payload
                        h = integrity.entry_hash(prev, at, op, tbl, rid, b, a, actor)
                        jrows.append((at, op, tbl, rid, b, a, actor, prev, h))
                        prev = h
                    elif kind == "sql":
                        if jrows:
                            conn.executemany(_J_SQL, jrows)
                            written += len(jrows)
                            jrows.clear()
                        conn.execute(payload[0], payload[1])
                        written += 1
                        prev = None
                if jrows:
                    conn.executemany(_J_SQL, jrows)
                    written += len(jrows)
                conn.execute("COMMIT")
                locked = False
                with self._lock:
                    self._flushed_rows += written
                    self._flushed_batches += 1
                return
            except Exception as exc:
                if locked:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.OperationalError:
                        pass
                msg = str(exc).lower()
                if isinstance(exc, sqlite3.OperationalError) and ("locked" in msg or "busy" in msg) and attempt < 3:
                    time.sleep(0.05 * (attempt + 1))
                    continue
                with self._lock:
                    self._errors += 1
                return

    def _run(self) -> None:
        conn = None
        try:
            conn = sqlite3.connect(self._db_path, timeout=15.0, isolation_level=None)
            conn.execute("PRAGMA busy_timeout=15000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")

            stop = False
            while not stop:
                first = self._q.get()
                kind, payload = first
                data_items: list[tuple] = []
                barriers: list[tuple] = []
                if kind == "stop":
                    stop = True
                elif kind == "barrier":
                    barriers.append(payload)
                else:
                    data_items.append(first)
                    with self._lock:
                        should_wait = (self._flush_pending == 0 and not self._closed
                                       and len(data_items) < self._max_batch)
                    if should_wait:
                        self._flush_now.wait(timeout=self._flush_s)
                    with self._lock:
                        if self._flush_pending == 0:
                            self._flush_now.clear()
                if self._drain_into(data_items, barriers, self._max_batch):
                    stop = True
                if data_items:
                    self._commit_batch(conn, data_items)
                self._signal_barriers(barriers)

            tail_items: list[tuple] = []
            tail_barriers: list[tuple] = []
            self._drain_into(tail_items, tail_barriers, None)
            for i in range(0, len(tail_items), self._max_batch):
                self._commit_batch(conn, tail_items[i : i + self._max_batch])
            self._signal_barriers(tail_barriers)
        except Exception:
            with self._lock:
                self._errors += 1
            tail_items, tail_barriers = [], []
            self._drain_into(tail_items, tail_barriers, None)
            self._signal_barriers(tail_barriers)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
