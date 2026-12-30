"""确定性只读扇出（2026-11-30，C6+）—— 拍内并行分支的执行器。

边界（硬约束）：
  · 只允许**只读/纯函数**任务：不得写 raw/kv/journal，不得改共享可变对象；
  · 结果按提交顺序返回，与线程完成顺序无关（确定性）；
  · 单任务异常/超时只影响该任务，不拖垮其它分支；
  · V1 转正：并行常开，无 kv 开关；顺序实现保留为测试对照（`sequential=True`）。

为什么不用同一 SQLite 连接跨线程：kernel 默认 check_same_thread=True，
跨线程共用连接会真出问题。因此本模块只服务纯计算/已取好的快照；
数据库读取仍在主线程预取，或由各分支自己的只读连接完成。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, wait

MAX_WORKERS = 4
DEFAULT_TIMEOUT_MS = 80
# 纯 Python 打分受 GIL 限制；超大列表直接顺序跑，避免线程调度反而更慢。
MAX_FANOUT_ITEMS = 2000


def on(k) -> bool:
    """V1 转正：并行常开（`parallel.on` 已删；顺序实现走 sequential=True）。"""
    return True


def map(k, fn, items, *, name: str = "task", workers: int | None = None,
        timeout_ms: int | None = None,
        sequential: bool | None = None) -> dict:
    """对 items 做确定性扇出。返回每个 item 的结果（同序）。

    fn(item) 必须是纯函数/只读；返回值可为任意对象。
    返回 {"mode", "ok", "elapsed_ms", "results": [
        {"ok": bool, "value": any, "error": str|None, "ms": float}, ...]}
    """
    seq = list(items)
    use_seq = ((sequential is True) or (not on(k)) or len(seq) <= 1
               or len(seq) > MAX_FANOUT_ITEMS)
    t0 = time.perf_counter()
    if use_seq:
        results = []
        for item in seq:
            s = time.perf_counter()
            try:
                results.append({"ok": True, "value": fn(item), "error": None,
                                "ms": round((time.perf_counter() - s) * 1000, 3)})
            except Exception as e:                          # noqa: BLE001
                results.append({"ok": False, "value": None,
                                "error": f"{type(e).__name__}: {e}"[:160],
                                "ms": round((time.perf_counter() - s) * 1000, 3)})
        return {"mode": "sequential", "ok": all(r["ok"] for r in results),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
                "results": results}

    n = max(1, int(workers or min(MAX_WORKERS, len(seq))))
    timeout = max(1, int(timeout_ms or DEFAULT_TIMEOUT_MS)) / 1000.0
    ex = ThreadPoolExecutor(max_workers=n, thread_name_prefix=f"mk-{name}")
    futures = [ex.submit(fn, item) for item in seq]
    done, not_done = wait(futures, timeout=timeout)
    results = []
    for item, fut in zip(seq, futures):
        start = t0
        if fut in not_done:
            fut.cancel()
            results.append({"ok": False, "value": None, "error": "timeout",
                            "ms": round(timeout * 1000, 3)})
            continue
        try:
            value = fut.result()
            results.append({"ok": True, "value": value, "error": None,
                            "ms": round((time.perf_counter() - start) * 1000, 3)})
        except Exception as e:                              # noqa: BLE001
            results.append({"ok": False, "value": None,
                            "error": f"{type(e).__name__}: {e}"[:160],
                            "ms": round((time.perf_counter() - start) * 1000, 3)})
    # 超时任务可能仍在跑；不阻塞当前拍。纯函数契约保证它们不会写库。
    ex.shutdown(wait=False, cancel_futures=True)
    return {"mode": "parallel", "ok": all(r["ok"] for r in results),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
            "results": results}


def values(k, fn, items, **kw) -> list:
    """map 的便捷版：失败项返回 None，调用方自己决定是否回退顺序重算。"""
    r = map(k, fn, items, **kw)
    return [x["value"] if x["ok"] else None for x in r["results"]]
