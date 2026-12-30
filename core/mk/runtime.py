"""单写者大脑运行时（BrainRuntime · Phase P1.3 · 2026-12-14）。

将对话（PRIO_CHAT=0）、世界/感官拍（PRIO_WORLD=1）与闲思（PRIO_IDLE=2）
收口到同一 asyncio 优先级队列与单写者循环，使实时对话可抢占积压的世界拍，
并由唯一内核连接持有写权，消除跨进程/多线程 SQLite 写入竞争。

约束：顶层仅导入标准库（asyncio/itertools/time/typing）与 .contracts，零加载期环。
"""
from __future__ import annotations

import asyncio
import itertools
import json
import time
from typing import Any

from .contracts import MotorCommand, SensoryPacket

PRIO_CHAT = 0
PRIO_WORLD = 1
PRIO_IDLE = 2
_PRIO_STOP = 99
_STOP = object()


class BrainRuntime:
    """统一控制平面与单写者事件循环。"""

    def __init__(
        self,
        db_path: str = "memory.db",
        *,
        tick_seconds: float = 60.0,
        async_blackbox: bool = True,
        hot_write_back: bool = True,
        kernel=None,
    ) -> None:
        import inspect
        from .kernel import MiniKernel

        self.db_path = str(db_path)
        self.tick_seconds = float(tick_seconds)
        if kernel is not None:
            self.k = kernel
            self._owns_kernel = False
        else:
            is_mem = self.db_path == ":memory:"
            kw: dict[str, Any] = {"thread_safe": True}
            params = inspect.signature(MiniKernel.__init__).parameters
            if "async_blackbox" in params:
                kw["async_blackbox"] = bool(async_blackbox and not is_mem)
            if "hot_write_back" in params:
                kw["hot_write_back"] = bool(hot_write_back and not is_mem)
            self.k = MiniKernel(self.db_path, **kw)
            self._owns_kernel = True

        setattr(self.k, "_single_writer", True)
        self._queue: asyncio.PriorityQueue[tuple[int, int, Any, Any]] | None = None
        self._seq = itertools.count()
        self._task: asyncio.Task[Any] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._running = False
        self._closed = False
        self._started_at: float | None = None
        self.beats = 0
        self.chats = 0
        self.idle_runs = 0
        self.games = 0
        self._beat_n = 0

    async def start(self) -> None:
        """初始化优先级队列并启动单写者分发循环（幂等）。"""
        if self._running and self._task is not None and not self._task.done():
            return
        if self._closed:
            raise RuntimeError("BrainRuntime kernel is already closed")
        self._loop = asyncio.get_running_loop()
        if self._queue is None:
            self._queue = asyncio.PriorityQueue()
        self._running = True
        if self._started_at is None:
            self._started_at = time.monotonic()
        self._task = self._loop.create_task(self._dispatch_loop(), name="brain-runtime")

    async def stop(self) -> None:
        """优雅排空并停止循环，刷盘并在拥有内核时关闭连接。"""
        task = self._task
        queue = self._queue
        if self._running and task is not None and queue is not None:
            self._running = False
            if not task.done():
                queue.put_nowait((_PRIO_STOP, next(self._seq), _STOP, None))
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        elif task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._running = False
        self._task = None
        self._loop = None
        self._queue = None

        flush = getattr(self.k, "flush", None)
        if callable(flush):
            flush()
        if self._owns_kernel and not self._closed:
            close = getattr(self.k, "close", None)
            if callable(close):
                close()
            self._closed = True

    async def _dispatch_loop(self) -> None:
        assert self._queue is not None
        while True:
            _prio, _seq, fn, fut = await self._queue.get()
            try:
                if fn is _STOP:
                    break
                res = fn()
                if fut is not None and not fut.done():
                    fut.set_result(res)
            except BaseException as exc:
                if fut is not None and not fut.done():
                    fut.set_exception(exc)
            finally:
                self._queue.task_done()
            # 队列尚有积压时让出一次调度，使线程投递的实时对话能抢占后续世界/闲思项
            if not self._queue.empty():
                await asyncio.sleep(0)

    async def _enqueue(self, prio: int, fn: Any) -> Any:
        if not self._running or self._task is None or self._task.done():
            await self.start()
        assert self._queue is not None
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._queue.put_nowait((prio, next(self._seq), fn, fut))
        return await fut

    async def submit_chat(self, text: str, *, who: str = "user") -> dict[str, Any]:
        """以最高优先级提交用户输入，返回回复与 MotorCommand。"""
        def _run() -> dict[str, Any]:
            from . import chat_server

            res = chat_server.handle_chat_message(self.k, text, who=who)
            self.chats += 1
            reply = res.get("reply")
            cmd = MotorCommand(
                mode="SILENT" if not reply else "ACT",
                action="chat_reply",
                args={"kind": res.get("kind"), "reply": reply},
            )
            return {"reply": res, "command": cmd.to_dict()}

        return await self._enqueue(PRIO_CHAT, _run)

    async def submit_sensory(self, pkt: SensoryPacket) -> dict[str, Any]:
        """接收标准感官包（按 CRMN provenance 分流）。"""
        if not isinstance(pkt, SensoryPacket):
            raise TypeError(f"expected SensoryPacket, got {type(pkt).__name__}")

        def _run() -> dict[str, Any]:
            if pkt.provenance == "user_claim" and pkt.world == "chat":
                from . import chat_server

                res = chat_server.handle_chat_message(
                    self.k, str(pkt.features.get("text") or "")
                )
                return {"provenance": pkt.provenance, "world": pkt.world, **res}
            body = pkt.features.get("body")
            if body and pkt.provenance in ("self_exp", "user_claim"):
                text_body = str(body).strip()
                if text_body:
                    rid = self.k.encode(text_body, source=pkt.provenance)
                    return {
                        "ok": True,
                        "provenance": pkt.provenance,
                        "world": pkt.world,
                        "memory_id": rid,
                    }
            if pkt.features.get("beat") and pkt.provenance == "self_exp":
                from . import world as _world

                wb = _world.beat(self.k)
                return {
                    "ok": True,
                    "provenance": pkt.provenance,
                    "world": pkt.world,
                    "world_beat": wb,
                }
            return {"ok": True, "provenance": pkt.provenance, "world": pkt.world}

        return await self._enqueue(PRIO_WORLD, _run)

    async def step_beat(self, phase: str | None = None) -> dict[str, Any]:
        """在单写者队列中推进一个 resident 节拍（与 `resident.run` 逐位一致）。"""
        def _run() -> dict[str, Any]:
            from datetime import datetime
            from . import brain as _brain, resident

            p = (
                phase
                if phase is not None
                else resident._phase(datetime.now(resident._TZ_CN), self.k)
            )
            # 必须经 brain.beat（C6）：绕过去会丢掉 beat.end 广播，器官收不到拍。
            self._beat_n += 1
            try:
                out = _brain.beat(self.k, p, self._beat_n)
            except Exception as e:                          # noqa: BLE001
                out = {"beat": self._beat_n, "phase": p,
                       "error": f"{type(e).__name__}: {e}"[:120]}
            self.beats += 1
            try:
                self.k.kv_set("resident.tick_n", str(self._beat_n))
            except Exception:                               # noqa: BLE001
                pass
            return out

        return await self._enqueue(PRIO_WORLD, _run)

    async def run_idle(self) -> dict[str, Any]:
        """以最低优先级执行一次闲思（idle.think）。"""
        def _run() -> dict[str, Any]:
            from . import idle

            out = idle.think(self.k)
            self.idle_runs += 1
            return out

        return await self._enqueue(PRIO_IDLE, _run)

    async def step_game(self, game: str | None = None) -> dict[str, Any]:
        """在同一条写队列里推进一拍游戏（取代独立的 3s `mk-game-loop.timer`）。

        为什么必须进队列：`game_loop.tick` 会写 `dungeon.state` / `game_result` /
        经历账。自己开一个进程（旧 timer 的做法）就是第二个写者，于是 `bus` 与
        `predictor._STATS` 跨进程蒸发、SQLite 靠 busy_timeout 硬扛。
        """
        def _run() -> dict[str, Any]:
            from . import game_loop

            out = game_loop.tick(self.k, game)
            self.games += 1
            return out

        return await self._enqueue(PRIO_WORLD, _run)

    async def serve(
        self,
        *,
        host: str = "0.0.0.0",
        port: int | None = None,
        beat_seconds: float | None = None,
        game_every: float | None = 3.0,
        stop_event: "asyncio.Event | None" = None,
    ) -> dict[str, Any]:
        """单进程宿主（P1.3）：HTTP 薄网关 + 生活节拍 + 游戏拍，共用一条写队列。

        与 `resident.run` 的差别只有一个：节拍跑在 asyncio 队列里，于是对话可以
        以最高优先级抢占积压的世界拍，而且**同一进程**里 `bus`/`_STATS` 不再跨进程蒸发。

        `game_every` 是同一队列里的游戏节拍（默认 3s，与 `mk-game-loop.timer`
        的周期一致）；给它 0 就只跑生活节拍（纯对话部署/测试）。
        """
        import os

        from . import chat_server, resident

        prep: dict[str, Any] = {}
        prep.update(resident.prepare_throttle(self.k))
        prep.update(resident.prepare_persona(self.k))
        # 节拍计数必须从账本恢复：`resident.beat` 里的夜班/微整合门都是
        # `tick_n % every`，从 0 重数会让它们在重启后错拍（`resident.run` 也是这么恢复的）。
        try:
            self._beat_n = int(self.k.kv_get("resident.tick_n") or 0)
        except Exception:                                   # noqa: BLE001
            self._beat_n = 0
        await self.start()
        chat_server.bind_runtime(self)
        srv = chat_server.serve_in_thread(host, port)
        self._server = srv
        stop = stop_event if stop_event is not None else asyncio.Event()
        interval = float(self.tick_seconds if beat_seconds is None else beat_seconds)
        game_gap = 0.0 if game_every is None else float(game_every)
        max_errors = int(getattr(resident, "MAX_CONSECUTIVE_ERRORS", 10))

        async def _beats() -> None:
            errors = 0
            while not stop.is_set():
                try:
                    out = await self.step_beat()
                    errors = errors + 1 if (out or {}).get("error") else 0
                except Exception:                           # noqa: BLE001
                    errors += 1
                if errors >= max_errors:
                    # 与 `resident.run` 同一熔断语义：连续异常就停拍收工，
                    # 让 systemd 看见进程退出，而不是无限空转假装还活着。
                    stop.set()
                    return
                # 显式给了 beat_seconds 就用它（测试/追赶的"全速"语义）；
                # 没给才让生活层节奏定速（生产默认，和 resident.run 一致）。
                wait = (interval if beat_seconds is not None
                        else resident.next_wait(self.k, interval))
                try:
                    await asyncio.wait_for(stop.wait(), timeout=max(0.0, wait))
                except asyncio.TimeoutError:
                    continue

        async def _games() -> None:
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=game_gap)
                    continue                            # 收到停止信号，回到循环条件
                except asyncio.TimeoutError:
                    pass
                try:
                    await self.step_game()
                except Exception:                           # noqa: BLE001
                    pass

        tasks = [asyncio.create_task(_beats(), name="brain-beats")]
        if game_gap > 0:
            tasks.append(asyncio.create_task(_games(), name="brain-games"))
        self._beat_task = tasks[0]
        info = {
            "host": host,
            "port": int(srv.server_address[1]),
            "pid": os.getpid(),
            "prep": prep,
            "beat_seconds": interval,
            "game_every": game_gap,
        }
        try:
            await stop.wait()
        finally:
            stop.set()
            for t in tasks:
                t.cancel()
            for t in tasks:
                try:
                    await t
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:                               # noqa: BLE001
                pass
            chat_server.bind_runtime(None)
            await self.stop()
        return {**info, "beats": self.beats, "chats": self.chats,
                "games": self.games}


    def stats(self) -> dict[str, Any]:
        """运行时状态快照（安全读取可选热态与黑匣子统计）。"""
        hot = getattr(self.k, "_hot", None)
        bb = getattr(self.k, "_blackbox", None)
        hot_stats = (
            hot.stats()
            if hot is not None and callable(getattr(hot, "stats", None))
            else None
        )
        bb_stats = (
            bb.stats()
            if bb is not None and callable(getattr(bb, "stats", None))
            else None
        )
        return {
            "running": bool(self._running),
            "beats": self.beats,
            "chats": self.chats,
            "games": self.games,
            "idle_runs": self.idle_runs,
            "queue_size": self._queue.qsize() if self._queue is not None else 0,
            "hot": hot_stats,
            "blackbox": bb_stats,
        }


def main(argv: list[str] | None = None) -> int:
    """单常驻大脑入口：`python3 -m mk.runtime --db <BRAIN_HOME>/core/memory.db`。"""
    import argparse
    import os
    import signal

    ap = argparse.ArgumentParser(prog="mk.runtime", description="单写者大脑宿主（P1.3）")
    ap.add_argument("--db", default=os.environ.get("MK_DB") or "memory.db")
    ap.add_argument("--host", default=os.environ.get("BRAIN_HOST") or "0.0.0.0")
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("CHAT_PORT") or 3002))
    ap.add_argument("--tick", type=float,
                    default=float(os.environ.get("BRAIN_TICK") or 60.0))
    ap.add_argument("--game-every", type=float, dest="game_every",
                    default=float(os.environ.get("GAME_TICK") or 3.0),
                    help="游戏拍周期秒（0=不跑游戏；默认 3，接管 mk-game-loop.timer）")
    args = ap.parse_args(argv)

    rt = BrainRuntime(args.db, tick_seconds=args.tick)

    async def _run() -> dict:
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, stop.set)
            except (NotImplementedError, RuntimeError):      # noqa: PERF203
                pass
        return await rt.serve(host=args.host, port=args.port,
                              game_every=args.game_every, stop_event=stop)

    out = asyncio.run(_run())
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
