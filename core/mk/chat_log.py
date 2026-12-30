"""对话日志（2026-12-06）—— 你和他之间的那条线，两个进程共用一份。

为什么抽出来
------------
`chat_server._chat_append`（你说话/后台学习线程写）和 `resident.beat`
（他主动说话写）各自实现了一遍「读 chat.log → append → [-200:] → 写回」。
两个进程写同一个 kv 键而**没有跨进程锁** → 你正在打字时他主动说话，
你那条或他那条会被覆盖（读-改-写竞争）。

本模块把格式、上限、锁收在一处，两边都调它。

跨进程锁
--------
kv 在 sqlite 里，sqlite 自己有写事务，但「读出来 → 改 → 写回去」跨越两次
调用，中间可能被别的进程插队。所以锁必须是**文件锁**（fcntl.flock），
覆盖整个读-改-写区间。锁文件放在库的同级目录，不进数据库。

纪律
----
- 只记你俩说的话；他的自述、交易记忆、内心笔记不进这里；
- 上限 200 条（改一处即全局生效，不再有两份拷贝）；
- 任何失败都不拖垮调用方（对话日志是出口，不是主链路），但**留痕**：
  纯 `pass` 会让「他主动说的话丢了」变成静默故障（2026-12-06 教训）。
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path

KEY = "chat.log"
MAX_ITEMS = 200


def _lock_path(k) -> str:
    """锁文件与库同目录（跟着库走，不写死 /tmp）。"""
    try:
        base = Path(str(getattr(k, "path", "") or ".")).resolve().parent
    except Exception:                                      # noqa: BLE001
        base = Path(".")
    return str(base / ".chat.log.lock")


def read(k) -> list[dict]:
    try:
        v = json.loads(k.kv_get(KEY) or "[]")
        return v if isinstance(v, list) else []
    except Exception:                                      # noqa: BLE001
        return []


def append(k, who: str, text: str, *, kind: str | None = None) -> bool:
    """追加一条。成功返回 True；失败留痕后返回 False（不抛）。"""
    text = str(text or "").strip()
    if not text:
        return False
    item = {"who": str(who), "text": text,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if kind:
        item["kind"] = str(kind)
    skip_flock = (str(getattr(k, "path", "") or "") == ":memory:"
                  or bool(getattr(k, "_single_writer", False)))
    try:
        if skip_flock:
            log = read(k)
            log.append(item)
            k.kv_set(KEY, json.dumps(log[-MAX_ITEMS:], ensure_ascii=False))
        else:
            lp = _lock_path(k)
            os.makedirs(os.path.dirname(lp) or ".", exist_ok=True)
            with open(lp, "a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    log = read(k)
                    log.append(item)
                    k.kv_set(KEY, json.dumps(log[-MAX_ITEMS:], ensure_ascii=False))
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return True
    except Exception as e:                                  # noqa: BLE001
        # 不纯 pass：丢消息是真实故障，要留痕（2026-12-06 教训）。
        try:
            k._journal("chat_log_err", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:120],
                              "who": str(who), "text": text[:60]})
        except Exception:                                  # noqa: BLE001
            pass
        return False


def history(k, n: int = 100) -> list[dict]:
    return read(k)[-max(1, int(n)):]
