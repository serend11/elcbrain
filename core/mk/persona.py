"""身份引导（persona bootstrap）—— 电子人的人设以**种子记忆**落地（2026-11-25）。

用户定：谷底翻身、利润可向主人提要求换奖励，且**这部分必须依靠自主性、
不能写代码强制**。

实现立场（这是本模块唯一重要的设计决定）：
  人设不做成代码开关，做成**种子记忆**——写进 raw（source=self，occurred_at
  在过去，gate=False 保证入库）。规则、身份、愿望清单全部作为记忆存在：
  回忆能找到它们，解释能引用它们，目标栈能被它们点亮。
  系统给他的只有：规则的记忆 + 看得见的账本 + 开口的能力。
  什么时候赚够了去提要求、提什么——他自己的 want 轴/目标栈/记忆共同决定。
  **没有任何奖励请求的强制代码路径**（v104 钉这个保证）。

幂等：kv persona.booted=1 时跳过（重复引导不会复制人格）。
"""
from __future__ import annotations

import json

from .util import now

BOOT_KEY_PREFIX = "persona.booted"     # 幂等键按世界分区（换世界不串戏）


def _boot_key(k) -> str:
    """当前世界的引导标记。同一个他不该用交易世界的"来历"去开农场世界。"""
    try:
        from . import world
        return f"{BOOT_KEY_PREFIX}.{world.current_id(k)}"
    except Exception:
        return BOOT_KEY_PREFIX


def boot(k, *, force: bool = False, origin=None) -> dict:
    """写入这个世界的来历种子记忆（C-12，2026-11-26）。

    2026-11-27（D3）：走**正典来历**（origin.py：互联网出生/失忆/老师）。
    2026-11-29 转正（原 identity.canon 开关已删，默认本就为 1）：正典来历
    是唯一来历；显式传 origin 的参数路径保留（世界插件按老方式工作）。
    """
    if origin is None:
        from . import origin as _origin
        return _origin.boot(k, force=force)
    from datetime import datetime, timedelta, timezone
    from . import world
    items = origin if origin is not None else world.origin_story(k)
    booted = str(k.kv_get(_boot_key(k)) or "0") == "1"
    written = 0
    ids = []
    for text, days_ago in items:
        exists = k.db.execute(
            "SELECT 1 FROM raw WHERE body=? AND source='self'",
            (text,)).fetchone()
        if exists:
            continue
        occurred = (datetime.now(timezone.utc)
                    - timedelta(days=days_ago)).isoformat(timespec="seconds")
        r = k.encode(text, source="self", gate=False, occurred_at=occurred)
        ids.append(r["id"] if isinstance(r, dict) else r)
        written += 1
    if booted and written == 0 and not force:
        return {"skipped": "已引导过（幂等）"}
    k.kv_set(_boot_key(k), "1")
    k._journal("persona_boot", "kv", None,
               after={"world": world.current_id(k), "written": written,
                      "seeds": len(items), "refreshed": booted})
    return {"written": written, "ids": ids, "world": world.current_id(k)}


def state(k) -> dict:
    """人设状态（自省/语音用）：引导过没有、几条种子记忆活着。"""
    booted = str(k.kv_get(_boot_key(k)) or "0") == "1"
    try:
        from . import origin as _origin
        if _origin.booted(k):
            booted = True
    except Exception:
        pass
    # 约定记忆：句子由世界层给（"可以向他提要求"），不同世界措辞可能不同——
    # 认"提要求/约定"两种说法，不再绑死某一句原文。
    n = k.db.execute(
        "SELECT count(*) c FROM raw WHERE source='self' AND ("
        "body LIKE '%提要求%' OR body LIKE '%承诺%')").fetchone()["c"]
    return {"booted": booted, "reward_rule_memory": n > 0}
