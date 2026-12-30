"""账簿（ledger）—— L3(A) 的评测用**未见世界**（2026-12-05）。

红线：只用于评测，**不加入** `GEN.GIDS`；评测 gid 由 `GEN.EXTRA_GIDS` 提供（23）。

规则（语义表与 farm 不逐项对应）：
  · 三本账（三列），每本有 0..2 条记录（高度 h）和一个奇偶标记 p。
  · `pop:0`    = 从第 0 本账撕掉最上面一条，并翻转它的奇偶（remove + cell）。
  · `merge:1`  = 把第 0 本账的一条记录并到第 1 本（stack + attr_any）。
  · `refill:0` = 往第 0 本账补记一条（place + coord）——**打破吸收态**。
  · `flip:0`   = 翻转第 0 本账的奇偶标记（toggle + attr_any）。
  · `wait`     = 不动账（none + none）。

三本账的高度 0..2 × 奇偶 0/1 共 3³×2³ = 216 个可分辨局面，全部进实体投影；
`apply` 确定性，(s, a) → s2 唯一，ceiling 可达 1.0。

**2026-12-05 修复（v4 泄漏闸门要求）**：原版只有 `pop`/`merge` 能减少 0 号账
高度、没有任何动作能加回去 → 0 号账清空后整个世界锁死在 `((0,2,2),(0,1,1))`，
实测 3200 行只有 2–3 个唯一状态（自称 216），`s2_leak=1.000`。加 `refill` 后
高度可在 0..2 间往返，世界不再有吸收态。语义仍与 farm 四项不逐项对应
（多了 `stack`/`attr_any`/`coord`）。
"""
from __future__ import annotations

import json
import random

try:
    from core.world.action import declare, lookup
except ImportError:                       # pragma: no cover
    from world.action import declare, lookup

# farm = place/toggle/remove/none + cell；这里逐项都换掉了。
declare("ledger", "pop", "remove", "cell")
declare("ledger", "merge", "stack", "attr_any")
declare("ledger", "refill", "place", "coord")
declare("ledger", "flip", "toggle", "attr_any")
declare("ledger", "wait", "none", "none")

SIZE = 7
STATE_KEY = "ledger.state"
CURRENCY = "条"
ACTIVITIES = ("pop:0", "merge:1", "refill:0", "flip:0", "wait")
MAX_H = 2                       # 每本账最多 2 条记录
# 一局的长度上限：到点强制重开，让单局世界也有 episode 边界（v4 泄漏闸门要求）。
# 没有它时 3200 行数据全在同一局里，评测集必然是训练轨迹重放（s2_leak=1.000）。
RUN_LEN = 40


def semantics(aid: str):
    """ledger 动作 id → ActionSem（`pop:0` 等前缀已在上面注册）。"""
    return lookup("ledger", aid)


def _default_state() -> dict:
    return {"t": 0,
            "stacks": [{"x": 0, "h": 0, "p": 0},
                       {"x": 2, "h": 0, "p": 0},
                       {"x": 4, "h": 0, "p": 0}],
            "score": 0, "last": None, "last_delta": 0.0,
            "run_seed": 0, "run_n": 0}


def _load(k) -> dict:
    st = _default_state()
    try:
        raw = k.kv_get(STATE_KEY)
        got = json.loads(raw) if raw else {}
    except Exception:                     # noqa: BLE001
        got = {}
    if isinstance(got, dict):
        st.update({key: got[key] for key in st if key in got})
    stacks = []
    for i, col in enumerate((st.get("stacks") or [])[:3]):
        try:
            x = int(col.get("x", i * 2)) % SIZE
        except (TypeError, ValueError, AttributeError):
            x = (i * 2) % SIZE
        try:
            h = max(0, min(2, int(col.get("h", 0))))
        except (TypeError, ValueError, AttributeError):
            h = 0
        try:
            p = int(col.get("p", 0)) & 1
        except (TypeError, ValueError, AttributeError):
            p = 0
        stacks.append({"x": x, "h": h, "p": p})
    while len(stacks) < 3:
        stacks.append({"x": (len(stacks) * 2) % SIZE, "h": 0, "p": 0})
    st["stacks"] = stacks
    try:
        st["t"] = int(st.get("t") or 0)
        st["score"] = int(st.get("score") or 0)
        st["run_seed"] = int(st.get("run_seed") or 0)
        st["run_n"] = int(st.get("run_n") or 0)
    except (TypeError, ValueError):
        st["t"], st["score"] = 0, 0
        st["run_seed"], st["run_n"] = 0, 0
    return st


def _save(k, st: dict) -> None:
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def _new_state(k, seed=None) -> dict:
    """新开局：局部 RNG；seed 改变账本位置、高度、奇偶，三者都进入编码。

    `run_seed` 派生自 `seed`，用于局内按局重开（`run_done` 后再开一局），
    所以同一 `seed` 的整条数据链仍然逐位可复现。
    """
    rng = random.Random(seed) if seed is not None else random.Random()
    xs = sorted(rng.sample(range(SIZE), 3))
    return {"t": 0,
            "stacks": [{"x": int(x), "h": int(rng.randrange(3)),
                        "p": int(rng.randrange(2))} for x in xs],
            "score": 0, "last": None, "last_delta": 0.0,
            "run_seed": int(seed) if seed is not None else 0,
            "run_n": 0}


def affordances(k) -> list[dict]:
    """固定五式；id 前缀与 farm 的 sow/tend/reap/rest 不同。"""
    return [
        {"id": "pop:0", "kind": "withdraw", "label": "撕掉第 0 本账顶条",
         "exposure": 0.0, "reversible": 0.0, "latency": 0.0, "info_gain": 0.0},
        {"id": "merge:1", "kind": "commit_resource", "label": "把第 0 本并入第 1 本",
         "exposure": 0.3, "reversible": 0.0, "latency": 0.0, "info_gain": 0.0},
        {"id": "refill:0", "kind": "deposit", "label": "给第 0 本账补记一条",
         "exposure": 0.2, "reversible": 1.0, "latency": 0.0, "info_gain": 0.0},
        {"id": "flip:0", "kind": "probe", "label": "翻转第 0 本奇偶",
         "exposure": 0.0, "reversible": 1.0, "latency": 0.0, "info_gain": 0.5},
        {"id": "wait", "kind": "wait", "label": "不动账",
         "exposure": 0.0, "reversible": 1.0, "latency": 0.0, "info_gain": 0.0},
    ]


def _reject(aid: str, why: str) -> dict:
    return {"ok": False, "why": why, "delta": 0.0,
            "affordance": aid, "run_done": False}


def _idx(parts: list, default: int = 0) -> int:
    try:
        return int(parts[1])
    except (IndexError, ValueError):
        return default


def apply(k, aid: str, **_ignored) -> dict:
    """执行一条 affordance；非法动作如实拒绝，且不改状态。"""
    st = _load(k)
    aid = str(aid or "")
    parts = aid.split(":")
    base = parts[0]
    stacks = st["stacks"]
    delta = 0.0

    if base == "pop":
        i = _idx(parts)
        if not 0 <= i < len(stacks):
            return _reject(aid, f"没有第 {i} 本账")
        col = stacks[i]
        if int(col["h"]) <= 0:
            return _reject(aid, "这本账已经空了")
        col["h"] = int(col["h"]) - 1
        col["p"] = int(col["p"]) ^ 1
        delta = -0.5
    elif base == "merge":
        j = _idx(parts)
        i = 0
        if not 0 <= j < len(stacks) or j == i:
            return _reject(aid, f"不能从第 {i} 本并到第 {j} 本")
        a, b = stacks[i], stacks[j]
        if int(a["h"]) <= 0 or int(b["h"]) >= 2:
            return _reject(aid, "源账为空或目标账已满")
        a["h"] = int(a["h"]) - 1
        b["h"] = int(b["h"]) + 1
        b["p"] = int(b["p"]) ^ 1
        st["score"] = int(st.get("score") or 0) + 1
        delta = 0.5
    elif base == "refill":
        i = _idx(parts)
        if not 0 <= i < len(stacks):
            return _reject(aid, f"没有第 {i} 本账")
        col = stacks[i]
        if int(col["h"]) >= MAX_H:
            return _reject(aid, "这本账已经满了")
        col["h"] = int(col["h"]) + 1
        delta = 0.25
    elif base == "flip":
        i = _idx(parts)
        if not 0 <= i < len(stacks):
            return _reject(aid, f"没有第 {i} 本账")
        stacks[i]["p"] = int(stacks[i]["p"]) ^ 1
    elif base == "wait":
        if len(parts) != 1:
            return _reject(aid, f"wait 不接受参数 {aid}")
    else:
        return _reject(aid, f"不认识的 affordance {aid}")

    st["t"] = int(st.get("t") or 0) + 1
    st["last"] = base
    st["last_delta"] = round(delta, 4)
    # 局末：按 run_seed + run_n 派生新一局（可复现），让 episode 边界真实存在。
    run_done = bool(st["t"] >= RUN_LEN)
    if run_done:
        base_seed = int(st.get("run_seed") or 0)
        run_n = int(st.get("run_n") or 0) + 1
        nxt = _new_state(k, seed=base_seed * 1000 + run_n)
        nxt["score"] = int(st.get("score") or 0)
        nxt["run_seed"] = base_seed
        nxt["run_n"] = run_n
        _save(k, nxt)
    else:
        _save(k, st)
    return {"ok": True, "action": base, "delta": round(delta, 4),
            "run_done": run_done, "affordance": aid,
            "heights": [int(c["h"]) for c in stacks],
            "parity": [int(c["p"]) for c in stacks]}
