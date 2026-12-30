"""中继站（relay）—— L3(A) 的评测用**未见世界**（2026-12-05）。

红线：这个世界只用于评测，**不加入** `GEN.GIDS`（训练集）；训练集快照
`TRAINED = set(GEN.GIDS)` 不会包含它。评测 gid 由 `GEN.EXTRA_GIDS` 提供（22）。

规则（与 farm 不同，语义表不逐项对应）：
  · 一条 7 格环线，巡检员在格上走；环上固定 3 个中继节点，节点有 0..2 档电荷。
  · `step:0` / `step:1` = 向东 / 向西巡检一格（translate + dir）。
  · `charge:0`      = 给**脚下**节点上电一档，2→0 溢出算交付一次（place + cell）。
  · `swap:0`        = 交换前两个节点的电荷（swap + coord）。

状态编码（供实体投影用）：巡检员位置 + 三节点电荷，共 7×3³ 个可分辨局面；
所有动作只改变这些量，没有隐藏的随机转移。`apply` 完全确定性，
所以 `(s, a) → s2` 唯一，ceiling 可达 1.0；不同动作改不同的量，
`I(s2; a | s)` 不会退化为 0。

**2026-12-05 修复（v4 泄漏闸门要求）**：原版 `apply` 永不返回 `run_done`，
3200 行数据全在同一局里，episode 切分失效 → 评测集是训练轨迹重放
（实测 `s2_leak=0.878`）。现在每 `RUN_LEN` 拍强制重开一局（新局由
`run_seed + run_n` 派生，同 `seed` 整条链仍逐位可复现），并把节点数从 3 提到
`N_NODES`、电荷档位从 3 提到 `N_CHARGE`，让状态空间远大于训练样本量。
"""
from __future__ import annotations

import json
import random

try:                                      # 正常运行：core/ 在 sys.path 上
    from core.world.action import declare, lookup
except ImportError:                       # 测试里以 core.* 导入
    from world.action import declare, lookup

# 动作语义（按行为声明，不按动作名字猜）：
#   farm = place/toggle/remove/none + cell；这里没有一项与它逐项相同。
declare("relay", "step", "translate", "dir")
declare("relay", "charge", "place", "cell")
declare("relay", "swap", "swap", "coord")

SIZE = 7
N_NODES = 4                     # 中继节点数（3→4：状态空间 7·4⁴ = 1792）
N_CHARGE = 4                    # 电荷档位 0..3（3→4：单节点状态翻倍）
RUN_LEN = 40                    # 一局拍数上限，到点重开（v4 泄漏闸门要求）
STATE_KEY = "relay.state"
CURRENCY = "格"
ACTIVITIES = ("step:0", "step:1", "charge:0", "swap:0")


def semantics(aid: str):
    """relay 动作 id → ActionSem（`step:0` 等前缀已在上面注册）。"""
    return lookup("relay", aid)


def _default_state() -> dict:
    return {"t": 0, "pos": 0,
            "nodes": [{"x": 0, "c": 0}, {"x": 2, "c": 0},
                      {"x": 4, "c": 0}, {"x": 6, "c": 0}],
            "delivered": 0, "score": 0,
            "last": None, "last_delta": 0.0,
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
    try:
        st["pos"] = int(st["pos"]) % SIZE
    except (TypeError, ValueError):
        st["pos"] = 0
    nodes = []
    for i, nd in enumerate((st.get("nodes") or [])[:N_NODES]):
        try:
            x = int(nd.get("x", i * 2)) % SIZE
        except (TypeError, ValueError, AttributeError):
            x = (i * 2) % SIZE
        try:
            c = int(nd.get("c", 0)) % N_CHARGE
        except (TypeError, ValueError, AttributeError):
            c = 0
        nodes.append({"x": x, "c": c})
    while len(nodes) < N_NODES:
        nodes.append({"x": (len(nodes) * 2) % SIZE, "c": 0})
    st["nodes"] = nodes
    try:
        st["delivered"] = int(st.get("delivered") or 0)
        st["score"] = int(st.get("score") or 0)
        st["t"] = int(st.get("t") or 0)
        st["run_seed"] = int(st.get("run_seed") or 0)
        st["run_n"] = int(st.get("run_n") or 0)
    except (TypeError, ValueError):
        st["delivered"], st["score"], st["t"] = 0, 0, 0
        st["run_seed"], st["run_n"] = 0, 0
    return st


def _save(k, st: dict) -> None:
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def _new_state(k, seed=None) -> dict:
    """新开局：用局部 RNG（不用全局 random），同 seed 逐位相同。

    seed 改变巡检员位置、节点位置与初始电荷——三项都进入实体投影，
    所以「不同 seed 改的是进入编码的量」，不是只在日志里换个数。
    `run_seed/run_n` 供局末重开派生新局，整条数据链仍逐位可复现。
    """
    rng = random.Random(seed) if seed is not None else random.Random()
    xs = sorted(rng.sample(range(SIZE), N_NODES))
    return {"t": 0, "pos": int(rng.randrange(SIZE)),
            "nodes": [{"x": int(x), "c": int(rng.randrange(N_CHARGE))}
                      for x in xs],
            "delivered": 0, "score": 0, "last": None, "last_delta": 0.0,
            "run_seed": int(seed) if seed is not None else 0,
            "run_n": 0}


def affordances(k) -> list[dict]:
    """此刻能做什么（只枚举，不决定）。固定四式，id 前缀与 farm 不同。"""
    return [
        {"id": "step:0", "kind": "move", "label": "向东巡检",
         "exposure": 0.0, "reversible": 1.0, "latency": 0.0, "info_gain": 0.0},
        {"id": "step:1", "kind": "move", "label": "向西巡检",
         "exposure": 0.0, "reversible": 1.0, "latency": 0.0, "info_gain": 0.0},
        {"id": "charge:0", "kind": "commit_resource", "label": "给脚下节点上电",
         "exposure": 0.2, "reversible": 1.0, "latency": 0.0, "info_gain": 0.0},
        {"id": "swap:0", "kind": "probe", "label": "交换前两节点电荷",
         "exposure": 0.0, "reversible": 1.0, "latency": 0.0, "info_gain": 0.5},
    ]


def _reject(aid: str, why: str) -> dict:
    return {"ok": False, "why": why, "delta": 0.0,
            "affordance": aid, "run_done": False}


def apply(k, aid: str, **_ignored) -> dict:
    """执行一条 affordance；非法动作如实拒绝，且不改状态。"""
    st = _load(k)
    aid = str(aid or "")
    parts = aid.split(":")
    base = parts[0]

    delta = 0.0
    if base == "step":
        try:
            d = int(parts[1])
        except (IndexError, ValueError):
            return _reject(aid, f"动作格式不对 {aid}")
        if d not in (0, 1):
            return _reject(aid, f"没有这个方向 {d}")
        st["pos"] = (int(st["pos"]) + (1 if d == 0 else -1)) % SIZE
    elif base == "charge":
        if len(parts) < 2 or parts[1] != "0":
            return _reject(aid, f"没有这个上电槽 {aid}")
        node = next((n for n in st["nodes"]
                     if int(n["x"]) == int(st["pos"])), None)
        if node is None:
            return _reject(aid, "脚下没有中继节点")
        node["c"] = (int(node["c"]) + 1) % N_CHARGE
        if node["c"] == 0:                 # 满档溢出 = 交付一轮
            st["delivered"] = int(st.get("delivered") or 0) + 1
            st["score"] = int(st.get("score") or 0) + 1
            delta = 1.0
    elif base == "swap":
        if len(parts) < 2 or parts[1] != "0":
            return _reject(aid, f"没有这个交换槽 {aid}")
        if len(st["nodes"]) < 2:
            return _reject(aid, "节点不足两个")
        a, b = st["nodes"][0], st["nodes"][1]
        a["c"], b["c"] = b["c"], a["c"]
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
        nxt["delivered"] = int(st.get("delivered") or 0)
        nxt["score"] = int(st.get("score") or 0)
        nxt["run_seed"] = base_seed
        nxt["run_n"] = run_n
        _save(k, nxt)
    else:
        _save(k, st)
    return {"ok": True, "action": base, "delta": round(delta, 4),
            "run_done": run_done, "affordance": aid,
            "pos": int(st["pos"]),
            "charges": [int(n["c"]) for n in st["nodes"]]}
