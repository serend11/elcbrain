"""动作条件化的转移表（M2 / M1.1 轻量版，2026-12-01）。

## 它补的是什么缺口

`worldmodel.py` 预言"接下来会发生什么"，但**没有动作维度**，结构上无法
分支；`plan.Model` 有动作维度，却只活在进程内存 + kv checkpoint 里，
状态键由调用方各自拼，没有置信、没有惊讶、没有统一的经历入口。

本模块是两者的中间层：**从 experience 账本学一张可审计的 T(s,a)**，
按世界分区落 SQLite（派生层，可 DROP 重建），并给出：
  · 状态键  —— world/activity/stage/situation_sig/资源桶 五段
  · 动作族  —— 去掉坐标/序号等实例参数，保留方向等符号参数
  · 计数    —— next_counts / reward_mean / n / surprise_ema
  · 置信    —— Dirichlet 后验众数质量（+ n/(n+N0) 的样本量置信）
  · 规划    —— depth/breadth/节点预算/超时护栏，低置信回落 bandit

## 纪律

  · 零 LLM、零训练、零新依赖（sqlite3 走内核连接，json/math/re/time 皆标准库）；
  · raw 不可变：只读 experience 派生账本，不碰 raw；
  · 单写者：只有当前进程调用 `update`；读在任何地方都安全；
  · 确定性：键由输入唯一决定，next_counts 按 sort_keys 落盘，查询按
    (-p, 后继键) 排序；返回里不含墙钟/耗时；
  · 诚实：没见过的 (s,a) 返回 known=False，不猜；低置信标 low_confidence，
    规划时退回调用方给的 bandit 值（R-MAX / 表格 Q 的口径）。

## 状态键与动作族

`state_key(world=..., activity=..., stage=..., situation_sig=..., resource_bucket=...)`
  → "world|activity|s<stage>|<sig>|r<bucket>"。`resource_bucket` 由
  `resource_bucket(value)` 把连续资源量（金币/hp/现金）分桶，避免每一点
  变化都分裂出一个新状态。

`action_family("move:n")` → "move:n"（方向是符号参数，保留）；
`action_family("place:3:4")` → "place"（坐标是实例参数，丢掉）；
`action_family("move east")` → "move:east"。
这是灵活性与样本效率的折中：同族动作共享经验，但方向这种改变动力学的
参数不能被抹掉（否则 dungeon 的 T 会退化成"移动→随机位置"）。

## T 的键与值

`T[(state_key, action_family)] -> {next_counts: {next_token: n},
 reward_sum/reward_n, n, surprise_ema}`

`next_token` 是**下一拍的观测键**：M0.2 之前 experience 还没有 s' 列，
`update` 依次找 `next_state` / `s2` / `state_after`（顶层或 meta），
最后退回 `outcome`（撞墙/ok 这类可观测结果）。它是代理，不是完整状态；
接入方应尽快写真正的下一状态键（通常是下一拍的 situation_sig）。

`surprise_ema` 用的是**转移预测惊讶** `-log P(s'|s,a)`（R4 §P2），
不是 experience 里的 `|actual-predicted|`（那是奖励/结果预测误差，
Gläscher 2010 要求两者分账）。所以本模块不用账本的 surprise 列。

## 置信

Dirichlet(α0=0.5) + 一团"未见过"质量 ε=1：
    denom   = n + K*α0 + ε
    p(s')   = (count(s') + α0) / denom
    unseen  = ε / denom
    conf    = max p(s')                    # 后验众数质量
    conf_n  = n / (n + N0), N0=5           # 样本量置信
低置信条件：`n < 5` 或 `conf < 0.6`。R4 / TRAE 的规划门槛同一口径。

## 规划

`plan(k, s, actions, depth=2, breadth=3, budget_nodes=200, ...)`：
  逐层展开动作族，后继取概率最高的 `breadth` 个并重新归一化；
  每个 (state, action) 记一个节点，超过 `budget_nodes` 或 `timeout_s`
  立即截断（truncated=True），返回当前最好的一条序列。
  `actions` 是根状态的候选；更深层会把模型在该状态见过的动作族并进来
  （否则链式世界里学到的下一步动作永远进不了搜索）。
  低置信/未知 cell 用 `bandit`（dict 或 callable）的值替代，不展开；
  没有 bandit 时按 0 处理并标 fallback="none"，不假装知道。

## 与生产路径的关系

本文件是**新层**，不改 game_loop/plan/mind_loop。集成示例：

    from mk import transition, experience
    st = _sig(state)                       # 局面签名
    sk = transition.state_key(world=gid, activity=gid, stage=stage,
                              situation_sig=st, resource_bucket=transition.resource_bucket(gold))
    transition.update(k, {"world": gid, "activity": gid, "stage": stage,
                          "situation": st, "action": act, "next_state": _sig(st2),
                          "reward": r, "at": at})
    p = transition.predict(k, sk, act)
    r = transition.plan(k, sk, ["move:n", "move:s"], depth=2, breadth=3,
                        bandit={a: q for a, q in q_table.items()},
                        terminal=lambda x: x.endswith("|goal"))

注意：`update` 每拍写一行、每行一次 UPSERT（<1 ms）；模型是派生层，
DROP `wm_transition` 后可由 experience 重放重建。
"""
from __future__ import annotations

import json
import math
import re
import time

TABLE = "wm_transition"

ALPHA0 = 0.5            # Dirichlet 平滑（R4 §P2）
EPSILON = 1.0           # 未见过后继的一团质量
SURPRISE_BETA = 0.1     # 惊讶 EMA
MIN_N = 5               # 规划前最少样本数
CONF_MIN = 0.6          # 规划前最低后验众数质量
N0 = 5.0                # conf_n = n/(n+N0) 的 N0
DEFAULT_GAMMA = 0.95
DEFAULT_EDGES = (1, 5, 10, 20, 50, 100, 200, 500, 1000)

_SEP = re.compile(r"[:\s/|>]+")
_NUM = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")
_COORD = re.compile(r"^[+-]?\d+(?:[.,]\d+)+$")
_WORD = re.compile(r"^[a-z_]+$")

# 记账字段不是世界参数：repeat/score/feature_key 每拍都在变，若拼进
# 动作族，同一个动作会被拆成无数族，T 永远攒不够样本（M2 接线时实测）。
_ARG_BOOKKEEPING = {"aid", "repeat", "score", "feature_key", "decider"}


# ═══════════════════════════════════════════════════════════
#  状态键 / 动作族
# ═══════════════════════════════════════════════════════════
def _clean(part) -> str:
    """把任意段归一成可安全拼进键的字符串（去掉分隔符/换行）。"""
    s = "" if part is None else str(part)
    s = s.strip().replace("\x1f", "/").replace("|", "/")
    return re.sub(r"[\r\n\t]+", " ", s)


def state_key(*, world="", activity="", stage=0, situation_sig="",
              resource_bucket=0) -> str:
    """五段式状态键：world/activity/stage/situation_sig/资源桶。

    纯函数：同样的输入永远给同样的键；不含时间/进程/随机量。
    """
    try:
        st = int(stage or 0)
    except (TypeError, ValueError):
        st = 0
    try:
        rb = int(resource_bucket or 0)
    except (TypeError, ValueError):
        rb = 0
    return "|".join((_clean(world), _clean(activity), f"s{st}",
                     _clean(situation_sig), f"r{rb}"))


def resource_bucket(value, edges=DEFAULT_EDGES) -> int:
    """把连续资源量分桶：返回"越过多少个阈值"。

    0 金 → 0；1 金 → 1；5 金 → 2；1000+ → 9。阈值表是**世界无关的默认**，
    接入方可以传自己的 edges（如 hp 用 (10,20,40,80)）。
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0
    if math.isnan(v) or math.isinf(v):
        return 0
    return sum(1 for e in edges if v >= e)


def action_family(action, args=None) -> str:
    """动作族：保留符号参数（方向/对象），丢掉实例参数（坐标/序号）。

    "move:n" → "move:n"；"place:3:4" → "place"；"move east" → "move:east"。
    args 是可选参数字典（符号参数会以 k=v 追加，数字/长串被丢弃）。
    """
    raw = "" if action is None else str(action)
    parts = [p for p in _SEP.split(raw.strip().lower()) if p]
    if not parts:
        return ""
    head = parts[0]
    keep: list[str] = []
    for p in parts[1:]:
        if _NUM.match(p) or _COORD.match(p):
            continue
        if _WORD.match(p) and len(p) <= 8:
            keep.append(p)
    if isinstance(args, dict):
        for key in sorted(args):
            if str(key).strip().lower() in _ARG_BOOKKEEPING:
                continue
            v = str(args[key]).strip().lower()
            if _NUM.match(v) or _COORD.match(v) or len(v) > 8:
                continue
            keep.append(f"{str(key).strip().lower()}={v}")
    return ":".join([head] + keep)


def _as_state_key(s, k=None) -> str:
    """字符串原样；dict 走 state_key（便于直接传局面字典）。"""
    if isinstance(s, dict):
        rb = s.get("resource_bucket")
        if rb is None and isinstance(s.get("resources"), (int, float)):
            rb = resource_bucket(s["resources"])
        world = s.get("world")
        if not world and k is not None:
            try:
                world = k.kv_get("world.id")
            except Exception:                                   # noqa: BLE001
                world = ""
        return state_key(world=world or "", activity=s.get("activity") or "",
                         stage=s.get("stage") or 0,
                         situation_sig=(s.get("situation_sig")
                                        or s.get("situation") or ""),
                         resource_bucket=rb if rb is not None else 0)
    return "" if s is None else str(s)


def _as_action(a) -> str:
    if isinstance(a, dict):
        return action_family(a.get("id") or a.get("action") or "",
                             a.get("args"))
    return action_family(a)


# ═══════════════════════════════════════════════════════════
#  存储（派生层，可 DROP 重建）
# ═══════════════════════════════════════════════════════════
# A 通路（2026-12-05）新增的三列，纯追加、默认空：
#   sim_key     结构化局面键（保留"哪些 cell 不同"），只给相似度读侧用；
#   signal_sum  收益信号累计（比任务奖励更细的口径，如位移塑形）；
#   signal_n    收益信号样本数。signal_n=0 的老 cell 一律退回 reward 口径，
#   所以 predict/plan/mean_reward 与所有老调用方逐位不变。
_MIGRATE_COLS = (
    ("sim_key", "TEXT NOT NULL DEFAULT ''"),
    ("signal_sum", "REAL NOT NULL DEFAULT 0"),
    ("signal_n", "INTEGER NOT NULL DEFAULT 0"),
)


def _ensure(k) -> None:
    if getattr(k, "_wm_transition_ready", False):
        return
    k.db.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE} ("
        "world TEXT NOT NULL DEFAULT '',"
        "state_key TEXT NOT NULL,"
        "action TEXT NOT NULL,"
        "next_counts TEXT NOT NULL DEFAULT '{}',"
        "reward_sum REAL NOT NULL DEFAULT 0,"
        "reward_n INTEGER NOT NULL DEFAULT 0,"
        "n INTEGER NOT NULL DEFAULT 0,"
        "surprise_ema REAL NOT NULL DEFAULT 0,"
        "last_at TEXT NOT NULL DEFAULT '',"
        "sim_key TEXT NOT NULL DEFAULT '',"
        "signal_sum REAL NOT NULL DEFAULT 0,"
        "signal_n INTEGER NOT NULL DEFAULT 0,"
        "PRIMARY KEY (world, state_key, action))")
    have = {r["name"] for r in k.db.execute(f"PRAGMA table_info({TABLE})")}
    for col, ddl in _MIGRATE_COLS:
        if col not in have:
            k.db.execute(f"ALTER TABLE {TABLE} ADD COLUMN {col} {ddl}")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_state "
        f"ON {TABLE}(state_key)")
    try:
        setattr(k, "_wm_transition_ready", True)
    except Exception:                                           # noqa: BLE001
        pass


def _meta(exp) -> dict:
    m = (exp or {}).get("meta")
    if isinstance(m, dict):
        return m
    if isinstance(m, str) and m.strip():
        try:
            v = json.loads(m)
            return v if isinstance(v, dict) else {}
        except (ValueError, TypeError):
            return {}
    return {}


def _world_of(k, exp=None) -> str:
    exp = exp or {}
    w = exp.get("world") or _meta(exp).get("world")
    if w:
        return str(w)
    try:
        return str(k.kv_get("world.id") or "default")
    except Exception:                                           # noqa: BLE001
        return "default"


def _action_of(exp) -> str:
    a = exp.get("action")
    if a in (None, ""):
        a = _meta(exp).get("action")
    args = exp.get("action_args")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, TypeError):
            args = None
    if not isinstance(args, dict):
        args = None
    return action_family(a, args)


_OPAQUE = re.compile(r"^(?:[0-9a-f]{32}|[0-9a-f]{64})$", re.I)

# 不透明签名 → 粗粒度后继符号：只知道"还是同一个世界里的下一个局面"。
COARSE_NEXT = "__next"


def opaque_sig(value) -> bool:
    """不透明签名（md5/sha 十六进制串）：一次性哈希，不能当可复用状态键。

    2026-12-10 生产实测：26 个世界里只有 dungeon 提供 `sim_key`，其余
    世界的 `situation` 列全是 md5（如扫雷 41139 条）。md5 每局/每拍都变，
    拿它当 state_key 的签名段 → 每个格子只被访问一次，`wm_transition`
    全表 n≥5 的格子数为 0，转移模型在生产里永远不出价。
    """
    return bool(_OPAQUE.match(str(value or "").strip()))


def state_sig_of(*, sim_key=None, state_sig=None) -> str:
    """统一局面签名口径：结构化键优先；不透明哈希 → 空（粗粒度键）。

    唯一入口：写侧（`_state_of`）与读侧（`mind_loop` 拼 sk）必须用同一
    口径，否则读到的键永远不是写进去的那一格。
    """
    sim = "" if sim_key is None else str(sim_key).strip()
    if sim:
        return sim
    raw = "" if state_sig is None else str(state_sig).strip()
    return "" if opaque_sig(raw) else raw


def _next_of(exp) -> str:
    """下一拍观测键：next_state / s2 / state_after（顶层或 meta）→ outcome。

    不透明哈希（md5）→ `COARSE_NEXT`：粗粒度模式下唯一能诚实说的是
    "后继仍是同类局面"；终局符号（`__terminal_win/loss`）原样保留。
    """
    meta = _meta(exp)
    for src in (exp, meta):
        for key in ("next_state", "s2", "state_after"):
            v = src.get(key)
            if v not in (None, ""):
                s = str(v)
                return COARSE_NEXT if opaque_sig(s) else s
    out = exp.get("outcome")
    return "" if out is None else str(out)


def _reward_of(exp) -> float:
    for key in ("reward", "r"):
        v = exp.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return 0.0


def _signal_of(exp) -> float | None:
    """收益信号（比任务奖励更细的口径，例如位移塑形）；没有就 None。

    只认新增字段 `reward_signal` / `signal`（顶层或 meta）。老调用方传的
    dict 没有这两个键 → None → `update` 的 signal 累计不动，老行为逐位不变。
    """
    for src in (exp, _meta(exp)):
        if not isinstance(src, dict):
            continue
        for key in ("reward_signal", "signal"):
            v = src.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
            if isinstance(v, str) and v.strip():
                try:
                    return float(v)
                except (TypeError, ValueError):
                    continue
    return None


def _sim_key_of(exp) -> str:
    """结构化局面键（新增字段 `situation_key` / `sim_key`）；没有就空串。"""
    for src in (exp, _meta(exp)):
        if not isinstance(src, dict):
            continue
        for key in ("situation_key", "sim_key"):
            v = src.get(key)
            if v not in (None, ""):
                return str(v)
    return ""


def _smoothed_prob(counts: dict, s2: str,
                   alpha0: float = ALPHA0, epsilon: float = EPSILON) -> float:
    """Dirichlet 后验预测（含"未见过"一团的近似）。"""
    n = sum(int(v) for v in counts.values())
    kk = len(counts)
    denom = n + kk * alpha0 + epsilon
    return (int(counts.get(s2, 0)) + alpha0) / denom


def _row(k, state: str, action: str, world: str | None = None):
    if world is None:
        # predict 只拿到 state_key；通常它已含 world。ORDER BY world 只是让
        # "调用方自己拼了世界无关键"时也拿到确定的同一条，不靠 rowid 碰运气。
        return k.db.execute(
            f"SELECT * FROM {TABLE} WHERE state_key=? AND action=? "
            "ORDER BY world LIMIT 1", (state, action)).fetchone()
    return k.db.execute(
        f"SELECT * FROM {TABLE} WHERE world=? AND state_key=? AND action=?",
        (world, state, action)).fetchone()


def update(k, exp) -> dict | None:
    """从一条 experience 行（或同形 dict）学一次转移。

    必需：action、可推出一拍观测键（next_state/s2/state_after/outcome）；
    state 由 world/activity/stage/situation/资源桶推导。
    缺任何一项就**不学**（返回 None），不编造转移。
    """
    _ensure(k)
    if not isinstance(exp, dict) or not exp:
        return None
    action = _action_of(exp)
    if not action:
        return None
    s2 = _next_of(exp)
    if not s2:
        return None
    state = _state_of(k, exp)
    world = _world_of(k, exp)

    row = _row(k, state, action, world)
    if row is not None:
        try:
            counts = json.loads(row["next_counts"] or "{}")
        except (ValueError, TypeError):
            counts = {}
        if not isinstance(counts, dict):
            counts = {}
        counts = {str(x): int(v) for x, v in counts.items()
                  if int(v or 0) > 0}
        n_old = int(row["n"] or 0)
        rsum = float(row["reward_sum"] or 0.0)
        rn = int(row["reward_n"] or 0)
        ema = float(row["surprise_ema"] or 0.0)
        ssum = float(row["signal_sum"] or 0.0)
        sn = int(row["signal_n"] or 0)
        sim_key = str(row["sim_key"] or "")
    else:
        counts, n_old, rsum, rn, ema = {}, 0, 0.0, 0, 0.0
        ssum, sn, sim_key = 0.0, 0, ""

    # 惊讶必须用**看到这条之前的**预测分布算，否则新观测会抬高自己。
    prior_p = _smoothed_prob(counts, s2)
    surprise = max(0.0, -math.log(max(1e-12, prior_p)))
    counts[s2] = counts.get(s2, 0) + 1
    n_new = sum(counts.values())
    ema = surprise if n_old <= 0 else (1.0 - SURPRISE_BETA) * ema \
        + SURPRISE_BETA * surprise

    reward = _reward_of(exp)
    rsum += reward
    rn += 1
    # 收益信号是**另一本账**：只在行里带 signal 时累计，没有就保持 0。
    signal = _signal_of(exp)
    if signal is not None:
        ssum += signal
        sn += 1
    # 结构化键同理：新行没给就保留老值（不清空），老 cell 永远有键可用。
    sim_key = _sim_key_of(exp) or sim_key
    k.db.execute(
        f"INSERT INTO {TABLE}(world,state_key,action,next_counts,reward_sum,"
        "reward_n,n,surprise_ema,last_at,sim_key,signal_sum,signal_n) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(world,state_key,action) DO UPDATE SET "
        "next_counts=excluded.next_counts,reward_sum=excluded.reward_sum,"
        "reward_n=excluded.reward_n,n=excluded.n,"
        "surprise_ema=excluded.surprise_ema,last_at=excluded.last_at,"
        "sim_key=excluded.sim_key,signal_sum=excluded.signal_sum,"
        "signal_n=excluded.signal_n",
        (world, state, action,
         json.dumps(counts, sort_keys=True, ensure_ascii=False),
         round(rsum, 6), rn, n_new, round(ema, 6),
         str(exp.get("at") or ""), sim_key, round(ssum, 6), sn))
    return {"world": world, "state": state, "action": action, "next": s2,
            "n": n_new, "surprise_ema": round(ema, 4),
            "reward_mean": round(rsum / rn, 6) if rn else 0.0}


def _state_of(k, exp) -> str:
    sk = exp.get("state_key")
    if sk:
        return str(sk)
    rb = exp.get("resource_bucket")
    if rb is None and isinstance(exp.get("resources"), (int, float)):
        rb = resource_bucket(exp["resources"])
    return state_key(
        world=_world_of(k, exp),
        activity=exp.get("activity") or "",
        stage=exp.get("stage") or 0,
        # 结构化键优先；md5 局面签名一次性，当作无签名 → 粗粒度键。
        situation_sig=state_sig_of(
            sim_key=_sim_key_of(exp),
            state_sig=(exp.get("situation_sig") or exp.get("situation"))),
        resource_bucket=rb if rb is not None else 0)


# ═══════════════════════════════════════════════════════════
#  查询
# ═══════════════════════════════════════════════════════════
def _empty(state: str, action: str) -> dict:
    return {"known": False, "state": state, "action": action, "world": "",
            "n": 0, "dist": [], "probs": {}, "confidence": 0.0,
            "confidence_n": 0.0, "unseen_mass": 1.0, "mean_reward": 0.0,
            "reward_n": 0, "surprise_ema": 0.0, "low_confidence": True,
            "fallback": "bandit"}


def predict(k, s, a, *, top: int = 4, alpha0: float = ALPHA0,
            epsilon: float = EPSILON) -> dict:
    """P(下一拍 | s, a)：经验分布 + Dirichlet 置信。

    返回 {known, state, action, world, n, dist:[{next,p}], probs,
          confidence(众数质量), confidence_n(n/(n+5)),
          unseen_mass, mean_reward, reward_n, surprise_ema,
          low_confidence, fallback("model"/"bandit")}。
    没有该 cell 时 known=False、confidence=0、fallback="bandit" —— 不猜。
    """
    _ensure(k)
    state = _as_state_key(s, k)
    action = _as_action(a)
    if not action:
        return _empty(state, action)
    row = _row(k, state, action)
    if row is None:
        return _empty(state, action)
    try:
        counts = json.loads(row["next_counts"] or "{}")
    except (ValueError, TypeError):
        counts = {}
    if not isinstance(counts, dict):
        counts = {}
    counts = {str(x): int(v) for x, v in counts.items() if int(v or 0) > 0}
    if not counts:
        return _empty(state, action)

    n = sum(counts.values())
    kk = len(counts)
    denom = n + kk * alpha0 + epsilon
    probs = {x: (c + alpha0) / denom for x, c in counts.items()}
    ordered = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    confidence = ordered[0][1] if ordered else 0.0
    conf_n = n / (n + N0) if n else 0.0
    low = (n < MIN_N) or (confidence < CONF_MIN)
    rn = int(row["reward_n"] or 0)
    return {
        "known": True,
        "state": state,
        "action": action,
        "world": str(row["world"] or ""),
        "n": n,
        "dist": [{"next": x, "p": round(p, 4)}
                 for x, p in ordered[:max(1, int(top or 1))]],
        "probs": {x: round(p, 4) for x, p in ordered},
        "confidence": round(confidence, 4),
        "confidence_n": round(conf_n, 4),
        "unseen_mass": round(epsilon / denom, 4),
        "mean_reward": round(float(row["reward_sum"] or 0.0) / rn, 6)
        if rn else 0.0,
        "reward_n": rn,
        "surprise_ema": round(float(row["surprise_ema"] or 0.0), 4),
        "low_confidence": bool(low),
        "fallback": "bandit" if low else "model",
    }


def actions_at(k, s) -> list[str]:
    """模型在该状态见过的动作族（排序后，确定性）。"""
    _ensure(k)
    state = _as_state_key(s, k)
    rows = k.db.execute(
        f"SELECT DISTINCT action FROM {TABLE} WHERE state_key=? "
        "ORDER BY action", (state,)).fetchall()
    return [r["action"] for r in rows]


# ═══════════════════════════════════════════════════════════
#  符号键相似度 + 泛化查询（方案 §2.7.4，A 通路）
# ═══════════════════════════════════════════════════════════
# 原先键是精确匹配：没见过的 (状态, 动作) 拿不到任何值（§1.5.1「键不同即无关」）。
# 这里只加**读侧**泛化：把键拆成符号集合做加权 Jaccard，未命中时用最像的
# 几个 cell 按相似度加权平均。`state_key` / `predict` / `plan` 一律不动，
# 老调用方逐位不变。
SIM_TOPK = 5             # 邻居数硬上限（k ≤ 5）
SIM_MIN = 0.5            # 低于此相似度的 cell 不参与泛化
SIM_ACTION_W = 3.0       # (状态键, 动作族) 二元组里动作符号的权重倍数
VALUE_MID = 0.5          # 中性价值（没有信息时返回它）
VALUE_SCALE = 0.5        # 奖励尺度：value = 0.5 + 0.5·tanh(mean_reward / 0.5)
_SIM_SEG_W = (2.0, 2.0, 1.0, 1.0, 0.5)   # 五段式状态键的段权
_SIM_FIELD_W = 1.0       # 段内 name=value 符号
_SIM_NAME_W = 0.5        # 段内只有名字相同（值不同）算半个符号
_SIM_FIELD_SPLIT = re.compile(r"[/\s]+")


def _symbol_weights(key) -> dict:
    """键 → {符号: 权重}。

    · 字符串按 `|` 拆段（五段式状态键按段位加权），段内再按 `/`/空白拆字段，
      `name:value` 给 name=value 一个符号、name 半个符号；
    · 元组/列表逐元素展开并按位置加命名空间前缀；长度为 2 的二元组按
      (状态键, 动作族) 解释，动作符号整体乘 SIM_ACTION_W —— 方向不同的
      cell 不该被当成同一个动作来泛化；
    · 数字/布尔/None 等非字符串按值记一个符号，不猜结构。
    """
    if key is None:
        return {}
    if isinstance(key, (tuple, list)):
        out: dict[str, float] = {}
        n = len(key)
        for i, part in enumerate(key):
            mul = SIM_ACTION_W if (n == 2 and i == 1) else 1.0
            for sym, w in _symbol_weights(part).items():
                s2 = f"e{i}|{sym}"
                out[s2] = out.get(s2, 0.0) + mul * w
        return out
    if isinstance(key, dict):
        return _symbol_weights([f"{kk}={key[kk]}" for kk in sorted(key)])
    if not isinstance(key, str):
        return {f"v:{key!r}": 1.0}
    s = key.strip()
    if not s:
        return {}
    segs = s.split("|")
    five = len(segs) == len(_SIM_SEG_W)
    out = {}
    for i, seg in enumerate(segs):
        seg = seg.strip()
        if not seg:
            continue
        w = _SIM_SEG_W[i] if five else 1.0
        out[f"s{i}={seg}"] = out.get(f"s{i}={seg}", 0.0) + w
        for fld in _SIM_FIELD_SPLIT.split(seg):
            if not fld:
                continue
            name, sep, val = fld.partition(":")
            if sep:
                sym = f"f{i}:{name}={val}"
                out[sym] = out.get(sym, 0.0) + _SIM_FIELD_W
                nsym = f"n{i}:{name}"
                out[nsym] = out.get(nsym, 0.0) + _SIM_NAME_W
            else:
                sym = f"f{i}:{fld}"
                out[sym] = out.get(sym, 0.0) + _SIM_FIELD_W
    return out


def similarity(key_a, key_b) -> float:
    """两个键的符号相似度（0..1，加权 Jaccard）。纯函数、确定性、对称。"""
    a = _symbol_weights(key_a)
    b = _symbol_weights(key_b)
    if not a or not b:
        return 0.0
    shared = total = 0.0
    for sym in set(a) | set(b):
        wa, wb = a.get(sym, 0.0), b.get(sym, 0.0)
        shared += min(wa, wb)
        total += max(wa, wb)
    return round(shared / total, 6) if total > 0 else 0.0


def cells(k, world: str | None = None) -> list[dict]:
    """转移表的 cell 快照（只读、确定性排序）。"""
    _ensure(k)
    sql = (f"SELECT world,state_key,action,n,reward_sum,reward_n,"
           f"sim_key,signal_sum,signal_n FROM {TABLE}")
    args: tuple = ()
    if world:
        sql += " WHERE world=?"
        args = (str(world),)
    sql += " ORDER BY state_key, action, world"
    return [{"world": str(r["world"] or ""), "state": str(r["state_key"]),
             "action": str(r["action"]), "n": int(r["n"] or 0),
             "reward_sum": float(r["reward_sum"] or 0.0),
             "reward_n": int(r["reward_n"] or 0),
             "sim_key": str(r["sim_key"] or ""),
             "signal_sum": float(r["signal_sum"] or 0.0),
             "signal_n": int(r["signal_n"] or 0)}
            for r in k.db.execute(sql, args).fetchall()]


def _cell_value(reward_sum: float, reward_n: int) -> tuple[float, float]:
    """(价值 0..1, 样本量置信 0..1)。没有奖励样本 → 中性值 + 置信 0。"""
    if reward_n <= 0:
        return VALUE_MID, 0.0
    mean = float(reward_sum) / int(reward_n)
    return (round(VALUE_MID + 0.5 * math.tanh(mean / VALUE_SCALE), 6),
            round(reward_n / (reward_n + N0), 6))


def _cell_value_of(reward_sum, reward_n, signal_sum=0.0, signal_n=0):
    """有收益信号样本就用信号口径，否则退回任务奖励（老 cell 逐位不变）。"""
    if int(signal_n or 0) > 0:
        return _cell_value(signal_sum, signal_n)
    return _cell_value(reward_sum, reward_n)


def _with_sig(state: str, sig: str) -> str:
    """把五段式状态键的第 4 段（局面签名）换成结构化键；不是五段就原样返回。"""
    parts = str(state).split("|")
    if len(parts) != 5:
        return str(state)
    parts[3] = _clean(sig)
    return "|".join(parts)


def _named_fields(key) -> dict:
    """键 → {(元素序号, 段序号, 字段名): 值}；只收 `name:value` 形式的字段。"""
    out: dict = {}
    if isinstance(key, (tuple, list)):
        for i, part in enumerate(key):
            for kk, vv in _named_fields(part).items():
                out[(i,) + kk] = vv
        return out
    if not isinstance(key, str):
        return out
    for si, seg in enumerate(key.strip().split("|")):
        for fld in _SIM_FIELD_SPLIT.split(seg.strip()):
            if not fld:
                continue
            name, sep, val = fld.partition(":")
            if sep:
                out[(si, name)] = val
    return out


def _field_conflict(key_a, key_b) -> bool:
    """两个键里是否存在"同名但值不同"的字段（决定后果的字段不同）。"""
    a, b = _named_fields(key_a), _named_fields(key_b)
    return any(kk in b and a[kk] != b[kk] for kk in a)


def value(k, s, a, *, top: int = SIM_TOPK, sim_min: float = SIM_MIN,
          rows=None, world: str | None = None, sim_state: str | None = None,
          field_strict: bool = False) -> dict:
    """(s, a) 的价值：精确键命中直接返回；未命中用 top-k 相似 cell 加权平均。

    返回 {known, source("exact"/"similar"/"none"), state, action, world,
          value(0..1，中性 0.5), confidence(随相似度衰减), sim, n, reward_n,
          mean_reward, signal_n, mean_signal, neighbors:[{state, action, sim,
          n, value}]}。
    空账本 / 没有够像的 cell → value=0.5、confidence=0、source="none"（不猜）。

    sim_state：给结构化局面键（由世界提供、能保留"哪些 cell 不同"）时，
      相似度改在结构化键上比，且**只和同样带结构化键的 cell 泛化**；
      不给就完全走老口径（md5 状态键的加权 Jaccard）。
    field_strict：结构化键的字段即语义 —— 同名状态字段值不同、或动作族不同，
      就是处境不同，这种 cell 直接剔除，不再以高相似度混进加权平均（修掉
      "把决定后果的字段抹平"的缺陷）；同一 (结构化键, 动作族) 的多条原始
      cell 会先合并计数再取 top-k。默认 False，老口径逐位不变。
    """
    _ensure(k)
    state = _as_state_key(s, k)
    action = _as_action(a)
    out = {"known": False, "source": "none", "state": state, "action": action,
           "world": "", "value": VALUE_MID, "confidence": 0.0, "sim": 0.0,
           "n": 0, "reward_n": 0, "mean_reward": 0.0, "signal_n": 0,
           "mean_signal": 0.0, "neighbors": []}
    if not action:
        return out
    row = _row(k, state, action, world)
    if row is not None:
        rn = int(row["reward_n"] or 0)
        sn = int(row["signal_n"] or 0)
        rsum = float(row["reward_sum"] or 0.0)
        ssum = float(row["signal_sum"] or 0.0)
        v, c = _cell_value_of(rsum, rn, ssum, sn)
        out.update({"known": True, "source": "exact",
                    "world": str(row["world"] or ""), "value": v,
                    "confidence": c, "sim": 1.0, "n": int(row["n"] or 0),
                    "reward_n": rn,
                    "mean_reward": round(rsum / rn, 6) if rn else 0.0,
                    "signal_n": sn,
                    "mean_signal": round(ssum / sn, 6) if sn else 0.0})
        return out
    pool = cells(k, world) if rows is None else list(rows)
    q_state = str(sim_state) if sim_state else state
    cand: list[tuple] = []
    for r in pool:
        rn = int(r.get("reward_n") or 0)
        sn = int(r.get("signal_n") or 0)
        if rn <= 0 and sn <= 0:
            continue
        rs, ra = str(r.get("state") or ""), str(r.get("action") or "")
        if not rs or not ra or (rs == state and ra == action):
            continue
        if sim_state is not None:
            cs = str(r.get("sim_key") or "")
            if not cs:
                continue          # 结构化口径只和结构化 cell 泛化，不混老行
            rs_cmp = _with_sig(rs, cs)
        else:
            rs_cmp = rs
        if field_strict:
            # 动作族本身就是"决定后果的字段"：不同动作的后果不可比，
            # 同名状态字段值不同同理 —— 一律不进加权平均。
            if ra != action or _field_conflict((rs_cmp, ra), (q_state, action)):
                continue
        sim = similarity((rs_cmp, ra), (q_state, action))
        if sim < float(sim_min):
            continue
        cand.append((sim, rs, ra, rn, float(r.get("reward_sum") or 0.0),
                     int(r.get("n") or 0), sn, float(r.get("signal_sum") or 0.0),
                     rs_cmp))
    if sim_state is not None and cand:
        # 结构化口径下同一 (结构化键, 动作族) 会有很多条原始 cell（md5 不同）。
        # 不先并起来的话 top-k 会按 md5 字符串顺序任意抽 5 条 → 价值是随机
        # 子样本的均值。这里按 (结构化键, 动作族) 合并计数/累计量后再取 top-k。
        merged: dict = {}
        for c in cand:
            key = (c[8], c[2])
            cur = merged.get(key)
            if cur is None:
                merged[key] = list(c)
            else:
                cur[3] += c[3]
                cur[4] += c[4]
                cur[5] += c[5]
                cur[6] += c[6]
                cur[7] += c[7]
                cur[0] = max(cur[0], c[0])
        cand = [tuple(v) for v in merged.values()]
        cand.sort(key=lambda x: (-x[0], x[1], x[2]))
    if not cand:
        return out
    cand.sort(key=lambda x: (-x[0], x[1], x[2]))
    cand = cand[:max(1, min(SIM_TOPK, int(top or SIM_TOPK)))]
    wsum = sum(c[0] for c in cand) or 1.0
    vs = cs = rs_ = ss_ = 0.0
    neighbors = []
    for sim, rs, ra, rn, rsum, n, sn, ssum, _cmp in cand:
        v, c = _cell_value_of(rsum, rn, ssum, sn)
        vs += sim * v
        cs += sim * (sim * c)          # 置信随相似度衰减
        if rn > 0:
            rs_ += sim * (rsum / rn)
        if sn > 0:
            ss_ += sim * (ssum / sn)
        neighbors.append({"state": rs, "action": ra, "sim": sim, "n": n,
                          "value": v})
    out.update({"source": "similar", "value": round(vs / wsum, 6),
                "confidence": round(cs / wsum, 6), "sim": cand[0][0],
                "n": sum(c[5] for c in cand),
                "reward_n": sum(c[3] for c in cand),
                "mean_reward": round(rs_ / wsum, 6),
                "signal_n": sum(c[6] for c in cand),
                "mean_signal": round(ss_ / wsum, 6),
                "neighbors": neighbors})
    return out


# ═══════════════════════════════════════════════════════════
#  规划（树式展开 + 预算/超时护栏）
# ═══════════════════════════════════════════════════════════
def _bandit_value(bandit, action: str) -> float | None:
    if bandit is None:
        return None
    if callable(bandit):
        v = bandit(action)
    elif isinstance(bandit, dict):
        if action in bandit:
            v = bandit[action]
        elif action_family(action) in bandit:
            v = bandit[action_family(action)]
        else:
            return None
    else:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _is_terminal(terminal, state: str) -> bool:
    if terminal is None:
        return False
    if callable(terminal):
        return bool(terminal(state))
    try:
        return state in terminal
    except TypeError:
        return False


_RANK = {"model": 2, "surprise": 1, "bandit": 1, "none": 0}


def plan(k, s, actions, depth: int = 2, breadth: int = 3,
         budget_nodes: int = 200, *, bandit=None, gamma: float = DEFAULT_GAMMA,
         timeout_s: float | None = 0.25, terminal=None,
         alpha0: float = ALPHA0, epsilon: float = EPSILON,
         surprise_max: float | None = None) -> dict:
    """depth 步树式规划：返回最佳动作/序列/价值与预算使用情况。

    · 根候选 = actions；更深层 = actions ∪ 模型在该状态见过的动作族。
    · 每个 (state, action) 算一个节点；budget_nodes 或 timeout_s 到顶即
      截断（truncated=True），返回当前最好的一条，不无限展开。
      depth 封顶 32，防 breadth=1 的长链把递归栈打穿。
    · 低置信/未知 cell：用 bandit（dict/callable）的值替代；没有 bandit
      就按 0 处理并标 fallback="none"，不假装知道。
    · 惊讶剪枝（P2⑧）：`surprise_max` 给定时，已知但 `surprise_ema` 超过该
      阈值的动作**不再向下展开**——只按 mean_reward 作叶值（fallback=
      "surprise"，pruned 计数 +1）。模型反复被这条转移"惊到"，说明它还不
      可靠，把模拟节点花在更深的外推上不划算；这是有界模拟的剪枝护栏。
      `surprise_max=None`（默认）→ 不剪枝，老调用方逐位不变。
    · 确定性：同输入同输出（返回里不含耗时/随机量；平手取先出现的动作）。
    """
    _ensure(k)
    state = _as_state_key(s, k)
    # depth 也封顶：budget 能限宽度，但 breadth=1 的长链仍会先把
    # Python 递归栈打穿。32 层已远超当前游戏（dungeon/象棋残局）所需。
    depth = min(32, max(0, int(depth or 0)))
    breadth = max(1, int(breadth or 1))
    budget_nodes = max(0, int(budget_nodes or 0))

    base: list[str] = []
    seen: set[str] = set()
    for a in (actions or []):
        af = _as_action(a)
        if af and af not in seen:
            seen.add(af)
            base.append(af)

    if depth <= 0 or budget_nodes <= 0:
        return {"action": None, "plan": [], "value": 0.0, "nodes": 0,
                "budget_nodes": budget_nodes, "truncated": False,
                "fallback": "none", "known": False, "confidence": 0.0,
                "depth": depth, "breadth": breadth}

    started = time.monotonic()
    nodes = [0]
    truncated = [False]
    pruned = [0]

    def expired() -> bool:
        if timeout_s is None:
            return False
        return (time.monotonic() - started) >= float(timeout_s)

    def acts_at(state_: str) -> list[str]:
        out = list(base)
        have = set(out)
        for a in actions_at(k, state_):
            if a not in have:
                have.add(a)
                out.append(a)
        return out

    def best(state_: str, d: int):
        if d <= 0:
            return 0.0, [], "model", 0.0
        best_val = None
        best_seq: list[str] = []
        best_fb = "none"
        best_conf = 0.0
        best_rank = -1
        for a in acts_at(state_):
            if expired():
                truncated[0] = True
                break
            if nodes[0] >= budget_nodes:
                truncated[0] = True
                break
            nodes[0] += 1
            pred = predict(k, state_, a, alpha0=alpha0, epsilon=epsilon)
            conf = float(pred.get("confidence") or 0.0)
            # 惊讶剪枝：已知但 transfer 惊讶过高的动作不再向下展开，
            # 只按 mean_reward 作叶值。surprise_max=None → 永不剪枝。
            _surp = float(pred.get("surprise_ema") or 0.0)
            _prune = (surprise_max is not None and pred["known"]
                      and not pred["low_confidence"]
                      and _surp > float(surprise_max))
            if _prune:
                pruned[0] += 1
            if not pred["known"] or pred["low_confidence"]:
                bv = _bandit_value(bandit, a)
                if bv is None:
                    # 没有模型、也没有 bandit：这是"没有依据"，不是"价值 0"。
                    # 用 -inf 让它输给任何有依据的动作；全都没有依据时根节点
                    # 返回 action=None（诚实：不给建议）。
                    val, seq, fb = float("-inf"), [a], "none"
                else:
                    val, seq, fb = bv, [a], "bandit"
            elif _prune or d <= 1 or _is_terminal(terminal, state_):
                val = float(pred["mean_reward"])
                seq, fb = [a], ("surprise" if _prune else "model")
            else:
                sel = pred["dist"][:breadth]
                z = sum(float(x["p"]) for x in sel) or 1.0
                exp_v = 0.0
                child_seq: list[str] = []
                child_p = -1.0
                for item in sel:
                    s2 = item["next"]
                    p = float(item["p"])
                    if _is_terminal(terminal, s2):
                        nv, nseq = 0.0, []
                    else:
                        nv, nseq, _fb2, _c2 = best(s2, d - 1)
                    exp_v += (p / z) * nv
                    if p > child_p:
                        child_p = p
                        child_seq = nseq
                val = float(pred["mean_reward"]) + gamma * exp_v
                seq, fb = [a] + list(child_seq), "model"
            rank = _RANK.get(fb, 0)
            if best_val is None or (val, rank) > (best_val, best_rank):
                best_val, best_seq, best_fb, best_conf = val, seq, fb, conf
                best_rank = rank
        if best_val is None or best_val == float("-inf"):
            return 0.0, [], "none", 0.0
        return best_val, best_seq, best_fb, best_conf

    value, seq, fallback, confidence = best(state, depth)
    return {
        "action": seq[0] if seq else None,
        "plan": list(seq),
        "value": round(float(value), 4),
        "nodes": int(nodes[0]),
        "budget_nodes": int(budget_nodes),
        "truncated": bool(truncated[0]),
        "pruned": int(pruned[0]),
        "fallback": fallback,
        "known": fallback == "model",
        "confidence": round(float(confidence), 4),
        "depth": depth,
        "breadth": breadth,
    }


# ═══════════════════════════════════════════════════════════
#  统计
# ═══════════════════════════════════════════════════════════
def rebuild(k, *, world: str | None = None,
            limit: int = 200000) -> dict:
    """用经历账本重建转移表（派生层"可丢弃重建"的兑现）。

    只读 `experience.next_state != ''` 的行；先清掉对应世界的旧行，再按
    时间顺序重放 update。返回重建了多少行、学了多少条，不猜、不补。
    """
    _ensure(k)
    sql = ("SELECT * FROM experience"
           " WHERE next_state IS NOT NULL AND next_state != ''")
    args: list = []
    if world:
        sql += " AND world=?"
        args.append(str(world))
    sql += " ORDER BY at ASC, rowid ASC LIMIT ?"
    args.append(max(0, int(limit)))
    try:
        rows = [dict(r) for r in k.db.execute(sql, tuple(args)).fetchall()]
    except Exception:                                       # noqa: BLE001
        return {"ok": False, "why": "no_experience", "rows": 0, "learned": 0}
    if world:
        k.db.execute(f"DELETE FROM {TABLE} WHERE world=?", (str(world),))
    else:
        k.db.execute(f"DELETE FROM {TABLE}")
    learned = sum(1 for r in rows if update(k, r))
    return {"ok": True, "rows": len(rows), "learned": learned}


def stats(k, world: str | None = None) -> dict:
    """表的规模/覆盖/置信分布（只读，确定性）。"""
    _ensure(k)
    where, args = "", ()
    if world:
        where, args = " WHERE world=?", (str(world),)
    row = k.db.execute(
        f"SELECT count(*) AS cells, coalesce(sum(n),0) AS transitions,"
        f" coalesce(sum(reward_n),0) AS reward_updates,"
        f" coalesce(avg(surprise_ema),0) AS surprise"
        f" FROM {TABLE}{where}", args).fetchone()
    states = k.db.execute(
        f"SELECT count(DISTINCT state_key) AS c FROM {TABLE}{where}",
        args).fetchone()["c"]
    acts = k.db.execute(
        f"SELECT count(DISTINCT action) AS c FROM {TABLE}{where}",
        args).fetchone()["c"]
    worlds = k.db.execute(
        f"SELECT count(DISTINCT world) AS c FROM {TABLE}{where}",
        args).fetchone()["c"]
    high = low = 0
    for r in k.db.execute(
            f"SELECT next_counts FROM {TABLE}{where}", args):
        try:
            counts = json.loads(r["next_counts"] or "{}")
        except (ValueError, TypeError):
            counts = {}
        if not isinstance(counts, dict) or not counts:
            low += 1
            continue
        counts = {str(x): int(v) for x, v in counts.items() if int(v or 0) > 0}
        n = sum(counts.values())
        kk = len(counts)
        denom = n + kk * ALPHA0 + EPSILON
        conf = max((c + ALPHA0) / denom for c in counts.values())
        if n < MIN_N or conf < CONF_MIN:
            low += 1
        else:
            high += 1
    return {
        "cells": int(row["cells"] or 0),
        "transitions": int(row["transitions"] or 0),
        "states": int(states or 0),
        "actions": int(acts or 0),
        "worlds": int(worlds or 0),
        "reward_updates": int(row["reward_updates"] or 0),
        "mean_surprise": round(float(row["surprise"] or 0.0), 4),
        "high_confidence_cells": high,
        "low_confidence_cells": low,
        "min_n": MIN_N,
        "confidence_min": CONF_MIN,
        "alpha0": ALPHA0,
        "epsilon": EPSILON,
        "table": TABLE,
    }


def dense(k, world: str | None = None, *, min_cells: int = 8,
          min_trusted: int = 8, min_trusted_ratio: float = 0.0) -> dict:
    """密转移世界判据（P2⑧）：这张表是否"够密"，值得做多步有界模拟。

    有界模拟（plan 深搜）只在转移表够密时划算：一个可信 cell 都没几个，或
    多数 cell 还没攒够样本（n<MIN_N 或 conf<CONF_MIN）时，深搜只是在稀疏
    经验上外推——不如浅一步 + bandit 诚实。

    判据的锚是**绝对可信 cell 数**（trusted），不是全局比例：探索会把每个
    世界填进海量"只去过一次"的 cell（生产实测 dungeon 5106 cell 仅 38 个
    可信），用全局 trusted_ratio 会把探索噪声误当成"这片世界不可靠"。真正
    决定能否深搜的是"有没有足够的可靠 (s,a) 转移当锚"，故默认按绝对数判。
    本判据只读、确定性、可审计，不猜：
      · cells        当前世界的 cell 数
      · trusted      达到 MIN_N/CONF_MIN 的 cell 数（能深搜的"硬地基"）
      · trusted_ratio trusted / cells（仅供参考，默认不参与判定）
      · surprise_p90  这些 (s,a) 惊讶 EMA 的 p90——plan 惊讶剪枝的默认真阈值
      · dense        cells ≥ min_cells 且 trusted ≥ min_trusted
                     （且 trusted_ratio ≥ min_trusted_ratio，默认 0）
    `world=None` → 全表统计（跨世界）。阈值可传，默认可信 cell ≥ 8。
    """
    _ensure(k)
    where, args = "", ()
    if world:
        where, args = " WHERE world=?", (str(world),)
    cells = int(k.db.execute(
        f"SELECT COUNT(*) AS c FROM {TABLE}{where}", args).fetchone()["c"])
    # 只有 n≥MIN_N 的 cell 才可能"可信"，先按样本量过滤，绝大多数
    # 低样本 cell 无需 json 解析（生产单世界可达 12 万 cell）。
    n_where = where + (" AND " if where else " WHERE ") + "n >= ?"
    rows = list(k.db.execute(
        f"SELECT next_counts, surprise_ema FROM {TABLE}{n_where}",
        args + (MIN_N,)))
    trusted = 0
    surprises: list[float] = []
    for r in rows:
        # 顺手把这批 (s,a) 的历史惊讶 EMA 收进来——它是"预测误差"的一个
        # 直接度量。plan 的惊讶剪枝默认阈值就取它的 p90（见下方
        # surprise_p90），使剪枝按**该世界真实误差分布**动，而不是拍一个
        # 固定 1.0（生产实测惊讶 EMA 顶端仅 ~1.05，固定 1.0 在密集世界
        # 永不触发=形同虚设）。
        try:
            _se = float(r["surprise_ema"] or 0.0)
        except (TypeError, ValueError):
            _se = 0.0
        if _se >= 0.0:
            surprises.append(_se)
        try:
            counts = json.loads(r["next_counts"] or "{}")
        except (ValueError, TypeError):
            counts = {}
        if not isinstance(counts, dict) or not counts:
            continue
        counts = {str(x): int(v) for x, v in counts.items() if int(v or 0) > 0}
        if not counts:
            continue
        n = sum(counts.values())
        kk = len(counts)
        denom = n + kk * ALPHA0 + EPSILON
        conf = max((c + ALPHA0) / denom for c in counts.values())
        if n >= MIN_N and conf >= CONF_MIN:
            trusted += 1
    surprises.sort()
    if surprises:
        _idx = min(len(surprises) - 1, int(round(0.9 * (len(surprises) - 1))))
        surprise_p90 = round(surprises[_idx], 4)
    else:
        surprise_p90 = 0.0
    ratio = round(trusted / cells, 4) if cells else 0.0
    is_dense = (cells >= int(min_cells) and trusted >= int(min_trusted)
                and ratio >= float(min_trusted_ratio))
    return {"world": str(world or ""), "cells": cells, "trusted": trusted,
            "trusted_ratio": ratio, "min_cells": int(min_cells),
            "min_trusted": int(min_trusted),
            "min_trusted_ratio": float(min_trusted_ratio),
            "surprise_p90": surprise_p90,
            "dense": bool(is_dense),
            "why": ("转移表够密，值得多步模拟" if is_dense else
                    "转移表稀疏，深搜只会外推——浅一步更诚实")}


def verify(k, *, sample: int = 300) -> dict:
    """抽查：最近若干条经历，是否都能在表里找到对应的 (s,a)→s'。

    只读校验，不重建、不清表。`unmatched` 是「账本里有、投影里没有」的
    条数——它是写路径断了的信号，不是历史缺口的证明（老经历可能早于表）。
    夜班只记录比率，不据此自动修表（重建是显式动作）。
    """
    _ensure(k)
    try:
        rows = [dict(r) for r in k.db.execute(
            "SELECT * FROM experience WHERE next_state IS NOT NULL "
            "AND next_state != '' ORDER BY rowid DESC LIMIT ?",
            (max(1, int(sample)),))]
    except Exception:                                       # noqa: BLE001
        return {"ok": False, "checked": 0, "unmatched_n": 0,
                "why": "no_experience", "table": TABLE}
    checked, unmatched = 0, []
    for exp in rows:
        action = _action_of(exp)
        s2 = _next_of(exp)
        if not action or not s2:
            continue
        state = _state_of(k, exp)
        world = _world_of(k, exp)
        checked += 1
        row = _row(k, state, action, world)
        if row is None:
            unmatched.append({"world": world, "action": action,
                              "why": "cell_absent"})
            continue
        try:
            counts = json.loads(row["next_counts"] or "{}")
        except (ValueError, TypeError):
            counts = {}
        if not isinstance(counts, dict) or s2 not in counts:
            unmatched.append({"world": world, "action": action,
                              "why": "next_absent"})
    return {"ok": not unmatched, "checked": checked,
            "unmatched_n": len(unmatched), "unmatched": unmatched[:5],
            "sample": max(1, int(sample)), "table": TABLE}
