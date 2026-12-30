"""遗迹探索世界（2026-11-27）—— 他的第三个世界：一个他真正能"玩"的游戏。

为什么自己写游戏：红警的 fork 引擎开局非确定（今天三次失败），
而大脑要"现在就能玩"。这个游戏用 stdlib 实现：
  · 物理 = 世界层的一部分（像 farm 的天气、trading 的行情一样）
  · 他能做的 = affordances（由地图事实枚举）
  · 学习 = 每拍决算（金币/受伤/出口）→ tdlearn
  · 没有预设打法——探索由他的选择机制（情绪×Q）驱动

地图：12×8，墙围边，两间房：出生房（金币×2）、怪物房（怪物+出口）。
规矩：金币捡了得钱；怪物在相邻格会咬人；踩到出口传送门 = 完成一局（新地图重来）。
死亡 = hp≤0，也重来（记死一次）。

存储：kv dungeon.state（地图/单位）、dungeon.q（他的手感）、journal 留痕。
"""
from __future__ import annotations

import json
import math
import random
import zlib

from ..search import astar
from ..util import now

try:                                  # 作为 core.* 导入（正常运行）
    from core.world.action import declare, lookup
except ImportError:                   # 测试里 core/ 直接在 sys.path 上，顶层包是 mk
    from world.action import declare, lookup

# 动作语义：W 的语义通路只吃 (效果, 选择器)，不吃动作 id。
#   move:*  = 让 agent 平移（训练集里 translate 全部配 agent）
#   pick    = 把脚下那格的金币移除
#   attack  = 改写同格目标的属性（怪物 hp）
#   rest    = 真·空动作；exit 只改 reward/done，不动实体，都用默认 none/none。
declare("dungeon", "move", "translate", "agent")
declare("dungeon", "pick", "remove", "coord")
declare("dungeon", "attack", "toggle", "coord")

_DIR_ARG = {"n": 0, "e": 1, "s": 2, "w": 3}     # 与 core.world.schema.DIRS 同序


def semantics(aid: str):
    """dungeon 动作 id → ActionSem。

    move:n/e/s/w 的方向是字母，lookup 只解析数字，会把方向全压成 arg=0；
    这里补成 DIRS 下标，否则 W 分不清四个方向。
    """
    from dataclasses import replace

    sem = lookup("dungeon", aid)
    part = str(aid).split(":")
    if sem.effect == "translate" and len(part) > 1:
        return replace(sem, arg1=float(_DIR_ARG.get(part[1].lower(), 0)))
    return sem


CURRENCY = "金"
ACTIVITIES = ("explore", "fight", "loot", "rest")

TOPICS = {
    "condition": {"label": "遗迹状况",
                  "marks": ("遗迹", "地牢", "状况", "怪物", "怎么打")},
    "resource": {"label": "收获",
                 "marks": ("金币", "收获", "金子", "还剩多少", "血")},
    "activity": {"label": "探索",
                 "marks": ("探索", "玩游戏", "冒险", "打怪")},
}

FEEL = {"gain": 1.0, "cost": -1.0, "flat": 0.0, "dead": -2.0}

STATE_KEY = "dungeon.state"
Q_KEY = "dungeon.q"
PENDING_KEY = "dungeon.pending"
NOTES_KEY = "dungeon.notes"
N_KEY = "dungeon.n"
ON_KEY = "dungeon.on"
AUTONOMY_KEY = "dungeon.autonomy"
NOTES_LIMIT = 4000

# 跨地图 Q 隔离（2026-11-28 引入，2026-11-29 转正为无条件）。
# 线上实测：状态键只含局部墙形（w:0010），换图后旧图的 Q 仍能命中新图的
# 同名键，把新图的塑形梯度压死（他会在两张不同的图之间"记得"同一条路）。
MAPKEY_KEEP_KEY = "dungeon.mapkey.keep"   # 保留最近 N 张图的 Q（默认 8）
MAPS_KEY = "dungeon.mapkey.maps"          # {指纹: 最近登记序号}，仅供淘汰

# 卡住检测参数（2026-11-29 起无条件生效）。
STUCK_WINDOW = 8         # 检测窗口：看最近 8 步的落点
STUCK_BOOST_STEPS = 10   # 触发后探索加成持续的步数
STUCK_REFRACTORY = 20    # 不应期：触发后 20 步内不再触发（防刷屏）
STUCK_BONUS = 0.5        # 加成幅度：按目标格访问次数衰减（不写死方向）
# 每局步数上限（M0.1）：没有上限时局永不终止，game_result 不产生、wins 恒 0。
MAX_STEPS = 200

# no-op 口径（2026-12-05）：塑形是"离目标更近"的奖励，原地不动没有位移，
# 旧口径却照样给 `0.1·(d − 0.9d) = 0.01·d` 的正信号（只扣 0.01）——
# 歇息的读数 ≈0.52–0.58 压过所有还没试过的移动（中性 0.5），A 通路实测
# 歇息率 3.6%→32.9%、stuck 0→0.137（预注册 C4 FAIL）。
# 修法：no-op 不吃位移塑形，改付"一步进度"的机会成本（0.09 = 塑形里走一步
# 的量级）→ 信号显式为负，读数 ≈0.41，压不过任何有位移的动作。
# 与 `mind.trans.sim` 一起转正（预注册 A/B 四条全过的那一版夹具就带它）；
# kv 显式写 `0`（或负数）仍逐位回到旧口径。
NOOP_COST_KEY = "dungeon.noop.cost"
NOOP_COST_DEFAULT = 0.09

W, H = 12, 8
_ACT_LABELS = {"explore": "探索", "fight": "战斗", "loot": "拾取", "rest": "歇息"}
_PARAM_LABELS = {"dir": "方向"}
_PARAM_UNITS = {"dir": ""}

# 2026-11-28 修（报告 §3.1 B6）：原值 dungeon_beat 从未被写过，
# 导致 postmortem/归因长期失效。真正的决策行是 dungeon_act（攒批后
# 展开为 dungeon_steps.steps）。
DECISION_OPS = ("dungeon_act",)


# ── 地图生成（每局重掷；物理规则的一部分，不是策略）──────────
def _gen_map(seed: int | None = None) -> dict:
    rng = random.Random(seed)
    walls = {(0, y) for y in range(H)} | {(W-1, y) for y in range(H)} \
        | {(x, 0) for x in range(W)} | {(x, H-1) for x in range(W)}
    # 中间一堵墙带两个门
    gx = W // 2
    doors = {rng.choice([2, 3]), rng.choice([5, 6])}
    for y in range(1, H-1):
        if y not in doors:
            walls.add((gx, y))
    # 出生房（左）：金币×2；怪物房（右）：怪物+出口
    open_l = [(x, y) for x in range(1, gx) for y in range(1, H-1)
              if (x, y) not in walls]
    open_r = [(x, y) for x in range(gx+1, W-1) for y in range(1, H-1)
              if (x, y) not in walls]
    rng.shuffle(open_l)
    rng.shuffle(open_r)
    golds = open_l[:2]
    monster = open_r[0]
    portal = open_r[-1]
    player = open_l[2] if len(open_l) > 2 else open_l[-1]
    return {"walls": sorted(walls), "golds": [list(g) for g in golds],
            "monster": list(monster), "portal": list(portal),
            "player": list(player), "seed": seed}


def _difficulty_mul(k, stage: int, rnd: int) -> float:
    """关卡难度乘数：stage 每关 +15%、每轮 +50%、自适应等级 +30%。
    18 关打完循环回 1 但轮次+1——"无限的套娃会变难"。"""
    from ..adaptive import state as _adstate
    _lvl = _adstate(k, "dungeon")["level"]
    return (1.0 + 0.3 * (_lvl - 1)) * (1.0 + 0.15 * (stage - 1)) \
        * (1.0 + 0.5 * (rnd - 1))


def _portal_reachable(st: dict) -> bool:
    """BFS：当前格能否走到传送门。

    墙是静态的，所以一局内结果不变；不可达就是地图生成错误，
    必须立即判负并刷新，而不是让他卡到步数上限。
    """
    from collections import deque

    walls = {tuple(w) for w in st["map"]["walls"]}
    start = tuple(st["map"]["player"])
    goal = tuple(st["map"]["portal"])
    if start == goal:
        return True
    q, seen = deque([start]), {start}
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nxt = (x + dx, y + dy)
            if nxt == goal:
                return True
            if not (0 <= nxt[0] < W and 0 <= nxt[1] < H):
                continue
            if nxt in walls or nxt in seen:
                continue
            seen.add(nxt)
            q.append(nxt)
    return False


def _new_state(k, seed: int | None = None) -> dict:
    import time as _t
    # 可复现（B1）：harness 设 dungeon.seed 后，每局由 base+局号派生，
    # 不再用墙钟（否则同种子两次跑出两张图）。
    if seed is None:
        base = k.kv_get("dungeon.seed")
        if base not in (None, ""):
            try:
                n = int(k.kv_get("dungeon.seed_n") or 0)
                seed = int(base) + n
                k.kv_set("dungeon.seed_n", str(n + 1))
            except (TypeError, ValueError):
                seed = None
    if seed is None:
        seed = int(_t.time() * 1000) % 100000000
    # 新地图 = 新的探索账（2026-11-27）：计数如果跨图沿用，旧图走过的状态
    # 会把新图的探索 bonus 压低——他就不再探索，seed 1 卡死就是这样来的。
    try:
        k.kv_set(N_KEY, "{}")
    except Exception:
        pass
    m = _gen_map(seed)
    # 自适应难度（adaptive.py，2026-11-29）：怪物强度随他的连胜递增——
    # "无限的套娃会变难"；连败自动降回（挫败保护）。难度值由引擎给，
    # 游戏自己解释含义（这里=血量/伤害乘数）。
    from ..adaptive import state as _adstate
    _lvl = _adstate(k, "dungeon")["level"]
    _mul = _difficulty_mul(k, 1, 1)
    st = {"hp": 100, "gold": 0, "kills": 0, "mhp": int(30 * _mul), "runs": 0,
          "mlvl": _lvl, "stage": 1, "round": 1,
          "map": m, "tick": 0, "at": now(), "last": "explore"}
    # 跨地图 Q 隔离（2026-11-29 转正，无条件）：新图登记指纹并淘汰最久
    # 未见的旧图键。旧图 Q 压新图塑形梯度的根因就在这里。
    _mapkey_touch(k, st)
    return st


BATCH_STEPS_KEY = "dungeon.batch_steps"       # 每 N 步落一次库（默认 20）
BATCH_SECONDS_KEY = "dungeon.batch_seconds"   # 或每 N 秒落一次（默认 5）


def _buf(k) -> dict:
    """这一步之前还没落库的东西（2026-11-27）。

    为什么要有它：他的节奏由**他的判断**决定（0.4–8 秒一步），不是外部
    定时器。若每步都各写三条 sqlite（state/q/journal），秒级手速会让
    2 核机器把时间全花在 BEGIN IMMEDIATE 上，库也会一天涨几十万行。
    所以：动作先在内存里累积，攒够 N 步或 N 秒，用一个事务落一次库。
    代价是进程被 kill 时最多丢 N 步——所以一局结束（dungeon_run）强制落。
    """
    b = getattr(k, "_dg_buf", None)
    if b is None:
        import time as _t
        b = {"st": None, "q": None, "acts": [], "choice": None,
             "t0": _t.monotonic(), "flushes": 0, "dropped": 0}
        setattr(k, "_dg_buf", b)
    return b


def _cfg_num(k, key, default, cast=float):
    try:
        return cast(float(k.kv_get(key) or default))
    except (TypeError, ValueError):
        return default


def _drop_buffer(k) -> None:
    """丢掉内存缓冲，下一次读取回到 kv（世界切换/测试清库时用）。"""
    try:
        delattr(k, "_dg_buf")
    except AttributeError:
        pass


def _load(k) -> dict | None:
    b = _buf(k)
    if b["st"] is not None:
        return b["st"]
    try:
        d = json.loads(k.kv_get(STATE_KEY) or "null")
        return d if d and d.get("map") else None
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    _buf(k)["st"] = st
    _maybe_flush(k)


def _journal(k, op: str, after: dict) -> None:
    try:
        _buf(k)["acts"].append((op, after))
        if op == "dungeon_run":
            _flush(k)          # 一局结束：立刻落库，绝不让它留在内存里
        else:
            _maybe_flush(k)
    except Exception:
        pass


def _maybe_flush(k, force: bool = False) -> int:
    b = _buf(k)
    n = len(b["acts"])
    if force or n >= 2 * max(1, int(_cfg_num(k, BATCH_STEPS_KEY, 20))):
        return _flush(k)
    import time as _t
    if n and (_t.monotonic() - b["t0"]) >= _cfg_num(k, BATCH_SECONDS_KEY, 5.0):
        return _flush(k)
    return 0


def _flush(k, force: bool = True) -> int:
    """把内存里的 state / Q / 动作落成一次写入。

    动作写成**一条** dungeon_steps，里面带逐步明细（op/aid/state/reward/
    shape/task/next_max）——行数从每步 2 行降到每批 1 行，但每一步仍可反查：
    events() 会把它展开成和老格式一样的事件流。哈希链照旧接。
    """
    b = _buf(k)
    # 第 3 步：世界预测账本与状态同批落库（空缓冲时零写入）。
    try:
        from .. import shadow as _shadow
        _shadow.flush_world(k)
    except Exception:
        pass
    if b["st"] is None and b["q"] is None and not b["acts"] and b["choice"] is None:
        return 0
    wrote = 0
    try:
        if b["st"] is not None:
            k.kv_set(STATE_KEY, json.dumps(b["st"], ensure_ascii=False))
        if b["q"] is not None:
            k.kv_set(Q_KEY, json.dumps(b["q"], ensure_ascii=False))
        if b["choice"] is not None:
            k.kv_set("dungeon.last_choice",
                     json.dumps(b["choice"], ensure_ascii=False))
        acts = b["acts"]
        if acts:
            steps = []
            for op, d in acts:
                e = {"op": op}
                e.update(d or {})
                steps.append(e)
            row = {"n": len(steps), "steps": steps,
                   "from": (steps[0].get("at") or "")[:19], "to": now()}
            wrote = k.journal_batch([{"op": "dungeon_steps", "tbl": "kv",
                                      "after": row}])
        b["acts"] = []
        b["choice"] = None
        b["t0"] = __import__("time").monotonic()
        b["flushes"] += 1
        b["dropped"] = 0
    except Exception:
        pass
    return wrote


def flush(k) -> int:
    """把内存里还没落库的动作与状态立刻写下去（进程退出前 / 面板刷新 / 测试）。"""
    return _flush(k)


def _set_choice(k, obj: dict) -> None:
    """「他刚才在想什么」也进缓冲：每步都写一条 kv 会让 WAL 白涨。"""
    _buf(k)["choice"] = obj
    _maybe_flush(k)


def _q(k) -> dict:
    b = _buf(k)
    if b["q"] is None:
        try:
            b["q"] = json.loads(k.kv_get(Q_KEY) or "{}")
        except Exception:
            b["q"] = {}
    return b["q"]


def _save_q(k, q: dict) -> None:
    _buf(k)["q"] = q
    _maybe_flush(k)


def _vkey(v) -> str:
    return str(v)


def _map_fp(st: dict) -> str:
    """本局地图指纹（8 位十六进制）。

    只看一局内不变的几何：墙形 + 传送门 + 怪物位置。金币会中途被捡走，
    不能入指纹（否则同一局中途键会变）；种子也不可靠（dungeon.seed 未设
    时来自墙钟）。
    """
    m = st["map"]
    raw = json.dumps([m["walls"], m["portal"], m["monster"]],
                     separators=(",", ":"))
    return f"{zlib.crc32(raw.encode('utf-8')) & 0xFFFFFFFF:08x}"


def _mapkey_touch(k, st: dict) -> None:
    """登记本局地图；超过保留数按「最久未见」淘汰旧图的 Q 键。

    为什么需要淘汰：每局都是新图，一个指纹约几十到几百个 Q 键；不淘汰的
    话 dungeon.q 会随局数无界增长（线上已有 208 个旧格式死键）。只删带
    `k:<指纹>|` 前缀的键——旧格式键与非本功能数据一概不碰。
    """
    try:
        fp = _map_fp(st)
        try:
            reg = json.loads(k.kv_get(MAPS_KEY) or "{}")
        except Exception:
            reg = {}
        if not isinstance(reg, dict):
            reg = {}
        reg[fp] = int(reg.get(fp) or 0) + 1
        keep = max(2, min(64, int(k.kv_get(MAPKEY_KEEP_KEY) or 8)))
        if len(reg) > keep:
            drop = sorted(reg, key=lambda x: int(reg[x] or 0))[: len(reg) - keep]
            q = _q(k)
            for old in drop:
                pre = f"k:{old}|"
                for key in [x for x in q if x.startswith(pre)]:
                    q.pop(key, None)
                reg.pop(old, None)
            _save_q(k, q)
            k._journal("dungeon_mapkey_evict", "kv", None,
                       after={"dropped": drop, "keep": keep})
        k.kv_set(MAPS_KEY, json.dumps(reg, ensure_ascii=False))
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("organ_error", "kv", None,
                       after={"organ": "dungeon.mapkey",
                              "err": f"{type(e).__name__}: {e}"[:120]})
        except Exception:
            pass


def _cand_value(k, s_key: str, action: str) -> float:
    """表格 Q 没有该 (s,a) 时的候选值（残差补位）。出错退回乐观初值并留痕。"""
    try:
        from .. import candidate as _cand
        return _cand.get(k).value(s_key, action)
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("organ_error", "kv", None,
                       after={"organ": "dungeon.candidate",
                              "err": f"{type(e).__name__}: {e}"[:120]})
        except Exception:
            pass
        from .. import tdlearn as _tdl
        return _tdl.OPTIMISTIC_INIT


def _cand_feed(k, s_before: str, aid: str, reward: float,
               next_max, done: bool) -> None:
    """决算处把这一手喂给候选场：计数模型 observe + 线性 TD；定期求解并落盘。

    目标与表格 Q 用的是同一个 target（r + γ·next_max），不另造口径。
    """
    try:
        from .. import candidate as _cand
        f = _cand.get(k)
        f.observe(s_before, aid, _state_key(_load(k), k=k), reward, terminal=done)
        target = reward + (_cand.GAMMA * float(next_max) if next_max is not None else 0.0)
        f.td(s_before, aid, target)
        if f.n % _cand.SOLVE_EVERY == 0:
            f.solve()
            _cand.save(k, f)
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("organ_error", "kv", None,
                       after={"organ": "dungeon.candidate",
                              "err": f"{type(e).__name__}: {e}"[:120]})
        except Exception:
            pass


def _state_key(st: dict, adj_monster: bool | None = None, k=None) -> str:
    """动作前状态键（B2，2026-11-27）。

    旧键只有血/金/相邻，60 个格子塌成 18 个键——最优动作不是键的函数，
    bootstrap 与塑形都学不到路径。新键加入：剩余金币阶段、到目标的方位、
    四邻墙掩码、怪物相邻。位置本身不入键（用相对方位分桶，控制键数）。

    2026-11-28 引入、2026-11-29 转正为无条件（原 dungeon.mapkey 开关已删）：
    键恒带 `k:<地图指纹>|` 前缀，换图即换键空间——旧图的 Q 不再命中新图
    （`core` 段即引入前的旧键格式，供对照）。
    """
    px, py = st["map"]["player"]
    golds = [tuple(g) for g in st["map"]["golds"]]
    phase = min(2, len(golds))
    if golds:
        tgt = min(golds, key=lambda g: abs(g[0] - px) + abs(g[1] - py))
    else:
        tgt = tuple(st["map"]["portal"])
    dx = 0 if abs(tgt[0] - px) <= 1 else (1 if tgt[0] > px else -1)
    dy = 0 if abs(tgt[1] - py) <= 1 else (1 if tgt[1] > py else -1)
    walls = {tuple(w) for w in st["map"]["walls"]}
    mask = "".join("1" if (px + a, py + b) in walls else "0"
                   for a, b in ((0, -1), (0, 1), (1, 0), (-1, 0)))
    mx, my = st["map"]["monster"]
    adj = (abs(px - mx) + abs(py - my) == 1) if adj_monster is None else bool(adj_monster)
    core = f"g:{phase}|d:{dx}{dy}|w:{mask}|m:{1 if adj else 0}"
    if k is not None:
        return f"k:{_map_fp(st)}|{core}"
    return core


def _target(st: dict) -> tuple[int, int]:
    """当前目标：先金币，捡光后传送门（塑形按目标切换）。"""
    golds = [tuple(g) for g in st["map"]["golds"]]
    if golds:
        px, py = st["map"]["player"]
        return min(golds, key=lambda g: abs(g[0] - px) + abs(g[1] - py))
    return tuple(st["map"]["portal"])


def sim_key(st: dict) -> str:
    """A 通路的结构化局面键（2026-12-05）：给 `wm_transition` 的相似度读侧用。

    与 `_state_key` 的区别只有一处：**不带地图指纹**。指纹是 Q 表的跨图隔离
    手段（换图即换键空间），而 A 通路要的就是跨图迁移 —— 同一局部处境
    （剩几枚金 / 目标方位 / 四邻墙形 / 怪物是否相邻）在哪张图上后果都一样。
    字段含义逐字沿用 `_state_key`：`g:` 剩余金币阶段、`d:` 目标方位、
    `w:` 四邻墙掩码、`m:` 怪物相邻。位置本身不入键（控制键数）。
    """
    return _state_key(st)


def _visible_dist(st: dict, tgt: tuple[int, int]) -> int:
    """视野内 BFS + 视野外直线估计（D8）。

    只在 8 步以内、不穿墙地搜；搜不到就退回曼哈顿——人也是"看见的准，
    墙后靠猜"，不是开全图。
    """
    from collections import deque
    px, py = st["map"]["player"]
    walls = {tuple(w) for w in st["map"]["walls"]}
    seen = {(px, py): 0}
    dq = deque([(px, py)])
    while dq:
        x, y = dq.popleft()
        d = seen[(x, y)]
        if (x, y) == tgt:
            return d
        if d >= 8:
            continue
        for ax, ay in ((0, -1), (0, 1), (1, 0), (-1, 0)):
            n = (x + ax, y + ay)
            if n in walls or n in seen:
                continue
            seen[n] = d + 1
            dq.append(n)
    return abs(tgt[0] - px) + abs(tgt[1] - py)


def _counts(k) -> dict:
    try:
        return json.loads(k.kv_get(N_KEY) or "{}")
    except Exception:
        return {}


def _bump_count(k, s_key: str, act: str) -> int:
    c = _counts(k)
    key = f"{s_key}->{act}"
    c[key] = int(c.get(key) or 0) + 1
    try:
        k.kv_set(N_KEY, json.dumps(c, ensure_ascii=False))
    except Exception:
        pass
    return c[key]


def _bonus(k, s_key: str, act: str, beta: float = 0.3) -> float:
    n = int(_counts(k).get(f"{s_key}->{act}") or 0)
    return beta / (1.0 + n) ** 0.5


# ── 行为层卡住检测（修法三；2026-11-29 起无条件）──
def _stuck_eps() -> float:
    """决策模型假设的探索率 ε（ope 的统一假设）。账本事实陈述用。"""
    try:
        from .. import ope as _ope
        return float(_ope.EPS)
    except Exception:
        return 0.10


def _stuck_track(k, st: dict) -> None:
    """每步记账：落点历史（只留窗口）+ 每格访问数，然后检测震荡。

    为什么不修 Q 数学：线上症状是 move:w ↔ move:e 永动（5288 步任务奖励
    全 0），根因是旧图的 Q（状态键只含局部墙形）+ 计数探索 bonus 在平手
    间交替——那是 E1 的活。这里只在行为层记「他是不是在原地打转」，
    检测到就抬一把探索加成，把选择从平手里推出去。
    访问账放 state 里（不是独立 kv）：新局 _new_state 重建状态，旧账
    自然清零，不用额外清理。
    """
    hist = st.setdefault("visit_hist", [])
    pos = list(st["map"]["player"])
    hist.append(pos)
    del hist[:-STUCK_WINDOW]
    visits = st.setdefault("visits", {})
    key = f"{pos[0]},{pos[1]}"
    visits[key] = int(visits.get(key) or 0) + 1
    _stuck_detect(k, st)


def _stuck_detect(k, st: dict) -> None:
    """最近 8 步全部落在恰好两格之间往返 → 记一次账 + 抬探索加成。

    为什么是「恰好两格」：往返至少要两个落点；窗口里出现第三格说明他
    在走新地方，不算卡。全程没动（一格）是另一种病理（歇息成瘾），
    不归这里管。不应期按 tick 计（20 步），防每步都触发刷屏。
    """
    tick = int(st.get("tick") or 0)
    if tick - int(st.get("stuck_last") or -10 ** 9) < STUCK_REFRACTORY:
        return
    hist = st.get("visit_hist") or []
    if len(hist) < STUCK_WINDOW:
        return
    cells = {tuple(p) for p in hist[-STUCK_WINDOW:]}
    if len(cells) != 2:
        return
    a, b = sorted(cells)
    st["stuck_last"] = tick
    st["stuck_boost_until"] = tick + STUCK_BOOST_STEPS
    visits = st.get("visits") or {}
    _dir = {(1, 0): "e", (-1, 0): "w", (0, 1): "s", (0, -1): "n"}
    aid_a = _dir.get((b[0] - a[0], b[1] - a[1]))
    aid_b = _dir.get((a[0] - b[0], a[1] - b[1]))
    s_key = _state_key(st, k=k)
    after = {
        "tick": tick,
        "cells": [list(a), list(b)],
        "visits": {f"{a[0]},{a[1]}": int(visits.get(f"{a[0]},{a[1]}") or 0),
                   f"{b[0]},{b[1]}": int(visits.get(f"{b[0]},{b[1]}") or 0)},
        "eps": _stuck_eps(),
        "bonus": {f"move:{d}": round(_bonus(k, s_key, f"move:{d}"), 4)
                  for d in (aid_a, aid_b) if d},
        "boost": STUCK_BONUS,
        "boost_until": st["stuck_boost_until"],
        "window": STUCK_WINDOW,
    }
    try:
        k._journal("dungeon_stuck", "kv", None, after=after)
    except Exception:
        pass


def _stuck_boost(k, st: dict, aff: dict) -> float:
    """卡住触发后的临时探索加成：按目标格访问次数衰减。

    为什么不写死方向：指定「往东」是内容违规；按访问计数抬 bonus 是
    算法——没走/少走的格子自动得分高，来回踩的两格（访问多）自动没分。
    加在 choice 打分前的 raw score 上，tanh 之后约 ±0.24 的 base 差，
    足够压过平手。
    """
    until = int(st.get("stuck_boost_until") or 0)
    if not until or int(st.get("tick") or 0) > until:
        return 0.0
    aid = str(aff.get("id") or "")
    if not aid.startswith("move:"):
        return 0.0
    d = aid.split(":", 1)[1]
    dd = {"n": (0, -1), "s": (0, 1), "e": (1, 0), "w": (-1, 0)}.get(d)
    if not dd:
        return 0.0
    px, py = st["map"]["player"]
    visits = st.get("visits") or {}
    n = int(visits.get(f"{px + dd[0]},{py + dd[1]}") or 0)
    return STUCK_BONUS / (1.0 + n)


# ── 常量（契约必需）────────────────────────────────────────
def status(k) -> dict:
    st = _load(k)
    if not st:
        return {"currency": CURRENCY, "balance": 0.0, "equity": 0.0,
                "daily_cost": 0.0, "activities": list(ACTIVITIES),
                "holding": 0}
    return {"currency": CURRENCY, "balance": float(st["gold"]),
            "equity": float(st["gold"]), "daily_cost": 0.0,
            "activities": list(ACTIVITIES), "holding": st["hp"],
            "hp": st["hp"], "gold": st["gold"], "kills": st["kills"],
            "runs": st["runs"], "tick": st["tick"]}


def read(k, topic: str):
    st = _load(k)
    if not st:
        return None
    if topic == "condition":
        alive = st["mhp"] > 0
        return {"value": f"血 {st['hp']}/100 · 怪物{'在' if alive else '已清除'}",
                "level": min(1.0, st["hp"] / 100.0), "range": "",
                "holding": st["hp"]}
    if topic == "resource":
        return {"amount": st["gold"], "worth": float(st["gold"]),
                "buffer_days": None}
    if topic == "activity":
        return {"holding": st["gold"], "amount": float(st["hp"]),
                "unit": CURRENCY}
    return None


def count(k, days: int = 1) -> dict:
    st = _load(k)
    if not st:
        return {}
    n = st.get("runs", 0)
    if not n:
        return {}
    return {"rounds": int(n), "wins": int(st.get("kills", 0)),
            "net": float(st["gold"]), "unit": CURRENCY}


trade_count = count


def current_activity(k):
    st = _load(k)
    act = "explore" if st else "rest"
    return {"activity": act, "label": _ACT_LABELS[act],
            "at": st["at"] if st else "", "detail": f"tick {st['tick']}" if st else ""}


def event_text(op: str, d: dict) -> str:
    if op == "dungeon_act":
        return f"在遗迹里：{d.get('aid', '')} → {d.get('result', '')}。"
    if op == "dungeon_reward":
        return f"这一手「{d.get('aid', '')}」的决算：{d.get('reward', 0):+.2f}。"
    if op == "dungeon_run":
        return d.get("text", "一局结束了。")
    return "遗迹里发生了一件事。"


def _feel(delta: float, why: str) -> dict:
    kind = "gain" if delta > 0 else ("cost" if delta < 0 else "flat")
    return {"dv": round(FEEL[kind] * min(1.0, abs(delta)), 3),
            "da": 0.0, "why": why}


def events(k, since_id: int = 0, limit: int = 50) -> list[dict]:
    out = []
    try:
        rows = k.db.execute(
            "SELECT id, at, op, after FROM journal WHERE op IN "
            "('dungeon_act','dungeon_reward','dungeon_run','dungeon_steps') "
            "AND id > ? ORDER BY id ASC LIMIT ?", (int(since_id), int(limit))).fetchall()
    except Exception:
        return []
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except Exception:
            d = {}
        # 攒批以后，一批动作用一条 dungeon_steps 存（2026-11-27）：
        # 里面带逐步明细，这里展开成和老格式一样的事件流——消费者无感。
        if r["op"] == "dungeon_steps":
            items = [(s.get("op") or "dungeon_act", s, r["at"])
                     for s in (d.get("steps") or [])]
        else:
            items = [(r["op"], d, r["at"])]
        for op, dd, at in items:
            out.append(_event_row(int(r["id"]), op, dd, at))
    return out


def _event_row(rid: int, op: str, d: dict, at: str) -> dict:
    # 情绪只吃**任务奖励**：塑形（shape）是学习信号，不是世界发生的事。
    # 旧行没有 task 字段时退回 reward/delta（兼容）。
    if "task" in d:
        delta = float(d.get("task") or 0.0)
    else:
        delta = float(d.get("reward") or d.get("delta") or 0.0)
    return {"id": rid,
            "kind": "gain" if delta > 0 else
                    ("cost" if delta < 0 else "flat"),
            "at": at, "text": event_text(op, d),
            "data": d, "delta": round(delta, 3),
            "feel": _feel(delta, "世界的记分")}


def event_feel(k, event_id: int):
    for r in events(k, max(0, int(event_id) - 1), 3):
        if r["id"] == int(event_id):
            return {"id": r["id"], "kind": r["kind"], "at": r["at"],
                    "delta": r["delta"], "feel": r["feel"]}
    return None


def event_params(d: dict) -> dict:
    """决策参数留痕。2026-11-28：补 state/act——postmortem 的解剖以
    「当时什么状态、做了什么」为锚，只给 dir 等于无法归因（报告 B6 的一半）。
    """
    out = {"dir": _vkey(d.get("dir") or d.get("aid") or "")}
    if d.get("state"):
        out["state"] = str(d["state"])
    act = d.get("aid") or d.get("act")
    if act:
        out["act"] = str(act)
    return out


def event_result(d: dict):
    return d.get("result")


def activity_events(k, limit: int = 300) -> list[dict]:
    """已经发生的动作（契约）。2026-11-28 修：攒批后动作在 dungeon_steps
    里，旧实现只读 dungeon_act → 对新数据恒空（attribution/discovery/
    episode 拿到零证据）。改走 events() 展开，只取动作行（带 delta 的）。
    """
    out = []
    try:
        evs = events(k, 0, max(20, int(limit) * 3))
    except Exception:
        return []
    for e in evs:
        d = e.get("data") or {}
        if "delta" not in d:          # dungeon_reward 行不算一次动作
            continue
        out.append({"id": int(e.get("id") or 0), "at": e.get("at"),
                    "activity": str(d.get("aid") or ""),
                    "delta": float(d.get("task")
                                   if d.get("task") is not None else
                                   (d.get("delta") or 0.0))})
    return out[-int(limit):]


# ── move 四量：按方向由当前局面算出（2026-12-05）──────────────
# 旧实现四个方向上报同一组常数（exposure 0.1 / latency 0 / info_gain 0.2），
# EFE 打分因此对方向零区分（2000 拍 A/B 判 EFE_REDUNDANT）。现在只用世界
# 自己的状态（访问账 + 地图事实）算，值域仍是 0..1：
#   exposure  = 1/(1+近期尝试次数+0.25·总访问数)  —— 走过的格子暴露低
#   latency   = 距上次访问该格的步数 / STUCK_WINDOW —— 越久越接近 1
#   info_gain = 未探索高/已探索低 + 未拾取物品 + 目标格周围未知格占比
# reversible 恒 1.0（move 可撤回）；非 move 动作的四量不动。
_LAT_NORM = float(STUCK_WINDOW)
_IG_KNOWN = 0.2
_IG_UNKNOWN = 0.5
_IG_ITEM = 0.15
_IG_FRONTIER = 0.2


def _cell_memory(st: dict, cell: tuple) -> tuple[int, int, int]:
    """(总访问数, 近期窗口内次数, 距上次访问步数)；从未访问 = -1。"""
    visits = st.get("visits") or {}
    try:
        total = int(visits.get(f"{cell[0]},{cell[1]}") or 0)
    except (TypeError, ValueError):
        total = 0
    hist = []
    for p in (st.get("visit_hist") or []):
        try:
            hist.append((int(p[0]), int(p[1])))
        except (TypeError, ValueError, IndexError):
            continue
    recent = sum(1 for p in hist if p == cell)
    since = -1
    for i in range(len(hist) - 1, -1, -1):
        if hist[i] == cell:
            since = len(hist) - 1 - i
            break
    if since < 0 and total > 0:
        since = len(hist)          # 走过但已滑出近期窗口
    return total, recent, since


def _move_quants(st: dict, tgt: tuple, *, seen: set, walls: set,
                 golds: set) -> tuple[float, float, float]:
    """一个方向目标格的 (exposure, latency, info_gain)，全部 0..1。"""
    total, recent, since = _cell_memory(st, tgt)
    exposure = 1.0 / (1.0 + recent + 0.25 * min(total, 8))
    latency = 1.0 if since < 0 else min(1.0, since / _LAT_NORM)
    unknown = 0
    for dx, dy in _DIR4:
        n = (tgt[0] + dx, tgt[1] + dy)
        if (0 <= n[0] < W and 0 <= n[1] < H
                and n not in walls and n not in seen):
            unknown += 1
    ig = _IG_KNOWN if tgt in seen else _IG_UNKNOWN
    if tgt in golds:
        ig += _IG_ITEM
    ig += _IG_FRONTIER * unknown / 4.0
    return (round(min(1.0, max(0.0, exposure)), 4),
            round(min(1.0, max(0.0, latency)), 4),
            round(min(1.0, max(0.0, ig)), 4))


def affordances(k) -> list[dict]:
    """由地图事实枚举：他在哪、旁边有什么，决定能做什么。"""
    st = _load(k)
    out = []
    if not st:
        return [{"id": "rest:spawn", "kind": "wait", "activity": "rest",
                 "label": _ACT_LABELS["rest"], "exposure": 0.0,
                 "reversible": 1.0, "latency": 0.0, "info_gain": 0.0}]
    px, py = st["map"]["player"]
    dirs = {"n": (px, py-1), "s": (px, py+1), "e": (px+1, py), "w": (px-1, py)}
    walls = {tuple(w) for w in st["map"]["walls"]}
    golds = {tuple(g) for g in st["map"]["golds"]}
    monster = tuple(st["map"]["monster"])
    portal = tuple(st["map"]["portal"])
    seen = {p for p in _seen_cells(st) if p not in walls}
    for d, tgt in dirs.items():
        if tgt not in walls:
            tag = ""
            if tgt in golds:
                tag = "（金币）"
            elif tgt == portal:
                tag = "（出口）"
            elif tgt == monster:
                tag = "（怪物）"
            exposure, latency, info_gain = _move_quants(
                st, tgt, seen=seen, walls=walls, golds=golds)
            out.append({"id": f"move:{d}", "kind": "probe",
                        "activity": "explore", "label": f"走 {d} {tag}",
                        "exposure": exposure, "reversible": 1.0,
                        "latency": latency, "info_gain": info_gain,
                        "dir": d})
    if (px, py) in golds:
        out.append({"id": "pick:gold", "kind": "withdraw",
                    "activity": "loot", "label": "捡金币",
                    "exposure": 0.0, "reversible": 0.0, "latency": 0.0,
                    "info_gain": 0.02})
    if (px, py) == monster and st["mhp"] > 0:
        out.append({"id": "attack:monster", "kind": "withdraw",
                    "activity": "fight", "label": "攻击怪物",
                    "exposure": 0.5, "reversible": 0.0, "latency": 0.0,
                    "info_gain": 0.1})
    if (px, py) == portal:
        out.append({"id": "exit:portal", "kind": "withdraw",
                    "activity": "explore", "label": "进传送门（完成一局）",
                    "exposure": 0.0, "reversible": 0.0, "latency": 0.0,
                    "info_gain": 0.3})
    # 歇息：不给 info_gain 轴——"没有这个轴"= 不参与连乘；
    # 给 0 会被情绪权重判成"零价值"直接否决（B3 的零轴陷阱）。
    out.append({"id": "rest:here", "kind": "wait", "activity": "rest",
                "label": _ACT_LABELS["rest"], "exposure": 0.0,
                "reversible": 1.0, "latency": 0.0})
    return out


# ── 决策层搜索（G1，2026-11-30）────────────────────────────
# 只做机制：在「已走格 + 已看见的邻格」构成的已知子图上 BFS/A* 到传送门；
# 传送门尚未看见时，选一个离它近、未知邻格多的已知边界去探索。
# 不把整张地图当已知，也不写 kv。
_DIR4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DNAME = {(1, 0): "e", (-1, 0): "w", (0, 1): "s", (0, -1): "n"}


def _plan_error(k, where: str, e) -> None:
    """异常留痕（不吞）：plan 出错必须能在 journal 里看见。"""
    try:
        k._journal("dungeon_plan_error", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def _seen_cells(st: dict) -> set:
    """他实际走过（或最近走过）的格子；malformed 键逐条跳过。"""
    seen = set()
    visits = st.get("visits")
    if isinstance(visits, dict):
        for key in visits:
            parts = str(key).split(",")
            if len(parts) != 2:
                continue
            try:
                seen.add((int(parts[0]), int(parts[1])))
            except (TypeError, ValueError):
                continue
    for p in st.get("visit_hist") or []:
        try:
            seen.add((int(p[0]), int(p[1])))
        except (TypeError, ValueError, IndexError):
            continue
    try:
        seen.add(tuple(st["map"]["player"]))
    except (KeyError, TypeError):
        return set()
    return {(x, y) for (x, y) in seen if 0 <= x < W and 0 <= y < H}


def _known_cells(st: dict) -> tuple[set, set]:
    """已知可行走格 = 已走格 ∪ 已走格的相邻非墙格（看见一圈）。"""
    walls = {tuple(w) for w in (st.get("map") or {}).get("walls") or []}
    seen = {p for p in _seen_cells(st) if p not in walls}
    known = set(seen)
    for (x, y) in seen:
        for dx, dy in _DIR4:
            n = (x + dx, y + dy)
            if 0 <= n[0] < W and 0 <= n[1] < H and n not in walls:
                known.add(n)
    return known, walls


def _frontier(known: set, portal: tuple,
              walls: set | None = None) -> tuple | None:
    """已知边界：紧邻**可探索未知格**的已知格；优先离传送门近、未知多。

    2026-12-01 修：旧版把 `n not in known` 当未知，但墙也不在 known 里，
    于是紧贴墙的格子会被误判成"最佳边界"——线上遗迹 18 关因此在
    (5,3)↔(5,4) 之间振荡 1.2 万步（墙 (6,3)/(6,4) 被当成未知）。
    现在只有**界内、非墙、未知**的邻格才算探索收益。
    """
    walls = walls or set()
    best = None
    for (x, y) in known:
        gain = 0
        for dx, dy in _DIR4:
            n = (x + dx, y + dy)
            if (0 <= n[0] < W and 0 <= n[1] < H
                    and n not in known and n not in walls):
                gain += 1
        if not gain:
            continue
        key = (abs(x - portal[0]) + abs(y - portal[1]), -gain, x, y)
        if best is None or key < best[0]:
            best = (key, (x, y))
    return best[1] if best else None


def plan(k, *, budget: int = 20000) -> dict | None:
    """在已知地图上 A* 到传送门，返回下一步（纯只读）。

    返回 {"aid","score","why","nodes"}；aid 一定来自 affordances()；
    没有局面/已无路可走/预算耗尽 → None。why 前缀统一 "astar:"。
    """
    try:
        return _plan(k, int(budget))
    except Exception as e:                                  # noqa: BLE001
        _plan_error(k, "plan", e)
        return None


def _plan(k, budget: int) -> dict | None:
    if budget <= 1:             # 至少需要展开起点，预算 1 视为耗尽
        return None
    st = _load(k)
    if not st or not st.get("map"):
        return None
    m = st["map"]
    try:
        player = tuple(int(v) for v in m["player"])
        portal = tuple(int(v) for v in m["portal"])
    except (KeyError, TypeError, ValueError):
        return None
    aid_set = {a["id"] for a in affordances(k)}
    if player == portal:
        if "exit:portal" in aid_set:
            return {"aid": "exit:portal", "score": 1.0,
                    "why": "astar:exit", "nodes": 1}
        return None
    known, walls = _known_cells(st)
    if player not in known:
        return None
    nodes = [0]

    def neighbors(s):
        nodes[0] += 1
        x, y = s
        return [(x + dx, y + dy) for dx, dy in _DIR4
                if (x + dx, y + dy) in known]

    def heuristic(s):
        return abs(s[0] - portal[0]) + abs(s[1] - portal[1])

    def _route(dest):
        return astar(player, neighbors, lambda s: s == dest, heuristic,
                     max_nodes=max(1, int(budget)))

    dest, kind = (portal, "portal") if portal in known else (None, "frontier")
    if dest is None:
        dest = _frontier(known, portal, walls)
        if dest is None:
            return None
    path = _route(dest)
    if not path and kind == "portal":
        # 传送门虽已看见但已知子图里暂时走不到：改为向边界探索
        dest, kind = _frontier(known, portal, walls), "frontier"
        if dest is None:
            return None
        path = _route(dest)
    if not path or len(path) < 2:
        return None
    nxt = path[1]
    d = _DNAME.get((nxt[0] - player[0], nxt[1] - player[1]))
    if not d:
        return None
    aid = f"move:{d}"
    if aid not in aid_set:
        return None
    steps = len(path) - 1
    return {"aid": aid, "score": round(1.0 / (1.0 + steps), 3),
            "why": f"astar:{kind}({nodes[0]}节点)",
            "nodes": int(nodes[0])}


def outcomes(k, limit: int = 50) -> list[dict]:
    """已经发生过的后果（契约）。2026-11-28 修：攒批后动作存在
    dungeon_steps 的一条里——旧实现只读 dungeon_act，导致长期为空。
    现在走 events() 展开（它对两种格式都兼容），消费者无感。
    """
    out = []
    try:
        evs = [e for e in events(k, 0, max(20, int(limit) * 4))
               if (e.get("data") or {}).get("aid")]
    except Exception:
        return []
    for e in evs[-int(limit):]:
        d = e.get("data") or {}
        out.append({"id": f"act:{d.get('aid', '')}",
                    "result": str(d.get("result") or e.get("text") or ""),
                    "at": e.get("at"),
                    "journal_id": int(e.get("id") or 0)})
    return out


def _bucket(k, limit: int = 800) -> list[dict]:
    agg: dict = {}
    for r in activity_events(k, limit):
        b = agg.setdefault(r["activity"], {"activity": r["activity"],
                                           "n": 0, "delta": 0.0})
        b["n"] += 1
        b["delta"] += r["delta"]
    return sorted(agg.values(), key=lambda x: -x["n"])


def attribution(k, min_events: int = 6, min_bucket: int = 2) -> dict:
    buckets = [b for b in _bucket(k) if b["n"] >= min_bucket]
    if not buckets:
        return {"n": 0, "say": None, "factors": [], "basis": []}
    best = max(buckets, key=lambda b: b["delta"])
    if best["delta"] <= 0:
        return {"n": sum(b["n"] for b in buckets), "say": None,
                "factors": [], "basis": []}
    say = (f"到目前为止，我在遗迹里「{best['activity']}」的手笔账面最顺"
           f"（{best['delta']:+.2f}，共 {best['n']} 次）。")
    return {"n": sum(b["n"] for b in buckets), "say": say,
            "factors": [{"name": b["activity"], "best": b["delta"],
                         "gap": b["delta"] - (sum(x["delta"] for x in buckets)
                                             / max(1, len(buckets)))}
                        for b in buckets],
            "basis": []}


def review(k) -> dict:
    st = _load(k)
    return {"world": "dungeon",
            "summary": (f"tick {st['tick'] if st else 0}；金 "
                        f"{(st or {}).get('gold', 0)}；血 "
                        f"{(st or {}).get('hp', 0)}/100；清怪 "
                        f"{(st or {}).get('kills', 0)}。"),
            "status": st or {}, "by_activity": _bucket(k),
            "recent": outcomes(k, 8)}


def decision_ops() -> tuple:
    return DECISION_OPS


def decision_params() -> tuple:
    return ("dir",)
def action_values(k, state: str) -> dict:
    q = _q(k)
    pre = f"{state}->"
    return {key[len(pre):]: float(v) for key, v in q.items()
            if key.startswith(pre)}


def param_values(k, state: str, name: str) -> dict:
    if name != "dir":
        return {}
    q = _q(k)
    pre = f"{state}:param:dir="
    return {key[len(pre):]: float(v) for key, v in q.items()
            if key.startswith(pre)}


def param_values_all(k, name: str) -> dict:
    return param_values(k, "", name) if name == "dir" else {}
def _feed_affect(k, aid: str, st: dict, prev: dict, done: bool) -> None:
    """游戏事件直接进情绪（2026-11-27）。

    情绪不该靠"下一条记忆"才发生——人打游戏时被咬一口，当下就烦。
    这里不写 raw（不污染记忆），只更新 mood + 离散标签。
    """
    try:
        from .. import emotion as _emotion
        dv = da = 0.0
        cat, text = "neutral", ""
        if aid.startswith("pick"):
            dv, da, cat, text = 0.08, 0.04, "achievement", "捡到金币"
        elif aid.startswith("attack"):
            if st.get("kills", 0) > int(prev.get("kills") or 0):
                dv, da, cat, text = 0.12, 0.12, "achievement", "打倒怪物"
            else:
                dv, da, cat, text = -0.03, 0.08, "neutral", "攻击怪物"
        elif aid.startswith("exit"):
            dv, da, cat, text = 0.20, 0.12, "achievement", "走出遗迹"
        # 咬伤独立计：攻击时也可能被咬（不然"疼"被攻击的 -0.03 盖掉）
        hp_loss = int(prev.get("hp") or 0) - int(st.get("hp") or 0)
        if hp_loss > 0 and not (done and int(st.get("hp") or 0) <= 0):
            dv -= 0.12
            da += 0.10
            cat = "threat"
            text = (text + "；被怪物咬了") if text else "被怪物咬了"
        if done and int(st.get("hp") or 0) <= 0:
            dv, da, cat, text = -0.35, 0.25, "loss", "这一局死了"
        if dv or da:
            k._mood_update(dv=dv, da=da, reason=f"dungeon:{aid}")
            _emotion.note(k, text, cat)
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("organ_error", "kv", None,
                       after={"organ": "dungeon.affect",
                              "err": f"{type(e).__name__}: {e}"[:120]})
        except Exception:
            pass


def _noop_cost(k) -> float | None:
    """no-op 的显式成本；None = 旧口径（照旧吃塑形、只扣 0.01）。

    kv 不设 → 转正后的默认 0.09；显式写 0/负数/非数字 → 旧口径。
    """
    raw = k.kv_get(NOOP_COST_KEY)
    if raw is None or str(raw).strip() == "":
        return NOOP_COST_DEFAULT
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def _learn_transition(k, st: dict, s_before: str, prev: dict,
                      dist_before: int, target_before, aid: str,
                      delta: float, done: bool) -> float:
    """一手结束立刻决算（B3/B4）：任务奖励 + 击杀增量 + 塑形，终止不 bootstrap。"""
    from .. import tdlearn as _tdl
    q = _q(k)
    task = float(delta)
    kill_bonus = 0.2 * max(0, st["kills"] - int(prev.get("kills") or 0))
    target_after = _target(st)
    dist_after = _visible_dist(st, target_after)
    shape = 0.0
    if not done and target_after == target_before:
        # F = γΦ(s′)−Φ(s)，Φ = −距离：|F| = 0.1·|dist_before − 0.9·dist_after|。
        # 推导（2026-11-28 修正：旧注释写 0.02–0.05，与公式不符）：
        #   靠近 1 格（dist_after = d−1）：F = 0.1·(0.1d + 0.9) = 0.09 + 0.01d
        #   远离 1 格（dist_after = d+1）：F = 0.1·(0.1d − 0.9) = 0.01d − 0.09
        # 近距（d = 1–2）时即 ±0.08–0.11；d 越大越接近 ±0.09 的底值。
        shape = round(0.1 * (dist_before - 0.9 * dist_after), 4)
    next_max = None
    if not done and not aid.startswith("rest"):
        pre = f"{_state_key(st, k=k)}->"
        vals = [float(v) for key, v in q.items() if key.startswith(pre)]
        next_max = max(vals) if vals else _tdl.OPTIMISTIC_INIT
    reward = round(task + kill_bonus + shape, 4)
    # A1 经验三元组（2026-11-28）：结算窗口内他说过的词 × 刚做的动作 × 结果。
    # ground.on 已转正（恒开）；收哪些来源由 grounding.sources 白名单定。
    try:
        from .. import grounding as _gr
        if _gr.on(k):
            _gr.bind(k, aid, reward, world="dungeon")
    except Exception as _e:                                  # noqa: BLE001
        try:
            k._journal("ground_err", "kv", None,
                       after={"err": f"{type(_e).__name__}: {_e}"[:80]})
        except Exception:
            pass
    if aid.startswith("rest"):
        # 歇息不吃 bootstrap，还要有微小成本：否则 Q_rest = γV(s)，
        # 它会变成"价值最高的动作"，人就会一直坐着（实测歇息 86%）。
        _nc = _noop_cost(k)
        if _nc is None:
            reward = round(reward - 0.01, 4)          # 旧口径，逐位不变
        else:
            # 新口径：原地不动没有位移 → 塑形归零，改付"一步进度"的机会成本
            shape = 0.0
            reward = round(task + kill_bonus - _nc, 4)
    _tdl.learn(q, s_before, aid, reward, lr=0.3,
               next_max=next_max, gamma=0.9)
    _save_q(k, q)
    _cand_feed(k, s_before, aid, reward, next_max, done)
    _journal(k, "dungeon_reward", {"aid": aid, "state": s_before,
                                   "reward": reward, "shape": shape,
                                   "task": task, "kill": kill_bonus,
                                   "next_max": next_max})
    _feed_affect(k, aid, st, prev, done)
    return reward


def apply(k, aid: str, **_ignored) -> dict:
    """执行一条 affordance。物理在这里，策略不在这里。"""
    st = _load(k)
    if not st:
        return {"ok": False, "why": "还没有地图", "affordance": aid}
    aid = str(aid or "")
    base = aid.split(":", 1)[0]
    arg = aid.split(":", 1)[1] if ":" in aid else ""
    px, py = st["map"]["player"]
    golds = {tuple(g): i for i, g in enumerate(st["map"]["golds"])}
    monster = tuple(st["map"]["monster"])
    portal = tuple(st["map"]["portal"])
    # 动作前快照（B3）：不再靠中文结果文本反推 prev
    s_before = _state_key(st, k=k)
    prev = {"gold": st["gold"], "hp": st["hp"], "kills": st["kills"]}
    target_before = _target(st)
    dist_before = _visible_dist(st, target_before)
    # 第 3 步（2026-12-02）：W 的一步预测。只读，不进决策；不可用/越界 → None。
    # 必须在任何状态变更之前调用，否则它看到的是“动作之后”的世界。
    _pred = None
    try:
        from .. import shadow as _shadow
        _pred = _shadow.predict_world(k, "dungeon", st, aid, sem=semantics(aid))
    except Exception:
        _pred = None
    # P4：S 的 p_success 观测样本（只记账，不调质）。s.gate=1 时也用于决策。
    _s_pred = None
    try:
        if str(k.kv_get("s.record") or "1") == "1":
            from .. import s_adapter as _sa
            _s_pred = _sa.SRuntime().predict(
                _sa.encode(st, semantics(aid), aid, affordances(k)))
    except Exception:
        _s_pred = None
    # A2/OPE（2026-11-28）：决策时给动作落一个**假设** propensity（p ∈ (0,1]）。
    # 真实选择由 choice 层决定，与这里的 softmax 假设不同——见 ope.py docstring。
    # 必须在任何状态变更之前算：Q 与 |A| 都要用「动作前」的快照。
    try:
        from .. import ope as _ope
        _pp, _psrc = _ope.p_from_values(
            action_values(k, s_before), aid,
            n_actions=len(affordances(k) or []) or 1)
    except Exception:
        _pp, _psrc = 1.0, "uniform_assumed"
    delta, result = 0.0, ""
    new_pos = (px, py)
    if base == "rest" or base == "explore":
        result = "原地观察"
    elif base == "move":
        dirs = {"n": (px, py-1), "s": (px, py+1),
                "e": (px+1, py), "w": (px-1, py)}
        tgt = dirs.get(arg)
        walls = {tuple(w) for w in st["map"]["walls"]}
        if not tgt or tgt in walls:
            return {"ok": False, "why": "那边是墙", "affordance": aid}
        new_pos = tgt
        result = f"移动到 {tgt[0]},{tgt[1]}"
    elif base == "pick":
        if (px, py) not in golds:
            return {"ok": False, "why": "这里没有金币", "affordance": aid}
        i = golds[(px, py)]
        st["map"]["golds"].pop(i)
        st["gold"] += 1
        delta = 0.5
        result = "捡到 1 金"
    elif base == "attack":
        if (px, py) != monster or st["mhp"] <= 0:
            return {"ok": False, "why": "怪物不在这里", "affordance": aid}
        st["mhp"] -= 10
        st["hp"] -= 5
        delta = -0.05
        result = "砍中怪物（它咬了你一口）"
        if st["mhp"] <= 0:
            st["kills"] += 1
            st["gold"] += 3
            delta = 0.5
            result = "怪物被清掉！拾获 3 金"
    elif base == "exit":
        if (px, py) != portal:
            return {"ok": False, "why": "不在传送门上", "affordance": aid}
        delta = 2.0
        result = "进入传送门——这一局完成"
    else:
        return {"ok": False, "why": f"不认识的 affordance {aid}",
                "affordance": aid}

    st["map"]["player"] = list(new_pos)
    st["tick"] += 1
    st["last"] = base
    # 怪物物理：相邻时咬人（世界规则）
    npx, npy = new_pos
    if st["mhp"] > 0 and abs(npx - monster[0]) + abs(npy - monster[1]) == 1:
        # 咬伤随难度等级放大（自适应：升得越高，怪越疼——无限套娃的"疼"面）
        _bite = int(8 * (1.0 + 0.3 * (st.get("mlvl", 1) - 1)))
        st["hp"] -= _bite
        delta -= 0.15
        result += "；怪物咬了你"
    _stuck_track(k, st)    # 卡住检测（2026-11-29 起无条件记账）
    _journal(k, "dungeon_act", {
        "aid": aid, "state": s_before, "dir": arg,
        "delta": round(delta, 3), "result": result, "via": "apply",
        "p": round(float(_pp), 6), "p_src": _psrc})
    st["last_delta"] = delta
    done = base == "exit" or st["hp"] <= 0
    if not done and st["tick"] >= MAX_STEPS:
        done = True
        result += "；步数耗尽"                      # M0.1：局必须能终止
    if not done and not _portal_reachable(st):
        done = True
        result += "；传送门不可达"                  # 生成错误 → 立即判负并刷新
    # P4：把 S 的 (p_success, 实际 success) 记进校准样本（modulate=False）。
    if _s_pred is not None:
        try:
            from .. import s_adapter as _sa
            _sa.log_sample(k, aid, _s_pred, delta)
        except Exception:
            pass
    # 第 3 步：把真实转移与 W 的预测对账（只记账，不改情绪/决策）。
    if _pred is not None:
        try:
            _shadow.settle_world(k, _shadow.WorldStep(
                world="dungeon", action=aid, pred=_pred, sig_before=s_before,
                sig_after=_state_key(st, k=k), done=bool(done),
                reward=float(delta), state_after=st))
        except Exception:
            pass
    # 立刻决算（1.7）：终止拍只结算任务奖励，不 bootstrap
    _signal = _learn_transition(k, st, s_before, prev, dist_before,
                                target_before, aid, delta, done)
    # 同一拍的决算行也带同一个（决策前算出的）p：一批 steps 的最后一条
    # 通常是 dungeon_reward，测试/审计要看 steps[-1] 的 p 才不落空。
    try:
        for _op, _d in reversed(_buf(k)["acts"]):
            if _op == "dungeon_reward" and _d.get("aid") == aid and "p" not in _d:
                _d["p"] = round(float(_pp), 6)
                _d["p_src"] = _psrc
                break
    except Exception:
        pass
    k.kv_set(PENDING_KEY, "")          # 旧版延迟一拍的待决算不再产生
    run_done = False
    if done:
        run_done = True
        _won = base == "exit"
        text = ("进入传送门，这一局完成。" if _won
                else "血干了……这一局失败。")
        st["runs"] += 1
        # 关卡制（2026-11-29，用户设计）：18 个小关随机刷新，失败也刷新。
        # 完成 → stage+1（>18 回 1 且轮次+1，套娃变难）；失败 → 同关随机
        # 刷新重来（换一张新随机地图，不降级）。自适应引擎同步上报表现。
        from ..adaptive import report as _adrep
        _stage = int(st.get("stage") or 1)
        _round = int(st.get("round") or 1)
        if _won:
            _stage += 1
            if _stage > 18:
                _stage, _round = 1, _round + 1
            _adrep(k, "dungeon", True)
        else:
            _adrep(k, "dungeon", False)
        _journal(k, "dungeon_run", {"delta": round(delta, 3), "text": text,
                                    "stage": _stage, "round": _round,
                                    "refresh": "random"})
        st2 = _new_state(k)              # 随机刷新：无 seed = 全新随机地图
        st2["gold"], st2["kills"], st2["runs"] = st["gold"], st["kills"], st["runs"]
        st2["stage"], st2["round"] = _stage, _round
        _mul = _difficulty_mul(k, _stage, _round)
        st2["mhp"] = int(30 * _mul)      # 新关卡的怪物按关卡强度生成
        from ..adaptive import state as _adstate   # 存档修复：apply 里漏了这条局部导入
        st2["mlvl"] = _adstate(k, "dungeon")["level"]
        st = st2
    _save(k, st)
    # signal = 任务奖励 + 击杀增量 + 位移塑形（歇息再扣 0.01）：这是**能区分
    # 方向**的收益信号。move 的 delta 恒 0，只写 delta 的话同一状态四个方向
    # 的价值完全一样（2026-12-05 实测 value 恒 0.5000）。`delta` 等老字段
    # 逐位不变，signal 只是多给一个键。
    return {"ok": True, "action": base, "delta": round(delta, 3),
            "result": result, "affordance": aid, "run_done": run_done,
            "won": bool(run_done and base == "exit"),
            "signal": round(float(_signal), 4)}


# ── 运行 ────────────────────────────────────────────────────
def on(k) -> bool:
    raw = k.kv_get(ON_KEY)
    if raw is None or raw == "":
        return True
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


def _settle(k, st: dict) -> None:
    """上一手决算：金币/受伤/清怪 → tdlearn。学习在这里，不在 DNA。"""
    try:
        from .. import tdlearn as _tdl
        pend = json.loads(k.kv_get(PENDING_KEY) or "null")
        if not pend:
            return
        prev = pend.get("prev") or {}
        reward = 0.0
        reward += 0.3 * (st["gold"] - prev.get("gold", 0))
        reward -= 0.02 * max(0, prev.get("hp", 0) - st["hp"])
        reward += 0.2 * st.get("kills", 0)
        reward = max(-1.0, min(1.0, round(reward, 4)))
        q = _q(k)
        _tdl.learn(q, pend["state"], pend["act"], reward, lr=0.3)
        _save_q(k, q)
        k.kv_set(PENDING_KEY, "")
        _journal(k, "dungeon_reward", {"aid": pend["act"],
                                       "state": pend["state"],
                                       "reward": reward})
    except Exception:
        pass


RESPAWN_TICKS = 40        # 怪死后约 40 拍重生（一拍≈秒级，≈40 秒）


def _maybe_respawn(k, st) -> bool:
    """怪物刷新（2026-11-28）：清怪后的常规游戏机制。

    规矩是「打死怪 → 踩出口 → 新一局」，但出口在怪物房、Q 要打过几局才学得
    会去找出口——实测清怪后 agent 无限游荡 4.5 小时，局数/金币/血量全冻结。
    给世界加常规刷怪：怪死后 RESPAWN_TICKS 拍重生，同一局继续打；
    踩出口照样完成局。两条出路并存，游戏自己平衡。
    """
    if st.get("mhp", 0) > 0:
        st.pop("mdead_since", None)
        return False
    if st.get("mdead_since") is None:
        st["mdead_since"] = st.get("tick", 0)
        return False
    if st.get("tick", 0) - st["mdead_since"] < RESPAWN_TICKS:
        return False
    st["mhp"] = 30                      # 与 _new_state 的初始怪物血一致
    st["respawns"] = st.get("respawns", 0) + 1
    st["mdead_since"] = None
    _journal(k, "dungeon_respawn", {"at_tick": st.get("tick", 0),
                                    "respawns": st["respawns"]})
    return True


def beat(k) -> dict:
    """世界的一拍：怪物移动/咬人由 apply 内的物理处理；这里负责决算+自主选择。"""
    if not on(k):
        return {"skipped": "dungeon.on=off"}
    st = _load(k)
    if not st:
        _save(k, _new_state(k))
        st = _load(k)
    _maybe_respawn(k, st)
    try:
        pend = json.loads(k.kv_get(PENDING_KEY) or "null")
    except Exception:
        pend = None
    if pend and pend.get("prev"):
        _settle(k, st)
    monster = tuple(st["map"]["monster"])
    adj = (abs(st["map"]["player"][0] - monster[0])
           + abs(st["map"]["player"][1] - monster[1]) == 1)
    out = {"tick": st["tick"], "gold": st["gold"], "hp": st["hp"],
           "monster_alive": st["mhp"] > 0}
    if str(k.kv_get(AUTONOMY_KEY) or "1") != "1":
        return out
    try:
        from .. import choice as _choice
        q = _q(k)
        s_key = _state_key(st, adj, k)
        _affs = affordances(k)
        # 残差补位只按**状态**粒度启用：整条状态没经验才问候选场。
        # 状态已熟、只是某个动作没试过 → 保持乐观初值（R-MAX）：否则未探索的
        # 动作会被读出压平，选择失去区分度（v137 抓出：分差 0.29→0.02）。
        _state_known = any(f"{s_key}->{a['id']}" in q for a in _affs)
        # P4：action-conditioned 成功头（s.gate=1 才启用；默认 legacy）。
        # S 的 z 与动作无关，每个状态只算一次；动作头对每个 affordance 打分。
        _s_gate = str(k.kv_get("s.gate") or "0") == "1"
        _s_rt = _s_head = _s_z = None
        if _s_gate:
            try:
                from .. import s_action as _sact
                from .. import s_adapter as _sa
                _s_rt, _s_head = _sa.SRuntime(), _sact.SActionHead()
                if _affs and _s_head.ok:
                    _g = _s_rt.predict(_sa.encode(
                        st, semantics(_affs[0]["id"]), _affs[0]["id"], _affs))
                    _s_z = (_g or {}).get("z")
            except Exception:
                _s_gate = False

        def _s_factor(a: dict) -> float:
            if not _s_gate or _s_z is None or _s_head is None or not _s_head.ok:
                return 1.0
            base = str(a.get("id") or "").split(":")[0]
            act = {"move": 0, "pick": 1, "attack": 2, "rest": 3, "exit": 4}.get(base, 3)
            return _s_head.factor(_s_head.predict(_s_z, act))

        def _base(a: dict) -> float:
            """Q + 计数 bonus，再单调压到 0..1（B5）。

            旧版把 Q 夹到 [−1,1]——传送门在 7 步内就让所有 base 饱和到 1.0，
            学到的差别全被抹平，选择实际由抖动决定。现在用 tanh：单调、
            不饱和；抖动去掉（只在精确并列时由选择器稳定打破）。
            """
            v = q.get(f"{s_key}->{a['id']}")
            if v is None and not _state_known:
                # 残差补位（E2，常开）：整条状态没经验才问候选场
                qv = _cand_value(k, s_key, a["id"])
            else:
                qv = _tdl.OPTIMISTIC_INIT if v is None else float(v)
            score = qv + _bonus(k, s_key, a["id"])
            # 卡住加成：stuck_boost_until 有效期内对 move 动作生效
            _sb = _stuck_boost(k, st, a)
            if _sb:
                score += _sb
            b = 0.5 + 0.5 * math.tanh(score)
            if a.get("kind") == "probe":
                b = min(1.0, b + 0.05 * float(a.get("info_gain") or 0.0))
            return b * _s_factor(a)

        from .. import tdlearn as _tdl
        _scored = [(a["id"], round(_base(a), 3)) for a in _affs]
        _scored.sort(key=lambda x: -x[1])
        _it = _choice.choose(k, _affs, base_fn=_base)
        if _it is not None:
            r = apply(k, _it.affordance_id)
            _bump_count(k, s_key, _it.affordance_id)
            out["act"] = {"id": _it.affordance_id, "ok": r.get("ok"),
                          "why": r.get("why")}
            # 思考过程存档：他看到的所有选项 + 给每个打的分 + 选了谁
            _set_choice(k, {"tick": st["tick"], "mood": "由情绪层给出",
                            "options": _scored[:6], "picked": _it.affordance_id,
                            "result": r.get("result") or r.get("why") or ""})
    except Exception as e:                                  # noqa: BLE001
        out["act_error"] = f"{type(e).__name__}: {e}"[:100]
    return out


def fund(k, amount: float, kind: str = "gift") -> dict:
    return {"ok": False, "why": "遗迹里没有转账", "amount": amount}


def origin_story(k) -> list[tuple[str, int]]:
    """来历 = 正典四条种子（2026-11-28 收口：来历只有一个，不随活动变）。

    遗迹的现状/规矩由 read('condition'/'activity') 与 topics 给出，
    不再借 origin_story 讲「这个世界的来历」——他只有一条命、一个来历。
    """
    from .. import origin as _origin
    return _origin.seeds(k)


def speak_note(k, text: str, kind=None) -> dict:
    notes = str(k.kv_get(NOTES_KEY) or "")
    k.kv_set(NOTES_KEY, (notes + f"\n[{now()}] {text}")[-NOTES_LIMIT:])
    return {"ok": True, "n": notes.count("\n") + 1}


# ── 可视化（render 钩子：/game 页直接画 SVG）────────────────
def render_svg(st: dict | None) -> str:
    """把遗迹画成 SVG（输入=状态 dict；纯函数，网页/世界都能调）。"""
    if not st:
        return "<svg xmlns='http://www.w3.org/2000/svg' width='480' height='320'></svg>"
    m = st["map"]
    cell = 40
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W*cell} {H*cell+30}' "
             "style='max-width:100%;background:#1a1d23;border-radius:8px'>"]
    floor = "#2a2f38"
    for y in range(H):
        for x in range(W):
            if (x, y) in {tuple(w) for w in m["walls"]}:
                parts.append(f"<rect x='{x*cell}' y='{y*cell}' width='{cell}' "
                             f"height='{cell}' fill='#454b57'/>")
            else:
                parts.append(f"<rect x='{x*cell}' y='{y*cell}' width='{cell}' "
                             f"height='{cell}' fill='{floor}' "
                             f"stroke='#1a1d23'/>")
    for g in m["golds"]:
        x, y = g
        parts.append(f"<circle cx='{x*cell+20}' cy='{y*cell+20}' r='10' fill='#f5c542'/>")
    mx, my = m["monster"]
    mcolor = "#e05555" if st["mhp"] > 0 else "#5a6069"
    parts.append(f"<circle cx='{mx*cell+20}' cy='{my*cell+20}' r='13' fill='{mcolor}'/>")
    if st["mhp"] > 0:
        parts.append(f"<text x='{mx*cell+20}' y='{my*cell+24}' font-size='10' "
                     f"fill='#fff' text-anchor='middle'>{st['mhp']}</text>")
    pox, poy = m["portal"]
    parts.append(f"<rect x='{pox*cell+12}' y='{poy*cell+12}' width='16' "
                 f"height='16' rx='3' fill='none' stroke='#7bd88f' stroke-width='2'/>")
    px, py = m["player"]
    parts.append(f"<circle cx='{px*cell+20}' cy='{py*cell+20}' r='12' fill='#5aa7e0'/>")
    parts.append(f"<text x='{px*cell+20}' y='{py*cell+24}' font-size='11' "
                 f"fill='#fff' text-anchor='middle'>他</text>")
    parts.append(f"<text x='8' y='{H*cell+20}' font-size='13' fill='#c9d1d9'>"
                 f"金 {st['gold']} · 血 {st['hp']}/100 · 怪物血 {max(0, st['mhp'])} · "
                 f"完成 {st['runs']} 局</text>")
    parts.append("</svg>")
    return "".join(parts)
