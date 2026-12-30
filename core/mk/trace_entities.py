"""世界状态的实体投影表（适配层，2026-12-06）。

定位（与红线的关系）
--------------------
**场景差异只能出现在适配器**。本文件就是那个适配器：
它知道每个世界的状态长什么样，把它压成统一的实体槽
`(type, x, y, a1, a2, a3)`；而**器官（W/S/O）永远看不到世界身份**——
生产侧取 z 一律用 `gid=-1`（零世界嵌入），不做「这是哪个游戏」的条件化。

为什么要有它
------------
以前 `trace_adapter.SCORED` 是**白名单**：只认 dungeon/gomoku/sokoban/farm，
其余 19 个世界器官直接不参与。那不是通用器官，是「见过的世界才生效」。
现在改成**能力制**：只要这个世界的状态能被投影成实体，器官就参与；
投影不了的（外部桥接世界）自然没有读数，也不需要开关去关。

全部为只读投影：不发动作、不改状态、不读库。
"""
from __future__ import annotations

import hashlib

try:                                                   # 与 trace_adapter 同源
    from world.schema import TYPE_ID
except ImportError:                                    # pragma: no cover
    from core.world.schema import TYPE_ID

T = TYPE_ID


def _clamp(v, hi: float = 6.0) -> float:
    try:
        return max(0.0, min(hi, float(v)))
    except Exception:                                   # noqa: BLE001
        return 0.0


def _attr(v) -> float:
    """属性值压进 0..8（ATTR_SCALE=8）。"""
    return _clamp(v, 8.0)


def _bucket8(val) -> float:
    """跨进程稳定的 0..7 哈希分桶（替代 PYTHONHASHSEED 相关的内置 hash）。"""
    h = hashlib.blake2b(str(val).encode("utf-8"), digest_size=4).digest()
    return float(int.from_bytes(h, "big") % 8)


# ── 网格 / 棋盘类 ─────────────────────────────────────────────
def ents_minesweeper(st: dict) -> list:
    pos, ex = st.get("pos") or [0, 0], st.get("exit") or [0, 0]
    return [(T["agent"], _clamp(pos[0]), _clamp(pos[1]), 0.0, 0.0, 0.0),
            (T["goal"], _clamp(ex[0]), _clamp(ex[1]), 0.0, 0.0, 0.0)]


def ents_sokoban(st: dict) -> list:
    p = st.get("player") or [0, 0]
    out = [(T["agent"], _clamp(p[0]), _clamp(p[1]), 0.0, 0.0, 0.0)]
    out += [(T["wall"], _clamp(x), _clamp(y), 0.0, 0.0, 0.0)
            for x, y in st.get("walls") or []]
    out += [(T["box"], _clamp(x), _clamp(y), 0.0, 0.0, 0.0)
            for x, y in st.get("boxes") or []]
    out += [(T["goal"], _clamp(x), _clamp(y), 0.0, 0.0, 0.0)
            for x, y in st.get("targets") or []]
    return out


def ents_sudoku4(st: dict) -> list:
    g = st.get("grid") or []
    return [(T["tile"], float(c), float(r), _attr(v), 0.0, float(r * 4 + c))
            for r, row in enumerate(g) for c, v in enumerate(row) if v]


def ents_xiangqi(st: dict) -> list:
    out = []
    for key, pc in (st.get("board") or {}).items():
        try:
            r, c = (int(x) for x in str(key).split(","))
        except Exception:                               # noqa: BLE001
            continue
        is_red = 1.0 if str(pc).isupper() else 0.0
        out.append((T["piece"], _clamp(c, 8.0), _clamp(r, 9.0), is_red,
                    float(ord(str(pc).lower()) % 8), 0.0))
    return out


def ents_hanoi(st: dict) -> list:
    out = []
    for pi, peg in enumerate(st.get("pegs") or []):
        for depth, disk in enumerate(peg or []):
            out.append((T["disk"], float(min(pi, 6)), float(min(depth, 6)),
                        _attr(disk), 0.0, 0.0))
    return out


def ents_game24(st: dict) -> list:
    return [(T["coin"], float(i), 0.0, _attr(n), _attr(mult), 0.0)
            for i, (n, mult) in enumerate(st.get("nums") or [])]


def ents_memory_pair(st: dict) -> list:
    """记忆配对：每张牌一个 tile（位置 + 符号 + 是否已配对），生命走 coin。"""
    cols = max(1, int(st.get("cols") or 4))
    deck = st.get("deck") or []
    matched = set(st.get("matched") or [])
    opened = int(st.get("open", -1))
    out = [(T["agent"], 0.0, 0.0, _attr(opened + 1), 0.0, 0.0)]
    for i, sym in enumerate(deck[:24]):
        out.append((T["tile"], float(i % cols), float(i // cols),
                    _bucket8(sym),
                    1.0 if i in matched else 0.0,
                    1.0 if i == opened else 0.0))
    out.append((T["coin"], 0.0, float(1 + len(deck) // cols),
                _attr(st.get("lives", 0)), 0.0, 0.0))
    return out


# ── 序列 / 列表类 ─────────────────────────────────────────────
def ents_seq_spot(st: dict) -> list:
    seq = st.get("seq") or []
    return [(T["tile"], float(i), 0.0, _bucket8(s), 0.0, 0.0)
            for i, s in enumerate(seq[:12])]


def ents_concept_sort(st: dict) -> list:
    words = st.get("words") or []
    placed = st.get("placed") or {}
    return [(T["tile"], float(i), 0.0, _attr(len(placed.get(w, ""))), 0.0, 0.0)
            for i, w in enumerate(words[:12])]


def ents_timeline(st: dict) -> list:
    cards = st.get("cards") or []
    picked = set(st.get("picked") or [])
    return [(T["tile"], float(i), 0.0, 1.0 if i in picked else 0.0, 0.0, 0.0)
            for i in range(len(cards[:12]))]


def ents_twentyq(st: dict) -> list:
    out = [(T["switch"], float(i), 0.0, 0.0, 0.0, 0.0)
           for i, _ in enumerate((st.get("asked_attrs") or [])[:12])]
    out.append((T["agent"], 0.0, 1.0,
                _attr(float(st.get("asked", 0)) / 20.0 * 8), 0.0, 0.0))
    return out


def ents_cyoa(st: dict) -> list:
    node = str(st.get("node") or "")
    return [(T["switch"], 0.0, 0.0, _bucket8(node), 0.0, 0.0)] + \
           [(T["tile"], float(i), 0.0, 0.0, 0.0, 0.0) for i in range(3)]


def ents_wordchain(st: dict) -> list:
    """接词：链上每个词一格（越靠后越新），turn/links/lives 进属性。"""
    chain = st.get("chain") or []
    out = []
    for i, w in enumerate(chain[-12:]):
        out.append((T["tile"], float(i), 0.0, _bucket8(w),
                    1.0 if i == len(chain[-12:]) - 1 else 0.0, 0.0))
    out.append((T["agent"], 0.0, 1.0, _attr(st.get("turn", 1)), 0.0, 0.0))
    out.append((T["coin"], 1.0, 1.0, _attr(st.get("links", 0)), 0.0, 0.0))
    return out


# ── 博弈 / 经济类 ─────────────────────────────────────────────
def _cd(v) -> float:
    if isinstance(v, str):
        return 1.0 if v.upper().startswith("D") else 0.0
    try:
        return float(v)
    except Exception:                                   # noqa: BLE001
        return 0.0


def ents_prisoner(st: dict) -> list:
    hist = st.get("hist") or []
    last = hist[-1] if hist else None
    ls = _cd(last[0]) if isinstance(last, (list, tuple)) and len(last) >= 2 else 0.0
    lo = _cd(last[1]) if isinstance(last, (list, tuple)) and len(last) >= 2 else 0.0
    return [(T["agent"], 0.0, 0.0, ls, 0.0, 0.0),
            (T["piece"], 1.0, 0.0, lo, 0.0, 0.0),
            (T["coin"], 0.0, 1.0, _attr(float(st.get("score", 0)) / 20.0 * 8),
             0.0, 0.0),
            (T["switch"], 1.0, 1.0,
             _attr(float(st.get("round", 0)) / 8.0 * 8), 0.0, 0.0)]


def ents_auction(st: dict) -> list:
    out = [(T["agent"], 0.0, 0.0,
            _attr(float(st.get("cash", 0)) / 2000.0 * 8), 0.0, 0.0),
           (T["coin"], 1.0, 0.0,
            _attr(float(st.get("v", 0)) / 1000.0 * 8), 0.0, 0.0),
           (T["switch"], 2.0, 0.0,
            _attr(float(st.get("cur_bid", 0)) / 1000.0 * 8), 0.0, 0.0)]
    for i, npc in enumerate((st.get("npcs") or [])[:9]):
        out.append((T["piece"], 3.0 + (i % 4), 1.0 + (i // 4),
                    _attr(float(npc.get("est", 0)) / 1000.0 * 8),
                    _clamp(float(npc.get("aggr", 1.0)) - 1.0, 1.0), 0.0))
    return out


def ents_farm(st: dict) -> list:
    return [(T["agent"], 0.0, 0.0, _clamp(float(st.get("stage", 0))), 0.0, 0.0),
            (T["goal"], 1.0, 0.0, _clamp(float(st.get("harvested", 0))), 0.0, 0.0),
            (T["coin"], 0.0, 1.0, _clamp(float(st.get("balance", 0)) / 100.0, 8.0),
             0.0, 0.0),
            (T["switch"], 1.0, 1.0, 1.0 if st.get("watered") else 0.0, 0.0, 0.0)]


def ents_relay(st: dict) -> list:
    """中继：节点位置 + 电荷，进度走 goal。"""
    out = []
    for i, nd in enumerate((st.get("nodes") or [])[:12]):
        out.append((T["switch"], _clamp(nd.get("x", 0)), 0.0,
                    _clamp(nd.get("c", 0), 8.0), float(i), 0.0))
    out.append((T["agent"], _clamp(st.get("pos", 0)), 1.0, 0.0, 0.0, 0.0))
    out.append((T["goal"], 0.0, 2.0,
                _clamp(st.get("delivered", 0), 8.0), 0.0, 0.0))
    return out


def ents_ledger(st: dict) -> list:
    """账本：每叠的高度与奇偶，得分走 goal。"""
    out = []
    for i, sk in enumerate((st.get("stacks") or [])[:12]):
        out.append((T["piece"], _clamp(sk.get("x", 0)), 0.0,
                    _clamp(sk.get("h", 0), 8.0),
                    _clamp(sk.get("p", 0), 1.0), float(i)))
    out.append((T["goal"], 0.0, 1.0,
                _clamp(st.get("score", 0), 8.0), 0.0, 0.0))
    return out


def ents_rulecard(st: dict) -> list:
    """规则卡棋类（学来的棋）：每个棋子一格；棋盘大小由 state 的 rows/cols 给。"""
    out = []
    for r, row in enumerate(st.get("board") or []):
        for c, v in enumerate(row or []):
            try:
                p = int(v or 0)
            except (TypeError, ValueError):
                p = 0
            if p:
                out.append((T["piece"], float(c), float(r), float(p - 1),
                            0.0, 0.0))
    return out


# ── 注册表：能力制（有投影就能参与，与世界 id 无关）────────────
ENTITIES = {
    "farm": ents_farm,
    "minesweeper": ents_minesweeper,
    "sokoban": ents_sokoban,
    "sudoku4": ents_sudoku4,
    "xiangqi_end": ents_xiangqi,
    "hanoi": ents_hanoi,
    "game24": ents_game24,
    "memory_pair": ents_memory_pair,
    "seq_spot": ents_seq_spot,
    "concept_sort": ents_concept_sort,
    "timeline": ents_timeline,
    "twentyq": ents_twentyq,
    "cyoa": ents_cyoa,
    "wordchain": ents_wordchain,
    "prisoner": ents_prisoner,
    "auction": ents_auction,
    "relay": ents_relay,
    "ledger": ents_ledger,
    "rulecard": ents_rulecard,
}

# 有专属编码器（带视网膜/坐标桶语义）的世界：优先走专属路径
NATIVE = frozenset({"dungeon", "gomoku", "sokoban", "farm"})


def can_encode(world: str | None, state=None) -> bool:
    """能力制判定：这个世界有没有可用的投影（不按白名单、不看 id 数值）。

    state 给了但明显不是 dict（文本/记忆类调用）→ False。
    """
    if not isinstance(state, dict) or not state:
        return False
    w = str(world or "")
    return w in NATIVE or w in ENTITIES
