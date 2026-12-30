"""V2b · v4 令牌的实体投影（适配层；v354）。

**只给 v4 令牌帧用**（`trace_adapter._attach_v4` → `v4_tokens.encode_entities`），
不动旧 `s/m`（12×15 网格）口径：旧口径走 `core/mk/trace_entities.py` 与专属编码器，
两者对 `a1` 的缩放约定不同（旧 `s` 再除 `ATTR_SCALE` 后等价，v4 令牌直接用原值）。

为什么单独一张表：v4 训练侧 F1 数据（`training/trace/scripts/v4/gen_stream_v4.py`）
的实体元组来自
  · `gen_multiverse_data._ents_memory_pair / _ents_wordchain / _ents_gomoku`
  · `world_projection.ENTS`（13 个通用世界）
  · dungeon → 运行时 `trace_adapter.encode_dungeon` 的实体表（自动同源）
  · gomoku / sokoban → 专属编码器的实体表与训练同源（自动同源）
本文件 = 上面 14 个**通用路径常见世界**的逐位镜像（供 `encode_generic` 的令牌帧用）；
未登记世界（farm/relay/ledger/rulecard…）仍用 `trace_entities.ENTS` 的运行时投影
（未见世界，适配器兜底，不是开关）。

已知偏差（如实）：`seq_spot` / `cyoa` 的 `a1` 在训练侧用的是内置
`hash(str) % 8`（随 `PYTHONHASHSEED` 变化，跨进程不可复现）；这里用
`trace_entities._bucket8`（blake2b 稳定分桶，0..7）——语义同位，但不可逐位对拍。

硬线：不含世界 ID / 网格尺寸门；`size` 只用于坐标归一化（由 `trace_adapter` 传入）。

过渡脚手架（不是终态）：这张表只为「与 v4 训练逐位对齐」存在（训练侧实体投影的镜像）；
母语转码器 v5 落地后由新 `perception_adapter` 取代。**不要在这里加语义/规则**——
世界差异只允许停在适配器，且必须与训练侧同源。
"""
from __future__ import annotations

try:                                                   # 与 trace_adapter 同源
    from world.schema import TYPE_ID
except ImportError:                                    # pragma: no cover
    from core.world.schema import TYPE_ID

from .trace_entities import _bucket8 as _bucket8_impl

T = TYPE_ID


def _clamp(v, hi: float = 6.0) -> float:
    try:
        return max(0.0, min(hi, float(v)))
    except Exception:                                  # noqa: BLE001
        return 0.0


def _bucket8(val) -> float:
    return float(_bucket8_impl(val))


def _cd(v) -> float:
    if isinstance(v, str):
        return 1.0 if v.upper().startswith("D") else 0.0
    try:
        return float(v)
    except Exception:                                  # noqa: BLE001
        return 0.0


# ── 网格 / 棋盘类（= training/trace/scripts/world_projection.py）─────────
def ents_minesweeper(st: dict) -> list:
    pos, ex = st.get("pos") or [0, 0], st.get("exit") or [0, 0]
    return [(T["agent"], _clamp(pos[0], 6.0), _clamp(pos[1], 8.0), 0.0, 0.0, 0.0),
            (T["goal"], _clamp(ex[0], 6.0), _clamp(ex[1], 8.0), 0.0, 0.0, 0.0)]


def ents_sudoku4(st: dict) -> list:
    g = st.get("grid") or []
    return [(T["tile"], float(c), float(r), float(v), 0.0, float(r * 4 + c))
            for r, row in enumerate(g) for c, v in enumerate(row) if v]


def ents_xiangqi(st: dict) -> list:
    out = []
    for key, pc in (st.get("board") or {}).items():
        try:
            r, c = (int(x) for x in str(key).split(","))
        except Exception:                              # noqa: BLE001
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
                        float(disk), 0.0, 0.0))
    return out


def ents_game24(st: dict) -> list:
    return [(T["coin"], float(i), 0.0, float(n), float(mult), 0.0)
            for i, (n, mult) in enumerate(st.get("nums") or [])]


# ── 序列 / 列表类 ─────────────────────────────────────────────
def ents_seq_spot(st: dict) -> list:
    seq = st.get("seq") or []
    return [(T["tile"], float(i), 0.0, _bucket8(s), 0.0, 0.0)
            for i, s in enumerate(seq[:12])]


def ents_concept_sort(st: dict) -> list:
    words = st.get("words") or []
    placed = st.get("placed") or {}
    return [(T["tile"], float(i), 0.0, float(len(placed.get(w, ""))), 0.0, 0.0)
            for i, w in enumerate(words[:12])]


def ents_timeline(st: dict) -> list:
    cards = st.get("cards") or []
    picked = st.get("picked") or []
    return [(T["tile"], float(i), 0.0, float(1 if i in picked else 0), 0.0, 0.0)
            for i in range(len(cards[:12]))]


def ents_twentyq(st: dict) -> list:
    out = [(T["switch"], float(i), 0.0, 0.0, 0.0, 0.0)
           for i, _ in enumerate((st.get("asked_attrs") or [])[:12])]
    out.append((T["agent"], 0.0, 1.0, float(st.get("asked", 0)) / 20.0, 0.0, 0.0))
    return out


def ents_cyoa(st: dict) -> list:
    node = str(st.get("node") or "")
    return [(T["switch"], 0.0, 0.0, _bucket8(node), 0.0, 0.0)] + \
           [(T["tile"], float(i), 0.0, 0.0, 0.0, 0.0) for i in range(3)]


# ── 博弈 / 经济类 ─────────────────────────────────────────────
def ents_prisoner(st: dict) -> list:
    hist = st.get("hist") or []
    last = hist[-1] if hist else None
    last_self = _cd(last[0]) if isinstance(last, (list, tuple)) and len(last) >= 2 else 0.0
    last_opp = _cd(last[1]) if isinstance(last, (list, tuple)) and len(last) >= 2 else 0.0
    return [(T["agent"], 0.0, 0.0, float(last_self), 0.0, 0.0),
            (T["piece"], 1.0, 0.0, float(last_opp), 0.0, 0.0),
            (T["coin"], 0.0, 1.0, _clamp(float(st.get("score", 0)) / 20.0), 0.0, 0.0),
            (T["switch"], 1.0, 1.0, _clamp(float(st.get("round", 0)) / 8.0), 0.0, 0.0)]


def ents_auction(st: dict) -> list:
    out = [(T["agent"], 0.0, 0.0, _clamp(float(st.get("cash", 0)) / 2000.0), 0.0, 0.0),
           (T["coin"], 1.0, 0.0, _clamp(float(st.get("v", 0)) / 1000.0), 0.0, 0.0),
           (T["switch"], 2.0, 0.0, _clamp(float(st.get("cur_bid", 0)) / 1000.0), 0.0, 0.0)]
    for i, npc in enumerate((st.get("npcs") or [])[:9]):
        out.append((T["piece"], 3.0 + (i % 4), 1.0 + (i // 4),
                    _clamp(float(npc.get("est", 0)) / 1000.0),
                    _clamp(float(npc.get("aggr", 1.0)) - 1.0), 0.0))
    return out


# ── 训练侧 gen_multiverse_data 专属投影（memory_pair / wordchain）──────
def ents_memory_pair(st: dict) -> list:
    rows, cols = int(st["rows"]), int(st["cols"])
    matched = set(st.get("matched") or [])
    open_i = st.get("open", -1)
    return [(T["tile"], i % cols, i // cols,
             1.0 if i in matched else 0.0, 1.0 if i == open_i else 0.0, float(i))
            for i in range(rows * cols)]


def ents_wordchain(st: dict) -> list:
    return [(T["peg"], min(i, 6), 0.0, float(len(str(w))), 0.0, float(i))
            for i, w in enumerate((st.get("chain") or [])[-12:])]


ALIGNED = {
    "memory_pair": ents_memory_pair,
    "wordchain": ents_wordchain,
    "minesweeper": ents_minesweeper,
    "sudoku4": ents_sudoku4,
    "xiangqi_end": ents_xiangqi,
    "hanoi": ents_hanoi,
    "game24": ents_game24,
    "seq_spot": ents_seq_spot,
    "concept_sort": ents_concept_sort,
    "timeline": ents_timeline,
    "twentyq": ents_twentyq,
    "cyoa": ents_cyoa,
    "prisoner": ents_prisoner,
    "auction": ents_auction,
}


def aligned_ents(world: str, state) -> list | None:
    """训练同源实体元组表；未登记世界返回 None（调用方用运行时投影兜底）。"""
    if not isinstance(state, dict):
        return None
    fn = ALIGNED.get(str(world or ""))
    if fn is None:
        return None
    return list(fn(state) or [])


__all__ = ["ALIGNED", "aligned_ents"]
