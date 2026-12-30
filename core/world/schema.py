"""统一事件/实体模式（P1）。

设计原则（对应 TRACE §2）：
- 所有世界先被压成同一种结构：实体 + 关系 + 动作，不含 game id；
- 实体按 (type, x, y, attrs) 规范排序，实体数可变、顺序无关；
- 坐标归一化到 [0,1]（除数 MAXC），动作是 (type, arg1, arg2) 的离散元组。
"""
from __future__ import annotations

TYPES = ["agent", "wall", "goal", "box", "coin", "piece", "disk", "peg", "switch", "tile"]
TYPE_ID = {t: i for i, t in enumerate(TYPES)}
EMPTY = len(TYPES)              # 10 = 空槽（仅解码端）
ACTIONS = ["move", "push", "place", "remove", "toggle", "jump", "slide", "wait", "swap"]
ACTION_ID = {a: i for i, a in enumerate(ACTIONS)}

# 动作语义（P1j）：环境声明的 (效果, 选择器)，不是从动作 id 猜。
# 动作 id 只用于记录；W 的语义通路只吃这两个字段，因此新 id 可零样本组合。
EFFECTS = ["none", "translate", "swap", "toggle", "remove", "place", "stack"]
EFFECT_ID = {e: i for i, e in enumerate(EFFECTS)}
SELECTORS = ["none", "agent", "dir", "coord", "cell", "attr_any"]
SELECTOR_ID = {s: i for i, s in enumerate(SELECTORS)}

MAXC = 6.0                      # 坐标上限（7x7 世界的最大下标；15x15 走裁剪，见 doc）
SZ_MAX = 15                     # 支持的最大网格边长（步长按世界网格计）
DX_CLASSES = 2 * SZ_MAX - 1     # 位移类别：-14..+14
DX_OFF = SZ_MAX - 1             # 位移零点偏移

MAX_ENT = 12                    # 槽位上限（2026-12-03 实测：12->24 无收益，已回退）
N_ATTR = 3
ATTR_SCALE = 8.0                # 属性归一化分母（训练/编码/反解唯一来源）
FEAT = len(TYPES) + 2 + N_ATTR  # 15

DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # N E S W


def ent(t: str, x: int, y: int, a1: float = 0.0, a2: float = 0.0, a3: float = 0.0):
    return (TYPE_ID[t], float(x), float(y), float(a1), float(a2), float(a3))


def select_salient(entities, limit: int = MAX_ENT):
    """按"注意力显著性"选实体（人类工作记忆只放 4 个组块，但放的是关键子）。

    截断原来按 canon 字典序取前 12——等于把棋盘从头扫 12 格，关键子可能全丢。
    这里给每实体打分：agent/目标优先 → 带状态标记（attr≠0）优先 → 离 agent 近优先
    → 靠中心略优先；取前 limit 个，再交 canon 排槽（排槽顺序不变，选谁变了）。
    """
    ents = list(entities)
    if len(ents) <= limit:
        return ents
    agent = None
    for e in ents:
        if int(e[0]) == TYPE_ID["agent"]:
            agent = e
            break
    goal = next((e for e in ents if int(e[0]) == TYPE_ID["goal"]), None)

    def score(e):
        t, x, y, a1, a2, a3 = e
        v = 0.0
        if int(t) == TYPE_ID["agent"]:
            v += 100.0
        if int(t) == TYPE_ID["goal"]:
            v += 20.0
        if abs(float(a1)) > 0 or abs(float(a2)) > 0:
            v += 5.0                      # 有状态标记的实体信息量更大
        if agent is not None:
            v -= 0.5 * (abs(float(x) - agent[1]) + abs(float(y) - agent[2]))
        if goal is not None:
            v -= 0.2 * (abs(float(x) - goal[1]) + abs(float(y) - goal[2]))
        v -= 0.05 * (abs(float(x) - 3.0) + abs(float(y) - 3.0))
        return -v                        # sorted 升序 → 分高者在前

    return sorted(ents, key=score)[:limit]


def canon(entities):
    """规范排序：稳定身份键优先的**稳定实体 key**。

    旧顺序 (type,x,y,attrs) 会随移动换槽；P1j 改成
    (type, attr3, attr1, attr2, x, y)：attr3 作为可选“身份槽”（switch/tile 的 id），
    没有身份槽时再按属性、坐标排。这样 toggle/swap 改变状态或位置也不会换槽。
    """
    return sorted(entities, key=lambda e: (e[0], e[5], e[3], e[4], e[1], e[2]))


def state_key(entities) -> bytes:
    """精确状态的稳定键（给 count 基线用）。"""
    import hashlib

    s = ";".join(f"{int(t)},{int(x)},{int(y)},{a1:.3f},{a2:.3f},{a3:.3f}" for t, x, y, a1, a2, a3 in canon(entities))
    return hashlib.blake2b(s.encode(), digest_size=16).digest()
