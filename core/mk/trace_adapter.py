"""TRACE W 的适配层：世界状态 ↔ W 的 12×15 实体张量。

边界（2026-12-06 改为能力制）：

- **一个器官 × 所有世界**：只要状态能被投影成实体槽（`trace_entities`），
  器官就参与；不再有「只认 dungeon/gomoku/sokoban/farm」的白名单。
  专属编码器（dungeon 裁剪 / gomoku 全盘 / sokoban / farm）优先，其余世界
  走 `encode_generic`。投影不出来的桥接世界（minecraft/openra/trading）
  自然没有输入——那是能力差异，不是开关。
- **器官不认世界**：所有编码结果的 `gid` 恒为 -1（零世界嵌入）；
  世界名只留在 `stats/meta` 里供诊断，不进模型。
- 解码忠实复刻 `training/trace/trace_p1/model.py::W.decode` 的子集：
  原语（translate / swap / toggle）命中就用，未命中回退神经增量。
  适配层**不发明世界规则**——模型语义与真实世界的差异由影子账本暴露，
  不在这里悄悄抹平。
- 只读：本模块不写 k、不写世界状态，只返回数组与解码结果。

为什么 dungeon 要裁剪：W 的坐标头被 `round(x*6).clamp(0,6)` 量化在 7×7
（见 `model.py::decode`），而 dungeon 是 12×8、实体约 45 个。把窗口移到
agent 周围 7×7 后，墙/金币/怪物/传送门/玩家正好落在 12 槽、7×7 内，
坐标仍是训练时见过的相对格点。
"""
from __future__ import annotations

from typing import Any

import numpy as np

try:                                      # 正常运行（core.* 在包内）
    from core.world.schema import (ACTION_ID, ATTR_SCALE, DIRS, EFFECT_ID, EMPTY, MAXC,
                                   select_salient,
                                   MAX_ENT, N_ATTR, SELECTOR_ID, TYPES, TYPE_ID,
                                   canon)
except ImportError:                       # 测试里 core/ 直接在 sys.path 上
    from world.schema import (ACTION_ID, ATTR_SCALE, DIRS, EFFECT_ID, EMPTY, MAXC,  # type: ignore
                              MAX_ENT, N_ATTR, SELECTOR_ID, TYPES, TYPE_ID,
                              canon, select_salient)

WINDOW = 7                    # 裁剪窗口边长（= MAXC+1）
HALF = WINDOW // 2
FEAT = len(TYPES) + 2 + N_ATTR
_INV_EFFECT = {v: k for k, v in EFFECT_ID.items()}
_INV_SELECTOR = {v: k for k, v in SELECTOR_ID.items()}


class AdapterError(ValueError):
    """适配器拒绝编码（未知世界/状态形状不对）。predictor 捕获后降级。"""

# 世界条件下标：必须与训练数据生成器一致（gen_multiverse_data.GIDS 0..16，
# 放置簇 17–19，老虎机 20）。**生产侧不再把世界身份喂给器官**（统一 gid=-1），
# 这张表只留给离线评测与旧调用方（`encode_slots` 的检索 latent）。
GID = {"dungeon": 0, "memory_pair": 1, "gomoku": 2, "wordchain": 3,
       "minesweeper": 4, "sokoban": 5, "seq_spot": 6, "concept_sort": 7,
       "cyoa": 8, "timeline": 9, "twentyq": 10, "prisoner": 11,
       "auction": 12, "xiangqi_end": 13, "sudoku4": 14, "game24": 15,
       "hanoi": 16, "bandit": 20}
# 每个世界的编码网格边长（与生成器 SIZES 同源；dungeon 走 7×7 裁剪）
SIZE = {"dungeon": WINDOW, "memory_pair": 4, "gomoku": 15, "wordchain": 12,
        "minesweeper": 9, "sokoban": 6, "seq_spot": 9, "concept_sort": 6,
        "cyoa": 3, "timeline": 5, "twentyq": 7, "prisoner": 2,
        "auction": 8, "xiangqi_end": 10, "sudoku4": 4, "game24": 4,
        "hanoi": 3, "bandit": 8, "farm": WINDOW, "relay": WINDOW,
        "ledger": WINDOW, "rulecard": 9}


def gid_of(world: str | None) -> int:
    """世界名 → 训练时的条件下标；未知世界 = -1（零平面 = 零样本语义）。

    **生产侧不再使用**：器官不认世界，取 z 一律 gid=-1（见 trace_runtime）。
    """
    return int(GID.get(str(world or ""), -1))


def supports(world: str | None) -> bool:
    """能力制：这个世界有没有可用的实体投影（不是「在不在白名单里」）。"""
    from . import trace_entities as _te
    w = str(world or "")
    return w in _te.NATIVE or w in _te.ENTITIES


def gate(world: str, n_entities: int, size: tuple[int, int]) -> tuple[bool, str]:
    """能力门：编码结果是否还在 W 的分布内。

    size 是**编码后网格**的尺寸，不是世界尺寸（dungeon 12×8 裁成 7×7 后
    应当放行；gomoku 15×15 用全盘视网膜 + sz=15，在 SZ_MAX 内）。
    """
    if not supports(world):
        return False, f"{world} 不在 W 的评分世界（表示越界，只观察）"
    if n_entities > MAX_ENT:
        return False, f"实体 {n_entities} > {MAX_ENT}"
    if max(size) > 15:
        return False, f"编码网格 {size[0]}×{size[1]} 超出 15×15"
    return True, ""


# ── 编码：dungeon 状态 → (s, m, sem) ─────────────────────────
# dungeon 的实体没有训练时的类型，按 §6.2 的就近映射；映射写在明处，便于审计：
#   金币 → coin，传送门 → goal，怪物 → box（任务书 §6.2 指定 box，不是 piece）。
_MAP_TYPE = {"gold": "coin", "portal": "goal", "monster": "box"}


def _bucket(rx: int, ry: int) -> int:
    """7×7 裁剪坐标 → 3×3 桶号（W 的 coord 选择器按 0..8 解释）。

    训练集里 coord 选择器的 arg 是 0..8 的 3×3 格；dungeon 的 pick/attack
    声明成 coord 后，lookup 只会给 0。这里按目标所在的三分格补一个桶号，
    否则 W 的指针特征会把所有格子当成同一格。
    """
    return int(ry // 3) * 3 + int(rx // 3)


def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def encode_entities(entities, size: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """实体元组 → (s, m)。**排槽必须调 schema.canon**（任务书 §4.1 硬性要求）。

    与训练侧 `trace_p1/data.py::encode` 逐位一致：先 canon，再截断到 12，
    x/MAXC、attr/8 都写进同一 dtype 的 float32 数组。
    """
    den = float(max(1, int(size) - 1))
    s = np.zeros((MAX_ENT, FEAT), dtype=np.float32)
    m = np.zeros((MAX_ENT,), dtype=np.float32)
    for i, (t, ex, ey, a1, a2, a3) in enumerate(
            canon(select_salient(entities))[:MAX_ENT]):
        s[i, int(t)] = 1.0
        s[i, len(TYPES)] = ex / den
        s[i, len(TYPES) + 1] = ey / den
        s[i, len(TYPES) + 2] = a1 / ATTR_SCALE
        s[i, len(TYPES) + 3] = a2 / ATTR_SCALE
        s[i, len(TYPES) + 4] = a3 / ATTR_SCALE
        m[i] = 1.0
    return s, m


def decode_slots(s, m) -> list:
    """(12,15)/(12,) → [[type,x,y,a1,a2,a3],…]：`encode_entities` 的唯一逆。

    影子表 / 反训导出都用它，避免 *_sparse* 里再写一份 6/8 分母。
    """
    s = np.asarray(s, dtype=np.float32)
    m = np.asarray(m, dtype=np.float32)
    if s.ndim == 3:
        s = s[0]
    if m.ndim == 2:
        m = m[0]
    out = []
    for i in range(int(s.shape[0])):
        if float(m[i]) < 0.5:
            continue
        t = int(np.argmax(s[i, :len(TYPES)]))
        x = int(round(float(s[i, len(TYPES)]) * MAXC))
        y = int(round(float(s[i, len(TYPES) + 1]) * MAXC))
        a = [int(round(float(s[i, len(TYPES) + 2 + k]) * ATTR_SCALE))
             for k in range(N_ATTR)]
        out.append([t, x, y, a[0], a[1], a[2]])
    return out


def _slots_sem(sem: Any):
    """shadow 存的 `[eff, sel, arg]` 三元组 → 语义对象（供 v4_action_ca 用）。"""
    from types import SimpleNamespace
    try:
        if hasattr(sem, "ids"):
            eff, sel = sem.ids()
            return SimpleNamespace(effect=_INV_EFFECT.get(int(eff), "none"),
                                   selector=_INV_SELECTOR.get(int(sel), "none"),
                                   arg1=float(getattr(sem, "arg1", 0.0) or 0.0))
        if isinstance(sem, (tuple, list)) and len(sem) >= 3:
            return SimpleNamespace(effect=_INV_EFFECT.get(int(sem[0]), "none"),
                                   selector=_INV_SELECTOR.get(int(sem[1]), "none"),
                                   arg1=float(sem[2]))
    except Exception:                                   # noqa: BLE001
        pass
    return None


def _encode_slots_v4(slots: list, world: str | None, sem: Any, out: str):
    """四 ONNX 在岗时的槽位 → latent：`out="z"` 给 z，`out="next"` 给 z+dz。

    槽位本身是一次性读出（影子写侧 / 夜班），不推进跨拍差分 tracker（prev=None）。
    """
    from . import trace_runtime as _tr, v4_tokens as _tk
    if out not in ("z", "next"):
        return None
    sz = float(SIZE.get(str(world or ""), WINDOW))
    ents = []
    for row in slots:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            return None
        t = int(row[0])
        if not (0 <= t < len(TYPES)):
            return None
        vals = [float(row[3 + c]) if len(row) > 3 + c else 0.0 for c in range(3)]
        ents.append((t, float(row[1]), float(row[2]), vals[0], vals[1], vals[2]))
    frame = _tk.encode_entities(_tk.entities_from_tuples(ents), size=sz)
    X, mask, delta_o = _tk.pad_min_n(frame)
    rt = _tr.FourOnnxRuntime()
    e = rt.encode({"X": X[None], "mask": mask[None], "Delta_O": delta_o[None]})
    if out == "z":
        return np.asarray(e["z"], dtype=np.float32)
    ca = v4_action_ca("", _slots_sem(sem), world=str(world or ""))
    w = rt.predict(e["S"], e["z"], ca)
    return (e["z"] + w["dz"]).astype(np.float32)


def encode_slots(slots: list, world: str | None = None, sem: Any = None,
                 out: str = "z") -> np.ndarray | None:
    """稀疏槽位 [[type,x,y,a1,a2,a3],…] → (1, ZDIM) latent。

    与 decode_slots 互逆；走 ONNX 图的 `z` 输出（不是 .pt），保证与生产同源。
    `TraceRuntime.infer` 的返回里没有 z，所以这里直接组 feed 跑图。
    实体数 > MAX_ENT 或类型未知 → None（不猜）。

    sem / out（2026-12-05 加）：`sem` 是动作语义（ActionSem 或
    (eff,sel,arg) 三元组），给了就按该动作前向；`out="next"` 取动作条件化的
    next 输出（夜班读出的训练输入必须是 W 的 next，不是状态 z——
    z→z_next 的线性映射永远打不过 W 自己的 next，实测 cos 0.84 vs 0.96）。
    """
    if not slots or len(slots) > MAX_ENT:
        return None
    sz = int(SIZE.get(str(world or ""), WINDOW))
    den = float(max(1, sz - 1))
    gid = int(GID.get(str(world or ""), -1))
    try:
        from .predictor import OnnxPredictor
        p = OnnxPredictor()
        if not p.available():
            return None
        from . import trace_runtime as _tr
        if _tr.active_model_version() == "v4":
            return _encode_slots_v4(slots, world, sem, out)
        sess = p.rt.session()
    except Exception:
        return None

    try:
        s = np.zeros((1, MAX_ENT, FEAT), dtype=np.float32)
        m = np.zeros((1, MAX_ENT), dtype=np.float32)
        for j, row in enumerate(slots):
            if not isinstance(row, (list, tuple)) or len(row) < 3:
                return None
            t, x, y = int(row[0]), float(row[1]), float(row[2])
            if not (0 <= t < len(TYPES)):
                return None
            s[0, j, t] = 1.0
            s[0, j, len(TYPES)] = x / den
            s[0, j, len(TYPES) + 1] = y / den
            for c in range(3):
                if len(row) > 3 + c:
                    s[0, j, len(TYPES) + 2 + c] = float(row[3 + c]) / ATTR_SCALE
            m[0, j] = 1.0
        eff = sel = arg = 0
        if sem is not None:
            try:
                if hasattr(sem, "ids"):
                    eff, sel = sem.ids()
                    arg = int(round(float(getattr(sem, "arg1", 0.0) or 0.0)))
                elif isinstance(sem, (tuple, list)) and len(sem) >= 3:
                    eff, sel, arg = int(sem[0]), int(sem[1]), int(sem[2])
            except Exception:                           # noqa: BLE001
                eff = sel = arg = 0
        enc = {"s": s, "m": m, "eff": np.array([eff], np.int64),
               "sel": np.array([sel], np.int64), "arg": np.array([arg], np.int64),
               "avail": np.ones((1, 9), np.float32),
               "sz": np.array([sz], np.int64), "gid": np.array([gid], np.int64),
               "g": grid_from_slots(s[0], m[0])[None, ...]}
        feed = {}
        for inp in sess.get_inputs():
            n = inp.name
            if n in enc:
                feed[n] = enc[n]
            elif n == "sz":
                feed[n] = np.array([sz], np.int64)
            elif n == "gid":
                feed[n] = np.array([gid], np.int64)
            elif n == "g":
                feed[n] = grid_from_slots(s[0], m[0])[None, ...]
            else:
                return None
        raw = sess.run(None, feed)
        outs = {o.name: v for o, v in zip(sess.get_outputs(), raw)}
        z = outs.get(str(out))
        return None if z is None else np.asarray(z, dtype=np.float32)
    except Exception:
        return None


def encode_dungeon(st: dict, sem: Any = None, aid: str = "",
                   affordances=None,
                   offset: tuple[int, int] | None = None) -> dict:
    """dungeon 状态 → W 的输入。

    st     = dungeon._load(k) 的返回（map/player/golds/monster/portal/mhp）
    sem    = core.world.action.ActionSem；None 时按 none/none（等于闭眼）
    aid    = 动作原文，只用于记录
    offset = 显式窗口原点；None 时以 agent 为中心（单步预测用）。
             **多步/对照评估必须传同一个 offset**：窗口跟着 agent 走会让
             同一状态在 t 与 t+1 处于不同坐标系，latent 检索会假性归零。

    返回 {s,m,eff,sel,arg,avail,offset,meta,stats}；s=(1,12,15) float32。
    """
    m = st.get("map") or {}
    px, py = m.get("player") or (0, 0)
    px, py = int(px), int(py)
    ox, oy = (int(offset[0]), int(offset[1])) if offset is not None \
        else (px - HALF, py - HALF)

    def rel(x: int, y: int) -> tuple[int, int]:
        return int(x) - ox, int(y) - oy

    def inside(rx: int, ry: int) -> bool:
        return 0 <= rx < WINDOW and 0 <= ry < WINDOW

    ents: list[tuple] = []          # (type_id, x, y, a1, a2, a3)
    # 1) 必留：玩家、传送门、怪物、金币（裁剪内）
    ents.append((TYPE_ID["agent"], *rel(px, py), 0.0, 0.0, 0.0))
    portal = m.get("portal")
    if portal:
        r = rel(*portal)
        if inside(*r):
            ents.append((TYPE_ID["goal"], *r, 0.0, 0.0, 0.0))
    monster = m.get("monster")
    if monster:
        r = rel(*monster)
        if inside(*r):
            # 怪物血量塞进 a1（0..8 的粗档），让 W 至少看到“这只还剩多少”
            hp = int(st.get("mhp") or 0)
            ents.append((TYPE_ID[_MAP_TYPE["monster"]], *r,
                         float(min(8, max(0, hp // 10))), 0.0, 0.0))
    for g in m.get("golds") or []:
        r = rel(*g)
        if inside(*r):
            ents.append((TYPE_ID["coin"], *r, 0.0, 0.0, 0.0))

    # 2) 墙：一步能撞到的（曼哈顿 1）无条件保留，其余按距离近的补位。
    #    解码的 translate 只查目标格；漏掉邻墙会把“撞墙”预测成“走进去”。
    walls = []
    for w in m.get("walls") or []:
        r = rel(*w)
        if inside(*r):
            walls.append((_manhattan(r, (HALF, HALF)), r))
    walls.sort(key=lambda t: (t[0], t[1]))
    for dist, r in walls:
        ents.append((TYPE_ID["wall"], *r, 0.0, 0.0, 0.0))

    n_total = len(ents)
    s0, m0 = encode_entities(ents)          # canon + 截断 + 归一化（训练同源）
    s = s0[None, ...]
    mask = m0[None, ...]

    eff = int(EFFECT_ID.get(getattr(sem, "effect", "none"), 0))
    sel = int(SELECTOR_ID.get(getattr(sem, "selector", "none"), 0))
    arg = int(round(float(getattr(sem, "arg1", 0.0) or 0.0)))
    # coord 选择器：在 3×3 桶里补目标位置（agent 恒在窗口中心 = 桶 4）。
    if sel == SELECTOR_ID["coord"]:
        tgt = (HALF, HALF)
        if eff == EFFECT_ID["toggle"] and monster:
            r = rel(*monster)
            if inside(*r):
                tgt = r
        arg = _bucket(*tgt)
    arg = max(0, min(8, arg))

    n_kept = int(m0.sum())
    meta = {"schema": "v1", "world": "dungeon",
            "unknown_action": bool(eff == 0 and sel == 0),
            "n_ent": n_kept, "truncated": bool(n_total > MAX_ENT)}
    return _attach_v4({
        "s": s,
        "m": mask,
        # 视网膜与训练生成器 dungeon 分支同源（_grid_of_slots：占用/类型/属性）
        "g": grid_from_slots(s[0], mask[0])[None, ...],
        "gid": np.array([-1], dtype=np.int64),      # 器官不认世界（gid 恒 -1）
        "eff": np.array([eff], dtype=np.int64),
        "sel": np.array([sel], dtype=np.int64),
        "arg": np.array([arg], dtype=np.int64),
        "avail": _avail_from(affordances, sem),
        "sz": np.array([WINDOW], dtype=np.int64),      # 7×7 裁剪 → 网格边长 7
        "offset": (ox, oy),
        "meta": meta,
        "stats": {"world": "dungeon", "action": str(aid),
                  "n_entities": n_total, "n_kept": n_kept,
                  "n_dropped": max(0, n_total - n_kept)},
    }, world="dungeon", ents=ents, size=WINDOW, aid=aid, sem=sem,
        affordances=affordances)


def _avail_from(affordances, sem) -> np.ndarray:
    """可用动作掩码：有 affordances 就按动作前缀映射；没有就退化为当前动作 one-hot。

    （旧实现恒 0——S/W 都靠这一位判断"这个世界能做什么"，恒 0 等于把这条信息丢了。）
    """
    mask = np.zeros((1, 9), dtype=np.float32)
    prefixes = {"move": "move", "pick": "remove", "attack": "toggle",
                "rest": "wait", "exit": "wait", "wait": "wait"}
    if affordances:
        for a in affordances:
            base = str((a or {}).get("id") or "").split(":")[0]
            v = prefixes.get(base)
            if v:
                mask[0, ACTION_ID[v]] = 1.0
    if not mask.any():
        eff = getattr(sem, "effect", "none") if sem is not None else "none"
        v = {"translate": "move", "remove": "remove", "toggle": "toggle",
             "place": "place", "swap": "swap", "stack": "place",
             "none": "wait"}.get(eff, "wait")
        mask[0, ACTION_ID[v]] = 1.0
    return mask


def grid_from_slots(s, m, size: int = WINDOW) -> np.ndarray:
    """槽位 → 15×15×3 视网膜（与 model._retina 的槽位回退**逐位一致**）。

    通道：占用 / 类型编号÷9 / 属性。没有实体表的世界（dungeon 裁剪）用它，
    保证部署时的视网膜语义与训练时喂进去的 g 相同。
    """
    s = np.asarray(s, dtype=np.float32)
    m = np.asarray(m, dtype=np.float32)
    n_t = len(TYPES)
    g = np.zeros((3, 15, 15), dtype=np.float32)
    occ = m > 0.5
    if not occ.any():
        return g
    typ = s[:, :n_t].argmax(-1).astype(np.float32) / 9.0
    attr = s[:, n_t + 2].astype(np.float32)
    cx = np.clip(np.rint(s[:, n_t] * 14).astype(np.int64), 0, 14)
    cy = np.clip(np.rint(s[:, n_t + 1] * 14).astype(np.int64), 0, 14)
    flat = (cy * 15 + cx)[occ]
    # 与训练生成器 `_grid_of_slots` 同语义：**后写覆盖**（不是 scatter_add 累加）。
    # 同一像素上两个实体时，训练数据是 1.0，累加会得 2.0 —— 训练/部署又不同源。
    for ch, val in ((0, np.ones_like(flat, dtype=np.float32)),
                    (1, (typ * occ)[occ]), (2, (attr * occ)[occ])):
        g[ch].reshape(-1)[flat] = val
    return g


def grid_from_entities(ents, size: int) -> np.ndarray:
    """实体表 → 15×15×3 视网膜（与 gen_multiverse_data._grid_of 同源）。

    通道：占用 / 己方（a1≤0.5）/ 对方（a1>0.5）。>12 实体的世界（gomoku）
    只有这条路能看全盘——12 个槽位放不下 225 个交叉点。
    """
    g = np.zeros((3, 15, 15), dtype=np.float32)
    den = float(max(1, int(size) - 1))
    for (t, x, y, a1, a2, a3) in ents or []:
        cx = int(round(float(x) * 14.0 / den))
        cy = int(round(float(y) * 14.0 / den))
        if 0 <= cx < 15 and 0 <= cy < 15:
            g[0, cy, cx] = 1.0
            if float(a1) > 0.5:
                g[2, cy, cx] = 1.0
            else:
                g[1, cy, cx] = 1.0
    return g


def ents_gomoku(st: dict) -> list:
    """gomoku 棋盘 → 实体表（与训练生成器同一投影：己方=1，对方=2）。"""
    return [(TYPE_ID["piece"], c, r, float(int(v) - 1), 0.0, 0.0)
            for r, row in enumerate(st.get("board") or [])
            for c, v in enumerate(row) if v]


def ents_sokoban(st: dict) -> list:
    """sokoban 状态 → 实体表（与训练生成器 `world_projection.ents_sokoban`
    逐位同源：坐标 clamp 到 0..6，类型 agent/wall/box/goal）。

    W 在 v42 数据里已经学过 sokoban（gid=5），但运行时一直没有编码器 →
    predictor 直接降级，器官在这个世界上是死的（2026-12-05 发现）。
    """
    def _c(v) -> float:
        try:
            return max(0.0, min(6.0, float(v)))
        except (TypeError, ValueError):
            return 0.0

    p = st.get("player") or [0, 0]
    out = [(TYPE_ID["agent"], _c(p[0]), _c(p[1]), 0.0, 0.0, 0.0)]
    out += [(TYPE_ID["wall"], _c(x), _c(y), 0.0, 0.0, 0.0)
            for x, y in st.get("walls") or []]
    out += [(TYPE_ID["box"], _c(x), _c(y), 0.0, 0.0, 0.0)
            for x, y in st.get("boxes") or []]
    out += [(TYPE_ID["goal"], _c(x), _c(y), 0.0, 0.0, 0.0)
            for x, y in st.get("targets") or []]
    return out


def encode_sokoban(st: dict, sem: Any = None, aid: str = "",
                   affordances=None) -> dict:
    """sokoban 状态 → W 的输入（sz=6，与训练数据的 SIZES 同源）。"""
    ents = ents_sokoban(st)
    s0, m0 = encode_entities(ents, size=SIZE["sokoban"])
    eff, sel, arg = _sem_ints(sem)
    n_kept = int(m0.sum())
    return _attach_v4({
        "s": s0[None, ...],
        "m": m0[None, ...],
        "g": grid_from_entities(ents, SIZE["sokoban"])[None, ...],
        "gid": np.array([-1], dtype=np.int64),      # 器官不认世界（gid 恒 -1）
        "sz": np.array([SIZE["sokoban"]], dtype=np.int64),
        "eff": np.array([eff], dtype=np.int64),
        "sel": np.array([sel], dtype=np.int64),
        "arg": np.array([arg], dtype=np.int64),
        "avail": _avail_from(affordances, sem),
        "offset": None,
        "meta": {"schema": "v1", "world": "sokoban",
                 "unknown_action": bool(eff == 0 and sel == 0),
                 "n_ent": n_kept, "truncated": bool(len(ents) > MAX_ENT)},
        "stats": {"world": "sokoban", "action": str(aid),
                  "n_entities": len(ents), "n_kept": n_kept,
                  "n_dropped": max(0, len(ents) - n_kept)},
    }, world="sokoban", ents=ents, size=SIZE["sokoban"], aid=aid, sem=sem,
        affordances=affordances)


def ents_farm(st: dict) -> list:
    """farm 状态 → 实体表（未见世界：gid=-1 → W 的零世界嵌入）。

    只放**影响下一拍**的两样东西，不做世界规则的复制：
      · 地块 tile(1,1)：a1=stage(0..3)（0 空 / 1 苗 / 2 长 / 3 熟），
        a2=watered(0/1)；
      · 钱袋 coin(2,2)：a1=round(balance/8) clamp 0..8（余粮只影响"能不能
        播种"，不是状态转移的主变量，粗粒度足够）。
    坐标固定：farm 没有空间结构，位置只是给视网膜一块稳定画布。
    """
    try:
        stage = int(st.get("stage") or 0)
    except (TypeError, ValueError):
        stage = 0
    try:
        bal = float(st.get("balance") or 0.0)
    except (TypeError, ValueError):
        bal = 0.0
    stage = max(0, min(3, stage))
    watered = 1 if st.get("watered") else 0
    coin = max(0, min(8, int(round(bal / 8.0))))
    return [(TYPE_ID["tile"], 1.0, 1.0, float(stage), float(watered), 0.0),
            (TYPE_ID["coin"], 2.0, 2.0, float(coin), 0.0, 0.0)]


def encode_farm(st: dict, sem: Any = None, aid: str = "",
                affordances=None) -> dict:
    """farm 状态 → W 的输入（sz=7，gid=-1：训练集里没有 farm）。"""
    ents = ents_farm(st)
    s0, m0 = encode_entities(ents, size=WINDOW)
    eff, sel, arg = _sem_ints(sem)
    n_kept = int(m0.sum())
    return _attach_v4({
        "s": s0[None, ...],
        "m": m0[None, ...],
        "g": grid_from_entities(ents, WINDOW)[None, ...],
        "gid": np.array([-1], dtype=np.int64),
        "sz": np.array([WINDOW], dtype=np.int64),
        "eff": np.array([eff], dtype=np.int64),
        "sel": np.array([sel], dtype=np.int64),
        "arg": np.array([arg], dtype=np.int64),
        "avail": _avail_from(affordances, sem),
        "offset": None,
        "meta": {"schema": "v1", "world": "farm", "unseen_world": True,
                 "unknown_action": bool(eff == 0 and sel == 0),
                 "n_ent": n_kept, "truncated": bool(len(ents) > MAX_ENT)},
        "stats": {"world": "farm", "action": str(aid),
                  "n_entities": len(ents), "n_kept": n_kept,
                  "n_dropped": max(0, len(ents) - n_kept)},
    }, world="farm", ents=ents, size=WINDOW, aid=aid, sem=sem,
        affordances=affordances)


def _sem_ints(sem) -> tuple[int, int, int]:
    eff = int(EFFECT_ID.get(getattr(sem, "effect", "none"), 0))
    sel = int(SELECTOR_ID.get(getattr(sem, "selector", "none"), 0))
    arg = max(0, min(8, int(round(float(getattr(sem, "arg1", 0.0) or 0.0)))))
    return eff, sel, arg


# ── V2b 主链 · v4 令牌帧（v354；契约 docs/契约-v4-四ONNX-2026-12-16.md §5）──
# 旧 `s/m`（12×15 网格）逐位不变；这里只**追加**四 ONNX 需要的令牌帧字段：
#   X[N,32] / mask[N] / Delta_O[N] / c_a[64]（N∈[2,256]，mask 1=有效）
# 实体键/值口径对齐训练 `gen_stream_v4._f1_one`；`size` 只做坐标归一化，无世界 ID。
# 训练同源实体投影见 `v4_entities.py`（通用路径 14 世界）；native 编码器
# （dungeon/gomoku/sokoban/farm）的实体表与训练逐位同源，直接复用。
_PREFIX_VERB = {
    "ms_move": "move", "sk_move": "move", "mv": "move",
    "sq_spot": "place", "cs_bucket": "place", "choice": "place",
    "pick": "place", "fill": "place", "expr": "place", "bid": "place",
    "q": "wait", "pass": "wait",
}
_EFFECT_VERB = {"translate": "move", "remove": "remove", "toggle": "toggle",
                "place": "place", "swap": "swap", "stack": "place",
                "none": "wait"}
_V4_TOKEN_STATE: dict = {}     # world -> {sig, prev, geom, frame, step}（跨拍一阶差分）
_V4_EPISODE: dict = {}
_V4_CTX: dict = {"step": None, "advance": True, "include_cont": False}   # 本次 encode 的拍号 / 是否推进 tracker / c_a v2


def v4_action_ca(aid: str = "", sem: Any = None, *, world: str = "",
                 affordances=None, include_cont: bool | None = None):
    """动作 → v4 `c_a[64]`（口径 = 训练 `gen_multiverse_data._verb_of` + `c_a_from_legacy`）。

    效果/选择器/参数取自 `sem`（世界声明的动作语义）；`verb` 先查 aid 前缀表，
    否则由效果映射（与训练同一张表）；wordchain 的 `link:` 参数 = 候选词序号（训练特例）。
    """
    from . import v4_tokens as _tk

    def _as_int(x) -> int:
        try:
            return int(round(float(x or 0.0)))
        except (TypeError, ValueError):
            return 0

    sem_l = sem
    if sem_l is None:                                      # 训练口径：无 sem 时查注册表
        try:
            from core.world.action import lookup
        except ImportError:                                # 测试里 core/ 直接在 sys.path 上
            from world.action import lookup
        try:
            sem_l = lookup(str(world or ""), str(aid or ""))
        except Exception:                                  # noqa: BLE001
            sem_l = None
    eff_name = getattr(sem_l, "effect", "none") if sem_l is not None else "none"
    eff = int(EFFECT_ID.get(eff_name, 0))
    sel_name = getattr(sem_l, "selector", "none") if sem_l is not None else "none"
    sel = int(SELECTOR_ID.get(sel_name, 0))
    arg = max(0, min(8, _as_int(getattr(sem_l, "arg1", 0.0)
                                if sem_l is not None else 0.0)))
    base = str(aid or "").split(":")[0]
    verb = _PREFIX_VERB.get(base) or _EFFECT_VERB.get(str(eff_name), "wait")
    if world == "wordchain" and base == "link":
        cands = [str(a.get("id")) for a in (affordances or [])
                 if str(a.get("id") or "").startswith("link:")]
        if aid in cands:
            arg = max(0, min(8, cands.index(aid)))
    use_cont = bool(_V4_CTX.get("include_cont", False)) if include_cont is None else bool(include_cont)
    cont = _tk.action_cont_v2(aid) if use_cont else ()
    return _tk.c_a_from_legacy(int(ACTION_ID.get(verb, ACTION_ID["wait"])),
                               eff, sel, arg, cont=cont)


def v4_note_episode(world: str, episode: str | None) -> None:
    """新 episode 边界：清该世界的上一拍实体几何（训练里换 ep → prev=None）。"""
    if not episode:
        return
    w = str(world or "")
    if _V4_EPISODE.get(w) == str(episode):
        return
    _V4_EPISODE[w] = str(episode)
    _V4_TOKEN_STATE.pop(w, None)


def v4_reset_tokens(world: str | None = None) -> None:
    """清空 v4 令牌跨拍状态（全清或单世界）。"""
    if world is None:
        _V4_TOKEN_STATE.clear()
        _V4_EPISODE.clear()
    else:
        _V4_TOKEN_STATE.pop(str(world), None)
        _V4_EPISODE.pop(str(world), None)


def artifact_write(k, scope: str, slot: int, vals, *,
                   pos: tuple[float, float] = (0.0, 0.0)) -> dict:
    """外部可写人工物槽（Niche Construction，最多 4 槽）：落 kv 供后续帧注入 X_t。"""
    import json as _json
    from . import v4_tokens as _tk
    sid = int(slot)
    if not (0 <= sid < _tk.MAX_ARTIFACTS):
        raise ValueError(f"artifact slot must be in 0..{_tk.MAX_ARTIFACTS - 1}")
    v3 = [float(x) for x in (list(vals) + [0.0, 0.0, 0.0])[:3]]
    p2 = [float(x) for x in (list(pos) + [0.0, 0.0])[:2]]
    if not all(np.isfinite(v3)) or not all(np.isfinite(p2)):
        raise ValueError("artifact vals/pos must be finite")
    key = f"v4.artifacts.{str(scope or 'default')}"
    cur = {int(r["slot"]): r for r in artifact_read(k, scope)}
    rec = {"slot": sid, "vals": v3, "pos": p2}
    cur[sid] = rec
    rows = [cur[i] for i in sorted(cur)[:_tk.MAX_ARTIFACTS]]
    k.kv_set(key, _json.dumps(rows, ensure_ascii=False))
    return rec


def artifact_read(k, scope: str) -> list[dict]:
    """读取作用域内持久外部人工物槽列表（空/坏数据安全返回 []）。"""
    import json as _json
    key = f"v4.artifacts.{str(scope or 'default')}"
    try:
        rows = _json.loads(k.kv_get(key) or "[]")
        return [r for r in rows if isinstance(r, dict) and "slot" in r]
    except Exception:                                      # noqa: BLE001
        return []


def artifact_clear(k, scope: str) -> None:
    """清空作用域内外部人工物槽。"""
    k.kv_set(f"v4.artifacts.{str(scope or 'default')}", "[]")


def _v4_frame(world: str, ents, size: float, *, aid: str = "", sem: Any = None,
              affordances=None) -> dict:
    """实体元组表 + 动作 → v4 令牌帧 dict（X/mask/Delta_O/c_a，带批维 [1,...]）。

    同一 world 连续两拍用上一拍实体几何算一阶差分；同一状态重复编码（多候选
    预演）复用缓存帧。支持经 `_V4_CTX["artifacts"]` 注入 1–4 个外部人工物槽。
    """
    from . import v4_tokens as _tk
    ents = list(ents or [])
    arts = list(_V4_CTX.get("artifacts") or ())
    art_sig = tuple((int(a.get("slot", -1)),
                     tuple(round(float(x), 4) for x in (a.get("vals") or ())),
                     tuple(round(float(x), 4) for x in (a.get("pos") or ())))
                    for a in arts if isinstance(a, dict))
    sig = (float(size),
           tuple(tuple(float(v) for v in (tuple(e) + (0.0,) * 6)[:6])
                 for e in ents),
           art_sig)
    step = _V4_CTX.get("step")
    advance = bool(_V4_CTX.get("advance", True))
    st = _V4_TOKEN_STATE.get(world)
    same_sig = st is not None and st.get("sig") == sig
    same_step = (step is None or st is None or st.get("step") == step)
    if same_sig and same_step:
        frame = st["frame"]                      # 同拍多候选：复用
    else:
        prev = st.get("geom") if st is not None else None
        ent_dicts = _tk.entities_from_tuples(ents)
        if arts:
            ent_dicts = ent_dicts + _tk.artifact_entities(arts)
        frame = _tk.encode_entities(ent_dicts, size=float(size), prev=prev)
        if advance:
            _V4_TOKEN_STATE[world] = {"sig": sig, "prev": prev,
                                      "geom": frame.get("geom", {}),
                                      "frame": frame, "step": step}
    X, mask, delta_o = _tk.pad_min_n(frame)
    ca = v4_action_ca(aid, sem, world=world, affordances=affordances)
    keys = list(frame.get("keys") or [])
    if len(keys) < X.shape[0]:
        keys += [""] * (X.shape[0] - len(keys))     # pad 行（与 X 行对齐）
    return {"X": X[None].astype(np.float32, copy=False),
            "mask": mask[None].astype(np.float32, copy=False),
            "Delta_O": delta_o[None].astype(np.float32, copy=False),
            "c_a": ca[None].astype(np.float32, copy=False),
            "v4_keys": keys[:X.shape[0]]}


def _attach_v4(enc: dict, *, world: str, state: Any = None, ents=None,
               size: float = WINDOW, aid: str = "", sem: Any = None,
               affordances=None) -> dict:
    """给 enc 追加 v4 令牌帧字段（失败不破坏旧字段；缺 X 时 dispatcher 照旧回退）。"""
    try:
        from . import v4_entities as _ve
        ents_t, sz_t = None, float(size)
        if state is not None:
            try:
                ents_t = _ve.aligned_ents(str(world), state)
            except Exception:                              # noqa: BLE001
                ents_t = None
            if ents_t is not None:
                sz_t = float(SIZE.get(str(world), size))
        if ents_t is None:
            ents_t = list(ents or [])
        enc.update(_v4_frame(str(world), ents_t, sz_t, aid=aid, sem=sem,
                             affordances=affordances))
    except Exception:                                      # noqa: BLE001
        pass
    return enc


def encode_gomoku(st: dict, sem: Any = None, aid: str = "",
                  affordances=None) -> dict:
    """gomoku 状态 → W 的输入（全盘 15×15，不裁剪；sz=15 告诉模型网格边长）。"""
    ents = ents_gomoku(st)
    s0, m0 = encode_entities(ents, size=SIZE["gomoku"])
    eff, sel, arg = _sem_ints(sem)
    n_kept = int(m0.sum())
    return _attach_v4({
        "s": s0[None, ...],
        "m": m0[None, ...],
        "g": grid_from_entities(ents, SIZE["gomoku"])[None, ...],
        "gid": np.array([-1], dtype=np.int64),      # 器官不认世界（gid 恒 -1）
        "sz": np.array([SIZE["gomoku"]], dtype=np.int64),
        "eff": np.array([eff], dtype=np.int64),
        "sel": np.array([sel], dtype=np.int64),
        "arg": np.array([arg], dtype=np.int64),
        "avail": _avail_from(affordances, sem),
        "offset": None,
        "meta": {"schema": "v1", "world": "gomoku",
                 "unknown_action": bool(eff == 0 and sel == 0),
                 "n_ent": n_kept, "truncated": bool(len(ents) > MAX_ENT)},
        "stats": {"world": "gomoku", "action": str(aid),
                  "n_entities": len(ents), "n_kept": n_kept,
                  "n_dropped": max(0, len(ents) - n_kept)},
    }, world="gomoku", ents=ents, size=SIZE["gomoku"], aid=aid, sem=sem,
        affordances=affordances)


def encode(state: dict, action: str = "", world: str = "dungeon",
           sem: Any = None, offset: tuple[int, int] | None = None,
           affordances=None, *, step=None, tokens_advance: bool = True,
           artifacts=None, include_cont: bool = False) -> dict:
    """唯一的编码入口：专属编码器优先，其余世界走**通用实体投影**。

    `step` / `tokens_advance` 只影响 v4 令牌的跨拍差分 tracker（见 `_v4_frame`）；
    `artifacts` 可注入 1–4 个外部人工物槽（Niche Construction）到 `X_t` 中；
    `include_cont=True` 启用 `v4_tokens.action_cont_v2` 无折叠连续动作参数。
    """
    _V4_CTX["step"] = step
    _V4_CTX["advance"] = bool(tokens_advance)
    _V4_CTX["artifacts"] = artifacts
    _V4_CTX["include_cont"] = bool(include_cont)
    try:
        return _encode_dispatch(state, action, world, sem, offset, affordances)
    finally:
        _V4_CTX["step"] = None
        _V4_CTX["advance"] = True
        _V4_CTX["artifacts"] = None
        _V4_CTX["include_cont"] = False


def _encode_dispatch(state: dict, action: str, world: str, sem: Any,
                     offset: tuple[int, int] | None, affordances) -> dict:
    """编码分派（原 `encode` 主体，行为逐位不变）。

    2026-12-06 改造（器官通用化）：
      · 以前这里是「按世界名分派 + 白名单」，不在 SCORED 的世界直接抛错 ——
        等于器官只对见过的游戏生效，违背「器官通用、差异只在适配器」。
      · 现在专属编码器（dungeon/gomoku/sokoban/farm，带视网膜与坐标桶）仍优先；
        其余世界只要 `trace_entities` 能投影出实体，就走通用路径**参与**。
      · 器官永远不吃世界身份：`gid` 一律 -1（零世界嵌入），见 trace_runtime。

    predictor 会捕获 `AdapterError` 并降级（M1 的失败路径），调用方不需要 try。
    """
    from . import trace_entities as _te

    world = str(world or "")
    if not isinstance(state, dict) or not state:
        raise AdapterError(f"{world}: state 不是 dict 或为空")
    if world == "dungeon" and isinstance(state.get("map"), dict):
        return encode_dungeon(state, sem, str(action or ""), offset=offset,
                              affordances=affordances)
    if world == "gomoku" and "board" in state:
        return encode_gomoku(state, sem, str(action or ""),
                             affordances=affordances)
    if world == "sokoban" and "boxes" in state:
        return encode_sokoban(state, sem, str(action or ""),
                              affordances=affordances)
    if world == "farm" and "stage" in state and "balance" in state:
        return encode_farm(state, sem, str(action or ""),
                           affordances=affordances)
    fn = _te.ENTITIES.get(world)
    if fn is None:
        raise AdapterError(f"{world}: 没有实体投影（该世界不是本地状态机？）")
    return encode_generic(state, fn, world, sem, str(action or ""),
                          affordances=affordances)


def encode_generic(state: dict, fn, world: str, sem: Any = None,
                   action: str = "", affordances=None) -> dict:
    """通用路径：世界自己的实体投影 → 统一槽位 → 与专属路径同形的 enc。

    与 `encode_farm` 同构（s/m/g/eff/sel/arg/avail/sz/stats），只是实体由
    `trace_entities.ENTITIES[world]` 给。**gid 固定 -1**：器官不认世界。
    """
    ents = list(fn(state) or [])
    # 棋盘大小由状态自己给（规则卡游戏 9/19 路）；没有就按注册表默认。
    # 坐标按真实大小归一化；喂给 W 的 sz 封顶 15（W 的视网膜/训练上限），
    # 视网膜本身始终是 15×15，19 路只是缩放——器官照样参与，不拒绝。
    try:
        real_sz = int(state.get("cols") or state.get("rows")
                      or SIZE.get(str(world or ""), WINDOW))
    except (TypeError, ValueError):
        real_sz = int(SIZE.get(str(world or ""), WINDOW))
    real_sz = max(2, real_sz)
    sz = min(15, real_sz)
    s0, m0 = encode_entities(ents, size=real_sz)
    eff = int(EFFECT_ID.get(getattr(sem, "effect", "none"), 0))
    sel = int(SELECTOR_ID.get(getattr(sem, "selector", "none"), 0))
    arg = int(round(float(getattr(sem, "arg1", 0.0) or 0.0)))
    arg = max(0, min(8, arg))
    n_kept = int(m0.sum())
    return _attach_v4({
        "s": s0[None, ...],
        "m": m0[None, ...],
        "g": grid_from_slots(s0, m0)[None, ...],
        # 器官不认世界：零世界嵌入（与 S/O 训练口径一致）
        "gid": np.array([-1], dtype=np.int64),
        "eff": np.array([eff], dtype=np.int64),
        "sel": np.array([sel], dtype=np.int64),
        "arg": np.array([arg], dtype=np.int64),
        "avail": _avail_from(affordances, sem),
        "sz": np.array([sz], dtype=np.int64),
        "offset": None,
        "meta": {"schema": "generic", "world": str(world),
                 "n_ent": n_kept, "board": real_sz,
                 "truncated": bool(len(ents) > MAX_ENT)},
        "stats": {"world": str(world), "action": str(action),
                  "n_entities": len(ents), "n_kept": n_kept,
                  "board_size": real_sz,
                  "n_dropped": max(0, len(ents) - MAX_ENT)},
    }, world=str(world), state=state, ents=ents, size=real_sz,
        aid=str(action), sem=sem, affordances=affordances)


# ── 解码：W 的输出 → 预测的下一步实体 ────────────────────────
def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / max(1e-12, float(e.sum()))


def decode(out: dict, s: np.ndarray, m: np.ndarray,
           eff: int, sel: int, arg: int, sz: int = WINDOW) -> dict:
    """复刻 model.decode 的可移植子集（batch=1）。

    只覆盖第 3 步需要的路径：translate / swap / toggle 原语 + 神经回退。
    place 分支是 TicTacToe 专用（要 tile 且 cell 只有 9 类），这里不实现；
    stack 需要 Hanoi 的柱子语义，同样回退神经。
    """
    s = np.asarray(s, dtype=np.float32)[0]
    m = np.asarray(m, dtype=np.float32)[0]
    n = len(TYPES)
    me = s.shape[0]

    def arr(name: str) -> np.ndarray:
        return np.asarray(out[name], dtype=np.float32)

    cur_t = s[:, :n].argmax(-1)
    cur_t = np.where(m > 0.5, cur_t, EMPTY)
    # 坐标编码是 x/(sz-1)（多世界）；解码必须用同一个分母，否则 15×15 世界
    # 的坐标会被硬压到 7×7（gomoku 的“新格”全挤在左上角）。
    den = max(1, int(sz) - 1)
    cur_x = np.clip(np.rint(s[:, n] * den).astype(np.int64), 0, den)
    cur_y = np.clip(np.rint(s[:, n + 1] * den).astype(np.int64), 0, den)
    cur_a = np.clip(np.rint(s[:, n + 2:n + 2 + N_ATTR] * 8).astype(np.int64), 0, 8)

    base = np.stack([cur_t, cur_x, cur_y,
                     cur_a[:, 0], cur_a[:, 1], cur_a[:, 2]], -1).astype(np.float32)
    base[cur_t == EMPTY, 1:] = 0.0

    # 神经回退（与 model.decode 同序：先 type，再 dx/dy/attr）
    lt = arr("type")[0]
    t = lt.argmax(-1)
    nonempty_best = lt[:, :EMPTY].max(-1)
    bad = (m > 0.5) & (t == EMPTY) & (lt[:, EMPTY] < nonempty_best + 2.0)
    t = np.where(bad, lt[:, :EMPTY].argmax(-1), t)
    t = np.where(m > 0.5, t, EMPTY)
    # 位移类别数 = 数组宽度（旧导出 7 档、29 档导出 29），零点在正中：
    # 与 model.decode 的 `argmax - DX_OFF` 同义，DX_OFF = SZ_MAX-1。
    off = arr("dx").shape[-1] // 2
    x = np.clip(cur_x + arr("dx")[0].argmax(-1) - off, 0, den)
    y = np.clip(cur_y + arr("dy")[0].argmax(-1) - off, 0, den)
    a = np.clip(np.rint(arr("attr")[0]), 0, 8).astype(np.float32)
    ag = arr("agate")[0]
    a = cur_a.astype(np.float32) + ag[:, None] * (a - cur_a.astype(np.float32))
    a = np.clip(np.rint(a), 0, 8)
    neural = np.stack([t, x, y, a[:, 0], a[:, 1], a[:, 2]], -1).astype(np.float32)
    neural[t == EMPTY, 1:] = 0.0

    # 指针（第 me 位是 none）
    ptr = arr("ptr")[0][:me + 1]
    p = int(np.argmax(ptr))
    p_ok = p < me and m[p] > 0.5
    # 指针 argmax 落在 none 位（越界）时置信度不再归零：取**有效范围内**
    # 的最大 softmax 概率。原实现给 0，400 拍实测所有 aid 的 w_conf
    # min=max=0，刀5 的 w_adjust 对全部候选同乘 0.85，数学上不可能改排序。
    # 只改置信度——指针本身不动，实体/坐标/primitive 与修改前逐位一致。
    _pv = _softmax(ptr[:me])
    conf = float(_pv[p]) if p < me else float(_pv.max())

    res = base.copy()
    primitive = "neural"

    if eff == EFFECT_ID["translate"] and p_ok and cur_t[p] == TYPE_ID["agent"]:
        dx, dy = DIRS[int(arg) % 4]
        nx, ny = int(cur_x[p]) + dx, int(cur_y[p]) + dy
        maxc = int(sz) - 1
        inb = 0 <= nx <= maxc and 0 <= ny <= maxc
        at = (cur_x == nx) & (cur_y == ny) & (m > 0.5)
        wall_hit = bool(np.any(at & (cur_t == TYPE_ID["wall"])))
        box_hit = bool(np.any(at & (cur_t == TYPE_ID["box"])))
        coin_hit = bool(np.any(at & (cur_t == TYPE_ID["coin"])))
        if inb and not wall_hit and not box_hit:
            res[p, 1], res[p, 2] = float(nx), float(ny)
            if coin_hit:
                cs = int(np.where(at & (cur_t == TYPE_ID["coin"]))[0][0])
                res[cs] = [float(EMPTY), 0.0, 0.0, 0.0, 0.0, 0.0]
            primitive = "translate"
    elif eff == EFFECT_ID["swap"] and p_ok:
        q = int(np.argmax(arr("anc")[0][:me + 1]))
        if q < me and m[q] > 0.5 and q != p:
            res[p, 1], res[p, 2], res[q, 1], res[q, 2] = \
                res[q, 1], res[q, 2], res[p, 1], res[p, 2]
            primitive = "swap"
    elif eff == EFFECT_ID["toggle"] and p_ok:
        res[p, 4] = 1.0 - res[p, 4]
        primitive = "toggle"

    if primitive == "neural":
        res = neural

    agent = None
    idx = np.where(res[:, 0] == float(TYPE_ID["agent"]))[0]
    if len(idx):
        agent = (int(round(float(res[idx[0], 1]))), int(round(float(res[idx[0], 2]))))

    cell_pred = None
    if "spatial" in out:                     # 15×15 下一拍占用 logits（新格）
        cell_pred = np.asarray(out["spatial"], dtype=np.float32)[0]
    z_lat = np.asarray(out["z"], dtype=np.float32)[0] if "z" in out else None
    next_lat = np.asarray(out["next"], dtype=np.float32)[0] if "next" in out else None
    return {
        "entities": res,
        "agent": agent,
        "reward": float(arr("rew").reshape(-1)[0]),
        "done": float(1.0 / (1.0 + np.exp(-float(arr("done").reshape(-1)[0])))),
        "confidence": conf,
        "primitive": primitive,
        "cell_pred": cell_pred,
        "z": z_lat,
        "next": next_lat,
    }


def crop_to_world(xy: tuple[int, int], offset: tuple[int, int]) -> tuple[int, int]:
    return int(xy[0]) + int(offset[0]), int(xy[1]) + int(offset[1])


def entities_to_text(slots: list, prev: list | None = None) -> str:
    """实体槽 → 结构化短句（任务书 §4.4 的 `entities_to_text`）。

    例：`agent(3,3)→(4,3); wall(4,6); coin(2,3)`。只用于影子表的 top3，
    不参与训练标签；稀疏格式与训练/导出一致（6 元组，无槽位号）。
    """
    pmap = {i: s for i, s in enumerate(prev or [])
            if isinstance(s, (list, tuple)) and len(s) >= 3}
    parts = []
    for i, s in enumerate(slots or []):
        if not isinstance(s, (list, tuple)) or len(s) < 3:
            continue
        tid, x, y = int(s[0]), int(s[1]), int(s[2])
        name = TYPES[tid] if 0 <= tid < len(TYPES) else "?"
        p = pmap.get(i)
        if name == "agent" and p is not None:
            px, py = int(p[1]), int(p[2])
            if (px, py) != (x, y):
                parts.append(f"agent({px},{py})→({x},{y})")
                if len(parts) >= 6:
                    break
                continue
        parts.append(f"{name}({x},{y})")
        if len(parts) >= 6:
            break
    return "; ".join(parts)
