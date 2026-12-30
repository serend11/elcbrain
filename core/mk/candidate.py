"""并行候选场（规模演进 E2，2026-11-28）—— 第二条价值估计路，只做补位。

是什么（压缩评审报告 §7 E2、§5.1）：表格 Q 对没见过的 (s,a) 只会给一个常数
（乐观初值）。这里在不建值矩阵、不用 BGE 码的前提下，给「没见过的 (s,a)」
一个**有依据**的估计：

  主路  计数转移模型（复用 `plan.Model`，≤ `plan.MAX_EDGES` 条边）
        + numpy **一次线性求解**（策略迭代：解 (I−γP^π)V = r^π，几百个状态
        毫秒级）→ 模型已知 (s,a) 的解析值；
        模型也不知道的 (s,a) → R-MAX 式**乐观初值**（`tdlearn.OPTIMISTIC_INIT`）。
  辅路  线性 TD 读出 V = w·x，w 是 512 维 float32 × 动作（16 KB 量级）。
        特征 = 状态键分词哈希：`g:1|d:-10|w:0101|m:0` 按 `|` 切成 token，
        每个 token 稳定哈希到 2 个位置 → 稀疏二值 x。共享 token 的未见状态
        因此能借用已见状态的值——这是泛化的**唯一载体**（哈希保留了特征的
        邻接与重合；随机码近似正交，没有这个载体，所以不用）。

为什么只补位（残差修正表原则，`cards.py` 的 residual 臂）：表格 Q 命中时
候选场**不参与**（`v = Q[s,a] if known else candidate_value`）。表格是学到的
事实，候选场只是「没学过时的猜测」——猜测不许覆盖事实。

纪律：
  · **没有开关**（2026-11-29 起常开）：只有在表格 Q 没有该 (s,a) 时才被问，
    有经验时一行代码都不参与；`_cand_value` 出错退回乐观初值并留 organ_error。
  · 读出只在该动作的 TD 历史支持得住这个状态时才用（活跃位至少一半被
    更新过）；否则退回乐观初值——「不编造经验」。置换对照靠的就是这条：
    特征下标打乱后，未见状态的活跃位不再落在更新过的位置上 → 初值。
  · `candidate.dim` 默认 512；持久化到 kv `candidate.field.<world>`
    （w + touched + 计数模型，约几十 KB，每次求解后落一次）。
  · 多候选：不重写，直接 `plan.tot`（depth=2、breadth=2），见 `Field.tree`。
"""
from __future__ import annotations

import json
import zlib

import numpy as np

from . import plan
from .tdlearn import OPTIMISTIC_INIT

DIM_KEY = "candidate.dim"
FIELD_PREFIX = "candidate.field."
DEFAULT_DIM = 512
MIN_DIM, MAX_DIM = 64, 4096
GAMMA = 0.9              # 与 dungeon 的 tdlearn gamma 一致（值要能和 Q 同尺度替换）
MAX_TOKENS = 5           # 旧键 4 段 g/d/w/m；dungeon.mapkey 开时多一段 k:
TOKEN_BITS = 2           # 每个 token 占 2 个位置（普通键 = 8 个活跃位）
TD_LR = 0.3
SOLVE_EVERY = 20         # 每多少次观测做一次求解并落盘
POLICY_STEPS = 10        # 策略迭代上限（通常 2–4 步收敛）
MAX_SOLVE_STATES = 1200  # 超过就不解：n×n 线性方程的成本是 n³，宁可退回读出
SUPPORT_MIN = 0.5        # 活跃位至少一半被 TD 更新过，读出才算「有依据」


def dim(k) -> int:
    try:
        d = int(float(k.kv_get(DIM_KEY) or DEFAULT_DIM))
    except (TypeError, ValueError):
        return DEFAULT_DIM
    return max(MIN_DIM, min(MAX_DIM, d))


# ────────────────────────── 特征 ──────────────────────────
def tokens(s_key: str) -> list[str]:
    """状态键分词：按 `|` 切。`k:<指纹>` 段也当一个 token（地图隔离跟着键走）。"""
    return [t for t in str(s_key or "").split("|") if t][:MAX_TOKENS]


def _pos(tok: str, salt: int, d: int) -> int:
    # crc32：稳定（跨进程、跨版本）、零依赖、足够分散——不是密码学用途。
    return zlib.crc32(f"{tok}|{salt}".encode("utf-8")) % d


def feature_idx(s_key: str, d: int = DEFAULT_DIM, perm=None) -> list[int]:
    """活跃位下标（去重、保序）。`perm` = 长度 d 的置换数组（置换对照用）。"""
    out: list[int] = []
    for t in tokens(s_key):
        for salt in (1, 2):
            i = _pos(t, salt, d)
            if i not in out:
                out.append(i)
    if perm is not None:
        seen: list[int] = []
        for i in out:
            j = int(perm[i])
            if j not in seen:
                seen.append(j)
        out = seen
    return out


def features(s_key: str, d: int = DEFAULT_DIM, perm=None) -> np.ndarray:
    """稀疏二值 x（稠密存放，float32；2 KB）。"""
    x = np.zeros(d, dtype=np.float32)
    x[feature_idx(s_key, d, perm)] = 1.0
    return x


# ────────────────────────── 场 ──────────────────────────
class Field:
    """一个世界的候选场：计数模型 + 解析值表 + 线性读出。"""

    def __init__(self, dim: int = DEFAULT_DIM, gamma: float = GAMMA, perm=None):
        self.dim = int(dim)
        self.gamma = float(gamma)
        self.perm = perm              # 置换对照：只在实验里设，不持久化
        self.w: dict[str, np.ndarray] = {}        # 动作 → float32[dim]
        self.touched: dict[str, set] = {}         # 动作 → 被 TD 更新过的位
        self.model = plan.Model(self.gamma)
        self.Q: dict[str, float] = {}             # 解析值表 "s->a" → v（求解后才有）
        self.V: dict[str, float] = {}
        self.n = 0                                # 观测数
        self.solves = 0

    # ---------- 学习 ----------
    def observe(self, s, a, s2, r: float, terminal: bool = False) -> None:
        """把一手转移喂给计数模型。边数到上限时淘汰最不常用的 10%（有界）。"""
        if len(self.model.T) >= plan.MAX_EDGES and (s, a) not in self.model.T:
            edges = sorted(self.model.T.items(),
                          key=lambda kv: sum(kv[1].values()))
            for key, _ in edges[: max(1, len(edges) // 10)]:
                self.model.T.pop(key, None)
                self.model.R.pop(key, None)
        self.model.observe(s, a, s2, r, terminal=terminal)
        self.n += 1

    def td(self, s_key: str, action: str, target: float, lr: float = TD_LR) -> float:
        """线性 TD：w ← w + (lr/k)·(target − w·x)·x。返回更新后的读出。"""
        idx = feature_idx(s_key, self.dim, self.perm)
        if not idx:
            return 0.0
        w = self.w.get(action)
        if w is None:
            w = np.zeros(self.dim, dtype=np.float32)
            self.w[action] = w
        v = float(w[idx].sum())
        new = v + lr * (float(target) - v)
        w[idx] += np.float32(lr / len(idx)) * np.float32(float(target) - v)
        self.touched.setdefault(action, set()).update(idx)
        return new

    # ---------- 求解 ----------
    def solve(self, model=None, gamma=None) -> int:
        """一次线性求解：策略迭代，每步解 (I−γP^π)V = r^π（精确，不迭代 10 次近似）。

        返回写进解析值表的 (s,a) 数；状态太多或方程病态时不动表、返回 -1。
        只处理字符串状态键（dungeon 的键风格）。
        """
        m = self.model if model is None else model
        g = self.gamma if gamma is None else float(gamma)
        states = sorted(s for s in m.states() if isinstance(s, str))
        n = len(states)
        if n == 0 or n > MAX_SOLVE_STATES:
            return -1 if n else 0
        ix = {s: i for i, s in enumerate(states)}
        I: list[int] = []
        J: list[int] = []
        P: list[float] = []
        R: list[float] = []
        acts: dict[int, list] = {}                 # 状态下标 → [(动作, [边的行号]), …]
        for (s, a), dist in m.T.items():
            if not isinstance(s, str):
                continue
            tot = sum(dist.values())
            if not tot:
                continue
            rows: list[int] = []
            for s2, c in dist.items():
                rows.append(len(I))
                I.append(ix[s])
                J.append(ix[s2])          # states() 已含全部后继
                P.append(c / tot)
                R.append(m.mean_r(s, a))
            opts = acts.setdefault(ix[s], [])
            for o in opts:
                if o[0] == a:
                    o[1].extend(rows)
                    break
            else:
                opts.append((a, rows))
        if not I:
            return 0
        I = np.array(I, dtype=int)
        J = np.array(J, dtype=int)
        Pv = np.array(P, dtype=np.float64)
        Rv = np.array(R, dtype=np.float64)
        # 终止状态的 V 恒为 0：方程里换成单位行（V_终 = 0）
        fixed = np.array([s in m.terminal for s in states])
        V = np.zeros(n)
        cur = {i: opts[0][0] for i, opts in acts.items()}
        eye = np.eye(n)
        diag = np.arange(n)
        try:
            q_edge = Rv.copy()
            for _ in range(POLICY_STEPS):
                rows_by_state = {i: dict(acts[i])[cur[i]] for i in cur}
                rows = np.concatenate([r for r in rows_by_state.values()])
                A = eye.copy()
                np.add.at(A, (I[rows], J[rows]), -g * Pv[rows])
                A[np.ix_(fixed, diag)] = 0.0
                A[fixed, fixed] = 1.0
                b = np.zeros(n)
                np.add.at(b, I[rows], Rv[rows] * Pv[rows])
                V = np.linalg.solve(A, b)
                q_edge = Rv + g * Pv * V[J]
                new = {i: max(acts[i], key=lambda o: float(q_edge[o[1]].sum()))[0]
                       for i in cur}
                same = all(new[i] == cur[i] for i in cur)
                cur = new
                if same:
                    break
        except np.linalg.LinAlgError:
            return -1
        self.Q = {f"{states[i]}->{a}": round(float(q_edge[rows].sum()), 6)
                  for i, opts in acts.items() for a, rows in opts}
        self.V = {s: round(float(V[ix[s]]), 6) for s in states}
        self.solves += 1
        return len(self.Q)

    # ---------- 读出 ----------
    def _readout(self, s_key: str, action: str):
        """线性读出；TD 历史支持不住（活跃位过半没更新过）→ None（不编造）。"""
        idx = feature_idx(s_key, self.dim, self.perm)
        w = self.w.get(action)
        t = self.touched.get(action)
        if not idx or w is None or not t:
            return None
        if sum(1 for i in idx if i in t) < SUPPORT_MIN * len(idx):
            return None
        return float(w[idx].sum())

    def value(self, s_key: str, action: str) -> float:
        """候选值：解析表（模型已知）> 线性读出（token 支持得住）> 乐观初值。"""
        v = self.Q.get(f"{s_key}->{action}")
        if v is not None:
            return float(v)
        r = self._readout(s_key, action)
        return OPTIMISTIC_INIT if r is None else r

    def tree(self, s0, depth: int = 2, breadth: int = 2) -> dict:
        """多候选：直接用 plan.tot（不重写）。值表按求解结果；没解过就是空表。"""
        return plan.tot(self.Q, self.model, s0, depth=depth, breadth=breadth,
                        gamma=self.gamma)

    # ---------- 持久化 ----------
    def to_dict(self) -> dict:
        return {"dim": self.dim, "gamma": self.gamma, "n": self.n,
                "solves": self.solves,
                "w": {a: np.round(v, 5).tolist() for a, v in self.w.items()},
                "touched": {a: sorted(t) for a, t in self.touched.items()},
                "model": plan.dump(self.model)}

    @classmethod
    def from_dict(cls, data: dict) -> "Field":
        data = data or {}
        d = int(data.get("dim") or DEFAULT_DIM)
        f = cls(dim=max(MIN_DIM, min(MAX_DIM, d)),
                gamma=float(data.get("gamma") or GAMMA))
        try:
            f.w = {str(a): np.array(v, dtype=np.float32)[: f.dim]
                   for a, v in (data.get("w") or {}).items()
                   if len(v) == f.dim}
            f.touched = {str(a): {int(i) for i in t if 0 <= int(i) < f.dim}
                         for a, t in (data.get("touched") or {}).items()}
            f.model = plan.load(data.get("model") or {})
        except Exception:                                  # noqa: BLE001
            f.w, f.touched, f.model = {}, {}, plan.Model(f.gamma)
        f.n = int(data.get("n") or 0)
        f.solves = int(data.get("solves") or 0)
        return f


# ────────────────────────── 存取 ──────────────────────────
def _key(k, world: str | None = None) -> str:
    wid = str(world or k.kv_get("world.id") or "main")
    return f"{FIELD_PREFIX}{wid}"


def save(k, f: Field, world: str | None = None) -> int:
    try:
        k.kv_set(_key(k, world), json.dumps(f.to_dict(), ensure_ascii=False))
        return len(f.Q)
    except Exception:
        return -1


def load(k, world: str | None = None) -> Field | None:
    try:
        raw = k.kv_get(_key(k, world))
        return Field.from_dict(json.loads(raw)) if raw else None
    except Exception:
        return None


def get(k) -> Field:
    """本内核当前的场：内存里有就用，没有就从 kv 读，再没有就新建（不落盘）。"""
    wid = str(k.kv_get("world.id") or "main")
    hit = getattr(k, "_cand_field", None)
    if hit is not None and hit[0] == wid:
        return hit[1]
    f = load(k, wid) or Field(dim=dim(k))
    try:
        k._cand_field = (wid, f)
    except Exception:
        pass
    return f
