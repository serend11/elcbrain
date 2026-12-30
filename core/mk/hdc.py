"""HDC 向量符号：绑定/捆绑/解绑的结构恢复（阶段34，路径②）。

理论（蓝图第 7 项路径②，对应第二层差距"跨域隐喻做不了"的最小解药）：
  Kanerva 2009《Hyperdimensional Computing》、Plate 1995 HRR（Holographic
  Reduced Representation）——高维随机向量上的三个算子：
    bind    循环卷积：把两个符号**绑成一个新符号**（与两者都不相似）
    bundle  逐元素相加：把多个符号**叠成一个集合**（与每个成员相似）
    unbind  循环相关（bind 的近似逆）：从复合结构里**取回**某个角色的填充
  性质（本模块的验收就测这几条）：
    · 准正交：随机原子向量两两余弦 ≈ 0（维度越高越干净）
    · 可逆：unbind(bind(a,b), a) ≈ b
    · 容量：bundle 里塞 N 对绑定后仍能解出——**容量由维度决定**（不是无限）
    · 结构：role-filler 绑定后，"客户=甲、项目=乙" 与 "客户=乙、项目=甲"
      是两个完全不同的记录——这正是词面池（var 池）分不清的干扰。

与邻居的分工（谁解决什么）：
  abstraction.complete  按上下文词查 var 池——跨实例混池，干扰下会错
  本模块                逐**实例**编码结构，解绑恢复——干扰下仍能区分
  验收（蓝图）：结构恢复任务上胜过槽位替换基线（var 池多数类），
  并诚实报告容量上限（bundle 太多对就解不出来——这是维度决定的物理事实）。

零 LLM、纯函数、不写库：向量由 token 的 sha 确定性生成（跨进程可复现，
不是随机状态）。依赖 numpy（栈里已有：induct/retrieval），FFT 卷积 O(D log D)。
"""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache

import numpy as np

DIM = 2048                 # 默认维度：容量足够解 5-10 对，成本可忽略


def _seed(token: str) -> int:
    h = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return int(h[:16], 16)


@lru_cache(maxsize=8192)
def _atom_cached(token: str, dim: int) -> tuple:
    """确定性原子向量（单位化）。返回 tuple 以便缓存（只读约定）。"""
    rng = np.random.default_rng(_seed(f"{token}|{dim}"))
    v = rng.standard_normal(dim)
    n = float(np.linalg.norm(v)) or 1.0
    return tuple(float(x) / n for x in v)


def atom(token: str, dim: int = DIM) -> np.ndarray:
    """token → 高维单位向量。同一 token 永远同一向量（跨进程可复现）。"""
    return np.asarray(_atom_cached(token, dim), dtype=np.float64)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """循环卷积：把两个符号绑在一起（与两者都近似不相似）。"""
    n = len(a)
    return _unit(np.fft.irfft(np.fft.rfft(a) * np.fft.rfft(b), n=n))


def unbind(c: np.ndarray, a: np.ndarray) -> np.ndarray:
    """循环相关：bind 的近似逆——从复合向量里取回被 a 绑定的东西。"""
    n = len(c)
    return _unit(np.fft.irfft(np.fft.rfft(c) * np.conj(np.fft.rfft(a)), n=n))


def bundle(vectors: list[np.ndarray]) -> np.ndarray:
    """逐元素相加 + 单位化：多个符号叠成一个集合（与每个成员相似）。"""
    if not vectors:
        raise ValueError("bundle 至少需要一个向量")
    return _unit(np.sum(vectors, axis=0))


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def encode(pairs: list[tuple[str, str]], dim: int = DIM) -> np.ndarray:
    """把 (role, filler) 对集合编码成一条记录：bundle(Σ bind(role, filler))。"""
    return bundle([bind(atom(r, dim), atom(f, dim)) for r, f in pairs])


def query(record: np.ndarray, role: str, candidates: list[str],
          dim: int = DIM, top: int = 3) -> list[tuple[str, float]]:
    """解绑一个角色，在候选填充里做 cleanup（最近邻）。"""
    v = unbind(record, atom(role, dim))
    scored = sorted(((c, cos(v, atom(c, dim))) for c in candidates),
                    key=lambda x: -x[1])
    return scored[:top]


def recover(pairs: list[tuple[str, str]], role: str, candidates: list[str],
            dim: int = DIM) -> dict:
    """结构恢复：给一条记录（部分观察），取回某个角色的填充。

    这是路径②的验收动作，对标 abstraction.complete 的 var 池检索。
    """
    rec = encode(pairs, dim)
    got = query(rec, role, candidates, dim, top=3)
    return {"role": role, "top": got[0][0] if got else None,
            "cos": round(got[0][1], 3) if got else None,
            "candidates": [(c, round(s, 3)) for c, s in got]}


# ---------------------------------------------------------------- 容量

def capacity(dim: int = DIM, n_pairs: int = 3, trials: int = 30,
             seed: int = 0, cand_pool: int = 12) -> dict:
    """bundle 容量：一条记录塞 n_pairs 对，解其中 1 个的命中率。

    维度就是容量（Kanerva）：D=64 时塞 10 对开始崩，D=2048 仍干净。
    返回 {hit_rate, mean_cos}，可做维度对比（诚实报告上限，不吹无限容量）。
    """
    rng = np.random.default_rng(seed)
    roles = [f"角色{i}" for i in range(max(4, n_pairs))]
    fillers = [f"填充{j}" for j in range(max(cand_pool, n_pairs * 2))]
    hits = 0
    coss = []
    for _ in range(trials):
        rs = list(rng.permutation(roles))[:n_pairs]
        fs = list(rng.choice(fillers, size=n_pairs, replace=False))
        pairs = list(zip(rs, fs))
        k = int(rng.integers(0, n_pairs))
        rec = encode(pairs, dim)
        got = query(rec, pairs[k][0], fillers, dim, top=1)
        coss.append(got[0][1])
        hits += 1 if got[0][0] == pairs[k][1] else 0
    return {"dim": dim, "pairs": n_pairs, "trials": trials,
            "hit_rate": round(hits / trials, 3),
            "mean_cos": round(sum(coss) / len(coss), 3)}


# ---------------------------------------------------------------- BSC
# 1024-bit 二进制超维（v4.1 §2.1 / V0 增量）。**旧 HRR 浮点 API 原封不动**
# （cli_cmds 的 hdc 子命令、bench/instruments/regions.py、test_v64/v191 都在用）。
# 表示：Python int，0 ≤ v < 2^dim；bind = XOR，bundle = 逐位多数（平票→0），
# 相似度 = 1 − 2·Hamming/dim ∈ [-1, 1]。确定性、纯位运算、无随机状态。

BSC_DIM = 1024


def _bsc_check(v: int, dim: int, name: str = "vector") -> int:
    iv = int(v)
    if iv < 0 or iv >= (1 << dim):
        raise ValueError(name + " out of range for dim=" + str(dim))
    return iv


def bsc_atom(token: str, dim: int = BSC_DIM) -> int:
    """token → 1024-bit 二进制原子。跨进程可复现（SHAKE-256 展开）。"""
    dim = int(dim)
    if dim < 8 or dim % 8:
        raise ValueError("BSC dim must be a positive multiple of 8")
    raw = hashlib.shake_256(
        ("bsc|" + str(dim) + "|" + str(token)).encode("utf-8")).digest(dim // 8)
    return int.from_bytes(raw, "little")


def bsc_bind(a: int, b: int, dim: int = BSC_DIM) -> int:
    """XOR 绑定（自逆）：bind(bind(a, b), a) == b。"""
    dim = int(dim)
    return _bsc_check(a, dim, "a") ^ _bsc_check(b, dim, "b")


def bsc_bundle(vectors, dim: int = BSC_DIM) -> int:
    """逐位多数捆绑；偶数个向量平票 → 0（确定性，不掷随机）。"""
    dim = int(dim)
    items = [_bsc_check(v, dim) for v in vectors]
    if not items:
        raise ValueError("bsc_bundle 至少需要一个向量")
    if len(items) == 1:
        return items[0]
    n = len(items)
    out = 0
    for i in range(dim):
        ones = 0
        for v in items:
            ones += (v >> i) & 1
        if ones * 2 > n:
            out |= 1 << i
    return out


def bsc_hamming(a: int, b: int, dim: int = BSC_DIM) -> int:
    """汉明距离（POPCNT）。"""
    dim = int(dim)
    return (_bsc_check(a, dim, "a") ^ _bsc_check(b, dim, "b")).bit_count()


def bsc_sim(a: int, b: int, dim: int = BSC_DIM) -> float:
    """归一化相似度：1 − 2·Hamming/dim ∈ [-1, 1]。"""
    dim = int(dim)
    return 1.0 - 2.0 * bsc_hamming(a, b, dim) / float(dim)
