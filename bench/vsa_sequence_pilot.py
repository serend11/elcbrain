#!/usr/bin/env python3
"""E4 创新先导：VSA 顺序绑定——两种捆绑的容量边界（预注册）。

问题：E3 的序列记忆是 O(L) 对（A→B、B→C…）；10⁷ 规模下这是主要成本。
VSA（Plate 1995；HDC 2025 综述）给的是 O(1)：一条序列 = 一个超向量
    h = x0 ⊕ ρ(x1) ⊕ ρ²(x2) …（binding=XOR，bundle=OR 或 top-k）
查询「x_i 之后是什么」：u = h ⊕ ρ^i(x_i)，再 ρ^{-(i+1)} 解绑，cleanup 回码表。

两种捆绑的取舍（本先导要量的）：
  · bitmap：OR 捆绑，4096 位 = 512B/片段——位不丢，L 大也能解；
  · compressed：top-K（K=80，160B/片段）——省 3.2 倍，但计数全为 1 时
    top-k 会随机丢掉大半位，L 大时解绑失败。

预注册：D=4096、K=80、100 条序列；**全局 cleanup**（1000 条里认，不能只看
本序列）；判据 = 长度 3/10/30 的 next-item top-1 召回 ≥0.90 记为可用。

运行：python3 bench/vsa_sequence_pilot.py
输出：bench/results_vsa_pilot.json
"""
import json
import os
import sys

import numpy as np

D, K = 4096, 80
SHIFT = 7          # 置换步长（与 D 互素）


def _dense(c):
    v = np.zeros(D, dtype=bool)
    v[np.asarray(c, dtype=np.int64)] = True
    return v


def _rho(v, times=1):
    return np.roll(v, SHIFT * times)


def encode_or(seq):
    """位图 OR 捆绑：512B/片段。"""
    out = np.zeros(D, dtype=bool)
    for i, c in enumerate(seq):
        out |= _rho(_dense(c), i)
    return out


def encode_topk(seq, k=K):
    """压缩捆绑：计数后取 top-k（160B/片段）。"""
    s = np.zeros(D, dtype=np.int16)
    for i, c in enumerate(seq):
        s += _rho(_dense(c), i).astype(np.int16)
    return np.sort(np.argpartition(-s, k - 1)[:k]).astype(np.int32)


def decode_or(h, seq, i):
    u = np.asarray(h, dtype=bool) ^ _rho(_dense(seq[i]), i)
    return np.flatnonzero(np.roll(u, -SHIFT * (i + 1))).astype(np.int32)


def decode_topk(h, seq, i, k=K):
    hv = np.zeros(D, dtype=bool)
    hv[np.asarray(h, dtype=np.int64)] = True
    u = hv ^ _rho(_dense(seq[i]), i)
    back = np.roll(u, -SHIFT * (i + 1)).astype(np.int16)
    return np.sort(np.argpartition(-back, k - 1)[:k]).astype(np.int32)


def run(L, kind, rng, n_seq=40):
    seqs = [[np.sort(rng.choice(D, K, replace=False)).astype(np.int32) for _ in range(L)]
            for _ in range(n_seq)]
    base = []          # 全局 cleanup 池
    idx_of = []        # (seq, pos) → base 下标
    for sq in seqs:
        start = len(base)
        base.extend(sq)
        idx_of.append([start + j for j in range(L)])
    mat = np.stack(base)               # 向量化 cleanup：6000×80，别用 Python 集合
    hit = tot = 0
    for si, sq in enumerate(seqs):
        h = encode_or(sq) if kind == "bitmap" else encode_topk(sq)
        for i in range(L - 1):
            q = decode_or(h, sq, i) if kind == "bitmap" else decode_topk(h, sq, i)
            tot += 1
            if len(q) == 0:
                continue
            ov = np.isin(mat, q).sum(axis=1)
            hit += int(int(np.argmax(ov)) == idx_of[si][i + 1])
    return round(hit / max(1, tot), 3)


def main():
    rng = np.random.default_rng(11)
    out = {}
    for kind, lens in (("bitmap", (3, 10, 30, 60)), ("compressed", (3, 10, 30))):
        out[kind] = {}
        for L in lens:
            r = run(L, kind, rng)
            out[kind][f"L{L}"] = r
            print(f"{kind:11s} L={L:2d}  next-item top-1（全局 cleanup）= {r:.3f}")
    ok_b = all(out["bitmap"][f"L{n}"] >= 0.90 for n in (3, 10, 30))
    ok_c = all(out["compressed"][f"L{n}"] >= 0.90 for n in (3, 10, 30))
    out["verdict"] = {
        "bitmap_3_10_30": "可用" if ok_b else "存在上限",
        "compressed_3_10_30": "可用" if ok_c else "存在上限",
    }
    print("判据（3/10/30 ≥0.90）：", out["verdict"])
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_vsa_pilot.json")
    json.dump(out, open(p, "w"), ensure_ascii=False, indent=2)
    print("→", p)


if __name__ == "__main__":
    main()
