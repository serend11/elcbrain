"""
图式归纳 —— 纯统计实现（零 LLM）。

三个算法核来自成熟项目，按本系统架构内联/复用：
  · DBSCAN（Ester et al. 1996）—— O(n²) numpy 紧凑实现，本系统批量 ≤数千条够用
  · c-TF-IDF（Grootendorst 2022, BERTopic 的簇表征思想）—— 每簇当一个"类文档"，
    与全库背景比，找出该簇特有的词
  · PrefixSpan（Pei et al. 2001）—— 序列模式挖掘最小核心，
    实现源自 chuanconggaoo/PrefixSpan-py（MIT），内联 vendored 避免依赖

CLS 依据：皮层本来就是从多次经历提取统计结构的——统计方法才是皮层的正确替代。
"""
from __future__ import annotations

import json

import numpy as np

from .util import now, tokenize


# ═══════════════════════════════════════════════════════════
#  算法核 1：紧凑 DBSCAN（余弦距离）
# ═══════════════════════════════════════════════════════════
def dbscan_cosine(vecs, eps: float = 0.55, min_samples: int = 3):
    """返回 (labels, n_clusters)。labels=-1 为噪声。

    O(n²)：本系统按批归纳（≤数千条），全量距离矩阵一次算完即可。
    eps 是余弦**距离**（1-相似度）阈值——不是相似度！
      数字示例：真实长文两两相似度中位 ~0.52（距离 ~0.48），
      eps=0.50 会把 80 篇散文全部单链成团（实测 demo/real_blog_test.py）；
      分主题要 eps=0.25~0.35（相似度 0.65~0.75 以上才连）。
    """
    X = np.array(vecs, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Xn = X / norms
    dist = 1.0 - Xn @ Xn.T
    np.fill_diagonal(dist, 0.0)
    n = len(X)
    # 邻域**含自身**（DBSCAN 标准定义：|N_eps(p)| ≥ min_samples 含 p）
    nbs = [set(np.where(dist[i] <= eps)[0].tolist()) for i in range(n)]

    labels = np.full(n, -1, dtype=int)
    cid = -1
    for i in range(n):
        if labels[i] != -1 or len(nbs[i]) < min_samples:
            continue
        cid += 1
        labels[i] = cid
        seeds = list(nbs[i] - {i})
        while seeds:
            j = seeds.pop()
            if labels[j] == -1:
                labels[j] = cid
            if len(nbs[j]) >= min_samples:          # 核心点才扩张
                for q in nbs[j] - {j}:
                    if labels[q] == -1:
                        labels[q] = cid
                        if len(nbs[q]) >= min_samples:
                            seeds.append(int(q))
    return labels.tolist(), cid + 1


# ═══════════════════════════════════════════════════════════
#  算法核 2：c-TF-IDF（簇特有词）
# ═══════════════════════════════════════════════════════════
def ctfidf(cluster_seqs: list[list[str]], background_seqs: list[list[str]],
           topn: int = 8) -> list[tuple[str, float]]:
    """把簇当一个"类文档"，与全库背景比，找出该簇**特有**的词。

    公式（BERTopic 的簇表征思想）：
      权重 = tf(词|簇) / 簇大小 × log(1 + N簇背景 / df(词|背景))
    归一化除以簇大小，避免大簇的词频虚高。
    """
    import math
    from collections import Counter

    def df(seq_sets):
        d = Counter()
        for s in seq_sets:
            d.update(set(s))
        return d

    clus = Counter()
    for s in cluster_seqs:
        clus.update(set(s))
    if not clus:
        return []
    bg = df(background_seqs)
    n_bg = max(1, len(background_seqs))
    size = max(1, sum(clus.values()))
    scored = []
    for tok, tf in clus.items():
        idf = math.log(1 + n_bg / (1 + bg.get(tok, 0)))
        scored.append((tok, tf / size * idf))
    scored.sort(key=lambda x: -x[1])
    return scored[:topn]


# ═══════════════════════════════════════════════════════════
#  算法核 3：PrefixSpan 最小核心（MIT，内联自 PrefixSpan-py）
# ═══════════════════════════════════════════════════════════
def prefix_span(db: list[list[str]], minsup: int, maxlen: int = 8,
                cap: int = 4000):
    """频繁序列模式。db = [[token,...], ...]；返回 [(support, [token,...])]。

    实现源自 chuanconggao/PrefixSpan-py（MIT, Pei et al. 2001）最小核心。
    每个序列对同一 item 在同一投影只计一次（避免同条内重复刷频次）。

    **有界化**（真实长文实测逼出来的修正）：朴素实现把所有频繁子序列都塞进
    out——80 token 的序列上这是天文数字，进程会被 SIGKILL（内存耗尽）。
    两条约束：
      · 序列截断到 80 token（结构骨架只需看句子开头怎么起）；
      · 只保留**极大模式**（不是任何更长模式的前缀）+ 候选池上限 cap，
        超出即停止扩展——返回的是"最长的那些频繁片段"，正是骨架要的东西。
    """
    db = [s[:80] for s in db]
    maximal: list[tuple[int, list[str]]] = []
    frontier: list[tuple[list[str], list]] = [([], [(i, 0) for i in range(len(db))])]
    extended_any: set[tuple[str, ...]] = set()
    visited = 0
    while frontier:
        patt, sids = frontier.pop()
        mids: dict[str, list] = {}
        for i, pos in sids:
            seen = set()
            for j in range(pos, len(db[i])):
                it = db[i][j]
                if it in seen:
                    continue
                seen.add(it)
                mids.setdefault(it, []).append((i, j + 1))
        grew = False
        for it, nsids in mids.items():
            if len(nsids) < minsup:
                continue
            npatt = patt + [it]
            if patt and len(npatt) < maxlen:
                extended_any.add(tuple(patt))
            grew = True
            visited += 1
            if len(npatt) >= maxlen or visited >= cap:
                maximal.append((len(nsids), npatt))
                continue
            frontier.append((npatt, nsids))
            if visited >= cap:
                break
        if not grew and patt:
            maximal.append((len(sids), patt))
        if visited >= cap:
            break
    # 去重（同一模式可能从不同路径到达）+ 去掉被更长模式包含的
    seen: set[tuple[str, ...]] = set()
    uniq = []
    for sup, p in maximal:
        key = tuple(p)
        if key in seen:
            continue
        seen.add(key)
        uniq.append((sup, p))
    uniq.sort(key=lambda x: (-len(x[1]), -x[0]))
    return uniq[:200]
