"""V6 · 实验 6：童语期接地与纯文本自举（确定性可复现，2026-12-17）。

规格（SSOT §8 实验表第 6 项 / v4_1_jepa §9C）：
  · 种子词对齐 ≥ 85%
  · 新域首轮残差显著低于两负对照（p < 0.01）
  · 种子词焊牢 500–1500 次出现后「放飞」：测试只给文本 token（无候选物体/无图）

环境说明：成人（导师 `OTutor`）使用的**种子词语料**属环境侧（照养者语言），
不是脑内预装词表——`SeedGrounder` 只见不透明 token id 与环境给的数值特征向量；
词义由跨情境共现统计长成（Yu & Smith 2007）。
"""
from __future__ import annotations

import hashlib
import itertools

import numpy as np

# ── 环境侧种子词（照养者语言；4 形状词 × 4 颜色词；不进入 runtime 词表）──
SHAPE_WORDS = ("bubu", "dada", "mimi", "gugu")
COLOR_WORDS = ("rara", "sese", "titi", "vovo")
SEED_TOKENS = len(SHAPE_WORDS) + len(COLOR_WORDS)


def _tok(word: str) -> int:
    """不透明 token id（blake2b 4B）：学习器不知道字面/语义。"""
    return int.from_bytes(hashlib.blake2b(("seed:" + word).encode("utf-8"),
                                          digest_size=4).digest(), "little")


SHAPE_TOK = {w: _tok(w) for w in SHAPE_WORDS}
COLOR_TOK = {w: _tok(w) for w in COLOR_WORDS}


def _feat(shape: int, color: int) -> np.ndarray:
    v = np.zeros(8, dtype=np.float32)
    v[int(shape)] = 1.0
    v[4 + int(color)] = 1.0
    return v


def _test_combos() -> list[tuple[int, int]]:
    """新域 = 训练中从未共现的 8 个（形状,颜色）组合（奇偶校验不同侧）。"""
    return [(s, c) for s, c in itertools.product(range(4), range(4)) if (s + c) % 2 == 1]


def _train_combos() -> list[tuple[int, int]]:
    return [(s, c) for s, c in itertools.product(range(4), range(4)) if (s + c) % 2 == 0]


def _signflip_p(a: np.ndarray, b: np.ndarray) -> float:
    """配对单侧精确符号置换检验（H1: b 残差 > a 残差；n≤12 全枚举）。"""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    n = int(d.shape[0])
    obs = float(d.mean())
    cnt = tot = 0
    for bits in range(1 << n):
        signs = np.array([1.0 if (bits >> i) & 1 else -1.0 for i in range(n)])
        tot += 1
        if float((signs * d).mean()) >= obs - 1e-12:
            cnt += 1
    return float(cnt / max(1, tot))


def exp6_child_language(*, n_episodes: int = 600, seed: int = 0,
                        patience: int = 3) -> dict:
    from mk import child_language as CL

    rng = np.random.default_rng(int(seed))
    # 种子词出现次数 = 2 * n_episodes（默认 1200，落在 500–1500 区间）
    if not (500 <= 2 * int(n_episodes) <= 1500):
        n_episodes = 600
    learner = CL.SeedGrounder(blocks=(4, 4))
    tutor = CL.OTutor(seed=int(seed) + 5, patience=int(patience))
    train = _train_combos()
    all_combos = [(s, c) for s in range(4) for c in range(4)]
    for _ in range(int(n_episodes)):
        s, c = train[int(rng.integers(0, len(train)))]
        target_feat = _feat(s, c)
        # 3 个干扰项（全局随机，不与目标同组合）
        distract = []
        while len(distract) < 3:
            ss, cc = all_combos[int(rng.integers(0, 16))]
            if (ss, cc) != (s, c):
                distract.append(_feat(ss, cc))
        cands = [target_feat] + distract
        order = rng.permutation(4)
        cands = [cands[int(i)] for i in order]
        tidx = int(np.where(order == 0)[0][0])
        tokens = [SHAPE_TOK[SHAPE_WORDS[s]], COLOR_TOK[COLOR_WORDS[c]]]
        tutor.teach(learner, tokens, cands, tidx)

    # ① 种子词对齐率（8 个种子词：形状词应落在 0..3，颜色词落在 4..7）
    want = {}
    for i, w in enumerate(SHAPE_WORDS):
        want[SHAPE_TOK[w]] = (0, i)
    for i, w in enumerate(COLOR_WORDS):
        want[COLOR_TOK[w]] = (1, i)
    align = learner.alignment(want)

    # ② 新域（未共现组合）首轮纯文本残差
    test = _test_combos()
    resid_learn, resid_untrained, resid_shuffled = [], [], []
    # 负对照①：未经童语期的随机初始权重（同结构）
    untrained = CL.SeedGrounder(blocks=(4, 4))
    all_toks = list(want.keys())
    for t in all_toks:
        untrained._w[t] = rng.random(8).astype(np.float32)
    # 负对照②：词义顺序被打乱（同一训练好的学习器，token 映射置换）
    perm = {t: int(all_toks[int((i + 3) % len(all_toks))])
            for i, t in enumerate(all_toks)}
    for s, c in test:
        tokens = [SHAPE_TOK[SHAPE_WORDS[s]], COLOR_TOK[COLOR_WORDS[c]]]
        true = _feat(s, c)
        resid_learn.append(float(np.linalg.norm(learner.predict_onehot(tokens) - true)))
        resid_untrained.append(
            float(np.linalg.norm(untrained.predict_onehot(tokens) - true)))
        resid_shuffled.append(
            float(np.linalg.norm(learner.predict_onehot(
                [perm[token] for token in tokens]) - true)))
    rl = np.asarray(resid_learn)
    p_untrained = _signflip_p(rl, np.asarray(resid_untrained))
    p_shuffled = _signflip_p(rl, np.asarray(resid_shuffled))
    return {
        "n_episodes": int(n_episodes), "seed_token_occurrences": 2 * int(n_episodes),
        "tutor_utterances": int(tutor.utterances), "tutor_waits": int(tutor.waits),
        "alignment": round(float(align), 4),
        "residual_learner": round(float(rl.mean()), 4),
        "residual_untrained": round(float(np.mean(resid_untrained)), 4),
        "residual_shuffled": round(float(np.mean(resid_shuffled)), 4),
        "p_untrained": round(float(p_untrained), 6),
        "p_shuffled": round(float(p_shuffled), 6),
        "n_test": len(test),
        "ok": bool(align >= 0.85 and p_untrained < 0.01 and p_shuffled < 0.01
                   and float(rl.mean()) < float(np.mean(resid_untrained))
                   and float(rl.mean()) < float(np.mean(resid_shuffled))),
    }


__all__ = ["exp6_child_language", "SEED_TOKENS", "SHAPE_WORDS", "COLOR_WORDS"]
