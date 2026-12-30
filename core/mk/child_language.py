"""V6 · 童语接地（种词期→纯文本自举）的运行时最小学习器（2026-12-17）。

空器官宪章边界：
  · 本模块**不含任何词表/语义标签**；token 是不透明整数 id（由环境的导师给出），
    特征向量是环境给的数值 slot 向量；
  · 系统先天只会**跨情境统计共现**（Yu & Smith 2007 cross-situational learning；
    Vygotsky 内化 / Tomasello 共同注意），词→特征的对应完全由交互经验长成；
  · 导师 `OTutor` 的「诚实耐心」：不直接给标签/不喂答案，只在孩子不确定时
    重复自己说过的话、等一等（`patience` 次），没有图片时同样接受纯文本询问。

纯文本自举定义（实验 6）：种词期结束后，只给一串 token（无候选物体/无图像），
学习器输出特征向量（逐块 argmax → one-hot），用与真实特征的 L2 距离作残差。
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


class SeedGrounder:
    """跨情境统计词—特征绑定器（默认 8 维 = 形状 4 维 ‖ 颜色 4 维，块可配）。"""

    def __init__(self, blocks: tuple[int, ...] = (4, 4)):
        self.blocks = tuple(int(b) for b in blocks)
        self.dim = int(sum(self.blocks))
        self._w: dict[int, np.ndarray] = {}
        self.n_obs = 0

    # ── 学习：看到场景候选 + 听到 utterance tokens + 导师指向的 target ──
    def observe(self, tokens: Iterable[int], candidates: list[np.ndarray],
                target_idx: int) -> None:
        cands = [np.asarray(c, dtype=np.float32) for c in candidates]
        k = int(target_idx)
        if not (0 <= k < len(cands)):
            raise ValueError("target_idx out of range")
        tgt = cands[k]
        # 对比性聚焦：目标为正，干扰项按 1/(n-1) 轻扣（仍是纯统计，无标签）
        con = (sum((c for i, c in enumerate(cands) if i != k),
                   np.zeros_like(tgt)) / max(1, len(cands) - 1)
               if len(cands) > 1 else np.zeros_like(tgt))
        delta = tgt - 0.25 * con
        for tok in tokens:
            w = self._w.get(int(tok))
            if w is None:
                w = np.zeros(self.dim, dtype=np.float32)
                self._w[int(tok)] = w
            w += delta
            np.maximum(w, 0.0, out=w)
        self.n_obs += 1

    def prototype(self, tok: int) -> np.ndarray:
        w = self._w.get(int(tok))
        if w is None:
            return np.zeros(self.dim, dtype=np.float32)
        s = float(w.sum())
        return (w / s).astype(np.float32) if s > 0 else w.copy()

    def _block_scores(self, tokens: Iterable[int]) -> list[np.ndarray]:
        acc = np.zeros(self.dim, dtype=np.float32)
        for tok in tokens:
            acc += self.prototype(tok)
        out, i = [], 0
        for b in self.blocks:
            out.append(acc[i:i + b])
            i += b
        return out

    def predict_onehot(self, tokens: Iterable[int]) -> np.ndarray:
        """纯文本输入 → 逐块 argmax 的 one-hot 特征（无图、无候选物体）。"""
        toks = list(tokens)
        v = np.zeros(self.dim, dtype=np.float32)
        i = 0
        for b, sc in zip(self.blocks, self._block_scores(toks)):
            if b > 0:
                v[i + int(np.argmax(sc))] = 1.0
            i += b
        return v

    def confidence(self, tokens: Iterable[int]) -> float:
        """最不确定块的 top1−top2 间隔（≥0，越小越不确定；供导师耐心判断）。"""
        toks = list(tokens)
        if not toks:
            return 0.0
        margins = []
        for sc in self._block_scores(toks):
            if sc.size < 2:
                continue
            srt = np.sort(sc)[::-1]
            margins.append(float(srt[0] - srt[1]))
        return float(min(margins)) if margins else 0.0

    def alignment(self, token_to_block_dim: dict[int, tuple[int, int]]) -> float:
        """种子词对齐率：每个 token 的 prototype 在目标块里的 argmax 是否对。"""
        if not token_to_block_dim:
            return 0.0
        hit, n = 0, 0
        for tok, (blk, want_dim) in token_to_block_dim.items():
            sc = self._block_scores([tok])[blk]
            n += 1
            if sc.size and int(np.argmax(sc)) == int(want_dim):
                hit += 1
        return hit / n if n else 0.0


class OTutor:
    """自动化童语导师（「诚实耐心」）：只描述被共同注意的物体，不喂标签。

    `patience`：孩子置信不足时，导师把同一句再重复至多 `patience` 次并等待
    （对应 Vygotsky 最近发展区里的支架，不是直接给答案）；每次重复算一次
    `wait`，不额外新增参考信息。词由环境自己的种子词表产生，学习器只见到
    不透明 token id 与候选物体的数值特征。
    """

    def __init__(self, seed: int = 0, patience: int = 3):
        self.rng = np.random.default_rng(int(seed))
        self.patience = max(0, int(patience))
        self.waits = 0
        self.utterances = 0

    def teach(self, learner: SeedGrounder, tokens: list[int],
              candidates: list[np.ndarray], target_idx: int,
              *, conf_floor: float = 0.02) -> dict:
        """一次共同注意教学：先说一遍；孩子没把握 → 重复等待（不换句子）。"""
        self.utterances += 1
        learner.observe(tokens, candidates, target_idx)
        reps = 0
        for _ in range(self.patience):
            if learner.confidence(tokens) >= float(conf_floor):
                break
            # 诚实等待：同一句再说一遍（孩子再统计一次），不算新信息源
            learner.observe(tokens, candidates, target_idx)
            reps += 1
            self.waits += 1
        self.utterances += reps
        return {"reps": reps, "conf": round(learner.confidence(tokens), 4)}


__all__ = ["SeedGrounder", "OTutor"]
