"""微型循环网络：隐状态自发词类（阶段35，路径③"语义雏形"）。

理论（蓝图第 7 项路径③）：
  Elman 1990《Finding structure in time》——简单循环网络（输入→隐层→输出，
  隐层自连）在"预测下一个词"的训练中，**隐状态会自发聚出词类**
  （名词/动词），哪怕词形本身毫无线索。这是"意义来自用法"
  （Wittgenstein）的最小可计算证据，也是我们与"语义"之间最近的一座桥。

本模块做什么（纯 numpy，手写前向 + 截断 BPTT，零框架）：
  Elman 网络：h_t = tanh(Wxh·x_t + Whh·h_{t-1} + bh)，y_t = softmax(Why·h_t + by)
  训练：SGD + 截断 BPTT（默认 6 步）+ 梯度裁剪；损失 = 交叉熵
  评测：每个词的**平均隐状态**做 KMeans，与已知词类算纯度（cluster purity）

验收（蓝图原话的诚实习法）：
  "隐状态聚类的词类纯度超过词面 DBSCAN 聚类"——但 DBSCAN 在无结构词面上
  全判噪声、给不出纯度，所以词面基线用**哈希字符特征 + 同一 KMeans**
  （同聚类器、只换特征：隐状态 vs 词面形态），这才是干净的 ablation。
  语料：**词形随机的名词/动词池 + 固定句式**（N V N / N V）——
  词面没有任何可用的形态线索，词类只存在于用法里。
"""
from __future__ import annotations

import math
import zlib

import numpy as np

BOS = "<s>"          # 句界（同时当预测目标：学"句子要结束"）


class Elman:
    def __init__(self, n_in: int, n_hidden: int = 32, seed: int = 0):
        rng = np.random.default_rng(seed)
        s = 1.0 / math.sqrt(n_hidden)
        self.Wxh = rng.normal(0, s, (n_hidden, n_in))
        self.Whh = rng.normal(0, s * 0.5, (n_hidden, n_hidden))
        self.bh = np.zeros(n_hidden)
        self.Why = rng.normal(0, s, (n_in, n_hidden))
        self.by = np.zeros(n_in)
        self.n_hidden = n_hidden

    def zero_state(self) -> np.ndarray:
        return np.zeros(self.n_hidden)

    def forward(self, x: np.ndarray, h: np.ndarray):
        h2 = np.tanh(self.Wxh @ x + self.Whh @ h + self.bh)
        y = self.Why @ h2 + self.by
        return h2, y


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def train(sequences: list[list[int]], vocab_size: int, *, hidden: int = 32,
          epochs: int = 6, lr: float = 0.08, bptt: int = 6,
          seed: int = 0, clip: float = 5.0, adapt: bool = True) -> dict:
    """截断 BPTT 训练。返回 {model, losses(每 epoch 平均交叉熵)}。

    adapt=True：每 epoch 备份参数，损失变差就**回滚 + lr 减半**
    （小语料 + 大词表上 lr 稍大就会发散——真实语料实测 lr=0.03 即爆，
    纯手写 SGD 没有 Adam 的自适应，这条保险是必需的）。
    """
    model = Elman(vocab_size, hidden, seed)
    rng = np.random.default_rng(seed + 1)
    losses = []
    params = ("Wxh", "Whh", "bh", "Why", "by")
    for ep in range(epochs):
        snap = {p_: getattr(model, p_).copy() for p_ in params}
        order = list(rng.permutation(len(sequences)))
        total = 0.0
        n_pred = 0
        for si in order:
            seq = [0] + sequences[si] + [0]        # BOS ... BOS
            h = model.zero_state()
            hs = [h]
            ys = []
            for t in range(len(seq) - 1):
                x = np.zeros(vocab_size)
                x[seq[t]] = 1.0
                h, y = model.forward(x, h)
                hs.append(h)
                ys.append(y)
            # 截断 BPTT：从后往前每 bptt 步回传
            for start in range(max(0, len(ys) - bptt), -1, -bptt):
                block = range(start, min(start + bptt, len(ys)))
                if not block:
                    continue
                gWxh = np.zeros_like(model.Wxh)
                gWhh = np.zeros_like(model.Whh)
                gbh = np.zeros_like(model.bh)
                gWhy = np.zeros_like(model.Why)
                gby = np.zeros_like(model.by)
                dh_next = np.zeros(hidden)
                for t in reversed(list(block)):
                    target = seq[t + 1]
                    p = _softmax(ys[t])
                    total += -math.log(max(p[target], 1e-12))
                    n_pred += 1
                    dy = p.copy()
                    dy[target] -= 1.0
                    gWhy += np.outer(dy, hs[t + 1])
                    gby += dy
                    dh = model.Why.T @ dy + dh_next
                    dh_raw = dh * (1.0 - hs[t + 1] ** 2)
                    gbh += dh_raw
                    x_t = np.zeros(vocab_size)
                    x_t[seq[t]] = 1.0
                    gWxh += np.outer(dh_raw, x_t)
                    gWhh += np.outer(dh_raw, hs[t])
                    dh_next = model.Whh.T @ dh_raw
                for g in (gWxh, gWhh, gbh, gWhy, gby):
                    np.clip(g, -clip, clip, out=g)
                for p_, g_ in ((model.Wxh, gWxh), (model.Whh, gWhh),
                               (model.bh, gbh), (model.Why, gWhy),
                               (model.by, gby)):
                    p_ -= lr * g_
        cur = total / max(1, n_pred)
        if adapt and losses and cur > losses[-1] * 1.02:
            for p_ in params:                      # 发散迹象：回滚 + 减半步长
                setattr(model, p_, snap[p_])
            lr *= 0.5
            losses.append(losses[-1])              # 诚实：这一轮被回滚，等于没进步
        else:
            losses.append(cur)
    return {"model": model, "losses": [round(x, 4) for x in losses]}


def hidden_vecs(model: Elman, sequences: list[list[int]], vocab_size: int,
                min_count: int = 3) -> dict[int, np.ndarray]:
    """每个词的**平均隐状态**（预测下一个词之前的状态）——用法指纹。"""
    acc: dict[int, list[np.ndarray]] = {}
    for seq in sequences:
        full = [0] + seq + [0]
        h = model.zero_state()
        for t in range(len(full) - 1):
            x = np.zeros(vocab_size)
            x[full[t]] = 1.0
            h, _ = model.forward(x, h)
            acc.setdefault(full[t], []).append(h)
    return {w: np.mean(v, axis=0) for w, v in acc.items()
            if len(v) >= min_count and w != 0}


def surface_vecs(tokens: list[str], dim: int = 64) -> dict[int, np.ndarray]:
    """词面基线特征：字符 3-gram 哈希（形态相似 → 向量相近），归一化。

    这是"只看拼写、不看用法"的对照组——受控语料的词形是随机的，
    所以它的聚类应该接近随机，而隐状态应该分出词类。
    """
    out = {}
    for i, tok in enumerate(tokens):
        v = np.zeros(dim)
        s = f"$^{tok}$"
        for j in range(len(s) - 2):
            g = s[j:j + 3]
            # crc32：内置 hash() 带进程随机化，基线会跨进程漂——必须用稳定散列
            v[zlib.crc32(g.encode("utf-8")) % dim] += 1.0
        n = np.linalg.norm(v)
        out[i] = v / n if n else v
    return out


def kmeans(vecs: dict[int, np.ndarray], k: int = 2, *, iters: int = 50,
           restarts: int = 5, seed: int = 0) -> dict[int, int]:
    """极简 KMeans（k-means++ 初始化，多次重启取最优 inertia）。返回词→簇。"""
    keys = sorted(vecs)
    X = np.stack([vecs[w] for w in keys])
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        # k-means++ 初始化
        centers = [X[rng.integers(0, len(X))]]
        for _ in range(k - 1):
            d = np.min([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0)
            probs = d / d.sum() if d.sum() > 0 else np.ones(len(X)) / len(X)
            centers.append(X[rng.choice(len(X), p=probs)])
        C = np.stack(centers)
        labels = np.zeros(len(X), dtype=int)
        for _ in range(iters):
            D = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            new = D.argmin(axis=1)
            if np.array_equal(new, labels):
                break
            labels = new
            for c in range(k):
                if (labels == c).any():
                    C[c] = X[labels == c].mean(axis=0)
        inertia = float(((X - C[labels]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, dict(zip(keys, labels.tolist())))
    return best[1]


def purity(labels: dict[int, int], truth: dict[int, str]) -> dict:
    """聚类纯度：每个簇取占比最高的真实类，加总 / 总数（对簇-类映射取最优）。"""
    total = len(labels)
    clusters: dict[int, dict[str, int]] = {}
    for w, c in labels.items():
        t = truth.get(w)
        if t is None:
            continue
        clusters.setdefault(c, {})[t] = clusters.setdefault(c, {}).get(t, 0) + 1
    hit = sum(max(cnt.values()) for cnt in clusters.values())
    return {"purity": round(hit / max(1, total), 3), "clusters": clusters}


# ---------------------------------------------------------------- 受控语料

def make_corpus(*, n_nouns: int = 10, n_verbs: int = 6, n_sent: int = 3000,
                seed: int = 0) -> dict:
    """受控语言：词形随机的名词/动词 + 固定句式（N V N / N V）。

    词形随机 = 词面基线拿不到任何线索——词类只存在于**用法**里。
    返回 {tokens, seqs, truth, noun_words, verb_words, vocab}。
    """
    rng = np.random.default_rng(seed)
    letters = "bcdfghjklmnpqrstvwxyz"

    def word():
        return "".join(rng.choice(list(letters), size=3)) + \
               str(rng.integers(0, 10))

    nouns = list({word() for _ in range(n_nouns * 2)})[:n_nouns]
    verbs = [w for w in {word() for _ in range(n_verbs * 3)} if w not in nouns][:n_verbs]
    tokens = [BOS] + nouns + verbs
    idx = {t: i for i, t in enumerate(tokens)}
    truth = {idx[w]: "N" for w in nouns}
    truth.update({idx[w]: "V" for w in verbs})
    seqs = []
    for _ in range(n_sent):
        n1, n2 = rng.choice(nouns, 2, replace=False)
        v = rng.choice(verbs)
        sent = [n1, v, n2] if rng.random() < 0.6 else [n1, v]
        seqs.append([idx[w] for w in sent])
    return {"tokens": tokens, "seqs": seqs, "truth": truth,
            "nouns": nouns, "verbs": verbs, "vocab_size": len(tokens)}


# ---------------------------------------------------------------- 库语料

def train_on_kernel(k, *, max_texts: int = 40, hidden: int = 24,
                    epochs: int = 2, vocab_cap: int = 200,
                    seed: int = 0, unit: str = "bigram") -> dict:
    """在库里的真实文本上训练并报簇样例（真实语料没有词类标签，只能看样例）。

    unit="bpe"：先用 BPE 学子词单元（阶段36）——簇样例是"词"而不是 bigram 碎片。
    """
    from collections import Counter
    if unit == "bpe":
        from . import tokenizer as tk
        if not k.db.execute("SELECT count(*) FROM bpe_merge").fetchone()[0]:
            tk.train(k, merges=200, min_freq=2)
        cut = tk.encoder(k)
    else:
        from .util import tokenize as cut
    rows = [r["body"] for r in k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL "
        "ORDER BY captured_at DESC LIMIT ?", (max_texts,))]
    seqs_tokens = [cut(t or "") for t in rows]
    freq = Counter(t for s in seqs_tokens for t in s)
    if len(freq) < 10:
        return {"skipped": f"词表太小（{len(freq)} 词），先在库里多写点"}
    keep = [t for t, _ in freq.most_common(vocab_cap)]
    idx = {"<s>": 0}
    for t in keep:
        idx.setdefault(t, len(idx))
    seqs = [[idx[t] for t in s if t in idx] for s in seqs_tokens]
    seqs = [s for s in seqs if len(s) >= 3]
    if len(seqs) < 10:
        return {"skipped": f"可用句子太少（{len(seqs)} 条 < 10）"}
    r = train(seqs, len(idx), hidden=hidden, epochs=epochs,
              lr=0.01, bptt=5, seed=seed)
    hv = hidden_vecs(r["model"], seqs, len(idx), min_count=2)
    lab = kmeans(hv, k=2, seed=seed)
    inv = {i: t for t, i in idx.items()}
    clusters: dict[int, list[str]] = {}
    for w, c in lab.items():
        clusters.setdefault(c, []).append(inv.get(w, "?"))
    return {"sentences": len(seqs), "vocab": len(idx),
            "losses": r["losses"],
            "clusters": {c: sorted(v, key=lambda x: -freq.get(x, 0))[:6]
                         for c, v in clusters.items()}}
