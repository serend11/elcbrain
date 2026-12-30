"""B6 小模型打分器：字符级 Elman LM 的「流畅度第二票」（永不生成）。

为什么做（docs/审查-架构演进与阶段一二深审-2026-11-27.md §9.2 B6）：
  langmodel 的 n-gram 困惑度是唯一在岗的流畅度标尺，但它是**计数**模型，
  看不见词的用法相似性（未登录词直接掉到均匀质量）。补一个小型神经语言模型
  做「第二票」：只在离线的 Mac 夜训，服务器只做**前向打分**，永不采样/解码。
  验收：10 句打分与 n-gram 一致率 ≥70%；p95 延迟增加 ≤5ms。

论文判据（先查再写）：
  · Elman 1990《Finding Structure in Time》——简单循环网络（输入→隐层→输出，
    隐层自连），用「预测下一个词」训练；本模块的网络结构、BOS 句界都照它。
  · Kneser & Ney 1995《Improved backing-off for n-gram language modeling》——
    与 langmodel 的插值绝对折扣同源；n-gram 是本模型的对照基线，不是替代。
  · Ng & Jordan 2002《On Discriminative vs. Generative classifiers》——
    这里只用 P(token|context) 当分数、不生成文本，是**判别式使用**：
    小模型只回答「这段像不像人话」，不回答「下一句写什么」。

与 neighbors 的分工：
  langmodel   可解释、可增量、零依赖的 n-gram 困惑度（第一票）
  本模块      离线训练的小网络（第二票，默认关闭）；开启时由
              langmodel.second_vote 与 n-gram 各 0.5 加权，只影响门的松紧。

产物：models/ln_zh/weight.npz（numpy 权重）+ vocab.json（itos/hidden）。
开关：kv `rnn.vote`（默认 "0"）；模型目录可用 kv `rnn.model_dir` 覆盖
      （测试与离线实验都走这条，不写死路径）。
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter

import numpy as np

from . import rnn

BOS_ID = 0                       # 与 rnn.train 的约定一致：0 = 句界
UNK_ID = 1
SEQ_LEN = 16                     # 训练序列长（16 步 BPTT 足够覆盖一句短句）
MAX_SCORE_TOKENS = 40            # 推理截断：40 token ≈ 一句到两句，控住延迟
DEFAULT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models", "ln_zh")

# 中文按字、英文/数字按小写整词；标点与空白不产生 token（它们不携带词义，
# 且会让词表被 。，！？ 这类高频符号挤占——B6 只打分，不生成标点）。
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")

_CACHE: dict[str, object | None] = {}


# ---------------------------------------------------------------- 分词/编码

def tokenize(text: str) -> list[str]:
    """字符级切分：CJK 一字一 token，拉丁/数字串整词小写。"""
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _build_vocab(texts: list[str], max_vocab: int) -> list[str]:
    """词表 = 保留 0/1 两个特殊 token + 最高频 (max_vocab-2) 个。"""
    cnt: Counter = Counter()
    for t in texts:
        cnt.update(tokenize(t))
    keep = [w for w, _ in cnt.most_common(max(0, max_vocab - 2))]
    return ["<s>", "<unk>"] + keep


def _encode(tokens: list[str], stoi: dict[str, int]) -> list[int]:
    return [stoi.get(t, UNK_ID) for t in tokens]


# ---------------------------------------------------------------- 训练

def train_from_texts(texts: list[str], out_dir: str, *, hidden: int = 64,
                     epochs: int = 6, max_vocab: int = 2000,
                     seed: int = 7, lr: float = 0.03) -> dict:
    """离线训练字符级 Elman LM 并落盘（Mac 夜训用，服务器不调用）。

    语料切法：每篇文本按 token 流每 16 个切一段（短于 16 的保留为一段），
    每段的 `[BOS] ... [BOS]` 由 rnn.train 负责（与 rnn 的既有约定一致）。
    lr 默认 0.03：rnn.train 纯手写 SGD，隐藏 64 + 词表 2000 上 0.08 会发散
    （rnn.train 的 adapt 会回滚并减半，这里直接给保守步长）。
    """
    texts = [t for t in (texts or []) if t and t.strip()]
    if not texts:
        raise ValueError("train_from_texts: 没有可用语料")
    itos = _build_vocab(texts, max_vocab)
    stoi = {t: i for i, t in enumerate(itos)}
    seqs: list[list[int]] = []
    for t in texts:
        ids = _encode(tokenize(t), stoi)
        for i in range(0, len(ids), SEQ_LEN):
            chunk = ids[i:i + SEQ_LEN]
            if len(chunk) >= 2:              # 单 token 段学不到上下文，丢掉
                seqs.append(chunk)
    if len(seqs) < 2:
        raise ValueError(f"train_from_texts: 可用序列太少（{len(seqs)} < 2）")

    res = rnn.train(seqs, len(itos), hidden=hidden, epochs=epochs,
                    lr=lr, bptt=SEQ_LEN, seed=seed)
    model = res["model"]

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, "weight.npz"),
        Wxh=model.Wxh, Whh=model.Whh, bh=model.bh,
        Why=model.Why, by=model.by)
    meta = {"itos": itos, "hidden": int(hidden), "seq_len": SEQ_LEN,
            "texts": len(texts), "sequences": len(seqs),
            "arch": "elman", "seed": int(seed)}
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    # 训练后让进程内缓存失效，紧接着 vote 能看到新权重
    _CACHE.pop(os.path.abspath(out_dir), None)
    return {"out_dir": os.path.abspath(out_dir), "losses": res["losses"],
            "vocab": len(itos), "sequences": len(seqs), "texts": len(texts),
            "hidden": int(hidden), "epochs": int(epochs)}


# ---------------------------------------------------------------- 加载/开关

class ScoreModel:
    """只读前向壳：持有 rnn.Elman 参数与词表，绝不暴露 generate/sample。"""

    def __init__(self, elman: rnn.Elman, itos: list[str], hidden: int,
                 path: str):
        self.net = elman
        self.itos = itos
        self.stoi = {t: i for i, t in enumerate(itos)}
        self.hidden = hidden
        self.path = path
        self.vocab_size = len(itos)


def model_dir(k=None) -> str:
    """模型目录：kv `rnn.model_dir` > 环境变量 > 仓库默认 models/ln_zh。"""
    if k is not None:
        try:
            v = k.kv_get("rnn.model_dir")
            if v:
                return str(v)
        except Exception:
            pass
    return os.environ.get("MK_SCORE_MODEL_DIR") or DEFAULT_DIR


def load_model(dir: str | None = None) -> ScoreModel | None:
    """懒加载 + 模块级缓存。缺文件返回 None（服务器没夜训时不炸）。"""
    d = os.path.abspath(dir or DEFAULT_DIR)
    if d in _CACHE:
        return _CACHE[d]                       # type: ignore[return-value]
    wp = os.path.join(d, "weight.npz")
    vp = os.path.join(d, "vocab.json")
    if not (os.path.isfile(wp) and os.path.isfile(vp)):
        _CACHE[d] = None
        return None
    try:
        with open(vp, encoding="utf-8") as f:
            meta = json.load(f)
        itos = meta["itos"]
        hidden = int(meta["hidden"])
        with np.load(wp) as z:
            net = rnn.Elman(len(itos), hidden, seed=0)
            net.Wxh = z["Wxh"]
            net.Whh = z["Whh"]
            net.bh = z["bh"]
            net.Why = z["Why"]
            net.by = z["by"]
        m = ScoreModel(net, itos, hidden, d)
    except Exception:
        _CACHE[d] = None                       # 坏文件按「没有模型」处理
        return None
    _CACHE[d] = m
    return m


def enabled(k) -> bool:
    """开关 `rnn.vote`，默认关。只认显式的真值串，避免误开。"""
    try:
        v = str(k.kv_get("rnn.vote", "0") or "0").strip().lower()
    except Exception:
        return False
    return v in ("1", "on", "true", "yes")


# ---------------------------------------------------------------- 推理

def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def _token_logprobs(model: ScoreModel, ids: list[int]) -> list[float]:
    """纯 teacher-forcing 前向：返回每个目标 token 的 log P(token|前缀)。"""
    full = [BOS_ID] + ids + [BOS_ID]
    h = model.net.zero_state()
    out: list[float] = []
    for t in range(len(ids)):                  # 只给真实 token 打分，不评句尾 BOS
        x = np.zeros(model.vocab_size)
        x[full[t]] = 1.0
        h, y = model.net.forward(x, h)
        p = _softmax(y)[full[t + 1]]
        out.append(math.log(max(float(p), 1e-12)))
    return out


def vote(k, text: str) -> dict | None:
    """第二票：返回 {"score": 0..1, "n_tokens": n, "model": "ln_zh"}。

    score = exp(平均 log P(token))，即**平均 token 概率的几何均值**
    （与困惑度互为倒数：score = 1/PPL_token）。只前向、不生成。
    开关关 / 模型缺失 → None（调用方按「没有第二票」处理）。
    """
    if not enabled(k):
        return None
    model = load_model(model_dir(k))
    if model is None:
        return None
    ids = _encode(tokenize(text), model.stoi)[:MAX_SCORE_TOKENS]
    if not ids:
        return None
    lps = _token_logprobs(model, ids)
    score = math.exp(sum(lps) / len(lps)) if lps else 0.0
    return {"score": round(float(score), 6), "n_tokens": len(ids),
            "model": "ln_zh"}
