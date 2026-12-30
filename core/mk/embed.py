"""
向量层 —— 可插拔 embedder，默认纯标准库。

为什么要有这一层：
  v1 里 idx_chunk.vec 永远是 NULL，因为"诚实地留空"被当成了实现。
  结果「去年看过一篇讲排水的」这类查询只能靠字面匹配。

默认后端是签名哈希（signed hashing trick，Weinberger 2009）：
  中文 bigram + 单字、英文整词，各按权重哈希到 384 维再 L2 归一化。
它抓到的是**词形层面的相似**（错字、换序、前后缀、部分重叠），不是语义。
真正的语义必须靠外部模型 —— 那也正是这一层存在的理由：
  换 embedder 只需要改一行，索引层重算即可（索引可丢弃，约束 2）。

接入 BGE-M3（本机装了 torch 之后）：
    from mk import embed
    embed.set_default(embed.SentenceTransformerEmbedder("BAAI/bge-small-zh-v1.5"))
    # 然后 mk rebuild —— 老索引里的向量维度对不上，必须重建
"""
from __future__ import annotations

import hashlib
import math
import re
import struct
from collections import Counter

CJK = re.compile(r"[\u4e00-\u9fff]")
SEG = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_]+")

DEFAULT_DIM = 1024
# 单字权重低于 bigram：中文单字歧义大，只用来兜住"查一个字"的情况。
UNIGRAM_W = 0.35

# 虚词不该参与余弦 —— 否则"的/在/了"会让任何两段中文都有一点相似度，
# 向量路就会给无关条目发入场券（RRF 只看名次，进来就有分）。
_STOP_CH = set("的了在是我也就有和这那你他她它们与及而但很会要把被从到对为上中里个之其于")
_STOP_WORD = {"the", "a", "an", "of", "to", "in", "is", "are", "was", "were",
              "and", "or", "it", "this", "that", "for", "on", "with", "as", "at"}


def stop_chars() -> set[str]:
    """给摘要/关键词用的停用字。公开出去，避免在别处再抄一份。"""
    return _STOP_CH


def _features(text: str) -> list[tuple[str, float]]:
    """返回 (特征, 权重)。查询和文档必须走同一个函数，否则余弦没意义。"""
    out: list[tuple[str, float]] = []
    for seg in SEG.findall(text or ""):
        if CJK.match(seg):
            if len(seg) == 1:
                if seg not in _STOP_CH:
                    out.append((seg, 1.0))
                continue
            for i in range(len(seg) - 1):
                a, b = seg[i], seg[i + 1]
                if a in _STOP_CH and b in _STOP_CH:
                    continue
                out.append((seg[i:i + 2], 1.0))
            for ch in seg:
                if ch not in _STOP_CH:
                    out.append((ch, UNIGRAM_W))
        else:
            w = seg.lower()
            if w not in _STOP_WORD:
                out.append((w, 1.0))
    return out


def _sign_hash(feature: str) -> tuple[int, int]:
    h = int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "big")
    return h, (1 if (h >> 63) & 1 else -1)


def embed(text: str, dim: int = DEFAULT_DIM) -> list[float]:
    """签名哈希 + L2 归一化。输出定长 float 列表，可直接乘余弦。"""
    vec = [0.0] * dim
    for feat, w in _features(text):
        h, sign = _sign_hash(feat)
        vec[h % dim] += sign * w
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def query_vec(embedder, text: str) -> list[float]:
    """查询侧编码。

    必须和文档侧分开：BGE 这类模型是**非对称**的，查询要加检索指令，
    文档不加。embedder 如果没提供 embed_query，就退回普通调用（哈希后端）。
    """
    fn = getattr(embedder, "embed_query", None)
    return fn(text) if callable(fn) else embedder(text)


def pack(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack(blob: bytes) -> list[float]:
    if not blob:
        return []
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob[: n * 4]))


class HashingEmbedder:
    """默认后端。无依赖、确定性、跨进程稳定（blake2b 不受 PYTHONHASHSEED 影响）。"""

    name = "hashing-1024"

    def __init__(self, dim: int = DEFAULT_DIM):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def __call__(self, text: str) -> list[float]:
        return embed(text, self.dim)


class CallableEmbedder:
    """把任意 text -> list[float] 的函数包成 embedder，用于接本地/远程模型。"""

    def __init__(self, fn, *, name: str, dim: int):
        self._fn = fn
        self.name = name
        self.dim = dim

    def __call__(self, text: str) -> list[float]:
        return self._fn(text)


# 惰性初始化：第一次取默认后端时才尝试语义模型。
# 不能放在 import 时做 —— 那会让所有 import mk.embed 的地方都背上模型加载成本。
_default = None
_resolved = False
_degrade_reason = None

PURE_CORE_ENV = "MK_PURE_CORE"
PURE_CORE_KV = "brain.pure_core"


def pure_core_on(k=None) -> bool:
    """纯脑核模式开关（科学实验隔离 24M BGE 与冷边界文本模板）。

    满足任一即开：环境变量 `MK_PURE_CORE=1` 或 `kv[brain.pure_core]=1`。
    """
    import os as _os
    if str(_os.environ.get(PURE_CORE_ENV, "")).strip().lower() in ("1", "true", "yes", "on"):
        return True
    if k is not None:
        try:
            if str(k.kv_get(PURE_CORE_KV) or "").strip().lower() in ("1", "true", "yes", "on"):
                return True
        except Exception:                                  # noqa: BLE001
            pass
    return False


def _try_semantic():
    """尝试加载本地语义模型。失败返回 (None, 原因)，不抛错、不静默。"""
    if pure_core_on():
        return None, "pure_core_mode"
    try:
        from . import onnx_embed
    except Exception as e:
        return None, f"onnx_embed 不可导入（{type(e).__name__}）"
    try:
        return onnx_embed.load(), None
    except Exception as e:
        msg = str(e)
        # onnx_embed.load() 自己会给出精确原因，直接用
        return None, msg or type(e).__name__


def get_default():
    """默认后端。

    纯脑核模式下直接返回零参数 `HashingEmbedder`（不加载 24M BGE）；
    常规模式优先语义模型，不可用才显式降级为词形哈希。
    """
    global _default, _resolved, _degrade_reason
    if pure_core_on():
        return HashingEmbedder()
    if _default is not None:
        return _default
    if _resolved:
        return HashingEmbedder()

    _resolved = True
    semantic, reason = _try_semantic()
    if semantic is not None:
        _default = semantic
        return _default

    _degrade_reason = reason
    _default = HashingEmbedder()
    import sys as _sys
    print(
        f"\n⚠  语义后端不可用，已降级为词形哈希（{_degrade_reason}）\n"
        f"   后果：换说法检索会失效（实测命中率 0/4）。\n"
        f"   修复：pip install onnxruntime tokenizers  然后 mk rebuild\n",
        file=_sys.stderr,
    )
    return _default


def degrade_reason() -> str | None:
    """降级原因。None 表示没降级（或还没初始化）。"""
    return _degrade_reason


def is_degraded() -> bool:
    return _default is not None and _degrade_reason is not None


def set_default(e) -> None:
    global _default, _resolved, _degrade_reason
    _default = e
    _resolved = True
    _degrade_reason = None


def info() -> dict:
    e = get_default()
    return {"name": e.name, "dim": e.dim,
            "degraded": is_degraded(), "degrade_reason": _degrade_reason}


def term_vector(text: str) -> dict[str, float]:
    """词袋（不是哈希）—— 门控要用它，因为它需要可解释的信号拆分。"""
    toks = [t for t, _ in _features(text)]
    if not toks:
        return {}
    c = Counter(toks)
    norm = math.sqrt(sum(v * v for v in c.values()))
    return {k: v / norm for k, v in c.items()}
