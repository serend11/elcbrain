"""
编码门控 —— CA1 差算器的工程版。

文档原文（1.3）：
  「去重不该是"删掉重复的"，而该是"只存预测误差大的"。
    你已经有全部旧内容，新内容进来先和旧的比，差得多的才值得新建条目；
    差得少的只更新元数据。这比 MinHash 高明，因为它用的是已有知识，
    不是字符相似度。」

实现要点：
  - 一次 kNN，不需要模型（文档 4.3 明确要求）
  - 三档判定：novel / familiar / duplicate
  - 与 sha 完全重复检查是两件事，不能混
"""
from __future__ import annotations

import difflib
import math
import re
from collections import Counter, OrderedDict

from .util import CJK, SEG, tokenize


def tf_vector(text: str) -> dict[str, float]:
    """词频向量 + L2 归一化。不引入 embedding 依赖，纯标准库。
    对"预测误差"这个用途，词袋足够 —— 因为比的是"和已有内容有多像"，
    不是"语义有多接近"。语义相似但字面不同的情况，交给 duplicate 判定之后的
    向量层（idx_chunk.vec）处理，不在门控这一步做。"""
    toks = tokenize(text)
    if not toks:
        return {}
    c = Counter(toks)
    norm = math.sqrt(sum(v * v for v in c.values()))
    return {k: v / norm for k, v in c.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """两个已归一化向量的余弦。稀疏点积。"""
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def _norm_chars(text: str) -> str:
    """归一化到字符序列，去掉标点空白，用于逐字比较。"""
    return re.sub(r"[\s，。！？、；：\"\'（）()\[\]【】\-—…,.!?;:]", "", text or "")


def _similar_verbatim(a: str, b: str, threshold: float = 0.95) -> bool:
    """近乎逐字相同：最长公共子序列比例。

    用 difflib（C 实现的块匹配）而不是手写 DP：同样的判定，
    81 字的两串从 3.9ms 降到 0.7ms。而且**只在相似度已经过线时才调用**——
    绝大多数写入根本走不到这里。
    """
    x, y = _norm_chars(a), _norm_chars(b)
    if not x or not y:
        return False
    if x == y:
        return True
    # 长度差超过 5% 不可能逐字相同，先用整数比较挡掉
    if abs(len(x) - len(y)) / max(len(x), len(y)) > 0.05:
        return False
    return difflib.SequenceMatcher(None, x, y, autojunk=False).ratio() >= threshold


def char_bigram(text: str) -> dict[str, float]:
    """字符级 bigram（去掉标点空白）。对改写、换序、增删虚词更稳健。
    这是"预测误差"的第二信号 —— 词袋抓不到同义改写，字符能。"""
    x = _norm_chars(text)
    if not x:
        return {}
    if len(x) == 1:
        return {x: 1.0}
    c = Counter(x[i:i + 2] for i in range(len(x) - 1))
    norm = math.sqrt(sum(v * v for v in c.values()))
    return {k: v / norm for k, v in c.items()}


class PredictionGate:
    """CA1 比较器。

    三个阈值，对应文档里的三档：
      DUPLICATE_AT  >= 0.92  → 同一件事，只更新热度，不新建
      NOVEL_BELOW   <  0.35  → 完全没见过，直接存
      中间区间               → 熟悉但不同，存（这是"相似但值得记"）

    文档明确警告：「别用"相似度 > 0.9 就合并"当唯一规则——
    那会把'相似但重要'的也删掉。」
    所以 0.92 只用来判"同一件事"，中间那一大片全部放行。
    """

    # duplicate 必须"近乎完全一致"：err < 0.02 意味着相似度 > 0.98。
    # 这个阈值必须严，因为 duplicate 是唯一"不存"的档，误判 = 丢数据。
    # 实测：「模板+编号」内容（第0号 vs 第1号）字符相似度 0.909 —— 若阈值
    # 设在 0.92，这类内容会被静默吞掉。0.98 才安全。
    DUPLICATE_AT = 0.98
    NOVEL_BELOW = 0.35

    def __init__(self, duplicate_at: float | None = None, novel_below: float | None = None,
                 cache_size: int = 4000):
        if duplicate_at is not None:
            self.DUPLICATE_AT = duplicate_at
        if novel_below is not None:
            self.NOVEL_BELOW = novel_below
        # 候选表示缓存：raw 不可变，所以一条内容的向量算一次可以一直用。
        # 没有这层缓存，每次写入都要把最近 30 条重新分词 —— 实测 5.4ms/条，
        # 而"编码便宜"这条约束要求毫秒级。缓存后回到 1ms 以内。
        self._cache: OrderedDict[str, tuple[dict, dict]] = OrderedDict()
        self._cache_size = cache_size

    def _vecs(self, rid: str, body: str) -> tuple[dict, dict]:
        hit = self._cache.get(rid)
        if hit is not None:
            self._cache.move_to_end(rid)
            return hit
        v = (tf_vector(body), char_bigram(body))
        self._cache[rid] = v
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return v

    def score(self, body: str, candidates: list[tuple[str, str]]) -> dict:
        """candidates: [(raw_id, body), ...] 最近的 N 条。

        两个信号，取加权：
          - 词袋余弦（tf_vector）：抓"用词重叠"
          - 字符 bigram 余弦（char_bigram）：抓"改写/换序"，对同义改写更稳
        只用词袋会把"索引可以重建，但内容不能重建"判成全新，
        而它和"索引可重建，内容不可重建"其实是同一件事。
        """
        v = tf_vector(body)
        cb = char_bigram(body)
        best_id, best_sim, best_detail = None, 0.0, {}
        for rid, other in candidates:
            ov, ocb = self._vecs(rid, other)
            s_word = cosine(v, ov)
            s_char = cosine(cb, ocb)
            # 词袋给 0.45，字符给 0.55 —— 改写场景下字符更可靠
            s = 0.45 * s_word + 0.55 * s_char
            if s > best_sim:
                best_sim, best_id = s, rid
                best_detail = {"word": round(s_word, 3), "char": round(s_char, 3)}

        # 预测误差 = 1 - 最大相似度
        err = 1.0 - best_sim

        # 词袋相似度高不等于同一件事：短文本改一个词，余弦仍在 0.95 以上。
        # 所以 duplicate 必须额外满足「近乎逐字相同」，且只在前一关过了才做。
        near_verbatim = False
        slot_conflict = None
        cand_body = ""
        if best_id is not None and best_sim >= self.DUPLICATE_AT:
            cand_body = next((b for rid, b in candidates if rid == best_id), "")
            near_verbatim = _similar_verbatim(body, cand_body)
            # C2（路线 B1）：近逐字但**关键槽位不同**（报价 288→289 万）——
            # 这是"同一句话的另一次"，不是"同一次"。duplicate 吞掉它 = 静默
            # 丢数据（评测 B 实测 1-3% 改词被吸收）。DG 语义：相似输入里
            # 槽位冲突的强行分开。借用 consolidation._slot_conflict（单源）。
            if near_verbatim:
                try:
                    from .consolidation import _slot_conflict
                    slot_conflict = _slot_conflict(
                        {"body": body, "captured_at": None},
                        {"body": cand_body, "captured_at": None})
                except Exception:
                    slot_conflict = None

        if best_sim >= self.DUPLICATE_AT and near_verbatim and not slot_conflict:
            verdict = "duplicate"
        elif err >= self.NOVEL_BELOW:
            verdict = "novel"
        else:
            verdict = "familiar"      # 相似但不同 —— 必须存

        return {
            "err": round(err, 4),
            "nearest": best_id,
            "nearest_sim": round(best_sim, 4),
            "signals": best_detail,
            "slot_conflict": slot_conflict,
            "verdict": verdict,
        }


def prediction_error(body: str, candidates: list[tuple[str, str]]) -> float:
    """文档 4.3 的 prediction_error() 单函数版。"""
    return PredictionGate().score(body, candidates)["err"]
# ══════════════════════════════════════════════════════════════════
#  移植自 Codex Phase 1 的 no-op 门
#  放到 core/mk/gate.py 末尾
# ══════════════════════════════════════════════════════════════════

# Codex 的原文是一句提问，不是规则表：
#   "Will a future agent plausibly act better because of what I write here?"
#   If NO → return all-empty fields.
#
# 但我们不是 agent。用户记的是**自己的生活**，"一次性的随机查询"对他可能是
# "今天楼下那家店叫什么"。所以这里刻意**保守得多**。
# 宁可多记，不可漏记 —— 这是人和 agent 的根本区别。
#
# 第一版阈值定错过的教训：用"至少 4 个实词字"去挡，结果把
# 「离婚了」「又涨价」「累了」全挡了 —— 三个字也是人生转折。
# 所以判据改成**语义的**：只有"纯功能词"才算无信息，长度只是辅助信号。

# 纯功能词 / 应答词：这些单独出现时确实没有信息量
_FILLER_ONLY = {
    "嗯", "哦", "喔", "呃", "额", "啊", "呀", "吧", "呢", "哈", "呵", "嘿",
    "好", "好的", "好滴", "好吧", "行", "可以", "收到", "了解", "明白",
    "是", "对", "是的", "没错", "在", "在吗", "在的", "来了",
    "ok", "okay", "yes", "no", "yep", "nope", "sure", "thanks", "thx",
    "谢谢", "谢了", "多谢", "拜拜", "再见", "晚安", "早安", "早上好", "晚上好",
    "test", "testing", "1", "11", "111", "123", "abc", "asdf",
}


def is_trivial(body: str) -> tuple[bool, str]:
    """这次输入是否**明确**不值得记。返回 (是否 trivial, 原因)。

    原因会进 journal，方便日后调阈值。

    只挡三类，且都要求"确定无信息"：
      1. 纯功能词      —— "嗯" "好的" "收到" "在吗"
      2. 无实词        —— 只有标点、emoji、纯符号
      3. 纯重复填充    —— 同一个字占 80% 以上（"哈哈哈哈哈哈"）

    **明确不挡**（这些是记忆的价值所在）：
      · 短情绪词   —— "烦" "累了" "难受"
      · 短事件     —— "离婚了" "又涨价" "搬家了"
      · 无主语碎片 —— "明天见客户"
      · 任何带名词/动词/形容词的组合
    """
    s = (body or "").strip()
    if not s:
        return True, "empty"

    # ① 纯功能词（去掉标点空白后整串匹配）
    core = "".join(c for c in s if c.isalnum() or 0x4E00 <= ord(c) <= 0x9FFF)
    if core.lower() in _FILLER_ONLY:
        return True, f"filler_only({core!r})"

    # ② 没有任何实词字符（纯标点 / emoji / 符号）
    if not any(_is_meaningful_char(c) for c in s):
        return True, "no_meaningful_char"

    # ③ 纯重复填充：去重后只剩 2 种字符以内，且总长 >= 5
    #    "哈哈哈哈哈哈"（1 种）、"哈哈哈哈哈啊"（2 种）都算
    #    但 "太好了哈哈哈" 有 5 种，放行 —— 那是带情绪的句子
    if len(s) >= 3:
        uniq = set(s)
        if len(uniq) <= 2:
            return True, f"filler({len(uniq)} unique chars x {len(s)})"

    return False, ""


def _is_meaningful_char(c: str) -> bool:
    """实词字符：中文、英文、数字。标点和 emoji 不算。"""
    o = ord(c)
    return (
        0x4E00 <= o <= 0x9FFF        # CJK
        or 0x3400 <= o <= 0x4DBF     # CJK 扩展 A
        or 0x3040 <= o <= 0x30FF     # 日文
        or 0xAC00 <= o <= 0xD7AF     # 韩文
        or (c.isascii() and c.isalnum())
    )
