"""BPE 子词分词：从语料学"真正的单元"（阶段36）。

为什么需要（上一轮的结论）：bigram 切分把"客户"切成"客户+户…"的碎片，
RNN 的簇样例、语言模型的 token 全是碎片——机制能验，语义看不到。
Sennrich et al. 2016《Neural Machine Translation of Rare Words with
Subword Units》：BPE 从字符出发，反复合并最高频相邻对——高频词整词保留、
低频词拆成子词。无词典、纯统计、纯 stdlib（自己的 60 行，不引 sentencepiece）。

与 bigram tokenize 的分工：
  util.tokenize   检索/图式用（bigram 保召回、零训练）
  本模块           语言模型/RNN 用（词级单元、更少 token、可反解）
验收（跨分词可比的标尺）：**BPC（bits per character）**——PPL 不能跨分词比，
BPC = NLL / (字符数 × ln2) 可以。BPE 的 BPC 应低于 bigram（单元更有信息量）。
"""
from __future__ import annotations

import math
from collections import Counter

from .util import CJK, SEG

UNK = "<unk>"


def init_split(text: str) -> list[str]:
    """初始切分：中文按单字、英文数字按整词（小写）。"""
    out: list[str] = []
    for seg in SEG.findall(text or ""):
        if CJK.match(seg):
            out.extend(list(seg))
        else:
            out.append(seg.lower())
    return out


def _merge_all(symbols: list[str], a: str, b: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


def train(k, *, merges: int = 200, min_freq: int = 3,
          max_texts: int | None = None, until_rowid: int | None = None) -> dict:
    """从库里语料学 merge 规则（可重建层：全量重写，不叠加）。

    until_rowid：只用此前的条目学规则——留出评估必须走它，
    否则 merge 规则本身看过测试文本（规则也是"学到的"，同样会泄漏）。
    """
    q = ("SELECT rowid,body FROM raw WHERE deleted_at IS NULL "
         "ORDER BY captured_at, rowid")
    rows = [dict(r) for r in k.db.execute(q)]
    if until_rowid is not None:
        rows = [r for r in rows if r["rowid"] < until_rowid]
    if max_texts:
        rows = rows[:max_texts]
    bodies = [r["body"] for r in rows]
    seqs = [s for s in (init_split(b) for b in bodies) if s]
    if not seqs:
        return {"skipped": "库里没有可切分的文本"}
    before = sum(len(s) for s in seqs)
    rules: list[tuple[str, str]] = []
    for _ in range(merges):
        pairs: Counter = Counter()
        for s in seqs:
            for i in range(len(s) - 1):
                pairs[(s[i], s[i + 1])] += 1
        if not pairs:
            break
        (a, b), cnt = pairs.most_common(1)[0]
        if cnt < min_freq:
            break
        rules.append((a, b))
        seqs = [_merge_all(s, a, b) for s in seqs]
    k.db.execute("DELETE FROM bpe_merge")
    k.db.executemany("INSERT INTO bpe_merge(rank,a,b) VALUES(?,?,?)",
                     [(i, a, b) for i, (a, b) in enumerate(rules)])
    k.db.commit()
    after = sum(len(s) for s in seqs)
    vocab = len({t for s in seqs for t in s})
    k._journal("bpe_train", "bpe_merge", None,
               after={"merges": len(rules), "before": before, "after": after})
    return {"texts": len(seqs), "merges": len(rules), "vocab": vocab,
            "tokens_before": before, "tokens_after": after,
            "compression": round(before / max(1, after), 2)}


def _rules(k) -> list[tuple[str, str]]:
    return [(r["a"], r["b"]) for r in k.db.execute(
        "SELECT a,b FROM bpe_merge ORDER BY rank")]


def encoder(k):
    """返回一个可调用分词器（闭包持有规则，训练完不必每词查表）。"""
    rules = _rules(k)

    def enc(text: str) -> list[str]:
        symbols = init_split(text)
        for a, b in rules:                     # 按 rank 顺序贪心；a 不在就跳过
            if a in symbols:
                symbols = _merge_all(symbols, a, b)
        return symbols
    return enc


def encode(k, text: str) -> list[str]:
    return encoder(k)(text)


def decode(symbols: list[str]) -> str:
    """拼接：中文直接连，英文词之间补空格（BPE 不保存原空格）。"""
    out: list[str] = []
    for s in symbols:
        if out and not (CJK.search(out[-1][-1]) and CJK.search(s[0])):
            out.append(" ")
        out.append(s)
    return "".join(out)


def bpc(nll_total: float, chars: int) -> float:
    """bits per character：跨分词可比的预测成本（PPL 不能跨分词比）。"""
    return round(nll_total / max(1, chars) / math.log(2), 3)
