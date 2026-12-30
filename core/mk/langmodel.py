"""n-gram 语言模型：插值绝对折扣 + 困惑度（阶段33，路径①信息论）。

为什么做（docs/发育蓝图.md 第 7 项 + 之前深入思考的结论）：
  系统所有置信都来自计数比例（transitions 的 P、cause 的发生率），
  校准靠事后收缩（γ）。语言模型提供的是**信息论的严格标尺**：
  困惑度 PPL = 2^H —— 预测下一 token 的平均不确定性，是 proper scoring rule。
  它让"模型说 0.7"第一次有可对照的损失函数（log loss），
  也给了校准一个新的、不依赖事后修补的来源。

开源/论文判据（先查再写）：
  Chen & Goodman 1999（《An empirical study of smoothing techniques》）：
  插值绝对折扣在小语料上接近改进 Kneser-Ney，且实现最简单——
  P_n(t|ctx) = max(c(ctx,t)-D, 0)/c(ctx) + λ(ctx)·P_{n-1}(t)，
  λ(ctx) = D · |{t: c(ctx,t)>0}| / c(ctx)（保证行归一）；
  折扣 D 由计数统计估：D = N1/(N1+2N2)（N1/N2 = 出现一次/两次的 n-gram 数）。
  **阶数不预设**：1/2/3 全部用留出困惑度选（高阶不总更好——数据稀疏）。
  不引包：kenlm/nltk.lm 都不装，纯 stdlib + sqlite（同 transitions 的规矩）。

与 neighbors 的分工：
  transitions  线程级马尔可夫（猜"下一篇属于哪个主题"）——语义粒度粗、可解释
  本模块        token 级 n-gram（猜"下一个词"）——信息论标尺、困惑度可算
两者在同一留出流上可以公平对比：命中率、Brier、ECE、log loss。
"""
from __future__ import annotations

import json
import math
from collections import Counter

from .util import _dt, _hours_between, now, tokenize

MAX_ORDER = 3
D_MIN, D_MAX = 0.05, 0.95      # 折扣夹取范围（D>1 会把行概率吸成负的）


# ---------------------------------------------------------------- 训练

def _seqs(k, days: float | None = None, until: str | None = None,
          until_rowid: int | None = None, tok=None) -> list[list[str]]:
    rows = [dict(r) for r in k.db.execute(
        "SELECT rowid,body,captured_at FROM raw WHERE deleted_at IS NULL "
        "AND valid_until IS NULL ORDER BY captured_at, rowid")]
    if until_rowid is not None:               # 信息集边界：插入序（同秒也可靠）
        rows = [r for r in rows if r["rowid"] < until_rowid]
    if until:                                 # 时间边界：训练不得看见此后的文本
        rows = [r for r in rows if (r["captured_at"] or "") < until]
    if days:
        cut = _dt(now())
        rows = [r for r in rows if _dt(r["captured_at"])
                and _hours_between(cut, _dt(r["captured_at"])) <= days]
    cut = tok or tokenize
    return [s for s in (cut(r["body"] or "") for r in rows) if s]


def _ngrams(seq: list[str], orders: int = MAX_ORDER) -> Counter:
    """一条文本内的 n-gram（不跨条：相邻文章不是同一句话）。"""
    out: Counter = Counter()
    for i, tok in enumerate(seq):
        out[(1, "", tok)] += 1
        if i >= 1:
            out[(2, seq[i - 1], tok)] += 1
        if i >= 2:
            out[(3, seq[i - 2] + " " + seq[i - 1], tok)] += 1
    return out


def train(k, *, days: float | None = None, until: str | None = None,
          until_rowid: int | None = None, tok=None) -> dict:
    """全量重建计数表（可重建层：DELETE 后重写，不叠加）。

    until：只训练这个时间戳之前的文本——留出评估必须走它，
    否则测试文本进计数表，PPL 就是作弊（本项目的老规矩：留出不泄漏）。
    """
    seqs = _seqs(k, days, until, until_rowid, tok)
    if not seqs:
        return {"skipped": "库里没有活条目"}
    total: Counter = Counter()
    for s in seqs:
        total.update(_ngrams(s))
    t = now()
    k.db.execute("DELETE FROM ngram")
    k.db.executemany(
        "INSERT INTO ngram(ord,ctx,tok,n,updated_at) VALUES(?,?,?,?,?)",
        [(o, c, tok, n, t) for (o, c, tok), n in total.items()])
    k.db.commit()
    tokens = sum(len(s) for s in seqs)
    k._journal("lm_train", "ngram", None,
               after={"texts": len(seqs), "tokens": tokens,
                      "rows": len(total)})
    return {"texts": len(seqs), "tokens": tokens,
            "vocab": len({tok for (o, _, tok), _ in total.items() if o == 1}),
            "rows": len(total)}


def observe(k, body: str) -> dict:
    """增量：把一条文本的 n-gram 计进表（与 train 同口径，可混用）。"""
    seq = tokenize(body or "")
    if not seq:
        return {"skipped": "空文本"}
    cnt = _ngrams(seq)
    t = now()
    k.db.executemany(
        "INSERT INTO ngram(ord,ctx,tok,n,updated_at) VALUES(?,?,?,?,?) "
        "ON CONFLICT(ord,ctx,tok) DO UPDATE SET n=n+excluded.n, "
        "updated_at=excluded.updated_at",
        [(o, c, tok, n, t) for (o, c, tok), n in cnt.items()])
    k.db.commit()
    return {"tokens": len(seq), "ngrams": len(cnt)}


# ---------------------------------------------------------------- 概率

class Model:
    """内存快照：三个阶的计数 + 每阶的折扣（由 N1/N2 估）。"""

    def __init__(self, counts: dict[int, dict[str, Counter]]):
        self.c = counts
        self.uni = counts.get(1, {}).get("", Counter())
        self.V = max(1, len(self.uni))
        self.N = max(1, sum(self.uni.values()))
        self.D = {}
        for o in (1, 2, 3):
            n1 = sum(1 for c in counts.get(o, {}).values()
                     for n in c.values() if n == 1)
            n2 = sum(1 for c in counts.get(o, {}).values()
                     for n in c.values() if n == 2)
            d = n1 / (n1 + 2 * n2) if (n1 + 2 * n2) else 0.5
            self.D[o] = min(D_MAX, max(D_MIN, d))

    def p_uni(self, t: str) -> float:
        """插值绝对折扣（unigram）：(c-D)+/N + λ·1/V，λ = D·types/N。"""
        c = self.uni.get(t, 0)
        types = max(1, len(self.uni))
        d = self.D[1]
        return max(c - d, 0.0) / self.N + (d * types / self.N) * (1.0 / self.V)

    def p(self, toks: list[str], t: str, order: int = MAX_ORDER) -> float:
        """P(t | toks)：三阶递归插值（toks 最多用最后 order-1 个）。"""
        if order <= 1 or not toks:
            return self.p_uni(t)
        ctx = toks[-min(len(toks), order - 1):]
        key = " ".join(ctx)
        table = self.c.get(len(ctx) + 1, {}).get(key)
        if not table:
            return self.p(toks[:-1], t, order - 1)
        c_ctx = sum(table.values())
        c = table.get(t, 0)
        d = self.D[len(ctx) + 1]
        types = max(1, len(table))
        lam = d * types / max(1, c_ctx)
        return max(c - d, 0.0) / max(1, c_ctx) + lam * self.p(toks[:-1], t, order - 1)

    def top1(self, toks: list[str], order: int = MAX_ORDER) -> tuple[str, float] | None:
        """argmax：候选只取 count 里有正数的 token（OOV 均匀质量赢不了 top1）。"""
        cands: set[str] = set()
        if order >= 3 and len(toks) >= 2:
            cands |= set(self.c.get(3, {}).get(" ".join(toks[-2:]), {}))
        if order >= 2 and toks:
            cands |= set(self.c.get(2, {}).get(toks[-1], {}))
        if cands:
            return max(((t, self.p(toks, t, order)) for t in cands),
                       key=lambda x: x[1])
        if self.uni:
            t = self.uni.most_common(1)[0][0]
            return t, self.p(toks, t, order)
        return None

    def dist(self, toks: list[str], top: int = 5) -> list[tuple[str, float]]:
        cands: set[str] = set()
        if len(toks) >= 2:
            cands |= set(self.c.get(3, {}).get(" ".join(toks[-2:]), {}))
        if toks:
            cands |= set(self.c.get(2, {}).get(toks[-1], {}))
        if len(cands) < top:
            cands |= {t for t, _ in self.uni.most_common(top)}
        scored = sorted(((t, self.p(toks, t)) for t in cands),
                        key=lambda x: -x[1])
        return scored[:top]


def load(k) -> Model:
    counts: dict[int, dict[str, Counter]] = {1: {}, 2: {}, 3: {}}
    for r in k.db.execute("SELECT ord,ctx,tok,n FROM ngram"):
        counts[r["ord"]].setdefault(r["ctx"], Counter())[r["tok"]] = int(r["n"])
    return Model(counts)


# ---------------------------------------------------------------- 评估

def perplexity(k, texts: list[str], *, order: int = MAX_ORDER,
               model: Model | None = None, tok=None) -> dict:
    """teacher forcing 困惑度：PPL = exp(平均 NLL)，按文本重置上下文。"""
    m = model or load(k)
    cut = tok or tokenize
    nll = 0.0
    n_tok = 0
    oov = 0
    for text in texts:
        toks = cut(text)
        for i, t in enumerate(toks):
            if i == 0:
                continue                       # 首 token 无上下文，不计损失（公平）
            if t not in m.uni:
                oov += 1
            p = max(m.p(toks[:i], t, order), 1e-12)
            nll -= math.log(p)
            n_tok += 1
    if not n_tok:
        return {"skipped": "空文本"}
    ppl = math.exp(nll / n_tok)
    chars = sum(len(t) for t in texts)
    return {"order": order, "tokens": n_tok, "ppl": round(ppl, 1),
            "nll": round(nll / n_tok, 3), "nll_total": round(nll, 1),
            "chars": chars,
            # BPC：跨分词可比的预测成本（PPL 不能跨分词比，BPC 可以）
            "bpc": round(nll / max(1, chars) / math.log(2), 3),
            "oov": oov, "oov_rate": round(oov / n_tok, 3),
            "uniform_ppl": m.V,
            "better_than_uniform": ppl < m.V}


def tune(k, texts: list[str], *, orders=(1, 2, 3)) -> dict:
    """留出集选阶：**哪阶最优由数据说话**，不预设高阶更好。"""
    m = load(k)
    res = {o: perplexity(k, texts, order=o, model=m)["ppl"] for o in orders}
    best = min(res, key=lambda o: res[o])
    return {"ppl": res, "best": best,
            "gain_vs_unigram": round(res.get(1, 0) - res[best], 1)
            if 1 in res else None}


def calibrate(k, texts: list[str], *, order: int = MAX_ORDER,
              model: Model | None = None, tok=None,
              buckets=((0.0, 0.1), (0.1, 0.2), (0.2, 0.35),
                       (0.35, 0.5), (0.5, 1.0001))) -> dict:
    """token 级校准：top1 置信 vs 实际命中，分桶 ECE。

    这就是"困惑度接管校准"的第一个实证口径：同一条留出流上，
    语言模型的置信能否兑现它的命中率（transitions 的 ECE 是 0.23-0.27）。
    """
    m = model or load(k)
    cut = tok or tokenize
    rows = []
    for text in texts:
        toks = cut(text)
        for i in range(1, len(toks)):
            got = m.top1(toks[:i], order)
            if not got:
                continue
            t, p = got
            rows.append((p, 1 if t == toks[i] else 0))
    n = len(rows)
    if n < 20:
        return {"samples": n, "skipped": f"样本 {n} < 20，不报 ECE（小样本是噪音）"}
    hit = sum(h for _, h in rows) / n
    conf = sum(p for p, _ in rows) / n
    out = []
    for lo, hi in buckets:
        sel = [(p, h) for p, h in rows if lo <= p < hi]
        if not sel:
            continue
        out.append({"bucket": f"{lo:.2f}-{min(hi, 1.0):.2f}", "n": len(sel),
                    "conf": round(sum(p for p, _ in sel) / len(sel), 3),
                    "acc": round(sum(h for _, h in sel) / len(sel), 3)})
    ece = sum(b["n"] / n * abs(b["acc"] - b["conf"]) for b in out)
    brier = sum((p - h) ** 2 for p, h in rows) / n
    return {"samples": n, "hit_rate": round(hit, 3),
            "mean_conf": round(conf, 3), "buckets": out,
            "ece": round(ece, 3), "brier_top1": round(brier, 4),
            "overconf": round(conf - hit, 3)}


# ---------------------------------------------------------------- 第二票（B6）

def second_vote(k, text: str, *, w_ngram: float = 0.5,
                w_rnn: float = 0.5) -> dict:
    """B6「流畅度第二票」：n-gram 困惑度 + 小模型打分，各半。

    为什么有这一票（docs/审查-架构演进与阶段一二深审-2026-11-27.md §9.2）：
    n-gram 是计数模型，未登录词会掉到均匀质量，看不见「用法上像不像」；
    离线夜训的 Elman 小模型（score_model）只前向打分、永不生成，补上这一眼。
    依据：Elman 1990（简单循环网络）；Kneser & Ney 1995（n-gram 平滑基线）；
    Ng & Jordan 2002（只用 P(token|ctx) 判别，不生成 = 判别式使用）。

    n-gram 分值换算：把困惑度按**均匀基线** V（Model 的词表大小）归一化到
    0..1 的单调位置——ngram = clip(1 - log(PPL)/log(V), 0, 1)：
    PPL=V（等同乱猜）→0，PPL→1（完全确定）→1。这是「归一化对数困惑度」，
    排序与原始 PPL 严格一致（测试的 70% 一致率按它算）。
    本函数**只读** perplexity()/gate()，不改变它们任何既有语义。

    开关 `rnn.vote` 关闭 → {"skipped": "rnn.vote=off"}；模型缺失时
    rnn 记为 None、combined 退化为 ngram（不虚报第二票存在）。
    """
    from . import score_model

    if not score_model.enabled(k):
        return {"skipped": "rnn.vote=off"}
    res = perplexity(k, [text or ""]) or {}
    ppl = res.get("ppl")
    try:
        V = max(2, int(load(k).V))
    except Exception:
        V = 2
    if ppl is None or ppl <= 0:
        ngram = 0.0
    else:
        ngram = max(0.0, min(1.0, 1.0 - math.log(max(ppl, 1.0)) / math.log(V)))

    r = score_model.vote(k, text)
    rnn_s = r["score"] if r else None
    combined = ngram if rnn_s is None else w_ngram * ngram + w_rnn * rnn_s
    return {"combined": round(float(combined), 6),
            "ngram": round(float(ngram), 6), "rnn": rnn_s,
            "ppl": ppl, "n_tokens": r["n_tokens"] if r else 0}


def report(k, *, holdout_frac: float = 0.3) -> dict:
    """一条命令看全貌：训练 + 阶数扫描 + 校准（留出按时间切，后 30%）。

    留出协议：训练用 until=测试首条的时间戳——测试文本**不**进计数表，
    否则 PPL 是作弊值（这条与 exam/real_blog 的留出规矩一致）。
    """
    rows = [dict(r) for r in k.db.execute(
        "SELECT rowid,body,captured_at FROM raw WHERE deleted_at IS NULL "
        "AND valid_until IS NULL ORDER BY captured_at, rowid")]
    rows = [r for r in rows if tokenize(r["body"] or "")]
    if len(rows) < 8:
        return {"skipped": f"文本太少（{len(rows)} 条 < 8），不评估"}
    cut = max(1, int(len(rows) * (1 - holdout_frac)))
    train_rows, test_rows = rows[:cut], rows[cut:]
    # 用 rowid 边界（信息集口径）：同秒写入的条目也能可靠切分
    r = train(k, until_rowid=test_rows[0]["rowid"])
    if r.get("skipped"):
        return r
    texts = [x["body"] for x in test_rows]
    tu = tune(k, texts)
    cal = calibrate(k, texts, order=tu["best"])
    return {"trained": r, "train_texts": len(train_rows),
            "test_texts": len(test_rows), "tune": tu, "calibration": cal,
            "note": "PPL 越低越好；uniform_ppl 词表均匀基线；ECE 越小校准越好"}
