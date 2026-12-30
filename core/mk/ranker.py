"""
排序器 —— 把"融合权重是常量"改成"权重从错题里学"。

为什么需要它
------------
三路召回的 RRF 权重（util.ROUTE_W）、热度的 0.15、摘要的 0.4、工作记忆的
1.25、遗忘的 0.97 —— 这些数字全是拍的。它们不算错，但对**某一个人的库**
不是最优：有人写日记，"全文命中"远比"向量命中"可信；有人写代码片段，
反过来。人脑不背这套常数，它靠"上次这么排错了"来调。

为什么不用梯度下降的大模型
--------------------------
排序器只有 18 个特征，样本是系统自己造的。RankNet 的 pairwise logistic
（Burges 2005, "Learning to Rank using Gradient Descent"）足够，
CPU 上几百轮 SGD 是毫秒级。微调 embedding 是另一件事，成本高一个数量级、
收益不确定 —— 不在这一层做。

训练样本从哪来（关键：不需要人工标注）
--------------------------------------
从库里每条记忆取 2-3 个**最有辨识度的词**当线索（模拟"只记得几个词"），
拿它去检索。命中了自己就是正例；同一批结果里排在目标前面的其它条目是
负例 —— 那是系统**当前的混淆集**，也就是它的错题本（hard negatives，
ANCE / RocketQA 的做法）。学的是"把错题里该往前的那条往前"。

这也解释了"越用越聪明"的真实机制：库越大，混淆集越难，错题越有价值；
但如果没有这个排序器，库越大只会越吵。学习是对抗干扰的唯一手段。

三条护栏
--------
· **影子模式**：先只记录不改序，`mk rank --diff` 能看见它会怎么改。
· **上线门槛**：留出集 hit@1 提升才建议开；不开照样跑。
· **可回滚**：权重存在 kv 里，删掉就回到常量权重，行为与今天完全一致。

特征为什么是这些
----------------
不是"能想到的都放进去"，而是**RRF 表达不了的东西**才有价值：
  · 每一路单独命中没有 —— RRF 把它们揉成一个分，学不到"这一路该不该信"。
  · 词面覆盖率 / 精确短语 —— RRF 只看名次，不看覆盖了几个查询词。
  · 图度数 —— 枢纽条目会被 PPR 抬起来，这是干扰源，要能被压下去。
  · 长度、时间、唤醒度 —— 先验，与相关性正交。
"""
from __future__ import annotations

import json
import math
import random
from datetime import datetime, timezone

from .util import clamp as _clip, tokenize, tokenize_cached

# 顺序即语义：一旦上线，只能在**末尾追加**，不能在中间插入 ——
# 旧权重的下标会整体错位，模型会静默变成另一个模型。
FEATURES = [
    "log_rrf",      # 融合分（对数压缩，RRF 本身是 1/rank 量级）
    "r_fts",        # 下面六路是"谁把我带进来的"
    "r_vec",
    "r_near",
    "r_graph",
    "r_ppr",
    "r_alias",
    "overlap",      # 查询词被覆盖的比例
    "exact",        # 整串出现在正文里
    "heat",         # 热度（0..1）
    "access",       # log1p(被提取次数)/5
    "recency",      # exp(-天数/30)
    "length",       # log1p(字数)/6
    "degree",       # log1p(加权度)/4 —— 枢纽惩罚
    "digest",       # 摘要层归属强度
    "wm",           # 是否在工作记忆里
    "arousal",      # 情绪唤醒度
    "cold",         # 来自冷层（归档）
]
DIM = len(FEATURES)



def _days_since(ts: str | None) -> float:
    if not ts:
        return 365.0
    try:
        d = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - d).total_seconds() / 86400.0)
    except ValueError:
        return 365.0


class Ranker:
    """线性 pairwise 排序器。`w` 的长度是 DIM + 1（末位是偏置）。

    特征**标准化**后再线性组合。不标准化的话，overlap（0..1）和 log_rrf
    （1.4..2）量纲不同，梯度会被大尺度特征吃掉，学出来的权重也没法比较。
    标准化统计量存在 meta 里，跟着权重一起走 —— 换库时旧权重直接失效，
    这是好事：它本来也只对训练它的那个分布有效。
    """

    def __init__(self, w: list[float], mu: list[float] | None = None,
                 sd: list[float] | None = None, meta: dict | None = None):
        self.w = list(w)
        self.mu = list(mu) if mu else [0.0] * DIM
        self.sd = [s if s > 1e-6 else 1.0 for s in (sd or [1.0] * DIM)]
        self.meta = dict(meta or {})

    # ---------------------------------------------------------- 打分
    def z(self, x: list[float]) -> list[float]:
        return [_clip((xi - m) / s, -4.0, 4.0)
                for xi, m, s in zip(x, self.mu, self.sd)]

    def margin(self, x: list[float]) -> float:
        s = self.w[-1]
        for wi, zi in zip(self.w, self.z(x)):
            s += wi * zi
        return s

    def gain(self, x: list[float]) -> float:
        """把 margin 变成**乘性增益**，不是绝对分。

        为什么是乘性：现有打分器已经把所有信号揉进了一个 0..1 的尺度，
        再叠一个绝对分等于把两套单位硬加。乘性增益只表达"该往前/往后多少"，
        而且 log 空间里可加 —— 离线评估和在线排序用的是同一个式子。
        夹在 e^±1.2（≈0.30x..3.32x）：任何一条特征都不该单独翻盘。
        """
        return math.exp(_clip(self.margin(x), -1.2, 1.2))

    def to_json(self) -> str:
        return json.dumps({"w": self.w, "mu": self.mu, "sd": self.sd,
                           "meta": self.meta}, ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "Ranker | None":
        try:
            d = json.loads(s)
            w = [float(v) for v in d["w"]]
            mu = [float(v) for v in d.get("mu", [0.0] * DIM)]
            sd = [float(v) for v in d.get("sd", [1.0] * DIM)]
        except (ValueError, KeyError, TypeError):
            return None
        if len(w) != DIM + 1 or len(mu) != DIM or len(sd) != DIM:
            return None
        return cls(w, mu, sd, d.get("meta"))


def load(k) -> Ranker | None:
    raw = k.kv_get("rank.w")
    return Ranker.from_json(raw) if raw else None


def save(k, rk: Ranker):
    k.kv_set("rank.w", rk.to_json())


def mode(k) -> str:
    m = k.kv_get("rank.mode", "off")
    return m if m in ("off", "shadow", "on") else "off"


# ======================================================================
#  特征
# ======================================================================
def _features(k, rids, q: str, cand: dict[str, float], routes: dict[str, set],
              heat: dict, digest_members: dict[str, float],
              wm_ids: set[str], cold_ids: set[str]) -> dict[str, list[float]]:
    """给一批候选算特征。只查一次 raw、一次 degree —— 逐条查库是百 ms 级。"""
    rids = [r for r in rids if r]
    if not rids:
        return {}
    ph = ",".join("?" * len(rids))
    rows = {r["id"]: r for r in k.db.execute(
        f"SELECT id,body,occurred_at,captured_at,arousal FROM raw WHERE id IN ({ph})",
        rids)}
    deg: dict[str, float] = {}
    for r in k.db.execute(
            "SELECT rid, SUM(w) AS s FROM ("
            f"  SELECT src AS rid, weight AS w FROM idx_edge WHERE src IN ({ph}) "
            "     AND invalidated_at IS NULL "
            "  UNION ALL "
            f"  SELECT dst AS rid, weight AS w FROM idx_edge WHERE dst IN ({ph}) "
            "     AND invalidated_at IS NULL"
            ") GROUP BY rid", rids + rids):
        deg[r["rid"]] = float(r["s"] or 0.0)

    qt = {t for t in tokenize(q or "") if len(t) > 1}
    qn = max(1, len(qt))
    out: dict[str, list[float]] = {}
    for rid in rids:
        r = rows.get(rid)
        if not r:
            continue
        body = r["body"] or ""
        bt = {t for t in tokenize_cached(body) if len(t) > 1}
        rt = routes.get(rid, set())
        h = heat.get(rid)
        out[rid] = [
            math.log1p(100.0 * float(cand.get(rid, 0.0))),
            1.0 if "fts" in rt else 0.0,
            1.0 if "vec" in rt else 0.0,
            1.0 if "near" in rt else 0.0,
            1.0 if "graph" in rt else 0.0,
            1.0 if "ppr" in rt else 0.0,
            1.0 if "alias" in rt else 0.0,
            (len(qt & bt) / qn) if qt else 0.0,
            1.0 if (q and q in body) else 0.0,
            float(h["score"]) if h else 0.5,
            math.log1p(float(h["access_count"])) / 5.0 if h else 0.0,
            math.exp(-_days_since(r["occurred_at"] or r["captured_at"]) / 30.0),
            min(1.0, math.log1p(len(body)) / 6.0),
            min(1.0, math.log1p(deg.get(rid, 0.0)) / 4.0),
            float(digest_members.get(rid, 0.0)),
            1.0 if rid in wm_ids else 0.0,
            float(r["arousal"] or 0.0),
            1.0 if rid in cold_ids else 0.0,
        ]
    return out


# ======================================================================
#  训练
# ======================================================================
def _df_map(k) -> dict[str, int]:
    """全库词项文档频率。训练是离线动作，扫一遍正文可以接受（10k 条 < 1s）。"""
    df: dict[str, int] = {}
    for r in k.db.execute(
            "SELECT body FROM raw WHERE deleted_at IS NULL AND length(body) >= 12"):
        for t in {t for t in tokenize_cached(r["body"]) if len(t) > 1}:
            df[t] = df.get(t, 0) + 1
    return df


def _cue(body: str, df: dict[str, int], n_docs: int, max_terms: int = 3,
         *, mode: str = "idf", salt: str = "") -> str | None:
    """造一个"残缺线索"：取 2-3 个词，保持原文顺序。

    为什么不直接用整句：整句包含完整语序，检索几乎必中，学不到区分度。
    为什么要保持顺序：中文里词序本身就是线索（"上海 出差" vs "出差 上海"）。

    mode 是**查询构造方式**，训练和评估必须用不同的一种（2026-11-23 修）：
      idf     取 IDF 最高的几个词 —— 训练用。它天然指向唯一那篇，
              拿它评估等于"用答案出题"，内部 hit@1 会虚高到 100%。
      random  **随机**取 3 个内容词 —— 评估用。更像"凭零散印象搜"，
              同主题的几篇会打平，排序器有没有用才看得出来。
    同一篇文档两种构造都确定性（random 用 rid 的哈希做种子），换进程不变。
    """
    toks = [t for t in tokenize(body) if len(t) > 1]
    if len(toks) < 2:
        return None
    seen: list[str] = []
    for t in toks:
        if t not in seen:
            seen.append(t)
    if len(seen) < 2:
        return None
    if mode == "random":
        import hashlib
        rnd = random.Random(
            int.from_bytes(hashlib.blake2b((salt or body).encode(),
                                           digest_size=4).digest(), "big"))
        pick = set(rnd.sample(seen, min(max_terms, len(seen))))
        ordered = [t for t in seen if t in pick]
    else:
        # IDF 降序取前 max_terms 个，再按出现顺序排回去
        scored = sorted(seen, key=lambda t: (-math.log((n_docs + 1) / (df.get(t, 0) + 1)), t))
        pick = set(scored[:max_terms])
        ordered = [t for t in seen if t in pick]
    return " ".join(ordered) if len(ordered) >= 2 else None


def _pairs_from(k, rows, df: dict, n_docs: int, *, max_items: int,
                n_neg: int = 6, seed: int = 20261121) -> tuple[list, int]:
    """造训练对：一条线索 → 一个正例 + 若干混淆负例。

    返回 (pairs, miss)。pairs 的元素是 (x_pos, x_neg, weight)，
    weight=2 表示"这条负例当时排在正例前面"——错得越明显，梯度越大。
    """
    rnd = random.Random(seed)
    rnd.shuffle(rows)                       # 抽样要覆盖不同来源，不能只取最早的
    rows = rows[:max_items]
    pairs, miss = [], 0
    for r in rows:
        cue = _cue(r["body"], df, n_docs)
        if not cue:
            continue
        # capture=True：只取"未干预的基线 + 特征"，不许排序器插一脚，
        # 否则模型会拿自己上一次的输出当老师（自我蒸馏的死循环）。
        hits = k.recall(cue, k=20, log=False, use_wm=False, capture=True)
        feats = getattr(k, "_last_feats", {}) or {}
        if not hits:
            miss += 1
            continue
        pos_ids = {r["id"]} | {h["id"] for h in hits
                               if r["id"] in (h.get("merged") or [])}
        pos = [(h["score"], h["id"]) for h in hits if h["id"] in pos_ids]
        neg = [(h["score"], h["id"]) for h in hits if h["id"] not in pos_ids][:n_neg]
        if not pos or not neg:
            continue
        # 正例取排名最高的那个（其余别名与它同分，重复加样本只会放大同一条）
        bs, bid = max(pos, key=lambda x: x[0])
        xp = feats.get(bid)
        if not xp:
            continue
        for sc, nid in neg:
            xn = feats.get(nid)
            if xn:
                pairs.append((xp, xn, 2.0 if sc > bs else 1.0))
    return pairs, miss


def _real_pairs(k, *, limit: int = 200) -> tuple[list, int]:
    """从 feedback 表造**真实**训练对 —— 人说的，不是系统自己出题。

    一条"我用了"在训练里的价值远高于十条自造线索：自造线索考的是
    "从残缺提示能不能找回原文"，真实查询考的是"我当时到底在找什么"，
    后者包含系统猜不到的语义（"那个方案"指的是哪一次）。

    构不成对的两种情况直接跳过，不硬造：
      · 只有 wrong 没有 used —— 知道哪条不对，但不知道哪条对
      · 标了 used 却没被召回 —— 那是**召回**的问题，排序器救不了，
        把这种情况塞进训练集只会教模型拟合噪声

    真实对权重 3.0：一条真实标签至少顶三条合成样本的量级（不是精确值，
    是"人比脚本可信"的一个工程表达）。
    """
    rows = list(k.db.execute(
        "SELECT raw_id,query,kind FROM feedback WHERE query<>'' "
        "ORDER BY at DESC LIMIT ?", (limit,)))
    if not rows:
        return [], 0
    by_q: dict[str, dict] = {}
    for r in rows:
        by_q.setdefault(r["query"], {"used": [], "wrong": []})[r["kind"]].append(r["raw_id"])

    pairs, hit_q = [], 0
    for q, g in by_q.items():
        if not g["used"]:
            continue
        hits = k.recall(q, k=20, log=False, capture=True)
        feats = getattr(k, "_last_feats", {}) or {}
        got = {h["id"] for h in hits}
        pos = [rid for rid in g["used"] if rid in got]
        if not pos:
            continue
        hit_q += 1
        negs = [rid for rid in g["wrong"] if rid in got]
        negs += [h["id"] for h in hits if h["id"] not in g["used"]][:6]
        for p_ in pos:
            for n_ in dict.fromkeys(negs):        # 去重且保序
                xp, xn = feats.get(p_), feats.get(n_)
                if xp and xn:
                    pairs.append((xp, xn, 3.0))
    return pairs, hit_q


def _stats(pairs) -> tuple[list[float], list[float]]:
    n = 0
    s = [0.0] * DIM
    s2 = [0.0] * DIM
    for xp, xn, _ in pairs:
        for x in (xp, xn):
            n += 1
            for j in range(DIM):
                s[j] += x[j]
                s2[j] += x[j] * x[j]
    if not n:
        return [0.0] * DIM, [1.0] * DIM
    mu = [v / n for v in s]
    sd = []
    for j in range(DIM):
        var = max(0.0, s2[j] / n - mu[j] ** 2)
        sd.append(math.sqrt(var) if var > 1e-12 else 1.0)
    return mu, sd


def fit(pairs, *, epochs: int = 400, lr: float = 0.12, l2: float = 1e-3,
        seed: int = 7) -> tuple[list[float], list[float], list[float], dict]:
    """pairwise logistic（RankNet）：让正例的 margin 比负例高。

    σ(m_neg − m_pos) 是"排错了"的概率，梯度就是 −σ·(z_pos−z_neg)。
    bias 不参与正则（否则会被拉向 0，改变基础分布）。

    为什么标准化后再训：不标准化时 overlap 的权重会飙到 9，gain 直接饱和成
    "有重叠就 ×3.3"的硬门 —— 那是把排序器退化成 if/else。标准化后各特征
    权重在同一量纲上比较，增益是连续的。
    """
    mu, sd = _stats(pairs)
    w = [0.0] * (DIM + 1)
    if not pairs:
        return w, mu, sd, {"loss_first": 0.0, "loss_last": 0.0, "epochs": 0}

    def z(x):
        return [max(-4.0, min(4.0, (v - m) / s))
                for v, m, s in zip(x, mu, sd)]

    zp = [( [a - b for a, b in zip(z(xp), z(xn))], wt)
          for xp, xn, wt in pairs]
    rnd = random.Random(seed)
    idx = list(range(len(zp)))
    loss_first = loss_last = None
    for ep in range(epochs):
        rnd.shuffle(idx)
        tot = 0.0
        for i in idx:
            d, wt = zp[i]
            m = 0.0
            for j in range(DIM):
                m += w[j] * d[j]
            if m > 30:
                s = 1.0
            elif m < -30:
                s = 0.0
            else:
                s = 1.0 / (1.0 + math.exp(-m))
            tot += -math.log(max(s, 1e-12)) * wt
            g = -(1.0 - s) * wt * lr
            for j in range(DIM):
                w[j] -= g * d[j] + l2 * w[j] * lr
        if ep == 0:
            loss_first = tot
        loss_last = tot
    return w, mu, sd, {"loss_first": round(loss_first or 0.0, 4),
                       "loss_last": round(loss_last or 0.0, 4), "epochs": epochs}


# ======================================================================
#  评估
# ======================================================================
def _probe_rows(k, limit: int, seed: int = 99) -> list:
    rows = list(k.db.execute(
        "SELECT id, body, occurred_at, captured_at FROM raw "
        "WHERE deleted_at IS NULL AND length(body) >= 12"))
    random.Random(seed).shuffle(rows)
    return rows[:limit]


def _metrics(ranks: list[int | None]) -> dict:
    n = max(1, len(ranks))
    hit1 = sum(1 for r in ranks if r == 1) / n
    hit5 = sum(1 for r in ranks if r and r <= 5) / n
    mrr = sum((1.0 / r) for r in ranks if r) / n
    return {"n": len(ranks), "hit@1": round(hit1, 4),
            "hit@5": round(hit5, 4), "mrr": round(mrr, 4),
            "found": sum(1 for r in ranks if r)}


def evaluate(k, rk: Ranker | None, *, probes: int = 60, kk: int = 10,
             since: str | None = None, until: str | None = None,
             rows: list | None = None, df: dict | None = None,
             cue_mode: str = "idf") -> dict:
    """在自造线索上评估：基线 vs 排序器。返回两组指标 + 逐条的变化。

    评估**不用** recall 的排序结果直接算 —— 那已经是基线。
    基线名次取返回列表里的位置；学习名次取 score×gain 重排后的位置。
    两者用的是同一批候选，差别只来自重排，这才叫对照。

    必须 `capture=True`：否则模型已经上线时，返回的 score 里已经含了增益，
    再乘一次就是自己跟自己比，评估会虚高。
    """
    rows = rows if rows is not None else _probe_rows(k, probes)
    df = df if df is not None else _df_map(k)
    n_docs = k.db.execute(
        "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
    base_ranks: list[int | None] = []
    learn_ranks: list[int | None] = []
    moved = {"up": 0, "down": 0, "same": 0}
    misses = 0
    in_cand = 0                     # 目标是否进过候选池（区分"没召回"和"没排上"）
    for r in rows:
        cue = _cue(r["body"], df, n_docs, mode=cue_mode, salt=r["id"])
        if not cue:
            continue
        # 取 5 倍深度的候选再评 @kk。只取 kk 条的话，排在 11-50 位的正解
        # 根本进不了评估视野，排序器的"救回来"能力会被系统性低估
        # （实测：只看前 10 时 hit@1 0.48，给 50 条候选时 0.65）。
        hits = k.recall(cue, k=max(kk * 5, 30), log=False, use_wm=False,
                        since=since, until=until, capture=True)
        feats = getattr(k, "_last_feats", {}) or {}
        if not hits:
            misses += 1
            base_ranks.append(None)
            learn_ranks.append(None)
            continue
        order = [h["id"] for h in hits]
        # 被折叠进 canonical 的也算命中：它和代表条目是同一件事。
        pos_ids = {r["id"]} | {h["id"] for h in hits
                               if r["id"] in (h.get("merged") or [])}
        if r["id"] in feats:
            in_cand += 1
        b = next((i + 1 for i, rid in enumerate(order[:kk]) if rid in pos_ids), None)
        base_ranks.append(b)
        if rk is None:
            learn_ranks.append(b)
            continue
        scored = []
        for h in hits:
            x = feats.get(h["id"])
            scored.append((h["score"] * (rk.gain(x) if x else 1.0), h["id"]))
        scored.sort(key=lambda t: -t[0])
        l2 = next((i + 1 for i, (_, rid) in enumerate(scored[:kk])
                   if rid in pos_ids), None)
        learn_ranks.append(l2)
        if b and l2:
            moved["up" if l2 < b else ("down" if l2 > b else "same")] += 1
    out = {"base": _metrics(base_ranks), "learn": _metrics(learn_ranks),
           "moved": moved, "miss": misses, "in_cand": in_cand,
           "cue_mode": cue_mode}
    out["delta_hit1"] = round(out["learn"]["hit@1"] - out["base"]["hit@1"], 4)
    out["delta_mrr"] = round(out["learn"]["mrr"] - out["base"]["mrr"], 4)
    return out


def train(k, *, max_items: int = 300, probes: int = 60, epochs: int = 400,
          seed: int = 20261121) -> dict:
    """造题 → 训练 → 留出评估 → 存权重。

    切分按 **id 的稳定哈希**，不按顺序：按顺序切的话，训练集永远是早年、
    留出集永远是近期，"学到的"会变成"时代的差异"。
    """
    rows = list(k.db.execute(
        "SELECT id, body FROM raw WHERE deleted_at IS NULL AND length(body) >= 12"))
    if len(rows) < 8:
        return {"ok": False, "why": f"样本太少（{len(rows)} 条，至少 8 条）"}
    # 稳定哈希切分：Python 的 hash() 每个进程都加盐，同一个库两次训练会
    # 切出不同的留出集 —— 那样"这次比上次好"有一半是抽样噪声。
    import hashlib

    def fold(rid: str) -> int:
        return hashlib.blake2b(rid.encode(), digest_size=4).digest()[0] % 5

    hold = {r["id"] for r in rows if fold(r["id"]) == 0}
    if len(hold) < 3:
        hold = {r["id"] for r in rows[:max(3, len(rows) // 5)]}
    train_rows = [r for r in rows if r["id"] not in hold]

    # 训练对：只从训练集造题。做法是把"要预测的那条"临时藏起来不现实
    # （会改变候选池），所以用 id 过滤 —— 属于留出集的条目在造题时跳过。
    df = _df_map(k)
    pairs, miss = _pairs_from(k, train_rows, df, len(rows),
                              max_items=max_items, seed=seed)
    # 真实反馈优先：有就用，且排在合成样本前面（_stats 按顺序累加，
    # 顺序不影响结果，但调试时一眼能看出前 N 对是人给的）。
    real, real_q = _real_pairs(k)
    pairs = real + pairs
    if not pairs:
        return {"ok": False, "why": "造不出训练对（线索都命中了同一条，或索引为空）"}

    w, mu, sd, fit_info = fit(pairs, epochs=epochs, seed=seed)
    rk = Ranker(w, mu, sd, {"features": FEATURES, "pairs": len(pairs),
                            "trained_at": datetime.now(timezone.utc)
                            .isoformat(timespec="seconds")})
    hold_rows = [r for r in rows if r["id"] in hold]
    # 评估用**另一种查询构造**（random，凭零散印象搜），不用训练时的 IDF 取词。
    # 旧版两边都用 IDF：评估等于"用答案出题"，内部 hit@1 冲到 100%，
    # 端到端只 +3pp——评测会撒谎，这里是第二次踩同一个坑。
    ev = evaluate(k, rk, rows=hold_rows[:max(20, probes)], cue_mode="random")
    ev_same = evaluate(k, rk, rows=hold_rows[:max(20, probes)], cue_mode="idf")

    # 上线门槛：在**没见过的查询构造**上 hit@1 至少 +5pp。
    # 只喊"我训练了"不算数；+1pp 这种量级在 20-60 条样本上就是一条命中，
    # 那是抽样噪声，不是能力。
    # 留出集太小（<20 条）时不下结论 —— 只保存、不上线。
    enough = ev["base"]["n"] >= 20
    better = enough and ev["delta_hit1"] >= 0.05
    rk.meta.update({"pairs": len(pairs), "eval": {"base": ev["base"],
                                                  "learn": ev["learn"]},
                    "eval_family": ev["cue_mode"],
                    "eval_same_family": {"base": ev_same["base"],
                                         "learn": ev_same["learn"]},
                    "enough": enough})
    save(k, rk)
    if better and mode(k) == "off":
        k.kv_set("rank.mode", "shadow")
    return {"ok": True, "pairs": len(pairs), "real_pairs": len(real),
            "real_queries": real_q, "fit": fit_info, "eval": ev,
            "eval_same_family": ev_same, "eval_family": ev["cue_mode"],
            "promoted": better, "mode": mode(k), "miss": miss,
            "enough": enough,
            "weights": {n: round(v, 3) for n, v in zip(FEATURES, w)}}


# ======================================================================
#  能力曲线 —— "越用越聪明"到底是不是真的
# ======================================================================
def curve(k, *, probes: int = 30, buckets: int = 4) -> list[dict]:
    """按库的**时间跨度**切片，看同样一批线索在不同规模的记忆上是否更准。

    这是对"越用越聪明"最诚实的检验：候选池随 until 缩小，干扰随之减少。
    如果小库更准、大库更糊，说明增长带来的干扰已经超过收益 ——
    那才是需要治的病，而不是"再多存点就聪明了"。

    切片用时间而不是条目数：重建 N 条的子库要重新编码，成本高，
    而且编码器是固定的，抽子集不会改变分布，只会改变干扰量。

    时间字段**先 occurred 后 captured**：导入的历史条目 captured_at 全是
    导入那一天，按它切片会把"三年日记"压成一个点，曲线只剩一根柱子。
    """
    rows = [r for r in k.db.execute(
        "SELECT id,body,COALESCE(occurred_at,captured_at) AS ts FROM raw "
        "WHERE deleted_at IS NULL AND length(body) >= 12 ORDER BY ts")
        if r["ts"]]
    if len(rows) < 8:
        return []
    df = _df_map(k)
    out, last_cut = [], None
    probe_ids: set[str] = set()
    for i in range(1, buckets + 1):
        idx = min(len(rows) - 1, max(0, int(len(rows) * i / buckets) - 1))
        cut = rows[idx]["ts"]
        if cut == last_cut:
            continue                    # 同一时间戳（批量导入）不重复出柱
        last_cut = cut
        pool = [r for r in rows if r["ts"] <= cut]
        if not probe_ids:
            # 探测集只在**最小的那一柱**里抽，之后固定不变。
            # 每柱重抽的话，比的不是"库变大后的同一批线索"，是"不同的题"，
            # 曲线会变成抽样噪声的噪声。
            base_pool = list(pool)
            random.Random(99).shuffle(base_pool)
            probe_ids = {r["id"] for r in base_pool[:probes]}
        sub = [r for r in pool if r["id"] in probe_ids]
        if len(sub) < 3:
            continue
        ev = evaluate(k, load(k), rows=sub, until=cut, df=df)
        out.append({"cut": cut, "corpus": len(pool), "n": ev["base"]["n"],
                    "base": ev["base"], "learn": ev["learn"],
                    "miss": ev["miss"], "in_cand": ev["in_cand"]})
    return out


# ======================================================================
#  接进检索
# ======================================================================
class RankerMixin:
    """在候选打分之后、折叠之前插一刀。

    为什么在折叠**之前**：折叠会丢条目，一条被折叠掉的条目如果本该是正解，
    它连被重排的机会都没有。重排必须看到完整的候选集。
    """

    def _rank_stage(self, warm, cold, q, cand, routes, heat,
                    digest_members, wm_ids, capture: bool = False):
        if not warm and not cold:
            return warm, cold
        # 默认路径（off 且不取样）**一点活都不干**：算特征要两条额外 SQL
        # 加每条一次 canonical 查询，放在每次检索里就是给所有人加税，
        # 只为少数开了排序器的人服务。off 必须和没有这个功能时一样快。
        if not capture and mode(self) == "off":
            return warm, cold
        if not capture and load(self) is None:
            return warm, cold          # 开了 on 但没权重：等于没开，别白算
        all_items = warm + cold
        top = sorted(all_items, key=lambda x: -x[0])[:80]
        cold_ids = {rid for _, rid, _ in cold}
        feats = _features(self, [rid for _, rid, _ in top], q, cand, routes,
                          heat, digest_members, wm_ids, cold_ids)
        if not feats:
            return warm, cold
        # 输出侧用的是折叠后的代表条目，特征也得给它一份 —— 否则评估时
        # 命中的是 canonical，查不到特征，增益恒为 1，等于没训。
        for rid in list(feats):
            try:
                canon = self._canonical(rid)
            except Exception:
                continue
            if canon != rid and canon not in feats:
                feats[canon] = list(feats[rid])
        self._last_feats = feats
        if capture:
            return warm, cold

        rk = load(self)
        m = mode(self)
        if not rk or m == "off":
            return warm, cold

        def rescore(items):
            out = []
            for sc, rid, rrf in items:
                x = feats.get(rid)
                out.append((sc * (rk.gain(x) if x else 1.0), rid, rrf))
            return out

        if m == "shadow":
            # 只记录不改序：看一眼它会怎么改，再决定要不要让它改。
            base = [rid for _, rid, _ in sorted(top, key=lambda x: -x[0])][:10]
            new = [rid for _, rid, _ in sorted(rescore(top), key=lambda x: -x[0])][:10]
            self._last_rank_diff = {
                "before": base, "after": new,
                "moved": sum(1 for a, b in zip(base, new) if a != b)}
            return warm, cold
        self._last_rank_diff = None
        warm2 = sorted(rescore(warm), key=lambda x: -x[0])
        cold2 = sorted(rescore(cold), key=lambda x: -x[0])
        return warm2, cold2
