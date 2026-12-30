"""
检索路径 —— 三路召回、RRF 融合、图扩展、重复折叠、冷层兜底。

从 kernel.py 拆出来的原因：这四条路径（编码 / 检索 / 巩固 / 遗忘）
本来就是文档里的四个阶段，放在一个 1300 行的类里，改一处要看三处。
方法通过 mixin 组合回 MiniKernel，调用方不受影响。
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from datetime import datetime, timezone

from . import embed as embed_mod
from . import lexicon
from .util import (MIN_RRF, ROUTE_W, RRF_K, _norm_ts, fts_query, near_query,
                   tokenize_cached as _tc,
                   CONCLUSION_CUES, parse_time_cue,
                   now, tokenize)


# 语义型查询的标记：「为什么/怎么/如何」问的是意思，不是原话。
_SEMANTIC_CUES = ("为什么", "怎么", "如何", "原理", "区别", "影响", "推荐",
                  "值得", "优缺点", "怎么看", "怎么办", "能不能", "是不是",
                  "该不该", "适合", "有没有")


# 样板文字：抓来的博客正文里夹着「上一页 / 下一页 + 邻篇标题」。
# 标题查询会在邻篇的导航行里"逐字命中"，把邻篇顶到第一位
# （实测 6/124 条标题因此从第 1 掉到第 2）。
_BOILERPLATE = ("上一页", "下一页", "上一篇", "下一篇", "相关文章", "推荐阅读",
                "继续阅读", "猜你喜欢", "本文链接")


# 查询类型 → 每路权重倍数。只对"语义查询"动权重，而且很轻。
# 逐字查询**不压向量**——实测（130 篇）：压 vec 会让"标题找文"掉 6pp、
# "改写"掉 11pp；多数查询既不是原文也不是问句，对它们两边都别动。
# 英文功能词：AND 精确路不该带着它们去匹配（中文 bigram 天然没有这问题，
# 英文词级 tokenize 后 "what is did the" 会把 AND 打成 0 命中、逼进 OR 噪声区）。
_EN_FUNC = frozenset("""
what who when where why how which whose did does do is are was were be been
am the a an of to in on at for with and or but not you your my me he she
they them his her its their this that these those there then than so if
about into over under after before between during from by as it i we us
""".split())

QTYPE_W = {
    "default": {"fts": 1.0, "vec": 1.0, "near": 1.0},
    "verbatim": {"fts": 1.0, "vec": 1.0, "near": 1.0},
    # 语义查询：实测（9 条改写，130 篇）把 vec 从 2.0 抬到 2.2~3.6、
    # fts 压到 0.7，hit@1 一点没动 —— 名次由 RRF 位次决定，±10% 的权重
    # 翻不动序。**不拿未证实的东西改行为**，所以留中性，等真正的
    # 分数级融合（P2）再说。
    "semantic": {"fts": 1.0, "vec": 1.0, "near": 1.0},
}


def _verbatim_content(body: str, qn: str) -> bool:
    """查询整串是否出现在正文里（不是导航/推荐位）。

    命中点前后 20 字的窗口里出现样板词 → 不算。同一篇里还有别处命中就继续找。
    """
    norm = re.sub(r"\s+", "", body or "")
    i = norm.find(qn)
    while i >= 0:
        ctx = norm[max(0, i - 20):i + len(qn) + 20]
        if not any(b in ctx for b in _BOILERPLATE):
            return True
        i = norm.find(qn, i + 1)
    return False


def _query_type(q: str) -> str:
    """查询类型 —— 决定字面路和语义路谁说了算。

    2026-11-23 修（评估 P1-5）：同一个 RRF 权重对两种查询都次优。
    实测（130 篇真实语料）：
      · 原文 16 字片段：BGE hit@1 57%，比哈希后端（70%）还低——
        向量路把"主题相近但原文不同"的帖子抬到了 top-1；
      · 语义改写：hit@1 33%，又需要向量路说话。
    判据只用查询自身（不看库）：
      semantic  含疑问/求解释标记，或以问号结尾
      verbatim  去掉空白标点后 ≥6 字，且不像问句 —— "找我说过的那句话"
      default   短关键词，维持原有权重
    """
    t = (q or "").strip()
    if not t:
        return "default"
    if any(c in t for c in _SEMANTIC_CUES) or t.endswith(("?", "？")):
        return "semantic"
    core = re.sub(r"[\s\W_]+", "", t)
    return "verbatim" if len(core) >= 6 else "default"


def _age_days(ts: str | None) -> float:
    """距今天数。解析失败按 10 年算 —— 近因先验宁可不给分，不能给错分。"""
    if not ts:
        return 3650.0
    try:
        d = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - d).total_seconds() / 86400.0)
    except ValueError:
        return 3650.0



# synonym 折叠的质量门（评测 B/C + v10 回归，2026-11-24）：
# 权重门不可行——真实改写对 0.905-0.915，同风格英文长文里也有 ≥0.93 的边，分不开。
# 相似度分语域算：本系统分词是相邻 bigram，紧凑中文的改写对
# （"客户说明天来"→客户/户说/说明/天来）共享 token 只有 0.14-0.17，
# 词级 Jaccard 分不出"同一件事"和"同一文风"——CJK 正文改用**字符集 Jaccard**；
# 拉丁正文用内容词 Jaccard（lexicon 过滤，函数词会虚增英文重叠）。
# 实测分得开：v10 三兄弟（同事件）字符 J 0.57-0.71，同风格英文长文词 J ≤0.247。
def _is_cjk_body(body: str) -> bool:
    CJK = sum(1 for c in (body or "") if "\u4e00" <= c <= "\u9fff")
    return CJK >= 0.7 * max(1, len((body or "").replace(" ", "")))


def _fold_jaccard(body_a: str, body_b: str) -> float:
    """折叠相似度：语域自适应（见上）。"""
    if _is_cjk_body(body_a) and _is_cjk_body(body_b):
        sa = {c for c in body_a if "\u4e00" <= c <= "\u9fff"}
        sb = {c for c in body_b if "\u4e00" <= c <= "\u9fff"}
        return len(sa & sb) / max(1, len(sa | sb))
    ta = {t for t in _tc(body_a) if len(t) > 1 and lexicon.is_content(t)}
    tb = {t for t in _tc(body_b) if len(t) > 1 and lexicon.is_content(t)}
    return len(ta & tb) / max(1, len(ta | tb))


def _cfg_num(obj, key: str, default: float) -> float:
    """读一个数值配置，读不到/读坏了就退回默认值（不抛）。"""
    try:
        return float(obj.kv_get(key, str(default)))
    except (TypeError, ValueError):
        return float(default)


_SYN_FOLD_CJK = 0.50      # 字符集 Jaccard：同一件事的不同说法共享几乎所有字
_SYN_FOLD_WORD = 0.30     # 内容词 Jaccard：英文改写 0.4+，同文风长文 ≤0.247
class RetrievalMixin:
    def _route_weight(self, route: str) -> float:
        """每一路的可信度。向量路按**后端**给权重，不是按套路给。

        同样排第 1，bge 命中的是"意思对"，哈希命中的是"词形像" ——
        把两者当同等证据，等于让词形噪声和语义信号一起投票。
        基准实测（600 条，bge 后端，改写族 = 口语说法、正文不含该词）：
            vec 权重 0.9 → 2.5：hit@5 0.30 → 0.55+，精确族 1.000 不掉。
        哈希后端保持 0.9：它没有语义，抬权重只是放大碰撞。
        """
        w = ROUTE_W.get(route, 1.0)
        if route == "vec":
            auto = 2.0 if "bge" in (getattr(self._embed, "name", "") or "") else ROUTE_W["vec"]
            w = float(self.cfg("route.w.vec") or auto)
        return w

    def _fts_ids(self, match: str, keep, limit: int = 100) -> list[str]:
        """FTS 路的两段式：评分只碰 idx_fts（bm25 对全部命中行打分，
        JOIN 会让每行都做一次索引回查——10 万条库实测省 ~20ms），
        取 raw_id 用 LIMIT 后的批量 IN。"""
        # 评测 E 的磁铁条目：长文 90 个 chunk 会在本列表里重复 90 次，
        # add() 按名次累加 RRF → 单条目叠 90 票、独霸 top1（英文片段
        # hit@1 掉到 0-32%）。按条目保序去重：每条只投一票，取它最好名次
        # 的 chunk；chunk 扫描量放大补足去重后的条目数。
        rids = [r[0] for r in self.db.execute(
            "SELECT rowid FROM idx_fts WHERE idx_fts MATCH ? "
            "ORDER BY bm25(idx_fts) LIMIT ?", (match, limit * 6))]
        if not rids:
            return []
        marks = ",".join("?" * len(rids))
        order = {rid: i for i, rid in enumerate(rids)}
        rows = self.db.execute(
            f"SELECT rowid, raw_id FROM idx_chunk WHERE rowid IN ({marks})",
            rids).fetchall()
        pairs = sorted(((order[r["rowid"]], r["raw_id"]) for r in rows),
                       key=lambda x: x[0])
        seen: set = set()
        out: list = []
        for _, rid in pairs:
            if rid in seen or not keep(rid):
                continue
            seen.add(rid)
            out.append(rid)
            if len(out) >= 50:
                break
        return out

    def recall(self, q: str, k: int = 10, *, log: bool = True,
               since: str | None = None, until: str | None = None,
               time_field: str = "auto", as_of: str | None = None,
               stance: str | None = None, include_archived: bool = False,
               expand: bool = True, context: bool = False,
               with_judges: bool = True, digests: bool = True,
               use_wm: bool = True, with_confidence: bool = True,
               ppr: bool | None = None,
               entities: list[str] | None = None,
               capture: bool = False) -> list[dict]:
        """三路召回 + RRF 融合 + 图扩展 + 重复折叠 + 冷层兜底。

        与 v1 的差别（每一条都是"写了但没接线"的修复）：
          · 向量路真的用 idx_chunk.vec（不再永远 NULL）
          · 邻近路替代了从未写入过的实体路
          · 融合之后再走一步图扩展（HippoRAG 的单跳版）
          · 重复条目折叠到 canonical，不再让同一件事占满 top-k
          · 归档条目在热层不够时被召回，并当场复活

        `entities` 参数保留是为了兼容 v1 调用方，现在不起作用。
        """
        q = (q or "").strip()
        # 每次检索都重置侧信道。否则早退（空查询）或异常时，
        # 调用方会读到**上一次**的置信度和提醒 —— 长驻进程里这就是假信息。
        self._last_meta = {}
        self._alias_note = None      # 别名标注只描述本次检索，不跨调用残留
        self._ppr_paths = None       # 联想路径（--explain 用），同样不跨调用
        self._last_feats = {}        # 排序器特征（训练/评估用，训练时必读）
        self._last_rank_diff = None  # 影子模式的对照（不改序，只记录）
        # 时间线索解析（报告问题 4）：「昨天的事」必须是硬过滤，
        # 不是把"昨天"当 bigram 软匹配。调用方显式给了 since/until 时不覆盖。
        tc = parse_time_cue(q) if q else None
        if tc and tc.get("past") and since is None and until is None:
            since, until = tc["past"]
        elif tc and tc.get("future"):
            tc_future = tc["cue"]
        else:
            tc_future = None
        since_s, until_s = _norm_ts(since), _norm_ts(until, end=True)
        as_of_s = _norm_ts(as_of, end=True)
        if not q and not since_s:
            return []
        if ppr is None:
            # 2026-12-11 转正：ppr.on 已删，默认无条件启用 PPR（调用方仍可显式传 ppr=False）。
            ppr = True

        # meta **延迟加载**：keep 首次碰到某 id 才查（主键点查 + 本次检索 memo）。
        # 全表预载曾是 10 万条库 150ms/次的主犯——实际 keep 只会碰到几百个候选。
        meta_memo: dict[str, object] = {}

        def keep(rid: str) -> bool:
            if rid in meta_memo:
                m = meta_memo[rid]
            else:
                m = self.db.execute(
                    "SELECT captured_at,occurred_at,valid_from,valid_until,deleted_at "
                    "FROM raw WHERE id=?", (rid,)).fetchone()
                meta_memo[rid] = m
            if not m or m["deleted_at"]:
                return False
            # auto（默认）：优先发生时间、回落捕获时间——导入的历史
            # captured_at 全是导入日，按它过滤"上周"会把历史全灭（实测）。
            if time_field == "occurred":
                ts = m["occurred_at"]
            elif time_field == "captured":
                ts = m["captured_at"]
            else:
                ts = m["occurred_at"] or m["captured_at"]
            if not ts:
                return False
            if since_s and ts < since_s:
                return False
            if until_s and ts > until_s:
                return False
            if as_of_s and m["captured_at"] > as_of_s:
                return False
            # 事实覆盖（supersede）：被新事实取代的旧事实默认退场。
            # 但 asof(过去某天) 仍能看到它——那是"当时有效"的事实，
            # 这正是 valid_from/valid_until 这两个字段存在的意义。
            vu = m["valid_until"]
            if vu and (as_of_s is None or as_of_s >= vu):
                return False
            return True

        cand: dict[str, float] = {}
        routes: dict[str, set] = {}
        vec_thr = float(self.cfg("vec.min_sim"))

        # 查询类型 → 每路权重倍数（2026-11-23）。默认 1.0 不动任何既有行为。
        # 逐字查询：字面路抬、向量路压——向量对"原文对得上"没有发言权；
        # 语义查询：反过来。改的是**同一批候选的投票权重**，不新增/不删候选。
        qtype = _query_type(q) if q else "default"
        qmult = QTYPE_W.get(qtype, QTYPE_W["default"])

        def add(route: str, ids: list[str], *, uniform: bool = False):
            w = self._route_weight(route) * qmult.get(route, 1.0)
            # 回路体检（C6）：记录每路被调用次数，不改变融合结果。
            # 0 次 = 真死分支；被调用但 0 命中 = 空转，不算死。
            _tot = getattr(self, "_branch_totals", None)
            if _tot is None:
                _tot = {}
                self._branch_totals = _tot
            _tot[route] = int(_tot.get(route, 0)) + 1
            for i, rid in enumerate(ids):
                cand[rid] = cand.get(rid, 0.0) + w / (RRF_K + (1 if uniform else i + 1))
                routes.setdefault(rid, set()).add(route)

        # ① 全文（BM25）—— **先严后宽**：
        #    fts_query 出来的是 OR，三个词命中任何一个都算，10 万条库里
        #    能匹配上万行，bm25 要全排一遍（实测 136ms/次）。
        #    先用 AND 试：命中够多就用它（更准且快得多），不够再退回 OR。
        #    单关键词查询没有 AND 可言，直接走 OR。
        fq = fts_query(q)
        exact_n = 0          # ①路 AND 的精确命中数（融合守卫用）
        if fq:
            ids = []
            toks = [t for t in tokenize(q)
                    if len(t) > 1 and t not in lexicon.WEAK_TERMS
                    and t not in _EN_FUNC][:6]
            if len(toks) >= 2:
                try:
                    ids = self._fts_ids(" AND ".join(f'"{t}"' for t in toks), keep)
                except sqlite3.OperationalError:
                    ids = []
            # OR 兜底只**补位**，不再整体替换：AND 的精确命中排前、
            # OR 的宽命中殿后（LoCoMo 实测：5882 轮闲聊语料上，旧逻辑
            # 用 OR 整体替换 AND，bm25 被 "caroline" 这类高频人名支配，
            # 寒暄轮刷屏、证据句跌出 top-5）。
            if len(ids) < 10:
                try:
                    more = self._fts_ids(fq, keep)
                    seen = set(ids)
                    ids = ids + [x for x in more
                                 if not (x in seen or seen.add(x))]
                except sqlite3.OperationalError:
                    pass
            exact_n = len(ids) if len(toks) >= 2 else 0
            add("fts", ids)          # 词法路恒在（守卫只影响"要不要加倍"）

        # 融合守卫（2026-11-25，预注册冲刺）：词法精确命中够多时，
        # 联想层（ppr/digest/graph）**只加成不注入**。
        # 外部基准实测：LoCoMo 闲聊语料上 ppr/digest 注入把词法证据挤出
        # top-5，融合 hit@5 19.9% < 裸 FTS 25.4%（消融臂同证）。
        # 判据只用事实（AND 命中条数），不猜"这是不是精确查询"。
        try:
            exact_min = int(float(self.cfg("fusion.exact_min")))
        except (TypeError, ValueError):
            exact_min = 3
        # 默认关：摘要路/图扩展的既有契约（噪声下也能找回、邻居进结果）
        # 与"精确时只加成不注入"互斥，谁做默认要由基准外的真实使用决定。
        # 外部基准（预注册冲刺）用 BENCH_KV=fusion.exact_guard=1 显式打开。
        exact = (str(self.kv_get("fusion.exact_guard", "0")) != "0"
                 and exact_n >= exact_min)
        # 精确命中时词法路加倍：RRF 是名次制，向量路的"零相似也排第 3"
        # 会稀释词法证据；AND 全中说明词面已足够特异，让它主导名次。
        if exact and fq:
            add("fts", ids)
            add("fts", ids)

        # ② 向量（chunk 级余弦，按 raw 取最大 —— v1 只取第一块，是错的）
        qv: list[float] | None = None
        scored: list[tuple[float, str]] = []
        if q:
            try:
                qv = embed_mod.query_vec(self._embed, q)
                scored = self._vector_hits(qv, vec_thr, keep)
                # **vec 自信度自适应判据试过，被数据否决（2026-11-29），已回滚**：
                # 想法是"vec top1 相似度远高于地板时全票、勉强过线时让位"。
                # 实测三类场景 top1 分布：改写中位 0.639 / 模糊 0.732 / 多金标 0.763
                # —— **多金标最需要 vec 让位，它的 top1 却最高；改写最需要 vec
                # 主导，top1 却最低**。任何单调映射都会把改写族打崩（0.320→0.147）。
                # 区分"vec 该让位"和"vec 该主导"的信息不在 vec 自己的分数里，
                # 融合时不可得。要突破需要查询类型的可靠分类（现 _query_type 只
                # 认中文疑问标记，英文 "what" 判不了），或历史反馈学出的路由表。
                # 相似度为 0 的条目不能进排名：RRF 只看名次，
                # "零相似也排第 3"会凭空造出得分（v1 踩过）。
                add("vec", [rid for _, rid in scored[:50]])
            except Exception:
                pass

        # ③ 短语邻近（要求查询词在文中彼此靠近，精度路）
        nq = near_query(q)
        if nq:
            try:
                add("near", self._fts_ids(nq, keep))
            except sqlite3.OperationalError:
                pass

        # ④ 近期先验（只在给了时间窗时启用：最近提过的事更容易被想起）
        if since_s:
            try:
                rows = self.db.execute(
                    "SELECT id FROM raw WHERE deleted_at IS NULL "
                    "ORDER BY captured_at DESC LIMIT 100").fetchall()
                add("recent", [r["id"] for r in rows if keep(r["id"])][:50])
            except sqlite3.OperationalError:
                pass

        # ⑤ 摘要层：先定位"大概哪一段"，再靠下面两处影响融合
        #    （注入 reps + 给该 period 的成员加权）。见 _digest_route 的三条约束。
        digest_members: dict[str, float] = {}
        if digests and q and k:
            dinj, digest_members, _ = self._digest_route(q)
            # exact 时不注入，只保留 digest_members 的加权（加成不注入）
            if dinj and not exact:
                add("digest", [r for r in dinj if keep(r)])

        # ⑤' 工作记忆：**不产生候选，只加权重**。
        #    注意力不是证据 —— 它只能让"此刻在想的"更容易被选中，
        #    不能让一条无关的旧东西挤进来。
        wm_ids: set[str] = set(self._wm_ids()) if use_wm else set()

        # ⑥ 未索引的条目兜底：刚写下的东西索引还没建，但用户马上就想搜。
        #    只扫"没有 chunk"的那几十条，不做全表 LIKE。
        if q:
            # 只在索引队列有积压时才扫——NOT EXISTS 反连接在 10 万条库上 58ms，
            # 而队列空时这条路由注定返回空。
            pending = self.db.execute(
                "SELECT count(*) FROM task_queue WHERE done_at IS NULL AND kind='index'"
            ).fetchone()[0]
            miss = self.db.execute(
                "SELECT id,body FROM raw r WHERE r.deleted_at IS NULL "
                "AND NOT EXISTS (SELECT 1 FROM idx_chunk c WHERE c.raw_id=r.id) LIMIT 50"
            ).fetchall() if (pending or self.kv_get("needs_rebuild") == "1") else []
            toks = [t for t in tokenize(q) if len(t) > 1]
            hits = [r["id"] for r in miss
                    if keep(r["id"]) and (q in r["body"] or any(t in r["body"] for t in toks))]
            add("unindexed", hits[:20])

        # ⑥' 追问：**只在一条候选都没有时**才把上文补进查询重检一遍。
        #     "没有结果"是事实，"这是不是追问"是猜测 —— 只用事实做判据。
        follow = None
        if use_wm and q and not cand:
            follow = self._wm_followup(q)
            if follow:
                try:
                    fq2 = fts_query(follow)
                    if fq2:
                        rows = self.db.execute(
                            "SELECT c.raw_id FROM idx_fts JOIN idx_chunk c "
                            "ON c.rowid = idx_fts.rowid WHERE idx_fts MATCH ? "
                            "ORDER BY bm25(idx_fts) LIMIT 30", (fq2,)).fetchall()
                        add("followup", [r["raw_id"] for r in rows if keep(r["raw_id"])])
                    fv = embed_mod.query_vec(self._embed, follow)
                    add("followup", [rid for _, rid in self._vector_hits(fv, vec_thr, keep)[:30]])
                except Exception:
                    pass

        # ⑦ 图扩展：内容路先定候选，邻居只做加成，不单独构成命中
        #    只在"已经过门槛"的种子上扩展，否则会把一堆噪声邻居拉进来。
        #
        #    边是**无向**的：shares_terms 和 temporal 都没有方向语义，
        #    v2.1 之前只沿 src 出边找，等于一半的边白建。
        #
        #    temporal 是"那一天还发生了什么"，属于情景上下文，默认关闭：
        #    定向查询里混进不相干的邻居是噪声，不是上下文。
        #    传 context=True 才会沿着序列边扩展。
        if expand and cand:
            seeds = [(rid, sc) for rid, sc in cand.items() if sc >= MIN_RRF]
            seeds.sort(key=lambda x: (-x[1], x[0]))
            # synonym 恒在（它是语义近邻，不是情景上下文）；
            # temporal 仍只在 context=True 时参与（v2 原则）。
            # （'assoc' 谓词已随联想层撤出生产删除：再无写入方，查询恒空。）
            preds = ("'shares_terms','synonym','alias'"
                     + (",'temporal'" if context else ""))
            # exact 模式不扩图：精确命中已经够支撑，扩进来的邻居天然低分，
            # 会挤占名额（与 ppr/digest 同一条纪律：只加成不注入）。
            #
            # 注入系数（2026-11-26 体检 g7）：原写死 0.25，桥接条目（A→B→C
            # 里的 C）进得了前 40 但排不进前 5 —— 注入分衰减太狠，名次被
            # 内容路的普通候选压住。改为可配置；**两跳**（经由一个已经是
            # graph 来源的中转节点到达）再乘 0.7：桥要走，但不能走到天边。
            #
            # 系数扫描实测（2026-11-26，60 组 A→B→C 桥接，图开）：
            #   0.25（原值）→ 中位 16、前5 0/60
            #   0.5        → 中位 15、前5 0/60
            #   1.0        → 中位 5、 前5 40/60
            #   1.5        → 中位 1、 前5 50/60   ← 拐点
            #   1.8/2.0    → 中位 1、 前5 50/60   （1.5 之后不再变好）
            # 取 1.5（拐点最小值）。敢给到 >1 的理由：种子的 sc 是 RRF 的
            # **相对**分值，乘 1.5 只是把桥接拉到"与直接命中同量级"，
            # 不是给它超权；g2 三组在 0.5~1.8 区间完全不动（精确 100%），
            # 说明这个系数只影响"只有图才走得到"的那类候选。
            g_inject = _cfg_num(self, "retrieval.graph_inject", 1.5)
            # 两跳默认 **关**（2026-11-26 实测定论）：
            #   开两跳 → g7 中位名次 5→1（略好），但 test_v9 的
            #   "关 PPR 时 C 基本不可达" 从 0/5 变成 4/5 —— 图扩展把
            #   PPR 的活干了，多跳检索的独有价值被抹平。
            #   分工：**图扩展管单跳（快、便宜），PPR 管任意跳（慢、贵）**。
            #   需要更强桥接时把 retrieval.graph_hop2 设成 0.7 再开。
            hop2 = _cfg_num(self, "retrieval.graph_hop2", 0.0)

            def _spread(rids, factor, into: dict, temporal_factor: float = 1.0):
                """沿边扩散一波；返回这一波新注入的 (id, 分数)。

                temporal（时间邻居）单独给系数：它是**情景上下文**，
                只在 context=True 时参与，语义是"那阵子还发生了什么"，
                不是"内容相关"。用同一个注入系数会让它反超内容命中
                （2026-11-26 实测：1.5 时"晚上吃了牛肉面"压过"索引结构"，
                v2 的"序列邻居排在内容命中之后"失败）。
                """
                born = []
                # 需要知道每条边是什么谓词 → 用带 pred 的邻接查询。
                # **不能用 _edge_adj**：它按 (count, max_rowid) 缓存，而
                # replay 只改 weight 不改行数 → 缓存命中会读到练习前的旧权重
                # （2026-11-26 实测：v9"练过的边让 B 的图分量提升"变成
                # 0.0031→0.0031 完全不动）。图扩展每拍只查几十条边，不贵。
                for sid, sc in rids:
                    for other, w, pred in self._neighbors_pred(
                            sid, preds=preds, limit=8):
                        if other in cand or other in into or not keep(other):
                            continue
                        f = factor * (temporal_factor if pred == "temporal"
                                      else 1.0)
                        val = sc * f * w
                        into[other] = val
                        born.append((other, val))
                for other, _ in born:
                    cand[other] = into[other]
                    routes.setdefault(other, set()).add("graph")
                return born

            # 时间邻居的额外衰减（默认 0.25，与旧写死的注入系数同量级）
            t_inject = _cfg_num(self, "retrieval.graph_inject_temporal", 0.25)
            t_rel = t_inject / g_inject if g_inject else 0.25

            # 第一跳：内容路种子 → 邻居
            wave1: dict[str, float] = {}
            born1 = _spread([] if exact else seeds[: max(k * 2, 10)],
                            g_inject, wave1, temporal_factor=t_rel)
            # 第二跳：第一跳里最强的几个再往外走一格（衰减 hop2）。
            # 只走前 8 个、每个 4 条边：桥要过河，不能把整片岸都搬过来。
            if born1 and hop2:
                born1.sort(key=lambda x: (-x[1], x[0]))
                _spread(born1[:8], g_inject * hop2, {})

        # ⑥'' 别名扩展：查「老张」时把「张伟」的记忆也带进来（标注可能同一人）。
        #    只走 explicit（用户亲口说的别名）；rule 候选不参与扩展——
        #    0.6 的"可能是同一人"默认污染检索，是 conjunction error 的工程版。
        if q:
            try:
                alias_surfaces = []
                for term in {t for t in tokenize(q) if len(t) > 1} | {q.strip()}:
                    x = self.alias_expand(term)
                    if x:
                        other = (x["canonical"] if x["variant"] == term
                                 else x["variant"])
                        alias_surfaces.append(other)
                alias_surfaces = [x for x in set(alias_surfaces) if x]
                if alias_surfaces:
                    fts_a = fts_query(" OR ".join(alias_surfaces))
                    if fts_a:
                        rows_a = self.db.execute(
                            "SELECT c.raw_id FROM idx_fts JOIN idx_chunk c "
                            "ON c.rowid = idx_fts.rowid WHERE idx_fts MATCH ? "
                            "ORDER BY bm25(idx_fts) LIMIT 20", (fts_a,)).fetchall()
                        alias_ids = [r["raw_id"] for r in rows_a if keep(r["raw_id"])]
                        if alias_ids:
                            add("alias", alias_ids)
                            self._alias_note = alias_surfaces
            except Exception:
                pass

        # ⑦' 迭代扩散（PPR）：把激活沿边传播到单跳够不到的桥接条目。
        #    种子只取过门槛的前 15 个；注入的**不含种子** —— 种子已在候选里，
        #    这一路的价值是 A→B→C 里只能靠边走到的 C。
        #    走 RRF 门槛自然限流：权重 0.8 下注入名次 10 之后自动落选。
        # query-to-edge 种子（HippoRAG 2，ICML 2025）：边词面 ∩ 查询 ≥1 的
        # 端点作低权重种子——关系匹配上了，即使正文本身没被 fts 命中。
        # 这是 RRF 之外的独立入口，所以放在 cand 判空之前。
        q_tokens = {t for t in tokenize(q) if len(t) > 1} if q else set()
        term_seeds: dict[str, float] = {}
        if ppr and q_tokens and not exact:
            likes = " OR ".join(["terms LIKE ?"] * len(q_tokens))
            params = [f"%{t}%" for t in sorted(q_tokens)]
            hits_edges = self.db.execute(
                "SELECT DISTINCT src, dst, terms FROM idx_edge "
                f"WHERE invalidated_at IS NULL AND pred='shares_terms' AND ({likes})",
                params).fetchall()
            for r in hits_edges:
                if not any(t in (r["terms"] or "").split(",")
                           for t in q_tokens):
                    continue                    # LIKE 子串误中，词面精确裁决
                for rid in (r["src"], r["dst"]):
                    if rid not in cand:
                        term_seeds.setdefault(rid, 0.3)
        if term_seeds:
            add("ppr", sorted(term_seeds))

        if ppr and (cand or term_seeds) and not exact:
            # 种子只取**内容路**的候选。图注入来的条目已经是传播结果，
            # 再拿它当种子等于二次计票，而且 _ppr_route 会把种子从输出里
            # 剔掉 —— 桥接条目会因此连 "ppr" 这一路都拿不到（v16 实测）。
            seed_items = sorted(((rid, sc) for rid, sc in cand.items()
                                 if sc >= MIN_RRF
                                 and "graph" not in routes.get(rid, ())),
                                key=lambda x: (-x[1], x[0]))[:15]
            if seed_items or term_seeds:
                try:
                    seeds_all = dict(seed_items)
                    for rid, w in term_seeds.items():
                        seeds_all[rid] = max(seeds_all.get(rid, 0.0), w)
                    ppr_ids = self._ppr_route(seeds_all, keep, preds, q_tokens)
                    if ppr_ids:
                        add("ppr", ppr_ids)
                except Exception:
                    pass

        # ⑦'' 逐字路：查询整串出现在正文里 = "就是这句话"。
        #     只在 verbatim 查询上启用（短关键词会命中太多），且**同权**——
        #     都含这句话的几条之间谁更像，这一路不知道，交给已有 RRF 排。
        #     实测（30 条 16 字原文片段）：BGE hit@1 57% → 见 docs 报告。
        if q and qtype == "verbatim":
            qn = re.sub(r"\s+", "", q)
            if len(qn) >= 6:
                hit_ids: list = []
                if cand:
                    ids = list(cand)[:400]
                    ph = ",".join("?" * len(ids))
                    hit_ids = [r["id"] for r in self.db.execute(
                        f"SELECT id, body FROM raw WHERE id IN ({ph})", ids)
                        if _verbatim_content(r["body"] or "", qn)]
                if not hit_ids:
                    # 兜底：候选集没有不等于库里没有。评测 C 的教训——同质集群
                    # （研究日志/同主题长文互相挤占）会把逐字命中的目标挤出候选。
                    # 行数有界（raw.scan_budget，默认 5000），超界放弃。
                    try:
                        scan_budget = int(self.kv_get("raw.scan_budget", "5000"))
                    except (TypeError, ValueError):
                        scan_budget = 5000
                    n_rows = self.db.execute(
                        "SELECT count(*) c FROM raw WHERE deleted_at IS NULL "
                        "AND valid_until IS NULL").fetchone()["c"]
                    if n_rows <= scan_budget:
                        hit_ids = [r["id"] for r in self.db.execute(
                            "SELECT id, body FROM raw WHERE deleted_at IS NULL "
                            "AND valid_until IS NULL")
                            if _verbatim_content(r["body"] or "", qn)]
                if hit_ids:
                    add("verbatim", hit_ids, uniform=True)

        # ⑧ 打分：相关性门槛 + 热度微调 + 摘要层加成 + 判断过滤
        # heat 只查**候选**——全表扫描曾是 10 万条库 300ms/次的主犯
        # （recall 每次都把 10 万行热度载入 dict，而候选只有几百条）。
        heat = {r["raw_id"]: r for r in self.db.execute(
            "SELECT raw_id,score,access_count,archived_at FROM heat "
            f"WHERE raw_id IN ({','.join('?' * len(cand) or 'NULL')})",
            list(cand))} if cand else {}
        judge_now: dict[str, str] = {}
        if stance:
            for r in self.db.execute(
                    "SELECT raw_id,stance FROM judge WHERE valid_until IS NULL"):
                judge_now[r["raw_id"]] = r["stance"]

        # B2 试过三次调整融合层的"共识"信号，全部失败，代码已删（结论留在这里）：
        #   ① k 60→10：模糊族 0.720→0.173。k 大时单路 rank1 只有 1/61、压不过三路
        #      累加；k 小到 10 时单路高名次的虚高被放大，干扰项胜出。k 必须留大。
        #   ② 按路数算共识奖励：改写族 0.320→0.147。多路同现 ≈ **字面多发**，
        #      而改写族恰恰是"字面不该发"——fts/near 碰巧命中就凑成"多路"。
        #   ③ 按跨模态（字面/语义）算共识：改写族 0.320→0.267，仍然有害。
        # 结论：六路召回已处在很紧的平衡上，加强任何一类信号都会把它推向字面路。
        # **融合层没有免费的午餐**，要动只能换机制（如 xQuAD 式覆盖），不能调权重。

        # 查询词覆盖度（2026-11-29）：同模板近邻（只差会议名/金额）会把
        # 「含全部查询词」的金标挤出前五——精确族回归 1.000→0.72 的根因
        # （digest/vec 给模板相似度加权，字面全命中反而没有加分）。
        # 做法：2–8 个内容词时，按 body 实际含有的查询词比例给乘性加成
        # （全覆盖 ×1.25、半覆盖 ×1.05）。只加在候选内，不引入新候选；
        # 自然语言长问句（>8 词）不启用，避免长文「碰巧含词」翻盘。
        q_toks: set[str] = set()
        cov_bodies: dict[str, str] = {}
        cov_rank: dict[str, int] = {}
        try:
            qt = set(self._content_tokens(q))
            if 2 <= len(qt) <= 8 and cand:
                q_toks = qt
                ids = list(cand)
                ph = ",".join("?" * len(ids))
                cov_bodies = {r["id"]: (r["body"] or "") for r in self.db.execute(
                    f"SELECT id, body FROM raw WHERE id IN ({ph})", ids)}
        except Exception:
            q_toks, cov_bodies = set(), {}

        warm, cold = [], []
        # 情态影响检索：心情偏了，记忆的取用也会偏。
        # 轻度负性 → 情绪一致性（更容易想起同类的事）；
        # 重度负性 → 切"修复模式"，反而偏向温和的记忆，避免反刍。
        mood = self.mood()
        val_map: dict[str, float] = {}
        if abs(mood["valence"]) > 0.15:
            val_map = self._entry_valence()

        _intero_mod = None
        _som = None
        try:
            # 2026-12-11 转正：interoception.on 已删，默认无条件启用内感受偏置。
            from . import interoception as _intero
            _intero_mod = _intero
            _som = _intero.somatic(self)
        except Exception as e:                          # noqa: BLE001
            self._last_meta["interoception_error"] = (
                f"{type(e).__name__}: {e}"[:120])

        # 先做与旧实现相同的入门过滤，只给真正参与打分的候选取 CORT 因子
        # （它可能查库）；随后候选打分是纯函数，可以安全地做拍内扇出。
        _pre_items = [
            (rid, rrf) for rid, rrf in cand.items()
            if not (rrf < MIN_RRF and "graph" not in routes.get(rid, ()))
            and not (stance and judge_now.get(rid) != stance)]
        _cort = {rid: self._cort_bias(rid) for rid, _ in _pre_items}

        def _score_one(item):
            rid, rrf = item
            # 图扩展的条目分数天然低（父分×0.25×权重），不能拿内容路的标准卡它
            if rrf < MIN_RRF and "graph" not in routes.get(rid, ()):
                return None
            if stance and judge_now.get(rid) != stance:
                return None
            h = heat.get(rid)
            score = rrf * (1.0 + 0.15 * ((h["score"] if h else 0.5) - 0.5))
            # 摘要层加成：只说"大概在这一段"，不替内容路做决定。
            # 上限 +40%：不足以让一条无关条目翻盘，但足以把同分段里的
            # "那阵子的"排到前面。
            if rid in digest_members:
                score *= 1.0 + min(0.40, 0.8 * digest_members[rid])
            # 工作记忆：+25% 封顶。它在"还活跃着"这件事上很强，在"相关内容"
            # 这件事上没有任何断言 —— 所以只能加权，不能给入场券。
            if rid in wm_ids:
                score *= 1.25
            if val_map:
                ev = val_map.get(rid, 0.0)
                if mood["repair"]:
                    score *= 1.0 + 0.25 * ev           # 偏向正性
                else:
                    score *= 1.0 + 0.25 * mood["valence"] * ev
            # CORT 形成模式：应激相关 ×1.3、无关 ×0.6（Diamond 检索受损）。
            # 重度负性修复模式（mood["repair"]）下，前额叶抗反刍机制优先，
            # 压制 CORT 形成期的应激偏向（否则 1.3/0.6=2.17× 会淹没修复加权）。
            if not mood["repair"]:
                score *= _cort.get(rid, 1.0)
            # 内感受偏置（2026-11-30，默认关）：同一件事在疲劳/清醒下
            # 的检索权重略有不同；只乘 ±10%，不改内容与候选集。
            if _som is not None and _intero_mod is not None:
                score *= 1.0 + _intero_mod.bias_from(
                    _som, val_map.get(rid, 0.0))
            cov_full = False
            if q_toks:
                body = cov_bodies.get(rid) or ""
                if body:
                    cov = sum(1 for t in q_toks if t in body) / len(q_toks)
                    score *= 0.85 + 0.4 * cov
                    cov_full = cov >= 0.999
            # 两层排序：全词命中层优先（标准 IR 的 AND 组优先于 OR 组）。
            # 只记标记、不改分数尺度——下游 MMR/阈值仍看 score；元组形状
            # 不变（下游按 3 元组解包）。
            return (score, rid, rrf, cov_full,
                    bool(h and h["archived_at"]))

        from . import parallel as _parallel
        _res = _parallel.map(self, _score_one, _pre_items,
                             name="recall-score", timeout_ms=200)
        if not _res["ok"]:
            # 分支异常/超时：整段顺序重算，保证行为不因并行而改变。
            self._last_meta["parallel_score_error"] = [
                r["error"] for r in _res["results"] if not r["ok"]][:3]
            _res = _parallel.map(self, _score_one, _pre_items,
                                 name="recall-score", sequential=True)
        for _r in _res["results"]:
            if not _r["ok"] or _r["value"] is None:
                continue
            score, rid, rrf, cov_full, archived = _r["value"]
            cov_rank[rid] = 0 if cov_full else 1
            (cold if archived else warm).append((score, rid, rrf))
        warm.sort(key=lambda x: (cov_rank.get(x[1], 1), -x[0]))
        cold.sort(key=lambda x: (cov_rank.get(x[1], 1), -x[0]))
        # ⑧'' 轻量重排（2026-11-26 体检 g2）：融合只给名次、不给"有多像"。
        #      695 条 query 里模糊组 hit@5 41%、hit@1 只有 6.7% —— 找得到但
        #      排不到第一。原因：8 条同项目同动作的条目在 RRF 里分差 <0.01，
        #      谁排第一几乎由分块顺序决定。这里用**已有的**字面重合（_fold_jaccard）
        #      和 embed 余弦做一次对比归一化，只在"分数接近"的一段里改序。
        warm = self._rerank_stage(warm, q, exact)
        # ⑧''' 时间衰减（默认关）：近的更容易被想起，但"越新越对"不是普适规律，
        #      开着会改变现有回归的排序，所以只做开关、默认不启用。
        warm = self._recency_stage(warm)
        # ⑧' 学出来的重排（rank.mode: off / shadow / on）。
        #     放在折叠之前：折叠会丢条目，被丢掉的那条如果本该是正解，
        #     连被重排的机会都没有。capture=True 时只记录特征、不改序，
        #     训练和评估要的就是"未干预的基线 + 特征"这一个快照。
        warm, cold = self._rank_stage(warm, cold, q, cand, routes, heat,
                                      digest_members, wm_ids, capture=capture)

        # ⑨ 重复折叠：duplicate_of 指向 canonical，同一件事只占一个名额
        picked: list[tuple[float, str, float, bool]] = []
        seen: set[str] = set()
        alias: dict[str, list[str]] = {}
        for bucket, is_cold in ((warm, False), (cold, True)):
            for score, rid, rrf in bucket:
                canon = self._canonical(rid, include_synonym=(as_of_s is None))
                if canon in seen:
                    alias.setdefault(canon, []).append(rid)
                    continue
                seen.add(canon)
                s = score * (0.7 if (is_cold and not include_archived) else 1.0)
                picked.append((s, canon, rrf, is_cold))
        # ⑧.5 慢皮层 v1（2026-11-30）：查询词的经验权重加成，只加成不注入。
        # 默认关（slow_cortex.on=0）时逐位同旧；开启后上限 +10%，压不过词法证据。
        if q and picked:
            try:
                from . import slow_cortex as _slow
                if _slow.on(self):
                    _qt = [t for t in tokenize(q) if len(t) > 1]
                    if _qt:
                        _sw = _slow.weights(self, _qt)      # 一次查库
                        _ids = [rid for _, rid, _, _ in picked[:400]]
                        _ph = ",".join("?" * len(_ids))
                        _bodies = {
                            r["id"]: (r["body"] or "")
                            for r in self.db.execute(
                                f"SELECT id,body FROM raw WHERE id IN ({_ph})",
                                _ids)}
                        picked = [
                            (sc * _slow.boost_from_weights(
                                _sw, _bodies.get(rid, ""), _qt),
                             rid, rrf, cold)
                            for sc, rid, rrf, cold in picked]
            except Exception as e:                          # noqa: BLE001
                self._last_meta["slow_cortex_error"] = (
                    f"{type(e).__name__}: {e}"[:120])
        # 层优先 + 分数降序（全词命中层先于 OR 匹配层；层内仍按融合分）。
        # 只在有覆盖度标记时生效（无标记 = 全部 tier 1，退化为纯分数序）。
        _tier = (lambda rid: cov_rank.get(rid, 1)) if cov_rank else (lambda rid: 1)
        picked.sort(key=lambda x: (_tier(x[1]), -x[0]))
        # ⑨' 近因先验：线索模糊时，人默认想起"最近那次"。
        #     "星火 提前交付"这种查询，同类事件有 8 次，正解几乎总是最近的一次
        #     （bench.py 的模糊族就是照这个假设出题）。没有这一项时，同分候选
        #     按插入顺序排 —— 实测 hit@1 0.027，比随机还差。
        #     上限 +25%、半衰 60 天：只够在"分数接近"时翻盘，
        #     翻不动真正相关的那条（RRF 的首尾差就有 1.5 倍以上）。
        if picked and q:
            rids = [rid for _, rid, _, _ in picked[:120]]
            ph = ",".join("?" * len(rids))
            ages = {r["id"]: _age_days(r["occurred_at"] or r["captured_at"])
                    for r in self.db.execute(
                        f"SELECT id,occurred_at,captured_at FROM raw WHERE id IN ({ph})",
                        rids)}
            picked = [(sc * (1.0 + 0.25 * math.exp(-ages.get(rid, 3650.0) / 60.0)),
                       rid, rrf, cold) for sc, rid, rrf, cold in picked]
            picked.sort(key=lambda x: (_tier(x[1]), -x[0]))
        # ⑩ 干扰抑制：相似的结果互相压制（遗忘六通路里的"干扰"）。
        #    去重只在写入时合并"几乎相同"的；这里处理"相似但不同"——
        #    如果不压，同一个话题会占满 top-k，别的东西永远排不进来。
        picked = self._diversify(picked, k)
        # MMR 之后再做一次稳定分层：层内保留 MMR 的多样性顺序，层间全词优先。
        picked.sort(key=lambda x: _tier(x[1]))

        out = []
        revived = []
        for score, rid, rrf, is_cold in picked:
            if len(out) >= k:
                break
            r = self.db.execute(
                "SELECT id,body,source,voice,occurred_at,captured_at FROM raw "
                "WHERE id=? AND deleted_at IS NULL", (rid,)).fetchone()
            if not r:
                continue
            h = heat.get(rid)
            item_body = r["body"]
            snippet = None
            if q and any(c in q for c in CONCLUSION_CUES) and len(item_body) > 240:
                # 结论不一定在末尾——对抗语料实测"真正的结论埋在正中间"，
                # 机械取末句给出的是"附录致谢"。改为**结论线索句优先**：
                # 先找含"结论/决定/必须/最终"的句子，找不到才回落末句。
                import re as _re2
                sents = [x for x in _re2.split(r"(?<=[。！？])", item_body.strip())
                         if x.strip()]
                clue = next((sn for sn in sents
                             if any(c in sn for c in
                                    ("结论", "决定", "必须", "最终", "定论"))),
                            None)
                snippet = ((clue or (sents[-1] if sents else ""))[:160] or None)
            out.append({
                "id": r["id"], "body": item_body, "snippet": snippet,
                "source": r["source"],
                # 来源监控：这条是我亲历的、听说的、还是读到的。
                # 记忆的价值不只看"像不像"，还看"谁说的"——人脑靠来源
                # 标记决定信不信，而 v1 把它存在库里却从不给用户看。
                "voice": (r["voice"] or "self"),
                "occurred_at": r["occurred_at"], "captured_at": r["captured_at"],
                "score": round(score, 5),
                "heat": round(h["score"], 3) if h else None,
                "access": h["access_count"] if h else 0,
                "cold": is_cold,
                "routes": sorted(routes.get(rid, ())),
                "merged": alias.get(rid, []),
            })
            if is_cold:
                revived.append(rid)

        if with_judges and out:
            js = self._judges_for([x["id"] for x in out], as_of=as_of_s)
            for x in out:
                rows = js.get(x["id"], [])
                x["judges"] = rows
                # 看法变过没有（A3 最小增量，2026-11-29）：
                # 人回忆一件事时，带回的不只是"当时发生了什么"，还有"我后来
                # 怎么想的"。两条以上判断且结论不同 → 这个条目的理解被改写过。
                # 只加标记、不改 raw（raw 是录像，judge 是记忆，两者分开是审计前提）。
                if len(rows) >= 2:
                    last, prev = rows[-1], rows[-2]
                    x["view_changed"] = (
                        (last.get("stance") or "") != (prev.get("stance") or "")
                        or (last.get("reason") or "") != (prev.get("reason") or ""))

        cert = None
        if with_confidence:
            # 空结果也走：level="none"（"库里没有/没找到"）是元认知的一部分，
            # 降级链（CLI）要靠它说话。
            out, cert = self.confidence_of(out)
        # 前瞻记忆：话题触发 + 未来线索触发的"最近要做的"
        due_intents = self.intents_for_query(q) if q else []
        if tc and tc.get("future"):
            seen = {x["id"] for x in due_intents}
            due_intents += [x for x in self.intents_upcoming(days=7)
                            if x["id"] not in seen]
        # 侧信道：返回类型保持不变，展示用的元信息放在这里
        # 保留本拍各接线产生的 *_error；否则最终 meta 赋值会把它们吞掉。
        _prev = getattr(self, "_last_meta", {}) or {}
        _errs = {k: v for k, v in _prev.items() if k.endswith("_error")}
        self._last_meta = {"certainty": cert, "intents": due_intents,
                           "alias": getattr(self, "_alias_note", None),
                           "ppr_paths": getattr(self, "_ppr_paths", None),
                           "rank": getattr(self, "_last_rank_diff", None),
                           "time": {"cue": tc.get("cue"), "future": tc.get("future")} if tc else None,
                           "followup": follow,
                           "branches": dict(getattr(self, "_branch_totals", {}) or {}),
                           **_errs}

        # C6：面向人的检索发布一条回路 trace（默认无订阅者，不是孤儿事件）。
        if log:
            try:
                from . import bus as _bus
                _bus.publish(self, "memory.recalled", {
                    "q": (q or "")[:80], "k": len(out),
                    "branches": dict(getattr(self, "_branch_totals", {}) or {}),
                }, source="retrieval", priority=30)
            except Exception as e:                      # noqa: BLE001
                self._last_meta["bus_error"] = (
                    f"{type(e).__name__}: {e}"[:120])

        if log:
            self.log_access([x["id"] for x in out], as_of=as_of_s)
            # 记下这次查询词：`mk use` 不传 --query 时靠它取默认值。
            # 没有查询词的真实标签没法构造成对样本（不知道"当时在找什么"）。
            # 只在 log=True（面向人的检索）时写；训练/评估走 log=False，不污染。
            if q:
                self.kv_set("recall.last_query", q)
            # 工作记忆只记"真的在看"的那一两条。全记就变成日志了。
            # 而且**置信度低时不写** —— 让一个猜出来的结果占据注意力，
            # 下一次追问就会被它带偏。
            if use_wm and out and not (cert and cert["level"] == "low"):
                # PBWM 门控的第二档（置信度门控之外）：中性评价且热度低的
                # 条目不进工作记忆——"不是什么都进工作记忆"（O'Reilly & Frank）
                # 2026-12-17 空器官：无文本评价——进工作记忆只看热度（≥0.55）
                wm_cands = [x["id"] for x in out[:2]
                            if (x["id"] in heat
                                and float(heat[x["id"]]["score"]) >= 0.55)]
                if wm_cands:
                    self.wm_touch(wm_cands, topic=q)
        for rid in revived:
            self._revive(rid)
        return out

    # -------------------------------------------------- 轻量重排
    def _rerank_stage(self, warm, q: str, exact: bool):
        """在 top-N 里用字面/语义相似度改序，只动"分数接近"的那一段。

        为什么只动接近的一段：RRF 分差大的时候，名次本身就是强证据（第 1 位
        比第 5 位多一倍票）。体检 g2 的病根不是"排序整体错"，而是**同分簇**
        （同项目同动作的 8 条条目分差 <0.01）里谁第一纯靠运气。所以：
          · 取 top1 的 band 倍（默认 0.85）作为"并列区"，区外一律不动；
          · 区外的条目名次完全不变 —— 精确组 hit@1 100% 是硬约束，
            只要 gold 是 top1 且与第二名拉开 >15%，它就动不了；
          · 区内的相似度做**对比归一化**（组内 min-max）：绝对值不可比
            （不同 query 的余弦基线不同），相对高低才说明"谁更像"。
        开关：retrieval.rerank=0 完全跳过（阴性对照要用）；exact 也跳过
        （精确命中已由词法路裁决，不需要字面再投一次票）。
        """
        if len(warm) < 2 or not q:
            return warm
        if exact:
            return warm
        topn = 20
        try:
            band = float(self.kv_get("retrieval.rerank.band", "0.85"))
        except (TypeError, ValueError):
            band = 0.85
        wj = _cfg_num(self, "retrieval.rerank.j", 0.6)
        we = _cfg_num(self, "retrieval.rerank.e", 0.4)
        if wj == 0.0 and we == 0.0:
            return warm
        head = warm[:topn]
        rest = warm[topn:]
        s0 = head[0][0]
        if s0 <= 0:
            return warm
        tie_idx = [i for i, (sc, _r, _rr) in enumerate(head) if sc >= band * s0]
        if len(tie_idx) < 2:
            return warm
        # 性能（2026-11-26）：重排实测把 35ms 拉到 122ms。两个省法：
        #  ① 同分簇太小（<3）时重排没有意义，直接返回；
        #  ② 向量只在字面分不出高低时才算（jaccard 全同才启用 embed）。
        if len(tie_idx) < 3:
            return warm
        tie = [head[i] for i in tie_idx]

        bodies = {r["id"]: r["body"] for r in self.db.execute(
            "SELECT id, body FROM raw WHERE id IN (%s)"
            % ",".join("?" * len(tie)), [rid for _, rid, _ in tie])}
        def _norm(xs: list[float]) -> list[float]:
            lo, hi = min(xs), max(xs)
            if hi - lo < 1e-12:
                return [0.0] * len(xs)
            return [(x - lo) / (hi - lo) for x in xs]

        js: list[float] = []
        for _sc, rid, _rr in tie:
            js.append(_fold_jaccard(q, bodies.get(rid) or "") if wj else 0.0)
        js_norm_pre = _norm(js) if js else []
        # 字面完全分不出（同分簇内 jaccard 全等）→ **交给近因先验，不重排**。
        #
        # 为什么（2026-11-26 修）：这类簇的典型是"同一件事记了 6 次，只有金额
        # 和日期不同"（"星火项目预算会…10 万/11 万…"）。字符集 Jaccard 忽略
        # 数字差异 → 全等 → 向量余弦成了唯一判据 → 顺序被余弦打乱，
        # 而近因先验（"线索模糊时人默认想起最近那次"）在后面才应用，
        # 已经被打乱的顺序救不回来（v22 "最新那次排第一"失败）。
        # 语义上也清楚：**内容无法区分时，"哪次"该由时间回答，不是由向量回答**。
        if js and max(js_norm_pre) - min(js_norm_pre) < 1e-9:
            return warm
        need_vec = (bool(we) and len(tie) <= 8
                    and (not js or max(js_norm_pre) - min(js_norm_pre) < 0.02))
        qv = None
        cs: list[float] = []
        if need_vec:
            try:
                qv = embed_mod.query_vec(self._embed, q)
            except Exception:
                qv = None
        for _sc, rid, _rr in tie:
            if qv:
                try:
                    cs.append(embed_mod.cosine(qv, self._embed(bodies.get(rid) or "")))
                except Exception:
                    cs.append(0.0)
            else:
                cs.append(0.0)

        if wj:
            js = _norm(js)
        if we:
            cs = _norm(cs)
        # 只改**顺序**，不改**分数尺度**（2026-11-26 修）。
        # 旧写法把分数乘上 (1 + wj·j + we·c)：同分簇里 jaccard 高的条目
        # 被放大到 1.6 倍，于是它和**簇外**候选的分数不再可比——下游
        # MMR 干扰抑制（最多只压到 ×0.825）压不动它，两条"第一原则/第二
        # 原则"就把 top-2 占满，真正不同的第三条排不进来（test_v2
        # "top-2 没有被两条近似条目占满"失败）。
        # 重排的职责是"谁在这个并列区里更像"，不是"给它更高的绝对分"。
        order = sorted(range(len(tie)),
                       key=lambda i: (-(wj * js[i] + we * cs[i]), i))
        # 按新顺序把**原来的分数**依次填回原槽位：区内名次变、分数值不变。
        slots = sorted(tie_idx)
        base = sorted((tie[i][0] for i in order), reverse=True)
        out = list(head)
        for slot, sc0, i in zip(slots, base, order):
            _sc, rid, rr = tie[i]
            out[slot] = (sc0, rid, rr)
        return out + rest

    def _recency_stage(self, warm):
        """时间衰减（可选，默认关）：score × 1/(1+age_days/30)。

        只影响排序，不改存储。默认关是硬要求——"越新越对"不是普适规律，
        开着会让现有回归的排序整体偏移。
        """
        if not warm or str(self.kv_get("retrieval.recency", "0")) == "0":
            return warm
        try:
            half = float(self.kv_get("retrieval.recency.days", "30"))
        except (TypeError, ValueError):
            half = 30.0
        ids = [rid for _, rid, _ in warm[:120]]
        ph = ",".join("?" * len(ids))
        ages = {r["id"]: _age_days(r["occurred_at"] or r["captured_at"])
                for r in self.db.execute(
                    f"SELECT id,occurred_at,captured_at FROM raw WHERE id IN ({ph})",
                    ids)}
        out = [(sc / (1.0 + ages.get(rid, 3650.0) / max(1.0, half)), rid, rr)
               for sc, rid, rr in warm]
        out.sort(key=lambda x: -x[0])
        return out

    # -------------------------------------------------- 迭代扩散（PPR）
    def _neighbors(self, rid: str, preds: str, limit: int = 0) -> list[tuple[str, float]]:
        """条目的活跃边。preds 由调用方按语义给定——**temporal 是情景上下文，
        默认不参与**（v2 定下的原则：定向查询里混进时间邻居是噪声不是上下文）。

        **确定性是 PPR 的前提**：按 weight DESC, other ASC 排序，
        同输入必须同输出（tln ADR-0002 的教训——浮点累加顺序会改变结果）。
        原单跳图扩展的查询没有 second-order 排序，单跳无所谓，幂迭代必须有。
        """
        q = ("SELECT other, weight FROM ("
             f"  SELECT dst AS other, weight FROM idx_edge "
             f"    WHERE src=? AND invalidated_at IS NULL AND pred IN ({preds}) "
             "  UNION ALL "
             f"  SELECT src AS other, weight FROM idx_edge "
             f"    WHERE dst=? AND invalidated_at IS NULL AND pred IN ({preds})"
             ") ORDER BY weight DESC, other ASC")
        if limit:
            q += f" LIMIT {int(limit)}"
        return [(r["other"], float(r["weight"] or 1.0))
                for r in self.db.execute(q, (rid, rid))]

    def _neighbors_pred(self, rid: str, preds: str,
                        limit: int = 0) -> list[tuple[str, float, str]]:
        """同 `_neighbors`，但把**谓词**一起返回（图扩展要按 pred 分系数）。

        不复用 `_edge_adj`：那个带 (count, max_rowid) 缓存，而 replay 只改
        weight 不改行数，缓存会读到旧权重。这里每次直查，单条目开销可忽略。
        """
        q = ("SELECT other, weight, pred FROM ("
             f"  SELECT dst AS other, weight, pred FROM idx_edge "
             f"    WHERE src=? AND invalidated_at IS NULL AND pred IN ({preds}) "
             "  UNION ALL "
             f"  SELECT src AS other, weight, pred FROM idx_edge "
             f"    WHERE dst=? AND invalidated_at IS NULL AND pred IN ({preds})"
             ") ORDER BY weight DESC, other ASC")
        if limit:
            q += f" LIMIT {int(limit)}"
        return [(r["other"], float(r["weight"] or 1.0), r["pred"])
                for r in self.db.execute(q, (rid, rid))]

    def _degree(self, rid: str, preds: str) -> float:
        """加权度。fan effect（Anderson 1974）：激活要按出边均分，
        不均分的话高连接条目会把所有激活吸走。"""
        return sum(w for _, w in self._neighbors(rid, preds)) or 1.0

    def _edge_adj(self, preds: str):
        """按 (preds, 边版本) 缓存邻接表 —— PPR 的整个成本都在这里。

        为什么要缓存：PPR 每次要把整个 idx_edge 读进内存再建邻接表。
        10 万条边实测 160ms/次，而图在两次 consolidate 之间是不变的。
        缓存键取 (count, max_rowid, sum(trust))：count(*) 走主键索引约 3ms，换 160ms；
        trust 被 learn.credit 改写时 sum 变 → 缓存失效（V1 断轴突读端）。

        ponytail: 100 万条边时这张表约 200MB，届时该改成只装载种子可达的子图。
        """
        row = self.db.execute(
            "SELECT count(*) AS n, max(rowid) AS m, "
            "round(coalesce(sum(trust),0),4) AS t FROM idx_edge").fetchone()
        ver = (row["n"], row["m"], row["t"])
        cached = getattr(self, "_adj_cache", None)
        if cached and cached[0] == (preds, ver):
            return cached[1]
        adj: dict[str, list[tuple[str, float, str, str]]] = {}
        for r in self.db.execute(
                "SELECT src,dst,weight,pred,terms,trust FROM idx_edge "
                f"WHERE invalidated_at IS NULL AND pred IN ({preds})"):
            # V1：学出来的可靠性（默认 1.0）直接进传播权重——不改变老排序。
            w = float(r["weight"] or 1.0) * float(
                r["trust"] if r["trust"] is not None else 1.0)
            if w <= 0:
                continue
            item = (r["dst"], w, r["pred"], r["terms"] or "")
            adj.setdefault(r["src"], []).append(item)
            adj.setdefault(r["dst"], []).append((r["src"], w, r["pred"], r["terms"] or ""))
        for nbrs in adj.values():
            nbrs.sort(key=lambda x: (-x[1], x[0]))     # 确定性
        self._adj_cache = ((preds, ver), adj)
        return adj

    def _ppr(self, seeds: dict[str, float], preds: str,
             q_tokens: set[str] | None = None) -> dict[str, float]:
        """Personalized PageRank 幂迭代 —— CA3 递归侧支的工程版。

        与裸扩散（new[nb] = max(old, sc*decay)）的三个区别，每个都有出处：
          · 度归一化        —— fan effect（Anderson 1974）
          · teleport 回种子 —— HippoRAG 原版 0.5（短联想记忆，贴线索比走远路重要）
          · L1 收敛判据     —— "想明白了" = 分布不再变化

        两个工程决策（不做什么和做什么同样重要）：
          · **边一次装载**：幂迭代里逐节点查库，20 轮 × 可达集就是几千次
            SQL；整个 idx_edge 一次读进内存（几千节点 < 1MB），迭代全程在内存。
          · **前沿裁剪**：激活低于 eps 的节点不再向外传——teleport 0.5 下
            3 跳之外的激活早已低于可分辨水平，不裁的话轮次成本随图增大。
        """
        if not seeds:
            return {}
        teleport = float(self.cfg("ppr.teleport"))
        max_iter = int(self.cfg("ppr.max_iter"))
        tol = float(self.cfg("ppr.tol"))
        eps = 1e-5

        # HippoRAG 2 的传播过滤（零 LLM 版）：沿边扩散时，词面与查询有交集的
        # shares_terms 边衰减少（沿话题走），无交集的衰减多（防止激活漂到
        # 只共享一个无关词的节点）。只作用于 shares_terms——temporal/synonym/
        # alias 是语义边，不做词面裁决；存量空 terms 边给 0.8 的温和折扣。
        def _factor(pred: str, terms: str) -> float:
            if q_tokens is None or pred != "shares_terms":
                return 1.0
            if not terms:
                return 0.8
            et = set(terms.split(","))
            return 1.0 if (et & q_tokens) else 0.6

        adj = self._edge_adj(preds)

        total = sum(seeds.values()) or 1.0
        personalization = {rid: sc / total for rid, sc in seeds.items()}
        rank = dict(personalization)
        for _ in range(max_iter):
            nxt = {rid: sc * teleport for rid, sc in personalization.items()}
            for rid, sc in rank.items():
                if sc < eps:
                    continue                              # 前沿裁剪
                nbrs = adj.get(rid, ())
                if q_tokens is None:
                    w_sum = sum(w for _, w, _, _ in nbrs) or 1.0
                    share = sc * (1.0 - teleport)
                    for nb, w, _, _ in nbrs:
                        nxt[nb] = nxt.get(nb, 0.0) + share * w / w_sum
                else:
                    eff = [(nb, w * _factor(pr, tm)) for nb, w, pr, tm in nbrs]
                    w_sum = sum(w for _, w in eff) or 1.0
                    share = sc * (1.0 - teleport)
                    for nb, w in eff:
                        nxt[nb] = nxt.get(nb, 0.0) + share * w / w_sum
            diff = sum(abs(nxt.get(k, 0.0) - v) for k, v in rank.items())
            rank = nxt
            if diff < tol:
                break
        return rank

    def _ppr_route(self, seeds: dict[str, float], keep, preds: str,
                   q_tokens: set[str] | None = None) -> list[str]:
        """从 PPR 分布里取**桥接条目**——不是种子本身。

        种子已经作为候选存在内容路里；这一路的价值是把
        A→B→C 里"只能通过边走到"的 C 拉进来。
        """
        if not seeds:
            return []
        scores = self._ppr(seeds, preds, q_tokens)
        out_ids = [rid for rid, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))
                   if rid not in seeds and keep(rid)][:20]
        # 认知地图的可读形态（Tolman/O'Keefe 轴）：每个桥接条目"从哪来"——
        # 取激活最强邻居（优先种子）作为路径中转。展示层 --explain 用。
        paths: dict[str, str] = {}
        adj = self._edge_adj(preds) if out_ids else {}
        for rid in out_ids:
            best, best_v = None, 0.0
            for nid, w, _pr, _tm in adj.get(rid, ())[:40]:
                v = scores.get(nid, 0.0) * w
                if nid in seeds:
                    v *= 2.0                       # 直连种子的路径优先展示
                if v > best_v:
                    best, best_v = nid, v
            if best:
                paths[rid] = best
        self._ppr_paths = paths
        return out_ids

    # -------------------------------------------------- 摘要层
    def _digest_route(self, q: str, limit: int = 3):
        """在摘要层里找"大概是哪一段"，返回 (注入条目, 成员集合, 相似度)。

        为什么要这一路：`digest` 三层树早就建好了，但 retrieval 从来没碰过它 ——
        只可浏览、不可检索。结果「那阵子我在忙什么」这类没有具体词项的查询，
        内容三路全部落空。

        三条设计约束：

        ① **只注入 reps，不注入 sources。** 一个月摘要的 sources 可能有几百条，
           全灌进候选集就等于把 top-k 变成"那个月发生了什么"。

        ② **权重低（0.7），靠阈值自然限流。** RRF 门槛是 1/(60+30)，
           0.7 的权重意味着注入名次超过第 8 位就自动落到门槛下 ——
           不需要另写一个"最多几条"的规则，数学自己会限。

        ③ **绝不硬过滤。** 摘要说"在 2027 年 3 月"，则 3 月的条目加权；
           说错了，内容路照样把对的捞回来。filter-then-search 是这类架构
           最经典的死法：摘要漏了那个月，就永远找不回来。
        """
        try:
            rows = self.db.execute(
                "SELECT id, period, level, reps, vec FROM digest "
                "WHERE superseded_at IS NULL").fetchall()
        except sqlite3.OperationalError:
            return [], {}, {}
        if not rows:
            return [], {}, {}

        # 倒排：把查询的 token 拿去匹配摘要的 tsv
        fq = fts_query(q)
        ranked: list[tuple[float, int]] = []
        if fq:
            try:
                hits = {r["rowid"]: i for i, r in enumerate(self.db.execute(
                    "SELECT rowid FROM idx_digest_fts WHERE idx_digest_fts MATCH ? "
                    "ORDER BY bm25(idx_digest_fts) LIMIT 20", (fq,)))}
            except sqlite3.OperationalError:
                hits = {}
        else:
            hits = {}

        # 向量：摘要也要能按意思找
        sims: dict[int, float] = {}
        qv = None
        try:
            qv = embed_mod.query_vec(self._embed, q)
        except Exception:
            qv = None
        if qv:
            # 2026-11-24（性能轮）：逐条 embed.cosine 是纯 Python 点积，
            # profile 显示 40 次 recall 里这一处占 1.1s（280 万次 genexpr 迭代）。
            # 改成一次 float64 matmul——数学完全同（都是点积，向量入库时已归一），
            # 只是求和顺序不同带来的 1e-9 级浮点差。
            ids_v: list = []
            mats: list = []
            for r in rows:
                if not r["vec"]:
                    continue
                v = embed_mod.unpack(r["vec"])
                if len(v) != len(qv):
                    continue
                ids_v.append(r["id"])
                mats.append(v)
            if mats:
                import numpy as _np
                M = _np.asarray(mats, dtype=_np.float64)
                sims = {rid: float(s) for rid, s in zip(ids_v, M @ _np.asarray(qv, dtype=_np.float64))}

        for r in rows:
            did = r["id"]
            score = 0.0
            rank = hits.get(did)
            if rank is not None:
                score += 1.0 / (RRF_K + rank + 1)
            if did in sims:
                score += max(0.0, sims[did] - 0.30) / 2.0
            if score > 0:
                ranked.append((score, did))
        if not ranked:
            return [], {}, {}

        ranked.sort(reverse=True)
        inject: list[str] = []
        members: dict[str, float] = {}
        best: dict[int, float] = {}
        for score, did in ranked[:limit]:
            row = next(x for x in rows if x["id"] == did)
            try:
                reps = json.loads(row["reps"] or "[]")
                srcs = json.loads(self.db.execute(
                    "SELECT sources FROM digest WHERE id=?", (did,)).fetchone()[0] or "[]")
            except (json.JSONDecodeError, TypeError):
                reps, srcs = [], []
            best[did] = score
            for rid in reps:
                if rid not in inject:
                    inject.append(rid)
            for rid in srcs:
                if score > members.get(rid, 0.0):
                    members[rid] = score
        return inject[:18], members, best

    # -------------------------------------------------- 向量路
    def _vec_cache_key(self):
        """缓存失效的判据。

        两个来源：别处（CLI / 采集代理）写了库，`PRAGMA data_version` 会变；
        本连接自己写了，data_version 不变，所以另记一个自增序号。
        """
        dv = self.db.execute("PRAGMA data_version").fetchone()[0]
        return (dv, getattr(self, "_write_seq", 0))

    def _vec_matrix(self, dim: int):
        """把 idx_chunk.vec 一次性读成 (n, dim) 矩阵。

        为什么：逐条 cosine 是 Python 生成器，0.38ms/条 —— 3000 条要 1.1 秒。
        同样的计算换成矩阵乘是 46ms（200k 条），差 200 倍。这不是优化，
        是原来那个写法根本不能用于真实规模。
        """
        key = self._vec_cache_key()
        cached = getattr(self, "_vec_cache", None)
        if cached and cached[0] == key and cached[2] == dim:
            return cached[1], cached[3]

        import numpy as np
        want = dim * 4
        # 预分配 + 分批填充，而不是先收成 bufs 列表再 b"".join()。
        # join 会复制一份完整的 400MB（10 万×1024），峰值内存翻倍、冷启动多花
        # 300ms；预分配只多 4KB 的批次缓冲。
        # 用 max(rowid) 估行数，不 count(*)：count 带 "vec IS NOT NULL" 时
        # SQLite 必须把 400MB 的 blob 全读一遍才知道哪些非空 —— 10 万条实测 2s。
        # max(rowid) 走 B 树，微秒级；多分配一点无所谓，后面按实际行数截断。
        n = self.db.execute("SELECT max(rowid) FROM idx_chunk").fetchone()[0] or 0
        mat = np.empty((n, dim), dtype=np.float32) if n else np.zeros((0, dim), np.float32)
        ids: list[str] = []
        skipped = 0
        i = 0
        cur = self.db.execute(
            "SELECT raw_id, vec FROM idx_chunk WHERE vec IS NOT NULL ORDER BY rowid")
        while True:
            batch = cur.fetchmany(4096)
            if not batch:
                break
            for r in batch:
                blob = r["vec"]
                if len(blob) != want:      # 换了 embedder，老向量维度对不上
                    skipped += 1
                    continue
                mat[i] = np.frombuffer(blob, dtype=np.float32)
                ids.append(r["raw_id"])
                i += 1
        self._vec_dim_mismatch = skipped
        if i < n:
            mat = mat[:i]
        self._vec_cache = (key, mat, dim, ids)
        return mat, ids

    def _vector_hits(self, qv: list[float], thr: float, keep) -> list[tuple[float, str]]:
        """返回按相似度降序的 (score, raw_id)，已按 raw 取最大、已过阈值。

        阈值 = max(绝对阈值, 全库中位数 + 0.12)（库 ≥20 条时）。
        **相对判据**（进化基准第二轮实测）：绝对阈值在 bge 上不可校准——
        模板化语料（日记）的无关地板 0.76，比其他语料的相关下限还高；
        "健身房"0.489 在 student 库被 0.42 放行。不同库分布不同，唯一
        稳定的信号是"本次命中比全库典型接近度高出一截"。
        """
        dim = len(qv)
        if not qv:
            return []
        try:
            import numpy as np
            mat, ids = self._vec_matrix(dim)
            if len(ids) == 0:
                return []
            # 内存上限：100k×512 fp32 = 200MB，再大就退回逐条算，宁可慢不要 OOM
            q = np.asarray(qv, dtype=np.float32)
            sims = mat @ q
            # **显著性判据**（margin 0.12 实测不够：bge 短文本库中位 ~0.3x，
            # "健身房"0.489 仍过线）。两组过关条件——
            #   · 显著高：top1 ≥ 中位数 + 0.25（真相关，整组高）
            #   · 有断崖：top1 − p75 ≥ 0.08（同主题多条整组相关，也可能
            #     绝对值不高，但与库的分布拉开了距离）
            # 平坦且中等（健身房：0.489/平坦/中位 0.3x）= 噪音整组丢弃。
            # 库 <20 条时中位数不稳，退回纯绝对阈值。
            if len(sims) >= 20:
                med, p75 = float(np.median(sims)), float(np.percentile(sims, 75))
                top1 = float(sims.max())
                if top1 < med + 0.25 and top1 - p75 < 0.08:
                    return []
                eff_thr = max(thr, med + 0.12)
            else:
                eff_thr = thr
            # argpartition 取 top-200 再过滤——10 万行上逐行 Python 循环
            # 是百 ms 级主犯（heat 修复轮）。ponytail: top-200 可能漏掉
            # 某 raw 排在 201 位的第二块，接受。
            k_top = min(200, len(sims))
            top = np.argpartition(-sims, k_top - 1)[:k_top]
            order = sorted(top.tolist(), key=lambda i: -float(sims[i]))
            best: dict[str, float] = {}
            for i in order:
                rid = ids[i]
                if keep is not None and not keep(rid):
                    continue
                s = float(sims[i])
                if s > best.get(rid, 0.0):
                    best[rid] = s
        except ImportError:
            eff_thr = thr
            best = {}
            for r in self.db.execute(
                    "SELECT raw_id, vec FROM idx_chunk WHERE vec IS NOT NULL"):
                if not keep(r["raw_id"]):
                    continue
                s = embed_mod.cosine(qv, embed_mod.unpack(r["vec"]))
                if s > best.get(r["raw_id"], 0.0):
                    best[r["raw_id"]] = s
        return sorted(((s, rid) for rid, s in best.items() if s >= eff_thr),
                      reverse=True)
    def _diversify(self, items, k: int, lam: float = 0.25):
        """MMR：选下一条时，惩罚它和已选条目的相似度。

        相似度用词项 Jaccard，不用向量 —— 这一步要的是"是不是在说同一件事"，
        不是"语义有多近"。阈值 0.3 以下不惩罚：正常的相关性不该被压。

        **B2/B3 三次试过的结论（2026-11-29，全部回滚，留证防重蹈）**：
        · MMR 对情境优先级是**必要的**：星火条目彼此更像（同项目同模板），
          靠 MMR 压制它们，情境条目才进得了前五。试过的三种减弱 MMR 的方式
          ——lam 按覆盖率缩放、按覆盖度重排、去掉 MMR——全部让
          `test_v31_context` 破（青松情境 top-5 从 ≥4/5 掉到 3/5）。
        · 根因：`_tc` 是 bigram 切分，"报价怎么谈"会产出"价怎""么谈"这类
          伪词；过滤功能词表也救不回来。**在 bigram 表示下算不出可靠的
          "查询要点"，覆盖度重排没有可用的 aspect 集合。**
        · 要同时满足"改写族别丢同义说法"和"情境优先"，必须换成
          "是否同一事件的多条记录"这种事件级判据 —— 需要事件 id，表里没有。
          那要先加事件边界标注（关联 bench/eval_multigold 的多金标场景），
          是独立的一轮工作，不是调参数能解决的。
        """
        if len(items) <= 1 or k <= 1:
            return items
        pool = items[: max(k * 4, 16)]
        ids = tuple(x[1] for x in pool)
        ph = ",".join("?" * len(ids))
        bodies = {r["id"]: r["body"] for r in self.db.execute(
            f"SELECT id, body FROM raw WHERE id IN ({ph})", ids)}
        toks = {rid: {t for t in _tc(b) if len(t) > 1} for rid, b in bodies.items()}

        chosen: list[tuple[float, str, float, bool]] = []
        rest = list(pool)
        # 增量维护"与已选集合的最大相似度"：每选一条，只更新一次所有候选，
        # 而不是内层对每个候选重扫一遍已选集合（旧写法 O(k²·pool)，
        # 评估时 k=30、pool=120 → 0.28s/次，把训练拖到 40s）。
        sims = {rid: 0.0 for _, rid, _, _ in pool}
        last = None
        while rest and len(chosen) < k:
            if last is not None:
                b = toks.get(last, set())
                if b:
                    for _s, rid, _r, _c in rest:
                        a = toks.get(rid, set())
                        if a:
                            j = len(a & b) / len(a | b)
                            if j > sims[rid]:
                                sims[rid] = j
            best_i, best_v = 0, None
            for i, (s, rid, _rrf, _cold) in enumerate(rest):
                v = s * (1.0 - lam * max(0.0, sims[rid] - 0.3))
                if best_v is None or v > best_v:
                    best_v, best_i = v, i
            chosen.append(rest.pop(best_i))
            last = chosen[-1][1]
        return chosen

    def _judges_for(self, ids: list[str], as_of: str | None = None) -> dict[str, list[dict]]:
        if not ids:
            return {}
        ph = ",".join("?" * len(ids))
        if as_of:
            sql = (f"SELECT * FROM judge WHERE raw_id IN ({ph}) AND valid_from<=? "
                   "AND (valid_until IS NULL OR valid_until>?) ORDER BY id")
            args = tuple(ids) + (as_of, as_of)
        else:
            sql = (f"SELECT * FROM judge WHERE raw_id IN ({ph}) AND valid_until IS NULL "
                   "ORDER BY id")
            args = tuple(ids)
        out: dict[str, list[dict]] = {}
        for r in self.db.execute(sql, args):
            out.setdefault(r["raw_id"], []).append(dict(r))
        return out
    def _canonical(self, rid: str, include_synonym: bool = True,
                   _depth: int = 0) -> str:
        """找一组同义说法的代表条目。

        两类边都参与折叠：
          · duplicate_of   —— 近乎逐字相同（有方向，沿边走）
          · synonym        —— 同义改写（无方向，代表 = 组里最早捕获的那条）

        为什么 synonym 也折叠：实测「客户说明天来 / 客户明天到 / 明天客户过来」
        三条同义说法占满 top-5。**同义边早就建好了（cosine>0.8）**，
        缺的只是检索时的折叠——基础设施在，缺的是用。
        代表条目取最早的：与"canonical 指向更早的那条"的既有语义一致。
        """
        if _depth >= 5:
            return rid
        row = self.db.execute(
            "SELECT dst FROM idx_edge WHERE src=? AND pred='duplicate_of' "
            "AND invalidated_at IS NULL LIMIT 1", (rid,)).fetchone()
        if row:
            return self._canonical(row["dst"], include_synonym, _depth + 1)
        if not include_synonym:
            return rid
        # 2026-11-24（评测 B）：synonym 边在**同风格语料**上会连成一片——
        # 同一作者的英文长文两两 BGE 相似度 0.86-0.89，全部 ≥0.8 建边；
        # 旧版无差别折叠 → 整库折叠成 1 条结果（hit@1 掉到 10-12%）。
        # 折叠只该发生在"同一件事的不同说法"上：内容词 Jaccard ≥ 0.30
        # （同一件事共享实体词；不同文章只共享文风）。不过门的边保留在图里
        # 继续给 PPR 用——连通性与折叠是两回事。
        nbrs = self.db.execute(
            "SELECT x.n, e.weight FROM ("
            "  SELECT ? AS n"
            "  UNION SELECT dst FROM idx_edge WHERE src=? AND pred='synonym' "
            "    AND invalidated_at IS NULL"
            "  UNION SELECT src FROM idx_edge WHERE dst=? AND pred='synonym' "
            "    AND invalidated_at IS NULL"
            ") x JOIN idx_edge e ON e.pred='synonym' AND e.invalidated_at IS NULL "
            " AND ((e.src=? AND e.dst=x.n) OR (e.dst=? AND e.src=x.n)) "
            "JOIN raw r ON r.id = x.n "
            "WHERE r.deleted_at IS NULL "
            # 代表条目的次序：活着优先 → 创建顺序（rowid）→ id。
            # 不能用 sha 做并列裁决：同秒创建的两条，后写的那条 sha 可能更小，
            # 会把代表选反，和 duplicate_of 的方向拧成环。
            "ORDER BY (r.valid_until IS NULL) DESC, r.rowid ASC, x.n ASC",
            (rid, rid, rid, rid, rid)).fetchall()
        if not nbrs:
            return rid
        body_self = self.db.execute(
            "SELECT body FROM raw WHERE id=?", (rid,)).fetchone()
        # 够格邻居 = 折叠相似度过门。代表 = **自身 + 够格邻居**里最早的那个——
        # 旧版把自身放进 UNION 池保证终止；这里丢了自身会让 trio 互相指认成环
        # （v76 首跑踩到，_depth=5 兜底也救不了语义）。
        quals: list = []
        for row in nbrs:
            if row["n"] == rid:
                continue
            body_n = self.db.execute(
                "SELECT body FROM raw WHERE id=?", (row["n"],)).fetchone()
            j = _fold_jaccard(body_self["body"] or "", body_n["body"] or "")
            if _is_cjk_body(body_self["body"] or "") and _is_cjk_body(body_n["body"] or ""):
                if j >= _SYN_FOLD_CJK:
                    quals.append(row["n"])
            elif j >= _SYN_FOLD_WORD:
                quals.append(row["n"])
        if not quals:
            return rid
        ph = ",".join("?" * (len(quals) + 1))
        rep_row = self.db.execute(
            f"SELECT id FROM raw WHERE id IN ({ph}) "
            "ORDER BY (valid_until IS NULL) DESC, rowid ASC, id ASC LIMIT 1",
            [rid] + quals).fetchone()
        rep = rep_row["id"] if rep_row else rid
        return self._canonical(rep, include_synonym, _depth + 1) if rep != rid else rid
    def _revive(self, raw_id: str):
        """冷层命中即复活：记忆被重新想起时，它就是热的了。"""
        t = now()
        cur = self.db.execute(
            "UPDATE heat SET archived_at=NULL, last_resurfaced=?, last_decay_at=?, "
            "score=MIN(1.0, score+0.05), resurface_count=resurface_count+1 "
            "WHERE raw_id=? AND archived_at IS NOT NULL", (t, t, raw_id))
        if cur.rowcount:
            self._journal("revive", "heat", raw_id)
    def log_access(self, raw_ids: list[str], as_of: str | None = None):
        """第 3 条约束：提取改变价值，不改变内容。
        只写 heat / journal，绝不回写 raw。

        RIF（Anderson 1994 / Wimber 2015）：提取目标会**抑制竞争者**——
        与命中条目共享词面/同义的、但这次没被想起的条目 heat ×0.97。
        护栏：幅度小于测试效应（+0.04 vs −0.03）；arousal ≥ 0.7 豁免
        （P4 NE 保护，情绪记忆不被抑制）；热度可自然回升（可逆）；
        asof 历史查询不塑形当下。journal 记 rif 可审计。
        """
        if not raw_ids:
            return
        t = now()
        for rid in raw_ids:
            self.db.execute(
                "INSERT INTO heat(raw_id,score,access_count,last_access,last_decay_at,stability) "
                "VALUES(?,?,1,?,?,48) ON CONFLICT(raw_id) DO UPDATE SET "
                "  score = MIN(1.0, heat.score + 0.04),"
                "  access_count = heat.access_count + 1,"
                "  stability = MIN(365.0, heat.stability * 1.6),"
                "  last_access = excluded.last_access,"
                "  last_decay_at = excluded.last_decay_at",
                (rid, 0.54, t, t))
        self._journal("access", "heat", None, after={"ids": raw_ids})

        if as_of:
            return                    # 历史视图是审计，不参与塑形
        marks = ",".join("?" * len(raw_ids))
        rivals = [r["rid"] for r in self.db.execute(
            f"SELECT DISTINCT n.rid FROM ("
            f"  SELECT dst AS rid FROM idx_edge WHERE src IN ({marks}) "
            f"    AND invalidated_at IS NULL AND pred IN ('shares_terms','synonym') "
            f"  UNION "
            f"  SELECT src AS rid FROM idx_edge WHERE dst IN ({marks}) "
            f"    AND invalidated_at IS NULL AND pred IN ('shares_terms','synonym')"
            f") n JOIN raw r ON r.id = n.rid "
            f"WHERE n.rid NOT IN ({marks}) AND r.deleted_at IS NULL "
            f"  AND (r.arousal IS NULL OR r.arousal < 0.7)",
            raw_ids + raw_ids + raw_ids)]
        if rivals:
            self.db.execute(
                "UPDATE heat SET score = max(0.05, round(score * 0.97, 4)) "
                f"WHERE raw_id IN ({','.join('?' * len(rivals))})", rivals)
            self._journal("rif", "heat", None,
                          after={"hits": raw_ids, "suppressed": rivals})

    # ================================================================
    #  真实反馈 —— 全库唯一的"人说的"标签
    # ================================================================
    def record_feedback(self, raw_id: str, kind: str = "used",
                        query: str = "", note: str = "") -> bool:
        """记一条人的裁决：这条我用了 / 这条不对。

        它和提取日志（heat）不是一回事：heat 是"被返回过"，这里是"被认可过"。
        训练排序器时前者只能当特征，后者才能当标签。

        幂等：同 (raw_id, query, kind) 重复提交只留一条 —— 否则狂点 `mk use`
        会把同一条样本的权重刷成 50 倍。
        """
        if kind not in ("used", "wrong"):
            raise ValueError(f"kind 只能是 used / wrong，收到 {kind!r}")
        if not self.db.execute("SELECT 1 FROM raw WHERE id=? AND deleted_at IS NULL",
                               (raw_id,)).fetchone():
            return False
        self.db.execute(
            "INSERT OR IGNORE INTO feedback(raw_id,query,kind,at,note) "
            "VALUES(?,?,?,?,?)", (raw_id, (query or "").strip(), kind, now(), note))
        self._journal("feedback", "feedback", raw_id,
                      after={"kind": kind, "query": (query or "")[:80]})
        return True

    def feedback_stats(self) -> dict:
        rows = self.db.execute(
            "SELECT kind, count(*) AS n FROM feedback GROUP BY kind").fetchall()
        out = {r["kind"]: r["n"] for r in rows}
        out["with_query"] = self.db.execute(
            "SELECT count(*) FROM feedback WHERE query<>''").fetchone()[0]
        return out

    # ================================================================
    #  主动浮现 —— 记忆不是被搜出来的，是被想起来的
    # ================================================================
