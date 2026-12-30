"""
元层 —— 关于记忆的状态，不是记忆本身。

这一层补的是四个结构缺口，它们都不是"再多存一点"，而是**让系统能对自己做点什么**：

  1. 工作记忆（wm）   —— "此刻在想什么"。没有它，每次检索都是失忆的第一次。
  2. 元认知（assess） —— "我有多确定"。没有它，系统会把噪声当答案端给你。
  3. 前瞻记忆（intent）—— "要做什么"。记忆系统普遍只做过去，不做将来。
  4. 理解（conflict）  —— "这两条其实打架"。这是"检索"与"理解"的分界线：
                          检索回答你问的，理解发现你没问的。

四个都刻意做得小。工作记忆只有 4 槽、30 分钟就散；置信度是个启发式，不是概率；
矛盾检测只找立场相反的成对条目，不做语义推理。**小是为了它们能被验证，而不是为了好看。**
"""
from __future__ import annotations

import json
from datetime import timedelta

from . import embed as embed_mod
from .util import _dt, fts_query, now, tokenize

WM_SLOTS = 4

BRIEF_SCHEMA = "v1"          # 首行版本号；不匹配就整份重生成（Codex 的硬判定）
BRIEF_MAX_BYTES = 4000       # Codex 是 10000，我们小一号 —— 人的记忆比 agent 密


class MindMixin:
    # ================================================================
    #  1. 工作记忆
    # ================================================================
    def wm_touch(self, raw_ids: list[str], topic: str | None = None) -> int:
        """把条目推进工作记忆。满了挤掉最弱的；过期的直接清掉。

        `raw_ids` 按**注意力强弱**排序（召回结果本来就是这个顺序），
        所以满了保留前几个 —— 不是"最后进来的"，是"最被注意的"。

        为什么不追加而是重排：工作记忆是"当前活跃集"，不是历史。
        追加就成了日志，而日志已经有了（journal）。
        """
        cutoff = self._wm_cutoff()
        self.db.execute("DELETE FROM wm WHERE at < ?", (cutoff,))

        rows = self.db.execute(
            "SELECT raw_id, topic, at, touched FROM wm ORDER BY at DESC").fetchall()
        keep: list[tuple[str | None, str | None, str, int]] = []
        seen: set[str] = set()

        # 先把这次碰到的放前面（它们就是"现在在想的东西"）
        fresh = [r for r in raw_ids if r]
        for rid in fresh:
            if rid in seen:
                continue
            seen.add(rid)
            keep.append((rid, topic, now(), 1))
        # 再补上还没过期的旧槽
        for r in rows:
            if len(keep) >= WM_SLOTS:
                break
            if r["raw_id"] and r["raw_id"] in seen:
                continue
            if r["raw_id"]:
                seen.add(r["raw_id"])
            touched = (r["touched"] or 1) + 1
            keep.append((r["raw_id"], r["topic"], r["at"], touched))

        self.db.execute("DELETE FROM wm")
        for i, (rid, tp, at, touched) in enumerate(keep[:WM_SLOTS]):
            self.db.execute(
                "INSERT INTO wm(slot,raw_id,topic,at,touched) VALUES(?,?,?,?,?)",
                (i, rid, tp, at, touched))
        # V1 slice5：同一份注意力写进唯一 Focus Canvas（source="wm"；注意力序=显著度）。
        try:
            from . import workspace as _ws
            _ws.canvas_clear_source(self, "wm")
            for i, (rid, tp, _at, _tc) in enumerate(keep[:WM_SLOTS]):
                if rid:
                    _ws.canvas_admit(self, "wm", str(rid),
                                     round(1.0 - 0.05 * i, 3),
                                     {"topic": str(tp or "")[:40]})
        except Exception:                                  # noqa: BLE001
            pass
        return len(keep[:WM_SLOTS])

    def _wm_cutoff(self) -> str:
        ttl = int(self.cfg("wm.ttl_min"))
        return (_dt(now()) - timedelta(minutes=ttl)).isoformat(timespec="seconds")

    def wm_state(self) -> dict:
        """当前工作记忆。topic 取最新的那条线索。

        读的时候也过滤过期 —— 否则 `mk wm` 会显示早就该散的东西，
        而"工作记忆"这个词本身就是指"此刻还活跃的"。
        """
        cutoff = self._wm_cutoff()
        rows = self.db.execute(
            "SELECT w.slot, w.raw_id, w.topic, w.at, w.touched, r.body "
            "FROM wm w LEFT JOIN raw r ON r.id = w.raw_id "
            "WHERE w.at >= ? ORDER BY w.slot", (cutoff,)).fetchall()
        topic = None
        for r in self.db.execute(
                "SELECT topic FROM wm WHERE topic IS NOT NULL AND at >= ? "
                "ORDER BY at DESC LIMIT 1", (cutoff,)):
            topic = r["topic"]
        return {"slots": [dict(r) for r in rows], "topic": topic,
                "capacity": WM_SLOTS}

    def wm_clear(self) -> int:
        n = self.db.execute("SELECT count(*) FROM wm").fetchone()[0]
        self.db.execute("DELETE FROM wm")
        try:
            from . import workspace as _ws
            _ws.canvas_clear_source(self, "wm")
        except Exception:                                  # noqa: BLE001
            pass
        return n

    def _wm_ids(self) -> list[str]:
        return [r["raw_id"] for r in self.db.execute(
            "SELECT raw_id FROM wm WHERE raw_id IS NOT NULL ORDER BY slot")]

    # 指代词与续问词。查询里除了这些没有别的内容时，才认为是在追问。
    # 这个表宁可短：漏判一个追问只是少救一次，误判一次会把上文
    # 硬塞给一个真正无关的查询 —— 那是在制造假记忆。
    FOLLOW_CUES = ("再来", "再给", "再找", "再想", "还有", "其他", "其它", "别的",
                   "另一个", "下一个", "那个", "这个", "那篇", "这篇", "那条", "这条",
                   "上面", "刚才", "之前", "继续", "然后", "一个", "一些", "几个",
                   "一点", "呢", "吗", "吧", "的", "了")

    def _is_followup_cue(self, q: str) -> bool:
        s_ = "".join(ch for ch in (q or "") if ch.strip() and ch not in "，。？！,.?!；;：:")
        if not s_ or len(s_) > 12:
            return False
        for c in self.FOLLOW_CUES:
            s_ = s_.replace(c, "")
        return len(s_) <= 1

    def _wm_followup(self, q: str) -> str | None:
        """把追问补成有检索价值的查询。

        **判据不在这个函数里**：调用方只在"主路一个候选都没有"时才问它。
        原因：用 token 数或字数猜"这是不是追问"都会误判 ——
        「那篇呢」里有「那篇」，字面就能命中；「再来一个」四个字却是三个
        bigram，看着像正常查询。而"没结果"是一个**事实**，不是猜测。

        代价：已经能查到结果的短查询不会被补上文。这是有意的 ——
        宁可让追问少救一次，也不要把正常检索改写掉。
        """
        if not self._is_followup_cue(q):
            return None
        st = self.wm_state()
        topic = st.get("topic")
        if not topic or topic.strip() == (q or "").strip():
            return None
        return f"{topic} {q}".strip()

    # ================================================================
    #  2. 元认知
    # ================================================================
    def confidence_of(self, rows: list[dict]) -> tuple[list[dict], dict]:
        """给每条结果打置信度，并给出整次检索的确定性。"""
        if not rows:
            return rows, {"level": "none", "score": 0.0,
                          "why": "没有任何条目进来 —— 要么真没有，要么说法差异太大"}
        top = float(rows[0].get("score") or 0.0)
        second = float(rows[1].get("score") or 0.0) if len(rows) > 1 else 0.0
        high = self.cfg("conf.high")
        low = self.cfg("conf.low")

        for i, r in enumerate(rows):
            n = len(r.get("routes") or ())
            judged = bool(r.get("judges"))
            heat = float(r.get("heat") or 0)
            # 路由一致度：一路 0.50、两路 0.85、三路 1.00。
            # 不按 n/3 线性 —— 两路一致（字面 + 语义）本身就已经很强，
            # 线性会给它 0.67，把"单条正确命中"压成"只有微弱线索"。
            agree = min(1.0, 0.50 + 0.35 * (n - 1)) if n else 0.0
            # 区分度只对第一名有意义，而且**至少要有两条**才谈得上区分。
            # 只有一条时，它可能是"唯一命中"，也可能是"库里就这一条相关"——
            # 这两种情况确定性完全不同，所以不给任何区分度加分。
            # （审查发现的：否则单条结果会稳定拿到 0.75+，被误报成"确定"。）
            if i == 0 and len(rows) >= 2 and top > 0:
                gap = max(0.0, min(1.0, (top - second) / top * 3))
            else:
                gap = 0.0
            r["confidence"] = round(
                0.55 * agree + 0.20 * gap
                + 0.15 * (1.0 if judged else 0.0)
                + 0.10 * max(0.0, min(1.0, heat)), 3)

        best = max(r["confidence"] for r in rows)
        if best >= high:
            level, why = "high", "多路一致且与次名有距离"
        elif best >= low:
            level, why = "medium", "能定位，但信号不够强"
        else:
            level, why = "low", "只有微弱线索"
        if len(rows) == 1 and level == "high":
            # 唯一候选不许自称"确定"：你分不清"它是唯一对的"和"它是唯一有的"。
            # 而且"与次名有距离"这句话在没有次名时是假的。
            level = "medium"
            why = "只有一条候选 —— 分不清是它准，还是库里只有它"
        if len(rows) >= 2 and top > 0 and (top - second) / top < 0.05:
            # 打平就是打平 —— 不管各路信号多强，分不出来就得分不出来。
            level = "low"
            why = "前几名几乎打平，我分不出哪个更对"
        return rows, {"level": level, "score": best, "why": why}

    def assess(self, q: str, k: int = 5) -> dict:
        """单独的元认知查询：知不知道，以及为什么。"""
        rows = self.recall(q, k=k, log=False)
        rows, cert = self.confidence_of(rows)
        return {"query": q, "level": cert["level"], "score": cert["score"],
                "why": cert["why"],
                "items": [{"id": r["id"], "body": r["body"][:60],
                           "confidence": r["confidence"],
                           "routes": sorted(r.get("routes") or ())} for r in rows]}

    # ================================================================
    #  3. 前瞻记忆
    # ================================================================
    def intend(self, what: str, due_at: str | None = None,
               on_topic: str | None = None, raw_id: str | None = None) -> int:
        """登记一件"将来要做"的事。时间触发和话题触发至少给一个。"""
        if not (due_at or on_topic):
            raise ValueError("前瞻记忆至少要有一个触发器：--due 或 --on")
        cur = self.db.execute(
            "INSERT INTO intent(what,due_at,on_topic,raw_id,created_at) VALUES(?,?,?,?,?)",
            (what, due_at, on_topic, raw_id, now()))
        self._journal("intend", "intent", str(cur.lastrowid),
                      after={"what": what[:60], "due": due_at, "on": on_topic})
        return int(cur.lastrowid)

    def intents(self, status: str = "open", limit: int = 50) -> list[dict]:
        where = {"open": "done_at IS NULL AND cancelled_at IS NULL",
                 "done": "done_at IS NOT NULL",
                 "all": "1=1"}[status]
        return [dict(r) for r in self.db.execute(
            f"SELECT * FROM intent WHERE {where} ORDER BY "
            f"coalesce(due_at,'9999') , id LIMIT ?", (limit,))]

    def intents_due(self, at: str | None = None) -> list[dict]:
        """到期的（时间触发）。tick 调它。"""
        at = at or now()
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM intent WHERE done_at IS NULL AND cancelled_at IS NULL "
            "AND due_at IS NOT NULL AND due_at <= ? ORDER BY due_at", (at,))]

    def intents_for_query(self, q: str) -> list[dict]:
        """话题触发的：这次查询碰上了哪件"该做"的事。

        用词项交集而不是向量 —— 前瞻记忆要的是**精确触发**，
        模糊匹配会导致提醒泛滥，而提醒一泛滥就没人看了。
        """
        toks = {t for t in tokenize(q or "") if len(t) > 1}
        if not toks:
            return []
        out = []
        for it in self.intents("open", limit=200):
            topic = it.get("on_topic") or ""
            tt = {t for t in tokenize(topic) if len(t) > 1}
            if tt and tt & toks:
                out.append(it)
        return out

    def intents_upcoming(self, days: int = 7) -> list[dict]:
        """最近要到期/该做的开放意图。"明天要做什么"的正确答案在这里，
        不在记忆表里——未来的事还没发生。"""
        horizon = (_dt(now()) + timedelta(days=days)).isoformat(timespec="seconds")
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM intent WHERE done_at IS NULL AND cancelled_at IS NULL "
            "AND (due_at IS NULL OR due_at <= ?) "
            "ORDER BY coalesce(due_at,'9999'), id LIMIT 10", (horizon,))]

    def intent_noticed(self, intent_id: int) -> None:
        self.db.execute("UPDATE intent SET last_noticed_at=? WHERE id=?",
                        (now(), intent_id))

    def intent_done(self, intent_id: int) -> bool:
        cur = self.db.execute(
            "UPDATE intent SET done_at=? WHERE id=? AND done_at IS NULL",
            (now(), intent_id))
        if cur.rowcount:
            self._journal("intent_done", "intent", str(intent_id))
        return bool(cur.rowcount)

    def intent_cancel(self, intent_id: int) -> bool:
        cur = self.db.execute(
            "UPDATE intent SET cancelled_at=? WHERE id=? AND cancelled_at IS NULL",
            (now(), intent_id))
        return bool(cur.rowcount)

    # ================================================================
    #  4. 理解：矛盾与改口
    # ================================================================
    # 否定标记。用多字词而不是单字「别」，否则「特别」「区别」「级别」全是误报。
    NEG_MARKS = ("不要", "不用", "不必", "不能", "不该", "不应该", "不是", "并非",
                 "没有", "无需", "千万别", "绝不", "拒绝", "反对", "取消", "别再")

    @classmethod
    def _negated(cls, text: str) -> bool:
        return any(m in (text or "") for m in cls.NEG_MARKS)

    # ================================================================
    #  5. 别名（张伟 = 老张）—— 关系记忆的三层置信度
    # ================================================================
    def add_alias_name(self, variant: str, canonical: str, source: str = "explicit",
                       confidence: float = 1.0) -> bool:
        """登记"老张 = 张伟"。explicit 参与检索扩展；rule 只做候选。

        为什么不用布尔判断合并：conjunction error（记忆联合错误）是
        海马联合编码的必然代价——把相近元素拼错的污染会扩散到所有
        相关记忆且极难发现。存疑、带证据、可撤回，是唯一安全的形态。
        """
        if variant == canonical or not variant or not canonical:
            return False
        # explicit 覆盖 rule：用户亲口确认的不再降级
        prior = self.db.execute(
            "SELECT source FROM alias_names WHERE variant=? AND canonical=?",
            (variant, canonical)).fetchone()
        if prior and prior["source"] == "explicit" and source != "explicit":
            return False
        self.db.execute(
            "INSERT INTO alias_names(variant,canonical,confidence,source,at) "
            "VALUES(?,?,?,?,?) ON CONFLICT(variant,canonical) DO UPDATE SET "
            "confidence=excluded.confidence, source=excluded.source, at=excluded.at",
            (variant, canonical, confidence, source, now()))
        self._journal("alias", "alias_names", None,
                      after={"variant": variant, "canonical": canonical,
                             "source": source})
        return True

    def alias_expand(self, term: str) -> dict:
        """查一个称呼的别名。返回 {"variant":..., "canonical":..., "source":...} 或 None。"""
        for col, other in (("variant", "canonical"), ("canonical", "variant")):
            r = self.db.execute(
                f"SELECT {other} AS other, source FROM alias_names "
                f"WHERE {col}=? AND source='explicit' "
                "ORDER BY confidence DESC LIMIT 1", (term,)).fetchone()
            if r:
                # col=variant 命中 → other 就是正名；col=canonical 命中 → other 是别称
                return {"variant": (term if col == "variant" else r["other"]),
                        "canonical": (r["other"] if col == "variant" else term),
                        "source": r["source"]}
        return None

    def scan_alias_rules(self, limit: int = 200) -> dict:
        """别名发现的三层：同位语 → explicit；同姓不同条 → rule 候选。

        判据（Cell 2023 生成式重放的启示：重放生成**假设**，验证才收敛）：
          · 第 1 层：同一条记忆里同姓的尊称与姓名 + 同位语模式（"叫他老张"）
            —— 这是用户亲口的"被告知"，直接 explicit 1.0
          · 第 2 层：同姓尊称与姓名出现在不同记忆、且从不同现于同一条
            —— 只是 0.6 候选，不参与检索扩展，等确认
        """
        from .util import mentions, apposition
        rows = self.db.execute(
            "SELECT id, body FROM raw WHERE deleted_at IS NULL AND valid_until IS NULL "
            "ORDER BY captured_at DESC, id DESC LIMIT ?", (limit,)).fetchall()
        made = {"explicit": 0, "rule": 0}
        for r in rows:
            mm = mentions(r["body"])
            for h in mm["honorifics"]:
                for n in mm["names"]:
                    if not n or n[0] != h[-1] or h == n:
                        continue
                    if apposition(h, n, r["body"]):
                        if self.add_alias_name(h, n, source="explicit", confidence=1.0):
                            made["explicit"] += 1
        # 第 2 层：同姓、从不共现
        hon_items: dict[str, set] = {}
        name_items: dict[str, set] = {}
        for r in rows:
            mm = mentions(r["body"])
            for h in mm["honorifics"]:
                hon_items.setdefault(h[-1], set()).add(h)
            for n in mm["names"]:
                name_items.setdefault(n[0], set()).add(n)
        for sn, hons in hon_items.items():
            names = name_items.get(sn, set())
            for h in hons:
                for n in names:
                    if h == n:
                        continue
                    cur = self.db.execute(
                        "SELECT source FROM alias_names WHERE variant=? AND canonical=?",
                        (h, n)).fetchone()
                    if cur:
                        continue
                    # 从不同现于同一条（共现即声明，走第 1 层）
                    co = self.db.execute(
                        "SELECT count(*) FROM raw WHERE deleted_at IS NULL "
                        "AND body LIKE ? AND body LIKE ?",
                        (f"%{h}%", f"%{n}%")).fetchone()[0]
                    if co:
                        continue
                    if made["rule"] < 10:
                        if self.add_alias_name(h, n, source="rule", confidence=0.6):
                            made["rule"] += 1
        return made

    # ================================================================
    #  6. 每日一句 —— L3 的第一个出货口
    #    构想原文："每天主动找你说一句话"。四个零件早齐了，缺的只是拼装。
    # ================================================================
    def daily(self) -> dict:
        """今天该对用户说的话。四路全是既有查询，这里只做拼装与筛选。

        刻意不带生成模型——每一条都来自库里真实存在的记忆，
        引用原话（措辞保全），说不出就如实说不说。
        """
        import re as _re3
        out = {"date": now()[:10], "sections": []}

        # ① 一年前的今天（±3 天容差，星期几不重要）
        # 2026-12-01 修：注释一直写 ±3 天，代码却按"月前缀"匹配——每月
        # 1 号时"一年前减一天"会落到上个月，引用整段消失。改成真正按
        # 日期区间比较（v15 在 12 月 1 日实测抓到）。
        _yr = _dt(now()) - timedelta(days=365)
        lo = (_yr - timedelta(days=3)).strftime("%Y-%m-%d")
        hi = (_yr + timedelta(days=3)).strftime("%Y-%m-%d")
        # 用**发生时间**（缺省回落捕获时间）：导入的历史记忆
        # captured_at 全是导入当天——按 captured_at 过滤它们永远进不了
        # "一年前的今天"（真实用户实测踩中）。
        rows = self.db.execute(
            "SELECT id,body,captured_at,occurred_at FROM raw WHERE deleted_at IS NULL "
            "AND valid_until IS NULL "
            "AND substr(coalesce(occurred_at, captured_at), 1, 10) BETWEEN ? AND ? "
            "ORDER BY coalesce(occurred_at, captured_at) DESC LIMIT 3",
            (lo, hi)).fetchall()
        if rows:
            out["sections"].append({"kind": "一年前的今天", "items": [
                {"id": r["id"], "text": r["body"][:80],
                 "at": (r["occurred_at"] or r["captured_at"])[:10]}
                for r in rows]})

        # ② 该被想起的：冷层里浮现权重最高的
        try:
            rs = self.db.execute(
                "SELECT r.id, r.body, h.score, h.resurface_count FROM heat h "
                "JOIN raw r ON r.id=h.raw_id WHERE r.deleted_at IS NULL "
                "AND h.archived_at IS NOT NULL "
                "ORDER BY h.score DESC LIMIT 2").fetchall()
            if rs:
                out["sections"].append({"kind": "冷层里有东西在等你", "items": [
                    {"id": r["id"], "text": r["body"][:80]} for r in rs]})
        except Exception:
            pass

        # ③ 我改过口的（最近）
        flips = self.flip_stats(limit=2)
        if flips:
            out["sections"].append({"kind": "你在这些事上改过口", "items": [
                {"id": f["raw_id"], "text": f"{f['body'][:50]}"
                 f"（{f['from']} → {f['to']}）"} for f in flips]})

        # ④ 和今天矛盾的
        confs = self.conflicts(limit=2)
        if confs:
            out["sections"].append({"kind": "有待澄清的矛盾", "items": [
                {"id": c["a_id"], "text": f"{c['a'][:40]} ↔ {c['b'][:40]}",
                 "kind2": c["kind"]} for c in confs]})

        # ⑤' 我的当前状态（调质）——可解释性的终极形态：解释自己为什么这样记
        try:
            rep = self._cort_report()
            if rep["phase"] != "baseline" or rep["hot"]:
                out["sections"].append({"kind": "我现在的状态", "items": [
                    {"id": "state", "text": f"{n} 偏高（{v:.2f}）"
                     + (f"——应激{'形成模式' if rep['phase'] == 'formation' else '存储模式'}中"
                        if rep["phase"] != "baseline" else "")}
                    for n, v in rep["hot"]] or [
                    {"id": "state", "text": "神经系统平静"}]})
        except Exception:
            pass

        # ⑤ 前瞻：最近要做的
        up = self.intents_upcoming(days=7)
        if up:
            out["sections"].append({"kind": "最近要做的", "items": [
                {"id": str(x["id"]), "text": x["what"],
                 "at": (x.get("due_at") or "")[:10]} for x in up[:3]]})

        return out

    def wm_items(self) -> list:
        """工作记忆的当前话题（refine_query 的代词消解数据源）。"""
        try:
            st = self.wm_state()
            out = []
            for x in st.get("slots", []):
                t = (x.get("body") or x.get("topic") or "").strip()
                if t:
                    out.append({"text": t[:20]})
            if st.get("topic"):
                out.append({"text": st["topic"][:20]})
            return out
        except Exception:
            return []

    def daily_narrative(self) -> str:
        """DMN 式叙述：把 daily 的四段织成一段自发的话。

        措辞保全原则不变：叙述里每一条引用都是库里的原话，
        叙述只负责**连接**（时间/语气），不负责改写。
        规则拼装而非 LLM——叙述的骨架是固定的，内容是真实的。
        """
        d = self.daily()
        parts = [f"今天是 {d['date']}。"]
        connectors = ["对了，", "还有，", "另外，"]
        i = 0
        for sec in d["sections"]:
            if not sec["items"]:
                continue
            first = sec["items"][0]
            lead = {"一年前的今天": "一年前的今天，你写过：",
                    "冷层里有东西在等你": "有些沉下去的东西在等你想起：",
                    "你在这些事上改过口": "你在这件事上改过口：",
                    "有待澄清的矛盾": "有两处记忆在打架，值得澄清：",
                    "最近要做的": "别忘了一件要做的事：",
                    "我现在的状态": "我的状态："}.get(sec["kind"], "")
            frag = f"{lead}{first['text']}"
            parts.append((connectors[i % len(connectors)] if i else "") + frag)
            i += 1
        if len(parts) == 1:
            return parts[0] + " 今天没有要说的，记忆还在积累。"
        return "".join(parts)

    def conflicts(self, min_sim: float | None = None, limit: int = 20) -> list[dict]:
        """找出两类"不一致"。这是检索与理解的分界线：
        检索回答你问的，理解发现你没问的。

          A. **自相矛盾**：两条不同记忆你都说同意，但一条在否定、另一条没有，
             而内容又很接近。（启发式，不是语义推理）
          B. **待确认**：一条你同意、一条你反对，内容却几乎相同。
             这一类信息量低得多 —— 它可能就是你改过口的正常结果，
             所以只报"值得看一眼"，不报"矛盾"。

        A 才是真正有价值的那类 —— "你对两件互相打架的事都点了头"，
        这个只有把判断和内容放在一起看才发现得了。
        """
        if min_sim is None:
            min_sim = float(self.cfg("conflict.min_sim"))
        pos, neg = [], []
        for r in self.db.execute(
                "SELECT r.id, r.body, j.stance FROM judge j JOIN raw r ON r.id=j.raw_id "
                "WHERE j.valid_until IS NULL AND r.deleted_at IS NULL"):
            (pos if r["stance"] in ("agree", "pin") else neg).append(dict(r))
        if len(pos) < 2 and not neg:
            return []

        def vec(t):
            # 直接调 embedder：原来写成 unpack(pack(embed(t)))，
            # 等于 list→bytes→list 白跑一趟，还让人以为这里有什么讲究。
            try:
                return self._embed(t)
            except Exception:
                return []

        out = []
        pv = [(x, vec(x["body"])) for x in pos[:200]]
        nv = [(x, vec(x["body"])) for x in neg[:200]]

        # A. 都同意，但一条否定
        for i in range(len(pv)):
            a, va = pv[i]
            if not va:
                continue
            for b, vb in pv[i + 1:]:
                if not vb:
                    continue
                if self._negated(a["body"]) == self._negated(b["body"]):
                    continue          # 要么都否定要么都不否定，不算
                s_ = embed_mod.cosine(va, vb)
                if s_ >= min_sim:
                    out.append({"kind": "self", "similarity": round(s_, 3),
                                "a_id": a["id"], "a": a["body"][:70],
                                "b_id": b["id"], "b": b["body"][:70],
                                "why": "两条你都同意，但一条在否定"})

        # B. 一同意一反对，内容几乎相同
        for a, va in pv:
            if not va:
                continue
            for b, vb in nv:
                if not vb or a["id"] == b["id"]:
                    continue
                s_ = embed_mod.cosine(va, vb)
                if s_ >= min_sim:
                    out.append({"kind": "stance", "similarity": round(s_, 3),
                                "a_id": a["id"], "a": a["body"][:70],
                                "b_id": b["id"], "b": b["body"][:70],
                                "why": "你反对它、却同意另一条意思相近的 —— 确认是不是还没改干净"})
        # 「自相矛盾」排前面：它比"我反对过某条"更值得看
        out.sort(key=lambda x: (x["kind"] != "self", -x["similarity"]))
        return out[:limit]

    def flip_stats(self, limit: int = 20) -> list[dict]:
        """改过口的条目：判断了几次、每次改到哪。"""
        rows = self.db.execute(
            "SELECT raw_id, count(*) c, max(at) last_at FROM judge "
            "GROUP BY raw_id HAVING c > 1 ORDER BY c DESC, last_at DESC LIMIT ?",
            (limit,)).fetchall()
        out = []
        for r in rows:
            chain = [dict(x) for x in self.db.execute(
                "SELECT at,stance,reason FROM judge WHERE raw_id=? "
                "ORDER BY at, id", (r["raw_id"],))]
            body = self.db.execute("SELECT body FROM raw WHERE id=?",
                                   (r["raw_id"],)).fetchone()
            out.append({"raw_id": r["raw_id"], "count": r["c"],
                        "body": (body["body"][:70] if body else ""),
                        "from": chain[0]["stance"], "to": chain[-1]["stance"],
                        "chain": chain})
        return out

    def brief(self, max_bytes: int = BRIEF_MAX_BYTES) -> str:
        """每次会话开始时注入的简报。

        学 Codex 的 memory_summary.md：
          · 不是检索结果，是「这个人现在是什么状态」
          · 首行必须是版本号，不匹配整份重生成（不做就地打补丁）
          · 硬字节上限，超了就砍最不重要的段

        三段，按「下次开会你会想知道什么」排序：
          1. 未闭合的意图   —— 他上次说要做什么，还没做
          2. 最近的关注     —— 这一周在想什么
          3. 稳定的偏好     —— 他从哪些判断里露出的倾向

        刻意不放：检索结果、全文、摘要正文。
        简报是**路由**，不是内容 —— 内容让 recall() 去取。
        """
        parts: list[str] = []

        # ── 1. 未闭合的意图（最重要：这是「欠着的事」）
        try:
            intents = self.intents(status="open", limit=5)
        except Exception:
            intents = []
        if intents:
            lines = ["## 未闭合的意图"]
            for it in intents:
                due = f"（{it['due_at'][:10]} 到期）" if it.get("due_at") else ""
                lines.append(f"- {it['what']}{due}")
            parts.append("\n".join(lines))

        # ── 2. 最近的关注：本周热度最高的条目
        try:
            rows = self.db.execute(
                "SELECT r.id, r.body, h.score FROM heat h JOIN raw r ON r.id=h.raw_id "
                "WHERE r.deleted_at IS NULL AND h.archived_at IS NULL "
                "AND r.captured_at >= ? ORDER BY h.score DESC LIMIT 6",
                (self._brief_cutoff(),)).fetchall()
        except Exception:
            rows = []
        if rows:
            lines = ["## 最近的关注"]
            for r in rows:
                lines.append(f"- [{r['id']}] {self._first_line(r['body'], 60)}")
            parts.append("\n".join(lines))

        # ── 3. 最近的判断倾向。**刻意不叫"稳定偏好"**：
        # 判断理由几乎不会逐字重复，GROUP BY reason 的 count 永远是 1 ——
        # 那不是聚合，是随便挑四条。要"稳定"得先有主题归并（理解层的事）。
        # 如实标注样本量，让人知道这只是最近四条。
        try:
            prefs = self.db.execute(
                "SELECT stance, reason FROM judge "
                "WHERE valid_until IS NULL AND author='user' AND reason != '' "
                "ORDER BY at DESC, id DESC LIMIT 4").fetchall()
        except Exception:
            prefs = []
        if prefs:
            lines = [f"## 最近的判断倾向（样本 {len(prefs)}，不是长期规律）"]
            for p_ in prefs:
                lines.append(f"- [{p_['stance']}] {self._first_line(p_['reason'], 50)}")
            parts.append("\n".join(lines))

        # ── 4. 矛盾（如果存在，必须让人知道）
        try:
            conf = self.conflicts(min_sim=float(self.cfg("conflict.min_sim")), limit=2)
        except Exception:
            conf = []
        if conf:
            lines = ["## 需要澄清的矛盾"]
            for c in conf:
                lines.append(f"- [{c['a_id']}] vs [{c['b_id']}]")
            parts.append("\n".join(lines))

        header = f"{BRIEF_SCHEMA}"
        body = "\n\n".join(parts)

        # 超预算：按段从后往前砍（越靠后越不重要）
        while len((header + "\n" + body).encode("utf-8")) > max_bytes and parts:
            parts.pop()
            body = "\n\n".join(parts)

        return header + "\n" + body if body else header



    def _brief_cutoff(self, days: int = 7) -> str:
        """简报的「最近」窗口。"""
        from datetime import datetime, timedelta, timezone
        return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")



    def _first_line(self, text: str, n: int) -> str:
        """取第一行前 n 字。**不改写** —— 保留原话（Codex 的措辞保全规则）。"""
        s = (text or "").strip().split("\n")[0]
        return s if len(s) <= n else s[:n] + "…"



    def brief_is_valid(self, text: str) -> bool:
        """首行版本号校验。不匹配 → 整份重生成，不做就地打补丁。"""
        return bool(text) and text.split("\n", 1)[0].strip() == BRIEF_SCHEMA

    def brief_save(self, text: str) -> None:
        """把简报存进 kv，供会话层读取。存的是**生成结果**，不是指令。"""
        self.kv_set("brief.text", text)
        self.kv_set("brief.built_at", now())

    def brief_cached(self, max_age_min: int = 60) -> str | None:
        """读缓存的简报。版本号不匹配或过期 → None（调用方重新生成）。

        这才是 brief_is_valid 的消费方 —— 原来只有校验函数、没有存取，
        "版本不匹配整份重生成"就是一句没有实现的话。
        """
        text = self.kv_get("brief.text")
        if not text or not self.brief_is_valid(text):
            return None
        built = self.kv_get("brief.built_at")
        if built:
            age = (_dt(now()) - _dt(built)).total_seconds() / 60.0
            if age > max_age_min:
                return None
        return text

