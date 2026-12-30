"""
巩固与遗忘 —— 夜里的活。

增量衰减、冷归档、倒排去重、增量建边、三层摘要、主动浮现。
所有参数都从 kv 读（`self.cfg`），因为半衰期和归档年限是人格，不是常量。
"""
from __future__ import annotations

import hashlib
import json
import re
import time

import numpy as np
from datetime import datetime, timedelta, timezone

from . import embed as embed_mod
from . import lexicon as lex
from .util import (CJK, SEG, _dt, _hours_between, _max_ts, now, slots as _slots,
                   tokenize, tsv)


def _slot_conflict(a, b) -> str | None:
    """模式分离：**相似但关键槽位不同**的两条，不是同一条记忆。

    DG（齿状回）干的就是这件事：把相似的输入强行正交化，让"上周的评审"
    和"这周的评审"落在不同的码上（Hippocampus 2024, granule cells 的
    频率依赖模式分离）。我们没有 DG，只有按词面 Jaccard 的合并 ——
    两次评审如果只差日期和金额，Jaccard 很容易 >0.85，被判成重复，
    第二次就被折叠进第一次。这不是"不够聪明"，是**记忆丢失**，
    而且是悄悄发生的（检索时只显示一条，另一条在 merged 里）。

    只比两个槽位：日期、金额。理由同 slots() 的注释 —— 没有 NER 就没有
    可靠主体，"抽错主体导致的错误分离"比"错误合并"更伤（抑制比漏召回更贵）。
    一侧缺失不算冲突：同一条记忆的两种写法，常常一个有日期一个没有。
    """
    sa = _slots(a["body"], _dt(a["captured_at"]))
    sb = _slots(b["body"], _dt(b["captured_at"]))
    if sa["dates"] and sb["dates"] and set(sa["dates"]) != set(sb["dates"]):
        return "date"
    if sa["nums"] and sb["nums"] and sorted(sa["nums"]) != sorted(sb["nums"]):
        return "num"
    return None


class ConsolidationMixin:
    def consolidate(self) -> dict:
        """第 4 条约束：遗忘必须是主动的。
        不是"没人查就沉底"，而是定时任务显式降权 + 归档。"""
        t0 = time.time()
        stats: dict = {}
        stats["decayed"] = self._decay()
        stats["archived"] = self._archive()
        # 重放是有选择的：只有被标记的条目才进入今晚的整理。
        # 标记 = 新写入 / 刚被判断过 / 最近被访问过。
        scope = self._replay_scope()
        stats["replayed"] = len(scope) if scope is not None else -1
        stats["deduped"] = self._dedupe(scope=scope)
        stats["edges"] = self._link_terms(scope=scope)
        stats["sequence"] = self._link_sequence()
        stats["hub_capped"] = self._cap_hubs()
        stats["synonyms"] = self._link_synonyms(scope=scope)
        stats["aliases"] = self.scan_alias_rules()
        self.mod_on_replay()
        dg = self._build_digests()
        stats["digests"] = sum(dg.values())
        stats["digest_levels"] = dg
        self.kv_set("last_consolidate", now())
        self._journal("consolidate", "heat", None, after=stats)
        stats["seconds"] = round(time.time() - t0, 3)
        return stats
    def _replay_scope(self, limit: int = 500):
        """今晚该重放谁。

        脑不是每晚处理全部记忆：清醒时的 SWR 会标记少数片段，睡眠里只重放那些
        （Yang et al., Science 2024）。这里是它的工程版 —— 新写入、刚被判断、
        最近被访问的条目进队列，其余的等下次。

        第一次巩固（没有 last_consolidate）返回 None，表示全量：初始建图需要。
        """
        last = self.kv_get("last_consolidate")
        if not last:
            return None
        rows = self.db.execute(
            "SELECT id FROM raw WHERE deleted_at IS NULL AND ("
            "  captured_at >= ? "
            "  OR id IN (SELECT raw_id FROM judge WHERE at >= ?) "
            "  OR id IN (SELECT raw_id FROM heat WHERE last_access >= ?)"
            ") ORDER BY captured_at DESC LIMIT ?", (last, last, last, limit)).fetchall()
        return {r["id"] for r in rows}

    def _decay(self, half_life_hours: float | None = None) -> int:
        """按「距上次衰减」那一段做指数衰减。

        v1 的写法是 score * 0.5**(绝对年龄/半衰期)，而任务每小时跑一次 ——
        于是同一段年龄被反复当成乘法因子，衰减变成时间的二次函数：
        写下 44 小时就到下限（实测）。指数衰减必须写成增量，不能写成状态函数。
        """
        hl = float(half_life_hours or self.cfg("decay.half_life_hours"))
        floor = float(self.cfg("decay.floor"))
        t = datetime.now(timezone.utc)
        ts = t.isoformat(timespec="seconds")
        updates = []
        # 每条记忆的"情绪价"来自你的判断；它决定这条记忆退得多快。
        # fading affect bias：健康人对负性情绪消退更快，正性留得更久。
        # 注意这与"负性编码更强"并不矛盾：**先记住，再放下**，是两个时间尺度。
        val = self._entry_valence()
        # 只取**还能掉**的行：已经在地板上的，乘多少次还是地板。
        # 少了这个条件，每小时要把整张 heat（10 万行）连同 raw 全扫一遍 ——
        # 实测 3.9s/次，而真正需要更新的往往只有个位数。
        # 两道闸：① 已在地板上的不再算（乘多少次还是地板）；
        # ② 一小时内已经衰减过的不再算（半衰 30 天，按小时算没有意义）。
        # 少了这两条，每次 consolidate 都要重扫整张 heat —— 10 万条 4s/次，
        # 而连续两次手动巩固之间真正需要更新的可能一个都没有。
        cutoff = (t - timedelta(hours=1)).isoformat(timespec="seconds")
        rows = self.db.execute(
            "SELECT h.raw_id,h.score,h.last_access,h.last_resurfaced,h.last_decay_at,"
            "       h.stability,r.captured_at,r.arousal FROM heat h LEFT JOIN raw r ON r.id=h.raw_id "
            "WHERE h.score > ? AND (h.last_decay_at IS NULL OR h.last_decay_at <= ?)",
            (floor, cutoff)).fetchall()
        for h in rows:
            # 基线 = 上次衰减的时间。没有它（v1 迁移过来的行）才退回"上次被碰的时间"。
            # 不能用 max(captured_at, ...)：captured_at 只表示"何时记下"，
            # 一旦它比 last_decay_at 新，衰减就永远不发生。
            ref = _dt(h["last_decay_at"]) or _max_ts(
                h["last_access"], h["last_resurfaced"], h["captured_at"])
            if ref is None:
                continue
            age = _hours_between(t, ref)
            if age <= 1 / 3600:          # 同一秒内重复跑，不能重复衰减
                continue
            ev = val.get(h["raw_id"], 0.0)
            # 5-HT 调制：平静期血清素升高 → 全局衰减加速（"打扫房子"，
            # 文献：5-HT 驱动遗忘；高唤醒期冻结）。半衰期越短衰减越快。
            hl_i = hl / max(0.5, self.decay_multiplier()) \
                * (0.75 if ev < 0 else 1.15 if ev > 0 else 1.0)
            # P4 NE 保护（PNAS 2017）：高唤醒条目地板抬高——
            # 情绪记忆长期保持海马依赖（细节精度），不塌成皮层要点。
            fl = max(floor, 0.8) if (h["arousal"] or 0) >= 0.7 else floor
            # A4 遗忘曲线：半衰期不再是一个全局常量，而是**这条记忆自己的 stability**
            # （天，schema v12 的 FSRS/DSR 定义：retrievability = 0.5^(age/stability)，
            # 同一个文件里的浮现调度用的也是这个口径，不能各说各话）。
            # stability=30 与全局 decay.half_life_hours 完全重合 ⇒ 存量条目行为不变；
            # 被读过一次 stability ×1.6（kernel._touch）⇒ 掉得更慢，且读得越多越慢。
            # 仍然是增量乘法：乘的是"从 last_decay_at 到现在"这一段，不是绝对年龄
            # （schema.sql 顶部记着的那个 44 小时归零的 bug 不能回来）。
            stab = float(h["stability"] or 30.0)
            hl_row = hl_i / 24.0 / 30.0 * stab      # 天；30 天 = 全局默认口径
            new = max(fl, h["score"] * (0.5 ** (age / 24.0 / max(1.0, hl_row))))
            # 已经在地板上的行，再乘一次还是地板 —— 10 万条里绝大多数是这种。
            # 不跳过的话每小时要把整张 heat 重写一遍（实测 11s/次）。
            if abs(new - h["score"]) < 1e-4:
                continue
            updates.append((new, ts, h["raw_id"]))
        if updates:
            # 显式事务：isolation_level=None 下每条 UPDATE 自己提交，
            # 10 万条就是 10 万次 fsync。批量写能把这部分压到毫秒级。
            self.db.execute("BEGIN")
            try:
                self.db.executemany(
                    "UPDATE heat SET score=?, last_decay_at=? WHERE raw_id=?", updates)
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise
        return len(updates)
    def _archive(self, idle_days: float | None = None) -> int:
        """冷归档的判据是「从没被复用」，不是「多老」（A5）。

        v1 的条件是 score<=floor 且 age>2×半衰期 —— 配合衰减 bug，
        等于两周后把所有东西挪出检索。归档应该是"从没被想起过"的出口，
        不是"两周没看"的惩罚。被看过、被判断过的，永不自动归档。

        四条独立的闸（缺一条都会把"有用的旧东西"推进冷宫）：
          · access_count = 0 —— 一次都没被读过。**读过 ≥2 次的永不自动归档**
            （被反复想起的东西不该进冷宫；access=1 也不在该归档之列，
            所以判据只能写成 =0，"读一次就更难忘"不许被这扇门抹掉）
          · last_access 为空 —— 计数没跟上但确实被读过（老库/半迁移行）也不动
          · resurface_count = 0 —— 被浮现过 = 被复用，同样豁免
          · 年龄只作下限：够久没动静才谈得上"没用过"；判断/批注/高唤醒一律豁免
        """
        days = float(idle_days or self.cfg("archive.idle_days"))
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        cur = self.db.execute(
            "UPDATE heat SET archived_at=? WHERE archived_at IS NULL "
            "AND COALESCE(access_count,0)=0 "
            "AND COALESCE(last_access,'')='' "
            "AND COALESCE(resurface_count,0)=0 "
            "AND raw_id IN (SELECT id FROM raw WHERE deleted_at IS NULL AND captured_at<? "
            "AND arousal < 0.7) "
            "AND NOT EXISTS (SELECT 1 FROM judge j WHERE j.raw_id=heat.raw_id) "
            "AND NOT EXISTS (SELECT 1 FROM note n WHERE n.raw_id=heat.raw_id)",
            (now(), cutoff))
        n = cur.rowcount
        if n:
            self._journal("archive", "heat", None, after={"count": n})
        return n
    def _dedupe(self, threshold: float = 0.85, shingle: int = 3,
                df_cap: int = 40, scope: set[str] | None = None) -> int:
        """近似去重 —— 用倒排索引剪枝，并且真的合并，不只是画条边。

        职责划分（重要）：
          CA1 门控（encode 时）：挡住"和最近内容几乎一样"的输入，防止写入。
          这里（巩固时）：找出分散在历史各处的重复，把重复的指向代表条目。

        v1 的问题：只插边，不合并，而且每次巩固重插一遍。
        v2：活跃边唯一 + 只在首次合并时转移热度（幂等）。
        """
        rows = self.db.execute(
            "SELECT id,body,captured_at FROM raw WHERE deleted_at IS NULL "
            "ORDER BY captured_at").fetchall()
        if len(rows) < 2:
            return 0
        # 水位：raw 只增不改 ⇒ 条目集合没变就没有新重复可找，直接跳过。
        mark = f"{len(rows)}:{rows[-1]['captured_at']}"
        if self.kv_get("dedupe.watermark") == mark:
            return 0
        self.kv_set("dedupe.watermark", mark)
        sigs: dict[str, set] = {}
        for r in rows:
            toks = tokenize(r["body"])
            if len(toks) < shingle:
                toks = toks or [""]
            sigs[r["id"]] = {" ".join(toks[i:i + shingle])
                             for i in range(max(1, len(toks) - shingle + 1))}

        postings: dict[str, list[str]] = {}
        for rid, sig in sigs.items():
            for sh in sig:
                postings.setdefault(sh, []).append(rid)

        from collections import Counter
        pairs: Counter = Counter()
        for sh, ids in postings.items():
            if len(ids) > df_cap:        # 太常见的 shingle 没有区分度，剪掉
                continue
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    pairs[(ids[i], ids[j])] += 1

        order = {r["id"]: i for i, r in enumerate(rows)}
        meta = {r["id"]: r for r in rows}
        merged = separated = 0
        for (a, b), common in pairs.items():
            if scope is not None and a not in scope and b not in scope:
                continue          # 两边都没被标记，今晚不查这一对
            if common < shingle:
                continue
            jac = common / (len(sigs[a]) + len(sigs[b]) - common)
            if jac < threshold:
                continue
            # 词面几乎一样，但日期/金额不同 → 是两次不同的事，不许折叠。
            # 这一条挡在 jac 之后：先付便宜的比较，再付 slots 的钱。
            if _slot_conflict(meta[a], meta[b]):
                separated += 1
                continue
            dup, canon = (a, b) if order[a] > order[b] else (b, a)   # 早的当代表
            cur = self.db.execute(
                "INSERT OR IGNORE INTO idx_edge(src,dst,pred,weight,valid_from) "
                "VALUES(?,?,?,?,?)", (dup, canon, "duplicate_of", round(jac, 4), now()))
            if not cur.rowcount:
                continue
            # 只在第一次合并时转移价值，重复巩固不会把 access_count 越加越大
            self.db.execute(
                "UPDATE heat SET score=MAX(score,COALESCE((SELECT score FROM heat "
                "  WHERE raw_id=?),0)), access_count=access_count+COALESCE((SELECT "
                "  access_count FROM heat WHERE raw_id=?),0) WHERE raw_id=?",
                (dup, dup, canon))
            merged += 1
        if separated:
            # 分开也要留痕：否则"为什么这两条没合并"无从审计
            self._journal("separate", "idx_edge", None, after={"pairs": separated})
        return merged
    def _link_sequence(self, max_gap_hours: float = 6.0) -> int:
        """把时间上相邻的条目串起来 —— 情景记忆的骨架是「先后」，不只是「共现」。

        CA3 用 theta 编码序列（A 之后是 B）；我们之前只有 shares_terms（共现），
        所以「那天还发生了什么」这类查询根本无法回答。

        边权随时间间隔衰减：隔 1 小时权重 0.5，隔 6 小时接近 0.14。
        raw 不可变 ⇒ 序列边也是单调的，用 INSERT OR IGNORE 增量补。
        """
        # **增量**：从上一批的最后一个条目往前推 max_gap 小时开始扫。
        # 之前是全表重扫 + 逐对 INSERT OR IGNORE：10 万条实测 25 秒/次，
        # 而每次真正新增的可能只有 10 条 —— O(n) 买 O(1) 的活。
        last = self.kv_get("seq.last_ts")
        last_rowid = int(float(self.kv_get("seq.last_rowid", 0) or 0))
        if last_rowid:
            # 用 rowid 判"有没有新条目"，不用时间戳：批量写入的 captured_at
            # 常常同一秒，`>` 会把同秒的新条目漏掉（v22 抓到）。
            n_new = self.db.execute(
                "SELECT count(*) FROM raw WHERE rowid > ?", (last_rowid,)).fetchone()[0]
            if n_new == 0:
                return 0
        since = None
        if last:
            d = _dt(last)
            if d:
                since = (d - timedelta(hours=max_gap_hours)).isoformat(timespec="seconds")
        if since:
            rows = self.db.execute(
                "SELECT id, captured_at FROM raw WHERE deleted_at IS NULL "
                "AND captured_at >= ? ORDER BY captured_at", (since,)).fetchall()
        else:
            rows = self.db.execute(
                "SELECT id, captured_at FROM raw WHERE deleted_at IS NULL "
                "ORDER BY captured_at").fetchall()
        if len(rows) < 2:
            return 0
        self.kv_set("seq.last_ts", rows[-1]["captured_at"])
        top_rowid = self.db.execute("SELECT max(rowid) FROM raw").fetchone()[0] or 0
        self.kv_set("seq.last_rowid", str(top_rowid))
        made = 0
        for prev, cur in zip(rows, rows[1:]):
            a, b = _dt(prev["captured_at"]), _dt(cur["captured_at"])
            if not a or not b:
                continue
            gap = _hours_between(b, a)
            if gap < 0 or gap > max_gap_hours:
                continue
            cur_ = self.db.execute(
                "INSERT OR IGNORE INTO idx_edge(src,dst,pred,weight,valid_from) "
                "VALUES(?,?,?,?,?)",
                (prev["id"], cur["id"], "temporal", round(1.0 / (1.0 + gap), 4), now()))
            made += cur_.rowcount
        return made

    def replay(self, days: int = 1, rate: float | None = None) -> dict:
        """序列重放 —— SWR 的工程版（Foster & Wilson 2006）。

        人脑的 sharp-wave ripple 把白天的经历**按原顺序**快速重播，
        每次重放都让"先后关系"的连接更强（Hebb 1949 / Bliss & Lømo 1973 的 LTP）。
        这就是"练过的路变成直路"的机制：第二次问同一件事，
        中间的条目会被更快带出来。

        加权公式**刻意不用乘法**（设计文档初稿的 ×1.1 是错的）：
        temporal 初始权重 = 1/(1+间隔小时)，间隔 4 小时的边只有 0.2——
        乘 1.1 练二十次也追不上。改成指数逼近：每次走完"剩余差距"的 30%，
        0.2 → 0.44 → 0.61 → 0.73，对任何初值都合理，且永不越界（上界 1.0）。

        为什么放 tick 不放 recall：重放是巩固过程，不是取用过程——
        不能让用户等（Letta 的 sleep-time compute 同思路）。
        每日幂等：同一天重复 tick 不算两次练习。
        rate=None 时由 ACh 反相调制：ACh 低（SWR 期）重放更强（Hasselmo）。
        """
        from datetime import timedelta
        rate = self.replay_rate_mod(0.3 if rate is None else rate)
        day = now()[:10]
        if self.kv_get("replay.last_day") == day:
            return {"pairs": 0, "strengthened": 0, "skipped": "already_replayed_today"}
        self.kv_set("replay.last_day", day)

        cutoff = (_dt(now()) - timedelta(days=days)).isoformat(timespec="seconds")
        # Mattar & Daw 2018（prioritized memory access）+ Liu 2024（重放偏向
        # 可泛化/意外的经验）：重放不是均匀的，也不是只挑"重要的"。
        #   priority = 0.30×意外 + 0.25×唤醒 + 0.20×取用 + 0.15×未练 + 0.10×新近
        # 意外 = 这条转移参与过的预测的 |RPE|（shadow 写入，重放后减半）。
        # 预算 replay.budget（默认 24 对/日）。
        rows = self.db.execute(
            "SELECT r.id, r.captured_at, r.arousal, "
            "       coalesce(h.access_count, 0) AS access_count "
            "FROM raw r LEFT JOIN heat h ON h.raw_id = r.id "
            "WHERE r.deleted_at IS NULL AND r.captured_at >= ? "
            "ORDER BY r.captured_at, r.id", (cutoff,)).fetchall()
        meta = {r["id"]: dict(r) for r in rows}
        budget = max(1, int(self.cfg("replay.budget") or 24))

        # 先把边读出来（主线程/单连接），再做纯算术扇出；写入仍在后面串行。
        pairs = []
        for a, b in zip(rows, rows[1:]):
            e = self.db.execute(
                "SELECT id, weight, coalesce(surprise,0) AS surprise FROM idx_edge "
                "WHERE invalidated_at IS NULL AND pred='temporal' "
                "AND ((src=? AND dst=?) OR (src=? AND dst=?)) LIMIT 1",
                (a["id"], b["id"], b["id"], a["id"])).fetchone()
            if e:
                pairs.append((a, b, e))
        now_dt = _dt(now())

        def _prio(item):
            a, b, e = item
            age_d = max(0.0, (now_dt - _dt(meta[b["id"]]["captured_at"])).days)
            prio = (0.30 * min(1.0, float(e["surprise"] or 0.0))
                    + 0.25 * (meta[a["id"]]["arousal"] or 0.0)
                    + 0.20 * min(1.0, max(meta[a["id"]]["access_count"],
                                          meta[b["id"]]["access_count"]) / 5)
                    + 0.15 * (1.0 - float(e["weight"] or 0.0))
                    + 0.10 * max(0.0, 1.0 - age_d / 7))
            return (prio, e["id"], float(e["weight"] or 0.0))

        from . import parallel as _parallel
        _res = _parallel.map(self, _prio, pairs,
                             name="replay-score", timeout_ms=40)
        if not _res["ok"]:
            _res = _parallel.map(self, _prio, pairs,
                                 name="replay-score", sequential=True)
        cands = [r["value"] for r in _res["results"] if r["ok"] and r["value"]]
        cands.sort(key=lambda x: -x[0])
        cands = cands[:budget]

        pairs = strengthened = 0
        for _prio, eid, w in cands:
            pairs += 1
            new_w = min(1.0, w + (1.0 - w) * rate)
            # 练过之后"意外"减半：注意力该转向别的没消化的路，而不是一直卡在同一条。
            if new_w > w:
                self.db.execute(
                    "UPDATE idx_edge SET weight=?, replay_count=replay_count+1, "
                    "surprise=round(coalesce(surprise,0)*0.5, 4) WHERE id=?",
                    (round(new_w, 4), eid))
                strengthened += 1
            else:
                self.db.execute(
                    "UPDATE idx_edge SET replay_count=replay_count+1, "
                    "surprise=round(coalesce(surprise,0)*0.5, 4) WHERE id=?",
                    (eid,))
        if strengthened:
            self._journal("replay", "idx_edge", None,
                          after={"pairs": pairs, "strengthened": strengthened})
        out = {"pairs": pairs, "strengthened": strengthened}
        # 批 2 采样式重放：replay 练直路（巩固已知），replay_sample 做梦
        # （生成新组合）。REM 相位加倍（ACh 低→SWR 重放更强，Hasselmo 反相）。
        # 2026-11-29 转正（replay.sample 已删）。
        if True:
            try:
                phase = self.kv_get("maintain.phase") or "SWS"
                out["sample"] = self.replay_sample(
                    n_walks=2 if phase == "REM" else 1)
            except Exception:
                pass
        return out

    def replay_sample(self, n_walks: int = 1, steps: int = 3) -> dict:
        """采样式重放（批 2；Schwartenbeck et al. 2023, Cell：每条重放序列
        就是一个假设——重放与生成是同一件事，我们此前把它拆成了互不通气的
        两个模块）。与 replay() 的分工：
          replay        练直路（成对加强，巩固已知）
          replay_sample 做梦（沿 idx_edge 按 weight 概率随机游走 2-3 步，
                        拼出**库里不存在**的组合 → hypothesis 候选）
        生成端自由（豁免 divergent 词表门）、检验端集权（外部裁决 + RPE 沿
        parents 回写）：parents=全程路径，逐点可反查。
        """
        import json as _json
        from datetime import timedelta as _timedelta
        from .util import _dt, now, sha16

        made = []
        for _ in range(max(1, n_walks)):
            row = self.db.execute(
                "SELECT src FROM idx_edge WHERE invalidated_at IS NULL "
                "AND weight>=0.3 ORDER BY random() LIMIT 1").fetchone()
            if not row:
                break
            path = [row["src"]]
            cur = row["src"]
            for _ in range(steps):
                nxt = self.db.execute(
                    "SELECT dst FROM idx_edge WHERE src=? AND invalidated_at IS NULL "
                    "ORDER BY random()*weight DESC LIMIT 1", (cur,)).fetchone()
                if not nxt or nxt["dst"] in path:
                    break
                path.append(nxt["dst"])
                cur = nxt["dst"]
            if len(path) < 2:
                continue
            bodies = []
            for pid in path:
                r = self.db.execute(
                    "SELECT body FROM raw WHERE id=?", (pid,)).fetchone()
                if r and r["body"]:
                    bodies.append(r["body"][:24])
            if len(bodies) < 2:
                continue
            claim = "如果这条链成立：" + " → ".join(bodies)
            hid = sha16("walk:" + ",".join(path))
            t = now()
            exp = (_dt(t) + _timedelta(days=7)).isoformat(timespec="seconds")
            ins = self.db.execute(
                "INSERT OR IGNORE INTO hypothesis(id,claim,parents,score,status,"
                "created_at,expires_at) VALUES(?,?,?,0.5,'candidate',?,?)",
                (hid, claim, _json.dumps(path), t, exp))
            if ins.rowcount:
                made.append({"id": hid, "claim": claim, "path": path})
        if made:
            self._journal("replay_sample", "hypothesis", None,
                          after={"made": len(made)})
        return {"made": made, "n": len(made)}

    @staticmethod
    def _split_oversize(vecs, labels: list[int], *, eps: float,
                        min_samples: int, max_size: int = 12,
                        depth: int = 3) -> list[int]:
        """超大簇递归二分（评估 P1 遗留）。

        DBSCAN 的单链效应会把异质语料串成一整团（130 篇博客聚成一簇），
        ctfidf 在团里只找得到「一个/可以」这类虚词 → 图式抽不出来。
        用**最远点对种子二分**（bisecting k-means 的确定性版）：每层把
        >max_size 的簇按彼此最远的两个成员分成两半，直到 ≤max_size、
        深度用尽、或某一半 < min_samples（不再硬分）。
        为什么不用"更紧的 eps 重聚"：单链只要存在一条桥就仍然连成一片。
        噪声成员（labels=-1）不参与。
        """
        out = list(labels)
        next_id = max(out, default=-1) + 1
        dist = 1.0 - np.asarray(vecs, dtype=np.float32) @ \
            np.asarray(vecs, dtype=np.float32).T
        np.fill_diagonal(dist, 0.0)

        def carve(idxs: list[int], d: int) -> None:
            nonlocal next_id
            if len(idxs) <= max_size or d <= 0:
                return
            a = idxs[0]
            b = max(idxs, key=lambda i: dist[i][a])
            c = max(idxs, key=lambda i: dist[i][b])
            if dist[c][b] <= 1e-6:
                return                       # 全部重合：分不开
            left = [i for i in idxs if dist[i][b] <= dist[i][c]]
            right = [i for i in idxs if dist[i][b] > dist[i][c]]
            if min(len(left), len(right)) < min_samples:
                return                       # 分了会碎成废料：不硬分
            for half in (left, right):
                if len(half) > max_size:
                    carve(half, d - 1)
                else:
                    for i in half:
                        out[i] = next_id
                    next_id += 1

        for lab in sorted(set(out)):
            if lab >= 0:
                idxs = [i for i, l in enumerate(out) if l == lab]
                if len(idxs) > max_size:
                    carve(idxs, depth)
        return out

    def schema_candidates(self, days: int = 90, eps: float = 0.5,
                          min_samples: int = 3, limit: int = 200) -> list[dict]:
        """图式候选：DBSCAN 在 BGE 向量上找"同类事件簇"（≥3 条）。

        纯统计、零 LLM（皮层的正确替代方式）。返回候选簇，
        不自动注册 —— 图式的诞生要经人确认（判断归人）。

        eps 默认 0.5 是按当前后端标定的余弦距离阈值
        （必须与检索空间一致——曾经错用哈希向量聚类、bge 检索，
        两空间余弦恒 0，摘要路对图式完全失明）。
        """
        try:
            from .induct import ctfidf, dbscan_cosine, prefix_span
        except ModuleNotFoundError as e:
            if "numpy" in str(e):
                self.kv_set("schema.degraded", "需要 numpy：pip install numpy")
                return []
            raise
        cutoff = (_dt(now()) - timedelta(days=days)).isoformat(timespec="seconds")
        rows = [dict(r) for r in self.db.execute(
            "SELECT id,body,captured_at FROM raw "
            "WHERE deleted_at IS NULL AND valid_until IS NULL "
            "AND captured_at >= ? ORDER BY captured_at LIMIT ?", (cutoff, limit))]
        if len(rows) < min_samples:
            return []
        vecs = [self._embed(r["body"]) for r in rows]
        labels, _ = dbscan_cosine(vecs, eps=eps, min_samples=min_samples)
        # 单链效应防护：异质语料会被串成一整团 → 递归二分超大簇，
        # 否则 ctfidf 只剩虚词、图式抽不出来（评估 P1 遗留）。
        labels = self._split_oversize(vecs, labels, eps=eps,
                                      min_samples=min_samples)
        bg_seqs = [tokenize(r["body"]) for r in rows]
        out = []
        by_label: dict[int, list] = {}
        for r, lab in zip(rows, labels):
            if lab >= 0:
                by_label.setdefault(lab, []).append(r)
        for lab, items in sorted(by_label.items(), key=lambda x: -len(x[1])):
            if len(items) < min_samples:
                continue
            toks = [tokenize(it["body"]) for it in items]
            # 共同元素/步骤也要过共享词表：DBSCAN 把 130 篇聚成一簇时，
            # ctfidf 的头几名永远是「一个/可以/这个/没有」——那不是结构。
            common = [w for w, _ in ctfidf(toks, bg_seqs)
                      if lex.is_content(w) and w not in lex.WEAK_TERMS
                      # 切词碎片（"的速""注的"）：首尾贴着虚词的必是残片
                      and w[0] not in lex.STOP_CHARS
                      and w[-1] not in lex.STOP_CHARS]
            seqs = []
            for sup, p in prefix_span(toks, minsup=2, maxlen=6):
                if len(p) < 2 or not all(lex.is_content(t) for t in p):
                    continue
                seqs.append((sup, p))
                if len(seqs) >= 3:
                    break
            if len(common) < 2:
                continue                    # 没有内容共性 = 不是一个图式，别报
            out.append({"cluster": lab, "count": len(items), "common": common[:6],
                        "sequence": [p for _, p in seqs],
                        "sources": [it["id"] for it in items],
                        "bodies": [it["body"][:40] for it in items]})
            if len(out) >= 5:
                break
        return out

    def register_schema(self, topic: str, schema: dict, sources: list[str]) -> int:
        """登记人确认过的图式。kind='schema'，带向量参与检索，带 sources 可追溯。"""
        import re as _re3
        body = (f"# 图式：{topic}（v{schema.get('version', 1)}）\n"
                f"步骤：{' → '.join(schema.get('steps', []))}\n"
                f"共同元素：{'、'.join(schema.get('common', []))}\n"
                f"变体：{'；'.join(schema.get('variants', []))}")
        centroid = None
        vecs = []
        for rid in sources:
            row = self.db.execute("SELECT body FROM raw WHERE id=?", (rid,)).fetchone()
            if row:
                vecs.append(self._embed(row["body"]))
        if vecs:
            import numpy as _np
            centroid = embed_mod.pack(list(_np.mean(_np.array(vecs), axis=0)))
        prior = self.db.execute(
            "SELECT count(*) FROM digest WHERE period=? AND kind='schema'",
            (topic,)).fetchone()[0]
        version = prior + 1
        cur = self.db.execute(
            "SELECT id FROM digest WHERE period=? AND kind='schema' "
            "AND superseded_at IS NULL", (topic,)).fetchone()
        if cur:
            self.db.execute("UPDATE digest SET superseded_at=? WHERE id=?",
                            (now(), cur["id"]))
        cur2 = self.db.execute(
            "INSERT INTO digest(period,level,kind,body,sources,reps,vec,built_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (topic, 3, "schema", body, json.dumps(sources, ensure_ascii=False),
             json.dumps(sources[:5], ensure_ascii=False), centroid, now()))
        # 双写 schema_node（L5 验证根因：只写 digest → agenda/divergent/worldmodel/
        # scene_frame 全部读 schema_node = 人工登记的图式永远不进自主回路，
        # "图式 0 → 议程空 → 自主死锁"。digest 与 schema_node 是同一图式的两面：
        # digest 供检索/摘要，schema_node 供结构与议程。）
        try:
            from .util import sha16
            sid2 = sha16(topic)
            # var 槽必须由成员算出来（divergent._catalog 要求 var≥2 值才可生成；
            # 只写 fixed 的话图式进了 schema_node 也生成不了——实测 roam 仍报
            # "还没有可用的图式"）。取"成员里出现≥2 次且不在 fixed"的内容词。
            fixed_toks = set(schema.get("common") or [])
            varc: dict[str, int] = {}
            for rid in sources:
                row = self.db.execute(
                    "SELECT body FROM raw WHERE id=? AND deleted_at IS NULL",
                    (rid,)).fetchone()
                if not row or not row["body"]:
                    continue
                for t in self._content_tokens(row["body"]):
                    if t not in fixed_toks:
                        varc[t] = varc.get(t, 0) + 1
            var_vals = [t for t, n in sorted(varc.items(), key=lambda kv: -kv[1])
                        if n >= 2][:8]
            slots2 = json.dumps({"fixed": schema.get("common") or [],
                                 "var": {"auto": var_vals} if len(var_vals) >= 2 else [],
                                 "invariants": schema.get("steps") or []},
                                ensure_ascii=False)
            exists2 = self.db.execute(
                "SELECT id FROM schema_node WHERE id=?", (sid2,)).fetchone()
            if exists2:
                self.db.execute(
                    "UPDATE schema_node SET slots=?, members=?, support=?, "
                    "confidence=max(coalesce(confidence,0.6),0.6), updated_at=? "
                    "WHERE id=?",
                    (slots2, json.dumps(sources, ensure_ascii=False),
                     len(sources), now(), sid2))
            else:
                self.db.execute(
                    "INSERT INTO schema_node(id,scope_key,slots,members,support,"
                    "counter,confidence,created_at,updated_at) "
                    "VALUES(?,?,?,?,?,0,0.6,?,?)",
                    (sid2, topic, slots2, json.dumps(sources, ensure_ascii=False),
                     len(sources), now(), now()))
        except Exception:
            pass
        self._journal("schema_induct", "digest", cur2.lastrowid,
                      after={"topic": topic, "version": version,
                             "sources": len(sources)})
        return cur2.lastrowid

    def renorm(self) -> dict:
        """睡眠缩放 —— SHY 的工程版（Tononi & Cirelli 2014；Nere 2013）。

        两件事，都在 tick（睡眠期）做：
          ① 边按比例衰减 ×0.98/天。
          ② 热度每 30 天全局 ×0.95：腾出编码余量，相对差异不变。

        2026-11-23 改（图生命周期）：**只缩放活动边（temporal）**。
        旧版连 shares_terms 一起缩、一起剪，实测 130 篇建 8,222 条边、
        当天剪掉 8,145 条，剩下的再不重建——图被自己的维护任务杀死了。
        结构边（duplicate_of / alias / synonym / shares_terms）是从**不可变的
        raw** 推出来的，不是"今天用了多少次"；让它们按时间衰减等于随机遗忘事实。
        噪声边不靠"事后剪"，靠建边门槛（`edge.min_weight` + 互惠 top-K）。

        豁免（"强突触被保护"，Nere 2013）：
          · replay_count>0 的边 —— 被练过的路不修剪（SWR 的证据）
          · duplicate_of / alias / synonym / shares_terms —— 结构边，不是活动边
          · weight < 0.06 → 软修剪（invalidated_at，journal 可查，可重建）
          · heat：arousal ≥ 0.7 豁免（P4 NE 保护，情绪记忆不受缩放）
        """
        t = now()
        today = t[:10]
        pruned = scaled = 0
        activity = "pred='temporal'"          # 唯一按"使用"衰减的边
        # ① 边缩放（每日；软修剪在 SQL 里一并完成）
        cur = self.db.execute(
            "UPDATE idx_edge SET weight = round(weight * 0.98, 4) "
            "WHERE invalidated_at IS NULL AND replay_count = 0 "
            "  AND " + activity + " AND substr(valid_from, 1, 10) < ?", (today,))
        scaled = cur.rowcount
        cur = self.db.execute(
            "UPDATE idx_edge SET invalidated_at=? "
            "WHERE invalidated_at IS NULL AND replay_count = 0 "
            "  AND " + activity + " AND weight < 0.06",
            (t,))
        pruned = cur.rowcount
        # ①b 一次性清账：旧版本留下的低权重 shares_terms 边（< 建边门槛）
        #     现在的 link 不会再产出它们；不清掉会永久占着 hub_cap 与 PPR 预算。
        legacy = 0
        if not self.kv_get("renorm.edge_floor_v1"):
            cur = self.db.execute(
                "UPDATE idx_edge SET invalidated_at=? "
                "WHERE invalidated_at IS NULL AND pred IN ('shares_terms','synonym') "
                "  AND weight < ?", (t, float(self.cfg("edge.min_weight"))))
            legacy = cur.rowcount
            self.kv_set("renorm.edge_floor_v1", today)
        # C3 REM 情绪脱钩（路线 2026-11-24；van der Helm & Walker 2009）：
        # 睡眠 REM 期对情绪记忆"去情绪化"——内容保留、唤醒衰减加速。
        # 高唤醒（raw.arousal≥0.5）条目的 temporal 边额外 ×0.95：
        # 一周后"昨晚气死了"的边检索仍到（内容不删），但不再压 mood。
        rem_decayed = self.db.execute(
            "UPDATE idx_edge SET weight=round(weight*0.95, 4) "
            "WHERE invalidated_at IS NULL AND pred='temporal' AND replay_count=0 "
            "  AND EXISTS(SELECT 1 FROM raw r WHERE r.id=idx_edge.src "
            "             AND r.deleted_at IS NULL AND r.arousal >= 0.5)").rowcount
        # ② 热度全局缩放（每 30 天一次）
        heat_scaled = 0
        if self.kv_get("renorm.last_heat_day") is None or \
           (_dt(self.kv_get("renorm.last_heat_day")) - _dt(t)).days <= -30:
            fl = float(self.cfg("decay.floor"))
            cur = self.db.execute(
                "UPDATE heat SET score = max(?, round(score * 0.95, 4)) "
                "WHERE raw_id IN (SELECT id FROM raw WHERE deleted_at IS NULL "
                "                 AND arousal < 0.7)", (fl,))
            heat_scaled = cur.rowcount
            self.kv_set("renorm.last_heat_day", today)
        if scaled or pruned or heat_scaled or legacy or rem_decayed:
            self._journal("renorm", "kv", None,
                          after={"edges_scaled": scaled, "edges_pruned": pruned,
                                 "legacy_floor": legacy, "rem_decayed": rem_decayed,
                                 "heat_scaled": heat_scaled})
        return {"edges_scaled": scaled, "edges_pruned": pruned,
                "rem_decayed": rem_decayed,
                "legacy_floor": legacy, "heat_scaled": heat_scaled}

    def _cap_hubs(self, cap: int | None = None) -> int:
        """fan effect 的工程护栏（tln ADR-0002）。

        高词频条目（"今天""开会"）会连出几十条 shares_terms 边——
        PPR 幂迭代时它们把所有激活吸走，top-k 全是高频词条目。
        超限的按权重**从低到高**作废：词面重叠的垃圾边先死，
        temporal 边（权重接近 1.0）和 synonym 边活下来。
        """
        cap = cap or int(self.cfg("edge.hub_cap"))
        hubs = self.db.execute(
            "SELECT src, count(*) c FROM idx_edge WHERE invalidated_at IS NULL "
            "GROUP BY src HAVING c > ?", (cap,)).fetchall()
        n = 0
        for h in hubs:
            excess = h["c"] - cap
            victims = self.db.execute(
                "SELECT id FROM idx_edge WHERE src=? AND invalidated_at IS NULL "
                "ORDER BY weight ASC, id ASC LIMIT ?",
                (h["src"], excess)).fetchall()
            for v in victims:
                self.db.execute(
                    "UPDATE idx_edge SET invalidated_at=? WHERE id=?", (now(), v["id"]))
                n += 1
        if n:
            self._journal("hub_cap", "idx_edge", None, after={"invalidated": n})
        return n

    def _link_synonyms(self, scope: set[str] | None = None,
                       threshold: float = 0.8) -> int:
        """同义边：语义上几乎相同的条目互连（HippoRAG 的 synonym edge）。

        为什么需要：shares_terms 是词面重叠，「内涝」和「城市积水」
        一个词都不共享——语义检索能找到它们，图却断着。
        同义边把向量层的"知道它们像"接到图层，扩散才能走过去。

        只在 scope 内做两两比较（O(k²)，k 是本批要巩固的条目），
        不做全库两两——那是 O(n²)，会让巩固变成整夜的任务。
        """
        if scope is not None and len(scope) < 2:
            return 0
        if scope is None:
            # 全量巩固（首次建图）恰恰是最需要同义边的时候——此时图是空的。
            # 全库两两比较是 O(n²)，所以取最近的 60 条（有界的代价）。
            rids = [r["id"] for r in self.db.execute(
                "SELECT id FROM raw WHERE deleted_at IS NULL "
                "ORDER BY captured_at DESC LIMIT 60")]
        else:
            rids = sorted(scope)[:60]
        vecs = {}
        bodies = {}
        for rid in rids:
            r = self.db.execute(
                "SELECT body, captured_at FROM raw WHERE id=? AND deleted_at IS NULL",
                (rid,)).fetchone()
            if not r:
                continue
            bodies[rid] = r
            try:
                vecs[rid] = self._embed(r["body"])
            except Exception:
                continue
        made = 0
        # 每条目的 synonym 度数封顶：打卡日记这类高频同模板，50 条两两
        # 同义会连出 1225 条边的**全连网**（真实用户模拟实测）——
        # 正确形态是星状折叠：新边只挂到已有代表上，网密度不随 n² 爆炸。
        # ponytail: 封顶 8 来自"一个说法平均有 2-3 个同义变体"的量级。
        deg: dict[str, int] = {}
        for (x, y) in self.db.execute(
                "SELECT src,dst FROM idx_edge WHERE pred='synonym' "
                "AND invalidated_at IS NULL"):
            deg[x] = deg.get(x, 0) + 1
            deg[y] = deg.get(y, 0) + 1
        DEG_CAP = 8
        items = sorted(vecs.items())
        for i in range(len(items)):
            a, va = items[i]
            if deg.get(a, 0) >= DEG_CAP:
                continue
            for b, vb in items[i + 1:]:
                if deg.get(b, 0) >= DEG_CAP:
                    continue
                sim = embed_mod.cosine(va, vb)
                if sim >= threshold:
                    # 同一个理由（DG 模式分离）：语义 0.9 但日期/金额不同，
                    # 是"像但不是同一条"。这类边一旦建上，检索时 _canonical
                    # 会把两条折叠成一条 —— 用户只看到一次评审，另一次消失。
                    if _slot_conflict(bodies[a], bodies[b]):
                        continue
                    lo, hi = sorted([a, b])
                    cur = self.db.execute(
                        "INSERT OR IGNORE INTO idx_edge(src,dst,pred,weight,valid_from) "
                        "VALUES(?,?,?,?,?)",
                        (lo, hi, "synonym", round(sim, 4), now()))
                    if cur.rowcount:
                        deg[lo] = deg.get(lo, 0) + 1
                        deg[hi] = deg.get(hi, 0) + 1
                        made += 1
        return made

    def _link_terms(self, df_cap: int = 60, scope: set[str] | None = None) -> int:
        """建边：共享词项的条目互连。

        2026-11-23 重写（图生命周期）。旧版三个问题，实测见 `docs/评估-大脑系统.md`：
          ① 边先建后剪：130 篇建 8,222 条（weight 中位 0.003），当天 renorm
             修剪 8,145 条（<0.06 软删）——99% 的工作是白做的；
          ② 剪完不补：watermark 认为"没有新条目"就直接返回 0，
             被作废的边永远不复活，图从 8,222 条降到 77 条后就死了；
          ③ 词面没过滤：「样的 / 读者 / 不少」这种词也参与建边。

        现在的规矩：
          · 只让**内容词**参与（含停用字的 bigram 直接丢）；
          · weight < `edge.min_weight` 不落库（不制造注定被剪的边）；
          · 每个节点只保留互惠 top-K 近邻（`edge.topk`，mutual kNN）——
            度数有界，1 万条库也不会炸成 200 万条边；
          · 被作废的旧边在重建时**复活**（UPDATE invalidated_at=NULL），
            不再"删了不补"；
          · 水位线之外加一道漂移检查：活边少于上次建成数的 70% 时强制重建。
        """
        rows = self.db.execute(
            "SELECT id,body,captured_at FROM raw WHERE deleted_at IS NULL "
            "ORDER BY captured_at").fetchall()
        if len(rows) < 2:
            return 0
        live_now = self.db.execute(
            "SELECT count(*) c FROM idx_edge WHERE pred='shares_terms' "
            "AND invalidated_at IS NULL").fetchone()["c"]
        built = int(self.kv_get("link.edges_built") or 0)
        mark = f"{len(rows)}:{rows[-1]['captured_at']}"
        # 漂移：边被外部作废/修剪过 → 即使没有新条目也要重建一次。
        # 老库没有基线（built=0）但有边：先重算一次建立基线——否则老库永远
        # 停在"水位线没变 → 直接返回 0"的死状态（实测 77 条边再也长不回来）。
        drift = (bool(built) and live_now < 0.7 * built) or (not built and live_now > 0)
        if self.kv_get("link.watermark") == mark and not drift:
            return 0                    # 没有新条目，边集不会变
        self.kv_set("link.watermark", mark)

        stop = lex.STOP_CHARS
        docs = {r["id"]: {t for t in tokenize(r["body"])
                          if lex.is_content(t) and not any(c in stop for c in t)}
                for r in rows}
        postings: dict[str, list[str]] = {}
        for rid, terms in docs.items():
            for t in terms:
                postings.setdefault(t, []).append(rid)

        from collections import defaultdict
        # 词面要**存在边上**（v12）：HippoRAG 2 的 query-to-edge 匹配
        # 靠它，没有它 R4 只能是空谈。
        pairs: dict[tuple[str, str], set] = defaultdict(set)
        n_docs = len(rows)
        for t, ids in postings.items():
            if len(ids) > df_cap:
                continue
            # 边级 IDF（本轮进化发现）：noise 人格里"今天/平凡"出现在
            # 100% 条目 → 52 节点连出 2501 条 weight 0.67 的**强假边**，
            # SHY 比例缩放保序剪不掉它们（假边与真边同比例缩）。
            # 共享词出现在 >30% 文档 = 背景共有词，不是"关联"。
            if n_docs >= 10 and len(ids) > 0.3 * n_docs:
                continue
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    pairs[(ids[i], ids[j])].add(t)

        min_w = float(self.cfg("edge.min_weight"))
        topk = int(self.cfg("edge.topk"))
        cand: dict[tuple[str, str], tuple[float, set]] = {}
        for (a, b), inter in pairs.items():
            if scope is not None and a not in scope and b not in scope:
                continue
            if len(inter) < 2:
                continue
            w = len(inter) / len(docs[a] | docs[b])
            if w < min_w:                    # 注定被剪的边不落库
                continue
            cand[(a, b)] = (round(w, 4), inter)

        # 互惠 kNN：只留双方各自 top-K 里的边（度数 ≤ K，噪声边自然淘汰）
        near: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for (a, b), (w, _) in cand.items():
            near[a].append((b, w))
            near[b].append((a, w))
        top: dict[str, set[str]] = {}
        for node, lst in near.items():
            lst.sort(key=lambda x: (-x[1], x[0]))
            top[node] = {other for other, _ in lst[:topk]}

        t = now()
        made = revived = 0
        for (a, b), (w, inter) in cand.items():
            if b not in top[a] or a not in top[b]:
                continue
            terms = ",".join(sorted(inter))
            # 复活：同一条边之前被 renorm 作废过 → 直接扶正（保留 id 与历史）
            cur = self.db.execute(
                "UPDATE idx_edge SET invalidated_at=NULL, weight=?, valid_from=?, "
                "terms=?, replay_count=0 WHERE id=("
                "  SELECT id FROM idx_edge WHERE src=? AND dst=? AND pred='shares_terms' "
                "  AND invalidated_at IS NOT NULL ORDER BY id DESC LIMIT 1)",
                (w, t, terms, a, b))
            if cur.rowcount:
                revived += 1
                continue
            cur = self.db.execute(
                "INSERT OR IGNORE INTO idx_edge(src,dst,pred,weight,valid_from,terms) "
                "VALUES(?,?,?,?,?,?)", (a, b, "shares_terms", w, t, terms))
            made += cur.rowcount

        # 全量重建时，本次不成立的旧边要清掉——否则旧版本留下的边会永久
        # 叠在新图上（实测旧 77 条 + 新 34 条 = 111，度数绕过 top-K）。
        # 增量（scope 非空）不清理：那批条目之外的关系还没算过。
        pruned = 0
        if scope is None:
            keep = {(a, b) for (a, b) in cand if b in top[a] and a in top[b]}
            stale = [r["id"] for r in self.db.execute(
                "SELECT id,src,dst FROM idx_edge WHERE pred='shares_terms' "
                "AND invalidated_at IS NULL") if (r["src"], r["dst"]) not in keep]
            for i in range(0, len(stale), 500):
                chunk = stale[i:i + 500]
                self.db.execute(
                    "UPDATE idx_edge SET invalidated_at=? WHERE id IN (%s)"
                    % ",".join("?" * len(chunk)), (t, *chunk))
                pruned += len(chunk)
        live_after = self.db.execute(
            "SELECT count(*) c FROM idx_edge WHERE pred='shares_terms' "
            "AND invalidated_at IS NULL").fetchone()["c"]
        self.kv_set("link.edges_built", str(live_after))
        if revived or pruned:
            self._journal("link_revive", "idx_edge", None,
                          after={"revived": revived, "created": made,
                                 "pruned": pruned})
        return made + revived

    # -------------------------------------------------- 摘要树
    def _build_digests(self) -> dict:
        """RAPTOR 式三层：周 → 月 → 年。只结算已经走完的周期，避免反复改写。

        没有模型，所以是**抽取式**：代表条目 + 关键词，不是生成式摘要。
        摘要永远可追溯到 sources 里的原文 —— 摘要是指引，不是事实。
        """
        t = datetime.now(timezone.utc)
        out = {"week": 0, "month": 0, "year": 0}

        # level 1: 周
        weeks: dict[str, list] = {}
        for r in self.db.execute(
                "SELECT id,body,captured_at FROM raw WHERE deleted_at IS NULL "
                "ORDER BY captured_at"):
            d = _dt(r["captured_at"])
            if not d or d.isocalendar()[:2] >= t.isocalendar()[:2]:
                continue                          # 本周还没结束，不结算
            key = d.strftime("%G-W%V")
            weeks.setdefault(key, []).append(r)
        for period, rows in weeks.items():
            if self._digest_exists(period, 1):
                continue
            out["week"] += self._write_digest(period, 1, rows, "weekly")

        # level 2: 月（由周摘要聚合）
        months: dict[str, list] = {}
        for d in self.db.execute(
                "SELECT id,period,body,sources,built_at FROM digest "
                "WHERE level=1 AND superseded_at IS NULL"):
            m = self._week_to_month(d["period"])
            if not m:
                continue
            months.setdefault(m, []).append(d)
        for period, ds in months.items():
            if self._digest_exists(period, 2) or self._period_open(period, "month"):
                continue
            rows = []
            src: list[str] = []
            for d in ds:
                rows.append({"id": d["period"], "body": d["body"],
                             "captured_at": d["built_at"], "_digest": True})
                try:
                    src.extend(json.loads(d["sources"] or "[]"))
                except ValueError:
                    pass
            out["month"] += self._write_digest(period, 2, rows, "monthly", sources=src)

        # level 3: 年（由月摘要聚合）
        years: dict[str, list] = {}
        for d in self.db.execute(
                "SELECT id,period,body,sources,built_at FROM digest "
                "WHERE level=2 AND superseded_at IS NULL"):
            years.setdefault(d["period"][:4], []).append(d)
        for period, ds in years.items():
            if self._digest_exists(period, 3) or period >= str(t.year):
                continue
            rows = []
            src = []
            for d in ds:
                rows.append({"id": d["period"], "body": d["body"],
                             "captured_at": d["built_at"], "_digest": True})
                try:
                    src.extend(json.loads(d["sources"] or "[]"))
                except ValueError:
                    pass
            out["year"] += self._write_digest(period, 3, rows, "yearly", sources=src)
        return out
    def _period_open(self, period: str, kind: str) -> bool:
        t = datetime.now(timezone.utc)
        return period == (t.strftime("%Y-%m") if kind == "month" else str(t.year))
    def _digest_exists(self, period: str, level: int) -> bool:
        return self.db.execute(
            "SELECT 1 FROM digest WHERE period=? AND level=? AND superseded_at IS NULL",
            (period, level)).fetchone() is not None
    @staticmethod
    def _week_to_month(period: str) -> str | None:
        """'2026-W47' → '2026-11'。周号不能直接截字符串当月用。"""
        try:
            y, w = period.split("-W")
            return datetime.fromisocalendar(int(y), int(w), 1).strftime("%Y-%m")
        except (ValueError, TypeError):
            return None
    @staticmethod
    def _keywords(texts: list[str], n: int = 8) -> list[str]:
        """抽取式关键词 —— 没有分词器，就用「跨条目 document frequency」当权重。

        bigram 会切出"的原""于排"这种跨词边界的东西，所以两端是停用字的一律丢。
        结果不完美，但它诚实：这是索引，不是理解。
        """
        from collections import Counter
        stop = embed_mod.stop_chars()
        df: Counter = Counter()
        tf: Counter = Counter()
        for text in texts:
            seen = set()
            for seg in SEG.findall(text or ""):
                if CJK.match(seg):
                    for i in range(len(seg) - 1):
                        if seg[i] in stop or seg[i + 1] in stop:
                            continue
                        t = seg[i:i + 2]
                        tf[t] += 1
                        seen.add(t)
                    for ch in seg:
                        if ch not in stop:
                            tf[ch] += 1
                            seen.add(ch)
                else:
                    w = seg.lower()
                    if w not in embed_mod._STOP_WORD:
                        tf[w] += 1
                        seen.add(w)
            for t in seen:
                df[t] += 1

        def score(t: str) -> float:
            return (df[t] * 2 + tf[t] * 0.3) * (1.0 if len(t) > 1 else 0.55)

        ranked = sorted(tf, key=lambda t: (-score(t), t))
        multi = [t for t in ranked if len(t) > 1][:n]
        if len(multi) >= 3:
            return multi
        # 单字只在词不够用时补位 —— 中文单字几乎没有检索价值
        return ranked[:n]
    @staticmethod
    def _first_content(body: str) -> str:
        """取摘要体里第一行真正的内容（跳过 # 标题和关键词行）。"""
        for line in (body or "").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and not s.startswith("关键词"):
                return s.lstrip("- ")[:110]
        return (body or "").strip().splitlines()[0][:110] if body else ""
    def _write_digest(self, period: str, level: int, rows: list, kind: str,
                      sources: list[str] | None = None) -> int:
        if not rows:
            return 0
        rows = [r if isinstance(r, dict) else dict(r) for r in rows]
        # 代表条目：有判断的优先，其次热度，其次长度（太短的没有信息量）
        scored = []
        for r in rows:
            if r.get("_digest"):
                scored.append((1.0, r))
                continue
            h = self.db.execute("SELECT score FROM heat WHERE raw_id=?", (r["id"],)).fetchone()
            j = self.db.execute(
                "SELECT count(*) c FROM judge WHERE raw_id=? AND valid_until IS NULL",
                (r["id"],)).fetchone()["c"]
            scored.append(((h["score"] if h else 0.5) + 0.5 * min(j, 2), r))
        scored.sort(key=lambda x: -x[0])
        top = [r for _, r in scored[:6]]

        kw_texts = [r["body"] for r in rows if not r.get("_digest")]
        if not kw_texts and sources:
            # 月/年摘要的关键词要从原文来 —— 拿子摘要再抽一次只会抽到 id 和标题
            ph = ",".join("?" * min(len(sources), 200))
            kw_texts = [r["body"] for r in self.db.execute(
                f"SELECT body FROM raw WHERE id IN ({ph})", tuple(sources[:200]))]
        kw = self._keywords(kw_texts, n=8)

        if sources is None:
            sources = [r["id"] for r in rows if not r.get("_digest")]
        lines = [f"# {period}", "关键词：" + "、".join(kw)]
        for r in top:
            head = "（摘要）" if r.get("_digest") else ""
            lines.append(f"- {head}[{r['id']}] {self._first_content(r['body'])}")
        body = "\n".join(lines)

        old = self.db.execute(
            "SELECT id FROM digest WHERE period=? AND level=? AND superseded_at IS NULL",
            (period, level)).fetchone()
        if old:
            self.db.execute("UPDATE digest SET superseded_at=? WHERE id=?", (now(), old["id"]))
            self.db.execute("DELETE FROM idx_digest_fts WHERE rowid=?", (old["id"],))

        # reps = 摘要正文里列出来的那几条。检索注入只放这几条 ——
        # 一个月的 300 条全灌进候选集，等于把 top-k 变成"那个月发生了什么"。
        reps = [r["id"] for r in top if not r.get("_digest")]
        vec = None
        try:
            vec = embed_mod.pack(self._embed(body))
        except Exception:
            vec = None            # 摘要是派生层，向量失败不该阻塞巩固
        cur = self.db.execute(
            "INSERT INTO digest(period,level,kind,body,sources,reps,vec,built_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (period, level, kind, body,
             json.dumps(sources[:200], ensure_ascii=False),
             json.dumps(reps, ensure_ascii=False), vec, now()))
        did = cur.lastrowid
        if ts := tsv(body):
            self.db.execute("INSERT INTO idx_digest_fts(rowid, tsv) VALUES(?,?)", (did, ts))
        self.kv_set("digest.indexed", "1")
        return 1

    def _reindex_digests(self) -> int:
        """摘要层的索引可丢弃重建。换 embedder、改 schema 之后都要跑。"""
        rows = self.db.execute(
            "SELECT id, body FROM digest WHERE superseded_at IS NULL").fetchall()
        self.db.execute("DELETE FROM idx_digest_fts")
        n = 0
        for r in rows:
            vec = None
            try:
                vec = embed_mod.pack(self._embed(r["body"]))
            except Exception:
                vec = None
            self.db.execute("UPDATE digest SET vec=? WHERE id=?", (vec, r["id"]))
            if ts := tsv(r["body"]):
                self.db.execute("INSERT INTO idx_digest_fts(rowid, tsv) VALUES(?,?)",
                                (r["id"], ts))
            n += 1
        self.kv_set("digest.indexed", "1")
        return n
    def digests(self, level: int | None = None, limit: int = 20) -> list[dict]:
        sql = "SELECT * FROM digest WHERE superseded_at IS NULL"
        args: list = []
        if level:
            sql += " AND level=?"
            args.append(level)
        sql += " ORDER BY period DESC LIMIT ?"
        args.append(limit)
        out = []
        for r in self.db.execute(sql, args):
            d = dict(r)
            try:
                d["sources"] = json.loads(d["sources"] or "[]")
            except ValueError:
                d["sources"] = []
            out.append(d)
        return out

    # ================================================================
    #  遗忘 —— 主动、可审计、不物理删除
    # ================================================================
    def resurface(self, n: int = 3, *, min_age_days: int = 30,
                  cooldown_days: int = 7) -> list[dict]:
        """挑几条"该被想起"的 —— FSRS/DSR 版。

        之前是"最久没被想起的优先"（固定梯子，没有逐条记忆模型）。
        现在按每条记忆自己的稳定性算可提取性
            r = 0.5 ^ (age / stability)
        （DSR 三变量之一，Open Spaced Repetition / FSRS；stability v12 列）：
          · 只浮 r ≤ 0.9 的——还很新鲜的吵人是打扰，不是提醒；
          · r 升序——最接近遗忘的先浮（FSRS 第三定律：快忘时浮现收益最大）。

        稳定性演化：浮出后**真的被再想起过**（last_access 晚于 last_resurfaced）
        → ×1.5（间隔拉长）；只是被推了、没有下文 → ×1.15。上限 10 年。
        """
        t = datetime.now(timezone.utc)
        cool = (t - timedelta(days=cooldown_days)).isoformat(timespec="seconds")
        old = (t - timedelta(days=min_age_days)).isoformat(timespec="seconds")
        rows = self.db.execute(
            "SELECT r.id,r.body,r.captured_at,h.score,h.last_resurfaced,"
            "       h.last_access,h.access_count,h.stability "
            "FROM raw r JOIN heat h ON h.raw_id=r.id "
            "WHERE r.deleted_at IS NULL AND h.archived_at IS NULL "
            "  AND h.access_count>0 "
            "  AND coalesce(r.occurred_at, r.captured_at)<=? "
            "  AND (h.last_resurfaced IS NULL OR h.last_resurfaced<?) ",
            (old, cool)).fetchall()
        day = t.strftime("%Y-%m-%d")

        def _r(r):
            base = r["last_access"] or r["captured_at"]
            age_d = max(0.0, (t - _dt(base)).days)
            return 0.5 ** (age_d / max(1.0, r["stability"] or 30.0))

        cand = [r for r in rows if _r(r) <= 0.9]

        def key(r):
            tie = int(hashlib.sha1((r["id"] + day).encode()).hexdigest()[:8], 16)
            return (_r(r), -tie)

        picked = sorted(cand, key=key)[:n]
        out = []
        for r in picked:
            accessed_since = (
                (r["last_resurfaced"] is None and r["last_access"] is not None)
                or (r["last_resurfaced"] is not None and r["last_access"] is not None
                    and r["last_access"] > r["last_resurfaced"]))
            new_stab = min(3650.0, round((r["stability"] or 30.0)
                                         * (1.5 if accessed_since else 1.15), 2))
            self.db.execute(
                "UPDATE heat SET last_resurfaced=?, last_decay_at=?, "
                "resurface_count=resurface_count+1, score=MIN(1.0,score+0.05), "
                "stability=? WHERE raw_id=?",
                (now(), now(), new_stab, r["id"]))
            out.append({"id": r["id"], "body": r["body"],
                        "captured_at": r["captured_at"],
                        "heat": round(r["score"], 3),
                        "retrievability": round(_r(r), 3),
                        "stability": new_stab,
                        "last_resurfaced": r["last_resurfaced"]})
        if out:
            self._journal("resurface", "heat", None,
                          after={"ids": [x["id"] for x in out]})
        return out

    # ================================================================
    #  巩固路径 —— 夜里的活
    # ================================================================


# ================================================================
#  夜间重组 —— 讲述层漂移，存储层不动
# ================================================================

def _retell_gist(body: str, n: int = 3, max_len: int = 10) -> str:
    """抽取前 n 个实词短语，去掉时间/数字细节（存储层原文一字不动）。

    没有词典分词，就用"停用字切块"：停用字是天然边界，切出来的连续汉字块
    就是短语（账户损失 / 杠杆开得太满）；丢掉整体是虚词/泛词的块。
    仍是抽取式，不改写任何一个字。
    """
    from .util import CJK, SEG
    s = body or ""
    # 去掉日期、时刻、金额/数量——"讲述"要的是情节，不是账目
    s = re.sub(r"\d{4}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,2}\s*日?", "", s)
    s = re.sub(r"\d{1,2}\s*[:：]\s*\d{2}", "", s)
    s = re.sub(r"\d+(?:[.,]\d+)?\s*(?:万|亿|元|块|美元|点|%|手|股|倍)?", "", s)

    chunks: list[str] = []
    for seg in SEG.findall(s):
        if not CJK.match(seg):
            w = seg.lower()
            if len(w) >= 2 and lex.is_content(w) and w not in lex.WEAK_TERMS:
                chunks.append(w)
            continue
        buf: list[str] = []
        for ch in seg:                     # 停用字 = 短语边界
            if ch in lex.STOP_CHARS:
                if buf:
                    chunks.append("".join(buf))
                    buf = []
            else:
                buf.append(ch)
        if buf:
            chunks.append("".join(buf))

    out = []
    for p in chunks:
        p = p.strip()
        if len(p) < 2 or p.isdigit():
            continue
        if p in lex.STOP_TERMS or p in lex.WEAK_TERMS:
            continue
        out.append(p[:max_len])
        if len(out) >= n:
            break
    return "、".join(out) if out else re.sub(r"\s+", "", s)[:40]


def night_reorganize(k, top_n: int = 5) -> dict:
    """夜间重组：重放 + 情绪脱钩 + 对少量低热度负性记忆做"讲述层改写"。

    1) emotion_loop.decouple(k) + k.replay(days=1)
    2) 选 top_n 条低热度负性记忆（source='self'，40..200 字，评价=loss/threat）
    3) 每条生成"（回想）…"的 gist，encode 成新 self 记忆；
       journal("retell","raw",原id, after={"gist":..., "original":原id})
       —— 原 raw 一字不动（存储保留，只改讲述）
    4) 返回 {"decoupled":..., "retold":N}

    全部 try/except：任何一步失败都不影响其它记忆，返回可诊断的错误。
    """
    try:
        dec = None
        try:
            from .emotion_loop import decouple
            dec = decouple(k)
        except Exception as e:                 # 脱钩失败不阻塞重放/改写
            dec = {"error": str(e)}

        try:
            replayed = k.replay(days=1)
        except Exception as e:
            replayed = {"error": str(e)}

        retold = 0
        try:
            rows = k.db.execute(
                "SELECT r.id AS id, r.body AS body, "
                "       coalesce(h.score, 0.5) AS score "
                "FROM raw r LEFT JOIN heat h ON h.raw_id=r.id "
                "WHERE r.deleted_at IS NULL AND r.source='self' "
                "  AND length(r.body) BETWEEN 40 AND 200 "
                "ORDER BY coalesce(h.score, 0.5) ASC, r.captured_at ASC LIMIT ?",
                (max(200, top_n * 20),)).fetchall()
            # 2026-12-17 空器官：不再按文本词表筛 loss/threat——
            # 改写候选 = 热度最低（coalesce(score,.5) ASC）的前 top_n 条
            picked = list(rows[:max(1, top_n)])

            for r in picked:
                gist = "（回想）" + _retell_gist(r["body"])
                # 同一晚重复跑 / 之前已改写过：不重复计数（存储派生物幂等）
                exists = k.db.execute(
                    "SELECT 1 FROM raw WHERE body=? AND deleted_at IS NULL",
                    (gist,)).fetchone()
                if exists:
                    continue
                if not k.encode(gist, source="self", gate=False, voice="quoted"):
                    continue
                k._journal("retell", "raw", r["id"],
                           after={"gist": gist[:60], "original": r["id"]})
                retold += 1
        except Exception as e:
            return {"decoupled": dec, "replayed": replayed,
                    "retold": retold, "error": str(e)}

        # B1（2026-11-28）：语言层夜间巩固——重挖构式 + 同骨架合并 + 计数对账。
        # 依据：Rasch & Born 2013（睡眠中重放与巩固发生在离线期）；
        # McClelland 1995 互补学习系统（慢系统离线整合，不占在线路径）。
        # 2026-11-29 转正（原 lang.consolidate 开关已删，线上=1）：
        # 夜班构式挖掘/晋升无条件生效。
        lang_stats = None
        try:
            from . import lang as _lang

            def _counts():
                try:
                    cxn = int(k.db.execute(
                        "SELECT count(*) FROM schema_node WHERE scope_key "
                        "LIKE 'cxn:%'").fetchone()[0])
                except Exception:
                    cxn = 0
                try:
                    links = int(k.db.execute(
                        "SELECT count(*) FROM causal_edge").fetchone()[0])
                except Exception:
                    links = 0
                try:
                    lessons = len(json.loads(k.kv_get("lang.lessons") or "[]") or [])
                except (ValueError, TypeError):
                    lessons = 0
                return {"cxn": cxn, "links": links, "lessons": lessons}

            before = _counts()
            mined = _lang.mine(k, limit=300)
            promoted = _lang.promote(k)
            try:
                lessons = _lang.harvest_lessons(k, limit=200)
            except Exception as _le:                     # noqa: BLE001
                lessons = {"error": str(_le)[:80]}
            after = _counts()
            lang_stats = {"before": before, "after": after,
                          "mined": mined, "promoted": promoted,
                          "lessons": lessons}
            k._journal("lang_consolidate", "kv", None,
                           after={"before": before, "after": after,
                                  "promoted": (promoted or {}).get("promoted")
                                  if isinstance(promoted, dict) else None})
        except Exception as _e:                              # noqa: BLE001
            lang_stats = {"error": f"{type(_e).__name__}: {_e}"[:120]}

        return {"decoupled": dec, "retold": retold, "replayed": replayed,
                "lang": lang_stats}
    except Exception as e:
        return {"error": str(e)}
