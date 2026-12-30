"""
minikernel v2 —— 按记忆结构写的笔记内核

核心主张：编辑器是派生物，记忆库才是真相。
一个便宜的快系统负责写入，一个昂贵的慢系统负责整理，
中间靠队列（重放）把两者连起来。

七张表，三种生命周期：
  不可变层 raw / judge / note   —— 只插入（judge 靠追加修订，不 UPDATE）
  可重建层 idx_chunk/idx_edge   —— 随时可丢，丢了能从 raw 全量重算
  可变态层 heat / journal       —— 会变，但不许抹

四条路径分成四个文件（mixin 组合回 MiniKernel，调用方无感）：
  kernel.py        编码 / 索引 / 遗忘 / 审计 / 迁移
  retrieval.py     三路召回 + RRF + 图扩展 + 冷却兜底
  consolidation.py 衰减 / 归档 / 去重 / 建边 / 摘要 / 浮现
  judgement.py     判断、修订链、as_of
  util.py          分词、时间、融合参数
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import os
import sqlite3
import time

from . import embed as embed_mod
from . import integrity as integrity_mod
from .affect import AffectMixin
from .blackbox import BlackboxWriter
from .consolidation import ConsolidationMixin
from .gate import PredictionGate, is_trivial
from .hot_state import _MISS, HotState, is_hot_key
from .judgement import JudgementMixin
from .mind import MindMixin
from .modulators import ModulatorMixin
from .ranker import RankerMixin
from .retrieval import RetrievalMixin
# chunks/_norm_ts/now/sha* 是内核自用；
# tokenize/tsv/fts_query/near_query 额外再导出，给测试和旧调用方用
# （from mk.kernel import tokenize 曾经是公开接口，拆文件不该把它弄断）
from .util import (_norm_ts, chunks, fts_query, near_query, now, sha16, strip_web_noise, tsv,
                   _dt as _parse_dt, parse_time_cue, CONCLUSION_CUES,
                   sha_full, tokenize)

SCHEMA_VERSION = 45     # v45（V2a/§11）：v4_prototype/evidence/scar/reflexive/command + experience 四列

# 可调参数进 kv，不进代码 —— 半衰期是人格，不是常量。
DEFAULTS = {
    "decay.half_life_hours": "720",     # 30 天。v1 写死 168h，配合 bug 变成 2 天
    "decay.floor": "0.02",
    "archive.idle_days": "180",         # 从未被访问且半年没动，才冷归档
    "gate.k": "30",
    "vec.min_sim": "0.30",       # 哈希向量的碰撞噪声上限；换真模型后该降到 0.15
    # 工作记忆：人脑约 4 槽、几十秒到几分钟就散（Cowan 2001）。
    # 这里不必精确，但不能设大 —— 槽一多就退化成"最近看过的列表"。
    "wm.ttl_min": "30",
    "replay.budget": "24",      # 每日重放预算（对）。Mattar & Daw 2018：预算内按 gain×need 排序
    # 置信度分档。不是概率，是可解释信号之和，所以阈值靠实测校准。
    "conf.high": "0.62",
    # 摘要路的语义地板，**独立**于 vec.min_sim：
    # 摘要正文堆满关键词行，会把所有查询的相似度整体抬高 ——
    # 实测 bge 下无关查询也有 0.44，而相关的在 0.50+，分界在 0.46 左右。
    # 哈希后端保持 0.30（12 个月噪声实验的标定值）。
    "digest.min_sim": "0.30",
    # 矛盾检测的相似度门槛。bge 下无关对也有 0.44+，0.40 会误报，
    # 所以随后端标定（哈希 0.40 / bge 0.50）。
    "conflict.min_sim": "0.40",
    # ---- PPR（迭代扩散激活，docs/多跳检索-PPR设计.md；2026-12-11 ppr.on 已转正）----
    # teleport=0.5：HippoRAG 原版。个人记忆是 2 跳联想，贴线索比走远路重要。
    # HippoRAG2 用 0.99 是因为它做长链多跳问答——任务不同，值不同。
    "ppr.teleport": "0.5",
    "ppr.max_iter": "20",        # AWS Neptune demo 的工程值
    "ppr.tol": "0.0001",
    # fan effect 的工程护栏：单条目出边超过这个数，按权重从低到高作废。
    # 高词频条目（"今天""开会"）不 cap 的话会吸走所有激活（tln ADR-0002）。
    "edge.hub_cap": "200",
    # shares_terms 建边门槛（2026-11-23 图生命周期修复）：
    # min_weight 以下不落库——以前先建后剪，每天 renorm 剪掉 99%，只剩 churn。
    # topk 是每个节点的互惠近邻上限（mutual kNN）：1 万条时最坏 200 万条边 → 12 万。
    "edge.min_weight": "0.06",
    "edge.topk": "12",
    "conf.low": "0.45",
}


class MiniKernel(AffectMixin, RetrievalMixin, ConsolidationMixin, JudgementMixin,
                 MindMixin, ModulatorMixin, RankerMixin):
    def __init__(self, path: str | os.PathLike = "memory.db", *, schema: str | None = None,
                 embedder=None, thread_safe: bool = False,
                 async_blackbox: bool = False, hot_write_back: bool = False,
                 hot_max_mb: float | None = None):
        self.path = str(path)
        # thread_safe 只给采集代理用：它在每个请求一个线程里写同一个库，
        # 自己用锁把写入串行化了。其余调用方保持默认（同线程检查），
        # 因为跨线程共用一条连接是真会出问题的，不该成为默认行为。
        self.db = sqlite3.connect(self.path, timeout=15.0, isolation_level=None,
                                  check_same_thread=not thread_safe)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA busy_timeout=15000")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        # mmap 让 FTS 页走内存映射——大库冷查询的主要成本是 read() 系统调用
        # （10 万条库实测冷查 613ms 里大半是它）；默认 256MB（可用 MK_MMAP_MB 配置），
        # 避免小内存服务器过度映射；内存库跳过。
        if self.path != ":memory:":
            try:
                mmap_mb = int(os.environ.get("MK_MMAP_MB", "256"))
                if mmap_mb < 0:
                    mmap_mb = 256
            except (TypeError, ValueError):
                mmap_mb = 256
            self.db.execute(f"PRAGMA mmap_size={mmap_mb * 1024 * 1024}")

        # 审计采样（2026-11-27）：有些器官按「每拍」记账，默认假设一拍 60 秒。
        # 他的节奏改成由判断定（0.4–8 秒）以后，这些高频 op 会把账本放大
        # 一百多倍（实测 858 行/分钟）。这里按 op 配置采样率，默认全 1
        # （不采样，行为逐位不变），由常驻进程显式打开。
        self._sample_cfg: dict[str, int] = {}
        self._sample_n: dict[str, int] = {}
        self._hot = HotState(
            max_mb=hot_max_mb,
            write_back=bool(hot_write_back and self.path != ":memory:"),
        )
        self._data_ver = None
        self._blackbox: BlackboxWriter | None = None

        # 占位：真正的后端由 _resolve_embedder 按 kv 决定。
        # **不再调 embed.get_default()** —— 它会加载语义模型（约 0.3s），
        # 而多数命令最终用的是哈希后端，那次加载纯属浪费；
        # 实测一次 CLI 命令的内核打开从 5ms 涨到 0.59s，全是它。
        self._embed = embedder
        self._migrate_legacy()                      # 先补列，再建索引，顺序不能反
        sql = schema or (Path(__file__).with_name("schema.sql")).read_text(encoding="utf-8")
        self.db.executescript(sql)

        self._gate = PredictionGate()
        self._last_gate = None
        self._skipped = 0
        self._touched = 0
        self._rebuilt = False
        self._write_seq = 0          # 本连接写了几次索引 → 向量矩阵缓存失效
        self._last_meta = {}         # 最近一次 recall 的元信息（置信度/前瞻提醒）
        self._vec_cache = None
        self._kv_init()
        self._resolve_embedder(explicit=embedder is not None)
        self._check_embedder()
        if async_blackbox and self.path != ":memory:":
            self._blackbox = BlackboxWriter(self.path)

    # -------------------------------------------------- 迁移
    def _table_exists(self, name: str) -> bool:
        return self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone() is not None
    def _columns(self, table: str) -> set[str]:
        try:
            return {r["name"] for r in self.db.execute(f"PRAGMA table_info({table})")}
        except sqlite3.OperationalError:
            return set()
    def _migrate_legacy(self):
        # intent 目标栈列（自主性 v2，2026-11-25）：老库补列，失败仅降级
        # 无层级——不阻塞任何老路径。
        try:
            icols = {r[1] for r in self.db.execute("PRAGMA table_info(intent)")}
            if icols:
                for col, ddl in (("parent", "INTEGER"), ("level", "INTEGER DEFAULT 0"),
                                 ("kind", "TEXT DEFAULT 'check'"), ("falsifier", "TEXT")):
                    if col not in icols:
                        self.db.execute(f"ALTER TABLE intent ADD COLUMN {col} {ddl}")
        except sqlite3.OperationalError:
            pass
        # task_queue 租约列（v2.8）
        try:
            cols = {r[1] for r in self.db.execute("PRAGMA table_info(task_queue)")}
            for col in ("worker_id", "ownership_token", "lease_until"):
                if col not in cols and cols:
                    self.db.execute(f"ALTER TABLE task_queue ADD COLUMN {col} TEXT")
        except sqlite3.OperationalError:
            pass
        # heat 逐条稳定性（A4 遗忘曲线）：老库补列，失败仅降级为全局半衰期。
        # 不挂在 `v < 12` 分支里 —— 那个分支对 schema_version 已经很高的库不再执行，
        # 而"版本号对、列却缺"的半成品库照样得能打开（同 intent/task_queue 的写法）。
        try:
            hcols = {r[1] for r in self.db.execute("PRAGMA table_info(heat)")}
            if hcols and "stability" not in hcols:
                self.db.execute(
                    "ALTER TABLE heat ADD COLUMN stability REAL NOT NULL DEFAULT 30.0")
        except sqlite3.OperationalError:
            pass
        # shadow_prediction 的 W 列（任务书 M7 / §16.2）：老库补列，失败仅降级。
        try:
            scols = {r[1] for r in self.db.execute("PRAGMA table_info(shadow_prediction)")}
            if scols:
                for col, ddl in (("source", "TEXT DEFAULT 'rule'"),
                                 ("latency_ms", "INTEGER"),
                                 ("prev_slots", "TEXT"), ("pred_slots", "TEXT"),
                                 ("next_slots", "TEXT"), ("action", "TEXT"),
                                 ("sem", "TEXT"), ("world", "TEXT")):
                    if col not in scols:
                        self.db.execute(
                            f"ALTER TABLE shadow_prediction ADD COLUMN {col} {ddl}")
        except sqlite3.OperationalError:
            pass
        # v44 补列自愈（experience / wm_transition / task）：先于版本早退与
        # schema.sql 索引创建执行，确保老库或半成品库补全缺失列。
        for tbl, specs in (
            ("experience", (("situation_key", "TEXT DEFAULT ''"),
                            ("reward_signal", "REAL"))),
            ("wm_transition", (("sim_key", "TEXT NOT NULL DEFAULT ''"),
                               ("signal_sum", "REAL NOT NULL DEFAULT 0"),
                               ("signal_n", "INTEGER NOT NULL DEFAULT 0"))),
            ("task", (("detail", "TEXT"),
                      ("question", "TEXT"))),
        ):
            try:
                cols = self._columns(tbl)
                if cols:
                    for col, ddl in specs:
                        if col not in cols:
                            self.db.execute(
                                f"ALTER TABLE {tbl} ADD COLUMN {col} {ddl}")
            except sqlite3.OperationalError:
                pass
        """v1 → v2。只动"可重建层"和"可变态层的列"，raw 一个字节都不碰。

        这是约束 2 的自我验证：索引层可以直接 DROP 掉重建，
        因为它的全部信息都在 raw 里。"""
        if not (self._table_exists("kv") and self._table_exists("raw")):
            # 全新库交给 schema.sql；半成品库（只有 kv、没有 raw）也必须能自愈 ——
            # 否则一次 `mk embed --use` 就能做出一个永远打不开的文件。
            return
        try:
            v = int(self.db.execute("SELECT v FROM kv WHERE k='schema_version'").fetchone()[0])
            _is_aged = True    # 有版本号 = 老库，迁移前值得快照
        except (sqlite3.OperationalError, TypeError, IndexError):
            v = 1
            _is_aged = self._table_exists("kv")   # 半成品库（有 kv 无版本号）也算
        if v >= SCHEMA_VERSION:
            return

        # E3（2026-11-29）：迁移前自动快照 —— 不再靠手工 `cp memory.db .bak-*`。
        # 只在"确实是老库在迁移"时做；全新库（无 kv 表）建表不算迁移，不快照。
        # 库旁最多留 3 份，旧的自动清。
        # 这是**逃生舱**不是备份方案：sqlite WAL 模式下 -wal/-shm 不在快照里，
        # 跨迁移恢复可能丢最近几笔写。真正的备份仍交给外部（monitor.sh / cron）。
        # ponytail: 快照目录写死在库旁、保留 3 份，不做配置——配置项没有第二个用户。
        if _is_aged and self.path != ":memory:":
            try:
                _dir = os.path.dirname(self.path) or "."
                _base = os.path.basename(self.path)
                _old = sorted(f for f in os.listdir(_dir)
                              if f.startswith(_base + ".snap-"))
                while len(_old) >= 3:
                    os.unlink(os.path.join(_dir, _old.pop(0)))
                _stamp = time.strftime("%Y%m%d-%H%M%S")
                _snap = f"{self.path}.snap-{_stamp}-v{v}"
                self.backup(_snap)
                self._journal("schema_snapshot", "kv", None,
                              after={"file": os.path.basename(_snap), "from_version": v})
            except Exception:
                pass  # 快照失败不阻塞迁移：列级自愈都有 try 保护，最坏情形是回到手工备份

        if v < 2:
            self._migrate_v2()
        if v < 3:
            if "voice" not in self._columns("raw"):
                self.db.execute("ALTER TABLE raw ADD COLUMN voice TEXT NOT NULL DEFAULT 'self'")
        if v < 4:
            # 摘要要能进检索：加向量列与代表条目列。
            # 这两列都是派生物，重建摘要即可再生，不动 raw 一个字节。
            dcols = self._columns("digest")
            if dcols:
                if "reps" not in dcols:
                    self.db.execute(
                        "ALTER TABLE digest ADD COLUMN reps TEXT NOT NULL DEFAULT '[]'")
                if "vec" not in dcols:
                    self.db.execute("ALTER TABLE digest ADD COLUMN vec BLOB")
            # 老摘要没有向量，标脏让它在下次巩固时重算
            self.kv_set("digest.indexed", "0")
        if v < 42:
            # 温层与经历块（E4b，2026-11-28）：温层是 raw 级邻接（10⁷ 对 ≈ 一行/对），
            # 经历块是 VSA 超向量（≤10 条一个，240B 量级）。都可从热层/raw 重建。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS assoc_warm (
                  a  TEXT NOT NULL,
                  b  TEXT NOT NULL,
                  w  INTEGER NOT NULL DEFAULT 1,
                  at TEXT NOT NULL,
                  PRIMARY KEY(a,b))""")
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS assoc_episode (
                  ep_id   INTEGER PRIMARY KEY AUTOINCREMENT,
                  members TEXT NOT NULL,
                  hv      BLOB NOT NULL,
                  at      TEXT NOT NULL)""")
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS assoc_ep_member (
                  raw_id TEXT PRIMARY KEY,
                  ep_id  INTEGER NOT NULL)""")
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS ix_assoc_warm_b ON assoc_warm(b)")
        if v < 43:
            # M0（2026-12-01）：经历账本进 schema。新库由 schema.sql 建；
            # 老库在这里补表/补列（含 next_state）。账本是**只追加**的行为
            # 事实层，不是索引——迁移只建结构，不改写任何一行历史。
            try:
                from . import experience as _exp
                _exp._ensure(self)
            except Exception:
                pass
        if v < 41:
            # 联想层（规模演进 E1，2026-11-28）：W 是快权重的 checkpoint（不是可重建
            # 层——依赖写入顺序与门控历史），单独一张表，不塞 kv.v；assoc_code 是
            # cleanup 表（确定性码，可由 idx_chunk 向量重算）。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS assoc_code (
                  raw_id TEXT PRIMARY KEY,
                  bits   BLOB NOT NULL,
                  gate   REAL NOT NULL DEFAULT 1.0,
                  at     TEXT NOT NULL)""")
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS assoc_w (
                  id     INTEGER PRIMARY KEY CHECK(id=1),
                  w      BLOB NOT NULL,
                  writes INTEGER NOT NULL DEFAULT 0,
                  scaled INTEGER NOT NULL DEFAULT 0,
                  at     TEXT NOT NULL)""")
        if v < 40:
            # journal 归档锚点（D4，2026-11-28）：冷段搬进 journal_arc_*，
            # 这里记 Merkle 锚点（段首 prev / 段尾 hash / 行数），链不断。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS chain_anchor (
                  id TEXT PRIMARY KEY,
                  table_name TEXT NOT NULL,
                  first_id INTEGER NOT NULL,
                  last_id INTEGER NOT NULL,
                  n INTEGER NOT NULL,
                  head_prev_hash TEXT,
                  tail_hash TEXT,
                  at TEXT NOT NULL)""")
        if v < 39:
            # 经验三元组（A1，2026-11-28）：词 ↔ 动作 ↔ 结果（可重建层）。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS word_act_result (
                  term TEXT NOT NULL,
                  affordance TEXT NOT NULL,
                  world TEXT NOT NULL DEFAULT 'trading',
                  reward_sum REAL NOT NULL DEFAULT 0.0,
                  n INTEGER NOT NULL DEFAULT 0,
                  updated_at TEXT NOT NULL,
                  PRIMARY KEY(term, affordance, world))""")
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS ix_war_term ON word_act_result(term)")
        if v < 38:
            # 因果边（A2，2026-11-28）：相邻句对的显式因果/转折关系。
            # 可重建层——删表不丢原文；只由 cause_pairs.mine_book 写入。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS causal_edge (
                  id TEXT PRIMARY KEY,
                  src_id TEXT NOT NULL,
                  dst_id TEXT NOT NULL,
                  marker TEXT NOT NULL,
                  kind TEXT NOT NULL DEFAULT 'cause',
                  confidence REAL NOT NULL DEFAULT 0.8,
                  at TEXT NOT NULL,
                  UNIQUE(src_id, dst_id, marker))""")
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS ix_cedge_src ON causal_edge(src_id)")
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS ix_cedge_dst ON causal_edge(dst_id)")
        if v < 37:
            # 概念层（方案 9.2）：三张**可重建层**表——全部能从 raw 重新归纳，
            # 删掉它们不丢任何原文；反过来（删记忆）概念必须跟着消散（验收）。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS concept (
                  id TEXT PRIMARY KEY,
                  world_id TEXT NOT NULL DEFAULT 'trading',
                  key TEXT NOT NULL,
                  gloss TEXT,
                  support_n INTEGER NOT NULL DEFAULT 0,
                  counter_n INTEGER NOT NULL DEFAULT 0,
                  confidence REAL NOT NULL DEFAULT 0.0,
                  affect REAL,
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL,
                  UNIQUE(world_id, key))""")
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS ix_concept_key ON concept(world_id, key)")
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS concept_member (
                  concept_id TEXT NOT NULL,
                  raw_id TEXT NOT NULL,
                  w REAL NOT NULL DEFAULT 1.0,
                  role TEXT NOT NULL DEFAULT 'member',
                  at TEXT NOT NULL,
                  PRIMARY KEY (concept_id, raw_id))""")
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS ix_cm_raw ON concept_member(raw_id)")
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS concept_rel (
                  id TEXT PRIMARY KEY,
                  world_id TEXT NOT NULL DEFAULT 'trading',
                  a_id TEXT NOT NULL,
                  b_id TEXT NOT NULL,
                  pred TEXT NOT NULL DEFAULT 'co',
                  n INTEGER NOT NULL DEFAULT 0,
                  placebo INTEGER NOT NULL DEFAULT 0,
                  confidence REAL NOT NULL DEFAULT 0.0,
                  at TEXT NOT NULL,
                  UNIQUE(a_id, b_id, pred))""")
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS ix_crel_a ON concept_rel(a_id)")
            # 图式按世界分区（换世界不串；历史行标 legacy）
            scols = self._columns("schema_node")
            if scols and "world_id" not in scols:
                self.db.execute(
                    "ALTER TABLE schema_node ADD COLUMN world_id TEXT NOT NULL "
                    "DEFAULT 'legacy'")
        if v < 36:
            # Engram 分配（Neuron 2024 的工程版）：记忆的"落点"由写入时的
            # 状态决定，不只由内容决定。raw 加一列 state_hash（内容×状态），
            # 另一张 engram_state 表按 (raw_id, state_hash) 累积——同一内容
            # 在不同心情下写入会落不同分组，而 id/幂等性一个字节不变。
            rcols = self._columns("raw")
            if rcols and "state_hash" not in rcols:
                self.db.execute("ALTER TABLE raw ADD COLUMN state_hash TEXT")
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS engram_state ("
                "  raw_id     TEXT NOT NULL,"
                "  state_hash TEXT NOT NULL,"
                "  valence    REAL,"
                "  arousal    REAL,"
                "  at         TEXT NOT NULL,"
                "  PRIMARY KEY(raw_id, state_hash))")
        if v < 35:
            # 承诺（阶段38）：身份性的"我答应了"。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS promise (
                  id         TEXT PRIMARY KEY,
                  what       TEXT NOT NULL,
                  to_who     TEXT NOT NULL DEFAULT 'self',
                  due_at     TEXT,
                  made_at    TEXT NOT NULL,
                  source     TEXT,
                  status     TEXT NOT NULL DEFAULT 'open',
                  done_at    TEXT,
                  dropped_reason TEXT,
                  reminded_at TEXT
                )""")
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS ix_promise_open ON promise(status)")
        if v < 34:
            # 自传体章节（阶段37）：可重建层，幂等建表。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS self_chapter (
                  idx      INTEGER PRIMARY KEY,
                  start_at TEXT NOT NULL,
                  end_at   TEXT NOT NULL,
                  days     REAL NOT NULL,
                  n        INTEGER NOT NULL,
                  topics   TEXT NOT NULL,
                  v_start  REAL,
                  v_end    REAL,
                  rules    INTEGER NOT NULL DEFAULT 0,
                  hit      INTEGER NOT NULL DEFAULT 0,
                  settled  INTEGER NOT NULL DEFAULT 0,
                  basis    TEXT NOT NULL DEFAULT '[]',
                  summary  TEXT NOT NULL,
                  built_at TEXT NOT NULL
                )""")
        if v < 33:
            # BPE 合并规则（阶段36）：可重建层，幂等建表。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS bpe_merge (
                  rank INTEGER PRIMARY KEY,
                  a    TEXT NOT NULL,
                  b    TEXT NOT NULL
                )""")
        if v < 32:
            # n-gram 计数（阶段33）：可重建层，幂等建表。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS ngram (
                  ord        INTEGER NOT NULL,
                  ctx        TEXT NOT NULL,
                  tok        TEXT NOT NULL,
                  n          INTEGER NOT NULL DEFAULT 0,
                  updated_at TEXT,
                  PRIMARY KEY (ord, ctx, tok)
                )""")
        if v < 31:
            # 结构原语（阶段32）：跨图式复用的有序片段。可重建层，幂等建表。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS primitive (
                  key        TEXT PRIMARY KEY,
                  tokens     TEXT NOT NULL,
                  df         INTEGER NOT NULL,
                  scopes     TEXT NOT NULL,
                  support    INTEGER NOT NULL,
                  updated_at TEXT
                )""")
        if v < 30:
            # 因果检验（阶段31）：观察性行动-结果列联表 + 安慰剂反证。
            # 可重建层（全部信息来自 raw），幂等建表。
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS cause_test (
                  id          TEXT PRIMARY KEY,
                  act         TEXT NOT NULL,
                  outcome     TEXT NOT NULL,
                  window_h    REAL NOT NULL,
                  n_with      INTEGER NOT NULL,
                  n_with_o    INTEGER NOT NULL,
                  n_without   INTEGER NOT NULL,
                  n_without_o INTEGER NOT NULL,
                  p_with      REAL NOT NULL,
                  p_without   REAL NOT NULL,
                  ate         REAL NOT NULL,
                  lift        REAL NOT NULL,
                  placebo_ate REAL NOT NULL,
                  verdict     TEXT NOT NULL,
                  basis       TEXT NOT NULL DEFAULT '[]',
                  created_at  TEXT NOT NULL,
                  UNIQUE(act, outcome, window_h)
                )""")
        if v < 29:
            # 按状态漂移归因：prediction 记录预测时所处的状态。只加不改。
            pcols = self._columns("prediction")
            if pcols and "from_state" not in pcols:
                self.db.execute(
                    "ALTER TABLE prediction ADD COLUMN from_state TEXT NOT NULL DEFAULT ''")
        if v < 28:
            # 图式嵌套：schema_node 加父指针列。只加不改。
            scols = self._columns("schema_node")
            if scols and "parent_id" not in scols:
                self.db.execute("ALTER TABLE schema_node ADD COLUMN parent_id TEXT")
        if v < 27:
            # 影子 v2：状态转移计数表。新表幂等建，无列迁移。
            pass
        if v < 26:
            # L3：策略臂与运行账本。新表幂等建，无列迁移。
            pass
        if v < 25:
            # L2：边加"意外度"，重放优先级读它。只加不改。
            ecols = self._columns("idx_edge")
            if ecols and "surprise" not in ecols:
                self.db.execute(
                    "ALTER TABLE idx_edge ADD COLUMN surprise REAL NOT NULL DEFAULT 0")
        if v < 24:
            # 学习 L0.5：边加"可信度"一列 + 影子预测表。只加不改。
            ecols = self._columns("idx_edge")
            if ecols and "trust" not in ecols:
                self.db.execute(
                    "ALTER TABLE idx_edge ADD COLUMN trust REAL NOT NULL DEFAULT 1.0")
        if v < 23:
            # 议程去重：idle_run 加一列"这次想的是哪一件"，只加不改。
            icols = self._columns("idle_run")
            if icols and "target" not in icols:
                self.db.execute("ALTER TABLE idle_run ADD COLUMN target TEXT")
        if v < 22:
            # G3 情绪脱钩：只在 heat 上加一列，raw 一个字节不动。
            hcols = self._columns("heat")
            if hcols and "detach" not in hcols:
                self.db.execute(
                    "ALTER TABLE heat ADD COLUMN detach REAL NOT NULL DEFAULT 0")
        if v < 12:
            # HippoRAG 2 的 query-to-edge + FSRS 的 DSR：各加一列，只加不改。
            ecols = self._columns("idx_edge")
            if ecols and "terms" not in ecols:
                self.db.execute(
                    "ALTER TABLE idx_edge ADD COLUMN terms TEXT NOT NULL DEFAULT ''")
            hcols = self._columns("heat")
            if hcols and "stability" not in hcols:
                self.db.execute(
                    "ALTER TABLE heat ADD COLUMN stability REAL NOT NULL DEFAULT 30.0")
        if v < 11:
            rcols11 = self._columns("raw")
            if rcols11 and "arousal" not in rcols11:
                self.db.execute(
                    "ALTER TABLE raw ADD COLUMN arousal REAL NOT NULL DEFAULT 0.0")
        if v < 10:
            # 三环：旧值 public → engraved（篆刻环）；legacy 由用户此后自行标注
            rcols10 = self._columns("raw")
            if rcols10 and "visibility" in rcols10:
                self.db.execute("UPDATE raw SET visibility='engraved' "
                                "WHERE visibility='public'")
        if v < 9:
            rcols = self._columns("raw")
            if rcols and "visibility" not in rcols:
                self.db.execute(
                    "ALTER TABLE raw ADD COLUMN visibility TEXT NOT NULL DEFAULT 'private'")
        if v < 8:
            pass                 # alias_names 由 schema.sql 建表，无需迁移数据
        if v < 7:
            # SWR 序列重放：边要记练习次数。
            # 只加列不改数据——存量边的 replay_count 从 0 开始，
            # 它们还没被"练"过，这是事实不是缺陷。
            ecols = self._columns("idx_edge")
            if ecols and "replay_count" not in ecols:
                self.db.execute(
                    "ALTER TABLE idx_edge ADD COLUMN replay_count INTEGER NOT NULL DEFAULT 0")
        if v < 5:
            # 审计链：给存量记录补上 prev_hash/hash。
            # 补链以"当前库内容"为基线 —— 也就是说，如果之前有人改过审计记录，
            # 这一步会把它当成新的起点。链只能保证"从建立那一刻之后"没被改过，
            # 这正是为什么还要 `mk chain --anchor` 把根哈希放到库外面。
            jcols = self._columns("journal")
            if jcols:
                if "prev_hash" not in jcols:
                    self.db.execute("ALTER TABLE journal ADD COLUMN prev_hash TEXT")
                if "hash" not in jcols:
                    self.db.execute("ALTER TABLE journal ADD COLUMN hash TEXT")
                self._backfill_chain()
        if v < 45:
            # schema v45（V2a 冻结，§11）：新表幂等建 + experience/param_version 只加列。
            for _ddl in (
                "CREATE TABLE IF NOT EXISTS v4_prototype ("
                " slot_id TEXT PRIMARY KEY, kind TEXT NOT NULL DEFAULT 'ent',"
                " parent_id TEXT DEFAULT '', state TEXT NOT NULL DEFAULT 'ACTIVE',"
                " centroid BLOB, meta TEXT DEFAULT '', scope_scar TEXT DEFAULT '',"
                " born_at TEXT NOT NULL, updated_at TEXT NOT NULL)",
                "CREATE INDEX IF NOT EXISTS ix_v4_prototype_parent"
                " ON v4_prototype(parent_id)",
                "CREATE TABLE IF NOT EXISTS v4_evidence ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT, claim_key TEXT NOT NULL,"
                " provenance TEXT NOT NULL, f REAL NOT NULL DEFAULT 0.0,"
                " c REAL NOT NULL DEFAULT 0.0, stamp TEXT DEFAULT '',"
                " src_ref TEXT DEFAULT '', at TEXT NOT NULL,"
                " w0 REAL NOT NULL DEFAULT 1.0)",
                "CREATE INDEX IF NOT EXISTS ix_v4_evidence_claim"
                " ON v4_evidence(claim_key, at)",
                "CREATE TABLE IF NOT EXISTS v4_scar ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT NOT NULL,"
                " trigger TEXT DEFAULT '', severity REAL NOT NULL DEFAULT 0.0,"
                " epoch_id INTEGER DEFAULT 0, created_at TEXT NOT NULL,"
                " retired_at TEXT)",
                "CREATE TABLE IF NOT EXISTS v4_reflexive ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT, tick INTEGER NOT NULL DEFAULT 0,"
                " kind TEXT NOT NULL, target TEXT DEFAULT '',"
                " payload BLOB, at TEXT NOT NULL)",
                "CREATE TABLE IF NOT EXISTS v4_command ("
                " command_id TEXT PRIMARY KEY, issued_at TEXT NOT NULL,"
                " z_t BLOB, action_sem BLOB, z_hat BLOB, sigma_hat BLOB,"
                " status TEXT NOT NULL DEFAULT 'OPEN', settled_at TEXT,"
                " feedback BLOB)",
                "CREATE INDEX IF NOT EXISTS ix_v4_command_status"
                " ON v4_command(status, issued_at)",
            ):
                self.db.execute(_ddl)
            for _tbl, _specs in (
                ("experience", (("command_id", "TEXT DEFAULT ''"),
                                ("delay_ticks", "INTEGER DEFAULT 0"),
                                ("provenance", "TEXT DEFAULT 'self_exp'"),
                                ("telemetry", "BLOB"))),
                ("param_version", (("anchors", "BLOB"), ("holdout_ci", "BLOB"))),
            ):
                try:
                    _cols = self._columns(_tbl)
                    if _cols:
                        for _c, _d in _specs:
                            if _c not in _cols:
                                self.db.execute(
                                    f"ALTER TABLE {_tbl} ADD COLUMN {_c} {_d}")
                except sqlite3.OperationalError:
                    pass
        # V2b'（2026-12-15）：v45 之后追加的两列，老 v45 库幂等补列（不改版本号）。
        for _tbl, _col, _ddl in (
            ("v4_prototype", "scope_scar", "TEXT DEFAULT ''"),
            ("v4_evidence", "w0", "REAL NOT NULL DEFAULT 1.0"),
        ):
            try:
                _cols = {r[1] for r in self.db.execute(
                    f"PRAGMA table_info({_tbl})")}
                if _cols and _col not in _cols:
                    self.db.execute(f"ALTER TABLE {_tbl} ADD COLUMN {_col} {_ddl}")
            except sqlite3.OperationalError:
                pass
        self.db.execute("INSERT INTO kv(k,v) VALUES('schema_version',?) "
                        "ON CONFLICT(k) DO UPDATE SET v=excluded.v", (str(SCHEMA_VERSION),))

    def _migrate_v2(self):
        heat_cols = self._columns("heat")
        if heat_cols:
            if "last_decay_at" not in heat_cols:
                self.db.execute("ALTER TABLE heat ADD COLUMN last_decay_at TEXT")
            if "resurface_count" not in heat_cols:
                self.db.execute(
                    "ALTER TABLE heat ADD COLUMN resurface_count INTEGER NOT NULL DEFAULT 0")
        digest_cols = self._columns("digest")
        if digest_cols:
            if "level" not in digest_cols:
                self.db.execute("ALTER TABLE digest ADD COLUMN level INTEGER NOT NULL DEFAULT 1")
            if "sources" not in digest_cols:
                self.db.execute("ALTER TABLE digest ADD COLUMN sources TEXT NOT NULL DEFAULT '[]'")

        # 索引层的形状变了（entity 列去掉、vec 要真的写），整层丢掉。
        for t in ("idx_chunk_ai", "idx_chunk_ad", "idx_chunk_au"):
            self.db.execute(f"DROP TRIGGER IF EXISTS {t}")
        for t in ("idx_fts", "idx_chunk", "idx_edge"):
            try:
                self.db.execute(f"DROP TABLE IF EXISTS {t}")
            except sqlite3.OperationalError:
                pass
        self.db.execute("INSERT INTO kv(k,v) VALUES('needs_rebuild','1') "
                        "ON CONFLICT(k) DO UPDATE SET v='1'")
    def _resolve_embedder(self, explicit: bool = False):
        """按 kv 里的 `embed.backend` 决定用哪个向量后端。

        为什么要持久化：embedder 是构造参数，如果不写进库，
        每次 CLI 调用都会退回默认的哈希后端 —— 索引是用 BGE 建的，
        查询却用哈希编码，维度都不一样，检索会静默返回空。

        后端缺失时不静默降级（那会让检索质量无声劣化，而用户以为一切正常），
        直接报错并给出恢复命令。
        """
        if explicit:
            return
        backend = self.kv_get("embed.backend")
        # 全新库（还没建过索引）：跟随模块默认 —— 语义可用就用 bge，
        # 不可用则哈希并给出**会说话的**降级警告。这是 2026-11-20 评估后的决定：
        # "有语义模型却没用上"曾让换说法检索全灭，默认值不该再错一次。
        # 已有库不受影响：保持它建索引时的后端，只提醒不切换。
        if backend is None and self.kv_get("embed.name") is None:
            e = embed_mod.get_default()
            self._embed = e
            is_bge = e.name.startswith("bge")
            self.kv_set("embed.backend", "bge" if is_bge else "hashing")
            # 换后端必须连门槛一起换，否则带着哈希时代的 0.30 去过 bge 的
            # 相似度分布，无关条目会全部挤进来。
            self.kv_set("vec.min_sim", "0.42" if is_bge else "0.30")
            self.kv_set("digest.min_sim", "0.47" if is_bge else "0.30")
            self.kv_set("conflict.min_sim", "0.50" if is_bge else "0.40")
            return
        backend = (backend or "hashing").strip()
        if embed_mod.pure_core_on(self):
            # 纯脑核模式：隔离外部 24M BGE 脚手架，恒走零参数 HashingEmbedder
            self._embed = embed_mod.HashingEmbedder()
            return
        if backend == "hashing":
            # 必须显式设回哈希 —— 构造函数里 self._embed 拿的是 embed.get_default()，
            # 而那个默认值现在可能是语义模型（自动探测）。如果这里直接 return，
            # 一个 kv 里写着 hashing 的库会静默用上 512 维语义向量，
            # 和它自己 1024 维的索引对不上，检索静默返回空。
            self._embed = embed_mod.HashingEmbedder()
            return
        if backend == "bge":
            from . import onnx_embed
            self.kv_set("conflict.min_sim", "0.50")
            ok, why = onnx_embed.avail()
            if not ok:
                raise RuntimeError(
                    f"embed.backend=bge，但语义模型不可用：{why}\n"
                    f"  恢复：mk embed --use hashing（切回哈希后端，索引需重建）")
            # Phase D 适配位：kv embed.model_dir 指向别的模型目录
            # （如 models/bge-m3，用户自行下载）→ 换多语/换维度不用改代码。
            mdir = self.kv_get("embed.model_dir")
            if mdir:
                # 2026-11-28（S5）：指向微调目录但缺 tokenizer 时，**留痕并
                # 回落默认目录**——静默降级到哈希会让语义检索悄悄消失。
                try:
                    _tmp = onnx_embed.BgeOnnxEmbedder(mdir)
                    _tmp._load()
                    e = _tmp
                except Exception as _e:                     # noqa: BLE001
                    try:
                        self._journal("embed_fallback", "kv", None,
                                      after={"dir": str(mdir),
                                             "err": f"{type(_e).__name__}: {_e}"[:120]})
                    except Exception:
                        pass
                    ok2, why2 = onnx_embed.avail()
                    if not ok2:
                        raise RuntimeError(
                            f"embed.model_dir={mdir} 不可用，默认模型也不可用：{why2}")
                    e = onnx_embed.BgeOnnxEmbedder()
            else:
                e = onnx_embed.BgeOnnxEmbedder()
            self._embed = e
            # 刻意**不**调用 embed.set_default()：那是进程级全局状态，
            # 一旦设成 bge，同一个进程里之后打开的"hashing 库"会静默用上 bge ——
            # 维度对不上、门槛也不对。后端由每个 kernel 按自己库里的 kv 决定。
            return
        raise RuntimeError(f"未知的 embed.backend={backend!r}（只支持 hashing / bge）")

    def embed_status(self) -> dict:
        """当前用的后端，以及"是不是退而求其次"。

        为什么需要这个：默认后端是哈希（零依赖），但如果机器上其实装了语义模型
        却没用上，检索会从"能按意思找到"退化成"只能按字面找到" ——
        而这个退化**不报错、不提示、测试还是全绿**。
        功能缺失伪装成功能正常，是最危险的一类问题。

        判据分两种，不能混：
          · 用户**选过** hashing  → 那是决定，不该再唠叨
          · 用户**没选过**         → 那是默认值，值得提醒一次
        """
        from . import embed as _emb_mod, onnx_embed
        pure = _emb_mod.pure_core_on(self)
        ok, why = onnx_embed.avail()
        backend = (self.kv_get("embed.backend") or "hashing").strip()
        chosen = self.kv_get("embed.chosen")
        degraded = (not pure) and backend == "hashing" and ok and not chosen
        hint = ""
        if pure:
            backend = "hashing(pure_core)"
            hint = "纯脑核模式已开启（已隔离 24M bge-small-zh-v1.5 外部语义脚手架）"
        elif degraded:
            hint = ("语义模型可用但未启用（当前只做字面匹配，换个说法就找不到）。"
                    "启用：mk embed --use bge --rebuild")
        elif backend == "hashing" and not ok:
            hint = f"语义模型不可用：{why}"
        return {"backend": backend, "name": getattr(self._embed, "name", "custom"),
                "dim": getattr(self._embed, "dim", 0), "chosen": chosen,
                "pure_core": pure,
                "semantic_available": ok, "why": why,
                "degraded": degraded, "hint": hint}

    def _check_embedder(self):
        """换 embedder 会让老向量维度对不上。不静默：标脏，等 rebuild。"""
        name = getattr(self._embed, "name", "custom")
        dim = str(getattr(self._embed, "dim", 0))
        old_name, old_dim = self.kv_get("embed.name"), self.kv_get("embed.dim")
        if old_name is None:
            self.kv_set("embed.name", name)
            self.kv_set("embed.dim", dim)
        elif (old_name, old_dim) != (name, dim):
            self.kv_set("index.stale", "1")
        if self.kv_get("needs_rebuild") == "1" and self.db.execute(
                "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]:
            self.rebuild_index()
            self._rebuilt = True

    # -------------------------------------------------- 元数据
    def _kv_init(self):
        self.db.execute("INSERT OR IGNORE INTO kv(k,v) VALUES('schema_version',?)",
                        (str(SCHEMA_VERSION),))
        for k, v in DEFAULTS.items():
            self.db.execute("INSERT OR IGNORE INTO kv(k,v) VALUES(?,?)", (k, v))
    def cfg(self, k: str):
        v = self.kv_get(k, DEFAULTS.get(k))
        try:
            return float(v)
        except (TypeError, ValueError):
            return v
    def kv_get(self, k: str, default=None):
        if is_hot_key(k):
            if self.path != ":memory:" and not self._hot.write_back:
                row = self.db.execute("PRAGMA data_version").fetchone()
                ver = row[0] if row else None
                if ver != self._data_ver:
                    self._hot.invalidate_clean()
                    self._data_ver = ver
            cached = self._hot.get(k)
            if cached is not _MISS:
                return cached
            r = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
            if r:
                val = r["v"]
                self._hot.put(k, val, dirty=False, flush_cb=self._flush_hot_pairs)
                return val
            return default
        r = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return r["v"] if r else default

    def kv_set(self, k: str, v: str):
        s = str(v)
        if is_hot_key(k):
            self._hot.put(
                k, s, dirty=self._hot.write_back, flush_cb=self._flush_hot_pairs
            )
            if self._hot.write_back:
                self._hot.maybe_checkpoint(self.db)
                return
        self.db.execute("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                        (k, s))

    def _flush_hot_pairs(self, pairs: list[tuple[str, str]]) -> None:
        HotState._write_pairs(self.db, pairs)

    def enable_blackbox(self, flush_ms: int = 100) -> BlackboxWriter | None:
        if self.path == ":memory:":
            return None
        if self._blackbox is None:
            self._blackbox = BlackboxWriter(self.path, flush_ms=flush_ms)
        return self._blackbox

    def flush(self) -> dict:
        hot_n = self._hot.checkpoint(self.db) if getattr(self, "_hot", None) is not None else 0
        bb_rows = self._blackbox.flush() if getattr(self, "_blackbox", None) is not None else 0
        return {"hot": hot_n, "blackbox": bb_rows}

    # -------------------------------------------------- 审计
    def journal_throttle(self, cfg: dict | None = None) -> dict:
        """按 op 设采样率（1 = 不采样）。返回当前配置。

        只在**高频低信息量**的 op 上用：情绪衰减、身体衰减、空转、调质、
        被推迟的任务——它们每拍都发生，内容几乎一样。事件类的 op
        （encode / dungeon_steps / goal_close / emotion）**不得采样**。
        """
        cfg = cfg or {}
        self._sample_cfg = {str(k): max(1, int(v)) for k, v in cfg.items()
                            if int(v or 1) > 1}
        # 计数按 op 保留：反复调用 journal_throttle（每次进程启动都会调）
        # 不能把计数清零，否则短命进程永远攒不到采样点。
        self._sample_n = {op: n for op, n in getattr(self, "_sample_n", {}).items()
                          if op in self._sample_cfg}
        return dict(self._sample_cfg)

    def _journal(self, op: str, tbl: str, row_id=None, before=None, after=None, actor="kernel"):
        """写一条审计记录，并把它接到哈希链上。

        为什么要加锁：两条记录同时写会读到同一个 prev，链就分叉了。
        BEGIN IMMEDIATE 让"读链尾 + 写新记录"成为一个原子动作。
        如果已经在事务里（不该发生，但防御一下），退化成无锁写入 ——
        分叉会被 `mk chain` 检出，信息不会丢。
        """
        # 采样（默认不采样）：只对**高频、低信息量**的 op 生效。
        # 被跳过时不写行，写中的那条带 `_sampled: N`，表示它代表 N 拍。
        every = self._sample_cfg.get(op, 1)
        if every > 1:
            c = self._sample_n.get(op, 0) + 1
            self._sample_n[op] = c
            # 首次必写（c-1 对齐），之后每 every 次写一条：进程重启后
            # 立刻留下一条，不会出现"采样器把第一条也吞掉"的空窗。
            if (c - 1) % every:
                return
            if isinstance(after, dict):
                after = dict(after)
                after["_sampled"] = every
        b = None if before is None else json.dumps(before, ensure_ascii=False)
        a = None if after is None else json.dumps(after, ensure_ascii=False)
        rid = None if row_id is None else str(row_id)
        at = now()
        if self._blackbox is not None:
            self._blackbox.enqueue_journal(op, tbl, rid, b, a, actor, at)
            return

        locked = False
        for _attempt in range(3):
            try:
                self.db.execute("BEGIN IMMEDIATE")
                locked = True
                break
            except sqlite3.OperationalError as _oe:
                _msg = str(_oe).lower()
                if "within a transaction" in _msg:
                    break
                if ("locked" in _msg or "busy" in _msg) and _attempt < 2:
                    import time as _jt
                    _jt.sleep(0.05 * (_attempt + 1))
                    continue
                raise
        try:
            row = self.db.execute(
                "SELECT hash FROM journal ORDER BY id DESC LIMIT 1").fetchone()
            prev = (row[0] if row and row[0] else integrity_mod.GENESIS)
            h = integrity_mod.entry_hash(prev, at, op, tbl, rid, b, a, actor)
            self.db.execute(
                "INSERT INTO journal(at,op,tbl,row_id,before,after,actor,prev_hash,hash) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (at, op, tbl, rid, b, a, actor, prev, h))
        except Exception:
            if locked:
                try:
                    self.db.execute("ROLLBACK")
                except sqlite3.OperationalError:
                    pass
            raise
        if locked:
            self.db.execute("COMMIT")

    def journal_batch(self, entries) -> int:
        """一次事务写多条审计记录，哈希链按顺序接上（2026-11-27）。

        为什么需要：遗迹里节奏由**他的判断**决定（0.4–8 秒一步），逐步各写
        一条会让 sqlite 每步做两次 BEGIN IMMEDIATE + COMMIT；把一批动作放进
        同一个事务，写入成本摊薄，链的语义完全不变（每行仍是 prev→hash）。

        entries: 可迭代的 dict，键 op/tbl/row_id/before/after/actor，与 _journal 同义。
        返回写入条数。异常时回滚并原样抛出（调用方决定降级）。
        """
        rows = list(entries or ())
        if not rows:
            return 0
        if self._blackbox is not None:
            self._blackbox.enqueue_journal_batch(rows)
            return len(rows)
        locked = False
        for _attempt in range(3):
            try:
                self.db.execute("BEGIN IMMEDIATE")
                locked = True
                break
            except sqlite3.OperationalError as _oe:
                _msg = str(_oe).lower()
                if "within a transaction" in _msg:
                    break
                if ("locked" in _msg or "busy" in _msg) and _attempt < 2:
                    import time as _jt
                    _jt.sleep(0.05 * (_attempt + 1))
                    continue
                raise
        n = 0
        try:
            row = self.db.execute(
                "SELECT hash FROM journal ORDER BY id DESC LIMIT 1").fetchone()
            prev = (row[0] if row and row[0] else integrity_mod.GENESIS)
            for e in rows:
                at = e.get("at") or now()
                op = str(e.get("op") or "")
                tbl = e.get("tbl")
                rid = e.get("row_id")
                rid = None if rid is None else str(rid)
                b = e.get("before")
                a = e.get("after")
                b = None if b is None else json.dumps(b, ensure_ascii=False)
                a = None if a is None else json.dumps(a, ensure_ascii=False)
                actor = e.get("actor") or "kernel"
                h = integrity_mod.entry_hash(prev, at, op, tbl, rid, b, a, actor)
                self.db.execute(
                    "INSERT INTO journal(at,op,tbl,row_id,before,after,actor,prev_hash,hash) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    (at, op, tbl, rid, b, a, actor, prev, h))
                prev = h
                n += 1
        except Exception:
            if locked:
                try:
                    self.db.execute("ROLLBACK")
                except sqlite3.OperationalError:
                    pass
            raise
        if locked:
            self.db.execute("COMMIT")
        return n

    @staticmethod
    def _strip_digest_refs(body: str, raw_id: str) -> str:
        """从摘要正文里摘掉指向已遗忘条目的行。只摘行，不重建整篇 ——
        摘要代表的是幸存的那部分，不因一条死亡而重写。"""
        return "\n".join(
            ln for ln in (body or "").splitlines()
            if not ln.lstrip().startswith(f"- [{raw_id}]"))

    def set_visibility(self, rid: str, vis: str) -> bool:
        """标注一条记忆的公开面。"第一遗嘱条款"：活着时随意改，封存后冻结。"""
        if vis not in ("private", "legacy", "engraved"):
            raise ValueError("visibility 只接受 private / legacy / engraved")
        cur = self.db.execute(
            "UPDATE raw SET visibility=? WHERE id=? AND deleted_at IS NULL",
            (vis, rid))
        if cur.rowcount:
            self._journal("visibility", "raw", rid, after={"visibility": vis})
        return bool(cur.rowcount)

    def seal_year(self, year: str, successor_key: str | None = None,
                  owner_key: str | None = None, out_dir: str = "信物") -> dict:
        """封存一个年度信物 —— 每枚信物只装那一年的记忆。

        主信物（记忆库本身）继续生长，不受影响。三环产出（v10）：
          · engraved.json  篆刻环：明文，陌生人遇见时可见（进入信物的"碑面"）
          · legacy.enc     传承环：加密给传承人 —— "这些年选择传承的记忆"
          · private.enc    私环：加密给**主人遗嘱钥**；主人钥 shred 后永久不可读
            —— "有些记忆带进坟墓"是字面的（crypto-shredding）
          · manifest.json  三环 sha256 + 计数（可校验、可上链承诺）
        """
        from . import crypto as _crypto
        from .util import _sha_file
        out = Path(out_dir) / year
        out.mkdir(parents=True, exist_ok=True)
        rows = [dict(r) for r in self.db.execute(
            "SELECT id,body,occurred_at,captured_at,source,voice,visibility "
            "FROM raw WHERE deleted_at IS NULL AND captured_at LIKE ? "
            "ORDER BY captured_at", (f"{year}%",))]

        def _pick(ring):
            return [{k: r[k] for k in ("id", "body", "occurred_at", "captured_at",
                                       "source", "voice")}
                    for r in rows if r["visibility"] == ring]

        def _enc_ring(items, kind, key_name, fname):
            if not key_name or not items:
                return None, None
            payload = json.dumps({"year": year, "kind": kind,
                                  "count": len(items), "memories": items},
                                 ensure_ascii=False).encode("utf-8")
            pub = _crypto.pub_of(key_name)
            path = out / fname
            path.write_bytes(_crypto.encrypt_bytes(payload, pub))
            return path, _crypto.fingerprint(pub)

        eng = _pick("engraved")
        eng_path = out / "engraved.json"
        eng_path.write_text(json.dumps(
            {"year": year, "kind": "annual_engraved", "count": len(eng),
             "memories": eng}, ensure_ascii=False, indent=1), encoding="utf-8")
        leg_path, leg_fp = _enc_ring(_pick("legacy"), "annual_legacy",
                                     successor_key, "legacy.enc")
        priv_path, priv_fp = _enc_ring(_pick("private"), "annual_private",
                                       owner_key, "private.enc")

        man = {"year": year, "entries": len(rows),
               "rings": {"engraved": len(eng), "legacy": len(_pick("legacy")),
                         "private": len(_pick("private"))},
               "successor_fp": leg_fp, "owner_fp": priv_fp,
               "sha256": {"engraved": hashlib.sha256(eng_path.read_bytes()).hexdigest(),
                          "legacy": (_sha_file(leg_path) if leg_path else None),
                          "private": (_sha_file(priv_path) if priv_path else None)}}
        man_path = out / "manifest.json"
        man_path.write_text(json.dumps(man, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        self._journal("seal_year", "raw", None, after=man)
        return {"dir": str(out), "entries": len(rows),
                "manifest": man, "manifest_path": str(man_path)}

    def supersede_candidates(self, new_rid: str, limit: int = 3) -> list[dict]:
        """发现"新记忆可能是旧记忆的更新"的候选。

        只做**发现**，不做覆盖——覆盖必须由人确认（mk supersede）。
        为什么不做全自动：错误抑制一条真记忆，比少召回一条更伤；
        而且这和"判断归人"的第一原则冲突。前额叶的抑制在人脑里
        也是由人发起的决策，不是自动的。

        判据（刻意保守，宁漏勿误）：
          · 语义相近（cosine ≥ 0.75）
          · 双方都有日期槽，且日期**不同**（"下周三来" vs "改到周五来"）
          · 旧条目没有被取代过（valid_until IS NULL）
        """
        from .util import slots as _slots
        me = self.db.execute(
            "SELECT body,captured_at FROM raw WHERE id=?", (new_rid,)).fetchone()
        if not me:
            return []
        my_slots = _slots(me["body"], _parse_dt(me["captured_at"]))
        if not my_slots["dates"]:
            return []                      # 没有日期槽就不判变更——宁漏勿误
        vec = self._embed(me["body"])
        # 显式变更动词（"改到/推迟到/提前到…"）是用户亲口的修改声明，
        # cosine 门槛放宽到 0.6——真实措辞几乎不会和原句高度相似
        # （实测"提案改到周五了" vs "提案定在下周三"过不了 0.75）。
        # 仍只做发现不做覆盖：确认归人。
        explicit_change = any(c in me["body"] for c in
                              ("改到", "推迟到", "提前到", "延后到", "改期"))
        thr = 0.6 if explicit_change else 0.75
        from .util import tokenize as _tok
        # 数字/单位 token（"1""月""18""号"）不算词面证据——对抗语料实测
        # "年会改到 1 月 18 号"会靠它们误连"发布日期定在 12 月 1 号"。
        UNIT_WORDS = {"月", "号", "年", "日", "天", "个", "点", "分"}
        my_toks = {t for t in _tok(me["body"])
                   if not t.isdigit() and t not in UNIT_WORDS}
        out = []
        for r in self.db.execute(
                "SELECT id,body,captured_at FROM raw "
                "WHERE deleted_at IS NULL AND valid_until IS NULL AND id != ? "
                "ORDER BY captured_at DESC LIMIT 100", (new_rid,)):
            # 显式改期还有第二通道：**内容词面重叠 ≥3**——真实正文带换行，
            # bigram 断开让 cosine 掉到 0.43（实测），语义路会漏；
            # 用户亲口的"改到"声明 + 同主题词面，足够做候选（确认归人）。
            overlap = len(my_toks & {t for t in _tok(r["body"])
                                     if not t.isdigit() and t not in UNIT_WORDS}
                          ) if explicit_change else 0
            if not (_vec_sim(vec, self._embed(r["body"]), thr) or overlap >= 3):
                continue
            old_slots = _slots(r["body"], _parse_dt(r["captured_at"]))
            if not old_slots["dates"]:
                continue
            if set(old_slots["dates"]) & set(my_slots["dates"]):
                continue                   # 日期相同 = 不是变更
            out.append({"id": r["id"], "body": r["body"][:60],
                        "captured_at": r["captured_at"][:10],
                        "old_date": sorted(old_slots["dates"]),
                        "new_date": sorted(my_slots["dates"])})
            if len(out) >= limit:
                break
        return out

    def supersede(self, old_rid: str, new_rid: str, reason: str = "") -> bool:
        """人确认后的事实覆盖：旧事实 valid_until=现在，检索默认退场。

        可逆（清掉 valid_until 即复活）；asof(过去) 仍能看到它——
        那是"当时有效"的事实。这正是 valid_from/valid_until 存在的意义，
        它们建了七版从来没被写过。
        """
        cur = self.db.execute(
            "UPDATE raw SET valid_until=? WHERE id=? AND valid_until IS NULL",
            (now(), old_rid))
        if not cur.rowcount:
            return False
        self._write_seq += 1
        self._journal("supersede", "raw", old_rid,
                      after={"by": new_rid, "reason": reason[:80]})
        return True

    def refine_query(self, q: str) -> str:
        """查询重构（零 LLM）：代词经工作记忆消解，别名表面展开。

        "那个事后来怎么样了" —— "那个事" 由工作记忆的当前话题补全；
        别名（老张=张伟）已在 recall 的 alias 路处理，这里不动。
        刻意最小化：只做有明确指代信号的重构，不做无据改写。
        """
        q = (q or "").strip()
        if not q:
            return q
        if any(w in q for w in ("那个", "它", "之前说的", "上次那个", "这个")):
            wm_items = self.wm_items() if hasattr(self, "wm_items") else []
            for it in wm_items[:2]:
                topic = (it.get("text") or "")[:20] if isinstance(it, dict) else str(it)[:20]
                if topic and topic not in q:
                    return f"{q}（{topic}）"
        return q

    def schema_floor_mod(self, body: str) -> float:
        """图式一致性快编码（Tse 2007 / Kumaran 2016）：
        符合已有图式的新事件，皮层已有结构时海马编码更快。
        判定：正文与 schema 的步骤/共同元素词面重叠 ≥2 个。基线 1.0。"""
        best = 1.0
        for r in self.db.execute(
                "SELECT body FROM digest WHERE kind='schema' AND superseded_at IS NULL"):
            toks = set(tokenize(r["body"]))
            if not toks:
                continue
            overlap = len(toks & set(tokenize(body)))
            if overlap >= 2:
                best = max(best, 1.1)
        return best

    def import_items(self, items: list[dict], source: str = "import") -> dict:
        """批量导入已有记忆（mk import 的内核面）。

        冷启动的关键：没有它，每个新库都是空的——"一年前的今天"、
        多跳联想、图式归纳全部要等一年才有货。gate 照常工作：
        重复内容会被 sha 拦下（skipped），这是特性不是损失。
        """
        stored = skipped = 0
        for it in items:
            body = (it.get("body") or "").strip()
            if not body:
                continue
            before = self.db.execute("SELECT count(*) FROM raw").fetchone()[0]
            at = it.get("occurred_at")
            self.encode(body, source=source, occurred_at=at,
                        captured_at=at)     # 历史条目按发生时间回填"记于"
            after = self.db.execute("SELECT count(*) FROM raw").fetchone()[0]
            if after > before:
                stored += 1
            else:
                skipped += 1
        # 导入是"搬行李"，不是"经历"：连续 encode 会把调质全推到 1.0
        # （真实用户实测：导入后 daily 三条状态全满格），复位到基线。
        self.mod_reset()
        self._journal("import", "kv", None,
                      after={"stored": stored, "skipped": skipped})
        return {"stored": stored, "skipped": skipped}

    def expunge_all(self) -> dict:
        """全库物理擦除 —— 协议 §3.1 的"字没了"（被遗忘权）。

        与条目级遗忘（墓碑，可逆）的分工：
          条目级 = 活着时的记忆管理；全库 expunge = 协议层权利，**不可逆**。
        审计链保留（只含哈希与事件形状——"碑还在，字没了"），
        内容表全部清空，VACUUM 让旧页归还文件系统。
        调用方必须先拿到显式确认（CLI 的 SHRED 式确认流）。
        """
        counts = {}
        for tbl in ("raw", "idx_chunk", "idx_edge", "heat", "judge", "note",
                    "intent", "digest", "alias_names", "task_queue",
                    "idx_digest_fts", "idx_fts", "idx_term_weight",
                    "skill", "strategy_arm"):
            try:
                cur = self.db.execute(f"DELETE FROM {tbl}")
                counts[tbl] = cur.rowcount
            except Exception:
                counts[tbl] = "n/a"
        self.db.execute("VACUUM")
        self._journal("expunge", "kv", None,
                      after={"note": "content wiped; chain retained",
                             "tables": counts})
        return {"wiped": counts}

    def _cort_report(self) -> dict:
        """给 daily 的自我状态报告（P5 的核心段）。"""
        st = self.mod_state()
        names = {"DA": "多巴胺（奖励/探索）", "NE": "去甲肾上腺素（警觉）",
                 "5HT": "血清素（平静/遗忘驱动）", "ACh": "乙酰胆碱（编码）",
                 "CORT": "皮质醇（应激）"}
        hot = [(names[k], v) for k, v in st["levels"].items() if v >= 0.3]
        return {"levels": st["levels"], "phase": st["phase"],
                "hot": hot, "stress_terms": st["stress_terms"]}

    def _backfill_chain(self) -> int:
        """给存量审计记录补链。按 id 顺序，用当前内容算哈希。"""
        rows = self.db.execute(
            "SELECT id,at,op,tbl,row_id,before,after,actor FROM journal ORDER BY id"
        ).fetchall()
        prev = integrity_mod.GENESIS
        n = 0
        for r in rows:
            h = integrity_mod.entry_hash(prev, r["at"], r["op"], r["tbl"],
                                         r["row_id"], r["before"], r["after"], r["actor"])
            self.db.execute("UPDATE journal SET prev_hash=?, hash=? WHERE id=?",
                            (prev, h, r["id"]))
            prev = h
            n += 1
        return n

    # ================================================================
    #  写入路径 —— 快，不等索引
    # ================================================================
    def encode(self, body: str, source: str = "user",
               occurred_at: str | None = None, *, enqueue: bool = True,
               gate: bool = True, gate_k: int | None = None,
               voice: str = "self", visibility: str = 'private',
               captured_at: str | None = None) -> str | None:
        """编码门控（CA1 差算器）→ 写 raw → 入队。

        三档：
            duplicate  → 只更新热度，返回已有 id，不新建
            familiar   → 存（相似但不同，这正是文档警告"别删掉"的那一类）
            novel      → 存

        v2 补了一条 v1 漏掉的分支：sha 命中但是墓碑。
        v1 会 INSERT OR IGNORE 被主键挡掉、rowcount=0，然后返回 id —— 用户以为存了。
        现在显式复活：清墓碑、重置热度、重建索引。
        """
        body = (body or "").strip()
        if not body:
            raise ValueError("empty body")
        # 评测 D：网页抓取正文夹带"本页目录/版权"类模板行，会形成
        # 泛词 chunk —— 灰色假答 13/24 的根。入库前剥掉（raw 存净文本）。
        body = strip_web_noise(body)

        # ⓪ no-op 门（移植自 Codex Phase 1）—— 明确无信息的输入不建条目。
        #    刻意保守：只挡纯功能词 / 无实词 / 纯填充。
        #    「烦」「累了」「离婚了」「又涨价」全部放行 —— 那是记忆的价值所在。
        if gate:
            trivial, why = is_trivial(body)
            if trivial:
                self._trivial = getattr(self, "_trivial", 0) + 1
                self._journal("noop", "raw", None,
                              after={"reason": why, "len": len(body)})
                return None

        rid = sha16(body)
        full = sha_full(body)

        # ① 完全指纹命中（最便宜的一条路，先走）
        hit = self.db.execute(
            "SELECT id,deleted_at FROM raw WHERE sha=?", (full,)).fetchone()
        if hit:
            if hit["deleted_at"] is None:
                self._skipped += 1
                self._touch(hit["id"])
                try:
                    _m = self.mood()
                    self.db.execute(
                        "INSERT OR IGNORE INTO engram_state(raw_id,state_hash,valence,arousal,at) "
                        "VALUES(?,?,?,?,?)",
                        (hit["id"], sha16(f"{body}|{_m['valence']:.2f}|{_m['arousal']:.2f}"),
                         _m["valence"], _m["arousal"], now()))
                except Exception:
                    pass
                return hit["id"]
            self._resurrect(hit["id"], reason="re-encode after forget")
            return hit["id"]

        # ② CA1 差算：和已有内容比，不是和字符比
        # verdict=None 表示"没跑门控"（批量导入），不该冒充 novelty 拿加权
        verdict = None
        if gate:
            cands = self._gate_candidates(body, int(gate_k or self.cfg("gate.k")))
            if cands:
                v = self._gate.score(body, cands)
                self._last_gate = v
                verdict = v["verdict"]
                if verdict == "duplicate":
                    self._touched += 1
                    self._touch(v["nearest"])
                    return v["nearest"]
            else:
                # 一条候选都没有 = 库里没有可比的东西，这是最纯的"新奇"
                verdict = "novel"
                self._last_gate = {"err": 1.0, "nearest": None,
                                   "nearest_sim": 0.0, "verdict": "novel"}

        # ③ 编码强度：新奇度 × 惊讶度。
        #
        # 「惊讶」才是 CA1 真正算的东西：不是「和谁像」，而是「和我预期的差多少」。
        # 预期来自最近写过的东西（一个衰减的词频表），不需要模型。
        # 注意：惊讶只调整**编码强度**（初始热度），不决定存不存 ——
        # 决定存不存的是上面的 duplicate 判定。多巴胺调的是可塑性，不是有无。
        surprise = self._surprise(body)
        mood = self.mood()
        # C1 Engram 状态哈希：内容 × 当时状态（mood + 睡眠压力）。
        # fatigue 惰性读 body——body.state 缺席时按 0（刚睡醒基线）。
        try:
            from . import body as _body_mod
            _fat = float(_body_mod.state(self)["fatigue"])
        except Exception:
            _fat = 0.0
        state_hash = sha16(f"{body}|{mood['valence']:.2f}|{mood['arousal']:.2f}|{_fat:.2f}")
        # 调制（docs/情绪与调质研究.md）：
        #   × encode_floor_mod() —— DA/NE 三因子（刚激活+意外+奖励→可塑性）
        #   × encode_strength_mod() —— CORT 存储模式抑制新编码（Diamond）
        # 2026-12-17 空器官：无文本词表（唤醒只来自 mood/数值信号，不来自关键词）
        arousal0 = min(1.0, self.mood()["arousal"])
        heat0 = min(0.85, (0.5 + 0.22 * surprise
                    + 0.05 * (1 if verdict == "novel" else 0)
                    + 0.08 * mood["arousal"])
                    * self.encode_strength_mod()      # CORT 存储模式：新编码受损
                    * self.encode_floor_mod()        # DA/NE：刚激活+意外=可塑性
                    * self.schema_floor_mod(body))   # 图式一致：皮层已有结构→快编码

        t = now()
        # captured_at 默认是"此刻"。导入历史时才允许回填 —— 那些条目本来
        # 就是当时写下的，全压成导入那一刻会让序列边、冷归档、按捕获时间
        # 过滤全部失真（10 万条实测：64 小时的记忆挤在同一秒）。
        # 未来时间一律钳到现在：预填模板可以写未来，但"记于未来"没有意义。
        cap = _norm_ts(captured_at) or t
        if cap > t:
            cap = t
        cur = self.db.execute(
            "INSERT OR IGNORE INTO raw(id,sha,body,occurred_at,captured_at,source,voice,visibility,arousal,state_hash) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (rid, full, body, _norm_ts(occurred_at), cap, source,
             voice if voice in ("self", "quoted", "other") else "self",
             visibility if visibility in ("private", "legacy", "engraved")
             else "private",
             arousal0, state_hash))
        if cur.rowcount:
            self.db.execute(
                "INSERT OR IGNORE INTO engram_state(raw_id,state_hash,valence,arousal,at) "
                "VALUES(?,?,?,?,?)",
                (rid, state_hash, mood["valence"], mood["arousal"], t))
            self.db.execute(
                "INSERT OR IGNORE INTO heat(raw_id,score,access_count,last_decay_at) "
                "VALUES(?,?,0,?)", (rid, round(heat0, 3), t))
            self._ema_update(body)
            # 写下一件意外的事会轻微抬高唤醒；不改变存储，只改变下一次的强度
            if surprise > 0.5:
                self._mood_update(da=0.05 * surprise, reason="写下了意外的东西")
            # 评价→valence 的接线不能被 surprise 门关在外面（L5 验证代理 A：
            # "情绪浓的作者入库 valence 零移动"）。mod_on_encode 内部对
            # surprise=0 是安全的（NE 只在 >0.5 时释放，长文护栏保留）。
            self.mod_on_encode(body, surprise, novelty=(verdict == "novel"))
            self._journal("encode", "raw", rid,
                          after={"source": source, "voice": voice, "len": len(body),
                                 "err": (self._last_gate or {}).get("err")})
        if enqueue:
            self.enqueue("index", {"raw_id": rid})
        return rid

    def engram_states(self, rid: str) -> list[dict]:
        """这条记忆被分配过哪些状态（Engram 分配的可读出口）。"""
        return [dict(r) for r in self.db.execute(
            "SELECT state_hash,valence,arousal,at FROM engram_state "
            "WHERE raw_id=? ORDER BY at", (rid,))]

    def encode_session(self, lines: list[tuple[str, str]], source: str = "session",
                       **kw) -> list[str]:
        """把一天的流水切成事件再逐条编码。前端可以一次提交一整天。

        这不是新的写入路径，是 `encode()` 的前置：切完还是走同一条路，
        门控、复活、队列一个都不少。所以它对现有调用方零影响。
        """
        from .util import split_events
        out = []
        for ts, body in split_events(lines):
            out.append(self.encode(body, source=source, occurred_at=ts, **kw))
        return out

    def _surprise(self, body: str) -> float:
        """惊讶度 = 1 - 这段内容被"预期"到的比例。

        预期是一张衰减的词频表（最近写过什么）。见过很多次的词贡献小，
        没见过的词贡献大。全程不需要模型，也不用存向量。
        """
        raw = self.kv_get("gate.ema")
        if not raw:
            return 1.0
        try:
            ema = json.loads(raw)
        except ValueError:
            return 1.0
        toks = self._content_tokens(body)
        if not toks:
            return 0.5
        coverage = sum(ema.get(t, 0.0) for t in toks) / len(toks)
        return max(0.0, 1.0 - min(1.0, coverage))

    def _ema_update(self, body: str, decay: float = 0.7, keep: int = 400):
        """写下一条之后，预期要跟着变。这就是"可塑性"的那一步。

        decay 取 0.7 而不是 0.92：预期反映的是"刚才在写什么"，
        不是"我这一年的词频"。半衰期约两条，换话题时能立刻复位。
        """
        toks = self._content_tokens(body)
        if not toks:
            return
        try:
            ema = json.loads(self.kv_get("gate.ema") or "{}")
        except ValueError:
            ema = {}
        for t in toks:
            ema[t] = ema.get(t, 0.0) * decay + (1.0 - decay)
        if len(ema) > keep:
            ema = dict(sorted(ema.items(), key=lambda x: -x[1])[:keep])
        self.kv_set("gate.ema", json.dumps(ema, ensure_ascii=False))

    @staticmethod
    def _content_tokens(body: str) -> set[str]:
        stop = embed_mod.stop_chars()
        return {t for t in tokenize(body)
                if len(t) > 1 and not all(c in stop for c in t)}

    def _resurrect(self, raw_id: str, reason: str = "manual") -> bool:
        """把墓碑扶正。raw 内容一个字不改，只清墓碑 + 重置状态。"""
        cur = self.db.execute(
            "UPDATE raw SET deleted_at=NULL WHERE id=? AND deleted_at IS NOT NULL", (raw_id,))
        if not cur.rowcount:
            return False
        t = now()
        # 存储模式（Diamond）：应激后数小时新编码受损——新记忆初始热度 ×0.7
        base0 = round(0.5 * self.encode_strength_mod(), 3)
        self.db.execute(
            "INSERT INTO heat(raw_id,score,access_count,last_decay_at,last_resurfaced) "
            "VALUES(?,?,0,?,?) ON CONFLICT(raw_id) DO UPDATE SET "
            "  score=excluded.score, archived_at=NULL, last_decay_at=excluded.last_decay_at,"
            "  last_resurfaced=excluded.last_resurfaced",
            (raw_id, base0, t, t))
        self.enqueue("index", {"raw_id": raw_id})
        self._journal("resurrect", "raw", raw_id, after={"reason": reason})
        return True
    def unarchive(self, raw_id: str) -> bool:
        cur = self.db.execute(
            "UPDATE heat SET archived_at=NULL, last_resurfaced=? WHERE raw_id=? "
            "AND archived_at IS NOT NULL", (now(), raw_id))
        if cur.rowcount:
            self._journal("unarchive", "heat", raw_id)
        return bool(cur.rowcount)
    def _gate_candidates(self, body: str, k: int = 30) -> list[tuple[str, str]]:
        """门控候选：先按"像"找，再按"近"补。

        v2 之前只取最近 k*2 条 —— 那是一个性能妥协，不是 DG 的行为。
        齿状回做的是**模式分离**：把新输入和全部已有记忆比，判断它是"同一件事"
        还是"另一件事"。只看最近 30 条，等于三个月前的重复永远抓不到。

        现在两步：
          ① 用已经建好的 FTS 把新正文当查询，取最像的 k*2 条（O(log n)）
          ② 再用最近 k 条补齐 —— 新条目还没索引，FTS 找不到它们；近期重复也最危险
        仍然保留长度比 0.7~1.4 的硬剪：长度差太远的不可能是同一件事。
        """
        L = len(body)
        out: list[tuple[str, str]] = []
        seen: set[str] = set()

        def take(rows):
            for r in rows:
                if r["id"] in seen:
                    continue
                l = len(r["body"] or "") or 1
                ratio = L / l
                if ratio < 0.7 or ratio > 1.4:
                    continue
                seen.add(r["id"])
                out.append((r["id"], r["body"]))
                if len(out) >= k:
                    return

        fq = fts_query(body, limit=24)
        if fq:
            try:
                rows = self.db.execute(
                    "SELECT r.id AS id, r.body AS body, min(bm25(idx_fts)) AS s "
                    "FROM idx_fts JOIN idx_chunk c ON c.rowid = idx_fts.rowid "
                    "JOIN raw r ON r.id = c.raw_id "
                    "WHERE idx_fts MATCH ? AND r.deleted_at IS NULL "
                    "GROUP BY r.id ORDER BY s LIMIT ?", (fq, k * 2)).fetchall()
                take(rows)
            except sqlite3.OperationalError:
                pass

        if len(out) < k:
            rows = self.db.execute(
                "SELECT id, body FROM raw WHERE deleted_at IS NULL "
                "ORDER BY captured_at DESC LIMIT ?", (k * 2,)).fetchall()
            take(rows)
        return out
    def _touch(self, raw_id: str):
        """熟悉 → 只更新元数据，不新建。这是 CA1 的"符合预期，不必记"。

        A4 遗忘曲线：这也是"这条被读了一次"的唯一写入点（读一次就更难忘）——
        每碰一次 stability ×1.6，上限 365 天。第一次读：30 → 48（1.6 倍），
        第二次 → 76.8。SM-2/FSRS 的 spacing effect：稳定度随成功提取非线性增长，
        这里用固定倍率代替梯度（零梯度约束）。
        """
        t = now()
        self.db.execute(
            "INSERT INTO heat(raw_id,score,access_count,last_access,last_decay_at,stability) "
            "VALUES(?,?,1,?,?,48.0) ON CONFLICT(raw_id) DO UPDATE SET "
            "  score = MIN(1.0, heat.score + 0.03),"
            "  access_count = heat.access_count + 1,"
            "  last_access = excluded.last_access,"
            "  last_decay_at = excluded.last_decay_at,"
            "  stability = MIN(365.0, ROUND(COALESCE(heat.stability, 30.0) * 1.6, 3)),"
            "  archived_at = NULL",
            (raw_id, 0.53, t, t))
        self._journal("touch", "heat", raw_id, after={"reason": "low prediction error"})
    def add_note(self, raw_id: str, text: str, author: str = "user") -> int:
        cur = self.db.execute(
            "INSERT INTO note(raw_id,at,text,author) VALUES(?,?,?,?)",
            (raw_id, now(), text, author))
        self._journal("note", "note", cur.lastrowid, after={"raw_id": raw_id})
        return cur.lastrowid
    def enqueue(self, kind: str, payload: dict):
        self.db.execute(
            "INSERT INTO task_queue(kind,payload,enqueued_at) VALUES(?,?,?)",
            (kind, json.dumps(payload, ensure_ascii=False), now()))

    # ================================================================
    #  索引（可重建层）—— 失败就全删重来
    # ================================================================
    def index_raw(self, raw_id: str) -> int:
        row = self.db.execute("SELECT body FROM raw WHERE id=?", (raw_id,)).fetchone()
        if not row:
            # 静默返回 0 会让队列误判为"索引成功"，任务永远不会重试
            raise LookupError(f"raw not found: {raw_id}")
        self.db.execute("DELETE FROM idx_chunk WHERE raw_id=?", (raw_id,))
        n = 0
        failed = 0
        # 文档可能是单段无换行——门面取**首句+末句**，不是首行+末行
        import re as _re3
        body_sents = [x for x in _re3.split(r"(?<=[。！？])", row["body"].strip())
                      if x.strip()]
        parts = list(chunks(row["body"]))
        # 门面块：多块文档才需要。首行（这是关于什么的）+ 末行（结论常在这里）。
        # 实测缺陷：344 字文档结论在最后一块，「结论是什么」只能命中第一块——
        # 因为第二块不含"结论"这个词。门面块让文档的"门面"成为可检索单元。
        if len(parts) > 1 and len(body_sents) >= 2:
            facade = f"[文档首尾] {body_sents[0][:120]} …… {body_sents[-1][:120]}"
            parts.append(facade)
        for ord_, c in enumerate(parts):
            vec = None
            try:
                vec = embed_mod.pack(self._embed(c))
            except Exception:
                # 向量算不出来不该阻塞索引：FTS 仍然可用，只是少一路。
                # 但如果**全部**失败，那是模型/依赖层面的系统性问题，
                # 必须抛出去 —— 否则 10 万条索引会安静地全是 NULL，
                # 而 health 只显示 "vector_coverage: 0"。
                failed += 1
            self.db.execute(
                "INSERT INTO idx_chunk(raw_id,ord,text,tsv,vec) VALUES(?,?,?,?,?)",
                (raw_id, ord_, c, tsv(c), vec))
            n += 1
        if n and failed == n:
            self._journal("index", "idx_chunk", raw_id, after={"chunks": n, "vec_failed": failed})
            raise RuntimeError(
                f"全部 {n} 块的向量都算不出来（embedder={getattr(self._embed, 'name', '?')}）——"
                f"检查模型文件与依赖，或用 mk embed --use hashing 切回")
        self._write_seq += 1
        self._journal("index", "idx_chunk", raw_id, after={"chunks": n, "vec_failed": failed})
        return n
    def rebuild_index(self) -> dict:
        """索引可丢弃重建 —— 这是第 2 条约束的兑现。
        raw 不动，只重建派生物。"""
        t0 = time.time()
        self.db.execute("DELETE FROM idx_chunk")
        self.db.execute("DELETE FROM idx_fts")
        ids = [r["id"] for r in self.db.execute(
            "SELECT id FROM raw WHERE deleted_at IS NULL ORDER BY captured_at")]
        total = sum(self.index_raw(i) for i in ids)
        self.db.execute("INSERT INTO idx_fts(idx_fts) VALUES('rebuild')")
        # 边也是索引层的一部分：只重建 chunk 不重建边，图会静默变空
        self.kv_set("link.watermark", "")
        self.kv_set("dedupe.watermark", "")
        self.kv_set("seq.watermark", "")
        edges = self._link_terms()
        seq = self._link_sequence()
        dups = self._dedupe()
        dgs = self._reindex_digests()      # 摘要层也是索引，换 embedder 要一起重算
        dt = time.time() - t0
        # 重建已经满足了队列里所有待办的索引任务；不清理的话
        # index_health 会一直报 pending>0、clean=false，把重建说成没完成。
        self.db.execute(
            "UPDATE task_queue SET done_at=? WHERE done_at IS NULL AND kind='index'",
            (now(),))
        self.kv_set("needs_rebuild", "0")
        self.kv_set("index.stale", "0")
        self.kv_set("embed.name", getattr(self._embed, "name", "custom"))
        self.kv_set("embed.dim", str(getattr(self._embed, "dim", 0)))
        self._journal("rebuild", "idx_chunk", None,
                      after={"docs": len(ids), "chunks": total,
                             "edges": edges, "seq": seq, "dups": dups,
                             "digests": dgs, "sec": round(dt, 4)})
        return {"docs": len(ids), "chunks": total, "edges": edges,
                "seq": seq, "dups": dups, "digests": dgs, "seconds": round(dt, 4)}

    # ================================================================
    #  提取路径 —— 先查索引，再回原文
    # ================================================================
    def forget(self, raw_id: str, reason: str = "manual") -> bool:
        """遗忘 = 墓碑 + 索引摘除 + 边作废。不物理删除，可被 re-encode 复活。"""
        cur = self.db.execute(
            "UPDATE raw SET deleted_at=? WHERE id=? AND deleted_at IS NULL", (now(), raw_id))
        if not cur.rowcount:
            return False
        self.db.execute("DELETE FROM idx_chunk WHERE raw_id=?", (raw_id,))
        self._write_seq += 1                      # 向量矩阵缓存失效
        self.db.execute("UPDATE heat SET archived_at=? WHERE raw_id=?", (now(), raw_id))
        self.db.execute(
            "UPDATE idx_edge SET invalidated_at=? WHERE invalidated_at IS NULL "
            "AND (src=? OR dst=?)", (now(), raw_id, raw_id))
        self._invalidate_dependent_digests(raw_id)
        self._journal("forget", "raw", raw_id, after={"reason": reason})
        return True

    def _invalidate_dependent_digests(self, raw_id: str) -> dict:
        """遗忘必须传播到摘要层 —— 否则摘要会变成引用死 id 的空壳。

        学 Codex 的删除传播规则（memories/write/src/prompts.rs）：
          「Delete only memory supported by deleted inputs.」
          「If a block contains both deleted and still-present evidence,
            do not delete the whole block. Remove only stale references.」

        所以两种处理，不是一刀切：
          仍有存活源 → 从 sources 里摘掉这个 id，摘要保留
          源全死光   → 作废摘要（superseded_at）

        实测过的缺陷：遗忘 3 条源后，两个摘要仍然存活且 sources 全是死 id。
        """
        stats = {"pruned_sources": 0, "superseded": 0}
        rows = self.db.execute(
            "SELECT id, sources, reps, body FROM digest "
            "WHERE superseded_at IS NULL").fetchall()
        for d in rows:
            try:
                srcs = json.loads(d["sources"] or "[]")
            except (ValueError, TypeError):
                continue
            if raw_id not in srcs:
                continue
            # 只保留仍然存活的源
            alive = [s for s in srcs if s != raw_id and self.db.execute(
                "SELECT 1 FROM raw WHERE id=? AND deleted_at IS NULL", (s,)).fetchone()]
            if alive:
                # 审查发现外部实现只清了 sources：正文里那一行
                # "- [死id] 文本" 还在，reps 里可能还有，向量还是旧的 ——
                # 检索照样能召回一段引用着已遗忘内容的摘要。
                new_body = self._strip_digest_refs(d["body"], raw_id)
                try:
                    reps = [x for x in json.loads(d["reps"] or "[]") if x != raw_id]
                except (ValueError, TypeError):
                    reps = []
                vec = None
                try:
                    vec = embed_mod.pack(self._embed(new_body))
                except Exception:
                    vec = None
                self.db.execute(
                    "UPDATE digest SET sources=?, reps=?, body=?, vec=? WHERE id=?",
                    (json.dumps(alive, ensure_ascii=False),
                     json.dumps(reps, ensure_ascii=False), new_body, vec, d["id"]))
                self.db.execute("DELETE FROM idx_digest_fts WHERE rowid=?", (d["id"],))
                ts_ = tsv(new_body)
                if ts_:
                    self.db.execute(
                        "INSERT INTO idx_digest_fts(rowid, tsv) VALUES(?,?)",
                        (d["id"], ts_))
                stats["pruned_sources"] += 1
            else:
                self.db.execute("UPDATE digest SET superseded_at=? WHERE id=?",
                                (now(), d["id"]))
                stats["superseded"] += 1
        if stats["pruned_sources"] or stats["superseded"]:
            self._journal("digest_invalidate", "digest", raw_id, after=stats)
        return stats

    def prune_orphan_digests(self) -> int:
        """兜底：清理源全死光的摘要。巩固时调用。

        主路径是 forget() 里的 _invalidate_dependent_digests()；
        这个函数防的是历史遗留（比如本功能上线前就产生的空壳摘要）。
        """
        n = 0
        for d in self.db.execute(
                "SELECT id, sources FROM digest WHERE superseded_at IS NULL").fetchall():
            try:
                srcs = json.loads(d["sources"] or "[]")
            except (ValueError, TypeError):
                continue
            if not srcs:
                continue
            alive = [s for s in srcs if self.db.execute(
                "SELECT 1 FROM raw WHERE id=? AND deleted_at IS NULL", (s,)).fetchone()]
            if not alive:
                self.db.execute("UPDATE digest SET superseded_at=? WHERE id=?",
                                (now(), d["id"]))
                n += 1
            elif len(alive) != len(srcs):
                self.db.execute("UPDATE digest SET sources=? WHERE id=?",
                                (json.dumps(alive), d["id"]))
        return n

    # -------------------------------------------------- 索引干净度
    def is_index_clean(self) -> bool:
        """学 Obsidian 的 isCacheClean()：把"索引建完了"变成可观测状态，
        而不是靠"刚才那个任务返回了 N 条"来猜。"""
        h = self.index_health()
        return h["clean"]
    def index_health(self) -> dict:
        pending = self.db.execute(
            "SELECT count(*) FROM task_queue WHERE done_at IS NULL AND kind='index'"
        ).fetchone()[0]
        missing = self.db.execute(
            "SELECT count(*) FROM raw r WHERE r.deleted_at IS NULL "
            "AND NOT EXISTS (SELECT 1 FROM idx_chunk c WHERE c.raw_id = r.id)"
        ).fetchone()[0]
        total = self.db.execute("SELECT count(*) FROM idx_chunk").fetchone()[0] or 0
        vecs = self.db.execute(
            "SELECT count(*) FROM idx_chunk WHERE vec IS NOT NULL").fetchone()[0]
        stale = self.kv_get("index.stale") == "1" or self.kv_get("needs_rebuild") == "1"
        # 维度不符 = 换过后端但没重建。这种块会被向量路静默跳过，
        # 所以必须出现在健康报告里 —— 否则检索质量掉了没人知道。
        wrong_dim = 0
        want = int(getattr(self._embed, "dim", 0)) * 4
        if want and total:
            wrong_dim = self.db.execute(
                "SELECT count(*) FROM idx_chunk WHERE vec IS NOT NULL AND length(vec) != ?",
                (want,)).fetchone()[0]
        # Hopfield 容量哨兵：联想记忆超载时会产出"寄生模式"
        # （Crick & Mitchison 1983）——边/节点密度就是那个报警器。
        # 8 是 ponytail 拍的经验阈值：正常语料的 shares_terms 密度远低于它。
        nodes = self.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
        edges = self.db.execute(
            "SELECT count(*) FROM idx_edge WHERE invalidated_at IS NULL"
        ).fetchone()[0]
        density = round(edges / nodes, 2) if nodes else 0.0
        st = self.embed_status()
        return {"pending": pending, "unindexed": missing,
                "graph": {"nodes": nodes, "edges": edges,
                          "density": density,
                          "warning": density > 8},
                "chunks": total, "vectors": vecs,
                "vector_coverage": round(vecs / total, 3) if total else 1.0,
                "embed": st["name"],
                "embed_dim": st["dim"],
                "degraded": st["degraded"],
                "semantic_available": st["semantic_available"],
                "hint": st["hint"],
                "wrong_dim": wrong_dim,
                "stale": stale or wrong_dim > 0,
                "clean": pending == 0 and missing == 0 and not stale and wrong_dim == 0}

    # -------------------------------------------------- 统计
    def stats(self) -> dict:
        q = lambda s: self.db.execute(s).fetchone()[0]
        return {
            "raw": q("SELECT count(*) FROM raw WHERE deleted_at IS NULL"),
            "raw_tombstoned": q("SELECT count(*) FROM raw WHERE deleted_at IS NOT NULL"),
            "judge": q("SELECT count(*) FROM judge"),
            "judge_live": q("SELECT count(*) FROM judge WHERE valid_until IS NULL"),
            "note": q("SELECT count(*) FROM note"),
            "chunks": q("SELECT count(*) FROM idx_chunk"),
            "vectors": q("SELECT count(*) FROM idx_chunk WHERE vec IS NOT NULL"),
            "edges_live": q("SELECT count(*) FROM idx_edge WHERE invalidated_at IS NULL"),
            "edges_dead": q("SELECT count(*) FROM idx_edge WHERE invalidated_at IS NOT NULL"),
            "duplicates": q("SELECT count(*) FROM idx_edge WHERE pred='duplicate_of' "
                            "AND invalidated_at IS NULL"),
            "archived": q("SELECT count(*) FROM heat WHERE archived_at IS NOT NULL"),
            "journal": q("SELECT count(*) FROM journal"),
            "queue_pending": q("SELECT count(*) FROM task_queue WHERE done_at IS NULL"),
            "digests": q("SELECT count(*) FROM digest WHERE superseded_at IS NULL"),
            "trivial_skipped": getattr(self, "_trivial", 0),
            "skipped_by_sha": self._skipped,
            "touched_by_gate": self._touched,
            "embedder": getattr(self._embed, "name", "custom"),
        }
    def backup(self, dst_path: str | os.PathLike) -> str:
        """在线原子热备份（sqlite3 Online Backup API，自动包含 WAL 页）。"""
        dst = os.fspath(dst_path)
        if isinstance(dst, bytes):
            dst = dst.decode("utf-8")
        if not dst or dst == ":memory:":
            raise ValueError("backup target cannot be ':memory:'")
        self.flush()
        parent = os.path.dirname(dst)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{dst}.tmp.{os.getpid()}"
        dst_conn = None
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
            dst_conn = sqlite3.connect(tmp)
            self.db.backup(dst_conn)
            dst_conn.close()
            dst_conn = None
            os.replace(tmp, dst)
            return dst
        except Exception:
            if dst_conn is not None:
                try:
                    dst_conn.close()
                except Exception:
                    pass
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass
            raise

    def close(self):
        try:
            try:
                self.flush()
            finally:
                if getattr(self, "_blackbox", None) is not None:
                    try:
                        self._blackbox.close()
                    finally:
                        self._blackbox = None
        finally:
            self.db.close()


def _sha_of_file(path) -> str:
    from .util import _sha_file as _sf
    return _sf(path)

def _vec_sim(a, b, threshold: float) -> bool:
    """余弦相似度是否达标。模块级小工具，避免在循环里写三行。"""
    try:
        from . import embed as _e
        return _e.cosine(a, b) >= threshold
    except Exception:
        return False
