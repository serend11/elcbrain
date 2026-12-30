-- ============================================================
--  minikernel schema v45 —— 记忆、认知与经历账本（由 kernel.SCHEMA_VERSION 驱动）
-- ============================================================
--  不可变层  raw, judge, note     只 INSERT，永不 UPDATE 内容
--  可重建层  idx_chunk, idx_edge  随时可 DROP 重建
--  可变态层  heat, journal        会变，但不许抹
--
-- v13 新增 schema_node（阶段0 抽象层：槽位结构 + 成员证据 + 反例计数）。
--     它是**可重建层**：全部信息都来自 raw，丢了可重算。
--     与 digest kind='schema' 的分工：digest 是**人确认过的叙述图式**（参与检索），
--     schema_node 是**机器抽出的结构模板**（供补全/预演/门控用，不参与检索）。
-- v3 新增 raw.voice（谁在说话：self / quoted / other）
-- v2 相对 v1 的四处改动：
--   heat.last_decay_at    衰减必须有基线，否则「指数衰减」会被反复叠加
--                         （v1 的 bug：每小时拿绝对年龄乘一次，44 小时归零）
--   digest.level/sources  摘要必须是树，而且必须能追到原文
--   idx_edge 活跃边唯一    raw 不可变 ⇒ 边是单调的，不需要每次全量重建
--   idx_chunk.entity 删除  没有 NER 就不该假装有实体路（见 README §2）
-- ============================================================

PRAGMA journal_mode = WAL;
PRAGMA synchronous  = NORMAL;
PRAGMA foreign_keys = ON;

-- ---------- 1. 不可变层 ----------
-- raw: 原始输入。只插入。deleted_at 是墓碑，不物理删除。
CREATE TABLE IF NOT EXISTS raw (
  id           TEXT PRIMARY KEY,          -- sha256(body)[:16]
  sha          TEXT NOT NULL UNIQUE,      -- 完整指纹，用于去重
  body         TEXT NOT NULL,
  occurred_at  TEXT,                      -- 事件发生时间（用户说的）
  captured_at  TEXT NOT NULL,             -- 我们记下来的时间（系统时钟）
  source       TEXT NOT NULL DEFAULT 'user',
  -- voice：谁在说话。self=我经历的/我写的；quoted=我引用或看到的；other=别人说的。
  -- 没有这一列，系统会把"我读到的悲剧"当成"我的经历"，长出一个不存在的自己。
  voice        TEXT NOT NULL DEFAULT 'self',
  deleted_at   TEXT,                      -- 墓碑：非 NULL = 已遗忘
  -- 双时态（Snodgrass 1999 / Zep 的做法）：
  --   occurred_at = 事实何时为真
  --   captured_at = 我们何时知道
  --   valid_from/valid_until = 这个"事实版本"的有效区间
  valid_from   TEXT,
  valid_until  TEXT,
  -- visibility（v9）：这条记忆在"年度信物"里走哪一面。
  --   private = 只有本人（和传承人，若本人选择在私面里给传承人）可见
  --   public  = 进入公开面，篆刻在信物上，陌生人遇见时可见
  -- 协议 §6.3：这是"第一遗嘱条款"，活着时标，封存后不可改。
  visibility   TEXT NOT NULL DEFAULT 'private',
  state_hash  TEXT,                      -- Engram：内容×写入时状态
  -- arousal（v11）：写入时的唤醒度（词表规则估，0-1）。PNAS 2017：
  -- NE 让情绪记忆长期保持海马依赖（细节精度）——工程对应：
  -- 高唤醒条目 decay 地板抬高（0.8）+ 永不自动归档（细节不被冷压缩）。
  arousal      REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS ix_raw_captured ON raw(captured_at);
CREATE INDEX IF NOT EXISTS ix_raw_occurred ON raw(occurred_at);
CREATE INDEX IF NOT EXISTS ix_raw_live     ON raw(deleted_at) WHERE deleted_at IS NULL;

-- judge: 判断。可修订 —— 修订 = 追加新行 + supersedes 指向旧行，绝不 UPDATE。
-- 这是这套系统真正的主表：raw 是证据，judge 是"你当时怎么想"。
-- valid_from/valid_until 让它能回答「2024 年 3 月我认为什么」。
CREATE TABLE IF NOT EXISTS judge (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  raw_id      TEXT NOT NULL REFERENCES raw(id),
  at          TEXT NOT NULL,
  stance      TEXT NOT NULL,              -- agree / disagree / unsure / pin
  reason      TEXT,
  author      TEXT NOT NULL DEFAULT 'user',
  supersedes  INTEGER REFERENCES judge(id),   -- 被本行取代的旧判断
  valid_from  TEXT NOT NULL,
  valid_until TEXT                          -- NULL = 仍然有效
);
CREATE INDEX IF NOT EXISTS ix_judge_raw ON judge(raw_id);
CREATE INDEX IF NOT EXISTS ix_judge_live ON judge(raw_id) WHERE valid_until IS NULL;
CREATE INDEX IF NOT EXISTS ix_judge_at ON judge(at);

-- note: 你写的那句话。只追加，不修改。
CREATE TABLE IF NOT EXISTS note (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  raw_id    TEXT NOT NULL REFERENCES raw(id),
  at        TEXT NOT NULL,
  text      TEXT NOT NULL,
  author    TEXT NOT NULL DEFAULT 'user'
);
CREATE INDEX IF NOT EXISTS ix_note_raw ON note(raw_id);

-- ---------- 2. 可重建层 ----------
-- idx_chunk: 检索索引。tsv 走 bigram 分词，vec 是定长 float32 向量。
-- 两者都能从 raw 全量重算 —— 这是"索引可丢弃"的兑现。
CREATE TABLE IF NOT EXISTS idx_chunk (
  raw_id  TEXT NOT NULL REFERENCES raw(id),
  ord     INTEGER NOT NULL,
  text    TEXT NOT NULL,
  tsv     TEXT NOT NULL,                  -- bigram 空格分隔的 token 串
  vec     BLOB,                           -- float32[]，见 embed.py
  PRIMARY KEY (raw_id, ord)
);
CREATE VIRTUAL TABLE IF NOT EXISTS idx_fts USING fts5(
  tsv, content='idx_chunk', content_rowid='rowid', tokenize='unicode61'
);
-- external content 表不会自动同步：必须显式用触发器维护，
-- 否则 FTS 永远是空的，检索会静默退化成 LIKE 子串匹配。
CREATE TRIGGER IF NOT EXISTS idx_chunk_ai AFTER INSERT ON idx_chunk BEGIN
  INSERT INTO idx_fts(rowid, tsv) VALUES (new.rowid, new.tsv);
END;
CREATE TRIGGER IF NOT EXISTS idx_chunk_ad AFTER DELETE ON idx_chunk BEGIN
  INSERT INTO idx_fts(idx_fts, rowid, tsv) VALUES ('delete', old.rowid, old.tsv);
END;
CREATE TRIGGER IF NOT EXISTS idx_chunk_au AFTER UPDATE ON idx_chunk BEGIN
  INSERT INTO idx_fts(idx_fts, rowid, tsv) VALUES ('delete', old.rowid, old.tsv);
  INSERT INTO idx_fts(rowid, tsv) VALUES (new.rowid, new.tsv);
END;

-- idx_edge: 关系边。只作废（invalidated_at），不删除。
-- raw 不可变 ⇒ 只要没作废，同一条边不该重复出现，所以活跃边建唯一索引。
CREATE TABLE IF NOT EXISTS idx_edge (
  id              INTEGER PRIMARY KEY AUTOINCREMENT,
  src             TEXT NOT NULL,
  dst             TEXT NOT NULL,
  pred            TEXT NOT NULL,
  weight          REAL NOT NULL DEFAULT 1.0,
  valid_from      TEXT NOT NULL,
  invalidated_at  TEXT,
  -- SWR 序列重放（v7）：这条"先后关系"被回放过几次。
  -- 回放是练习（LTP，Hebb 1949）：练过的路变成直路——
  -- replay 让 weight 指数逼近 1.0，replay_count 是练习次数的证据。
  replay_count    INTEGER NOT NULL DEFAULT 0,
  -- shares_terms 边的共享词面（逗号分隔，v12）。HippoRAG 2（ICML 2025）：
  -- 查询与"关系（边）"匹配比只匹配实体 Recall@5 +12.5%——词面必须存在边上才查得动。
  terms           TEXT NOT NULL DEFAULT '',
  -- 可信度（v24）：这条"先后关系"被预测检验过多少次、准不准。
  -- weight 是结构强度（时间相邻/回放），trust 是**学出来的可靠性**：
  -- 预测命中 → 往 1 拉；落空 → 按 |RPE| 往下压。1.0 是中性先验（不改变老排序）。
  trust           REAL NOT NULL DEFAULT 1.0,
  -- 意外度（v25）：这条转移参与过的预测，平均错得多厉害（|RPE| 的指数滑动平均）。
  -- 睡眠重放按它排序：先练"一直猜错的路"，不是先练"重要的路"（Liu 2024）。
  surprise        REAL NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_edge_live ON idx_edge(src,dst,pred)
  WHERE invalidated_at IS NULL;
CREATE INDEX IF NOT EXISTS ix_edge_src ON idx_edge(src) WHERE invalidated_at IS NULL;
CREATE INDEX IF NOT EXISTS ix_edge_dst ON idx_edge(dst) WHERE invalidated_at IS NULL;

-- ---------- 3. 可变态层 ----------
-- heat: 热度。可衰减，可归零，但记录本身不消失。
-- last_decay_at 是衰减的基线：每次只乘「距上次衰减」那一段，不能乘绝对年龄。
CREATE TABLE IF NOT EXISTS heat (
  raw_id          TEXT PRIMARY KEY REFERENCES raw(id),
  score           REAL NOT NULL DEFAULT 0.5,
  access_count    INTEGER NOT NULL DEFAULT 0,
  last_access     TEXT,
  last_resurfaced TEXT,                   -- 上次被"想起"的时间（resurface 任务写）
  last_decay_at   TEXT,                   -- 上次衰减的时间（衰减的积分基线）
  resurface_count INTEGER NOT NULL DEFAULT 0,
  archived_at     TEXT,                   -- 冷层标记：冷但未遗忘，检索可召回
  -- 逐条记忆的稳定性（天，v12；A4 起它同时是**热度衰减的半衰期**）。
  -- FSRS/DSR：retrievability = 0.5^(age/stability)；被想起且有下文 → ×1.5，无下文 → ×1.15。
  -- 衰减（consolidation._decay）读它：stability=30 与全局 decay.half_life_hours 重合；
  -- 被读一次 → ×1.6（上限 365，kernel._touch），读得越多掉得越慢。
  stability       REAL NOT NULL DEFAULT 30.0,
  -- 情绪脱钩（v22，G3）：REM 相每次 +0.15，上限 0.8。
  -- 有效情绪价 = stance_valence × (1 − detach)：内容保留、电荷下降。
  -- 为什么加在 heat 上而不改 raw：铭文永不被改写（对接方案 §4.2 G3）。
  detach          REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_heat_score ON heat(score DESC);

-- journal: 审计。每一次写操作都留痕，永不删除。
CREATE TABLE IF NOT EXISTS journal (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  at      TEXT NOT NULL,
  op      TEXT NOT NULL,
  tbl     TEXT NOT NULL,
  row_id  TEXT,
  before  TEXT,
  after   TEXT,
  actor   TEXT NOT NULL DEFAULT 'kernel',
  -- 哈希链：每条记录指向上一条的 hash。改任何一条，后面全部对不上。
  -- 这不是"上链"，是**本地可验证的只追加日志**（同 Certificate Transparency 的思路）。
  prev_hash TEXT,
  hash      TEXT
);
CREATE INDEX IF NOT EXISTS ix_journal_at ON journal(at);

-- ---------- 派生 ----------
-- digest: 层次摘要（巩固产物）。level 1=周 2=月 3=年。
-- sources 记录它由哪些 raw 压成 —— 摘要可重建、可追溯，原文永远是权威。
CREATE TABLE IF NOT EXISTS digest (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  period     TEXT NOT NULL,
  level      INTEGER NOT NULL DEFAULT 1,
  kind       TEXT NOT NULL DEFAULT 'weekly',
  body       TEXT NOT NULL,
  sources    TEXT NOT NULL DEFAULT '[]',
  -- reps：代表条目 id（摘要正文里列出来的那几条）。
  -- 检索时只注入这几条，不是全部 sources —— 否则一次月摘要会把 300 条
  -- 一股脑塞进候选集，把 top-k 变成"那个月发生了什么"。
  reps       TEXT NOT NULL DEFAULT '[]',
  -- vec：摘要自己的向量。摘要层要能按语义检索，否则"那阵子"这种
  -- 没有具体词项的查询永远进不来（见 README §检索 ③）。
  vec        BLOB,
  built_at   TEXT NOT NULL,
  superseded_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_digest_live ON digest(period, level) WHERE superseded_at IS NULL;

-- idx_digest_fts: 摘要层的倒排索引。
-- 独立表（不是 external content）因为 digest 是派生表、条数很少，
-- 显式维护比挂四个触发器更好懂；重建时整表重灌。
CREATE VIRTUAL TABLE IF NOT EXISTS idx_digest_fts USING fts5(tsv, tokenize='unicode61');

-- task_queue: 异步索引队列（encode 不等待索引）
CREATE TABLE IF NOT EXISTS task_queue (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  kind       TEXT NOT NULL,
  payload    TEXT NOT NULL,
  enqueued_at TEXT NOT NULL,
  started_at TEXT,
  done_at    TEXT,
  attempts   INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  -- 租约：多进程/多线程抢同一批任务时，原子占位防止重复处理。
  -- 实测过没有它的时候：4 线程做 299 条的活（只需 100），结果对但白烧 2/3 算力。
  -- 学 Codex 的 jobs 表（worker_id / ownership_token / lease_until）。
  worker_id       TEXT,
  ownership_token TEXT,
  lease_until     TEXT
);
CREATE INDEX IF NOT EXISTS ix_queue_pending ON task_queue(kind, done_at) WHERE done_at IS NULL;

-- alias_names（v8）：名字别名注册表——「老张」与「张伟」指同一人。
-- 与 idx_edge 是两个东西：那个管**条目**之间的边，这个管**称呼**之间的指向。
-- 置信度分层：explicit（用户亲口说）参与检索扩展；rule（语言规则推测）只做候选，
-- 永不自动合并——conjunction error 是海马联合编码的必然代价，系统不该模仿它的错误。
CREATE TABLE IF NOT EXISTS alias_names (
  variant    TEXT NOT NULL,          -- 别称（老张）
  canonical  TEXT NOT NULL,          -- 正名（张伟）
  confidence REAL NOT NULL DEFAULT 1.0,
  source     TEXT NOT NULL DEFAULT 'explicit',   -- explicit / rule
  at         TEXT NOT NULL,
  PRIMARY KEY (variant, canonical)
);

-- kv: 内核元数据（schema 版本、调度水位、可调参数）
CREATE TABLE IF NOT EXISTS kv (
  k TEXT PRIMARY KEY,
  v TEXT NOT NULL
);

-- ---------- 4. 工作记忆（schema v6）----------
-- 人脑的工作记忆只有约 4 个槽（Cowan 2001），几十秒到几分钟就散。
-- 它不是"最近看过的列表" —— 那是日志；它是**此刻还活跃着的东西**，
-- 所以故意小、故意会过期、满了就挤掉最旧的。
-- 为什么需要：没有它，每次检索都是失忆状态下的第一次检索，
-- 系统就无法回答"那篇呢"这种依赖上文的问题。
CREATE TABLE IF NOT EXISTS wm (
  slot    INTEGER PRIMARY KEY,        -- 0..3，固定四槽
  raw_id  TEXT,                       -- 槽里装的东西（可空）
  topic   TEXT,                       -- 它是被什么线索带进来的
  at      TEXT NOT NULL,
  touched INTEGER NOT NULL DEFAULT 1  -- 被再次碰到就留下
);

-- ---------- 5. 前瞻记忆（schema v6）----------
-- "记住要去记住"。人脑里它与情景记忆是分开的（Burgess 的 gateway 假说），
-- 而日常记忆抱怨里它排第一 —— 不是忘了事，是忘了"该做"。
-- 记忆系统普遍只做"过去"，这一张表补的是"将来"。
CREATE TABLE IF NOT EXISTS intent (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  what        TEXT NOT NULL,
  due_at      TEXT,                   -- 时间触发
  on_topic    TEXT,                   -- 话题触发：再聊到这个就提醒
  raw_id      TEXT,                   -- 由哪条记忆引出（可空）
  created_at  TEXT NOT NULL,
  done_at     TEXT,
  cancelled_at TEXT,
  last_noticed_at TEXT,
  -- 自主性 v2（2026-11-25）：目标栈层级 + 完成判据
  parent      INTEGER,                -- 上级意图/目标 id（NULL=顶层）
  level       INTEGER DEFAULT 0,      -- 0 大目标 / 1 子目标 / 2 微目标
  kind        TEXT DEFAULT 'check',   -- check|goal|sub|micro|rehearse
  falsifier   TEXT                    -- 完成判据（可核查，熔断校验）
);
CREATE INDEX IF NOT EXISTS ix_intent_open ON intent(done_at, cancelled_at);

-- feedback: 用户亲口说"这条我用了" / "这条不对"。
-- 全库唯一**真实标签**的来源 —— 其余样本都是系统自己出的题。
-- 为什么单独一张表：它既不是记忆（不改 raw），也不是热度（不是被动提取），
-- 它是"人对检索结果的裁决"，训练和评估都要用，但不能污染任何既有语义。
CREATE TABLE IF NOT EXISTS feedback (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  raw_id    TEXT NOT NULL,
  query     TEXT NOT NULL DEFAULT '',
  kind      TEXT NOT NULL DEFAULT 'used',   -- used | wrong
  at        TEXT NOT NULL,
  note      TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_feedback ON feedback(raw_id, query, kind);
CREATE INDEX IF NOT EXISTS ix_feedback_kind ON feedback(kind, at);

-- ---------- 6. 抽象层（schema v13）----------
-- 从 N 条同类条目抽出的**公共槽位结构**。为什么不是摘要：
-- 摘要回答"这些条目说了什么"，schema 回答"这类事长什么样"。
-- slots 存三类约束（Gentner 1983 结构映射 / Spens & Burgess 2023 生成式图式）：
--   fixed  {token: support}      多数成员共有的结构词（模板的骨架）
--   var    {context: [value...]} 变异值，按"前一个可变词"分组（无句法分析器时的最简对齐）
--   invariants [[token...]...]   频繁序列模式（PrefixSpan），约束先后关系
-- members 是证据引用 —— 每个 schema 必须能反查到原文（对接方案验收 T3）。
-- counter 是同 scope 内结构不符的条目数，用于过度归纳监控（>20% 降权）。
CREATE TABLE IF NOT EXISTS schema_node (
  id          TEXT PRIMARY KEY,      -- sha16(scope_key)
  scope_key   TEXT NOT NULL,         -- 抽取范围（如 project:星火 / auto:报价）
  slots       TEXT NOT NULL,         -- JSON: {fixed, var, invariants}
  members     TEXT NOT NULL,         -- JSON: [raw_id...] 支撑条目
  support     INTEGER NOT NULL,      -- 成员数
  counter     INTEGER DEFAULT 0,     -- 反例数（过度归纳监控）
  confidence  REAL NOT NULL,
  -- v28：父图式指针（嵌套）。split 落笔时给子图式写；NULL=顶层。
  -- 合并时被吸收方的子节点 repoint 到存活者，树不断链。
  parent_id   TEXT,
  -- v37：图式按世界分区（换世界不串；历史行为 'legacy'）
  world_id    TEXT NOT NULL DEFAULT 'legacy',
  created_at  TEXT, updated_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_schema_scope ON schema_node(scope_key);

-- ---------- 7. 预测与对账（schema v14，阶段2）----------
-- 为什么单独一张表：检索永远"对"（它只还给你说过的话），预测会**错**，
-- 而且错了要能知道——这是"思考"和"查表"的分水岭。
-- horizon/falsifier **不许为空**：说不出"什么时候能知道错、怎么算错"的预测，
-- 只是自我感动（对接方案第七节"预测自证"风险）。
-- 状态机：open → hit / miss / void（void = 到期无外部裁决，不算命中）。
-- 对账只认外部证据（日历、人点"对/错"），系统不给自己判卷。
CREATE TABLE IF NOT EXISTS prediction (
  id         TEXT PRIMARY KEY,
  claim      TEXT NOT NULL,
  category   TEXT NOT NULL DEFAULT '',   -- 分类别报命中率用（不报总分）
  basis      TEXT NOT NULL DEFAULT '[]', -- JSON: 依据的 raw_id / schema_id / edge
  horizon    TEXT NOT NULL,              -- 什么时候能知道对错（ISO 时间，不许为空）
  falsifier  TEXT NOT NULL,              -- 怎么算错（不许为空）
  confidence REAL NOT NULL,              -- 登记时的把握（0..1），对账后用来校准
  status     TEXT NOT NULL DEFAULT 'open',   -- open/hit/miss/void
  outcome    TEXT,                       -- 裁决说明（外部证据/备注）
  -- v29：预测时所处的状态（转移预测的来源线程）——按状态做漂移归因与置信收缩
  from_state TEXT NOT NULL DEFAULT '',
  settled_at TEXT, created_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_pred_open ON prediction(status, horizon);

-- ---------- 8. 发散候选池（schema v15，阶段3）----------
-- 空闲重组的产物：**候选**，不是结论。有 TTL，不清理三天就变垃圾场。
-- score 是生成器的分（只用于排序）；采纳/拒绝**只来自外部裁决**——
-- 生成器和评估器不能同源，否则是自嗨（D6 / Beaty 2015 的生成-评估耦合）。
CREATE TABLE IF NOT EXISTS hypothesis (
  id         TEXT PRIMARY KEY,
  claim      TEXT NOT NULL,
  parents    TEXT NOT NULL,             -- JSON: 来自哪几条（raw_id / schema_id）
  score      REAL NOT NULL,
  status     TEXT NOT NULL DEFAULT 'candidate',  -- candidate/accepted/rejected/expired
  note       TEXT,                      -- 采纳/拒绝的理由（拒绝也要留痕）
  created_at TEXT, expires_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_hyp_open ON hypothesis(status, expires_at);

-- ---------- 9. 当下情境（schema v16，阶段6）----------
-- 每条情境一个槽（person:张伟 / project:星火 / topic:预算），按半衰 6 小时衰减。
-- 为什么不是"最近看过的列表"：那是日志。这是**此刻还活跃着的上下文**，
-- 检索读它做偏置——同一句话在"正在谈星火"和"正在谈青松"下该想起不同的东西。
-- 与 wm（四槽工作记忆）分工：wm 记"在想哪几条"，context_slot 记"身在哪个局面"。
-- key 唯一（upsert 语义）；weight<0.02 由 tick 归零，不物理删（状态层不许抹）。
CREATE TABLE IF NOT EXISTS context_slot (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  key        TEXT NOT NULL UNIQUE,
  weight     REAL NOT NULL,
  source     TEXT,                     -- encode / recall / intend / manual
  updated_at TEXT NOT NULL
);

-- ---------- 10. 重构痕迹（schema v17，阶段7）----------
-- 重构式回忆：每次取用把索引往 schema 拉一点（细节丢、结构留），
-- **raw.body 永不改写**；改的只有可重建层 idx_chunk（rebuild 会还原）。
-- 不可重建（记录了"记忆被改成什么样"的过程）→ 必须进备份。
-- delta = {detail_loss, core_gain, schema_pull}；before/after 只存摘要级 diff。
CREATE TABLE IF NOT EXISTS memory_trace (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  raw_id  TEXT NOT NULL,
  at      TEXT NOT NULL,
  delta   TEXT NOT NULL,
  before  TEXT,
  after   TEXT,
  mode    TEXT                       -- recall / idle / consolidate
);
CREATE INDEX IF NOT EXISTS ix_trace_raw ON memory_trace(raw_id, at);

-- ---------- 11. 空闲活动（schema v18，阶段8）----------
-- 三种模式的运行日志：diverge（发散）/ consolidate（整理）/ ruminate（反刍）。
-- 为什么必须落表：反刍的止损（同簇 ≤3 次）靠它审计 —— 没有账本，"想了一整晚"
-- 和"想了两分钟"无法区分。stop_reason 是止损依据，空着就是耍赖。
CREATE TABLE IF NOT EXISTS idle_run (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  at          TEXT NOT NULL,
  mode        TEXT NOT NULL,           -- diverge / consolidate / ruminate
  cluster     TEXT,                    -- 反刍的簇标识（同簇 ≤3 次止损）
  target      TEXT,                    -- 这次想的是哪一件（议程去重用，v23）
  seconds     REAL,
  produced    INTEGER DEFAULT 0,
  accepted    INTEGER DEFAULT 0,
  stop_reason TEXT
);
CREATE INDEX IF NOT EXISTS ix_idle_mode ON idle_run(mode, at);

-- ---------- 12. 每日认知预算（schema v19，阶段9）----------
-- 每个认知动作（检索/预演/发散/反刍）都要扣费；超支就降级，不偷偷透支。
-- 为什么"预算"能防跑飞：没有成本，预演会无限展开（推理越多越"显得努力"）；
-- 有了预算，多想的每一步都要说明值不值（think_cost = 不确定性 × 后果）。
CREATE TABLE IF NOT EXISTS budget_day (
  day       TEXT PRIMARY KEY,          -- YYYY-MM-DD
  spent     REAL NOT NULL DEFAULT 0,
  cap       REAL NOT NULL,
  breakdown TEXT NOT NULL DEFAULT '{}' -- JSON: {recall, simulate, diverge, ruminate}
);

-- ---------- 13. 选择记录（schema v20，阶段11）----------
-- Go/NoGo 的账本：每次决策记下候选、否决原因、冷却依据。
-- 为什么必须落表：冷却（连续两次不同选）只能靠历史判断，
-- 没有账本，"上次选了它"就成了内存里的一句话，进程一重启就忘。
CREATE TABLE IF NOT EXISTS choice_log (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  at        TEXT NOT NULL,
  action    TEXT NOT NULL,
  group_key TEXT,                    -- 互斥组（同组只能选一个）
  value     REAL,                    -- 诱人度
  conflict  REAL,                    -- 冲突度（Go/NoGo 的依据）
  score     REAL,
  outcome   TEXT NOT NULL            -- chosen / vetoed
);
CREATE INDEX IF NOT EXISTS ix_choice_at ON choice_log(at, action);

-- ---------- 14. 他人模型（schema v21，阶段12 / G5）----------
-- 不是"关于他的事实"，是"他会怎么反应"的预测器。
-- traits = {在意: [...], 忌讳: [...], 答应过: [...]}，每条都来自判断/前瞻记忆。
-- confidence 随条目数上升、**随时间下降**（人的判断会过时）——读时折扣，不写死。
CREATE TABLE IF NOT EXISTS person_model (
  name        TEXT PRIMARY KEY,
  traits      TEXT NOT NULL,
  confidence  REAL NOT NULL,
  based_on    INTEGER NOT NULL,
  updated_at  TEXT NOT NULL
);

-- ---------- 15. 影子预测（schema v24，学习 L0.5）----------
-- 数据流自带标签：写下一条，就是对上一条的裁决。影子预测把这件事自动化：
-- 写入时预测"接下来会写什么"，下一条到来时算命中并产生 RPE。
-- 为什么**不**进 prediction 表：那是人对系统的承诺，要能被打脸、要被外部裁决；
-- 影子是自监督的统计信号，混进去会污染对账语义。
CREATE TABLE IF NOT EXISTS shadow_prediction (
  id         TEXT PRIMARY KEY,      -- sha16(prev_id)
  prev_id    TEXT NOT NULL,
  next_id    TEXT NOT NULL,
  top3       TEXT NOT NULL,         -- JSON [{id,body,p}]
  hit        INTEGER,               -- 1 命中 / 0 未命中
  rank       INTEGER,               -- 命中在第几名（0 = 未中）
  rpe        REAL,                  -- 命中 +，落空 −
  basis      TEXT,                  -- JSON：当时用了哪些边/schema（归因用）
  source     TEXT DEFAULT 'rule',   -- rule | w（W 的影子行）
  latency_ms INTEGER,               -- W 前向耗时
  prev_slots TEXT,                  -- 适配器输入槽位（稀疏 JSON，可反训）
  pred_slots TEXT,                  -- W 预测的下一槽位
  next_slots TEXT,                  -- 实际下一槽位（唯一允许作标签）
  action     TEXT,                  -- 动作原文（反训要）
  sem        TEXT,                  -- [effect, selector, arg]
  world      TEXT,                  -- 世界 id
  created_at TEXT, settled_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_shadow_open ON shadow_prediction(settled_at);

-- ---------- 16. 策略学习（schema v26，L3）----------
-- "怎么想"本身要被学：阈值/深度/宽度不该由人拍死。
-- 三个离散策略臂 + UCB1：每次思考抽一个臂，7 天后按"有没有产出被采纳"给奖励。
-- 为什么离散而不是连续调参：连续调参在几十个样本上必然过拟合；三档先能分出高下。
CREATE TABLE IF NOT EXISTS policy_arm (
  name   TEXT PRIMARY KEY,
  pulls  INTEGER NOT NULL DEFAULT 0,
  reward REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS policy_run (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  at         TEXT NOT NULL,
  arm        TEXT NOT NULL,
  run_id     INTEGER,
  reward     REAL,
  settled_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_policy_open ON policy_run(settled_at, at);

-- ---------- 17. 线程/阶段转移计数（schema v27，学习 L0.5-v2）----------
-- 影子预测 v2：不猜"下一句原文"（实测不可学），猜**下一句属于哪个线程的哪个阶段**。
-- 每条 temporal 边就是一次观察：(A 的状态) → (B 的状态)，计数即参数。
-- 拉普拉斯平滑让冷启动有均匀先验；learn.on=0 时冻结计数（负对照用）。
CREATE TABLE IF NOT EXISTS state_transition (
  from_key   TEXT NOT NULL,
  to_key     TEXT NOT NULL,
  n          INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT,
  PRIMARY KEY (from_key, to_key)
);

-- ---------- 19. 因果检验（schema v30，阶段31：干预式反事实）----------
-- 可重建层：全部信息来自 raw，丢了可重算。
-- 借 DoWhy（MIT）四步协议的判据：model→estimate→**refute**——
-- 安慰剂反证（处置换成无关词，效应必须归零）不通过就拒绝声称因果。
-- 阶梯（Pearl 2009）：本表存 L1 观察性证据；L2 干预走 prediction 自然实验；
-- L3 反事实是消融推演（标注"模型推演"，不是事实）。
CREATE TABLE IF NOT EXISTS cause_test (
  id          TEXT PRIMARY KEY,
  act         TEXT NOT NULL,        -- 行动对象（做了什么，"行为词:对象词"）
  outcome     TEXT NOT NULL,        -- 结果词
  window_h    REAL NOT NULL,        -- 结果窗口（小时）
  n_with      INTEGER NOT NULL,     -- 做了的窗口数
  n_with_o    INTEGER NOT NULL,     -- 其中出现结果的窗口数
  n_without   INTEGER NOT NULL,     -- 没做的窗口数
  n_without_o INTEGER NOT NULL,     -- 其中出现结果的窗口数
  p_with      REAL NOT NULL,        -- 拉普拉斯平滑后
  p_without   REAL NOT NULL,
  ate         REAL NOT NULL,        -- p_with - p_without（平均效应估计）
  lift        REAL NOT NULL,        -- p_with / p_without
  placebo_ate REAL NOT NULL,        -- 安慰剂反证：无关词的效应（应≈0）
  verdict     TEXT NOT NULL,        -- candidate / no-evidence / insufficient
  basis       TEXT NOT NULL DEFAULT '[]',  -- 证据条目 raw id（可反查）
  created_at  TEXT NOT NULL,
  UNIQUE(act, outcome, window_h)    -- 同一对同窗口只留最新一次检验
);

-- ---------- 20. 结构原语（schema v31，阶段32：组合性与学会学习）----------
-- 可重建层：从 schema_node 的 fixed 骨架 + 成员原文里挖出的**有序**片段，
-- 出现在 ≥2 个不同图式里 = 被复用的子结构（Lake 要素③组合性的最小证据）。
-- 用途：跨域组合（compose）的锚点、少样本新域的迁移先验（transfer）。
CREATE TABLE IF NOT EXISTS primitive (
  key        TEXT PRIMARY KEY,   -- 片段（空格连接的有序 token）
  tokens     TEXT NOT NULL,      -- json 数组（保序）
  df         INTEGER NOT NULL,   -- 出现在几个图式里
  scopes     TEXT NOT NULL,      -- json 数组（哪些图式，可反查）
  support    INTEGER NOT NULL,   -- 成员句覆盖总数
  updated_at TEXT
);

-- ---------- 21. n-gram 计数（schema v32，阶段33：路径①信息论语言模型）----------
-- 可重建层：从 raw 的 token 序列全量重建（train）或增量（observe）。
-- 插值绝对折扣（Chen & Goodman 1999）：P_n = max(c-D,0)/c(ctx) + λ·P_{n-1}，
-- D 由计数统计估（N1/(N1+2N2)），阶数与权重用**留出困惑度**选，不手调。
CREATE TABLE IF NOT EXISTS ngram (
  ord        INTEGER NOT NULL,   -- 1=unigram, 2=bigram, 3=trigram
  ctx        TEXT NOT NULL,      -- 前缀（空格连接；unigram 为 ''）
  tok        TEXT NOT NULL,
  n          INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT,
  PRIMARY KEY (ord, ctx, tok)
);

-- ---------- 22. BPE 合并规则（schema v33，阶段36：真正的子词单元）----------
-- 可重建层：从 raw 语料学出来的 merge 序列（Sennrich 2016 BPE 的最小核心）。
-- rank 小的先合并；编码时按 rank 顺序贪心应用。decode = 拼接。
CREATE TABLE IF NOT EXISTS bpe_merge (
  rank INTEGER PRIMARY KEY,
  a    TEXT NOT NULL,
  b    TEXT NOT NULL
);

-- ---------- 23. 自传体章节（schema v34，阶段37：我是谁的故事线）----------
-- 可重建层：从 raw 的时间序 + 主题签名 + 情绪价 + 规则卡/裁决账本重排。
-- 章 = 主题相似的连续时间窗合并；转折点 = 主题切换 / 情绪落差。
-- summary 的每个数字都来自统计，basis 指回条目（叙事不许编造）。
CREATE TABLE IF NOT EXISTS self_chapter (
  idx      INTEGER PRIMARY KEY,
  start_at TEXT NOT NULL,
  end_at   TEXT NOT NULL,
  days     REAL NOT NULL,
  n        INTEGER NOT NULL,
  topics   TEXT NOT NULL,      -- json：本章主题词 top3
  v_start  REAL,
  v_end    REAL,
  rules    INTEGER NOT NULL DEFAULT 0,
  hit      INTEGER NOT NULL DEFAULT 0,
  settled  INTEGER NOT NULL DEFAULT 0,
  basis    TEXT NOT NULL DEFAULT '[]',
  summary  TEXT NOT NULL,
  built_at TEXT NOT NULL
);

-- ---------- 24. 承诺（schema v35，阶段38："我想要"的最小兑现）----------
-- 与 intent 的分工：intent 是"事情要办"（事务性）；promise 是"我答应了"（身份性）——
-- 承诺撤销必须留理由（不许悄悄消失），到期必提（tier0，不被新张力挤掉）。
CREATE TABLE IF NOT EXISTS promise (
  id         TEXT PRIMARY KEY,
  what       TEXT NOT NULL,
  to_who     TEXT NOT NULL DEFAULT 'self',   -- self=对自己；否则是对方名字
  due_at     TEXT,
  made_at    TEXT NOT NULL,
  source     TEXT,                              -- 来源（对话/条目 id，可反查）
  status     TEXT NOT NULL DEFAULT 'open',      -- open/done/dropped
  done_at    TEXT,
  dropped_reason TEXT,
  reminded_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_promise_open ON promise(status);


-- ---------- v36 Engram 状态分配（内容×状态；幂等 id 不变）----------
CREATE TABLE IF NOT EXISTS engram_state (
  raw_id     TEXT NOT NULL,
  state_hash TEXT NOT NULL,
  valence    REAL,
  arousal    REAL,
  at         TEXT NOT NULL,
  PRIMARY KEY(raw_id, state_hash)
);


-- ---------- v37 概念层（方案 9.2：从经历里长出"词是什么"）----------
-- 为什么不是词典：词典是别人给的；概念必须是**他自己**从实例里归纳出来的。
-- 每个概念都挂证据（成员 raw_id）、反例计数、置信度；情绪是成员的唤醒度
-- 加权（一个词"扎不扎人"由它的实例决定）。判据：删记忆 → 概念必须消散。
CREATE TABLE IF NOT EXISTS concept (
  id         TEXT PRIMARY KEY,           -- sha16(world|key)
  world_id   TEXT NOT NULL DEFAULT 'trading',
  key        TEXT NOT NULL,              -- 词本身（2-4 字/英文词）
  gloss      TEXT,                       -- 可以空：零 LLM 不造句典释义
  support_n  INTEGER NOT NULL DEFAULT 0, -- 成员数
  counter_n  INTEGER NOT NULL DEFAULT 0, -- 反例数
  confidence REAL NOT NULL DEFAULT 0.0,
  affect     REAL,                       -- 成员平均唤醒度（扎不扎人）
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE(world_id, key)
);
CREATE INDEX IF NOT EXISTS ix_concept_key ON concept(world_id, key);

CREATE TABLE IF NOT EXISTS concept_member (
  concept_id TEXT NOT NULL,
  raw_id     TEXT NOT NULL,
  w          REAL NOT NULL DEFAULT 1.0,  -- 归属度（0.35..1）
  role       TEXT NOT NULL DEFAULT 'member',  -- member|boundary（边界样本）
  at         TEXT NOT NULL,
  PRIMARY KEY (concept_id, raw_id)
);
CREATE INDEX IF NOT EXISTS ix_cm_raw ON concept_member(raw_id);

CREATE TABLE IF NOT EXISTS concept_rel (
  id         TEXT PRIMARY KEY,           -- sha16(a|pred|b)
  world_id   TEXT NOT NULL DEFAULT 'trading',
  a_id       TEXT NOT NULL,
  b_id       TEXT NOT NULL,
  pred       TEXT NOT NULL DEFAULT 'co', -- co=共现 / before=顺序 / cause=候选因果
  n          INTEGER NOT NULL DEFAULT 0, -- 观测次数
  placebo    INTEGER NOT NULL DEFAULT 0, -- 安慰剂基线（随机配对的中位共现）
  confidence REAL NOT NULL DEFAULT 0.0,
  at         TEXT NOT NULL,
  UNIQUE(a_id, b_id, pred)
);
CREATE INDEX IF NOT EXISTS ix_crel_a ON concept_rel(a_id);

-- 因果边（A2，2026-11-28）：相邻句对的显式因果（conf 0.8）/转折（0.5）。
-- 可重建层：全部能从 raw 的句子顺序重新抽出；UNIQUE 幂等。
CREATE TABLE IF NOT EXISTS causal_edge (
  id         TEXT PRIMARY KEY,           -- sha16("ce|src|dst|marker")
  src_id     TEXT NOT NULL,              -- 原因句（或转折前句）
  dst_id     TEXT NOT NULL,              -- 结果句（或转折后句）
  marker     TEXT NOT NULL,              -- 所以/因此/因为/但是…
  kind       TEXT NOT NULL DEFAULT 'cause',
  confidence REAL NOT NULL DEFAULT 0.8,
  at         TEXT NOT NULL,
  UNIQUE(src_id, dst_id, marker)
);
CREATE INDEX IF NOT EXISTS ix_cedge_src ON causal_edge(src_id);
CREATE INDEX IF NOT EXISTS ix_cedge_dst ON causal_edge(dst_id);

-- 经验三元组（A1，2026-11-28）：词↔动作↔结果。可重建层。
CREATE TABLE IF NOT EXISTS word_act_result (
  term       TEXT NOT NULL,              -- 结算窗口内他说过的词（双字组）
  affordance TEXT NOT NULL,              -- 刚执行的动作 id
  world      TEXT NOT NULL DEFAULT 'trading',
  reward_sum REAL NOT NULL DEFAULT 0.0,
  n          INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL,
  PRIMARY KEY(term, affordance, world)
);
CREATE INDEX IF NOT EXISTS ix_war_term ON word_act_result(term);

-- journal 归档锚点（D4，2026-11-28）：冷段进 journal_arc_YYYYMM 后，
-- 这里留 Merkle 锚点（段首 prev / 段尾 hash / 行数），跨表连续可校验。
CREATE TABLE IF NOT EXISTS chain_anchor (
  id         TEXT PRIMARY KEY,
  table_name TEXT NOT NULL,
  first_id   INTEGER NOT NULL,
  last_id    INTEGER NOT NULL,
  n          INTEGER NOT NULL,
  head_prev_hash TEXT,
  tail_hash  TEXT,
  at         TEXT NOT NULL
);

-- 联想层（规模演进 E1，2026-11-28，schema v41）
-- assoc_code：cleanup 表——每条 raw 的稀疏码（int32 数组），确定性、可由 idx_chunk 向量重算。
-- gate = 写入时的三因子门控（新奇度 + 唤醒度），重放按它复现。
CREATE TABLE IF NOT EXISTS assoc_code (
  raw_id TEXT PRIMARY KEY,
  bits   BLOB NOT NULL,
  gate   REAL NOT NULL DEFAULT 1.0,
  at     TEXT NOT NULL
);
-- assoc_w：快权重 W（4096² uint8）的 checkpoint。W 依赖写入顺序与门控历史，
-- 不可重建——夜班落一次 + 每 N 次写入落一次；不塞 kv.v（16.8 MB 不该进 kv）。
CREATE TABLE IF NOT EXISTS assoc_w (
  id     INTEGER PRIMARY KEY CHECK(id=1),
  w      BLOB NOT NULL,
  writes INTEGER NOT NULL DEFAULT 0,
  scaled INTEGER NOT NULL DEFAULT 0,
  at     TEXT NOT NULL
);

-- 温层（E4b · I1，schema v42）：raw 级邻接。位级一对要 6400 格，raw 级一对
-- 只占一行（约 40B）——这是 10⁷ 对能落地的形态。热层管模式完成，温层管关系不丢。
CREATE TABLE IF NOT EXISTS assoc_warm (
  a  TEXT NOT NULL,
  b  TEXT NOT NULL,
  w  INTEGER NOT NULL DEFAULT 1,
  at TEXT NOT NULL,
  PRIMARY KEY(a,b)
);
-- 经历块（E4b · I4）：≤10 条一个 VSA 超向量（置换+捆绑），成员表反查片段。
CREATE TABLE IF NOT EXISTS assoc_episode (
  ep_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  members TEXT NOT NULL,
  hv      BLOB NOT NULL,
  at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS assoc_ep_member (
  raw_id TEXT PRIMARY KEY,
  ep_id  INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_assoc_warm_b ON assoc_warm(b);

-- 经历账本（M0，2026-12-01）：**派生层**，可 DROP 重建；写者只有 cycle。
-- 与 raw 的分工：raw 是"他听到/看到的世界"，experience 是"他做过什么、
-- 预期什么、结果如何"——睡眠重放、转移学习、命题问答都读它。
CREATE TABLE IF NOT EXISTS experience (
  id            TEXT PRIMARY KEY,
  at            TEXT NOT NULL,
  stream        TEXT DEFAULT '',
  seq           INTEGER DEFAULT 0,
  type          TEXT DEFAULT '',
  episode       TEXT DEFAULT '',
  step          INTEGER DEFAULT 0,
  world         TEXT DEFAULT '',
  world_version TEXT DEFAULT '',
  source        TEXT DEFAULT '',
  activity      TEXT,
  action        TEXT,
  action_args   TEXT DEFAULT '{}',
  outcome       TEXT,
  situation     TEXT,
  observation   TEXT,
  next_state    TEXT DEFAULT '',
  mode          TEXT DEFAULT '',
  why           TEXT DEFAULT '',
  predicted     REAL,
  actual        REAL,
  surprise      REAL,
  reward        REAL,
  confidence    REAL,
  stage         INTEGER DEFAULT 0,
  feature_key   TEXT DEFAULT '',
  body          TEXT DEFAULT '{}',
  social        TEXT DEFAULT '{}',
  language      TEXT DEFAULT '',
  causation_id  TEXT DEFAULT '',
  correlation_id TEXT DEFAULT '',
  learn         TEXT DEFAULT '',
  settled_at    TEXT,
  meta          TEXT DEFAULT '{}',
  situation_key TEXT DEFAULT '',
  reward_signal REAL,
  -- schema v45（§11）：统一 TransitionRecord 四列
  command_id    TEXT DEFAULT '',
  delay_ticks   INTEGER DEFAULT 0,
  provenance    TEXT DEFAULT 'self_exp',
  telemetry     BLOB
);
CREATE INDEX IF NOT EXISTS idx_exp_stream   ON experience(stream, seq);
CREATE INDEX IF NOT EXISTS idx_exp_episode  ON experience(episode, step);
CREATE INDEX IF NOT EXISTS idx_exp_activity ON experience(activity, seq);
CREATE INDEX IF NOT EXISTS idx_exp_type     ON experience(type, seq);
CREATE INDEX IF NOT EXISTS idx_exp_settled  ON experience(settled_at);

-- 上网阅读（2026-12-01）：网页不是亲历；claim 带出处/可信度，可被取代。
-- 三层：experience(type='web.visit') 是经历；web_claim 是信念；source_trust 是来源。
CREATE TABLE IF NOT EXISTS web_claim (
  id            TEXT PRIMARY KEY,
  visit_id      TEXT DEFAULT '',
  claim         TEXT NOT NULL,
  url           TEXT DEFAULT '',
  domain        TEXT DEFAULT '',
  confidence    REAL DEFAULT 0.5,
  trust         REAL DEFAULT 0.5,
  at            TEXT DEFAULT '',
  superseded_by TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS source_trust (
  domain      TEXT PRIMARY KEY,
  trust       REAL NOT NULL DEFAULT 0.5,
  n           INTEGER NOT NULL DEFAULT 0,
  corrections INTEGER NOT NULL DEFAULT 0,
  last_at     TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_web_claim_url    ON web_claim(url);
CREATE INDEX IF NOT EXISTS ix_web_claim_domain ON web_claim(domain);

-- ---------- v44 合入：原 8 张运行期派生表（各模块仍保留幂等 _ensure()）----------

-- 动作→结果统计因果边（cause_journal.py）
CREATE TABLE IF NOT EXISTS journal_cause (
  id         TEXT PRIMARY KEY,
  src        TEXT NOT NULL,
  world      TEXT NOT NULL DEFAULT '',
  stage      INTEGER NOT NULL DEFAULT 0,
  action     TEXT NOT NULL DEFAULT '',
  outcome    TEXT NOT NULL DEFAULT '',
  n          INTEGER NOT NULL DEFAULT 0,
  hits       INTEGER NOT NULL DEFAULT 0,
  p          REAL,
  base_p     REAL,
  lift       REAL,
  conf       REAL,
  mean_r     REAL,
  first_at   TEXT,
  last_at    TEXT,
  updated_at TEXT,
  UNIQUE(src, world, stage, action, outcome)
);
CREATE INDEX IF NOT EXISTS idx_journal_cause_wa   ON journal_cause(world, action);
CREATE INDEX IF NOT EXISTS idx_journal_cause_conf ON journal_cause(conf DESC);
CREATE INDEX IF NOT EXISTS idx_journal_cause_lift ON journal_cause(lift DESC);

-- 决策账本（decision.py）
CREATE TABLE IF NOT EXISTS decision_log (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  at         TEXT NOT NULL,
  world      TEXT NOT NULL DEFAULT '',
  stage      INTEGER NOT NULL DEFAULT 0,
  episode    TEXT NOT NULL DEFAULT '',
  step       INTEGER NOT NULL DEFAULT 0,
  state_sig  TEXT NOT NULL DEFAULT '',
  chosen     TEXT NOT NULL DEFAULT '',
  source     TEXT NOT NULL DEFAULT '',
  read_value REAL,
  proposals  TEXT NOT NULL DEFAULT '[]',
  reward     REAL,
  settled_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_decision_log_at        ON decision_log(at);
CREATE INDEX IF NOT EXISTS idx_decision_log_episode   ON decision_log(episode);
CREATE INDEX IF NOT EXISTS idx_decision_log_source    ON decision_log(source, at);
CREATE INDEX IF NOT EXISTS idx_decision_log_world_src ON decision_log(world, source, at);

-- 局部线性参数巩固版本（param_consolidate.py）
CREATE TABLE IF NOT EXISTS param_version (
  name            TEXT NOT NULL,
  version         TEXT NOT NULL,
  algo            TEXT,
  blob            TEXT,
  train_refs      TEXT,
  train_refs_sha  TEXT,
  train_ref_count INTEGER,
  metrics         TEXT,
  created_at      TEXT,
  supersedes      TEXT,
  rolled_back     INTEGER NOT NULL DEFAULT 0,
  anchors         BLOB,
  holdout_ci      BLOB,
  PRIMARY KEY(name, version)
);

-- 成功轨迹技能库（skill.py）
CREATE TABLE IF NOT EXISTS skill (
  id          TEXT PRIMARY KEY,
  feature_key TEXT NOT NULL,
  state_sig   TEXT NOT NULL,
  action      TEXT NOT NULL,
  uses        INTEGER DEFAULT 0,
  wins        INTEGER DEFAULT 0,
  created_at  TEXT NOT NULL,
  updated_at  TEXT NOT NULL,
  UNIQUE(feature_key, state_sig, action)
);
CREATE INDEX IF NOT EXISTS idx_skill_lookup ON skill(feature_key, state_sig);

-- 慢皮层词权重通道（slow_cortex.py）
CREATE TABLE IF NOT EXISTS idx_term_weight (
  term       TEXT PRIMARY KEY,
  weight     REAL NOT NULL,
  support    INTEGER NOT NULL,
  updated_at TEXT NOT NULL
);

-- 策略臂选择账本（strategy.py）
CREATE TABLE IF NOT EXISTS strategy_arm (
  feature_key TEXT NOT NULL,
  mode        TEXT NOT NULL,
  pulls       INTEGER DEFAULT 0,
  wins        INTEGER DEFAULT 0,
  steps       INTEGER DEFAULT 0,
  updated_at  TEXT NOT NULL,
  PRIMARY KEY(feature_key, mode)
);

-- 外部任务表（task.py）
CREATE TABLE IF NOT EXISTS task (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  at         TEXT NOT NULL,
  by         TEXT NOT NULL DEFAULT 'user',
  text       TEXT NOT NULL,
  detail     TEXT,
  due_at     TEXT,
  status     TEXT NOT NULL DEFAULT 'pending',
  question   TEXT,
  decided_at TEXT,
  reason     TEXT,
  intent_id  INTEGER
);

-- 动作条件化转移表（transition.py）
CREATE TABLE IF NOT EXISTS wm_transition (
  world        TEXT NOT NULL DEFAULT '',
  state_key    TEXT NOT NULL,
  action       TEXT NOT NULL,
  next_counts  TEXT NOT NULL DEFAULT '{}',
  reward_sum   REAL NOT NULL DEFAULT 0,
  reward_n     INTEGER NOT NULL DEFAULT 0,
  n            INTEGER NOT NULL DEFAULT 0,
  surprise_ema REAL NOT NULL DEFAULT 0,
  last_at      TEXT NOT NULL DEFAULT '',
  sim_key      TEXT NOT NULL DEFAULT '',
  signal_sum   REAL NOT NULL DEFAULT 0,
  signal_n     INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (world, state_key, action)
);
CREATE INDEX IF NOT EXISTS idx_wm_transition_state ON wm_transition(state_key);


-- ========== schema v45（V2a 冻结，§11）：v4 内核持久化 ==========
-- 原型码本（槽桥；叠层不删库：分裂只改 state + parent）
CREATE TABLE IF NOT EXISTS v4_prototype (
  slot_id    TEXT PRIMARY KEY,
  kind       TEXT NOT NULL DEFAULT 'ent',
  parent_id  TEXT DEFAULT '',
  state      TEXT NOT NULL DEFAULT 'ACTIVE',
  centroid   BLOB,
  meta       TEXT DEFAULT '',
  scope_scar TEXT DEFAULT '',
  born_at    TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_v4_prototype_parent ON v4_prototype(parent_id);
-- 来源通道可靠度账本（空器官：初始中性 Beta(1,1)=0.5，按预测误差在线贝叶斯更新）
CREATE TABLE IF NOT EXISTS v4_channel_reliability (
  channel    TEXT PRIMARY KEY,
  alpha      REAL NOT NULL DEFAULT 1.0,
  beta       REAL NOT NULL DEFAULT 1.0,
  weight     REAL NOT NULL DEFAULT 0.5,
  updated_at TEXT NOT NULL
);
-- ② NARS 证据账（provenance 五档；internal_sim 不进 self_exp 由写入口守卫）
CREATE TABLE IF NOT EXISTS v4_evidence (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  claim_key  TEXT NOT NULL,
  provenance TEXT NOT NULL,
  f          REAL NOT NULL DEFAULT 0.0,
  c          REAL NOT NULL DEFAULT 0.0,
  stamp      TEXT DEFAULT '',
  src_ref    TEXT DEFAULT '',
  at         TEXT NOT NULL,
  w0         REAL NOT NULL DEFAULT 1.0
);
CREATE INDEX IF NOT EXISTS ix_v4_evidence_claim ON v4_evidence(claim_key, at);
-- 作用域伤疤（⑥/④ 用）
CREATE TABLE IF NOT EXISTS v4_scar (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  scope      TEXT NOT NULL,
  trigger    TEXT DEFAULT '',
  severity   REAL NOT NULL DEFAULT 0.0,
  epoch_id   INTEGER DEFAULT 0,
  created_at TEXT NOT NULL,
  retired_at TEXT
);
-- ④ 自指轨迹与拦截记录
CREATE TABLE IF NOT EXISTS v4_reflexive (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  tick    INTEGER NOT NULL DEFAULT 0,
  kind    TEXT NOT NULL,
  target  TEXT DEFAULT '',
  payload BLOB,
  at      TEXT NOT NULL
);
-- 异步因果绑定（只登记，延迟反馈按 command_id 归位）
CREATE TABLE IF NOT EXISTS v4_command (
  command_id TEXT PRIMARY KEY,
  issued_at  TEXT NOT NULL,
  z_t        BLOB,
  action_sem BLOB,
  z_hat      BLOB,
  sigma_hat  BLOB,
  status     TEXT NOT NULL DEFAULT 'OPEN',
  settled_at TEXT,
  feedback   BLOB
);
CREATE INDEX IF NOT EXISTS ix_v4_command_status ON v4_command(status, issued_at);
