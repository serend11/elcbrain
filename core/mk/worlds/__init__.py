"""世界注册表（C-2/C-3）：有哪些世界、各自的文件在哪。

加一个世界 = 在这个目录下写一个与 `trading.py` **同接口**的文件，然后在
REGISTRY 里登记一行。心智层（voice/goal/idle/…）永远不 import 这里的东西，
它只跟 `mk.world`（分派器）说话。

接口清单（每个世界文件必须提供，缺一项分派器转发时就会抛 AttributeError——
这是故意的：接口缺了要让缺失暴露，不许兜底）：
    常量      ACTIVITIES  CURRENCY  TOPICS
    现状      status(k)  read(k, topic)  count(k, days)  current_activity(k)
    事件      event_text(op, d)  events(k, since_id, limit)  event_feel(k, id)
              event_params(d)  event_result(d)  activity_events(k, limit)
    选择      affordances(k)  outcomes(k, limit)
    复盘      review(k)  attribution(k, ...)  trade_count(k, days)
              decision_ops()  decision_params()  param_units 表
              param_format(name, v)  act_label(act)  param_label(name)
              label(activity)  action_values(k, state)
              param_values(k, state, name)  param_values_all(k, name)
    运行      on(k)  beat(k)  fund(k, amount)  origin_story(k)
    词表      topics()  topic_marks()  vocabulary()
    可选      speak_note(k, text, kind=None)    # 没有就 skipped，不判红

标准话题 id（2026-11-26 封口测试后收紧）：`condition`（现状档位）、
`resource`（资源余量）、`activity`（活动/回合）。心智的 voice 按这三个 id
路由问句，所以**每个世界都必须提供**（可再加自己的扩展话题）。

返回形状（逐字段；封口测试抓过两次漂移，别再猜）：
    status      {"currency","balance","equity","daily_cost",
                 "activities":[活动id], "positions_n"/"holding": int}
    read        condition → {"value","level"(0..1),"range","holding"}
                resource  → {"amount","worth","buffer_days"|None}
                activity  → {"holding","amount","unit"}
                拿不到 → None（不返回散文）
    count       {"rounds","wins","net","unit"}；没有就 {}
    trade_count 与 count 同形（历史名字，保留别名）
    events      [{"id","kind"(cost|loss|gain|gift|dead),"at","text","data",
                  "delta","feel":{"dv","da","why"}}]，id 升序
    event_feel  {"id","kind","at","delta","feel"} | None
    activity_events [{"id","at","activity","delta"}]，id 升序、最后 N 条
    affordances [{"id","kind"(commit_resource|probe|withdraw|wait),
                  "exposure","reversible","latency","info_gain"}]，四量 0..1
                （reversible：1=完全可撤回、0=不可逆；**浮点，不是 bool**）
    outcomes    [{"id":"act:<动作名>","result","at","journal_id"}]
    attribution {"n","say"|None,"factors":[{"name","best","gap",...}],
                 "basis":[{"id"}]}——留痕不足时 say 必须 None（不编）
    review      {"trades","wins","losses","win_rate","avg_win","avg_loss",
                 "worst"…} 或 None
    fund        {"ok","amount","balance_after","text"}；失败 ok=False + why
    origin_story [(句子, 多少天前)]；句子由世界参数生成（房租/本金改了它就变）
    beat        这一拍的摘要 dict。affordance **只枚举不执行**——"选择→执行"
                的执行接口留待第 4 批计划树一起定（当前缺口，已记录）。
"""
from __future__ import annotations

# 世界 id → worlds/ 下的文件名。id 是 kv `world.id` 的取值。
REGISTRY = {
    "trading": "trading",
    "farm": "farm",
    "openra": "openra",
    "gomoku": "gomoku",
    "wordchain": "wordchain",
    "minecraft": "minecraft",
    "dungeon": "dungeon",
    "minesweeper": "minesweeper",
    "sokoban": "sokoban",
    "memory_pair": "memory_pair",
    "seq_spot": "seq_spot",
    "concept_sort": "concept_sort",
    # 2026-11-30：文本/博弈类五新游戏（训练 AI 决策，零 LLM）
    "cyoa": "cyoa",
    "timeline": "timeline",
    "twentyq": "twenty_q",
    "prisoner": "prisoner",
    "auction": "auction",
    # 2026-11-30：逻辑推理四件套（训练 AI 决策，零 LLM 零梯度）
    "xiangqi_end": "xiangqi_end",
    "sudoku4": "sudoku4",
    "game24": "game24",
    "hanoi": "hanoi",
    # 2026-12-05：L3(A) 评测专用未见世界（只注册，不加进 GEN.GIDS）
    "relay": "relay",
    "ledger": "ledger",
    # 2026-12-06：规则卡驱动的通用棋类身体（卡从网上学来，规则不在代码里）
    "rulecard": "rulecard",
}

# 13 个新世界的动作语义声明（effect×selector）；import 即注册，幂等。
from . import _semantics  # noqa: E402,F401
