"""自主性指标 + 闭环诊断（v218，2026-11-30）。

只读现有账本，不新建"每天必须想什么/必须产出 N 条"的规则：

  metrics(k, days=1)  窗口内 intent / 完成（"采纳"）/ quiet 天数 / 游戏 / 当前关
  tick(k)             落一条 autonomy_snapshot（同日同内容幂等），返回 metrics
  diagnose(k)         只读定位 EV 死锁 / 意图无产出的阻塞点（引用表字段）

事实来源（全部可反查）：
  intent.created_at / done_at；journal op=self_intent / game_result /
  goal_tick / goal_step；idle_run.mode/stop_reason/produced；
  kv stages.games、goal.tick_n、goal.stack_empty、drive.lp；prediction/schema_node/
  promise/judge 的表计数；budget_day.spent/cap。

异常不吞：读取异常写进返回的 errors/snapshot_error 字段；diagnose 读取失败
返回 {"ok": False, "why": ...}，并尽力把错误落 journal(autonomy_error)。
本模块**从不**插入 intent，也不生成话题——产出为 0 就如实记 quiet。
"""
from __future__ import annotations

import json
from datetime import timedelta

from .util import _dt, now

SNAPSHOT_OP = "autonomy_snapshot"
ERROR_OP = "autonomy_error"
METRIC_KEYS = ("intents", "adopted", "quiet_days", "games", "wins", "stage",
               "per_day")
STEP_COST = 0.5          # 与 budget.STEP_COST 同值；只用于只读复算 EV 上界
CAP_DEFAULT = 50.0       # 与 budget.CAP_DEFAULT 同值


# ────────────────────────── 只读小工具 ──────────────────────────
def _count(k, sql: str, params=()) -> int:
    row = k.db.execute(sql, params).fetchone()
    return int((row[0] if row is not None else 0) or 0)


def _window(days: int) -> tuple[int, str]:
    try:
        days = max(1, int(days))
    except (TypeError, ValueError):
        days = 1
    cutoff = (_dt(now()) - timedelta(days=days)).isoformat(timespec="seconds")
    return days, cutoff


def _int(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _journal_error(k, where: str, err: str) -> str:
    """异常留痕；连留痕都失败时把二次错误带回调用方（不静默）。"""
    msg = f"{where}: {err}"[:200]
    try:
        k._journal(ERROR_OP, "kv", None, after={"where": where,
                                                "err": err[:160]})
    except Exception as e2:                                  # noqa: BLE001
        return msg + f"（留痕失败 {type(e2).__name__}: {e2}）"[:160]
    return msg


def _game_counts(k, cutoff: str, errors: list[str]) -> tuple[int, int]:
    """窗口内 journal op=game_result 的局数/胜局（game_loop 落账）。

    胜负三态（2026-12-07 P0②）：won=None 是"跑完一局但没有胜负概念"
    （ledger/relay 固定步数跑完、rulecard 终局重放），不进胜率分母——
    否则无胜负世界的局会全部算成负局，把胜率与课程进度一起拉偏。
    """
    n = w = 0
    for r in k.db.execute(
            "SELECT after FROM journal WHERE op='game_result' AND at>=?",
            (cutoff,)):
        try:
            d = json.loads(r["after"] or "{}")
        except (TypeError, ValueError) as e:
            errors.append(f"journal.game_result: {type(e).__name__}: {e}"[:120])
            n += 1
            continue
        if not isinstance(d, dict) or d.get("won") is None:
            continue
        n += 1
        if d.get("won"):
            w += 1
    return n, w


def _stage(k, errors: list[str]) -> int:
    """当前关：kv stages.games（stages.py 的课程账本）。没有记录 → 0。"""
    raw = k.kv_get("stages.games")
    if not raw:
        return 0
    try:
        st = json.loads(raw)
    except (TypeError, ValueError) as e:
        errors.append(f"kv.stages.games: {type(e).__name__}: {e}"[:120])
        return 0
    return _int(st.get("stage")) if isinstance(st, dict) else 0


def _daily_counts(k, cutoff: str, errors: list[str]) -> dict[str, int]:
    try:
        rows = k.db.execute(
            "SELECT substr(created_at,1,10) d, count(*) n FROM intent "
            "WHERE created_at>=? GROUP BY d", (cutoff,)).fetchall()
    except Exception as e:                                   # noqa: BLE001
        errors.append(f"intent.daily: {type(e).__name__}: {e}"[:120])
        return {}
    return {str(r["d"]): int(r["n"] or 0) for r in rows}


def _active_days(k, cutoff: str, errors: list[str]) -> set[str]:
    """窗口内**真的跑过思考**的日期（idle_run / journal goal_tick）。

    空库没有任何一拍 → 集合为空，quiet_days=0（不把"没观测"冒充成
    "安静了 N 天"）。"""
    dates: set[str] = set()
    try:
        for r in k.db.execute(
                "SELECT DISTINCT substr(at,1,10) d FROM idle_run WHERE at>=?",
                (cutoff,)):
            dates.add(str(r["d"]))
        for r in k.db.execute(
                "SELECT DISTINCT substr(at,1,10) d FROM journal "
                "WHERE op='goal_tick' AND at>=?", (cutoff,)):
            dates.add(str(r["d"]))
    except Exception as e:                                   # noqa: BLE001
        errors.append(f"active_days: {type(e).__name__}: {e}"[:120])
    return dates


# ────────────────────────── 指标 ──────────────────────────
def metrics(k, days: int = 1) -> dict:
    """窗口内自主性读数。全部来自表/kv/journal 事实；无数据就是 0。

    - intents    intent.created_at 落在窗口内的条数
    - adopted    这些新 intent 中 done_at 非空的条数（系统没有外部"采纳"通道，
                 按完成计；这是现有信号，不另造）
    - quiet_days 最近 days 个 UTC 日里，"跑过思考但没产生 intent"的天数
                 （只有 idle_run/goal_tick 留过账的日期才算观测过；空库=0）
    - games/wins 窗口内 journal op=game_result 的局数与胜局
    - stage      kv stages.games.stage（无记录=0）
    - per_day    intents / days
    """
    days, cutoff = _window(days)
    errors: list[str] = []
    intents = adopted = quiet_days = 0
    games = wins = stage = 0
    try:
        intents = _count(
            k, "SELECT count(*) FROM intent WHERE created_at>=?", (cutoff,))
        adopted = _count(
            k, "SELECT count(*) FROM intent WHERE created_at>=? "
               "AND done_at IS NOT NULL", (cutoff,))
    except Exception as e:                                   # noqa: BLE001
        errors.append(_journal_error(k, "metrics.intent", str(e)))
    try:
        games, wins = _game_counts(k, cutoff, errors)
    except Exception as e:                                   # noqa: BLE001
        errors.append(_journal_error(k, "metrics.game_result", str(e)))
    stage = _stage(k, errors)
    counts = _daily_counts(k, cutoff, errors)
    observed = _active_days(k, cutoff, errors)
    quiet_days = sum(1 for d in observed if not counts.get(d))
    per_day = round(intents / days, 3)

    why = (f"{days} 天窗口：intent.created_at={intents}，其中 done_at 非空 "
           f"{adopted}（无外部采纳通道，按完成计）；journal game_result="
           f"{games} 局/{wins} 胜；kv stages.games.stage={stage}；"
           f"quiet_days={quiet_days}（观测日 created_at 为 0 的天数；"
           f"空库/无思考拍不计）")
    out = {"intents": intents, "adopted": adopted,
           "quiet_days": quiet_days, "games": games, "wins": wins,
           "stage": stage, "per_day": per_day, "days": days, "why": why}
    if errors:
        out["errors"] = errors
    return out


# ────────────────────────── 快照（幂等） ──────────────────────────
def tick(k, days: int = 1) -> dict:
    """落一条 autonomy_snapshot：同一天、同内容不重复写。返回 metrics。

    内容只取指标数值（不含时间戳），所以同日重复调用不会因为窗口秒数
    不同而制造"新快照"。绝不插入 intent。
    """
    m = metrics(k, days=days)
    content = {key: m.get(key) for key in METRIC_KEYS}
    content["days"] = m.get("days")
    day = now()[:10]
    try:
        same = None
        _rows_today = sorted(
            k.db.execute(
                "SELECT id, after FROM journal WHERE op=? AND at>=?",
                (SNAPSHOT_OP, day + "T00:00:00")).fetchall(),
            key=lambda x: x["id"],
        )
        for r in _rows_today:
            try:
                d = json.loads(r["after"] or "{}")
            except (TypeError, ValueError):
                continue
            if isinstance(d, dict) and d.get("content") == content:
                same = r["id"]
                break
        if same is not None:
            m["snapshot"] = {"written": False, "journal_id": same, "day": day,
                             "reason": "同日同内容，跳过"}
            return m
        k._journal(SNAPSHOT_OP, "kv", None,
                   after={"day": day, "content": content})
        _after_rows = k.db.execute(
            "SELECT id FROM journal WHERE op=? AND at>=?",
            (SNAPSHOT_OP, day + "T00:00:00")).fetchall()
        row = max(_after_rows, key=lambda x: x["id"]) if _after_rows else None
        m["snapshot"] = {"written": True,
                         "journal_id": (row[0] if row else None), "day": day}
    except Exception as e:                                   # noqa: BLE001
        err = _journal_error(k, "tick.autonomy_snapshot", str(e))
        m["snapshot_error"] = err
        m["snapshot"] = {"written": False, "error": err}
    return m


# ────────────────────────── 闭环诊断 ──────────────────────────
def _parse_kv_json(k, key: str, errors: list[str]):
    raw = k.kv_get(key)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError) as e:
        errors.append(f"kv.{key}: {type(e).__name__}: {e}"[:120])
        return None


def _last_journal(k, op: str, cutoff: str | None = None) -> dict | None:
    if cutoff:
        _rs = k.db.execute(
            "SELECT id,at,after FROM journal WHERE op=? AND at>=?",
            (op, cutoff)).fetchall()
        row = max(_rs, key=lambda x: x["id"]) if _rs else None
    else:
        row = k.db.execute(
            "SELECT at,after FROM journal WHERE op=? ORDER BY id DESC LIMIT 1",
            (op,)).fetchone()
    if not row:
        return None
    try:
        after = json.loads(row["after"] or "{}")
    except (TypeError, ValueError):
        after = None
    return {"at": row["at"], "after": after}


def _result(blocked_at: str, evidence: dict, suggestion: str) -> dict:
    return {"ok": True, "blocked_at": blocked_at,
            "evidence": evidence, "suggestion": suggestion}


def diagnose(k, days: int = 1) -> dict:
    """只读定位"为什么没有自主产出"。

    返回 {"ok", "blocked_at", "evidence", "suggestion"}。evidence 只引用
    具体表/kv/journal 字段与数值，不猜测内容。检查顺序：
      1. 议程候选是否为空（prediction/schema/promise/due intent/drive/conflict）
      2. 意识流是否在跑（kv goal.tick_n / journal goal_tick）
      3. 栈是否空（kv goal.stack_empty）
      4. idle 是否只在 quiet（idle_run.mode/stop_reason）
      5. 意图是否执行过（journal goal_step）
      6. 预算是否耗尽（budget_day.spent/cap）
    """
    days, cutoff = _window(days)
    errors: list[str] = []
    try:
        intent_total = _count(k, "SELECT count(*) FROM intent")
        intent_open = _count(
            k, "SELECT count(*) FROM intent WHERE done_at IS NULL "
               "AND cancelled_at IS NULL")
        intent_created = _count(
            k, "SELECT count(*) FROM intent WHERE created_at>=?", (cutoff,))
        intent_done = _count(
            k, "SELECT count(*) FROM intent WHERE done_at>=?", (cutoff,))
        self_intent = _count(
            k, "SELECT count(*) FROM journal WHERE op='self_intent' AND at>=?",
            (cutoff,))
        goal_new = _count(
            k, "SELECT count(*) FROM journal WHERE op='goal_new' AND at>=?",
            (cutoff,))
        goal_tick_rows = _count(
            k, "SELECT count(*) FROM journal WHERE op='goal_tick' AND at>=?",
            (cutoff,))
        goal_step_rows = _count(
            k, "SELECT count(*) FROM journal WHERE op='goal_step' AND at>=?",
            (cutoff,))
        prediction_open = _count(
            k, "SELECT count(*) FROM prediction WHERE status='open'")
        schema_nodes = _count(k, "SELECT count(*) FROM schema_node")
        promise_open = _count(
            k, "SELECT count(*) FROM promise WHERE status='open'")
        due_intents = _count(
            k, "SELECT count(*) FROM intent WHERE done_at IS NULL "
               "AND cancelled_at IS NULL AND due_at IS NOT NULL")
        judge_valid = _count(
            k, "SELECT count(*) FROM judge WHERE valid_until IS NULL")
    except Exception as e:                                   # noqa: BLE001
        err = _journal_error(k, "diagnose.facts", str(e))
        return {"ok": False, "why": err,
                "blocked_at": "diagnose.read_error",
                "evidence": {"error": err},
                "suggestion": "账本读取失败：先修只读查询/表结构，再谈自主性。"}

    # 可选事实：失败不拖垮诊断，但把错误写进 evidence.errors
    drive_lp = _parse_kv_json(k, "drive.lp", errors)
    stages = _parse_kv_json(k, "stages.games", errors) or {}
    goal_tick_n = _int(k.kv_get("goal.tick_n"))
    stack_empty = k.kv_get("goal.stack_empty")

    # idle_run 窗口读数
    idle_runs = idle_non_quiet = idle_produced = 0
    idle_stops: list[dict] = []
    try:
        row = k.db.execute(
            "SELECT count(*) n, sum(mode!='quiet') nq, sum(produced) prod "
            "FROM idle_run WHERE at>=?", (cutoff,)).fetchone()
        idle_runs = int(row["n"] or 0)
        idle_non_quiet = int(row["nq"] or 0)
        idle_produced = int(row["prod"] or 0)
        for r in k.db.execute(
                "SELECT mode,target,produced,stop_reason FROM idle_run "
                "WHERE at>=? ORDER BY id DESC LIMIT 3", (cutoff,)):
            idle_stops.append({"mode": r["mode"], "target": r["target"],
                               "produced": int(r["produced"] or 0),
                               "stop_reason": (r["stop_reason"] or "")[:80]})
    except Exception as e:                                   # noqa: BLE001
        errors.append(_journal_error(k, "diagnose.idle_run", str(e)))

    # 最近一次 goal_tick / goal_step 的 after（引用具体字段）
    last_goal_tick = _last_journal(k, "goal_tick", cutoff)
    last_goal_step = _last_journal(k, "goal_step", cutoff)
    step_fail = 0
    step_fail_actions: list[str] = []
    try:
        for r in k.db.execute(
                "SELECT after FROM journal WHERE op='goal_step' AND at>=? "
                "ORDER BY id DESC LIMIT 20", (cutoff,)):
            try:
                d = json.loads(r["after"] or "{}")
            except (TypeError, ValueError):
                continue
            if isinstance(d, dict) and d.get("ok") is False:
                step_fail += 1
                act = str(d.get("action") or "")
                if act and act not in step_fail_actions:
                    step_fail_actions.append(act)
    except Exception as e:                                   # noqa: BLE001
        errors.append(_journal_error(k, "diagnose.goal_step", str(e)))

    # 预算（只读；不调 budget.budget —— 它会 INSERT OR IGNORE）
    spent, cap = 0.0, CAP_DEFAULT
    try:
        row = k.db.execute(
            "SELECT spent,cap,breakdown FROM budget_day WHERE day=?",
            (now()[:10],)).fetchone()
        if row:
            spent, cap = float(row["spent"] or 0.0), float(row["cap"] or cap)
        else:
            cap = float(k.kv_get("budget.cap", str(CAP_DEFAULT)) or CAP_DEFAULT)
    except Exception as e:                                   # noqa: BLE001
        errors.append(_journal_error(k, "diagnose.budget", str(e)))

    # EV 上界（只读复算 salience.expected_value 的同式；不自称精确）
    n30 = ok30 = 0
    try:
        row = k.db.execute(
            "SELECT count(*) n, sum(produced>0) ok FROM idle_run "
            "WHERE at>=? AND mode!='quiet'",
            ((_dt(now()) - timedelta(days=30)).isoformat(timespec="seconds"),)
        ).fetchone()
        n30, ok30 = int(row["n"] or 0), int(row["ok"] or 0)
    except Exception as e:                                   # noqa: BLE001
        errors.append(_journal_error(k, "diagnose.ev", str(e)))
    p_change = round((ok30 + 2 * 0.4) / (n30 + 2), 3)

    sources = {
        "prediction.open": prediction_open,
        "schema_node": schema_nodes,
        "promise.open": promise_open,
        "intent.due": due_intents,
        "judge.valid": judge_valid,
        "kv.drive.lp": (drive_lp.get("at") if isinstance(drive_lp, dict)
                        else None),
    }
    has_source = any([prediction_open, schema_nodes, promise_open,
                      due_intents, judge_valid, drive_lp])
    consequence = 0.0 if not has_source else None
    cost_upper = round(STEP_COST / max(1.0, cap), 3)
    worth_upper = (round(p_change * consequence - cost_upper, 3)
                   if consequence is not None else None)

    evidence = {
        "window_days": days,
        "intent.total": intent_total,
        "intent.open": intent_open,
        "intent.created": intent_created,
        "intent.done": intent_done,
        "journal.self_intent": self_intent,
        "journal.goal_new": goal_new,
        "journal.goal_tick": goal_tick_rows,
        "journal.goal_step": goal_step_rows,
        "kv.goal.tick_n": goal_tick_n,
        "kv.goal.stack_empty": stack_empty,
        "kv.stages.games.stage": _int(stages.get("stage")) if isinstance(
            stages, dict) else 0,
        "idle_run": {"runs": idle_runs, "non_quiet": idle_non_quiet,
                     "produced": idle_produced, "recent": idle_stops},
        "goal_step.failed": step_fail,
        "goal_step.failed_actions": step_fail_actions,
        "budget": {"day": now()[:10], "spent": round(spent, 3),
                   "cap": round(cap, 3),
                   "remaining": round(max(0.0, cap - spent), 3)},
        "agenda_sources": sources,
        "ev": {"p_change": p_change,
               "consequence": consequence,
               "cost_upper": cost_upper,
               "worth_upper": worth_upper,
               "formula": "salience.expected_value 同式只读复算；"
                          "无议程候选时 consequence=0（该模块自己的约定）"},
        "last_goal_tick": last_goal_tick,
        "last_goal_step": last_goal_step,
    }
    if errors:
        evidence["errors"] = errors

    # ── 1) 空议程 + 零意图：最底层的"没得想" ──
    if intent_total == 0 and not has_source:
        return _result(
            "agenda.no_candidates", evidence,
            "议程来源（prediction/schema_node/promise/到期 intent/drive/冲突）"
            "全为 0：没有可裁决的事实就没有值得想的事。先让预测或图式落账；"
            "不要写死每日意图。")

    # ── 2) 有未结意图但窗口内没完成：执行端阻塞（含旧意图卡住的情形）──
    if intent_open > 0 and intent_done == 0:
        if goal_step_rows == 0:
            return _result(
                "goal.step.not_attempted", evidence,
                "存在未结意图但 journal goal_step=0：目标栈没有执行任何一步"
                "（kv goal.tick_n=%s）。" % goal_tick_n)
        if step_fail > 0:
            return _result(
                "goal.step.failed", evidence,
                "goal_step 失败 %d 次（动作：%s）：看 last_goal_step.after "
                "的为什么，而不是继续生成新意图。"
                % (step_fail, ",".join(step_fail_actions) or "无"))
        return _result(
            "goal.step.no_done", evidence,
            "goal_step 在跑但窗口内 intent.done=0：可能全部重试中或动作成功"
            "却没走到 settle（看 last_goal_tick.after）。")

    # ── 3) 窗口内没有新意图：定位在生成之前的环节 ──
    if intent_created == 0:
        if not has_source:
            return _result(
                "agenda.no_candidates", evidence,
                "本窗口没有新意图，且议程来源计数全为 0：生成端无输入。"
                "补 prediction/schema 的真实证据后再看。")
        if goal_tick_n == 0 and goal_tick_rows == 0:
            return _result(
                "goal.tick.not_running", evidence,
                "议程来源存在但 kv goal.tick_n=0 且 journal 无 goal_tick："
                "意识流未被调用（调用方问题），不是没有可想的。")
        if str(stack_empty or "") == "1":
            return _result(
                "goal.tick.stack_empty", evidence,
                "kv goal.stack_empty=1 且窗口内没有新意图：目标栈空。"
                "看 goal_tick 的 after 与 menu 选择是否全低于阈值。")
        if idle_runs == 0:
            return _result(
                "idle.think.not_called", evidence,
                "有新议程候选但 idle_run 窗口内 0 条：idle.think 没被调用，"
                "或其入口被跳过（查看调用方的条件）。")
        if idle_non_quiet == 0:
            return _result(
                "idle.think.quiet", evidence,
                "idle_run 全为 quiet：看最近 stop_reason（预算/议程空/"
                "24h 去重）——那是真实的未产出理由。")
        return _result(
            "intent.generate", evidence,
            "idle 有非 quiet 运行但 journal self_intent=0：产出没有走到"
            " idle._ensure_intent（检查 produced 与议程项 kind）。")

    # ── 4) 预算耗尽：想得起但付不起 ──
    if cap > 0 and spent >= cap - 1e-9:
        return _result(
            "budget.exhausted", evidence,
            "budget_day.spent=%.1f 已到 cap=%.1f：新想法会被 charge 拒绝，"
            "等下一天或降低 single-step 深度。" % (spent, cap))

    return _result(
        "none", evidence,
        "未读到阻塞：窗口内有新意图与完成记录；产出为 0 时按 quiet 计，"
        "不要用假意图填充。")


def on_event(k, ev: dict) -> dict:
    """bus 订阅：只记一个待刷新标记，不在事件里跑快照。

    线上实测（2026-12-02）：每局结束调一次 tick，单次 238ms，远超 bus 给
    organ 的 15ms 预算（15 分钟 760 条 bus_organ_timeout）。tick 本身由
    resident 每拍调用，事件里再跑一遍纯属重复；这里只置脏位，下一拍刷新。
    """
    try:
        k.kv_set("autonomy.dirty", "1")
    except Exception:                                        # noqa: BLE001
        pass
    return {"ok": True, "deferred": "next_beat"}
