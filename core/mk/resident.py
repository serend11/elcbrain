"""常驻生命（resident）—— 把系统接到**真实时钟**上（2026-11-25）。

为什么这是钥匙件（六大缺口之首）：
系统不是常驻进程——所有经验来自测试注入，tick 由评测脚本推，night_shift 要
手动调。没有真实时间流逝，慢变量就全是死的：构式库不会长、calib 凑不够样本、
目标空间 Dyna 等不来真实历史、性格沉淀无从发生。本模块只做一件事：
**一根线，把已有的机制件接到真实时钟上**——不发明新机制。

一个拍（beat）做什么（全部沿用既有件，零新逻辑）：
    昼拍  goal.tick(k)      —— 目标栈（内部已含 自由活动/演练/夜相判定）
    夜进  idle.night_shift(k) —— 巩固合同（校准/图式/构式/裁决/goal-dyna）
    每拍  journal resident_beat —— 墙钟、相位、结果摘要（可审计）

安全边界（不能少）：
    · 所有开关照旧生效（autonomy.goal=0 时拍只记心跳，不推目标栈）；
    · 单拍异常不拖垮进程（连续 10 次异常自动熔断退出，防死循环刷库）；
    · --max-minutes 硬上限（默认 720=12h），防止"忘了它在跑"；
    · 每 tick_seconds 一拍（默认 60s；「拍长由判断定」= 拍间由 idle_max 控，不写死长拍）；
    · 白天拍接 idle.think（resident.think 键，2026-11-29 起无条件），
      默认 1；议程为空时只落一条 quiet 日志）。

运行：python3 -m mk.resident --db memory.db --tick 60 --max-minutes 720
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone

_TZ_CN = timezone(timedelta(hours=8))   # 他的作息按北京时间（用户定）

from . import daynight as _daynight
from .kernel import MiniKernel
from .util import now

MAX_CONSECUTIVE_ERRORS = 10


def _phase(dt: datetime, k=None) -> str:
    return "night" if _daynight.is_night(dt, k) else "day"


def beat(k, phase: str, tick_n: int) -> dict:
    """一拍：只调既有件。返回摘要（进 journal）。

    监督仪表（2026-11-25）：每拍记录耗时 ms——"系统活着且不慢"要靠数字说话。
    """
    import time as _t
    _t0 = _t.perf_counter()
    _sections: dict = {}
    def _mark(name):
        _sections[name] = round((_t.perf_counter() - _t0) * 1000, 1)
        return _t.perf_counter()

    # 生理回归（2026-11-26）：情绪/调制器的读时衰减写回存储——
    # 修"贴死"与"满仓"两个死锁。失败不拖垮拍。
    try:
        k.decay_write()
    except Exception:
        pass
    try:
        k.mod_decay_write()
    except Exception:
        pass

    # V5 事件驱动睡眠（SSOT §5.3）：快权重饱和 / 高惊奇缓冲 ≥ N_buf / 空闲 ≥ T_idle 且过冷却
    # → 触发夜班合同（23:00 墙钟降为 daynight 兼容观察层）。
    try:
        from . import kernel_homeo as _homeo
        _sl = _homeo.should_sleep(k, tick=tick_n)
        if _sl.get("sleep") and phase != "night":
            phase = "night"
            _homeo.mark_slept(k, tick_n)
            _EVENT_SLEEP = list(_sl.get("reasons") or [])
        else:
            _EVENT_SLEEP = []
    except Exception:                                      # noqa: BLE001
        _EVENT_SLEEP = []
    out: dict = {"beat": tick_n, "phase": phase, "at": now()}
    if _EVENT_SLEEP:
        out["sleep_event"] = _EVENT_SLEEP
    # 身体一拍（A3，2026-11-27）：把睡眠压力写回。以前只有 rest() 写，常驻
    # 从不调用 → fatigue 恒 0.18、tired() 永真、夜晚只是墙钟。
    # 2026-11-29 转正（原 body.live 开关已删）：身体先行动画无条件生效。
    try:
        from . import body as _body
        out["body"] = _body.advance(k)
        _sections["fatigue"] = out["body"]["fatigue"]
    except Exception as e:                                  # noqa: BLE001
        out["body_error"] = f"{type(e).__name__}: {e}"[:120]
    # 内感受读数（2026-11-30）：每 resident.somatic_every 拍落一次快照。
    # 只读合成，不新增情绪词表；供监督台/调试看到"身体状态向量"。
    try:
        every = max(1, int(k.kv_get("resident.somatic_every") or 60))
        if tick_n % every == 0:
            from . import interoception as _intero
            out["somatic"] = _intero.somatic(k)
    except Exception as e:                                  # noqa: BLE001
        out["somatic_error"] = f"{type(e).__name__}: {e}"[:120]
    # 影子预测节拍钩子（v179）：预测闭环不能只靠 scheduler 每小时一次的外部
    # 触发——常驻自己跑，误差信号才在夜里也连续。每 resident.shadow_every 拍
    # 跑一批（默认 60，按 60s/拍正好一小时）；昼夜都跑，所以放在 day/night
    # 分支之前。2026-11-29 转正（shadow.on 已删）：影子预测无条件；单拍异常
    # 只落 out["shadow_error"]，绝不拖垮整拍。
    try:
        every = max(1, int(k.kv_get("resident.shadow_every") or 60))
        if tick_n % every == 0:
            from . import shadow as _shadow
            _lim = max(1, int(k.kv_get("resident.shadow_limit") or 20))
            _t4 = _t.perf_counter()
            sr = _shadow.run(k, limit=_lim) or {}
            out["shadow"] = {"registered": sr.get("registered"),
                             "mean_rpe": sr.get("mean_rpe"),
                             "hit_rate": sr.get("hit_rate")}
            _sections["shadow_ms"] = round((_t.perf_counter() - _t4) * 1000, 1)
    except Exception as e:                                  # noqa: BLE001
        out["shadow_error"] = f"{type(e).__name__}: {e}"[:120]
    try:
        # 内稳态（2026-12-06 接线）：递质有 setpoint，偏离即回拉。
        # `homeostasis.tick` 文档写「无条件生效（已转正）」但**生产零调用者**——
        # 注释说转正了，代码没接，结果情绪只有被事件推着走、没有自己回到
        # 基线（这正是评测抓到的"无身体的日程表"）。现在每拍拉一次。
        from . import homeostasis as _homeo
        _hv = _homeo.tick(k)
        if _hv.get("moved"):
            out["homeostasis"] = _hv["moved"]
    except Exception as e:                                  # noqa: BLE001
        out["homeostasis_error"] = f"{type(e).__name__}: {e}"[:120]
    # Phase F2：工作空间前置到拍首（body/homeostasis 之后，goal/think/voice/life 之前），
    # 让各下游模块同一拍就能读到统一的 4 槽上下文，不再等 beat.end 才事后汇总。
    try:
        from . import workspace as _ws
        _wf = _ws.tick(k, phase=phase, tick_n=tick_n)
        out["workspace"] = {
            "beat": _wf.get("beat"),
            "focus": _wf.get("focus"),
            "items": [x.get("source") for x in (_wf.get("items") or [])],
        }
    except Exception as e:                                  # noqa: BLE001
        out["workspace_error"] = f"{type(e).__name__}: {e}"[:120]
    try:
        if phase == "day":
            from . import goal as G
            _t1 = _t.perf_counter()
            r = G.tick(k)
            _sections["goal_ms"] = round((_t.perf_counter() - _t1) * 1000, 1)
            out["goal"] = {x: r.get(x) for x in
                           ("tick", "action", "stack_empty", "skipped")}
            try:
                from . import kernel_homeo as _homeo2
                _homeo2.note_idle(k, bool((out["goal"] or {}).get("skipped")))
            except Exception:                          # noqa: BLE001
                pass
            # 微巩固（2026-12-13）：每 2h 一次便宜工件，不绑昼夜。
            try:
                from . import idle as _idle_mc
                out["micro"] = _idle_mc.micro_consolidate(k, tick_n)
            except Exception as e:                         # noqa: BLE001
                out["micro"] = {"error": f"{type(e).__name__}: {e}"[:80]}
            # 睡着了就不想闲事（2026-12-06）：睡/醒是身体的事实（body.asleep），
            # 墙钟只决定"要不要跑夜班巩固合同"。白天扛不住睡着了（NAP_AT），
            # 目标栈内部已按夜相只做 digest；这里再压掉注意力/自主快照/开口，
            # 否则会出现"人睡着了还在想东想西、还跟你说话"。
            _sleeping = bool((out.get("body") or {}).get("sleeping"))
            # 注意力（D-3 接线）：目标栈推完后想一次议程上最该想的那件。
            # 议程为空时 think 只落一条 quiet 日志（零副作用）；失败不拖垮拍。
            # 2026-11-29 转正（原 resident.think 开关已删，默认本就为 1）。
            _t3 = _t.perf_counter()
            if not _sleeping:
                try:
                    from . import idle
                    th = idle.think(k) or {}
                    out["think"] = {"mode": th.get("mode"),
                                    "produced": th.get("produced"),
                                    "stop": th.get("stop") or th.get("skipped")}
                except Exception as e:                  # noqa: BLE001
                    out["think_error"] = f"{type(e).__name__}: {e}"[:120]
            _sections["think_ms"] = round((_t.perf_counter() - _t3) * 1000, 1)
            # 自主性快照（2026-11-30）：同日幂等；只读 intent/journal/stages，
            # 不生成话题。产出为 0 时如实 quiet。
            if not _sleeping:
                try:
                    from . import autonomy as _auto
                    out["autonomy"] = _auto.tick(k)
                except Exception as e:                  # noqa: BLE001
                    out["autonomy_error"] = f"{type(e).__name__}: {e}"[:120]
            # 他自己的声音（节流）：主动开口的内容写进交易复盘的"我的笔记"——
            # 用户在应用里能看到他说什么。内容 100% 来自 initiative（自主），
            # 这里只提供出口，不提供台词。
            try:
                every = int(k.kv_get("resident.initiative_every") or 8)
                if not _sleeping and tick_n % max(1, every) == 0:
                    from . import voice
                    ini = voice.initiative(k)
                    if ini.get("say"):
                        out["initiative"] = {"say": ini["say"][:80],
                                             "kind": ini.get("kind"),
                                             "basis": ini.get("basis")}
                        try:
                            from . import world as _world
                            _world.speak_note(k, ini["say"], kind=ini.get("kind"))
                        except Exception:                      # noqa: BLE001
                            pass          # 笔记出口是锦上添花：没有它这一拍不算坏
                        # 主动说话要能到达你（2026-12-06）：此前 initiative
                        # 只写笔记表，你得主动去刷那个页面才看得到——他"想
                        # 说话"和"你收到"之间断了一根线。现在同时写进对话
                        # 日志。走 chat_log 模块（跨进程文件锁 + 格式/上限
                        # 收在一处），不用本地拷贝——两个进程各写一份会丢消息。
                        try:
                            from . import chat_log as _cl
                            _cl.append(k, "他", ini["say"],
                                       kind=ini.get("kind"))
                        except Exception as e:              # noqa: BLE001
                            try:
                                k._journal("initiative_err", "kv", None,
                                           after={"err": f"{type(e).__name__}"
                                                         f": {e}"[:120]})
                            except Exception:              # noqa: BLE001
                                pass
            except Exception as e:                          # noqa: BLE001
                out["initiative_error"] = str(e)[:80]
        else:
            # 夜拍：goal.tick 内部会走夜相分支（只巩固）；整夜首次再跑夜班合同
            from . import goal as G
            r = G.tick(k)
            out["goal"] = {x: r.get(x) for x in
                           ("tick", "action", "stack_empty", "skipped")}
            # SWS/REM 真分期（2026-11-30）：夜内按拍运行，不靠墙钟硬排。
            # 默认每 30 拍（约 30 分钟）一个睡眠拍，3:1 交替；SWS 巩固、
            # REM 重组+情绪脱钩。单拍异常不拖垮夜班。
            try:
                every = max(1, int(k.kv_get("sleep.every") or 30))
                if tick_n % every == 0:
                    from . import sleep as _sleep
                    out["sleep"] = _sleep.night_tick(k, tick_n // every)
            except Exception as e:                      # noqa: BLE001
                out["sleep_error"] = f"{type(e).__name__}: {e}"[:120]
            night_key = f"resident.night.{datetime.now(timezone.utc).date().isoformat()}"
            if not k.kv_get(night_key):
                from . import idle
                # 先落键、再干活（2026-12-10）：夜班合同里的排序器重训实测 20~35
                # 分钟，而看门狗（deploy/monitor.sh）把「30 分钟没有新 resident_beat」
                # 判成卡死并重启。键若在干完之后才写，重启的新进程会重跑整夜合同，
                # 每次都在训练里被杀 → 整夜重启死循环、白天活动全停（12-10 实测
                # 23:30/23:35/23:40 连杀三次）。先落键：被杀最多丢掉当夜没跑完的
                # 工件，下一夜再来，不会重跑。
                k.kv_set(night_key, now())
                out["night_shift"] = idle.night_shift(k)

        # 世界的一拍（C-14）：**不分昼夜**——持仓止损/房租是 24 小时的，
        # 夜里也得管；常驻只问"世界开不开 / 这一拍发生了什么"。（2026-11-27 修：
        # 原先放在 day 分支里，夜里整段不跑，交易从 22:59 起停摆、权益也不重算。）
        # 世界的一拍（C-14）：常驻循环只问"世界开不开 / 这一拍发生了什么"，
        # 不认识任何世界的开关名与推进函数。
        try:
            # 生活层（D2，2026-11-27）：一个世界、多活动。
            # 2026-11-29 转正（原 life.on 开关已删，线上=1）：wake 无条件生效
            # （内部同样推世界拍），旧的裸 world.beat 分支随之退役。
            from . import life as _life
            _t2 = _t.perf_counter()
            out["life"] = _life.wake(k)      # life.wake 内部也会推世界一拍
            # 内心话 + 身体日志（2026-11-28）：**两条路径共用**——life 分支
            # 同样推世界拍（life.wake 里 world.beat），旧挂点只覆盖 else 分支，
            # 服务器上 life.on=1 时永远不产内心话。动作已选完执行之后生成，
            # 只读派生，不参与决策；异常静默，绝不干扰拍。
            try:
                from . import agent_trace as _at
                out["thought"] = _at.snap(k)
            except Exception:                        # noqa: BLE001
                pass
            _sections["world_ms"] = round((_t.perf_counter() - _t2) * 1000, 1)
        except Exception as e:                          # noqa: BLE001
            out["world_error"] = f"{type(e).__name__}: {e}"[:120]
    except Exception as e:                                  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:120]
    # 外部任务（2026-11-27）：主人派来的活，接不接由他这一拍的状态决定；
    # 只写记忆与 intent，不碰人格。失败不拖垮拍。
    try:
        from . import task as _task
        decided = _task.consider(k)
        if decided:
            out["tasks"] = decided
    except Exception as e:                              # noqa: BLE001
        out["task_error"] = f"{type(e).__name__}: {e}"[:100]
    out["ms"] = round((_t.perf_counter() - _t0) * 1000, 1)
    out["sections"] = _sections
    # cycle 生命周期钩子（M0）：旧拍序不动，只在拍末补 record/learn 相。
    # 关闭态 cycle.after 直接返回 skipped，行为与改造前逐位一致。
    try:
        from . import cycle as _cycle
        _cr = _cycle.after(k, mode="life", out=out)
        if _cr and not _cr.get("skipped"):
            out["cycle"] = _cr
    except Exception as e:                                  # noqa: BLE001
        out["cycle_error"] = f"{type(e).__name__}: {e}"[:120]
    k._journal("resident_beat", "kv", None, after=out)
    try:
        from . import life_report as _lr
        _lr.export_status_snapshot(k)
    except Exception:                                       # noqa: BLE001
        pass
    return out


def prepare_throttle(k) -> dict:
    """账本采样率（节拍前必做；宿主与常驻循环必须完全一致）。"""
    stats: dict = {}
    try:
        _n = max(2, min(200, int(k.kv_get("journal.throttle_every") or 20)))
        # resident_beat 永不采样：它是看门狗的存活信号。2026-11-29 曾把它按
        # 每 20 拍采样，配合看门狗每 5 分钟重启（重启会把采样计数器清零），
        # 心跳行永远攒不满 20 拍 → 永远不写 → 看门狗永远判过期 → 重启死循环
        # （线上 11-29 09:42 起心跳停止 2.87 天，就是这条）。
        k.journal_throttle({
            "affect_decay": _n, "mod_decay": _n, "idle": _n,
            "homeo_outcome": _n, "task_deferred": _n, "life_wake": _n,
            "modulator": _n,
        })
        stats["throttle"] = _n
    except Exception as _e:                                  # noqa: BLE001
        stats["throttle_error"] = f"{type(_e).__name__}: {_e}"[:80]
    return stats


def prepare_persona(k) -> dict:
    """身份引导（幂等）：新家第一次开机时把过去就位。"""
    stats: dict = {}
    try:
        from . import persona
        boot_r = persona.boot(k)
        stats["persona"] = boot_r.get("written", 0)
    except Exception as e:                                  # noqa: BLE001
        stats["persona_error"] = str(e)[:80]
    return stats


def next_wait(k, tick_seconds: float) -> float:
    """这一拍之后等多久（生活层节奏优先；tick_seconds=0 是显式"全速"）。"""
    wait = float(tick_seconds)
    try:
        if wait > 0:
            from . import life as _life
            wait = float(_life.next_wait(k))
    except Exception:                                      # noqa: BLE001
        pass
    return wait


def run(db_path: str = "memory.db", *, tick_seconds: int = 60,
        max_minutes: int | None = 720, max_beats: int | None = None,
        verbose: bool = False) -> dict:
    """常驻主循环。max_beats 供测试（tick_seconds=0 连打）。

    启动即身份引导（persona.boot，幂等）：新家第一次开机，他就带着自己的
    过去醒来——种子记忆（谷底/翻身/与主人的约定）作为情景记忆就位。

    熔断的正确姿势（2026-11-25 v100 抓出）：**拍内异常必须在循环内接住**——
    第一版让 beat() 的异常直接炸出循环，熔断计数形同虚设，还泄漏内核句柄。
    异常是数据（进 journal），不是退出理由；退出理由只有一个：连续 10 拍全坏。
    """
    k = MiniKernel(db_path)
    stats: dict = {"beats": 0, "errors": 0, "night_shifts": 0,
                   "started_at": now(), "db": db_path}
    # 审计采样（2026-11-27）：他快起来以后（0.4 秒/拍），按「每拍」记账的
    # 器官会把账本放大一百多倍（线上实测 858 行/分钟 = 123 万行/天）。
    # 只压高频低信息量的 op：情绪/身体衰减、空转、调质、生活层唤醒、
    # 被推迟的任务；事件类（encode / dungeon_steps / emotion / goal_close）
    # **一律不采样**。2026-11-29 转正（原 journal.throttle 开关已删，线上
    # 本来=1）：账本卫生无条件生效；倍率 journal.throttle_every 仍是旋钮。
    stats.update(prepare_throttle(k))
    try:
        stats.update(prepare_persona(k))
        # （一键自主 resident.autonomy 已删（2026-11-29 清点）：迁移期的批量
        #   置键糖——他现在本来就是自主的（autonomy.goal/idle.night 线上=1，
        #   其余键随本轮转正/删除），不再需要一个"偷偷改配置"的入口。）
        # 注意 `is not None`：max_minutes=0 是合法值（立即到限），falsy 判断
        # 会把它当 None 变成无限循环（v100 测试轮抓出）。
        deadline = (datetime.now(timezone.utc) + timedelta(minutes=max_minutes)
                    if max_minutes is not None else None)
        consecutive_errors = 0
        tick_n = int(k.kv_get("resident.tick_n") or 0)
        while True:
            tick_n += 1
            dt = datetime.now(_TZ_CN)   # 北京时间——夜班窗口跟用户对齐
            phase = _phase(dt, k)
            try:
                # C6：常驻拍统一经 brain.beat——行为仍由 resident.beat 决定，
                # 之后广播 beat.end，器官按订阅收到。
                from . import brain as _brain
                r = _brain.beat(k, phase, tick_n)
            except Exception as e:                              # noqa: BLE001
                r = {"beat": tick_n, "phase": phase, "at": now(),
                     "error": f"{type(e).__name__}: {e}"[:120]}
            stats["beats"] += 1
            if r.get("error"):
                stats["errors"] += 1
                consecutive_errors += 1
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    stats["aborted"] = f"连续 {consecutive_errors} 拍异常，熔断"
                    break
            else:
                consecutive_errors = 0
            if r.get("night_shift"):
                stats["night_shifts"] += 1
            k.kv_set("resident.tick_n", str(tick_n))
            if verbose:
                print(json.dumps(r, ensure_ascii=False)[:200], flush=True)
            if max_beats is not None and stats["beats"] >= max_beats:
                stats["stopped"] = f"达到拍数上限 {max_beats}"
                break
            if deadline and datetime.now(timezone.utc) >= deadline:
                stats["stopped"] = "达到时间上限"
                break
            # 等待：生活层开着时，节奏由活动节拍与判断定速决定（§4.11）。
            # 2026-11-29 转正（原 life.on/life.pace 两开关已删，线上均=1）：
            # 节奏永远由他的活动节拍定速——但 tick_seconds=0 是调用方显式的
            # 「全速」请求（测试/追赶），定速不覆盖显式 0。
            wait = next_wait(k, tick_seconds)
            if wait > 0:
                # 按目标时刻分段睡（5 秒一段，保留熔断响应），睡满这一次等待。
                # 2026-11-27 修：这里原来复用了外层变量名 `deadline`（运行时间
                # 上限，datetime），赋值后把它变成了 float，第二拍比较时抛
                # TypeError —— 线上表现为「启动→跑一拍→崩→重启」死循环
                # （重启计数到 100）。内层一律叫 sleep_until，不许再撞名。
                sleep_until = time.monotonic() + wait
                while True:
                    remain = sleep_until - time.monotonic()
                    if remain <= 0:
                        break
                    time.sleep(min(remain, 5.0))
    finally:
        stats["ended_at"] = now()
        try:
            k.kv_set("resident.last", json.dumps(stats, ensure_ascii=False))
            k._journal("resident_end", "kv", None, after=stats)
            k.close()
        except Exception:                                   # noqa: BLE001
            pass
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="常驻生命：把系统接到真实时钟上")
    ap.add_argument("--db", default="memory.db")
    ap.add_argument("--tick", type=int, default=60, help="每拍秒数（默认 60；与 systemd 一致）")
    ap.add_argument("--max-minutes", type=int, default=720,
                    help="硬上限分钟（默认 720=12h，防忘关）")
    ap.add_argument("--max-beats", type=int, default=None, help="拍数上限（测试用）")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    stats = run(a.db, tick_seconds=a.tick, max_minutes=a.max_minutes,
                max_beats=a.max_beats, verbose=a.verbose)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    sys.exit(0 if not stats.get("aborted") else 1)


if __name__ == "__main__":
    main()
