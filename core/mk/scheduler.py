"""
七个任务，六种时间尺度。

  秒级   index      索引（跟随写入，异步）
  分钟级 flush      队列排空 / 失败重试
  小时级 decay      热度衰减（按增量，不是按绝对年龄）
  天级   resurface  主动浮现（记忆不是被搜出来的，是被想起来的）
  天级   dedupe/link 去重合并 + 建边
  周级   digest     摘要树（周→月→年）
  月级   archive    冷归档（只收从未被碰过的）

设计要点：任务不是"定时器回调"，是"水位驱动的循环"。
每个任务记自己的 last_run，跑完写回 kv。这样进程重启不会丢节奏，
也不会因为错过一次 tick 就永久停摆。

v2 的改动：所有巩固原语只在内核里实现一份，调度器只负责"什么时候跑"。
v1 的衰减在两处各写了一遍，两处一起错 —— 重复实现是 bug 的温床。
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
import traceback

from .kernel import MiniKernel, now


class Scheduler:
    """六种时间尺度，七个任务。"""

    # 失败任务的重试上限（2026-12-08）：到顶即结账，不再无限重试。
    # 与 task_flush(max_attempts=3) 同语义——两条路径必须一致，
    # 否则 _finish 的终点与 flush 的清扫阈值互相打架。
    MAX_ATTEMPTS = 3

    SCALES = {
        "flush":     dict(every=60,       desc="队列排空 / 重试"),
        "index":     dict(every=60,       desc="索引排空（encode 只是入队，daemon 必须接管）"),
        "decay":     dict(every=86400,    desc="热度衰减（增量；半衰 30 天，按天算足够）"),
        "resurface": dict(every=86400,    desc="主动浮现"),
        "dedupe":    dict(every=86400,    desc="近似去重"),
        "link":      dict(every=86400,    desc="建边"),
        "digest":    dict(every=604800,   desc="摘要树"),
        "replay":    dict(every=86400,    desc="序列重放（SWR）"),
        "archive":   dict(every=2592000,  desc="冷归档"),
        "renorm":    dict(every=86400,    desc="睡眠缩放（SHY：边衰减+热度归一）"),
        "train":     dict(every=604800,   desc="重训排序器（只进影子，不自动上线）"),
        # Phase B（2026-11-24）：自我模型每日快照。纯读聚合 + kv/journal 各一行，
        # 零副作用——"我是谁"要有可反查的出处（self_model.py E1）。
        "self_model": dict(every=86400,   desc="自我模型快照（人/事/承诺/身体）"),
        # 2026-12-01：自传每日重写——「我变了」要有叙事证据，不能靠手动 CLI。
        "self_story": dict(every=86400,   desc="自传重写（章节/转折）"),
        # 2026-12-01：承诺逾期结算——7 天未兑现记为失约（理由入 journal）。
        "promise":   dict(every=86400,    desc="承诺逾期结算（7 天未兑现→失约）"),
        # 阶段0 抽象。默认 off（kv abstract.on=0）——挂进调度只是为了"到点检查一次信息量"，
        # 不改变老库行为：真正跑不跑由累计信息量阈值决定（触发式，不是定时全量）。
        "abstract":  dict(every=86400,    desc="抽象（累计信息量触发；默认 off）"),
        # 阶段2 对账。只做"到期未裁决 → void"，不给自己判卷（外部证据才裁决）。
        # 没有 open 预测时是一次空 UPDATE，零副作用。
        "predict":   dict(every=3600,     desc="预测到期作废（对账靠外部裁决）"),
        # 自主性 v2（2026-11-25）：意识流一拍。默认 off（autonomy.goal=0）——
        # 到点只检查开关，不开就是一次空返回，老库行为零变化。
        "goal":      dict(every=600,      desc="目标栈 tick（五拍；无条件）"),
        # 阶段3 发散。默认 off；到点先看张力，不够就不想（不做定时空想）。
        "recombine": dict(every=86400,    desc="空闲重组（张力触发；默认 off）"),
        # 阶段6 当下：情境半衰 6h。衰减是惰性的（按 updated_at 算），
        # 定时任务只负责把归零的槽清成 0；没有槽时是一次空扫。
        "context":   dict(every=3600,     desc="情境衰减（半衰 6h）"),
        # 阶段7 重构。默认 off；开闸后每小时最多重构 3 条被用过 ≥5 次的。
        # 唯一会主动制造错误的机制：只改索引，raw 不动，可全局关闭。
        "reconstruct": dict(every=3600,   desc="重构式回忆（取用≥5次；默认 off）"),
        # 阶段8 空闲三模式。默认 off：走神也要有开关（尤其是反刍）。
        "idle":      dict(every=3600,     desc="空闲三模式（发散/整理/反刍；默认 off）"),
        # 阶段10 情绪接回。默认 off：把材料评价写回情态会改变检索排序，
        # 属于"会改行为"的动作，要显式开。
        "emotion":   dict(every=86400,    desc="情绪接回（材料→情态；默认 off）"),
        # G3 脱钩：REM 相把旧事的电荷降一点。默认 off（会改检索排序的长期形状）。
        "decouple":  dict(every=86400,    desc="情绪脱钩（REM 相 +0.15；默认 off）"),
        # 自主性 P0/P1：议程驱动的一次思考（只为最该想的那件花预算）。
        "think":     dict(every=1800,     desc="议程思考（默认 off；idle.agenda=1 开）"),
        "calibrate": dict(every=86400,    desc="阈值校准（需要 salience.ev=1）"),
        # 学习 L0.5：影子预测 + 误差归因。默认 off（会改边权）。
        "shadow":    dict(every=3600,     desc="影子预测（默认 off；shadow.on=1）"),
        "policy":    dict(every=86400,    desc="策略结算（默认 off；policy.on=1）"),
    }

    def __init__(self, k: MiniKernel):
        self.k = k

    # ------------------------------------------------ 秒级：索引
    def _claim(self, kind: str, limit: int, lease_sec: int = 300):
        """原子领取任务（租约）。

        为什么需要：没有租约时，4 个线程同时跑 task_index 会各自 SELECT 到
        同一批行 —— 实测做了 299 条的活（只需 100）。结果对（主键去重），
        但白烧 2/3 算力。规模一大就是真浪费。

        学 Codex 的 jobs 表：worker_id + ownership_token + lease_until。
        领取用一条 UPDATE 完成，靠 WHERE 条件保证「只有没被占或租约过期的能抢到」。
        进程崩了租约自然过期，不需要额外清理。
        """
        import os as _os, secrets
        t = now()
        until = (datetime.now(timezone.utc) + timedelta(seconds=lease_sec)).isoformat(timespec="seconds")
        wid = f"{_os.getpid()}"
        token = secrets.token_hex(8)

        ids = [r["id"] for r in self.k.db.execute(
            "SELECT id FROM task_queue WHERE kind=? AND done_at IS NULL "
            "AND (lease_until IS NULL OR lease_until < ?) ORDER BY id LIMIT ?",
            (kind, t, limit)).fetchall()]
        claimed = []
        for i in ids:
            cur = self.k.db.execute(
                "UPDATE task_queue SET worker_id=?,ownership_token=?,lease_until=? "
                "WHERE id=? AND done_at IS NULL AND (lease_until IS NULL OR lease_until < ?)",
                (wid, token, until, i, t))
            if cur.rowcount:
                claimed.append(i)
        return claimed, token, wid

    def _finish(self, task_id: int, token: str, *, error: str | None = None):
        """结账。必须校验 token —— 防止租约过期被别人接手后，老 worker 又来标记完成。

        2026-12-08：失败也要有终点。此前 error 路径只 attempts+1、永不 done，
        一条指向已删 raw 的 index 任务（`raw not found`）在生产累积到
        attempts=103000、卡了 10 天。队列因此永远显示"有积压"，
        goal 每拍都在做"把积压的 N 条索引建完"；做不成 → 该动作冷却 →
        退化成"看一眼系统是否还转着（心跳）"（占 24h 微目标 29%）。
        现在 attempts 到 MAX_ATTEMPTS 即 done，与 task_flush 的语义一致。
        """
        if error is None:
            self.k.db.execute(
                "UPDATE task_queue SET done_at=?,started_at=COALESCE(started_at,?),"
                "last_error=NULL,lease_until=NULL,ownership_token=NULL "
                "WHERE id=? AND ownership_token=?",
                (now(), now(), task_id, token))
        else:
            self.k.db.execute(
                "UPDATE task_queue SET attempts=attempts+1,last_error=?,"
                "started_at=COALESCE(started_at,?),"
                "done_at=CASE WHEN attempts+1>=? THEN ? ELSE done_at END,"
                "lease_until=NULL,ownership_token=NULL "
                "WHERE id=? AND ownership_token=?",
                (error[:500], now(), self.MAX_ATTEMPTS, now(), task_id, token))

    def task_index(self, limit: int = 100) -> int:
        """索引批次任务。**排空语义**：循环领取直到队列空（有安全上限）。

        曾经的静默缺陷：单次 claim(100) 后返回，用户写 300 条跑一次
        `mk index` 只有前 100 条被索引，其余永远不进检索、无任何提示。
        排空 + 返回总数才是"索引"的承诺。
        """
        n = 0
        for _ in range(200):            # 安全上限：防毒队列死循环
            claimed, token, _wid = self._claim("index", limit)
            if not claimed:
                break
            for tid in claimed:
                row = self.k.db.execute(
                    "SELECT payload FROM task_queue WHERE id=?", (tid,)).fetchone()
                try:
                    p = json.loads(row["payload"])
                    self.k.index_raw(p["raw_id"])
                    self._finish(tid, token)
                    n += 1
                except Exception as e:
                    self._finish(tid, token, error=str(e))
        return n

    # ------------------------------------------------ 分钟级：排空
    def task_flush(self, max_attempts: int = 3) -> dict:
        done = self.task_index()
        dead = self.k.db.execute(
            "UPDATE task_queue SET done_at=? WHERE done_at IS NULL AND attempts>=?",
            (now(), max_attempts)).rowcount
        pending = self.k.db.execute(
            "SELECT count(*) FROM task_queue WHERE done_at IS NULL").fetchone()[0]
        return {"done": done, "dead_lettered": dead, "pending": pending}

    # ------------------------------------------------ 小时级：衰减
    def task_decay(self) -> int:
        return self.k._decay()

    # ------------------------------------------------ 天级
    def task_resurface(self, n: int = 3) -> int:
        return len(self.k.resurface(n=n))

    def task_dedupe(self) -> int:
        return self.k._dedupe()

    def task_link(self) -> int:
        return self.k._link_terms()

    # ------------------------------------------------ 周级
    def task_digest(self) -> dict:
        r = self.k._build_digests()
        try:
            from . import abstraction
            r = dict(r) if isinstance(r, dict) else {}
            r["nested"] = abstraction.nest_schemas(self.k)
        except Exception as e:
            r = {"error": str(e)[:80]}
        return r

    def task_self_model(self) -> dict:
        from . import self_model
        snap = self_model.update(self.k)
        return {"persons": len(snap["persons"]), "values": len(snap["values"]),
                "promises": len(snap["promises"])}

    def task_self_story(self) -> dict:
        """每日重写自传：让「我以前不这样」有可反查的章节（self_story.rebuild）。"""
        from . import self_story
        r = self_story.rebuild(self.k)
        if r.get("skipped"):
            return {"skipped": r["skipped"]}
        return {"chapters": len(r.get("chapters") or []),
                "turning": len(r.get("turning") or [])}

    def task_promise(self) -> dict:
        """承诺逾期结算：7 天未兑现 → 失约（drop 理由入 journal）。"""
        from . import promise
        return promise.sweep(self.k)

    # ------------------------------------------------ 月级
    def task_replay(self) -> dict:
        return self.k.replay()

    def task_renorm(self) -> dict:
        return self.k.renorm()

    def task_train(self) -> dict:
        """每周重训一次排序器。**只进影子模式，永不自动上线。**

        为什么不在调度里自动开：模型上线改变的是"用户会看到什么"，
        这是产品决策，不是维护动作。定时任务能做的上限是"把新权重练好、
        把对照数据准备好"，点那个开关必须是人。
        """
        from . import ranker
        n = self.k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
        if n < 50:
            return {"skipped": f"只有 {n} 条记忆，先攒到 50 条再学"}
        last_n = int(float(self.k.kv_get("rank.n_at_train", 0) or 0))
        if last_n and n < last_n * 1.10:
            return {"skipped": f"新增不足 10%（{last_n}→{n}），不值得重训"}
        r = ranker.train(self.k)
        if not r.get("ok"):
            return {"skipped": r.get("why")}
        self.k.kv_set("rank.n_at_train", str(n))
        ev = r["eval"]
        return {"pairs": r["pairs"],
                "base_hit1": ev["base"]["hit@1"],
                "learn_hit1": ev["learn"]["hit@1"],
                "promoted": r["promoted"]}

    def task_archive(self) -> int:
        return self.k._archive()

    def task_abstract(self) -> dict:
        """阶段0：从同类条目抽公共槽位结构（写 schema_node）。

        触发式而非定时：信息量不足直接跳过；abstract.on 默认 off，
        老库的 tick 行为不变（只是多一条 skipped 记录）。
        """
        from . import abstraction
        r = abstraction.abstract(self.k)
        if r.get("skipped"):
            return {"skipped": r["skipped"]}
        return {"schemas": len(r["schemas"]), "coverage": r["coverage"],
                "support": sum(s["support"] for s in r["schemas"])}

    def task_predict(self) -> dict:
        """阶段2：把到期未裁决的预测作废（void）。不判卷、不改历史裁决。"""
        from . import predict as predict_mod
        n = predict_mod.expire(self.k)
        left = self.k.db.execute(
            "SELECT count(*) FROM prediction WHERE status='open'").fetchone()[0]
        return {"expired": n, "open": left}

    def task_goal(self) -> dict:
        """自主性 v2：一拍意识流（选举→分解→执行→结算→换岗）。"""
        from . import goal
        return goal.tick(self.k)

    def task_recombine(self) -> dict:
        """阶段3：张力够了才发散；不够就跳过（不做定时空想）。

        默认 off（kv recombine.on=0）：老库的 tick 只多一条 skipped。
        """
        from . import recombine as rc
        from . import salience
        # 2026-11-29 转正（recombine.on 已删）：张力够了才发散的条件保留。
        t = salience.tension(self.k)
        if t["tension"] < t["threshold"]:
            return {"skipped": f"张力 {t['tension']} < {t['threshold']}",
                    "focus": t["focus"]}
        rc.expire(self.k)
        r = rc.generate(self.k)
        return {"created": len(r.get("created") or []),
                "scanned": r.get("scanned"), "tension": t["tension"]}

    def task_context(self) -> dict:
        """阶段6：情境衰减。归零的不物理删（状态层不许抹）。"""
        from . import context as ctx
        zeros = ctx.decay(self.k)
        active = self.k.db.execute(
            "SELECT count(*) FROM context_slot WHERE weight >= ?",
            (ctx.FLOOR,)).fetchone()[0]
        return {"active": active, "zeroed": zeros}

    def task_reconstruct(self) -> dict:
        """阶段7：对"被用过 ≥5 次"的条目做一次重构（丢一句细节）。

        默认 off（kv reconstruct.on=0）——这是唯一会主动制造错误的机制，
        不默认打开。单次最多 3 条（reconstruct.max_per_tick），防批量改写。
        """
        from . import reconstruct as rc
        # 2026-11-29 转正（reconstruct.on 已删）：重构式回忆无条件——
        # 这是有界主动重构（CAP 上限 + engraved/legacy 豁免 + 单次 ≤3 条）。
        cap = int(float(self.k.kv_get("reconstruct.max_per_tick", "3") or 3))
        done = []
        for cand in rc.due(self.k, limit=cap):
            r = rc.reconstruct(self.k, cand["id"], mode="recall", force=True)
            if not r.get("skipped"):
                done.append({"id": cand["id"], "loss": r["detail_loss"]})
        return {"reconstructed": len(done), "detail": done}

    def task_idle(self) -> dict:
        """阶段8：一段 10 分钟的空闲。默认 off —— 走神也要有开关。"""
        from . import idle
        # 2026-11-29 转正（idle.on 已删）：日程式空闲由调用方显式发起。
        r = idle.run(self.k, minutes=10)
        return {"modes": [{m["mode"]: m.get("produced", 0)} for m in r["modes"]],
                "runs": r["runs"]}

    def task_emotion(self) -> dict:
        """阶段10：把最近一天的材料评价写回情态。默认 off。"""
        from . import emotion_loop as el
        # 2026-11-29 转正（emotion.on 已删）：材料评价写回情态无条件。
        r = el.absorb(self.k, days=1)
        return r

    def task_decouple(self) -> dict:
        """G3：一轮 REM 脱钩（每轮 +0.15，上限 0.8）。默认 off。"""
        from . import emotion_loop as el
        # 2026-11-29 转正（detach.on 已删）：REM 脱钩无条件
        # （夜班 consolidation 本来就跑，这是手动触发路）。
        return el.decouple(self.k, rounds=1)

    def task_think(self) -> dict:
        """P0：从议程里挑一件想。默认 off —— 自主思考会改库，不能默认开。"""
        # 2026-11-29 转正（think.on 已删）：注意力思考无条件
        # （resident 白天拍本就每拍跑，这是手动触发路）。
        from . import idle
        return idle.think(self.k)

    def task_policy(self) -> dict:
        """L3：给 7 天前的策略运行结算奖励。默认 off。"""
        from . import policy
        # 2026-11-29 转正（policy.on 已删）。
        return policy.settle(self.k)

    def task_shadow(self) -> dict:
        """L0.5：为新的连续对登记影子预测，按 RPE 归因（learn.on=1 才改边）。"""
        from . import shadow
        # 2026-11-29 转正（shadow.on 已删）。
        return shadow.run(self.k)

    def task_calibrate(self) -> dict:
        """P1：用"想过有没有产出"校准张力阈值。只有开了 EV 才校准（否则改的是没在用的数）。"""
        from . import salience
        # 2026-11-29 转正（salience.ev 已删）：阈值校准无条件。
        return salience.calibrate(self.k)

    # ------------------------------------------------ 调度循环
    def due(self) -> list[str]:
        out = []
        for name, cfg in self.SCALES.items():
            if cfg["every"] == 0:
                continue
            last = self.k.kv_get(f"last_run.{name}")
            if not last:
                out.append(name)
                continue
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(last)).total_seconds()
            except ValueError:
                out.append(name)
                continue
            if age >= cfg["every"]:
                out.append(name)
        return out

    def run_task(self, name: str) -> dict:
        fn = getattr(self, f"task_{name}")
        t0 = time.time()
        try:
            result = fn()
            err = None
        except Exception as e:
            result = None
            err = f"{e}\n{traceback.format_exc(limit=3)}"
        self.k.kv_set(f"last_run.{name}", now())
        if err:
            self.k._journal("task_fail", "kv", name, after={"err": err[:400]})
        return {"task": name, "result": result, "error": err,
                "seconds": round(time.time() - t0, 3)}

    def tick(self, *, force: list[str] | None = None) -> list[dict]:
        """跑一次该跑的任务。force 用于测试/手动触发。"""
        names = force if force is not None else self.due()
        return [self.run_task(n) for n in names]

    def loop(self, interval: float = 5.0, max_ticks: int | None = None):
        """常驻循环。生产上由 launchd/systemd 拉起，或跑在独立线程。

        Deprecated: 后续统一收口至 `BrainRuntime`（`mk.runtime.BrainRuntime`）单写者事件循环。
        """
        ticks = 0
        while max_ticks is None or ticks < max_ticks:
            self.task_index()                       # 秒级，每轮都跑
            for r in self.tick():
                print(f"[{now()}] {r['task']}: {r['result']} ({r['seconds']}s)"
                      + (f" ERR {r['error'][:120]}" if r["error"] else ""))
            ticks += 1
            if max_ticks is not None and ticks >= max_ticks:
                break
            time.sleep(interval)
