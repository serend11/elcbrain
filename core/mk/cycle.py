"""整人认知循环（2026-12-01，M0）—— 把"模块调度"收成一条可回放的拍。

为什么要有它（docs/方案-开放域路线图-2026-12-01.md M0.4）：
  以前 `game_loop.tick` 与 `resident.beat` 是两张手写清单：谁先读、谁后写、
  谁提案、谁仲裁、谁落账，全散在各处。M0 先立一个**周期契约**，不重写行为：
  同一拍按固定相序执行，模块只提案，唯一仲裁（mind_loop/action_circuit）、
  唯一写者（cycle → experience），工作空间从"事后观察"变成循环内广播。

相序（与路线图 9 相契约对齐，名字可微调）：
  perceive → buffers(body/affect/goals/wm/social) → elaborate → propose
  → arbitrate → act → experience.record → workspace.broadcast → learn hook

硬纪律：
  · 零 LLM、零 DNA；不写身份/偏好/台词；
  · `cycle.on` 默认 1（M0 双跑通过后转正）；显式 =0 时逐位走旧路径
    （game_loop._tick(k, game, None)）；
  · 打开后决策仍由旧引擎算，cycle 只加"相"、经历账本、转移结算与广播，
    保证双跑逐位一致；
  · 不制造事件风暴：workspace 广播按 `cycle.workspace_every` 降频；
  · 异常写 journal，不 `except: pass`。
"""
from __future__ import annotations

import json
import math
import time

from .util import now

# M2：上一拍的 (s,a) 要等**本拍**观测到 s' 才能结算成一条转移。
# 生产是 one-shot（每拍一个进程），所以待结算的 id 必须落 kv，不能放内存。
PENDING_KEY = "transition.pending.{world}"

PHASES = ("perceive", "buffers", "elaborate", "propose", "arbitrate",
          "act", "experience", "broadcast", "learn")

# P1③（2026-12-10）：值不值得记进"可学习"那本账的门槛。
# 人不是每拍都记：只有结果与模型预期不符、与目标相关、情绪被唤起时才巩固。
# 线上实测（12-10 部署后）：0.25 时 learn=1 占 17%（每 6 拍记 1 拍，等于没判断）；
# 0.6 时约 5%（只有真·强惊讶才过夜）。1~5% 是 P1 的可证伪指标。
LEARN_SALIENCE_MIN = 0.6


def on(k) -> bool:
    """认知循环总入口（2026-12-11 转正：cycle.on 已删，无条件启用）。"""
    return True


def _body_snap(k) -> dict:
    from . import interoception
    s = interoception.somatic(k)
    keys = ("fatigue", "valence", "arousal", "want", "cort", "energy")
    out = {x: s.get(x) for x in keys}
    errs = {x: s[x] for x in s if str(x).endswith("_error")}
    if errs:
        out["errors"] = errs
    return out


def _affect_snap(k) -> dict:
    m = k.mood()
    return {x: m.get(x) for x in ("valence", "arousal", "want", "repair")}


def _goals_snap(k) -> dict:
    try:
        tick_n = int(k.kv_get("goal.tick_n") or 0)
    except (TypeError, ValueError):
        tick_n = 0
    return {"tick_n": tick_n,
            "stack_empty": str(k.kv_get("goal.stack_empty") or "") == "1"}


def _wm_snap(k, *, mode: str = "", tick_n: int = 0) -> dict:
    """循环起点只读装配统一工作空间帧（不写 kv/不发事件，保持广播节流不变）。"""
    from . import workspace
    frame = workspace.build_frame(k, phase=mode, tick_n=tick_n)
    return {"beat": frame.get("beat"),
            "phase": frame.get("phase"),
            "focus": frame.get("focus"),
            "has_error": bool(frame.get("has_error")),
            "items": [x.get("source") for x in (frame.get("items") or [])][:8],
            "frame": frame}


def _social_snap(k) -> dict:
    rows = k.db.execute(
        "SELECT name, confidence FROM person_model "
        "ORDER BY confidence DESC LIMIT 5").fetchall()
    return {"others": [{"name": r["name"],
                        "confidence": round(float(r["confidence"] or 0), 3)}
                       for r in rows]}


class Context:
    """一拍的工作本：记相、记缓冲、落账、广播。只有 cycle 写 experience。"""

    def __init__(self, k, mode: str):
        self.mode = str(mode or "game")
        self.phases: list[str] = []
        self.snap: dict = {}
        self.frame: dict = {}
        self.tick = 0
        self.last_exp = ""
        self.last_ws: dict = {}
        self.last_transition: dict | None = None
        self._t0 = time.perf_counter()

    def phase(self, name: str, data: dict | None = None) -> None:
        self.phases.append(str(name))
        # 相载荷只留摘要，别把 proposals/状态整块塞进内存。
        self._last = {"phase": name, "data": data or {}}

    def buffers(self, k, **extra) -> dict:
        """并行只读缓冲：body/affect/goals/wm/social（不写共享存储）。"""
        fns = (("body", _body_snap), ("affect", _affect_snap),
               ("goals", _goals_snap),
               ("wm", lambda kk: _wm_snap(kk, mode=self.mode, tick_n=self.tick)),
               ("social", _social_snap))
        snap = dict(extra)
        for name, fn in fns:
            try:
                snap[name] = fn(k)
            except Exception as e:                         # noqa: BLE001
                err = f"{type(e).__name__}: {e}"[:120]
                snap[name] = {"error": err}
                try:
                    k._journal("cycle_buffer_error", "kv", None,
                               after={"phase": self.mode, "buffer": name,
                                      "error": err})
                except Exception as je:                    # noqa: BLE001
                    snap[name]["journal_error"] = (
                        f"{type(je).__name__}: {je}"[:80])
        self.snap = snap
        wm = snap.get("wm")
        self.frame = (wm.get("frame") if isinstance(wm, dict) else None) or {}
        self.phase("buffers", {"keys": sorted(snap)})
        return snap

    def _learn_gate(self, ml: dict, result: dict) -> tuple[str, float | None]:
        """P1③（2026-12-10）：这一拍值不值得记进"可学习"那本账（"1"/""）。

        salience = |结果 − 模型预期| × 目标相关 × (1+唤醒) × 预测可信
        结果走**收益轴**（0.5 为中）而不是"动作执行成功"：执行成功几乎恒真，
        拿它算误差只能得到常数。模型预期来自 W 的真读数（mind_loop 写入
        ml["predicted"]）；没有 W 读数、或这一步没有后果信号 → 恒不通过
        ——没有判断就不假装有。
        """
        pred = ml.get("predicted")
        if not isinstance(pred, (int, float)) or isinstance(pred, bool):
            return "", None
        try:
            delta = result.get("delta")
            if result.get("run_done") and result.get("won") is not None:
                outcome = 1.0 if result.get("won") else 0.0
            elif (isinstance(delta, (int, float))
                  and not isinstance(delta, bool) and delta):
                outcome = 0.5 + 0.5 * math.tanh(float(delta))
            else:
                # 没有后果信号的一步：**不记**。把 outcome 当中性 0.5 会让
                # 高预期（W≈1）的普通一步算出 0.5 的假 "surprise"——
                # 实测 learn 占比 44%，等于没有判断。没有后果就不值得记。
                return "", None
            surprise = abs(outcome - float(pred))
            try:
                arousal = max(0.0, min(1.0, float(
                    (self.snap.get("affect") or {}).get("arousal") or 0.0)))
            except (TypeError, ValueError):
                arousal = 0.0
            goal_rel = 0.6 if (self.snap.get("goals") or {}).get("stack_empty") else 1.0
            organs = ml.get("organs")
            trust = (1.0 if isinstance(organs, dict)
                     and organs.get("w") is not None else 0.5)
            sal = round(surprise * goal_rel * (1.0 + arousal) * trust, 4)
            return ("1" if sal >= LEARN_SALIENCE_MIN else ""), sal
        except Exception:                                       # noqa: BLE001
            return "", None

    def record_decision(self, k, gid: str, stage: int, ml: dict,
                        result: dict, *, state_sig: str, episode: str,
                        step: int, world: str, settled: bool = False,
                        sim_key: str = "") -> str:
        """唯一写者：一拍一条经历。调用 experience.record_game。

        sim_key 是世界给的结构化局面键（可为空）：只写进新列
        `experience.situation_key`，供 A 通路的相似度读侧用；老列不动。

        W/S/O 三头（2026-12-06）：`ml["organs"]` 里带本拍各头的读数时，
        写进 `meta.organs`——**账本是事实源**，S/O 未来重训要靠这些记录。
        没有读数（器官不可用/世界不可投影）时不加键，老调用方读到的逐位不变。
        """
        from . import experience
        self.tick = int(step or 0)
        learn, salience = self._learn_gate(ml, result)
        args = {"aid": str(ml.get("act") or ""),
                "repeat": ml.get("repeat"),
                "score": ml.get("score"),
                "feature_key": ml.get("feature_key")}
        meta = None
        organs = ml.get("organs")
        if isinstance(organs, dict) and organs:
            meta = {"organs": organs}
        if salience is not None:
            meta = dict(meta or {})
            meta["learn_salience"] = salience
        eid = experience.record_game(
            k, gid, int(stage or 0), ml, result,
            state_sig=state_sig, episode=episode, step=int(step or 0),
            world=world or gid, source="game", action_args=args,
            observation=f"stage{int(stage or 0)}|{str(state_sig)[:12]}",
            body=self.snap.get("body"), social=self.snap.get("social"),
            settled=settled, situation_key=str(sim_key or ""),
            extra_meta=meta, learn=learn)
        self.last_exp = eid
        # M2：记住这一拍，等下一拍看到 s' 再结算转移。局末不跨局结算。
        key = PENDING_KEY.format(world=world or gid)
        if not ml.get("act"):
            # 空转拍：没有"可执行的动作"，不制造一条假转移。
            k.kv_set(key, "")
        elif settled:
            # 局末动作的 s' 是"终局"，不是下一局开局：记下来，下一拍
            # 用終局符号学一条（赢了/输了是真实后果，不能丢）。
            # 无胜负世界（won=None）没有终局符号可记——跑完一局不是"输"，
            # 硬记 __terminal_loss 会把每一局都学成失败边（2026-12-07 P0②）。
            _w = result.get("won")
            _term = None if _w is None else ("win" if _w else "loss")
            k.kv_set(key, json.dumps(
                {"eid": eid, "step": int(step or 0), "terminal": _term},
                ensure_ascii=False))
        else:
            k.kv_set(key, json.dumps({"eid": eid, "step": int(step or 0)},
                                     ensure_ascii=False))
        self.phase("experience", {"id": eid})
        return eid

    def settle_transition(self, k, world: str, state_sig: str, *,
                          new_episode: bool = False) -> dict | None:
        """M2：用本拍观测到的 s' 结算上一拍 (s,a) → s'。

        跨局只学终局边（局末动作 → `__terminal_win/loss`）；普通动作
        不跨局硬连——新局的第一拍没有"上一局的下一状态"。
        """
        key = PENDING_KEY.format(world=world)
        raw = k.kv_get(key)
        if not raw:
            return None
        try:
            pend = json.loads(raw) or {}
        except (TypeError, ValueError):
            pend = {}
        # 先清再学：即使下面崩了，也不会把同一拍重复计数。
        k.kv_set(key, "")
        if str(k.kv_get("transition.learn") or "1") == "0":
            return {"skipped": "transition.learn=0"}
        eid = str(pend.get("eid") or "")
        if not eid:
            return None
        from . import experience, transition
        row = experience.fetch(k, eid)
        if not row:
            return {"skipped": "missing_experience"}
        exp = dict(row)
        terminal = str(pend.get("terminal") or "")
        if new_episode:
            # 跨局只允许一种边：终局动作 → 终局符号。普通动作的 s'
            # 在新局里不存在，硬接就是编造。
            if not terminal:
                return {"skipped": "new_episode"}
            exp["next_state"] = f"__terminal_{terminal}"
        else:
            exp["next_state"] = str(state_sig or "")
        # 先补进账本，再学 T：账本是事实源，T 只是它的投影。
        # 终局边也写进账本（next_state="__terminal_win/loss"），
        # 否则 rebuild 会把"赢了"这一条最关键的后果丢掉。
        experience.set_next(k, eid, str(exp["next_state"]))
        out = transition.update(k, exp)
        # 不在这里追加相：相序由 _tick 统一标记（否则 learn 会跑到
        # perceive 前面，v230 的相序契约会被破坏）。
        self.last_transition = out
        return out

    def broadcast(self, k, *, tick_n: int, force: bool = False) -> dict:
        """循环内广播相：工作空间定期刷新；run_done 时强制一次。"""
        try:
            every = max(1, int(k.kv_get("cycle.workspace_every") or 10))
        except (TypeError, ValueError):
            every = 10
        if not force and int(tick_n or 0) % every:
            out = {"skipped": "throttle", "every": every}
        else:
            from . import workspace
            out = workspace.tick(k, phase=self.mode, tick_n=int(tick_n or 0))
            if isinstance(out, dict):
                out["every"] = every
        self.last_ws = out if isinstance(out, dict) else {}
        self.phase("broadcast", {
            "skipped": self.last_ws.get("skipped"),
            "items": len(self.last_ws.get("items") or [])})
        return self.last_ws

    def learn(self, data: dict | None = None) -> None:
        self.phase("learn", data or {})

    def finish(self, k, out: dict | None = None) -> None:
        """一拍收尾：一页 compact 快照（不逐相写 journal，避免事件风暴）。"""
        st = {"at": now(), "mode": self.mode, "phases": list(self.phases),
              "tick": self.tick, "act": (out or {}).get("act"),
              "experience": self.last_exp,
              "broadcast": self.last_ws,
              "ms": round((time.perf_counter() - self._t0) * 1000, 1)}
        try:
            k.kv_set("cycle.last", json.dumps(st, ensure_ascii=False))
        except Exception as e:                             # noqa: BLE001
            try:
                k._journal("cycle_finish_error", "kv", None,
                           after={"error": f"{type(e).__name__}: {e}"[:120]})
            except Exception as je:                        # noqa: BLE001
                st["journal_error"] = f"{type(je).__name__}: {je}"[:80]


def after(k, *, mode: str = "life", out: dict | None = None) -> dict:
    """常驻拍的生命钩子：不重排 resident.beat，只补 record/learn 相。"""
    out = out if isinstance(out, dict) else {}
    tick = int(out.get("beat") or out.get("tick") or 0)
    at = str(out.get("at") or now())
    day = at[:10]
    world = ""
    try:
        from . import life
        world = str(life.current(k) or "")
    except Exception as e:                                 # noqa: BLE001
        try:
            k._journal("cycle_life_error", "kv", None,
                       after={"error": f"{type(e).__name__}: {e}"[:120]})
        except Exception as je:                            # noqa: BLE001
            out["cycle_journal_error"] = f"{type(je).__name__}: {je}"[:80]
    goal = out.get("goal") if isinstance(out.get("goal"), dict) else {}
    action = str(goal.get("action") or "beat")
    err = out.get("error")
    _life = out.get("life") if isinstance(out.get("life"), dict) else {}
    _web = _life.get("web") if isinstance(_life.get("web"), dict) else {}
    _real_web = bool(_web and not _web.get("skipped"))
    _web_got = (int(_web.get("visits") or 0) + int(_web.get("claims") or 0)) if _real_web else 0
    _life_learn = "1" if (_real_web and (_web_got > 0 or not _web.get("ok"))) else ""
    obs = {"goal_action": goal.get("action"),
           "life": bool(out.get("life")),
           "think": bool(out.get("think")),
           "sections": sorted((out.get("sections") or {}).keys())[:12]}
    cx = Context(k, mode)
    snap = cx.buffers(k)
    from . import experience
    eid = experience.record(
        k, activity=world or "life", action=action,
        outcome="error" if err else "ok",
        situation=str(out.get("phase") or ""),
        observation=json.dumps(obs, ensure_ascii=False, sort_keys=True),
        stream=f"life:{day}", seq=tick, type="life.beat", episode=day,
        step=tick, world=world, source="resident",
        situation_key=f"{world or 'life'}|s0|{action}",
        action_args={"action": action},
        body=snap.get("body"), social=snap.get("social"),
        settled_at=now(), learn=_life_learn)
    cx.learn({"life": eid})
    cx.finish(k, out)
    # Phase U1：清理假心跳决策 —— 仅当发生真实可证伪事件（非跳过上网 / 真实目标动作 / 真实异常）时，
    # 才记入 decision_log 与 predict.note_outcome；纯心跳（action=="beat" 且无真实上网且无异常）不写假 +1 决策。
    _has_real_decision = _real_web or (action != "beat") or bool(err)
    if _has_real_decision:
        try:
            from . import decision as _decision
            if _real_web:
                _rw = 1.0 if _web_got > 0 else -1.0
            else:
                _rw = -1.0 if err else 1.0
            # V1（断轴突）：非游戏行也带 read_value（事前中性成功率 0.5）——
            # 否则被 decision.pairs 的 `read_value IS NOT NULL` 过滤，进不了仲裁的
            # 可靠性账本。不是编造读数：这一拍决策前没有打分量纲，给中性先验。
            _decision.record(
                k, world=world or "life", step=tick,
                state_sig=f"{world or 'life'}|s0|{action}",
                chosen=action, source="resident", value=0.5,
                settle_reward=_rw)
        except Exception as e:                             # noqa: BLE001
            try:
                k._journal("cycle_decision_err", "kv", None,
                           after={"err": f"{type(e).__name__}: {e}"[:120],
                                  "where": "after"})
            except Exception:                              # noqa: BLE001
                pass
        try:
            from . import predict as _predict
            if _real_web:
                _predict.note_outcome(
                    k, claim="这次上网能拿到新东西",
                    falsifier="若本次没有新增访问/主张（visits+claims=0）即算错",
                    hit=_web_got > 0, category="life_web",
                    note=f"visits={_web.get('visits')}; claims={_web.get('claims')}")
            elif not _web:
                _act2 = world or "life"
                _predict.note_outcome(
                    k, claim=f"这一拍「{_act2}|{action}」会顺利（无报错）",
                    falsifier="若这一拍报错即算错",
                    hit=(err is None or err is False), category=f"life_{_act2}",
                    note=f"action={action}; err={bool(err)}")
        except Exception:                                  # noqa: BLE001
            pass
    return {"recorded": eid, "phase": "life", "tick": tick, "world": world}


TALK_SEQ_KEY = "talk.turn.{day}"


def talk(k, text: str = "") -> dict:
    """对话一拍（M0 talk 模式）：voice 作答 + 一条 talk.turn 经历。

    只做包装，不改 voice 的任何判断；对话因此进入同一本经历账本，
    与游戏/生活分享同一套 episode/seq/body 结构。cycle.on=0 时逐位回退
    到旧的 voice.reply（不写经历）。
    """
    text = str(text or "").strip()
    if not text:
        return {"skipped": "talk 需要 text"}
    cx = Context(k, "talk")
    snap = cx.buffers(k)
    from . import voice
    r = voice.reply(k, text, workspace_frame=cx.frame)
    day = now()[:10]
    key = TALK_SEQ_KEY.format(day=day)
    seq = int(k.kv_get(key) or 0) + 1
    k.kv_set(key, str(seq))
    from . import experience
    eid = experience.record(
        k, activity="talk", action="reply",
        outcome=str(r.get("kind") or ""),
        situation=str(r.get("kind") or ""),
        observation="", mode="talk",
        stream=f"talk:{day}", seq=seq, type="talk.turn",
        episode=f"talk:{day}", step=seq, world="talk", source="talk",
        language=str(r.get("reply") or ""),
        action_args={"text": text[:500]},
        meta={"text": text[:500], "kind": r.get("kind")},
        body=snap.get("body"), social=snap.get("social"),
        settled_at=now())
    cx.learn({"talk": eid})
    cx.finish(k, {"kind": r.get("kind")})
    # P0（2026-12-11）：对话拍同样登记进决策账本并就地回填。
    # 结算：这一轮回复说成了=+1；没答成（异常/空）= -1。kind 作为状态签名，
    # 便于事后按"这类问题答得准不准"做可靠性统计。
    try:
        from . import decision as _decision
        _kind = str(r.get("kind") or "reply")
        _decision.record(
            k, world="talk", step=seq,
            state_sig=f"talk|{_kind}",
            chosen=_kind, source="talk", value=0.5,
            settle_reward=1.0 if r.get("ok") else -1.0)
    except Exception as e:                                 # noqa: BLE001
        try:
            k._journal("cycle_decision_err", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:120],
                              "where": "talk"})
        except Exception:                                  # noqa: BLE001
            pass
    out = dict(r)
    out["experience"] = eid
    return out


def run(k, mode: str = "game", **kw) -> dict:
    """一拍入口。game/life/talk 三种模式。"""
    mode = str(mode or "game")
    if mode == "game":
        from . import game_loop
        cx = Context(k, mode)
        out = game_loop._tick(k, kw.get("game"), cx)
        cx.finish(k, out)
        return out
    if mode == "life":
        return after(k, mode=mode, out=kw.get("out"))
    if mode == "talk":
        return talk(k, str(kw.get("text") or ""))
    return {"skipped": f"未知 mode={mode}"}


def status(k) -> dict:
    """体检：开关、最近一拍、相序。"""
    try:
        last = json.loads(k.kv_get("cycle.last") or "{}")
    except (TypeError, ValueError):
        last = {}
    return {"on": on(k), "phases": list(PHASES), "last": last}
