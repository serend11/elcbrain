"""独立游戏循环（2026-11-29，2026-11-30 P0 修复版）—— 游戏与交易同时进行。

world.id 是"主训练场"（交易，生计主场）；关卡世界是**并行游戏**：
它不占 world.id，由本循环独立推进（每拍：感知 → mind_loop 决策 → 执行）。

2026-11-30 P0 修复（审查报告 review-6fb1244a）：
  · 删除重复的 run()/__main__（第二个 run 曾覆盖带 game 参数的版本）
  · 撞墙状态只写一次（此前被下一行无条件覆盖）
  · 空间记忆记录 apply 之后的真实位置（此前滞后一步）
  · 每拍写 agent_trace（监督台终于看得见"他在玩"）
  · 全局课程账本 stages.games 在开新局时真的 attempt+1
  · DB 路径不再写死 <BRAIN_HOME>（环境变量 MK_DB 或参数优先）

拍间隔由 systemd 定（3 秒）；决策机制住在 mind_loop（通用认知层），
游戏只提供身体语义（affordances / apply / 可选 plan / tutor_queries）。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time as _time
from pathlib import Path

YIELD_LOG_COOLDOWN_S = 300.0
YIELD_LAST_KEY = "game_loop.yield_last"


# 关卡→游戏映射（2026-11-30 用户拍板定稿：18 关 = 17 游戏 + 遗迹）。
# 交易模拟（清单 17 号）不进关卡——交易是主训练场独立跑。
# 这是**课程内容**（先学哪个、后学哪个），不是认知逻辑：认知层不认识
# 任何具体游戏名，游戏只提供身体语义。换课程只改这张表，不动任何器官。
GAME_MAP = {
    1: "gomoku",          # 五子棋
    2: "xiangqi_end",     # 象棋残局（一步杀→两步杀）
    3: "minesweeper",     # 扫雷小径
    4: "dungeon",         # 迷宫探索（dungeon 玩法）
    5: "sokoban",         # 推箱子
    6: "sudoku4",         # 4×4 数独
    7: "game24",          # 24 点
    8: "hanoi",           # 汉诺塔
    9: "wordchain",       # 成语接龙
    10: "cyoa",           # 分支叙事
    11: "memory_pair",    # 记忆翻牌
    12: "timeline",       # 时间线拼图
    13: "twentyq",        # 20 问
    14: "seq_spot",       # 序列找茬
    15: "prisoner",       # 重复囚徒困境
    16: "auction",        # 拍卖竞价
    17: "concept_sort",   # 概念归类
    18: "dungeon",        # 遗迹（第 18 关，按同规则升级）
}


def _game_for_stage(stage: int) -> str | None:
    return GAME_MAP.get(stage)


# ────────────────────── P1⑦ 游戏让位（2026-12-11） ──────────────────────
# 定时游戏拍要让给"生活"：他此刻在读书/上网/交易/放空，就别硬推进棋局。
# 活动关键词统一住在 life.ACTIVITIES，这里只做非闯关活动判定。
def _focus_raw(k) -> str:
    """只读 life.focus（不触发 current() 的迁移副作用，热路径安全）。"""
    try:
        from . import life as _life
        return str(k.kv_get(getattr(_life, "FOCUS_KEY", "life.focus")) or "").strip()
    except Exception:                                       # noqa: BLE001
        return ""


def _nongame_intent(k) -> str:
    """当前目标意图若明显指向非游戏活动，返回它的 what（否则空串）。"""
    try:
        from . import goal as _goal
        from . import life as _life
        g = _goal._current_goal(k)
    except Exception:                                       # noqa: BLE001
        return ""
    what = str((g or {}).get("what") or "")
    act = _life.match_activity(what)
    return what[:60] if act and act != "stage_world" else ""


def yield_reason(k) -> str:
    """P1⑦ 游戏让位判据（2026-12-11 转正：game.yield_gate 已删）。""（空）=照常推进；非空=这一拍让给生活。

    · 显式 life.focus 且≠stage_world → 让位（他在读书/上网/交易/方块/放空…）。
    · 无显式 life.focus → 看目标意图：明显非游戏才让位；否则照常
      （没有生活意图时，闯关世界就是默认训练场，不能因"没表态"就停摆）。
    """
    focus = _focus_raw(k)
    if focus == "stage_world":
        return ""
    if focus:
        return f"life.focus={focus}"
    what = _nongame_intent(k)
    if what:
        return f"目标意图={what}"
    return ""


def _default_db() -> str:
    """库路径：MK_DB > 参数 > core/memory.db（生产）> 当前目录 memory.db（本地）。

    不再写死 <BRAIN_HOME>：生产目录里 core/memory.db 存在就用它；
    本地仓库根目录的 memory.db 存在就用它。两套环境同一份代码。
    """
    env = os.environ.get("MK_DB")
    if env:
        return env
    prod = Path(__file__).resolve().parent.parent / "memory.db"
    if prod.exists():
        return str(prod)
    return "memory.db"


# 签名只认局面，不认写入时间：_new_state 普遍带 "at": now()，
# 若把整份 state 都算进去，同布局重摇也会得到新签名，去重永远通过。
_SIG_VOLATILE = ("at", "updated_at", "created_at")


def _sig(st: dict) -> str:
    """局面的稳定签名（用于"失败刷新必须换内容"的全局账本去重）。"""
    clean = ({k: v for k, v in st.items() if k not in _SIG_VOLATILE}
             if isinstance(st, dict) else st)
    try:
        raw = json.dumps(clean, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        raw = repr(clean)
    return hashlib.md5(raw.encode()).hexdigest()


def _sim_key(st: dict, mod=None, world: str = "", stage: int = 0) -> str:
    """结构化局面键（只给 A 通路的相似度读侧用），没有就返回空串。

    `_sig()` 是 md5：任何一格不同就整串不同，状态级相似度会退化成"同世界
    常数"。但 `_sig` 被全局课程账本当**唯一键**用（`stages.attempt` 的
    last_sig 去重、episode id 取前 8 位），所以**不能替换**，只能另开一个
    口径。结构化键由世界提供（`mod.sim_key(st)`，与 semantics / plan /
    tutor_queries 一样属于身体语义）——通用层不知道哪些字段是每拍都变的
    账目（tick/visits/visit_hist），猜错会让键每拍都变、账本永远攒不出样本。

    世界没声明 `sim_key` 时（2026-12-10 P1②：26 世界里只有 dungeon 有），
    退回通用**粗粒度**键：世界+关卡+位置+实体规模。只用协议里到处都有的
    字段，不认识任何具体游戏；没有位置就不写位置，绝不拿整份 state 的 md5
    当局面键（那正是"同世界常数/每拍全新"两种坏情况的来源）。
    """
    fn = getattr(mod, "sim_key", None) if mod is not None else None
    if callable(fn):
        try:
            return str(fn(st) or "")
        except Exception:                                      # noqa: BLE001
            return ""
    return _coarse_key(st, world, stage)


def _coarse_key(st: dict, world: str, stage: int) -> str:
    """世界没声明 sim_key 时的通用粗粒度局面键（不认具体游戏）。"""
    parts = [str(world or "?"), f"s{int(stage or 0)}"]
    if isinstance(st, dict):
        for key in ("pos", "player"):
            v = st.get(key)
            if isinstance(v, (list, tuple)) and len(v) == 2:
                try:
                    parts.append(f"p{int(v[0])},{int(v[1])}")
                except (TypeError, ValueError):
                    pass
                break
        for key in ("agents", "entities", "enemies", "npcs", "bots", "mobs"):
            v = st.get(key)
            if isinstance(v, (list, dict)):
                parts.append(f"{key[:3]}{len(v)}")
    return "|".join(parts)


def _seed_state(k, gid: str, stage: int, attempt: int,
                salt: int = 0) -> None:
    """新局播种（M0）：同 (关卡, 尝试, 盐) → 同一局面。

    之前 `_new_state` 用 OS 随机，跨进程无法复查"那一局到底长什么样"；
    现在种子由尝试次数决定（每次开新局 attempts+1 本就不同），重摇用 salt
    分开。`game.seed=0` 可关（回到 OS 随机，仅调试用）。
    """
    if str(k.kv_get("game.seed") or "1") == "0":
        return
    key = f"{gid}|{int(stage)}|{int(attempt)}|{int(salt)}"
    random.seed(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


def _seed_tick(k, gid: str, stage: int, attempt: int,
               episode: str, step: int) -> None:
    """每拍播种：同 episode + step → 同一次世界随机序列。

    这保证世界动力学（发牌/事件/对手）可按 episode 逐位复查；决策层的
    探索仍是 `secrets`（人的选择不该被写死），两者分账。
    """
    if str(k.kv_get("game.seed") or "1") == "0":
        return
    key = f"{gid}|{int(stage)}|{int(attempt)}|{episode}|{int(step)}"
    random.seed(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


def _last_payload(act: str, repeat: int, blocked: bool) -> dict:
    """game_loop.last 的唯一构造点。

    撞墙 → aid 带 :blocked、repeat=99（下一拍换向的硬信号）；
    正常 → 原动作与原 repeat。此前这里在 if/else 后又被无条件覆盖，
    blocked 永远落不了库（P0-2）。
    """
    return {"aid": f"{act}:blocked" if blocked else act,
            "repeat": 99 if blocked else int(repeat or 0)}


def _trace_game(k, gid: str, stage: int, act: str, result: str,
                score: float | None, why: str | None = None,
                mode: str | None = None) -> None:
    """游戏拍的可见层：一条事实内心话，供监督台 /api/inner 读取。

    只陈述动作、依据与结果，不生成性格化台词；失败留痕，不干扰游戏拍。
    带上 plan/why 后，监督台能看见"为什么走这一步"，而不只是动作回放。
    """
    try:
        from .agent_trace import record as _record
        text = f"第{stage}关·{gid}：{act}"
        if why:
            text += f"（{why}）"
        if result:
            text += f" → {result}"
        _record(k, {"thought": text, "aid": act, "act": act,
                    "activity": gid, "mood": k.mood(),
                    "q_pick": score, "result": result,
                    "why": why, "mode": mode})
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("game_trace_error", "kv", None,
                       after={"game": gid, "error": f"{type(e).__name__}: {e}"[:120]})
        except Exception:
            pass


def tick(k, game: str | None = None) -> dict:
    """游戏的一拍：交给 cycle（mode="game"），关闭态逐位走旧路径。

    cycle.on=0 时 cycle.run 直接调 `_tick(k, game, None)`，行为与改造前
    完全一致；打开后 `_tick` 只多出"相标记 + 经历落账 + 工作空间广播"。
    """
    from . import cycle as _cycle
    return _cycle.run(k, mode="game", game=game)


def _shadow_settle(k, gid: str, mod, st_before, st_after, aid, r: dict) -> None:
    """非 dungeon 世界的影子账本：apply 之后补一条（只记录，不进决策）。

    为什么需要：只有 `dungeon.apply` 内部调 `predict_world`/`settle_world`，
    其它世界的影子表永远是空的 → 夜班只能从 dungeon 学（L4 的跨世界前提
    不成立，2026-12-05 发现）。这里按世界自己的 semantics 编码，W 编码器
    不支持的世界 `predict_world` 返回 None，零开销。

    dungeon 跳过：它自己已经写过，通用层再写会双写。
    """
    if gid == "dungeon":
        return
    if not isinstance(st_before, dict) or not isinstance(st_after, dict):
        return
    try:
        from . import shadow as _shadow
        sem_fn = getattr(mod, "semantics", None)
        sem = sem_fn(aid) if callable(sem_fn) else None
        pred = _shadow.predict_world(k, gid, st_before, aid, sem=sem)
        if pred is None or getattr(pred, "degraded", False) \
                or str(getattr(pred, "source", "")) == "none":
            return
        _shadow.settle_world(k, _shadow.WorldStep(
            world=gid, action=str(aid), pred=pred,
            sig_before=_sig(st_before), sig_after=_sig(st_after),
            done=bool(r.get("run_done")),
            reward=float(r.get("delta") or 0.0),
            state_after=st_after))
    except Exception:                                   # noqa: BLE001
        return


def _tick(k, game: str | None = None, cx=None) -> dict:
    """游戏的一拍（通用）：读状态 → mind_loop 决策 → 执行 → 结果回流。

    game 缺省时按 stages 当前关映射（GAME_MAP）；未映射的关 = 等待
    该游戏上线（如实 skipped，不硬编一个玩法）。

    cx 是 cycle.Context（可为 None）。为 None 时不写任何新账，保证关闭态
    逐位回退；非 None 时按相序标记 perceive/buffers/elaborate/propose/
    arbitrate/act/experience/broadcast/learn，并每拍写一条经历。
    """
    from .stages import state as _stst, report as _strep, attempt as _statt
    from .mind_loop import decide as _ml_decide, record_result as _ml_rec
    from .mind_loop import sem_key_of as mind_loop_sem_key
    from .adaptive import report as _adrep
    try:
        from . import bus as _bus
        _bus.begin_beat(k)
    except Exception:                                      # noqa: BLE001
        pass

    stg = _stst(k, "games")
    stage = int(stg.get("stage") or 1)
    from .worlds import REGISTRY
    gid = game or _game_for_stage(stage)

    # P1⑦ 游戏让位：只在**定时拍**（game 缺省）生效；显式 game=… 是"强制跑一局"
    # （测试 / 规则学习 / 单游戏练习），不参与让位。让位时**不改局面、不推进世界**。
    # Phase F2.5 防刷库：同 (reason, stage, focus) 在冷却窗内不重复写 journal，
    # 消灭独立 one-shot 进程每 15 分钟写 7,810 行 game_yield 的 SQLite 写锁风暴。
    if game is None:
        yr = yield_reason(k)
        if yr:
            _focus = _focus_raw(k)
            _sig_y = f"{yr[:80]}|{stage}|{_focus}"
            _now_ts = _time.time()
            _write_y = True
            try:
                _prev_y = json.loads(k.kv_get(YIELD_LAST_KEY) or "{}")
                if (isinstance(_prev_y, dict)
                        and _prev_y.get("sig") == _sig_y
                        and (_now_ts - float(_prev_y.get("ts") or 0.0))
                        < YIELD_LOG_COOLDOWN_S):
                    _write_y = False
            except Exception:                            # noqa: BLE001
                _write_y = True
            if _write_y:
                try:
                    k._journal("game_yield", "kv", None,
                               after={"reason": yr[:80], "stage": stage,
                                      "focus": _focus})
                    k.kv_set(YIELD_LAST_KEY, json.dumps(
                        {"sig": _sig_y, "ts": _now_ts}, ensure_ascii=False))
                except Exception:                        # noqa: BLE001
                    pass
            return {"skipped": f"让位生活：{yr}", "yield": yr, "stage": stage}

    def _blocked(why: str) -> dict:
        """想做但没有任何可用动作 → 记一条 capability 缺口（他自己发现不懂）。"""
        try:
            from . import gap as _gap
            _gap.from_blocked(k, str(gid or "unknown"), str(why))
        except Exception:                                   # noqa: BLE001
            pass
        return {"skipped": why}

    if not gid or gid not in REGISTRY:
        return _blocked(f"stage{stage} 的游戏（{gid or '未映射'}）尚未上线")

    from . import world as _w
    mod = _w.load(gid)
    _load = getattr(mod, "_load", None)
    _save = getattr(mod, "_save", None)
    _new = getattr(mod, "_new_state", None)
    if _load is None:
        return _blocked(f"{gid} 无 _load（非实时状态游戏）")

    st = _load(k)
    new_run = not bool(st)
    if new_run:
        if _new:
            # M0：开新局先播种（同关卡同尝试次数 → 同局面，可复查）。
            _seed_state(k, gid, stage,
                        int(_stst(k, "games").get("attempts") or 0) + 1, 0)
            _save(k, _new(k))
            st = _load(k)
        if not st:
            return _blocked("状态初始化失败")

    affs = mod.affordances(k)
    if not affs:
        # 首访自动初始化兜底：任一关第一次进入时自动建局——
        # _new_state（标准模式）→ beat（自带状态机）→ 再取候选
        if _new and _save:
            # 同一条兜底路径也要播种，否则重放会走到另一局。
            _seed_state(k, gid, stage,
                        int(_stst(k, "games").get("attempts") or 0) + 1, 0)
            _save(k, _new(k))
            affs = mod.affordances(k)
        if not affs and hasattr(mod, "beat"):
            mod.beat(k)
            affs = mod.affordances(k)

    # 全局课程账本：开新局 = attempt+1；签名与上次相同则重摇（最多 3 次）。
    # 先只比较签名，确认换出不同局面后才计数一次——attempt() 自身会 +1，
    # 若在重摇循环里直接调用，会把一次开局记成 2–3 次尝试。
    if new_run:
        for _i in range(3):
            if _sig(st) != str(_stst(k, "games").get("last_sig") or ""):
                break
            if _new and _save:
                # 重摇必须换盐：否则同一种子摇回同一局面，
                # "失败刷新必须换内容"会静默失效。
                _seed_state(k, gid, stage,
                            int(_stst(k, "games").get("attempts") or 0) + 1,
                            _i + 1)
                _save(k, _new(k))
                st = _load(k) or st
        _statt(k, "games", _sig(st))

    # 局面签名 / 技能轨迹 / 策略臂（C7）：一局内固定 mode；
    # 轨迹只存 (局面签名, 动作)，局结束由 bus 的 game.result 学技能。
    try:
        from . import fast_weight as _fw
        _fw.load_snapshot(k, world=gid)
    except Exception:                                      # noqa: BLE001
        pass
    _state_sig = _sig(st)
    # A 通路：结构化局面键（世界给；没有就空串 → 相似度读侧走老口径）。
    _sim_sig = _sim_key(st, mod, gid, stage)

    # cycle 打开时才有 episode：一局 = 一个聚合根，step 在局内严格递增。
    # 关闭态不写这个 kv，保证逐位回退。
    _episode = ""
    if cx is not None:
        _episode = str(k.kv_get(f"game.episode.{gid}") or "")
        # 局末会预建下一局状态，所以下一拍 new_run=False；判断"换局"必须
        # 看 episode 是否重建，不能只看 new_run（否则会把终局动作接到
        # 新局开局，学出一条不存在的转移）。
        _episode_new = bool(new_run) or not _episode
        if _episode_new:
            _episode = (f"{gid}:s{stage}:a"
                        f"{int(_stst(k, 'games').get('attempts') or 0)}"
                        f":{_state_sig[:8]}")
            k.kv_set(f"game.episode.{gid}", _episode)
        # M2：上一拍的动作在本拍才看到后果 → 先结算转移，再记本拍。
        cx.settle_transition(k, gid, _state_sig,
                             new_episode=_episode_new)
        cx.phase("perceive", {"world": gid, "stage": stage,
                              "new_run": bool(new_run),
                              "state_sig": _state_sig})
        cx.buffers(k)

    _mode = "plan"
    try:
        from . import strategy as _strategy
        if new_run:
            _mode = _strategy.choose(k, gid)
            k.kv_set(f"game.mode.{gid}", _mode)
            k.kv_set(f"game.traj.{gid}", "[]")
            k.kv_set(f"game.steps.{gid}", "0")
        else:
            _mode = str(k.kv_get(f"game.mode.{gid}") or "plan")
    except Exception as e:                                  # noqa: BLE001
        k._journal("game_strategy_error", "kv", None,
                   after={"game": gid, "error": f"{type(e).__name__}: {e}"[:120]})
    _traj = []
    _steps = 0
    try:
        _traj = json.loads(k.kv_get(f"game.traj.{gid}") or "[]")
        if not isinstance(_traj, list):
            _traj = []
        _steps = int(k.kv_get(f"game.steps.{gid}") or 0)
    except (TypeError, ValueError):
        _traj, _steps = [], 0

    # M0：本拍世界随机可复查（只在 cycle 打开、有 episode 时；关闭态
    # 不播种，保证旧路径逐位不变）。
    if cx is not None and _episode:
        try:
            _seed_tick(k, gid, stage,
                       int(_stst(k, "games").get("attempts") or 0),
                       _episode, _steps)
        except Exception as e:                          # noqa: BLE001
            k._journal("game_seed_error", "kv", None,
                       after={"game": gid,
                              "error": f"{type(e).__name__}: {e}"[:120]})

    # 攻略（可选）：世界自己给出 act_id → 检索词；没给就 None。
    queries = None
    try:
        fn = getattr(mod, "tutor_queries", None)
        if callable(fn):
            queries = fn(k)
    except Exception as e:                                  # noqa: BLE001
        k._journal("game_tutor_error", "kv", None,
                   after={"game": gid, "error": f"{type(e).__name__}: {e}"[:120]})

    last = json.loads(k.kv_get("game_loop.last") or "null") or {}
    ml = _ml_decide(k, gid,
                    observations=[{"kinds": [f"{gid}:stage{stage}",
                                             f"hp:{int((st.get('hp') or 20) // 20)}"]}],
                    affordances=affs,
                    tutor_queries=queries, guard_action=None,
                    last_aid=last.get("aid"), repeat=last.get("repeat", 0),
                    mode=_mode, state_sig=_state_sig, stage=stage,
                    rng_key=f"{_episode}|{_steps}",
                    state=st,
                    sim_key=_sim_sig, episode=_episode, step=_steps,
                    sem_for=(getattr(mod, "semantics", None)
                             if callable(getattr(mod, "semantics", None))
                             else None),
                    workspace_frame=(cx.frame if cx is not None else None))
    if cx is not None:
        cx.phase("elaborate", {"novelty": (ml.get("novelty") or [])[:8],
                               "mode": ml.get("mode")})
        cx.phase("propose", {"n": len(ml.get("proposals") or [])})
        cx.phase("arbitrate", {"act": ml.get("act"),
                               "decider": ml.get("decider"),
                               "mode": ml.get("mode")})
    if ml.get("skipped"):
        if cx is not None:
            # 没动作也是一次决策：如实落一行（coverage 不靠"成功"凑数）。
            cx.record_decision(
                k, gid, stage, ml, {"ok": False,
                                    "result": f"skipped:{ml['skipped']}"},
                state_sig=_state_sig, episode=_episode, step=_steps + 1,
                world=gid, sim_key=_sim_sig)
        return _blocked(str(ml["skipped"]))

    try:
        _traj.append({"sig": _state_sig, "act": ml["act"],
                      "decider": ml.get("decider") or "plan"})
        k.kv_set(f"game.traj.{gid}", json.dumps(_traj[-60:],
                                                ensure_ascii=False))
        _steps += 1
        k.kv_set(f"game.steps.{gid}", str(_steps))
    except Exception as e:                                  # noqa: BLE001
        k._journal("game_traj_error", "kv", None,
                   after={"game": gid, "error": f"{type(e).__name__}: {e}"[:120]})

    # 假设的主动检验（Pearl L2）：为验证一条假设，**故意**执行它的动作。
    # 闸门都在 reasoning.maybe_intervene 里（同类世界 / 间隔 / 证据上限 / 24h 过期），
    # 这里只负责"换掉这一拍的动作"并留痕。
    try:
        from . import reasoning as _rsn
        _plan = _rsn.maybe_intervene(k, gid, mod)
        if _plan and _plan.get("action"):
            _before = ml.get("act")
            ml["act"] = _plan["action"]
            ml["intervened"] = _plan["hid"]
            k._journal("hyp_intervention", "kv", None,
                       after={"hid": _plan["hid"], "action": _plan["action"],
                              "was": _before, "expected": _plan.get("expected")})
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("hyp_intervention_error", "kv", None,
                       after={"stage": "plan", "error": f"{type(e).__name__}: {e}"[:120]})
        except Exception:
            pass

    r = mod.apply(k, ml["act"])
    ok_flag = bool(r.get("ok"))

    # 一局结束就把输赢喂回假设（不是本局干预的什么都不做）
    try:
        from . import reasoning as _rsn2
        _rsn2.observe_episode(k, gid, r)
        if isinstance(r, dict) and r.get("run_done") and _episode:
            # 步骤级复盘：把这一局的误差最大几步挑出来，归因落在步上而不是全局
            _rsn2.review_episode_steps(k, gid, _episode)
    except Exception:                                       # noqa: BLE001
        pass

    # 影子账本（通用）：除 dungeon 外，世界自己的 apply 不写影子行 → 夜班永远
    # 只见 dungeon 一个世界（2026-12-05 发现）。这里在 apply 之后统一补一条，
    # 只记录、不进决策；不支持 W 编码器的世界 predict_world 返回 None，零开销。
    try:
        _st2_shadow = _load(k) or {}
        _shadow_settle(k, gid, mod, st, _st2_shadow, ml["act"], r)
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("game_shadow_error", "kv", None,
                       after={"game": gid,
                              "error": f"{type(e).__name__}: {e}"[:120]})
        except Exception:
            pass

    # 空间记忆（探索导航）：apply 之后重新读状态，记"现在在哪里"。
    # 旧版用 apply 前的 st，永远滞后一步（P0-9）。
    try:
        st2 = _load(k) or {}
        _np = st2.get("pos") if isinstance(st2, dict) else None
        _vkey = f"game_loop.visited.{gid}"
        _visited = json.loads(k.kv_get(_vkey) or "[]")
        if _np and list(_np) not in _visited:
            _visited.append(list(_np))
            k.kv_set(_vkey, json.dumps(_visited[-400:]))
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("game_visited_error", "kv", None,
                       after={"game": gid, "error": f"{type(e).__name__}: {e}"[:120]})
        except Exception:
            pass

    if cx is not None:
        cx.phase("act", {"aid": ml["act"], "ok": ok_flag,
                         "result": str(r.get("result") or "")[:80]})
        # 唯一写者：一拍一条经历（run_done 的行带 settled_at）。
        cx.record_decision(
            k, gid, stage, ml, r, state_sig=_state_sig, episode=_episode,
            step=_steps, world=gid, settled=bool(r.get("run_done")),
            sim_key=_sim_sig)
        # 工作空间在循环内广播；默认降频，run_done 强制一次（不制造风暴）。
        cx.broadcast(k, tick_n=_steps, force=bool(r.get("run_done")))

    _sem_for = (getattr(mod, "semantics", None)
                if callable(getattr(mod, "semantics", None)) else None)
    _sem_key = mind_loop_sem_key(k, gid, ml["act"], _sem_for)
    _ml_rec(k, gid, ml["act"], ok_flag, ml.get("feature_key"),
            sem_key=_sem_key)
    # 语义层记的是"这类动作**有没有用**"，不是"执行成功了吗"——后者几乎
    # 恒真，会让所有候选同偏移、排序不变（2026-12-06 A/B 实测零效应）。
    # 世界没给收益信号/终局 → None → 不记（不知道有没有用就不当经验）。
    if _sem_key:
        try:
            from . import semantic as _sem
            _u = _sem.useful(r)
            if _u is not None:
                _sem.record(k, _sem_key, _u)
        except Exception:                                   # noqa: BLE001
            pass
    if cx is not None:
        cx.learn({"record_result": ml["act"], "ok": ok_flag})

    # 撞墙 / 普通状态只写一次（P0-2）
    blocked = "撞墙" in (r.get("result") or "")
    k.kv_set("game_loop.last",
             json.dumps(_last_payload(ml["act"], ml.get("repeat", 0), blocked)))

    _trace_game(k, gid, stage, ml["act"], r.get("result"), ml.get("score"),
                ml.get("why"), ml.get("mode"))

    out = {"game": gid, "stage": stage, "act": ml["act"],
           "score": ml["score"], "why": ml.get("why"),
           "mode": _mode, "result": r.get("result")}
    if r.get("run_done"):
        # 结果回流已改为总线订阅（adaptive/stages/autonomy/skill/strategy）；
        # 总线异常时下方 fallback 仍直接更新前两个，不丢账。
        #
        # 胜负三态（2026-12-07 P0②）：世界**没有**胜负概念时（ledger/relay 的
        # 固定步数跑完、rulecard 的终局重放）result 里没有 won 键——那是
        # "跑完一局"，不是"输了"。此前一律 `bool(r.get("won"))` 落成 won=0，
        # 于是每一手自动走棋都被记成输，agenda 再据此立「卡在哪一步」目标。
        # 现在：有 won → True/False；没有 → None（未分胜负，不进胜负统计）。
        _won = r.get("won") if "won" in r else None
        out["run_done"] = True
        out["won"] = _won
        out["game_score"] = r.get("score")
        if cx is not None:
            # 下一拍是新局：episode 清空后按新局签名/尝试次数重建。
            k.kv_set(f"game.episode.{gid}", "")
            # 决策账本：一局结束，把终局结果回填给这一局所有决策
            # （可靠性仲裁只认账本事实；won=None = 无胜负，不是输）。
            try:
                from . import decision as _decision
                _decision.settle_episode(k, _episode, r.get("won"))
            except Exception:                           # noqa: BLE001
                pass
        k._journal("game_result", "kv", None,
                   after={"game": gid, "won": _won,
                          "stage": stage, "result": (r.get("result") or "")[:60]})
        # 终局胜负 → 知识缺口（"我不懂怎么赢"）。这是有后果的证据：
        # 动作执行几乎恒成功，真正说明"不懂"的是一局一局地输。
        # 缺口只入队（待办），由生活层的上网活动按预算消费。
        try:
            from . import gap as _gap, life as _life
            _gap.from_outcomes(
                k, gid, r.get("won"),
                query=_life.activity_label(k, gid),
                note=f"第{stage}关{(r.get('result') or '')[:40]}")
        except Exception:                               # noqa: BLE001
            pass
        # C7：一局结束 → 事件总线（skill/strategy/autonomy 各自订阅）
        # + 一条紧凑情景记忆进 raw。总线是同步的，技能在 reset 轨迹前学到。
        _deciders = [str(x.get("decider") or "") for x in _traj]
        _eff = max(("plan", "skill", "bandit"),
                   key=lambda m: (_deciders.count(m),
                                  -("plan", "skill", "bandit").index(m)))
        _payload = {
            "game": gid, "feature_key": gid, "stage": stage,
            "won": _won, "steps": int(_steps),
            "mode": _mode, "effective_mode": _eff, "traj": _traj[-60:],
            "acts": [str(x.get("act") or "") for x in _traj[-60:]],
        }
        try:
            from . import brain as _brain
            _settle = _brain.publish(
                k, "game.result", _payload, source="game_loop",
                priority=60, subject=gid,
                correlation_id=f"game:{gid}:{stage}")
            _errs = (_settle or {}).get("errors") or {}
            if "adaptive" in _errs and _won is not None:
                _adrep(k, gid, bool(_won))
            if "stages" in _errs and _won is not None:
                _strep(k, "games", bool(_won))
        except Exception as e:                          # noqa: BLE001
            k._journal("game_bus_error", "kv", None,
                       after={"game": gid,
                              "error": f"{type(e).__name__}: {e}"[:160]})
            try:
                if _won is not None:
                    _adrep(k, gid, bool(_won))
                    _strep(k, "games", bool(_won))
            except Exception as e2:                     # noqa: BLE001
                k._journal("game_settle_error", "kv", None,
                           after={"game": gid,
                                  "error": f"{type(e2).__name__}: {e2}"[:160]})
        try:
            _acts = "、".join(_payload["acts"][-8:]) or "无"
            _verdict = ("未分胜负" if _won is None
                        else ("获胜" if _won else "未胜"))
            _text = (f"游戏 {gid} 第{stage}关 {_steps} 步"
                     f"{_verdict}；最近动作：{_acts}")
            k.encode(_text, source="game")
        except Exception as e:                          # noqa: BLE001
            k._journal("game_episode_error", "kv", None,
                       after={"game": gid,
                              "error": f"{type(e).__name__}: {e}"[:160]})
        try:
            k.kv_set(f"game.traj.{gid}", "[]")
            k.kv_set(f"game.steps.{gid}", "0")
            k.kv_set(f"game_loop.visited.{gid}", "[]")
        except Exception:                               # noqa: BLE001
            pass
        # 下一局的策略臂要在这里选：run_done 已预建下一局 state，
        # 下一拍不会走 new_run；若只在 new_run 选，整场会一直用首局 mode。
        try:
            from . import strategy as _strategy2
            k.kv_set(f"game.mode.{gid}", _strategy2.choose(k, gid))
        except Exception as e:                          # noqa: BLE001
            k._journal("game_strategy_error", "kv", None,
                       after={"game": gid,
                              "error": f"{type(e).__name__}: {e}"[:120]})
        if _new and _save:
            _fresh = _new(k)
            _save(k, _fresh)
            # 下一局已经开始：全局课程账本在这里 +1（下一拍 state 非空，
            # 不会再走 new_run 分支；此前 attempts 永远停在 1）。
            try:
                _statt(k, "games", _sig(_fresh))
            except Exception as e:                      # noqa: BLE001
                k._journal("game_attempt_error", "kv", None,
                           after={"game": gid,
                                  "error": f"{type(e).__name__}: {e}"[:120]})
    # 关键：game_loop 是 systemd 的 one-shot（每拍一个进程），而 dungeon
    # 等世界为长驻进程设计了内存攒批。进程退出前必须 flush，否则状态、
    # 动作日志永远落不了库——线上表现就是同一格反复"移动到 5,3"，
    # 永远不结束、不产生 game.result、不学习。
    try:
        from . import fast_weight as _fw2
        _fw2.save_snapshot(k, world=gid)
    except Exception:                                      # noqa: BLE001
        pass
    try:
        _flush = getattr(mod, "flush", None)
        if callable(_flush):
            _flush(k)
    except Exception as e:                                  # noqa: BLE001
        k._journal("game_flush_error", "kv", None,
                   after={"game": gid, "error": f"{type(e).__name__}: {e}"[:120]})
    return out


def run(n: int = 1, game: str | None = None, db: str | None = None) -> list[dict]:
    """n 拍独立循环（systemd mk-game-loop 每次调 run(1)）。

    db 优先级：显式参数 > MK_DB > core/memory.db。
    只有这一个 run 定义（旧版第二个 run 会覆盖 game 参数，P0-1）。
    """
    try:
        from .kernel import MiniKernel
    except ImportError:                       # 直接 `python3 core/mk/game_loop.py`
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from mk.kernel import MiniKernel
    k = MiniKernel(str(db or _default_db()))
    try:
        return [tick(k, game) for _ in range(n)]
    finally:
        k.close()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="mk game loop")
    p.add_argument("n", nargs="?", type=int, default=1)
    p.add_argument("--game", default=None)
    p.add_argument("--db", default=None)
    a = p.parse_args()
    print(json.dumps(run(a.n, a.game, a.db), ensure_ascii=False))
