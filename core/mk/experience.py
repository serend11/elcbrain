"""经历账本（2026-12-01，B0/M0.2）—— 模拟人生的第一层地基。

为什么先做这个：
  游戏/人生要能"养脑"，每一步必须留下可追溯的结构化经历：
  时间、情境、动作、预期、实际结果、预测误差、奖励、置信度。
  没有它，睡眠不知道重放什么，语言不知道自己在说什么，元认知不知道
  自己错在哪，技能也无法从"成功轨迹"里提炼。

约束：
  · raw 仍然不可变；经历是**派生账本**，可 DROP 重建；
  · 零 LLM、零 DNA：只存结构化事实，不写身份/偏好/台词；
  · 写者唯一：只有 cycle 写 experience；读在任何地方都安全；
  · 预测误差 = |actual - predicted|，不是训练梯度，只做注意/学习信号；
  · 确定性 id：`sha256(stream|seq|type|body)`，**不含墙钟**；
  · 同一聚合根（stream）内 seq 严格递增，写入幂等（INSERT OR IGNORE）。

字段分两层：
  旧列（activity/action/outcome/situation/...）保持兼容；
  新列（stream/seq/type/episode/step/world/source/action_args/body/social/
  settled_at/...）供 M0 的"整人认知循环"按拍记账与回放。

文献：
  · McClelland et al. 1995：海马快速情景记忆 + 皮层慢学习；
  · Schaul et al. 2016：优先回放高价值/高惊讶经历；
  · Lake et al. 2017：像人一样学习需要经历、因果与组合性。
"""
from __future__ import annotations

import hashlib
import json
import math

from .util import now

TABLE = "experience"

# 建表列（新库一次到位；老库用 _migrate 补列）。
_COLS = (
    "id", "at", "stream", "seq", "type", "episode", "step", "world",
    "world_version", "source", "activity", "action", "action_args",
    "outcome", "situation", "observation", "next_state", "mode", "why",
    "predicted", "actual", "surprise", "reward", "confidence", "stage",
    "feature_key", "body", "social", "language", "causation_id",
    "correlation_id", "learn", "settled_at", "meta",
    # A 通路（2026-12-05）新增两列，纯追加、默认空/None：
    #   situation_key  结构化局面键（世界提供，保留"哪些 cell 不同"）；
    #   reward_signal  收益信号（比 reward 更细的口径，如位移塑形）。
    # 老列一个都没动：老调用方读到的 reward/situation 逐位不变。
    "situation_key", "reward_signal",
)

_DDL = (
    "id TEXT PRIMARY KEY, at TEXT NOT NULL,"
    " stream TEXT DEFAULT '', seq INTEGER DEFAULT 0,"
    " type TEXT DEFAULT '', episode TEXT DEFAULT '', step INTEGER DEFAULT 0,"
    " world TEXT DEFAULT '', world_version TEXT DEFAULT '',"
    " source TEXT DEFAULT '', activity TEXT, action TEXT,"
    " action_args TEXT DEFAULT '{}', outcome TEXT, situation TEXT,"
    " observation TEXT, next_state TEXT DEFAULT '',"
    " mode TEXT DEFAULT '', why TEXT DEFAULT '',"
    " predicted REAL, actual REAL, surprise REAL, reward REAL,"
    " confidence REAL, stage INTEGER DEFAULT 0,"
    " feature_key TEXT DEFAULT '', body TEXT DEFAULT '{}',"
    " social TEXT DEFAULT '{}', language TEXT DEFAULT '',"
    " causation_id TEXT DEFAULT '', correlation_id TEXT DEFAULT '',"
    " learn TEXT DEFAULT '', settled_at TEXT, meta TEXT DEFAULT '{}',"
    " situation_key TEXT DEFAULT '', reward_signal REAL,"
    " command_id TEXT DEFAULT '', delay_ticks INTEGER DEFAULT 0,"
    " provenance TEXT DEFAULT 'self_exp', telemetry BLOB"
)

# 老库补列：列名 → DDL 类型片段。
_MIGRATE = (
    ("stream", "TEXT DEFAULT ''"), ("seq", "INTEGER DEFAULT 0"),
    ("type", "TEXT DEFAULT ''"), ("episode", "TEXT DEFAULT ''"),
    ("step", "INTEGER DEFAULT 0"), ("world", "TEXT DEFAULT ''"),
    ("world_version", "TEXT DEFAULT ''"), ("source", "TEXT DEFAULT ''"),
    ("action_args", "TEXT DEFAULT '{}'"), ("next_state", "TEXT DEFAULT ''"),
    ("body", "TEXT DEFAULT '{}'"),
    ("social", "TEXT DEFAULT '{}'"), ("language", "TEXT DEFAULT ''"),
    ("causation_id", "TEXT DEFAULT ''"), ("correlation_id", "TEXT DEFAULT ''"),
    ("learn", "TEXT DEFAULT ''"), ("settled_at", "TEXT"),
    ("meta", "TEXT DEFAULT '{}'"),
    ("situation_key", "TEXT DEFAULT ''"), ("reward_signal", "REAL"),
    ("command_id", "TEXT DEFAULT ''"), ("delay_ticks", "INTEGER DEFAULT 0"),
    ("provenance", "TEXT DEFAULT 'self_exp'"), ("telemetry", "BLOB"),
)


def _ensure(k) -> None:
    if getattr(k, "_exp_ready", False):
        return
    k.db.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} ({_DDL})")
    have = {r["name"] for r in k.db.execute(f"PRAGMA table_info({TABLE})")}
    for col, ddl in _MIGRATE:
        if col not in have:
            k.db.execute(f"ALTER TABLE {TABLE} ADD COLUMN {col} {ddl}")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_exp_stream ON {TABLE}(stream, seq)")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_exp_episode ON {TABLE}(episode, step)")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_exp_activity ON {TABLE}(activity, seq)")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_exp_type ON {TABLE}(type, seq)")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_exp_settled ON {TABLE}(settled_at)")
    k.db.commit()
    k._exp_ready = True


def _canon(obj) -> str:
    """规范化 JSON：key 排序、紧凑，参与确定性 id，不参与写入顺序。"""
    try:
        return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                          default=str, separators=(",", ":"))
    except (TypeError, ValueError):
        return repr(obj)


def _json(obj) -> str:
    if obj is None:
        return "{}"
    if isinstance(obj, str):
        return obj
    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return json.dumps({"repr": repr(obj)}, ensure_ascii=False)


def _eid(stream: str, seq: int, typ: str, body: str) -> str:
    """确定性经历 id：不含墙钟，同聚合根同序号同内容 → 同 id。"""
    raw = f"{stream}|{int(seq)}|{typ}|{body}"
    return "exp_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _next_seq(k, stream: str) -> int:
    _ensure(k)
    r = k.db.execute(
        f"SELECT COALESCE(MAX(seq), 0) AS n FROM {TABLE} WHERE stream=?",
        (stream,)).fetchone()
    return int(r["n"] or 0) + 1


def _insert(k, row: dict) -> str:
    _ensure(k)
    vals = tuple(row.get(c) for c in _COLS)
    k.db.execute(
        f"INSERT OR IGNORE INTO {TABLE}({','.join(_COLS)})"
        f" VALUES({','.join('?' * len(_COLS))})", vals)
    k.db.commit()
    return str(row["id"])


def record(k, *, activity: str, action: str, outcome: str = "",
           situation: str = "", observation: str = "", mode: str = "",
           why: str = "", predicted: float | None = None,
           actual: float | None = None, reward: float = 0.0,
           confidence: float | None = None, stage: int = 0,
           feature_key: str = "", meta: dict | None = None,
           at: str | None = None, stream: str = "", seq: int | None = None,
           type: str = "", episode: str = "", step: int = 0,
           world: str = "", source: str = "", action_args: dict | None = None,
           body: dict | None = None, social: dict | None = None,
           language: str = "", settled_at: str | None = None,
           situation_key: str = "", reward_signal: float | None = None,
           learn: str = "") -> str:
    """写一条经历；返回 id。

    兼容旧调用（无 stream/seq 时沿用旧 id 规则）；新调用（cycle/game_loop）
    必须给 stream+seq，用确定性 id，幂等靠 INSERT OR IGNORE。

    situation_key / reward_signal 是 A 通路的新增列（默认空/None）：前者是
    世界给的结构化局面键，后者是比 reward 更细的收益信号。都不进 id、
    都不改老列，老调用方读到的东西逐位不变。
    """
    at = at or now()
    pred = None if predicted is None else round(float(predicted), 6)
    act = None if actual is None else round(float(actual), 6)
    surprise = (round(abs(act - pred), 6)
                if pred is not None and act is not None else None)
    conf = (round(float(confidence), 4) if confidence is not None else None)
    typ = str(type or "step")
    stream = str(stream or f"exp:{activity or 'misc'}")
    _seq = int(seq) if seq is not None else _next_seq(k, stream)
    _step = int(step or 0)
    aid_args = _json(action_args or {})
    # id 的 body 只含稳定语义字段；at/settled_at/body/social 不进 id，
    # 否则同一经历会因为墙钟或读数时刻不同而得到新 id。
    stable = _canon({
        "episode": episode, "step": _step, "world": world,
        "activity": activity, "action": action, "args": aid_args,
        "outcome": outcome, "situation": situation,
        "observation": observation,
    })
    eid = (str(_eid(stream, _seq, typ, stable)) if seq is not None
           else "exp_" + hashlib.sha1(
               "|".join((at, activity or "", action or "", situation or "",
                         outcome or "")).encode("utf-8")).hexdigest()[:16])
    return _insert(k, {
        "id": eid, "at": at, "stream": stream, "seq": _seq, "type": typ,
        "episode": episode, "step": _step, "world": world,
        "world_version": "", "source": source, "activity": activity,
        "action": action, "action_args": aid_args, "outcome": outcome,
        "situation": situation, "observation": observation,
        "next_state": "", "mode": mode,
        "why": why, "predicted": pred, "actual": act, "surprise": surprise,
        "reward": round(float(reward), 6), "confidence": conf,
        "stage": int(stage or 0), "feature_key": feature_key,
        "body": _json(body), "social": _json(social),
        "language": str(language or "")[:4000],
        "causation_id": "", "correlation_id": "", "learn": str(learn or ""),
        "settled_at": settled_at, "meta": _json(meta),
        "situation_key": str(situation_key or ""),
        "reward_signal": (None if reward_signal is None
                          else round(float(reward_signal), 6)),
    })


def recent(k, limit: int = 20) -> list[dict]:
    _ensure(k)
    rows = k.db.execute(
        f"SELECT * FROM {TABLE} ORDER BY rowid DESC LIMIT ?",
        (max(0, int(limit)),)).fetchall()
    return [dict(r) for r in rows]


def recall(k, *, activity: str | None = None, action: str | None = None,
           outcome: str | None = None, limit: int = 50) -> list[dict]:
    """按角色/结果回查经历；只做等值过滤，复杂语义交给检索层。"""
    _ensure(k)
    where, args = [], []
    for col, val in (("activity", activity), ("action", action),
                     ("outcome", outcome)):
        if val is not None:
            where.append(f"{col}=?")
            args.append(val)
    sql = f"SELECT * FROM {TABLE}"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY rowid DESC LIMIT ?"
    args.append(max(0, int(limit)))
    return [dict(r) for r in k.db.execute(sql, tuple(args)).fetchall()]


def by_episode(k, episode: str, limit: int = 10000) -> list[dict]:
    """按 episode 回放：同一局/同一天的步骤按 step 升序。"""
    _ensure(k)
    rows = k.db.execute(
        f"SELECT * FROM {TABLE} WHERE episode=? ORDER BY step, seq, rowid"
        " LIMIT ?", (str(episode), max(1, int(limit)))).fetchall()
    return [dict(r) for r in rows]


def fetch(k, eid: str) -> dict | None:
    """按 id 取一条经历；不存在返回 None（M2 结算上一拍转移用）。"""
    _ensure(k)
    if not eid:
        return None
    row = k.db.execute(
        f"SELECT * FROM {TABLE} WHERE id=?", (str(eid),)).fetchone()
    return dict(row) if row else None


def set_next(k, eid: str, next_state: str) -> bool:
    """补记这一拍观测到的 s'（只在为空时写，幂等）。

    经历是派生账本：正文（动作/结果）写入后不再改；s' 在下一拍才
    知道，属于同一条经历的**时序补全**。补上它，`wm_transition` 才能
    从账本重放重建（否则 T 只是运行内存里的临时产物）。
    """
    _ensure(k)
    if not eid or not next_state:
        return False
    cur = k.db.execute(
        f"UPDATE {TABLE} SET next_state=? WHERE id=?"
        " AND (next_state IS NULL OR next_state='')",
        (str(next_state), str(eid)))
    return bool(cur.rowcount)


def stats(k, activity: str | None = None) -> dict:
    _ensure(k)
    sql = (f"SELECT count(*) AS n, avg(surprise) AS surprise,"
           f" avg(reward) AS reward, avg(actual) AS success"
           f" FROM {TABLE}")
    args = ()
    if activity:
        sql += " WHERE activity=?"
        args = (activity,)
    r = k.db.execute(sql, args).fetchone()
    return {"n": int(r["n"] or 0),
            "surprise": round(float(r["surprise"] or 0.0), 4),
            "reward": round(float(r["reward"] or 0.0), 4),
            "success": round(float(r["success"] or 0.0), 4)}


def record_game(k, gid: str, stage: int, ml: dict, result: dict,
                *, state_sig: str = "", observation: str = "",
                episode: str = "", step: int = 0, world: str = "",
                source: str = "game", action_args: dict | None = None,
                body: dict | None = None, social: dict | None = None,
                settled: bool = False, situation_key: str = "",
                reward_signal: float | None = None,
                extra_meta: dict | None = None, learn: str = "") -> str:
    """把一局游戏的一拍写成经历；由 cycle 在每拍调用（单写者）。

    `reward` 仍是任务口径（result.delta / 终局 ±1），逐位不变；收益信号走
    新列 `reward_signal`：优先取世界在 result 里给的 `signal`，其次取显式
    参数，都没有就写 NULL（老行为）。

    extra_meta（2026-12-06）：调用方要额外记进 meta 的键（如 W/S/O 三头的
    读数）。为 None 时不改变任何东西；给定时并入既有 meta，不覆盖老键。

    learn（2026-12-10 P1③）是调用方（cycle）算好的"值不值得记"门控结果：
    "1" = 这一拍结果与模型预期不符且与目标相关，值得巩固；"" = 不值得。
    门控判断不在账本里做——账本只存事实。
    """
    sr = ml.get("success_rate") or {}
    if isinstance(sr, dict) and int(sr.get("n") or 0) > 0:
        predicted = float(sr.get("ok") or 0) / float(sr.get("n") or 1)
        confidence = min(1.0, int(sr.get("n") or 0) / 10.0)
    else:
        predicted = 0.5
        confidence = 0.1
    # P1①（2026-12-10）：调用方给了 W 的真读数（0.5+0.5·tanh(reward)）时，
    # 用模型自己的预期当 predicted——经历的 surprise 才是"模型错在哪"，
    # 而不是成功率账本退化出来的 0.5/1.0 两个常数。
    _p = ml.get("predicted")
    if isinstance(_p, (int, float)) and not isinstance(_p, bool):
        predicted = float(_p)
    # P0（2026-12-11）：actual 必须与 predicted 同轴（都是"收益/成功率"轴），
    # 否则 surprise=|actual−predicted| 跨轴失真——predicted 是 W 的
    # 0.5+0.5·tanh(reward)（中位 0.5），而 actual 用"动作执行成功"几乎恒 1.0，
    # 算出的 surprise 恒偏大，学习门控被系统性高估。
    # 轴规则与 cycle._learn_gate 逐条对齐：
    #   终局（run_done 且有 won）→ 1.0/0.0（胜/负）
    #   有非零 delta        → 0.5+0.5·tanh(delta)（收益塑形映射到 (0,1)）
    #   都没有              → 退回执行成功率 1.0/0.0（旧行为，仍单调）
    # reward 口径不动（任务轴：delta / 终局 ±1），老调用方读到的逐位不变。
    ok = bool(result.get("ok"))
    actual = 1.0 if ok else 0.0
    reward = 0.0
    if result.get("run_done"):
        # 胜负三态（2026-12-07 P0②）：无 won 键的世界（ledger/relay 跑完固定
        # 步数、rulecard 终局重放）没有输赢——不能把"跑完"记成 actual=0 /
        # reward=-1，否则每局都给自己的动作打负分。
        _w = result.get("won")
        if _w is not None:
            actual = 1.0 if _w else 0.0
            reward = 1.0 if _w else -1.0
    elif isinstance(result.get("delta"), (int, float)):
        _d = float(result["delta"])
        reward = _d
        if _d:
            actual = 0.5 + 0.5 * math.tanh(_d)
    if reward_signal is None:
        sig = result.get("signal")
        if isinstance(sig, (int, float)) and not isinstance(sig, bool):
            reward_signal = float(sig)
    typ = "game.episode" if result.get("run_done") else "game.step"
    stream = (f"game:{gid}:{episode}" if episode else f"game:{gid}")
    seq = int(step or 0) if episode else _next_seq(k, stream)
    args = dict(action_args or {})
    args.setdefault("aid", str(ml.get("act") or ""))
    meta = {"score": ml.get("score"), "decider": ml.get("decider"),
            "proposals": ml.get("proposals"), "coach": ml.get("coach")}
    if extra_meta:
        # 只并入新键，不覆盖老键（老调用方读到的 meta 逐位不变）
        for key, val in extra_meta.items():
            if key not in meta:
                meta[key] = val
    return record(
        k, activity=gid, action=str(ml.get("act") or ""),
        outcome=str(result.get("result") or ""), situation=state_sig,
        observation=observation, mode=str(ml.get("mode") or ""),
        why=str(ml.get("why") or ""), predicted=predicted, actual=actual,
        reward=reward, confidence=confidence, stage=stage,
        feature_key=str(ml.get("feature_key") or ""),
        meta=meta,
        stream=stream, seq=seq, type=typ, episode=episode, step=step,
        world=world or gid, source=source, action_args=args,
        body=body, social=social,
        settled_at=(now() if settled else None),
        situation_key=str(situation_key or ""),
        reward_signal=reward_signal, learn=learn)
