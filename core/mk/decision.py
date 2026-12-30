"""决策账本（2026-12-08）——「仲裁真正读到的数」的投影。

为什么单列
----------
转移表 `wm_transition` 学的是「这一步走到哪」与「这一格收益多少」，
但**决策时到底读了哪个数、读了谁的**，此前没有一本账。于是：

  · 计划臂按优先级先返回，转移推演值根本进不了仲裁；
  · W/S/O 的读数只是乘在 bandit 分数上的常数项，不是独立的出价；
  · 「谁最近更准」没有事实来源，可靠性只能靠手写优先级。

本模块只做三件事，全部是账本，不参与生成：

  record(...)          一拍一条：世界/局面/候选（含各自出价）/选中来源/读数
  settle_episode(...)  一局结束：把这一局的终局结果回填给局内每条决策
  trust(...)           按来源统计最近已结算的 (读数, 结果)，供仲裁做可靠性比较
  rebuild(...)         从 journal `mind_decision` 全量重放（派生层可丢弃重建）

纪律
----
  · 不读原始记忆，不写 raw；只写自己的派生表；
  · 结果只认账本事实：终局胜负（won 三态）或经历里的 reward，不猜；
  · 读数缺失就记 NULL，不把「没读过」写成 0；
  · 同输入同输出：record 不依赖随机量；trust 只按 id/at 排序。
"""
from __future__ import annotations

import json

from .util import now

TABLE = "decision_log"
MIN_TRUST_N = 20        # 一个来源至少结算过这么多拍，才有资格参与可靠性比较
NEAR_K = 20             # 校准时取最近的 K 个历史读数
SHRINK_N0 = 8.0         # 预测成功率向 0.5 收缩的强度


def _ensure(k) -> None:
    if getattr(k, "_decision_ready", False):
        return
    k.db.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE}("
        "id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "at TEXT NOT NULL,"
        "world TEXT NOT NULL DEFAULT '',"
        "stage INTEGER NOT NULL DEFAULT 0,"
        "episode TEXT NOT NULL DEFAULT '',"
        "step INTEGER NOT NULL DEFAULT 0,"
        "state_sig TEXT NOT NULL DEFAULT '',"
        "chosen TEXT NOT NULL DEFAULT '',"
        "source TEXT NOT NULL DEFAULT '',"
        "read_value REAL,"
        "proposals TEXT NOT NULL DEFAULT '[]',"
        "reward REAL,"
        "settled_at TEXT)")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_at ON {TABLE}(at)")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_episode ON {TABLE}(episode)")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_source ON {TABLE}(source, at)")
    k.db.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_world_src "
        f"ON {TABLE}(world, source, at)")
    try:
        setattr(k, "_decision_ready", True)
    except Exception:                                       # noqa: BLE001
        pass


def record(k, *, world: str, stage: int = 0, episode: str = "",
           step: int = 0, state_sig: str = "", chosen: str = "",
           source: str = "", value: float | None = None,
           proposals: list | None = None,
           organs: dict | None = None,
           settle_reward: float | None = None) -> int | None:
    """记一拍决策。proposals 是 [(source, aid, score)] 或同形 dict 列表。

    organs（P1④，2026-12-10）：选中动作的 W/S/O 读数，只落 journal
    （`mind_decision` 的 after），不进派生表——它是这一拍的证据，不是
    决策账本要按来源统计的字段。

    settle_reward（P0，2026-12-11）：非游戏决策的后果在**同一拍内**就已知
    （目标动作成没成、生活拍有没有报错），所以登记时直接把结果写进
    `reward`/`settled_at`，不等 episode 结束。生产实测 98% 的决策永远
    没有结果，就是因为只有游戏那条路径会结算。
    结算值同时写进 journal 的 `settled` 字段，`rebuild` 才能原样重放
    （否则重建后又是一片未结算）。
    """
    _ensure(k)
    props = []
    for p in (proposals or []):
        if isinstance(p, dict):
            props.append({"source": str(p.get("source") or ""),
                          "aid": str(p.get("aid") or ""),
                          "score": (None if p.get("score") is None
                                    else round(float(p.get("score")), 6))})
        else:
            try:
                props.append({"source": str(p[0]), "aid": str(p[1]),
                              "score": (None if p[2] is None
                                        else round(float(p[2]), 6))})
            except (TypeError, ValueError, IndexError):
                continue
    try:
        val = None if value is None else round(float(value), 6)
    except (TypeError, ValueError):
        val = None
    settled = None
    if settle_reward is not None:
        try:
            settled = round(float(settle_reward), 6)
        except (TypeError, ValueError):
            settled = None
    cur = k.db.execute(
        f"INSERT INTO {TABLE}(at,world,stage,episode,step,state_sig,"
        "chosen,source,read_value,proposals,reward,settled_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (now(), str(world or ""), int(stage or 0), str(episode or ""),
         int(step or 0), str(state_sig or ""), str(chosen or ""),
         str(source or ""), val, json.dumps(props, ensure_ascii=False),
         settled, (now() if settled is not None else None)))
    rid = int(cur.lastrowid or 0)
    k._journal("mind_decision", TABLE, rid,
               after={"world": str(world or ""), "stage": int(stage or 0),
                      "episode": str(episode or "")[:80],
                      "step": int(step or 0), "chosen": str(chosen or "")[:60],
                      "source": str(source or ""), "value": val,
                      "state_sig": str(state_sig or "")[:80],
                      "proposals": props[:8],
                      "settled": settled,
                      "organs": (dict(organs) if isinstance(organs, dict)
                                 and organs else None)})
    return rid


def settle_episode(k, episode: str, won: bool | None) -> int:
    """一局结束：把终局结果回填给这一局所有未结算的决策。

    won=None（无胜负概念的世界）回填 0：它表示「没有输赢」，不是「输」。
    """
    if not episode:
        return 0
    _ensure(k)
    reward = 0.0 if won is None else (1.0 if won else -1.0)
    cur = k.db.execute(
        f"UPDATE {TABLE} SET reward=?, settled_at=? "
        "WHERE episode=? AND settled_at IS NULL",
        (reward, now(), str(episode)))
    n = int(cur.rowcount or 0)
    if n:
        k._journal("decision_settle", TABLE, None,
                   after={"episode": str(episode)[:80], "won": won,
                          "reward": reward, "n": n})
    return n


def pairs(k, *, limit: int = 1200,
          world: str | None = None) -> dict[str, list[tuple[float, float]]]:
    """每个来源最近已结算的 (读数, 结果) 对。结果：胜=1 / 负=-1 / 无胜负=0。

    Phase F3'：支持按 `world` 分层，防止五子棋等高样本世界的校准分布污染
    交易/生活/其他世界的可靠性比较。
    """
    _ensure(k)
    if world:
        rows = k.db.execute(
            f"SELECT source,read_value,reward FROM {TABLE} "
            "WHERE world=? AND settled_at IS NOT NULL AND read_value IS NOT NULL "
            "ORDER BY id DESC LIMIT ?", (str(world), max(1, int(limit)))).fetchall()
    else:
        rows = k.db.execute(
            f"SELECT source,read_value,reward FROM {TABLE} "
            "WHERE settled_at IS NOT NULL AND read_value IS NOT NULL "
            "ORDER BY id DESC LIMIT ?", (max(1, int(limit)),)).fetchall()
    out: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        src = str(r["source"] or "")
        if not src:
            continue
        out.setdefault(src, []).append(
            (float(r["read_value"]), float(r["reward"] or 0.0)))
    return out


def calibrate(ps: list[tuple[float, float]], value: float,
              near: int = NEAR_K, n0: float = SHRINK_N0) -> float | None:
    """把某来源的一个原始出价校准成「预计成功率」。

    不同来源的分数量纲不同（minimax 的价值、bandit 的增益、转移的 0..1），
    直接比分数等于比量纲。这里在**该来源自己的历史**里取读数最接近的 K 拍，
    用它们的平均结果当预计成功率——量纲被消掉，剩下「这个分数过去意味着
    多少胜率」。
    """
    if not ps:
        return None
    v = float(value)
    near = max(1, int(near))
    dists = sorted((abs(x[0] - v), i) for i, x in enumerate(ps))
    # 同分并列必须一起算：只取前 K 条会变成"最近 K 条"，同分时顺序决定
    # 结论（账本新的在前），可靠性会被时间顺序而不是分数左右。
    if len(dists) > near:
        cut = dists[near - 1][0]
        pick = {i for d, i in dists if d <= cut}
    else:
        pick = {i for _d, i in dists}
    sample = [ps[i] for i in sorted(pick)]
    hits = sum(1 for _s, r in sample if r > 0)
    miss = sum(1 for _s, r in sample if r < 0)
    # 无胜负（r=0）不投正反票，但计入收缩样本——它说明这个分数段没信息。
    return round((hits + 0.5 * n0) / (hits + miss + n0), 4)


def trust(k, *, limit: int = 1200, world: str | None = None) -> dict[str, dict]:
    """来源 → {n, pairs[, world_n, global_pairs]}；样本不足由仲裁层判「不可越级」。

    Phase F3' 分层收缩：
      · world=None：保持全局口径（向后兼容）；
      · 指定 world：优先用本世界样本；若本世界样本 < MIN_TRUST_N 但本世界已有
        部分样本（>0）且全局样本 ≥ MIN_TRUST_N，存 `global_pairs` 供
        `reliability()` 做层次收缩（避免跨世界盲目覆盖，又保留弱先验迁移）。
    """
    if not world:
        ps = pairs(k, limit=limit)
        return {src: {"n": len(v), "pairs": v} for src, v in ps.items()}
    wps = pairs(k, limit=limit, world=str(world))
    gps = pairs(k, limit=limit)
    out: dict[str, dict] = {}
    for src in set(wps) | set(gps):
        wv = wps.get(src) or []
        gv = gps.get(src) or []
        entry: dict = {"n": len(wv), "world_n": len(wv), "pairs": wv}
        if 0 < len(wv) < MIN_TRUST_N and len(gv) >= MIN_TRUST_N:
            entry["global_n"] = len(gv)
            entry["global_pairs"] = gv
        out[src] = entry
    return out


def reliability(tr: dict, source: str, value: float) -> float | None:
    """仲裁用的预计成功率；本世界样本不足且无可收缩全局先验 → None（不许越级）。"""
    item = (tr or {}).get(str(source or ""))
    if not item:
        return None
    n = int(item.get("n") or 0)
    if n >= MIN_TRUST_N:
        return calibrate(item.get("pairs") or [], value)
    # 层次经验贝叶斯收缩：本世界已有初步样本（≥5）且存在全局大样本先验时按比例融合
    gp = item.get("global_pairs")
    if n >= 5 and gp and int(item.get("global_n") or len(gp)) >= MIN_TRUST_N:
        cw = calibrate(item.get("pairs") or [], value)
        cg = calibrate(gp, value)
        if cw is not None and cg is not None:
            w = float(n) / float(MIN_TRUST_N)
            return round(w * cw + (1.0 - w) * cg, 4)
    return None


def recent(k, limit: int = 20) -> list[dict]:
    _ensure(k)
    rows = k.db.execute(
        f"SELECT * FROM {TABLE} ORDER BY id DESC LIMIT ?",
        (max(0, int(limit)),)).fetchall()
    return [dict(r) for r in rows]


def rebuild(k, *, days: int = 7, limit: int = 20000) -> dict:
    """从 journal 重放 `mind_decision` + `decision_settle`（派生层可丢弃重建）。

    P0（2026-12-11）修两个缺陷：

    ① 旧版只重放 `mind_decision`，不重放 `decision_settle` —— 重建后
       `reward`/`settled_at` 全丢，`trust()`/`reliability()` 直接归零，
       仲裁退回纯先验（等于把学到的可靠性白扔）。
    ② 旧版 `DELETE FROM decision_log` 不带窗口 —— 会把 days 天窗口之外
       的历史行一并删掉，而重放只补窗口内，净效果是丢数据。

    现在按 id 升序把两类事件交错重放（顺序即事实顺序：决策 → 结算），
    DELETE 只清窗口内的行，窗口外的历史原样保留。
    """
    if hasattr(k, "flush"):
        k.flush()
    _ensure(k)
    cutoff = f"-{int(days)} days"
    rows = k.db.execute(
        "SELECT id,at,op,after FROM journal "
        "WHERE op IN ('mind_decision','decision_settle') "
        "AND at >= strftime('%Y-%m-%dT%H:%M:%S','now',?) "
        "ORDER BY id ASC LIMIT ?", (cutoff, int(limit))).fetchall()
    k.db.execute(
        f"DELETE FROM {TABLE} WHERE at >= "
        "strftime('%Y-%m-%dT%H:%M:%S','now',?)", (cutoff,))
    n = settled = 0
    for r in rows:
        try:
            a = json.loads(r["after"] or "{}")
        except (ValueError, TypeError):
            continue
        if not isinstance(a, dict):
            continue
        if r["op"] == "decision_settle":
            # 结算事件只回填"当时未结算"的行，与 settle_episode 的语义一致。
            cur = k.db.execute(
                f"UPDATE {TABLE} SET reward=?, settled_at=? "
                "WHERE episode=? AND settled_at IS NULL",
                (a.get("reward"), r["at"], str(a.get("episode") or "")))
            settled += int(cur.rowcount or 0)
            continue
        props = a.get("proposals") or []
        _sv = a.get("settled")
        _settled = (None if not isinstance(_sv, (int, float))
                    or isinstance(_sv, bool) else float(_sv))
        cur = k.db.execute(
            f"INSERT INTO {TABLE}(at,world,stage,episode,step,state_sig,"
            "chosen,source,read_value,proposals,reward,settled_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (r["at"], str(a.get("world") or ""), int(a.get("stage") or 0),
             str(a.get("episode") or ""), int(a.get("step") or 0),
             str(a.get("state_sig") or ""),
             str(a.get("chosen") or ""), str(a.get("source") or ""),
             a.get("value"), json.dumps(props, ensure_ascii=False),
             _settled, (r["at"] if _settled is not None else None)))
        n += int(cur.rowcount or 0)
    k.db.commit()
    return {"rows": len(rows), "rebuilt": n, "settled": settled}
