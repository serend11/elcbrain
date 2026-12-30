"""自由活动（没事干时自己找事做）——玩 / 写日记 / 自省 / 读旧料。

为什么需要（P0-2）：40 拍里 19 个是"维持运转"，因为活动菜单是空的。
人闲下来不是"呼吸"，是**挑一件此刻最值的事**：玩、写点什么、想明白点什么、翻旧账。

三条纪律（与全系统一致）：
  ① 三本账：玩→技能账（cards/arcade 的 kv+journal）；自省→**信念账**（洞察进 kv，
     不进 raw）；只有外部输入才进 raw（本模块没有）；
  ② 价值靠经历学：每个活动记 ok/n（有没有产出），连续无效自动降权（noisy-TV 防线）；
  ③ 诚实：没素材就说"没什么可写的/可想的"，不硬凑。

（2026-11-29：recreation.on 开关已转正删除——自由活动族无条件生效，
  选择由 choose() 的状态条件（冷启动/价值×闲/收益递减）决定。）
"""
from __future__ import annotations

import json
import os
from datetime import timedelta

from .util import _dt, now

ACTIVITIES = ("play", "diary", "reflect", "read", "arcade")
CAUSAL_WORDS = ("因为", "所以", "意识到", "原来", "才明白", "结果", "于是")
DIARY_HEAD = "## "
# 说这些词就是在问「牌局打了多少」——词表归这个模块自己（心智层不背）。
MARKS = ("游戏", "牌", "赌", "21点", "21 点", "手牌")


# （recreation.on 开关已转正（2026-11-29 清点）：自由活动族（玩牌/日记/
#   自省/翻记忆）与 menu 活动池互补而非重复，choose() 无条件生效——
#   「没试过的先各试一次、收益递减换着玩」本身就是状态条件，不是配置。）


# ────────────────────────── 价值与"闲" ──────────────────────────
def _stat(k, name: str) -> dict:
    try:
        d = json.loads(k.kv_get(f"recreation.v.{name}") or "{}")
    except (TypeError, ValueError):
        d = {}
    return {"ok": int(d.get("ok") or 0), "n": int(d.get("n") or 0),
            "last": d.get("last") or ""}


def value(k, name: str) -> float:
    """产物率（Laplace）。没试过 = 0.5 中性——冷启动每个都试一次。"""
    s = _stat(k, name)
    return (s["ok"] + 1) / (s["n"] + 2)


def record(k, name: str, ok: bool) -> None:
    s = _stat(k, name)
    s["n"] += 1
    s["ok"] += 1 if ok else 0
    s["last"] = now()
    k.kv_set(f"recreation.v.{name}", json.dumps(s, ensure_ascii=False))


def boredom(k) -> float:
    """闲得慌 = 久无输入 + 张力 + 覆盖缺口（都取已有的量，别新造信号）。"""
    try:
        from . import salience
        gap = min(1.0, float(salience.boredom_hours(k)) / 72.0)
        ten = min(1.0, float(salience.tension(k)["tension"]))
    except Exception:
        gap, ten = 0.0, 0.0
    try:
        fresh = k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL "
            "AND captured_at >= ?", ((_dt(now()) - timedelta(hours=12)).isoformat(),)
        ).fetchone()[0]
        empty = 0.0 if fresh else 0.3
    except Exception:
        empty = 0.0
    return round(min(1.0, 0.45 * gap + 0.25 * ten + empty), 3)


def choose(k) -> dict | None:
    """选一个活动：没试过的先各试一次，之后按 价值×闲 排序（确定性）。"""
    stats = {a: _stat(k, a) for a in ACTIVITIES}
    cold = [a for a in ACTIVITIES if stats[a]["n"] == 0]
    b = boredom(k)
    if cold:
        return {"name": cold[0], "why": "还没试过（冷启动）", "boredom": b}
    rank = sorted(ACTIVITIES, key=lambda a: (-value(k, a), a))
    # 收益递减：同一活动连做 2 次就换一个（noisy-TV / 信息觅食的换域规则）。
    # 不做的话，产物率最高的那个会吃掉所有自由时间（实测 34/38 次都在玩牌）。
    try:
        streak = int(k.kv_get(f"recreation.streak.{rank[0]}") or 0)
    except (TypeError, ValueError):
        streak = 0
    if streak >= 2:
        rank = rank[1:] + rank[:1]
        return {"name": rank[0], "why": f"上一个活动连做 {streak} 次，换一个", "boredom": b}
    return {"name": rank[0], "why": f"产物率 {value(k, rank[0]):.2f}（最高）",
            "boredom": b}


# ────────────────────────── 四个活动 ──────────────────────────
def _play(k) -> dict:
    from . import cards
    try:
        hands = int(k.kv_get("recreation.hands") or 300)
    except (TypeError, ValueError):
        hands = 300
    r = cards.play(k, hands=hands, seed=int(now()[11:13]) + int(now()[14:16]))
    return {"ok": True, "win_rate": r["win_rate"], "bankroll": r["bankroll"],
            "artifact": "cards.last + journal cards_run"}


def _diary_path(k) -> str:
    p = (k.kv_get("diary.path") or "").strip()
    if not p:
        # 测试隔离（2026-11-30）：内存库/临时库不许写进项目的 diary/。
        dbp = str(getattr(k, "path", "") or "")
        import tempfile as _tf
        if dbp == ":memory:" or dbp.startswith(_tf.gettempdir()):
            p = os.path.join(_tf.gettempdir(), "mk_diary")
        else:
            p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))), "diary")
    os.makedirs(p, exist_ok=True)
    return p


def _today_events(k, hours: int = 24) -> list[dict]:
    since = (_dt(now()) - timedelta(hours=hours)).isoformat()
    return [dict(r) for r in k.db.execute(
        "SELECT id, body, captured_at, source FROM raw WHERE deleted_at IS NULL "
        "AND captured_at >= ? ORDER BY captured_at", (since,))]


def _diary(k) -> dict:
    """写日记：有素材才写；一天只写一次（否则 40 拍能写 36 篇一样的）。"""
    today = now()[:10]
    if (k.kv_get("diary.last") or "")[:10] == today:
        return {"ok": False, "why": "今天的日记已经写过了"}
    ev = _today_events(k)
    m = k.mood()
    strong = abs(float(m.get("valence") or 0)) >= 0.25
    if len(ev) < 2 and not strong:
        return {"ok": False, "why": "今天没什么可写的（<2 件事且情绪平）"}
    try:
        from . import salience
        before = float(salience.tension(k)["tension"])
    except Exception:
        before = None
    lines = [f"{DIARY_HEAD}{now()[:10]}", ""]
    lines.append("今天的事：")
    for e in ev[:5]:
        lines.append(f"- {str(e['body'])[:60]}（{e['id'][:6]}）")
    if ev:
        lines.append("")
        lines.append(f"心情：{'偏亮' if float(m.get('valence') or 0) > 0.15 else '偏沉' if float(m.get('valence') or 0) < -0.15 else '平的'}")
    # 一句"因为…"：取今天最情绪化的一条 + 它的图式/冲突（没冲突就用自省素材）
    insight = _insight_line(k, ev)
    if insight:
        lines += ["", insight]
    text = "\n".join(lines) + "\n"
    causal = sum(1 for w in CAUSAL_WORDS if w in text)
    path = os.path.join(_diary_path(k), now()[:7] + ".md")
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n" + text)
    try:
        after = float(salience.tension(k)["tension"]) if before is not None else None
    except Exception:
        after = None
    k.kv_set("diary.last", now())
    k._journal("diary_write", "raw", None,
               after={"path": path, "events": len(ev), "causal": causal,
                      "tension": [before, after]})
    return {"ok": True, "path": path, "events": len(ev), "causal": causal,
            "tension": [before, after], "artifact": path}


def _insight_line(k, ev: list[dict]) -> str:
    """零 LLM 的"因为"句：从冲突/未结预测/高情绪条目里挑一个，带依据 id。"""
    try:
        cons = k.conflicts(limit=1)
    except Exception:
        cons = []
    if cons:
        c = cons[0]
        return (f"因为「{str(c.get('a'))[:30]}」和「{str(c.get('b'))[:30]}」"
                f"两件事对不上（依据 {c.get('a_id','')[:6]}/{c.get('b_id','')[:6]}），"
                f"我意识到我可能还没想清楚这件事。")
    if ev:
        e = max(ev, key=lambda x: len(str(x.get("body") or "")))
        return (f"因为今天反复想到「{str(e['body'])[:26]}」（依据 {e['id'][:6]}），"
                f"我意识到它比我以为的更重要。")
    return ""


def _reflect(k) -> dict:
    """自省：四信号 → 冲动过门槛才想；洞察注册 7 天"被用到"预测。"""
    try:
        from . import salience
        ten = float(salience.tension(k)["tension"])
        b = boredom(k)
    except Exception:
        ten, b = 0.0, 0.0
    try:
        n_open = k.db.execute(
            "SELECT count(*) FROM prediction WHERE status='open'").fetchone()[0]
        n_con = len(k.conflicts(limit=20))
    except Exception:
        n_open, n_con = 0, 0
    impulse = round(min(1.0, 0.30 * min(1.0, n_open / 3) + 0.25 * min(1.0, n_con / 2)
                        + 0.25 * ten + 0.20 * b), 3)
    try:
        thr = float(k.kv_get("reflect.threshold") or 0.45)
    except (TypeError, ValueError):
        thr = 0.45
    if impulse < thr:
        # 自我探究不用高冲动：闲下来问自己"我是什么样的人"是低成本活动
        # （人也是闲着才想自己）。只有既没冲动、又不闲，才如实说"不值得想"。
        if b < 0.30:
            return {"ok": False, "why": f"冲动 {impulse} < 阈值 {thr}（不值得想）",
                    "impulse": impulse}
    ev = _today_events(k, hours=72)
    line = _insight_line(k, ev)
    if not line:
        # 自我探究（"想想自己是什么样的人"）：没有冲突/预测可复盘时，
        # 把自我模型里现有的一条读出来——有据才算，没据就如实说没有。
        try:
            from . import self_model as sm
            d = sm.describe(k, "我是什么样的人")
            items = [i for i in (d.get("items") or []) if i.get("text") and i.get("basis")]
        except Exception:
            items = []
        if not items:
            return {"ok": False, "why": "没有可想的材料", "impulse": impulse}
        line = (f"我问自己是什么样的人，能说出来的是：{items[0]['text'][:40]}"
                f"（依据 {items[0]['basis'][0][:6]}）")
    try:
        logs = json.loads(k.kv_get("reflect.log") or "[]")
    except (TypeError, ValueError):
        logs = []
    logs = (logs + [{"at": now(), "insight": line, "impulse": impulse}])[-50:]
    k.kv_set("reflect.log", json.dumps(logs, ensure_ascii=False))
    # 可证伪：这条洞察 7 天内有没有被用到（检索/决策引用）
    pid = None
    try:
        from . import predict
        got = predict.register(
            k, claim=f"这条洞察 7 天内会被用到：{line[:30]}",
            horizon=(_dt(now()) + timedelta(days=7)).isoformat(timespec="seconds"),
            falsifier="7 天内没有任何检索或决策引用它")
        pid = got["id"] if isinstance(got, dict) else got
    except Exception:
        pass
    k.kv_set("reflect.pending", json.dumps({"id": pid, "insight": line,
                                            "at": now()}, ensure_ascii=False))
    k._journal("reflect_run", "kv", None,
               after={"impulse": impulse, "pid": pid, "insight": line[:40]})
    return {"ok": True, "insight": line, "prediction": pid, "impulse": impulse}


def settle_insights(k, days: int = 7) -> dict:
    """结算"洞察有没有被用到"：近 N 天 voice_basis 的查询与洞察有 2 词重叠=hit。"""
    try:
        pend = json.loads(k.kv_get("reflect.pending") or "{}")
    except (TypeError, ValueError):
        pend = {}
    if not pend.get("id"):
        return {"skipped": "没有待结算的洞察"}
    if (_dt(now()) - _dt(pend["at"])).days < days:
        return {"skipped": "还没到 7 天"}
    toks = set(k._content_tokens(pend.get("insight") or ""))
    hit = 0
    for r in k.db.execute(
            "SELECT after FROM journal WHERE op='voice_basis' AND at >= ?",
            (pend["at"],)):
        try:
            q = (json.loads(r["after"] or "{}").get("q") or "")
        except (TypeError, ValueError):
            q = ""
        if len(toks & set(k._content_tokens(q))) >= 2:
            hit = 1
            break
    try:
        from . import predict
        predict.settle(k, pend["id"], "hit" if hit else "miss")
    except Exception:
        pass
    k.kv_set("reflect.pending", "{}")
    return {"settled": True, "hit": bool(hit)}


def _read(k) -> dict:
    """读旧料：挑一条很久没碰的记忆重读（提热度、留痕，不写 raw）。"""
    row = k.db.execute(
        "SELECT r.id, r.body FROM raw r LEFT JOIN heat h ON h.raw_id=r.id "
        "WHERE r.deleted_at IS NULL ORDER BY coalesce(h.access_count,0), "
        "r.captured_at LIMIT 1").fetchone()
    if not row:
        return {"ok": False, "why": "库里没有可读的"}
    k._journal("re_read", "raw", row["id"], after={"body": (row["body"] or "")[:40]})
    return {"ok": True, "read": row["id"], "artifact": "journal re_read"}


def _arcade(k) -> dict:
    """在 5x5 小世界里真打几局：输赢走 predict 同一条链，不另建账本。

    局数压到 6：自由时间的一小段，不是通宵训练。
    记分沿用产物率口径——只有"显著打得过随机"才算这一项有产出。
    """
    from . import arcade
    seed = int(now()[11:13]) * 60 + int(now()[14:16])
    r = arcade.play(k, episodes=6, seed=seed, register=True)
    beats = r.get("beats_random")
    # 摘要落 kv，stats 之外也能反查这一次到底赢没赢
    try:
        k.kv_set("recreation.arcade.last", json.dumps(
            {"first_master": r.get("first_master"), "beats_random": beats,
             "win_rate": r.get("win_rate"), "at": now()}, ensure_ascii=False))
    except Exception:
        pass
    return {"ok": bool(beats), "first_master": r.get("first_master"),
            "beats_random": beats, "win_rate": r.get("win_rate"),
            "episodes": 6, "artifact": "kv arcade.last + journal arcade_run"}


_FN = {"play": _play, "diary": _diary, "reflect": _reflect, "read": _read,
       "arcade": _arcade}


def run(k, name: str | None = None) -> dict:
    pick = {"name": name} if name else (choose(k) or {})
    if not pick.get("name"):
        return {"skipped": "没有可选活动"}
    name = pick["name"]
    try:
        r = _FN[name](k)
    except Exception as e:                                  # noqa: BLE001
        r = {"ok": False, "why": str(e)[:60]}
    record(k, name, bool(r.get("ok")))
    for a in ACTIVITIES:                    # 连做计数：只有选中的那个 +1，其余清零
        k.kv_set(f"recreation.streak.{a}",
                 str(int(k.kv_get(f"recreation.streak.{a}") or 0) + 1) if a == name else "0")
    r["activity"] = name
    # 别覆盖活动自己给的失败原因（"冲动不足"这类），只在没有时补选它的理由
    r.setdefault("why", pick.get("why"))
    k._journal("recreation", "kv", None,
               after={"activity": name, "ok": bool(r.get("ok"))})
    return r


def stats(k) -> dict:
    out = {"boredom": boredom(k),
           "activities": {a: {**_stat(k, a), "value": round(value(k, a), 3)}
                          for a in ACTIVITIES},
           "runs": k.db.execute(
               "SELECT count(*) FROM journal WHERE op='recreation'").fetchone()[0]}
    # arcade 的胜负摘要不是产物率能表达的，单独挂在统计里备查
    try:
        last = json.loads(k.kv_get("recreation.arcade.last") or "{}")
        if last:
            out["arcade"] = last
    except (TypeError, ValueError):
        pass
    return out
