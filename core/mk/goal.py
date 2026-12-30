"""目标栈与意识流（自主性 v2，2026-11-25 定案）。

文档：docs/研讨/自主性v2-目标栈-设计.md + 修改计划-自主性v2与场景说话.md

核心主张（用户内省）：意识 = 无时无刻处理目标——L1 大目标（天级）/
L2 子目标（时级）/L3 微目标（秒级）三层栈 + 永续五拍循环。

  generate_big  大目标四来源：重复意图晋升 / 覆盖缺口 / 不安分 / drive
  decompose     大目标 → 信息缺口 → 子目标
  pick_micro    子目标 → 原子微目标（双偏置：时间近 + 情绪强）
  step          执行一步（动作域=已有模块的原子操作，零新能力）
  settle        完成 → 父进度+1 → 大目标闭环 → self_model 叙事
  tick          五拍：选举→分解→执行→结算→换岗（栈永非空，空栈=bug 标记）

铁律：
  · 自指目标禁止——falsifier 必须指向外部/记忆状态（guard），
    "为了不安分而找事"没有可核查判据，非法；
  · 演练型微目标（rehearse）只预演不落库（只记 kv rehearse.stats）；
  · 开关 `autonomy.goal` 默认关，关闭时 tick 零副作用。

v2.1 文献修订：满足上限→不安分（contentment trap 防线）、微目标粘性
=f(tension)（切换率倒 U）、时间/情绪双偏置（DMN future-scanner）、
演练通道（spontaneous thought as play）。

v2.2（2026-11-28 用户拍板）：放空是合法状态，维生归脑干层（monitor.sh/
scheduler 已在做），goal 层不靠心跳刷 intent 假装有事做（线上实测心跳类
intent 日增 6.9 万条，把栈和 journal 全占了）。

v2.3（2026-12-07 用户拍板）：「意识就是无时无刻有目标」重新确立——
但落法不是刷心跳，而是**承认手里正在做的事就是目标**：栈空且菜单选不出
（全部候选低于 _MENU_THR）时，只要 life.focus 是真实活动，就返回
tick="life"（继续做它），不再记成 empty。放空（idle）仍是合法状态。
（2026-11-29 起该行为无开关、无条件生效，原 `goal.heartbeat.v2` /
`goal.menu` 两键已随「开关只活在开发期」纪律删除。）
"""
from __future__ import annotations

import json
import re
import time
from datetime import timedelta

from .util import _dt, now, sha16

SUSPEND_HOURS = 4.0


# ────────────────────────── 基础读写 ──────────────────────────
def is_suspended(k, gid) -> bool:
    """目标是否处于暂挂期（超时自动解除；疲劳冲突恢复后自动解除）。"""
    if gid is None or gid == "":
        return False
    raw = k.kv_get(f"goal.suspend.{gid}")
    if not raw:
        return False
    at_s, reason = "", ""
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            at_s = str(obj.get("at") or "")
            reason = str(obj.get("reason") or "")
        elif isinstance(obj, str):
            at_s = obj
    except Exception:                                      # noqa: BLE001
        at_s = str(raw)
    now_dt = _dt(now())
    at_dt = _dt(at_s)
    if now_dt is not None and at_dt is not None:
        if (now_dt - at_dt).total_seconds() / 3600.0 >= SUSPEND_HOURS:
            k.kv_set(f"goal.suspend.{gid}", "")
            return False
    if reason == "body_conflict_high_fatigue":
        try:
            from . import body as _body
            if float((_body.state(k) or {}).get("fatigue") or 0.0) < 0.65:
                k.kv_set(f"goal.suspend.{gid}", "")
                return False
        except Exception:                                  # noqa: BLE001
            pass
    return True


def _row_suspended(k, r: dict) -> bool:
    """目标自身或其父链（≤3 层）是否被暂挂。"""
    if is_suspended(k, r.get("id")):
        return True
    pid = r.get("parent")
    seen = 0
    while pid is not None and seen < 3:
        if is_suspended(k, pid):
            return True
        prow = k.db.execute("SELECT parent FROM intent WHERE id=?", (pid,)).fetchone()
        pid = prow["parent"] if prow else None
        seen += 1
    return False


def _active(k) -> list[dict]:
    rows = [dict(r) for r in k.db.execute(
        "SELECT * FROM intent WHERE done_at IS NULL AND cancelled_at IS NULL "
        "ORDER BY level ASC, id ASC")]
    return [r for r in rows if not _row_suspended(k, r)]


def _micros(k) -> list[dict]:
    rows = [dict(r) for r in k.db.execute(
        "SELECT * FROM intent WHERE level=2 AND done_at IS NULL "
        "AND cancelled_at IS NULL ORDER BY id ASC")]
    return [r for r in rows if not _row_suspended(k, r)]


def _current_goal(k) -> dict | None:
    rows = k.db.execute(
        "SELECT * FROM intent WHERE kind IN ('goal','sub') AND done_at IS NULL "
        "AND cancelled_at IS NULL ORDER BY level ASC, id ASC").fetchall()
    for r in rows:
        d = dict(r)
        if not _row_suspended(k, d):
            return d
    return None


# ─────────────────── 停滞即放弃（2026-12-07 P0①） ───────────────────
# 线上实测（12-07）：大目标 #162686 立了 4 天、progress 已 5932，却永不闭环。
# 根因是它的三条 level=1 子项是 promote 收编来的 kind='check'，而 tick 找子目标
# 只认 kind='sub' → 微目标全挂在父目标上、子项永不结算 → left 恒=3 → 父目标
# 永远不闭环 → generate_big 从此不再立新目标。人会放弃做不动的目标，他不会。
_STALE_DAYS = 2.0


def _reap(k, days: float = _STALE_DAYS) -> list[int]:
    """停滞/到期即放弃：立了 ≥days 天、且 ≥days 天一步没动的目标/子项 → 取消。

    判据只用账本事实：created_at（立了多久）、goal.progress.{id}（做过多少）、
    goal.seen.{id}（上次看到它时的进度快照 "prog|ISO时间"）。第一次看到只记
    快照、给一个观察期——刚接手就判死等于随机清栈。

    放弃有痕：journal goal_abandon（why=停滞）+ 常规 goal_cancel。
    子项被放弃后立刻回推父目标：left 归零且 prog>=2 就闭环——这就是
    「子目标被新证据取代时父目标可以闭环」，不必等父目标自己也过期。
    """
    now_dt = _dt(now())
    if not now_dt:
        return []
    out: list[int] = []
    rows = k.db.execute(
        "SELECT id, level, kind, created_at FROM intent "
        "WHERE done_at IS NULL AND cancelled_at IS NULL AND ("
        "kind IN ('goal','sub','check')) "
        "ORDER BY level DESC, id ASC").fetchall()
    for r in rows:
        born = _dt(r["created_at"])
        if not born or (now_dt - born).total_seconds() < days * 86400:
            continue
        try:
            prog = int(k.kv_get(f"goal.progress.{r['id']}") or 0)
        except (TypeError, ValueError):
            prog = 0
        key = f"goal.seen.{r['id']}"
        snap = k.kv_get(key) or ""
        prev, seen_at = None, None
        if snap:
            try:
                a, b = snap.split("|", 1)
                prev, seen_at = int(a), _dt(b)
            except (TypeError, ValueError):
                prev, seen_at = None, None
        if prev is None or seen_at is None:
            # 观察期从这里开始。但 prog 恒 0 的节点从出生起一步没动过，
            # "上次动"就是 created_at——立了 ≥days 天还没动，按定义已是停滞，
            # 再给一轮观察期等于白拖 days 天（生产 162686 的三条子项 12-03 立、
            # prog 恒 0，就是这样被拖过了 4 天）。
            if (now_dt - born).total_seconds() >= days * 86400 and prog == 0:
                pass                              # 落到下面的放弃逻辑
            else:
                k.kv_set(key, f"{prog}|{now()}")
                continue
        else:
            if prog > prev:                       # 动了 → 刷新快照，继续观察
                k.kv_set(key, f"{prog}|{now()}")
                continue
            if (now_dt - seen_at).total_seconds() < days * 86400:
                continue
        _close(k, r["id"], False)
        try:
            k._journal("goal_abandon", "intent", r["id"],
                       after={"why": "停滞", "days": days, "progress": prog,
                              "level": r["level"], "kind": r["kind"],
                              "created_at": r["created_at"]})
        except Exception:                        # noqa: BLE001
            pass
        try:
            k.db.execute("DELETE FROM kv WHERE k=?", (key,))
        except Exception:                        # noqa: BLE001
            pass
        out.append(r["id"])
        prow = k.db.execute("SELECT parent FROM intent WHERE id=?",
                            (r["id"],)).fetchone()
        if prow and prow["parent"]:
            _check_close(k, prow["parent"], {})   # 子项被取代 → 父目标可结算
    return out


_TOPIC_PATS = (
    re.compile(r"弄明白\s*([^\s，。！？；]{2,20}?)\s*是什么"),
    re.compile(r"查清楚\s*「([^」]{2,20})」"),
)

# 同一主题的第二问：不是"再查一遍"，是换个角度问（人也是这么学的）。
_TOPIC_ANGLES = ("是什么", "怎么玩", "有什么讲究")


def _topic_in(what: str) -> str:
    """一个目标在追问哪个主题（「弄明白X是什么」/「查清楚「X」是什么」）。

    只认这两种**追问式**措辞：覆盖率/不安分等其它目标不因此获得
    "上网查这个词"的候选——它们要的是经历，不是词条解释。
    """
    for pat in _TOPIC_PATS:
        m = pat.search(str(what or ""))
        if m:
            t = m.group(1).strip()
            if 2 <= len(t) <= 20:
                return t
    return ""


def _topic_of(k, iid: int | None) -> str:
    """节点（或父链）在追问的主题；没有 → ""。"""
    seen = 0
    while iid and seen < 3:
        row = k.db.execute("SELECT what, parent FROM intent WHERE id=?",
                           (iid,)).fetchone()
        if not row:
            return ""
        t = _topic_in(row["what"])
        if t:
            return t
        iid = row["parent"]
        seen += 1
    return ""


def _topic_n(k, topic: str) -> int:
    """这个主题已经写下几条「弄明白一点」的记忆。"""
    try:
        return int(k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL "
            "AND source='self' AND body LIKE ?",
            (f"我把「{topic}」弄明白一点%",)).fetchone()[0])
    except Exception:                                       # noqa: BLE001
        return 0


def _topic_done(k, topic: str) -> bool:
    """这个主题查到够了吗——判据与 falsifier 同一本账：他自己写下的
    「我把「X」弄明白一点：…」记忆 ≥2 条。

    为什么要两条：一个主题至少两问（"是什么" + "怎么玩"），且与
    `_check_close` 的 `prog>=2` 同口径——一次查到一句话不算弄明白。
    """
    return _topic_n(k, topic) >= 2


def _insert(k, what: str, *, level: int, kind: str, parent: int | None = None,
            on_topic: str | None = None, falsifier: str | None = None) -> int:
    cur = k.db.execute(
        "INSERT INTO intent(what,on_topic,created_at,parent,level,kind,falsifier) "
        "VALUES(?,?,?,?,?,?,?)",
        (what[:120], (on_topic or "")[:60], now(), parent, level, kind,
         (falsifier or "")[:160] or None))
    k._journal("goal_new", "intent", cur.lastrowid,
               after={"what": what[:60], "level": level, "kind": kind,
                      "parent": parent})
    return cur.lastrowid


def _close(k, iid: int, ok: bool = True) -> None:
    col = "done_at" if ok else "cancelled_at"
    k.db.execute(f"UPDATE intent SET {col}=? WHERE id=?", (now(), iid))
    k._journal("goal_close" if ok else "goal_cancel", "intent", iid)
    # 承诺闭环（2026-12-01）：任务型 intent 关闭 → 对应承诺兑现/失约。
    # 只写不结的承诺等于没有承诺；失败不阻塞目标结算，但必须留痕。
    try:
        from . import promise as _promise
        _promise.settle_by_source(
            k, f"task:{iid}", ok,
            note="目标闭环" if ok else "目标取消，承诺未兑现")
    except Exception as e:                                  # noqa: BLE001
        k._journal("promise_settle_error", "promise", iid,
                   after={"ok": ok, "error": f"{type(e).__name__}: {e}"[:160]})
    if not ok:
        _review_closed(k, iid)


def _review_closed(k, iid: int) -> None:
    """事后重审：这个目标/微目标刚被放弃，值不值得记一笔"我为什么放弃"。

    为什么不是"每拍重审活跃目标"：生产实测 goal **每拍内出生又关闭**
    （54k 条 / 0 条活跃）、micro 也全在拍内收口（134 条未 done 的全已取消）。
    没有跨拍的"承诺"可质疑，唯一真实的重审时刻就是**关闭那一刻**。
    只在“反复重试仍失败”时记一条 QUESTION（note 语义，不改任何生命周期），
    以免把日常换岗写成自我怀疑。
    """
    try:
        from . import thought as _th
        from . import curiosity as _cur
        try:
            tries = int(k.kv_get(f"goal.retry.{iid}") or 0)
            effort = int(k.kv_get(f"goal.progress.{iid}") or 0)
        except (TypeError, ValueError):
            return
        if tries < 2 or effort < 2:
            return
        scope = str(k.kv_get("world.id") or "")
        lp = _cur.learning_progress(k, f"goal:{iid}")
        if int(lp.get("n") or 0) == 0 and scope:
            lp = _cur.learning_progress(k, f"world:{scope}")
        tq = _th.Thought(
            op="QUESTION",
            args=("why_abandoned", f"intent:{iid}",
                  {"tries": tries, "effort": effort,
                   "lp": lp.get("lp"), "regime": lp.get("regime")}),
            basis=(f"intent:{iid}",),
            conf=0.6,
            at=now(),
        )
        _th.push_stream(k, tq)
        k._journal("goal_questioned", "intent", iid,
                   after={"verdict": "note", "stage": "after_close",
                          "tries": tries, "effort": effort,
                          "lp": lp.get("lp"), "regime": lp.get("regime"),
                          "sexpr": _th.to_sexpr(tq)[:120]})
    except Exception as e:                                  # noqa: BLE001
        k._journal("goal_question_error", "intent", iid,
                   after={"err": f"{type(e).__name__}: {e}"[:120]})


def guard(k, what: str, falsifier: str | None) -> bool:
    """熔断：falsifier 为空 → 拒绝并留痕（自指目标禁止；2026-12-17 删文本内部驱力词表）。"""
    f = (falsifier or "").strip()
    bad = not f
    if bad:
        k._journal("goal_reject", "kv", None,
                   after={"what": str(what)[:60], "falsifier": f[:60],
                          "why": "空判据或指向内部驱力"})
    return not bad


# ────────────────────────── 大目标四来源 ──────────────────────────
def _rate_ok(k, src: str, gap: int = 1800) -> bool:
    """同来源两次生成的最小间隔。

    v1 用 time.mktime(strptime(...)) 解析：now() 是 **UTC**，mktime 按本地
    解释 → 时间差恒多出时区偏移（东八区多 8 小时），限频永远放行。
    实测：40 拍里同一句大目标被生成 20 次（unique=1/20）。改用 _dt 比较。
    """
    last = _dt(k.kv_get(f"goal.last.{src}"))
    if not last:
        return True
    from datetime import datetime, timezone
    return (datetime.now(timezone.utc) - last).total_seconds() >= gap


def promote(k) -> int | None:
    """来源①：同前缀未闭环意图 ≥3 → 晋升为大目标。"""
    rows = [dict(r) for r in k.db.execute(
        "SELECT id, what FROM intent WHERE done_at IS NULL AND cancelled_at IS NULL "
        "AND level<=2 AND kind IN ('check','micro','sub')")]   # 微目标 level=2
    buckets: dict[str, list[int]] = {}
    for r in rows:
        key = (r["what"] or "")[:12]
        if len(key) < 4:
            continue
        buckets.setdefault(key, []).append(r["id"])
    for key, ids in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        if len(ids) < 3:
            continue
        dup = k.db.execute(
            "SELECT 1 FROM intent WHERE kind='goal' AND done_at IS NULL "
            "AND what LIKE ?", (f"%{key}%",)).fetchone()
        if dup:
            continue
        what = f"把「{key}」这条线弄透"
        fals = f"「{key}」相关的未结事项全部闭环或明确放弃（intent 表可查）"
        if not guard(k, what, fals):
            return None
        gid = _insert(k, what, level=0, kind="goal", falsifier=fals)
        for iid in ids:
            # 收编成子项即"子目标"（2026-12-07 P0①）：此前只改 parent/level，
            # kind 仍是 'check'，于是 tick 找子目标（只认 'sub'）找不到它，
            # 微目标全挂到父目标上、子项永不结算 → 父目标永不能闭环。
            k.db.execute("UPDATE intent SET parent=?, level=1, kind='sub' WHERE id=?",
                         (gid, iid))
        k.kv_set(f"goal.last.promote", now())
        k._journal("goal_promote", "intent", gid, after={"n": len(ids), "key": key})
        return gid
    return None


def coverage_goal(k) -> int | None:
    """来源②：学习进度最低的域 → "补齐经历"。"""
    try:
        from . import drive
        lps = drive._lp_by_domain(k)
    except Exception:
        lps = {}
    if not lps:
        return None
    domain = min(lps, key=lambda d: abs(lps[d]))
    if abs(lps[domain]) >= 0.5:
        return None                      # 没有明显洼地，不硬造目标
    what = f"补齐「{domain}」的经历"
    fals = f"「{domain}」新增 ≥5 条互异记忆（同源词面重叠 <0.5）"
    if not guard(k, what, fals):
        return None
    gid = _insert(k, what, level=0, kind="goal",
                  on_topic=domain, falsifier=fals)
    k.kv_set("goal.last.coverage", now())
    return gid


def restlessness(k) -> float:
    """不安分 = 陈旧 + 冲突存量 + 完成感饱和（Maslow 满足上限：干完事本身
    也制造不安分——contentment trap 的防线，防"舒服了就躺平"）。"""
    from . import salience
    gap = min(1.0, salience.boredom_hours(k) / 72.0)
    try:
        ncon = len(k.conflicts(limit=50))
    except Exception:
        ncon = 0
    conf = min(1.0, ncon / 8.0)
    try:
        nclosed = int(k.kv_get("goal.closed_count") or 0)
    except (TypeError, ValueError):
        nclosed = 0
    sat = min(1.0, nclosed / 2.0)
    return round(min(1.0, 0.45 * gap + 0.35 * conf + 0.3 * sat), 3)


def restless_goal(k) -> int | None:
    """来源③：不安分（满足上限机制）——判据必须指向记忆状态，不能指向不安分本身。"""
    if restlessness(k) < 0.25:
        return None
    what = "找一批和现有记忆不一样的东西来读"
    fals = "产出 1 件可查工件（journal goal_step 记 ok=true）"
    if not guard(k, what, fals):
        return None
    gid = _insert(k, what, level=0, kind="goal", falsifier=fals)
    k.kv_set("goal.last.restless", now())
    k.kv_set("goal.last.restless.at", now())
    return gid


def drive_goal(k) -> int | None:
    """来源④：drive 高 → 把驱力降下来（完成一条可检验预测）。"""
    try:
        from . import drive as _dr
        d = _dr.drive(k)
    except Exception:
        return None
    if (d.get("drive") or 0) < 0.5:
        return None
    what = "把手里悬着的预测结掉一条"
    fals = "open prediction 至少 1 条被外部裁决（hit/miss 落库）"
    if not guard(k, what, fals):
        return None
    gid = _insert(k, what, level=0, kind="goal", falsifier=fals)
    k.kv_set("goal.last.drive", now())
    return gid


def recreation_goal(k) -> int | None:
    """来源⑤：闲得慌 → 一段"自由时间"（自己决定做什么）。

    2026-11-29 转正（原 recreation.on 开关已删）：无聊过阈即可立——
    门槛是状态量（boredom），不是配置。
    """
    try:
        from . import recreation as _rec
        thr = float(k.kv_get("recreation.threshold") or 0.30)
        if _rec.boredom(k) < thr:
            return None
    except Exception:
        return None
    what = "自由时间：自己找点事做"
    fals = "产出一件可查工件（journal recreation 记 ok=true）"
    if not guard(k, what, fals):
        return None
    return _insert(k, what, level=0, kind="goal", falsifier=fals)


def deviation(k, what: str, falsifier: str) -> int | None:
    """偏离入口（修法一③，2026-11-28）：异常发生时才立目标。

    供 monitor/scheduler 在心跳过期、索引积压等**账本可查的偏离**时调用。
    与四来源选举的区别：不参与每拍选举、不限频——偏离本身就是要紧事。
    幂等：已有同 what 且未完成的 goal 时复用其 id，不重复插入（防线三：
    monitor 每次巡检都会看到同一个偏离，不能每次都新建）。
    falsifier 必须是账本事实（如「心跳已过期 1800s」），guard 熔断照常生效。
    """
    if not guard(k, what, falsifier):
        return None
    dup = k.db.execute(
        "SELECT id FROM intent WHERE kind='goal' AND what=? "
        "AND done_at IS NULL AND cancelled_at IS NULL ORDER BY id LIMIT 1",
        (what[:120],)).fetchone()
    if dup:
        return dup["id"]
    return _insert(k, what, level=0, kind="goal", falsifier=falsifier)


def _mood_order(k) -> list[str]:
    """大目标来源的**次序**随当下心情调换（P1⑤，2026-12-07）。

    此前 generate_big 完全不读情绪：情绪只影响微目标候选的序位，立什么
    大目标与心情无关。人会变——不高兴时先想把手里的悬案结掉、把不安分
    查清；高兴时先给自己一段自由时间。

    只调顺序，不改任何来源的判据与阈值（来源还是那五个，立不立仍由它们
    自己的账本事实决定）。所以这不是"难过就去读书"那类规则，是同一组
    候选在不同心情下的排法。
    """
    base = ["promote", "coverage", "restless", "drive", "free"]
    try:
        v = float(k.mood().get("valence") or 0.0)
    except Exception:                                       # noqa: BLE001
        return base
    if v <= -0.2:
        head = [s for s in base if s not in ("restless", "drive")]
        return head[:1] + ["drive", "restless"] + head[1:]
    if v >= 0.2:
        # 2026-12-07 修：此处原写 `[s for s in base if s != "free"] + ["free"]`
        # ——拼回来就是 base 原序，等于"高兴时什么都不变"，与"高兴时先给自己
        # 一段自由时间"的设计意图相反。线上实测 goal_source_order 24h 27 条
        # 全部是原序，正是这个空操作所致。
        return ["free"] + [s for s in base if s != "free"]
    return base


def generate_big(k) -> int | None:
    """五来源按优先级选举；全静默时如实返回 None。
    已有未结大目标时不生成。次序随当下心情调换（_mood_order）。"""
    if _current_goal(k):
        return None
    order = _mood_order(k)
    try:
        k._journal("goal_source_order", "kv", None, after={"order": order})
    except Exception:                                       # noqa: BLE001
        pass
    for src in order:
        fn = {"promote": promote, "coverage": coverage_goal,
              "restless": restless_goal, "drive": drive_goal,
              "free": recreation_goal}[src]
        if not _rate_ok(k, src):
            continue
        gid = fn(k)
        if gid:
            return gid
    # 2026-11-28 拍板、2026-11-29 转正：栈底兜底**废弃**——放空是合法状态，
    # 维生归脑干层（monitor / scheduler）；全来源静默就如实返回 None。
    return None


# ────────────────────────── 分解器（批 B） ──────────────────────────
def decompose(k, gid: int, max_subs: int = 2) -> int:
    """大目标 → 信息缺口 → 子目标（level=1）。返回新建子目标数。

    2026-12-07：目标本身就在追问一个**具体主题**（「弄明白围棋是什么」）时，
    不拆子目标——这个主题本身就是信息缺口，小目标直接是"去找信息了解"
    （用户原话：「如果他听进去了他就会去看看围棋是什么这就是目标，然后
    小目标就是找信息了解」）。此前 decompose 只读议程、从不读父目标的
    what：线上实测听到"可以了解一下围棋"立了 goal，随后 4 拍全走
    free/mine，没有一拍去查围棋。
    """
    n = k.db.execute(
        "SELECT count(*) FROM intent WHERE parent=? AND level=1 "
        "AND done_at IS NULL AND cancelled_at IS NULL", (gid,)).fetchone()[0]
    if n:
        return 0
    prow = k.db.execute("SELECT what FROM intent WHERE id=?", (gid,)).fetchone()
    if prow and _topic_in(prow["what"]):
        return 0            # 主题型目标：微目标由 pick_micro 直接产出
    made = 0
    try:
        from . import agenda
        items = agenda.items(k, 6)
    except Exception:
        items = []
    for a in items:
        if made >= max_subs:
            break
        if a.get("kind") not in ("schema", "episteme", "drive"):
            continue
        scope = (a.get("target") or "")[:40]
        what = f"补齐「{scope}」的证据" if scope else f"想透：{(a.get('why') or '')[:40]}"
        fals = f"「{scope}」的 support 增加 ≥2 或收到明确反例" if scope \
            else "产出 1 条可裁决的预测（falsifier 非空）"
        if not guard(k, what, fals):
            continue
        sid = _insert(k, what, level=1, kind="sub", parent=gid,
                      on_topic=a.get("target") or "", falsifier=fals)
        made += 1
    if made:
        k._journal("goal_decompose", "intent", gid, after={"subs": made})
    return made


def pick_micro(k, parent: int | None, max_retries: int = 0) -> dict | None:
    """子目标 → 原子微目标（插入 intent，level=2）。

    双偏置：时间近（最近条目/预测优先）+ 情绪强（|engram valence| 高优先）。
    演练通道：`goal.rehearse` 开关 + 概率混入（kv goal.rehearse_rate，默认 0.2）。
    """
    cands: list[dict] = []
    # ① 到期/未结预测 → settle（时间偏置：最新登记的先核）
    try:
        from . import predict
        for p in predict.list_open(k, limit=3):
            cands.append({"kind": "settle", "target": str(p["id"]),
                          "what": f"核对预测「{(p.get('claim') or '')[:24]}」",
                          "ts": p.get("created_at") or "", "val": 0.8})
    except Exception:
        pass
    # ② 冲突 → judge（情绪偏置：冲突天然高权重）
    try:
        cons = k.conflicts(limit=2)
        for c in cons[:2]:
            cands.append({"kind": "judge", "target": str(c.get("a") or c.get("id") or ""),
                          "what": "看一眼两处互相打架的说法", "ts": "", "val": 0.6})
    except Exception:
        pass
    # ②′ 当前目标在追问一个主题 → 去查它（2026-12-07）。
    # 用户原话：「如果他听进去了他就会去看看围棋是什么这就是目标，然后
    # 小目标就是找信息了解」。此前候选池里没有这一类——目标立起来了，
    # 却没有一拍去查它。定价 0.75：压得过自由活动/挖说法，压不过
    # 到期预测（0.8）——"此刻有更急的事"照样可以先不做。
    _tp = _topic_of(k, parent)
    if _tp and not _topic_done(k, _tp):
        # 问法随已知条数递进（是什么 → 怎么玩）：同一句话再查一遍没有新东西，
        # 而 `_check_close` 要求 prog>=2 才闭环——两问才算"弄明白"。
        _n = _topic_n(k, _tp)
        _ang = _TOPIC_ANGLES[min(_n, len(_TOPIC_ANGLES) - 1)]
        cands.append({"kind": "learn", "target": _tp,
                      "what": f"查清楚「{_tp}」{_ang}", "ts": "", "val": 0.75})
    # ③ 议程图式/求知项 → mine
    try:
        from . import agenda
        for a in agenda.items(k, 4)[:3]:
            if a.get("kind") in ("schema", "episteme"):
                cands.append({"kind": "mine", "target": (a.get("target") or "")[:40],
                              "what": f"从旧事里挖一批说法（{(a.get('target') or '')[:20]}）",
                              "ts": "", "val": 0.3})
    except Exception:
        pass
    # ④ 索引积压 → index
    try:
        pending = k.db.execute(
            "SELECT count(*) FROM task_queue WHERE done_at IS NULL AND kind='index'"
        ).fetchone()[0]
        if pending:
            cands.append({"kind": "index", "target": "",
                          "what": f"把积压的 {pending} 条索引建完", "ts": "", "val": 0.1})
    except Exception:
        pass
    # ⑤ 演练通道（只预演不落库；概率混入）
    try:
        rate = float(k.kv_get("goal.rehearse_rate") or 0.2)
    except (TypeError, ValueError):
        rate = 0.2
    _rehearse_ok = True
    try:
        _every = int(k.kv_get("goal.rehearse_every") or 6)
        _tn0 = int(k.kv_get("goal.tick_n") or 0)
        _last_r = int(k.kv_get("goal.rehearse.last") or -999)
    except (TypeError, ValueError):
        _every, _tn0, _last_r = 6, 0, -999
    # （goal.rehearse 开关已转正（2026-11-29 清点，默认本就为 1）：演练通道
    #   的闸只剩场景层 scene.frame（母语层批次的接线条件），键已无读者。）
    if _rehearse_ok \
            and (_tn0 - _last_r) >= _every \
            and (len(cands) < 2 or _hash01(k) < rate):
        row = k.db.execute(
            "SELECT r.id AS id, abs(coalesce(e.valence,0)) AS v FROM raw r "
            "LEFT JOIN engram_state e ON e.raw_id=r.id "
            "WHERE r.deleted_at IS NULL ORDER BY r.captured_at DESC LIMIT 20").fetchall()
        if row:
            best = max(row, key=lambda x: (x["v"] or 0, x["id"]))
            k.kv_set("goal.rehearse.last", str(_tn0))
            cands.append({"kind": "rehearse", "target": best["id"],
                          "what": "在脑子里把这件事再演一遍（不落库）",
                          "ts": "", "val": float(best["v"] or 0)})
    # ⑥ 自由活动（P0-2）：清单里没有正事时，给自己找点事做（玩/日记/自省/读料）。
    # 2026-11-29 转正（原 recreation.on 开关已删）：无聊过阈才候选——
    # 门槛是状态量（boredom），不是配置。
    try:
        from . import recreation as _rec
        _thr = float(k.kv_get("recreation.threshold") or 0.30)
        if _rec.boredom(k) >= _thr:
            pick = _rec.choose(k)
            if pick:
                cands.append({"kind": "free", "target": pick["name"],
                              "what": f"自由时间：{_FREE_WHAT.get(pick['name'], '找点事做')}",
                              "ts": "", "val": round(0.9 * _rec.value(k, pick["name"]), 3)})
    except Exception:
        pass
    # ⑦ 世界事件（2026-11-26）：前额叶第一次看得见世界。
    # 只把世界的物理事件递到他眼前；立不立、怎么想，由他自己（policy/Q 决定）。
    # 事件来自 world.events（通用事件流）：心智只拿 kind/delta/feel 这几个
    # 抽象量——text 是世界口吻（带世界词），不进心智层（C-11/D-8）。
    #
    # 2026-11-28 定价修正（2026-11-29 转正，无条件）：
    #   旧式 val = 0.6 + |dv|*2 —— **基线 0.6 等于把"什么都没发生"也定价成
    #   值得想**。线上实测：遗迹里几乎每个事件都是 flat（dv=0），却因为 0.6
    #   的底价永远排第一，把「自由活动/求知」这些候选全压住，于是他一天
    #   到晚只处理例行状态，从不考虑换件事做。
    #   新式 val = |dv| * K —— 偏离才有价值，平静时接近 0（K=1.0：一次
    #   击杀/进传送门 dv≈1 仍高于任何自由活动；一笔小额塑形 dv≈0.1 让位）。
    #   这不是偏好，是账本读数：什么真的发生了变化。
    try:
        from . import world as _world
        _seen = int(k.kv_get("goal.market_seen") or 0)
        _evs = _world.events(k, since_id=_seen, limit=3)
        for _e in _evs:
            _dv = abs(float((_e.get("feel") or {}).get("dv") or 0.0))
            # 偏离才有价值（2026-11-29 转正）：旧式的 0.6 底价会把「什么都没
            # 发生」也定价成值得想，把自由活动全压住。
            _v = round(min(0.99, 1.0 * _dv), 3)
            cands.append({"kind": "market", "target": str(_e["id"]),
                          "what": f"世界事件:{_e.get('kind') or 'cost'}",
                          "ts": "", "val": _v})
        if _evs:
            k.kv_set("goal.market_seen", str(_evs[-1]["id"]))
    except Exception:
        pass
    # ⑦′ 活动候选（2026-11-28 引入，2026-11-29 转正为无条件）：把「要不要换件事
    # 做」摆进**同一个候选池**，由排序决定，而不是另开一条特殊路径。
    # 为什么必须同池：旧版只在栈空时才看菜单，而栈上常年挂着例行目标
    # （线上实测 world.id 三天没变过、goal_menu_pick 恒 0）——等于他的
    # 选择权被一个 0.6 底价的事件架空。定价修正后市场事件平静时接近 0，
    # 活动候选才有机会浮上来；但两者必须同池可比，否则还是在比两套尺子。
    # 评分只用价值记忆 + 当下状态量（见 _menu_score），无时间新鲜度权重。
    try:
        from . import life as _life
        _st = _menu_state(k)
        _cur = _life.current(k)
        # 承诺期（2026-12-07）：手里这件事还没做够（life.commit_left > 0）时，
        # 不生成「换掉它」的候选——与 viable() 同类，是"此刻不做这个动作"
        # 的事实，不是偏好权重（不动评分、不进 basis、不写 DNA）。
        # 线上实测（12-05/06）：不设它时每 61 秒在 web/reading 之间翻一次，
        # 日增 1100+ 条「去上网/去读书（activity）」。人不会一分钟换一件事。
        _commit = _life.commit_left(k, _cur)
        for _aid, _spec in _life.ACTIVITIES.items():
            # 「换件事做」的前提是真的能换过去：
            #  · 已经在做这件事 → 没有"换"这个动作可言；
            #  · 物理上做不了（交易已死：账户归零且无持仓）→ 选了也切不过去；
            #  · 承诺期未到 → 正做到一半，此刻不换（到点后照常由评分决定）。
            # 2026-12-06 线上实测：不加前两条时每 31 秒一轮「去交易（activity）」
            # →set_focus→current() 立刻迁走→下一拍再选，日增 1081 轮空转。
            if _aid == _cur or not _life.viable(k, _aid) or _commit > 0:
                continue
            _c = _menu_score(k, _aid, _spec, _st)
            cands.append({"kind": "activity", "target": _aid,
                          "what": f"去{_spec['label']}",
                          "ts": "", "val": round(float(_c["score"]), 4),
                          "basis": _c["basis"]})
    except Exception as e:                                      # noqa: BLE001
        k._journal("goal_menu_error", "kv", None,
                   after={"err": str(e)[:120], "where": "pick_micro"})
    # ⑧ 求知（2026-11-26）：读书缺口 → 把书里关于这个概念的部分弄懂。
    # reading.gap 可能由其它模块并行实现——getattr 兜底，取不到就静默跳过。
    try:
        from . import reading as _reading
        _gapfn = getattr(_reading, "gap", None)
        g = _gapfn(k) if callable(_gapfn) else None
        if g and g.get("value", 0) >= 0.35:
            cands.append({"kind": "learn", "target": g.get("book_id") or "",
                          "what": f"把《{g.get('book_title', '')}》里关于"
                                  f"「{g.get('concept', '')}」的部分弄懂",
                          "ts": "", "val": 0.7})
    except Exception:
        pass
    # 放空是合法状态（v2.2）：一个候选都没有就如实没有。不生成
    # 「看一眼系统是否还转着（心跳）」这种假目标——P2（2026-12-10）：
    # 线上 house 日增 66 条正是从这里兜底来的，它把"维持心跳"写成了目标。
    if not cands:
        return None
    # ⑦″ 情绪进候选序位（B5 第③环）：中性时零改动，有情绪时按倾向打折。
    # 放在冷却之前——被冷却的动作本来就不参赛，先打折扣再筛没有意义。
    _elabel = _emotion_bias(k, cands)
    # Phase F3'：WorkspaceFrame 真正进入微目标优先级控制流（不再只写透传字段）
    try:
        from . import workspace as _ws_pm
        _wf_pm = _ws_pm.current_frame(k)
        _wf_err = bool((_wf_pm or {}).get("has_error"))
        _wf_fat = float(((_wf_pm or {}).get("somatic") or {}).get("fatigue") or 0.0)
        if _wf_err or _wf_fat > 0.70:
            for c in cands:
                ck = str(c.get("kind") or "")
                if _wf_err:
                    if ck in ("settle", "judge"):
                        c["val"] = round(float(c["val"]) + 0.15, 4)
                    elif ck in ("free", "rehearse"):
                        c["val"] = round(max(0.0, float(c["val"]) - 0.10), 4)
                if _wf_fat > 0.70 and ck in ("learn", "mine"):
                    c["val"] = round(max(0.0, float(c["val"]) - 0.12), 4)
    except Exception:                                       # noqa: BLE001
        pass
    if _elabel != "neutral" and any(c.get("_emo") for c in cands):
        try:
            k._journal("goal_emotion_bias", "kv", None,
                       after={"label": _elabel,
                              "changed": [{"kind": c["kind"],
                                           "from": c["_emo"]["from"],
                                           "to": c["_emo"]["to"]}
                                          for c in cands if c.get("_emo")][:8]})
        except Exception:                                   # noqa: BLE001
            pass
    # 冷却：失败被放弃的动作类型，接下来 5 拍不再生成（防空转）
    try:
        tn = int(k.kv_get("goal.tick_n") or 0)
    except (TypeError, ValueError):
        tn = 0
    cooled = {kk.split(".")[-1] for kk in
              (f"goal.cool.{x}" for x in _ACTIONS)
              if int(k.kv_get(kk) or 0) > tn}
    if cooled:
        cands = [c for c in cands if c["kind"] not in cooled]
        if not cands:                      # 全在冷却 → 如实放空，不刷心跳
            return None
    # 双偏置排序：情绪强度 → 时间近 → kind 次序（确定性）
    order = {"settle": 0, "judge": 1, "rehearse": 2, "mine": 3, "index": 4,
             "free": 5, "activity": 5, "learn": 5, "market": 6}
    # 冷却中的"行为族"直接不参选（goal.cool.*：反思改变行为的那一步）
    try:
        from datetime import datetime, timezone
        _t = datetime.now(timezone.utc)
        _kept = []
        for c in cands:
            key = f"goal.cool.{sha16(str(c.get('what') or '')[:12])}"
            raw = str(k.kv_get(key) or "")
            if raw:
                try:
                    age_h = (_t - datetime.fromisoformat(raw)).total_seconds() / 3600.0
                except Exception:                          # noqa: BLE001
                    age_h = 0.0
                if age_h < 24.0:
                    continue
            _kept.append(c)
        cands = _kept
    except Exception:                                      # noqa: BLE001
        pass
    cands.sort(key=lambda c: (-c["val"], c["ts"], order.get(c["kind"], 9)))
    c = cands[0]
    # 决策时刻的情绪快照（P1④，2026-12-07）：情绪是**动机**，它发生在选这件
    # 事的时候，不是结算的时候。线上实测：26 次非中性情绪下的动作（activity
    # ×disappointment 16、rehearse×disappointment 10）在结算时情绪早已回
    # neutral → 学不到任何东西。把"当时是什么心情"随微目标带到结算端。
    try:
        from . import emotion as _em_snap
        _snap_lab = str(_em_snap.state(k)["label"])
        _snap_w = _em_snap.weights(k) if _snap_lab != "neutral" else {}
    except Exception:                                       # noqa: BLE001
        _snap_lab, _snap_w = "neutral", {}
    level = 2
    kind = "rehearse" if c["kind"] == "rehearse" else "micro"
    what = c["what"] + (f"（{c['kind']}）" if c["kind"] != "rehearse" else "")
    iid = _insert(k, what, level=level, kind=kind, parent=parent,
                  on_topic=c["target"])
    row = k.db.execute("SELECT * FROM intent WHERE id=?", (iid,)).fetchone()
    m = dict(row)
    m["_action"] = c["kind"]
    # 活动候选把评分与依据一并带到执行端（journal 要落可审计的选择依据）
    if c["kind"] == "activity":
        m["_score"] = c.get("val")
        m["_basis"] = c.get("basis")
        m["_axes"] = c.get("axes") or {}
    m["_emo_label"], m["_emo_w"] = _snap_lab, _snap_w
    return m


def _hash01(k) -> float:
    """确定性伪随机（不引入随机源：同库同刻结果一致）。"""
    n = k.db.execute("SELECT count(*) FROM journal").fetchone()[0]
    return ((n * 2654435761) % 1000) / 1000.0


# ──────────────── 情绪进目标生成（B5 第③环，2026-12-06） ────────────────
# 用户长期要求：情绪要能**生成动机**，不能只改措辞。
# 现状核查（2026-12-06）：情绪此前只作用于 choice.score 的**动作打分**，
# 目标生成（pick_micro 的候选池）完全不读情绪——所以"焦虑"不会让他更想
# 去查东西，"失落"不会让他更想读书。
#
# 做法（纪律：乘子是倾向不是策略）：
#   · 不新增目标类型、不写"焦虑就去搜索"这类规则；
#   · 只给**已有候选**按 intent_contract 的抽象轴打折——同一个 Factor 机制，
#     和 choice.score 在动作层同构，不另造一把尺子；
#   · 有经验（base 非空）时权重 ×0.3 只做调制，情绪不能压过价值记忆；
#   · 中性（weights 为空）时零改动——不影响任何既有行为。
#
# `_KIND_AXES` 是"这类事本身长什么样"，不是"他偏好什么"：
#   读书可收回、几乎不暴露；消化世界事件不可收回、暴露高、紧迫。
#   偏好只来自 emotion._WEIGHTS 与经验，这张表本身不含任何方向。
_KIND_AXES = {
    "learn":    {"info_gain": 1.0, "exposure": 0.2, "reversible": 0.9},
    "mine":     {"info_gain": 0.7, "exposure": 0.1, "reversible": 0.9},
    "index":    {"info_gain": 0.2, "urgency": 0.5, "reversible": 1.0},
    "digest":   {"info_gain": 0.3, "urgency": 0.3, "reversible": 1.0},
    "settle":   {"info_gain": 0.3, "urgency": 0.8, "control": 0.6,
                 "reversible": 0.8},
    "judge":    {"info_gain": 0.5, "urgency": 0.4, "control": 0.5,
                 "reversible": 0.7},
    "rehearse": {"info_gain": 0.4, "exposure": 0.0, "reversible": 1.0},
    "market":   {"info_gain": 0.2, "urgency": 1.0, "exposure": 0.4,
                 "reversible": 0.2},
    "free":     {"info_gain": 0.6, "urgency": 0.1, "exposure": 0.2,
                 "reversible": 0.9},
}


def _emotion_bias(k, cands: list[dict]) -> str:
    """按当前情绪的倾向给候选**打折**，返回情绪标签（中性=不改任何分）。

    只做减法（Factor.multiplier 的语义：最想要的那类保持原价，其余按倾向
    打折）——所以它改变的是**相对序位**，不是绝对分数，更不是"该做什么"。
    activity 候选跳过：它们在 _menu_score 里已按 exposure 调过一次，重复打折
    等于把同一个倾向算两遍。
    """
    try:
        from . import choice, emotion
        w = emotion.weights(k)
        label = str(emotion.state(k)["label"])
    except Exception:                                       # noqa: BLE001
        return "neutral"
    if not w:
        return label
    for c in cands:
        if c.get("kind") == "activity":
            continue
        axes = _KIND_AXES.get(str(c.get("kind")))
        if not axes:
            continue
        aff = {"id": c.get("kind"), "kind": "probe"}
        aff.update(axes)
        try:
            it = choice.score(k, aff, w, base=float(c.get("val") or 0.0))
        except Exception as e:                              # noqa: BLE001
            k._journal("goal_emotion_bias_error", "kv", None,
                       after={"kind": c.get("kind"), "label": label,
                              "err": f"{type(e).__name__}: {e}"[:120]})
            continue
        new = it.value()
        old = float(c.get("val") or 0.0)
        if new != old:
            c["_emo"] = {"from": round(old, 4), "to": new,
                         "why": it.to_world()["why"]}
            c["val"] = new
    return label


# ──────────────────── 活动候选进选举（修法二′，2026-11-28） ────────────────────
# 入口在 tick 的 stack_empty 之前：栈空（generate_big 无果）才看菜单——
# 有正事在栈上时轮不到玩（菜单不是目标来源，是空栈时的"找件事做"）。
# 中性阈值：全部低于它 = 现在没什么值得做，如实空栈。
# 2026-12-07 P0③：阈值与生产 base 对齐（0.5 → 0.30）。线上实测近 8h 86 条
# goal_tick **全部** stack_empty=true（13:24→13:54 连续空栈），而同期候选
# 评分是 0.3049(web)/0.2185(reading)/0.3277——全部低于 0.5，于是大目标一
# 闭环（168926 只活了 5 分钟）他就无事可做。0.30 仍在「没什么值得做」之上
# 有区分度（全低状态 base≈0.25 照旧返回 None），只是不再把正常活动全挡在门外。
_MENU_THR = 0.30


def _menu_state(k) -> dict:
    """② 当下状态量：只取已存在的函数（recreation.boredom / salience.tension
    / body 疲劳），不新造信号。取不到按 0（不猜）。"""
    try:
        from . import recreation
        b = float(recreation.boredom(k))
    except Exception:                                       # noqa: BLE001
        b = 0.0
    try:
        from . import salience
        ten = float(salience.tension(k).get("tension") or 0.0)
    except Exception:                                       # noqa: BLE001
        ten = 0.0
    try:
        from . import body
        fat = float(body.state(k).get("fatigue") or 0.0)
    except Exception:                                       # noqa: BLE001
        fat = 0.0
    return {"boredom": round(b, 4), "tension": round(ten, 4),
            "fatigue": round(fat, 4)}


def _menu_score(k, aid: str, spec: dict, st: dict) -> dict:
    """单个活动候选的评分。只允许三类量（2026-11-28 拍板，明令禁止写 DNA）：
      ① recreation.v.{aid} 的价值记忆（他自己的 ok/n 统计，冷启动 0.5 中性）；
      ② 当下状态量：boredom / tension / body 疲劳（state_m 一个乘子）；
      ③ choice/emotion 的既有乘子（choice.score 的 Factor 机制：有经验时
        情绪权重 ×0.3 只做调制——复用现有机制，不另造打分公式）。
    严禁「距上次做多久」「今天还没做」之类时间新鲜度权重——那是写 DNA。
    basis 记录各项量与数值，可审计、可复算；确定无随机源。
    """
    from . import choice, recreation
    from .intent_contract import clamp
    v = round(recreation.value(k, aid), 4)                  # ① 冷启动 0.5 中性
    # 世界注册表的 cost 归一到 exposure 轴（cost 是 life.ACTIVITIES 自带的量）
    cost = clamp(float(spec.get("cost") or 0.0) * 5.0)
    # ② 状态乘子：闲/张力推着去找事做；疲劳时避开成本高的活动
    st_m = round(clamp(0.5 + 0.5 * st["boredom"] + 0.2 * st["tension"]
                       - 0.3 * st["fatigue"] * cost, 0.0, 1.0), 4)
    base = round(clamp(v * st_m), 4)
    # ③ 情绪乘子走 choice 既有机制（basis 挂 life.ACTIVITIES，可反查）
    # 2026-12-06：此前只给 exposure/urgency 两轴，于是「焦虑→想弄明白」这种
    # 倾向在生活层根本无处落地（emotion._WEIGHTS 里的 info_gain 找不到轴）。
    # 这里按活动的**类别**补上它本身长什么样——learning 能学到东西、
    # recreation 可随时收回；仍然只是"这件事的性质"，不含任何偏好方向。
    _kind = str(spec.get("kind") or "")
    aff = {"id": aid, "kind": "probe", "exposure": cost,
           "urgency": clamp(st["tension"])}
    if _kind == "learning":
        aff.update({"info_gain": 1.0, "reversible": 1.0})
    elif _kind == "recreation":
        aff.update({"info_gain": 0.6, "reversible": 1.0})
    elif _kind == "work":
        aff.update({"info_gain": 0.3, "reversible": 0.4})
    it = choice.score(k, aff, base=base)
    basis = {"value": v, "boredom": st["boredom"], "tension": st["tension"],
             "fatigue": st["fatigue"], "state_m": st_m, "base": base,
             "exposure": cost, "score": it.value(),
             "why": it.to_world()["why"]}
    return {"id": aid, "label": spec["label"], "score": it.value(),
            "basis": basis,
            # 这类活动本身长什么样（P1④，2026-12-07）：结算时要拿它和当时的
            # 情绪倾向求交，才能"做了这件事 → 该倾向被验证/被否定"。活动是
            # 异质的（读书/上网/闯关/交易各不相同），不能用一张固定表概括，
            # 所以由这里按类别给出，随候选一起带到执行端。仍然只是"性质"，
            # 不含任何偏好方向（方向只来自 emotion._WEIGHTS 与经验）。
            "axes": {a: aff[a] for a in ("exposure", "urgency",
                                         "info_gain", "reversible") if a in aff}}


def _hist_predicted(k, world: str, action: str) -> float | None:
    """从生活产物率 / 因果边 / 已结算决策账本查真实历史预期收益（[-1, 1]）；无历史返回 None。"""
    if k is None or not action:
        return None
    if world == "life":
        try:
            from . import recreation as _rec
            st = _rec._stat(k, action)
            if int(st.get("n") or 0) >= 1:
                v = float(_rec.value(k, action))
                return round(max(-1.0, min(1.0, 2.0 * v - 1.0)), 4)
        except Exception:                                  # noqa: BLE001
            pass
    try:
        from . import cause_journal as _cj
        rows = _cj.edges(k, world=world, action=action,
                         min_hits=2, order="conf", limit=1)
        if not rows and world == "life":
            rows = (_cj.edges(k, world=action, action=action,
                              min_hits=2, order="conf", limit=1)
                    or _cj.edges(k, world=action,
                                 min_hits=2, order="conf", limit=1))
        if rows:
            e0 = rows[0]
            if e0.get("mean_r") is not None:
                return round(max(-1.0, min(1.0, float(e0["mean_r"]))), 4)
            if e0.get("outcome") == "ok" and e0.get("p") is not None:
                return round(max(-1.0, min(1.0, 2.0 * float(e0["p"]) - 1.0)), 4)
    except Exception:                                      # noqa: BLE001
        pass
    try:
        row = None
        if world == "goal":
            row = k.db.execute(
                "SELECT avg(reward) r, count(*) n FROM decision_log "
                "WHERE world='goal' AND chosen IN (?, ?) "
                "AND settled_at IS NOT NULL AND reward IS NOT NULL",
                (action, f"goal:{action}")).fetchone()
        elif world == "life":
            row = k.db.execute(
                "SELECT avg(reward) r, count(*) n FROM decision_log "
                "WHERE ((world='life' AND chosen IN (?, ?)) OR world=?) "
                "AND settled_at IS NOT NULL AND reward IS NOT NULL",
                (f"life:{action}", action, action)).fetchone()
        if row and int(row["n"] or 0) >= 1 and row["r"] is not None:
            return round(max(-1.0, min(1.0, float(row["r"]))), 4)
    except Exception:                                      # noqa: BLE001
        pass
    return None


def _menu_pick(k, state: dict | None = None) -> dict | None:
    """栈空时的活动候选选举（2026-11-29 起无条件）。

    候选来源 life.ACTIVITIES（世界注册表的可供性，合法）；文本只用活动
    label（如「五子棋」），不生成任何性格化描述。选中者执行
    life.set_focus 并落一条可审计的 goal_menu_pick；全部低于中性阈值
    就返回 None（如实 stack_empty，不硬选）。异常写 journal 不吞。

    2026-12-07（生产实证：61 秒翻转）：分三种情况，别把"没换"记成"换了"。
      · 最优就是手里这件 → 如实返回它，但**不换、不落账**（幂等；
        人继续做同一件事，不需要每分钟重新宣布一次）；
      · 承诺期未到且最优是别的 → None（正做到一半，此刻不换）；
      · 其余 → 真的换：set_focus + goal_menu_pick。
    """
    from . import life
    st = state or _menu_state(k)
    cur = life.current(k)
    scored = [_menu_score(k, aid, spec, st)
              for aid, spec in life.ACTIVITIES.items()]
    if scored:
        try:
            from . import thought as _th
            _top = sorted(
                scored,
                key=lambda c: (-float(c.get("score") or 0.0), str(c.get("id") or "")),
            )[:3]
            _th.publish_cands(k, "life", [{
                "aid": f"life:{c['id']}",
                "score": float(c.get("score") or 0.0),
                "source": "life_menu",
                "world": "life",
                "predicted": _hist_predicted(k, "life", str(c["id"])),
            } for c in _top])
        except Exception:                                  # noqa: BLE001
            pass
    best = None
    for c in scored:                    # 严格大于：同分时取注册表序（确定性）
        if c["score"] >= _MENU_THR and (best is None or c["score"] > best["score"]):
            best = c
    if best is None:
        return None                     # 现在没什么值得做，如实空栈
    if best["id"] == cur:
        return best                     # 最优就是手里这件：不换，也不落账
    if life.commit_left(k, cur) > 0:
        return None                     # 承诺期未到：正做到一半，此刻不换
    life.set_focus(k, best["id"])
    k._journal("goal_menu_pick", "kv", None,
               after={"activity": best["id"], "label": best["label"],
                      "score": best["score"], "basis": best["basis"]})
    return best


# ────────────────────────── 原子动作（零新能力） ──────────────────────────
def _act_settle(k, m) -> dict:
    from . import predict
    rows = predict.list_open(k, limit=5)
    if not rows:
        return {"ok": False, "why": "没有 open 预测"}
    p = rows[0]
    horizon = (p.get("horizon") or "")[:10]
    if horizon and horizon <= now()[:10]:
        n = predict.expire(k)
        return {"ok": n > 0, "expired": n}
    return {"ok": False, "why": "预测都没到期（对账靠外部，不自己判卷）"}


def _act_judge(k, m) -> dict:
    try:
        cons = k.conflicts(limit=3)
    except Exception:
        cons = []
    if not cons:
        return {"ok": False, "why": "没有冲突"}
    c = cons[0]
    key = f"conflict.seen.{abs(hash(json.dumps(c, sort_keys=True, default=str))) % 10**8}"
    if k.kv_get(key):
        return {"ok": False, "why": "这条看过了"}
    k.kv_set(key, now())
    k._journal("goal_judge", "kv", key, after={"pair": str(c)[:160]})
    return {"ok": True, "pair": str(c)[:80]}


def _act_mine(k, m) -> dict:
    from . import frames_lang
    r = frames_lang.mine(k, limit=200, min_support=2)
    return {"ok": bool(r and r.get("frames")), "mined": (r or {}).get("frames", 0)}


def _act_speak(k, m) -> dict:
    from . import frames_lang
    r = frames_lang.compose_scene(k) or {}
    return {"ok": bool(r.get("composed")), "reply": (r.get("reply") or "")[:60]}


def _act_activity(k, m) -> dict:
    """换一件事做（修法二′ 的同池版，2026-11-28）。

    动作本身就是 life.set_focus —— 和人在屋里站起来走到棋盘边一样，
    是**他执行的选择**，不是排班表推的。选择依据（价值记忆/状态量/
    情绪乘子）已在候选阶段算过并写进 basis，这里只落账。
    """
    from . import life
    aid = (m.get("on_topic") or "").strip()
    r = life.set_focus(k, aid)
    if r.get("ok"):
        k._journal("goal_menu_pick", "kv", None,
                   after={"activity": aid, "via": "candidate_pool",
                          "score": m.get("_score"), "basis": m.get("_basis")})
    return r


def _act_index(k, m) -> dict:
    from .scheduler import Scheduler
    n = Scheduler(k).task_index(limit=50)
    return {"ok": n > 0, "indexed": n}


def _act_digest(k, m) -> dict:
    from .scheduler import Scheduler
    r = Scheduler(k).task_digest()
    n = int((r or {}).get("built") or (r or {}).get("n") or 0)
    return {"ok": n > 0, "built": n}


def _act_rehearse(k, m) -> dict:
    """只预演不落库：worldmodel.step 一次，样本记 kv rehearse.stats。"""
    from . import worldmodel
    try:
        # M6（任务书 P2）：预演先问 W；不可用/越界/降级 → 原逻辑。
        from . import predictor as _pred
        trace = _pred.predict_step(k=k)
        if trace is None or trace.source == "none" or trace.degraded:
            trace = None
    except Exception:
        trace = None
    try:
        r = worldmodel.step(k, topk=2) or {}
    except Exception as e:
        return {"ok": False, "why": f"step err: {e}"[:60]}
    if trace is not None:
        r["trace"] = {"source": trace.source,
                      "confidence": round(float(trace.confidence or 0.0), 3)}
        try:
            k.kv_set("rehearse.trace_n",
                     str(int(k.kv_get("rehearse.trace_n") or 0) + 1))
        except Exception:
            pass
    fr = r.get("frame")
    ok = bool(fr)
    try:
        st = json.loads(k.kv_get("rehearse.stats") or "{}")
    except (TypeError, ValueError):
        st = {}
    st["n"] = int(st.get("n") or 0) + 1
    st["with_frame"] = int(st.get("with_frame") or 0) + (1 if ok else 0)
    st["last"] = now()
    k.kv_set("rehearse.stats", json.dumps(st, ensure_ascii=False))
    return {"ok": ok, "frame": bool(fr)}


# 措辞按"活动类别"写，不写具体游戏名：手上的游戏会换，这行不该跟着改。
_FREE_WHAT = {"play": "玩一会儿手上的小游戏", "diary": "写今天的日记",
              "reflect": "想明白一件事", "read": "翻一条旧记忆",
              "arcade": "去小世界里打几局"}


def _act_free(k, m) -> dict:
    from . import recreation
    return recreation.run(k, m.get("on_topic") or "")


# cost/loss 的措辞刻意避开词面评价词表（"开销""损失"会让 encode 再跑一次
# appraise → 同一事件情绪记两笔，还多放一轮 CORT/NE）：情绪只来自 feel。
_WORLD_KIND_CN = {"cost": "一笔花销", "loss": "少了一块资源", "gain": "一次收获",
                  "gift": "一份馈赠", "dead": "资源归零"}


def _act_market(k, m) -> dict:
    """世界事件走到他面前：用自己的话消化一条。

    只拿世界层给的抽象量（kind/delta/feel）——情绪直接用 feel，记忆句子
    只由抽象量拼成；世界的原话（text）不进心智层（C-11/D-8）。"""
    from . import world
    try:
        ev = world.event_feel(k, m.get("on_topic"))
    except Exception:
        ev = None
    if not ev:
        return {"ok": False, "why": "事件已不可查"}
    kind = ev.get("kind") or "cost"
    delta = ev.get("delta")
    feel = ev.get("feel") or {}
    try:
        k._mood_update(dv=float(feel.get("dv") or 0.0),
                       da=float(feel.get("da") or 0.0),
                       reason=str(feel.get("why") or "世界事件"))
    except Exception:
        pass
    delta_txt = "" if delta is None else f" {float(delta):+.1f}"
    try:
        _mv = k.mood().get("valence")
        tone = "发沉" if _mv <= -0.3 else ("平静" if _mv < 0.3 else "提得起劲")
        k.encode(f"世界发生了一件事（{_WORLD_KIND_CN.get(kind, '一件事')}{delta_txt}）。"
                 f"我心里{tone}——这笔账我记下了。", source="self", gate=False)
    except Exception:
        pass
    k._journal("goal_market_done", "kv", None,
               after={"kind": kind, "delta": delta})
    return {"ok": True, "kind": kind, "delta": delta}


def _act_learn(k, m) -> dict:
    """把书里关于某个概念的一句缝进来，弄明白一点（零 LLM，片段有据）。

    concept 从 what 的「…」里取；reading.weave 取不到书句就返回 ok=False
    （下一次 tick 会再试，不会空转成"已弄懂"）。

    2026-12-06 补：书里没有就去网上查（用户要求「生活在互联网的活人」）。
    此前好奇的终点是本地书架——他"不安分"能让他翻书，不能让他上网。
    顺序：先本地书（快、有据），取不到再上网（慢、要预算）。
    """
    import re
    w = m.get("what") or ""
    _mm = re.search(r"「([^」]+)」", w)
    concept = (_mm.group(1) if _mm else "").strip()
    if not concept:
        return {"ok": False, "why": "没有可学的概念"}

    def _note(where: str, e: Exception) -> None:
        # 不纯 pass：静默吞异常会让「这条通路其实没通」变成隐形故障
        # （2026-12-06 教训：本轮修的三处断线有两处是它造成的）。
        try:
            k._journal("goal_learn_err", "kv", None,
                       after={"where": where, "concept": concept[:40],
                              "err": f"{type(e).__name__}: {e}"[:120]})
        except Exception:                                   # noqa: BLE001
            pass

    try:
        from . import reading
        r = reading.weave(k, concept) or {}
    except Exception as e:                                  # noqa: BLE001
        _note("book", e)
        r = {}
    say = (r.get("say") or "").strip()
    if not say:
        # 书里没有 → 上网查（走通用语义经验 `search|web`，和其他场景同一本账）
        try:
            from . import guide_learn
            _r = guide_learn.learn_guide(k, concept) or {}
            if _r.get("ok"):
                steps = (_r.get("guide") or {}).get("steps") or []
                if steps:
                    say = str(steps[0])[:200]
        except Exception as e:                              # noqa: BLE001
            _note("web", e)
            say = ""
    if not say:
        return {"ok": False, "why": "书里和网上都取不到"}
    try:
        k.encode(f"我把「{concept}」弄明白一点：{say}", source="self",
                 gate=False)
    except Exception as e:                                  # noqa: BLE001
        _note("encode", e)
    k._journal("goal_learn_done", "kv", None,
               after={"concept": concept[:40], "say": say[:80]})
    return {"ok": True, "concept": concept}


_ACTIONS = {"settle": _act_settle, "judge": _act_judge, "mine": _act_mine,
            "free": _act_free, "market": _act_market, "learn": _act_learn,
            "activity": _act_activity,
            "speak": _act_speak, "index": _act_index, "digest": _act_digest,
            "rehearse": _act_rehearse}


def step(k, m: dict) -> dict:
    """执行一步。micro 的动作类型由 on_topic 前的标记猜——不，按 what 后缀/kind。"""
    act = m.get("_action")
    if not act:
        # 从落库形态恢复：kind=rehearse → rehearse；否则按 what 里的标记
        if m.get("kind") == "rehearse":
            act = "rehearse"
        else:
            w = m.get("what") or ""
            act = ("market" if w.startswith("世界事件") else
                   "learn" if "弄懂" in w else
                   "settle" if "核对预测" in w else
                   "judge" if "打架" in w else
                   "mine" if "挖一批说法" in w else
                   "index" if "索引" in w else
                   "digest" if "摘要" in w else "mine")
    fn = _ACTIONS.get(act)
    if not fn:
        return {"ok": False, "why": f"未知动作 {act}"}
    if act != "rehearse":
        try:
            from . import thought as _th
            _th.publish_cands(k, "goal", [{
                "aid": f"goal:{act}",
                "score": float(m.get("_score") if m.get("_score") is not None else 0.5),
                "source": "goal",
                "world": "goal",
                "predicted": _hist_predicted(k, "goal", str(act)),
            }])
        except Exception:                                  # noqa: BLE001
            pass
    try:
        r = fn(k, m)
    except Exception as e:
        r = {"ok": False, "why": f"动作异常 {e}"[:80]}
    r["action"] = act
    k._journal("goal_step", "intent", m.get("id"), after={"action": act,
                                                          "ok": bool(r.get("ok"))})
    # P0（2026-12-11）：非游戏决策的后果在这一拍就已经知道，直接进决策账本。
    # 此前只有游戏路径（mind_loop._audit）写 decision_log，生产实测 98% 的
    # 决策永远没有结果 → trust()/reliability() 只剩游戏那一路的样本。
    # 结算轴与 settle_episode 对齐：成=+1、没做成=-1（真值事实，不是猜）。
    # 账本失败不许拖垮目标执行（同 mind_loop._audit 的纪律），只留痕。
    # rehearse 是「只预演不落库」的心智演练通道（v83 T10）：它既不是真实
    # 决策、也不该制造可证伪预测，否则会把演练当成对世界的承诺——两本账都跳过。
    if act != "rehearse":
        try:
            from . import decision as _decision
            _decision.record(
                k, world="goal", stage=int(m.get("level") or 0),
                state_sig=f"goal|{act}|{str(m.get('what') or '')[:40]}",
                chosen=act, source="goal",
                value=(m.get("_score") if m.get("_score") is not None else 0.5),
                settle_reward=1.0 if r.get("ok") else -1.0)
        except Exception as e:                              # noqa: BLE001
            try:
                k._journal("goal_decision_err", "intent", m.get("id"),
                           after={"err": f"{type(e).__name__}: {e}"[:120]})
            except Exception:                               # noqa: BLE001
                pass
        # P0-4（2026-12-11）：预测日常化——把「这一拍做 X 会不会有结果」登记成
        # 一条可证伪预测，并立刻用账本事实（ok）裁决。目标动作每拍一个，覆盖
        # 上网（activity/learn）、读书（learn）、挖说法（mine）、核对预测（settle）
        # ——正是用户点名的四类"非平凡选择"。命中/落空走 predict 的 RPE→调质，
        # 与交易/影子同一条学习链；按 predict.daily_every 节流防写风暴。
        try:
            from . import predict as _predict
            _ok = bool(r.get("ok"))
            _predict.note_outcome(
                k, claim=f"这一拍做「{act}」会有结果",
                falsifier=f"若「{act}」没有产出结果（ok=False）即算错",
                hit=_ok, category=f"goal_{act}",
                note=f"action={act}; ok={_ok}; why={str(r.get('why') or '')[:60]}")
        except Exception as e:                              # noqa: BLE001
            try:
                k._journal("goal_predict_err", "intent", m.get("id"),
                           after={"err": f"{type(e).__name__}: {e}"[:120]})
            except Exception:                               # noqa: BLE001
                pass
    return r


# ────────────────────────── 结算与级联 ──────────────────────────
def _tension(k) -> float:
    try:
        from . import salience
        return float(salience.tension(k).get("tension") or 0.0)
    except Exception:
        return 0.0


def settle(k, m: dict, ok: bool) -> dict:
    """微目标结算：done/cancel → 父进度+1 → 大目标闭环 → self_model 叙事。"""
    iid = m.get("id")
    if not iid:
        return {"closed": False}
    _close(k, iid, ok)
    out = {"closed": True, "ok": ok}
    # （goal.vk.* 价值账已随 goal.value 开关删除：唯一读者是已删的候选乘子，
    #   2026-11-29 开关清点判定为死数据通路。）
    # 内稳态：结果 → 递质（2026-11-29 转正：homeo.on 已删——
    # "回到基线"的动力学是情绪系统的一部分，无条件生效）
    try:
        from . import homeostasis
        # `act` 只存在于 step() 的局部作用域——这里必须用 m 里的动作名，
        # 否则每次结算都抛 NameError，被下面的 except 静默吞掉，
        # 导致「目标结算 → 情绪反馈」这条回路从未执行过（2026-12-06 查出）。
        out["affect"] = homeostasis.on_outcome(
            k, ok, reason=str(m.get("what") or "goal"))
    except Exception:
        pass
    # 参数成长（P1④，2026-12-07）：一次结果 → 情绪倾向与静息点微调。
    # 判据只有账本事实：**决策那一刻**是什么情绪标签、做的是哪一类事、成没成。
    # 做成 → 这个情绪下这类事"值得"，该倾向加强；没成 → 削弱（往 0 收）。
    # 不新增标签/轴，步长极小（LEARN_LR / BASE_LR），所以一次结果改不了性格。
    #
    # 为什么用快照而不是此刻的 state()：线上实测（12-07）26 次非中性情绪下
    # 的动作（activity×disappointment 16、rehearse×disappointment 10）在
    # 结算时情绪早已回 neutral，于是 `_w` 恒空、emotion_learn 恒 0 条。
    # 情绪是动机，它发生在选这件事的时候——快照由 pick_micro 随微目标带来。
    _act = str(m.get("_action") or "")
    try:
        from . import emotion as _em
        _lab = str(m.get("_emo_label") or "neutral")
        _w = dict(m.get("_emo_w") or {})
        if _lab == "neutral" or not _w:
            _lab = str(_em.state(k)["label"])        # 老路径（无快照时）兜底
            _w = _em.weights(k) if _lab != "neutral" else {}
        # 动作的轴：活动是异质的，候选里带了它自己的性质（_axes）；
        # 其余动作类型用 _KIND_AXES 的固定表。
        _axes = dict(m.get("_axes") or _KIND_AXES.get(_act) or {})
        _deltas = {}
        for _ax, _ww in _w.items():
            if _ax not in _axes or not _ww:
                continue
            # 做成 → 这个倾向在同类事上被验证，加强它；没成 → 往 0 收。
            _deltas[_ax] = (_em.LEARN_LR
                            * (1.0 if _ww > 0 else -1.0)
                            * (1.0 if ok else -1.0))
        if _deltas:
            out["emotion_learn"] = _em.learn(k, _lab, _deltas,
                                             reason=f"{_act}:{'ok' if ok else 'fail'}")
    except Exception:                                       # noqa: BLE001
        pass
    # 结果即评价事件（P1④，2026-12-07）：做完一件事本身就是"高兴/失望"的来源。
    # 线上实测：`emotion` journal 近 3h 46 条全是 neutral——情绪只由 encode 的
    # 文本词表驱动，而他的日常文本（整理索引/看一眼系统）永远不触发评价词。
    # 于是 `weights()` 恒空、`_emotion_bias` 恒不生效、下一次决策仍无心情。
    # 这里把结果写成真实标签（做成=achievement，没成=loss），带 3h 半衰——
    # 下一次 pick_micro 的快照就能读到它，动机链才闭合。
    # 放在 learn 之后：归因用的是**决策那一刻**的心情，不是这次结果的回声。
    try:
        from . import emotion as _em2
        out["emotion_note"] = _em2.note_outcome(
            k, ok, str(m.get("what") or ""))["label"]
    except Exception:                                       # noqa: BLE001
        pass
    try:
        out["baseline"] = k.learn_baseline(ok, reason=_act or "goal")
    except Exception:                                       # noqa: BLE001
        pass
    parent = m.get("parent")
    if not parent:
        return out
    if ok:
        out["parent_progress"] = _bump(k, parent)
        _check_close(k, parent, out)
    return out


def _bump(k, pid: int) -> int:
    """父进度 +1，返回新值。"""
    key = f"goal.progress.{pid}"
    try:
        n = int(k.kv_get(key) or 0) + 1
    except (TypeError, ValueError):
        n = 1
    k.kv_set(key, str(n))
    return n


def _cascade(k, pid: int, out: dict) -> None:
    """节点 pid 刚闭环成功 → 它自己的父进度 +1 → 父够条件就再往上（递归到顶）。

    没有这一步时 sub 闭环只停在 sub，大目标的进度永远是 0、永不闭环。"""
    row = k.db.execute("SELECT parent FROM intent WHERE id=?", (pid,)).fetchone()
    gp = row["parent"] if row else None
    if not gp:
        return
    out["parent_progress"] = _bump(k, gp)
    _check_close(k, gp, out)


def _check_close(k, pid: int, out: dict) -> None:
    """所有子项闭环 且 至少 2 个微目标完成 → 本节点闭环。

    （单个微目标就闭环=目标太廉价；人类目标也要"做几件事"才算完）

    2026-12-07 P0①：kind='check' 也算可结算节点——promote 收编来的子项
    就是 'check'（见 promote），此前这里只认 goal/sub，于是它们永远不闭环、
    父目标 left 恒>0，大目标 #162686 挂 4 天 progress=5932 也不收尾。
    'check' 走与 'sub' 相同的路径（闭环 + 级联上传），区别只在统计口径。
    """
    grow = k.db.execute(
        "SELECT * FROM intent WHERE id=? AND done_at IS NULL "
        "AND cancelled_at IS NULL", (pid,)).fetchone()
    if not grow or grow["kind"] not in ("goal", "sub", "check"):
        return
    left = k.db.execute(
        "SELECT count(*) FROM intent WHERE parent=? AND done_at IS NULL "
        "AND cancelled_at IS NULL AND level>=1", (pid,)).fetchone()[0]
    try:
        prog = int(k.kv_get(f"goal.progress.{pid}") or 0)
    except (TypeError, ValueError):
        prog = 0
    if not (left == 0 and prog >= 2):
        return
    _close(k, pid, True)
    if grow["kind"] == "goal":
        try:
            cc = int(k.kv_get("goal.closed_count") or 0) + 1
        except (TypeError, ValueError):
            cc = 1
        k.kv_set("goal.closed_count", str(cc))
        out["goal_closed"] = pid
        try:
            from . import self_model
            self_model.update(k)     # 人格叙事：目标生命周期自然编织
        except Exception:
            pass
        return
    out.setdefault("subs_closed", []).append(pid)
    _cascade(k, pid, out)


# ────────────────────────── 五拍意识流（批 C） ──────────────────────────
def _night(k) -> bool:
    """夜相判据 = 他睡着了（body.asleep，全系统唯一判据）。

    2026-12-06 修：此前这里是「circadian<0.25 或 fatigue>=0.8」的独立判定，
    与 resident 的墙钟相位各判一套——白天判 day、这里判 night，且 body 从不
    rest（睡压单调顶到 1.0），结果意识流永久卡在 digest、一整天不生成目标。
    现在只认一个事实：睡着 = 只巩固，不生成新微目标；醒着就正常推栈。
    """
    try:
        from . import body
        return bool(body.asleep(k))
    except Exception:
        return False


def tick(k) -> dict:
    """一拍意识流：选举→分解→执行→结算→换岗。

    恒常性铁律：栈空时返回 stack_empty=True（测试断言用；静默空栈=bug）。
    （2026-11-29：autonomy.goal 总闸已转正删除——意识流就是他本身，
      线上该键本来恒为 1，没有"关掉他还是他"的合法状态。）
    """
    try:
        tn = int(k.kv_get("goal.tick_n") or 0) + 1
    except (TypeError, ValueError):
        tn = 1
    k.kv_set("goal.tick_n", str(tn))
    night = _night(k)
    # 停滞即放弃（2026-12-07 P0①）：先清掉做不动的僵尸目标，再选当前目标——
    # 否则 _current_goal 永远返回那条 4 天不闭环的老目标，generate_big 永不
    # 再立新目标（线上实测：今日新建大目标 0 条、level=0 未结 18 条）。
    try:
        _reap(k)
    except Exception as e:                                  # noqa: BLE001
        k._journal("goal_reap_error", "kv", None,
                   after={"err": f"{type(e).__name__}: {e}"[:120]})
    goal = _current_goal(k)
    micros = _micros(k)
    m = micros[0] if micros else None
    if m is None:
        if goal is None:
            gid = generate_big(k)
            if gid is None:
                # 活动菜单（2026-11-29 转正为无条件）：返回 empty 之前先看
                # 活动菜单——选中就换焦点并把可审计的选择落账；选不出就
                # 如实空栈。菜单出错不拖垮 tick，降级为如实空栈。
                try:
                    picked = _menu_pick(k)
                except Exception as e:                          # noqa: BLE001
                    k._journal("goal_menu_error", "kv", None,
                               after={"err": str(e)[:120]})
                    picked = None
                if picked:
                    k.kv_set("goal.stack_empty", "0")
                    return {"tick": "menu", "activity": picked["id"],
                            "score": picked["score"], "stack_empty": False}
                # 空栈即持续做当前事（2026-12-07 P0③b，用户拍板）：
                # 菜单阈值只决定"要不要换一件事"，不决定"有没有目标"。
                # 他手里本来就在做一件事（life.focus 是真实活动）时，继续
                # 做它本身就是目标，不该记成"无目标"。生产实测：boredom
                # 0.062 / tension 0.246 / fatigue 0.645 时全部候选
                # 0.16~0.22，永远低于 _MENU_THR=0.30 → 近 3h 67% 的拍被记
                # 成 empty，其实他一直在读书（life.focus=reading）。放空
                # （idle）仍是合法状态：真没什么可做时如实空栈。
                try:
                    from . import life as _life
                    _cur = _life.current(k)
                    _known = _cur in _life.ACTIVITIES
                except Exception:                          # noqa: BLE001
                    _cur, _known = "", False
                if _known:
                    k.kv_set("goal.stack_empty", "0")
                    return {"tick": "life", "activity": _cur,
                            "stack_empty": False}
                k.kv_set("goal.stack_empty", "1")
                k._journal("goal_tick", "kv", None, after={"stack_empty": True})
                return {"tick": "empty", "stack_empty": True}
            goal = {"id": gid, "kind": "goal", "level": 0}
        if goal["kind"] == "goal":
            decompose(k, goal["id"])          # ② 分解
        if night:                             # 夜相：只做巩固，不生成新微目标
            r = _act_digest(k, {})
            return {"tick": "night", "action": "digest", "result": r,
                    "stack_empty": False}
        subs = k.db.execute(
            "SELECT id FROM intent WHERE parent=? AND level=1 "
            "AND kind IN ('sub','check') "
            "AND done_at IS NULL AND cancelled_at IS NULL ORDER BY id",
            (goal["id"],)).fetchall()
        sub = next((s for s in subs if not is_suspended(k, s["id"])), None)
        m = pick_micro(k, parent=(sub[0] if sub else goal["id"]))  # ③ 候选生成
        if m is None:
            return {"tick": "no_micro", "stack_empty": False,
                    "goal": goal["id"]}
    k.kv_set("goal.stack_empty", "0")
    # P5 广播（2026-11-25）：选举出胜者就**全脑广播**——Baars/Dehaene 的
    # 胜者通吃不是"选完就完"，是让各区（语言/情绪/记忆）都能拿到同一个 id。
    # 广播内容只有 {id, what, kind, at}，各区自己决定怎么用；对账靠
    # journal goal_broadcast（每拍一条）与 initiative/salience 的引用。
    _ws_frame: dict = {}
    try:
        from . import workspace as _ws
        _ws_frame = _ws.current_frame(k)
    except Exception:
        _ws_frame = {}
    try:
        import json as _bj
        # 广播两个 id：id=本拍执行的微目标（可能当拍就结算），
        # root=仍在栈上的目标——各区引用的是 root（"在场"的可对账锚点）。
        _root = ""
        try:
            _cg = _current_goal(k)
            _root = str(_cg["id"]) if _cg else ""
        except Exception:
            _root = ""
        _b = {"id": str(m.get("id") or _root), "root": _root,
              "what": (m.get("what") or "")[:80],
              "kind": m.get("kind"),
              "ws_focus": str(_ws_frame.get("focus") or ""),
              "at": now()}
        k.kv_set("broadcast.last", _bj.dumps(_b, ensure_ascii=False))
        k._journal("goal_broadcast", "kv", None, after=_b)
    except Exception:
        pass
    # ④ 二阶目标质疑（Phase C2 的「质疑自己」那条腿）：每拍重审活跃目标三本账，
    # 该挂起就挂起、该放弃就写一条 disagree 教训。以前只定义没人调 → 永不发生。
    _q: list = []
    try:
        _q = question_active_goals(k)
        if _q:
            k._journal("goal_question", "kv", None, after={"items": _q[:4]})
    except Exception as e:                                 # noqa: BLE001
        k._journal("goal_question_error", "kv", None,
                   after={"err": f"{type(e).__name__}: {e}"[:120]})
    if _q and m is not None:
        _stopped = {
            int(q["goal_id"])
            for q in _q
            if isinstance(q, dict) and q.get("goal_id") is not None
            and q.get("verdict") in ("suspend", "abandon")
        }
        _check_ids = [x for x in (m.get("id"), m.get("parent"),
                                  (goal.get("id") if isinstance(goal, dict) else None))
                      if x is not None]
        _hit_stop = False
        for _cid in _check_ids:
            if int(_cid) not in _stopped:
                continue
            if is_suspended(k, _cid):
                _hit_stop = True
                break
            _crow = k.db.execute(
                "SELECT 1 FROM intent WHERE id=? "
                "AND (done_at IS NOT NULL OR cancelled_at IS NOT NULL)",
                (_cid,)).fetchone()
            if _crow is not None:
                _hit_stop = True
                break
        if _hit_stop:
            return {"tick": "suspended", "goal": m.get("id"), "stack_empty": False}
    r = step(k, m)                            # ③ 执行
    # ④ 结算：成功→完成；失败→按粘性重试或放弃
    if r.get("ok"):
        res = settle(k, m, True)
        return {"tick": "done", "action": r.get("action"), "result": r,
                "settle": res, "stack_empty": False}
    # 粘性 = f(tension)：张力高→多给重试（完成手头）；低→早点换岗（探索）
    key = f"goal.retry.{m['id']}"
    try:
        tries = int(k.kv_get(key) or 0) + 1
    except (TypeError, ValueError):
        tries = 1
    k.kv_set(key, str(tries))
    cap = 4 if _tension(k) >= 0.6 else 2
    if (_ws_frame.get("has_error")
            or float(((_ws_frame.get("somatic") or {}).get("fatigue")) or 0.0) > 0.75):
        cap = 2
    if tries >= cap:
        k.kv_set(f"goal.cool.{r.get('action')}", str(tn + 5))
        res = settle(k, m, False)
        return {"tick": "blocked", "action": r.get("action"), "result": r,
                "settle": res, "stack_empty": False}
    return {"tick": "retry", "action": r.get("action"), "result": r,
            "tries": tries, "cap": cap, "stack_empty": False}


def synthesize_gap_goals(k, *, limit: int = 3) -> list[dict]:
    """状态差自生目标（Phase C2 · Deci & Ryan / Oudeyer / BDI）。

    不从预设活动菜单硬抽，而是从四类真实内部状态差动态合成 `Thought(op='GOAL')`：
      1. 生理/内稳态偏离（高 fatigue → 恢复精力）
      2. 结构化好奇心问题（curiosity.top_question，跳过 noise 噪声电视）
      3. 未检验假设（reasoning.open_hypotheses，供实验验证）
      4. 最近发展区 ZPD（game_result 胜率 25%–75% 的能力边界世界）
    """
    from . import thought as _th
    out: list[dict] = []

    # 1. 生理内稳态偏离
    try:
        from . import body as _body
        fat = float((_body.state(k) or {}).get("fatigue") or 0.0)
        if fat >= 0.78:
            t_goal = _th.Thought(
                op="GOAL",
                args=("reduce_fatigue", "homeostasis", {"fatigue": round(fat, 3)}),
                marks=(("fatigue", round(fat, 3)),),
                basis=("body.state",),
                conf=0.9,
                at=now(),
            )
            out.append({"drive": "homeostasis", "priority": round(0.75 + 0.2 * fat, 3),
                        "thought": t_goal, "sexpr": _th.to_sexpr(t_goal),
                        "what": _th.compile_to_text(t_goal)})
    except Exception:                                      # noqa: BLE001
        pass

    # 2. 结构化好奇心问题（自动过滤噪声电视）
    try:
        from . import curiosity as _cur
        q = _cur.top_question(k)
        if q is not None and q.regime != "noise":
            t_goal = _th.Thought(
                op="GOAL",
                args=(f"investigate:{q.subject}", "curiosity",
                      {"qid": q.qid, "kind": q.kind, "lp": q.lp}),
                basis=q.basis or (q.qid,),
                conf=round(max(0.3, min(0.9, 0.55 + q.lp)), 3),
                at=now(),
            )
            out.append({"drive": "curiosity", "priority": round(0.65 + max(0.0, q.lp), 3),
                        "thought": t_goal, "sexpr": _th.to_sexpr(t_goal),
                        "what": _th.compile_to_text(t_goal), "qid": q.qid})
    except Exception:                                      # noqa: BLE001
        pass

    # 3. 未检验假设（Phase C3 推理环接入口）
    try:
        from . import reasoning as _rsn
        hyps = _rsn.open_hypotheses(k, limit=2)
        for h in hyps:
            t_goal = _th.Thought(
                op="GOAL",
                args=(f"test_hypothesis:{h.hid}", "epistemic_test",
                      {"hid": h.hid, "world": h.world, "action": h.action}),
                basis=h.basis or (h.hid,),
                conf=round(float(h.conf), 3),
                at=now(),
            )
            out.append({"drive": "hypothesis", "priority": 0.72,
                        "thought": t_goal, "sexpr": _th.to_sexpr(t_goal),
                        "what": _th.compile_to_text(t_goal), "hid": h.hid})
    except Exception:                                      # noqa: BLE001
        pass

    # 4. 最近发展区 ZPD（胜率落在 25%–75% 的能力边界）
    try:
        rows = k.db.execute(
            "SELECT after FROM journal WHERE op='game_result' "
            "ORDER BY id DESC LIMIT 120").fetchall()
        tally: dict[str, list[int]] = {}
        for r in rows:
            try:
                d = json.loads(r["after"] or "{}")
            except Exception:
                continue
            w = str(d.get("world") or d.get("game") or "")
            if not w or d.get("won") is None:
                continue
            st = tally.setdefault(w, [0, 0])
            st[0] += 1 if bool(d.get("won")) else 0
            st[1] += 1
        for w, (wins, total) in tally.items():
            if total >= 4:
                rate = wins / total
                if 0.25 <= rate <= 0.75:
                    # 越接近 50% 胜率，ZPD 挑战度越高
                    zpd = 1.0 - abs(rate - 0.5) * 2.0
                    t_goal = _th.Thought(
                        op="GOAL",
                        args=(f"master_zpd:{w}", "competence_zpd",
                              {"world": w, "win_rate": round(rate, 3), "n": total}),
                        basis=(f"game_result:{w}",),
                        conf=round(0.5 + 0.3 * zpd, 3),
                        at=now(),
                    )
                    out.append({"drive": "zpd", "priority": round(0.55 + 0.25 * zpd, 3),
                                "thought": t_goal, "sexpr": _th.to_sexpr(t_goal),
                                "what": _th.compile_to_text(t_goal), "world": w})
    except Exception:                                      # noqa: BLE001
        pass

    out.sort(key=lambda x: -float(x.get("priority") or 0.0))
    return out[:max(1, int(limit))]


def review_cancelled(k, *, hours: int = 24, min_fails: int = 3,
                     limit: int = 3) -> list[dict]:
    """夜班事后重审：同一天里同一件事反复失败 → 一条 QUESTION + 一条教训。

    为什么是聚合而不是逐条：这个脑的目标寿命只有 2 步（实测 goal 54k 条全关闭、
    micro 全在拍内 cancelled），逐条"质疑"会把日常换岗写成自我怀疑（实测取消
    14 次/3 分钟）。按"同一件事失败 N 次"聚合，一夜最多三条，才是反思而不是噪声。
    """
    from . import curiosity as _cur
    from . import thought as _th

    out: list[dict] = []
    try:
        rows = k.db.execute(
            "SELECT substr(what,1,24) w, count(*) n FROM intent "
            "WHERE cancelled_at >= datetime('now', ?) "
            "AND kind IN ('micro','sub','goal') "
            "GROUP BY w HAVING count(*) >= ? ORDER BY count(*) DESC LIMIT ?",
            (f"-{max(1, int(hours))} hours", max(2, int(min_fails)),
             max(1, int(limit)))).fetchall()
    except Exception as e:                                  # noqa: BLE001
        return [{"error": f"{type(e).__name__}: {e}"[:100]}]
    scope = str(k.kv_get("world.id") or "")
    lp = (_cur.learning_progress(k, f"world:{scope}") if scope
          else {"lp": 0.0, "regime": "uncertain", "n": 0})
    for r in rows:
        what = str(r["w"] or "")
        fails = int(r["n"])
        try:
            tq = _th.Thought(
                op="QUESTION", args=("why_repeat_fail", what,
                                     {"fails": fails, "lp": lp.get("lp"),
                                      "regime": lp.get("regime")}),
                basis=("intent:cancelled",), conf=0.6, at=now(),
            )
            _th.push_stream(k, tq)
            k._journal("goal_questioned", "kv", None,
                       after={"verdict": "note", "stage": "night_review",
                              "what": what, "fails": fails,
                              "lp": lp.get("lp"), "regime": lp.get("regime"),
                              "sexpr": _th.to_sexpr(tq)[:120]})
        except Exception as e:                              # noqa: BLE001
            k._journal("goal_question_error", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:120]})
            continue
        # 反思必须改变行为：光记一条 QUESTION，明天照样失败 28 次（生产实测）。
        # 同一"行为族"（what 前 12 字）一天失败 >=5 次 → 冷却 24h，候选池不再选它。
        if fails >= 5:
            try:
                k.kv_set(f"goal.cool.{sha16(what[:12])}",
                         now())
                k._journal("goal_cooled", "kv", None,
                           after={"family": what[:12], "fails": fails})
            except Exception:                              # noqa: BLE001
                pass
        out.append({"what": what, "fails": fails,
                    "why": f"一天内失败 {fails} 次且学习进步率 {lp.get('lp')}"})
    return out


def question_active_goals(k, *, min_effort: int = 3) -> list[dict]:
    """二阶目标质疑（Phase C2 · Bratman BDI 承诺重审）。

    对所有未闭环活跃目标检查三本账：
      - effort：投入步数（goal.progress.{id}）；门槛 3 是按生产目标寿命定的
        （实测目标 2 步就换，旧门槛 5/6 等于永不质疑）
      - lp：目标域的学习进步率（curiosity.learning_progress）
      - conflict：与更高优先级账本冲突（如高疲劳却在追非恢复目标）

    当出现「高投入 + 零进步/噪声」或「高冲突」时，生成 `Thought(op='QUESTION')`：
      - 冲突型 → 决策 `suspend`（暂挂，待资源恢复）
      - 高投入零进步 → 决策 `abandon`（正式放弃并写一条 `judge(disagree)` 教训，以后记得为什么放弃）
    """
    from . import curiosity as _cur
    from . import thought as _th

    decisions: list[dict] = []
    try:
        from . import body as _body
        fat = float((_body.state(k) or {}).get("fatigue") or 0.0)
    except Exception:                                      # noqa: BLE001
        fat = 0.0

    # micro 也要看：生产的执行单位是 micro（实测 115k 条 / 132 条活跃），
    # 而 goal 每拍内出生又关闭（54k 条 / 0 条活跃）——只扫 goal/sub 等于扫空表。
    rows = k.db.execute(
        "SELECT id, level, kind, what FROM intent "
        "WHERE done_at IS NULL AND cancelled_at IS NULL "
        "AND kind IN ('goal','sub','micro') "
        "ORDER BY level ASC, id ASC").fetchall()
    for r in rows:
        gid = int(r["id"])
        if is_suspended(k, gid):
            continue
        gbody = str(r["what"] or "")
        try:
            effort = int(k.kv_get(f"goal.progress.{gid}") or 0)
        except (TypeError, ValueError):
            effort = 0
        lp_info = _cur.learning_progress(k, f"goal:{gid}")
        if int(lp_info.get("n") or 0) == 0:
            # 目标自己没攒够样本时，用当前世界的进步率（同一条腿走路）。
            # 不这么做，`goal:{gid}` 永远 n=0 → regime=uncertain → 永不质疑。
            _w = str(k.kv_get("world.id") or "")
            if _w:
                lp_info = _cur.learning_progress(k, f"world:{_w}")
        reason = ""
        verdict = ""
        try:
            tries = int(k.kv_get(f"goal.retry.{gid}") or 0)
        except (TypeError, ValueError):
            tries = 0
        if fat >= 0.85 and "疲劳" not in gbody and "休息" not in gbody and "fatigue" not in gbody:
            reason = "body_conflict_high_fatigue"
            verdict = "suspend"
        elif (effort >= int(min_effort)
              and int(lp_info.get("n") or 0) >= 6      # 至少一个 LP 窗口才有资格判"没进步"
              and lp_info["regime"] in ("noise", "boring")
              and lp_info["lp"] <= 0.01
              and str(r["kind"]) != "micro"):    # micro 便宜，重试即可，不升级为"放弃"
            reason = f"high_effort_no_progress(effort={effort},lp={lp_info['lp']})"
            verdict = "abandon"
        elif (tries >= 2 and effort >= 2
              and int(lp_info.get("n") or 0) >= 6
              and lp_info["regime"] in ("noise", "boring")):
            # 反复失败且没学到东西：先**只记录**（note），不改目标生命周期。
            # 真"暂挂"需要 pick 侧尊重挂起键，那是另一个改动；这里不假装已经挂起。
            reason = f"repeat_fail_no_progress(tries={tries},effort={effort},lp={lp_info['lp']})"
            verdict = "note"
        if not verdict:
            continue

        tq = _th.Thought(
            op="QUESTION",
            args=("reconsider_goal", f"goal:{gid}",
                  {"goal_id": gid, "effort": effort, "lp": lp_info["lp"],
                   "reason": reason, "verdict": verdict}),
            basis=(f"intent:{gid}",),
            conf=0.8,
            at=now(),
        )
        _th.push_stream(k, tq)
        lesson_rid = None
        if verdict == "suspend":
            try:
                k.kv_set(f"goal.suspend.{gid}",
                         json.dumps({"at": now(), "reason": reason}, ensure_ascii=False))
            except Exception:                              # noqa: BLE001
                pass
        if verdict == "abandon":
            _close(k, gid, False)
            try:
                lesson_rid = k.encode(
                    f"放弃目标「{gbody[:40]}」：投入 {effort} 步但学习进步率为 {lp_info['lp']}",
                    gate=False, source="reflection",
                )
                k.add_judge(lesson_rid, "disagree", f"目标重审放弃：{reason}")
            except Exception:                              # noqa: BLE001
                lesson_rid = None
        try:
            k._journal("goal_questioned", "intent", gid,
                       after={"verdict": verdict, "reason": reason,
                              "sexpr": _th.to_sexpr(tq)[:120],
                              "lesson_rid": lesson_rid})
        except Exception:                                  # noqa: BLE001
            pass
        decisions.append({
            "goal_id": gid, "verdict": verdict, "reason": reason,
            "sexpr": _th.to_sexpr(tq), "lesson_rid": lesson_rid,
        })
    return decisions


def stats(k) -> dict:
    """验收/观测用：栈状态一眼看清。"""
    rows = _active(k)
    return {"active": len(rows),
            "goals": sum(1 for r in rows if r["kind"] == "goal"),
            "subs": sum(1 for r in rows if r["kind"] == "sub"),
            "micros": sum(1 for r in rows if r["level"] == 2),
            "rehearse": sum(1 for r in rows if r["kind"] == "rehearse"),
            "stack_empty": str(k.kv_get("goal.stack_empty") or "0") == "1",
            "actions": {r["level"]: 0 for r in rows}}
