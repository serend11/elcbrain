"""生活层（2026-11-27，D2/D6/D7）—— 一个世界，多活动。

他只有一条命、一条时间线、一本生活账：
  · 活动（交易/游戏/读书/聊天）共用时钟、身体、情绪、身份；
  · 各自的领域状态与记分独立；**游戏死亡不是他的死亡**；
  · 唤醒是事件驱动的：下一次醒 = min(各活动 next_due, life_idle_max)。

（2026-11-29：life.on / life.pace 两开关已转正删除——线上均=1，
  生活层无条件生效，节奏由活动节拍定速。）
（2026-12-01：生活层去交易中心化——交易只是**可选世界**之一，不是默认生计、
  不是唯一租金来源；「靠什么活」由 discovery 从资源流推断，生活层不写死。）
"""
from __future__ import annotations

import json

from .util import _dt, now

# 活动的类别与节奏（kind 决定它算工作/娱乐/学习/社交）
# 2026-12-01：交易不再写死成 livelihood——它只是众多可选工作之一（optional）。
ACTIVITIES = {
    # doing：换活动时他嘴上说的那个动作（不写死在 voice 里）；
    # aliases：这件活动的俗称，也是它自己的声明，不是心智层的场景词表。
    "trading": {"kind": "work", "optional": True, "label": "交易",
                "doing": "做交易", "aliases": ("复盘", "买卖", "下单"),
                "cost": 0.05, "idle": 60},
    "reading": {"kind": "learning", "label": "读书",
                "aliases": ("读完", "看完", "看书", "翻书"),
                "source_op": "book_ingest", "cost": 0.10, "idle": 300},
    "stage_world": {"kind": "recreation", "label": "闯关世界",
                    "doing": "打游戏", "aliases": ("游戏",),
                    "cost": 0.12, "idle": 0},
    # 2026-11-29：Minecraft——他第一次拥有"真实身体"（mineflayer 玩家）。
    # 没注册进这里之前，菜单选举根本看不见它，栈空时会把他切回旧活动
    # （2026-11-29 服务器实测：切到 minecraft 后下一次 menu_pick 又选回
    # dungeon，"这一拍他在想"永远显示旧世界的动作）。
    # 2026-11-30 P0：条目曾被误删，导致 MC 从生活菜单消失；现在恢复。
    "minecraft": {"kind": "recreation", "label": "方块世界",
                  "aliases": ("我的世界", "minecraft"),
                  "cost": 0.15, "idle": 0},
    # 2026-12-06：上网——"生活在互联网"的落地。此前 web_browse 已具备
    # 搜/读/带出处 claim 的全套能力，但**没有任何调用者**（生产 web_claim 0 行）。
    # 这里把它接成一件真实的生活活动：有想弄明白的事就去查一次。
    # 不新增开关：闸是每日预算（web.browse.daily，默认 8），一次浏览=一次经历。
    # kind=learning → 复用 _menu_score 的 info_gain 轴（焦虑时更想去查明白），
    # 冷启动 0.5 中性、低分压不过娱乐世界。
    "web": {"kind": "learning", "label": "上网", "cost": 0.08, "idle": 240,
            # 2026-12-11：活动自己声明俗称——用户问「你会用浏览器吗」时，
            # voice 靠这份声明认出问的是「上网」，不再答「记忆里没有这件事」。
            # 这是活动自己的别名，不是心智层的场景词表。
            "aliases": ("浏览", "网页", "查资料", "网站", "搜索", "查一下")},
    # 2026-11-30：网格/记忆类四新游戏（训练 AI 决策，零 LLM）
    # 2026-11-30：文本/博弈类五新游戏（决策训练：叙事/时序记忆/二十问/博弈/竞价）
    # 2026-11-30：逻辑推理四件套（games-logic）
    # 17 个游戏统一归在 stage_world 下；逐游戏的局数与分数由 scoreboard 聚合。
}

DEFAULT_IDLE_MAX = 60      # 最长空闲（秒）：没事件也醒一次巡检
DEFAULT_RATE_CAP = 10      # 动作限速（次/秒）：2 核的保护线
DEFAULT_GAME_MIN = 0       # 游戏内最小步间隔（秒）：默认 0 —— 节奏由他的判断定
DWELL_MIN = 300            # 最短驻留（秒）：坐下做一件事，至少做这么久再谈换

IDLE_ACTIVITY = "idle"         # 放空：合法的默认状态，不是活动、不写世界
# 2026-12-01：无记录时默认放空，**不再默认交易**——交易只是可选世界之一。
DEFAULT_ACTIVITY = IDLE_ACTIVITY
ECONOMY_SWITCH = "life.economy.on"   # 生活经济总闸（默认 1，保留旧行为）
RENT_SOURCES = "life.rent.sources"   # 扣租资源清单（逗号分隔，默认 wallet）


def default_activity(k) -> str:
    """默认活动（`life.default_activity`；缺省=**放空 idle**）。

    交易只是可选世界：没记录时回落到哪个活动由人配置——可设 reading，
    也可设 idle（放空）。**空/非法值一律回落 idle**，不再回落到 trading。
    """
    raw = str(k.kv_get("life.default_activity") or "").strip()
    if raw == IDLE_ACTIVITY or raw in ACTIVITIES:
        return raw
    return DEFAULT_ACTIVITY


def economy_on(k) -> bool:
    """生活经济总闸（`life.economy.on`，默认 1）。

    =0 时不扣租、不把交易账单当默认义务——经济只是世界的一条可选线。
    """
    raw = k.kv_get(ECONOMY_SWITCH)
    if raw is None or str(raw).strip() == "":
        return True
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


def rent_sources(k) -> list[str]:
    """扣租资源清单（`life.rent.sources`，默认 ["wallet"]）。

    逗号分隔；"none" 表示不扣。钱包只是资源之一，不是唯一租金来源。
    """
    raw = str(k.kv_get(RENT_SOURCES) or "").strip()
    if not raw:
        return ["wallet"]
    return [s.strip() for s in raw.replace("，", ",").split(",") if s.strip()]


def idle_max(k) -> int:
    try:
        return max(5, int(k.kv_get("life.idle_max") or DEFAULT_IDLE_MAX))
    except (TypeError, ValueError):
        return DEFAULT_IDLE_MAX


def rate_cap(k) -> int:
    try:
        return max(1, int(k.kv_get("life.rate_cap") or DEFAULT_RATE_CAP))
    except (TypeError, ValueError):
        return DEFAULT_RATE_CAP


FOCUS_KEY = "life.focus"
FOCUS_SINCE_KEY = "life.focus_since"    # 这一件事是什么时候开始做的（驻留判据）


def _known_world(activity: str) -> bool:
    try:
        from .worlds import REGISTRY
        return activity in REGISTRY
    except Exception:
        return False


def activity_label(k, activity: str) -> str:
    """活动/世界 id → 人话标签。

    优先 ACTIVITIES 的 label；逐游戏条目收敛到 stage_world 后，
    旧游戏 id（gomoku 等）从世界模块的首行标题取名字（如"五子棋"），
    不引入一张硬编码的游戏名表。
    """
    spec = ACTIVITIES.get(activity)
    if spec:
        return str(spec.get("label") or activity)
    try:
        from .worlds import REGISTRY
        from . import world as _w
        if activity in REGISTRY:
            mod = _w.load(activity)
            first = (mod.__doc__ or "").strip().splitlines()[0]
            name = first.split("（", 1)[0].split("(", 1)[0].strip()
            if 1 <= len(name) <= 12:
                return name
    except Exception:
        pass
    return str(activity)


def _trading_dead(k) -> bool:
    """交易是否已死（物理层判定：权益归零且无持仓）。拿不到 → 当没死。"""
    try:
        from . import trading as _t
        return bool(_t.dead(k))
    except Exception:
        return False


def viable(k, activity: str) -> bool:
    """这件事**现在能不能做**——物理事实，不是偏好、不是开关。

    交易：账户归零且无持仓 = 做不了（与 current() 的迁移判据同源）。
    2026-12-06 修：此前 pick_micro 会把已死的交易当候选，选中→set_focus→
    current() 又把它迁走→下一拍再选回来，线上每 31 秒一轮
    「去交易（activity）」+ 一条 life_focus_migrate。
    """
    if activity == "trading":
        return not _trading_dead(k)
    return activity in ACTIVITIES


def _has_game_progress(k) -> bool:
    """有没有闯关/游戏进度记录（决定交易死后迁去 stage_world 还是 idle）。

    只看"真的动过"的证据：stages.<gid> 有尝试/胜场，或 game.score.* > 0。
    全新库里没有任何这类记录——那就不假装他有游戏可玩。
    """
    try:
        rows = k.db.execute(
            "SELECT k, v FROM kv WHERE k LIKE 'stages.%' OR k LIKE 'game.score.%'"
        ).fetchall()
    except Exception:
        return False
    for r in rows:
        key = r["k"] if isinstance(r, dict) or hasattr(r, "keys") else r[0]
        raw = r["v"] if isinstance(r, dict) or hasattr(r, "keys") else r[1]
        s = str(key)
        if s.startswith("game.score."):
            try:
                if float(raw or 0) > 0:
                    return True
            except (TypeError, ValueError):
                continue
            continue
        try:
            d = json.loads(raw or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        try:
            if (int(d.get("attempts") or 0) > 0
                    or int(d.get("wins") or 0) > 0
                    or int(d.get("stage") or 1) > 1):
                return True
        except (TypeError, ValueError):
            continue
    return False


def current(k) -> str:
    """当前焦点活动（life.focus；旧库回落到 world.id）。

    2026-11-30 P0：活动与世界是两层。stage_world/reading 只是活动，
    world.id 仍必须是真实世界（trading/minecraft/...）——否则概念/图式/
    自传会按活动分裂成多个世界。旧库若 world.id 还是已删除的活动，
    这里幂等归一为 stage_world 并把 world.id 收回 trading。

    2026-12-01：无任何记录时的回落不再写死 trading——读
    `life.default_activity`（缺省 idle，可设 reading/idle/stage_world）。
    若焦点还是 trading 但交易已死，就地迁到 stage_world（有游戏进度）
    或 idle（什么都没有）——不再把他按在死交易上撞门。
    """
    # 驻留起点（2026-12-07）：旧库没有这条记录时补一次——缺了它
    # commit_left() 无从计算，他就永远"刚开始做这件事"，也就永远不会换。
    if not k.kv_get(FOCUS_SINCE_KEY):
        try:
            k.kv_set(FOCUS_SINCE_KEY, now())
        except Exception:
            pass
    raw = str(k.kv_get(FOCUS_KEY) or "").strip()
    if raw in ACTIVITIES or raw == IDLE_ACTIVITY:
        if raw == "trading" and _trading_dead(k):
            target = "stage_world" if _has_game_progress(k) else IDLE_ACTIVITY
            try:
                k.kv_set(FOCUS_KEY, target)
                k.kv_set(FOCUS_SINCE_KEY, now())   # 换了件事：驻留从头算
                k._journal("life_focus_migrate", "kv", "life.focus",
                           before={"activity": raw},
                           after={"activity": target, "why": "trading_dead"})
            except Exception as e:                          # noqa: BLE001
                # 迁移账不能静默丢：写一条错误账；再写不进去就如实抛出
                k._journal("life_focus_migrate_error", "kv", "life.focus",
                           after={"target": target,
                                  "err": f"{type(e).__name__}: {e}"[:120]})
                raise
            return target
        return raw
    wid = str(k.kv_get("world.id") or "").strip()
    if wid in ACTIVITIES:
        try:
            k.kv_set(FOCUS_KEY, wid)
            if not _known_world(wid):
                k.kv_set("world.id", "trading")
            k._journal("life_focus_migrate", "kv", "world.id",
                       before={"activity": wid},
                       after={"activity": wid, "world.id":
                              "trading" if not _known_world(wid) else wid})
        except Exception:
            pass
        return wid
    if wid:
        try:
            k.kv_set(FOCUS_KEY, "stage_world")
            k.kv_set("world.id", "trading")
            k._journal("life_focus_migrate", "kv", "world.id",
                       before={"activity": wid},
                       after={"activity": "stage_world",
                              "why": "not_in_ACTIVITIES"})
        except Exception:
            pass
        return "stage_world"
    return default_activity(k)


def set_focus(k, activity: str) -> dict:
    """切换焦点活动——不是搬家，是同一天里换了件事做。

    活动与世界分开存：life.focus=活动；world.id=承载它的真实世界。
    stage_world/reading 共用 trading 的世界接口；minecraft 自己就是世界。
    """
    activity = str(activity or "").strip()
    if activity not in ACTIVITIES:
        return {"ok": False, "why": f"不认识的活动 {activity}",
                "activities": sorted(ACTIVITIES)}
    world_id = activity if _known_world(activity) else "trading"
    prev = str(k.kv_get(FOCUS_KEY) or "").strip()
    k.kv_set(FOCUS_KEY, activity)
    k.kv_set("world.id", world_id)
    # 驻留起点只在**真的换了一件事**时重置；同一活动重复 set 不能续命，
    # 否则一直"刚坐下"，永远不会腻、也不会换。
    if activity != prev:
        k.kv_set(FOCUS_SINCE_KEY, now())
    k._journal("life_focus", "kv", None,
               after={"activity": activity, "world": world_id,
                      "kind": ACTIVITIES[activity]["kind"]})
    return {"ok": True, "activity": activity, "world": world_id,
            "kind": ACTIVITIES[activity]["kind"]}


def wallet(k) -> float:
    """生活账：USDT 余额——**只是资源之一**，不是生计本身。

    这本账属于生活（可交租），不属于游戏；"靠什么活"由 discovery
    从资源流推断，不因为余额在交易账本里就认定他在交易谋生。
    """
    try:
        from . import trading as _t
        return float(_t._account(k)["balance"])
    except Exception:
        return 0.0


def resources(k) -> dict:
    """生活层资源视图：钱包只是其中之一。

    wallet=可交租的钱（来源由资源流决定）；score=游戏记分（不是钱）；
    unit=记账单位名。调用方拿资源时走这里，别默认"资源=余额"。
    """
    return {"wallet": round(wallet(k), 2), "score": score(k),
            "unit": str(k.kv_get("life.debt_unit") or "")}


def score(k, game: str = "dungeon") -> int:
    """游戏记分：金币/胜局（不是钱，不进钱包，不能交房租）。"""
    key = f"game.score.{game}"
    v = k.kv_get(key)
    if v not in (None, ""):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return 0
    if game == "dungeon":
        try:
            st = json.loads(k.kv_get("dungeon.state") or "null") or {}
            return int(st.get("gold") or 0)
        except Exception:
            return 0
    return 0


def next_due(k, activity: str | None = None) -> int:
    """下一次该醒的间隔（秒）——世界先说话，他的判断再定具体快慢。"""
    a = ACTIVITIES.get(activity or current(k)) or {}
    return int(a.get("idle") or 0)


def commit_left(k, activity: str | None = None) -> int:
    """这件事的承诺期还剩多少秒（0=可以换）。

    这是**承诺/习惯化**，不是时间新鲜度偏好：它只看「我已经连续做这件事
    多久」，不给别的活动加分，也不进 _menu_score 的 basis——别人能不能
    胜出仍由价值记忆与当下状态决定。它只回答一个问题：现在是不是"正做到
    一半"。人在读一本书的这半小时里不会每分钟重新选一次要做的事。

    线上实测（2026-12-05/06）：没有这一层时 `life_focus` 日增 1133~1861
    条，严格 61 秒在 web/reading 之间来回翻——因为选择端每拍都跳过当前
    活动，另一个活动必然成为唯一候选而胜出。

    时长口径（2026-12-07 二次修）：`idle` 是**巡检间隔**，不是驻留时长。
    第一版直接拿 idle 当承诺期，结果 `idle=0` 的闯关/游戏没有承诺期——
    上线实测 31 秒就从 stage_world 跳回 reading，翻转只是换了一对活动。
    所以：有自然节拍的（idle>0）用 idle；没有的（游戏）用 DWELL_MIN，
    否则他连一局都下不完就"想起来该读书了"。
    """
    act = activity or current(k)
    spec = ACTIVITIES.get(act) or {}
    if not spec:
        # 放空（idle）不是一件事：没有"做到一半"可言，随时可以开始做点什么。
        return 0
    try:
        span = int(spec.get("idle") or 0)
    except (TypeError, ValueError):
        span = 0
    if span <= 0:
        span = DWELL_MIN
    since = _dt(k.kv_get(FOCUS_SINCE_KEY))
    if since is None:
        return 0
    from datetime import datetime, timezone
    elapsed = (datetime.now(timezone.utc) - since).total_seconds()
    return max(0, int(span - elapsed))


def deliberation_delay(k, activity: str | None = None) -> float:
    """判断定速（§4.11）：选项越接近，他越慢。

    读遗迹最近一次打分的分差：分差小 = 犹豫 = 慢；分差大 = 反射 = 快。
    这不是演的——延迟是选择分布的读数。
    """
    a = activity or current(k)
    if a != "dungeon":
        return float(next_due(k, a) or idle_max(k))
    try:
        d = json.loads(k.kv_get("dungeon.last_choice") or "{}")
        vals = [float(v) for _i, v in (d.get("options") or [])[:4]]
        if len(vals) < 2:
            return 2.0
        spread = max(vals) - min(vals)
        # 分差 0 → 8s（权衡/犹豫）；分差 ≥0.12 → 0.4s（反射）
        return round(max(0.4, min(8.0, 0.4 + 8.0 * (1 - min(1.0, spread / 0.12)))), 2)
    except Exception:
        return 2.0


def topics(k) -> dict:
    """生活层话题（G1）：当前世界的话题 + 各活动的类别标签。

    心智层不再把"游戏/书/钱"写死；这些词从活动注册表来。
    """
    out: dict = {}
    try:
        from . import world
        out = dict(world.topics(k) or {})
    except Exception:
        out = {}
    out.setdefault("activities", {})["labels"] = [
        {"id": aid, "label": spec["label"], "kind": spec["kind"]}
        for aid, spec in ACTIVITIES.items()]
    return out


def attention(k) -> list[dict]:
    """注意力分配（G1）：紧迫度 / 目标相关 / 情绪权重 / 好奇。

    只给排序与理由，不自动切换——切换仍要过他的选择（避免"系统替他决定"）。
    """
    cur = current(k)
    m = k.mood()
    v = abs(float(m.get("valence") or 0.0))
    a = float(m.get("arousal") or 0.0)
    # 理念对齐（2026-12-18）：移除硬编码 recreation=0.35/other=0.15，
    # 改由真实学习进步率 LP（curiosity.learning_progress）与探索欲 want 派生。
    _want = max(0.0, min(1.0, float(m.get("want") or 0.0)))
    try:
        from . import curiosity as _cur
    except Exception:                                      # noqa: BLE001
        _cur = None
    rows = []
    for aid, spec in ACTIVITIES.items():
        urgency = 1.0 if aid == cur else 0.35
        goal = 0.25
        affect = min(1.0, 0.10 + 0.35 * v + 0.15 * a)
        lp_f = 1.0
        if _cur is not None:
            try:
                lp_f = float(_cur.learning_progress(k, f"life:{aid}").get("lp_factor") or 1.0)
            except Exception:                              # noqa: BLE001
                lp_f = 1.0
        curiosity = round(max(0.05, min(0.60, 0.20 * lp_f + 0.15 * _want)), 3)
        score = round(0.40 * urgency + 0.20 * goal + 0.20 * affect
                      + 0.20 * curiosity, 3)
        rows.append({"id": aid, "kind": spec["kind"], "score": score,
                     "why": {"urgency": urgency, "goal": goal,
                             "affect": round(affect, 3),
                             "curiosity": curiosity}})
    rows.sort(key=lambda r: -r["score"])
    return rows


def pick_focus(k) -> dict:
    rows = attention(k)
    return rows[0] if rows else {}


def journal_stats(k) -> dict:
    """账本增长观测（2026-11-27）。

    他的节奏由判断定，学会之后会跑到 0.4 秒/步。工程上必须能看见代价：
    库一天长多少行、多少字节。增长可见才能决定要不要做夜间归档，
    而不是反过来用定时器限制他。
    """
    from datetime import datetime, timedelta, timezone
    out = {"rows": 0, "rows_24h": 0, "db_mb": 0.0, "per_hour": 0.0}
    try:
        out["rows"] = int(k.db.execute(
            "SELECT count(*) FROM journal").fetchone()[0])
    except Exception:
        pass
    try:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)
                  ).isoformat(timespec="seconds")
        out["rows_24h"] = int(k.db.execute(
            "SELECT count(*) FROM journal WHERE at >= ?", (cutoff,)).fetchone()[0])
        days = 1.0
        rows = int(k.db.execute(
            "SELECT count(*) FROM journal").fetchone()[0])
        first = k.db.execute("SELECT min(at) FROM journal").fetchone()[0]
        if first:
            t0 = datetime.fromisoformat(str(first).replace("Z", "+00:00"))
            days = max(1 / 24, (datetime.now(timezone.utc) - t0).total_seconds() / 86400)
        out["per_day"] = round(rows / days, 1)
    except Exception:
        pass
    try:
        p = getattr(k, "path", None)
        if p and p != ":memory:":
            import os
            total = 0
            for suffix in ("", "-wal", "-shm"):
                fp = p + suffix
                if os.path.exists(fp):
                    total += os.path.getsize(fp)
            out["db_mb"] = round(total / (1024 * 1024), 2)
    except Exception:
        pass
    return out


def _all_game_scores(k) -> dict:
    """全部逐游戏分数的聚合（stage_world 记分板用）。

    游戏写 game.score.<gid>；旧记分板只读 game.score.stage_world，
    所以 17 个游戏全被漏掉（P0-6）。这里不改游戏侧写入口径，只在读侧聚合。
    """
    out: dict = {}
    try:
        rows = k.db.execute(
            "SELECT k, v FROM kv WHERE k LIKE 'game.score.%'").fetchall()
    except Exception:
        return out
    for r in rows:
        key = r["k"] if isinstance(r, dict) or hasattr(r, "keys") else r[0]
        raw = r["v"] if isinstance(r, dict) or hasattr(r, "keys") else r[1]
        s = str(key)
        if not s.startswith("game.score."):
            continue
        gid = s[len("game.score."):]
        if not gid or gid == "stage_world":
            continue
        try:
            out[gid] = int(float(raw))
        except (TypeError, ValueError):
            continue
    return out


def scoreboard(k) -> dict:
    """记分板（G4）：游戏分与钱包分开列，永不混算。

    2026-11-30 P0：stage_world 是娱乐活动的聚合入口，分数/局数从
    17 个游戏各自的 game.score.<gid> 与 stages.<gid>/<gid>.state 汇总。
    """
    games = {}
    for aid, spec in ACTIVITIES.items():
        if spec["kind"] != "recreation":
            continue
        if aid == "stage_world":
            all_sc = _all_game_scores(k)
            games[aid] = {"label": spec["label"],
                          "score": sum(all_sc.values()),
                          "runs": _runs(k, aid),
                          "breakdown": all_sc}
        else:
            games[aid] = {"label": spec["label"], "score": score(k, aid),
                          "runs": _runs(k, aid)}
    return {"wallet": round(wallet(k), 2), "games": games,
            "unit": str(k.kv_get("life.debt_unit") or "")}


def _runs(k, game: str) -> int:
    """各游戏已完成局数（记分板用）。

    优先级：stages.<gid>.attempts（游戏结算时写）→ <gid>.state.runs
    （旧游戏自带计数）→ 0。stage_world 是全部逐游戏的总和。
    """
    if game == "stage_world":
        total = 0
        try:
            from .worlds import REGISTRY
            gids = [g for g in REGISTRY if g not in ("trading", "farm", "openra")]
        except Exception:
            gids = []
        # 注册表拿不到时，退化为 kv 里出现过的 stages.* / *.state
        if not gids:
            try:
                gids = [str(r["k"])[len("stages."):] for r in k.db.execute(
                    "SELECT k FROM kv WHERE k LIKE 'stages.%'").fetchall()]
            except Exception:
                gids = []
        for gid in gids:
            if gid in ("", "games"):
                continue
            total += _runs(k, gid)
        return total
    # 单游戏：先看 stages 的 attempts
    try:
        st = json.loads(k.kv_get(f"stages.{game}") or "null") or {}
        n = int(st.get("attempts") or 0)
        if n:
            return n
    except (TypeError, ValueError):
        pass
    key = {"dungeon": "dungeon.state", "gomoku": "gomoku.state",
           "wordchain": "wordchain.state"}.get(game, f"{game}.state")
    try:
        st = json.loads(k.kv_get(key) or "null") or {}
        return int(st.get("runs") or 0)
    except (TypeError, ValueError):
        return 0


def did_count(k, activity: str) -> int | None:
    """这件活动他**真做过**多少次（账本口径，不猜）。

    证据只从活动/世界**自己声明**的地方来，按可信度排：
      ① `source_op`（journal 里的记账动作）——活动自己声明，或承载它的世界声明；
      ② 已完成局数（`_runs`）——世界进度 / 闯关总账；
      ③ 经历条数（experience.activity）——他在这个活动名下真留下的经历。
    **没有任何证据通道** → None（调用方别拿「0 次」冒充「不会」——
    那会把读过书说成没读过）。
    """
    from . import world as _w
    spec = ACTIVITIES.get(activity) or {}
    try:
        from .worlds import REGISTRY
    except Exception:
        REGISTRY = {}
    in_reg = activity in REGISTRY
    # ① 账本口径：不依赖它是哪个世界——活动说了算；世界再补自己的
    ops = [spec["source_op"]] if spec.get("source_op") else []
    if in_reg:
        try:
            mod = _w.load(activity)
            acts = getattr(mod, "ACTIVITIES", None)
            if isinstance(acts, dict):
                ops += [v.get("source_op") for v in acts.values()
                        if isinstance(v, dict) and v.get("source_op")]
        except Exception:
            pass
    ops = [o for o in ops if o]
    if ops:
        try:
            q = ("SELECT count(*) FROM journal WHERE op IN ("
                 + ",".join("?" * len(ops)) + ")")
            return int(k.db.execute(q, tuple(ops)).fetchone()[0])
        except Exception:
            return None
    # ② 局数口径：世界进度，或闯关总账（stage_world 是各世界总和）
    if in_reg or activity == "stage_world":
        return _runs(k, activity)
    # ③ 经历口径：他在这个活动名下留下的经历条数
    try:
        return int(k.db.execute(
            "SELECT count(*) FROM experience WHERE activity=?",
            (activity,)).fetchone()[0])
    except Exception:
        return None


def charge_rent(k) -> dict:
    """生活层房租（G4）：按天扣，可关闭、可多路径。

    · `life.economy.on=0` → 不扣（经济不是默认义务）；
    · `life.rent.sources` 逗号列出扣租资源（默认 ["wallet"]；"none"=不扣）；
    · 钱包只是资源之一——扣租走资源配置，不写死"只能靠交易账户付"。

    各资源按清单顺序尝试；已扣过（幂等）或成功即返回，全部不可用才失败。
    """
    if not economy_on(k):
        return {"ok": True, "charged": 0.0, "skipped": "economy_off"}
    errors = []
    for src in rent_sources(k):
        if src in ("none", "off", "idle"):
            return {"ok": True, "charged": 0.0, "skipped": f"source_{src}",
                    "source": src}
        if src == "wallet":
            try:
                from . import trading as _t
                fn = getattr(_t, "charge_rent", None)
                if not callable(fn):
                    errors.append("wallet: trading.charge_rent 不可用")
                    continue
                r = dict(fn(k) or {})
                r.setdefault("source", "wallet")
                return r
            except Exception as e:                          # noqa: BLE001
                errors.append(f"wallet: {type(e).__name__}: {e}"[:80])
                continue
        errors.append(f"{src}: 不认识的扣租资源")
    return {"ok": False, "charged": 0.0, "why": "没有可用的扣租资源",
            "errors": errors}


def game_min_wait(k) -> float:
    """游戏内最小步间隔：**默认 0**（2026-11-27 改）。

    它曾经是 10 秒，用来保护 2 核与库增长——那是拿工程约束冒充心理。
    真正的解法在存储侧：遗迹的动作改成内存攒批（`dungeon.batch_*`），
    一局结束强制落库。所以节奏回到他的判断（0.4–8 秒），这里只留一个
    紧急刹车：`life.game_min_wait` 设 >0 才生效。
    """
    try:
        return max(0.0, float(k.kv_get("life.game_min_wait") or DEFAULT_GAME_MIN))
    except (TypeError, ValueError):
        return float(DEFAULT_GAME_MIN)


def next_wait(k) -> float:
    """下一次唤醒等多久：活动节拍与判断定速取小，生活层兜底。"""
    a = current(k)
    base = next_due(k, a)
    if base > 0:
        return float(max(1, min(base, idle_max(k))))
    # 游戏内：完全由判断定速（0.4–8s）。game_min_wait 默认 0，只在
    # 人为设成 >0 时作为紧急刹车生效。
    return max(game_min_wait(k), min(30.0, deliberation_delay(k, a)))


# ───────────────────────── 领域并集（2026-11-28，一个世界） ─────────────
# 用户拍板：他生活在一个互联网世界，交易与游戏的记忆都是同一个世界的
# 事——换活动不忘词。知识边界由「领域归属」决定，不由当前焦点决定。

DOMAINS_SWITCH = "life.domains"      # 开关：=1 心智读并集；=0 逐位同旧


def domains_on(k) -> bool:
    return str(k.kv_get(DOMAINS_SWITCH) or "0") == "1"


def domains(k) -> dict:
    """全部活动的领域词表并集。

    {"topics": {topic_id: [{"activity": wid, **spec}, ...]},
     "marks":  [(mark, wid, topic_id), ...],
     "vocab":  [word, ...]}

    同一个触发词被多个活动共用时（如「还剩多少」），取 REGISTRY 顺序的
    第一个——公平、可解释、可测。话题 id（condition/resource/activity）
    是标准三件，每个活动都有自己的读法，归属在 specs 的 activity 字段。
    """
    from .worlds import REGISTRY
    from . import world as _w
    topics: dict = {}
    marks: list = []
    seen: set = set()
    vocab: list = []
    for wid in REGISTRY:
        try:
            mod = _w.load(wid)
        except Exception:
            continue
        # 2026-11-28 统一契约：话题表是常量（TOPICS），直接读——
        # 世界侧已不再有 topics() 函数（收敛进派发器）。
        try:
            tt = dict(getattr(mod, "TOPICS", {}) or {})
        except Exception:
            tt = {}
        for tid, spec in tt.items():
            spec = dict(spec or {})
            spec["activity"] = wid
            topics.setdefault(tid, []).append(spec)
            for m in spec.get("marks", ()):
                if m and m not in seen:
                    seen.add(m)
                    marks.append((m, wid, tid))
        try:
            from . import world as _w2
            for w in (_w2.vocab_of(wid) or ()):
                if w and w not in vocab:
                    vocab.append(w)
        except Exception:
            pass
    return {"topics": topics, "marks": marks, "vocab": vocab}


def match_domain(k, text: str) -> tuple | None:
    """文本 → (activity, topic_id)：这句话说的是哪个活动的哪方面。

    多个领域词同时命中时，取**在句子里出现最早**的那个（人先说的名词
    才是主话头：「金币还有多少」归遗迹，不被「还有多少」截走）；
    位置并列取更长的词。没有任何命中 → None（不扩大接管）。
    """
    t = text or ""
    if not t:
        return None
    best = None
    try:
        for mark, wid, tid in domains(k)["marks"]:
            if not mark or mark not in t:
                continue
            key = (t.find(mark), -len(mark))
            if best is None or key < best[0]:
                best = (key, (wid, tid))
    except Exception:
        return None
    return best[1] if best else None


def domain_read(k, activity: str, topic: str):
    """读指定活动的领域数据（不一定是当前焦点）。拿不到 → None（不猜）。"""
    from .worlds import REGISTRY
    if activity not in REGISTRY:
        return None
    try:
        from . import world as _w
        mod = _w.load(activity)
        return mod.read(k, topic)
    except Exception:
        return None


def domain_count(k, activity: str, days: int = 1) -> dict:
    """读指定活动的当日计数（rounds/wins/net/unit）。没有 → {}。"""
    from .worlds import REGISTRY
    if activity not in REGISTRY:
        return {}
    try:
        from . import world as _w
        mod = _w.load(activity)
        return mod.count(k, days=days) or {}
    except Exception:
        return {}


def match_activity(text: str) -> str | None:
    """文本 → 匹配到的活动 id（从 ACTIVITIES 自身 label/doing/aliases 匹配）。"""
    t = str(text or "").strip()
    if not t:
        return None
    tl = t.lower()
    best: tuple[tuple[int, int], str] | None = None
    for aid, spec in ACTIVITIES.items():
        names = [str(spec.get("label") or ""), str(spec.get("doing") or "")]
        names += [str(a) for a in (spec.get("aliases") or ())]
        for name in names:
            if not name:
                continue
            idx = tl.find(name.lower())
            if idx < 0:
                continue
            key = (idx, -len(name))
            if best is None or key < best[0]:
                best = (key, aid)
    return best[1] if best else None


def activities(k) -> list[dict]:
    cur = current(k)
    all_sc = _all_game_scores(k)
    out = []
    for aid, spec in ACTIVITIES.items():
        sc = None
        if spec["kind"] == "recreation":
            sc = sum(all_sc.values()) if aid == "stage_world" else score(k, aid)
        out.append({"id": aid, "kind": spec["kind"], "label": spec["label"],
                    "cost": spec["cost"], "next_due_s": spec["idle"],
                    "current": aid == cur, "score": sc})
    return out


def _web_query(k) -> tuple[str, str]:
    """上网要查什么 → (缺口 topic, 可检索的查询词)。

    两个来源都是既有器官的状态读数，不新造信号：
      · gap.queue 里最新一条 = 最近浮现的知识缺口（自己发现不懂）；
      · wish.current = 身体侧此刻想弄明白的东西。
    缺口条目若带 `query`（世界名剥掉场景后缀后的通名）就用它——直接拿
    「五子棋世界」「扫雷小径」这种显示名去搜是搜不到的（生产实测全空）。
    都取不到 → ("", "")，如实"没有要查的"，不瞎搜。
    """
    try:
        from . import gap as _gap
        q = _gap.queue(k)
        if q:
            # 优先查「还没查过/查得最少」的那条：同一件事反复查是浪费，
            # 但查过一次也不代表学会了（学会了是赢了那一刻，见 gap.from_outcomes）。
            last = min(q, key=lambda x: int(x.get("n") or 1))
            topic = str(last.get("topic") or "").strip()
            query = str(last.get("query") or "").strip()
            if not query:
                query = topic.split(":", 1)[-1].strip()
            if query:
                return topic, query
    except Exception:                                       # noqa: BLE001
        pass
    try:
        from . import wish as _wish
        cur = _wish.current(k) or {}
        item = str(cur.get("item") or "").strip()
        if item:
            return "", item
    except Exception:                                       # noqa: BLE001
        pass
    return "", ""


def _web_step(k) -> dict:
    """上网这一拍：带着一个问题去查一次，读到的进经历与 claim。

    闸是每日预算（web.browse.daily），不是开关——`force=True` 表示这是
    他生活里主动做的一件事，不由开发期开关决定。没有要查的就如实返回。
    查过只记次数（gap.bump），不撤销缺口：读到规则 ≠ 会赢；赢的那一局
    由 gap.from_outcomes 撤销。这样他会换着查不同的事，而不是反复查同一条。

    2026-12-07（用户拍板）：「学东西」只有一条路——像人一样把读到的记进
    脑海（经历 + claim + raw 原文）。不按「这是不是规则」分叉、不把某个
    场景编译成专用可执行卡：那样扫雷会被硬塞进落子棋的槽，抽出
    capture/suicide/ko 这种它根本没有的字段——这就是针对性优化。
    规则也好、攻略也好，读进来就是记忆；用不用、怎么用是另一回事。
    """
    from . import web_browse
    topic, q = _web_query(k)
    if not q:
        return {"ok": False, "skipped": "nothing_to_look_up"}
    try:
        r = web_browse.browse(k, q, force=True)
    except Exception as e:                                  # noqa: BLE001
        return {"ok": False, "query": q,
                "error": f"{type(e).__name__}: {e}"[:120]}
    # 预算耗尽/没查询词 → 什么都没发生，不是"做砸了"：不记价值、不记缺口。
    if r.get("skipped"):
        return {"ok": False, "query": q, "skipped": r.get("skipped")}
    # 价值记忆：真读到东西才算一次有产出的经历（没读到时也记 n，诚实降权）
    try:
        from . import recreation as _rec
        _rec.record(k, "web", bool(r.get("ok")))
    except Exception:                                       # noqa: BLE001
        pass
    if topic:
        try:
            from . import gap as _gap
            _gap.bump(k, topic)
        except Exception:                                   # noqa: BLE001
            pass
    return {"ok": bool(r.get("ok")), "query": q,
            "visits": len(r.get("visits") or []),
            "claims": len(r.get("claims") or []),
            "skipped": r.get("skipped"), "refused": r.get("refused")}


def wake(k) -> dict:
    """一次唤醒：巡检 + 按焦点活动推进一步。

    这里只做"生活层该做的事"：记账本、看活动、把一拍交给活动本身。
    具体动作的快慢由活动与判断决定（§4.11），不是固定拍。
    """
    act = current(k)
    out = {"at": now(), "activity": act,
           "wallet": round(wallet(k), 2), "score": score(k)}
    # 资源是多路的：钱包只是其中之一（不默认"资源=余额"）
    try:
        out["resources"] = resources(k)
    except Exception:
        pass
    # 注意力排序（只记录，不替他切换）
    try:
        out["attention"] = [r["id"] for r in attention(k)[:2]]
    except Exception:
        pass
    # 房租（生活账；按天幂等，游戏记分不受影响）
    try:
        rent = charge_rent(k)
        if rent.get("charged"):
            out["rent"] = rent
    except Exception:
        pass
    try:
        out["activities"] = [a["id"] for a in activities(k)]
    except Exception:
        pass
    # 上网（2026-12-06）：焦点是「上网」时，带着一个问题去查一次。
    # 不是世界：不写 world.id、不推世界拍；查什么由 gap/wish 的状态决定。
    if act == "web":
        try:
            out["web"] = _web_step(k)
        except Exception as e:                              # noqa: BLE001
            out["web"] = {"ok": False,
                          "error": f"{type(e).__name__}: {e}"[:120]}
    # Phase F2.5 单写者合体：当焦点为 stage_world 时，直接在常驻进程内推进
    # 一拍闯关游戏（共享内存态 bus / fast_weight / predictor._STATS，免去
    # 独立 3s one-shot 进程冷启动与 game_yield 刷库争用）。
    if act == "stage_world":
        try:
            from . import game_loop as _gl
            out["stage_game"] = _gl.tick(k)
        except Exception as e:                              # noqa: BLE001
            out["stage_game_error"] = f"{type(e).__name__}: {e}"[:120]
    # 只在"焦点活动本身就是真实世界"时推进世界一拍：
    #   · trading 焦点 → world.id=trading → beat（世界就是交易）；
    #   · reading/web 不是独立世界，不推进 trading；
    #   · idle 是合法状态，不推进任何世界。
    try:
        from . import world
        if world.on(k) and act != IDLE_ACTIVITY:
            wid = world.current_id(k)
            if act == wid:
                out["world"] = world.beat(k)
    except Exception as e:                                  # noqa: BLE001
        out["world_error"] = f"{type(e).__name__}: {e}"[:120]
    try:
        k._journal("life_wake", "kv", None,
                   after={"activity": out["activity"],
                          "wallet": out["wallet"], "score": out["score"]})
    except Exception:
        pass
    return out
