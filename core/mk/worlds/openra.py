"""游戏世界（OpenRA，2026-11-27）—— 他的第二个可玩世界。

与 trading/farm 同接口；物理在游戏服务（127.0.0.1:8000）里，本文件只做：
  观察  GET /state  → 事实快照（现金/单位/建筑/可见敌人）
  行动  POST /step  → {"commands":[{"action":..., "item_type":..., ...}]}
  决算  两拍之间的事实变化（资金/兵力/战损）→ tdlearn 更新他自己的 Q

设计边界（用户判据）：
  · 不写 DNA：这里没有"先造什么/什么时候打"的规则；affordances 由游戏
    的 available_production/visible_enemies 事实枚举，选择由心智的
    choice（情绪×Q）做，学习是 tdlearn 对他自己动作的决算。
  · 奖励 = 游戏自己的记分（资金变化 + 兵力变化 + 战损），不是人教的目标。

状态桶（Q 的一泛化键，全部来自游戏事实，不是策略）：
    base:0/1   有没有建筑
    army:0/1/2 兵力规模
    cash:low/mid/high
"""
from __future__ import annotations

import json
import threading
import urllib.request

from ..util import now

CURRENCY = "款"
ACTIVITIES = ("observe", "build", "train", "attack", "wait")

TOPICS = {
    "condition": {"label": "战况",
                  "marks": ("战况", "打得怎么样", "局势", "敌人在哪", "局面")},
    "resource": {"label": "资源",
                 "marks": ("资金", "多少钱", "资源", "还剩多少", "兵力")},
    "activity": {"label": "打游戏",
                 "marks": ("打游戏", "玩游戏", "红警", "开一局", "进攻")},
}

FEEL = {"gain": 1.0, "cost": -1.0, "flat": 0.0, "dead": -2.0}
FEEL_SCALE = 5.0

URL_KEY = "openra.url"
STATE_KEY = "openra.last_state"
Q_KEY = "openra.q"
PENDING_KEY = "openra.pending"
NOTES_KEY = "openra.notes"
ON_KEY = "openra.on"
AUTONOMY_KEY = "openra.autonomy"

DECISION_OPS = ("openra_beat",)
_ACT_LABELS = {"observe": "观察战场", "build": "造建筑", "train": "造兵",
               "attack": "进攻", "wait": "按兵不动"}
_PARAM_LABELS = {"item": "单位/建筑"}
_PARAM_UNITS = {"item": ""}


# ── HTTP ────────────────────────────────────────────────────
def _url(k) -> str:
    return str(k.kv_get(URL_KEY) or "http://127.0.0.1:8000")


def _http_url(url: str, path: str, payload: dict | None = None,
              timeout: float = 4.0):
    """同 _http，但 URL 由调用方给（点火线程不碰 kernel）。"""
    try:
        full = url + path
        if payload is None:
            req = urllib.request.Request(full)
        else:
            req = urllib.request.Request(
                full, data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return None


def _http(k, path: str, payload: dict | None = None, timeout: float = 4.0):
    """游戏 API。挂了就 None（世界不撒谎：拿不到就是拿不到）。"""
    return _http_url(_url(k), path, payload, timeout)


# ── 本地状态 ────────────────────────────────────────────────
def _save_state(k, obs: dict) -> dict:
    st = {
        "tick": int(obs.get("tick") or 0),
        "cash": float((obs.get("economy") or {}).get("cash") or 0),
        "units": len(obs.get("units") or []),
        "buildings": len(obs.get("buildings") or []),
        "enemies": len(obs.get("visible_enemies") or []),
        "enemy_b": len(obs.get("visible_enemy_buildings") or []),
        "production": list(obs.get("available_production") or [])[:12],
        "units_killed": int((obs.get("military") or {}).get("units_killed") or 0),
        "map": str((obs.get("map_info") or {}).get("map_name") or ""),
        "at": now(),
        "raw": obs,
    }
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))
    return st


def _load_state(k) -> dict | None:
    try:
        d = json.loads(k.kv_get(STATE_KEY) or "null")
        return d if isinstance(d, dict) and d.get("tick") is not None else None
    except Exception:
        return None


def _state_key(st: dict | None) -> str:
    """Q 的一泛化键（事实桶，不是策略）。"""
    if not st:
        return "base:0|army:0|cash:low"
    army = 0 if st["units"] < 3 else (1 if st["units"] < 8 else 2)
    cash = "low" if st["cash"] < 300 else ("mid" if st["cash"] < 1200 else "high")
    return f"base:{1 if st['buildings'] else 0}|army:{army}|cash:{cash}"


def _q(k) -> dict:
    try:
        return json.loads(k.kv_get(Q_KEY) or "{}")
    except Exception:
        return {}


def _save_q(k, q: dict) -> None:
    k.kv_set(Q_KEY, json.dumps(q, ensure_ascii=False))


def _reward(prev: dict | None, cur: dict) -> float:
    """游戏自己的记分：资金变化 + 兵力变化 + 战损（打掉敌人+，损失-）。"""
    if not prev:
        return 0.0
    r = 0.0
    r += (cur["cash"] - prev.get("cash", 0.0)) / 1000.0
    r += 0.2 * (cur["units"] - prev.get("units", 0))
    r += 0.3 * (cur["units_killed"] - prev.get("units_killed", 0))
    return max(-1.0, min(1.0, round(r, 4)))


# ── 常量（必需清单）────────────────────────────────────────
def _journal(k, op: str, after: dict) -> int:
    try:
        k._journal(op, "kv", None, after=after)
    except Exception:
        pass
    return 0


def _now_iso() -> str:
    return now()


def status(k) -> dict:
    st = _load_state(k)
    if not st:
        return {"currency": CURRENCY, "balance": 0.0, "equity": 0.0,
                "daily_cost": 0.0, "activities": list(ACTIVITIES),
                "holding": 0}
    return {"currency": CURRENCY, "balance": st["cash"],
            "equity": st["cash"], "daily_cost": 0.0,
            "activities": list(ACTIVITIES),
            "holding": st["units"], "tick": st["tick"], "map": st["map"],
            "enemies": st["enemies"]}


def read(k, topic: str):
    st = _load_state(k)
    if not st:
        return None
    if topic == "condition":
        return {"value": f"tick{st['tick']} 敌人可见 {st['enemies']}",
                "level": min(1.0, st["enemies"] / 5.0), "range": "",
                "holding": st["units"]}
    if topic == "resource":
        return {"amount": st["cash"], "worth": st["cash"],
                "buffer_days": None}
    if topic == "activity":
        return {"holding": st["units"], "amount": st["cash"], "unit": CURRENCY}
    return None


def count(k, days: int = 1) -> dict:
    n = k.db.execute(
        "SELECT count(*) c FROM journal WHERE op='openra_apply'").fetchone()["c"]
    if not n:
        return {}
    return {"rounds": int(n), "wins": 0, "net": 0.0, "unit": CURRENCY}


trade_count = count


def current_activity(k):
    st = _load_state(k)
    act = "observe" if not st else (
        "attack" if st["enemies"] else ("build" if not st["buildings"]
                                        else "train"))
    return {"activity": act, "label": _ACT_LABELS[act], "at": st["at"] if st else "",
            "detail": f"tick{st['tick']}" if st else ""}


# ── 事件 ────────────────────────────────────────────────────
def event_text(op: str, d: dict) -> str:
    if op == "openra_state":
        return (f"看了一眼战场：资金 {d.get('cash', 0):.0f}，"
                f"兵力 {d.get('units', 0)}，建筑 {d.get('buildings', 0)}，"
                f"敌人可见 {d.get('enemies', 0)}。")
    if op == "openra_apply":
        return f"我下达了「{d.get('aid', '')}」；结果：{d.get('result', '')}。"
    if op == "openra_reward":
        return (f"上一手「{d.get('aid', '')}」的决算：{d.get('reward', 0):+.2f}。")
    return f"游戏世界里发生了一件事（{op}）。"


def _feel(delta: float, why: str) -> dict:
    kind = "gain" if delta > 0 else ("cost" if delta < 0 else "flat")
    return {"dv": round(FEEL[kind] * min(1.0, abs(delta)), 3),
            "da": 0.0, "why": why}


def events(k, since_id: int = 0, limit: int = 50) -> list[dict]:
    out = []
    try:
        rows = k.db.execute(
            "SELECT id, at, op, after FROM journal "
            "WHERE op IN ('openra_state','openra_apply','openra_reward') "
            "AND id > ? ORDER BY id ASC LIMIT ?",
            (int(since_id), int(limit))).fetchall()
    except Exception:
        return []
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except Exception:
            d = {}
        delta = float(d.get("reward") or d.get("cash_delta") or 0.0)
        out.append({"id": int(r["id"]), "kind": ("gain" if delta > 0 else
                    "cost" if delta < 0 else "flat"),
                    "at": r["at"], "text": event_text(r["op"], d),
                    "data": d, "delta": round(delta, 3),
                    "feel": _feel(delta, "世界的记分")})
    return out


def event_feel(k, event_id: int):
    rows = events(k, max(0, int(event_id) - 1), 2)
    for r in rows:
        if r["id"] == int(event_id):
            return {"id": r["id"], "kind": r["kind"], "at": r["at"],
                    "delta": r["delta"], "feel": r["feel"]}
    return None


def event_params(d: dict) -> dict:
    return {"item": str(d.get("item") or d.get("aid") or "")}


def event_result(d: dict):
    return d.get("result")


def activity_events(k, limit: int = 300) -> list[dict]:
    try:
        rows = k.db.execute(
            "SELECT id, at, after FROM journal WHERE op='openra_apply' "
            "ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    except Exception:
        return []
    out = []
    for r in reversed(rows):
        try:
            d = json.loads(r["after"] or "{}")
        except Exception:
            d = {}
        out.append({"id": int(r["id"]), "at": r["at"],
                    "activity": str(d.get("aid") or ""), "delta":
                    float(d.get("reward") or 0.0)})
    return out


# ── 选择 ────────────────────────────────────────────────────
def affordances(k) -> list[dict]:
    """枚举此刻**事实上**能做的事（来自游戏快照），不做任何策略排序。"""
    st = _load_state(k)
    out = [{"id": "observe:map", "kind": "probe", "activity": "observe",
            "label": _ACT_LABELS["observe"], "exposure": 0.0,
            "reversible": 1.0, "latency": 0.0, "info_gain": 0.6}]
    if not st:
        out.append({"id": "wait:idle", "kind": "wait", "activity": "wait",
                    "label": _ACT_LABELS["wait"], "exposure": 0.0,
                    "reversible": 1.0, "latency": 0.0, "info_gain": 0.0})
        return out
    prod = [str(x) for x in (st.get("production") or [])][:8]
    built = 0
    for item in prod:
        if built >= 4:
            break
        out.append({"id": f"build:{item}", "kind": "commit_resource",
                    "activity": "build", "label": f"造 {item}",
                    "exposure": 0.4, "reversible": 0.3, "latency": 0.6,
                    "info_gain": 0.0, "item": item})
        built += 1
    trained = 0
    for item in prod:
        if trained >= 3:
            break
        out.append({"id": f"train:{item}", "kind": "commit_resource",
                    "activity": "train", "label": f"造兵 {item}",
                    "exposure": 0.3, "reversible": 0.2, "latency": 0.6,
                    "info_gain": 0.0, "item": item})
        trained += 1
    if st["enemies"]:
        out.append({"id": "attack:enemy", "kind": "withdraw",
                    "activity": "attack", "label": _ACT_LABELS["attack"],
                    "exposure": 0.8, "reversible": 0.1, "latency": 0.2,
                    "info_gain": 0.2})
    out.append({"id": "wait:idle", "kind": "wait", "activity": "wait",
                "label": _ACT_LABELS["wait"], "exposure": 0.0,
                "reversible": 1.0, "latency": 0.0, "info_gain": 0.0})
    return out


def outcomes(k, limit: int = 50) -> list[dict]:
    try:
        rows = k.db.execute(
            "SELECT id, at, after FROM journal WHERE op='openra_apply' "
            "ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    except Exception:
        return []
    out = []
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except Exception:
            d = {}
        out.append({"id": f"act:{d.get('aid', '')}", "result":
                    str(d.get("result") or ""), "at": r["at"],
                    "journal_id": int(r["id"])})
    return out


# ── 复盘 ────────────────────────────────────────────────────
def _bucket(k, limit: int = 800) -> list[dict]:
    rows = activity_events(k, limit)
    agg: dict = {}
    for r in rows:
        b = agg.setdefault(r["activity"], {"activity": r["activity"],
                                           "n": 0, "delta": 0.0})
        b["n"] += 1
        b["delta"] += r["delta"]
    return sorted(agg.values(), key=lambda x: -x["n"])


def attribution(k, min_events: int = 6, min_bucket: int = 2) -> dict:
    buckets = [b for b in _bucket(k) if b["n"] >= min_bucket]
    if not buckets:
        return {"n": 0, "say": None, "factors": [], "basis": []}
    best = max(buckets, key=lambda b: b["delta"])
    if best["delta"] <= 0:
        return {"n": sum(b["n"] for b in buckets), "say": None,
                "factors": [], "basis": []}
    say = (f"到目前为止，我下过的手里「{best['activity']}」带来的账面变化最大"
           f"（{best['delta']:+.2f}，共 {best['n']} 次）。")
    return {"n": sum(b["n"] for b in buckets), "say": say,
            "factors": [{"name": b["activity"], "best": b["delta"],
                         "gap": b["delta"] - (sum(x["delta"] for x in buckets)
                                             / max(1, len(buckets)))}
                        for b in buckets],
            "basis": []}


def review(k) -> dict:
    st = _load_state(k)
    return {"world": "openra",
            "summary": (f"tick {st['tick'] if st else 0}；资金 "
                        f"{(st or {}).get('cash', 0):.0f}{CURRENCY}；"
                        f"兵力 {(st or {}).get('units', 0)}，敌人可见 "
                        f"{(st or {}).get('enemies', 0)}。"),
            "status": st or {}, "by_activity": _bucket(k),
            "recent": outcomes(k, 8)}


# ── 词表/标签 ───────────────────────────────────────────────
def decision_ops() -> tuple:
    return DECISION_OPS


def decision_params() -> tuple:
    return ("item",)
def action_values(k, state: str) -> dict:
    """同状态下他自己学到的动作价值（空 = 还没学过，不编）。"""
    q = _q(k)
    pre = f"{state}->"
    return {key[len(pre):]: float(v) for key, v in q.items()
            if key.startswith(pre)}


def param_values(k, state: str, name: str) -> dict:
    if name != "item":
        return {}
    q = _q(k)
    pre = f"{state}:param:item="
    return {key[len(pre):]: float(v) for key, v in q.items()
            if key.startswith(pre)}


def param_values_all(k, name: str) -> dict:
    return param_values(k, "", name) if name == "item" else {}
def _enemy_target(st: dict) -> tuple | None:
    raw = st.get("raw") or {}
    for u in raw.get("visible_enemies") or []:
        pos = u.get("position") or {}
        if pos.get("x") is not None:
            return int(pos["x"]), int(pos["y"])
    for b in raw.get("visible_enemy_buildings") or []:
        pos = b.get("position") or {}
        if pos.get("x") is not None:
            return int(pos["x"]), int(pos["y"])
    return None


def _own_actor(st: dict) -> int | None:
    raw = st.get("raw") or {}
    for u in raw.get("units") or []:
        uid = u.get("id")
        if uid is not None:
            return int(uid)
    return None


def apply(k, aid: str, **_ignored) -> dict:
    """执行一条 affordance：POST /step。非法/做不到如实拒绝。"""
    st = _load_state(k)
    aid = str(aid or "")
    base = aid.split(":", 1)[0]
    item = aid.split(":", 1)[1] if ":" in aid else ""
    cmds = []
    if base in ("observe", "wait"):
        cmds = [{"action": "no_op"}]
    elif base == "build":
        if not item:
            return {"ok": False, "why": "缺 item", "affordance": aid}
        cmds = [{"action": "build", "item_type": item}]
    elif base == "train":
        if not item:
            return {"ok": False, "why": "缺 item", "affordance": aid}
        cmds = [{"action": "train", "item_type": item}]
    elif base == "attack":
        if not st or not st["enemies"]:
            return {"ok": False, "why": "看不见敌人，打不了", "affordance": aid}
        actor = _own_actor(st)
        tgt = _enemy_target(st)
        if actor is None or tgt is None:
            return {"ok": False, "why": "没有可派单位或没有坐标",
                    "affordance": aid}
        cmds = [{"action": "attack_move", "actor_id": actor,
                 "target_x": tgt[0], "target_y": tgt[1]}]
    else:
        return {"ok": False, "why": f"不认识的 affordance {aid}",
                "affordance": aid}
    r = _http(k, "/step", {"action": {"commands": cmds}}, timeout=25)
    if r is None:
        return {"ok": False, "why": "游戏服务没应答", "affordance": aid}
    result = "已下达"
    if isinstance(r, dict) and r.get("metadata"):
        result = str(r["metadata"])[:80]
    st_key = _state_key(st)
    # /step 的响应就是新观察：存为最新快照（决算在下一拍做，用 prev 对比）
    if isinstance(r, dict) and r.get("map_info"):
        new_st = _save_state(k, r)
        k.kv_set(PENDING_KEY, json.dumps(
            {"state": st_key, "act": aid, "at": now(), "item": item,
             "prev": {"cash": (st or {}).get("cash", 0.0),
                      "units": (st or {}).get("units", 0),
                      "units_killed": (st or {}).get("units_killed", 0)}},
            ensure_ascii=False))
        _journal(k, "openra_apply", {"aid": aid, "state": st_key,
                                     "item": item, "result": result,
                                     "tick": new_st["tick"]})
        return {"ok": True, "action": base, "item": item,
                "result": result, "affordance": aid, "tick": new_st["tick"]}
    _journal(k, "openra_apply", {"aid": aid, "state": st_key, "item": item,
                                 "result": result})
    return {"ok": True, "action": base, "item": item,
            "result": result, "affordance": aid}


# ── 运行 ────────────────────────────────────────────────────
def on(k) -> bool:
    raw = k.kv_get(ON_KEY)
    if raw is None or raw == "":
        return True
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


_BOOT_RESULT = {}          # 后台点火线程的交付箱（线程只碰 HTTP，不碰库）
BOOTING_KEY = "openra.booting"


def _boot_worker(url: str):
    """后台点火：/reset（内容加载要几分钟）→ **立刻 no_op /step 打开桥会话**。

    为什么必须补这一步：rl-agent 机器人在开局后等桥给第一条指令，
    而桥的会话要等第一次 /step 才建立——两边互等，游戏几秒内就静默退出
    （今晚整个黑屏/秒退的最终根因）。
    """
    global _BOOT_RESULT
    obs = _http_url(url, "/reset", {}, timeout=1250.0)
    if not (obs and obs.get("map_info")):
        return
    try:
        keep = _http_url(url, "/step",
                         {"action": {"commands": [{"action": "no_op"}]}},
                         timeout=60.0)
        if keep and keep.get("map_info"):
            obs = keep                       # 用会话建立后的新观察
    except Exception:
        pass
    _BOOT_RESULT["obs"] = obs


def _settle(k, cur: dict, pend: dict):
    """上一手的决算：事实变化 → tdlearn。学习在这里，不在 DNA。"""
    try:
        from .. import tdlearn as _tdl
        prev = pend.get("prev") or {}
        reward = 0.0
        reward += (cur["cash"] - prev.get("cash", 0.0)) / 1000.0
        reward += 0.2 * (cur["units"] - prev.get("units", 0))
        reward += 0.3 * (cur["units_killed"] - prev.get("units_killed", 0))
        reward = max(-1.0, min(1.0, round(reward, 4)))
        q = _q(k)
        _tdl.learn(q, pend["state"], pend["act"], reward, lr=0.3)
        _save_q(k, q)
        k.kv_set(PENDING_KEY, "")
        _journal(k, "openra_reward", {"aid": pend["act"],
                                      "state": pend["state"],
                                      "reward": reward})
    except Exception:
        pass


def beat(k) -> dict:
    """世界的一拍：
       没快照 → 点火/等加载（后台线程，不阻塞拍）
       有快照 → 决算上一手 → （自主）选一手 → /step 执行（新观察随响应回来）"""
    if not on(k):
        return {"skipped": "openra.on=off"}
    st = _load_state(k)
    booting = str(k.kv_get(BOOTING_KEY) or "") == "1"
    # 注：这个镜像的 GET /state 是死的（永远 episode null）——
    # 观察只能从 /reset、/step 的响应里拿，所以开没开局只看本地快照。

    if not st:
        if _BOOT_RESULT.get("obs"):
            st = _save_state(k, _BOOT_RESULT.pop("obs"))
            k.kv_set(BOOTING_KEY, "0")
        elif not booting:
            k.kv_set(BOOTING_KEY, "1")
            k.kv_set("openra.last_reset_at", now())
            url = _url(k)
            threading.Thread(target=_boot_worker, args=(url,),
                             daemon=True).start()
            return {"skipped": "没开局，已点火（引擎加载几分钟，不阻塞拍）"}
        else:
            # 防死锁：点火超过 90 秒还没交付 → 视为失败，清标记允许重试
            from datetime import datetime as _dt
            try:
                _last = _dt.fromisoformat(str(k.kv_get("openra.last_reset_at")))
                _stale = (_dt.now(_last.tzinfo) - _last).total_seconds() > 90
            except Exception:
                _stale = True
            if _stale:
                k.kv_set(BOOTING_KEY, "0")
            return {"skipped": "没开局，引擎加载中（90 秒未交付将自动重试）"}

    # 决算上一手
    try:
        pend = json.loads(k.kv_get(PENDING_KEY) or "null")
    except Exception:
        pend = None
    if pend and pend.get("prev"):
        _settle(k, st, pend)
    # 会话保活：no_op /step（引擎的 rl-agent 每个游戏 tick 都要桥喂指令；
    # 世界 5 分钟一拍，中间靠这步保住会话，顺带拿最新观察）
    keep = _http(k, "/step", {"action": {"commands": [{"action": "no_op"}]}},
                 timeout=25)
    if keep and keep.get("map_info"):
        st = _save_state(k, keep)

    out = {"tick": st["tick"], "cash": st["cash"], "units": st["units"],
           "enemies": st["enemies"]}
    if str(k.kv_get(AUTONOMY_KEY) or "1") != "1":
        return out
    # 自主：他自己的选择（情绪×Q）→ 执行。这里是接线，不是策略。
    try:
        from .. import choice as _choice
        q = _q(k)
        s_key = _state_key(st)

        def _base(a: dict) -> float:
            v = q.get(f"{s_key}->{a['id']}")
            b = 0.5 + 0.5 * max(-1.0, min(1.0, float(v))) if v is not None else 0.5
            if a.get("kind") == "probe":
                b = min(1.0, b + 0.08 * float(a.get("info_gain") or 0.0))
            return b

        _it = _choice.choose(k, affordances(k), base_fn=_base)
        if _it is not None:
            r = apply(k, _it.affordance_id)
            out["act"] = {"id": _it.affordance_id, "ok": r.get("ok"),
                          "why": r.get("why")}
    except Exception as e:                                  # noqa: BLE001
        out["act_error"] = f"{type(e).__name__}: {e}"[:100]
    return out


def fund(k, amount: float, kind: str = "gift") -> dict:
    return {"ok": False, "why": "游戏世界里没有转账", "amount": amount}


def origin_story(k) -> list[tuple[str, int]]:
    """来历 = 正典四条种子（来历唯一；战场现状走 read/topics）。"""
    from .. import origin as _origin
    return _origin.seeds(k)


def speak_note(k, text: str, kind=None) -> dict:
    notes = str(k.kv_get(NOTES_KEY) or "")
    k.kv_set(NOTES_KEY, (notes + f"\n[{now()}] {text}")[-4000:])
    return {"ok": True, "n": (notes.count("\n") + 1)}
