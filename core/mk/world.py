"""世界分派器（C-3，2026-11-26）—— 心智与世界之间的唯一边界。

设计立场：**"我知道我在交易"不能刻在心智里。**
这里不认识任何世界名词，只做一件事：按 `kv world.id` 把问题转给当前世界
（`worlds/<id>.py`）。换到种田游戏 = 写一个新的世界文件 + 翻一个 kv，
心智层（voice/goal/idle/…）零改动。

用法约定：
  · 带 `k` 的函数：按 k 的当前世界转发。
  · 不带 `k` 也能调（词表/格式类）：**只对缺省世界成立**——单世界部署没问题；
    多世界并存时调用方必须传 `k`，否则会拿到别的世界的词表。
  · 每个接口都显式转发，不用 `__getattr__` 魔法：接口面要能 grep、能数得清
    （方案 5.1 的"测接口面"靠这个）。世界文件缺某个接口 → 这里直接抛
    AttributeError，**不兜底**（方案 1.2 硬伤 B：兜底表会掩盖接口缺失）。
"""
from __future__ import annotations

import importlib

from .worlds import REGISTRY

DEFAULT_WORLD = "trading"             # kv world.id 缺省值

# 笔记去重（修法四，2026-11-28；2026-11-29 起无条件）
NOTE_DEDUP_WINDOW = 600.0             # 同文本去重窗口（秒）
_NOTE_DEDUP_STATE = "notes.dedup.recent"   # 记录「文本 → 最近落库时刻」


def current_id(k) -> str:
    """当前世界 id。未知的世界名直接抛错——不做静默回退（回退=串戏）。

    注意：生活活动（stage_world/reading）不是世界；它们的焦点存在
    life.focus，world.id 始终是真正的世界（trading/minecraft/...）。
    概念/图式/自传因此不会因为"在打游戏"而分裂成另一个世界。
    """
    wid = str(k.kv_get("world.id") or DEFAULT_WORLD) or DEFAULT_WORLD
    if wid not in REGISTRY:
        raise RuntimeError(f"未知世界 {wid!r}：worlds/ 下没有登记这个世界")
    return wid


def _load(wid: str):
    return importlib.import_module(f"{__package__}.worlds.{REGISTRY[wid]}")


def load(wid: str):
    """按世界 id 加载对应 worlds/<file>.py 模块（统一动态加载入口）。"""
    return _load(wid)


def current(k):
    """当前世界模块（worlds/<file>.py）。"""
    return _load(current_id(k))


def _w(k=None):
    return current(k) if k is not None else _load(DEFAULT_WORLD)


# ───────────────────────── 现状 ─────────────────────────
def status(k) -> dict:
    return current(k).status(k)


def read(k, topic: str):
    return current(k).read(k, topic)


def count(k, days: int = 1) -> dict:
    return current(k).count(k, days)


def current_activity(k):
    return current(k).current_activity(k)


# ───────────────────────── 事件 ─────────────────────────
def event_text(op: str, d: dict, k=None) -> str:
    return _w(k).event_text(op, d)


def events(k, since_id: int = 0, limit: int = 50) -> list[dict]:
    return current(k).events(k, since_id, limit)


def event_feel(k, event_id: int):
    return current(k).event_feel(k, event_id)


def event_params(d: dict, k=None) -> dict:
    return _w(k).event_params(d)


def event_result(d: dict, k=None):
    return _w(k).event_result(d)


def activity_events(k, limit: int = 300) -> list[dict]:
    return current(k).activity_events(k, limit)


# ───────────────────────── 选择 ─────────────────────────
def affordances(k) -> list[dict]:
    """此刻能做什么（只枚举，不决定）。心智只选择 id 或 None。"""
    return current(k).affordances(k)


def outcomes(k, limit: int = 50) -> list[dict]:
    return current(k).outcomes(k, limit)


def apply(k, affordance_id: str, **kwargs) -> dict:
    """执行一条 affordance（选择→执行）。心智只给 id，世界负责怎么执行。"""
    return current(k).apply(k, affordance_id, **kwargs)


# ───────────────────────── 复盘 ─────────────────────────
def review(k):
    return current(k).review(k)


def attribution(k, min_events: int = 6, min_bucket: int = 2):
    return current(k).attribution(k, min_events, min_bucket)


def trade_count(k, days: int = 1) -> dict:
    return current(k).trade_count(k, days)


def decision_ops(k=None) -> tuple:
    return _w(k).decision_ops()


def decision_params(k=None) -> tuple:
    return _w(k).decision_params()


def param_format(name: str, v, k=None) -> str:
    """参数值格式化：世界定义了就用世界的（farm 的「3号地」「浇过」），
    否则 str(v)。"""
    fn = getattr(_w(k), "param_format", None)
    if callable(fn):
        return fn(name, v)
    return str(v)


def act_label(act: str, k=None) -> str:
    """动作 → 人话：读世界的 _ACT_LABELS；键取冒号前的动作名
    （aid 常带参数后缀，如 place:12,8 → place）。"""
    tbl = getattr(_w(k), "_ACT_LABELS", {})
    return tbl.get(str(act).split(":", 1)[0], str(act))


def param_label(name: str, k=None) -> str:
    """参数名 → 人话：读世界的 _PARAM_LABELS 表。"""
    return getattr(_w(k), "_PARAM_LABELS", {}).get(name, name)


def label(activity: str, k=None) -> str:
    """活动 → 心智层能自然说出的词：_LABELS（活动级）优先，_ACT_LABELS 兜底。"""
    mod = _w(k)
    tbl = getattr(mod, "_LABELS", None) or getattr(mod, "_ACT_LABELS", {})
    return tbl.get(str(activity).split(":", 1)[0], str(activity or ""))


def action_values(k, state: str) -> dict:
    return current(k).action_values(k, state)


def param_values(k, state: str, name: str) -> dict:
    return current(k).param_values(k, state, name)


def param_values_all(k, name: str) -> dict:
    return current(k).param_values_all(k, name)


# ───────────────────────── 运行 ─────────────────────────
def on(k) -> bool:
    """当前世界开不开。"""
    return bool(current(k).on(k))


def beat(k) -> dict:
    """当前世界的一拍。常驻循环只调这个，不认识任何世界的开关名。"""
    return current(k).beat(k)


def fund(k, amount: float, kind: str = "gift") -> dict:
    """转账：kind="gift" 是给，"loan" 是借（世界自己决定怎么记账）。"""
    return current(k).fund(k, amount, kind=kind)


def origin_story(k) -> list[tuple[str, int]]:
    return current(k).origin_story(k)


def unit(k) -> str:
    """这个世界的记账单位名（便宜接口：不触发任何网络）。"""
    return str(current(k).CURRENCY)


def speak_note(k, text: str, kind: str | None = None) -> dict:
    """可选的"笔记"出口：世界如果有应用界面，就把他说的话落进去。

    可选接口（不在 INTERFACE 必需清单里）：没有这个出口的世界返回 skipped，
    不算错——笔记是锦上添花。

    去重（无条件）：同一文本（去掉所有空白
    字符后精确相等）600 秒内只落一条，重复调用返回 {"ok": True,
    "skipped": "dedup"}；不同文本不受影响。为什么：线上 dungeon.notes 曾
    每 5 秒追加一条同文本（「我正忙着『维持运转：心跳与索引就绪』」），
    把真笔记淹了。

    叙事纪律（写给将来的调用方）：笔记只写**事实**，不硬安情绪——
    「这几步我在两格之间来回」可以说，「我很沮丧」不行；情绪该由情绪层
    自己判，笔记里安上去的情绪是假的。
    """
    mod = current(k)
    fn = getattr(mod, "speak_note", None)
    if not callable(fn):
        return {"skipped": "这个世界没有笔记出口"}
    import json as _json
    import time as _time
    dedup_key = "".join(str(text).split())     # 去空白：只比内容，不比排版
    now_ts = _time.time()
    try:
        recent = _json.loads(k.kv_get(_NOTE_DEDUP_STATE) or "{}")
    except Exception:
        recent = {}
    recent = {t: float(ts) for t, ts in recent.items()
              if now_ts - float(ts or 0) < NOTE_DEDUP_WINDOW}
    if dedup_key in recent:
        return {"ok": True, "skipped": "dedup"}
    r = fn(k, text, kind=kind) or {}
    if r.get("ok"):
        recent[dedup_key] = now_ts
        try:
            k.kv_set(_NOTE_DEDUP_STATE,
                     _json.dumps(recent, ensure_ascii=False))
        except Exception:
            pass
    return r


# ───────────────────────── 词表 ─────────────────────────
def topics(k=None) -> dict:
    """话题表：读世界的 TOPICS 常量（浅拷贝，外部改不动原表）。"""
    tbl = getattr(_w(k), "TOPICS", {})
    return {t: dict(spec) for t, spec in tbl.items()}


def topic_marks(k=None) -> tuple:
    """全部话题触发词的并集（按声明顺序，去重）。"""
    out = []
    for spec in getattr(_w(k), "TOPICS", {}).values():
        for m in spec.get("marks", ()):
            if m not in out:
                out.append(m)
    return tuple(out)


def _vocab_from(mod) -> tuple:
    """词表拼装的唯一实现：世界自定义函数优先（trading/farm），
    否则 话题触发词 + 动作标签 + EXTRA_VOCAB 通用拼装。"""
    fn = getattr(mod, "vocabulary", None)
    if callable(fn):
        return fn()
    words = set()
    for spec in getattr(mod, "TOPICS", {}).values():
        words |= set(spec.get("marks", ()))
    words |= set(getattr(mod, "_ACT_LABELS", {}).values())
    words |= set(getattr(mod, "EXTRA_VOCAB", ()))
    return tuple(sorted(words))


def vocabulary(k=None) -> tuple:
    """世界词表（当前世界）。用途：判断"这句话是不是在问我的世界"
    （explain 领域隔离）——只做成员判断，顺序无关。"""
    return _vocab_from(_w(k))


def vocab_of(wid: str) -> tuple:
    """按世界 id 取词表（life.domains 的多世界聚合用；k=None 的词表类
    调用读默认世界，多世界聚合必须按 id 显式取）。"""
    return _vocab_from(_load(wid))


# ───────────────────────── 接口面 ─────────────────────────

# 统一契约（2026-11-28）后接口面的检查尺：收敛型接口在派发器上（读世界
# 常量表），世界侧只需声明表；实现型接口仍在世界模块。
CONVERGED_TABLES = {
    "topics": "TOPICS", "topic_marks": "TOPICS",
    "act_label": "_ACT_LABELS", "label": "_ACT_LABELS",
    "param_label": "_PARAM_LABELS",
    "param_format": None,               # 通用 str(v) 兜底，恒可用
    "vocabulary": None,                 # 通用拼装兜底，恒可用
}


def implements(k, fn: str) -> bool:
    """接口 fn 在当前世界"在不在"的标准答案（测试与运行时共用一把尺）。

      · 查表型：派发器可调 且 世界声明了对应常量表（或世界保留了自定义函数）；
      · 通用兜底型（param_format/vocabulary）：派发器可调即可——str(v)/
        话题词拼装对任何世界恒可用；
      · 实现型：世界模块自己实现。
    """
    mod = current(k)
    if fn in CONVERGED_TABLES and callable(globals().get(fn)):
        t = CONVERGED_TABLES[fn]
        if t is None:
            return True
        return hasattr(mod, t) or callable(getattr(mod, fn, None))
    return callable(getattr(mod, fn, None))
# 缺省世界的常量，原样再导出（向后兼容：老代码与测试直接读 world.CURRENCY 等）。
# 多世界部署时不要读这些——用带 k 的函数。
from .worlds.trading import ACTIVITIES, CURRENCY, FEEL, FEEL_SCALE, TOPICS  # noqa: E402,F401

# 分派器对外暴露的接口（方案 5.1 "测接口面"用：数得清、可冻结）
INTERFACE = (
    "status", "read", "count", "current_activity",
    "event_text", "events", "event_feel", "event_params", "event_result",
    "activity_events", "affordances", "outcomes", "apply",
    "review", "attribution", "trade_count", "decision_ops", "decision_params",
    "param_format", "act_label", "param_label", "label",
    "action_values", "param_values", "param_values_all",
    "on", "beat", "fund", "origin_story", "unit", "speak_note",
    "topics", "topic_marks", "vocabulary",
    "current", "current_id",
)
