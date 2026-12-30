"""通用棋类规则卡（2026-12-06）—— 把“规则”变成数据，而不是再写一个世界。

为什么需要
----------
用户问：只告诉他“这是围棋”，他能不能自己上网找规则然后下？
答：缺的不是浏览器，也不是记忆，而是**把语言里的规则变成可执行结构**。
本模块定义那张可执行结构（规则卡）：棋盘、棋子、轮次、着法、提子、
终局、计分。一个通用引擎（rule_engine.py）吃所有卡；围棋、黑白棋、
任何“落子类”棋都只是卡的内容。

纪律
----
- 规则卡是**数据**（kv 里的 JSON），不是围棋专用代码；
- 卡的字段必须能由 rule_compile 从文本里抽取；
- 抽不到就留默认值并进 `missing`，由验证环（rule_engine.verify_card）
  和实际对局去修正——不假装知道。
"""
from __future__ import annotations

import json
from .util import now

CARDS_KEY = "rulecard.cards"      # {"围棋": {...}, "黑白棋": {...}}
ACTIVE_KEY = "rulecard.active"    # 当前激活的游戏名

# 编译卡必须抽到的核心槽：缺一个就不许下（默认值只能当占位，不能当规则）。
# 冲突也按这张表判：在这张表上的槽说法不一 = 没搞懂，不许挑一个当事实。
CORE_SLOTS = ("board_size", "move", "capture", "score", "pass", "suicide")


def blank(name: str = "", *, rows: int = 9, cols: int = 9) -> dict:
    """一张最小可玩的规则卡：落子 + 无气提子 + 禁止自杀 + 两停终局。"""
    return {
        "version": 1,
        "game": str(name or "").strip(),
        "name": str(name or "").strip(),
        "board": {"rows": int(rows), "cols": int(cols),
                  "topology": "grid", "points": "intersection"},
        "players": 2,
        "turn": {"start": 1, "alternate": True},
        "move": {"type": "place", "target": "empty",
                 "capture": "group_no_liberties",
                 "suicide": False, "pass": True, "ko": "simple"},
        "terminal": {"two_passes": True, "board_full": True},
        "score": {"type": "area", "komi": 0.0},
        "source": {"urls": [], "queries": [], "learned_at": ""},
        "confidence": 0.0,
        "missing": [],
        # 学习回路：被经验质疑的槽、被类比补上的假设、复核历史
        "doubts": {},
        "suspect": False,
        "revisions": [],
        "analogies": [],
        "assumed": [],
        # 多来源说法不一（rule_review.find_conflicts 写）：这些槽没搞懂
        "conflicts": {},
    }


def normalize(card: dict) -> dict:
    """补默认值并夹到合法范围；不认识的字段原样保留（可扩展）。"""
    if not isinstance(card, dict):
        card = {}
    base = blank(str(card.get("name") or card.get("game") or ""))
    out = dict(base)
    out.update({k: v for k, v in card.items() if v is not None})
    # board
    b = dict(base["board"])
    b.update(card.get("board") or {})
    try:
        b["rows"] = max(2, min(25, int(b.get("rows") or 9)))
        b["cols"] = max(2, min(25, int(b.get("cols") or 9)))
    except (TypeError, ValueError):
        b["rows"] = b["cols"] = 9
    b["topology"] = str(b.get("topology") or "grid")
    b["points"] = str(b.get("points") or "intersection")
    out["board"] = b
    # move
    m = dict(base["move"])
    m.update(card.get("move") or {})
    m["type"] = str(m.get("type") or "place")
    m["capture"] = str(m.get("capture") or "none")
    m["ko"] = str(m.get("ko") or "none")
    m["suicide"] = bool(m.get("suicide"))
    m["pass"] = bool(m.get("pass", True))
    out["move"] = m
    # terminal / score / turn
    t = dict(base["terminal"])
    t.update(card.get("terminal") or {})
    out["terminal"] = t
    s = dict(base["score"])
    s.update(card.get("score") or {})
    try:
        s["komi"] = float(s.get("komi") or 0.0)
    except (TypeError, ValueError):
        s["komi"] = 0.0
    s["type"] = str(s.get("type") or "area")
    out["score"] = s
    tn = dict(base["turn"])
    tn.update(card.get("turn") or {})
    out["turn"] = tn
    try:
        out["players"] = max(2, min(4, int(out.get("players") or 2)))
    except (TypeError, ValueError):
        out["players"] = 2
    out["game"] = str(out.get("game") or out.get("name") or "").strip()
    out["name"] = str(out.get("name") or out.get("game") or "").strip()
    src = dict(base["source"])
    src.update(card.get("source") or {})
    out["source"] = src
    try:
        out["confidence"] = max(0.0, min(1.0, float(out.get("confidence") or 0.0)))
    except (TypeError, ValueError):
        out["confidence"] = 0.0
    miss = out.get("missing") or []
    out["missing"] = [str(x) for x in miss if str(x)]
    # 学习回路（2026-12-06）：卡不再冻结——经验会质疑它、类比会补它、
    # 复核会改它。这些字段由 rule_review / rule_learn 维护。
    doubts = out.get("doubts") or {}
    out["doubts"] = ({str(a): int(b) for a, b in doubts.items()
                       if isinstance(doubts, dict) and _is_int(b)}
                      if isinstance(doubts, dict) else {})
    out["suspect"] = bool(out.get("suspect"))
    revs = out.get("revisions") or []
    out["revisions"] = [x for x in revs if isinstance(x, dict)][-20:]
    ans = out.get("analogies") or []
    out["analogies"] = [x for x in ans if isinstance(x, dict)][-10:]
    assumed = out.get("assumed") or []
    out["assumed"] = [str(x) for x in assumed if str(x)]
    conf = out.get("conflicts") or {}
    out["conflicts"] = ({str(a): list(b) for a, b in conf.items()
                         if isinstance(conf, dict) and isinstance(b, (list, tuple))}
                        if isinstance(conf, dict) else {})
    return out


def _is_int(v) -> bool:
    try:
        int(v)
        return True
    except (TypeError, ValueError):
        return False


def validate(card: dict) -> list[str]:
    """返回阻塞“能不能下”的问题；空 list = 可下。"""
    c = normalize(card)
    bad = []
    miss = [m for m in (c.get("missing") or []) if m in CORE_SLOTS]
    if miss:
        bad.append("规则没抽全：" + "、".join(miss))
    conf = [m for m in (c.get("conflicts") or {}) if m in CORE_SLOTS]
    if conf:
        bad.append("多个来源说法不一（" + "、".join(conf) + "），先复核")
    if c.get("suspect"):
        bad.append("这张卡被经验质疑过（" +
                   "、".join(sorted(c.get("doubts") or {})) + "），先复核")
    if not c["game"]:
        bad.append("缺游戏名")
    if c["move"]["type"] not in ("place",):
        bad.append(f"暂不支持的着法类型 {c['move']['type']}")
    if c["board"]["rows"] < 2 or c["board"]["cols"] < 2:
        bad.append("棋盘太小")
    if c["move"]["capture"] not in ("none", "group_no_liberties"):
        bad.append(f"暂不支持的提子规则 {c['move']['capture']}")
    if c["score"]["type"] not in ("area", "territory", "capture", "none"):
        bad.append(f"暂不支持的计分 {c['score']['type']}")
    if c["players"] != 2:
        bad.append("目前只支持两人棋")
    return bad


def _cards(k) -> dict:
    try:
        d = json.loads(k.kv_get(CARDS_KEY) or "{}")
        return d if isinstance(d, dict) else {}
    except Exception:                                      # noqa: BLE001
        return {}


def save_card(k, card: dict) -> dict:
    c = normalize(card)
    c["source"] = dict(c.get("source") or {})
    if not c["source"].get("learned_at"):
        c["source"]["learned_at"] = now()
    cards = _cards(k)
    cards[c["game"]] = c
    k.kv_set(CARDS_KEY, json.dumps(cards, ensure_ascii=False))
    return c


def get_card(k, name: str) -> dict | None:
    c = _cards(k).get(str(name or "").strip())
    return normalize(c) if isinstance(c, dict) else None


def all_cards(k) -> dict:
    return {name: normalize(c) for name, c in _cards(k).items()
            if isinstance(c, dict)}


def activate(k, name: str) -> bool:
    if get_card(k, name) is None:
        return False
    k.kv_set(ACTIVE_KEY, str(name).strip())
    return True


def active_name(k) -> str:
    return str(k.kv_get(ACTIVE_KEY) or "").strip()


def active_card(k) -> dict | None:
    name = active_name(k)
    return get_card(k, name) if name else None
