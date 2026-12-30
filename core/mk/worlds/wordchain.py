"""文字接龙世界（2026-11-28，批次四）—— 用他读过的词，一句接一句地玩。

规则只有一条：接龙词的首字 = 链尾词的尾字。词从**他库里的中文词块**现算
（最近 300 条 raw，2–4 字滑窗），不足时用一个小的兜底词表（成语/常用词）。
兜底表是游戏的公共词库，不是 DNA、不是性格，也不联网。

对手用同一个词源接：找不到就如实判负/认输，**不许编词**。他接不上也如实
记负——这正是"诚实门"在游戏里的样子。

文献依据：
  · Tomasello 2003, Constructing a Language —— 构式与词块：语言能力长在
    可复用的词块上，不是长在抽象规则里；
  · Bicknell & Levy 2009, A model of lexical prediction during reading
    （接龙式语言游戏的预测）—— 听见链尾就会预测下一个词，接不上就是
    预测落空，不是作弊。

存储：kv `wordchain.state`、`wordchain.on`（默认 0）、`game.score.wordchain`。
记分只进记分板（life.scoreboard），绝不进钱包/房租。
"""
from __future__ import annotations

import json
import random
import re

from ..util import now

try:                                  # 作为 core.* 导入（正常运行）
    from core.world.action import declare, lookup
except ImportError:                   # 测试里 core/ 直接在 sys.path 上，顶层包是 mk
    from world.action import declare, lookup

# 接一个词 = 在链尾新增一个词实体（place），位置按链内下标（coord）理解。
# 词本身没有数字，arg1 默认 0；链尾位置由适配层在组 sem 时补。
declare("wordchain", "link", "place", "coord")


def semantics(aid: str):
    """wordchain 动作 id → ActionSem。"""
    return lookup("wordchain", aid)


CURRENCY = "词"
ACTIVITIES = ("link",)

TOPICS = {
    "condition": {"label": "接龙",
                  "marks": ("接龙", "词链", "链尾", "接不上", "轮到")},
    "resource": {"label": "得分",
                 "marks": ("接龙得分", "接了几个", "记分", "赢了几局")},
    "activity": {"label": "玩词",
                 "marks": ("玩词", "接龙", "来一局", "接一个")},
}

STATE_KEY = "wordchain.state"
ON_KEY = "wordchain.on"
SCORE_KEY = "game.score.wordchain"
SEED_KEY = "wordchain.seed"
NOTES_KEY = "wordchain.notes"
NOTES_LIMIT = 4000

WIN_LEN = 8                 # 链长到 8 就收一局（防止无限接）
WIN_BONUS = 5               # 赢一局额外 +5；每接一个 +1
RAW_LIMIT = 300             # 取最近 300 条 raw 现算词块
POOL_CAP = 600              # 词源上限（够接龙、不拖慢一拍）

_ACT_LABELS = {"link": "接龙", "wait": "想词"}
_PARAM_LABELS = {"word": "词"}
_PARAM_UNITS = {}                     # 词没有单位概念（如实声明空表）
EXTRA_VOCAB = ("链尾", "首字", "尾字", "词块", "接一个", "接不上")

_CJK = re.compile(r"[\u4e00-\u9fff]+")
_WORD_OK = re.compile(r"^[\u4e00-\u9fff]{1,8}$")
_STOP = set("的 了 是 在 我 你 他 她 它 我们 你们 他们 这个 那个 一个 "
            "没有 就是 不是 自己 什么 因为 所以 但是 如果 可以 时候 已经 "
            "还是 一样 这么 那么 怎么 为什么 现在 今天 明天 昨天".split())

# 兜底词库（≤80 词，成语/常用词）。注释写明：这是公共兜底，不是 DNA。
# 选词时刻意留了首尾字可互接，保证空库也能玩起来。
_FALLBACK = (
    "山高水长", "长长久久", "久别重逢", "逢凶化吉", "吉星高照",
    "照猫画虎", "虎头蛇尾", "尾大不掉", "掉以轻心", "心花怒放",
    "放虎归山", "山明水秀", "秀色可餐", "餐风露宿", "风和日丽",
    "丽日蓝天", "天长地久", "久负盛名", "名副其实", "实实在在",
    "在下", "下雨", "雨天", "天空", "空气", "气球", "球鞋", "鞋带",
    "带来", "来回", "回想", "想到", "到底", "底下", "下课", "课本",
    "本领", "领域", "外面", "面条", "条理", "理由", "由来", "来历",
    "历史", "上学", "学习", "习惯", "惯例", "例外", "边疆", "疆域",
    "名字", "字典", "典故", "故而", "而且", "且慢", "慢慢", "漫天",
    "天边", "边界", "定局", "局面", "面貌", "似乎", "呼吸", "吸收",
    "收获", "得知", "知道", "道理", "理智", "智慧", "慧眼", "眼光",
    "光明", "明天", "天晴", "晴朗",
)


# ── 小工具 ──────────────────────────────────────────────────
def _err(k, where: str, e) -> None:
    """异常留痕（不吞）：接龙出错必须能在 journal 里看见。"""
    try:
        k._journal("wordchain_err", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def _journal(k, op: str, after: dict) -> None:
    try:
        k._journal(op, "kv", None, after=after)
    except Exception as e:                                  # noqa: BLE001
        _err(k, f"journal:{op}", e)


def _score(k) -> int:
    try:
        return int(float(k.kv_get(SCORE_KEY) or 0))
    except (TypeError, ValueError) as e:
        _err(k, "score", e)
        return 0


def _set_score(k, v: int) -> None:
    try:
        k.kv_set(SCORE_KEY, str(int(v)))
    except Exception as e:                                  # noqa: BLE001
        _err(k, "set-score", e)


def _add_score(k, n: int) -> None:
    _set_score(k, _score(k) + int(n))


# ── 词源：raw 里的中文词块 → 兜底 ───────────────────────────
def _raw_words(k) -> list[str]:
    """词源（2026-11-28 修）：**概念词 + 兜底词表**，不再对 raw 做 n-gram 切片。

    教训：滑窗切 raw 会产出「事我」「前的事」这种碎片——和 C4 主题词碎片
    同根：切出来的是字符片段，不是词。词的判据应是"他用过的概念"
    （concept 表，归纳出来的真词）而不是"句子里相邻的字"。
    """
    out, seen = [], set()
    # ① 归纳出来的概念词（真词：来自他自己的经历与归纳）
    try:
        for r in k.db.execute(
                "SELECT key FROM concept WHERE length(key) BETWEEN 2 AND 4"):
            w = str(r["key"] or "")
            if w and w not in _STOP and w not in seen:
                seen.add(w)
                out.append(w)
    except Exception as e:                                  # noqa: BLE001
        _err(k, "concept-words", e)
    # ② 兜底词表（常用词/成语，注释已说明是兜底不是 DNA）
    for w in _FALLBACK:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out[:POOL_CAP]


def _pool(k) -> list[str]:
    """词源 = 概念词 + 兜底词表（2026-11-28 修：不切 raw 碎片）。按 raw 行数缓存。"""
    try:
        n = int(k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0])
    except Exception as e:                                  # noqa: BLE001
        _err(k, "pool-count", e)
        n = -1
    cached = getattr(k, "_wc_pool_cache", None)
    if cached and cached[0] == n:
        return cached[1]
    words = _raw_words(k)
    if len(words) < 40:
        # 不足才补兜底：有真实语料时优先用他自己的词。
        have = set(words)
        for w in _FALLBACK:
            if w not in have:
                words.append(w)
                have.add(w)
    setattr(k, "_wc_pool_cache", (n, words))
    return words


def _new_state(k, seed: int | None = None) -> dict:
    """开局：链里先放一个起头词，轮到他接（turn=1）。"""
    if seed is None:
        base = k.kv_get(SEED_KEY)
        if base not in (None, ""):
            try:
                seed = int(base)
            except (TypeError, ValueError) as e:
                _err(k, "seed", e)
                seed = None
    if seed is None:
        import time as _t
        seed = int(_t.time() * 1000) % 100000000
    pool = _pool(k)
    rng = random.Random(int(seed))
    starter = rng.choice(pool) if pool else "山高水长"
    return {"chain": [starter], "turn": 1, "runs": 0, "wins": 0,
            "losses": 0, "draws": 0, "links": 0, "tick": 0,
            "moves": 0, "waits": 0, "seed": int(seed), "last": {}}


def _default_state(seed: int = 0) -> dict:
    return {"chain": [], "turn": 1, "runs": 0, "wins": 0, "losses": 0,
            "draws": 0, "links": 0, "tick": 0, "moves": 0, "waits": 0,
            "seed": int(seed), "last": {}}


def _load(k) -> dict | None:
    try:
        raw = k.kv_get(STATE_KEY)
    except Exception as e:                                  # noqa: BLE001
        _err(k, "load", e)
        return None
    if not raw:
        return None
    try:
        d = json.loads(raw)
    except Exception as e:                                  # noqa: BLE001
        _err(k, "load-json", e)
        return None
    if not isinstance(d, dict):
        return None
    st = _default_state()
    st.update({key: d[key] for key in st if key in d})
    chain = st.get("chain")
    if not (isinstance(chain, list) and chain
            and all(isinstance(w, str) and w for w in chain)):
        st["chain"] = []
    for key in ("turn", "runs", "wins", "losses", "draws", "links",
                "tick", "moves", "waits", "seed"):
        try:
            st[key] = int(st[key])
        except (TypeError, ValueError) as e:
            _err(k, f"load-int:{key}", e)
            st[key] = 0
    if st["turn"] not in (1, 2):
        st["turn"] = 1
    return st


def _save(k, st: dict) -> None:
    try:
        k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))
    except Exception as e:                                  # noqa: BLE001
        _err(k, "save", e)


def _tail(st: dict) -> str:
    chain = st.get("chain") or []
    return chain[-1][-1] if chain and chain[-1] else ""


def _new_starter(k, st: dict) -> str:
    pool = _pool(k)
    if not pool:
        return "山高水长"
    rng = random.Random(int(st.get("seed") or 0) * 31
                        + int(st.get("runs") or 0) * 97 + 7)
    return rng.choice(pool)


def _pick_word(k, st: dict, salt: int = 0) -> str | None:
    """从同一词源里挑一个能以链尾接上的词（优先没出现过的）。"""
    tail = _tail(st)
    if not tail:
        return None
    pool = _pool(k)
    cands = [w for w in pool if w and w[0] == tail]
    if not cands:
        return None
    used = set(st.get("chain") or [])
    fresh = [w for w in cands if w not in used]
    choices = fresh or cands
    rng = random.Random(int(st.get("seed") or 0) * 1000003
                        + int(st.get("tick") or 0) * 131 + salt)
    return rng.choice(choices)


# ── 一局结束、记分、重置 ────────────────────────────────────
def _finish(k, st: dict, outcome: str, reason: str) -> int:
    """收一局：胜 +5（每接一个的 +1 已在落词时入账）→ 留痕 → 换新起头词。

    返回这一局的计分点数（交给 journal/count 现算；记分板读 kv）。
    """
    bonus = WIN_BONUS if outcome == "win" else 0
    if bonus:
        _add_score(k, bonus)
    links = int(st.get("links") or 0)
    st["runs"] = int(st.get("runs") or 0) + 1
    if outcome == "win":
        st["wins"] = int(st.get("wins") or 0) + 1
    elif outcome == "loss":
        st["losses"] = int(st.get("losses") or 0) + 1
    else:
        st["draws"] = int(st.get("draws") or 0) + 1
    points = links + bonus
    _journal(k, "wordchain_run", {
        "result": outcome, "reason": reason, "links": links,
        "points": points, "score_after": _score(k), "runs": st["runs"],
        "chain_len": len(st.get("chain") or []),
        "last": (st.get("chain") or [""])[-1], "at": now()})
    st["chain"] = [_new_starter(k, st)]
    st["turn"] = 1
    st["links"] = 0
    st["moves"] = 0
    st["waits"] = 0
    st["tick"] = int(st.get("tick") or 0)
    st["last"] = {"result": outcome, "reason": reason}
    return points


# ── 契约：常量与现状 ────────────────────────────────────────
def status(k) -> dict:
    st = _load(k)
    sc = _score(k)
    if not st:
        return {"currency": CURRENCY, "balance": 0.0, "equity": 0.0,
                "daily_cost": 0.0, "activities": list(ACTIVITIES),
                "holding": 0, "runs": 0, "tick": 0}
    return {"currency": CURRENCY, "balance": float(sc), "equity": float(sc),
            "daily_cost": 0.0, "activities": list(ACTIVITIES),
            "holding": len(st["chain"]), "runs": st["runs"],
            "wins": st["wins"], "losses": st["losses"], "tick": st["tick"],
            "turn": st["turn"]}


def read(k, topic: str):
    st = _load(k)
    if not st:
        return None
    chain = st.get("chain") or []
    if topic == "condition":
        whose = "轮到你" if st["turn"] == 1 else "轮到对手"
        tail = _tail(st)
        return {"value": f"链长 {len(chain)} · 链尾「{tail}」· {whose}",
                "level": round(min(1.0, len(chain) / float(WIN_LEN)), 3),
                "range": "", "holding": len(chain)}
    if topic == "resource":
        sc = _score(k)
        return {"amount": int(sc), "worth": float(sc), "buffer_days": None}
    if topic == "activity":
        return {"holding": len(chain), "amount": float(_score(k)),
                "unit": CURRENCY}
    return None


def count(k, days: int = 1) -> dict:
    """最近 N 天的局数/胜/净得分——从 journal `wordchain_run` 现算。"""
    from datetime import datetime, timedelta, timezone
    cutoff = (datetime.now(timezone.utc)
              - timedelta(days=max(0.0, float(days)))
              ).isoformat(timespec="seconds")
    try:
        rows = k.db.execute(
            "SELECT after FROM journal WHERE op='wordchain_run' AND at >= ?",
            (cutoff,)).fetchall()
    except Exception as e:                                  # noqa: BLE001
        _err(k, "count", e)
        return {}
    if not rows:
        return {}
    wins, net = 0, 0
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except Exception as e:                              # noqa: BLE001
            _err(k, "count-json", e)
            continue
        if d.get("result") == "win":
            wins += 1
        net += int(d.get("points") or 0)
    return {"rounds": len(rows), "wins": wins, "net": float(net),
            "unit": "局"}


trade_count = count


def current_activity(k):
    st = _load(k)
    if not st:
        return {"activity": "link", "label": _ACT_LABELS["link"],
                "at": "", "detail": "还没开局"}
    return {"activity": "link", "label": _ACT_LABELS["link"],
            "at": now(), "detail": f"链长 {len(st['chain'])}"}


# ── 事件 ────────────────────────────────────────────────────
def event_text(op: str, d: dict) -> str:
    if op == "wordchain_act":
        return (f"接了一个词「{d.get('word', '')}」"
                f"（链尾 {d.get('tail', '')}）：{d.get('result', '')}。")
    if op == "wordchain_run":
        res = {"win": "他赢了", "loss": "他输了", "draw": "收局"}.get(
            d.get("result"), d.get("result") or "结束")
        return (f"一局接龙结束：{res}（{d.get('reason') or ''}），"
                f"共 {d.get('chain_len', 0)} 个词，{int(d.get('points') or 0):+d} 分。")
    if op == "wordchain_err":
        return "接龙里出了点岔子（已记在账上）。"
    return "词链上发生了一件事。"


def _feel(delta: float, why: str) -> dict:
    return {"dv": round(0.4 * min(1.0, abs(delta) / 8.0), 3),
            "da": 0.0, "why": why}


def events(k, since_id: int = 0, limit: int = 50) -> list[dict]:
    try:
        rows = k.db.execute(
            "SELECT id, at, op, after FROM journal WHERE op IN "
            "('wordchain_act','wordchain_run') AND id > ? "
            "ORDER BY id ASC LIMIT ?",
            (int(since_id), int(limit))).fetchall()
    except Exception as e:                                  # noqa: BLE001
        _err(k, "events", e)
        return []
    out = []
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except Exception as e:                              # noqa: BLE001
            _err(k, "events-json", e)
            d = {}
        delta = float(d.get("points") or 0.0)
        out.append({"id": int(r["id"]),
                    "kind": "gain" if delta > 0 else
                            ("cost" if delta < 0 else "flat"),
                    "at": r["at"], "text": event_text(r["op"], d),
                    "data": d, "delta": round(delta, 3),
                    "feel": _feel(delta, "词链上的胜负")})
    return out


def event_feel(k, event_id: int):
    for r in events(k, max(0, int(event_id) - 1), 3):
        if r["id"] == int(event_id):
            return {"id": r["id"], "kind": r["kind"], "at": r["at"],
                    "delta": r["delta"], "feel": r["feel"]}
    return None


def event_params(d: dict) -> dict:
    return {"word": str(d.get("word") or "")}


def event_result(d: dict):
    return d.get("result")


def activity_events(k, limit: int = 300) -> list[dict]:
    try:
        rows = k.db.execute(
            "SELECT id, at, after FROM journal WHERE op='wordchain_act' "
            "ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    except Exception as e:                                  # noqa: BLE001
        _err(k, "activity_events", e)
        return []
    out = []
    for r in reversed(rows):
        try:
            d = json.loads(r["after"] or "{}")
        except Exception as e:                              # noqa: BLE001
            _err(k, "activity_events-json", e)
            d = {}
        out.append({"id": int(r["id"]), "at": r["at"],
                    "activity": "link", "delta": 1.0})
    return out


# ── 选择（只枚举，不决定）────────────────────────────────────
def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    tail = _tail(st)
    used = set(st.get("chain") or [])
    out = []
    for w in _pool(k):
        if len(out) >= 12:
            break
        if w[0] != tail:
            continue
        out.append({"id": f"link:{w}", "kind": "probe", "activity": "link",
                    "label": f"接「{w}」" + ("（用过）" if w in used else ""),
                    "exposure": 0.0, "reversible": 0.0, "latency": 0.0,
                    "info_gain": 0.2})
    out.append({"id": "wait:chain", "kind": "wait", "activity": "link",
                "label": _ACT_LABELS["wait"], "exposure": 0.0,
                "reversible": 1.0, "latency": 0.0})
    return out


def _plan_err(k, where: str, e) -> None:
    """规划路径异常留痕（不吞：plan 出错必须能在 journal 看见）。"""
    try:
        k._journal("wordchain_plan_error", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def plan(k, *, budget: int = 20000) -> dict | None:
    """从状态/词典里挑一个能接上的词（纯只读）。

    规则：候选只取 affordances() 里真实存在的 `link:<词>`；对手能否接上
    由同一词库现算（有没有以该词末字开头的词）。优先让对手接不上，其次
    优先没用过的词。没有可用词时退回 `wait:chain`（合法想词/跳过），
    绝不编造词库之外的成语。无局面/预算耗尽/异常 → None。
    """
    try:
        return _plan(k, int(budget))
    except Exception as e:                                  # noqa: BLE001
        _plan_err(k, "plan", e)
        return None


def _plan(k, budget: int) -> dict | None:
    if budget <= 1:
        return None
    st = _load(k)
    if not st:
        return None
    affs = affordances(k)
    if not affs:
        return None
    aid_set = {a["id"] for a in affs}
    if not st.get("chain"):
        if "wait:chain" in aid_set:
            return {"aid": "wait:chain", "score": 0.1,
                    "why": "wordchain:skip", "nodes": 0}
        return None
    # 词库首字集合：对手能接上的充要条件（对手用同一个词源现算）。
    starts, nodes = set(), 0
    for w in _pool(k):
        nodes += 1
        if nodes > budget:
            return None
        if w:
            starts.add(w[0])
    used = set(st.get("chain") or [])
    best = None
    for rank, a in enumerate(affs):
        aid = a["id"]
        if not aid.startswith("link:"):
            continue
        word = aid.split(":", 1)[1]
        if not word:
            continue
        can_reply = word[-1] in starts
        fresh = word not in used
        key = (0 if not can_reply else 1, 0 if fresh else 1, rank)
        if best is None or key < best[0]:
            best = (key, aid, can_reply, fresh)
    if best is not None:
        _key, aid, can_reply, fresh = best
        if not can_reply:
            return {"aid": aid, "score": 1.0,
                    "why": "wordchain:no-reply",
                    "nodes": nodes + len(affs)}
        return {"aid": aid, "score": 0.7 if fresh else 0.5,
                "why": "wordchain:connect", "nodes": nodes + len(affs)}
    # 没有能接上的词：退回 affordance 提供的合法想词动作（不是编词）。
    if "wait:chain" in aid_set:
        return {"aid": "wait:chain", "score": 0.1,
                "why": "wordchain:skip", "nodes": nodes}
    return None


def outcomes(k, limit: int = 50) -> list[dict]:
    try:
        rows = k.db.execute(
            "SELECT id, at, after FROM journal WHERE op='wordchain_act' "
            "ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    except Exception as e:                                  # noqa: BLE001
        _err(k, "outcomes", e)
        return []
    out = []
    for r in rows:
        try:
            d = json.loads(r["after"] or "{}")
        except Exception as e:                              # noqa: BLE001
            _err(k, "outcomes-json", e)
            d = {}
        out.append({"id": f"act:{d.get('word', '')}",
                    "result": str(d.get("result") or ""), "at": r["at"],
                    "journal_id": int(r["id"])})
    return out


def review(k) -> dict:
    st = _load(k) or {}
    runs = int(st.get("runs") or 0)
    wins = int(st.get("wins") or 0)
    losses = int(st.get("losses") or 0)
    return {"trades": runs, "wins": wins, "losses": losses,
            "win_rate": round(wins / runs, 3) if runs else 0.0,
            "avg_win": float(WIN_BONUS), "avg_loss": 0.0, "worst": 0,
            "summary": (f"接了 {runs} 局，胜 {wins}、负 {losses}；"
                        f"记分 {_score(k)}。"),
            "recent": outcomes(k, 8)}


def attribution(k, min_events: int = 6, min_bucket: int = 2) -> dict:
    """留痕不足 → say=None（不编）；够局数只说账上算得出的胜率。"""
    st = _load(k) or {}
    n = int(st.get("runs") or 0)
    if n < max(int(min_events), 1):
        return {"n": n, "say": None, "factors": [], "basis": []}
    wins = int(st.get("wins") or 0)
    say = (f"我接龙留下 {n} 局的账：赢 {wins} 局、胜率 {wins / n:.0%}。"
           "这是账上算的，不是猜的。")
    return {"n": n, "say": say,
            "factors": [{"name": "win_rate", "best": round(wins / n, 3),
                         "gap": 0.0}], "basis": []}


def decision_ops() -> tuple:
    return ("wordchain_act",)


def decision_params() -> tuple:
    return ()
def action_values(k, state: str) -> dict:
    return {}


def param_values(k, state: str, name: str) -> dict:
    return {}


def param_values_all(k, name: str) -> dict:
    return {}
def on(k) -> bool:
    """这个世界开不开（默认开，与其余世界一致；显式 0/false/off 才关）。

    2026-12-07：原先默认 0，与另外 15 个世界相反——同一器官两种默认。
    """
    raw = k.kv_get(ON_KEY)
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def apply(k, aid: str, **_ignored) -> dict:
    """执行一次接龙：link:<词>。

    规则：首字必须 = 链尾尾字。合法 → 入链（+1 分）→ 对手用同一词源接；
    对手接不上他就赢（+5），链满 8 词收局。非法 → ok=False + why（不抛）。
    """
    st = _load(k)
    if not st:
        st = _new_state(k)
        _save(k, st)
    aid = str(aid or "")
    if aid.split(":", 1)[0] == "wait":
        # 想词：不落词，只让时间走一格（可供性里枚举了它，就要能执行）。
        # 卡死修复（v242）：词源里根本没有能接的词时必须立即判负收局，
        # 否则 wait 永远可达、链尾/词源不变，game_loop 永远等不到 run_done。
        if _pick_word(k, st, salt=11) is None:
            reason = "无词可接"
            points = _finish(k, st, "loss", reason)
            _save(k, st)
            return {"ok": True, "action": "wait", "result": reason,
                    "points": points, "run_done": True, "won": False,
                    "draw": False, "affordance": aid}
        st["waits"] = int(st.get("waits") or 0) + 1
        st["tick"] = int(st.get("tick") or 0) + 1
        if st["waits"] >= 3:
            # 连续想词也收局：有词可接却迟迟不接，同样不能无限等下去。
            reason = "连续想词超限"
            points = _finish(k, st, "loss", reason)
            _save(k, st)
            return {"ok": True, "action": "wait", "result": reason,
                    "points": points, "run_done": True, "won": False,
                    "draw": False, "affordance": aid}
        _save(k, st)
        return {"ok": True, "action": "wait", "result": "想词",
                "run_done": False, "won": False, "draw": False,
                "affordance": aid}
    if not aid.startswith("link:"):
        return {"ok": False, "why": f"不认识的下法 {aid}", "affordance": aid}
    word = aid.split(":", 1)[1].strip()
    if not word:
        return {"ok": False, "why": "没说接什么词", "affordance": aid}
    if not _WORD_OK.match(word):
        return {"ok": False, "why": "只能接 1–8 个汉字", "affordance": aid}
    if st["turn"] != 1:
        return {"ok": False, "why": "还没轮到你", "affordance": aid}
    tail = _tail(st)
    if tail and word[0] != tail:
        return {"ok": False,
                "why": f"接不上：「{word[0]}」≠ 链尾「{tail}」",
                "affordance": aid}
    chain = st["chain"]
    chain.append(word)
    st["links"] = int(st.get("links") or 0) + 1
    st["moves"] = int(st.get("moves") or 0) + 1
    st["tick"] = int(st.get("tick") or 0) + 1
    st["waits"] = 0                        # 接到合法词 → 连续想词计数归零
    st["turn"] = 2
    _add_score(k, 1)                       # 每接一个 +1（记分板，不是钱）
    result, opp, outcome = "继续", None, None
    if len(chain) >= WIN_LEN:
        result, outcome = "链满", "draw"
    else:
        opp_word = _pick_word(k, st, salt=3)
        if opp_word is None:
            result, outcome = "对手接不上", "win"
        else:
            chain.append(opp_word)
            st["tick"] = int(st["tick"]) + 1
            opp = opp_word
            result = "对手接上"
            if len(chain) >= WIN_LEN:
                result, outcome = "链满", "draw"
    st["turn"] = 1
    chain_len = len(chain)
    _journal(k, "wordchain_act", {
        "aid": aid, "word": word, "opp": opp, "tail": tail,
        "result": result, "chain_len": chain_len,
        "tick": int(st["tick"]), "at": now()})
    points = 0
    if outcome:
        points = _finish(k, st, outcome, result)
    _save(k, st)
    return {"ok": True, "action": "link", "word": word, "opp": opp,
            "result": result, "points": points, "run_done": bool(outcome),
            # 与五子棋同修：全局只认 won，缺了它"赢"会被记成失败。
            "won": outcome == "win", "draw": outcome == "draw",
            "chain": list(chain), "affordance": aid}


def beat(k) -> dict:
    """世界的一拍：轮到他时从同一词源挑一个能接的词；接不上如实判负。

    长跑不冻结：链满 8 或一方接不上就收局（runs+1）并换新起头词。
    """
    if not on(k):
        return {"skipped": "wordchain.on=off"}
    st = _load(k)
    if not st or not st.get("chain"):
        st = _new_state(k)
        _save(k, st)
    if st["turn"] != 1:
        st["turn"] = 1
    word = _pick_word(k, st, salt=11)
    if word is None:
        reason = f"接不上链尾「{_tail(st)}」"
        _journal(k, "wordchain_act", {
            "aid": "wait:chain", "word": None, "opp": None,
            "tail": _tail(st), "result": "接不上", "chain_len": len(st["chain"]),
            "tick": int(st["tick"]), "at": now()})
        points = _finish(k, st, "loss", reason)
        _save(k, st)
        return {"tick": st["tick"], "moves": 0, "runs": st["runs"],
                "result": "loss", "reason": reason, "points": points,
                "run_done": True, "won": False}
    r = apply(k, f"link:{word}")
    st2 = _load(k) or st
    return {"tick": int(st2.get("tick") or 0),
            "runs": int(st2.get("runs") or 0),
            "chain_len": len(st2.get("chain") or []),
            "result": r.get("result"), "run_done": r.get("run_done"),
            "won": r.get("won"),
            "act": {"id": f"link:{word}", "ok": r.get("ok"),
                    "why": r.get("why")}}


def fund(k, amount: float, kind: str = "gift") -> dict:
    """接龙不涉及转账：记分不是钱，绝不进钱包。"""
    return {"ok": False, "why": "接龙里没有转账", "amount": amount}


def origin_story(k) -> list[tuple[str, int]]:
    """来历 = 正典四条种子（2026-11-28 用户拍板：只留正典，世界不另讲来历）。"""
    from .. import origin as _origin
    return _origin.seeds(k)


def speak_note(k, text: str, kind=None) -> dict:
    notes = str(k.kv_get(NOTES_KEY) or "")
    try:
        k.kv_set(NOTES_KEY, (notes + f"\n[{now()}] {text}")[-NOTES_LIMIT:])
    except Exception as e:                                  # noqa: BLE001
        _err(k, "speak_note", e)
    return {"ok": True, "n": notes.count("\n") + 1}


def render_svg(st: dict) -> str:
    """实时画面：当前词 + 最近接龙链（监督台卡片用）。"""
    chain = (st.get("chain") or st.get("words") or [])[-6:]
    cur = st.get("current") or st.get("last") or "——"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 160" width="420" height="160">',
             '<rect width="100%" height="100%" fill="#101418"/>']
    parts.append(f'<text x="20" y="40" font-size="20" fill="#ffd166">当前：{cur}</text>')
    for i, w in enumerate(chain):
        parts.append(f'<text x="20" y="{72 + i * 22}" font-size="14" fill="#8ecae6">{i + 1}. {w}</text>')
    if not chain:
        parts.append('<text x="20" y="80" font-size="13" fill="#666">接龙尚未开始</text>')
    parts.append("</svg>")
    return "".join(parts)
