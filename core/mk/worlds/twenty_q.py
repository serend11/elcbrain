"""二十问（twenty_q）—— 文本/博弈类游戏（2026-11-30）。

玩法：系统心里想一个词（内置词表，按层级分具体/中间/抽象三档），
他的决策层提问 = `q:<属性>`（20 个属性维度：会动吗/能吃吗/比房子大吗…），
系统答 是/否/未知；也可以 `guess:<词>` 猜词。在问数限制内猜中 = 成功。
难度：关数升 → 词更抽象（层级池上移）、问数限制 20 → 12。
规矩：物理在这里，策略不在这里——问什么、何时猜，由他的决策层。
"""
from __future__ import annotations

import hashlib as _hl
import json
import random

from ..util import now

CURRENCY = "经验"
TOPICS = {
    "twentyq_run": {"kind": "activity", "label": "二十问", "marks": ()},
}

STATE_KEY = "twentyq.state"

# ── 20 个属性维度 ──
ATTRS = [
    ("alive", "它是活的吗"), ("animal", "它是动物吗"), ("plant", "它是植物吗"),
    ("food", "它能吃吗"), ("moves", "它会动吗"), ("fly", "它会飞吗"),
    ("water", "它生活在水里吗"), ("bigger_house", "它比房子大吗"),
    ("pocket", "它能装进口袋吗"), ("manmade", "它是人造的吗"),
    ("metal", "它主要含金属吗"), ("electric", "它用电吗"),
    ("wear", "它能穿在身上吗"), ("tool", "它算一种工具吗"),
    ("round", "它大致是圆的吗"), ("indoor", "它通常在室内吗"),
    ("paper", "它和纸有关吗"), ("sound", "它会发声吗"),
    ("daily", "你每天都用到它吗"), ("pricey", "它通常比一顿饭贵吗"),
]

# ── 词表：tier 0 具体 / 1 中间 / 2 抽象；T=真 F=假 U=未知 ──
# 每词给"真属性集 / 未知属性集"，其余为假。
WORDS = {
    # tier 0 具体
    "猫":    (0, ["alive", "animal", "moves", "pocket", "daily", "sound"], ["fly", "pricey"]),
    "金鱼":  (0, ["alive", "animal", "moves", "water", "pocket"], ["fly", "wear"]),
    "苹果":  (0, ["food", "plant", "round", "pocket", "daily"], ["animal", "electric"]),
    "雨伞":  (0, ["manmade", "pocket", "indoor", "daily"], ["alive", "food"]),
    "锤子":  (0, ["manmade", "metal", "tool", "pocket"], ["alive", "food"]),
    "椅子":  (0, ["manmade", "indoor", "daily"], ["alive", "food", "pocket"]),
    "水杯":  (0, ["manmade", "pocket", "indoor", "daily", "round"], ["alive", "food"]),
    "报纸":  (0, ["manmade", "paper", "pocket", "daily"], ["alive", "electric"]),
    # tier 1 中间
    "自行车": (1, ["manmade", "metal", "moves", "daily", "pricey"], ["alive", "fly"]),
    "钢琴":  (1, ["manmade", "sound", "indoor", "pricey"], ["alive", "pocket"]),
    "冰箱":  (1, ["manmade", "electric", "indoor", "daily", "metal"], ["alive", "pocket"]),
    "鲸鱼":  (1, ["alive", "animal", "moves", "water", "bigger_house"], ["pocket", "manmade"]),
    "热气球": (1, ["manmade", "fly", "bigger_house", "pricey"], ["alive", "pocket"]),
    "微波炉": (1, ["manmade", "electric", "indoor", "daily"], ["alive", "pocket"]),
    "古树":  (1, ["alive", "plant", "bigger_house"], ["pocket", "manmade"]),
    "乐器":  (1, ["manmade", "sound", "tool"], ["alive", "food"]),
    # tier 2 抽象
    "时间":  (2, ["daily", "sound"], ["alive", "food", "pocket", "round"]),
    "梦想":  (2, [], ["alive", "food", "metal", "wear", "round"]),
    "友谊":  (2, [], ["alive", "manmade", "electric", "round", "pocket"]),
    "记忆":  (2, ["paper"], ["alive", "food", "fly", "water"]),
    "音乐":  (2, ["sound", "daily"], ["alive", "food", "round"]),
    "勇气":  (2, [], ["alive", "manmade", "pocket", "electric"]),
    "网络":  (2, ["electric", "daily"], ["alive", "plant", "round"]),
    "运气":  (2, [], ["alive", "manmade", "pocket", "sound"]),
}


def _limit(stage: int) -> int:
    return max(12, 21 - stage)                    # 1关=20 … 9关+=12


def _tier_for(stage: int) -> int:
    if stage <= 6:
        return 0
    if stage <= 12:
        return 1
    return 2


def _new_state(k) -> dict:
    from ..stages import attempt, state, stage_params
    st = state(k, "twentyq")
    tier = _tier_for(st["stage"])
    pool = [w for w, (t, _, _) in WORDS.items() if t == tier] or list(WORDS)
    target = random.choice(pool)
    return {"target": target, "pool": pool, "tier": tier,
            "asked": 0, "limit": _limit(st["stage"]),
            "asked_attrs": [], "guesses": [],
            "stage": st["stage"], "round": st["round"], "at": now()}


def _load(k):
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def on(k) -> bool:
    raw = k.kv_get("twentyq.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "twentyq.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def _vec(word: str) -> dict:
    trues, unknowns = WORDS[word][1], WORDS[word][2]
    return {key: (True if key in trues else (None if key in unknowns else False))
            for key, _ in ATTRS}


def _finish(k, st: dict, won: bool, result: str) -> dict:
    from ..stages import attempt, report
    rep = report(k, "twentyq", won)
    for _ in range(8):
        st2 = _new_state(k)
        sig = _hl.md5(json.dumps([st2["target"], st2["pool"]], sort_keys=True)
                      .encode()).hexdigest()
        if attempt(k, "twentyq", sig)["sig_ok"]:
            break
    _save(k, st2)
    return {"ok": True, "affordance": "guess", "result": result,
            "won": won, "run_done": True, "stage": rep["stage"],
            "wins": rep["wins"], "fails": rep["fails"]}


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _save(k, _new_state(k))
        st = _load(k)
    base, _, arg = aid.partition(":")
    if base == "q":
        key = arg
        if key not in {a for a, _ in ATTRS}:
            return {"ok": False, "why": "没有这个属性"}
        if key in st["asked_attrs"]:
            return {"ok": False, "why": "这个属性已经问过了"}
        st["asked_attrs"].append(key)
        st["asked"] += 1
        v = _vec(st["target"]).get(key)
        ans = "是" if v is True else ("否" if v is False else "不确定")
        result = f"问「{dict(ATTRS)[key]}？」——系统答：{ans}"
        if st["asked"] >= st["limit"]:
            return _finish(k, st, False, result + "；问数已达上限，没猜中，失败")
        _save(k, st)
        return {"ok": True, "affordance": aid, "result": result,
                "asked": st["asked"], "limit": st["limit"]}
    if base == "guess":
        word = arg.strip()
        st["asked"] += 1
        if word == st["target"]:
            return _finish(k, st, True,
                           f"猜中了！答案就是「{word}」（用了 {st['asked']} 次提问）")
        st["guesses"].append(word)
        result = f"猜「{word}」——不对。"
        if st["asked"] >= st["limit"]:
            return _finish(k, st, False, result + "；次数用尽，失败")
        _save(k, st)
        return {"ok": True, "affordance": aid, "result": result,
                "asked": st["asked"], "limit": st["limit"]}
    return {"ok": False, "why": f"未知动作 {aid}"}


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    asked = set(st["asked_attrs"])
    affs = [{"id": f"q:{key}", "kind": "提问", "gain": 0.5, "why": q}
            for key, q in ATTRS if key not in asked]
    affs += [{"id": f"guess:{w}", "kind": "猜词", "gain": 0.7, "why": f"猜答案是「{w}」"}
             for w in st["pool"]]
    return affs


def _plan_err(k, where: str, e) -> None:
    """规划异常留痕（不吞）：journal 里能看见 twentyq_plan_error。"""
    try:
        k._journal("twentyq_plan_error", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:                                  # noqa: BLE001
        pass


def _split_gain(words: list[str], key: str) -> tuple[float, int, int]:
    """候选词在属性 key 上的是/否分布 → (均衡度 0..1, 是数, 否数)。

    词表是公开知识；这里只按候选词自身的属性向量算切分，
    不读隐藏的 target。unknown 不计入分母（问了也得不到信息）。
    """
    yes = no = 0
    for w in words:
        v = _vec(w).get(key)
        if v is True:
            yes += 1
        elif v is False:
            no += 1
    tot = yes + no
    if tot == 0:
        return 0.0, yes, no
    return 2.0 * min(yes, no) / tot, yes, no


def plan(k, *, budget: int = 20000) -> dict | None:
    """按候选池信息增益选问题（纯只读）。

    候选池 = 状态 pool 里、与**已公开回答**（status 的 qa）一致的词
    （词表公开；不读隐藏答案本身）。选能把池子切成最接近两半的属性；
    池里只剩一个词才直接猜。没有候选池时退回 affordance 的 gain。
    返回 {"aid","score","why","nodes"}；aid 一定在 affordances() 中；
    无局面/无问可问/超预算 → None。
    """
    try:
        return _plan(k, int(budget))
    except Exception as e:                                  # noqa: BLE001
        _plan_err(k, "plan", e)
        return None


def _plan(k, budget: int) -> dict | None:
    if budget <= 0:
        return None
    st = _load(k)
    if not st:
        return None
    affs = affordances(k)
    ids = {a["id"] for a in affs}
    asked = set(st.get("asked_attrs") or [])
    base_pool = [w for w in (st.get("pool") or []) if w in WORDS]
    qa = (status(k).get("qa") or {}) if st.get("target") in WORDS else {}
    pool = []
    for w in base_pool:
        vec = _vec(w)
        ok = True
        for key, ans in qa.items():
            v = vec.get(key)
            if ((ans == "是" and v is not True)
                    or (ans == "否" and v is not False)
                    or (ans == "不确定" and v is not None)):
                ok = False
                break
        if ok:
            pool.append(w)
    if not pool:                            # 线索与词表不一致：退回全池
        pool = base_pool
    open_attrs = [key for key, _ in ATTRS
                  if key not in asked and f"q:{key}" in ids]
    nodes = max(1, len(base_pool)) * max(1, len(open_attrs))
    if nodes > budget:
        return None
    if len(pool) == 1 and f"guess:{pool[0]}" in ids:
        return {"aid": f"guess:{pool[0]}", "score": 1.0,
                "why": "deduce:only-candidate", "nodes": nodes}
    best = None
    for i, (key, _q) in enumerate(ATTRS):
        if key not in open_attrs:
            continue
        gain, yes, no = _split_gain(pool, key)
        rank = (gain, yes + no, -i)                # 均衡 > 覆盖 > 维度顺序
        if best is None or rank > best[0]:
            best = (rank, key, yes, no)
    if best is not None and best[0][0] > 0:
        rank, key, yes, no = best
        return {"aid": f"q:{key}", "score": round(rank[0], 3),
                "why": f"infogain:split({yes}/{no})", "nodes": nodes}
    if not base_pool and affs:                     # 没候选池：按 affordance 的 gain
        top = max(affs, key=lambda a: float(a.get("gain") or 0.0))
        return {"aid": top["id"],
                "score": round(float(top.get("gain") or 0.0), 3),
                "why": "infogain:affordance-gain", "nodes": nodes}
    # 剩下的候选彼此不可区分（或问题用尽）：不瞎猜，交给上层探索
    return None


def status(k) -> dict:
    st = _load(k) or {}
    asked = {}
    vec = _vec(st["target"]) if st else {}
    for key in st.get("asked_attrs") or []:
        v = vec.get(key)
        asked[key] = "是" if v is True else ("否" if v is False else "不确定")
    return {"stage": st.get("stage"), "asked": st.get("asked"),
            "limit": st.get("limit"), "tier": st.get("tier"),
            "qa": asked, "guesses": st.get("guesses", []),
            "pool": st.get("pool", [])}


def current_activity(k) -> str:
    return f"在玩二十问（第 {(_load(k) or {}).get('stage', 1)} 关）"


def decision_ops() -> list[str]:
    return [f"q:{key}" for key, _ in ATTRS[:6]] + ["guess:猫"]


_ACT_LABELS = {"q": "提问", "guess": "猜词"}


def act_label(act: str) -> str:
    return _ACT_LABELS.get(str(act).split(":", 1)[0], str(act))


def render_svg(st: dict) -> str:
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 240" '
             'width="420" height="240">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    if st:
        parts.append(f'<text x="16" y="26" font-size="13" fill="#8fd3ff">'
                     f'二十问（第 {st.get("stage", 1)} 关，'
                     f'已问 {st.get("asked", 0)}/{st.get("limit", 20)}）</text>')
        vec = _vec(st.get("target", "猫")) if st.get("target") in WORDS else {}
        y = 50
        for key in st.get("asked_attrs") or []:
            v = vec.get(key)
            ans = "是" if v is True else ("否" if v is False else "?")
            q = dict(ATTRS).get(key, key)
            col = "#7ee787" if v is True else ("#ff7b72" if v is False else "#d8b4fe")
            parts.append(f'<text x="20" y="{y}" font-size="11" fill="#e8e8f0">{q}？</text>')
            parts.append(f'<text x="240" y="{y}" font-size="11" fill="{col}">{ans}</text>')
            y += 18
        if st.get("guesses"):
            parts.append(f'<text x="20" y="{y + 8}" font-size="11" fill="#ff7b72">'
                         f'猜过：{"、".join(st["guesses"][-6:])}</text>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='twentyq', label_cn='20问')
