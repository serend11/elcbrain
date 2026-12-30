"""经验修正理解（2026-12-06）—— 让规则卡不再冻结。

为什么需要
----------
只查资料不叫学习。人学会一样东西的关键是：**做错 → 发现自己的理解不对 →
回去重新查证 → 改掉**。此前 `rule_card` 生成后就冻结，`experience` 里
几百手经历和这张卡之间没有任何回路。

本模块提供三件事
----------------
1. `observe`：把对局里的**反常**记成对卡某条规则的怀疑（不是改规则，
   是标疑——理解被经验动摇）。
2. `review`：怀疑到阈值或被明确要求时，带上“为什么我怀疑”重新查证，
   与原文冲突处改卡；查不到就保留怀疑并如实说。
3. `analogy`：学新卡之前先看旧卡/旧经历，把同类游戏的共性当**待验证假设**
   写进新卡（先按它下，错了再改），这就是“通过已有记忆学习”。

纪律
----
- 不直接改规则：只有原文/复核结果支持时才改；否则只降置信度。
- 每次改动留 `revisions`，可追溯；老卡不静默覆盖。
- 预算与 `rule_learn` 共用（复核本质是重新学一次）。
"""
from __future__ import annotations

from .util import now
from . import rule_card, rule_compile, rule_engine

DOUBT_LIMIT = 3          # 同一槽被质疑多少次就触发复核

# 反常现象 → 怀疑哪条规则槽
_SYMPTOM_SLOT = {
    "illegal_move": "move",          # 引擎拒绝了它自己想下的着法
    "unexpected_capture": "capture",
    "no_capture": "capture",
    "pass_not_allowed": "pass",
    "suicide_allowed": "suicide",
    "score_mismatch": "score",
    "terminal_missing": "terminal",
    "board_size_mismatch": "board_size",
}


def _card_or_none(k, name: str) -> dict | None:
    return rule_card.get_card(k, name)


def observe(k, name: str, symptom: str, detail: str = "") -> dict:
    """一次反常 → 该卡某条规则 +1 怀疑。"""
    card = _card_or_none(k, name)
    if card is None:
        return {"ok": False, "why": "no_card"}
    slot = _SYMPTOM_SLOT.get(str(symptom or ""), "")
    if not slot:
        return {"ok": False, "why": f"未知反常 {symptom}"}
    doubts = dict(card.get("doubts") or {})
    doubts[slot] = int(doubts.get(slot) or 0) + 1
    card["doubts"] = doubts
    card["suspect"] = True
    card["revisions"] = list(card.get("revisions") or []) + [{
        "at": now(), "kind": "doubt", "slot": slot,
        "symptom": str(symptom), "detail": str(detail)[:160]}]
    card = rule_card.save_card(k, card)
    try:
        k._journal("rule_doubt", "kv", None, after={
            "game": card["game"], "slot": slot, "symptom": symptom,
            "n": doubts[slot], "detail": str(detail)[:120]})
    except Exception:                                   # noqa: BLE001
        pass
    return {"ok": True, "slot": slot, "n": doubts[slot],
            "need_review": doubts[slot] >= DOUBT_LIMIT}


def needs_review(k, name: str) -> bool:
    card = _card_or_none(k, name)
    if card is None or not card.get("suspect"):
        return False
    doubts = card.get("doubts") or {}
    return any(int(v or 0) >= DOUBT_LIMIT for v in doubts.values())


# ── 多来源冲突：他自己发现"我其实没搞懂" ─────────────────────
# 只有会**改变行为**的槽才算冲突：抽到与没抽到不算冲突（那只是信息量
# 差异），同一槽抽到两个不同的值才算。
_CONFLICT_SLOTS = (
    ("board_size", ("board", "rows")),
    ("capture", ("move", "capture")),
    ("suicide", ("move", "suicide")),
    ("pass", ("move", "pass")),
    ("ko", ("move", "ko")),
    ("score", ("score", "type")),
)


def find_conflicts(cards: list[dict]) -> dict:
    """多张来源各自编译出的卡 → 冲突槽 {槽: [值,...]}（空 = 无冲突）。

    这是「自己发现不懂」：两个来源对同一条规则说法不一，他不该挑一个
    当事实，而该承认这条没搞懂（进 `missing` → 不敢下 / 回去查证）。
    """
    if len(cards or []) < 2:
        return {}
    out: dict[str, list] = {}
    for slot, path in _CONFLICT_SLOTS:
        vals = []
        for c in cards:
            v = (c or {}).get(path[0], {}).get(path[1])
            if v in (None, ""):
                continue          # 没抽到 ≠ 抽到别的值
            if v not in vals:
                vals.append(v)
        if len(vals) >= 2:
            out[slot] = vals
    return out


def review(k, name: str, *, search_fn=None, fetch_fn=None,
           force: bool = False) -> dict:
    """带着怀疑重新查证 → 冲突处改卡；查不到就保留怀疑并如实说。"""
    card = _card_or_none(k, name)
    if card is None:
        return {"ok": False, "stage": "no_card",
                "reply": f"我还没学过{name}，没东西可复核。"}
    doubts = dict(card.get("doubts") or {})
    if not doubts and not force:
        return {"ok": True, "stage": "clean", "card": card,
                "reply": f"{name}的规则目前没有被经验质疑。"}
    slots = sorted(doubts) or ["capture"]
    hints = {"capture": "提子 规则", "suicide": "自杀 规则",
             "pass": "停着 规则", "score": "计分 规则",
             "terminal": "终局 规则", "move": "落子 规则",
             "board_size": "棋盘 大小"}
    queries = [f"{name} {hints.get(s, s)}" for s in slots][:3]
    from . import rule_learn
    try:
        r = rule_learn.learn_game(k, name, queries=queries,
                                  search_fn=search_fn, fetch_fn=fetch_fn,
                                  force=True)
    except Exception as e:                              # noqa: BLE001
        return {"ok": False, "stage": "error", "card": card,
                "reply": f"复核时出错：{type(e).__name__}: {e}"[:160]}
    new = r.get("card") or {}
    if not r.get("ok") or not new:
        # 查不到支持 → 不改规则，只把怀疑留着并降置信度（诚实）
        card["confidence"] = round(float(card.get("confidence") or 0) * 0.6, 3)
        card["revisions"] = list(card.get("revisions") or []) + [{
            "at": now(), "kind": "review_unresolved", "slots": slots,
            "queries": queries}]
        card = rule_card.save_card(k, card)
        return {"ok": False, "stage": "unresolved", "card": card,
                "reply": (f"我重新查了{name}（{'、'.join(queries)}），"
                          f"但没读到能印证的内容——我保留怀疑，不乱改规则。")}
    # 复核成功：把怀疑清掉，但**保留历史**（可追溯）
    merged = dict(new)
    merged["revisions"] = list(card.get("revisions") or []) + [{
        "at": now(), "kind": "review_applied", "slots": slots,
        "queries": queries, "urls": (r.get("urls") or [])[:3],
        "before": rule_compile.explain(card),
        "after": rule_compile.explain(new)}]
    merged["doubts"] = {}
    merged["suspect"] = False
    merged["assumed"] = [x for x in (new.get("assumed") or [])
                         if x not in slots]
    merged = rule_card.save_card(k, merged)
    try:
        k._journal("rule_review", "kv", None, after={
            "game": merged["game"], "slots": slots,
            "before": rule_compile.explain(card),
            "after": rule_compile.explain(merged)})
    except Exception:                                   # noqa: BLE001
        pass
    return {"ok": True, "stage": "reviewed", "card": merged,
            "reply": (f"我重新查证了{name}的{'、'.join(slots)}并改了规则："
                      f"{rule_compile.explain(merged)}。")}


# ── 类比：学新卡前先看旧卡，把共性当待验证假设 ───────────────
def _overlap(a: dict, b: dict) -> tuple[float, list[str]]:
    """两张卡的结构共性（0..1）+ 共享槽名。"""
    shared, slots = 0, []
    for key, path in (("move.type", ("move", "type")),
                      ("move.capture", ("move", "capture")),
                      ("move.pass", ("move", "pass")),
                      ("move.suicide", ("move", "suicide")),
                      ("score.type", ("score", "type")),
                      ("board.points", ("board", "points"))):
        va = a.get(path[0], {}).get(path[1])
        vb = b.get(path[0], {}).get(path[1])
        if va == vb and va not in (None, "", "none"):
            shared += 1
            slots.append(key)
    return round(shared / 6.0, 3), slots


def analogy(k, name: str, *, limit: int = 3) -> dict:
    """找出与新游戏最像的旧卡，供 `rule_learn` 作为待验证假设。"""
    card = _card_or_none(k, name)
    if card is None:
        return {"ok": False, "why": "no_card"}
    scored = []
    for other in rule_card.all_cards(k).values():
        if other["game"] == card["game"]:
            continue
        score, slots = _overlap(card, other)
        if score <= 0:
            continue
        scored.append({"from": other["game"], "sim": score, "slots": slots})
    scored.sort(key=lambda x: -x["sim"])
    # 也从记忆里找“棋类”经历（不只看卡）
    mem = []
    try:
        for row in k.recall(f"{name} 下棋 规则", 3, log=False) or []:
            body = str(row.get("body") or row.get("text") or "")[:80]
            if body:
                mem.append(body)
    except Exception:                                   # noqa: BLE001
        mem = []
    return {"ok": True, "card": card["game"], "similar": scored[:limit],
            "memories": mem}


def apply_analogy(k, name: str, *, limit: int = 3) -> dict:
    """把类比结果写成新卡的 `analogies`/`assumed`（假设，不是事实）。"""
    card = _card_or_none(k, name)
    if card is None:
        return {"ok": False, "why": "no_card"}
    an = analogy(k, name, limit=limit)
    sims = an.get("similar") or []
    card["analogies"] = sims
    assumed = []
    for s in sims:
        if s["sim"] >= 0.6:
            assumed.extend(s["slots"])
    card["assumed"] = sorted(set(assumed))
    card["revisions"] = list(card.get("revisions") or []) + [{
        "at": now(), "kind": "analogy", "from": [s["from"] for s in sims],
        "assumed": card["assumed"]}]
    card = rule_card.save_card(k, card)
    try:
        k._journal("rule_analogy", "kv", None, after={
            "game": card["game"],
            "from": [s["from"] for s in sims],
            "assumed": card["assumed"]})
    except Exception:                                   # noqa: BLE001
        pass
    return {"ok": True, "card": card, "similar": sims,
            "memories": an.get("memories") or [],
            "reply": (f"我拿已有的{('、'.join(s['from'] for s in sims)) or '经验'}"
                      f"类比{name}：共性 {card['assumed'] or '暂无'}（先当假设，"
                      f"下错了我再改）") if sims else
            f"我还没找到和{name}相像的旧游戏，先按查到的规则下。"}


def status(k, name: str) -> dict:
    card = _card_or_none(k, name)
    if card is None:
        return {"ok": False, "why": "no_card"}
    return {"ok": True, "game": card["game"],
            "confidence": card["confidence"],
            "suspect": bool(card.get("suspect")),
            "doubts": dict(card.get("doubts") or {}),
            "assumed": list(card.get("assumed") or []),
            "analogies": list(card.get("analogies") or []),
            "revisions": len(card.get("revisions") or []),
            "playable": not rule_card.validate(card)}
