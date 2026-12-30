"""概念归类（concept_sort）—— 网格/记忆类新游戏（2026-11-30）。

玩法：给 6-10 个词和若干分类桶（如 水果/蔬菜/动物/……）。动作
`cs_bucket:<词>:<桶id>` 把词放进桶：放对 → 留在桶里；放错 → 失败刷新
（换一批词，签名强制不同）。全部词归位 = 成功 → 升关（stages 进度层）。
难度：关数升 → 桶数 2→8、每桶词数 1-2、词汇组合更杂。
词库内置 64 词 / 8 桶（常识分类，无争议）。
规矩：词与桶的对应关系是物理（常识），归哪个桶由他的判断——策略不在这里。
"""
from __future__ import annotations

import json
import random

from ..util import now

CURRENCY = "经验"
TOPICS = {  # dict 契约（2026-11-29 教训：tuple 会被 domains() 拆成垃圾键值对）
    "concept_sort_run": {"kind": "activity", "label": "概念归类", "marks": ()},
}

STATE_KEY = "concept_sort.state"

# 8 桶 × 8 词 = 64 词（常识分类，无争议）
BUCKETS = {
    "fruit":   ("水果", ("苹果", "香蕉", "橘子", "葡萄", "西瓜", "桃子", "草莓", "菠萝")),
    "veggie":  ("蔬菜", ("萝卜", "白菜", "菠菜", "土豆", "黄瓜", "茄子", "辣椒", "洋葱")),
    "animal":  ("动物", ("老虎", "兔子", "大象", "熊猫", "海豚", "老鹰", "蛇", "狼")),
    "music":   ("乐器", ("钢琴", "吉他", "小提琴", "笛子", "鼓", "二胡", "竖琴", "萨克斯")),
    "vehicle": ("交通工具", ("汽车", "飞机", "轮船", "自行车", "火车", "地铁", "摩托车", "公交车")),
    "color":   ("颜色", ("红色", "蓝色", "绿色", "黄色", "紫色", "白色", "黑色", "粉色")),
    "sport":   ("体育运动", ("篮球", "足球", "游泳", "跑步", "乒乓球", "羽毛球", "跳绳", "体操")),
    "space":   ("天体", ("太阳", "月亮", "地球", "火星", "木星", "彗星", "星星", "银河")),
}


def _buckets_n(stage: int) -> int:
    return min(8, 2 + (stage - 1) // 2)       # 2..8


def _new_state(k) -> dict:
    """按关卡抽桶挑词（共 6-10 词），洗乱摆出（每次刷新词组不同——签名强制）。"""
    from ..stages import state, stage_params
    st = state(k, "concept_sort")
    stage = min(st["stage"], 18)
    bn = _buckets_n(stage)
    total = min(10, bn * 2)                   # 总词数 6..10
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "concept_sort", st["stage"], st["round"])["mul"]
    total = min(10, max(6, int(round(total * mul ** 0.2))))
    chosen = random.sample(sorted(BUCKETS), bn)
    # 每桶词数：total 均分到 bn 桶（多出的词给前面的桶）
    base, extra = divmod(total, bn)
    words = []                                # [(word, bucket_key)]
    for i, bk in enumerate(chosen):
        take = base + (1 if i < extra else 0)
        words += [(w, bk) for w in random.sample(list(BUCKETS[bk][1]), take)]
    random.shuffle(words)
    return {"words": [w for w, _ in words],
            "truth": {w: bk for w, bk in words},   # 物理真相（正确桶）
            "placed": {},                          # 已放对的词 → 桶
            "guessed": None,
            "stage": st["stage"], "round": st["round"], "at": now()}


def _load(k) -> dict | None:
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def on(k) -> bool:
    raw = k.kv_get("concept_sort.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "concept_sort.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    acts = []
    for w in st["words"]:
        if w in st["placed"]:
            continue
        for bk in sorted(set(st["truth"].values())):
            acts.append({"id": f"cs_bucket:{w}:{bk}", "kind": "归类",
                         "gain": 0.5, "why": f"把「{w}」放进{BUCKETS[bk][0]}桶"})
    return acts


def _plan_err(k, where: str, e) -> None:
    """规划路径异常留痕（不吞：plan 出错必须能在 journal 看见）。"""
    try:
        k._journal("concept_sort_plan_error", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def plan(k, *, budget: int = 20000) -> dict | None:
    """用概念成员的证据选最匹配类别（纯只读）。

    证据只来自公共词库 BUCKETS：词在且仅在某一桶的词表里 → 归该桶。
    不读状态里的隐藏答案 truth。找不到任何成员证据（或证据有歧义、状态
    缺词）→ None，交给 bandit 探索。预算耗尽/异常 → None。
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
    placed = st.get("placed") or {}
    aid_set = {a["id"] for a in affordances(k)}
    if not aid_set:
        return None
    member = {}
    for bk, (_label, words) in BUCKETS.items():
        for w in words:
            member.setdefault(w, []).append(bk)
    nodes = 0
    for w in st.get("words") or []:
        if w in placed:
            continue
        nodes += 1
        if nodes > budget:
            return None
        bks = member.get(w) or []
        # 成员证据必须唯一，且该桶在当前局的 affordances 里真实存在
        if len(bks) != 1:
            continue
        bk = bks[0]
        aid = f"cs_bucket:{w}:{bk}"
        if aid not in aid_set:
            continue
        return {"aid": aid, "score": 1.0,
                "why": f"concept_sort:member({BUCKETS[bk][0]})",
                "nodes": nodes}
    return None


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _save(k, _new_state(k))
        st = _load(k)
    base = aid.split(":", 1)[0]
    if base != "cs_bucket":
        return {"ok": False, "why": f"未知动作 {aid}"}
    try:
        word, bk = aid.split(":", 2)[1:3]
    except ValueError:
        return {"ok": False, "why": f"动作不合法 {aid}"}
    if word not in st["truth"]:
        return {"ok": False, "why": f"没有这个词：{word}"}
    if word in st["placed"]:
        return {"ok": False, "why": f"「{word}」已经归位了"}
    if bk not in BUCKETS:
        return {"ok": False, "why": f"没有这个桶：{bk}"}
    st["guessed"] = word
    won = done = False
    if st["truth"][word] == bk:
        st["placed"][word] = bk
        result = f"「{word}」放进{BUCKETS[bk][0]}桶——对了"
        if len(st["placed"]) == len(st["words"]):
            done, won = True, True
            result += "；全部归类完成！这一关通过。"
    else:
        right = BUCKETS[st["truth"][word]][0]
        done = True
        result = f"「{word}」不属于{BUCKETS[bk][0]}桶（应在{right}）——放错，失败"
    if done:
        import hashlib as _hl
        from ..stages import attempt, report
        rep = report(k, "concept_sort", won)
        # 签名强制：新词组签名与上次相同就重摇
        for _ in range(8):
            st2 = _new_state(k)
            _sig = _hl.md5(json.dumps(st2["truth"], sort_keys=True).encode()).hexdigest()
            _att = attempt(k, "concept_sort", _sig)
            if _att["sig_ok"]:
                break
        _save(k, st2)
        return {"ok": True, "affordance": aid, "result": result,
                "won": won, "run_done": True, "stage": rep["stage"],
                "wins": rep["wins"], "fails": rep["fails"]}
    _save(k, st)
    return {"ok": True, "affordance": aid, "result": result,
            "placed": len(st["placed"]), "total": len(st["words"])}


def status(k) -> dict:
    st = _load(k) or {}
    return {"stage": st.get("stage"),
            "placed": len(st.get("placed") or {}),
            "total": len(st.get("words") or []),
            "guessed": st.get("guessed")}


def current_activity(k) -> str:
    return f"在概念归类第 {(_load(k) or {}).get('stage', 1)} 关"


def decision_ops() -> list[str]:
    return ["cs_bucket"]


def act_label(act: str) -> str:
    if not act.startswith("cs_bucket:"):
        return act
    parts = act.split(":", 2)
    bk = parts[2] if len(parts) > 2 else ""
    return f"把「{parts[1]}」放进{BUCKETS.get(bk, (bk,))[0]}桶"


def render_svg(st: dict) -> str:
    """实时画面：待归类词池（已归位的标绿）+ 各桶名。"""
    words = st.get("words") or []
    placed = st.get("placed") or {}
    truth = st.get("truth") or {}
    cell_w, cell_h = 66, 30
    per_row = 5
    rows = max(1, -(-len(words) // per_row))
    bucket_names = [BUCKETS[bk][0] for bk in sorted(set(truth.values())) if bk in BUCKETS]
    width = max(per_row * cell_w, 160)
    height = rows * cell_h + 24 + 20 * max(1, len(bucket_names))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
             f'width="{width}" height="{height}">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    for i, w in enumerate(words):
        x, y = (i % per_row) * cell_w + 2, (i // per_row) * cell_h + 6
        fill = "#1f7a3d" if w in placed else "#1e2230"
        parts.append(f'<rect x="{x}" y="{y}" width="{cell_w-6}" height="{cell_h-8}" '
                     f'fill="{fill}" rx="4"/>')
        parts.append(f'<text x="{x+(cell_w-6)/2}" y="{y+15}" font-size="12" fill="#fff" '
                     f'text-anchor="middle">{w}</text>')
    base_y = rows * cell_h + 24
    parts.append(f'<text x="4" y="{base_y}" font-size="11" fill="#8892a8">桶：</text>')
    for j, name in enumerate(bucket_names):
        parts.append(f'<text x="{4 + j * 78}" y="{base_y + 18}" font-size="12" '
                     f'fill="#7be3a0">◻ {name}</text>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='concept_sort', label_cn='概念归类')
