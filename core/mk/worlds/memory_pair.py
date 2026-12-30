"""记忆翻牌（memory_pair）—— 网格/记忆类新游戏（2026-11-30）。

玩法：N 对符号牌背面朝下铺在网格上。动作 `mp_flip:<r>:<c>` 翻一张牌：
翻第一张 → 保持翻开（等第二张）；翻第二张 → 配对成功则两张保持翻开，
失败则扣 1 生命并把两张盖回（考验记忆）。全部配对 = 成功 → 升关；
生命耗尽 = 失败刷新（同关换一副新牌局，签名强制不同）。
难度：关数升 → 对数 3→10、生命 8→4。
规矩：牌面布局是物理，翻哪张靠他的记忆——策略不在这里。
"""
from __future__ import annotations

import json
import random

from ..util import now

try:                                  # 作为 core.* 导入（正常运行）
    from core.world.action import declare, lookup
except ImportError:                   # 测试里 core/ 直接在 sys.path 上，顶层包是 mk
    from world.action import declare, lookup

# 翻牌 = 改变一个格子的可见状态（toggle），按坐标选目标。
declare("memory_pair", "mp_flip", "toggle", "coord")

CURRENCY = "经验"
TOPICS = {  # dict 契约（2026-11-29 教训：tuple 会被 domains() 拆成垃圾键值对）
    "memory_pair_run": {"kind": "activity", "label": "记忆翻牌", "marks": ()},
}

STATE_KEY = "memory_pair.state"
MEMORY_KEY = "memory_pair.seen"     # 已翻开的牌：{"0,1": "🐶", ...}（apply 写入）

SYMBOLS = ["🐶", "🐱", "🐰", "🦊", "🐼", "🦁", "🐯", "🐨",
           "🐮", "🐷", "🐸", "🐵", "🦉", "🐙", "🦋", "🌸",
           "🌻", "🍎", "🍇", "🍓"]


def _pairs(stage: int) -> int:
    return min(10, 3 + (stage - 1) // 2)      # 3..10


def _lives(stage: int) -> int:
    """生命 = 对数 + 1（2026-12-06 修）。

    旧公式 `8 - (stage-1)//4`（8→4 递减）配上对数 3→10 递增，是双重加压：
    实测完美记忆策略在 stage 14（9 对/4 命）只有 1.9% 胜率，stage 18
    （10 对/3 命）为 0%——服务器 3228 局/天全失败，他永远升不了关，
    也就永远学不到东西。难度该体现在"要记住多少张牌"，不是"允许错几次"。
    矩阵实测：生命 ≥ 对数 时完美记忆 100%，故按对数给足生命。
    """
    return min(11, _pairs(stage) + 1)


def _grid(pairs: int) -> tuple[int, int]:
    cells = pairs * 2
    cols = max(2, int(cells ** 0.5))
    while cells % cols:
        cols -= 1
    return cells // cols, cols


def _new_state(k) -> dict:
    """按关卡发一副新牌：N 对符号洗乱铺开（每次刷新布局不同——签名强制）。

    难度维度（2026-12-06 修）：
      · 第 1 轮：只加对数（3→10），生命 = 对数+1 —— 每关都在能力内可赢
      · 第 2 轮起：对数已到上限，改由生命收紧（round 越大容错越少）
    旧的"对数涨+生命同时降"是双重加压，高关卡物理不可赢（见 _lives）。
    """
    from ..stages import state
    st = state(k, "memory_pair")
    stage = min(st["stage"], 18)
    pairs = _pairs(stage)
    rnd = max(1, int(st.get("round") or 1))
    lives = max(3, int(round(_lives(stage) / (1.0 + 0.5 * (rnd - 1)) ** 0.5)))
    syms = random.sample(SYMBOLS, pairs)
    deck = syms + syms
    random.shuffle(deck)
    rows, cols = _grid(pairs)
    return {"rows": rows, "cols": cols, "pairs": pairs, "lives": lives,
            "deck": deck,                      # deck[i] = 第 i 格的符号（物理真相）
            "open": -1,                        # 当前翻开未配对的格子（-1 = 无）
            "matched": [],                     # 已配对的格子下标
            "flips": 0,
            "stage": st["stage"], "round": st["round"], "at": now()}


def _load(k) -> dict | None:
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def _remember(k, st: dict, idx: int, sym: str) -> None:
    """把**他自己翻开的**牌面写进记忆（只记看见过的，不读 deck 未翻牌）。

    2026-12-06 修：此键此前只有读者没有写者（注释写着"读取，不写"），
    于是他连三秒前翻过的牌都记不住——服务器实测 3228 局/天全部失败。
    记忆是"我看见过什么"，不是上帝视角：只在 apply 里按翻开的格子写。
    """
    try:
        mem = _seen(k, st)
        mem[int(idx)] = str(sym)
        cols = int(st["cols"])
        k.kv_set(MEMORY_KEY, json.dumps(
            {f"{i // cols},{i % cols}": s for i, s in sorted(mem.items())},
            ensure_ascii=False))
    except Exception as e:                                  # noqa: BLE001
        _plan_err(k, "remember", e)


def _forget(k) -> None:
    """换新牌局 → 上一副牌的记忆作废（否则会把旧布局当成新布局）。"""
    try:
        k.kv_set(MEMORY_KEY, "")
    except Exception as e:                                  # noqa: BLE001
        _plan_err(k, "forget", e)


def on(k) -> bool:
    raw = k.kv_get("memory_pair.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "memory_pair.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    done = set(st["matched"]) | ({st["open"]} if st["open"] >= 0 else set())
    acts = []
    for i in range(st["rows"] * st["cols"]):
        if i in done:
            continue
        acts.append({"id": f"mp_flip:{i // st['cols']}:{i % st['cols']}",
                     "kind": "翻牌", "gain": 0.5, "why": "翻开这张牌"})
    return acts


def semantics(aid: str):
    """动作 id → 预测器官可用的语义（effect, selector, arg）。"""
    return lookup("memory_pair", aid)


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _save(k, _new_state(k))
        st = _load(k)
    base = aid.split(":", 1)[0]
    if base != "mp_flip":
        return {"ok": False, "why": f"未知动作 {aid}"}
    try:
        r, c = (int(x) for x in aid.split(":", 2)[1:3])
    except ValueError:
        return {"ok": False, "why": f"坐标不合法 {aid}"}
    if not (0 <= r < st["rows"] and 0 <= c < st["cols"]):
        return {"ok": False, "why": f"越界坐标 {aid}"}
    idx = r * st["cols"] + c
    if idx in st["matched"] or idx == st["open"]:
        return {"ok": False, "why": "这张牌已经翻开着"}
    sym = st["deck"][idx]
    st["flips"] += 1
    _remember(k, st, idx, sym)          # 他看见了这张牌 → 记住（含配对失败的那两张）
    won = done = False
    if st["open"] < 0:
        st["open"] = idx
        result = f"翻开({r},{c})：{sym}——记住它"
    elif st["deck"][st["open"]] == sym:
        first = st["open"]
        st["matched"] = sorted(st["matched"] + [first, idx])
        st["open"] = -1
        result = f"({first // st['cols']},{first % st['cols']})与({r},{c})配对成功：{sym}"
        if len(st["matched"]) == st["pairs"] * 2:
            done, won = True, True
            result += "；全部配对完成！这一关通过。"
    else:
        first = st["open"]
        fsym = st["deck"][first]
        st["open"] = -1
        st["lives"] -= 1
        _remember(k, st, first, fsym)   # 盖上之前再确认一次：两张都见过
        result = f"{fsym}≠{sym}——配对失败，扣 1 生命，两张盖回"
        if st["lives"] <= 0:
            done, result = True, result + "；生命耗尽，失败"
    if done:
        import hashlib as _hl
        from ..stages import attempt, report
        rep = report(k, "memory_pair", won)
        # 签名强制：新牌局签名与上次相同就重摇
        for _ in range(8):
            st2 = _new_state(k)
            _sig = _hl.md5(json.dumps(st2["deck"], sort_keys=True).encode()).hexdigest()
            _att = attempt(k, "memory_pair", _sig)
            if _att["sig_ok"]:
                break
        _save(k, st2)
        _forget(k)                      # 新牌局 → 旧记忆作废
        return {"ok": True, "affordance": aid, "result": result,
                "won": won, "run_done": True, "stage": rep["stage"],
                "wins": rep["wins"], "fails": rep["fails"]}
    _save(k, st)
    return {"ok": True, "affordance": aid, "result": result,
            "lives": st["lives"], "matched": len(st["matched"]) // 2,
            "pairs": st["pairs"], "open": st["open"], "seen": sym}


def _plan_err(k, where: str, e) -> None:
    """规划异常留痕（不吞：journal 里能看见 memory_pair_plan_error）。"""
    try:
        k._journal("memory_pair_plan_error", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def _seen(k, st: dict) -> dict[int, str]:
    """读记忆键：已翻开的格子 → 符号。支持 {"r,c": sym}/{"idx": sym}
    以及 [[r,c,sym], ...]/[{"i","sym"}, ...]。只读，不写。"""
    raw = k.kv_get(MEMORY_KEY)
    if not raw:
        return {}
    try:
        d = json.loads(raw)
    except Exception as e:                                  # noqa: BLE001
        _plan_err(k, "seen-json", e)
        return {}
    cols = int(st["cols"])
    total = int(st["rows"]) * cols
    out: dict[int, str] = {}

    def _put(key, sym) -> None:
        s = str(key).strip()
        try:
            if "," in s:
                r, c = (int(x) for x in s.split(",", 1))
                idx = r * cols + c
            elif s.isdigit():
                idx = int(s)
            else:
                return
        except ValueError:
            return
        if 0 <= idx < total:
            out[idx] = str(sym)

    if isinstance(d, dict):
        for key, sym in d.items():
            _put(key, sym)
    elif isinstance(d, list):
        for e in d:
            if isinstance(e, dict) and "sym" in e:
                key = e.get("i", e.get("idx"))
                if key is None and "r" in e and "c" in e:
                    key = f"{e['r']},{e['c']}"
                _put(key, e["sym"])
            elif isinstance(e, (list, tuple)) and len(e) == 3:
                _put(f"{e[0]},{e[1]}", e[2])
    return out


def plan(k, *, budget: int = 20000) -> dict | None:
    """用记忆选一步：优先配对，其次翻未知牌（纯只读）。

    记忆来源：状态里已翻开的牌（open/matched）+ kv 记忆键 MEMORY_KEY；
    只读已翻面，不偷看 deck 的未翻牌。aid 一定来自 affordances()；
    没有局面 / 预算不够扫完候选 → None。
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
    cols = int(st["cols"])
    total = int(st["rows"]) * cols
    matched = set(st["matched"] or [])
    open_i = int(st.get("open", -1))
    cand = [i for i in range(total) if i not in matched and i != open_i]
    nodes = len(cand) + 1
    if nodes > budget:                # 扫一遍候选（建立记忆）也要成本
        return None
    if not cand:
        return None
    aid_of = {a["id"]: a for a in affordances(k)}

    def _aid(i: int) -> str:
        return f"mp_flip:{i // cols}:{i % cols}"

    seen = _seen(k, st)
    if open_i >= 0:
        seen[open_i] = st["deck"][open_i]        # 已翻开的牌，牌面可见
    pick, why, score = None, "", 0.0

    if open_i >= 0:                               # ① 先找能配上的
        sym = seen[open_i]
        mates = [i for i in cand if seen.get(i) == sym]
        if mates:
            pick, why, score = mates[0], "memory:match", 1.0

    if pick is None:                              # ② 其次开一对已知的
        groups: dict[str, list[int]] = {}
        for i in cand:
            s = seen.get(i)
            if s is not None:
                groups.setdefault(s, []).append(i)
        pair = next((v for v in groups.values() if len(v) >= 2), None)
        if pair:
            pick, why, score = pair[0], "memory:pair", 0.9

    if pick is None:                              # ③ 没有配对 → 翻未知
        unseen = [i for i in cand if i not in seen]
        if unseen:
            pick, why, score = unseen[0], "memory:explore", 0.3
        else:
            pick, why, score = cand[0], "memory:only-known", 0.1

    aid = _aid(pick)
    if aid not in aid_of:
        return None
    return {"aid": aid, "score": score, "why": f"{why}({nodes}节点)",
            "nodes": int(nodes)}


def status(k) -> dict:
    st = _load(k) or {}
    return {"lives": st.get("lives"), "stage": st.get("stage"),
            "pairs": st.get("pairs"),
            "matched": len(st.get("matched") or []) // 2,
            "open": st.get("open")}


def current_activity(k) -> str:
    return f"在记忆翻牌第 {(_load(k) or {}).get('stage', 1)} 关"


def decision_ops() -> list[str]:
    return ["mp_flip"]


def act_label(act: str) -> str:
    return f"翻牌{act.split(':', 1)[1] if ':' in act else ''}" if act.startswith("mp_flip") else act


def render_svg(st: dict) -> str:
    """实时画面：牌桌网格（翻开/已配对亮出符号，背面画 ?）。"""
    rows, cols = st.get("rows", 4), st.get("cols", 4)
    cell = 34
    matched = set(st.get("matched") or [])
    open_i = st.get("open", -1)
    deck = st.get("deck") or []
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {cols*cell} {rows*cell}" '
             f'width="{cols*cell}" height="{rows*cell}">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    for i in range(rows * cols):
        x, y = (i % cols) * cell, (i // cols) * cell
        face = i in matched or i == open_i
        fill = "#1f7a3d" if i in matched else ("#2b3550" if face else "#1e2230")
        parts.append(f'<rect x="{x}" y="{y}" width="{cell-2}" height="{cell-2}" '
                     f'fill="{fill}" rx="4"/>')
        text = deck[i] if face and i < len(deck) else "?"
        parts.append(f'<text x="{x+cell/2}" y="{y+cell/2+6}" font-size="16" '
                     f'fill="#fff" text-anchor="middle">{text}</text>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='memory_pair', label_cn='记忆翻牌')
