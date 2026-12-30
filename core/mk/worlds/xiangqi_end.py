"""象棋残局（xiangqi_end）—— 逻辑推理类新游戏（2026-11-30）。

玩法：一步杀 / 两步杀残局谜题。红方（帅+车+炮 vs 黑将，个别模板含黑士
做挡子）先行，一步杀关卡 = 找到唯一杀着；关数 ≥9 升为两步杀（先将军、
黑方应将后再杀）。成功 = 将死（含困毙）；失败 = 落子未杀 / 违例送将。
失败 → 同关随机刷新（换模板/镜像，签名去重保证内容不同）；成功 → 升关。
难度：1-8 关一步杀，9-18 关两步杀；两步杀解着集合由引擎在开局时验证。
规矩：物理在这里，策略不在这里——选哪步棋，由他的决策层。
棋规为最小集：车直线、炮隔子打、将帅九宫一步、士斜一步（挡子用）、
将帅对脸视为被将。
"""
from __future__ import annotations

import json
import random

from ..search import minimax
from ..util import now

CURRENCY = "经验"
TOPICS = {  # dict 契约（tuple 会被 domains() 拆成垃圾键值对）
    "xiangqi_run": {"kind": "activity", "label": "象棋残局", "marks": ()},
}

STATE_KEY = "xiangqi_end.state"

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
PALACE_B = tuple((c, r) for c in (3, 4, 5) for r in (0, 1, 2))
PALACE_R = tuple((c, r) for c in (3, 4, 5) for r in (7, 8, 9))

# ── 残局模板（棋盘 {"列,行": 子}；由 tests/fixtures 搜索脚本用本模块引擎
#    验证：一步杀模板解着唯一，两步杀模板无一步杀且有强制解着集合）──
M1_TEMPLATES: list[dict] = [   # 一步杀（5 个，镜像后 10 变体；solve() 验证杀着唯一）
    {"name": "m1a", "board": {"3,2": "k", "5,9": "K", "2,6": "R", "4,5": "C", "3,1": "a", "5,1": "a"}},
    {"name": "m1b", "board": {"5,2": "k", "4,7": "K", "4,5": "R", "3,7": "C", "3,2": "a", "4,0": "a"}},
    {"name": "m1c", "board": {"3,0": "k", "3,8": "K", "1,6": "R", "0,3": "C", "4,0": "a", "3,1": "a"}},
    {"name": "m1d", "board": {"4,2": "k", "5,9": "K", "6,8": "R", "6,2": "C", "3,2": "a"}},
    {"name": "m1e", "board": {"3,0": "k", "4,7": "K", "7,8": "R", "5,5": "C", "5,0": "a"}},
]
M2_TEMPLATES: list[dict] = [   # 两步杀（3 个，镜像后 6 变体；无一步杀、首着强制）
    {"name": "m2a", "board": {"4,1": "k", "3,8": "K", "8,4": "R", "6,6": "C", "5,0": "a", "5,2": "a"}},
    {"name": "m2b", "board": {"3,2": "k", "4,8": "K", "4,7": "R", "8,1": "C", "3,0": "a"}},
    {"name": "m2c", "board": {"5,2": "k", "4,9": "K", "0,4": "R", "3,1": "C"}},
]


def _inb(c: int, r: int) -> bool:
    return 0 <= c < 9 and 0 <= r < 10


# ══════════════ 最小棋规引擎 ══════════════

def _piece_moves(board: dict, pos: tuple, red: bool) -> list:
    """某个子的走法（含吃子；不含送将过滤）。"""
    pc = board[pos]
    c, r = pos
    out: list = []
    u = pc.upper()
    if u in "RK":  # 车直线滑行
        for dc, dr in DIRS:
            nc, nr = c + dc, r + dr
            while _inb(nc, nr):
                if (nc, nr) in board:
                    if board[(nc, nr)].isupper() != red:
                        out.append((nc, nr))
                    break
                out.append((nc, nr))
                nc += dc
                nr += dr
        if u == "K":
            pal = PALACE_R if red else PALACE_B
            out = [p for p in out if p in pal]
    elif u == "C":  # 炮：平移如车，吃子隔一子
        for dc, dr in DIRS:
            nc, nr = c + dc, r + dr
            screen = False
            while _inb(nc, nr):
                if (nc, nr) not in board:
                    if not screen:
                        out.append((nc, nr))
                else:
                    if not screen:
                        screen = True
                    else:
                        if board[(nc, nr)].isupper() != red:
                            out.append((nc, nr))
                        break
                nc += dc
                nr += dr
    elif u == "A":  # 士：九宫斜一步
        pal = PALACE_R if red else PALACE_B
        for dc, dr in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            np = (c + dc, r + dr)
            if np in pal and ((np not in board) or board[np].isupper() != red):
                out.append(np)
    return out


def _between_cnt(board: dict, a: tuple, b: tuple) -> int:
    """a、b 同线时，二者之间的子数（不含端点）。"""
    (c1, r1), (c2, r2) = a, b
    dc = (c2 > c1) - (c2 < c1)
    dr = (r2 > r1) - (r2 < r1)
    n, c, r = 0, c1 + dc, r1 + dr
    while (c, r) != b:
        if (c, r) in board:
            n += 1
        c += dc
        r += dr
    return n


def _attacked(board: dict, sq: tuple, by_red: bool) -> bool:
    """sq 被某一方吃子攻击？（当 sq 上站着敌方子时的吃法）"""
    c, r = sq
    for pos, pc in board.items():
        if pc.isupper() != by_red:
            continue
        p, q = pos
        u = pc.upper()
        if u in "RK" and (p == c or q == r):
            if _between_cnt(board, pos, sq) == 0:
                return True
        elif u == "C" and (p == c or q == r):
            if _between_cnt(board, pos, sq) == 1:
                return True
    return False


def _kings_face(board: dict) -> bool:
    k = [p for p, v in board.items() if v == "k"]
    K = [p for p, v in board.items() if v == "K"]
    if not k or not K:
        return False
    (kx, _), (Kx, _) = k[0], K[0]
    return kx == Kx and _between_cnt(board, k[0], K[0]) == 0


def _in_check(board: dict, red: bool) -> bool:
    if _kings_face(board):
        return True
    tgt = "K" if red else "k"
    sq = next((p for p, v in board.items() if v == tgt), None)
    return sq is not None and _attacked(board, sq, by_red=not red)


def _sim(board: dict, mv: tuple) -> dict:
    b = dict(board)
    frm, to = mv
    pc = b.pop(frm)
    b[to] = pc
    return b


def legal_moves(board: dict, red: bool) -> list:
    """己方所有合法着法（走完不被将/不对脸）。"""
    out = []
    for pos, pc in list(board.items()):
        if pc.isupper() != red:
            continue
        for to in _piece_moves(board, pos, red):
            b2 = _sim(board, (pos, to))
            if not _in_check(b2, red):
                out.append((pos, to))
    return out


def mated(board: dict) -> bool:
    """轮黑走：无合法着法（将死或困毙）→ 红胜。"""
    return not legal_moves(board, False)


# ══════════════ 解题搜索 ══════════════

def solve(board: dict) -> dict | None:
    """红先行：一步杀（moves=杀着表）或两步杀（sol1=强制首着表）。
    一步杀要求杀着唯一；两步杀要求无一步杀、且首着后任意黑应将都可杀。"""
    rmoves = legal_moves(board, True)
    mates = [m for m in rmoves if mated(_sim(board, m))]
    if mates:
        if len(mates) != 1:
            return None  # 一步杀必须唯一才算谜题
        return {"kind": "mate1", "moves": [list(m) for m in mates]}
    sol1 = []
    for m in rmoves:
        b2 = _sim(board, m)
        if mated(b2):
            continue  # 已是杀着，不属于两步杀
        reps = legal_moves(b2, False)
        if not reps:
            continue
        ok = True
        for rep in reps:
            b3 = _sim(b2, rep)
            if not any(mated(_sim(b3, m2)) for m2 in legal_moves(b3, True)):
                ok = False
                break
        if ok:
            sol1.append(list(m))
    if sol1:
        return {"kind": "mate2", "sol1": sol1}
    return None


# ══════════════ 模板变体 ══════════════

def _mirror(board: dict) -> dict:
    """水平镜像（九宫列 3-5 对称，合法性/杀法保持）。"""
    return {f"{8 - int(k.split(',')[0])},{k.split(',')[1]}": v
            for k, v in board.items()}


def _board_from(t: dict, mirror: bool) -> dict:
    b = {tuple(int(x) for x in k.split(",")): v
         for k, v in t["board"].items()}
    if mirror:
        b = {(8 - c, r): v for (c, r), v in b.items()}
    return {f"{c},{r}": v for (c, r), v in b.items()}


def _new_state(k) -> dict:
    """按关卡生成谜题：1-8 关一步杀、9+ 关两步杀；模板+镜像随机变体，
    **签名去重保证每次刷新内容不同**。生成即用引擎验证解着。"""
    from ..stages import attempt, stage_params, state
    st = state(k, "xiangqi_end")
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "xiangqi_end", st["stage"], st["round"])["mul"]
    twostep = st["stage"] >= 9 or mul >= 2.2
    pool = M2_TEMPLATES if twostep else M1_TEMPLATES
    if not pool:  # 模板缺失兜底（不应发生）
        pool = M1_TEMPLATES or M2_TEMPLATES
        twostep = bool(pool) and twostep and pool is M2_TEMPLATES
    t = random.choice(pool)
    board = None
    sol = None
    for _ in range(6):
        cand = _board_from(t, mirror=bool(random.getrandbits(1)))
        s = solve({tuple(int(x) for x in kk.split(",")): vv
                   for kk, vv in cand.items()})
        if s:
            board, sol = cand, s
            break
    if board is None:  # 镜像全失败兜底：原样模板（搜索时已验证）
        board = _board_from(t, mirror=False)
        sol = solve({tuple(int(x) for x in kk.split(",")): vv
                     for kk, vv in board.items()}) or {"kind": "mate1", "moves": []}
    return {"board": board, "sol": sol, "twostep": bool(sol.get("kind") == "mate2"),
            "mid": None, "tname": t.get("name", ""), "stage": st["stage"],
            "round": st["round"], "steps": 0, "at": now()}


def _load(k) -> dict | None:
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def _sig_of(st: dict) -> str:
    import hashlib as _hl
    return _hl.md5(json.dumps([st.get("board"), st.get("tname")],
                              sort_keys=True).encode()).hexdigest()


def _refresh(k) -> dict:
    """失败后同关随机刷新：与**上一局棋盘**不同才算刷新成功。

    只跟 stages.last_sig 比不够：首局可能不是经 attempt() 建的，
    last_sig 为空，同布局也会被当成新局。这里直接比上一局 board。
    """
    from ..stages import attempt
    prev = _load(k) or {}
    prev_sig = _sig_of(prev) if prev.get("board") else ""
    st2 = _new_state(k)
    sig = _sig_of(st2)
    for _ in range(8):
        if sig != prev_sig:
            break
        st2 = _new_state(k)
        sig = _sig_of(st2)
    # 随机仍撞：按模板+镜像确定性地找一个不同且可解的局（机制兜底）。
    if sig == prev_sig:
        pool = M2_TEMPLATES if st2.get("twostep") else M1_TEMPLATES
        for t in pool:
            for mir in (False, True):
                b = _board_from(t, mirror=mir)
                s = solve(b)
                if not s:
                    continue
                st3 = dict(st2)
                st3["board"] = {f"{c},{r}": v for (c, r), v in b.items()}
                st3["sol"] = s
                st3["twostep"] = bool(s.get("kind") == "mate2")
                st3["tname"] = t.get("name", st3.get("tname", ""))
                sig3 = _sig_of(st3)
                if sig3 != prev_sig:
                    st2, sig = st3, sig3
                    break
            if sig != prev_sig:
                break
    attempt(k, "xiangqi_end", sig)
    _save(k, st2)
    return st2


def _finish(k, won: bool, result: str, extra: dict | None = None) -> dict:
    from ..stages import report
    rep = report(k, "xiangqi_end", won)
    _refresh(k)
    out = {"ok": True, "result": result, "won": won, "run_done": True,
           "stage": rep["stage"], "wins": rep["wins"], "fails": rep["fails"]}
    if extra:
        out.update(extra)
    return out


def on(k) -> bool:
    raw = k.kv_get("xiangqi_end.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "xiangqi_end.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def _cur_board(st: dict) -> dict:
    if st.get("mid"):
        return {tuple(int(x) for x in kk.split(",")): vv
                for kk, vv in st["mid"].items()}
    return {tuple(int(x) for x in kk.split(",")): vv
            for kk, vv in st["board"].items()}


def _moves_of(board: dict) -> list:
    return legal_moves(board, True)


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    board = _cur_board(st)
    out = []
    for (c1, r1), (c2, r2) in _moves_of(board):
        pc = board[(c1, r1)]
        out.append({"id": f"mv:{c1}:{r1}:{c2}:{r2}", "kind": "落子",
                    "gain": 0.5,
                    "why": f"{'车' if pc == 'R' else '炮' if pc == 'C' else '帅'}"
                           f" ({c1},{r1})→({c2},{r2})"})
    return out


# ══════════════ 决策层搜索（G1，2026-11-30）══════════════
# 只做机制：minimax + alpha-beta，评估=将死/被将死 + 子力。选哪一步仍由
# 他的决策层调用；plan() 只读局面，不写 kv、不读隐藏解着 sol。
MATE_VALUE = 10 ** 7
_PIECE_VAL = {"K": 20000, "R": 900, "C": 450, "A": 200}


def _plan_error(k, where: str, e) -> None:
    """异常留痕（不吞）：plan 出错必须能在 journal 里看见。"""
    try:
        k._journal("xiangqi_end_plan_error", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def _eval_board(board: dict, ply: int = 0) -> float:
    """红方视角：黑无子可走=杀（大正分）；红无子可走=被杀（大负分）；
    其余按子力（帅 > 车 > 炮 > 士）+ 将军/被将的小分。
    `ply` 越小（越早）杀分越高——一步杀不会被"更慢的必胜"抢走。"""
    if mated(board):
        return float(MATE_VALUE - ply)
    if not legal_moves(board, True):
        return float(-MATE_VALUE + ply)
    v = 0
    for pc in board.values():
        val = _PIECE_VAL.get(pc.upper(), 0)
        v += val if pc.isupper() else -val
    if _in_check(board, False):
        v += 50
    if _in_check(board, True):
        v -= 50
    return float(v)


def plan(k, *, budget: int = 20000) -> dict | None:
    """搜索一手：minimax 深度 2（预算够则 3）+ alpha-beta。

    返回 {"aid","score","why","nodes"}；aid 一定来自 affordances()；
    没有局面/没有合法着法/预算耗尽 → None。纯只读，不修改 kv。
    """
    try:
        return _plan(k, int(budget))
    except Exception as e:                                  # noqa: BLE001
        _plan_error(k, "plan", e)
        return None


def _plan(k, budget: int) -> dict | None:
    if budget <= 1:             # 至少需要展开根的子节点，预算 1 视为耗尽
        return None
    st = _load(k)
    if not st:
        return None
    board = _cur_board(st)
    root = legal_moves(board, True)
    if not root:
        return None
    aid_set = {a["id"] for a in affordances(k)}

    def _aid(mv) -> str:
        (c1, r1), (c2, r2) = mv
        return f"mv:{c1}:{r1}:{c2}:{r2}"

    root = [mv for mv in root if _aid(mv) in aid_set]
    if not root:
        return None

    def actions(s):
        b, red, _ply = s
        return legal_moves(b, red)

    def apply_(s, mv):
        b, red, ply = s
        return (_sim(b, mv), not red, ply + 1)

    def evaluate(s):
        return _eval_board(s[0], s[2])

    depth = 3 if budget >= 3000 else 2
    res = minimax((board, True, 0), actions, apply_, evaluate, depth,
                  alpha_beta=True, max_nodes=budget)
    if (not res or res.get("action") is None) and depth == 3:
        depth = 2                       # 深搜超预算：退回首版深度 2
        res = minimax((board, True, 0), actions, apply_, evaluate, depth,
                      alpha_beta=True, max_nodes=budget)
    if not res or res.get("action") is None:
        return None
    mv = res["action"]
    aid = _aid(mv)
    if aid not in aid_set:
        return None
    val = float(res.get("value") or 0.0)
    if val >= MATE_VALUE / 2:
        score, tag = 1.0, ":mate"
    elif val <= -MATE_VALUE / 2:
        score, tag = -1.0, ":lost"
    else:
        score, tag = round(max(-1.0, min(1.0, val / 2000.0)), 3), ""
    return {"aid": aid, "score": score,
            "why": f"minimax:d{depth}+ab({int(res.get('nodes') or 0)}节点){tag}",
            "nodes": int(res.get("nodes") or 0)}


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _refresh(k)
        st = _load(k)
    if not aid.startswith("mv:"):
        return {"ok": False, "why": f"未知动作 {aid}"}
    try:
        _, c1, r1, c2, r2 = aid.split(":")
        mv = ((int(c1), int(r1)), (int(c2), int(r2)))
    except Exception:
        return {"ok": False, "why": f"动作格式不对 {aid}"}
    board = _cur_board(st)
    legal = _moves_of(board)
    if mv not in legal:
        # 违例（含送将——合法着法表已滤掉暴露己帅的走法）
        return _finish(k, False, "违例送将，残局失败")
    b2 = _sim(board, mv)
    sol = st.get("sol") or {}
    st["steps"] += 1
    if mated(b2):
        return _finish(k, True, "将死！残局解开。", {"mv": aid})
    if not sol.get("kind") == "mate2" or st.get("mid"):
        # 一步杀落子未杀 / 两步杀第二着未杀
        return _finish(k, False, "落子未杀，残局失败", {"mv": aid})
    # 两步杀第一着：必须在强制解着集合里（JSON 往返后 sol1 内层是 list）
    if [list(mv[0]), list(mv[1])] not in (sol.get("sol1") or []):
        return _finish(k, False, "先手未构成必杀，残局失败", {"mv": aid})
    # 黑方应将（任一合法应着——首着已保证其后必可杀）
    reps = legal_moves(b2, False)
    rep = random.choice(reps) if reps else None
    mid = {f"{c},{r}": v for (c, r), v in _sim(b2, rep).items()} if rep \
        else {f"{c},{r}": v for (c, r), v in b2.items()}
    st["mid"] = mid
    _save(k, st)
    return {"ok": True, "affordance": aid, "result": "好棋！黑方应将，再一步成杀",
            "steps": st["steps"]}


def status(k) -> dict:
    st = _load(k) or {}
    return {"stage": st.get("stage"), "steps": st.get("steps"),
            "twostep": st.get("twostep"), "pieces": len(st.get("board") or {})}


def current_activity(k) -> str:
    return f"在象棋残局第 {(_load(k) or {}).get('stage', 1)} 关"


def decision_ops() -> list[str]:
    return ["mv:c1:r1:c2:r2"]


def act_label(act: str) -> str:
    return "落子" if act.startswith("mv:") else act


def render_svg(st: dict) -> str:
    """实时画面：9×10 棋盘格 + 棋子圆点（红方在下）。"""
    cell = 26
    W, H = 9 * cell, 10 * cell
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
             f'width="{W}" height="{H}">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    for c in range(9):
        for r in range(10):
            parts.append(f'<rect x="{c*cell+2}" y="{r*cell+2}" '
                         f'width="{cell-4}" height="{cell-4}" fill="#1e2230" rx="3"/>')
    glyph = {"R": "车", "C": "炮", "K": "帅", "k": "将", "a": "士", "A": "仕"}
    board = st.get("mid") or st.get("board") or {}
    for key, pc in board.items():
        c, r = (int(x) for x in key.split(","))
        red = pc.isupper()
        cx, cy = c * cell + cell / 2, r * cell + cell / 2
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="10" '
                     f'fill="{"#d5493f" if red else "#e8e8e8"}"/>')
        parts.append(f'<text x="{cx}" y="{cy + 4}" font-size="10" '
                     f'fill="{"#fff" if red else "#222"}" '
                     f'text-anchor="middle">{glyph.get(pc, "?")}</text>')
    parts.append("</svg>")
    return "".join(parts)


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='xiangqi_end', label_cn='象棋残局')
