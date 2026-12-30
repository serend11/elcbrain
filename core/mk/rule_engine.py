"""通用棋类引擎（2026-12-06）—— 吃规则卡，产出合法着法与状态转移。

只实现“落子 + 分组提子 + 禁自杀 + 简单劫 + 停着 + 数子/数目”这一族规则。
这不是围棋专用：卡里说 capture=none 就是五子棋式落子，说 suicide=true
就允许自杀；将来加 slide/jump 是扩 `move.type`，不是再加一个世界。

只读纪律：`legal_moves`/`score` 不修改传入的 state；`apply_move` 返回新
state（深拷贝），调用方决定要不要落盘。
"""
from __future__ import annotations

import copy
import zlib

from . import rule_card


def new_state(card: dict) -> dict:
    c = rule_card.normalize(card)
    rows, cols = c["board"]["rows"], c["board"]["cols"]
    board = [[0] * cols for _ in range(rows)]
    return {
        "game": c["game"],
        "rows": rows, "cols": cols,
        "board": board,
        "turn": int(c["turn"].get("start") or 1),
        "passes": 0,
        "captures": {"1": 0, "2": 0},
        "moves": 0,
        "pos_hash": _hash(board),
        "prev_hash": None,
        "terminal": False,
        "result": "",
        "score": {},
    }


def _hash(board) -> int:
    raw = bytes(int(v) for row in board for v in row)
    return zlib.crc32(raw) & 0xFFFFFFFF


def _other(p: int) -> int:
    return 2 if int(p) == 1 else 1


def _inside(st: dict, r: int, c: int) -> bool:
    return 0 <= r < int(st["rows"]) and 0 <= c < int(st["cols"])


def _neighbors(st: dict, r: int, c: int):
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < int(st["rows"]) and 0 <= cc < int(st["cols"]):
            yield rr, cc


def group(board, r: int, c: int):
    """(同色连通块, 气) —— 四邻接，气 = 相邻空点集合。"""
    color = int(board[r][c])
    if not color:
        return set(), set()
    rows, cols = len(board), len(board[0])
    stones, libs = set(), set()
    stack = [(r, c)]
    while stack:
        rr, cc = stack.pop()
        if (rr, cc) in stones:
            continue
        stones.add((rr, cc))
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = rr + dr, cc + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            v = int(board[nr][nc])
            if v == 0:
                libs.add((nr, nc))
            elif v == color and (nr, nc) not in stones:
                stack.append((nr, nc))
    return stones, libs


def _remove_group(board, r: int, c: int) -> int:
    stones, _ = group(board, r, c)
    for rr, cc in stones:
        board[rr][cc] = 0
    return len(stones)


def _try_place(card: dict, st: dict, r: int, c: int):
    """落子模拟 → (new_board|None, captured)。None = 非法。"""
    c0 = rule_card.normalize(card)
    mv = c0["move"]
    if not _inside(st, r, c) or int(st["board"][r][c]) != 0:
        return None, 0
    p = int(st["turn"])
    board = [row[:] for row in st["board"]]
    board[r][c] = p
    captured = 0
    if mv["capture"] == "group_no_liberties":
        for rr, cc in list(_neighbors(st, r, c)):
            if int(board[rr][cc]) == _other(p):
                _, libs = group(board, rr, cc)
                if not libs:
                    captured += _remove_group(board, rr, cc)
    _, own_libs = group(board, r, c)
    if not own_libs and not bool(mv.get("suicide")):
        return None, 0
    return board, captured


def _ko_ok(card: dict, st: dict, new_hash: int) -> bool:
    ko = rule_card.normalize(card)["move"].get("ko")
    if ko == "simple":
        return st.get("prev_hash") != new_hash
    if ko == "super":
        return new_hash not in (st.get("prev_hash"), st.get("pos_hash"))
    return True


def is_legal(card: dict, st: dict, move: dict) -> bool:
    if st.get("terminal"):
        return False
    if move.get("pass"):
        return bool(rule_card.normalize(card)["move"].get("pass", True))
    try:
        r, c = int(move.get("r")), int(move.get("c"))
    except (TypeError, ValueError):
        return False
    board, _cap = _try_place(card, st, r, c)
    if board is None:
        return False
    return _ko_ok(card, st, _hash(board))


def legal_moves(card: dict, st: dict) -> list[dict]:
    c0 = rule_card.normalize(card)
    out = []
    for r in range(int(st["rows"])):
        for c in range(int(st["cols"])):
            if int(st["board"][r][c]) != 0:
                continue
            board, _cap = _try_place(c0, st, r, c)
            if board is None:
                continue
            if not _ko_ok(c0, st, _hash(board)):
                continue
            out.append({"r": r, "c": c})
    if c0["move"].get("pass", True):
        out.append({"pass": True})
    return out


def _region_scores(st: dict) -> tuple[dict, dict]:
    """空点连通区 → ({颜色: 区域大小}, {颜色: 区域列表})；只算单色包围。"""
    rows, cols = int(st["rows"]), int(st["cols"])
    board = st["board"]
    seen = set()
    terr = {1: 0, 2: 0}
    regions = {1: [], 2: []}
    for r in range(rows):
        for c in range(cols):
            if int(board[r][c]) != 0 or (r, c) in seen:
                continue
            stack = [(r, c)]
            cells, borders = set(), set()
            while stack:
                rr, cc = stack.pop()
                if (rr, cc) in cells:
                    continue
                cells.add((rr, cc))
                for nr, nc in _neighbors(st, rr, cc):
                    v = int(board[nr][nc])
                    if v == 0 and (nr, nc) not in cells:
                        stack.append((nr, nc))
                    elif v:
                        borders.add(v)
            seen |= cells
            if len(borders) == 1:
                who = next(iter(borders))
                terr[who] += len(cells)
                regions[who].append(sorted(cells))
    return terr, regions


def score(card: dict, st: dict) -> dict:
    """按卡里的 score.type 计分；返回 {1,2,winner,detail}。"""
    c = rule_card.normalize(card)
    kind = c["score"].get("type") or "area"
    board = st["board"]
    stones = {1: 0, 2: 0}
    for row in board:
        for v in row:
            if int(v) in (1, 2):
                stones[int(v)] += 1
    caps = {1: int((st.get("captures") or {}).get("1") or 0),
            2: int((st.get("captures") or {}).get("2") or 0)}
    terr, _regions = _region_scores(st)
    if kind == "capture":
        s1, s2 = caps[1], caps[2]
    elif kind == "territory":
        s1, s2 = terr[1] + caps[1], terr[2] + caps[2]
    elif kind == "none":
        s1, s2 = 0, 0
    else:                                   # area：子 + 围空
        s1, s2 = stones[1] + terr[1], stones[2] + terr[2]
    s2 += float(c["score"].get("komi") or 0.0)
    winner = 0 if abs(s1 - s2) < 1e-9 else (1 if s1 > s2 else 2)
    return {1: s1, 2: s2, "winner": winner,
            "detail": {"stones": stones, "territory": terr,
                       "captures": caps, "komi": c["score"].get("komi"),
                       "type": kind}}


def apply_move(card: dict, st: dict, move: dict) -> dict:
    """执行一手；非法 → {"ok": False}，状态不变。"""
    c0 = rule_card.normalize(card)
    if st.get("terminal"):
        return {"ok": False, "why": "终局"}
    if move.get("pass"):
        if not c0["move"].get("pass", True):
            return {"ok": False, "why": "该规则不允许停着"}
        st2 = copy.deepcopy(st)
        st2["passes"] = int(st2.get("passes") or 0) + 1
        st2["moves"] = int(st2.get("moves") or 0) + 1
        st2["turn"] = _other(int(st2["turn"]))
        st2["pos_hash"] = _hash(st2["board"])
        over = (c0["terminal"].get("two_passes", True)
                and st2["passes"] >= 2)
        st2["terminal"] = bool(over)
        if over:
            st2["score"] = score(c0, st2)
            st2["result"] = "双方停着，终局"
        return {"ok": True, "state": st2, "captured": 0,
                "pass": True, "terminal": bool(over),
                "result": st2.get("result") or "停着一手"}
    try:
        r, c = int(move.get("r")), int(move.get("c"))
    except (TypeError, ValueError):
        return {"ok": False, "why": "着法格式不对"}
    if not _inside(st, r, c):
        return {"ok": False, "why": "越界"}
    board, captured = _try_place(c0, st, r, c)
    if board is None:
        return {"ok": False, "why": "非法：已有子或自杀"}
    new_h = _hash(board)
    if not _ko_ok(c0, st, new_h):
        return {"ok": False, "why": "非法：打劫（重复上一局面）"}
    st2 = copy.deepcopy(st)
    st2["board"] = board
    st2["prev_hash"] = st.get("pos_hash")
    st2["pos_hash"] = new_h
    st2["passes"] = 0
    st2["moves"] = int(st2.get("moves") or 0) + 1
    st2["turn"] = _other(int(st2["turn"]))
    caps = dict(st2.get("captures") or {"1": 0, "2": 0})
    caps[str(int(st["turn"]))] = int(caps.get(str(int(st["turn"]))) or 0) + captured
    st2["captures"] = caps
    over = False
    if c0["terminal"].get("board_full", True):
        over = all(all(int(v) != 0 for v in row) for row in board)
    if over:
        st2["terminal"] = True
        st2["score"] = score(c0, st2)
        st2["result"] = "棋盘已满，终局"
    return {"ok": True, "state": st2, "captured": captured,
            "terminal": bool(over), "result": st2.get("result") or
            f"{'黑' if int(st['turn']) == 1 else '白'}落 ({r},{c})"}


# ── 规则自检：验证“卡里的规则”真的被执行，而不是抽错字 ──────────
def _probe_state(card: dict, board, turn: int) -> dict:
    st = new_state(card)
    st["rows"] = len(board)
    st["cols"] = len(board[0])
    st["board"] = [list(row) for row in board]
    st["turn"] = turn
    st["pos_hash"] = _hash(st["board"])
    st["prev_hash"] = None
    return st


def verify_card(card: dict, *, size: int | None = None) -> dict:
    """用通用探针检查卡的语义；返回 {ok, checks, failed}。"""
    c = rule_card.normalize(card)
    checks, failed = [], []

    def ck(name, cond, detail=""):
        checks.append({"name": name, "ok": bool(cond), "detail": str(detail)[:120]})
        if not cond:
            failed.append(name)

    bad = rule_card.validate(c)
    ck("卡可下（字段完整）", not bad, "; ".join(bad))
    if bad:
        return {"ok": False, "checks": checks, "failed": failed}

    st0 = new_state(c)
    legal = legal_moves(c, st0)
    n_empty = int(st0["rows"]) * int(st0["cols"])
    ck("空盘合法着法数 = 空点数(+停着)",
       len([m for m in legal if not m.get("pass")]) == n_empty,
       f"{len(legal)}")

    # 提子：白 (1,1) 被黑三面围住，黑落第四面 → 白被提
    if c["move"]["capture"] == "group_no_liberties" and min(st0["rows"], st0["cols"]) >= 3:
        b = [[0] * st0["cols"] for _ in range(st0["rows"])]
        b[1][1] = 2
        b[0][1] = b[1][0] = b[1][2] = 1
        st = _probe_state(c, b, 1)
        r = apply_move(c, st, {"r": 2, "c": 1})
        ck("提子：无气白子被提", r.get("ok") and int(r.get("captured") or 0) == 1,
           f"captured={r.get('captured')}")
        ck("提子后原格变空",
           r.get("ok") and int(r["state"]["board"][1][1]) == 0)
        ck("提子计数进入 captures",
           r.get("ok") and int(r["state"]["captures"]["1"]) == 1,
           str((r.get("state") or {}).get("captures")))

    # 自杀：四面黑子围住 (1,1)，白落 (1,1) 应非法（除非卡允许自杀）
    if not c["move"].get("suicide") and min(st0["rows"], st0["cols"]) >= 3:
        b = [[0] * st0["cols"] for _ in range(st0["rows"])]
        b[0][1] = b[1][0] = b[1][2] = b[2][1] = 1
        st = _probe_state(c, b, 2)
        r = apply_move(c, st, {"r": 1, "c": 1})
        ck("禁自杀：自填一气被拒绝", not r.get("ok"), r.get("why"))

    # 停着：两次停着 → 终局 + 有得分
    if c["move"].get("pass", True):
        st = new_state(c)
        r1 = apply_move(c, st, {"pass": True})
        r2 = apply_move(c, r1["state"], {"pass": True}) if r1.get("ok") else {}
        ck("两次停着 → 终局", bool(r2.get("terminal")), str(r2.get("result")))
        ck("终局计分可算", isinstance((r2.get("state") or {}).get("score"), dict)
           and (r2.get("state") or {}).get("score"), "")

    return {"ok": not failed, "checks": checks, "failed": failed}
