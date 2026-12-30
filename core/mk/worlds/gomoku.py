"""五子棋世界（2026-11-28，批次四）—— 一个规则清楚、能长期连打的棋类世界。

为什么是五子棋：棋盘小、规则硬、每一手都有可核对的胜负——正好用来验证
"世界只给规则与可供性，策略长在判断里"。这里**不写任何性格**：他走哪一手
由 `beat` 的 ε-greedy 启发决定，记分只进记分板（不是钱、不进房租）。

对手是规则启发，不学习：
  1. 自己能连五 → 立刻连五；
  2. 对方下一手能连五 → 堵；
  3. 其余按"四/活三/活二"的线型加权，在已有棋子附近取点。
每局结果写 journal（op="gomoku_run"），局数/胜负从留痕现算。

文献依据：
  · Sutton & Barto 2018, Reinforcement Learning: An Introduction —— 自对弈
    的信用分配（胜负要落到"这一手"上，故每局都留痕可反查）；
  · de Groot 1965, Thought and Choice in Chess —— 棋类前瞻/候选着法生成：
    人不是穷举全盘，而是在已有棋子附近找有意义的点。

存储：kv `gomoku.state`（棋盘/手数/胜负）、`gomoku.on`（开关，默认 0）、
`game.score.gomoku`（记分板读这里）。**记分不是钱**：CURRENCY 只用于
life.scoreboard，绝不进钱包/房租。
"""
from __future__ import annotations

import json
import random

from ..search import minimax
from ..util import now

try:                                  # 作为 core.* 导入（正常运行）
    from core.world.action import declare, lookup
except ImportError:                   # 测试里 core/ 直接在 sys.path 上，顶层包是 mk
    from world.action import declare, lookup

# 落子 = 在空点新增一个棋子（place），目标由坐标指定（coord）。
# 参数从 `place:<r>:<c>` 里解析，lookup 会原样给出 arg1=r, arg2=c。
declare("gomoku", "place", "place", "coord")


def semantics(aid: str):
    """gomoku 动作 id → ActionSem（place/coord + 行列入参）。"""
    return lookup("gomoku", aid)


N = 15                              # 15×15 标准棋盘
CURRENCY = "子"                     # 只用于记分板
ACTIVITIES = ("play",)              # 这个世界的活动：下棋

TOPICS = {
    "condition": {"label": "棋局",
                  "marks": ("棋局", "棋盘", "五子棋", "落子", "连五", "轮到")},
    "resource": {"label": "得分",
                 "marks": ("得分", "赢了几局", "输了几局", "记分", "胜局")},
    "activity": {"label": "下棋",
                 "marks": ("下棋", "对局", "玩五子", "走一步", "来一局")},
}

STATE_KEY = "gomoku.state"
ON_KEY = "gomoku.on"
SCORE_KEY = "game.score.gomoku"
SEED_KEY = "gomoku.seed"
NOTES_KEY = "gomoku.notes"
NOTES_LIMIT = 4000

DIRS = ((1, 0), (0, 1), (1, 1), (1, -1))
_ACT_LABELS = {"play": "五子棋", "place": "落子", "wait": "观棋"}
_PARAM_LABELS = {"place": "落点"}
_PARAM_UNITS = {}                     # 落点没有单位概念（如实声明空表）
EXTRA_VOCAB = ("棋盘", "落子", "连五", "黑子", "白子", "一局", "和棋")

WIN_SCORE = 10                      # 胜 +10、和 +2、负 0
DRAW_SCORE = 2
MAX_MOVES = N * N
WIN_VALUE = 10 ** 9                 # 搜索里的终局价值（不是记分）
PLAN_REPLY_LIMIT = 10               # 对手应手宽度（深度 2 下控制预算）

# 连续"观棋"上限（P0，2026-12-11）：`wait:board` 是可供性里唯一无风险、
# 可逆的动作，EFE 风险项对它恒 0，于是它能长期压过所有落子点。生产实测
# 单局 `gomoku:s1:a19328:c8a13569` 连续 15,675 拍选它、settled=0、盘上只有
# 22/225 子——盘永远不满，`beat()` 的判和永不触发，这一局就永远不结算，
# 把 `decision_log` 的分母污染成 58%（结算覆盖率算不出来）。
# 判据与 wordchain 的"连续想词超限"同构：连看 N 拍不落子 = 这一局下不去
# 了，按和棋收局（不判负：他没输，只是没走）。
WAIT_LIMIT = 3

# 每局结束都留痕；从 journal 现算局数与胜负（不靠内存计数）。
_RUN_OPS = ("gomoku_act", "gomoku_run")

# 影子账本用的奖励口径（与训练数据一致：只在终局给 ±2，和棋 0）。
_SHADOW_REWARD = {"win": 2.0, "loss": -2.0, "draw": 0.0}


def _state_key(st: dict) -> str:
    """局面指纹（影子账本 prev/next 用）：只取影响转移的字段。"""
    try:
        import hashlib
        raw = json.dumps([st.get("board"), st.get("turn"), st.get("moves")],
                         sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
    except Exception:
        return ""


# ── 小工具 ──────────────────────────────────────────────────
def _err(k, where: str, e) -> None:
    """异常留痕（不吞）：新路径出错必须能在 journal 里看见。"""
    try:
        k._journal("gomoku_err", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def _journal(k, op: str, after: dict) -> None:
    try:
        k._journal(op, "kv", None, after=after)
    except Exception as e:                                  # noqa: BLE001
        _err(k, f"journal:{op}", e)


def _empty_board() -> list[list[int]]:
    return [[0] * N for _ in range(N)]


def _default_state(seed: int = 0) -> dict:
    return {"board": _empty_board(), "turn": 1, "runs": 0,
            "wins": 0, "losses": 0, "draws": 0, "tick": 0,
            "moves": 0, "waits": 0, "seed": int(seed), "last": {}}


def _new_state(k, seed: int | None = None) -> dict:
    """开局：空盘、他执黑先手（turn=1）。

    seed 给了就可复现（harness/测试用）；没给就取 kv `gomoku.seed`，
    再没有用 `random`（game_loop 已按 episode/step 播种，可回放）。
    跨局的 runs/wins/losses/draws **必须保留**——game_loop 局末会调本函数
    预建下一局，早期版本在这里把统计清零，界面才看起来"从没输过"。
    """
    prev = _load(k) or {}
    if seed is None:
        base = k.kv_get(SEED_KEY)
        if base not in (None, ""):
            try:
                seed = int(base)
            except (TypeError, ValueError) as e:
                _err(k, "seed", e)
                seed = None
    if seed is None:
        seed = random.randrange(100000000)
    st = _default_state(int(seed))
    for key in ("runs", "wins", "losses", "draws"):
        try:
            st[key] = int(prev.get(key) or 0)
        except (TypeError, ValueError):
            pass
    return st


def _load(k) -> dict | None:
    """读棋盘；没有就 None（不替它开一局）。字段缺失按默认补齐。"""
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
    b = st.get("board")
    if not (isinstance(b, list) and len(b) == N
            and all(isinstance(row, list) and len(row) == N for row in b)):
        st["board"] = _empty_board()
    for key in ("turn", "runs", "wins", "losses", "draws", "tick",
                "moves", "waits", "seed"):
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


# ── 棋盘规则（世界物理，不是策略）────────────────────────────
def _in(r: int, c: int) -> bool:
    return 0 <= r < N and 0 <= c < N


def _five(board, r: int, c: int, p: int) -> bool:
    """落在 (r,c) 的 p 是否连成五子（含刚落的那颗）。"""
    for dr, dc in DIRS:
        n = 1
        for s in (1, -1):
            rr, cc = r + dr * s, c + dc * s
            while _in(rr, cc) and board[rr][cc] == p:
                n += 1
                rr += dr * s
                cc += dc * s
        if n >= 5:
            return True
    return False


def _pattern_score(cnt: int, open_ends: int) -> int:
    """线型价值：连五 > 活四 > 冲四 > 活三 > 眠三 > 活二。"""
    if cnt >= 5:
        return 1000000
    if cnt == 4:
        return 100000 if open_ends >= 1 else 10000
    if cnt == 3:
        return 5000 if open_ends == 2 else (800 if open_ends == 1 else 50)
    if cnt == 2:
        return 300 if open_ends == 2 else (80 if open_ends == 1 else 10)
    if cnt == 1:
        return 20 if open_ends == 2 else 5
    return 0


def _run_score(board, r: int, c: int, p: int) -> int:
    """假设在 (r,c) 放 p，四条线上的价值之和（前瞻一步）。"""
    total = 0
    for dr, dc in DIRS:
        cnt, open_ends = 1, 0
        for s in (1, -1):
            rr, cc = r + dr * s, c + dc * s
            while _in(rr, cc) and board[rr][cc] == p:
                cnt += 1
                rr += dr * s
                cc += dc * s
            if _in(rr, cc) and board[rr][cc] == 0:
                open_ends += 1
        total += _pattern_score(cnt, open_ends)
    return total


def _candidates(board) -> list[tuple[int, int]]:
    """候选点：已有棋子周围两格（de Groot 1965：人不会穷举全盘）。"""
    cells = set()
    any_stone = False
    for r in range(N):
        for c in range(N):
            if not board[r][c]:
                continue
            any_stone = True
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    rr, cc = r + dr, c + dc
                    if _in(rr, cc) and board[rr][cc] == 0:
                        cells.add((rr, cc))
    if not any_stone:
        return [(7, 7), (7, 8), (8, 7), (6, 7), (7, 6)]
    return sorted(cells)


def _rng(st: dict) -> random.Random:
    """固定种子可复现：局面 + 手数决定随机流。"""
    return random.Random(int(st.get("seed") or 0) * 1000003
                         + int(st.get("tick") or 0) * 97
                         + int(st.get("moves") or 0))


# ── 搜索用只读工具（纯函数：不改棋盘）─────────────────────────
def _board_tuple(board) -> tuple:
    """把 list[list[int]] 冻结成 tuple[tuple[int]]，给搜索当不可变状态。"""
    return tuple(tuple(int(v) for v in row) for row in board)


def _place(board, r: int, c: int, p: int) -> tuple:
    """在冻结棋盘上落一子，返回新棋盘（不修改入参）。"""
    rows = list(board)
    row = list(rows[r])
    row[c] = p
    rows[r] = tuple(row)
    return tuple(rows)


def _line_value(board, p: int) -> int:
    """全盘线型价值：只从每条连续段的起点计一次，避免正反重复计数。"""
    total = 0
    for dr, dc in DIRS:
        for r in range(N):
            for c in range(N):
                if board[r][c] != p:
                    continue
                pr, pc = r - dr, c - dc
                if _in(pr, pc) and board[pr][pc] == p:
                    continue                      # 不是段起点
                cnt = 0
                rr, cc = r, c
                while _in(rr, cc) and board[rr][cc] == p:
                    cnt += 1
                    rr += dr
                    cc += dc
                open_ends = 0
                if _in(pr, pc) and board[pr][pc] == 0:
                    open_ends += 1
                if _in(rr, cc) and board[rr][cc] == 0:
                    open_ends += 1
                total += _pattern_score(cnt, open_ends)
    return total


def _reply_moves(board, p: int, limit: int = PLAN_REPLY_LIMIT):
    """对手（p）的应手：先保证"能赢必走"，其余按攻防线型取前 limit。"""
    cands = _candidates(board)
    wins, blocks, scored = [], [], []
    for i, (r, c) in enumerate(cands):
        mine = _run_score(board, r, c, p)
        theirs = _run_score(board, r, c, 3 - p)
        if mine >= 1000000:
            wins.append((r, c))
        if theirs >= 1000000:
            blocks.append((r, c))
        scored.append((-(mine + 0.9 * theirs), i, r, c))
    if wins:
        return wins[:4]
    scored.sort()
    out = [(r, c) for _v, _i, r, c in scored[:limit]]
    for mv in blocks:                         # 我方成五点必须进入候选
        if mv not in out:
            out.append(mv)
    return out


def _eval_state(state) -> float:
    """叶节点评价（从黑方/他=1 的视角）：终局最大，否则线型差。"""
    board, _player, last = state
    if last is not None:
        r, c, p = last
        if _five(board, r, c, p):
            return float(WIN_VALUE if p == 1 else -WIN_VALUE)
    return float(_line_value(board, 1) - 1.1 * _line_value(board, 2))


def _choose_move(board, me: int, opp: int, rng: random.Random,
                 eps: float = 0.0,
                 mistake: float = 0.0) -> tuple[int, int] | None:
    """规则启发 + ε 随机：先赢、再堵、其余按线型价值取点。

    ε 只给"他"用（人的手会抖）。
    `mistake` 是**对手的难度**（2026-12-01）：低难度时对手会看漏一步，
    包括漏挡/漏赢——像初学者。高难度为 0，回到"机器不抖"。
    """
    cands = _candidates(board)
    if not cands:
        return None
    if mistake and rng.random() < mistake:
        return rng.choice(cands)
    # 自己能连五 → 立刻赢
    for r, c in cands:
        if _run_score(board, r, c, me) >= 1000000:
            return (r, c)
    # 对方下一手能连五 → 堵
    for r, c in cands:
        if _run_score(board, r, c, opp) >= 1000000:
            return (r, c)
    scored = []
    for r, c in cands:
        mine = _run_score(board, r, c, me)
        theirs = _run_score(board, r, c, opp)
        # 进攻略重于防守；随机小量只用于打破并列
        scored.append((1.2 * mine + 1.0 * theirs + rng.random() * 5.0, r, c))
    if eps and rng.random() < eps:
        return rng.choice(cands)
    scored.sort(key=lambda x: -x[0])
    return (scored[0][1], scored[0][2])


def _mistake(k) -> float:
    """对手看漏一步的概率（课程难度）：等级 1 最高，4 级起回到最优。

    之前对手永远 eps=0（机器不抖），1 级就无懈可击，他 169 局全负、
    看起来"没统计/一直重复"。难度引擎本来就有 level，这里让游戏解释它。
    """
    try:
        from ..adaptive import state as _adstate
        lvl = int(_adstate(k, "gomoku").get("level") or 1)
    except Exception:
        lvl = 1
    return max(0.0, min(0.30, 0.30 - 0.10 * (lvl - 1)))


def _count_stones(board, p: int) -> int:
    return sum(1 for row in board for v in row if v == p)


def _full(board) -> bool:
    return all(v for row in board for v in row)


def _board_moves(board) -> int:
    return sum(1 for row in board for v in row if v)


# ── 一局结束、记分、重置 ────────────────────────────────────
def _finish(k, st: dict, outcome: str, moves: int) -> int:
    """收一局：局数/胜负/记分入账 → 留痕 → 清盘开下一局。

    返回这一局的得分（胜 10 / 和 2 / 负 0）。记分只进
    `game.score.gomoku`（记分板），绝不进钱包。
    """
    points = {"win": WIN_SCORE, "draw": DRAW_SCORE, "loss": 0}.get(outcome, 0)
    st["runs"] = int(st.get("runs") or 0) + 1
    if outcome == "win":
        st["wins"] = int(st.get("wins") or 0) + 1
    elif outcome == "loss":
        st["losses"] = int(st.get("losses") or 0) + 1
    else:
        st["draws"] = int(st.get("draws") or 0) + 1
    after = _score(k) + points
    _set_score(k, after)
    _journal(k, "gomoku_run", {
        "result": outcome, "moves": int(moves), "tick": int(st.get("tick") or 0),
        "points": points, "score_after": after, "runs": st["runs"],
        "at": now()})
    # 一局收束 → 把影子缓冲落 kv（与 dungeon 在开局处 flush 同一语义）
    try:
        from .. import shadow as _shadow
        _shadow.flush_world(k)
    except Exception:
        pass
    # 清盘：保留跨局的计数与种子，重开一局（他仍执黑先手）
    st["board"] = _empty_board()
    st["turn"] = 1
    st["moves"] = 0
    st["waits"] = 0
    st["last"] = {"result": outcome}
    return points


# ── 契约：常量与现状 ────────────────────────────────────────
def status(k) -> dict:
    st = _load(k)
    sc = _score(k)
    if not st:
        return {"currency": CURRENCY, "balance": 0.0, "equity": 0.0,
                "daily_cost": 0.0, "activities": list(ACTIVITIES),
                "holding": 0, "runs": 0, "tick": 0}
    board = st["board"]
    return {"currency": CURRENCY, "balance": float(sc), "equity": float(sc),
            "daily_cost": 0.0, "activities": list(ACTIVITIES),
            "holding": _count_stones(board, 1), "runs": st["runs"],
            "wins": st["wins"], "losses": st["losses"], "tick": st["tick"],
            "moves": st["moves"], "turn": st["turn"]}


def read(k, topic: str):
    st = _load(k)
    if not st:
        return None
    board = st["board"]
    moves = _board_moves(board)
    if topic == "condition":
        whose = "轮到你" if st["turn"] == 1 else "轮到对手"
        return {"value": f"第 {moves} 手 · {whose}",
                "level": round(min(1.0, moves / float(MAX_MOVES)), 3),
                "range": "", "holding": _count_stones(board, 1)}
    if topic == "resource":
        sc = _score(k)
        return {"amount": int(sc), "worth": float(sc), "buffer_days": None}
    if topic == "activity":
        return {"holding": moves, "amount": float(_score(k)), "unit": CURRENCY}
    return None


def count(k, days: int = 1) -> dict:
    """最近 N 天的局数/胜/净得分——从 journal `gomoku_run` 现算。"""
    from datetime import datetime, timedelta, timezone
    cutoff = (datetime.now(timezone.utc)
              - timedelta(days=max(0.0, float(days)))
              ).isoformat(timespec="seconds")
    try:
        rows = k.db.execute(
            "SELECT after FROM journal WHERE op='gomoku_run' AND at >= ?",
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
        return {"activity": "play", "label": _ACT_LABELS["play"],
                "at": "", "detail": "还没开局"}
    return {"activity": "play", "label": _ACT_LABELS["play"],
            "at": now(), "detail": f"第 {_board_moves(st['board'])} 手"}


# ── 事件 ────────────────────────────────────────────────────
def event_text(op: str, d: dict) -> str:
    if op == "gomoku_act":
        r, c = d.get("r"), d.get("c")
        res = d.get("result") or ""
        return f"在棋盘上落子 {r},{c}：{res}。"
    if op == "gomoku_run":
        res = {"win": "赢了", "loss": "输了", "draw": "和棋"}.get(
            d.get("result"), d.get("result") or "结束")
        return (f"一盘五子棋下完：{res}，{d.get('moves', 0)} 手，"
                f"{int(d.get('points') or 0):+d} 分。")
    if op == "gomoku_err":
        return "五子棋里出了点岔子（已记在账上）。"
    return "棋盘上发生了一件事。"


def _feel(delta: float, why: str) -> dict:
    kind = "gain" if delta > 0 else ("cost" if delta < 0 else "flat")
    return {"dv": round(0.6 * min(1.0, abs(delta) / 10.0), 3),
            "da": 0.0, "why": why}


def events(k, since_id: int = 0, limit: int = 50) -> list[dict]:
    try:
        rows = k.db.execute(
            "SELECT id, at, op, after FROM journal WHERE op IN "
            "('gomoku_act','gomoku_run') AND id > ? "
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
                    "feel": _feel(delta, "棋盘上的胜负")})
    return out


def event_feel(k, event_id: int):
    for r in events(k, max(0, int(event_id) - 1), 3):
        if r["id"] == int(event_id):
            return {"id": r["id"], "kind": r["kind"], "at": r["at"],
                    "delta": r["delta"], "feel": r["feel"]}
    return None


def event_params(d: dict) -> dict:
    r, c = d.get("r"), d.get("c")
    return {"place": f"{r},{c}" if r is not None and c is not None else ""}


def event_result(d: dict):
    return d.get("result")


def activity_events(k, limit: int = 300) -> list[dict]:
    try:
        rows = k.db.execute(
            "SELECT id, at, after FROM journal WHERE op='gomoku_act' "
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
                    "activity": "play", "delta": 0.0})
    return out


# ── 选择（只枚举，不决定）────────────────────────────────────
def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    board = st["board"]
    cands = _candidates(board)
    # 成五/挡五的点永远进候选（不然 24 的上限可能把它们挤掉；
    # 这是可执行性，不是偏好——枚举顺序仍由规则决定）。
    urgent = [mv for mv in cands
              if _run_score(board, mv[0], mv[1], 1) >= 1000000
              or _run_score(board, mv[0], mv[1], 2) >= 1000000]
    urgent_set = set(urgent)
    ordered = urgent + [mv for mv in cands if mv not in urgent_set]
    out = []
    for r, c in ordered[:24]:
        out.append({"id": f"place:{r}:{c}", "kind": "probe",
                    "activity": "play", "label": f"落在 {r},{c}",
                    "exposure": 0.0, "reversible": 0.0, "latency": 0.0,
                    "info_gain": 0.2})
    # wait:board 的 reversible 从 1.0 降到 0.0（P0，2026-12-11）：EFE 的
    # risk = exposure × (0.5 if reversible else 1.0)，而 exposure 恒 0 →
    # 无论 reversible 是什么，风险项都是 0；真正让它长期胜出的是它缺
    # `info_gain` 键 → `_score` 走默认 gain=0.5，而落子点只有 0.2。
    # 「观棋」不是一条信息获取动作（盘面不变），给 0.0 才是如实读数；
    # 并且不标 reversible——空转不是"可逆的优点"。
    out.append({"id": "wait:board", "kind": "wait", "activity": "play",
                "label": _ACT_LABELS["wait"], "exposure": 0.0,
                "reversible": 0.0, "latency": 0.0, "info_gain": 0.0})
    return out


def plan(k, *, budget: int = 20000) -> dict | None:
    """搜索一手：深度 2 minimax + alpha-beta（棋型评分来自 _run_score/_line_value）。

    返回 {"aid","score","why","nodes"}；没有局面/不轮到他/没有合法点/预算
    耗尽 → None。aid 一定来自 affordances()（真实可执行）。
    `score∈[-1,1]` 是搜索价值的压缩；`why` 只写机制（minimax:…），
    不写"喜欢下哪里"。不修改棋盘。
    """
    try:
        return _plan(k, int(budget))
    except Exception as e:                                  # noqa: BLE001
        _err(k, "plan", e)
        return None


def _plan(k, budget: int) -> dict | None:
    if budget <= 0:
        return None
    st = _load(k)
    if not st or int(st.get("turn") or 0) != 1:
        return None
    affs = affordances(k)
    aid_set = {a["id"] for a in affs}
    root_moves = []
    for aid in aid_set:
        if not aid.startswith("place:"):
            continue
        try:
            _p, rs, cs = aid.split(":")
            mv = (int(rs), int(cs))
        except (TypeError, ValueError) as e:
            _err(k, "plan-aid", e)
            continue
        if _in(*mv) and st["board"][mv[0]][mv[1]] == 0:
            root_moves.append(mv)
    if not root_moves:
        return None
    # 保持 affordances 的顺序（确定性），并去重
    order = {a["id"]: i for i, a in enumerate(affs)}
    root_moves.sort(key=lambda mv: order[f"place:{mv[0]}:{mv[1]}"])
    board = _board_tuple(st["board"])

    def _actions(state):
        b, player, last = state
        if last is not None:
            lr, lc, lp = last
            if _five(b, lr, lc, lp):          # 上一手已连五：不再展开
                return []
        if player == 1:
            return [mv for mv in root_moves if b[mv[0]][mv[1]] == 0]
        return _reply_moves(b, 2)

    def _apply(state, action):
        b, player, _last = state
        r, c = action
        return (_place(b, r, c, player), 3 - player, (r, c, player))

    res = minimax((board, 1, None), _actions, _apply, _eval_state, 2,
                  alpha_beta=True, max_nodes=budget)
    if not res or res.get("action") is None:
        return None
    r, c = res["action"]
    aid = f"place:{r}:{c}"
    if aid not in aid_set:
        return None
    value = float(res.get("value") or 0.0)
    score = round(value / (abs(value) + 5000.0), 3)
    return {"aid": aid, "score": score,
            "why": f"minimax:d2+ab({int(res.get('nodes') or 0)}节点)",
            "nodes": int(res.get("nodes") or 0)}


def outcomes(k, limit: int = 50) -> list[dict]:
    try:
        rows = k.db.execute(
            "SELECT id, at, after FROM journal WHERE op='gomoku_act' "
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
        out.append({"id": f"act:{d.get('aid', '')}",
                    "result": str(d.get("result") or ""), "at": r["at"],
                    "journal_id": int(r["id"])})
    return out


def review(k) -> dict:
    st = _load(k)
    runs = int((st or {}).get("runs") or 0)
    wins = int((st or {}).get("wins") or 0)
    losses = int((st or {}).get("losses") or 0)
    return {"trades": runs, "wins": wins, "losses": losses,
            "win_rate": round(wins / runs, 3) if runs else 0.0,
            "avg_win": float(WIN_SCORE), "avg_loss": 0.0,
            "worst": 0, "summary": (f"下了 {runs} 局，胜 {wins}、负 {losses}；"
                                    f"记分 {_score(k)}。"),
            "recent": outcomes(k, 8)}


def attribution(k, min_events: int = 6, min_bucket: int = 2) -> dict:
    """留痕不足 → say=None（不编）；够局数也只说账上算得出的胜率。"""
    st = _load(k)
    n = int((st or {}).get("runs") or 0)
    if n < max(int(min_events), 1):
        return {"n": n, "say": None, "factors": [], "basis": []}
    wins = int(st.get("wins") or 0)
    say = (f"我在棋盘上留下 {n} 局的账：赢 {wins} 局、"
           f"胜率 {wins / n:.0%}。这是账上算的，不是猜的。")
    return {"n": n, "say": say,
            "factors": [{"name": "win_rate", "best": round(wins / n, 3),
                         "gap": 0.0}], "basis": []}


def decision_ops() -> tuple:
    return ("gomoku_act",)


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

    2026-12-07：原先默认 0，与另外 15 个世界的"默认开"相反——同一种器官
    两种默认，是配置分叉。默认值统一为开；关不关只由显式设置决定。
    """
    raw = k.kv_get(ON_KEY)
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def apply(k, aid: str, **_ignored) -> dict:
    """执行一手：place:r:c。物理在这里，策略不在这里。

    非法落子 → ok=False + why（不抛）；合法落子后由世界判五连、换手、
    对手应一手。一局结束（胜/负/和）→ 记分、留痕、清盘开下一局。
    """
    st = _load(k)
    if not st:
        return {"ok": False, "why": "还没有棋盘", "affordance": aid}
    aid = str(aid or "")
    parts = aid.split(":")
    if parts[0] == "wait":
        # 观棋：不落子，只让时间走一格（可供性里枚举了它，就要能执行）。
        # 卡死修复（P0，2026-12-11）：只走时间不判终局 → 这一局永无
        # run_done，`decision_log` 里全是未结算行（生产实测单局 15,675 拍）。
        # 与 wordchain「连续想词超限」同构：连看 WAIT_LIMIT 拍不落子就按
        # 和棋收局——他没输，只是这局下不下去了。
        st["waits"] = int(st.get("waits") or 0) + 1
        st["tick"] = int(st.get("tick") or 0) + 1
        if st["waits"] >= WAIT_LIMIT:
            moves = _board_moves(st["board"])
            reason = "连续观棋超限"
            _journal(k, "gomoku_act", {
                "aid": aid, "r": None, "c": None, "result": "draw",
                "moves": moves, "tick": int(st["tick"]), "at": now()})
            points = _finish(k, st, "draw", moves)
            _save(k, st)
            return {"ok": True, "action": "wait", "result": reason,
                    "points": points, "run_done": True, "won": False,
                    "draw": True, "affordance": aid}
        _save(k, st)
        return {"ok": True, "action": "wait", "result": "观棋",
                "run_done": False, "won": False, "draw": False,
                "affordance": aid}
    if parts[0] != "place" or len(parts) != 3:
        return {"ok": False, "why": f"不认识的下法 {aid}", "affordance": aid}
    try:
        r, c = int(parts[1]), int(parts[2])
    except (TypeError, ValueError) as e:
        _err(k, "apply-parse", e)
        return {"ok": False, "why": f"落点不合法 {aid}", "affordance": aid}
    board = st["board"]
    if not _in(r, c):
        return {"ok": False, "why": "超出棋盘", "affordance": aid}
    if st["turn"] != 1:
        return {"ok": False, "why": "还没轮到你", "affordance": aid}
    if board[r][c] != 0:
        return {"ok": False, "why": "这里已经有子了", "affordance": aid}

    # A4/第 3 步：W 的一步预测（只读）。必须在改棋盘之前问，才是“动作前”。
    _sig_before = _state_key(st)
    _pred = None
    try:
        from .. import shadow as _shadow
        _pred = _shadow.predict_world(k, "gomoku", st, aid, sem=semantics(aid))
    except Exception:
        _pred = None

    board[r][c] = 1
    st["moves"] = int(st.get("moves") or 0) + 1
    st["waits"] = 0                       # 落了子 → 连续观棋计数归零
    st["tick"] = int(st.get("tick") or 0) + 1
    st["last"] = {"r": r, "c": c}
    outcome = None
    if _five(board, r, c, 1):
        outcome = "win"
    elif _full(board):
        outcome = "draw"
    opp = None
    if outcome is None:
        mv = _choose_move(board, 2, 1, _rng(st), eps=0.0,
                          mistake=_mistake(k))
        if mv is not None:
            orow, ocol = mv
            board[orow][ocol] = 2
            st["moves"] = int(st["moves"]) + 1
            opp = [orow, ocol]
            if _five(board, orow, ocol, 2):
                outcome = "loss"
            elif _full(board):
                outcome = "draw"

    moves_after = int(st["moves"])
    result = outcome or "继续"
    _journal(k, "gomoku_act", {
        "aid": aid, "r": r, "c": c, "opp": opp, "result": result,
        "moves": moves_after, "tick": int(st["tick"]), "at": now()})
    points = 0
    if outcome:
        points = _finish(k, st, outcome, moves_after)
    _save(k, st)
    # 真实转移 vs W 的预测：记一条账（只记录，不调质/不决策）。
    if _pred is not None:
        try:
            from .. import shadow as _shadow
            _shadow.settle_world(k, _shadow.WorldStep(
                world="gomoku", action=aid, pred=_pred,
                sig_before=_sig_before, sig_after=_state_key(st),
                done=bool(outcome),
                reward=float(_SHADOW_REWARD.get(outcome or "", 0.0)),
                state_after=st))
        except Exception:
            pass
    return {"ok": True, "action": "place", "r": r, "c": c, "opp": opp,
            "result": result, "points": points, "run_done": bool(outcome),
            # 2026-12-01 修：game_loop/stages/strategy 只看 won；少了这个字段，
            # 每一盘"win"都会被记成失败（reward=-1、fails+1）。
            "won": outcome == "win", "draw": outcome == "draw",
            "affordance": aid}


def beat(k) -> dict:
    """世界的一拍：轮到他时自己走一手（ε-greedy 启发），对手在 apply 里应。

    长跑不冻结：一局结束（五连/和棋）立刻清盘开下一局，runs 只增不减。
    """
    if not on(k):
        return {"skipped": "gomoku.on=off"}
    st = _load(k)
    if not st:
        st = _new_state(k)
        _save(k, st)
    if st["turn"] != 1:
        # 正常流程不会走到这里（apply 内对手已经应过）；防御性换回他。
        st["turn"] = 1
        _save(k, st)
    mv = _choose_move(st["board"], 1, 2, _rng(st), eps=0.1)
    if mv is None:                       # 盘满且无子可落 = 和棋
        moves = _board_moves(st["board"])
        _journal(k, "gomoku_act", {"aid": "wait:board", "r": None, "c": None,
                                   "result": "draw", "moves": moves,
                                   "tick": int(st["tick"]), "at": now()})
        _finish(k, st, "draw", moves)
        _save(k, st)
        return {"tick": st["tick"], "moves": 0, "result": "draw",
                "run_done": True, "won": False, "draw": True}
    r = apply(k, f"place:{mv[0]}:{mv[1]}")
    st2 = _load(k) or st
    return {"tick": int(st2.get("tick") or 0),
            "moves": int(st2.get("moves") or 0),
            "runs": int(st2.get("runs") or 0),
            "result": r.get("result"), "run_done": r.get("run_done"),
            "won": r.get("won"),
            "act": {"id": f"place:{mv[0]}:{mv[1]}", "ok": r.get("ok"),
                    "why": r.get("why")}}


def fund(k, amount: float, kind: str = "gift") -> dict:
    """下棋不涉及转账：记分不是钱，绝不进钱包。"""
    return {"ok": False, "why": "五子棋里没有转账", "amount": amount}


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


def o_features(state: dict, affordances: list[dict]) -> dict | None:
    """世界适配器提供的 O 博弈头特征（Phase F3'：把棋盘编码收回世界层，
    避免认知层 mind_loop 硬编码具体棋类名）。"""
    if not isinstance(state, dict) or not isinstance(state.get("board"), list):
        return None
    try:
        import numpy as _np
        b = _np.asarray(state.get("board"), dtype=_np.int64)
        if b.shape != (15, 15):
            return None
        turn = int(state.get("turn") or 1)
        x = _np.zeros((3, 15, 15), _np.float32)
        x[0] = (b == turn)
        x[1] = (b == (3 - turn))
        last = state.get("last") or {}
        if isinstance(last, dict) and last.get("r") is not None:
            lr, lc = int(last.get("r")), int(last.get("c"))
            if 0 <= lr < 15 and 0 <= lc < 15:
                x[2, lr, lc] = 1.0
        av = (b == 0).astype(_np.float32).reshape(-1)
        aid_index: dict[str, int] = {}
        for c in affordances:
            aid = str(c.get("id") or "")
            parts = aid.split(":")
            if len(parts) != 3 or parts[0] not in ("place", "move"):
                continue
            try:
                rr, cc = int(parts[1]), int(parts[2])
            except (TypeError, ValueError):
                continue
            if 0 <= rr < 15 and 0 <= cc < 15:
                aid_index[aid] = rr * 15 + cc
        return {"x": x, "avail": av, "aid_index": aid_index}
    except Exception:                                      # noqa: BLE001
        return None


def render_svg(st: dict) -> str:
    """实时画面：棋盘 + 双方棋子（监督台卡片用）。"""
    board = st.get("board") or []
    n = len(board) or 15
    cell = 26
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n*cell} {n*cell}" '
             f'width="{min(420, n*cell)}" height="{min(420, n*cell)}">']
    parts.append('<rect width="100%" height="100%" fill="#c8a35f"/>')
    for i in range(n):
        parts.append(f'<line x1="{i*cell+cell/2}" y1="0" x2="{i*cell+cell/2}" y2="{n*cell}" stroke="#7a5c2e" stroke-width="0.5"/>')
        parts.append(f'<line x1="0" y1="{i*cell+cell/2}" x2="{n*cell}" y2="{i*cell+cell/2}" stroke="#7a5c2e" stroke-width="0.5"/>')
    for r, row in enumerate(board):
        for c, v in enumerate(row):
            if v in ("黑", "白") or v in (1, 2):
                color = "#111" if v in ("黑", 1) else "#fff"
                parts.append(f'<circle cx="{c*cell+cell/2}" cy="{r*cell+cell/2}" r="{cell/2-2}" fill="{color}" stroke="#555"/>')
    parts.append("</svg>")
    return "".join(parts)
