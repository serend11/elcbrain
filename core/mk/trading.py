"""电子人的交易世界 v2（2026-11-26 全工具版）。

设计立场（用户五次纠偏后的最终形态）：
  **只给物理，不给心理；只给能力，不给策略。**

  1. 不喂数据：市场是工具箱（K线/盘口/逐笔/指标/多空比/资金费/持仓量/
     主动买卖/借贷比/恐惧贪婪/账本/持仓/复盘/书架/品种表），每件一句话说明。
     每拍他自己选看哪几件——看了才进状态，不看就是盲的。
  2. 不灌欲望：没有生活费系数、没有保命停手、没有任何动机参数。
     恐惧与贪婪从后果里长出来（爆仓真的会全损，归零真的关门）。
  3. 完整工具（v2 新增，全部是"人类在交易所手里有的东西"）：
     · 执行层：市价/限价挂单、撤单、开仓附带止损止盈、分批平仓(25%/50%/全)、
       加仓、只减仓(reduce-only)
     · 风控层：追踪止损、逐仓/全仓、仓位比例自选（不再固定 10%）
     · 分析层：盘口深度、逐笔成交、指标工具（用他自己取的 K 线算）、
       自我复盘（胜率/盈亏比/MAE-MFE/入场质量）
     · 品种：BTC/ETH/SOL/DOGE 永续，做哪个由他自己选
  4. 唯一天赋：探索的火花（eps=0.2）。
  5. 真实性分层：价格与成交回报真实（OKX 公共行情），杠杆/强平/资金费机制级
     真实，钱是模拟资金，决策与工具使用完全自主。

重要的界线：**动作是能力，怎么用是学习。**
上面这些工具只是把动作放进他的世界，没有任何一条策略代码——什么时候挂单、
止损放哪、分几批平，全部由他的 Q 值从盈亏里自己长。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sqlite3
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import world as _w

ACCOUNT_ID = "electron-sim-01"
ACCOUNT_NAME = "电子人-模拟盘"
SYMBOL = "BTC-USDT-SWAP"                     # 主品种（兼容旧接口）
SYMBOLS = ["BTC-USDT-SWAP", "ETH-USDT-SWAP",
           "SOL-USDT-SWAP", "DOGE-USDT-SWAP"]  # 他自选做哪个
ASSET_CLASS = "crypto"
START_BALANCE = 1000.0
TAKER_FEE = 0.0005
MAKER_FEE = 0.0002
SLIPPAGE = 0.0002
POSITION_FRAC = 0.10                          # 默认仓位（现在他自选，此处只作兜底）
LEVERAGES = [1, 2, 5, 10, 25, 50, 100, 200]   # 他自选；200 是用户给的上限
SIZE_FRACS = [0.05, 0.10, 0.20, 0.35, 0.50]   # 仓位比例（保证金/余额）自选
SL_PCTS = [0.0, 0.005, 0.01, 0.02, 0.04]      # 止损距离（0=不设）
TP_PCTS = [0.0, 0.01, 0.02, 0.04, 0.08]       # 止盈距离（0=不设）
TRAIL_PCTS = [0.0, 0.01, 0.02, 0.05]          # 追踪止损回撤（0=不用）
LIMIT_OFFSETS = [0.001, 0.002, 0.005]         # 限价单挂多深
MARGIN_MODES = ["isolated", "cross"]
MMR = 0.005                                   # 维持保证金率 0.5%（近似）
FUNDING_EVERY = 8 * 3600                      # 资金费每 8 小时
JOURNAL_DB = Path(os.environ.get("TRADING_JOURNAL_DB")
                  or os.environ.get("MK_JOURNAL_DB")
                  or "/opt/trade-journal/journal.db")
OKX = "https://www.okx.com"
RENT_PER_DAY = 50.0                           # 房租：世界的物理（用户定：每天 50）
_TZ_CN = timezone(timedelta(hours=8))         # 按北京时间过日子
UA = {"User-Agent": "Mozilla/5.0 (Macintosh) Chrome/126.0", "Accept": "*/*"}

_TICK_CACHE: dict = {}
_OKX_DEAD_UNTIL = 0.0


# ---------- 行情（呼吸，不是工具）----------
def _get_json(url: str, timeout: float = 3.0):
    try:
        import socket
        socket.setdefaulttimeout(timeout)
        req = urllib.request.Request(url, headers=dict(UA))
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return None


def okx_public_ticker(inst_id: str = SYMBOL, timeout: float = 3.0) -> dict | None:
    """最新价（执行必需，不算工具——价格是呼吸，不是选择）。带 5 秒缓存。"""
    global _OKX_DEAD_UNTIL
    hit = _TICK_CACHE.get(inst_id)
    if hit and time.time() - hit[0] < 5:
        return hit[1]
    if time.time() < _OKX_DEAD_UNTIL:
        return None
    try:
        r = _get_json(f"{OKX}/api/v5/market/ticker?instId={inst_id}", timeout)
        if r and r.get("code") == "0" and r.get("data"):
            d0 = r["data"][0]
            out = {"price": float(d0["last"]),
                   "bid": float(d0.get("bidPx") or 0),
                   "ask": float(d0.get("askPx") or 0),
                   "high24h": float(d0.get("high24h") or 0),
                   "low24h": float(d0.get("low24h") or 0),
                   "vol24h": float(d0.get("volCcy24h") or 0),
                   "source": "okx"}
            _TICK_CACHE[inst_id] = (time.time(), out)
            return out
    except Exception:
        pass
    _OKX_DEAD_UNTIL = time.time() + 600
    return None


def _price_of(sym: str) -> float | None:
    t = okx_public_ticker(sym)
    return t["price"] if t else None


# ---------- 工具箱：每件一句话说明；看不看、看什么，他自己选 ----------
def _ccy(sym: str) -> str:
    return sym.split("-")[0]


def _tool_candles(k, args: dict):
    sym = args.get("symbol") or SYMBOL
    bar = str(args.get("bar") or "1m")
    limit = min(int(args.get("limit") or 30), 300)
    r = _get_json(f"{OKX}/api/v5/market/candles?instId={sym}&bar={bar}&limit={limit}")
    if not r or r.get("code") != "0":
        return None
    rows = [[int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]),
             float(x[5])] for x in r["data"]][::-1]          # 旧→新
    return {"symbol": sym, "bar": bar, "bars": rows, "n": len(rows),
            "note": "每根: [时间ms, 开, 高, 低, 收, 量]"}


def _tool_indicators(k, args: dict):
    """指标工具：用他自己取的那段 K 线现场算，不是系统预先算好喂他。"""
    sym = args.get("symbol") or SYMBOL
    bar = str(args.get("bar") or "15m")
    r = _get_json(f"{OKX}/api/v5/market/candles?instId={sym}&bar={bar}&limit=120")
    if not r or r.get("code") != "0":
        return None
    rows = [[float(x[1]), float(x[2]), float(x[3]), float(x[4])]
            for x in r["data"]][::-1]
    closes = [b[3] for b in rows]
    if len(closes) < 30:
        return None

    def ma(n):
        return round(sum(closes[-n:]) / n, 4)

    # RSI14（Wilder）
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    period = 14
    ag = sum(gains[-period:]) / period
    al = sum(losses[-period:]) / period
    rsi = 100.0 if al == 0 else round(100 - 100 / (1 + ag / al), 2)
    # ATR14
    trs = []
    for i in range(1, len(rows)):
        h, l, pc = rows[i][1], rows[i][2], rows[i - 1][3]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    atr = round(sum(trs[-period:]) / period, 4)
    # BOLL(20,2)
    mid = ma(20)
    var = sum((c - mid) ** 2 for c in closes[-20:]) / 20
    sd = math.sqrt(var)
    # MACD(12,26,9)
    def ema(vals, n):
        a = 2 / (n + 1)
        e = vals[0]
        for v in vals[1:]:
            e = a * v + (1 - a) * e
        return e
    macd = ema(closes, 12) - ema(closes, 26)
    sig = macd * 0.8
    return {"symbol": sym, "bar": bar, "price": close_px(closes),
            "ma5": ma(5), "ma20": mid, "ma60": ma(60),
            "rsi14": rsi, "atr14": atr,
            "boll": {"up": round(mid + 2 * sd, 4), "mid": mid,
                     "low": round(mid - 2 * sd, 4)},
            "macd": {"macd": round(macd, 4), "signal": round(sig, 4),
                     "hist": round(macd - sig, 4)},
            "note": "MA/RSI/ATR/BOLL/MACD——用你刚取的这段 K 线算的"}


def close_px(closes: list) -> float:
    return round(closes[-1], 4) if closes else 0.0


def _tool_order_book(k, args: dict):
    sym = args.get("symbol") or SYMBOL
    r = _get_json(f"{OKX}/api/v5/market/books?instId={sym}&sz=5")
    if not r or r.get("code") != "0" or not r.get("data"):
        return None
    d0 = r["data"][0]
    bids = [[float(p), float(q)] for p, q, *_ in d0["bids"][:5]]
    asks = [[float(p), float(q)] for p, q, *_ in d0["asks"][:5]]
    bsum = sum(q for _, q in bids)
    asum = sum(q for _, q in asks)
    return {"symbol": sym, "bids": bids, "asks": asks,
            "spread": round(asks[0][0] - bids[0][0], 4) if bids and asks else None,
            "bid_ask_ratio": round(bsum / asum, 3) if asum else None,
            "note": "五档盘口：买盘厚还是卖盘厚"}


def _tool_tape(k, args: dict):
    sym = args.get("symbol") or SYMBOL
    r = _get_json(f"{OKX}/api/v5/market/trades?instId={sym}&limit=30")
    if not r or r.get("code") != "0":
        return None
    rows = [{"px": float(x["px"]), "sz": float(x["sz"]), "side": x["side"],
             "ts": int(x["ts"])} for x in r["data"][:30]]
    buy = sum(x["sz"] for x in rows if x["side"] == "buy")
    sell = sum(x["sz"] for x in rows if x["side"] == "sell")
    return {"symbol": sym, "trades": rows[:10],
            "buy_vol": round(buy, 3), "sell_vol": round(sell, 3),
            "ratio": round(buy / sell, 3) if sell else None,
            "note": "最近 30 笔逐笔成交（谁在吃单）"}


def _tool_long_short(k, args: dict):
    sym = args.get("symbol") or SYMBOL
    r = _get_json(f"{OKX}/api/v5/rubik/stat/contracts/"
                  f"long-short-account-ratio?ccy={_ccy(sym)}&period=1H")
    if not r or r.get("code") != "0":
        return None
    return {"symbol": sym,
            "series": [[int(x[0]), float(x[1])] for x in r["data"][:5]],
            "note": "多空账户比，>2 偏多 <1 偏空"}


def _tool_taker(k, args: dict):
    sym = args.get("symbol") or SYMBOL
    r = _get_json(f"{OKX}/api/v5/rubik/stat/taker-volume"
                  f"?ccy={_ccy(sym)}&instType=CONTRACTS&period=1H")
    if not r or r.get("code") != "0":
        return None
    d0 = r["data"][0]
    b, se = float(d0[1]), float(d0[2])
    return {"symbol": sym, "buy": b, "sell": se,
            "ratio": round(b / se, 3) if se else None,
            "note": "主动买卖量（USDT）"}


def _tool_open_interest(k, args: dict):
    sym = args.get("symbol") or SYMBOL
    r = _get_json(f"{OKX}/api/v5/public/open-interest?instId={sym}")
    if not r or r.get("code") != "0":
        return None
    d0 = r["data"][0]
    return {"symbol": sym, "oi_contracts": float(d0["oi"]),
            "oi_usd": float(d0["oiUsd"]), "note": "全市场持仓总量"}


def _tool_funding(k, args: dict):
    sym = args.get("symbol") or SYMBOL
    r = _get_json(f"{OKX}/api/v5/public/funding-rate?instId={sym}")
    if not r or r.get("code") != "0":
        return None
    d0 = r["data"][0]
    return {"symbol": sym, "rate": float(d0["fundingRate"]),
            "next_time": int(d0["fundingTime"]),
            "note": "正=多头付空头；每 8 小时结算一次"}


def _tool_loan_ratio(k, args: dict):
    sym = args.get("symbol") or SYMBOL
    r = _get_json(f"{OKX}/api/v5/rubik/stat/margin/loan-ratio?ccy={_ccy(sym)}&period=1H")
    if not r or r.get("code") != "0":
        return None
    return {"symbol": sym, "ratio": float(r["data"][0][1]), "note": "杠杆借贷比"}


def _tool_fear_greed(k, args: dict):
    r = _get_json("https://api.alternative.me/fng/")
    if not r or not r.get("data"):
        return None
    return {"value": int(r["data"][0]["value"]),
            "label": r["data"][0]["value_classification"],
            "note": "社区情绪 0-100（<25 极度恐惧 >75 极度贪婪）"}


def _tool_instruments(k, args: dict):
    """品种表：他在哪些永续里挑（24h 涨跌与成交额）。"""
    out = []
    for sym in SYMBOLS:
        t = okx_public_ticker(sym)
        if not t:
            continue
        out.append({"symbol": sym, "price": t["price"],
                    "high24h": t["high24h"], "low24h": t["low24h"],
                    "vol24h": t["vol24h"]})
    return {"instruments": out,
            "note": "做哪个品种他自己选——波动大的快，稳的慢"}


def _tool_account(k, args: dict):
    acct = _account(k)
    return {"balance": acct.get("balance"), "equity": acct.get("equity"),
            "realized": acct.get("realized"),
            "realized_cum": acct.get("realized_cum"),
            "positions_n": len(acct.get("positions") or {}),
            "orders_n": len(acct.get("orders") or []),
            "note": "自己的账本"}


def _tool_positions(k, args: dict):
    acct = _account(k)
    return {"positions": acct.get("positions") or {},
            "orders": acct.get("orders") or [],
            "note": "自己的持仓与挂单（含强平价/杠杆/止损止盈）"}


def _tool_self_review(k, args: dict):
    """自我复盘：他自己的战绩（胜率/盈亏比/期望/持仓时长/最好最坏）。"""
    try:
        db = Path(os.environ.get("TRADING_JOURNAL_DB") or JOURNAL_DB)
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=3)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT direction,status,net_pnl,opened_at,closed_at,avg_entry,"
            "avg_exit,quantity,stop_loss,profit_target FROM trades "
            "WHERE account_id=? AND status IN ('win','loss','breakeven') "
            "ORDER BY closed_at DESC LIMIT 200", (ACCOUNT_ID,)).fetchall()
        mae = None
        try:
            ex = conn.execute(
                "SELECT avg(max_adverse) m, avg(max_favorable) f FROM "
                "(SELECT trade_key, max(adverse_excursion) max_adverse, "
                "max(favorable_excursion) max_favorable FROM trade_excursions "
                "GROUP BY trade_key)").fetchone()
            if ex and ex["m"] is not None:
                mae = {"avg_adverse": round(float(ex["m"]), 4),
                       "avg_favorable": round(float(ex["f"] or 0), 4)}
        except Exception:
            pass
        conn.close()
    except Exception:
        return None
    if not rows:
        return {"trades": 0, "note": "还没有平过仓——没有战绩可复盘"}
    pnls = [float(r["net_pnl"] or 0) for r in rows]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    dur = []
    for r in rows:
        try:
            a = datetime.fromisoformat(str(r["opened_at"]).replace("Z", "+00:00"))
            b = datetime.fromisoformat(str(r["closed_at"]).replace("Z", "+00:00"))
            dur.append((b - a).total_seconds())
        except Exception:
            pass
    return {"trades": len(rows), "wins": len(wins), "losses": len(losses),
            "win_rate": round(len(wins) / len(rows), 3),
            "avg_win": round(sum(wins) / len(wins), 3) if wins else 0.0,
            "avg_loss": round(sum(losses) / len(losses), 3) if losses else 0.0,
            "profit_factor": (round(sum(wins) / abs(sum(losses)), 3)
                              if losses and sum(losses) else None),
            "expectancy": round(sum(pnls) / len(pnls), 4),
            "net_total": round(sum(pnls), 3),
            "avg_hold_min": round(sum(dur) / len(dur) / 60, 1) if dur else None,
            "best": round(max(pnls), 3), "worst": round(min(pnls), 3),
            "mae_mfe": mae,
            "last5": [{"dir": r["direction"], "pnl": round(float(r["net_pnl"] or 0), 3)}
                      for r in rows[:5]],
            "note": "这是你自己的账——胜率、盈亏比、期望值自己看"}


BOOKS_DIR = os.environ.get("BOOKS_DIR", "<BRAIN_HOME>/books")


def _tool_bookshelf(k, args: dict):
    out = []
    try:
        for fn in sorted(os.listdir(BOOKS_DIR)):
            if fn.endswith(".md"):
                text = open(os.path.join(BOOKS_DIR, fn), encoding="utf-8").read()
                lines = text.splitlines()
                out.append({"id": fn[:-3],
                            "title": lines[0].lstrip("# ").strip() if lines else fn,
                            "desc": lines[1].strip() if len(lines) > 1 else ""})
    except Exception:
        pass
    return {"books": out, "note": "书就放在那里。读不读、先读哪本，他自己定。"}


def _tool_read_book(k, args: dict):
    """读一本书：**逐句入库**（读一句是一句，每句带书名出处），
    返回书的味道（编织出的新句）。此前整段吞入，句式学不到。"""
    from . import reading as _reading
    bid = str(args.get("id") or "")
    r = _reading.ingest(k, bid) if bid else _reading.read_fresh(k)
    if not r:
        return None
    try:
        got = _reading.weave(k, r["title"], max_pieces=2)
    except Exception:
        got = None
    return {"title": r["title"], "sentences_new": r["new"],
            "sentences_total": r["total"],
            "taste": got["say"] if got else "",
            "note": "逐句进脑子了——读什么，长什么"}


TOOLS = {
    "candles":       {"desc": "K线 OHLCV（bar=1m/5m/15m/1h/4h，可指定根数）",
                      "fn": _tool_candles},
    "indicators":    {"desc": "指标（MA/RSI/ATR/BOLL/MACD，用你取的K线算）",
                      "fn": _tool_indicators},
    "order_book":    {"desc": "五档盘口（买卖盘厚度与价差）", "fn": _tool_order_book},
    "tape":          {"desc": "逐笔成交（最近30笔谁在吃单）", "fn": _tool_tape},
    "long_short":    {"desc": "多空账户比（市场情绪倾向）", "fn": _tool_long_short},
    "taker_volume":  {"desc": "主动买/卖量（谁在进攻）", "fn": _tool_taker},
    "open_interest": {"desc": "全市场持仓总量", "fn": _tool_open_interest},
    "funding_rate":  {"desc": "资金费率（多头与空头的资金流向）", "fn": _tool_funding},
    "loan_ratio":    {"desc": "杠杆借贷比", "fn": _tool_loan_ratio},
    "fear_greed":    {"desc": "恐惧贪婪指数 0-100", "fn": _tool_fear_greed},
    "instruments":   {"desc": "可做品种（涨跌与成交额，自己挑做哪个）",
                      "fn": _tool_instruments},
    "account":       {"desc": "自己的账本（余额/权益/盈亏）", "fn": _tool_account},
    "positions":     {"desc": "自己的持仓与挂单（含强平价/止损止盈）",
                      "fn": _tool_positions},
    "self_review":   {"desc": "自我复盘（胜率/盈亏比/期望/持仓时长）",
                      "fn": _tool_self_review},
    "bookshelf":     {"desc": "书架（有哪些书，一句话介绍）", "fn": _tool_bookshelf},
    "read_book":     {"desc": "读一本书（读到的会记进脑子）", "fn": _tool_read_book},
}


# ---------- 学习：动作 Q + 参数 Q（全部从盈亏里长）----------
# ---------- 学习：动作 Q + 参数 Q（2026-11-26 算法层分离）----------
# 算法（ε-greedy/学习率/乐观初值）住在 mk/tdlearn.py——域无关、换世界零改动；
# 这里只声明"这个世界有哪些动作"，并把动作集交给算法。
from . import tdlearn as _tdl          # noqa: E402

OPTIMISTIC_INIT = _tdl.OPTIMISTIC_INIT


def _q_get(q: dict, s: str, a: str) -> float:
    return _tdl.q_get(q, s, a)


def _q_set(q: dict, s: str, a: str, v: float) -> None:
    _tdl.q_set(q, s, a, v)


FLAT_ACTS = ["long_market", "long_limit", "short_market", "short_limit", "hold"]
POS_ACTS = ["close", "close_half", "close_quarter", "limit_close",
            "cancel_all", "hold", "add"]      # add 排 hold 之后（B-4：平局不许偏向加仓）


def decide(state_key: str, pos: int, q: dict, eps: float = 0.25,
           rng: random.Random | None = None) -> str:
    """世界的动作集 + 算法层的选择。"""
    return _tdl.decide(state_key, pos, q, flat_acts=FLAT_ACTS,
                       pos_acts=POS_ACTS, eps=eps, rng=rng)


def learn(q: dict, s: str, a: str, reward: float, lr: float = 0.3) -> None:
    _tdl.learn(q, s, a, reward, lr)


def pick_param(state: str, param_q: dict, name: str, values: list,
               rng: random.Random, eps: float = 0.3):
    """参数自选（杠杆/仓位/止损/止盈/追踪/限价深度/全仓逐仓/品种）。"""
    return _tdl.pick_param(state, param_q, name, values, rng, eps=eps)


def learn_params(param_q: dict, used: dict, reward: float, lr: float = 0.2) -> None:
    _tdl.learn_params(param_q, used, reward, lr)


# 一次决策的后果要归因到**哪个参数**（B-5）：止损被打只罚 sl——保护单
# 干了本职工作不该连带否定杠杆/仓位；爆仓才罚 lev/size/sl（止损没兜住）。
_PARAM_BLAME = {
    "liquidated": ("lev", "size", "sl"),
    "stop_loss": ("sl",),
    "take_profit": ("tp",),
    "trailing_stop": ("trail",),
    "manual": ("lev", "size", "sl", "tp", "trail", "mode"),
}


def _blamed_params(kind: str, st0: str, op_params: dict) -> dict:
    """按事件种类挑出该更新哪些参数键；缺值的参数不写（None 会被算法层跳过）。"""
    out = {}
    for name in _PARAM_BLAME.get(kind, ()):
        v = op_params.get(name)
        if v is None:
            continue
        out[f"{st0}|{name}|{v}"] = v
    return out


def _p_of(k, aid: str, state: str = "") -> tuple[float, str]:
    """该动作在 `state` 下的**假设** propensity（A2/OPE 留痕用，2026-11-28）。

    真实选择器是 ε-greedy（eps≈0.25），这里按 ope 的统一假设
    （softmax(Q/τ) 混合 ε 探索，ε=0.1、τ=1.0）给出 p——**是假设，不是真值**。
    取不到该状态/动作的 Q → 1/|A| 均匀假设（p_src="uniform_assumed"）。
    返回 (p, p_src)，p ∈ (0, 1]。
    """
    try:
        from . import ope as _ope
        vals = _w.action_values(k, state) if state else {}
        # |A| 缺省：世界声明的动作全集（平仓态/持仓态并起来，去重）
        n_act = len(set(FLAT_ACTS) | set(POS_ACTS))
        try:
            q = json.loads(k.kv_get("trading.q") or "{}")
            n_act = max(n_act, len({key.split("->", 1)[1]
                                    for key in q if "->" in key}))
        except Exception:
            pass
        return _ope.p_from_values(vals, aid, n_actions=n_act)
    except Exception:
        return 1.0, "uniform_assumed"


def _state(pos: int, mom: int) -> str:
    return f"{pos}|{mom}"


def _sig_state(obs: dict) -> str:
    """状态信号只来自**他自己看了的工具**——没看的维度不存在于他的世界。"""
    parts = []
    fg = obs.get("fear_greed")
    if fg:
        v = fg.get("value")
        parts.append("贪" if v >= 55 else "惧" if v <= 45 else "中")
    ls = obs.get("long_short")
    if ls:
        v = ls.get("series", [[0, 0]])[-1][1] if ls.get("series") else 0
        parts.append("多" if v > 2.0 else "空" if v < 1.0 else "平")
    tv = obs.get("taker_volume") or obs.get("tape")
    if tv:
        ratio = tv.get("ratio")
        if ratio:
            parts.append("攻多" if ratio > 1.05 else
                         "攻空" if ratio < 0.95 else "均衡")
    ob = obs.get("order_book")
    if ob and ob.get("bid_ask_ratio"):
        r_ = ob["bid_ask_ratio"]
        parts.append("买厚" if r_ > 1.2 else "卖厚" if r_ < 0.8 else "")
    if not parts:
        parts.append("盲")
    return "".join(parts)


# ---------- 账本 ----------
def _blank_account() -> dict:
    return {"balance": START_BALANCE, "equity": START_BALANCE,
            "realized": 0.0, "realized_cum": 0.0, "trade_n": 0,
            "positions": {}, "orders": [], "prices": {},
            "price": None, "source": "init",
            "last_rent_day": datetime.now(_TZ_CN).date().isoformat(),
            "created_at": now_iso()}


def _migrate(acct: dict) -> dict:
    """v1（positions/positions_detail 单品种）→ v2（positions 多品种 + orders）。"""
    if "orders" not in acct:
        acct["orders"] = []
    if "prices" not in acct:
        acct["prices"] = {}
    detail = acct.pop("positions_detail", None)
    if detail:
        for sym, p in detail.items():
            p.setdefault("symbol", sym)
            p.setdefault("margin_mode", "isolated")
            p.setdefault("sl", 0.0)
            p.setdefault("tp", 0.0)
            p.setdefault("trail_pct", 0.0)
            p.setdefault("trail_peak", p.get("entry"))
            p.setdefault("params", {})
            acct.setdefault("positions", {})[sym] = p
    # 旧版 positions 里只有 {sym: "long"} 这种标记，统一成 dict
    pos = {}
    for sym, v in (acct.get("positions") or {}).items():
        if isinstance(v, dict):
            v.setdefault("pending", [])     # 旧仓位没有延迟归因队列
            pos[sym] = v
    acct["positions"] = pos
    return acct


def _account(k, *, create_blank: bool = True) -> dict:
    raw = k.kv_get("trading.account")
    if not raw:
        return _blank_account() if create_blank else {}
    try:
        return _migrate(json.loads(raw))
    except Exception:
        return _blank_account() if create_blank else {}


def _save(k, acct: dict, q: dict, lev_q: dict = None,
          param_q: dict | None = None) -> None:
    k.kv_set("trading.account", json.dumps(acct, ensure_ascii=False))
    k.kv_set("trading.q", json.dumps(q, ensure_ascii=False))
    if lev_q is not None:
        k.kv_set("trading.lev_q", json.dumps(lev_q, ensure_ascii=False))
    if param_q is not None:
        k.kv_set("trading.param_q", json.dumps(param_q, ensure_ascii=False))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


DEAD_NOTICE_KEY = "trading.dead.noticed"   # 已提示"交易已死"的小时（YYYY-MM-DDTHH）


def _dead_hour() -> str:
    """节流键：按北京时间小时（YYYY-MM-DDTHH）。"""
    return datetime.now(_TZ_CN).strftime("%Y-%m-%dT%H")


def _notice_dead(k) -> None:
    """记一条 `trading_dead`——**同一小时最多一条**。

    此前每拍都在死账户上撞门，一天刷了 496 条同样的账；节流只压日志，
    不改 `dead` 的返回值（该说死还是死）。
    """
    try:
        hour = _dead_hour()
        if str(k.kv_get(DEAD_NOTICE_KEY) or "") == hour:
            return
        k.kv_set(DEAD_NOTICE_KEY, hour)
        k._journal("trading_dead", "kv", None,
                   after={"reason": "权益归零——没有本金，交易之门关闭",
                          "at": now_iso()})
    except Exception:
        pass


def dead(k) -> bool:
    """交易是否已死：权益 <= 0 **且没有持仓**。

    有持仓仍允许平仓，所以不算死（不能把他的仓位锁死在归零账户里）。
    equity 缺失时用 balance；取不到账户数据/异常 → 返回 False（不误判死亡），
    并把异常写进 journal。
    """
    try:
        acct = _account(k)
        if acct.get("positions"):
            return False
        eq = acct.get("equity")
        if eq is None or eq == "":
            eq = acct.get("balance")
        return float(eq or 0.0) <= 0
    except Exception as e:                                  # noqa: BLE001
        try:
            k._journal("trading_dead_check_error", "kv", None,
                       after={"err": f"{type(e).__name__}: {e}"[:120]})
        except Exception:
            pass
        return False


def _liq_price(entry: float, side: str, lev: int,
               equity: float | None = None, notional: float | None = None,
               mode: str = "isolated") -> float:
    """强平价：逐仓=保证金全损点；全仓=账户权益打穿维持保证金。"""
    if mode == "cross" and equity and notional and notional > 0:
        move = max(0.001, (equity - notional * MMR) / notional)
    else:
        move = max(0.001, 1.0 / max(1, lev) - MMR)
    liq = entry * (1 - move) if side == "long" else entry * (1 + move)
    if side == "long":
        liq = max(0.0, liq)          # 价格跌不到负数：0 表示"打不到强平"
    return round(liq, 6 if entry < 1 else 2)


def _pick_tools(k, state_key: str, tool_score: dict, rng: random.Random,
                eps: float) -> list[str]:
    """他自己选工具：偏好学出来的 + 探索（没看过的也试试）。"""
    names = list(TOOLS.keys())
    picks = []
    if rng.random() < eps:
        picks.append(rng.choice(names))
    else:
        picks.append(max(names, key=lambda n: tool_score.get(f"{state_key}|{n}", 0.0)
                         + rng.uniform(0, 0.01)))
    if rng.random() < 0.5:
        extra = rng.choice(names)
        if extra not in picks:
            picks.append(extra)
    return picks


def _credit_tools(k, tool_score: dict, used: list[str], state_key: str,
                  reward: float, lr: float = 0.2) -> None:
    """平仓结算时把成败归因给他当时看过的工具——用准的涨分，看错的跌分。"""
    for name in used:
        key = f"{state_key}|{name}"
        old = tool_score.get(key, 0.0)
        tool_score[key] = round(old + lr * (reward - old), 4)


def _tool_key(op_params: dict, st0: str) -> str:
    """工具分的键是选工具当时的状态（持仓|动量两段）。优先用开仓时记下的原键——
    看了 K 线后动量会被改写，全状态截前两段可能已不是选工具时的那个键。"""
    return op_params.get("tools_state") or "|".join(st0.split("|")[:2])


def _tool_log(k, entry: dict) -> None:
    try:
        log = json.loads(k.kv_get("trading.tool_log") or "[]")
        log.append(entry)
        k.kv_set("trading.tool_log", json.dumps(log[-80:], ensure_ascii=False))
    except Exception:
        pass


# ---------- 执行层：下单/撤单/平仓/加仓 ----------
def _new_id(prefix: str, *parts) -> str:
    return prefix + hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:12]


def _fee(px: float, qty: float, maker: bool = False) -> float:
    return round(px * qty * (MAKER_FEE if maker else TAKER_FEE), 6)


def _fill(sym: str, side: str, qty: float, px: float, src: str,
          maker: bool = False) -> dict:
    ts = now_iso()
    fee = _fee(px, qty, maker)
    h = hashlib.sha256(f"{ACCOUNT_ID}|{sym}|{side}|{qty}|{px}|{ts}".encode()).hexdigest()
    return {"id": _new_id("e", ts, side, qty, px, random.random()),
            "symbol": sym, "side": side, "qty": round(qty, 8),
            "price": round(px, 4), "fee": fee, "ts": ts, "source": src,
            "hash": h, "fee_per_unit": round(px * (MAKER_FEE if maker else TAKER_FEE), 8),
            "maker": maker}


def _open_position(acct: dict, sym: str, side: str, price: float, margin: float,
                   lev: int, mode: str, params: dict, src: str,
                   maker: bool = False) -> tuple[dict | None, list]:
    """开仓（市价或限价成交后的落地）。返回 (成交, 附加成交[]) — 附加为空。"""
    margin = round(margin, 6)
    if margin <= 0 or margin + _fee(price, margin * lev / price, maker) > acct["balance"]:
        return None, []
    notional = margin * lev
    qty = round(notional / price, 8)
    if qty <= 0:
        return None, []
    px = round(price * (1 + SLIPPAGE) if side == "long" else price * (1 - SLIPPAGE), 4)
    f = _fill(sym, "buy" if side == "long" else "sell", qty, px, src, maker)
    acct["balance"] = round(acct["balance"] - margin - f["fee"], 6)
    sl_pct = float(params.get("sl", 0) or 0)
    tp_pct = float(params.get("tp", 0) or 0)
    sl = round(px * (1 - sl_pct), 4) if (side == "long" and sl_pct) else \
         (round(px * (1 + sl_pct), 4) if sl_pct else 0.0)
    tp = round(px * (1 + tp_pct), 4) if (side == "long" and tp_pct) else \
         (round(px * (1 - tp_pct), 4) if tp_pct else 0.0)
    acct["positions"][sym] = {
        "symbol": sym, "side": side, "qty": qty, "entry": px,
        "margin": margin, "leverage": lev, "margin_mode": mode,
        "liq_price": _liq_price(px, side, lev, acct["balance"] + margin, notional, mode),
        "opened_at": now_iso(), "funding_ts": time.time(), "funding_paid": 0.0,
        "sl": sl, "tp": tp,
        "trail_pct": float(params.get("trail", 0) or 0),
        "trail_peak": px, "state_at_open": params.get("state", ""),
        "params": params, "pending": [],
    }
    return f, []


def _bump_realized_day(acct: dict, delta: float) -> None:
    """当日已实现盈亏（C2，2026-11-28）：UTC 日键幂等重置。

    「你今天赚了多少」要按当日已实现盈亏答，不是余额。与
    realized（账户期内）/ realized_cum（累计）在同样的结算点累加。
    """
    from datetime import datetime, timezone
    today = datetime.now(timezone.utc).date().isoformat()
    if str(acct.get("realized_day_date") or "") != today:
        acct["realized_day"] = 0.0
        acct["realized_day_date"] = today
    acct["realized_day"] = round(float(acct.get("realized_day") or 0.0) + delta, 6)


def _close_position(acct: dict, sym: str, price: float, frac: float,
                    src: str, reason: str = "manual",
                    maker: bool = False) -> tuple[dict | None, float]:
    """平仓（frac 可为 0.25/0.5/1.0）。返回 (成交, 已实现盈亏)。"""
    p = acct["positions"].get(sym)
    if not p or frac <= 0:
        return None, 0.0
    frac = min(1.0, frac)
    qty = round(p["qty"] * frac, 8)
    if qty <= 0:
        return None, 0.0
    long_ = p["side"] == "long"
    px = round(price * (1 - SLIPPAGE) if long_ else price * (1 + SLIPPAGE), 4)
    f = _fill(sym, "sell" if long_ else "buy", qty, px, src, maker)
    gross = ((px - p["entry"]) if long_ else (p["entry"] - px)) * qty
    fee_share = f["fee"] + float(p.get("funding_paid", 0.0)) * frac
    realized = round(gross - fee_share, 6)
    margin_share = p["margin"] * frac
    acct["balance"] = round(acct["balance"] + margin_share + gross - f["fee"], 6)
    acct["realized"] = round(acct["realized"] + realized, 6)
    acct["realized_cum"] = round(float(acct.get("realized_cum", 0.0)) + realized, 6)
    _bump_realized_day(acct, realized)
    acct["trade_n"] += 1
    if frac >= 0.999:
        acct["positions"].pop(sym, None)
    else:
        p["qty"] = round(p["qty"] - qty, 8)
        p["margin"] = round(p["margin"] - margin_share, 6)
        p["funding_paid"] = round(float(p.get("funding_paid", 0.0)) * (1 - frac), 6)
        p["liq_price"] = _liq_price(p["entry"], p["side"], int(p["leverage"]),
                                    acct["balance"] + p["margin"],
                                    p["qty"] * px, p["margin_mode"])
    f["realized"] = realized
    f["reason"] = reason
    return f, realized


def _add_position(acct: dict, sym: str, price: float, margin: float,
                  src: str) -> tuple[dict | None, float]:
    """加仓：同方向追加保证金，均价重算，强平价重算。"""
    p = acct["positions"].get(sym)
    if not p:
        return None, 0.0
    margin = round(margin, 6)
    if margin <= 0 or margin > acct["balance"]:
        return None, 0.0
    lev = int(p["leverage"])
    qty = round(margin * lev / price, 8)
    total_qty = p["qty"] + qty
    if qty <= 0 or total_qty <= 0:
        return None, 0.0        # 必须在 _fill 之前：晚一步就留下没有对应持仓的孤儿成交
    px = round(price * (1 + SLIPPAGE) if p["side"] == "long"
               else price * (1 - SLIPPAGE), 4)
    f = _fill(sym, "buy" if p["side"] == "long" else "sell", qty, px, src)
    p["entry"] = round((p["entry"] * p["qty"] + px * qty) / total_qty, 4)
    p["qty"] = round(total_qty, 8)
    p["margin"] = round(p["margin"] + margin, 6)
    acct["balance"] = round(acct["balance"] - margin - f["fee"], 6)
    p["liq_price"] = _liq_price(p["entry"], p["side"], lev,
                                acct["balance"] + p["margin"],
                                p["qty"] * px, p["margin_mode"])
    return f, 0.0


def _place_order(acct: dict, sym: str, side: str, price: float, margin: float,
                 lev: int, params: dict, reduce_only: bool = False,
                 qty: float | None = None) -> dict:
    """挂限价单（GTC）。reduce_only=True 时只减仓。"""
    o = {"id": _new_id("o", now_iso(), sym, side, price, random.random()),
         "symbol": sym, "side": side, "price": round(price, 4),
         "qty": round(qty, 8) if qty else None,
         "margin": round(margin, 6), "leverage": lev,
         "reduce_only": bool(reduce_only),
         "created_at": now_iso(), "params": params,
         "state_at_open": params.get("state", "")}
    acct.setdefault("orders", []).append(o)
    return o


def _cancel_order(acct: dict, order_id: str | None = None) -> int:
    before = len(acct.get("orders") or [])
    if order_id is None:
        acct["orders"] = []
    else:
        acct["orders"] = [o for o in acct.get("orders") or []
                          if o["id"] != order_id]
    return before - len(acct["orders"])


def _check_orders(acct: dict, prices: dict, src: str) -> list[dict]:
    """限价单撮合：买单价≥市价成交、卖单价≤市价成交（GTC，未成交保留）。"""
    fills, keep = [], []
    for o in acct.get("orders") or []:
        px = prices.get(o["symbol"])
        if px is None:
            keep.append(o)
            continue
        hit = (px <= o["price"]) if o["side"] == "buy" else (px >= o["price"])
        if not hit:
            keep.append(o)
            continue
        if o["reduce_only"]:
            p = acct["positions"].get(o["symbol"])
            if not p:
                continue                       # 没有可减的仓，单子作废
            f, _ = _close_position(acct, o["symbol"], o["price"], 1.0,
                                   src, reason="limit_reduce", maker=True)
            if f:
                fills.append(f)
            continue
        f, _ = _open_position(acct, o["symbol"],
                              "long" if o["side"] == "buy" else "short",
                              o["price"], float(o["margin"] or 0),
                              int(o["leverage"] or 1),
                              (o["params"] or {}).get("mode", "isolated"),
                              o["params"] or {}, src, maker=True)
        if f:
            fills.append(f)
    acct["orders"] = keep
    return fills


def _refresh_liq(acct: dict, prices: dict) -> None:
    """强平价每拍重算。全仓按"本仓保证金 + 按比例分到的可用余额"作缓冲。"""
    cross = [p for p in acct["positions"].values()
             if p.get("margin_mode") == "cross"]
    cm = sum(float(p["margin"]) for p in cross) or 1.0
    free = max(0.0, float(acct.get("balance") or 0.0))
    for sym, p in acct["positions"].items():
        if p.get("liq_fixed"):
            continue                       # 显式钉住的强平价（测试/特殊仓位）
        px = prices.get(sym) or p["entry"]
        lev = max(1, int(p.get("leverage") or 1))
        if p.get("margin_mode") == "cross":
            buffer = float(p["margin"]) + free * (float(p["margin"]) / cm)
            notional = max(1e-9, float(p["qty"]) * px)
            move = max(0.001, (buffer - notional * MMR) / notional)
        else:
            move = max(0.001, 1.0 / lev - MMR)
        liq = p["entry"] * (1 - move) if p["side"] == "long" \
            else p["entry"] * (1 + move)
        if p["side"] == "long":
            liq = max(0.0, liq)
        p["liq_price"] = round(liq, 6 if p["entry"] < 1 else 2)


def _manage_positions(acct: dict, prices: dict, src: str) -> tuple[list, list]:
    """交易所侧的风控：强平 → 止损/止盈 → 追踪止损。这些都是他自己设的，不是系统替他决定。"""
    fills, events = [], []
    _refresh_liq(acct, prices)
    for sym in list(acct["positions"].keys()):
        p = acct["positions"].get(sym)
        px = prices.get(sym)
        if not p or px is None:
            continue
        long_ = p["side"] == "long"
        # ① 强平（保证金打穿，市场先出牌）
        liq = float(p["liq_price"])
        if (long_ and px <= liq) or (not long_ and px >= liq):
            loss = float(p["margin"])
            acct["realized"] = round(acct["realized"] - loss, 6)
            acct["realized_cum"] = round(
                float(acct.get("realized_cum", 0.0)) - loss, 6)
            _bump_realized_day(acct, -loss)
            acct["trade_n"] += 1
            acct["positions"].pop(sym, None)
            events.append({"kind": "liquidated", "symbol": sym, "price": px,
                           "liq_price": liq, "leverage": p["leverage"],
                           "margin_lost": loss, "side": p["side"],
                           "params": p.get("params") or {},
                           "pending": list(p.get("pending") or []),
                           "state": p.get("state_at_open") or ""})
            continue
        # ② 止损 / 止盈（他自己挂的保护单）
        sl, tp = float(p.get("sl") or 0), float(p.get("tp") or 0)
        if sl and ((long_ and px <= sl) or (not long_ and px >= sl)):
            f, rz = _close_position(acct, sym, px, 1.0, src, reason="stop_loss")
            if f:
                fills.append(f)
                events.append({"kind": "stop_loss", "symbol": sym, "price": px,
                               "realized": rz, "params": p.get("params") or {},
                               "pending": list(p.get("pending") or []),
                               "state": p.get("state_at_open") or ""})
            continue
        if tp and ((long_ and px >= tp) or (not long_ and px <= tp)):
            f, rz = _close_position(acct, sym, px, 1.0, src, reason="take_profit")
            if f:
                fills.append(f)
                events.append({"kind": "take_profit", "symbol": sym, "price": px,
                               "realized": rz, "params": p.get("params") or {},
                               "pending": list(p.get("pending") or []),
                               "state": p.get("state_at_open") or ""})
            continue
        # ③ 追踪止损（他自己开的；峰值回撤到阈值就走）
        trail = float(p.get("trail_pct") or 0)
        if trail > 0:
            peak = float(p.get("trail_peak") or p["entry"])
            peak = max(peak, px) if long_ else min(peak, px)
            p["trail_peak"] = round(peak, 4)
            stop = peak * (1 - trail) if long_ else peak * (1 + trail)
            if (long_ and px <= stop) or (not long_ and px >= stop):
                f, rz = _close_position(acct, sym, px, 1.0, src,
                                        reason="trailing_stop")
                if f:
                    fills.append(f)
                    events.append({"kind": "trailing_stop", "symbol": sym,
                                   "price": px, "realized": rz,
                                   "params": p.get("params") or {},
                                   "pending": list(p.get("pending") or []),
                                   "state": p.get("state_at_open") or ""})
                continue
        # ④ 资金费（每 8 小时 × 最新费率 × 名义值）
        now_ts = time.time()
        if now_ts - float(p.get("funding_ts", now_ts)) >= FUNDING_EVERY:
            fr = _tool_funding(None, {"symbol": sym})
            rate = float(fr["rate"]) if fr else 0.0001
            pay = round(p["qty"] * px * rate * (1 if long_ else -1), 4)
            acct["balance"] = round(acct["balance"] - pay, 6)
            p["funding_ts"] = now_ts
            p["funding_paid"] = round(float(p.get("funding_paid", 0.0)) + pay, 4)
    return fills, events


def _floating(acct: dict, prices: dict) -> tuple[float, dict]:
    total, per = 0.0, {}
    for sym, p in acct["positions"].items():
        px = prices.get(sym)
        if px is None:
            continue
        v = ((px - p["entry"]) if p["side"] == "long"
             else (p["entry"] - px)) * p["qty"]
        per[sym] = round(v, 6)
        total += v
    return round(total, 6), per


def _get_prices(symbols: list[str], price_override: float | None = None) -> dict:
    out = {}
    for s in symbols:
        if price_override is not None:
            out[s] = float(price_override)
        else:
            px = _price_of(s)
            if px:
                out[s] = px
    return out


# ---------- 一个交易拍 ----------
def charge_rent(k, at: str | None = None) -> dict:
    """按天收房租（生活层调用；与 cycle 共用 last_rent_day，天然幂等）。

    这是生活账：只从钱包扣，和游戏记分无关（D6）。
    """
    acct = _account(k)
    today = datetime.now(_TZ_CN).date().isoformat()
    if acct.get("last_rent_day") == today:
        return {"ok": True, "charged": 0.0, "date": today,
                "balance": acct.get("balance")}
    before = float(acct.get("balance") or 0.0)
    acct["balance"] = round(before - RENT_PER_DAY, 6)
    acct["last_rent_day"] = today
    k.kv_set("trading.account", json.dumps(acct, ensure_ascii=False))
    k._journal("rent_collected", "kv", None,
               after={"date": today, "amount": RENT_PER_DAY,
                      "balance_after": acct["balance"], "via": "life"})
    return {"ok": True, "charged": RENT_PER_DAY, "date": today,
            "before": before, "balance": acct["balance"]}


def _map_affordance_to_action(aid, action, lev, size, params):
    """把一条 affordance id 映射回本拍的动作/参数（选择→执行的共享口径）。

    情绪选择（choice.choose）与大脑决策（mind_loop.decide）走**同一套**映射，
    避免两条选择路径的执行分支漂移。返回 (action, lev, size, params)。
    """
    aid = str(aid or "")
    if aid.startswith("open:"):
        _, _side, _lev, _size = aid.split(":")
        action = "long_market" if _side == "long" else "short_market"
        lev, size = int(_lev), float(_size)
        params.update({"act": action, "lev": lev, "size": size})
    elif aid.startswith("add:"):
        action = "add"
        size = float(aid.split(":", 1)[1])
        params.update({"act": action, "size": size})
    elif aid in ("close", "close_half", "close_quarter",
                 "limit_close", "cancel_all"):
        action = aid
        params.update({"act": action})
    else:
        # hold / tool：这一拍只看着（工具已在 ⑤ 取过数）。
        # 注意：必须**真的**改成 hold——选择不落实就等于没选。
        action = "hold"
        params.update({"act": "hold"})
    return action, lev, size, params


def _mind_choose(k, affs, base_fn, kinds):
    """P1⑦：把生活动作交给大脑通用决策（mind_loop.decide）。

    为什么在物理层桥接：交易世界只声明 affordances()（能力清单），没有
    plan()；决策本该由通用认知层做。这里把每条 affordance 补上感知增益
    `gain`（=base_fn，来自 Q 的成功率期望），连同本拍观测一起交给
    mind.decide，取它选中的 id。

    返回选中的 affordance id（字符串）；mind 明确跳过 / 无候选 / 任何异常
    → None，由调用方回退到旧的 choice.choose（默认关+异常时零损失）。
    """
    if not affs:
        return None
    try:
        from . import mind_loop as _ml
    except Exception:                                   # noqa: BLE001
        return None
    affs2 = []
    for a in affs:
        try:
            b = dict(a)
            b["gain"] = float(base_fn(a))
        except Exception:                               # noqa: BLE001
            b = dict(a)
            b.setdefault("gain", 0.5)
        affs2.append(b)
    obs = [{"world": "trading", "kinds": [x for x in kinds if x],
            "t": now_iso()}]
    try:
        ml = _ml.decide(k, "trading", observations=obs, affordances=affs2,
                        mode="plan")
    except Exception:                                   # noqa: BLE001
        return None
    if not isinstance(ml, dict):
        return None
    aid = ml.get("act")
    if not aid:
        return None
    return str(aid)


def cycle(k, *, price_override: float | None = None,
          rng: random.Random | None = None,
          db_path: Path | None = None) -> dict:
    """一拍 = 价格 → 房租 → 强平/止损止盈/追踪 → 挂单撮合 → 自选工具
    → 决策（动作+杠杆+仓位+止损止盈+全仓逐仓+品种）→ 撮合 → 记账。"""
    rng = rng or random.Random()
    if str(k.kv_get("trading.state_schema") or "") != "v2":
        k.kv_set("trading.state_schema", "v2")
        k._journal("state_schema_v2", "kv", None,
                   after={"why": "情绪档进状态（沉/平/亮）——旧 Q 样本以噪声为主，重启学习"})
    acct = _account(k)
    q = json.loads(k.kv_get("trading.q") or "{}")
    param_q = json.loads(k.kv_get("trading.param_q") or "{}")
    tool_score = json.loads(k.kv_get("trading.tool_score") or "{}")

    if db_path or (JOURNAL_DB.exists() and price_override is None):
        try:
            conn = _connect(db_path or JOURNAL_DB)
            ensure_account(conn)
            conn.close()
        except Exception:
            pass

    tracked = list(set(list(acct["positions"].keys())
                       + [o["symbol"] for o in acct.get("orders") or []]
                       + SYMBOLS[:1]))
    prices = _get_prices(tracked, price_override)
    if not prices:
        k._journal("trading_skip", "kv", None,
                   after={"reason": "无真实行情——宁可不交易，不看假价格"})
        return {"skipped": "无真实行情", "src": "skip"}
    src = "test" if price_override is not None else "okx_public"

    # ① 房租（世界物理，北京时间按日）
    today = datetime.now(_TZ_CN).date().isoformat()
    if acct.get("last_rent_day") != today:
        acct["balance"] = round(acct["balance"] - RENT_PER_DAY, 6)
        acct["last_rent_day"] = today
        k._journal("rent_collected", "kv", None,
                   after={"date": today, "amount": RENT_PER_DAY,
                          "balance_after": acct["balance"]})

    # ② 交易所侧的处理（强平/止损/止盈/追踪）
    fills, events = _manage_positions(acct, prices, src)

    # ③ 挂单撮合
    fills += _check_orders(acct, prices, src)

    # ④ 选品种（他自己学出来的偏好）
    focus = pick_param("market", param_q, "market", SYMBOLS, rng, eps=0.25)
    if focus not in prices:
        px = _price_of(focus)
        if px:
            prices[focus] = px
        else:
            focus = next(iter(prices))
    price = prices[focus]

    # ⑤ 自选工具
    pos_state = 0
    if focus in acct["positions"]:
        pos_state = 1 if acct["positions"][focus]["side"] == "long" else -1
    prev = (acct.get("prices") or {}).get(focus) or price
    mom = (1 if price > prev * 1.0005 else (-1 if price < prev * 0.9995 else 0))
    s_key = _state(pos_state, mom)

    eps = 0.20
    tool_key = s_key                 # 选工具时的键（持仓|动量）——结算时归因要用它
    picked = _pick_tools(k, s_key, tool_score, rng, eps)
    obs: dict = {}
    for name in picked:
        try:
            v = TOOLS[name]["fn"](k, {"symbol": focus})
            if v is not None:
                obs[name] = v
        except Exception:
            pass
    _tool_log(k, {"at": now_iso(), "state": s_key, "market": focus,
                  "tools": picked,
                  "seen": {n: json.dumps(obs[n], ensure_ascii=False)[:80]
                           for n in picked if n in obs}})

    # ⑥ 状态（他的观察进他的状态）
    if "candles" in obs and obs["candles"].get("bars"):
        closes = [b[4] for b in obs["candles"]["bars"]]
        if len(closes) >= 5:
            mom = 1 if closes[-1] > closes[0] * 1.001 else \
                (-1 if closes[-1] < closes[0] * 0.999 else mom)
    mood_now = k.mood()
    emo = ("沉" if mood_now["valence"] <= -0.30
           else "亮" if mood_now["valence"] >= 0.30 else "平")
    s_key = _state(pos_state, mom) + "|" + _sig_state(obs) + "|" + emo

    # ⑦ 决策：计划树前瞻（模型已认识该完整状态时优先）→ 回落 Q 决策
    _plan_model = None
    action = None
    try:
        from . import plan as _plan
        _plan_model = _plan.load_kv(k) or _plan.Model(gamma=0.95)
        _last = k.kv_get("trading.plan.last")
        if _last:
            _L = json.loads(_last)
            if _L.get("state") and _L.get("act"):
                _plan_model.observe(_L["state"], _L["act"], s_key,
                                    float(_L.get("realized") or 0.0))
        _acts = POS_ACTS if pos_state else FLAT_ACTS
        _known = [x for x in _acts if _plan_model.known(s_key, x)]
        if len(_known) >= 2:
            _vals = {x: _plan.q_value(q, _plan_model, s_key, x, depth=2,
                                      actions=_acts,
                                      gamma=_plan_model.gamma)
                     for x in _acts}
            if _vals and (max(_vals.values()) - min(_vals.values())) > 1e-9:
                action = max(_vals, key=lambda x: _vals[x])
                k._journal("plan_decide", "kv", None,
                           after={"known": len(_known), "act": action,
                                  "val": round(_vals[action], 4),
                                  "q_val": round(_q_get(q, s_key, action), 4)})
    except Exception:
        pass
    if action is None:
        action = decide(s_key, pos_state, q, eps=eps, rng=rng)
    state_full = s_key
    lev = (int(acct["positions"][focus]["leverage"])
           if focus in acct["positions"]
           else pick_param(state_full, param_q, "lev", LEVERAGES, rng))
    size = pick_param(state_full, param_q, "size", SIZE_FRACS, rng)
    sl_pct = pick_param(state_full, param_q, "sl", SL_PCTS, rng)
    tp_pct = pick_param(state_full, param_q, "tp", TP_PCTS, rng)
    trail = pick_param(state_full, param_q, "trail", TRAIL_PCTS, rng)
    mode = pick_param(state_full, param_q, "mode", MARGIN_MODES, rng)
    offset = pick_param(state_full, param_q, "offset", LIMIT_OFFSETS, rng)
    params = {"state": state_full, "act": action, "lev": lev, "size": size,
              "sl": sl_pct, "tp": tp_pct, "trail": trail, "mode": mode,
              "offset": offset,
              "tools": picked, "tools_state": tool_key}

    # 选择→执行（第 4 批，默认关）：情绪倾向挑 affordance，再把选中的那条
    # 映射回本拍的动作/参数。关着时行为与旧版逐位一致（Q 路径不动）。
    # 为什么映射回来而不是直接 apply：本拍已付过"取数/选工具"的成本，
    # 复用既有执行分支，避免两套执行口径漂移。
    try:
        # 情绪介入的条件：**真的起了情绪**（weights 非空）。平静时按经验/习惯走
        # （Q + 探索）——人的默认是"没情绪时靠经验，有情绪时被情绪推着走"。
        from . import emotion as _emotion
        # 情绪介入的条件只有"真的起了情绪"（weights 非空）。平静=按经验走，
        # 不需要也不该有第二个开关来"允许情绪生效"。
        if _emotion.weights(k):
            from . import choice as _choice
            from . import world as _world_mod     # 别叫 _w：会把模块级别名遮成局部变量
            from . import tdlearn as _tdl

            def _act_of(aid: str) -> str:
                if aid.startswith("open:long"):
                    return "long_market"
                if aid.startswith("open:short"):
                    return "short_market"
                if aid.startswith("add:"):
                    return "add"
                if aid in ("close", "close_half", "close_quarter",
                           "limit_close", "cancel_all"):
                    return aid
                return "hold"

            def _base(a: dict) -> float:
                qv = _tdl.q_get(q, s_key, _act_of(a["id"]))
                b = 0.5 + 0.5 * max(-1.0, min(1.0, qv))
                if a.get("kind") == "probe":
                    b = min(1.0, b + 0.08 * float(a.get("info_gain") or 0.0))
                return b

            _affs = _world_mod.affordances(k)
            _aid = None
            # P1⑦（2026-12-11）：生活动作接大脑通用决策。默认关闭
            # （life.mind_decide != "1"）→ 逐位同旧行为，用 emotion 加权
            # 的 choice.choose；开启时先问 mind_loop.decide，它跳过/异常
            # 则回退到 choice.choose（回退链保证任何情况下都有动作可选）。
            if str(k.kv_get("life.mind_decide") or "0") == "1":
                _aid = _mind_choose(
                    k, _affs, _base, [x for x in s_key.split("|") if x])
            if _aid is None:
                _it = _choice.choose(k, _affs, base_fn=_base)
                if _it is not None:
                    _aid = _it.affordance_id
            if _aid is not None:
                action, lev, size, params = _map_affordance_to_action(
                    _aid, action, lev, size, params)
    except Exception:
        pass

    realized_now = 0.0
    action_note = ""
    if action in ("long_market", "short_market") and pos_state == 0:
        side = "long" if action.startswith("long") else "short"
        f, _ = _open_position(acct, focus, side, price, acct["balance"] * size,
                              lev, mode, params, src)
        if f:
            fills.append(f)
            action_note = f"{side} 市价 {lev}x"
    elif action in ("long_limit", "short_limit") and pos_state == 0:
        side = "buy" if action.startswith("long") else "sell"
        lpx = round(price * (1 - offset) if side == "buy"
                    else price * (1 + offset), 4)
        _place_order(acct, focus, side, lpx, acct["balance"] * size, lev, params)
        action_note = f"{side} 限价 {lpx}（{lev}x，挂单等）"
    elif action in ("close", "close_half", "close_quarter") and pos_state != 0:
        frac = {"close": 1.0, "close_half": 0.5, "close_quarter": 0.25}[action]
        _p0 = dict((acct["positions"].get(focus) or {}).get("params") or {})
        _side_before = (acct["positions"].get(focus) or {}).get("side")
        # _close_position 会把仓位 pop 掉：延迟归因队列得先拷出来
        _pending0 = list((acct["positions"].get(focus) or {}).get("pending") or [])
        f, rz = _close_position(acct, focus, price, frac, src,
                                reason="manual")
        if f:
            fills.append(f)
            realized_now += rz
            action_note = f"平仓 {int(frac * 100)}%"
            p_ = acct["positions"].get(focus)
            if p_:
                reward_p = max(-1.0, min(1.0, rz / max(0.5, p_["margin"] * frac)))
                p_["pending"] = []      # 分批平仓：这批已结算，剩下的留给下次离场
            else:
                reward_p = max(-1.0, min(1.0, rz / 2.0))
            reward = math.tanh(rz / 5.0)      # 梯度：头皮单有微信号，爆仓级 -1
            learn(q, s_key, action, reward)
            # 加仓/挂只减仓单的后果延迟到这里才兑现（执行当时没有盈亏可学）
            for it in _pending0:
                learn(q, it["state"], it["act"], reward)
            # 归因到"当初怎么决定的"（开仓状态/动作/参数）——不是平仓时的状态
            _st0 = _p0.get("state") or ""
            _act0 = _p0.get("act") or ""
            if _st0 and _act0:
                learn(q, _st0, _act0, reward)
                learn_params(param_q, _blamed_params("manual", _st0, _p0), reward)
                _credit_tools(k, tool_score, list(_p0.get("tools") or []),
                              _tool_key(_p0, _st0), reward)
            # 决策留痕（2026-11-26）：每个平仓回合都记下"当时怎么决定的"——
            # 事后解剖（postmortem）才能精确到"那一步"，而不是只算统计
            try:
                _pp, _psrc = _p_of(k, _act0, _st0)
                k._journal("trading_result", "kv", None, after={
                    "kind": "close", "symbol": focus, "act": action,
                    "realized": rz, "state": _p0.get("state") or "",
                    "p": round(float(_pp), 6), "p_src": _psrc,
                    "params": _p0})
            except Exception:
                pass
            try:
                side_txt = "多" if _side_before == "long" else "空"
                seen = "、".join(
                    f"{n}={json.dumps(v, ensure_ascii=False)[:26]}"
                    for n, v in list(obs.items())[:2]) or "盘面没细看"
                _ev_body = (f"{emo}市里我{action_note}了 {focus} 的{side_txt}仓"
                            f"（{lev} 倍）：{'盈利' if rz > 0 else '亏损'} "
                            f"{abs(rz):.2f}。当时看到：{seen}。")
                _ev_id = k.encode(_ev_body, source="self", gate=False)
                # 结算时激活（2026-11-27）：教训成形在经历时——事件发生，
                # 才去书里捞那句话（人脑的索引+预测误差机制，见 lang.check_assoc）
                if _ev_id:
                    try:
                        from . import lang as _lang
                        _lang.check_assoc(k, _ev_body, str(_ev_id))
                    except Exception:
                        pass
                    # A1（2026-11-28）：词↔动作↔结果（ground.on 已转正；来源按白名单）
                    try:
                        from . import grounding as _gr
                        _gr.bind(k, f"close:{_side_before}",
                                 float(rz or 0.0), world="trading")
                    except Exception as _ge:                 # noqa: BLE001
                        try:
                            k._journal("ground_err", "kv", None,
                                       after={"err": f"{type(_ge).__name__}: {_ge}"[:80]})
                        except Exception:
                            pass
            except Exception:
                pass
    elif action == "add" and pos_state != 0:
        f, _ = _add_position(acct, focus, price, acct["balance"] * size * 0.5, src)
        if f:
            fills.append(f)
            action_note = f"加仓 {size * 50:.0f}% 余额"
            # 当时没有盈亏可学：记下这一步，离场时按最终盈亏结算
            acct["positions"][focus].setdefault("pending", []).append(
                {"state": s_key, "act": "add"})
    elif action == "limit_close" and pos_state != 0:
        p = acct["positions"][focus]
        side = "sell" if p["side"] == "long" else "buy"
        lpx = round(price * (1 + offset) if side == "sell"
                    else price * (1 - offset), 4)
        _place_order(acct, focus, side, lpx, p["margin"],
                     int(p["leverage"]), params, reduce_only=True,
                     qty=p["qty"])
        action_note = f"挂只减仓单 {lpx}"
        p.setdefault("pending", []).append(
            {"state": s_key, "act": "limit_close"})
    elif action == "cancel_all":
        n = _cancel_order(acct, None)
        action_note = f"撤掉 {n} 张挂单"
        learn(q, s_key, "cancel_all", 0.0)   # 与 hold 同口径：它是"不动"的一种
    else:
        learn(q, s_key, "hold", 0.0)

    # ⑧ 强平/保护单事件：留痕（账本可对账）+ 写成他的记忆
    for ev in events:
        op = {"liquidated": "trading_liquidated",
              "stop_loss": "trading_stop_loss",
              "take_profit": "trading_take_profit",
              "trailing_stop": "trading_trailing_stop"}.get(ev["kind"])
        if op:
            k._journal(op, "kv", None, after=ev)
        # 教训进 Q（2026-11-26）：强平/止损/止盈归因到"当初怎么决定的"——
        # 此前 6 次爆仓零学习，200 倍杠杆的 Q 纹丝不动（用户抓的核心问题）
        op_params = ev.get("params") or {}
        st0 = op_params.get("state") or ev.get("state") or ""
        act0 = op_params.get("act") or ""
        if ev["kind"] == "liquidated":
            reward0 = -1.0
        else:
            reward0 = math.tanh((ev.get("realized") or 0.0) / 5.0)
        # 加仓/挂只减仓单的后果延迟到这里才兑现（执行当时没有盈亏可学）
        for it in ev.get("pending") or []:
            learn(q, it["state"], it["act"], reward0)
        if st0 and act0:
            learn(q, st0, act0, reward0)
            learn_params(param_q, _blamed_params(ev["kind"], st0, op_params), reward0)
            _credit_tools(k, tool_score, list(op_params.get("tools") or []),
                          _tool_key(op_params, st0), reward0)
        try:
            if op:
                txt = _w.event_text(op, ev)     # 同一事件只有一个声音（世界口吻）
                if txt:
                    k.encode(txt, source="self", gate=False)
        except Exception:
            pass

    # ⑨ 权益/浮动
    all_prices = dict(acct.get("prices") or {})
    all_prices.update(prices)
    floating, per_pos = _floating(acct, all_prices)
    equity = round(acct["balance"] + sum(
        p["margin"] for p in acct["positions"].values()) + floating, 6)
    acct["prices"] = {s: round(v, 4) for s, v in list(all_prices.items())[-12:]}
    acct["price"] = price
    acct["source"] = src
    acct["equity"] = equity
    acct["floating"] = floating
    acct["floating_by_symbol"] = per_pos
    acct["tools_used"] = picked
    acct["focus"] = focus
    _save(k, acct, q, None, param_q)
    k.kv_set("trading.tool_score", json.dumps(tool_score, ensure_ascii=False))
    k._journal("trading_cycle", "kv", None,
               after={"price": price, "symbol": focus, "src": src,
                      "action": action, "note": action_note,
                      "leverage": lev, "size": size, "mode": mode,
                      "sl": sl_pct, "tp": tp_pct, "trail": trail,
                      "fills": len(fills), "realized": realized_now,
                      "equity": equity, "trade_n": acct["trade_n"],
                      "state": s_key, "tools": picked,
                      "observed": {n: json.dumps(obs[n], ensure_ascii=False)[:60]
                                   for n in picked if n in obs},
                      "positions_n": len(acct["positions"]),
                      "orders_n": len(acct.get("orders") or [])})

    # 计划树：本拍留痕 + 离线巩固 + 落盘（默认行为）
    try:
        if _plan_model is not None:
            from . import plan as _plan
            k.kv_set("trading.plan.last", json.dumps(
                {"state": s_key, "act": action,
                 "realized": round(realized_now, 4)}, ensure_ascii=False))
            n = _plan.dyna(q, _plan_model, steps=5, depth=2, rng=rng,
                           style="arrow")   # 本世界的 Q 是 "s->a" 键
            edges = _plan.save(k, _plan_model)
            k._journal("plan_dyna", "kv", None,
                       after={"steps": n, "edges": edges,
                              "transitions": _plan_model.transitions()})
            _save(k, acct, q, None, param_q)
    except Exception:
        pass

    if equity <= 0:
        # 节流：同一小时最多记一条 trading_dead（此前每拍一条，一天 496 条）
        _notice_dead(k)
        _save(k, acct, q, None, param_q)
        return {"dead": True, "equity": 0.0, "src": src}

    written = 0
    if fills:
        snap_positions = []
        sl_tp = {}
        for sym, p in acct["positions"].items():
            px = all_prices.get(sym) or p["entry"]
            snap_positions.append({
                "symbol": sym, "quantity": p["qty"],
                "marketValue": round(p["qty"] * px, 2),
                "averageEntryPrice": p["entry"],
                "leverage": p["leverage"],
                "liquidationPrice": p["liq_price"],
                "marginMode": p.get("margin_mode", "isolated"),
                "stopLoss": p.get("sl") or None,
                "takeProfit": p.get("tp") or None,
                "side": p["side"], "openedAt": p.get("opened_at")})
            sl_tp[sym] = {"stop_loss": p.get("sl") or p["liq_price"],
                          "profit_target": p.get("tp") or None}
        snapshot = {"equity": equity, "fetchedAt": now_iso(),
                    "balance": acct["balance"], "source": src,
                    "positions": snap_positions,
                    "orders": acct.get("orders") or []}
        try:
            written = _write_journal_db(fills, snapshot, sl_tp, db_path)
        except Exception as e:            # 账本写失败不能拖垮交易本体
            written = 0
            k._journal("journal_write_failed", "kv", None,
                       after={"error": str(e)[:160]})

    out = {"price": price, "symbol": focus, "src": src, "action": action,
            "note": action_note, "leverage": lev, "size": size, "mode": mode,
            "fills": len(fills), "realized": realized_now, "equity": equity,
            "trade_n": acct["trade_n"], "journal_rows": written,
            "positions_n": len(acct["positions"]),
            "orders_n": len(acct.get("orders") or []),
            "events": [e["kind"] for e in events],
            "state": s_key, "tools": picked}
    liq_ev = [e for e in events if e["kind"] == "liquidated"]
    if liq_ev:
        out["liquidated"] = True
        out["margin_lost"] = round(sum(float(e["margin_lost"]) for e in liq_ev), 6)
    return out


# ---------- journal.db 写入（交易复盘可见）----------
def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or JOURNAL_DB
    if not Path(path).exists():
        raise FileNotFoundError(f"交易复盘数据库不存在：{path}")
    conn = sqlite3.connect(str(path), timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_account(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO accounts(id,name,broker,kind,currency,"
        "initial_balance,profit_calc_method,auto_sync,created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (ACCOUNT_ID, ACCOUNT_NAME,
         "永续合约完整模拟（限价/止损止盈/追踪/多品种）· OKX 真实行情",
         "manual", "USDT", START_BALANCE, "fifo", 0, now_iso()))
    conn.commit()


def _fifo_round_trips(fills: list[dict], sl_map: dict | None = None) -> list[dict]:
    """FIFO 回合派生（按品种分组）。"""
    trips: list[dict] = []
    by_symbol: dict[str, list[dict]] = {}
    for f in fills:
        by_symbol.setdefault(f.get("symbol", SYMBOL), []).append(f)
    for sym, fl in by_symbol.items():
        queue: list[dict] = []
        for f in fl:
            side = f["side"]
            qty, price, ts = float(f["qty"]), float(f["price"]), f["ts"]
            opp = [p for p in queue if p["side"] != side]
            while qty > 1e-12 and opp:
                p = opp[0]
                matched = min(qty, p["qty"])
                direction = "long" if p["side"] == "buy" else "short"
                gross = ((price - p["price"]) if direction == "long"
                         else (p["price"] - price)) * matched
                fees = (p["fee_per_unit"] + f.get("fee_per_unit", 0)) * matched
                sl = (sl_map or {}).get(sym, {}).get("stop_loss")
                tp = (sl_map or {}).get(sym, {}).get("profit_target")
                trips.append({
                    "key": f"{ACCOUNT_ID}|{sym}|{direction}|{p['ts']}",
                    "account_id": ACCOUNT_ID, "symbol": sym,
                    "asset_class": ASSET_CLASS, "direction": direction,
                    "status": ("win" if gross > 0 else "loss" if gross < 0
                               else "breakeven"),
                    "opened_at": p["ts"], "closed_at": ts,
                    "quantity": matched, "open_quantity": 0.0,
                    "avg_entry": p["price"], "avg_exit": price,
                    "gross_pnl": round(gross, 6), "fees": round(fees, 6),
                    "net_pnl": round(gross - fees, 6),
                    "execution_count": 2,
                    "execution_ids_json": json.dumps([p.get("id"), f.get("id")]),
                    "exits_json": json.dumps([{"price": price,
                                               "quantity": matched, "at": ts}]),
                    "duration_ms": None, "notes": None, "tags_json": "[]",
                    "mistakes_json": "[]", "playbook_id": None, "rating": None,
                    "stop_loss": sl, "profit_target": tp,
                })
                p["qty"] -= matched
                if p["qty"] <= 1e-12:
                    queue.remove(p)
                qty -= matched
                opp = [x for x in queue if x["side"] != side]
            if qty > 1e-12:
                queue.append({"side": side, "qty": qty, "price": price, "ts": ts,
                              "fee_per_unit": f.get("fee_per_unit", 0),
                              "id": f.get("id")})
        for p in queue:
            direction = "long" if p["side"] == "buy" else "short"
            sl = (sl_map or {}).get(sym, {}).get("stop_loss")
            tp = (sl_map or {}).get(sym, {}).get("profit_target")
            trips.append({
                "key": f"{ACCOUNT_ID}|{sym}|{direction}|{p['ts']}",
                "account_id": ACCOUNT_ID, "symbol": sym,
                "asset_class": ASSET_CLASS, "direction": direction,
                "status": "open", "opened_at": p["ts"], "closed_at": None,
                "quantity": p["qty"], "open_quantity": p["qty"],
                "avg_entry": p["price"], "avg_exit": None,
                "gross_pnl": 0.0, "fees": round(p["fee_per_unit"] * p["qty"], 6),
                "net_pnl": round(-p["fee_per_unit"] * p["qty"], 6),
                "execution_count": 1,
                "execution_ids_json": json.dumps([p.get("id")]),
                "exits_json": "[]", "duration_ms": None, "notes": None,
                "tags_json": "[]", "mistakes_json": "[]", "playbook_id": None,
                "rating": None, "stop_loss": sl, "profit_target": tp,
            })
    return trips


def rebuild_trades(conn: sqlite3.Connection, sl_tp: dict | None = None) -> int:
    rows = conn.execute(
        "SELECT * FROM executions WHERE account_id=? ORDER BY executed_at, id",
        (ACCOUNT_ID,)).fetchall()
    fills = [{"symbol": r["symbol"], "side": r["side"], "qty": float(r["quantity"]),
              "price": float(r["price"]), "fee": float(r["fee"]),
              "fee_per_unit": float(r["price"]) * TAKER_FEE,
              "ts": r["executed_at"], "id": r["id"], "source": r["source"]}
             for r in rows]
    trips = _fifo_round_trips(fills, sl_map=sl_tp)
    old = {t[0] for t in conn.execute(
        "SELECT key FROM trades WHERE account_id=?", (ACCOUNT_ID,))}
    cols = ("key,account_id,symbol,asset_class,direction,status,"
            "opened_at,closed_at,quantity,open_quantity,avg_entry,"
            "avg_exit,gross_pnl,fees,net_pnl,execution_count,"
            "execution_ids_json,exits_json,duration_ms,notes,"
            "tags_json,mistakes_json,playbook_id,rating,stop_loss,"
            "profit_target")
    new_keys = set()
    for t in trips:
        new_keys.add(t["key"])
        conn.execute(
            f"INSERT OR REPLACE INTO trades({cols}) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (t["key"], t["account_id"], t["symbol"], t["asset_class"],
             t["direction"], t["status"], t["opened_at"], t["closed_at"],
             t["quantity"], t["open_quantity"], t["avg_entry"], t["avg_exit"],
             t["gross_pnl"], t["fees"], t["net_pnl"], t["execution_count"],
             t["execution_ids_json"], t["exits_json"], t["duration_ms"],
             t["notes"], t["tags_json"], t["mistakes_json"],
             t["playbook_id"], t["rating"], t["stop_loss"], t["profit_target"]))
    for key in old - new_keys:
        conn.execute("DELETE FROM trades WHERE key=?", (key,))
    return len(trips)


def _write_journal_db(fills: list[dict], snapshot: dict,
                      sl_tp: dict | None = None,
                      db_path: Path | None = None) -> int:
    conn = _connect(db_path)
    written = 0
    try:
        ensure_account(conn)
        for f in fills:
            conn.execute(
                "INSERT OR IGNORE INTO executions(id,account_id,symbol,side,"
                "quantity,price,fee,executed_at,asset_class,source,"
                "import_metadata_json,content_hash,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f["id"], ACCOUNT_ID, f["symbol"], f["side"], f["qty"],
                 f["price"], f["fee"], f["ts"], ASSET_CLASS,
                 f.get("source", "okx_public"),
                 json.dumps({"venue": "paper-perp", "maker": f.get("maker", False),
                             "reason": f.get("reason")}, ensure_ascii=False),
                 f["hash"], now_iso()))
            written += 1
        rebuild_trades(conn, sl_tp)
        conn.execute(
            "UPDATE accounts SET snapshot_json=?, last_sync_at=? WHERE id=?",
            (json.dumps(snapshot, ensure_ascii=False), now_iso(), ACCOUNT_ID))
        conn.commit()
    finally:
        conn.close()
    return written


# ---------- 他写笔记（自主开口的出口——零强制）----------
def speak_note(k, text: str, *, kind: str | None = None,
               db_path: Path | None = None) -> str | None:
    conn = _connect(db_path)
    try:
        nid = hashlib.sha1(f"{now_iso()}|{text}".encode()).hexdigest()[:16]
        conn.execute(
            "INSERT OR IGNORE INTO notes(id, folder_id, title, content, "
            "tags_json, day_date, created_at, updated_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (nid, "my-notes", f"电子人（{kind or '自语'}）", text,
             json.dumps(["电子人", kind or "自语"], ensure_ascii=False),
             now_iso()[:10], now_iso(), now_iso()))
        conn.commit()
        k._journal("persona_speak", "kv", None,
                   after={"note": nid, "kind": kind, "say": text[:60]})
        return nid
    finally:
        conn.close()


# ---------- 经历 → 规律 ----------
GROW_MIN = 3
# 杠杆的两种写法：自产记忆"多仓（25 倍）"、书里读到的"25 倍杠杆"
_LEV_RE = re.compile(r"（(\d+)\s*倍）|(\d+)\s*倍杠杆")


def grow_principles(k) -> list[dict]:
    mem = [dict(r) for r in k.db.execute(
        # 自产平仓记忆（…的{side}仓（N 倍）…）与手写的平仓句子都要能命中。
        # 2026-11-27：排除 **link 记忆**（读到…这可能正说的是…）——它引用了
        # 平仓原文，字面也含「仓（N倍）」，会把「2 次平仓」算成「3 次同模式」，
        # 让规律提前长出来（v113 三项实测变红）。规律只数**真实结算**。
        "SELECT body FROM raw WHERE source='self' AND (body LIKE '%平仓%' "
        "OR body LIKE '%仓（%倍）%') AND body NOT LIKE '读到「%' "
        "ORDER BY id DESC LIMIT 60")]
    pat_count: dict = {}
    for m in mem:
        b = m["body"]
        direction = "多" if "多仓" in b else ("空" if "空仓" in b else None)
        outcome = "亏" if "亏损" in b else ("盈" if "盈利" in b else None)
        if not direction or not outcome:
            continue
        lm = _LEV_RE.search(b)
        lev = f"{lm.group(1) or lm.group(2)}x" if lm else ""
        # 带分隔符：否则"多亏"+"10x"与"多亏1"+"0x"会撞成同一个模式
        pat = f"{direction}{outcome}|{lev}"
        pat_count[pat] = pat_count.get(pat, 0) + 1
    grown = []
    for pat, n in pat_count.items():
        if n < GROW_MIN:
            continue
        gkey = f"trading.grown.{pat}"
        if k.kv_get(gkey) == "1":
            continue
        head, lev = pat.split("|", 1)
        lev_txt = f"（{lev}）" if lev else ""
        text = (f"我注意到一个规律：我最近的{n}次{head[0]}仓{lev_txt}都是"
                f"{'盈利' if head[1] == '盈' else '亏损'}。"
                f"把这笔账记下来——它是什么意思、要不要改，我想清楚再说。")
        try:
            k.encode(text, source="self", gate=False)
            k.kv_set(gkey, "1")
            k._journal("trading_grow", "kv", None,
                       after={"pattern": pat, "n": n})
            grown.append({"pattern": pat, "n": n})
        except Exception:
            pass
    return grown


def reset(k) -> None:
    """清模拟账户（重新给 1000）。journal.db 里的历史保留（那是账本）。"""
    k.kv_set("trading.account", json.dumps(_blank_account(), ensure_ascii=False))
    for key in ("trading.q", "trading.param_q", "trading.lev_q",
                "trading.tool_score"):
        k.kv_set(key, "{}")
    k.kv_set("trading.tool_log", "[]")
    k._journal("trading_reset", "kv", None, after={"balance": START_BALANCE})
