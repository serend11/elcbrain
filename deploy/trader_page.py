#!/usr/bin/env python3
"""他的交易台（2026-11-26）—— 电子人自主交易的只读窗口。

给 status_server.py 在 :3001 提供三样东西：
  api_payload()          账户/持仓/挂单/最近回合/学习/上一拍（5 秒轮询）
  klines(symbol,bar,n)   代理 OKX K 线（前端画蜡烛图用）
  page_html()            整页 HTML（内联 CSS/JS，零外部依赖）

全部只读：memory.db 的 kv/journal 与 journal.db 的 trades 都用
`file:...?mode=ro` 打开；OKX 公共行情失败时退回账本里的缓存价，
任何异常都吞掉换成空结构——页面永远能打开。
"""
from __future__ import annotations

import json
import sqlite3
import urllib.request
from datetime import datetime, timezone

MEMORY_DB = "<BRAIN_HOME>/core/memory.db"
JOURNAL_DB = "/opt/trade-journal/journal.db"
ACCOUNT_ID = "electron-sim-01"
RENT_PER_DAY = 50.0
KINDS = ["BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP", "DOGE-USDT-SWAP"]
OKX = "https://www.okx.com"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36",
      "Accept": "application/json"}

_TICK_CACHE: dict = {}          # sym -> (ts_epoch, price)
_OKX_DOWN_UNTIL = 0.0           # 行情连续失败时短暂闭麦，别让页面等三次超时


# ---------- 小工具 ----------
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fl(v):
    try:
        if v is None or v == "":
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _r(v, n=2):
    f = _fl(v)
    return None if f is None else round(f, n)


def _connect(db: str):
    return sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=3)


def _kv_json(key: str, default):
    """读 kv 表里的一条 JSON；库不在/键不在都返回 default。"""
    try:
        conn = _connect(MEMORY_DB)
        try:
            row = conn.execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        finally:
            conn.close()
        if not row or row[0] is None:
            return default
        val = json.loads(row[0])
        return val if isinstance(val, type(default)) else default
    except Exception:
        return default


def _journal_last(op: str) -> dict:
    try:
        conn = _connect(MEMORY_DB)
        try:
            row = conn.execute(
                "SELECT after, at FROM journal WHERE op=? ORDER BY id DESC LIMIT 1",
                (op,)).fetchone()
        finally:
            conn.close()
    except Exception:
        return {}
    if not row or not row[0]:
        return {}
    try:
        d = json.loads(row[0])
        if not isinstance(d, dict):
            return {}
        if row[1] and "at" not in d:
            d["at"] = row[1]
        return d
    except Exception:
        return {}


def _http_json(url: str, timeout: float = 3.0):
    req = urllib.request.Request(url, headers=dict(UA))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


# ---------- 行情 ----------
def _ticker(sym: str):
    """OKX 最新成交价；3 秒超时，失败返回 None。短缓存挡住轮询抖动。"""
    global _OKX_DOWN_UNTIL
    import time
    now = time.time()
    hit = _TICK_CACHE.get(sym)
    if hit and now - hit[0] < 3.0:
        return hit[1]
    if now < _OKX_DOWN_UNTIL:
        return None
    try:
        d = _http_json(f"{OKX}/api/v5/market/ticker?instId={sym}", timeout=3.0)
        px = _fl((d.get("data") or [{}])[0].get("last"))
        if px and px > 0:
            _TICK_CACHE[sym] = (now, px)
            return px
        return None
    except Exception:
        _OKX_DOWN_UNTIL = now + 15.0
        return None


# ---------- 1) 页面数据 ----------
def api_payload() -> dict:
    try:
        return _payload()
    except Exception:
        return {"at": _now_iso(), "account": _empty_account(), "positions": [],
                "orders": [], "recent_trades": [], "last_cycle": {},
                "learning": {"q_top": [], "param_top": []}, "kinds": list(KINDS)}


def _empty_account() -> dict:
    return {"balance": 0.0, "equity": 0.0, "floating": 0.0, "realized": 0.0,
            "realized_cum": 0.0, "trade_n": 0, "positions_n": 0, "orders_n": 0,
            "rent_per_day": RENT_PER_DAY, "last_rent_day": None,
            "source": None, "focus": None}


def _payload() -> dict:
    acct = _kv_json("trading.account", {})
    if not isinstance(acct, dict):
        acct = {}
    positions_raw = acct.get("positions") if isinstance(acct.get("positions"), dict) else {}
    orders_raw = acct.get("orders") if isinstance(acct.get("orders"), list) else []
    cached_prices = acct.get("prices") if isinstance(acct.get("prices"), dict) else {}

    # 需要报价的品种：有仓 + 有挂单 + BTC（页面上总要看一眼大盘）
    need = ["BTC-USDT-SWAP"]
    for s in list(positions_raw.keys()) + [o.get("symbol") for o in orders_raw
                                           if isinstance(o, dict)]:
        if s and s not in need:
            need.append(s)
    price_map = {}
    for s in need[:6]:
        px = _ticker(s)
        if px is None:
            px = _fl(cached_prices.get(s))
        if px is None and s == "BTC-USDT-SWAP":
            px = _fl(acct.get("price"))
        if px:
            price_map[s] = px

    positions = []
    margin_sum = 0.0
    floating = 0.0
    for sym, p in positions_raw.items():
        if not isinstance(p, dict):
            continue
        entry = _fl(p.get("entry"))
        qty = _fl(p.get("qty")) or 0.0
        margin = _fl(p.get("margin")) or 0.0
        side = str(p.get("side") or "long").lower()
        mark = price_map.get(sym) or _fl(p.get("mark")) or entry
        unreal = None
        if entry is not None and mark is not None:
            unreal = (mark - entry) * qty * (1.0 if side == "long" else -1.0)
            floating += unreal
        margin_sum += margin
        liq = _fl(p.get("liq_price"))
        liq_dist = None
        if mark and liq and liq > 0:          # 0 = 打不到（全仓权益充足）
            liq_dist = round(abs(mark - liq) / mark * 100.0, 2)
        positions.append({
            "symbol": sym,
            "side": side,
            "leverage": p.get("leverage"),
            "margin_mode": p.get("margin_mode") or "isolated",
            "qty": _r(qty, 8),
            "entry": _r(entry, 6),
            "mark": _r(mark, 6),
            "liq": _r(liq, 6),
            "liq_distance_pct": liq_dist,
            "unrealized": _r(unreal, 4),
            "upnl_pct": round(unreal / margin * 100.0, 2) if (unreal is not None and margin) else None,
            "sl": _r(p.get("sl"), 6),
            "tp": _r(p.get("tp"), 6),
            "trail_pct": p.get("trail_pct"),
            "margin": _r(margin, 4),
            "opened_at": p.get("opened_at"),
        })

    orders = []
    for o in orders_raw:
        if not isinstance(o, dict):
            continue
        orders.append({
            "id": o.get("id"),
            "symbol": o.get("symbol"),
            "side": o.get("side"),
            "price": _r(o.get("price"), 6),
            "qty": _r(o.get("qty"), 8),
            "reduce_only": bool(o.get("reduce_only")),
            "created_at": o.get("created_at"),
            "leverage": o.get("leverage"),
        })

    balance = _fl(acct.get("balance")) or 0.0
    equity = balance + margin_sum + floating

    focus = acct.get("focus")
    if not focus and positions:
        focus = positions[0]["symbol"]

    account = {
        "balance": _r(balance, 4),
        "equity": _r(equity, 4),
        "floating": _r(floating, 4),
        "realized": _r(acct.get("realized"), 4),
        "realized_cum": _r(acct.get("realized_cum"), 4),
        "trade_n": acct.get("trade_n") or 0,
        "positions_n": len(positions),
        "orders_n": len(orders),
        "rent_per_day": RENT_PER_DAY,
        "last_rent_day": acct.get("last_rent_day"),
        "source": acct.get("source"),
        "focus": focus,
    }

    return {
        "at": _now_iso(),
        "account": account,
        "positions": positions,
        "orders": orders,
        "recent_trades": _recent_trades(20),
        "last_cycle": _journal_last("trading_cycle"),
        "learning": {"q_top": _top("trading.q", "state_action", 8),
                     "param_top": _top("trading.param_q", "key", 8)},
        "kinds": list(KINDS),
    }


def _recent_trades(limit: int = 20) -> list:
    try:
        conn = _connect(JOURNAL_DB)
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT symbol, direction, status, opened_at, closed_at, "
                "avg_entry, avg_exit, net_pnl FROM trades "
                "WHERE account_id=? AND status IN ('win','loss','breakeven') "
                "ORDER BY closed_at DESC LIMIT ?", (ACCOUNT_ID, limit)).fetchall()
        finally:
            conn.close()
    except Exception:
        return []
    out = []
    for r in rows:
        d = dict(r)
        out.append({
            "symbol": d.get("symbol"),
            "direction": d.get("direction"),
            "opened_at": d.get("opened_at"),
            "closed_at": d.get("closed_at"),
            "avg_entry": _r(d.get("avg_entry"), 6),
            "avg_exit": _r(d.get("avg_exit"), 6),
            "net_pnl": _r(d.get("net_pnl"), 4),
            "status": d.get("status"),
        })
    return out


def _top(key: str, label: str, n: int = 8) -> list:
    d = _kv_json(key, {})
    if not isinstance(d, dict):
        return []
    items = []
    for k, v in d.items():
        f = _fl(v)
        if f is None:
            continue
        items.append((str(k), f))
    items.sort(key=lambda kv: -abs(kv[1]))
    return [{label: k, "value": round(v, 4)} for k, v in items[:n]]


# ---------- 2) K 线代理 ----------
_OKX_PERIODS = {"1m", "3m", "5m", "15m", "30m", "1H", "2H", "4H", "6H", "12H",
                "1D", "2D", "3D", "1W", "1M", "3M"}


def _norm_bar(bar: str) -> str:
    """OKX 硬规矩：分钟小写 m；小时/天/周/月大写单位。"""
    b = (bar or "15m").strip()
    if not b:
        return "15m"
    unit = b[-1]
    if unit == "m":
        out = b[:-1] + "m"
    else:
        out = b[:-1] + unit.upper()
    return out if out in _OKX_PERIODS else "15m"


def klines(symbol: str, bar: str, limit: int) -> dict:
    try:
        sym = (symbol or "BTC-USDT-SWAP").strip()
        b = _norm_bar(bar)
        try:
            lim = max(1, min(int(limit or 120), 300))
        except (TypeError, ValueError):
            lim = 120
        d = _http_json(f"{OKX}/api/v5/market/candles?instId={sym}"
                       f"&bar={b}&limit={lim}", timeout=4.0)
        rows = d.get("data") or []
        bars = []
        for r in rows:
            try:
                bars.append([int(r[0]), float(r[1]), float(r[2]), float(r[3]),
                             float(r[4]), float(r[5])])
            except (IndexError, TypeError, ValueError):
                continue
        bars.sort(key=lambda x: x[0])
        return {"symbol": sym, "bar": b, "bars": bars}
    except Exception as e:
        return {"error": str(e)[:160]}


# ---------- 3) 页面 ----------
def page_html() -> str:
    return _PAGE


_PAGE = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<link rel="prefetch" href="/">
<link rel="prefetch" href="/books">
<link rel="prefetch" href="/chat">
<title>他的交易台 · 电子人</title>
<style>
:root{--ink:#1f2328;--muted:#6b7280;--line:#e6e8eb;--bg:#f6f7f9;--card:#ffffff;
--up:#c0392b;--down:#1e8449;--accent:#1a5fb4;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Helvetica Neue",Arial,sans-serif;font-size:14px;line-height:1.55;-webkit-font-smoothing:antialiased}
.wrap{max-width:1100px;margin:0 auto;padding:16px 16px 64px}
nav{display:flex;gap:6px;flex-wrap:wrap;font-size:13px;margin:0 0 16px}
nav a{color:#3b4553;text-decoration:none;padding:5px 11px;border-radius:999px;border:1px solid var(--line);background:#fff}
nav a.on{background:#22272e;border-color:#22272e;color:#fff}
header{display:flex;align-items:baseline;justify-content:space-between;gap:10px;flex-wrap:wrap}
h1{font-size:20px;margin:0 0 2px}
.sub{color:var(--muted);font-size:12px}
button.refresh{font-size:12px;border:1px solid var(--line);background:#fff;border-radius:999px;padding:5px 12px;color:#3b4553;cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:10px;margin:14px 0 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:11px 13px}
.k{color:var(--muted);font-size:11px;letter-spacing:.02em}
.v{font-family:var(--mono);font-size:19px;font-weight:600;margin-top:2px;letter-spacing:-.01em}
.v small{font-size:11px;color:var(--muted);font-weight:400;margin-left:3px;font-family:inherit}
.v.sec{font-size:14px;font-weight:500}
section{margin-top:24px}
h2{font-size:13px;margin:0 0 8px;letter-spacing:.04em;color:#3b4553}
h2 span{color:var(--muted);font-weight:400;font-size:11px;margin-left:6px;letter-spacing:0}
.tablewrap{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow-x:auto}
table{border-collapse:collapse;width:100%;min-width:760px;font-size:12.5px}
th,td{padding:8px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid #f1f2f4}
th{color:var(--muted);font-weight:500;font-size:11px;background:#fbfbfc}
th:first-child,td:first-child{text-align:left}
tr:last-child td{border-bottom:0}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
.up{color:var(--up)}
.down{color:var(--down)}
.flat{color:var(--muted)}
.empty{padding:18px 14px;color:var(--muted);text-align:center;font-size:13px}
.chartbox{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 12px 8px}
.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:0 0 8px}
select{font-size:13px;padding:5px 8px;border:1px solid var(--line);border-radius:8px;background:#fff;color:var(--ink)}
.bars{display:flex;gap:2px;background:#f1f2f4;border-radius:8px;padding:2px}
.bars button{border:0;background:transparent;color:#3b4553;font-size:12px;padding:4px 10px;border-radius:6px;cursor:pointer;font-family:inherit}
.bars button.on{background:#22272e;color:#fff}
.chart{width:100%;position:relative;min-height:180px;overflow-x:auto;-webkit-overflow-scrolling:touch}
.chart .empty{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;padding:20px}
.chart svg{width:100%;height:auto;display:block;min-width:680px}
.legend{font-size:11px;color:var(--muted);display:flex;gap:14px;flex-wrap:wrap;margin-top:4px}
.legend i{display:inline-block;width:14px;height:0;border-top:2px dashed #BA7517;vertical-align:middle;margin-right:4px}
.legend i.solid{border-top-style:solid;border-color:var(--up)}
.slidehint{display:none}
.learn{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.learn .card{padding:10px 14px}
.lrow{display:flex;justify-content:space-between;gap:10px;padding:5px 0;border-bottom:1px dashed #f0f1f3;font-size:12px}
.lrow:last-child{border-bottom:0}
.lrow .lk{font-family:var(--mono);color:#3b4553;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lrow .lv{font-family:var(--mono);font-weight:600;white-space:nowrap}
.cycle{font-size:13px;line-height:1.7}
.cycle b{font-weight:600}
.mono{font-family:var(--mono)}
@media (max-width:640px){
  .wrap{padding:12px 12px 48px}
  .grid{grid-template-columns:repeat(2,minmax(0,1fr))}
  .v{font-size:16px}
  .learn{grid-template-columns:1fr}
  .slidehint{display:inline}
  table{min-width:720px}
}
</style>
</head><body>
<div class="wrap">

<nav>
  <a href="/">监督台</a>
  <a href="/trader" class="on">他的交易台</a>
  <a href="/game">他的游戏</a>
  <a href="/tasks">给他派活</a>
  <a href="/books">他的书</a>
  <a href="/chat">与他说话</a>
</nav>

<header>
  <div>
    <h1>他的交易台</h1>
    <div class="sub">他看到的行情、他下的单、他的钱——都是真的；只有本金是模拟的。
      最后更新 <span id="clock" class="num">—</span>（每 5 秒）</div>
  </div>
  <button class="refresh" id="refresh">立即刷新</button>
</header>

<div class="grid">
  <div class="card"><div class="k">可用余额</div><div class="v" id="a-balance">—</div></div>
  <div class="card"><div class="k">实时权益</div><div class="v" id="a-equity">—</div></div>
  <div class="card"><div class="k">未实现盈亏</div><div class="v" id="a-floating">—</div></div>
  <div class="card"><div class="k">已实现（累计）</div><div class="v" id="a-cum">—</div></div>
  <div class="card"><div class="k">本拍已实现</div><div class="v sec" id="a-realized">—</div></div>
  <div class="card"><div class="k">交易笔数</div><div class="v" id="a-trades">—</div></div>
  <div class="card"><div class="k">房租</div><div class="v sec" id="a-rent">50<small>USDT / 日</small></div></div>
  <div class="card"><div class="k">此刻关注</div><div class="v sec" id="a-focus">—</div></div>
</div>

<section>
  <h2>持仓 <span id="pos-count"></span></h2>
  <div class="tablewrap">
    <table>
      <thead><tr>
        <th>合约</th><th>方向</th><th>杠杆</th><th>模式</th><th>数量</th>
        <th>开仓均价</th><th>标记价</th><th>强平价</th><th>距爆仓</th>
        <th>未实现盈亏</th><th>保证金</th><th>止损</th><th>止盈</th><th>追踪</th><th>开仓时间</th>
      </tr></thead>
      <tbody id="posbody"><tr><td colspan="15" class="empty">正在读取他的仓位</td></tr></tbody>
    </table>
  </div>
</section>

<section>
  <h2>挂单 <span id="ord-count"></span></h2>
  <div class="tablewrap">
    <table>
      <thead><tr>
        <th>合约</th><th>方向</th><th>限价</th><th>数量</th><th>只减仓</th><th>杠杆</th><th>创建时间</th>
      </tr></thead>
      <tbody id="ordbody"><tr><td colspan="7" class="empty">正在读取他的挂单</td></tr></tbody>
    </table>
  </div>
</section>

<section>
  <h2>K 线 <span>15m / 1h / 4h · 原生蜡烛图</span></h2>
  <div class="chartbox">
    <div class="controls">
      <select id="csym"></select>
      <div class="bars" id="cbars">
        <button type="button" data-bar="15m" class="on">15 分钟</button>
        <button type="button" data-bar="1h">1 小时</button>
        <button type="button" data-bar="4h">4 小时</button>
      </div>
      <span class="sub" id="cstatus"></span>
    </div>
    <div class="chart" id="chart"><div class="empty">正在取行情</div></div>
    <div class="legend">
      <span><i class="solid"></i>蜡烛：红涨绿跌（中国习惯）</span>
      <span><i></i>虚线：开仓价</span>
      <span><i></i>虚线：强平价</span>
      <span class="slidehint">手机可左右滑动看 K 线</span>
    </div>
  </div>
</section>

<section>
  <h2>最近回合 <span>他打完的仗，最近 20 场</span></h2>
  <div class="tablewrap">
    <table>
      <thead><tr>
        <th>合约</th><th>方向</th><th>开仓时间</th><th>平仓时间</th>
        <th>开仓均价</th><th>平仓均价</th><th>净盈亏</th>
      </tr></thead>
      <tbody id="trbody"><tr><td colspan="7" class="empty">正在读他的回合</td></tr></tbody>
    </table>
  </div>
</section>

<section>
  <h2>他的学习 <span>他从盈亏里自己长出来的判断</span></h2>
  <div class="learn">
    <div class="card">
      <div class="k" style="margin-bottom:4px">情境 → 动作（|Q| 前 8）</div>
      <div id="qtop"><div class="empty">还没有</div></div>
    </div>
    <div class="card">
      <div class="k" style="margin-bottom:4px">参数偏好（|值| 前 8）</div>
      <div id="ptop"><div class="empty">还没有</div></div>
    </div>
  </div>
</section>

<section>
  <h2>他刚才做了什么 <span>最近一拍交易循环</span></h2>
  <div class="card cycle" id="cycle">正在读他的上一拍</div>
</section>

</div>

<script>
(function(){
  var KINDS = ["BTC-USDT-SWAP","ETH-USDT-SWAP","SOL-USDT-SWAP","DOGE-USDT-SWAP"];
  var state = { data:null, kl:null, sym:"BTC-USDT-SWAP", bar:"15m" };
  var $ = function(id){ return document.getElementById(id); };

  function esc(t){
    return String(t == null ? "" : t).replace(/&/g,"&amp;").replace(/</g,"&lt;")
      .replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  }
  function shortSym(s){ return String(s || "").replace("-USDT-SWAP",""); }
  function sideZh(s){ return s === "short" ? "空" : "多"; }
  function modeZh(m){ return m === "cross" ? "全仓" : "逐仓"; }
  function isNum(v){ return typeof v === "number" && isFinite(v); }
  function nf(v, d){
    if(!isNum(v)) return "—";
    return v.toFixed(d == null ? 2 : d);
  }
  function px(v){
    if(!isNum(v)) return "—";
    var a = Math.abs(v);
    if(a >= 1000) return v.toFixed(1);
    if(a >= 1) return v.toFixed(3);
    return v.toFixed(5);
  }
  function qty(v){
    if(!isNum(v)) return "—";
    if(Math.abs(v) >= 1) return  String(Math.round(v * 10000) / 10000);
    return String(Number(v.toPrecision(4)));
  }
  function sgn(v, text){
    var cls = !isNum(v) ? "flat" : (v > 0 ? "up" : (v < 0 ? "down" : "flat"));
    var prefix = isNum(v) && v > 0 ? "+" : "";
    return '<span class="num ' + cls + '">' + prefix + esc(text == null ? nf(v) : text) + "</span>";
  }
  function dt(s){
    if(!s) return "—";
    var t = String(s).replace("T"," ").slice(0,16);
    return t;
  }
  function dtShort(ms){
    var d = new Date(ms);
    if(isNaN(d.getTime())) return "";
    function p(x){ return (x < 10 ? "0" : "") + x; }
    return p(d.getMonth()+1) + "-" + p(d.getDate()) + " " + p(d.getHours()) + ":" + p(d.getMinutes());
  }
  function pct(v){
    if(!isNum(v)) return "—";
    return (v > 0 ? "+" : "") + v.toFixed(2) + "%";
  }

  function renderAccount(d){
    var a = (d && d.account) || {};
    $("a-balance").innerHTML = '<span class="num">' + nf(a.balance) + '</span><small>USDT</small>';
    $("a-equity").innerHTML = '<span class="num">' + nf(a.equity) + '</span><small>USDT</small>';
    var f = a.floating;
    $("a-floating").innerHTML = sgn(f, nf(f)) + '<small>USDT</small>';
    $("a-cum").innerHTML = sgn(a.realized_cum, nf(a.realized_cum)) + '<small>USDT</small>';
    $("a-realized").textContent = isNum(a.realized) ? nf(a.realized) + " USDT" : "—";
    $("a-trades").innerHTML = '<span class="num">' + (a.trade_n == null ? "—" : a.trade_n) + '</span><small>笔</small>';
    $("a-rent").innerHTML = (a.rent_per_day == null ? "50" : a.rent_per_day) +
      '<small>USDT / 日 · ' + esc(a.last_rent_day || "尚未收租") + "</small>";
    $("a-focus").textContent = a.focus ? shortSym(a.focus) : "空仓观望";
    $("pos-count").textContent = (a.positions_n || 0) + " 个仓位 · " + (a.orders_n || 0) + " 张挂单";
    $("clock").textContent = new Date().toLocaleTimeString("zh-CN", {hour12: false});
  }

  function renderPositions(d){
    var rows = (d && d.positions) || [];
    var tb = $("posbody");
    if(!rows.length){
      tb.innerHTML = '<tr><td colspan="15" class="empty">他当前空仓——在等自己的时机</td></tr>';
      return;
    }
    var h = "";
    rows.forEach(function(p){
      h += "<tr>"
        + '<td><b>' + esc(shortSym(p.symbol)) + "</b></td>"
        + '<td class="' + (p.side === "short" ? "down" : "up") + '">' + sideZh(p.side) + "</td>"
        + '<td class="num">' + (p.leverage == null ? "—" : p.leverage + "x") + "</td>"
        + "<td>" + modeZh(p.margin_mode) + "</td>"
        + '<td class="num">' + qty(p.qty) + "</td>"
        + '<td class="num">' + px(p.entry) + "</td>"
        + '<td class="num">' + px(p.mark) + "</td>"
        + '<td class="num">' + (p.liq > 0 ? px(p.liq) : "打不到") + "</td>"
        + '<td class="' + (isNum(p.liq_distance_pct) && p.liq_distance_pct < 3 ? "down" : "flat") + ' num">'
        + (isNum(p.liq_distance_pct) ? p.liq_distance_pct.toFixed(2) + "%" : "—") + "</td>"
        + "<td>" + sgn(p.unrealized, nf(p.unrealized)) + "</td>"
        + '<td class="num">' + nf(p.margin) + "</td>"
        + '<td class="num">' + px(p.sl) + "</td>"
        + '<td class="num">' + px(p.tp) + "</td>"
        + '<td class="num">' + (isNum(p.trail_pct) && p.trail_pct ? (p.trail_pct * 100).toFixed(1) + "%" : "—") + "</td>"
        + '<td class="flat">' + esc(dt(p.opened_at)) + "</td>"
        + "</tr>";
    });
    tb.innerHTML = h;
  }

  function renderOrders(d){
    var rows = (d && d.orders) || [];
    var tb = $("ordbody");
    if(!rows.length){
      tb.innerHTML = '<tr><td colspan="7" class="empty">没有挂单</td></tr>';
      return;
    }
    var h = "";
    rows.forEach(function(o){
      h += "<tr>"
        + "<td><b>" + esc(shortSym(o.symbol)) + "</b></td>"
        + '<td class="' + (o.side === "sell" ? "down" : "up") + '">'
        + (o.side === "sell" ? "卖" : "买") + "</td>"
        + '<td class="num">' + px(o.price) + "</td>"
        + '<td class="num">' + qty(o.qty) + "</td>"
        + "<td>" + (o.reduce_only ? "是" : "否") + "</td>"
        + '<td class="num">' + (o.leverage == null ? "—" : o.leverage + "x") + "</td>"
        + '<td class="flat">' + esc(dt(o.created_at)) + "</td>"
        + "</tr>";
    });
    tb.innerHTML = h;
  }

  function renderTrades(d){
    var rows = (d && d.recent_trades) || [];
    var tb = $("trbody");
    if(!rows.length){
      tb.innerHTML = '<tr><td colspan="7" class="empty">他还没有打完一回合</td></tr>';
      return;
    }
    var h = "";
    rows.forEach(function(t){
      h += "<tr>"
        + "<td><b>" + esc(shortSym(t.symbol)) + "</b></td>"
        + '<td class="' + (t.direction === "short" ? "down" : "up") + '">'
        + (t.direction === "short" ? "空" : "多") + "</td>"
        + '<td class="flat">' + esc(dt(t.opened_at)) + "</td>"
        + '<td class="flat">' + esc(dt(t.closed_at)) + "</td>"
        + '<td class="num">' + px(t.avg_entry) + "</td>"
        + '<td class="num">' + px(t.avg_exit) + "</td>"
        + "<td>" + sgn(t.net_pnl, nf(t.net_pnl)) + "</td>"
        + "</tr>";
    });
    tb.innerHTML = h;
  }

  function renderLearning(d){
    var L = (d && d.learning) || {};
    function list(items, key){
      if(!items || !items.length) return '<div class="empty">他还没有形成判断</div>';
      var h = "";
      items.slice(0, 5).forEach(function(it){
        var v = it.value;
        var cls = !isNum(v) ? "flat" : (v > 0 ? "up" : (v < 0 ? "down" : "flat"));
        h += '<div class="lrow"><span class="lk" title="' + esc(it[key]) + '">'
          + esc(it[key]) + '</span><span class="lv ' + cls + '">' + nf(v, 3) + "</span></div>";
      });
      return h;
    }
    $("qtop").innerHTML = list(L.q_top, "state_action");
    $("ptop").innerHTML = list(L.param_top, "key");
  }

  function renderCycle(d){
    var c = (d && d.last_cycle) || {};
    var el = $("cycle");
    if(!c || !Object.keys(c).length){
      el.innerHTML = '<span class="flat">还没有交易拍的记录</span>';
      return;
    }
    var tools = Array.isArray(c.tools) ? c.tools.length : (c.tools || 0);
    var pos = [
      "情境 <b class=\"mono\">" + esc(c.state || "—") + "</b>",
      "动作 <b>" + esc(c.action || "—") + "</b>",
      "品种 <b>" + esc(shortSym(c.symbol || "—")) + "</b>",
      "权益 <b class=\"mono\">" + (isNum(c.equity) ? c.equity.toFixed(2) : "—") + "</b>",
      "本拍盈亏 " + sgn(c.realized, nf(c.realized)),
      "看过的工具 " + (tools || 0) + " 件",
      "时间 <span class=\"flat\">" + esc(dt(c.at)) + "</span>"
    ];
    var note = c.note ? '<div class="flat" style="margin-top:4px">' + esc(c.note) + "</div>" : "";
    el.innerHTML = pos.join(" · ") + note;
  }

  var busyT = false, busyK = false;

  function loadTrader(){
    if(busyT) return;
    busyT = true;
    fetch("/api/trader", {cache:"no-store"}).then(function(r){ return r.json(); })
      .then(function(d){
        state.data = d;
        renderAccount(d);
        renderPositions(d);
        renderOrders(d);
        renderTrades(d);
        renderLearning(d);
        renderCycle(d);
        var sel = $("csym");
        var kinds = d.kinds || KINDS;
        var want = kinds.map(function(k){ return '<option value="' + esc(k) + '">' + esc(shortSym(k)) + "</option>"; }).join("");
        if(sel.getAttribute("data-built") !== want){
          sel.innerHTML = want;
          sel.setAttribute("data-built", want);
          sel.value = state.sym;
          if(!sel.value && kinds.length){ sel.value = kinds[0]; state.sym = kinds[0]; }
        }
        drawChart();   // 持仓变了，参考线跟着走
      }).catch(function(){
        $("clock").textContent = "—";
      }).then(function(){ busyT = false; });
  }

  function drawChart(){
    var box = $("chart");
    var kl = state.kl;
    if(!kl || kl.error || !kl.bars || !kl.bars.length){
      box.innerHTML = '<div class="empty">K 线暂时取不到'
        + (kl && kl.error ? "：" + esc(kl.error) : "，稍后自动重试") + "</div>";
      return;
    }
    var bars = kl.bars;
    var W = 680, H = 260, pad = 28;

    // 当前品种的持仓（参考线）
    var pos = null;
    var all = (state.data && state.data.positions) || [];
    for(var i = 0; i < all.length; i++){
      if(all[i].symbol === kl.symbol){ pos = all[i]; break; }
    }
    var refs = [];
    if(pos && isNum(pos.entry)) refs.push({p: pos.entry, label: "开仓", entry: true});
    if(pos && isNum(pos.liq)) refs.push({p: pos.liq, label: "强平", entry: false});

    // 价尺：最高/最低 + 参考线（与复盘页同一算法）
    var hi = -Infinity, lo = Infinity;
    for(var j0 = 0; j0 < bars.length; j0++){
      if(bars[j0][2] > hi) hi = bars[j0][2];
      if(bars[j0][3] < lo) lo = bars[j0][3];
    }
    refs.forEach(function(r){ if(r.p > hi) hi = r.p; if(r.p < lo) lo = r.p; });
    if(!isFinite(hi) || !isFinite(lo) || hi <= lo){ hi = lo + 1; }
    var labelHi = hi, labelLo = lo;
    var maxP = hi * 1.005, minP = lo * 0.995;
    function Y(p){ return pad + ((maxP - p) / (maxP - minP)) * (H - pad * 2); }
    var n = bars.length;
    var bw = (W - pad * 2) / Math.max(1, n);
    function X(i){ return pad + i * bw + bw / 2; }

    var svg = [];

    // 最高/最低刻度（顶部留白）
    svg.push('<text x="' + pad + '" y="' + (pad - 10)
      + '" font-size="10" fill="#8a919b">最高 ' + px(labelHi) + "</text>");
    svg.push('<text x="' + (W - pad) + '" y="' + (pad - 10)
      + '" font-size="10" fill="#8a919b" text-anchor="end">最低 ' + px(labelLo) + "</text>");

    // 持仓参考线（先画，避免压住蜡烛）：琥珀色虚线 + 价格标签
    var yEntry = null, yLiq = null;
    refs.forEach(function(r){ if(r.entry) yEntry = Y(r.p); else yLiq = Y(r.p); });
    var tyEntry = (yEntry == null) ? null : yEntry - 5;
    var tyLiq = (yLiq == null) ? null : yLiq + 11;
    if(tyEntry != null && tyLiq != null && Math.abs(tyEntry - tyLiq) < 13){
      tyLiq = (yLiq >= yEntry) ? tyEntry + 13 : tyEntry - 13;
    }
    refs.forEach(function(r){
      var y = Y(r.p);
      svg.push('<line x1="' + pad + '" x2="' + (W - pad) + '" y1="' + y.toFixed(1)
        + '" y2="' + y.toFixed(1) + '" stroke="#BA7517" stroke-dasharray="4 3" stroke-width="1"/>');
      var ty = r.entry ? tyEntry : tyLiq;
      if(ty == null) ty = y - 5;
      ty = Math.min(Math.max(ty, 10), H - 12);
      var txt = r.label + " " + px(r.p);
      var labelW = r.label.length * 10 + px(r.p).length * 6 + 8;
      svg.push('<rect x="' + (W - pad - 3 - labelW).toFixed(1) + '" y="' + (ty - 10).toFixed(1)
        + '" width="' + labelW.toFixed(1) + '" height="13" rx="2" fill="#ffffff" opacity="0.86"/>');
      svg.push('<text x="' + (W - pad - 6) + '" y="' + ty.toFixed(1)
        + '" text-anchor="end" font-size="10" fill="#BA7517">' + txt + "</text>");
    });

    // 蜡烛：影线 + 实体（与复盘页同一画法，涨红跌绿）
    for(var j = 0; j < n; j++){
      var b = bars[j];
      var o = b[1], hh = b[2], ll = b[3], c = b[4];
      var up = c >= o;
      var color = up ? "#c0392b" : "#1e8449";
      var fill = up ? "#f09595" : "#c0dd97";
      var xc = X(j), yo = Y(o), yc = Y(c);
      svg.push('<line x1="' + xc.toFixed(1) + '" x2="' + xc.toFixed(1)
        + '" y1="' + Y(hh).toFixed(1) + '" y2="' + Y(ll).toFixed(1)
        + '" stroke="' + color + '" stroke-width="1"/>');
      svg.push('<rect x="' + (xc - bw * 0.32).toFixed(1) + '" y="' + Math.min(yo, yc).toFixed(1)
        + '" width="' + (bw * 0.64).toFixed(1) + '" height="' + Math.max(1, Math.abs(yc - yo)).toFixed(1)
        + '" fill="' + fill + '" stroke="' + color + '" stroke-width="0.5"/>');
    }

    // 底部基准线 + 首尾时间
    svg.push('<line x1="' + pad + '" x2="' + (W - pad) + '" y1="' + (H - pad / 2)
      + '" y2="' + (H - pad / 2) + '" stroke="#888" stroke-width="0.5"/>');
    svg.push('<text x="' + pad + '" y="' + (H - 6) + '" font-size="10" fill="#888">'
      + dtShort(bars[0][0]) + "</text>");
    svg.push('<text x="' + (W - pad) + '" y="' + (H - 6)
      + '" font-size="10" fill="#888" text-anchor="end">' + dtShort(bars[n - 1][0]) + "</text>");

    var keepScroll = box.getAttribute("data-scrolled") ? box.scrollLeft : null;
    box.innerHTML = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" style="width:100%;height:auto;display:block">'
      + svg.join("") + "</svg>";
    // 窄屏时图比容器宽：第一次对齐最新一段，之后保住用户滑到的位置
    if(keepScroll === null){ box.scrollLeft = box.scrollWidth; box.setAttribute("data-scrolled", "1"); }
    else { box.scrollLeft = keepScroll; }
  }

  var klSeq = 0;

  function loadKlines(){
    var st = $("cstatus");
    var sym = state.sym, bar = state.bar;
    var seq = ++klSeq;
    var url = "/api/klines?symbol=" + encodeURIComponent(sym)
      + "&bar=" + encodeURIComponent(bar) + "&limit=120";
    fetch(url, {cache:"no-store"}).then(function(r){ return r.json(); })
      .then(function(d){
        if(seq !== klSeq) return;            // 已经切到别的品种/周期，丢弃旧响应
        state.kl = d;
        if(d && d.error){ st.textContent = "取数失败"; }
        else {
          st.textContent = shortSym(d.symbol || sym) + " · " + (d.bar || bar) + " · "
            + ((d.bars || []).length) + " 根";
        }
        drawChart();
      }).catch(function(){
        if(seq !== klSeq) return;
        st.textContent = "取数失败";
        state.kl = {error: "网络不可达"};
        drawChart();
      });
  }

  window.addEventListener("resize", function(){ drawChart(); });

  $("csym").addEventListener("change", function(e){
    state.sym = e.target.value;
    loadKlines();
  });
  var barBtns = document.querySelectorAll("#cbars button");
  Array.prototype.forEach.call(barBtns, function(btn){
    btn.addEventListener("click", function(){
      state.bar = btn.getAttribute("data-bar");
      Array.prototype.forEach.call(barBtns, function(b){
        b.className = (b === btn) ? "on" : "";
      });
      loadKlines();
    });
  });
  $("refresh").addEventListener("click", function(){
    loadTrader();
    loadKlines();
  });

  function refreshAll(){
    if(document.hidden) return;
    loadTrader();
    loadKlines();
  }

  loadTrader();
  loadKlines();
  setInterval(refreshAll, 5000);            // 交易台每 5 秒真刷新：账户 + K 线
  document.addEventListener("visibilitychange", function(){
    if(!document.hidden) refreshAll();      // 切回前台立刻补一拍
  });
})();
</script>
</body></html>
"""


__all__ = ["api_payload", "klines", "page_html"]
