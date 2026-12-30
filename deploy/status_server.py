#!/usr/bin/env python3
"""监督状态页（2026-11-25）—— 他"活着吗、慢不慢、有没有 bug"的一页答案。

端口 3001，手机/电脑浏览器直访。三段内容：
  生命体征  服务状态 / 最近一拍年龄 / 拍耗时 / 错误计数
  大脑      记忆条数（raw/self）/ 目标数 / 最近交易拍
  账本      电子人账户权益 / 成交笔数 / 最近成交

只读：两个 SQLite（memory.db / journal.db）+ systemctl。零写路径。
数据每次请求现算（页面刷新即最新），无缓存无后台线程——简单即可靠。
"""
import json
import os
import sqlite3


def _stage_world_svg():
    """闯关世界渲染（独立函数，2026-11-30）：进度层当前关 → 副本 → render_svg。

    返回 (svg | None, stage_info | None)。一个系统 18 个副本，通关自动切换。"""
    import sys as _sys
    if "<BRAIN_HOME>/core" not in _sys.path:
        _sys.path.insert(0, "<BRAIN_HOME>/core")
    try:
        from mk.game_loop import GAME_MAP as _GM
        import json as _json2
        import sqlite3 as _sq2
        _c = _sq2.connect(MEMORY_DB, timeout=2)
        _g = _json2.loads((_c.execute("SELECT v FROM kv WHERE k='stages.games'")
                           .fetchone() or ["{}"])[0] or "{}")
        _c.close()
        stage, rnd = _g.get("stage", 1), _g.get("round", 1)
        gid = _GM.get(stage)
        if not gid or gid not in __import__("mk.worlds", fromlist=["R"]).REGISTRY:
            return None, None
        mod = __import__(f"mk.worlds.{__import__('mk.worlds', fromlist=['R']).REGISTRY[gid]}",
                         fromlist=["m"])
        if not (hasattr(mod, "_load") and hasattr(mod, "render_svg")):
            return None, None
        from mk.kernel import MiniKernel
        k = MiniKernel(MEMORY_DB)
        try:
            gst = mod._load(k)
        finally:
            k.close()
        if not gst:
            return None, None
        info = {"stage": stage, "round": rnd, "game": gid,
                "wins": _g.get("wins", 0), "fails": _g.get("fails", 0),
                "attempts": _g.get("attempts", 0)}
        return mod.render_svg(gst), info
    except Exception:
        return None, None


def _stage_svgs_all():
    """18 个副本的渲染画面（2026-11-30 用户要求"18 个游戏都有的渲染画面"）。

    有存档的副本渲染实际状态；没玩过的用临时库生成预览布局（不落库、
    不污染进度统计）。返回 [{stage, game, svg, current, preview,
    wins, fails, attempts}] × 18。"""
    import sys as _sys
    if "<BRAIN_HOME>/core" not in _sys.path:
        _sys.path.insert(0, "<BRAIN_HOME>/core")
    import tempfile
    from mk.game_loop import GAME_MAP as _GM
    from mk.worlds import REGISTRY as _REG
    out = []
    k = tk = None
    try:
        from mk.kernel import MiniKernel
        k = MiniKernel(MEMORY_DB)
        # 预览用临时库：**必须用 :memory:**，不能用 tempfile.mktemp + MiniKernel。
        # 原来的写法每调一次就真的建一个 576KB 的 sqlite 文件，`finally` 只
        # close 不 unlink —— 状态页被轮询时以约 1 次/秒的速率泄漏（服务器实测
        # 29,199 个 /tmp/tmp*.db 文件、15.5GB；2026-12-06 一天 12,526 个）。
        tk = MiniKernel(":memory:")                      # 预览用临时库（不落盘）
        g = json.loads((k.kv_get("stages.games") or "{}") or "{}")
        cur_stage = g.get("stage", 1)
        for stage in range(1, 19):
            gid = _GM.get(stage)
            item = {"stage": stage, "game": gid, "svg": None,
                    "current": (stage == cur_stage), "preview": False,
                    "wins": 0, "fails": 0, "attempts": 0}
            try:
                mod = __import__(f"mk.worlds.{_REG[gid]}", fromlist=["m"])
                gst = None
                if hasattr(mod, "_load"):
                    gst = mod._load(k)
                if gst is None and hasattr(mod, "_new_state"):
                    gst = mod._new_state(tk)              # 预览：临时库生成
                    if isinstance(gst, dict):
                        gst["preview"] = True
                        item["preview"] = True
                try:
                    _gs = json.loads(k.kv_get(f"stages.{gid}") or "{}")
                    item["wins"] = _gs.get("wins", 0)
                    item["fails"] = _gs.get("fails", 0)
                    item["attempts"] = _gs.get("attempts", 0)
                except Exception:
                    pass
                if gst and hasattr(mod, "render_svg"):
                    item["svg"] = mod.render_svg(gst)
            except Exception as _e:
                item["error"] = str(_e)[:80]
            out.append(item)
    except Exception:
        import traceback as _tb
        _tb.print_exc()                       # 临时调试：吞异常必须留痕
    finally:
        for _kk in (k, tk):
            try:
                _kk.close()
            except Exception:
                pass
    return out


import sqlite3

import sys
import subprocess
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import site_pages
import ui_shell

try:
    import trader_page
except Exception:          # 模块缺失也不能拖垮监督台
    trader_page = None

MEMORY_DB = os.environ.get("MK_MEMORY_DB", "<BRAIN_HOME>/core/memory.db")
JOURNAL_DB = os.environ.get("MK_JOURNAL_DB", "/opt/trade-journal/journal.db")
STATUS_SNAPSHOT = os.environ.get("MK_STATUS_SNAPSHOT", "/tmp/mk_status_snapshot.json")


def _q(db, sql, args=()):
    """单值查询（诊断用）。"""
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=3)
        r = conn.execute(sql, args).fetchone()
        conn.close()
        return r[0] if r else None
    except Exception:
        return None


def _rows(db, sql, args=()):
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=3)
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute(sql, args)]
        conn.close()
        return rows
    except Exception as e:
        return [{"error": str(e)[:120]}]


def _svc(name: str) -> str:
    try:
        r = subprocess.run(["systemctl", "is-active", name],
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _monitor_state() -> str:
    """cron 看门狗判活：日志 10 分钟内有写入才算 active。"""
    try:
        import time as _t
        p = Path(os.environ.get("MONITOR_LOG", "/var/log/monitor.log"))
        age = _t.time() - p.stat().st_mtime
        return "active" if age <= 600 else "stale:%ds" % int(age)
    except Exception:
        return "unknown"


def _rows_jsonl(path, limit=30):
    try:
        lines = Path(path).read_text().splitlines()[-limit:]
        return [json.loads(l) for l in lines if l.strip()]
    except Exception:
        return []


def _diag() -> dict:
    """诊断数据（用于优化大脑）：错误分类/分段耗时/学习质量/交易归因/告警。

    每项都对应一个优化决策：
      错误分类   → 哪个模块在坏
      分段耗时   → 瓶颈在 goal 还是交易
      工具使用   → 他在学什么、偏好是否形成
      交易归因   → 哪种工具组合/杠杆在赢
      告警       → 用户不在线时也知道
    """
    diag: dict = {}
    # 错误分类（最近 200 拍）
    beats = _rows(MEMORY_DB, "SELECT after FROM journal "
                  "WHERE op='resident_beat' ORDER BY id DESC LIMIT 200")
    errs: dict = {}
    secs: dict = {}
    for b in beats:
        try:
            d = json.loads(b["after"])
        except Exception:
            continue
        if d.get("error"):
            key = d["error"].split(":")[0][:40]
            errs[key] = errs.get(key, 0) + 1
        for kk, vv in (d.get("sections") or {}).items():
            secs.setdefault(kk, []).append(vv)
    diag["errors_top"] = sorted(errs.items(), key=lambda kv: -kv[1])[:6]
    diag["sections_avg_ms"] = {kk: round(sum(v) / len(v), 1)
                               for kk, v in secs.items() if v}
    # 学习质量：工具使用分布 + 工具偏好 top + 规律数
    try:
        log = json.loads(_q(MEMORY_DB,
                            "SELECT v FROM kv WHERE k='trading.tool_log'") or "[]")
    except Exception:
        log = []
    use: dict = {}
    for e in log:
        for t in e.get("tools", []):
            use[t] = use.get(t, 0) + 1
    diag["tool_usage"] = sorted(use.items(), key=lambda kv: -kv[1])[:8]
    try:
        ts = json.loads(_q(MEMORY_DB,
                           "SELECT v FROM kv WHERE k='trading.tool_score'") or "{}")
    except Exception:
        ts = {}
    diag["tool_score_top"] = sorted(ts.items(), key=lambda kv: -abs(kv[1]))[:6]
    diag["principles"] = _rows(MEMORY_DB, "SELECT count(*) c FROM kv WHERE "
                               "k LIKE 'trading.grown.%'")[0]["c"]
    # 交易归因：最近平仓（杠杆/工具/盈亏）
    cycles = _rows(MEMORY_DB, "SELECT after FROM journal "
                   "WHERE op='trading_cycle' ORDER BY id DESC LIMIT 300")
    closes = []
    for c in cycles:
        try:
            d = json.loads(c["after"])
        except Exception:
            continue
        if d.get("action") == "close" or d.get("liquidated"):
            closes.append({"realized": d.get("realized"),
                           "lev": d.get("leverage"), "tools": d.get("tools"),
                           "state": d.get("state")})
        if len(closes) >= 10:
            break
    diag["recent_closes"] = closes
    # 告警
    try:
        alerts = Path("<BRAIN_HOME>/alerts.jsonl").read_text().splitlines()[-5:]
        diag["alerts"] = [json.loads(a) for a in alerts if a.strip()]
    except Exception:
        diag["alerts"] = []
    # 情绪轨迹（2026-11-26）：valence/arousal 最近 40 采样——看他的心情曲线
    try:
        aff = _rows(MEMORY_DB, "SELECT at, after FROM journal WHERE op IN "
                    "('affect','affect_decay') ORDER BY id DESC LIMIT 40")
        series = []
        for a in aff:
            try:
                d = json.loads(a["after"])
                if "valence" in d:
                    series.append({"t": a["at"][11:16],
                                   "v": round(d.get("valence", 0), 2),
                                   "ar": round(d.get("arousal", 0), 2)})
            except Exception:
                continue
        diag["affect_series"] = series[::-1]
    except Exception:
        diag["affect_series"] = []
    # 目标构成（最近 24h）：市场事实 vs 家务 vs 其他——前额叶有没有接上市场
    try:
        _t = _q(MEMORY_DB, "SELECT at FROM journal ORDER BY id DESC LIMIT 1")
        rows = _rows(MEMORY_DB, "SELECT after FROM journal WHERE op='goal_new' "
                     "AND at >= datetime('now','-1 day') ORDER BY id DESC LIMIT 300")
        mix = {"market": 0, "house": 0, "other": 0}
        for r in rows:
            try:
                w = (json.loads(r["after"]).get("what") or "")
            except Exception:
                w = ""
            if w.startswith("市场事实") or w.startswith("世界事件"):
                mix["market"] += 1
            elif "心跳" in w or "索引" in w:
                mix["house"] += 1
            else:
                mix["other"] += 1
        diag["goal_mix"] = mix
    except Exception:
        diag["goal_mix"] = {}
    return diag


def _q_summary(db):
    """他的"判断透视"：|Q| 最大的 8 条——他此刻相信什么。"""
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=3)
        raw = conn.execute("SELECT v FROM kv WHERE k='trading.q'").fetchone()
        conn.close()
        qq = json.loads(raw[0]) if raw else {}
        top = sorted(qq.items(), key=lambda kv: -abs(kv[1]))[:8]
        return [{"state_action": k, "value": v} for k, v in top]
    except Exception:
        return []


def _read_snapshot(max_age_s: float = 60.0) -> dict | None:
    """读取 resident 导出的状态快照；缺失或超过 max_age_s 返回 None。"""
    try:
        data = json.loads(Path(STATUS_SNAPSHOT).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        ts = data.get("exported_ts")
        if ts is None or (time.time() - float(ts)) > float(max_age_s):
            return None
        return data
    except Exception:
        return None


def collect() -> dict:
    _sw_svg, _sw_info = _stage_world_svg()
    _all_svgs = _stage_svgs_all()
    now = time.time()
    snap = _read_snapshot()
    beats = _rows(MEMORY_DB, "SELECT after FROM journal WHERE op='resident_beat' "
                  "ORDER BY id DESC LIMIT 5")
    last_beat_age = None
    last_beat = None
    try:
        last = json.loads(beats[0]["after"]) if beats else {}
        last_beat = {k: last.get(k) for k in ("beat", "phase", "ms", "error", "at")}
        at = last.get("at")
        if at:
            t = datetime.fromisoformat(at).timestamp()
            last_beat_age = round(now - t, 1)
    except Exception:
        pass
    errors_10 = sum(1 for b in beats[:10]
                    if "error" in json.loads(b.get("after") or "{}"))
    cycles = _rows(MEMORY_DB, "SELECT after FROM journal WHERE op='trading_cycle' "
                   "ORDER BY id DESC LIMIT 3")
    last_cycle = None
    try:
        last_cycle = json.loads(cycles[0]["after"]) if cycles else None
        last_cycle = {k: last_cycle.get(k) for k in
                      ("price", "src", "action", "equity", "intel")}
    except Exception:
        pass
    if snap is not None:
        mem = snap.get("brain") or {
            "raw": 0, "self": 0, "intent_active": 0, "trade_memories": 0,
        }
        last_thought = snap.get("last_thought")
        last_think = snap.get("last_think")
        fuel = snap.get("fuel")
        snapshot_age_s = round(max(0.0, now - float(snap["exported_ts"])), 1)
        if last_beat is None and isinstance(snap.get("last_beat"), dict):
            last_beat = snap["last_beat"]
            if last_beat_age is None and last_beat.get("at"):
                try:
                    last_beat_age = round(
                        now - datetime.fromisoformat(last_beat["at"]).timestamp(), 1
                    )
                except Exception:
                    pass
    else:
        mem = {
            "raw": _q(MEMORY_DB, "SELECT count(*) FROM raw") or 0,
            "self": _q(MEMORY_DB, "SELECT count(*) FROM raw WHERE source='self'") or 0,
            "intent_active": _q(MEMORY_DB, "SELECT count(*) FROM intent WHERE "
                                "done_at IS NULL AND cancelled_at IS NULL") or 0,
            "trade_memories": _q(MEMORY_DB, "SELECT count(*) FROM raw WHERE "
                                 "source='self' AND body LIKE '%平仓%'") or 0,
        }
        last_thought = _latest_thought(MEMORY_DB)
        last_think = _latest_think(MEMORY_DB)
        fuel = None
        snapshot_age_s = None
    accounts = _rows(JOURNAL_DB, "SELECT id, name, initial_balance FROM accounts")
    execs = _q(JOURNAL_DB, "SELECT count(*) FROM executions") or 0
    trades = _q(JOURNAL_DB, "SELECT count(*) FROM trades") or 0
    try:
        diag_data = _diag()
    except Exception:
        diag_data = {}
    return {

        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "q_top": _q_summary(MEMORY_DB),
        "diag": diag_data,
        "services": {"mk-resident": _svc("mk-resident"),
                     "mk-journal-web": _svc("mk-journal-web"),
                     # 看门狗是 cron，不是 systemd：原来这里硬编码 "active"，
                     # 所以 cron 停了页面也显示正常（2026-12-02 修）。按日志
                     # 新鲜度判活：10 分钟内写过 = active。
                     "monitor": _monitor_state()},
        "heartbeat": {"last_beat_age_s": last_beat_age,
                      "beat_ms_recent": last_beat,
                      "errors_in_last_10_beats": errors_10},
        "brain": mem,
        "last_thought": last_thought,
        "last_think": last_think,
        "fuel": fuel,
        "snapshot_age_s": snapshot_age_s,
        "last_trading_cycle": last_cycle,
        "ledger": {"accounts": accounts, "executions": execs, "trades": trades},
        "world_svg": _sw_svg, "stage_info": _sw_info, "stage_svgs": _all_svgs,
    }

def _latest_thought(db: str) -> dict | None:
    """最近一条内心话（agent_trace）——监督台卡片用。"""
    try:
        _c = sqlite3.connect(db, timeout=2)
        r = _c.execute(
            "SELECT after FROM journal WHERE op='agent_trace' "
            "ORDER BY id DESC LIMIT 1").fetchone()
        _c.close()
        return json.loads(r[0] or "{}") if r else None
    except Exception:
        return None


def _latest_think(db: str) -> dict | None:
    """最近一条带类型的少步思考轨迹（think_trace，P1⑥）。默认关时为空。"""
    try:
        _c = sqlite3.connect(db, timeout=2)
        r = _c.execute(
            "SELECT after FROM journal WHERE op='think_trace' "
            "ORDER BY id DESC LIMIT 1").fetchone()
        _c.close()
        return json.loads(r[0] or "{}") if r else None
    except Exception:
        return None


def _nav(active: str = "") -> str:
    """全局导航：四个入口，当前页加粗。所有页面共用一份，避免各页不一致。"""
    items = [("/", "监督台"), ("/trader", "他的交易台"),
             ("/game", "他的游戏"), ("/tasks", "给他派活"), ("/books", "他的书"),
             ("/chat", "与他说话")]
    out = []
    for href, label in items:
        style = ' style="font-weight:700;text-decoration:none;color:#111"' \
            if href == active else ' style="text-decoration:none;color:#1a5fb4"'
        out.append(f'<a href="{href}"{style}>{label}</a>')
    return ('<div style="margin:6px 0 18px;font-size:14px">'
            + " · ".join(out) + "</div>")


NAV = _nav()


def _game_host(handler) -> str:
    """当前访问用的主机名（iframe 里换成 6080 端口）。"""
    h = (handler.headers.get("Host") or "").split(":")[0]
    return h or "127.0.0.1"


def _game_api() -> dict:
    """游戏/遗迹页的数据源：容器状态 + 遗迹地图 SVG + 他的内心动态。"""
    out = {"health": None, "container": None, "port": 6080,
           "engine_log": None, "world": None, "dungeon_svg": None,
           "inner": None}
    import sqlite3 as _sq
    try:
        _c0 = _sq.connect(MEMORY_DB, timeout=2)
        _r0 = _c0.execute("SELECT v FROM kv WHERE k='openra.vnc_url'").fetchone()
        _c0.close()
        _vnc = (_r0[0] if _r0 else "").strip()
    except Exception:
        _vnc = ""
    if not _vnc:
        try:
            import urllib.parse as _up
            _host = ""
        except Exception:
            pass
    _ok = None
    try:
        import subprocess
        r = subprocess.run(["docker", "ps", "--filter", "name=openra-env",
                            "--format", "{{.Status}}"], capture_output=True,
                           text=True, timeout=5)
        out["container"] = (r.stdout or "").strip() or None
    except Exception:
        out["container"] = None
    try:
        import subprocess
        r = subprocess.run(["curl", "-s", "-m", "4", "-o", "/dev/null",
                            "-w", "%{http_code}",
                            "http://127.0.0.1:8000/health"],
                           capture_output=True, text=True, timeout=8)
        out["health"] = int((r.stdout or "0").strip() or 0)
    except Exception:
        out["health"] = None
    # 遗迹地图 SVG（世界=遗迹时；游戏跑在世界层，不依赖容器）
    try:
        _c1 = _sq.connect(MEMORY_DB, timeout=2)
        _r1 = _c1.execute("SELECT v FROM kv WHERE k='world.id'").fetchone()
        _r2 = _c1.execute("SELECT v FROM kv WHERE k='dungeon.state'").fetchone()
        _c1.close()
        # 渲染查表（2026-11-29）：dungeon_svg 泛化——各世界的 render_svg
        # 注册进表，world_svg 是通用字段（前端优先读它）
        try:
            _rv1 = _r1
        except Exception:
            _rv1 = None
        _sw_svg, _sw_info = _stage_world_svg()
        if _sw_svg:
            out["world"] = "stage_world"
            out["world_svg"] = _sw_svg
            out["stage_info"] = _sw_info
        if _r1 and _r1[0] == "dungeon" and _r2:
            import sys as _sys
            if "<BRAIN_HOME>/core" not in _sys.path:
                _sys.path.insert(0, "<BRAIN_HOME>/core")
            from mk.worlds.dungeon import render_svg as _rsvg
            out["world"] = "dungeon"
            out["dungeon_svg"] = _rsvg(json.loads(_r2[0]))
        # Minecraft（2026-11-29）：世界=方块世界时展示他的身体与成绩单——
        # 之前只渲染 dungeon，MC 的全部思考与操作在检查器上不可见（用户指出）。
        if _r1 and _r1[0] == "minecraft":
            import sys as _sys
            if "<BRAIN_HOME>/core" not in _sys.path:
                _sys.path.insert(0, "<BRAIN_HOME>/core")
            out["world"] = "minecraft"
            try:
                _mc1 = _sq.connect(MEMORY_DB, timeout=2)
                _perc = _mc1.execute(
                    "SELECT after FROM journal WHERE op='mc_act' "
                    "ORDER BY id DESC LIMIT 1").fetchone()
                _stats = _mc1.execute(
                    "SELECT v FROM kv WHERE k='mc.act_stats'").fetchone()
                _tut = _mc1.execute(
                    "SELECT COUNT(*) c FROM raw WHERE source='tutorial' "
                    "AND deleted_at IS NULL").fetchone()["c"]
                _mc1.close()
                _d = json.loads(_perc[0]) if _perc else {}
                _st = json.loads(_stats[0]) if _stats else {}
                out["mc_status"] = {
                    "act": _d.get("act"), "hp": _d.get("hp"), "pos": _d.get("pos"),
                    "players": _d.get("players"), "mobs": _d.get("mobs"),
                    "成功率表": _st, "攻略条数": _tut,
                }
            except Exception as _e:
                out["mc_status"] = {"error": str(_e)[:120]}
    except Exception:
        pass
    # 他的内心：做的事/思考过程/各环节工作（全部从账本读）
    try:
        _inner = {"feed": [], "last_choice": None, "dungeon_svg": None}
        _c3 = _sq.connect(MEMORY_DB, timeout=2)
        _rows = _c3.execute(
            "SELECT at, op, after FROM journal ORDER BY id DESC LIMIT 60"
        ).fetchall()
        _c3.close()
        feed = []
        for _r in _rows:
            try:
                _d = json.loads(_r[2] or "{}")
            except Exception:
                _d = {}
            feed.append({"at": _r[0], "op": _r[1], "after": _d})
        _inner["feed"] = feed[:40]
        _c4 = _sq.connect(MEMORY_DB, timeout=2)
        _rc = _c4.execute("SELECT v FROM kv WHERE k='dungeon.last_choice'").fetchone()
        _inner["last_choice"] = json.loads(_rc[0]) if _rc else None
        _rs = _c4.execute("SELECT v FROM kv WHERE k='dungeon.state'").fetchone()
        _dst = json.loads(_rs[0]) if _rs else None
        _c4.close()
        if _rs:
            import sys as _sys
            if "<BRAIN_HOME>/core" not in _sys.path:
                _sys.path.insert(0, "<BRAIN_HOME>/core")
            from mk.worlds.dungeon import render_svg as _rsvg
            _inner["dungeon_svg"] = _rsvg(json.loads(_rs[0]))
        # ── 统计：自主性 / 各环节 / 学习曲线 ──
        from datetime import datetime, timedelta, timezone as _tz
        cutoff = (datetime.now(_tz.utc) - timedelta(hours=24)).isoformat(timespec="seconds")
        _c5 = _sq.connect(MEMORY_DB, timeout=2)
        _g = _c5.execute(
            "SELECT op, count(*) n, max(at) latest FROM journal "
            "WHERE at >= ? GROUP BY op", (cutoff,)).fetchall()
        _c5.close()
        mods = []
        for _r in _g:
            mods.append({"op": _r["op"] if isinstance(_r, dict) else _r[0],
                         "n": _r["n"] if isinstance(_r, dict) else _r[1],
                         "latest": _r["latest"] if isinstance(_r, dict) else _r[2]})
        out_mods = mods
        # 近 24h 他的自主行动与决算。
        # 2026-11-27：遗迹改成攒批落库后，一批动作存在一条 dungeon_steps 里
        # （$n = 这批的 act+reward 记录数），所以要把批次里的步数一并算上，
        # 否则面板会以为他今天一次都没动手。
        acts = sum(m["n"] for m in mods if m["op"] == "dungeon_act")
        rewards = sum(m["n"] for m in mods if m["op"] == "dungeon_reward")
        try:
            _c5b = _sq.connect(MEMORY_DB, timeout=2)
            _bat = _c5b.execute(
                "SELECT COALESCE(SUM(json_extract(after,'$.n')),0) n FROM journal "
                "WHERE op='dungeon_steps' AND at >= ?", (cutoff,)).fetchone()
            _c5b.close()
            _bn = int((_bat["n"] if isinstance(_bat, dict) else _bat[0]) or 0)
        except Exception:
            _bn = 0
        if _bn:
            acts += _bn // 2
            rewards += _bn - _bn // 2
        # 情绪标签（沉/平/亮，阈值与交易状态键一致）
        try:
            _a = json.loads((k_mood_raw := None) or "{}")
        except Exception:
            _a = {}
        try:
            _c6 = _sq.connect(MEMORY_DB, timeout=2)
            _rm = _c6.execute("SELECT v FROM kv WHERE k='affect.state'").fetchone()
            _c6.close()
            _a = json.loads(_rm[0]) if _rm else {}
        except Exception:
            _a = {}
        v = float(_a.get("valence") or 0.0)
        mood = "沉" if v <= -0.30 else ("亮" if v >= 0.30 else "平")
        stats = {"mood": mood, "valence": round(v, 2),
                 "acts_24h": acts, "rewards_24h": rewards,
                 "modules": out_mods}
        if _dst:
            stats.update({"tick": _dst.get("tick"), "gold": _dst.get("gold"),
                          "hp": _dst.get("hp"), "kills": _dst.get("kills"),
                          "runs": _dst.get("runs"),
                          "monster_alive": _dst.get("mhp", 0) > 0})
        _inner["stats"] = stats
        # 学习：reward 序列 + Q 值 top
        try:
            _c7 = _sq.connect(MEMORY_DB, timeout=2)
            _rr = _c7.execute(
                "SELECT op, after FROM journal WHERE op IN "
                "('dungeon_reward','dungeon_steps') ORDER BY id DESC LIMIT 30").fetchall()
            _rq = _c7.execute("SELECT v FROM kv WHERE k='dungeon.q'").fetchone()
            _c7.close()
            series = []
            for _x in _rr:
                _op = _x["op"] if isinstance(_x, dict) else _x[0]
                _af = _x["after"] if isinstance(_x, dict) else _x[1]
                try:
                    _d = json.loads(_af or "{}")
                except Exception:
                    continue
                if _op == "dungeon_steps":
                    for _s in reversed(_d.get("steps") or []):
                        if "reward" in _s:
                            series.append(float(_s.get("reward") or 0.0))
                else:
                    series.append(float(_d.get("reward") or 0.0))
            _inner["reward_series"] = list(reversed(series))[-60:]
            _q = json.loads(_rq[0]) if _rq else {}
            _inner["q_top"] = sorted(_q.items(), key=lambda x: -abs(x[1]))[:8]
            # 内心话 + 身体日志（agent_trace，2026-11-28）
            # 注意：_c7 已在上面 close()，这里必须开自己的连接——否则
            # 抛异常被吞，面板永远空白（2026-11-28 线上踩过）。
            try:
                _c8 = _sq.connect(MEMORY_DB, timeout=2)
                _at = _c8.execute(
                    "SELECT after FROM journal WHERE op='agent_trace' "
                    "ORDER BY id DESC LIMIT 20").fetchall()
                _c8.close()
                _trace = []
                for _x2 in _at:
                    _a2 = _x2["after"] if isinstance(_x2, dict) else _x2[0]
                    try:
                        _trace.append(json.loads(_a2 or "{}"))
                    except Exception:
                        continue
                _inner["trace"] = _trace
                _inner["last_thought"] = _trace[0] if _trace else None
                # P1⑥：带类型的少步思考轨迹（默认关时为空列表）
                try:
                    _c9 = _sq.connect(MEMORY_DB, timeout=2)
                    _tk = _c9.execute(
                        "SELECT after FROM journal WHERE op='think_trace' "
                        "ORDER BY id DESC LIMIT 20").fetchall()
                    _c9.close()
                    _tt = []
                    for _x3 in _tk:
                        _a3 = _x3["after"] if isinstance(_x3, dict) else _x3[0]
                        try:
                            _tt.append(json.loads(_a3 or "{}"))
                        except Exception:
                            continue
                    _inner["think_trace"] = _tt
                    _inner["last_think"] = _tt[0] if _tt else None
                except Exception:
                    _inner["think_trace"] = []
                    _inner["last_think"] = None
            except Exception:
                _inner["trace"] = []
                _inner["last_thought"] = None
                _inner["think_trace"] = []
                _inner["last_think"] = None
        except Exception:
            _inner["reward_series"] = []
            _inner["q_top"] = []
            _inner["think_trace"] = []
            _inner["last_think"] = None
        out["inner"] = _inner
        if out["world"] == "dungeon":
            out["dungeon_svg"] = out["dungeon_svg"] or _inner["dungeon_svg"]
        # 闯关世界卡片（2026-11-30）：17 副本 + 遗迹的实时画面与进度，
        # 通关自动切下一关——卡片跟副本走，不再显示 17 个独立条目
        try:
            _sw_svg, _sw_info = _stage_world_svg()
            if _sw_svg:
                out["world"] = out.get("world") or "stage_world"
                out["world_svg"] = _sw_svg
                out["stage_info"] = _sw_info
        except Exception:
            pass
    except Exception:
        pass
    return out


def _esc(x) -> str:
    import html as _html
    return _html.escape(str(x if x is not None else ""))


def _tasks_page(handler) -> str:
    """派活页：写一句要求（可带期限），剩下他自己定接不接。"""
    import sqlite3
    rows = []
    try:
        c = sqlite3.connect(MEMORY_DB, timeout=3)
        c.row_factory = sqlite3.Row
        rows = [dict(r) for r in c.execute(
            "SELECT id,at,text,detail,due_at,status,decided_at,reason FROM task "
            "ORDER BY id DESC LIMIT 40")]
        c.close()
    except Exception:
        pass
    badge = {"pending": ("待他决定", "#8a6d3b"), "accepted": ("接下了", "#1a7f37"),
             "declined": ("没接", "#b3261e"), "deferred": ("先拖着", "#6b7280")}
    items = []
    for r in rows:
        label, color = badge.get(r["status"], (r["status"], "#333"))
        items.append(
            f'<div class="t"><div class="tx">{_esc(r["text"])}</div>'
            + (f'<div style="font-size:13px;color:#444;margin-top:4px">{_esc(r["detail"])}</div>' if r.get("detail") else "")
            + f'<div class="m"><span style="color:{color};font-weight:600">{label}</span>'
            f' &nbsp;·&nbsp; #{r["id"]} &nbsp;·&nbsp; 派于 {_esc(r["at"][5:16])}'
            + (f' &nbsp;·&nbsp; 期限 {_esc(r["due_at"])}' if r.get("due_at") else "")
            + (f' &nbsp;·&nbsp; 他的理由：{_esc(r["reason"])}' if r.get("reason") else "")
            + "</div></div>")
    body = f"""<section class="box">
<div style="font-size:13px;color:#555;margin-bottom:8px">写一句要他做的事（可带期限）。他会自己判断接不接——接了就变成他自己的承诺，不接会写理由。</div>
<input id="tx" placeholder="任务标题（一句话，例：今晚复盘今天的交易）" style="width:100%;box-sizing:border-box;border:1px solid #ddd;border-radius:8px;padding:10px;font-size:14px">
<textarea id="dt" rows="3" style="width:100%;box-sizing:border-box;border:1px solid #ddd;border-radius:8px;padding:10px;font-size:13px;margin-top:8px" placeholder="补充说明（可空：要什么结果、做到什么程度）"></textarea>
<div style="margin:8px 0"><input id="due" placeholder="期限（可空，如 2026-11-28）" style="border:1px solid #ddd;border-radius:8px;padding:8px 10px;font-size:13px;width:220px">
<button id="s" style="border:0;border-radius:8px;background:#1a5fb4;color:#fff;padding:8px 16px;font-size:13px;margin-left:8px">派给他</button>
<span id="msg" style="color:#666;font-size:13px;margin-left:8px"></span></div>
<div class="list">{"".join(items) or '<div style="color:#888;font-size:13px">还没有派过任务。</div>'}</div>
</section>
<script>
document.getElementById('s').onclick = async () => {{
  const tx = document.getElementById('tx').value.trim();
  if (!tx) return;
  const m = document.getElementById('msg'); m.textContent = '已送出…';
  const r = await fetch('/api/task', {{method:'POST', headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify({{text: tx, detail: document.getElementById('dt').value.trim() || null,
                            due_at: document.getElementById('due').value.trim() || null}})}});
  const j = await r.json();
  var d0 = (j.decision || {{}}).status;
  var txt = {{accepted:'他接了', declined:'他没接：' + (((j.decision||{{}}).reason)||''),
             deferred:'他先放一放：' + (((j.decision||{{}}).reason)||''), pending:'他记下了，还没定'}};
  m.textContent = j.ok ? (txt[d0] || '已派给他') : ('失败：' + (j.error || r.status));
  if (j.ok) setTimeout(() => location.reload(), 800);
}};
</script>
<script>
async function teach(id) {{
  const el = document.getElementById('a' + id);
  const text = (el && el.value || '').trim();
  if (!text) return;
  const r = await fetch('/api/task/answer', {{method:'POST', headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify({{id: id, text: text}})}});
  const j = await r.json();
  if (j && j.status) location.reload(); else alert('失败了：' + JSON.stringify(j));
}}
</script>
<style>
.box{{background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:16px}}
.t{{border-top:1px solid #f0f1f3;padding:10px 0}} .t:first-child{{border-top:0}}
.tx{{font-size:14px;color:#111}} .m{{font-size:12px;color:#666;margin-top:4px}}
</style>"""
    return ui_shell.page("给他派活 · 电子人", "/tasks", body,
                         sub="派活是请求，不是命令——接不接由他决定，理由会留在这里")


def _game_page(handler) -> str:
    host = _game_host(handler)
    st = _game_api()
    # 画面地址可被 kv openra.vnc_url 指到任何机器（游戏跑在本机时=localhost:6080）
    vnc = ""
    try:
        import sqlite3 as _sq
        _c = _sq.connect(MEMORY_DB, timeout=2)
        _r = _c.execute("SELECT v FROM kv WHERE k='openra.vnc_url'").fetchone()
        _c.close()
        vnc = (_r[0] if _r else "").strip()
    except Exception:
        vnc = ""
    if not vnc:
        vnc = f"http://{host}:6080/vnc.html?autoconnect=1&resize=scale&reconnect=1"
    ok = st["health"] == 200
    badge = ("运行中" if ok else "未运行") + (" · " + st["container"] if st["container"] else "")
    color = "#1a7f37" if ok else "#b3261e"
    url = vnc
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>他的游戏 · 电子人</title>
<style>
 body{{margin:0;background:#12141a;color:#e6e6e6;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
 .head{{padding:14px 18px 8px}} .head a{{color:#8ab4f8;text-decoration:none}}
 .bar{{padding:0 18px 10px;color:#9aa0a6;font-size:13px}}
 .badge{{color:{color};font-weight:600}}
 .wrap{{padding:0 12px 16px}}
 iframe{{width:100%;height:calc(100vh - 96px);border:1px solid #2a2d35;border-radius:10px;background:#000}}
 .tip{{padding:0 18px 12px;color:#f0b429;font-size:13px}}
</style></head><body>
<div class="head"><a href="/">← 监督台</a></div>
<div class="bar">红色警戒 · 游戏服务 <span class="badge">{badge}</span>
 &nbsp;·&nbsp; <a href="{url}" target="_blank" rel="noopener">在新窗口打开画面</a>
 &nbsp;·&nbsp; 服务健康 <code>{st["health"]}</code></div>
{f'<div class="tip">若画面是空白且一直连不上：请在云控制台安全组放行 <b>6080</b> 端口（本页 iframe 直连该端口）。</div>' if not ok or True else ''}
<div class="wrap" style="padding-bottom:6px">
  <button id="go" style="border:0;border-radius:8px;padding:8px 14px;background:#1a5fb4;color:#fff;font-size:13px">开始一局（约 1–2 分钟）</button>
  <span id="msg" style="color:#9aa0a6;font-size:13px;margin-left:10px"></span>
</div>
<div class="wrap">{st.get("world_svg") or st.get("dungeon_svg") or f'<iframe id="fr" src="{url}" allow="fullscreen" referrerpolicy="no-referrer"></iframe>'}</div>
<script>
document.getElementById('go').onclick = async () => {{
  const m = document.getElementById('msg'); m.textContent = '正在开局…（软件渲染，1–2 分钟）';
  try {{
    const r = await fetch('/openra/reset', {{method:'POST'}});
    const j = await r.json();
    m.textContent = j.ok ? ('已开局：' + (j.detail || 'ok')) : ('开局失败：' + (j.error || r.status));
    if (j.ok) document.getElementById('fr').src = document.getElementById('fr').src;
  }} catch (e) {{ m.textContent = '开局失败：' + e; }}
}};
</script>
</body></html>"""


BOOKS_DIR = "<BRAIN_HOME>/books"


def _books_page() -> str:
    """他的书（只读）——书就放在那里，读不读由他自己定。"""
    import html as _h
    cards = []
    try:
        for fn in sorted(os.listdir(BOOKS_DIR)):
            if not fn.endswith(".md"):
                continue
            text = open(os.path.join(BOOKS_DIR, fn), encoding="utf-8").read()
            lines = text.splitlines()
            title = lines[0].lstrip("# ").strip() if lines else fn
            body = _h.escape(text)
            cards.append(
                f'<details style="margin:10px 0;border:1px solid #e5e5e5;'
                f'border-radius:10px;padding:12px 14px">'
                f'<summary style="cursor:pointer;font-weight:600">{title}'
                f'<span style="color:#888;font-weight:400;font-size:12px">'
                f' · {len(text)} 字</span></summary>'
                f'<pre style="white-space:pre-wrap;line-height:1.75;'
                f'font-family:inherit;font-size:14px;margin:10px 0 0">{body}</pre>'
                f'</details>')
    except Exception as e:
        cards.append(f"<p>书架读不到：{_h.escape(str(e))}</p>")
    return f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>他的书 · 电子人</title><style>
body{{font-family:-apple-system,sans-serif;margin:24px;color:#222;max-width:760px}}
h1{{font-size:20px}} a{{color:#1a5fb4}}
</style></head><body>{_nav("/books")}
<h1>他的书</h1>
<p style="color:#666;font-size:13px">书就放在这里。他读不读、先读哪本、什么时候读，
全凭他自己；他读过的会进他的记忆。这里是给他的书架，也是给你看的。</p>
{"".join(cards)}
</body></html>"""


CHAT_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>与他说话 · 电子人</title><style>
body{font-family:-apple-system,sans-serif;margin:0;background:#fafafa;color:#222}
.wrap{max-width:720px;margin:0 auto;display:flex;flex-direction:column;height:100vh}
.head{padding:14px 16px 8px;font-size:15px;font-weight:600}
.head a{color:#1a5fb4;font-weight:400;font-size:13px;text-decoration:none}
.box{flex:1;overflow-y:auto;padding:8px 16px}
.msg{margin:8px 0;display:flex}
.msg .b{max-width:82%;padding:8px 12px;border-radius:16px;font-size:14px;
 white-space:pre-wrap;line-height:1.6}
.me{justify-content:flex-end}.me .b{background:#1a5fb4;color:#fff}
.him .b{background:#fff;border:1px solid #e8e8e8}
.dim{color:#8a8a8a;font-style:italic}
.who{font-size:11px;color:#8a8a8a;margin:0 6px 2px}
.bar{display:flex;gap:8px;padding:10px 16px 16px;border-top:1px solid #eee;background:#fff}
input{flex:1;border:1px solid #ddd;border-radius:999px;padding:10px 14px;font-size:14px;outline:none}
button{border:0;border-radius:999px;background:#1a5fb4;color:#fff;padding:0 20px;font-size:14px}
button:disabled{opacity:.5}
</style></head><body><div class="wrap">
<div class="head"><a href="/">监督台</a> &nbsp;·&nbsp;
<a href="/trader">他的交易台</a> &nbsp;·&nbsp; <a href="/books">他的书</a>
<div style="margin-top:6px">与他说话</div>
<div style="font-weight:400;color:#888;font-size:12px;margin-top:2px">
你说的每句话他都记得。他说的每句话都走他自己的大脑。</div></div>
<div class="box" id="box"><div class="who">正在接通…</div></div>
<div class="bar"><input id="i" placeholder="对他说点什么…" autocomplete="off">
<button id="s">发送</button></div></div>
<script>
var box=document.getElementById('box'),inp=document.getElementById('i'),
    btn=document.getElementById('s'),busy=false;
function esc(t){return (t||'').replace(/</g,'&lt;')}
function bubble(who,text,dim){
  var mine=(who==='你');
  var d=document.createElement('div');d.className='msg '+(mine?'me':'him');
  d.innerHTML='<div><div class="who" style="text-align:'+(mine?'right':'left')+'">'
    +esc(who)+'</div><div class="b'+(dim?' dim':'')+'">'+esc(text)+'</div></div>';
  box.appendChild(d);box.scrollTop=box.scrollHeight;return d;
}
function render(ms){
  box.innerHTML='';
  if(!ms.length){box.innerHTML='<div class="who">直接对他说点什么。</div>';return}
  ms.forEach(function(m){bubble(m.who,m.text)});
}
function load(){
  fetch('/api/chat/history',{cache:'no-store'}).then(function(r){return r.json()})
   .then(function(d){if(Array.isArray(d))render(d)}).catch(function(){});
}
function send(){
  var t=inp.value.trim();if(!t||busy)return;
  inp.value='';busy=true;btn.disabled=true;
  bubble('你',t);
  var wait=bubble('他','他在想…',true);
  var ctl=new AbortController();
  var to=setTimeout(function(){ctl.abort()},60000);
  fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify({text:t}),signal:ctl.signal})
   .then(function(r){return r.json().then(function(d){return {ok:r.ok,d:d}})})
   .then(function(x){
     if(x.ok&&x.d&&x.d.reply){wait.remove();bubble('他',x.d.reply);}
     else{wait.querySelector('.b').textContent='没接上话：'
       +((x.d&&x.d.error)||'服务异常')+'（再点发送可重试）';
       wait.querySelector('.b').classList.remove('dim');}
   })
   .catch(function(e){
     wait.querySelector('.b').textContent=(e.name==='AbortError'
       ?'他想了太久没回（超时）':'连不上大脑服务')+'，你的话已存进他的记忆。';
   })
   .finally(function(){clearTimeout(to);busy=false;btn.disabled=false;
     inp.focus();setTimeout(load,400);});
}
btn.onclick=send;
inp.addEventListener('keydown',function(e){if(e.key==='Enter')send()});
load();setInterval(load,8000);
</script></body></html>"""


def _proxy_get(path: str) -> bytes:
    import urllib.request
    with urllib.request.urlopen("http://127.0.0.1:3002" + path, timeout=20) as r:
        return r.read()



class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        # 聊天转发（2026-11-27 修：新增 do_POST 曾把这条覆盖，页面"发不出去"）
        if self.path.startswith("/api/chat"):
            try:
                import urllib.request
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) or b"{}"
                req = urllib.request.Request(
                    "http://127.0.0.1:3002/api/chat", data=raw,
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=90) as r:
                    body = r.read()
                self._send(200, body)
            except Exception as e:
                self._send(502, json.dumps({"error": str(e)[:200]},
                                           ensure_ascii=False).encode())
            return
        if self.path.startswith("/api/task"):
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n).decode() or "{}")
                import sys as _sys
                _sys.path.insert(0, "<BRAIN_HOME>/core")
                from mk.kernel import MiniKernel
                from mk import task as _task
                kk = MiniKernel(MEMORY_DB)
                r = _task.post(kk, body.get("text") or "",
                               due_at=body.get("due_at"),
                               detail=body.get("detail"))
                if r.get("ok"):
                    r["decision"] = _task.decide(kk, r["id"])
                kk.close()
                self._send(200, json.dumps(r, ensure_ascii=False).encode())
            except Exception as e:
                self._send(502, json.dumps({"ok": False, "error": str(e)[:200]},
                                           ensure_ascii=False).encode())
            return
        if self.path.startswith("/openra/reset"):
            # 点火即走：引擎加载要几分钟（2 核软件渲染），不能让页面跟着挂。
            # 引擎日志落在容器 /tmp/engine.out，进度看 /api/game。
            def _fire():
                import urllib.request
                try:
                    req = urllib.request.Request(
                        "http://127.0.0.1:8000/reset", data=b"{}",
                        method="POST", headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=1500) as r:
                        r.read()
                except Exception:
                    pass
            import threading as _th
            _th.Thread(target=_fire, daemon=True).start()
            self._send(200, json.dumps(
                {"ok": True, "note": "开局中：引擎加载约 3–10 分钟，画面出来后本页直接就是"},
                ensure_ascii=False).encode())
            return
        self._send(404, b"{}")

    def do_GET(self):
        # 页面路由（2026-11-30 用户拍板）：/ 与 /game 渲染闯关世界页面
        # （遗迹画面+内心话+统计——隧道 3001 直接看）；其他页面路径仍
        # 302 到 4321 活动台。/api/* 原样保留。
        path0 = self.path.split("?", 1)[0]
        # 旧 UI 退役（用户拍板）：所有页面路径 302 到新 UI「活动台」；
        # status_server 只做数据 API（/api/*）。
        # 旧 UI 彻底删除（2026-11-30 用户拍板）：status_server 只做数据 API，
        # 不再提供任何页面路径（包括跳转）——UI 唯一入口 = 3001 panel 活动台。
        if not path0.startswith("/api"):
            self._send(404, b'{"error":"UI retired; use panel on :3001"}')
            return
        if path0 == "/game":
            try:
                _html = _game_page(self)
                self._send(200, _html.encode(), ctype="text/html; charset=utf-8")
            except Exception as _e:
                self._send(500, json.dumps({"error": str(_e)[:200]},
                                           ensure_ascii=False).encode())
            return
        # 2026-11-30 删除"页面一律 302 活动台"——完整监督台（main_page）
        # 与各板块页面恢复原生路由，闯关数据已并入 collect（world_svg/
        # stage_info/stage_svgs），游戏卡作为监督台的一个板块。
        if self.path.startswith("/api/inner"):
            _g = _game_api()
            self._send(200, json.dumps({"inner": _g.get("inner") or {},
                                        "world": _g.get("world"),
                                        "world_svg": _g.get("world_svg"),
                                        "stage_info": _g.get("stage_info"),
                                        "stage_svgs": _stage_svgs_all()},
                                       ensure_ascii=False).encode())
            return
        if self.path.startswith("/api/diag"):
            self._send(200, json.dumps(_diag(), ensure_ascii=False).encode())
            return
        if self.path.startswith("/api/trends"):
            trends = _rows_jsonl("<BRAIN_HOME>/metrics.jsonl", 30)
            q_summary = _q_summary("<BRAIN_HOME>/core/memory.db")
            principles = _rows(MEMORY_DB, "SELECT body, occurred_at FROM raw "
                               "WHERE source='self' AND body LIKE '%规律%' "
                               "ORDER BY id DESC LIMIT 8")
            self._send(200, json.dumps(
                {"trends": trends, "q_summary": q_summary,
                 "principles": principles}, ensure_ascii=False).encode())
            return
        if self.path.startswith("/api/trader"):
            try:
                self._send(200, json.dumps(trader_page.api_payload(),
                                           ensure_ascii=False).encode())
            except Exception as e:
                self._send(502, json.dumps({"error": str(e)[:200]},
                                           ensure_ascii=False).encode())
            return
        if self.path.startswith("/api/klines"):
            try:
                from urllib.parse import urlparse, parse_qs
                q = parse_qs(urlparse(self.path).query)
                sym = (q.get("symbol") or ["BTC-USDT-SWAP"])[0]
                bar = (q.get("bar") or ["1h"])[0]
                lim = int((q.get("limit") or ["120"])[0])
                self._send(200, json.dumps(trader_page.klines(sym, bar, lim),
                                           ensure_ascii=False).encode())
            except Exception as e:
                self._send(502, json.dumps({"error": str(e)[:200]},
                                           ensure_ascii=False).encode())
            return
        if self.path.startswith("/trader"):
            try:
                self._send(200, trader_page.page_html().encode(),
                           "text/html; charset=utf-8")
            except Exception as e:
                self._send(500, f"trader page error: {e}".encode(),
                           "text/plain; charset=utf-8")
            return
        if self.path.startswith("/tasks"):
            self._send(200, _tasks_page(self).encode(), "text/html; charset=utf-8")
            return
        if self.path.startswith("/api/task/answer"):
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n).decode() or "{}")
                import sys as _sys
                _sys.path.insert(0, "<BRAIN_HOME>/core")
                from mk.kernel import MiniKernel
                from mk import task as _task
                kk = MiniKernel(MEMORY_DB)
                r = _task.answer(kk, int(body.get("id") or 0), body.get("text") or "")
                kk.close()
                self._send(200, json.dumps(r or {"error": "no such task"},
                                           ensure_ascii=False).encode())
            except Exception as e:
                self._send(502, json.dumps({"error": str(e)[:200]},
                                           ensure_ascii=False).encode())
            return
        if self.path.startswith("/api/tasks"):
            try:
                import sqlite3
                c = sqlite3.connect(MEMORY_DB, timeout=3)
                c.row_factory = sqlite3.Row
                rows = [dict(r) for r in c.execute(
                    "SELECT id,at,text,detail,due_at,status,decided_at,reason "
                    "FROM task ORDER BY id DESC LIMIT 40")]
                c.close()
                self._send(200, json.dumps(rows, ensure_ascii=False).encode())
            except Exception as e:
                self._send(502, json.dumps({"error": str(e)[:200]},
                                           ensure_ascii=False).encode())
            return
        if self.path.startswith("/game"):
            self._send(200, _game_page(self).encode(), "text/html; charset=utf-8")
            return
        if self.path.startswith("/api/life"):
            # 生活层记分板（G4）：钱包与游戏分分开列；注意力排序只读。
            try:
                import sys as _sys_life
                _sys_life.path.insert(0, os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "core"))
                from mk.kernel import MiniKernel
                from mk import life as _life
                _k = MiniKernel(MEMORY_DB)
                try:
                    data = {"ok": True, "scoreboard": _life.scoreboard(_k),
                            "attention": _life.attention(_k),
                            "activity": (_k.kv_get("life.focus") or _k.kv_get("world.id")
                                         or _life.default_activity(_k)),
                            "wallet": round(_life.wallet(_k), 2),
                            "pace": {"game_min_wait": _life.game_min_wait(_k),
                                     "next_wait": round(_life.next_wait(_k), 2)},
                            "journal": _life.journal_stats(_k)}
                finally:
                    _k.close()
                self._send(200, json.dumps(data, ensure_ascii=False).encode())
            except Exception as e:                      # noqa: BLE001
                self._send(500, json.dumps(
                    {"ok": False, "error": f"{type(e).__name__}: {e}"[:160]},
                    ensure_ascii=False).encode())
            return
        if self.path.startswith("/api/game"):
            self._send(200, json.dumps(_game_api(), ensure_ascii=False).encode())
            return
        if self.path.startswith("/books"):
            self._send(200, site_pages.books_page().encode(), "text/html; charset=utf-8")
            return
        if self.path.startswith("/chat"):
            self._send(200, site_pages.chat_page().encode(), "text/html; charset=utf-8")
            return
        if self.path.startswith("/api/chat/history"):
            try:
                self._send(200, _proxy_get("/api/history"))
            except Exception as e:
                self._send(502, json.dumps({"error": str(e)[:150]},
                                           ensure_ascii=False).encode())
            return
        if self.path.startswith("/api/asks"):
            try:
                self._send(200, _proxy_get("/api/asks"))
            except Exception as e:
                self._send(502, json.dumps({"error": str(e)[:150]},
                                           ensure_ascii=False).encode())
            return
        data = collect()
        if self.path.startswith("/api"):
            body = json.dumps(data, ensure_ascii=False, indent=1).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
            return
        html = site_pages.main_page(data, self.headers.get("Host", ""))
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(html.encode())))
        self.end_headers()
        self.wfile.write(html.encode())

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 3001
    print(f"监督台 :{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
