#!/usr/bin/env python3
"""每日成长快照（2026-11-25）—— 给"根据他的表现改大脑"提供时间序列。

cron 每天 23:59 跑一次，向 <BRAIN_HOME>/metrics.jsonl 追加一行（当天重复跳过）。
status_server 读它画趋势。观察口径（每一项都可反哺大脑改进决策）：

  记忆     raw 总数 / 自我记忆 / 交易经历 / 笔记
  认知     intents 完成/取消/活跃 —— 目标系统的产出效率
  交易     交易笔数 / 已实现盈亏累计 / 当前权益 / Q 状态数（他学会判断的情境数）
  成长     规律笔记数（grow_principles 长出来的）/ 夜班次数（巩固合同）
  健康     最近 10 拍错误数 / 行情源

用法：python3 metrics_snapshot.py [--force]
"""
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MEMORY_DB = Path("<BRAIN_HOME>/core/memory.db")
JOURNAL_DB = Path("/opt/trade-journal/journal.db")
OUT = Path("<BRAIN_HOME>/metrics.jsonl")


def _q(db, sql, args=()):
    conn = None
    try:
        conn = sqlite3.connect(str(db), timeout=5.0)
        conn.execute("PRAGMA query_only=ON")
        row = conn.execute(sql, args).fetchone()
        return row[0] if row else None
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def snapshot() -> dict:
    today = datetime.now(timezone.utc).date().isoformat()
    m = MEMORY_DB
    j = JOURNAL_DB
    d: dict = {"date": today, "ts": int(time.time())}

    # 记忆
    d["raw"] = _q(m, "SELECT count(*) FROM raw") or 0
    d["raw_self"] = _q(m, "SELECT count(*) FROM raw WHERE source='self'") or 0
    d["trade_mem"] = _q(m, "SELECT count(*) FROM raw WHERE source='self' "
                        "AND body LIKE '%平仓%'") or 0
    d["notes"] = _q(j, "SELECT count(*) FROM notes") or 0

    # 认知（目标系统产出）
    d["intent_done"] = _q(m, "SELECT count(*) FROM intent WHERE done_at IS NOT NULL") or 0
    d["intent_cancel"] = _q(m, "SELECT count(*) FROM intent WHERE cancelled_at IS NOT NULL") or 0
    d["intent_active"] = _q(m, "SELECT count(*) FROM intent WHERE done_at IS NULL "
                        "AND cancelled_at IS NULL") or 0

    # 交易
    acct_row = _q(m, "SELECT v FROM kv WHERE k='trading.account'") if \
        _q(m, "SELECT count(*) FROM kv WHERE k='trading.account'") else None
    try:
        acct = json.loads(acct_row) if acct_row else {}
    except Exception:
        acct = {}
    d["trade_n"] = acct.get("trade_n", 0)
    d["realized_cum"] = round(float(acct.get("realized_cum", 0.0)), 2)
    d["equity"] = round(float(acct.get("equity", 0.0)), 2)
    q_raw = _q(m, "SELECT v FROM kv WHERE k='trading.q'")
    try:
        qq = json.loads(q_raw) if q_raw else {}
    except Exception:
        qq = {}
    d["q_states"] = len({k.split("->")[0] for k in qq})
    d["q_entries"] = len(qq)
    # 他"最有把握"的三个判断（|Q| 最大的）——学习内容的透视
    top = sorted(qq.items(), key=lambda kv: -abs(kv[1]))[:3]
    d["q_top"] = [{"state_action": k, "value": v} for k, v in top]

    # 成长
    d["principles"] = int(_q(m, "SELECT count(*) FROM kv WHERE k LIKE "
                             "'trading.grown.%'") or 0)
    d["night_shifts"] = int(_q(m, "SELECT count(*) FROM kv WHERE k LIKE "
                               "'resident.night.%'") or 0)
    d["diary"] = _q(m, "SELECT count(*) FROM journal WHERE op LIKE '%diary%'") or 0

    # 健康（最近 10 拍错误）
    beats = _q(m, "SELECT count(*) FROM (SELECT after FROM journal WHERE "
               "op='resident_beat' ORDER BY id DESC LIMIT 10) WHERE after "
               "LIKE '%error%'")
    d["beat_errors_10"] = beats or 0
    return d


def main() -> None:
    force = "--force" in sys.argv
    d = snapshot()
    if OUT.exists() and not force:
        for line in OUT.read_text().splitlines():
            try:
                if json.loads(line).get("date") == d["date"]:
                    # 当天已有：覆盖（同日重跑以最新为准）
                    lines = [json.loads(l) for l in OUT.read_text().splitlines()]
                    lines = [x for x in lines if x.get("date") != d["date"]]
                    lines.append(d)
                    OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False)
                                             for x in lines) + "\n")
                    print("replaced today:", json.dumps(d, ensure_ascii=False)[:200])
                    return
            except Exception:
                continue
    with OUT.open("a") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("appended:", json.dumps(d, ensure_ascii=False)[:200])


if __name__ == "__main__":
    main()
