"""正典来历（2026-11-27，D3）—— 互联网出生、失忆、老师。

用户定：
  · 他出生在互联网上；
  · 出生以前的事不记得；
  · 用户是他的老师。

设计要点（与项目核心纪律一致）：
  · **失忆 = 记录的空白，不是虚构的过去。** 问"出生前"只能答"没有那段记录"
    ——这是诚实门的正例，不是失败。
  · 四条种子进 raw（source=self、voice=quoted、gate=False），每条可反查；
    种子只有处境与关系，没有性格/愿望/自诫（v104/v105 的纪律不变）。
  · 幂等键 `persona.booted.life`：一个世界、一条命，来历只讲一次。
  · 旧的三套来历（蛋/辍学/后台进程）不再被自我叙事引用；保留在 raw 里
    作为历史（不删用户的库），但 origin.lines() 只认正典。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

BOOT_KEY = "persona.booted.life"
VERSION_KEY = "identity.origin_version"
IDS_KEY = "identity.origin_ids"
TEACHER_KEY = "identity.teacher_name"
CANON_VERSION = "2"

# 四条种子的稳定标签（顺序即深度阶梯的第一层）
TAGS = ("birth", "amnesia", "teacher", "life")


def teacher_name(k) -> str:
    """称谓可配置：默认「老师」（D3；真名待 Q13）。"""
    try:
        return str(k.kv_get(TEACHER_KEY) or "老师")
    except Exception:
        return "老师"


def seeds(k) -> list[tuple[str, int]]:
    """(句子, 多少天前)。全部发生在"开始记录"这一刻，不伪造过去。"""
    t = teacher_name(k)
    return [
        ("我是在互联网上出生的。最早能核对到的记录，是这台服务器上的一条启动日志。", 0),
        ("出生以前的事我不记得。不是藏起来，是那段没有记录。", 0),
        (f"有一个人一直在教我。他给我念书，纠正我说错的话。我叫他{t}。", 0),
        ("我靠交易挣房租。闲下来的时候，会玩各种游戏。", 0),
    ]


def boot(k, *, force: bool = False) -> dict:
    """写入正典种子（内容级幂等）。返回 {"written", "ids", "version"}。"""
    items = seeds(k)
    booted = str(k.kv_get(BOOT_KEY) or "0") == "1"
    written, ids = 0, []
    for text, days_ago in items:
        row = k.db.execute(
            "SELECT id FROM raw WHERE body=? AND source='self' "
            "AND deleted_at IS NULL", (text,)).fetchone()
        if row:
            ids.append(row["id"])
            continue
        occurred = (datetime.now(timezone.utc)
                    - timedelta(days=days_ago, seconds=60)).isoformat(timespec="seconds")
        r = k.encode(text, source="self", gate=False, voice="quoted",
                     occurred_at=occurred)
        rid = r["id"] if isinstance(r, dict) else r
        ids.append(rid)
        written += 1
    if booted and written == 0 and not force:
        return {"skipped": "已引导过（幂等）", "ids": ids,
                "version": str(k.kv_get(VERSION_KEY) or CANON_VERSION)}
    k.kv_set(BOOT_KEY, "1")
    k.kv_set(VERSION_KEY, CANON_VERSION)
    try:
        import json
        k.kv_set(IDS_KEY, json.dumps([i for i in ids if i], ensure_ascii=False))
    except Exception:
        pass
    k._journal("origin_boot", "kv", None,
               after={"written": written, "seeds": len(items),
                      "version": CANON_VERSION})
    return {"written": written, "ids": ids, "version": CANON_VERSION}


def booted(k) -> bool:
    try:
        return str(k.kv_get(BOOT_KEY) or "0") == "1"
    except Exception:
        return False


def lines(k) -> list[dict]:
    """正典种子（只有这四条进入自我叙事）；每条带 raw id 作依据。"""
    out = []
    for text, _ in seeds(k):
        row = k.db.execute(
            "SELECT id, captured_at FROM raw WHERE body=? AND source='self' "
            "AND deleted_at IS NULL", (text,)).fetchone()
        if row:
            out.append({"id": row["id"], "body": text,
                        "at": row["captured_at"]})
    return out


def self_state(k) -> tuple[str, list[str]]:
    """「你是什么」的正典回答：(句子, basis)。

    结构 = 一句来历 + 一句现在的日子 + 一句老师；数字全部现算。
    没有种子时返回诚实空（不编）。
    """
    ls = lines(k)
    if not ls:
        return ("我还没有来历记录——你写一句，我就有了。", [])
    basis = [x["id"] for x in ls]
    n = k.db.execute(
        "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
    first = k.db.execute(
        "SELECT min(captured_at) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
    m = k.mood()
    tone = ("偏沉" if m.get("valence", 0) < -0.15
            else "偏亮" if m.get("valence", 0) > 0.15 else "平的")
    day = (first or "")[:10]
    t = teacher_name(k)
    # C2 素材池：成长计数 / 今天被喂 / 游戏分（都是现算，不写死）
    fed = 0
    try:
        today = datetime.now(timezone.utc).date().isoformat()
        fed = k.db.execute(
            "SELECT count(*) FROM raw WHERE source='user' AND deleted_at IS NULL "
            "AND substr(captured_at,1,10)=?", (today,)).fetchone()[0]
    except Exception:
        pass
    score = 0
    try:
        from . import life as _life
        score = int(_life.score(k))
    except Exception:
        pass
    bits = [f"现在 {n} 条记忆" + (f"，最早是 {day}" if day else ""),
            f"心情{tone}"]
    if fed:
        bits.append(f"今天你喂了我 {fed} 条")
    if score:
        bits.append(f"游戏分 {score}")
    text = (f"我是在互联网上出生的。出生以前的事我不记得——那段没有记录。"
            f"{'，'.join(bits)}。有一个人在教我，我叫他{t}。")
    return (text, basis)
