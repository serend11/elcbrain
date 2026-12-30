"""行为层习惯化 —— Thompson & Spencer (1966) 的三个特征，落在**输出**上。

为什么要有这一层（2026-11-25）：
上一轮验证的"习惯化"只在调质层：同一刺激连发 5 次，NE 首次 +0.072、之后
四次 +0.000。那只证明**感觉系统不惊了**，不证明**行为变了**。习惯化的定义
是"响应减弱"，不是"感受减弱"——所以必须有一条可观察的输出被改变。

三个特征（缺一个就不算习惯化，只算衰减）：
  ① 响应递减：重复同一刺激，响应幅度单调下降（有地板，不会降到零）
  ② 自发恢复：停一段时间不给刺激，响应自行回升（半衰期 30 分钟）
  ③ 去习惯化：**同一刺激**叠加新成分（世界变了），响应立刻回来

落地方式（不动核心答案，只动"说多少"）：
  习惯化的是**投入**（取几条依据、要不要补"还有 N 条"、正文截多长），
  不是**内容**。首次提问时 detail=1.0，输出与旧版逐字相同——
  这样"新人第一次问"永远得到完整回答，老问题才变短。

不写 raw，只写 kv `habit.<key>`；journal 记 `habit_touch` 便于对账。
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from .util import _dt, now, sha16

# P4（2026-11-25）：习惯化的第四特征——**反应时下降**（Logan 1988 instance
# theory：自动化 = 从"每次重算"退到"直接检索上次的答案"）。同刺激第
# CACHE_AFTER 次起走答案缓存：检索投入 0，响应逐字复现（刻板化正是自动化
# 的行为学特征），journal 记 recall_ms 前后对照。
CACHE_AFTER = 3
ANS_KEY = "habit.ans."

REPEAT = 0.60        # 每次重复：响应水平 ×0.6
FLOOR = 0.30         # 地板：不会习惯到完全不反应（否则就是"死"而不是"熟"）
HALF_MIN = 30.0      # 自发恢复半衰期（分钟）
NOVEL_BUMP = 0.60    # 去习惯化：世界变了，响应回补
_PUNCT = re.compile(r"[\s，。！？、；：\"'（）()\[\]{}·…—\-]+")


def _tokens(k, text: str) -> set[str]:
    try:
        return {t for t in k._content_tokens(text) if t}
    except Exception:
        return {t for t in _PUNCT.split(text or "") if len(t) >= 2}


def key_of(k, text: str) -> str:
    """刺激的同一性：内容词集合（顺序无关）。同一句话换个语气仍是同一刺激。"""
    toks = sorted(_tokens(k, text))
    return sha16("|".join(toks) or (text or "").strip())


def similar(k, a: str, b: str, th: float = 0.8) -> bool:
    """两句是不是"同一个问题"的近似（内容词 Jaccard ≥ th）。

    2026-11-28：轮换判据从「字符串完全相等」升级为「同一刺激」——
    同一句换个语气/语序不再当成新问题（报告 §3.2.3 B-4 的根因）。
    太短的句子（<2 个内容词）不判，避免误伤。
    """
    ta, tb = _tokens(k, a or ""), _tokens(k, b or "")
    if len(ta) >= 2 and len(tb) >= 2:
        if len(ta & tb) / len(ta | tb) >= th:
            return True
    # 内容词是字符二元组时，语序一变交集就小（「你今天」vs「今天你」）。
    # 退一步比**去重字符集**：同一句话换个语序/语气，字符集几乎相同；
    # 不同问题的字符集差异大。太短（<4 字）不判，避免误伤。
    import re as _re
    ca = {c for c in _re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", (a or "").lower())}
    cb = {c for c in _re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", (b or "").lower())}
    if len(ca) < 4 or len(cb) < 4:
        return False
    return len(ca & cb) / len(ca | cb) >= th


def _read(k, key: str) -> dict:
    raw = k.kv_get(f"habit.{key}")
    try:
        return json.loads(raw) if raw else {}
    except ValueError:
        return {}


def state(k, text: str) -> dict:
    """只读：当前响应水平（含自发恢复），不推进计数。"""
    key = key_of(k, text)
    st = _read(k, key)
    if not st:
        return {"n": 0, "level": 1.0, "detail": 1.0, "recovered": 0.0}
    at = _dt(st.get("at")) if st.get("at") else None
    age = max(0.0, (_dt(now()) - at).total_seconds() / 60.0) if at else 0.0
    lv = float(st.get("level", 1.0))
    rec = (1.0 - lv) * (1.0 - 0.5 ** (age / HALF_MIN)) if age > 0 else 0.0
    lv = min(1.0, lv + rec)
    return {"n": int(st.get("n", 0)), "level": round(lv, 4),
            "detail": round(0.30 + 0.70 * lv, 3), "recovered": round(rec, 4),
            "age_min": round(age, 1)}


def plan(detail: float) -> dict:
    """把响应水平翻译成"这次花多少力气"（离散档，避免假精度）。"""
    return {"k": 5 if detail > 0.90 else 3 if detail > 0.60 else 2,
            "basis_n": 3 if detail > 0.90 else 2 if detail > 0.60 else 1,
            "more": detail > 0.75,
            "short": 60 if detail > 0.80 else 34}


def touch(k, text: str, n_mem: int = 0, *, bump_on_new_world: bool = True) -> dict:
    """推进一次暴露，返回本次该用的响应水平。

    n_mem = 当前记忆条数。它变了就说明"世界变了"——同一问题也该重新完整回答
    （去习惯化）；这一条把"习惯"和"失忆式复用"区分开。
    """
    key = key_of(k, text)
    st = _read(k, key)
    prev = state(k, text)
    n = int(st.get("n", 0)) + 1
    lv = float(prev["level"])
    dis = False
    if st and bump_on_new_world and n_mem and int(st.get("n_mem", n_mem)) != int(n_mem):
        lv = min(1.0, lv + NOVEL_BUMP)
        dis = True
    if n > 1:
        lv = max(FLOOR, lv * REPEAT)
    else:
        lv = 1.0                       # 第一次：完整响应（老契约逐字不变）
    detail = round(0.30 + 0.70 * lv, 3)
    k.kv_set(f"habit.{key}", json.dumps(
        {"n": n, "level": round(lv, 4), "at": now(), "n_mem": int(n_mem),
         "toks": sorted(_tokens(k, text))[:8]}, ensure_ascii=False))
    out = {"n": n, "level": round(lv, 4), "detail": detail,
           "dishabituation": dis, "recovered": prev.get("recovered", 0.0),
           "key": key, **plan(detail)}
    try:
        k._journal("habit_touch", "kv", key,
                   after={"n": n, "level": out["level"], "detail": detail,
                          "dishabituation": dis})
    except Exception:
        pass
    return out


# ---------- P4：答案缓存（自动化的可审计版）----------
def cache_put(k, key: str, r: dict, n_mem: int) -> None:
    """缓存一次 recall 答案（事实类；explain/mood 这类会变的路不缓存）。"""
    if (r.get("kind") or "") != "recall":
        return
    k.kv_set(ANS_KEY + key, json.dumps(
        {"reply": r.get("reply"), "basis": r.get("basis") or [],
         "kind": r.get("kind"), "n_mem": int(n_mem), "at": now()},
        ensure_ascii=False))


def cache_get(k, key: str, n_mem: int) -> dict | None:
    """命中条件：有缓存、世界没变（记忆条数相同）、依据全部还活着。"""
    raw = k.kv_get(ANS_KEY + key)
    if not raw:
        return None
    try:
        c = json.loads(raw)
    except ValueError:
        return None
    if int(c.get("n_mem", -1)) != int(n_mem):
        return None                      # 世界变了：重新检索（去习惯化同源）
    for b in c.get("basis") or []:
        row = k.db.execute(
            "SELECT 1 FROM raw WHERE id=? AND deleted_at IS NULL",
            (b.get("id"),)).fetchone()
        if b.get("id") and not row:
            return None                  # 依据被删了：缓存失效（不答已死之据）
    return c


def cache_age_s(c: dict) -> float | None:
    """缓存条目距今多少秒；at 解析不了返回 None（= 不能证明它旧）。

    2026-11-28（R1 重复契约统一）：缓存命中不再只看"问第几次"，还要看
    "隔了多久"——自动化（Logan 1988）是**跨试次**现象；同一场对话里连问，
    人的反应是"我刚说过"。所以 voice 用本函数判会话边界。
    """
    d = _dt(str(c.get("at") or ""))
    if d is None:
        return None
    return max(0.0, (datetime.now(timezone.utc) - d).total_seconds())


def cache_clear(k) -> int:
    rows = k.db.execute("SELECT k FROM kv WHERE k LIKE ?", (ANS_KEY + "%",)).fetchall()
    for r in rows:
        k.db.execute("DELETE FROM kv WHERE k=?", (r["k"],))
    k.db.commit()
    return len(rows)


def reset(k, text: str | None = None) -> int:
    """清掉习惯化状态（测试/标定用）。text=None 清全部。"""
    if text is None:
        rows = k.db.execute("SELECT k FROM kv WHERE k LIKE 'habit.%'").fetchall()
        for r in rows:
            k.db.execute("DELETE FROM kv WHERE k=?", (r["k"],))
        k.db.commit()
        return len(rows)
    k.db.execute("DELETE FROM kv WHERE k=?", (f"habit.{key_of(k, text)}",))
    k.db.commit()
    return 1
