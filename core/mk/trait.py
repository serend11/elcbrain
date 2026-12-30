"""行为特质（trait）——"你平时是什么样的 / 在什么情况下会…"。

Bem (1972) 自我知觉：人不是"内省"出自己是谁，是**观察自己的行为**推断的。
所以这里不读自述（"我总是…"那种话太少），读 schema_node——那是他自己
行为统计出来的图式（support=出现次数）。每条都带 basis（schema:范围）。
诚实门：support < 3 不产出；一条都没有 → None。
"""
from __future__ import annotations

MIN_SUPPORT = 3
MAX_ITEMS = 3


def answer(k) -> dict | None:
    """从图式给 if-then 式的特质描述；没有够硬的证据就 None。"""
    try:
        from . import world
        wid = world.current_id(k)
    except Exception:
        wid = "legacy"
    try:
        rows = [dict(r) for r in k.db.execute(
            "SELECT scope_key, support, confidence FROM schema_node "
            "WHERE support >= ? AND (world_id = ? OR world_id = 'legacy') "
            "ORDER BY (support * confidence) DESC LIMIT ?",
            (MIN_SUPPORT, wid, MAX_ITEMS))]
    except Exception:
        return None

    items = []
    for r in rows:
        scope = (r.get("scope_key") or "").replace("、", "·").strip()
        if not scope:
            continue
        sup = int(r.get("support") or 0)
        items.append({"text": f"在「{scope}」这类事上，我倾向于重复同一套做法（{sup} 次）。",
                      "basis": [{"id": f"schema:{r['scope_key']}"}]})
    if not items:
        return None
    return {"reply": " ".join(i["text"] for i in items),
            "basis": [b for i in items for b in i["basis"]],
            "kind": "trait"}
