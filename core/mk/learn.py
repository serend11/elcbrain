"""学习 L0：把预测误差写回**参与过这次预测**的回路。

对应三因素可塑性：预测误差（RPE）不是广播给全库，只改这一次真正用到的边和 schema。

三条规矩：
  ① 只改可重建层：idx_edge.trust / schema_node.confidence。raw 一个字节不动。
  ② 方向由 RPE 定：>0 往 1 拉（但不超过 1），<0 按 |RPE| 往下压（有地板）。
  ③ 默认关（`learn.on=0`）—— 改结构会改变系统性格，不能偷偷开。

不做什么：不改 weight（结构强度）、不做梯度/反向传播。

三因素可塑性的落地：
  · 哪条边最近活跃 → **资格迹**（pulse 抬迹、credit 读迹，TRACE_DECAY 衰减）；
  · 结果好坏       → RPE，仍由调用方给（本模块不猜结果）；
  · 调质门控       → 调用方给 RPE 前已按 DA/NE 折算（transitions.rpe / predict）。
老路径（`learn.trace=0`，默认）**不看迹**，与加迹之前逐位一致 —— 一条边参与了
但没起作用仍会被同罚；要区分"参与"与"起作用"，开 `learn.trace=1`。
"""
from __future__ import annotations

TRUST_FLOOR = 0.05
CONF_FLOOR, CONF_CAP = 0.05, 0.95

# 资格迹：某条边最近活跃 → 迹≈1；之后每步 ×0.6 衰减（6 步后 <0.05）。
# 迹把"参与过"和"起作用"分开：只有最近活跃的边拿得到大部分信用。
TRACE_DECAY = 0.6
TRACE_CAP = 1.0
TRACE_PREFIX = "learn.trace."


def _traces(k) -> dict[str, float]:
    """读出全部迹（kv 键 learn.trace.<edge_id>）。坏值跳过，不炸。"""
    out: dict[str, float] = {}
    for r in k.db.execute("SELECT k,v FROM kv WHERE k LIKE ?",
                          (TRACE_PREFIX + "%",)):
        try:
            out[str(r["k"])[len(TRACE_PREFIX):]] = float(r["v"])
        except (TypeError, ValueError):
            continue
    return out


def pulse(k, basis: dict) -> dict:
    """给"这次真正走过的边"打一个资格迹：抬到 1.0，其余迹衰减。

    对应三因素的"哪条边最近活跃"——RPE 是结果，迹是**资格**：只有刚活跃过
    的边才有资格接住这次 RPE。没有迹，一次预测里所有参与边同罚（老行为
    在小回路上没问题，边一多就变成"大家一起背锅"）。

    与 `learn.on` 无关：迹是**数据**（这次走了哪条路），不是参数更新
    （trust 才是参数）。learn.on=0 时仍要写迹，否则 learning 一开，第一条
    预测就缺少"谁最近活跃"的历史 —— 那会让迹永远从冷启动开始。
    """
    basis = basis or {}
    edges = list(dict.fromkeys(basis.get("credit_edges") or basis.get("edges") or []))
    hot = {str(e) for e in edges}
    cur = _traces(k)
    for eid in list(cur):
        if eid not in hot:
            cur[eid] = cur[eid] * TRACE_DECAY
    for eid in hot:
        cur[eid] = TRACE_CAP
    for eid, v in cur.items():
        k.kv_set(TRACE_PREFIX + eid, str(round(v, 6)))
    return {"pulsed": len(hot)}


def credit(k, basis: dict, rpe: float, lr: float = 0.15) -> dict:
    """按 RPE 调这次用过的边与 schema。默认关；关了只回报不改。

    `learn.trace=1` 时每条边的更新幅度再乘**该边的迹**（pulse 写的资格迹）：
    刚活跃的边（迹≈1）拿走几乎全部信用，很久没动的边（迹→0）几乎不动。
    没有迹的边按 1.0 算 —— 即老行为，所以没 pulse 过的调用方不受影响。
    更新后把用到的迹乘 TRACE_DECAY（用一次就衰减一次），迹 <0.01 的键清掉。
    `learn.trace` 缺省视为 "0"：逐位保留老契约。
    """
    if not basis:
        return {"skipped": "没有 basis，无从归因", "trace_used": False}
    rpe = max(-1.0, min(1.0, float(rpe)))
    if abs(rpe) < 1e-6:
        return {"skipped": "RPE=0，无事可做", "trace_used": False}
    # 2026-11-29 转正（learn.on / learn.trace 已删）：RPE 归因与迹加权无条件。
    trace_on = True
    traces = _traces(k) if trace_on else {}
    trace_used = False

    # 优先只改"撑着第一名的那条边"（step 会给出 credit_edges）；
    # 老 basis 没有这个字段才退回整批 —— 宁可少罚，不要错罚。
    edges = list(dict.fromkeys(basis.get("credit_edges") or basis.get("edges") or []))
    changed_edges, before_all = 0, []
    for eid in edges:
        row = k.db.execute("SELECT trust FROM idx_edge WHERE id=?", (eid,)).fetchone()
        if not row:
            continue
        t = float(row["trust"] if row["trust"] is not None else 1.0)
        tr = 1.0
        if trace_on:
            tr = traces.get(str(eid), 1.0)
            trace_used = trace_used or str(eid) in traces
        step = lr * tr                                # 迹门控更新幅度
        if rpe > 0:
            new = t + step * rpe * (1.0 - t)          # 往 1 拉，越接近越慢
        else:
            new = t - step * abs(rpe) * t             # 按比例压，不会翻转成负
        new = round(max(TRUST_FLOOR, min(1.0, new)), 4)
        if abs(new - t) < 1e-6:
            continue
        k.db.execute("UPDATE idx_edge SET trust=? WHERE id=?", (new, eid))
        changed_edges += 1
        before_all.append({"edge": eid, "from": round(t, 3), "to": new})

    if trace_on:
        # 用过的迹衰减一次；所有 <0.01 的迹清掉（不清理会让 kv 永远长尾巴）。
        used = {str(e) for e in edges}
        for key, v in _traces(k).items():
            nv = v * TRACE_DECAY if key in used else v
            if nv < 0.01:
                k.db.execute("DELETE FROM kv WHERE k=?", (TRACE_PREFIX + key,))
            elif key in used:
                k.kv_set(TRACE_PREFIX + key, str(round(nv, 6)))

    changed_schemas = 0
    for sid in (basis.get("schemas") or []):
        row = k.db.execute("SELECT confidence FROM schema_node WHERE id=?",
                           (sid,)).fetchone()
        if not row:
            continue
        c = float(row["confidence"] or 0.0)
        new = max(CONF_FLOOR, min(CONF_CAP, c + lr * rpe * 0.5))
        if abs(new - c) < 1e-6:
            continue
        k.db.execute("UPDATE schema_node SET confidence=?, updated_at=datetime('now') "
                     "WHERE id=?", (round(new, 3), sid))
        changed_schemas += 1

    if changed_edges or changed_schemas:
        k._journal("learn_credit", "idx_edge", None,
                   after={"rpe": round(rpe, 3), "edges": changed_edges,
                          "schemas": changed_schemas, "lr": lr})
    return {"rpe": round(rpe, 3), "edges": changed_edges,
            "schemas": changed_schemas, "detail": before_all[:5],
            "trace_used": trace_used}


def trust_of(k, edge_id: str) -> float | None:
    row = k.db.execute("SELECT trust FROM idx_edge WHERE id=?", (edge_id,)).fetchone()
    return None if not row else float(row["trust"] or 0.0)
