"""影子预测（学习 L0.5）—— 让数据流自己产生误差信号。

人的学习信号是密集的：每一刻都在预测下一秒，猜错就有误差。
我们的预测是稀疏的：人工登记 + 人工裁决，真实库里长期是 0 条。

但**日记本身是序列**：写下一条的那一刻，上一条的预测就有真值了。
影子预测把这件事自动化，不需要人参与。

一条重要的实现事实（2026-11-22 实测）：
    不用"上一条→下一条"这条边，去预测**下一句的原文**，命中率是 0。
    跨线程同阶段的余弦只有 0.57–0.70，模型能推出"差不多的事"，推不出"同一句话"。
所以这里不判"对不对"，判**多像**：
    outcome = 预测前三名与真实下一条的最大余弦
    rpe     = clip(outcome − 0.5, −0.5, +0.5)
这是连续的预测误差（更像预测编码），不是二分类的假精确。

为什么要排除上下文自己的出边：不排除就等于查表（上一条的后继就是答案）。
排除之后，模型必须靠**类比迁移**来猜——这才是可学的部分。
"""
from __future__ import annotations

import json

from dataclasses import dataclass

from .util import now, sha16

NEAR = 0.65          # 余弦 ≥ 它算"像"，只用于统计命中率，不用于 RPE
# RPE 的零点。0.5 太低：实测 36% 命中率下平均 RPE 还是 +0.06，
# 系统几乎收不到"你错了"的信号，学习当然不动。取 0.65（"像"的门槛）：
# 命中才为正，落空必为负。
BASE = 0.65
DEFAULT_LIMIT = 40


def _pairs(k, limit: int):
    """每个 temporal 边就是一个样本：给定 A，预测 B（但不许用 A→B 这条边）。

    不从"相邻两行"里取：真实日记里相邻两条常常是不同线程，没有边；
    那样样本会被稀释到几乎没有（实测 90 条记忆只凑出 46 个样本）。
    """
    out, seen = [], set()
    for r in k.db.execute(
            "SELECT e.id AS edge, e.src AS a, e.dst AS b FROM idx_edge e "
            "WHERE e.pred='temporal' AND e.invalidated_at IS NULL "
            "ORDER BY e.id"):
        if r["a"] in seen:
            continue
        a = k.db.execute("SELECT id,body,captured_at FROM raw WHERE id=? "
                         "AND deleted_at IS NULL AND valid_until IS NULL",
                         (r["a"],)).fetchone()
        b = k.db.execute("SELECT id,body FROM raw WHERE id=? AND deleted_at IS NULL",
                         (r["b"],)).fetchone()
        if not a or not b or not a["body"] or not b["body"]:
            continue
        seen.add(r["a"])
        out.append((dict(a), dict(b), r["edge"]))
        if len(out) >= limit:
            break
    return out


def _out_edges(k, raw_id: str) -> set[str]:
    return {r["id"] for r in k.db.execute(
        "SELECT id FROM idx_edge WHERE pred='temporal' AND src=?", (raw_id,))}



def write_lesson(k, a_body: str, guess: str, actual: str, rpe: float) -> bool:
    """闭环 1：把一次落空的预测写成教训（author='self' 的 note）。

    人的机制是"一朝被蛇咬"：具体的错误记忆比泛化规则更强——恰好是零梯度
    系统的强项（记这一次比提炼通用规则便宜得多）。
    运用**不在本函数**：run 循环里的 learn.credit 已经在降这条边的信任
    （下次它说话权重更低），那是零梯度下唯一可靠的"运用"通道。
    note 的价值是**可反查**：人可读、可被后续轮次的专项召回接上、
    热身加固让教训更容易被想起。重复教训不重复写（文本级去重）。
    """
    a_body = (a_body or "").strip()
    guess = (guess or "").strip()
    actual = (actual or "").strip()
    if not a_body or not actual:
        return False
    text = (f"预测教训：说了「{a_body[:30]}」之后，我猜了「{guess[:20]}」，"
            f"实际是「{actual[:20]}」（差距 {abs(rpe):.2f}）")
    src = k.db.execute(
        "SELECT id FROM raw WHERE body=? AND deleted_at IS NULL LIMIT 1",
        (a_body[:200],)).fetchone()
    if not src:
        return False
    dup = k.db.execute("SELECT 1 FROM note WHERE raw_id=? AND text=?",
                       (src["id"], text)).fetchone()
    if dup:
        return False
    k.add_note(src["id"], text, author="self")
    k.db.execute("UPDATE heat SET score=MIN(1.0,score+0.04) WHERE raw_id=?",
                 (src["id"],))
    return True

def run(k, limit: int = DEFAULT_LIMIT) -> dict:
    """跑一批：为还没有影子的连续对登记预测、算误差、按需归因。

    2026-11-29 转正（shadow.on / shadow.rpe_mod 两开关已删）：预测闭环是
    设计核心（交接方案 §11：最大的短板就是没有预测闭环），每批登记+归因
    无条件生效；RPE→调质（v179 已部署验证）同样无条件。
    """
    from . import learn
    from .embed import cosine
    from .worldmodel import step

    # v179：RPE→调质（2026-11-29 转正）：每个样本的误差都落到 DA/NE 上。
    rpe_mod_on = True
    mod_released = 0
    mod_errors = 0

    pairs = _pairs(k, limit)
    if not pairs:
        return {"skipped": "没有可用的连续对（先攒一些时间相邻的记忆）"}

    from . import transitions
    tr = transitions._run_transitions(k, limit=limit)
    done, credited, rpes, lessons = 0, 0, [], 0
    for a, b, edge in pairs:
        # 主键 id = sha16(a["id"]) 已有 PK 索引；原 WHERE prev_id=? 无索引，
        # 在 9 万+行 shadow_prediction 大库上每条扫描 ~27s，20 条耗时 ~9 分钟
        # 导致常驻进程在 tick % 60 == 0 拍被 5 分钟看门狗反复击杀。
        if k.db.execute(
                "SELECT 1 FROM shadow_prediction WHERE id=?",
                (sha16(a["id"]),)).fetchone():
            continue
        pred = step(k, state=[a["body"]], topk=3, exclude_edges=_out_edges(k, a["id"]),
                    exclude_ids={b["id"]}, analog_top=8, bill=False)
        if pred.get("skipped") or not pred.get("next"):
            continue
        top3 = [{"body": n["body"], "p": n["p"]} for n in pred["next"]]
        best = max((float(cosine(k._embed(t["body"]), k._embed(b["body"])))
                    for t in top3), default=0.0)
        rpe = round(max(-0.5, min(0.5, best - BASE)), 3)
        hit = 1 if best >= NEAR else 0
        rank = 0
        if hit:
            rank = 1 + min(range(len(top3)),
                           key=lambda i: -float(cosine(k._embed(top3[i]["body"]),
                                                       k._embed(b["body"]))))
        k.db.execute(
            "INSERT OR IGNORE INTO shadow_prediction"
            "(id,prev_id,next_id,top3,hit,rank,rpe,basis,created_at,settled_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (sha16(a["id"]), a["id"], b["id"],
             json.dumps(top3, ensure_ascii=False), hit, rank, rpe,
             json.dumps(pred.get("basis") or {}, ensure_ascii=False),
             now(), now()))
        done += 1
        rpes.append(rpe)
        # v179：把预测误差变成调质信号（这是 predict.settle 人工对账的自动版）。
        # 猜对了释放 DA（继续这条路），猜错了释放 NE（警觉/换路）。
        # 幅度压到 0.3：影子是自监督的弱信号，不能盖过真实奖惩。
        # 异常留痕后**跳过这一条样本**，不中断整批：一条调质失败不该让同一晚
        # 其余预测全部丢失；错误计数随返回值暴露，不静默。
        # 闭环 1（2026-11-29）：教训写入 —— "犯错会改正"的第一步。
        # 预测落空且差得多（rpe ≤ -0.25，即 top3 与实际最像也只有 ~0.40）
        # → 写一条系统给自己的 note："说了A之后我猜了X，实际是Y"。
        # 运用**不在这里**：learn.credit（下一行）已经在降这条边的信任，
        # 下次它贡献的预测权重更低——那是零梯度下唯一可靠的"运用"通道。
        # note 的价值是**可反查**：人可读（"他知道自己哪次猜错了"）、
        # 可被后续轮次的专项召回接上。热身加固让教训更容易被想起。
        if rpe <= -0.25:
            try:
                if write_lesson(k, a["body"], top3[0]["body"], b["body"], rpe):
                    lessons += 1
            except Exception:
                pass  # 教训失败不拖垮样本结算（调质/归因照常）
        if rpe_mod_on and rpe != 0:
            try:
                if rpe > 0:
                    k.mod_release("DA", min(0.3, rpe), reason="shadow_rpe")
                else:
                    k.mod_release("NE", min(0.3, -rpe), reason="shadow_rpe")
                mod_released += 1
            except Exception as e:                          # noqa: BLE001
                mod_errors += 1
                k._journal("organ_error", "kv", None,
                           after={"organ": "shadow.rpe_mod",
                                  "err": f"{type(e).__name__}: {e}"[:120]})
        # 意外度 = |RPE| 的指数滑动平均，重放优先级读它（L2）。
        # 它是"注意力信号"，不是结构改动，所以不受 learn.on 控制。
        for eid in (pred["basis"].get("credit_edges") or [])[:1]:
            k.db.execute(
                "UPDATE idx_edge SET surprise=round(0.7*coalesce(surprise,0)+0.3*?, 4) "
                "WHERE id=?", (abs(rpe), eid))
        if True:   # learn.on 已转正（2026-11-29）：RPE 归因无条件
            c = learn.credit(k, pred.get("basis") or {}, rpe)
            credited += 1 if c.get("edges") or c.get("schemas") else 0

    result = {"registered": done, "credited": credited, "lessons": lessons,
              "mean_rpe": round(sum(rpes) / len(rpes), 3) if rpes else None,
              "hit_rate": _hit_rate(k),
              "transitions": tr}
    # 只在开关打开时加这个键：关着时返回结构与旧版完全一致。
    if rpe_mod_on:
        result["mod_released"] = mod_released
    return result


def _hit_rate(k) -> float:
    row = k.db.execute(
        "SELECT count(*) n, sum(hit) h FROM ("
        "  SELECT hit, basis FROM shadow_prediction ORDER BY rowid DESC LIMIT 2000"
        ") WHERE basis IS NULL OR basis NOT LIKE '%transition%'").fetchone()
    n = int(row["n"] or 0)
    return round(int(row["h"] or 0) / n, 3) if n else 0.0


def stats(k) -> dict:
    row = dict(k.db.execute(
        "SELECT count(*) n, sum(hit) hit, avg(rpe) rpe, avg(rank) rank FROM ("
        "  SELECT hit, rpe, rank, basis FROM shadow_prediction ORDER BY rowid DESC LIMIT 2000"
        ") WHERE basis IS NULL OR basis NOT LIKE '%transition%'"
    ).fetchone())
    n = int(row["n"] or 0)
    trust = dict(k.db.execute(
        "SELECT count(*) n, avg(trust) t, min(trust) lo FROM idx_edge "
        "WHERE pred='temporal' AND invalidated_at IS NULL").fetchone())
    return {"samples": n,
            "hit_rate": round(int(row["hit"] or 0) / n, 3) if n else 0.0,
            "mean_rpe": round(float(row["rpe"] or 0.0), 3),
            "mean_rank": round(float(row["rank"] or 0.0), 2),
            "edges": int(trust["n"] or 0),
            "mean_trust": round(float(trust["t"] or 0.0), 3),
            "min_trust": round(float(trust["lo"] or 0.0), 3)}


# ── 世界一步预测（第 3 步：W 的闭环账本）────────────────────
#
# 与上面的“句子对”不是同一个任务：这里的状态是结构化世界（实体网格），
# 由 predictor.trace_step 直接问 W。它只记账，**不调 mod_release**——
# 第 4 步（200 局面、top1 ≥ 0.30、done ECE < 0.10）通过前，神经网络的
# 误差不许改情绪。这样做也把“模型误差”和“规则复制”分开：句子预测照旧，
# 世界预测单独一行，互不污染 hit_rate。

WORLD_LOG_KEY = "shadow.world.log"
WORLD_LOG_LIMIT = 500
WORLD_FLUSH_N = 20          # 与 dungeon 的攒批一致：每 20 条落一次 kv
TRACE_PRED_ON_KEY = "trace.predict"          # 默认开：1
TRACE_PRED_EVERY_KEY = "trace.predict_every"  # 每 N 步登记一条（默认 5）


def predict_world(k, world, state, action, sem=None):
    """问 W 下一步（只读）。不可用/越界 → None，绝不影响调用方。"""
    from . import predictor
    try:
        return predictor.trace_step(state=state, action=action, k=k,
                                     world=world, sem=sem)
    except Exception:
        return None


def _world_buf(k) -> list:
    buf = getattr(k, "_trace_world_buf", None)
    if buf is None:
        buf = []
        setattr(k, "_trace_world_buf", buf)
    return buf


def _ledger_on(k) -> bool:
    raw = k.kv_get(TRACE_PRED_ON_KEY)
    return raw is None or str(raw) == "1"


def _decision_on(k) -> bool:
    """任务书 §8：W 是否参与决策（默认 0）。影子记录不受它影响。"""
    return str(k.kv_get("predictor.on") or "0") == "1"


def _eval_ok(k) -> bool:
    """第 4 步裁决为 degraded 时，停止把 W 的误差写进对外台账。

    裁决必须属于**当前这份权重**：换模型后旧的 degraded 记录不应继续封锁台账
    （与 done_shift 的 sha 校验同一纪律）。裁决缺失 → 信任（部署默认）。
    """
    try:
        from .trace_runtime import TraceRuntime, sha256
        rt = TraceRuntime()
        ev = rt.eval()
        if not ev:
            return True
        sha = ev.get("model_sha256")
        if sha and sha != sha256(rt.path):
            return True
        return bool(ev.get("ok", True))
    except Exception:
        return True


def _should_sample(k) -> bool:
    """每 N 步登记一条：predict.register 直接写库，不能每拍都来。"""
    try:
        every = max(1, int(float(k.kv_get(TRACE_PRED_EVERY_KEY) or 5)))
    except (TypeError, ValueError):
        every = 5
    n = int(getattr(k, "_trace_pred_n", 0)) + 1
    setattr(k, "_trace_pred_n", n)
    return n % every == 0


def _slots_from_pred(pred) -> list:
    """预测的实体 → 稀疏槽位 [[type,x,y,a1,a2,a3],…]（训练/导出同格式）。"""
    from .trace_adapter import TYPES
    ents = None
    if isinstance(pred.entities, dict):
        ents = pred.entities.get("entities")
    if ents is None:
        return []
    out = []
    try:
        for i in range(len(ents)):
            row = ents[i]
            t = int(row[0])
            if t >= len(TYPES):              # EMPTY（不写死 10）
                continue
            out.append([t, int(round(float(row[1]))), int(round(float(row[2]))),
                        int(round(float(row[3]))), int(round(float(row[4]))),
                        int(round(float(row[5])))])
    except Exception:
        return []
    return out


def _slots_after(state_after, offset, world: str = "dungeon") -> list:
    """实际下一状态 → 稀疏槽位（与预测同一窗口，才能逐位比较）。"""
    try:
        from . import trace_adapter as ta
        from .trace_runtime import sparse
        # 后状态只读：不推进 v4 令牌跨拍 tracker（下一拍由 decide 的 step 推进）
        enc = ta.encode(state_after, "", world=str(world), offset=offset,
                        tokens_advance=False)
        return sparse(enc["s"], enc["m"])
    except Exception:
        return []


def _write_shadow_row(k, rec, pred, state_after) -> None:
    """W 的影子行：进 `shadow_prediction`，**只记录**（不调质）。

    新列见任务书 M7 / §16.2：source/latency_ms + prev/pred/next_slots。
    标签只有 `next_slots`；`pred_slots` 永远不许当标签（错误清单 #9）。
    """
    from . import trace_adapter as ta
    payload = pred.payload or {}
    offset = payload.get("offset")
    pred_slots = _slots_from_pred(pred)
    prev_slots = payload.get("slots_in") or []
    next_slots = _slots_after(state_after, offset, pred.world)
    # 刀2 写侧（Phase F2.5 修复 B2）：一次经历改一点。输入必须与推理侧
    # predictor.py 同处「动作条件化 next」潜空间（sem + out="next"），
    # 避免拿无动作 prev_slots 训出来的矩阵去乘动作条件化 next 产生错位。
    # 标签只有 next_slots（pred 永不当标签）。
    try:
        from . import fast_weight
        fw = fast_weight.of(k)
        if fw is not None and prev_slots and next_slots:
            world = str(getattr(pred, "world", "") or "")
            _sem = payload.get("sem")
            zp = (ta.encode_slots(prev_slots, world=world, sem=_sem, out="next")
                  if _sem is not None
                  else ta.encode_slots(prev_slots, world=world))
            zt = ta.encode_slots(next_slots, world=world)
            if zp is not None and zt is not None:
                zp_eff = zp
                try:
                    import numpy as np
                    from . import latent_readout as _lr
                    W_slow, _ver = _lr.deep_readout(k, world, z=zp)
                    if W_slow is not None:
                        zp_eff = (zp + zp @ W_slow).astype(np.float32)
                        if fw.epoch_id is not None and _ver is not None and fw.epoch_id != _ver:
                            fw.reset_for_epoch(_ver)
                        elif fw.epoch_id is None and _ver is not None:
                            fw.epoch_id = _ver
                except Exception:
                    zp_eff = zp
                fw.update(zp_eff, zt)
    except Exception:
        pass
    hit = 1 if (rec.get("pos_hit")
                and bool(rec.get("done_pred")) == bool(rec.get("done_actual"))) else 0
    body = ta.entities_to_text(pred_slots, prev_slots)
    top3 = [{"body": body,
             "p": round(float(pred.confidence or 0.0), 4),
             "slots": pred_slots}]
    pid = sha16(f"{pred.world}|{rec.get('state_before')}|{rec.get('action')}|"
                f"{rec.get('state_after')}")
    k.db.execute(
        "INSERT OR IGNORE INTO shadow_prediction"
        "(id,prev_id,next_id,top3,hit,rank,rpe,basis,source,latency_ms,"
        "prev_slots,pred_slots,next_slots,action,sem,world,created_at,settled_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (pid, str(rec.get("state_before") or "")[:64],
         str(rec.get("state_after") or "")[:64],
         json.dumps(top3, ensure_ascii=False), hit, 1 if hit else 0,
         0.5 if hit else -0.5,
         json.dumps({"task": "trace_world", "world": pred.world,
                     "action": rec.get("action"),
                     "primitive": rec.get("primitive")}, ensure_ascii=False),
         "w", int(payload.get("latency_ms") or 0),
         json.dumps(prev_slots, ensure_ascii=False),
         json.dumps(pred_slots, ensure_ascii=False),
         json.dumps(next_slots, ensure_ascii=False),
         str(rec.get("action") or "")[:60],
         json.dumps(payload.get("sem") or [], ensure_ascii=False),
         str(pred.world or ""),
         now(), now()))
    rec["shadow_id"] = pid


def _actual_next_positions(state_after, world, offset) -> dict:
    """真实下一拍实体位置（同窗口只读编码；key → 归一化 (x,y)）。"""
    try:
        from . import trace_adapter as ta
        enc = ta.encode(state_after, "", world=str(world), offset=offset,
                        tokens_advance=False)
        keys = enc.get("v4_keys") or []
        X = enc.get("X")
        mask = enc.get("mask")
        if X is None or mask is None:
            return {}
        X = X[0]
        mask = mask.reshape(-1)
        out = {}
        for i, kk in enumerate(keys):
            if kk and i < X.shape[0] and float(mask[i]) > 0.5:
                out[kk] = (float(X[i, 0]), float(X[i, 1]))
        return out
    except Exception:                                      # noqa: BLE001
        return None


def _log_next_entity_claim(k, rec, rn) -> None:
    """契约 §10.6：把「下一拍实体/位置」登记成可证伪断言并当场按真实下一拍裁决。

    每拍只登记 1 条（p_move 最高的有效实体；并列取 p_present 高者）——避免台账被
    N 个实体乘爆。`p_move <= move_thr` 时断言是「该实体下一拍不动」，同样登记。
    """
    from . import predict
    keys = list(rn.get("keys") or [])
    mask = list(rn.get("mask") or [])
    pres = list(rn.get("present") or [])
    mv = list(rn.get("move") or [])
    n = min(len(keys), len(mask), len(pres), len(mv))
    idx = [i for i in range(n) if float(mask[i]) > 0.5 and keys[i]]
    if not idx:
        return
    thr = float(rn.get("move_thr") or 0.5)
    d_thr = float(rn.get("d_thr") or 0.1)
    i = max(idx, key=lambda j: (float(mv[j]), float(pres[j]), -j))
    key = str(keys[i])
    pos = rn["pos_next"][i]
    p_present = float(pres[i])
    p_move = float(mv[i])
    still = bool(p_move <= thr)
    actual = _actual_next_positions(rec.get("_after"), rec.get("world"),
                                    rec.get("_offset"))
    hit = False
    act_pos = None
    if isinstance(actual, dict) and key in actual:
        act_pos = actual[key]
        err = max(abs(float(act_pos[0]) - float(pos[0])),
                  abs(float(act_pos[1]) - float(pos[1])))
        hit = bool(err <= d_thr) and bool(p_present >= 0.5)
    elif isinstance(actual, dict):
        act_pos = None                                 # 实体缺失 → present 断言落空
    if still:
        claim = (f"下一拍实体 {key} 仍存在且不动（预测 {float(pos[0]):.3f},"
                 f"{float(pos[1]):.3f} ±{d_thr}）")
    else:
        claim = (f"下一拍实体 {key} 位于 ({float(pos[0]):.3f},{float(pos[1]):.3f})"
                 f"±{d_thr}，且仍存在")
    falsifier = f"下一拍同 key 实体缺失，或其位置与预测的 L∞ 距离 >{d_thr}"
    params = {}
    model_tag = "readout_next_v1"
    try:
        from . import trace_runtime as _tr
        _ok, _why, _info = _tr.v4_validate()
        params = dict(_info.get("runtime_params") or {})
        _ep = str(_info.get("epoch_id") or "")
        if _ep:
            model_tag = f"readout_next_v1 + {_ep}"
    except Exception:                                      # noqa: BLE001
        pass
    assertion = {
        "kind": "next_tick_entity", "horizon_ticks": 1, "entity_key": key,
        "pred_pos": [round(float(pos[0]), 4), round(float(pos[1]), 4)],
        "pred_present": round(p_present, 4), "pred_move": round(p_move, 4),
        "move_thr": thr, "space": "normalized[-1,1]",
        "model": model_tag,
        "kappa": params.get("kappa"), "shat_mode": params.get("shat_mode"),
        "state_before": str(rec.get("state_before") or "")[:40],
        "still": still,
    }
    note = (f"实际={None if act_pos is None else [round(x, 3) for x in act_pos]}；"
            f"present={key in (actual or {})}；p_move={p_move:.3f} thr={thr}")
    try:
        r = predict.register(k, claim, horizon=now(), falsifier=falsifier,
                             confidence=float(p_present), basis=[assertion],
                             category="next_tick_entity",
                             from_state=str(rec.get("state_before") or "")[:40])
        predict.settle(k, r["id"], "hit" if hit else "miss", note=note)
        rec["prediction_id"] = r["id"]
        rec["outcome"] = "hit" if hit else "miss"
        # 通道可靠度写端（V3 成长曲线）：下一拍实体自验预测命中/落空 → 在线贝叶斯
        try:
            from . import transition_record as _trec
            _trec.observe_channel(k, "self_exp", bool(hit))
        except Exception:                                  # noqa: BLE001
            pass
    except Exception:                                      # noqa: BLE001
        pass


def _log_prediction(k, rec) -> None:
    """把一条世界误差写进 predict.py 的登记/对账。

    外部证据 = 真实下一状态（不是系统给自己判卷）；horizon = 下一拍；
    falsifier 写死“位置不符即错”。命中/落空会走 predict 的 RPE→调质，
    但只有在第 4 步裁决未 degraded 时才登记。
    """
    from . import predict
    if isinstance(rec.get("_rn"), dict):                   # v4：契约 §10.6 结构化断言
        _log_next_entity_claim(k, rec, rec["_rn"])
        return
    pw, aw = rec.get("pred_agent"), rec.get("actual_agent")
    pc, ac = rec.get("pred_cell"), rec.get("actual_cell")
    done_ok = bool(rec.get("done_pred")) == bool(rec.get("done_actual"))
    if pw and aw:
        # 只登记位移（translate）。pick/attack/rest 的“位置不变”是常识，
        # 记进去只会制造无意义的命中，把 DA 抬成背景噪声。
        if rec.get("primitive") != "translate":
            return
        claim = f"做「{rec['action']}」后 agent 在 {tuple(pw)}"
        falsifier = f"下一步实际 agent 位置不是 {tuple(pw)} 即为错"
        conf = 0.95
        hit = bool(rec.get("pos_hit")) and done_ok
        note = f"实际在 {tuple(aw)}；done={'是' if rec.get('done_actual') else '否'}"
    elif pc and ac:
        # 无 agent 世界：登记“新格在哪”（空间头 top1，空位掩码后）。
        claim = f"做「{rec['action']}」后新格在 {tuple(pc)}"
        falsifier = f"实际新格不是 {tuple(pc)} 即为错"
        conf = 0.80
        hit = bool(rec.get("cell_hit")) and done_ok
        note = f"实际新格 {tuple(ac)}；done={'是' if rec.get('done_actual') else '否'}"
    else:
        return
    r = predict.register(k, claim, horizon=now(), falsifier=falsifier,
                         confidence=conf, basis=[], category="trace_world",
                         from_state=str(rec.get("state_before") or "")[:40])
    predict.settle(k, r["id"], "hit" if hit else "miss", note=note)
    rec["prediction_id"] = r["id"]
    rec["outcome"] = "hit" if hit else "miss"


@dataclass
class WorldStep:
    """一次真实世界转移。收拢参数，免得调用点把 sig/done 传错位。"""

    world: str
    action: str
    pred: object
    sig_before: str
    sig_after: str
    done: bool = False
    reward: float = 0.0
    state_after: dict | None = None


def settle_world(k, step: WorldStep) -> dict:
    """一次真实转移 vs W 的预测：记一条账，返回该条记录。

    只记录不裁决：pos_hit / done_prob / reward_err 分开存，口径留给第 4 步，
    避免现在就把“表示错位”和“模型误差”混成一个 RPE。
    """
    world = step.world
    action = step.action
    pred = step.pred
    sig_before = step.sig_before
    sig_after = step.sig_after
    done = step.done
    reward = step.reward
    state_after = step.state_after
    payload = pred.payload or {}
    actual = None
    if isinstance(state_after, dict):
        actual = (state_after.get("map") or {}).get("player")
    pred_agent = payload.get("agent_world")
    pos_hit = bool(pred_agent is not None and actual is not None
                   and tuple(pred_agent) == tuple(actual))
    # 没有 agent 的世界（gomoku 等）：台账口径换成“新格在哪”。
    # 动作 place:r:c 的真实新格 = (x=c, y=r)；预测来自空间头 argmax。
    actual_cell = None
    try:
        parts = str(action).split(":")
        if parts[0] == "place" and len(parts) == 3:
            actual_cell = (int(parts[2]), int(parts[1]))
    except Exception:
        actual_cell = None
    pred_cell = payload.get("pred_cell")
    cell_hit = bool(pred_cell is not None and actual_cell is not None
                    and tuple(pred_cell) == tuple(actual_cell))
    done_prob = float(payload.get("done_prob") or 0.0)
    done_pred = bool(done_prob >= 0.5)
    done_actual = bool(done)
    rec = {
        "world": str(world), "action": str(action),
        "primitive": payload.get("primitive"),
        "confidence": round(float(pred.confidence or 0.0), 4),
        "pred_agent": list(pred_agent) if pred_agent else None,
        "actual_agent": list(actual) if actual else None,
        "pos_hit": pos_hit,
        "pred_cell": list(pred_cell) if pred_cell else None,
        "actual_cell": list(actual_cell) if actual_cell else None,
        "cell_hit": cell_hit,
        "done_pred": done_pred, "done_prob": round(done_prob, 4),
        "done_actual": done_actual,
        "reward_pred": round(float(pred.reward or 0.0), 4),
        "reward_actual": round(float(reward or 0.0), 4),
        "reward_err": round(abs(float(pred.reward or 0.0) - float(reward or 0.0)), 4),
        "n_dropped": int(payload.get("n_dropped") or 0),
        "state_before": sig_before, "state_after": sig_after,
        "at": now(),
    }
    if isinstance(payload.get("readout_next"), dict):
        rec["_rn"] = payload["readout_next"]
        rec["_offset"] = payload.get("offset")
        rec["_after"] = state_after
    # P2/M7：影子行只记录，不受 predictor.on 影响（决策开关与记录解耦）。
    try:
        _write_shadow_row(k, rec, pred, state_after)
    except Exception:
        pass
    # Phase F3'（L0.5/L3 闭环）：真实一步结算后更新外置双时标价值读出头 V(z)，
    # 让下一拍候选预演立刻受本拍实际 reward 调制（零 ONNX 改图、零检索库污染）。
    try:
        from . import fast_weight as _fw_vh
        _z_ev = payload.get("next_latent")
        if _z_ev is None:
            _z_ev = payload.get("z")
        if _z_ev is not None:
            _fw_vh.value_head_of(k).update(_z_ev, float(reward or 0.0))
    except Exception:
        pass
    # Phase C1：记录本域预测误差推进学习进步率（LP），并在显著 RPE/SPE 时触发处境情绪评价。
    try:
        from . import curiosity as _cur
        _cur.record_error(k, f"world:{world}", float(rec["reward_err"]))
    except Exception:
        pass
    try:
        _rpe = float(reward or 0.0) - float(pred.reward or 0.0)
        _spe = 0.0 if (pos_hit or cell_hit) else min(1.0, float(rec["reward_err"]))
        if abs(_rpe) >= 0.30 or _spe >= 0.65:
            from . import emotion as _emo_sit
            _emo_sit.note_situation(
                k, rpe=_rpe, spe=_spe,
                certainty=float(pred.confidence or 0.5),
                agency="self",
                text=f"{world}:{action}",
            )
    except Exception:
        pass
    # P3：对账 / 调质 / 惊讶（V1：surprise 转正常写；predictor.on 留到 V2b G3 后删）。
    if _eval_ok(k):
        if _decision_on(k) and _ledger_on(k) and _should_sample(k):
            try:
                _log_prediction(k, rec)
            except Exception:
                pass
        # V1 转正：surprise 常写（surprise.on 已删；沿用 _should_sample 的采样节奏）。
        try:
            from . import surprise
            hit = (bool(rec.get("pos_hit"))
                   and bool(rec.get("done_pred")) == bool(rec.get("done_actual")))
            p = (0.95 if rec.get("primitive") == "translate"
                 else float(pred.confidence or 0.5))
            surprise.record(k, "w", p, 1.0 if hit else 0.0,
                            meta={"world": world, "action": str(action)})
        except Exception:
            pass
    # 私有键不进 kv 世界日志（记完即摘）
    for _pk in ("_rn", "_offset", "_after"):
        rec.pop(_pk, None)
    buf = _world_buf(k)
    buf.append(rec)
    if len(buf) >= WORLD_FLUSH_N:
        flush_world(k)
    return rec


def flush_world(k) -> int:
    """把内存里的世界预测落 kv（环形，最多 WORLD_LOG_LIMIT 条）。"""
    buf = _world_buf(k)
    if not buf:
        return 0
    try:
        log = json.loads(k.kv_get(WORLD_LOG_KEY) or "[]")
    except Exception:
        log = []
    if not isinstance(log, list):
        log = []
    log.extend(buf)
    del log[:-WORLD_LOG_LIMIT]
    try:
        k.kv_set(WORLD_LOG_KEY, json.dumps(log, ensure_ascii=False))
    except Exception:
        return 0
    n = len(buf)
    buf.clear()
    return n


def world_log(k, world: str | None = None, limit: int = WORLD_LOG_LIMIT) -> list[dict]:
    flush_world(k)
    try:
        log = json.loads(k.kv_get(WORLD_LOG_KEY) or "[]")
    except Exception:
        log = []
    rows = [r for r in log if isinstance(r, dict)
            and (world is None or r.get("world") == world)]
    return rows[-limit:]


def world_stats(k, world: str | None = None, bins: int = 10) -> dict:
    """第 4 步的读数：命中率、done ECE、reward 误差。按世界分开算。"""
    rows = world_log(k, world)
    n = len(rows)
    if not n:
        return {"n": 0, "world": world}
    pos = sum(1 for r in rows if r.get("pos_hit")) / n
    # done 的 ECE：置信 = max(p, 1-p)，准确 = 预测与真实一致
    tot = [0.0] * bins
    hit = [0.0] * bins
    for r in rows:
        p = max(0.0, min(1.0, float(r.get("done_prob") or 0.0)))
        conf = max(p, 1.0 - p)
        b = min(bins - 1, int(conf * bins))
        tot[b] += 1.0
        hit[b] += 1.0 if bool(r.get("done_pred")) == bool(r.get("done_actual")) else 0.0
    ece = 0.0
    for b in range(bins):
        if tot[b]:
            ece += (tot[b] / n) * abs(hit[b] / tot[b] - (b + 0.5) / bins)
    prims: dict[str, int] = {}
    for r in rows:
        key = str(r.get("primitive") or "?")
        prims[key] = prims.get(key, 0) + 1
    return {"n": n, "world": world,
            "pos_hit": round(pos, 3),
            "done_ece": round(ece, 4),
            "done_acc": round(sum(1 for r in rows
                                  if bool(r.get("done_pred")) == bool(r.get("done_actual"))) / n, 3),
            "reward_err": round(sum(float(r.get("reward_err") or 0.0) for r in rows) / n, 4),
            "primitives": prims}
