"""
预测与对账（阶段 2）—— 让它第一次说出**可以被现实打脸**的话。

三个原则：
  ① 登记必须给 horizon（何时能知道错）和 falsifier（怎么算错）。给不出就是自我感动。
  ② 对账只认**外部证据**（日历、人点"对/错"）；系统不给自己判卷（对接方案·风险表"预测自证"）。
  ③ 统计**分类别**报，且必须同时显示 miss —— 只报命中率的总分是营销，不是度量。

G6（Schultz 1997）：RPE = 实际 − 预测，正 → DA（继续），负 → NE（意外）。
judge_agree 的 DA 权重因此降到 0.15 —— 点赞不该驱动学习，误差才该。
"""
from __future__ import annotations

import json
import re
import secrets

from .util import _norm_ts, now, sha16, tokenize

OUTCOMES = ("hit", "miss", "void")
CAL_BUCKETS = ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0001))


def register(k, claim: str, horizon: str, falsifier: str, *,
             confidence: float = 0.6, basis=None, category: str = "",
             from_state: str = "") -> dict:
    """登记一条预测。horizon / falsifier 为空直接拒绝（不是警告，是拒绝）。

    from_state（v29）：转移预测所处的来源状态——按状态做漂移归因与
    置信收缩（transitions.adapt）；人类登记的预测留空。
    """
    claim = (claim or "").strip()
    falsifier = (falsifier or "").strip()
    if not claim:
        raise ValueError("claim 不能为空")
    if not falsifier:
        raise ValueError(f"falsifier 不能为空：说不出怎么算错，就不是预测")
    hz = _norm_ts(horizon, end=True)
    if not hz:
        raise ValueError(f"horizon 无法解析：{horizon!r}（要 ISO 时间，如 2026-11-30）")
    try:
        conf = float(confidence)
    except (TypeError, ValueError):
        raise ValueError("confidence 必须是 0..1 的数字")
    if not 0.0 <= conf <= 1.0:
        raise ValueError("confidence 必须在 0..1 之间")
    if from_state:
        # V1（断轴突）：消费 transitions.adapt 写的状态收缩系数 γ（原文档承诺但
        # 从未接上）；无 γ 记录时默认 1.0 → 逐位同旧。
        try:
            from . import transitions as _tr
            _g = float(_tr.gamma(k, str(from_state)[:40]))
            conf = max(0.0, min(1.0, conf * _g))
        except Exception:                                   # noqa: BLE001
            pass

    pid = sha16(f"{claim}|{hz}|{now()}|{secrets.token_hex(4)}")
    basis_json = json.dumps(basis or [], ensure_ascii=False)
    k.db.execute(
        "INSERT INTO prediction(id,claim,category,basis,horizon,falsifier,"
        "confidence,from_state,status,created_at) VALUES(?,?,?,?,?,?,?,?,'open',?)",
        (pid, claim, category or "", basis_json, hz, falsifier, conf,
         (from_state or "")[:40], now()))
    k._journal("predict", "prediction", pid,
               after={"claim": claim[:60], "horizon": hz, "confidence": conf,
                      "from_state": (from_state or "")[:40]})
    return {"id": pid, "claim": claim, "horizon": hz,
            "confidence": conf, "category": category}


def _sensitize(k, row) -> int:
    """G-Want（批 1；Robinson & Berridge 激励显著性）：预测命中 → 依据对象写
    want:<id> 键。wanting 是**线索触发的、可敏化的状态**，不是 valence 的别名
    （6-OHDA 大鼠 liking 完好、wanting 崩溃）。规则：
      · 只对真 hit（调用点保证 rpe>0）；miss/void 永不敏化——噪声 RPE 不许制造渴；
      · 首次 0.15，重复配对 ×1.2（敏化），封顶 WANT_CAP=0.6（有界，防成瘾棘轮）；
      · 2026-11-29 转正（want.on 已删）：敏化无条件；只对真 hit、有界封顶
        的护栏保持不变。
    """
    from .affect import WANT_CAP
    try:
        basis = json.loads(row["basis"] or "[]")
    except ValueError:
        return 0
    if not isinstance(basis, list):
        return 0
    n = 0
    for item in basis:
        if not isinstance(item, (str, int)) or not item:
            continue
        key = f"want:{item}"
        try:
            old = float(k.kv_get(key) or 0.0)
        except (TypeError, ValueError):
            old = 0.0
        new = round(min(WANT_CAP, max(old * 1.2, 0.15)), 3)
        if new > old:
            k.kv_set(key, str(new))
            k._journal("want_sensitize", "kv", key,
                       after={"want": new, "old": round(old, 3)})
            n += 1
    return n


def register_gate(k, conf: float, want: float = 0.0) -> dict:
    """登记闸门（批 3；Kang 2009 代币语义）：登记要花钱——缺口不足的候选
    不进 prediction，防假阳性烧裁决预算。4c(1-c)≥0.3 或 want>0.3 放行。"""
    from .agenda import curiosity_gap
    c = max(0.0, min(1.0, float(conf)))
    if curiosity_gap(c) >= 0.3 or want > 0.3:
        return {"ok": True}
    return {"ok": False,
            "why": f"缺口不足：4c(1-c)={curiosity_gap(c):.2f}<0.3 且 want≤0.3"}


def checkable_falsifier(k, claim: str, horizon: str, basis=None) -> str | None:
    """可核查证伪器（批 3）：falsifier 必须挂到可核查通路——
      ① 日历：CLI 载入 ICS 后由 ics_suggest 配对（自动登记路径不加载日历，跳过）
      ② 人物：context_slot 的 person 槽与 claim 词相交 → "下次涉及 X 的事件核对"
      ③ 图式：schema_node 的 fixed 词与 claim 词相交 → "所属图式后续事件核对"
    "N 天静默"型（不出现/未出现/没有出现/不再发生）直接拒绝——静默≈必然命中，
    RPE 会系统性虚高（辩论轮 aiarch 让步定案：低功效检验不许登记）。
    返回 None = 不可核查（候选停在 candidate，不入 RPE 链）。"""
    c = (claim or "").strip()
    if not c:
        return None
    if re.search(r"(不出现|未出现|没有出现|不再发生|静默)", c):
        return None
    toks = {t for t in tokenize(c) if len(t) > 1}
    try:
        names = {r["key"].split(":", 1)[1] for r in k.db.execute(
            "SELECT key FROM context_slot WHERE key LIKE 'person:%'")}
        hit = sorted(names & toks)
        if hit:
            return f"下次涉及「{hit[0]}」的事件发生时核对：{c[:40]}"
    except Exception:
        pass
    try:
        for r in k.db.execute("SELECT scope_key, slots FROM schema_node"):
            try:
                fixed = json.loads(r["slots"] or "{}").get("fixed") or []
                fx = set(fixed.keys() if isinstance(fixed, dict) else fixed)
            except ValueError:
                continue
            if fx & toks:
                return f"「{r['scope_key']}」图式后续事件发生时核对：{c[:40]}"
    except Exception:
        pass
    return None


def settle(k, pred_id: str, outcome: str, note: str = "", *,
           modulate: bool = True) -> dict:
    """外部裁决。open → hit/miss/void，只此一次。返回含 RPE 与调质变化。

    modulate=False：只记账，不释放 DA/NE。用于**观测样本**（如 S 的校准数据），
    避免把“被动收集的置信”变成情绪驱动。
    """
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome 只能是 {OUTCOMES}")
    row = k.db.execute("SELECT * FROM prediction WHERE id=?", (pred_id,)).fetchone()
    if not row:
        raise ValueError(f"没有这条预测：{pred_id}")
    if row["status"] != "open":
        raise ValueError(f"已经裁决过了（{row['status']}），改判要新登记一条")
    cur = k.db.execute(
        "UPDATE prediction SET status=?, outcome=?, settled_at=? "
        "WHERE id=? AND status='open'",
        (outcome, (note or "")[:400], now(), pred_id))
    if not cur.rowcount:
        raise ValueError("状态已变，裁决失败（并发）")

    # 精度加权（主动推理 M8 的常数版，批 1）：NE 高 = 意外多 → 误差罚得重。
    # 读的是**本次释放之前**的水平——NE 释放是对误差的响应，不是它的输入；
    # precision=1 时步长与老版逐位一致（hit ×0.3 / miss ×0.85）。
    # 精度加权无条件（2026-11-29 转正）：NE 高 = 意外多 → 误差罚得重。
    try:
        ne = float(k.mod_state()["levels"].get("NE", 0.0))
        precision = 0.5 + 0.5 * max(0.0, min(1.0, ne))
    except Exception:
        precision = 1.0
    rpe = 0.0
    sens = 0
    if outcome == "hit":
        rpe = 1.0 - float(row["confidence"])
        if rpe > 0 and modulate:
            k.mod_release("DA", round(min(0.5, rpe), 3), reason="rpe_hit")
            sens = _sensitize(k, row)
    elif outcome == "miss":
        rpe = 0.0 - float(row["confidence"])
        if modulate:
            k.mod_release("NE", round(min(0.5, -rpe), 3), reason="rpe_miss")
        # 教训 note（批 3；Reflexion 的无 LLM 版）：失败后写一条**可检索**的
        # 归因命题挂到首个依据——结构回写改边权，教训留命题，下次检索得到。
        try:
            bl = json.loads(row["basis"] or "[]")
            first = next((b for b in bl if isinstance(b, str) and b), None)
            if first and k.db.execute(
                    "SELECT 1 FROM raw WHERE id=?", (first,)).fetchone():
                k.add_note(first, f"miss: '{row['claim'][:30]}' 的依据在本条，该类比失效")
        except Exception:
            pass
    applied = _apply_rpe(k, row, outcome, precision)
    k._journal("predict_settle", "prediction", pred_id,
               after={"outcome": outcome, "rpe": round(rpe, 3), "applied": applied,
                      "precision": round(precision, 3), "sensitized": sens})
    return {"id": pred_id, "outcome": outcome, "rpe": round(rpe, 3),
            "applied": applied}


def note_outcome(k, *, claim: str, falsifier: str, hit: bool,
                 confidence: float | None = None, category: str = "",
                 note: str = "", every_key: str = "predict.daily_every",
                 every: int = 1) -> dict | None:
    """日常化预测（P0，2026-12-11）：把一个**非平凡选择**记成一条可证伪预测
    并就地裁决，产生真实的「预测 vs 现实」误差。

    为什么需要它：生产实测 `prediction` 表 0 行——只有 dungeon 影子/自由活动
    那几条路径会登记，而它们在生产（house/生活世界）不跑。于是「猜→被现实
    打脸」的整条 RPE 学习链在生活里是断的。目标动作（上网/读书/挖说法/核对
    预测）与每一局游戏每拍都在做，结果是账本事实，正是最廉价的「非平凡选择」
    样本。

    关键：**置信度是真信念，不是事后标签**。confidence=None 时用该 category
    的历史成败做 Laplace 先验 `(ok+1)/(n+2)`——**先取先验再更新**，所以
    `rpe = 实际 - 先验` 是货真价实的预测误差（Schultz 1997 的 RPE 语义），
    而不是拿已知结果反填。category 的习惯（ok/n 计数）随后按本拍结果更新。

    两个纪律照旧：
      · 外部证据：hit 由调用方按**账本事实**（动作成没成）给出，系统不自评；
      · 不刷屏：按 kv `every_key` 每 N 拍登记一条（默认 1；生产 goal_step
        ~230/日、life 拍 ~78/日，足够 >100/日又不给表添量级）。

    返回 {id,outcome}；被节流或异常时返回 None（不影响调用方主流程）。
    """
    claim = (claim or "").strip()
    if not claim:
        return None
    try:
        ev = max(1, int(float(k.kv_get(every_key) or every)))
    except (TypeError, ValueError):
        ev = max(1, int(every))
    n = int(getattr(k, "_pred_daily_n", 0)) + 1
    setattr(k, "_pred_daily_n", n)
    if ev > 1 and (n % ev):
        return None
    cat = category or "daily"
    # —— 先取先验（不含本拍），再更新 ——
    if confidence is None:
        pk = f"predict.prior.{cat}"
        raw = k.kv_get(pk) or ""
        try:
            _ok, _n = (int(x) for x in raw.split(","))
        except (TypeError, ValueError):
            _ok, _n = 0, 0
        confidence = (_ok + 1.0) / (_n + 2.0)
        try:
            k.kv_set(pk, f"{_ok + (1 if hit else 0)},{_n + 1}")
        except Exception:                                  # noqa: BLE001
            pass
    else:
        confidence = max(0.0, min(1.0, float(confidence)))
    try:
        r = register(k, claim, horizon=now(), falsifier=falsifier,
                     confidence=float(confidence), basis=[], category=cat)
        settle(k, r["id"], "hit" if hit else "miss", note=note)
        _feed_learning(k, cat, float(confidence), bool(hit))
        return {"id": r["id"], "outcome": "hit" if hit else "miss",
                "confidence": round(float(confidence), 3)}
    except Exception:                                       # noqa: BLE001
        return None


def _feed_learning(k, cat: str, confidence: float, hit: bool) -> None:
    """把这一拍的「信念 vs 现实」喂给学习进步率与处境情绪。

    为什么在这里：游戏路径的 settle_world 只在真跑游戏时触发（生产
    `life.focus=web` 时一拍都没有），而 `note_outcome` 是**生活/目标每拍
    都会走**的那条路（生产实测 predict_settle ~308 行）。认知链要活，就得
    挂在人人都会走的路口上，而不是挂在一条三天没人走的路。
    """
    try:
        from . import curiosity as _cur
        scope = str(k.kv_get("world.id") or cat or "life")
        _cur.record_error(k, f"world:{scope}", abs(float(confidence) - (1.0 if hit else 0.0)))
    except Exception:                                      # noqa: BLE001
        pass
    try:
        rpe = float(confidence) - (1.0 if hit else 0.0)
        if abs(rpe) >= 0.30:
            # 重放池的第二入口（2026-12-13）：`cycle._learn_gate` 只认 W 读数，
            # 而游戏让位时 W 一条都不写 → experience.learn='1' 只有 239/249k。
            # 这条路径有真 RPE（信念 vs 现实），够格进"值得重放"。
            try:
                _w = str(k.kv_get("world.id") or cat or "")
                if _w:
                    k.db.execute(
                        "UPDATE experience SET learn='1' WHERE id IN ("
                        "SELECT id FROM experience WHERE world=? "
                        "ORDER BY at DESC LIMIT 1)", (_w,))
            except Exception:                              # noqa: BLE001
                pass
        if abs(rpe) >= 0.30:                    # 只在大偏差时动情绪，防每拍刷
            from . import emotion as _emo
            _emo.note_situation(k, rpe=rpe, certainty=float(confidence), cat="neutral")
    except Exception:                                      # noqa: BLE001
        pass



def _apply_rpe(k, row, outcome, precision: float = 1.0) -> dict:
    """RPE 回写（路线 A2/G1）：对账信号**改结构**，不只改调质标量。

    hit → 依据边强化（镜像 replay 语义：weight += (1-w)*0.3、replay_count+1、
    surprise 减半——"被验证的路豁免修剪"）；schema 置信 +0.05。
    miss → 依据边 ×0.85（低到 0.06 线以下自然被 renorm 修剪）；schema 置信
    −0.08、反例 +1（过度归纳监控本来就在数这个）。
    precision（v80 批 1）：NE 调制的步长系数——hit 增量 ×precision、
    miss 因子 1−0.15×precision（precision=1 与老版逐位一致）。
    basis 是自由 JSON：边 id / schema id / raw id 逐一认领，认不出的跳过——
    错误信号不该惩罚无辜记忆。
    """
    changed = {"edges": 0, "schemas": 0, "raw_edges": 0}
    try:
        basis = json.loads(row["basis"] or "[]")
    except ValueError:
        return changed
    if not isinstance(basis, list):
        return changed

    def bump_edge(edge_id: str, up: bool) -> None:
        # trust 也必须被回写（L5 验证代理 A/B 共同抓到：trust 恒 1.0——
        # worldmodel 读的就是这一列，不写它=帧的可靠性永远学不到）。
        if up:
            k.db.execute(
                "UPDATE idx_edge SET weight=min(1.0, weight+(1.0-weight)*?), "
                "replay_count=replay_count+1, surprise=round(coalesce(surprise,0)*0.5,4), "
                "trust=min(1.0, coalesce(trust,1.0)+"
                "(1.0-coalesce(trust,1.0))*?) "
                "WHERE id=?", (round(0.3 * precision, 4),
                               round(0.3 * precision, 4), edge_id))
        else:
            k.db.execute(
                "UPDATE idx_edge SET weight=max(0.01, weight*(1.0-0.15*?)), "
                "trust=max(0.05, coalesce(trust,1.0)*(1.0-0.15*?)) WHERE id=?",
                (round(precision, 4), round(precision, 4), edge_id))
        changed["edges"] += 1

    for item in basis:
        # idx_edge.id 是 INTEGER，schema/raw 的 id 是 TEXT sha——两种都要认
        # （v77 首跑踩到：json 里 [3] 被 isinstance(str) 过滤掉）。
        if isinstance(item, str) and not item:
            continue
        if not isinstance(item, (str, int)):
            continue
        if k.db.execute("SELECT 1 FROM idx_edge WHERE id=?", (item,)).fetchone():
            bump_edge(item, outcome == "hit")
            continue
        if k.db.execute("SELECT 1 FROM schema_node WHERE id=?", (item,)).fetchone():
            if outcome == "hit":
                k.db.execute(
                    "UPDATE schema_node SET confidence=min(1.0, confidence+0.05) "
                    "WHERE id=?", (item,))
            else:
                k.db.execute(
                    "UPDATE schema_node SET confidence=max(0.05, confidence-0.08), "
                    "counter=counter+1 WHERE id=?", (item,))
            changed["schemas"] += 1
            continue
        if k.db.execute("SELECT 1 FROM raw WHERE id=?", (item,)).fetchone():
            # raw 级依据（cause 的自然实验只给得到条目 id）：动它直接参与的
            # 邻接边（temporal + shares_terms——日更博客没有 temporal 边时，
            # 只改 temporal 等于结构回写全零，L5 代理 A 实测抓到 5/5 全零）。
            if outcome == "hit":
                cur = k.db.execute(
                    "UPDATE idx_edge SET weight=min(1.0, weight+(1.0-weight)*?), "
                    "replay_count=replay_count+1 WHERE (src=? OR dst=?) "
                    "AND pred IN ('temporal','shares_terms') AND invalidated_at IS NULL",
                    (round(0.3 * precision, 4), item, item))
            else:
                cur = k.db.execute(
                    "UPDATE idx_edge SET weight=max(0.01, weight*(1.0-0.15*?)) "
                    "WHERE (src=? OR dst=?) AND pred IN ('temporal','shares_terms') "
                    "AND invalidated_at IS NULL", (round(precision, 4), item, item))
            changed["raw_edges"] += cur.rowcount
    return changed


def expire(k, at: str | None = None) -> int:
    """到期未裁决 → void。**不算命中**，也不算失误：它只是没人管。
    tick 每小时兜一次；作废也要留痕（journal），否则统计会悄悄变好看。"""
    at = at or now()
    cur = k.db.execute(
        "UPDATE prediction SET status='void', outcome='到期未裁决', settled_at=? "
        "WHERE status='open' AND horizon <= ?", (at, at))
    if cur.rowcount:
        k._journal("predict_expire", "prediction", None,
                   after={"expired": cur.rowcount, "at": at})
    return cur.rowcount


def list_open(k, limit: int = 50) -> list[dict]:
    return [dict(r) for r in k.db.execute(
        "SELECT * FROM prediction WHERE status='open' ORDER BY horizon LIMIT ?",
        (limit,))]


def list_all(k, limit: int = 50) -> list[dict]:
    return [dict(r) for r in k.db.execute(
        "SELECT * FROM prediction ORDER BY created_at DESC LIMIT ?", (limit,))]


def stats(k) -> dict:
    """分类别统计 + 置信校准。hit_rate 只在 hit+miss 上算（void 不掺水）。

    校准的分母是**已裁决**（hit+miss）：说 0.9 的那批，实际对了多少成——
    ECE（期望校准误差）越小，confidence 越不是拍脑袋（Fleming 2024）。
    """
    rows = [dict(r) for r in k.db.execute("SELECT * FROM prediction")]
    by_cat: dict[str, dict] = {}
    for r in rows:
        c = by_cat.setdefault(r["category"] or "(未分类)",
                              {"open": 0, "hit": 0, "miss": 0, "void": 0,
                               "hit_rate": None})
        c[r["status"]] += 1
    for c in by_cat.values():
        settled = c["hit"] + c["miss"]
        if settled:
            c["hit_rate"] = round(c["hit"] / settled, 3)
            c["n"] = settled

    buckets = []
    ece = 0.0
    settled_rows = [r for r in rows if r["status"] in ("hit", "miss")]
    n_all = len(settled_rows)
    for lo, hi in CAL_BUCKETS:
        grp = [r for r in settled_rows if lo <= float(r["confidence"]) < hi]
        if not grp:
            buckets.append({"range": f"{lo:.1f}-{min(hi, 1.0):.1f}",
                            "n": 0, "hit_rate": None, "avg_conf": None})
            continue
        hr = sum(1 for r in grp if r["status"] == "hit") / len(grp)
        ac = sum(float(r["confidence"]) for r in grp) / len(grp)
        ece += len(grp) / n_all * abs(hr - ac)
        buckets.append({"range": f"{lo:.1f}-{min(hi, 1.0):.1f}", "n": len(grp),
                        "hit_rate": round(hr, 3), "avg_conf": round(ac, 3)})
    return {"by_category": by_cat,
            "calibration": {"buckets": buckets,
                            # n<5 不报 ECE：小样本上的校准误差是噪音，报出来就是假精度
                            "ece": round(ece, 3) if n_all >= 5 else None,
                            "n": n_all},
            "total": {"all": len(rows),
                      "open": sum(1 for r in rows if r["status"] == "open"),
                      "hit": sum(1 for r in rows if r["status"] == "hit"),
                      "miss": sum(1 for r in rows if r["status"] == "miss"),
                      "void": sum(1 for r in rows if r["status"] == "void")}}


# ---------- 28：日历证据（裁决产品化的"日历"半边） ----------
# 原则②说的外部证据包括日历。零依赖解析 ICS（RFC 5545 的最小子集）：
# 只抽 VEVENT 的 SUMMARY/DTSTART，支持续行 unfold、DATE 与 DATE-TIME 两种值。
# 刻意不做：RRULE 重复展开（重复事件只取首例）、时区换算（原样按日期比）。

def _ics_dt(value: str) -> str:
    v = (value or "").strip()
    if re.fullmatch(r"\d{8}", v):
        return f"{v[:4]}-{v[4:6]}-{v[6:8]}"
    m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z?", v)
    if m:
        return f"{m[1]}-{m[2]}-{m[3]}T{m[4]}:{m[5]}:{m[6]}"
    return v


def ics_events(text: str) -> list[dict]:
    """从 ICS 文本抽事件列表 [{summary, start}]。解析不了的条目跳过，不猜。"""
    if not (text or "").strip():
        return []
    unfolded = re.sub(r"\r?\n[ \t]", "", text)     # 续行（以空格开头）折回
    out = []
    for block in re.findall(r"BEGIN:VEVENT(.*?)END:VEVENT", unfolded, re.S):
        ms = re.search(r"^SUMMARY[^:]*:(.*)$", block, re.M)
        md = re.search(r"^DTSTART[^:]*:(.*)$", block, re.M)
        if not ms:
            continue                                # 没有标题的事件没法配对，跳过
        out.append({"summary": ms.group(1).strip(),
                    "start": _ics_dt(md.group(1) if md else "")})
    return out


def ics_suggest(k, events: list[dict], window_days: int = 3) -> list[dict]:
    """日历事件 × 开放预测 → 核对建议（**建议不是裁决**）。

    配对判据（两条都要）：① 内容词**相交 ≥2**（实测单 token 会挂错：
    项目名"星火"一条就把该项目下所有预测全配上——脏日历模拟抓出来的）；
    ② 事件日期落在 horizon ±window 天内。日历只能证明"那天有这么件事"，
    证明不了预测对错——所以产出的是建议列表，对/错仍由人点。
    """
    day = lambda s: (s or "")[:10]
    out = []
    for p in list_open(k, limit=200):
        ctoks = {t for t in tokenize(p["claim"])
                 if len(t) > 1 and not all(c in _ICS_STOP for c in t)}
        if not ctoks:
            continue
        hz = day(p["horizon"])
        for e in events or []:
            sum_toks = {t for t in tokenize(e.get("summary") or "")
                        if len(t) > 1 and not all(c in _ICS_STOP for c in t)}
            shared = sorted(ctoks & sum_toks)
            if len(shared) < 2:
                continue
            if not e.get("start") or len(day(e["start"])) < 10:
                continue
            try:
                from datetime import date
                d_gap = abs((date.fromisoformat(day(e["start"]))
                             - date.fromisoformat(hz)).days)
            except ValueError:
                continue
            if d_gap > window_days:
                continue
            out.append({"pred_id": p["id"], "claim": p["claim"],
                        "event": e["summary"], "start": e["start"],
                        "shared": shared, "gap_days": d_gap})
    out.sort(key=lambda s: (s["gap_days"], -len(s["shared"])))
    return out[:10]


_ICS_STOP = set("的了是在有和与及或把被对从到会要能可能这个那也有没有吗呢啊吧的了")
