"""因果模型：干预式反事实验证（阶段 31，发育蓝图待建清单第 5 项）。

理论依据：
  Pearl 2009《Causality》因果阶梯——L1 关联（P(O|A)，transitions 已有）→
  L2 干预（do(X)：把"跟着发生"与"做了导致"分开）→ L3 反事实（"如果没做 X"）。
  本模块只做**文本世界**里的诚实版本：
    L1 = 行动-结果列联表（观察性证据，永远标明"相关不是因果"）；
    L2 = 自然实验登记（用户真的再做一次 X，机器只旁观结算——不替人做决定）；
    L3 = 消融推演（把做了 X 的窗口按"没做 X"的基线重算，差值 = 效应估计，
         明确标注**模型推演，不是事实**）。

开源参考（先查再写，用户规矩）：
  DoWhy（Microsoft/py-why，MIT）四步协议 model→identify→estimate→**refute**
  ——借"refute 与估计并列"的判据：**安慰剂反证**（placebo_treatment_refuter：
  处置换成抛硬币随机分配，效应必须归零——否则所谓"效应"只是噪音地板）。
  不引入：它要 pandas/sklearn/torch 重依赖，我们只需列联表 + 反证（纯 stdlib）。
"""
from __future__ import annotations

import json
import random
import secrets
from collections import Counter
from datetime import datetime, timedelta, timezone

from . import lexicon as lex
from .util import _dt, _hours_between, now, tokenize

# 行为动词（做了什么）——条目含这些词 = 干预条目（用户自己的行动）
ACT_MARKS = ("决定", "做了", "约了", "买了", "卖了", "发了", "提交", "创建",
             "取消", "暂停", "启动", "停止", "加大", "减少", "改用", "换了",
             "部署", "关闭", "开通", "续了", "退了", "提前", "推迟",
             # 英文（评测 B：英文语料 0 行为条目——词表只认中文）
             "decided", "shipped", "launched", "deployed", "bought", "sold",
             "started", "stopped", "switched", "migrated", "adopted",
             "published", "fixed", "hired", "quit", "signed", "renewed",
             "canceled", "cancelled", "paused", "resumed", "postponed",
             "scheduled", "refactored", "upgraded", "downgraded")
# 结果词（出现了什么）——不含行为动词的条目里出现 = 结果条目
OUTCOME_MARKS = ("成功", "成了", "通过", "黄了", "失败", "延迟", "拒绝",
                 "到账", "售出", "回复", "确认", "验收", "完成", "宕机",
                 "报错", "涨了", "跌了", "增长", "下降", "成交",
                 "succeeded", "failed", "crashed", "broke", "broken",
                 "passed", "rejected", "accepted", "grew",
                 "dropped", "completed", "delayed", "denied", "confirmed")

MIN_WINDOWS = 3        # 处置组/对照组各至少这么多窗口，否则 insufficient（不猜）
# 对象词候选的黑名单：词级虚词（共享词表）。
# 不滤泛词——"服务/账户"当宾语是诚实的；滤了反而只剩相邻切出来的碎片（"务器"）。
_FUNC_WORDS = tuple(sorted(lex.STOP_TERMS))
MIN_LIFT = 1.25        # lift 低于此 = 效应太弱，不算候选
RAW_DIFF_MIN = 0.15    # 未平滑原始差门槛（平滑只管展示，声称靠原始计数）
N_PLACEBO = 7          # 安慰剂抽签次数（取中位数当噪音地板）
VERDICTS = ("candidate", "no-evidence", "insufficient")


# ---------------------------------------------------------------- 挖掘

def _is_act(body: str) -> str | None:
    # 小写匹配：英文 "Decided" 也要命中（评测 B；中文不受 lower 影响）
    low = body.lower()
    for m in ACT_MARKS:
        if m in body or m in low:
            return m
    return None


def _is_outcome(body: str) -> str | None:
    if _is_act(body):
        return None                      # 行为条目优先：含行为词就不当结果
    low = body.lower()
    for m in OUTCOME_MARKS:
        if m in body or m in low:
            return m
    return None


def _vocab_tokens(body: str) -> set[str]:
    from .kernel import MiniKernel
    return MiniKernel._content_tokens(body)


def _mine(k, days: float | None = None) -> dict:
    """从 live raw 里挖出行动条目与结果条目（按 captured_at 排序）。"""
    rows = [dict(r) for r in k.db.execute(
        "SELECT id,body,captured_at,rowid FROM raw WHERE deleted_at IS NULL "
        "AND valid_until IS NULL ORDER BY captured_at")]
    if days:
        cut = _dt(now())
        rows = [r for r in rows
                if _dt(r["captured_at"])
                and _hours_between(cut, _dt(r["captured_at"])) <= days]
    acts, outs = [], []
    for r in rows:
        mark = _is_act(r["body"])
        if mark:
            acts.append({**r, "mark": mark})
            continue
        omark = _is_outcome(r["body"])
        if omark:
            outs.append({**r, "mark": omark})
    return {"acts": acts, "outs": outs, "all": rows}


def _post_mark_tokens(body: str, mark: str) -> dict[str, int]:
    """行为词**之后** 12 字窗口里的内容词 → 第一次出现的位置。

    为什么限定"之后"：以前的实现取整条里最高频的内容词，真实语料上
    抽出过「停止:20」「决定:己的」——那是同段里的任意词，不是这个动作的宾语。
    动作的宾语只可能出现在动词后面。

    为什么带位置：并列时（"关闭 长桥 账户"里长桥和账户各出现一次）需要
    确定性地选靠前的那个——只按频次，跨进程的 set 顺序会让同一个库
    两次跑出不同的对象槽。
    """
    i = (body or "").find(mark)
    if i < 0:
        return {}
    tail = body[i + len(mark): i + len(mark) + 12]
    out: dict[str, int] = {}
    for t in tokenize(tail):
        if len(t) < 2 or t.isdigit():
            continue
        if not lex.is_content(t) or t in _FUNC_WORDS:
            continue
        if t in ACT_MARKS or t in OUTCOME_MARKS:
            continue
        pos = tail.find(t)
        if t not in out or pos < out[t]:
            out[t] = pos
    return out


def _treatments(acts: list[dict], k, corpus_df: Counter | None = None) -> list[dict]:
    """把行动条目聚成 treatment（行为词:对象词）。

    对象词 = 行为词之后、跨条目重复出现、且在整库里有根的内容词。
    三级排序：整库 DF（它是不是一个"东西"）→ 出现条数 → 先出现。
    没有合格对象就**不产出 treatment**——宁可少一个候选，也不报「停止:20」。
    """
    by_mark: dict[str, list[dict]] = {}
    for a in acts:
        by_mark.setdefault(a["mark"], []).append(a)
    if corpus_df is None:
        # 没传就自己算：对象排序靠"这个词在**行为条目之外**出现过几次"，
        # 没有它，并列时只能靠遍历顺序，同一个库两次跑出不同对象。
        corpus_df = Counter()
        act_ids = {a["id"] for a in acts}
        for r in k.db.execute("SELECT id,body FROM raw WHERE deleted_at IS NULL"):
            if r["id"] in act_ids:
                continue
            corpus_df.update(set(_vocab_tokens(r["body"])))
    df = corpus_df
    out = []
    for mark, entries in sorted(by_mark.items()):
        cnt: Counter = Counter()
        first_pos: dict[str, int] = {}
        for e in entries:
            for t, pos in _post_mark_tokens(e["body"], mark).items():
                cnt[t] += 1
                first_pos[t] = min(first_pos.get(t, 99), pos)
        # 至少两条行为条目共享同一个宾语，才可能是一个"处置"
        cands = [t for t, c in cnt.items() if c >= 2]
        if not cands:
            continue
        best = max(cands, key=lambda t: (df.get(t, 0), cnt[t],
                                         -first_pos.get(t, 99), t))
        out.append({"act": f"{mark}:{best}", "mark": mark, "obj": best,
                    "entries": entries})
    return out


def _windows(rows: list[dict], window_h: float) -> list[tuple]:
    """等宽时间窗。返回 [(i, [(rid, body), ...]), ...]。"""
    ts = sorted(((r["id"], _dt(r["captured_at"]), r["body"]) for r in rows
                 if _dt(r["captured_at"])), key=lambda x: x[1])
    if not ts:
        return []
    start = ts[0][1]
    n_win = int(_hours_between(ts[-1][1], start) // window_h) + 1
    wins = []
    for i in range(n_win):
        ws = start.timestamp() + i * window_h * 3600
        we = ws + window_h * 3600
        wins.append((i, [(rid, body) for rid, d, body in ts
                         if ws <= d.timestamp() < we]))
    return wins


def _contingency(wins, outcome_mark: str, treat_fn) -> dict:
    """列联表。p 用拉普拉斯平滑（加1加2）——小样本上 0 概率会夸大 lift。"""
    n_with = n_with_o = n_without = n_without_o = 0
    basis: list[str] = []
    for _, entries in wins:
        has_t = any(treat_fn(e) for e in entries)
        has_o = any(outcome_mark in e[1] for e in entries)
        if has_t:
            n_with += 1
            n_with_o += 1 if has_o else 0
            basis += [e[0] for e in entries if treat_fn(e)]
        else:
            n_without += 1
            n_without_o += 1 if has_o else 0
    if n_with < MIN_WINDOWS or n_without < MIN_WINDOWS:
        return {"verdict": "insufficient", "n_with": n_with,
                "n_with_o": n_with_o, "n_without": n_without,
                "n_without_o": n_without_o, "basis": basis[:12]}
    p_with = (n_with_o + 1) / (n_with + 2)
    p_without = (n_without_o + 1) / (n_without + 2)
    # 原始差（未平滑）：平滑只为展示稳定，**声称**必须靠原始计数支持——
    # 否则 3 窗 0 命中也会被 +1 平滑顶成假阳性（真实语料实测 45/80 假候选）
    raw_diff = n_with_o / n_with - n_without_o / n_without
    return {"n_with": n_with, "n_with_o": n_with_o, "n_without": n_without,
            "n_without_o": n_without_o, "p_with": round(p_with, 3),
            "p_without": round(p_without, 3), "raw_diff": round(raw_diff, 3),
            "ate": round(p_with - p_without, 3),
            "lift": round(p_with / max(1e-9, p_without), 2),
            "basis": basis[:12]}


def _placebo_floor(wins, outcome_mark: str, rng: random.Random,
                   n_draws: int = N_PLACEBO) -> float:
    """安慰剂反证（DoWhy placebo_treatment_refuter 的零 LLM 版）：

    处置换成**抛硬币随机分配**（与任何词无关），效应应当归零。
    抽 n_draws 次取中位数 = 效应的噪音地板。样本越少地板越高——
    这是对的：数据少时系统该更谨慎，而不是更敢下结论。
    """
    ates = []
    for _ in range(n_draws):
        coin = rng.random
        c = _contingency(wins, outcome_mark, lambda e, _c=coin: _c() < 0.5)
        if c.get("verdict") == "insufficient":
            continue
        ates.append(abs(c["ate"]))
    if not ates:
        return 0.0
    ates.sort()
    return round(ates[len(ates) // 2], 3)


# ---------------------------------------------------------------- 检验

def test_pair(k, act: str, outcome: str, *, window_h: float = 72.0,
              days: float | None = None, seed: int = 0) -> dict:
    """对一对（行动, 结果）跑完整检验：列联表 + 安慰剂反证 → verdict。"""
    mined = _mine(k, days)
    if not mined["all"]:
        return {"skipped": "库里没有活条目"}
    wins = _windows(mined["all"], window_h)
    if len(wins) < MIN_WINDOWS * 2:
        return {"skipped": f"时间窗太少（{len(wins)} 个），不猜"}

    mark, _, obj = act.partition(":")

    def treat(e, _mark=mark, _obj=obj):
        return _mark in e[1] and _obj in _vocab_tokens(e[1])

    c = _contingency(wins, outcome, treat)
    if c.get("verdict") == "insufficient":
        return {"act": act, "outcome": outcome, **c,
                "why": (f"处置窗 {c['n_with']} / 对照窗 {c['n_without']} "
                        f"不足 {MIN_WINDOWS}，不猜（不猜是能力）")}
    placebo = _placebo_floor(wins, outcome, random.Random(seed))
    ate, lift = c["ate"], c["lift"]
    if c.get("raw_diff", 0) < RAW_DIFF_MIN:
        verdict = "no-evidence"
        why = (f"原始差 {c.get('raw_diff', 0):+.2f} < {RAW_DIFF_MIN}"
               "（平滑会抬高小样本，声称必须靠原始计数）")
    elif ate <= placebo or lift < MIN_LIFT:
        verdict = "no-evidence"
        why = ("效应没超过随机分配的噪音地板或太弱——相关不是因果，"
               "不声称因果（DoWhy 反证判据）")
    else:
        verdict = "candidate"
        why = (f"效应 {ate} 超过噪音地板 {placebo} 且 lift {lift}——"
               "观察性候选因果，干预实验（do）确认后才算数")
    row = {"act": act, "outcome": outcome, "window_h": window_h,
           "placebo_ate": placebo, "verdict": verdict, "why": why, **c}
    _save(k, row)
    return row


def _save(k, row: dict) -> None:
    k.db.execute(
        "INSERT OR REPLACE INTO cause_test(id,act,outcome,window_h,"
        "n_with,n_with_o,n_without,n_without_o,p_with,p_without,ate,lift,"
        "placebo_ate,verdict,basis,created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (secrets.token_hex(8), row["act"], row["outcome"], row["window_h"],
         row["n_with"], row["n_with_o"], row["n_without"], row["n_without_o"],
         row["p_with"], row["p_without"], row["ate"], row["lift"],
         row["placebo_ate"], row["verdict"],
         json.dumps(row.get("basis") or [], ensure_ascii=False), now()))
    k.db.commit()


def scan(k, *, window_h: float = 72.0, days: float | None = None,
         top_pairs: int = 12, seed: int = 0) -> dict:
    """全库扫描：行动×结果 → 每对一张检验卡，按效应排序。"""
    mined = _mine(k, days)
    if not mined["acts"]:
        return {"skipped": "库里没有行为条目（含「决定/做了…」的话）",
                "pairs": []}
    # 整库 DF（**排除行为条目本身**）：一个词在"不是这次行动"的条目里也出现，
    # 才说明它是一个东西；只在这几条行为窗口里出现的，多半是相邻切出来的碎片
    # （"加大 星火" 切出 "大星"）。没有这个信号时再退回全库 DF。
    act_ids = {a["id"] for a in mined["acts"]}
    corpus_df: Counter = Counter()
    for r in mined["all"]:
        if r["id"] in act_ids:
            continue
        corpus_df.update(set(_vocab_tokens(r["body"])))
    treatments = _treatments(mined["acts"], k, corpus_df)[:6]
    outcomes = sorted({o["mark"] for o in mined["outs"]})
    if not outcomes:
        return {"skipped": "库里没有结果条目", "pairs": []}
    results = []
    for t in treatments:
        for om in outcomes[:8]:
            r = test_pair(k, t["act"], om, window_h=window_h,
                          days=days, seed=seed)
            if r.get("verdict"):
                results.append(r)
    results.sort(key=lambda r: -r.get("ate", 0))
    cands = [r for r in results if r["verdict"] == "candidate"]
    k._journal("cause_scan", "cause_test", None,
               after={"pairs": len(results), "candidates": len(cands),
                      "best": (cands[0]["act"] + "→" + cands[0]["outcome"])
                      if cands else None})
    return {"pairs": results[:top_pairs], "candidates": len(cands),
            "treatments": len(treatments), "outcomes": len(outcomes)}


# ---------------------------------------------------------------- L2 干预

def do(k, act: str | None = None, *, window_h: float = 72.0) -> dict:
    """Pearl L2：登记干预预测（自然实验）。

    机器不替用户做决定——只把"如果下次再做 X，Y 会出现"登记成
    可证伪预测，等用户真的做了 X（自然发生）后客观结算。
    """
    from . import predict
    row = best_candidate(k, act=act)
    if not row:
        return {"skipped": "没有候选因果（先跑 cause scan）"}
    act, outcome = row["act"], row["outcome"]
    mark, _, obj = act.partition(":")
    claim = f"下次做「{act}」后 {int(window_h)} 小时内会出现「{outcome}」"
    horizon = (datetime.now(timezone.utc) + timedelta(hours=24 * 30)
               ).isoformat(timespec="seconds")
    basis = [a["id"] for a in _mine(k, None)["acts"]
             if a["mark"] == mark and obj in _vocab_tokens(a["body"])][:5]
    r = predict.register(
        k, claim, horizon,
        f"做了「{act}」后 {int(window_h)} 小时内没有出现「{outcome}」"
        f"（自然实验：用户真的做了才算数）",
        confidence=row["p_with"],
        basis=basis, category=f"do|{act}|{outcome}")
    # 信息集水位线：登记那一刻系统已见过的 raw 到哪为止——
    # 结算只认水位线**之后**写入的行动条目（防止回填的旧条目冒充"下次"）
    wm = k.db.execute("SELECT coalesce(max(rowid),0) FROM raw").fetchone()[0]
    k.kv_set(f"cause.wm.{r['id']}", str(wm))
    k._journal("do_intervene", "prediction", r["id"],
               after={"act": act, "outcome": outcome,
                      "confidence": row["p_with"], "watermark": wm})
    return {"registered": r["id"], "claim": claim, "act": act,
            "outcome": outcome, "confidence": row["p_with"]}


def settle_natural(k, *, window_h: float = 72.0) -> dict:
    """结算自然实验：用户真的做了 X 之后，Y 是否如期出现。

    只结算客观观察（做了没有、结果出没出现），不催促、不替人行动。
    """
    from . import predict
    mined = _mine(k, None)
    done = []
    for p in predict.list_open(k, limit=100):
        cat = p.get("category") or ""
        if not cat.startswith("do|"):
            continue
        try:
            _, act, outcome = cat.split("|", 2)
        except ValueError:
            continue
        mark, _, obj = act.partition(":")
        created = _dt(p["created_at"])
        if not created:
            continue
        wm = k.kv_get(f"cause.wm.{p['id']}")
        verdict = None
        for a in mined["acts"]:                    # 用户真的又做了一次 X？
            d0 = _dt(a["captured_at"])
            if not d0 or a["mark"] != mark:
                continue
            if wm is not None:                     # 信息集口径：只认登记后写入的
                if int(a.get("rowid", 0)) <= int(wm):
                    continue
            elif _hours_between(d0, created) < 0:
                continue
            if obj not in _vocab_tokens(a["body"]):
                continue
            hit = None                             # 窗口内有没有结果
            for o in mined["outs"]:
                if o["mark"] != outcome:
                    continue
                d1 = _dt(o["captured_at"])
                if d1 and 0 <= _hours_between(d1, d0) <= window_h:
                    hit = o
                    break
            verdict = {"act": act, "hit": bool(hit),
                       "evidence": hit["id"] if hit else None}
            break
        if verdict is None:
            continue            # 还没等到自然实验，不动（不催促）
        predict.settle(k, p["id"], "hit" if verdict["hit"] else "miss",
                       "自然实验：" + ("结果如期出现" if verdict["hit"]
                                       else f"{int(window_h)}h 内无结果"))
        done.append({"id": p["id"], **verdict})
    if done:
        k._journal("cause_settle", "prediction", None, after=done)
    return {"settled": done}


# ---------------------------------------------------------------- L3 反事实

def counterfactual(k, act: str | None = None) -> dict:
    """Pearl L3：消融推演——"如果那些窗口没做 X，会怎样"。

    诚实标注：这是**模型推演**（用没做 X 的窗口当基线重算），
    不是事实；观察性证据 + 干预实验确认前，效应数字只是估计。
    """
    row = best_candidate(k, act=act)
    if not row:
        return {"skipped": "没有可推演的候选因果（先跑 cause scan）"}
    n, no = row["n_with"], row["n_with_o"]
    exp = round(n * row["p_without"], 1)
    return {
        "act": row["act"], "outcome": row["outcome"],
        "ate": row["ate"], "p_with": row["p_with"],
        "p_without": row["p_without"], "n_windows": n,
        "basis": json.loads(row["basis"] or "[]"),
        "narrative": (
            f"过去 {n} 个做了「{row['act']}」的窗口里，「{row['outcome']}」"
            f"出现了 {no} 次（出现率 {row['p_with']:.2f}）。"
            f"如果这些窗口没做它，按没做时 {row['p_without']:.2f} 的基线，"
            f"本会出现约 {exp} 次——估计效应 {row['ate']:+.2f}"
            f"（噪音地板 {row['placebo_ate']:.2f}）。"
            "注意：这是模型推演，不是事实；观察性证据，"
            "干预实验（cause --do）确认前不能说因果。"),
    }


# ---------------------------------------------------------------- E3 规则卡

def cards(k, *, min_ate: float = 0.2, min_windows: int = 4) -> list[str]:
    """把强候选因果写成规则卡（RR E3 言语层）。

    观察性证据进言语层必须带"待确认"标签——卡片撒谎比没卡片更糟。
    """
    made = []
    for r in k.db.execute(
            "SELECT act,outcome,p_with,p_without,ate,n_with FROM cause_test "
            "WHERE verdict='candidate' AND n_with >= ? "
            "ORDER BY abs(ate) DESC LIMIT 10", (min_windows,)):
        if abs(r["ate"]) < min_ate:
            continue
        body = (f"「做{r['act']}」和「{r['outcome']}」相关："
                f"出现率 {r['p_without']:.2f}→{r['p_with']:.2f}"
                f"（效应 {r['ate']:+.2f}，{r['n_with']} 个窗口）——"
                "这是观察性证据，干预实验确认后才能说因果。")
        exists = k.db.execute(
            "SELECT 1 FROM digest WHERE kind='rule' AND body=?", (body,)).fetchone()
        if exists:
            continue
        k.db.execute(
            "INSERT INTO digest(period,level,kind,body,sources,reps,built_at) "
            "VALUES('rule',1,'rule',?,?,?,?)",
            (body, json.dumps([r["act"], r["outcome"]], ensure_ascii=False),
             "[]", now()))
        made.append(body)
    k.db.commit()
    if made:
        k._journal("cause_cards", "digest", None, after={"cards": len(made)})
    return made


# ---------------------------------------------------------------- 查询

def best_candidate(k, act: str | None = None) -> dict | None:
    q = "SELECT * FROM cause_test WHERE verdict='candidate'"
    args: list = []
    if act:
        q += " AND act=?"
        args.append(act)
    q += " ORDER BY abs(ate) DESC LIMIT 1"
    row = k.db.execute(q, tuple(args)).fetchone()
    return dict(row) if row else None
