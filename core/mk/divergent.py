"""发散（P2）—— 生成库里不存在的实例，而不是给已有两条记忆配对。

recombine 做的是**类比检测**：A 和 B 可能是同一个模式的两次出现。
它给不出没见过的东西。这一层补的是**组合生成**：

  取一条成员记忆 → 找到它落在某个可变槽里的词 → 用同槽的另一个值替换
  → 得到一条库里不存在、但由已知部件组成的新实例。

三条硬约束（缺一条就退化成词语拼贴）：
  ① 类型一致：数字只能换数字（"320 万"不能变成"下周 万"）
  ② 来源可追：parents = [原始 raw_id, schema_id]，点得开
  ③ 必须评估：novelty × plausibility × usefulness，**生成器不许给自己打分**

breadth（跳多远）由预算余量和情绪决定：清醒且有余量 → 允许跨 schema 取同槽值（远联想）；
累/预算少 → 只在本 schema 内替换（近联想）。同一 schema 近 30 天被拒 ≥2 次 → 先别想它了。
"""
from __future__ import annotations

import json
import random
from datetime import timedelta

from .embed import cosine
from .util import _dt, now, sha_full, tokenize

N_KEEP = 3


def _catalog(k) -> list[dict]:
    """可用来生成的图式：有 var 槽、有活着的成员。"""
    out = []
    for r in k.db.execute(
            "SELECT id,scope_key,slots,members,support,counter,confidence,parent_id "
            "FROM schema_node ORDER BY support DESC"):
        try:
            slots = json.loads(r["slots"])
            members = [m for m in json.loads(r["members"]) if m]
        except (ValueError, TypeError):
            continue
        # 槽位形状不止一种：abstraction 写的是 {上下文: [值…]}，而构式
        # （frames_lang，scope_key='frame:…'）写的是槽名列表 ["num"]——它只有
        # 一个数字槽，替换语义归 frames_lang.compose（带困惑度门）。
        # 此前按 dict 硬取 .items()，线上一条构式就让 divergent.generate 整体
        # 抛 AttributeError，每拍 think 全挂（resident_beat 的 think_error）。
        _v = slots.get("var")
        if not isinstance(_v, dict):
            continue
        var = {c: [v for v in vs if v] for c, vs in _v.items()}
        var = {c: vs for c, vs in var.items() if len(vs) >= 2}
        if not var or not members:
            continue
        alive = [m["body"] for m in k.db.execute(
            "SELECT id,body FROM raw WHERE id IN (%s) AND deleted_at IS NULL"
            % ",".join("?" * len(members)), members) if m["body"]]
        if not alive:
            continue
        out.append({"id": r["id"], "scope": r["scope_key"], "slots": slots,
                    "var": var, "members": members, "bodies": alive[:8],
                    "support": int(r["support"] or 0),
                    "counter": int(r["counter"] or 0),
                    "parent": r["parent_id"],
                    "confidence": float(r["confidence"] or 0.0)})
    return out


def _rejected(k, days: int = 30) -> set[str]:
    """近 30 天被拒 ≥2 次的 schema —— 学会"这件事先别想了"。"""
    cutoff = (_dt(now()) - timedelta(days=days)).isoformat(timespec="seconds")
    cnt: dict[str, int] = {}
    for r in k.db.execute(
            "SELECT parents FROM hypothesis WHERE status='rejected' AND created_at>=?",
            (cutoff,)):
        try:
            for pid in json.loads(r["parents"] or "[]")[1:]:
                cnt[pid] = cnt.get(pid, 0) + 1
        except (ValueError, TypeError):
            continue
    return {p for p, n in cnt.items() if n >= 2}


def breadth(k) -> int:
    """1=近联想（同 schema 内换值）；2=远联想（跨 schema 取同槽值）。

    由预算余量和情绪决定：想法也要有生理约束，不然"发散"就只是参数。
    """
    from . import budget
    b = budget.budget(k)
    rem = b["remaining"] / max(1e-6, b["cap"])
    mood = float(k.mood().get("valence", 0.0))
    return 2 if rem > 0.5 and mood > -0.15 else 1


def _compatible(a: str, b: str) -> bool:
    """类型一致：数字换数字；多字词保留词尾（"周会"不能换成"预算"）。

    第二条是廉价的表面守卫：没有词性标注，但词尾相同能挡掉大部分"预算会→预算"
    这种半截话。实测不加它，生成里会混进"星火 预算 提前交付 5 万"。
    """
    if a.isdigit() != b.isdigit():
        return False
    if a == b:
        return False
    if len(a) > 1 and len(b) > 1 and a[-1] != b[-1]:
        return False
    return True


def _compatible_relaxed(a: str, b: str) -> bool:
    """松弛版兼容（批 2；Ohlsson RCT 约束松弛）：词尾守卫豁免一次，
    数字类型门保留——"香港→纽约"放行，"300万→纽约"仍挡。
    纯放开=词语拼贴（模块注释实测），松弛必须只松"表征锁"不松"类型锚"。"""
    if a.isdigit() != b.isdigit():
        return False
    return a != b


def _open_terms(k) -> set[str]:
    """未结目标 + 未结预测的词 —— usefulness 的依据（能不能帮上正在悬着的事）。"""
    out: set[str] = set()
    for r in k.db.execute(
            "SELECT what FROM intent WHERE done_at IS NULL AND cancelled_at IS NULL"):
        out |= set(tokenize(r["what"] or ""))
    for r in k.db.execute("SELECT claim FROM prediction WHERE status='open'"):
        out |= set(tokenize(r["claim"] or ""))
    return out


def _evaluate(k, body: str, cat: dict, pool_vecs: list, open_terms: set[str]) -> dict:
    """独立评估器。只看结果，不看生成过程 —— 生成器不许给自己打分。"""
    toks = tokenize(body)
    if not toks:
        return {"novelty": 0.0, "plausibility": 0.0, "usefulness": 0.0, "score": 0.0}
    v = k._embed(body)
    novelty = 1.0 - max((float(cosine(v, x)) for x in pool_vecs), default=0.0)
    vocab = set(cat["slots"].get("fixed") or {})
    for vs in cat["var"].values():
        vocab |= set(vs)
    plaus = sum(1 for t in toks if t in vocab) / len(toks)
    useful = min(1.0, len(set(toks) & open_terms) / 3.0)
    score = 0.45 * novelty + 0.35 * plaus + 0.20 * useful
    # vec 随评估返回（批 2）：MMR 选择要用——别算两遍。
    return {"novelty": round(novelty, 3), "plausibility": round(plaus, 3),
            "usefulness": round(useful, 3), "score": round(score, 3), "vec": v}


def generate(k, n: int = N_KEEP, *, breadth_level: int | None = None,
             evaluator=None, seed: int = 0, dry_run: bool = False,
             roam: bool = False) -> dict:
    """生成 → 评估 → 只留 n 条进候选池。库里没有的句子才算生成成功。

    evaluator 可替换（测试用负对照：换成"全给满分"应显著降低 plausibility）。
    dry_run=True 只算不写（`voice` 的"联想"用：说话不该往候选池里扔垃圾）。
    roam=True（批 2）：重放/漫游候选——豁免词表门（score<=0 不杀；16 扫 0 留的
    凶手之一）。生成端自由、检验端集权：豁免的候选照样带 parents 可反查。
    开关（批 2）：diverge.mmr=双槽变异+MMR+父图式配额；diverge.relax=impasse
    约束松弛（fixed→var 解冻 + 反例 schema 降层重构）。
    """
    cats = _catalog(k)
    if not cats:
        return {"skipped": "还没有可用的图式（先跑 abstract）"}
    open_n = 0 if dry_run else k.db.execute(
        "SELECT count(*) FROM hypothesis WHERE status='candidate' AND expires_at > ?",
        (now(),)).fetchone()[0]
    if open_n >= N_KEEP:
        return {"skipped": f"候选池已满（{open_n} 个未裁决）", "kept": 0}

    lvl = breadth_level if breadth_level is not None else breadth(k)
    banned = _rejected(k)
    terms = _open_terms(k)
    existing = {r["body"] for r in k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL")}
    pool = [k._embed(r["body"]) for r in k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL ORDER BY captured_at DESC LIMIT 60")]
    rng = random.Random(seed or int(_dt(now()).timestamp()))
    ev = evaluator or _evaluate
    # MMR 多样性 + impasse 松弛无条件（2026-11-29 转正，两开关已删）：
    # 确定性模板+最优排序=必然坍缩（论点唯一率 3.4% vs 人类 65%），是病要治。
    mmr_on = True
    relax_on = True
    impasse_keys: set[str] = set()
    if relax_on:
        # impasse 键形如 "impasse:schema:<id>"（agenda target）或
        # "impasse:schema:<scope_key>"（_pick_cluster）——两种形态都归一：
        # 带前缀整串 + 去种类前缀的裸 id/scope 都入集合（评测教训：前缀不归一
        # =松弛永远不触发，探针 0/16 的共犯之一）。
        for r in k.db.execute("SELECT k FROM kv WHERE k LIKE 'impasse:%'"):
            s = r["k"][len("impasse:"):]
            impasse_keys.add(s)
            impasse_keys.add(s.split(":", 1)[-1])
    restructure: list[dict] = []

    cands, seen = [], set()
    for cat in cats:
        if cat["id"] in banned:
            continue
        # 远联想：同槽值可以从别的 schema 借
        donors = {c: [v for o in cats if o["id"] != cat["id"]
                      for v in o["var"].get(c, [])] for c in cat["var"]} if lvl >= 2 else {}
        # 批 2 约束松弛（Ohlsson RCT）：只有 impasse 的 schema 解锁——
        # 卡住的时刻是重构的前提。两种松弛互补：
        # (a) fixed→var 解冻：body 里的 fixed 词也成为替换点，新值从**别的
        #     schema 的 fixed 池**借（跳出"这两条链是两回事"的错误框）；
        # (b) 反例降层重构：反例占比 ≥0.4 = 表征本身错了，换词救不了，
        #     交回 abstraction.split 换表征（槽位替换只是更大的搜索空间）。
        relaxed = relax_on and (cat["id"] in impasse_keys
                                or cat["scope"] in impasse_keys)
        if relaxed and cat["counter"] / max(1, cat["support"] + cat["counter"]) >= 0.4:
            restructure.append({"schema": cat["id"], "scope": cat["scope"],
                                "why": f"反例 {cat['counter']}/{cat['support'] + cat['counter']}"
                                       f"，表征需重构（降层拆分）"})
            continue
        fixed_pool = [t for o in cats if o["id"] != cat["id"]
                      for t in (o["slots"].get("fixed") or [])] if relaxed else []
        own_fixed = set(cat["slots"].get("fixed") or [])
        for body in cat["bodies"]:
            toks = tokenize(body)
            hits = [(ctx, t) for ctx, values in cat["var"].items()
                    for t in toks if t in values]
            if relaxed:
                # 解冻点：body 里出现且存在于任一 fixed 池的词（自己的或他者的）
                hits += [(None, t) for t in toks
                         if t in own_fixed or t in set(fixed_pool)]
            if not hits:
                continue
            # 单槽（老行为）+ 双槽联合变异（批 2 反坍缩：确定性坍缩的根因
            # 之一是"每条 body 只换第一个命中的词"——两槽联合打开组合空间）
            combos = [(h,) for h in hits]
            if mmr_on and len(hits) >= 2:
                combos += [(hits[i], hits[j]) for i in range(len(hits))
                           for j in range(i + 1, len(hits))]
            for combo in combos:
                reps, used, ok = [], set(), True
                for ctx, old in combo:
                    if old in used:
                        ok = False
                        break
                    used.add(old)
                    if ctx is None:
                        choices = [v for v in fixed_pool
                                   if _compatible_relaxed(old, v)]
                    else:
                        choices = [v for v in (cat["var"].get(ctx) or [])
                                   if _compatible(old, v)]
                        if lvl >= 2:
                            choices += [v for v in donors.get(ctx, [])
                                        if _compatible(old, v)]
                    if not choices:
                        ok = False
                        break
                    reps.append((old, rng.choice(choices)))
                if not ok:
                    continue
                new_body = body
                for old, nv in reps:
                    new_body = new_body.replace(old, nv, 1)
                if new_body == body or new_body in existing or sha_full(new_body) in seen:
                    continue
                seen.add(sha_full(new_body))
                m = ev(k, new_body, cat, pool, terms)
                if not roam and m["score"] <= 0:
                    continue
                cands.append({"body": new_body, "old": reps[0][0], "new": reps[0][1],
                              "reps": [(o, w) for o, w in reps],
                              **{kk: vv for kk, vv in m.items() if kk != "vec"},
                              "vec": m.get("vec"), "schema": cat["id"],
                              "scope": cat["scope"], "raw": cat["members"][0],
                              "parent": cat.get("parent")})

    cands.sort(key=lambda x: (-x["score"], x["body"]))
    t = now()
    exp = (_dt(t) + timedelta(days=7)).isoformat(timespec="seconds")
    quota = max(0, n - open_n)
    if mmr_on:
        # MMR 选择（批 2；Avoidance Decoding 的离线版）：最高分必入，其后与
        # 已选 cosine ≥ gate 的丢弃——多样性必须来自结构，不来自字面。
        # 确定性模板+最优排序=必然坍缩（业界：论点唯一率 3.4% vs 人类 65%）。
        # gate 可调（diverge.mmr_gate，默认 0.85）：实测 BGE 同模板句 0.84——
        # 0.7 会连跨槽变体一起杀；0.85 仍杀掉真近重复（数字互换 0.98+）。
        mmr_gate = 0.85
        try:
            mmr_gate = float(k.kv_get("diverge.mmr_gate", "0.85"))
        except (TypeError, ValueError):
            pass
        kept = []
        for c in cands:
            if len(kept) >= quota:
                break
            v = c.get("vec")
            if v and kept:
                sims = [cosine(v, kp["vec"]) for kp in kept if kp.get("vec")]
                if sims and max(sims) >= mmr_gate:
                    continue
            kept.append(c)
        # 父图式分层配额（SimpleStrat）：至少一条来自远层——
        # kept 全属同一 parent 时，用其它 parent 的最高分候选补位。
        if kept and quota >= 2:
            ps = {kp.get("parent") for kp in kept}
            if len(ps) == 1:
                for c in cands:
                    if c.get("parent") not in ps and c not in kept:
                        kept[-1] = c
                        break
    else:
        kept = cands[:quota]
    created = []
    for c in kept:
        hid = sha_full(c["body"] + c["schema"])[:16]
        if not dry_run:
            k.db.execute(
                "INSERT OR IGNORE INTO hypothesis(id,claim,parents,score,status,"
                "created_at,expires_at) VALUES(?,?,?,?,'candidate',?,?)",
                (hid, c["body"], json.dumps([c["raw"], c["schema"]]),
                 c["score"], t, exp))
        created.append({"id": hid, "claim": c["body"], "score": c["score"],
                        "raw": c["raw"], "schema_id": c["schema"],
                        "replace": " & ".join(f"{o}→{w}" for o, w in c["reps"]),
                        "novelty": c["novelty"], "plausibility": c["plausibility"],
                        "usefulness": c["usefulness"], "schema": c["scope"],
                        "parent": c.get("parent")})
    return {"scanned": sum(len(c["bodies"]) for c in cats), "kept": len(created),
            "breadth": lvl, "created": created, "restructure": restructure,
            "avg_plausibility": round(
                sum(c["plausibility"] for c in created) / len(created), 3)
            if created else 0.0}
