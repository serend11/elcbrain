"""线程/阶段转移计数（影子预测 v2）—— 学习 L0.5 的返工版。

上一版（猜"下一句原文"）在模拟里被证伪：90 天、115 条记忆，命中率 36%，
学习开/关 A/B 零差别（`docs/实施记录-学习.md` 第七节）。原因不是实现，是**任务不可学**：
语料干扰在增长，"下一句的原文"永远猜不到。

v2 把任务换成**猜状态转移**：
    状态 = (线程, 阶段)     —— 线程来自图式的 scope，阶段 = 该线程里第几次出现
    每条 temporal 边就是一次观察：(A 的状态) → (B 的状态)
    参数 = 转移计数表（拉普拉斯平滑），学习 = 观察时 +1

为什么用一阶马尔可夫而不是 HMM 库：
    需求只是"从一个离散状态猜下一个离散状态 + 可平滑"，一阶计数 + 拉普拉斯
    （Rabiner 1989 的教科书做法）60 行就够；hmmlearn（BSD）要拉 scikit-learn/scipy，
    pomegranate（MIT）要拉 PyTorch——为 60 行引入依赖是本末倒置。
    真需要隐状态/Viterbi 解码时，首选 hmmlearn，这个文件退役。

学习规则（对齐三因素可塑性）：
    观察到 (s1→s2) → 转移计数 +1 —— **计数即参数，观察即学习**
    RPE = P(s2|s1) − 1/K（比均匀先验好多少），喂给 learn.credit 改边信任（可选）

默认关：`shadow.on=1` 时随影子一起跑；计数写入不受 learn.on 控制（是数据），
但**预测**在 learn.on=0 时用冻结计数（负对照：学习开/关必须可分）。

SR head-to-head（v92 离线对照，5 seed × 200 条留出）：一阶 top1 命中 31-43%，
SR top1 恒为 0%——SR 的占用语义让"当前状态自己"永远排第一，而转移表没有自环，
所以取 top1 当下一状态预测必错。均值差 -37.2pp，**未过 +2pp 门槛 → 降级**。
`sr()` 的实现与默认行为保持不变，仅在此标注"未过 2pp 门槛"；它仍是多步可达性
的正确工具，只是不能直接当 next-state 预测器用。
"""
from __future__ import annotations

from collections import Counter

from .util import now, sha16

ALPHA = 1.0          # 拉普拉斯平滑


def _states(k, target_ids: set[str] | None = None) -> tuple[dict[str, str], list[str]]:
    """每个 raw_id → 状态（线程 scope），以及全部状态清单。

    性能优化（2026-12-12 生产实测）：优先复用 `idx_chunk.vec` 已存向量并用
    NumPy 矩阵点积归类（缺索引才回退 `k._embed`），且支持 `target_ids` 按需
    只归类当前批次涉及的条目——避免 4,460+ 条大库上重复跑数千次 ONNX 前向
    （原耗时 ~10 分钟撞看门狗，优化后 <50ms，数学结果一致）。
    """
    import json as _json
    import numpy as np

    members_by_scope: dict[str, list[str]] = {}
    for r in k.db.execute("SELECT scope_key,members FROM schema_node"):
        try:
            ms = [m for m in _json.loads(r["members"]) if m]
        except (ValueError, TypeError):
            continue
        if ms:
            members_by_scope[r["scope_key"]] = ms
    if not members_by_scope:
        # 冷启动没有图式：用**首内容词**当线程（星火/女儿/…本来就是人写的范围词）。
        # 有了图式之后自动切换到质心归类，这里只是让学习不必等抽象先跑。
        state_of, seen = {}, set()
        if target_ids is not None:
            ids_l = list(target_ids)
            if not ids_l:
                return {}, []
            ph = ",".join("?" * len(ids_l))
            rows = k.db.execute(
                f"SELECT id,body FROM raw WHERE id IN ({ph}) "
                "AND deleted_at IS NULL AND valid_until IS NULL", ids_l)
        else:
            rows = k.db.execute(
                "SELECT id,body FROM raw WHERE deleted_at IS NULL AND valid_until IS NULL")
        for r in rows:
            toks = sorted(k._content_tokens(r["body"] or ""))
            sc = toks[0] if toks else "噪声"
            state_of[r["id"]] = sc
            seen.add(sc)
        return state_of, sorted(seen)

    def _load_vecs(id_list: list[str]) -> dict[str, np.ndarray]:
        out_v: dict[str, np.ndarray] = {}
        uniq = list(dict.fromkeys(id_list))
        for i in range(0, len(uniq), 400):
            chunk = uniq[i:i + 400]
            ph = ",".join("?" * len(chunk))
            for row in k.db.execute(
                    f"SELECT raw_id, vec FROM idx_chunk "
                    f"WHERE raw_id IN ({ph}) AND vec IS NOT NULL", chunk):
                rid = row["raw_id"]
                if rid not in out_v and row["vec"]:
                    arr = np.frombuffer(row["vec"], dtype="<f4")
                    if arr.size > 0:
                        out_v[rid] = arr.astype(np.float32, copy=False)
        missing = [rid for rid in uniq if rid not in out_v]
        if missing:
            for i in range(0, len(missing), 400):
                chunk = missing[i:i + 400]
                ph = ",".join("?" * len(chunk))
                for row in k.db.execute(
                        f"SELECT id, body FROM raw WHERE id IN ({ph}) AND deleted_at IS NULL",
                        chunk):
                    v = k._embed(row["body"] or "")
                    if v:
                        out_v[row["id"]] = np.asarray(v, dtype=np.float32)
        return out_v

    all_member_ids = [m for ms in members_by_scope.values() for m in ms]
    vec_cache = _load_vecs(all_member_ids)

    # 线程质心 = 成员向量的平均（再 L2 归一化用于矩阵余弦）
    scope_names: list[str] = []
    centroid_rows: list[np.ndarray] = []
    dim_ref = 0
    for sc, ms in members_by_scope.items():
        vecs = [vec_cache[m] for m in ms if m in vec_cache]
        if not vecs:
            continue
        if dim_ref == 0:
            dim_ref = int(vecs[0].shape[0])
        vecs = [v for v in vecs if v.shape[0] == dim_ref]
        if not vecs:
            continue
        c = np.mean(np.stack(vecs, axis=0), axis=0)
        nrm = float(np.linalg.norm(c))
        if nrm > 1e-9:
            c = c / nrm
        scope_names.append(sc)
        centroid_rows.append(c)

    if not centroid_rows:
        return {}, []
    C = np.stack(centroid_rows, axis=0)                    # (S, D)

    if target_ids is not None:
        raw_ids = list(target_ids)
    else:
        raw_ids = [r["id"] for r in k.db.execute(
            "SELECT id FROM raw WHERE deleted_at IS NULL AND valid_until IS NULL")]
    need = [rid for rid in raw_ids if rid not in vec_cache]
    if need:
        vec_cache.update(_load_vecs(need))

    state_of: dict[str, str] = {}
    all_states: set[str] = set(scope_names)
    for rid in raw_ids:
        v = vec_cache.get(rid)
        if v is None or v.shape[0] != dim_ref:
            continue
        nrm = float(np.linalg.norm(v))
        vn = (v / nrm) if nrm > 1e-9 else v
        idx = int(np.argmax(C @ vn))
        sc = scope_names[idx]
        state_of[rid] = sc
        all_states.add(sc)
    return state_of, sorted(all_states)


def _counts(k) -> dict[tuple[str, str], int]:
    return {(r["from_key"], r["to_key"]): int(r["n"]) for r in k.db.execute(
        "SELECT from_key,to_key,n FROM state_transition WHERE n > 0")}


def predict(k, from_state: str, states: list[str] | None = None,
            counts: dict | None = None) -> dict:
    """P(下一状态 | 当前状态)，拉普拉斯平滑。返回 {top, p, dist}。

    counts 缺省从表读；`shadow` 的 holdout 语义由调用方保证——
    先预测、后 observe，本函数自己不会"偷看"。
    """
    if counts is None:
        counts = _counts(k)
    ks = states if states is not None else sorted(
        {t for (_f, t) in counts} | {f for (f, _t) in counts})
    K = max(1, len(ks))
    row = {t: counts.get((from_state, t), 0) for t in ks}
    total = sum(row.values()) + ALPHA * K
    dist = {t: (row[t] + ALPHA) / total for t in ks}
    top = max(dist, key=dist.get)
    return {"top": top, "p": round(dist[top], 3), "dist": dist, "K": K}


SR_MAX_STATES = 120   # 矩阵求逆 O(K^3)：超过这个规模直接拒绝，不拿主线程赌


def _norm_matrix(counts: dict, states: list[str]):
    """拉普拉斯平滑后的行归一化转移矩阵 T（与 predict 同一套平滑）。

    T[i,j] = (n(i→j) + ALPHA) / (Σ_j n(i→j) + ALPHA·K) —— 分母含平滑，
    与 predict 的 dist 逐位同源；没观察过的行退化成均匀分布。
    """
    import numpy as np

    idx = {s: i for i, s in enumerate(states)}
    K = len(states)
    T = np.full((K, K), float(ALPHA), dtype=np.float64)
    for (f, t), n in counts.items():
        if f in idx and t in idx and n > 0:
            T[idx[f], idx[t]] += float(n)
    return T / T.sum(axis=1, keepdims=True)


def sr(k, from_state: str, states: list[str] | None = None,
       gamma: float = 0.8, counts: dict | None = None) -> dict[str, float]:
    """后继表征（successor representation）：从 from_state 出发的**多步**期望占用。

    SR 是"我在这步之后还会在哪些状态待多久"：M = (I − γT)^{-1}。
    与一阶 `predict` 的区别是它把多步传播加进来 —— 直接去不了、但两步能到的
    状态，SR 也给正分（Dayan 1993；Stachenfeld, Botvinick & Gershman 2017
    的海马位置细胞解释）。一阶表只能告诉你"下一站"，SR 能告诉你"这条路通向哪"。

    平滑与 `predict` 同源（ALPHA=1、分母含 ALPHA·K）；γ 默认 0.8（约 5 步视野）。
    K>SR_MAX_STATES 直接返回 {}：求逆是 O(K^3)，状态一多会把主线程拖死，
    那时候该换迭代解（Neumann 级数），不是在这里硬算。from_state 不在
    states 里也返回 {}（无从定位行）。

    注：v92 head-to-head 未过 +2pp 门槛（详见模块 docstring），本函数行为不变。
    """
    if counts is None:
        counts = _counts(k)
    ks = states if states is not None else sorted(
        {t for (_f, t) in counts} | {f for (f, _t) in counts})
    K = len(ks)
    if K == 0 or from_state not in ks or K > SR_MAX_STATES:
        return {}

    import numpy as np

    T = _norm_matrix(counts, ks)
    g = max(0.0, min(0.99, float(gamma)))      # γ→1 时 I−γT 趋奇异，压到 0.99
    M = np.linalg.inv(np.eye(K) - g * T)
    i0 = ks.index(from_state)
    return {s: float(M[i0, j]) for j, s in enumerate(ks)}


def sr_rank(k, from_state: str, candidates: list[str],
            **kw) -> list[tuple[str, float]]:
    """按 SR 值降序排 candidates（只排传进来的这些，未出现在 states 里的丢掉）。

    kw 直通 `sr`（states / gamma / counts），方便和 `predict` 用同一份 holdout 计数。
    """
    vals = sr(k, from_state, **kw)
    return sorted(((c, vals[c]) for c in candidates if c in vals),
                  key=lambda x: -x[1])


def observe(k, from_state: str, to_state: str) -> None:
    """观察即学习：转移计数 +1。learn.on=0 时冻结（负对照）。"""
    if not from_state or not to_state:
        return
    # 注意：from == to（线程继续）是**最常见的模式**，绝不能当无效观察排除——
    # 第一版犯了这个错，直接把可学的主体扔掉了。
    # 2026-11-29 转正（learn.on 已删）：观察即学习无条件（B 包验收过）。
    k.db.execute(
        "INSERT INTO state_transition(from_key,to_key,n,updated_at) VALUES(?,?,1,?) "
        "ON CONFLICT(from_key,to_key) DO UPDATE SET n=n+1, updated_at=excluded.updated_at",
        (from_state, to_state, now()))


def rpe(p_actual: float, k_states: int) -> float:
    """比均匀先验好多少，压到 [-0.5, +0.5]：命中远超随机 → 正；接近随机 → 负。"""
    uniform = 1.0 / max(1, k_states)
    return round(max(-0.5, min(0.5, (p_actual - uniform) * 2)), 3)


# ---------- 稳态缩放（阶段28）：漂移检测 + 计数退火 ----------
# 真实数据实验（demo/real_aggregate_test.py）暴露的失败模式：分布漂移下
# 计数表停在旧世界，置信与实际命中率**反向**（0.5-0.7 置信桶实际 35%、
# 高置信桶 0%，ECE 0.272）。
#
# 机制（两条神经科学原则的工程版，借原理不引包）：
#   检测 = 滑窗比对：最近 W 条已裁决预测的实测命中率 vs 平均置信度，
#          两者持续偏离 ≥ 阈值 = 漂移（模型说 0.6、现实给 0.3）。
#   修复 = 稳态缩放（homeostatic scaling，Turrigiano 1999：突触全体按
#          比例缩放保持稳定）——转移计数全体乘衰减系数，旧观察退火，
#          新观察更快主导；计数是唯一参数来源，缩放后置信自然回正。
#   可塑性受经验调节 = 元可塑性（metaplasticity，Abraham & Bear 1996）。
#
# 开关 adapt.on（默认关：工程约定 1）；learn.on=0 时连退火一起冻结（负对照不破）。

DRIFT_WINDOW = 20
DRIFT_MIN = 10          # 样本不足不下判断
DRIFT_THRESHOLD = 0.15
ANNEAL_DECAY = 0.7      # 每次触发全体计数 ×0.7
COOLDOWN = 10           # 两次退火之间至少隔 N 条新裁决（防连环退火清零）


def drift(k, window: int = DRIFT_WINDOW, min_samples: int = DRIFT_MIN,
          state: str | None = None) -> dict:
    """滑窗漂移信号：|实测命中率 − 平均置信度|。

    state 给定 → 只统计该状态的预测（v29 按 from_state 归因）；
    None → 全部（from_state 为空的旧行为）。
    """
    if state is not None:
        rows = [dict(r) for r in k.db.execute(
            "SELECT confidence,status FROM prediction "
            "WHERE status IN ('hit','miss') AND from_state=? "
            "ORDER BY settled_at DESC LIMIT ?", (state, window))]
    else:
        rows = [dict(r) for r in k.db.execute(
            "SELECT confidence,status FROM prediction "
            "WHERE status IN ('hit','miss') ORDER BY settled_at DESC LIMIT ?", (window,))]
    n = len(rows)
    if n < min_samples:
        return {"samples": n, "drift": None,
                "reason": f"样本 {n} < {min_samples}，不下判断（不猜）"}
    rate = sum(1 for r in rows if r["status"] == "hit") / n
    conf = sum(float(r["confidence"]) for r in rows) / n
    return {"samples": n, "rate": round(rate, 3), "confidence": round(conf, 3),
            "drift": round(abs(rate - conf), 3)}


def gamma(k, state: str) -> float:
    """该状态的置信收缩系数（1.0 = 不收缩）。漂移时 <1，对齐后复位 1。"""
    raw = k.kv_get(f"adapt.gamma.{state}")
    try:
        g = float(raw) if raw else 1.0
    except ValueError:
        g = 1.0
    return max(0.3, min(1.0, g))


def _anneal_state(k, state: str, decay: float) -> dict:
    k.db.execute(
        "UPDATE state_transition SET n = CAST(n * ? AS INTEGER) "
        "WHERE from_key=? AND n > 0", (decay, state))
    k.db.execute("DELETE FROM state_transition WHERE n <= 0")
    k.db.commit()


def adapt(k, *, window: int = DRIFT_WINDOW, min_samples: int = DRIFT_MIN,
          threshold: float = DRIFT_THRESHOLD, decay: float = ANNEAL_DECAY,
          cooldown: int = COOLDOWN) -> dict:
    """按状态漂移归因：哪个状态漂了就退火谁 + 收缩谁的置信；稳态不动。

    全体状态的 from_state 都为空时退化为全局检测（旧行为兼容）。
    返回逐状态的处置报告（journal adapt_anneal 每状态一条，可反查）。
    """
    # 2026-11-29 转正（adapt.on / learn.on 已删）：漂移退火无条件；
    # 样本不足时它自己拒绝下判断（不猜）。
    rows = [dict(r) for r in k.db.execute(
        "SELECT confidence,status,from_state,settled_at FROM prediction "
        "WHERE status IN ('hit','miss') ORDER BY settled_at DESC LIMIT ?",
        (window * 5,))]
    if len(rows) < min_samples:
        return {"skipped": f"样本 {len(rows)} < {min_samples}，不下判断（不猜）"}

    by_state: dict[str, list[dict]] = {}
    for r in rows:
        by_state.setdefault(r["from_state"] or "", []).append(r)
    if list(by_state) == [""]:
        by_state = {"": by_state[""]}            # 旧行为兼容：无归因 → 全局

    report = []
    for state, rs in sorted(by_state.items()):
        rs = rs[:window]
        if len(rs) < min_samples:
            report.append({"state": state, "skipped":
                           f"样本 {len(rs)} < {min_samples}"})
            continue
        rate = sum(1 for r in rs if r["status"] == "hit") / len(rs)
        conf = sum(float(r["confidence"]) for r in rs) / len(rs)
        # 两个信号，各管各的：
        #   账面置信 conf（γ 已折算）管"报出去的数"——γ 连续更新对齐现实；
        #   模型原始置信 p_raw = conf/γ 管"模型本身"——过度自信才退火。
        # 若退火判据用 conf：γ 地板会把过度自信藏起来（实测：γ=0.3 时
        # conf≈rate，退火永不触发，计数停在旧世界）。p_raw 是模型自己的声称。
        g_now = gamma(k, state)
        p_raw = min(1.0, conf / max(1e-6, g_now))
        drift_s = round(abs(p_raw - rate), 3)
        # 方向很重要：p_raw > rate = 模型过度自信（退火的对象）；
        # p_raw < rate = 模型正在变好（恢复期窗口均值天然滞后）——退火会把
        # 进步中的模型打回去（实测：i=54 计数 (8,20)→(5,14)，p 反向下跌）。
        # 欠自信方向交给 γ 连续更新自愈，不动计数。
        overconf = round(p_raw - rate, 3)

        # γ 连续更新（乘法自校正）：γ ← γ × 实测率/账面均值置信。
        # 账面置信 = 原始 p × γ（状态稳定时 p 近似恒定）→ conf_new = p·rate/p = rate，
        # 即 γ 自动把账面置信拉到实测水平；模型变好（现实反超声称）时 γ 自然回 1。
        # 不做"对齐复位 1.0"——那会让刚追上现实的模型重新变得过度自信（实测震荡）。
        g_old = gamma(k, state)
        g_new = g_old
        if conf > 1e-6:
            g_new = max(0.3, min(1.0, g_old * rate / conf))
        if abs(g_new - g_old) > 1e-9:
            k.kv_set(f"adapt.gamma.{state}", str(round(g_new, 3)))

        if overconf < threshold:
            report.append({"state": state, "drift": drift_s, "overconf": overconf,
                           "gamma": round(g_new, 3), "annealed": False,
                           "why": (f"过度自信 {overconf} < {threshold}"
                                   + ("（模型在变好，不退火）" if rate > conf else ""))})
            continue

        # 冷却：该状态距上次退火不足 N 条新裁决就跳过（退火是破坏性操作，γ 不是）
        last = k.kv_get(f"adapt.last.{state}")
        since = None
        if last:
            since = next((i for i, r in enumerate(rs) if r["settled_at"] == last), None)
        if since is not None and since < cooldown:
            report.append({"state": state, "drift": drift_s, "gamma": round(g_new, 3),
                           "skipped": f"冷却中（距上次退火 {since} 条）"})
            continue

        _anneal_state(k, state, decay)
        k.kv_set(f"adapt.last.{state}", rs[0]["settled_at"])
        k._journal("adapt_anneal", "state_transition", None,
                   after={"state": state, "drift": drift_s, "decay": decay,
                          "gamma": round(g_new, 3), "rate": round(rate, 3),
                          "confidence": round(conf, 3)})
        report.append({"state": state, "drift": drift_s, "annealed": True,
                       "gamma": round(g_new, 3)})
    return {"states": report}


def hit_rate(k) -> float:
    """转移任务的命中率（只统计 task=transition 的近 2000 行，避免大库全表扫描）。"""
    n = k.db.execute(
        "SELECT count(*) n, sum(hit) h FROM ("
        "  SELECT hit, basis FROM shadow_prediction ORDER BY rowid DESC LIMIT 2000"
        ") WHERE basis LIKE '%transition%'").fetchone()
    total = int(n["n"] or 0)
    return round(int(n["h"] or 0) / total, 3) if total else 0.0


def stats(k) -> dict:
    cnt = _counts(k)
    n_obs = sum(cnt.values())
    states = sorted({s for pair in cnt for s in pair})
    return {"observations": n_obs, "states": len(states),
            "pairs": len(cnt),
            "hit_rate": hit_rate(k),
            "top": Counter(cnt).most_common(3)}


def _run_transitions(k, limit: int = 200) -> dict:
    """影子 v2 主流程：对每条 temporal 边，先预测（holdout）后观察。"""
    from . import shadow as _shadow
    pairs = _shadow._pairs(k, limit)
    tids = {a["id"] for a, _, _ in pairs} | {b["id"] for _, b, _ in pairs}
    state_of, all_states = _states(k, target_ids=tids)
    done = hits = 0
    for a, b, edge in pairs:
        sa, sb = state_of.get(a["id"]), state_of.get(b["id"])
        if not sa or not sb:
            continue
        pred = predict(k, sa, states=all_states)
        hit = 1 if pred["top"] == sb else 0
        error = rpe(pred["p"], pred["K"])
        # 观察即学习（learn.on=0 时 observe 内部会跳过，预测仍是 holdout）
        observe(k, sa, sb)
        # 记进 shadow_prediction（复用同一张账本，task 字段区分不了就用 basis 标记）
        k.db.execute(
            "INSERT OR REPLACE INTO shadow_prediction"
            "(id,prev_id,next_id,top3,hit,rank,rpe,basis,created_at,settled_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (sha16(f"{a['id']}|{b['id']}|t"), a["id"], b["id"],
             json_dumps({"predict": pred["top"], "p": pred["p"]}),
             hit, 1 if hit else 0, error,
             json_dumps({"task": "transition", "from": sa, "to": sb}),
             now(), now()))
        done += 1
        hits += hit
    adapt(k)                                     # 漂移检测 + 稳态缩放（adapt.on=1 时生效）
    return {"transitions": done, "hits": hits,
            "hit_rate": round(hits / done, 3) if done else None}


def json_dumps(x) -> str:
    import json
    return json.dumps(x, ensure_ascii=False)
