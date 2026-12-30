#!/usr/bin/env python3
"""规模演进 E0 · 三类标尺：容量 / 标度 / 学习（2026-11-28）。

口径来自 docs/报告-规模演进压缩评审与最终方案-2026-11-28.md §7 E0：
「容量（N 对关联 + 干扰 + 线索损坏 10/30/50%）、标度（边数 10³–10⁶）、
学习（接 B1 harness）」，外加两条阴性对照。

为什么要这三把尺：E1 的联想层要改结构（容量控制、写入点），改之前得先有
「改之前是多少」的数字，否则「优于 E0 基线」是一句没法核对的话。
只量不改：本脚本不动 core/，两条阴性对照靠进程内 monkeypatch。

① 容量（三条臂，同一任务：N 对「线索→目标」+ N 条干扰，探针 = 坏线索）
   · kernel_bge / kernel_hash：内核自己就是一条容量曲线。内核里「线索→目标」
     没有单独的边，存的是**对条目**（线索句 + 答案句写进同一条 raw），
     探针用被删掉 p 比例字符的线索句去 recall(k=5)，命中 = 对条目在 top-5。
     所以这两臂量的是「坏线索能不能把对条目捞出来」，不是联想层的容量。
   · assoc_layer：纯 assoc.Layer。线索码/目标码 = code_of(512 维随机向量)，
     双向写入；探针 = corrupt(线索码, p) → complete → 在全部目标码里按
     重叠数取 argmax。报识别率 top-1 与补全保真度（重叠/80）。
   线索/目标/干扰三套词表互不重叠，句子里**不带编号**——带编号的话删字探针
   会把「第12号」删成「第2号」，变成另一条合法线索。
② 标度：(a) sqlite idx_edge 10³–10⁶ 行：库大小 + 邻接查询延迟；
   (b) 联想矩阵 d ∈ {2048, 4096, 8192}：每对写入 / 读出 / 缩放耗时。
③ 学习：dungeon_harness.run × 两条阴性对照（学习率置 0；奖励与动作脱钩）。

用法：
    python3 bench/scale_rulers.py --smoke        # 极小规模，< 60 秒
    python3 bench/scale_rulers.py                # 全量，≤ 10 分钟（超了自动砍）
    python3 bench/scale_rulers.py --ruler capacity
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import statistics
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))
sys.path.insert(0, os.path.join(ROOT, "bench"))

from bench.instruments import assoc as A         # noqa: E402
from mk import embed as E                  # noqa: E402
from mk import tdlearn as TD               # noqa: E402
from mk.kernel import MiniKernel           # noqa: E402
from mk.worlds import dungeon as DG         # noqa: E402
import dungeon_harness as H                 # noqa: E402

PS = (0.1, 0.3, 0.5)          # 线索损坏比例（评审报告 §7 E0 口径）
_T0 = 0.0
_DEADLINE = [float("inf")]
_TOTAL = [555.0]
NOTES: list[str] = []

# ────────────────────────── 词表（三套不共词） ──────────────────────────
# 各 25 个 → 25³ = 15625 种组合，够哈希臂的 10000 对。三套词表**词级**互不
# 重叠；字级有少量共字（银色/银灰、渡口/野渡），那正是真实记忆的干扰形态，不刻意避开。
C_ADJ = ("银色 古铜 潮湿 狭窄 温热 粗糙 透明 沉重 空心 锈蚀 苍白 柔软 易碎 昏暗 "
         "光滑 弯曲 冰冷 褪色 蓬松 尖锐 滚烫 芬芳 无声 斑驳 圆润").split()
C_NOUN = ("茶壶 钥匙 地图 灯笼 绳索 镜子 棋盘 药瓶 书页 罗盘 口琴 木梯 瓷碗 铜铃 "
          "沙漏 折扇 石印 线轴 烟斗 纽扣 竹篓 面具 蜡烛 鱼钩 织机").split()
C_PLACE = ("阁楼 地窖 水井 桥洞 灶台 城墙 磨坊 祠堂 码头 树洞 塔顶 马厩 渡口 窑口 "
           "营帐 石阶 回廊 井台 篱笆 帷幕 山坳 花房 檐下 谷仓 柴房").split()
T_COLOR = ("绯红 墨绿 鹅黄 湛蓝 紫檀 灰白 橙红 靛青 深褐 象牙 雪青 黛绿 姜黄 绀青 "
           "玫红 鸦青 藕荷 秋香 驼色 黛蓝 蜜色 银灰 绛紫 品蓝 玄墨").split()
T_OBJ = ("笛子 印章 梳子 香炉 佛珠 笔洗 砚台 铜锁 玉佩 酒盏 胭脂 篦子 火镰 针线 "
         "药膏 银簪 瓜帽 钱袋 腰带 木簪 布袜 皮鞭 果脯 蜜饯 帐钩").split()
T_PLACE = ("北坡 南岸 东崖 西岭 后山 前庭 左厢 右庑 内苑 外城 高台 低洼 密林 "
           "旷野 孤岛 半山 深涧 野渡 古道 驿站 边墙 旱田 沼泽 峡口 荒原").split()
D_WHO = ("舅舅 表姐 邻居 货郎 铁匠 船夫 郎中 账房 佃户 猎户 绣娘 茶客 盐商 更夫 "
         "车夫 伙计 管家 邮差 屠户 渔婆 长工 婆婆 叔公 妯娌 举人").split()
D_VERB = ("商量 记得 忘记 盘算 打听 答应 推辞 争辩 嘲笑 安慰 埋怨 催促 数落 夸耀 "
          "唠叨 嘀咕 掂量 料理 张罗 应酬 周旋 推托 攀谈 议论 应承").split()
D_THING = ("婚事 收成 房租 债务 学费 路费 税款 年礼 寿宴 庄稼 船票 地契 药方 马料 "
           "菜价 天气 雨水 旱情 瘟疫 生意 官司 科举 赈灾 修河 唱戏").split()
assert len(C_ADJ) == len(C_NOUN) == len(C_PLACE) == 25
assert len(T_COLOR) == len(T_OBJ) == len(T_PLACE) == 25
assert len(D_WHO) == len(D_VERB) == len(D_THING) == 25
_all_words = set(C_ADJ + C_NOUN + C_PLACE + T_COLOR + T_OBJ + T_PLACE + D_WHO + D_VERB + D_THING)
assert len(_all_words) == 225, "三套词表必须词级不重叠，否则线索会直接撞上目标/干扰"
COMBO = 25 * 25 * 25


def _triple(i: int, step: int):
    """第 i 条的词组合。三个乘子都与 5⁶ 互素 ⇒ 前 15625 条组合不重复。"""
    j = (i * step) % COMBO
    return j % 25, (j // 25) % 25, j // 625


def _cue(i: int) -> str:
    a, b, c = _triple(i, 7919)
    return f"{C_ADJ[a]}{C_NOUN[b]}放在{C_PLACE[c]}"


def _target(i: int) -> str:
    a, b, c = _triple(i, 104729)
    return f"{T_COLOR[a]}{T_OBJ[b]}藏在{T_PLACE[c]}"


def _distract(i: int) -> str:
    a, b, c = _triple(i, 15485863)
    return f"杂录：{D_WHO[a]}{D_VERB[b]}{D_THING[c]}"


def _drop_chars(s: str, p: float, rng: random.Random) -> str:
    """坏线索：随机删掉约 p 比例的字符，保住首字（否则可能删空）。"""
    if p <= 0:
        return s
    keep_n = max(1, int(round(len(s) * (1.0 - p))))
    idx = sorted(rng.sample(range(1, len(s)), keep_n - 1)) if keep_n > 1 else []
    return s[0] + "".join(s[i] for i in idx)


def _n50(ns: list, rs: list) -> dict:
    """召回降到 50% 的 N（log N 上线性插值）。全程 ≥50% 报 ">最大 N"。"""
    ln = np.log(np.asarray(ns, dtype=float))
    r = np.asarray(rs, dtype=float)
    below = np.nonzero(r < 0.5)[0]
    if len(below) == 0:
        return {"N50": None, "label": f">{ns[-1]}"}
    i = int(below[0])
    if i == 0:
        return {"N50": None, "label": f"<{ns[0]}"}
    t = (r[i - 1] - 0.5) / max(1e-9, r[i - 1] - r[i])
    return {"N50": round(float(np.exp(ln[i - 1] + t * (ln[i] - ln[i - 1]))), 1),
            "label": None}


def _late() -> bool:
    """过了本臂的时间预算就砍后面的规模点（宁可少一个点，不要跑飞）。"""
    return time.perf_counter() > _DEADLINE[0]


def _budget(sec: float) -> None:
    """本臂时间上限（秒，绝对量）：每个子臂各有硬帽，防止一把尺吃掉全局预算。
    还要给全局截止（_T0+总预算-15s）让路，留出写盘时间。"""
    _DEADLINE[0] = min(time.perf_counter() + sec, _T0 + _TOTAL[0] - 15.0)


# ────────────────────────── ① 容量 ──────────────────────────
def _kernel_arm(name: str, grid: list, n_probe: int) -> dict:
    t0 = time.perf_counter()
    if name == "kernel_bge":
        k = MiniKernel(":memory:")                 # 自动探测：本机是 BGE
    else:
        k = MiniKernel(":memory:", embedder=E.HashingEmbedder())
        k.kv_set("embed.backend", "hashing")       # 与生产库的记法一致
    out = {"embedder": getattr(k._embed, "name", "?"),
           "dim": int(getattr(k._embed, "dim", 0)),
           "distractor_ratio": "1:1（每对配一条无关杂录）",
           "entry": "线索句 + 答案句同存一条 raw；命中 = 该条目在 recall(q,k=5) 的 top-5",
           "rows": [], "truncated_at": None}
    targets: list = []
    prng = random.Random(20261128)
    have = 0
    try:
        for N in grid:
            if _late():
                out["truncated_at"] = N
                NOTES.append(f"capacity/{name}: 时间预算用尽，N={N} 起砍掉")
                break
            enc = []
            for i in range(have, N):               # 增量存：前面的条目留着当干扰
                t = time.perf_counter()
                tid = k.encode(f"线索：{_cue(i)}。答案：{_target(i)}", "user")
                k.index_raw(tid)
                did = k.encode(_distract(i), "user")
                k.index_raw(did)
                enc.append(time.perf_counter() - t)
                targets.append(tid)
            have = N
            sample = sorted(prng.sample(range(N), min(N, n_probe)))
            hits = {p: 0 for p in PS}
            top1 = {p: 0 for p in PS}
            ms = []
            for i in sample:
                cue = _cue(i)
                for p in PS:
                    q = _drop_chars(cue, p, prng)
                    t = time.perf_counter()
                    r = k.recall(q, k=5)
                    ms.append((time.perf_counter() - t) * 1000)
                    ids = [x.get("id") for x in r]
                    hits[p] += int(targets[i] in ids)
                    top1[p] += int(bool(ids) and ids[0] == targets[i])
            n = len(sample)
            row = {
                "N": N, "stored_items": 2 * N, "probes": n,
                "recall@5": {str(int(p * 100)): round(hits[p] / n, 4) for p in PS},
                "top1": {str(int(p * 100)): round(top1[p] / n, 4) for p in PS},
                "recall_ms": round(statistics.median(ms), 2),
                "encode_pair_ms": round(statistics.median(enc) * 1000, 3) if enc else None,
                "N50": {}}
            for c in ("10", "30", "50"):           # 每个损坏比例各自一条曲线
                row["N50"][c] = _n50([r["N"] for r in out["rows"]] + [N],
                                     [r["recall@5"][c] for r in out["rows"]] + [row["recall@5"][c]])
            out["rows"].append(row)
            print(f"  [{name}] N={N} recall@5={row['recall@5']} "
                  f"median={row['recall_ms']}ms N50={row['N50']}", flush=True)
    finally:
        k.close()
        out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


def _codes(V: np.ndarray, k: int = A.K) -> np.ndarray:
    """批量码，与 A.code_of 逐位相同（同投影、同归一、同 top-k），只是把
    4096×512 的投影摊成一次矩阵乘：逐条 0.25ms → 批量 ~0.02ms。
    10 万对要 29 万条码，逐条写要 70 秒，批量只要 6 秒。"""
    P = A._proj(V.shape[1], A.SEED)
    s = V @ P.T
    s /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    return np.sort(np.argpartition(-s, k - 1, axis=1)[:, :k], axis=1).astype(np.int32)


def _assoc_arm(grid: list, n_probe: int) -> dict:
    """纯联想层：容量由填充率决定，不是由向量维数决定。码只存下标，不存向量。"""
    t0 = time.perf_counter()
    ly = A.Layer()
    top = max(grid)
    tc = np.empty((top, A.K), np.int32)           # 目标码：argmax 要全量比
    cc = np.empty((top, A.K), np.int32)           # 线索码：探针要用
    rng = np.random.default_rng(20261128)
    crng = np.random.default_rng(7)
    out = {"entry": "code_of(512维随机向量)，双向 write(gate=1)，不缩放（容量尺不裁剪）",
           "rows": [], "truncated_at": None}
    checked = False
    have = 0
    for N in grid:
        if _late():
            out["truncated_at"] = N
            NOTES.append(f"capacity/assoc_layer: 时间预算用尽，N={N} 起砍掉")
            break
        while have < N:                            # 边生成边写：向量不留在内存
            m = min(2000, N - have)
            V = rng.standard_normal((m, 512), dtype=np.float32)
            Wv = rng.standard_normal((m, 512), dtype=np.float32)
            C, Tt = _codes(V), _codes(Wv)
            if not checked:                        # 批量码必须与 code_of 逐位一致
                checked = True
                ok = all((A.code_of(V[j]) == C[j]).all() and (A.code_of(Wv[j]) == Tt[j]).all()
                         for j in range(3))
                out["codes_batched_equal_checked"] = ok
                if not ok:
                    NOTES.append("capacity/assoc_layer: 批量码与 code_of 不一致，退回逐条")
            for j in range(m):
                if out.get("codes_batched_equal_checked") is False:
                    C[j], Tt[j] = A.code_of(V[j]), A.code_of(Wv[j])
                ly.write(C[j], Tt[j], 1)
                ly.write(Tt[j], C[j], 1)
            cc[have:have + m] = C
            tc[have:have + m] = Tt
            have += m
        sample = crng.choice(N, size=min(N, n_probe), replace=False)
        T = tc[:N]
        top1 = {p: 0 for p in PS}
        fid = {p: 0.0 for p in PS}
        for i in sample:
            for p in PS:
                q = A.corrupt(cc[i], p, crng)
                comp = ly.complete(q, 80)
                if len(comp) == 0:
                    continue
                m = np.zeros(A.D, dtype=bool)
                m[comp] = True
                ov = m[T].sum(axis=1)
                fid[p] += float(ov[i]) / A.K
                top1[p] += int(int(np.argmax(ov)) == i)
        n = len(sample)
        out["rows"].append({
            "N": N, "probes": n, "fill": round(ly.fill(), 4),
            "top1": {str(int(p * 100)): round(top1[p] / n, 4) for p in PS},
            "fidelity": {str(int(p * 100)): round(fid[p] / n, 4) for p in PS}})
        print(f"  [assoc_layer] N={N} fill={ly.fill():.4f} top1={out['rows'][-1]['top1']} "
              f"fidelity={out['rows'][-1]['fidelity']}", flush=True)
    del ly, tc, cc
    if len(out["rows"]) >= 2:                      # 只有一个点就没法插值
        out["N50"] = {}
        for c in ("10", "30", "50"):
            out["N50"]["top1_" + c] = _n50(
                [r["N"] for r in out["rows"]], [r["top1"][c] for r in out["rows"]])
            out["N50"]["fidelity_" + c] = _n50(
                [r["N"] for r in out["rows"]], [r["fidelity"][c] for r in out["rows"]])
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


def ruler_capacity(smoke: bool) -> dict:
    print("① 容量标尺", flush=True)
    n_probe = 20 if smoke else 60
    k = 0.15 if smoke else 1.0
    g = ([50, 150] if smoke else [100, 300, 1000, 3000])
    gh = ([50, 150] if smoke else [100, 300, 1000, 3000])
    ga = ([100, 300, 1000] if smoke else
          [100, 300, 1000, 1800, 3000, 10000, 30000, 100000])
    subs = (("kernel_bge", lambda: _kernel_arm("kernel_bge", g, n_probe)),
            ("kernel_hash", lambda: _kernel_arm("kernel_hash", gh, n_probe)),
            ("assoc_layer", lambda: _assoc_arm(ga, n_probe)))
    caps = {"kernel_bge": 200, "kernel_hash": 170, "assoc_layer": 170}
    out = {}
    for name, fn in subs:
        _budget(caps[name] * k)
        try:
            out[name] = fn()
        except Exception as ex:                    # noqa: BLE001
            out[name] = {"error": f"{type(ex).__name__}: {ex}"}
            NOTES.append(f"capacity/{name}: 异常 {type(ex).__name__}: {ex}")
    return out


# ────────────────────────── ② 标度 ──────────────────────────
_Q = ("SELECT dst, weight FROM idx_edge WHERE src=? AND invalidated_at IS NULL "
      "AND pred IN (?,?) LIMIT 8")


def _sqlite_arm(grid: list, tmpdir: str) -> dict:
    """真实 schema（含 ix_edge_src 部分索引）+ 批量插合成边。每个 N 一个新库。"""
    t0 = time.perf_counter()
    rng = random.Random(20261128)
    rows = []
    for N in grid:
        if _late():
            NOTES.append(f"scaling/sqlite: 时间预算用尽，N={N} 起砍掉")
            break
        path = os.path.join(tmpdir, f"edges_{N}.db")
        k = MiniKernel(path)
        ns = max(1, N // 8)                        # 平均出度 8：接近真实记忆的扇出
        t = time.perf_counter()
        batch = []
        for i in range(N):
            batch.append((f"s{i % ns}", f"d{i}", ("near", "seq", "shares_terms",
                                                   "assoc")[i % 4], 1.0, "2026-11-28"))
            if len(batch) >= 20000:
                k.db.executemany("INSERT INTO idx_edge(src,dst,pred,weight,valid_from) "
                                 "VALUES(?,?,?,?,?)", batch)
                batch = []
        if batch:
            k.db.executemany("INSERT INTO idx_edge(src,dst,pred,weight,valid_from) "
                             "VALUES(?,?,?,?,?)", batch)
        k.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        ins_s = time.perf_counter() - t
        size = os.path.getsize(path) + (
            os.path.getsize(path + "-wal") if os.path.exists(path + "-wal") else 0)
        lat = []
        for _ in range(200):
            s = f"s{rng.randrange(ns)}"
            t = time.perf_counter()
            k.db.execute(_Q, (s, "near", "seq")).fetchall()
            lat.append((time.perf_counter() - t) * 1000)
        plan = " | ".join(str(r[-1]) for r in
                          k.db.execute("EXPLAIN QUERY PLAN " + _Q,
                                       ("s1", "near", "seq")).fetchall())
        k.close()
        row = {"edges": N, "distinct_src": ns, "db_bytes": size,
               "bytes_per_edge": round(size / N, 2), "insert_s": round(ins_s, 2),
               "adjacency_ms_median": round(statistics.median(lat), 4),
               "adjacency_ms_p95": round(sorted(lat)[int(len(lat) * 0.95)], 4),
               "query_plan": plan}
        rows.append(row)
        print(f"  [sqlite] edges={N} size={size/1e6:.1f}MB "
              f"adj_median={row['adjacency_ms_median']}ms", flush=True)
        os.remove(path)
        for suf in ("-wal", "-shm"):
            if os.path.exists(path + suf):
                os.remove(path + suf)
    return {"rows": rows, "query": _Q, "seconds": round(time.perf_counter() - t0, 2),
            "truncated_at": rows[-1]["edges"] if rows and rows[-1]["edges"] < grid[-1] else None}


def _matrix_arm(ds: list) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(3)
    rows = []
    for d in ds:
        if _late() and d != ds[0]:
            NOTES.append(f"scaling/matrix: 时间预算用尽，d={d} 起砍掉")
            break
        # 码必须落在 [0,d) 内：code_of 的投影固定投到 4096 维，d<4096 时用均匀随机码代替
        # （同为 80 位活跃，随机码在计时上是等价的工作负载）
        codes = [np.sort(rng.choice(d, A.K, replace=False)).astype(np.int32)
                 for _ in range(201)]
        ly = A.Layer(d, A.K)
        wr = []
        for i in range(200):                      # 双向一对 = 生产写法
            a, b = codes[i], codes[i + 1]
            t = time.perf_counter()
            ly.write(a, b, 1)
            ly.write(b, a, 1)
            wr.append(time.perf_counter() - t)
        rd = []
        for _ in range(100):
            t = time.perf_counter()
            ly.readout(codes[5])
            rd.append(time.perf_counter() - t)
        t = time.perf_counter()
        ly.scale(0.5, rng)
        rows.append({"d": d, "bytes": d * d,
                     "write_pair_ms": round(statistics.median(wr) * 1000, 3),
                     "readout_ms": round(statistics.median(rd) * 1000, 3),
                     "scale_ms": round((time.perf_counter() - t) * 1000, 1)})
        print(f"  [matrix] d={d} {d*d/1e6:.1f}MB write={rows[-1]['write_pair_ms']}ms "
              f"read={rows[-1]['readout_ms']}ms scale={rows[-1]['scale_ms']}ms", flush=True)
        del ly
    return {"rows": rows, "seconds": round(time.perf_counter() - t0, 2)}


def ruler_scaling(smoke: bool) -> dict:
    print("② 标度标尺", flush=True)
    _budget(30 if smoke else 105)              # 10⁶ 行插入 + 8 组查询 + 立方矩阵
    tmpdir = tempfile.mkdtemp(prefix="scale_rulers_")
    try:
        sq = _sqlite_arm([1000, 10000] if smoke else [1000, 10000, 100000, 1000000], tmpdir)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    _budget(20 if smoke else 60)
    return {"sqlite": sq, "matrix": _matrix_arm([2048, 4096] if smoke else [2048, 4096, 8192])}


# ────────────────────────── ③ 学习 ──────────────────────────
CONDS = ("baseline", "lr0", "decoupled")


def _run_cond(cond: str, beats: int, seed: int) -> dict:
    """阴性对照只在本进程内换函数，源码一个字节不动；run() 结束即还原。"""
    if cond == "baseline":
        return H.run(beats, seed)
    if cond == "lr0":
        orig = TD.learn
        TD.learn = lambda *a, **kw: None          # 学习率置 0 ≡ 更新不发生
        try:
            return H.run(beats, seed)
        finally:
            TD.learn = orig
    orig = DG._learn_transition
    # 奖励与动作脱钩：世界照常跑，奖励随机给，Q 不更新
    DG._learn_transition = lambda *a, **kw: random.uniform(-0.3, 0.6)
    try:
        return H.run(beats, seed)
    finally:
        DG._learn_transition = orig


def ruler_learning(smoke: bool) -> dict:
    print("③ 学习标尺", flush=True)
    t0 = time.perf_counter()
    beats_grid = [50, 100] if smoke else [50, 100, 200, 400, 800]
    seeds = [1] if smoke else [1, 2, 3]
    fields = ("gold", "runs", "first_gold_beat", "rest_share", "q_keys")
    out: dict = {"conds": {}, "seconds": None}
    for cond in CONDS:
        per_beats = {}
        for b in beats_grid:
            recs = []
            for s in seeds:
                r = _run_cond(cond, b, s)
                if "error" in r:
                    NOTES.append(f"learning/{cond}@{b}/{s}: {r['error']}")
                    continue
                recs.append(r)
            agg = {}
            for f in fields:
                vals = [r[f] for r in recs if r.get(f) is not None]
                agg[f] = {"mean": round(statistics.mean(vals), 3) if vals else None,
                          "min": min(vals) if vals else None,
                          "max": max(vals) if vals else None}
            agg["seeds_ok"] = len(recs)
            per_beats[str(b)] = agg
            print(f"  [{cond}] beats={b} gold={agg['gold']} runs={agg['runs']} "
                  f"rest={agg['rest_share']['mean']}", flush=True)
        # 曲线斜率：均值对拍数做最小二乘（每 100 拍涨多少）
        curve = {}
        for f in ("gold", "runs"):
            xs = [int(b) for b in per_beats]
            ys = [per_beats[b][f]["mean"] for b in per_beats]
            curve[f + "_per_100_beats"] = (round(float(np.polyfit(xs, ys, 1)[0]) * 100, 3)
                                           if len(xs) > 1 and xs[-1] != xs[0] else None)
            curve[f + "_rise"] = round(float(ys[-1] - ys[0]), 3)
        out["conds"][cond] = {"by_beats": per_beats, "curve": curve}
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


# ────────────────────────── 入口 ──────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruler", choices=["capacity", "scaling", "learning", "all"], default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "results_scale_rulers.json"))
    a = ap.parse_args()
    mode = "smoke" if a.smoke else "full"
    # 预算留 5–8% 余量写盘：全量硬上限 10 分钟，smoke 60 秒
    total = 52.0 if a.smoke else 555.0
    global _T0
    _T0 = time.perf_counter()
    _TOTAL[0] = total
    NOTES.clear()
    res: dict = {"mode": mode, "ruler": a.ruler, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    arms = (("capacity", lambda: ruler_capacity(a.smoke)),
            ("scaling", lambda: ruler_scaling(a.smoke)),
            ("learning", lambda: ruler_learning(a.smoke)))
    for key, fn in arms:
        if a.ruler not in (key, "all"):
            continue
        try:
            res[key] = fn()
        except Exception as ex:                  # noqa: BLE001
            # 一把尺崩了不能带走另外两把的结果（上次就是这么丢掉全量的）
            res[key] = {"error": f"{type(ex).__name__}: {ex}"}
            NOTES.append(f"{key}: 异常 {type(ex).__name__}: {ex}")
    res["seconds"] = round(time.perf_counter() - _T0, 1)
    res["notes"] = list(NOTES)
    try:
        e = E.get_default()
        env = {"embedder_default": f"{e.name}/{e.dim}", "python": platform.python_version(),
               "numpy": np.__version__, "machine": platform.machine()}
    except Exception as ex:                                   # noqa: BLE001
        env = {"embedder_default": f"unavailable: {ex}"}
    res["env"] = env
    data = {}
    if os.path.exists(a.out):
        try:
            with open(a.out, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
        except Exception:                                      # noqa: BLE001
            data = {}
    # 只跑一把尺时合并进同模式已有的结果（smoke 与 full 各占一个键，互不覆盖）
    prev = data.get(mode) if isinstance(data.get(mode), dict) else {}
    for key in ("capacity", "scaling", "learning"):
        if key in res:
            prev[key] = res[key]
    prev.update({"mode": mode, "ruler": a.ruler,
                 "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "seconds": res["seconds"], "notes": res["notes"], "env": env})
    data.update({"mode": mode, "updated_at": prev["updated_at"], "env": env})
    data[mode] = prev
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"\n完成：mode={mode} ruler={a.ruler} 用时 {res['seconds']}s → {a.out}")
    for n in NOTES:
        print("  注：" + n)


if __name__ == "__main__":
    main()
