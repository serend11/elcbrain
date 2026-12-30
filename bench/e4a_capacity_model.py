#!/usr/bin/env python3
"""E4a 测量升级：容量模型 + 遗忘曲线 + 留一验证（2026-11-28）。

口径见 docs/报告-E4规模阶梯-创新设计-2026-11-28.md §4 I5：
  ① 容量模型：把 E0 的容量散点拟合成
        recall(N) = 1 / (1 + exp((log10 N − a)/b))
     每档损坏率（10/30/50%）一套 (a, b)，报 R²，并做**留一验证**——每次留出
     一个 N、用其余点重拟合、预测留出点（scaling law 的做法：拟合 + 留出点，
     Kaplan 2020 / Hoffmann 2022）。留出误差才是判据，R² 高不代表能外推。
  ② 遗忘曲线：指数型 R(n) = R∞ + a·exp(−b·n) vs 幂律 R(n) = R∞ + a·n^(−b)
     （Anderson & Schooler 1991 的幂律遗忘），比 R² 与 RMSE。同一条曲线上还记
     补全保真度当旁证——识别保留率是阈值化的（认出/认不出），会把平滑衰减压成
     台阶，只看它分不清「模型不对」和「指标太粗」。

为什么不重跑容量尺：assoc_layer 用 d=4096（100k 对 ≈ 1 GB 的 uint8 矩阵加临时
数组），E0 全量单这一臂就 42 s。拟合只需要那 8 个散点，重跑一遍既慢又不产生
新信息。所以本脚本**只读** bench/results_scale_rulers.json，不写它。

为什么遗忘曲线要现场做：E0 的 JSON 里没有「夜数」这个轴，只有 N 轴。晚上每次
`Layer.scale(0.5)` 的随机取整（Gupta 2015）是遗忘的唯一来源，只能用真 Layer
跑。**不 import kernel/night**——主 agent 正在改内核，这里只要 assoc.Layer。

为什么手写网格搜索：环境里 scipy 存在与否不确定，不能新增依赖。三个参数以内
的粗网格 + 细网格就够（误差面是单峰的，粗到 0.01 不会漏掉全局最优）。

不做的事：外推到 >10× 不写进结论。观测最大 N=1e5，10⁷ 是 100× 外推，报告里
如实标「不可用」，只给数字当上界参考。

用法：
    python3 bench/e4a_capacity_model.py --smoke   # < 60 s，缩小遗忘实验
    python3 bench/e4a_capacity_model.py           # 全量，≤ 5 min
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))
from bench.instruments import assoc as A       # noqa: E402

SCALE_JSON = os.path.join(ROOT, "bench", "results_scale_rulers.json")
OUT_JSON = os.path.join(ROOT, "bench", "results_e4a.json")
PROCS = ("10", "30", "50")


# ────────────────────────── 容量：拟合 + 留一 ──────────────────────────
def _sigmoid(x_logN, a, b):
    """recall 随 log10 N 的下降 S 曲线；a = 半衰点（log10 N50），b = 宽度。

    b 小时 exp 会溢出到 inf，1/(1+inf)=0 正是想要的极限，只是别刷屏警告。
    """
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp((x_logN - a) / b))


def fit_sigmoid(ns, ys):
    """网格搜索 (a, b) 最小化平方误差。返回 dict（含 R²）。"""
    xs = np.log10(np.asarray(ns, dtype=float))
    ys = np.asarray(ys, dtype=float)
    b_grid = np.arange(0.005, 2.001, 0.01)
    best = (np.inf, 0.0, 0.05)
    for a in np.arange(0.5, 8.001, 0.02):        # 粗网格：a 覆盖 10^0.5–10^8
        p = _sigmoid(xs[None, :], a, b_grid[:, None])
        sse = ((p - ys[None, :]) ** 2).sum(axis=1)
        j = int(np.argmin(sse))
        if sse[j] < best[0]:
            best = (float(sse[j]), float(a), float(b_grid[j]))
    # 细网格：粗网格的分辨率（0.02 / 0.01）会直接漏进 R² 的第三位
    _, a0, b0 = best
    for a in np.arange(max(0.0, a0 - 0.03), a0 + 0.031, 0.001):
        for b in np.arange(max(0.002, b0 - 0.02), b0 + 0.021, 0.001):
            sse = float(((_sigmoid(xs, a, b) - ys) ** 2).sum())
            if sse < best[0]:
                best = (sse, float(a), float(b))
    sse, a, b = best
    sst = float(((ys - ys.mean()) ** 2).sum())
    return {"a": round(a, 4), "b": round(b, 4), "sse": round(sse, 6),
            "r2": round(1.0 - sse / sst, 4) if sst > 0 else 1.0,
            "n50_model": round(10.0 ** a, 1)}


def loo(ns, ys):
    """留一验证：每点留出，其余点拟合，预测留出点。误差单位 pp（百分点）。"""
    ns, ys = list(ns), list(ys)
    preds, errs = [], []
    for i in range(len(ns)):
        keep = [j for j in range(len(ns)) if j != i]
        f = fit_sigmoid([ns[j] for j in keep], [ys[j] for j in keep])
        p = float(_sigmoid(np.log10(ns[i]), f["a"], f["b"]))
        preds.append((ns[i], round(float(ys[i]), 4), round(p, 4)))
        errs.append(abs(p - float(ys[i])) * 100.0)
    return {"mae_pp": round(float(np.mean(errs)), 2),
            "max_pp": round(float(np.max(errs)), 2),
            "preds": [{"N": n, "y": y, "pred": p} for n, y, p in preds]}


def capacity_model() -> dict:
    """从 E0 的 JSON 读 assoc_layer 散点，每档损坏率拟合 top-1 与保真度两条曲线。

    主曲线按任务口径是 **top-1 识别率**；补全保真度一并拟合同一个式子，因为
    top-1 在 N≤10⁴ 全是 1.0（8 个点里 6 个顶格），参数几乎不可辨识——给一条
    单调平滑的旁证曲线，读者才能判断「拟合器没问题，是数据太阶跃」。
    """
    t0 = time.perf_counter()
    with open(SCALE_JSON, encoding="utf-8") as f:
        raw = json.load(f)
    sec = raw.get("full") or raw["smoke"]
    arm = sec["capacity"]["assoc_layer"]
    rows = arm["rows"]
    ns = [r["N"] for r in rows]
    out = {"source": f"bench/results_scale_rulers.json#{'full' if raw.get('full') else 'smoke'}"
                     ".capacity.assoc_layer",
           "n_points": len(ns), "N": ns,
           "fill": [r["fill"] for r in rows],
           "entry": arm.get("entry")}
    for p in PROCS:
        block = {}
        for metric in ("top1", "fidelity"):
            ys = [r[metric][p] for r in rows]
            fit = fit_sigmoid(ns, ys)
            fit["y"] = ys
            fit["loo"] = loo(ns, ys)
            interp = (arm.get("N50") or {}).get(f"{metric}_{p}") or {}
            fit["n50_interp"] = interp.get("N50")
            fit["n50_interp_label"] = interp.get("label")
            fit["extrap_1e7"] = round(float(_sigmoid(np.log10(1e7), fit["a"], fit["b"])), 4)
            block[metric] = fit
        out["p" + p] = block
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


# ────────────────────────── 遗忘：Layer 级实验 ──────────────────────────
def _probe(ly, cues, targets, m) -> tuple[float, float]:
    """队列前 m 个的 (识别保留率, 补全保真度)。

    与 bench/sleep_schedule.py 的 _identify 同一口径（线索→top-k 竞争→谁的码
    重叠最多，线索自身位屏蔽掉，否则自关联永远排第一），方便两份结果对读。
    多出来的保真度是因为保留率是**阈值化**的量（认出 / 认不出），trace 强度只要
    跨过噪声地板就是 1，它会把平滑衰减压成台阶；保真度 = 命中目标码的重叠比例，
    随计数强度连续变化（E0 容量尺同一口径）。两个都记才能分清「曲线形状」与
    「指标的量化」。
    """
    hits, fid = 0, 0.0
    for j in range(m):
        e = ly.readout(cues[j]).astype(np.int64)
        e[cues[j]] = -1
        k = targets.shape[1]
        comp = np.sort(np.argpartition(-e, k - 1)[:k])
        ov = np.isin(targets, comp).sum(axis=1)
        hits += int(int(np.argmax(ov)) == j)
        fid += float(ov[j]) / k
    return hits / m, fid / m


def forget_run(seed: int, d: int, k: int, night_every: int, nights: int,
               measured: int, gate: int = 2) -> dict:
    """先学完 measured 个「测量队列」，再走 nights 夜：每夜先学 night_every 个
    新图式、再 `scale(0.5)`、再测队列（每个图式 3 码：A→B、B→C + 三条自关联，
    与 sleep_schedule 的学法一致）。

    为什么队列要先学完：任务卡写的是「60 个图式、每 10 个过一夜、每夜测前 30
    个」——第 1 夜时前 30 个里有 20 个还没写入，测不了；若改测「已写入的前缀」
    队列每晚都在变（10 → 20 → 30），保留率的变化会混进队列变化，拟合没意义。
    所以把 30 个先写完，总图式数 = 30 + 6×10 = 90；队列里每个图式经历的缩放
    次数完全相同，这是能不能拟合的前提。

    随机码而不是 code_of(向量)：与 sleep_schedule 一致，且省掉 512 维投影；
    这里问的是「计数矩阵的遗忘形状」，不是码质量（码质量已由 E0 容量尺覆盖）。
    """
    rng = np.random.default_rng(seed)
    srng = np.random.default_rng(seed + 991)     # 缩放随机源：每种子独立
    ly = A.Layer(d, k)
    n = measured + nights * night_every
    codes = [np.sort(rng.choice(d, k, replace=False)).astype(np.int32) for _ in range(3 * n)]
    Am, Bm, Cm = (np.stack(codes[0::3]), np.stack(codes[1::3]), np.stack(codes[2::3]))

    def learn(i):
        for c in (codes[3 * i], codes[3 * i + 1], codes[3 * i + 2]):
            ly.write(c, c, gate)
        ly.write(codes[3 * i], codes[3 * i + 1], gate)      # A→B
        ly.write(codes[3 * i + 1], codes[3 * i + 2], gate)  # B→C

    for i in range(measured):
        learn(i)
    curve, fid, fills = [], [], []
    for nt in range(nights):
        for i in range(measured + nt * night_every, measured + (nt + 1) * night_every):
            learn(i)
        ly.scale(0.5, srng)                                  # 一夜：突触缩放
        ab = _probe(ly, Am, Bm, measured)
        bc = _probe(ly, Bm, Cm, measured)
        curve.append(round((ab[0] + bc[0]) / 2, 4))
        fid.append(round((ab[1] + bc[1]) / 2, 4))
        fills.append(round(ly.fill(), 4))
    return {"seed": seed, "retention": curve, "fidelity": fid, "fill": fills}


def fit_forgetting(ns, rs, kind: str):
    """网格搜索 (R∞, a, b)。两种式子参数个数相同（3），R² 可直接比。

    R∞ 限制在 [0,1]、a 在 [0,1.5]，并且**丢掉曲线本身不合法**的候选（第 1 夜
    预测 >1 或出现负值）——负平台、大于 1 的起点在「保留率」上没有意义，放开
    只会让拟合用越界的形状换 R²。参数顶到边界就说明这个式子的形状不对，所以
    记下来（at_bound），报告里要写。
    """
    n = np.asarray(ns, dtype=float)
    r = np.asarray(rs, dtype=float)
    b_lo, b_hi, a_hi, r_hi = 0.02, 3.0, 1.5, 1.0
    b_grid = np.arange(b_lo, b_hi + 1e-9, 0.02)
    a_grid = np.arange(0.0, a_hi + 1e-9, 0.01)
    if kind == "exp":
        f = np.exp(-b_grid[:, None] * n[None, :])            # (nb, n)
    else:
        f = n[None, :] ** (-b_grid[:, None])
    best = (np.inf, 0.0, 0.0, 0.0)
    for rinf in np.arange(0.0, r_hi + 1e-9, 0.01):
        # pred[a,b]：一次算完 (na, nb, n)，避免 10⁴ 次 python 循环
        pred = rinf + a_grid[:, None, None] * f[None, :, :]
        sse = ((pred - r[None, None, :]) ** 2).sum(axis=2)
        bad = (pred[:, :, 0] > 1.0 + 1e-9) | (pred < -1e-9).any(axis=2)
        sse = np.where(bad, np.inf, sse)
        ia, ib = np.unravel_index(int(np.argmin(sse)), sse.shape)
        if sse[ia, ib] < best[0]:
            best = (float(sse[ia, ib]), float(rinf),
                    float(a_grid[ia]), float(b_grid[ib]))
    sse, rinf, a, b = best
    pred = rinf + a * (np.exp(-b * n) if kind == "exp" else n ** (-b))
    sst = float(((r - r.mean()) ** 2).sum())
    bound = [nm for nm, v, lo, hi in (("R_inf", rinf, 0.0, r_hi),
                                      ("a", a, 0.0, a_hi),
                                      ("b", b, b_lo, b_hi))
             if min(abs(v - lo), abs(v - hi)) < 1e-9]
    return {"R_inf": round(rinf, 3), "a": round(a, 3), "b": round(b, 3),
            "r2": round(1.0 - sse / sst, 4) if sst > 0 else 1.0,
            "rmse": round(float(np.sqrt(sse / len(r))), 4),
            "at_bound": bound,
            "pred": [round(float(v), 4) for v in pred]}


def _pick(tag: str, e: dict, p: dict) -> str:
    """判据先写：ΔR² ≥0.02 才算分得出，否则记「不可区分」。"""
    de = e["r2"] - p["r2"]
    if abs(de) < 0.02:
        return f"{tag}：两者不可区分（ΔR²={de:+.4f}）"
    return (f"{tag}：" + ("幂律更好" if de < 0 else "指数更好")
            + f"（ΔR²={abs(de):.4f}）")


def forgetting(smoke: bool) -> dict:
    t0 = time.perf_counter()
    if smoke:
        cfg = {"d": 512, "k": 20, "night_every": 5, "nights": 3,
               "measured": 10, "seeds": [11]}
    else:
        cfg = {"d": 1024, "k": 40, "night_every": 10, "nights": 6,
               "measured": 30, "seeds": [11, 7, 21]}
    cfg["n_schema"] = cfg["measured"] + cfg["nights"] * cfg["night_every"]
    runs = [forget_run(s, cfg["d"], cfg["k"], cfg["night_every"],
                       cfg["nights"], cfg["measured"]) for s in cfg["seeds"]]
    nights = list(range(1, cfg["nights"] + 1))
    mean = {m: [round(float(np.mean([r[m][i] for r in runs])), 4)
                for i in range(cfg["nights"])] for m in ("retention", "fidelity")}
    fits = {}
    for m in ("retention", "fidelity"):
        e = fit_forgetting(nights, mean[m], "exp")
        p = fit_forgetting(nights, mean[m], "pow")
        fits[m] = {"exp": e, "power": p, "delta_r2": round(e["r2"] - p["r2"], 4),
                   "verdict": _pick(m, e, p)}
    out = {"config": cfg, "nights": nights, "per_seed": runs,
           "mean_retention": mean["retention"], "mean_fidelity": mean["fidelity"],
           "fill_end": [r["fill"][-1] for r in runs], "fits": fits,
           "verdict": fits["retention"]["verdict"],
           "note": "保留率是阈值化指标（把平滑衰减压成台阶），保真度是连续指标；"
                   "判据以 retention 为准，fidelity 只用于辨别曲线形状。",
           "seconds": round(time.perf_counter() - t0, 2)}
    return out


# ────────────────────────── main ──────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=OUT_JSON)
    a = ap.parse_args()
    t0 = time.perf_counter()
    mode = "smoke" if a.smoke else "full"
    print(f"[e4a] mode={mode}", flush=True)

    cap = capacity_model()          # 容量散点两种模式共用，--smoke 只缩遗忘
    for p in PROCS:
        for metric in ("top1", "fidelity"):
            f = cap["p" + p][metric]
            print(f"  容量 p{p:<3} {metric:8s} a={f['a']:.3f} b={f['b']:.3f} "
                  f"R²={f['r2']:.3f} | LOO mae={f['loo']['mae_pp']:.1f}pp "
                  f"max={f['loo']['max_pp']:.1f}pp", flush=True)

    fog = forgetting(a.smoke)
    n = fog["config"]["nights"]
    print(f"  遗忘 保留率 n=1..{n}: {fog['mean_retention']}")
    print(f"  遗忘 保真度 n=1..{n}: {fog['mean_fidelity']}")
    for m in ("retention", "fidelity"):
        fit = fog["fits"][m]
        print(f"  {m:9s} 指数 R²={fit['exp']['r2']:.3f} rmse={fit['exp']['rmse']:.3f}"
              f" | 幂律 R²={fit['power']['r2']:.3f} rmse={fit['power']['rmse']:.3f}"
              f" → {fit['verdict']}", flush=True)

    res = {"mode": mode,
           "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"capacity": "由 E0 散点拟合（不重跑）",
                      "forgetting": fog["config"],
                      "fit": "numpy 网格搜索（无 scipy）"},
           "capacity": cap, "forgetting": fog,
           "seconds": {"capacity": cap["seconds"],
                       "forgetting": fog["seconds"],
                       "total": round(time.perf_counter() - t0, 2)}}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[e4a] {res['seconds']['total']}s → {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
