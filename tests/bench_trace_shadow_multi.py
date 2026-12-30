#!/usr/bin/env python3
"""TRACE 刀1：跨世界影子基准（不重训、不改权重）。

与 bench_trace_shadow.py 的关系
------------------------------
  - 原脚本 = dungeon 单世界四门，写 models/trace_eval.json（生产裁决）；
  - 本脚本 = 多世界 + noop/perm 三基线 + 配对 bootstrap CI，
    只写 training/trace/analysis/shadow_multi/*.json，**绝不写 trace_eval.json**。

口径（与原脚本同源，否则数字不可比）
------------------------------------
  pred_next[i] = ONNX "next"（用第 i 行真实的 eff/sel/arg/avail 前向）
  z2[i]        = ONNX "z"（用第 i 行的 s2/m2/g2 前向）
  top1         = normalize(pred_next) @ normalize(z2).T 的 argmax 命中
  batch        = 512（与 v24 / 原脚本一致），图支持 batch，整批一次前向
  打乱         = 固定种子，先打乱再切批（连续状态高度相似，不打乱负样本失真）

三基线
  model : 真实动作语义（eff/sel/arg/avail 取自数据行）
  noop  : 动作语义换成"无动作"（effect/selector=none、arg=0、avail 全 0）
  perm  : 批内轮换动作语义（保持动作分布，破坏动作-状态对应）

主指标（v266 起；lift 降级为历史字段 lift_history）
  id_acc     : 真值 Δz = z2 − z → arg 的**线性**探针（ridge + argmax）留出半区准确率
               —— v272 起降级为参考字段（只测「线性可解码」，低估可恢复性）
  id_acc_mlp : 同一份 Δz 的 MLP 探针（与训练侧 inv 头同构）——**进门的是它**
  id_ceiling : 准确率的信息上限（动作无可观测效果的样本只能猜多数类）
  margin     : 配对反事实 margin = mean[cos(next_base, z2) − cos(next_perm, z2)]
  margin_win : 正确动作的 next 打分更高的比例
  sens       : 1 − cos(next_base, next_perm)（动作敏感度探针）
               —— v273 起这两个都降级为历史字段：打乱后动作四元组与原动作
               完全相同的样本不是反事实（next 逐位相同、打分差恒为 0），
               混进均值会把指标系统性压低（实测 dungeon 34%、sokoban 19%、
               minesweeper 24%）。进门的是只统计「动作确实不同」样本的
               margin_win_diff / sens_diff，稀释比例记在 same_action_ratio。

门（L0'）：id_acc_mlp ≥ min(0.9, 0.95×id_ceiling) 且 margin_win_diff > 0.5
          且 sens_diff > 0.01
  （不再要求 pair_cos < 0.60；pair_cos 保留为历史字段）
  总判仍要求 ≥3/5 世界过门；lift_pass 保留历史的 CI 口径。

运行：
  training/.venv311/bin/python tests/bench_trace_shadow_multi.py \
      --worlds dungeon,sokoban,minesweeper,sudoku4,hanoi --samples 512 --seeds 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# 世界生成依赖 dict/set 顺序（实体 canon）。PYTHONHASHSEED 必须在任何世界
# 模块导入前固定，否则同一 seed 在不同进程里会出现不同局面。
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "training/trace"))
sys.path.insert(0, str(ROOT / "training/trace/scripts"))

from mk.predictor import OnnxPredictor                 # noqa: E402
from mk import trace_adapter as TA                     # noqa: E402
import gen_multiverse_data as GEN                      # noqa: E402

NEXT_TOP1_MIN = 0.30
NEXT_TOP1_LIFT = 0.10
LIFT_CI_LO = 0.05
BOOT_N = 2000
BOOT_SEED = 20261204
BATCH = 512
RANDOM_TOP1 = 1.0 / BATCH

# L0' 门（v266）：三个主指标；pair_cos 只作历史
ID_ACC_MIN = 0.9
# 上限本身低于 ID_ACC_MIN 时（动作没有可观测效果的样本占比高），门槛改为
# 「达到信息上限的 95%」——否则是在要求模型做到不可能的事。
ID_ACC_REL = 0.95
MARGIN_WIN_MIN = 0.5
SENS_MIN = 0.01
PROBE_CLASSES = 9
PROBE_LAMBDA = 1.0
PROBE_SEED = 20261204

# 器官动作/状态**界面之外**的世界：不纳入 L0 的「全世界」合取。
# 判据不是"模型没学好"，而是"当前接口表达不了这个世界的动作"——有实测证据：
#   sudoku4：64 个 (格,数字) 动作 / 每局面平均 15.17 个合法动作，而 arg 只有 0..8 九类；
#            eff/sel 未注册（lookup 把 fill:r:c:d 解析成 arg=行号，数字被丢弃）；
#            视网膜只保留"是否填充"（a1>0.5 → 二进制通道），s2→digit 仅 0.21；
#            23% 局面顶到 12 槽上限、17.2% 的动作格被截断出槽位流。
# 扩界面（n_arg 9→16 + fill1..fill4 selector）是独立项，见
# docs/方案-L0至L4全绿-2026-12-05.md §11.8 方案 A。
INTERFACE_EXCLUDED = {
    "sudoku4": ("动作界面超限：64 个 (格,数字) 动作 vs arg≤9；eff/sel 未注册；"
                "数字在视网膜被压成二值（s2→digit 0.21）；17.2% 动作格被 12 槽截断"),
}
# MLP 探针（逆向动力学口径，与训练侧 inv 头同构）
MLP_HIDDEN = 128
MLP_EPOCHS = 300
MLP_LR = 3e-3
MLP_WD = 1e-2


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _score(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """逐样本 cos(pred_i, target_i)。"""
    return (_norm(pred) * _norm(target)).sum(1)


def probe_id_acc(dz: np.ndarray, y: np.ndarray,
                 n_classes: int = PROBE_CLASSES,
                 lam: float = PROBE_LAMBDA,
                 seed: int = PROBE_SEED) -> float | None:
    """Δz → arg 的线性探针（ridge 回归 + argmax），在留出半区上报准确率。

    纯 numpy：先固定种子打乱，前半训练、后半评估；标签 one-hot，
    闭式解 (XᵀX + λI)⁻¹XᵀY。样本太少（<4）返回 None。
    """
    dz = np.asarray(dz, np.float64)
    y = np.asarray(y, np.int64).reshape(-1)
    n = len(y)
    if n < 4 or dz.shape[0] != n:
        return None
    perm = np.random.default_rng(seed).permutation(n)
    half = n // 2
    tr, te = perm[:half], perm[half:]
    yc = np.clip(y, 0, n_classes - 1)
    Y = np.zeros((n, n_classes), dtype=np.float64)
    Y[np.arange(n), yc] = 1.0
    X = np.concatenate([dz, np.ones((n, 1), dtype=np.float64)], axis=1)
    A = X[tr].T @ X[tr] + lam * np.eye(X.shape[1])
    W = np.linalg.solve(A, X[tr].T @ Y[tr])
    pred = (X[te] @ W).argmax(1)
    return float((pred == yc[te]).mean())


def probe_id_acc_mlp(dz: np.ndarray, y: np.ndarray,
                     n_classes: int = PROBE_CLASSES,
                     hidden: int = MLP_HIDDEN,
                     epochs: int = MLP_EPOCHS,
                     lr: float = MLP_LR, wd: float = MLP_WD,
                     seed: int = PROBE_SEED) -> float | None:
    """Δz → arg 的 MLP 探针（Pathak 2017 逆向动力学的口径）。

    线性探针只测「线性可解码」。实测同一份 Δz 上 MLP 比线性高 15–18pp
    （sokoban 0.80→0.90、minesweeper 0.73→0.88、hanoi 0.75→0.94），
    说明动作信息**在**残差里、只是非线性编码——线性探针低估了可恢复性。
    结构与训练侧 `model.inv` 同构（Linear→ReLU→Linear），同样在留出半区上报。
    torch 缺失时返回 None（调用方回退到线性探针）。
    """
    try:
        import torch
    except Exception:                                     # noqa: BLE001
        return None
    dz = np.asarray(dz, np.float32)
    y = np.asarray(y, np.int64).reshape(-1)
    n = len(y)
    if n < 8 or dz.shape[0] != n:
        return None
    perm = np.random.default_rng(seed).permutation(n)
    half = n // 2
    tr, te = perm[:half], perm[half:]
    yc = np.clip(y, 0, n_classes - 1)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(dz.shape[1], hidden),
                              torch.nn.ReLU(),
                              torch.nn.Linear(hidden, n_classes))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    xtr = torch.from_numpy(dz[tr])
    ytr = torch.from_numpy(yc[tr])
    for _ in range(epochs):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(xtr), ytr).backward()
        opt.step()
    with torch.no_grad():
        pred = net(torch.from_numpy(dz[te])).argmax(1).numpy()
    return float((pred == yc[te]).mean())


def changed_mask(s, m, g, s2, m2, g2) -> np.ndarray:
    """动作是否有可观测效果：任一观测通道（槽位 / 掩码 / 视网膜）变了。"""
    def _d(a, b):
        a = np.asarray(a, np.float32)
        b = np.asarray(b, np.float32)
        return np.abs(b - a).reshape(len(a), -1).max(1) > 1e-6
    return _d(s, s2) | _d(m, m2) | _d(g, g2)


def id_ceiling(chg: np.ndarray, y: np.ndarray) -> float | None:
    """Δz→动作准确率的**信息上限**。

    动作没有可观测效果时 Δz 恒为 0，任何模型都无法从残差反推动作——
    这些样本上只能猜多数类。上限 = 有效果样本占比 + 无效果样本里的多数类占比。
    """
    chg = np.asarray(chg, bool)
    y = np.asarray(y, np.int64).reshape(-1)
    n = len(y)
    if n == 0 or len(chg) != n:
        return None
    best = 0
    if (~chg).any():
        best = int(np.unique(y[~chg], return_counts=True)[1].max())
    return float((int(chg.sum()) + best) / n)


def id_need(ceiling: float | None) -> float:
    """id_acc 的门槛：0.9；上限本身低于 0.9 时改为「达到上限的 95%」。"""
    if ceiling is None:
        return float(ID_ACC_MIN)
    return float(min(ID_ACC_MIN, ID_ACC_REL * ceiling))


def paired_margin(next_correct: np.ndarray, next_perm: np.ndarray,
                  z2: np.ndarray) -> tuple[float, float]:
    """配对反事实 margin：同一状态下正确动作 vs 打乱动作的 next 对真值 z2 打分。

    返回 (mean(score_correct − score_perm), 正确更高的比例)。
    """
    d = _score(next_correct, z2) - _score(next_perm, z2)
    return float(d.mean()), float((d > 0).mean())


def action_sens(next_base: np.ndarray, next_perm: np.ndarray) -> float:
    """动作敏感度探针：1 − mean cos(next_base, next_perm)。"""
    return float(1.0 - _score(next_base, next_perm).mean())


def counterfactual(nb: np.ndarray, np_: np.ndarray, z2: np.ndarray,
                   same: np.ndarray) -> dict:
    """配对反事实指标（v273）。

    `same[i]=True` 表示打乱后的动作四元组与原动作完全相同——这种样本**不是
    反事实**：next 逐位相同、打分差恒为 0，混进均值会把 margin_win / sens
    系统性压低（实测 dungeon 34%、sokoban 19%、minesweeper 24% 的样本如此）。
    因此进门指标只在 `~same` 上统计，稀释比例由调用方记为 same_action_ratio。
    """
    mg, mw = paired_margin(nb, np_, z2)
    sens = action_sens(nb, np_)
    diff = ~np.asarray(same, bool)
    nd = int(diff.sum())
    if nd:
        _, mw_d = paired_margin(nb[diff], np_[diff], z2[diff])
        sens_d = action_sens(nb[diff], np_[diff])
    else:
        mw_d = sens_d = None
    return {"margin": mg, "margin_win": mw, "sens": sens,
            "margin_win_diff": mw_d, "sens_diff": sens_d, "n_diff": nd}


def _bootstrap_lift(hit_model: np.ndarray, hit_noop: np.ndarray,
                    n: int = BOOT_N, seed: int = BOOT_SEED) -> tuple[float, float]:
    """配对 bootstrap（同一批样本上重采样）→ lift 的 95% CI。"""
    if len(hit_model) == 0:
        return (float("nan"), float("nan"))
    rs = np.random.default_rng(seed)
    idx = rs.integers(0, len(hit_model), size=(n, len(hit_model)))
    d = hit_model[idx].mean(axis=1) - hit_noop[idx].mean(axis=1)
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def _grid_of(r: dict, prefix: str) -> np.ndarray:
    """取数据行里的 g/g2；缺省时按生产同纪律用槽位回退。"""
    g = r.get(prefix)
    if g is not None:
        return np.asarray(g, dtype=np.float32)
    key = "s" if prefix == "g" else "s2"
    mkey = "m" if prefix == "g" else "m2"
    return TA.grid_from_slots(np.asarray(r[key], np.float32),
                              np.asarray(r[mkey], np.float32))


def _feed(s, m, g, gid, eff, sel, arg, avail, sz) -> dict:
    return {"s": s, "m": m, "g": g,
            "gid": np.asarray(gid, np.int64),
            "eff": np.asarray(eff, np.int64),
            "sel": np.asarray(sel, np.int64),
            "arg": np.asarray(arg, np.int64),
            "avail": avail, "sz": np.asarray(sz, np.int64)}


def _forward(sess, feed: dict) -> dict:
    raw = sess.run(None, feed)
    return {o.name: v for o, v in zip(sess.get_outputs(), raw)}


def _top1_hits(pred: np.ndarray, z2: np.ndarray) -> np.ndarray:
    sim = _norm(pred) @ _norm(z2).T
    return sim.argmax(1) == np.arange(len(pred))


def state_sig(s, m) -> bytes:
    """下一状态签名：只取「存在的槽位 + 坐标 + 属性」，坐标已归一化。

    hanoi 这类小状态空间世界里，512 个候选里同一个状态会重复出现十几次
    （实测 hanoi 40 个唯一状态 / 512 条 = 92% 重复）。**按索引判 top1 会把
    「预测到重复副本」记成 miss**，把 perm_lift 压到 0.02（状态级实测 0.33）。
    这个签名用于状态级 top1：命中任一「同状态」候选即算对。
    """
    ss = np.asarray(s, dtype=np.float32)
    mm = np.asarray(m, dtype=np.float32) > 0.5
    return mm.tobytes() + np.round(ss[mm], 3).tobytes()


def _top1_hits_state(pred: np.ndarray, z2: np.ndarray,
                     sigs: list[bytes]) -> np.ndarray:
    """状态级 top1：最近邻候选与真值**同状态**即命中（消重复状态惩罚）。"""
    sim = _norm(pred) @ _norm(z2).T
    j = sim.argmax(1)
    return np.array([sigs[j[i]] == sigs[i] for i in range(len(pred))])


def _empty_row(world: str, seed: int, n: int) -> dict:
    return {"world": world, "seed": seed, "n": n,
            "next_top1": None, "noop_top1": None, "perm_top1": None,
            "next_top1_state": None, "noop_top1_state": None,
            "perm_top1_state": None, "perm_lift_state": None,
            "perm_lift_diff": None, "perm_lift_state_diff": None,
            "n_diff_perm": 0,
            "lift_history": None, "lift_ci": [None, None], "perm_lift": None,
            "cos_noop": None, "cos_perm": None, "pair_cos": None,
            "id_acc": None, "id_acc_mlp": None, "id_ceiling": None,
            "id_need": None, "nochange_ratio": None,
            "margin": None, "margin_win": None, "sens": None,
            "margin_win_diff": None, "sens_diff": None,
            "same_action_ratio": None,
            "l0_ok": False, "pass": False, "lift_pass": False,
            "hit_model": np.zeros(0, bool), "hit_noop": np.zeros(0, bool)}


def _eval_world(world: str, steps: int, seed: int, sess,
                probe_hid: int = MLP_HIDDEN,
                probe_epochs: int = MLP_EPOCHS,
                readout=None) -> dict:
    """单世界单种子：三基线 + 主指标（id_acc/margin/sens）+ 历史 lift。整批 512 一次前向。"""
    np.random.seed(seed)
    rows = GEN.gen_world(world, steps, seed=seed)
    if len(rows) < 2:
        return _empty_row(world, seed, len(rows))

    s = np.stack([np.asarray(r["s"], np.float32) for r in rows])
    m = np.stack([np.asarray(r["m"], np.float32) for r in rows])
    s2 = np.stack([np.asarray(r["s2"], np.float32) for r in rows])
    m2 = np.stack([np.asarray(r["m2"], np.float32) for r in rows])
    g = np.stack([_grid_of(r, "g") for r in rows])
    g2 = np.stack([_grid_of(r, "g2") for r in rows])
    eff = np.asarray([r["eff"] for r in rows], np.int64)
    sel = np.asarray([r["sel"] for r in rows], np.int64)
    arg = np.asarray([r["arg"] for r in rows], np.int64)
    avail = np.stack([np.asarray(r["avail"], np.float32) for r in rows])
    sz = np.asarray([r["sz"] for r in rows], np.int64)
    gidv = GEN.GIDS.get(world, -1)          # 未见世界 → -1（零平面）
    gid = np.full(len(rows), gidv, np.int64)

    # 先固定种子打乱（时间序相邻状态高度相似，不打乱负样本失真）
    order = np.random.default_rng(seed).permutation(len(rows))
    for arr in (s, m, s2, m2, g, g2, eff, sel, arg, avail, sz, gid):
        arr[:] = arr[order]

    hit_m, hit_n, hit_p = [], [], []
    hit_ms, hit_ns, hit_ps = [], [], []
    hit_md, hit_pd, hit_msd, hit_psd = [], [], [], []
    cos_n, cos_p, pair_cos = [], [], []
    dz_all, arg_all, chg_all = [], [], []
    sum_margin = sum_win = sum_sens = 0.0
    sum_win_d = sum_sens_d = 0.0
    n_scored = 0
    n_diff = 0
    sum_same = 0
    for i in range(0, len(rows), BATCH):
        sl = slice(i, min(i + BATCH, len(rows)))
        if sl.stop - sl.start < 8:           # 批次太小 → 检索无意义
            continue
        base = _feed(s[sl], m[sl], g[sl], gid[sl], eff[sl], sel[sl], arg[sl],
                     avail[sl], sz[sl])
        # noop：effect/selector=none(0)、arg=0、avail 全 0
        noop = _feed(s[sl], m[sl], g[sl], gid[sl],
                     np.zeros(sl.stop - sl.start, np.int64),
                     np.zeros(sl.stop - sl.start, np.int64),
                     np.zeros(sl.stop - sl.start, np.int64),
                     np.zeros_like(avail[sl]), sz[sl])
        # perm：批内轮换动作语义（保持分布，破坏对应）
        pe, ps, pa = np.roll(eff[sl], 1), np.roll(sel[sl], 1), np.roll(arg[sl], 1)
        pv = np.roll(avail[sl], 1, axis=0)
        perm = _feed(s[sl], m[sl], g[sl], gid[sl], pe, ps, pa, pv, sz[sl])
        # 打乱后动作四元组与原动作完全相同的样本**不是反事实**（next 逐位相同、
        # 打分差恒为 0），混进均值会把 margin_win / sens 系统性压低
        # （实测 dungeon 34%、sokoban 19%、minesweeper 24%）。
        same = ((pe == eff[sl]) & (ps == sel[sl]) & (pa == arg[sl])
                & np.all(pv == avail[sl], axis=1))
        # z2：真实下一状态（动作语义取无动作，encode 不吃动作）
        nxt = _feed(s2[sl], m2[sl], g2[sl], gid[sl],
                    np.zeros(sl.stop - sl.start, np.int64),
                    np.zeros(sl.stop - sl.start, np.int64),
                    np.zeros(sl.stop - sl.start, np.int64),
                    np.zeros_like(avail[sl]), sz[sl])

        z2 = _forward(sess, nxt)["z"]
        ob = _forward(sess, base)            # 一次前向同时拿 next 与 z
        nb = ob["next"]
        zb = ob["z"]
        nn = _forward(sess, noop)["next"]
        np_ = _forward(sess, perm)["next"]
        if readout is not None:
            # 夜班读出（与运行时同口径）：只作用在动作条件化的 next 上。
            nb = nb + nb @ readout
            np_ = np_ + np_ @ readout
        hit_m.append(_top1_hits(nb, z2))
        hit_n.append(_top1_hits(nn, z2))
        hit_p.append(_top1_hits(np_, z2))
        # 状态级 top1：小状态空间世界的重复候选不再记成 miss（见 state_sig）
        sigs = [state_sig(s2[k], m2[k]) for k in range(sl.start, sl.stop)]
        hit_ms.append(_top1_hits_state(nb, z2, sigs))
        hit_ns.append(_top1_hits_state(nn, z2, sigs))
        hit_ps.append(_top1_hits_state(np_, z2, sigs))
        # 反事实子集：permuted 动作与原动作**完全相同**的样本不是反事实
        # （base 与 perm 逐位相同，差值恒 0）。把它们算进 perm_lift 会把
        # 读数按 same_ratio 稀释——auction 实测 same=0.62，perm_lift 被压到
        # 0.047（同一批数据在 diff 子集上是 0.12）。与 v273 对 margin/sens
        # 的口径一致。
        diff = ~same
        if diff.any():
            hit_md.append(hit_m[-1][diff])
            hit_pd.append(hit_p[-1][diff])
            hit_msd.append(hit_ms[-1][diff])
            hit_psd.append(hit_ps[-1][diff])
        # 刀0 诊断：动作敏感度（cos base/noop、cos base/perm）与表征共线度
        nb_n, nn_n, np_n = _norm(nb), _norm(nn), _norm(np_)
        cos_n.append((nb_n * nn_n).sum(1))
        cos_p.append((nb_n * np_n).sum(1))
        G = nb_n @ nb_n.T
        pair_cos.append(G[~np.eye(len(G), dtype=bool)])
        # v266 主指标：真值 Δz（探针特征）+ 配对反事实 margin + 动作敏感度
        dz_all.append(z2 - zb)
        arg_all.append(arg[sl])
        chg_all.append(changed_mask(s[sl], m[sl], g[sl],
                                    s2[sl], m2[sl], g2[sl]))
        cf = counterfactual(nb, np_, z2, same)
        b = sl.stop - sl.start
        sum_margin += cf["margin"] * b
        sum_win += cf["margin_win"] * b
        sum_sens += cf["sens"] * b
        n_scored += b
        # v273 修正口径：只在「打乱后动作确实不同」的样本上算反事实指标
        if cf["n_diff"]:
            sum_win_d += cf["margin_win_diff"] * cf["n_diff"]
            sum_sens_d += cf["sens_diff"] * cf["n_diff"]
            n_diff += cf["n_diff"]
        sum_same += int(same.sum())

    hm = np.concatenate(hit_m) if hit_m else np.zeros(0, bool)
    hn = np.concatenate(hit_n) if hit_n else np.zeros(0, bool)
    hp = np.concatenate(hit_p) if hit_p else np.zeros(0, bool)
    if len(hm) == 0:
        return _empty_row(world, seed, 0)

    t1, n1, p1 = float(hm.mean()), float(hn.mean()), float(hp.mean())
    hms = np.concatenate(hit_ms) if hit_ms else np.zeros(0, bool)
    hps = np.concatenate(hit_ps) if hit_ps else np.zeros(0, bool)
    hns = np.concatenate(hit_ns) if hit_ns else np.zeros(0, bool)
    t1s = float(hms.mean()) if len(hms) else None
    p1s = float(hps.mean()) if len(hps) else None
    n1s = float(hns.mean()) if len(hns) else None
    hmd = np.concatenate(hit_md) if hit_md else np.zeros(0, bool)
    hpd = np.concatenate(hit_pd) if hit_pd else np.zeros(0, bool)
    hmsd = np.concatenate(hit_msd) if hit_msd else np.zeros(0, bool)
    hpsd = np.concatenate(hit_psd) if hit_psd else np.zeros(0, bool)
    t1d = float(hmd.mean()) if len(hmd) else None
    p1d = float(hpd.mean()) if len(hpd) else None
    t1sd = float(hmsd.mean()) if len(hmsd) else None
    p1sd = float(hpsd.mean()) if len(hpsd) else None
    lo, hi = _bootstrap_lift(hm.astype(float), hn.astype(float))
    cn = float(np.concatenate(cos_n).mean()) if cos_n else None
    cp = float(np.concatenate(cos_p).mean()) if cos_p else None
    pc = float(np.concatenate(pair_cos).mean()) if pair_cos else None
    dz_cat = np.concatenate(dz_all)
    arg_cat = np.concatenate(arg_all)
    chg_cat = np.concatenate(chg_all) if chg_all else np.zeros(0, bool)
    id_lin = probe_id_acc(dz_cat, arg_cat)
    id_mlp = probe_id_acc_mlp(dz_cat, arg_cat, hidden=probe_hid,
                              epochs=probe_epochs)
    ceil = id_ceiling(chg_cat, arg_cat) if len(chg_cat) else None
    need = id_need(ceil)
    id_primary = id_mlp if id_mlp is not None else id_lin
    margin = sum_margin / n_scored if n_scored else None
    margin_win = sum_win / n_scored if n_scored else None
    sens = sum_sens / n_scored if n_scored else None
    margin_win_diff = sum_win_d / n_diff if n_diff else None
    sens_diff = sum_sens_d / n_diff if n_diff else None
    same_ratio = sum_same / n_scored if n_scored else None
    l0 = bool(id_primary is not None and id_primary >= need
              and margin_win_diff is not None and margin_win_diff > MARGIN_WIN_MIN
              and sens_diff is not None and sens_diff > SENS_MIN)
    above_random = bool(t1 > RANDOM_TOP1)
    return {"world": world, "seed": seed, "n": int(len(hm)),
            "next_top1": round(t1, 4), "noop_top1": round(n1, 4),
            "perm_top1": round(p1, 4),
            "next_top1_state": None if t1s is None else round(t1s, 4),
            "noop_top1_state": None if n1s is None else round(n1s, 4),
            "perm_top1_state": None if p1s is None else round(p1s, 4),
            "perm_lift_state": (None if (t1s is None or p1s is None)
                                else round(t1s - p1s, 4)),
            "perm_lift_diff": (None if (t1d is None or p1d is None)
                               else round(t1d - p1d, 4)),
            "perm_lift_state_diff": (None if (t1sd is None or p1sd is None)
                                     else round(t1sd - p1sd, 4)),
            "n_diff_perm": int(len(hmd)),
            "lift_history": round(t1 - n1, 4),
            "lift_ci": [round(lo, 4), round(hi, 4)],
            "perm_lift": round(t1 - p1, 4),
            "cos_noop": None if cn is None else round(cn, 6),
            "cos_perm": None if cp is None else round(cp, 6),
            "pair_cos": None if pc is None else round(pc, 6),
            "id_acc": None if id_lin is None else round(id_lin, 4),
            "id_acc_mlp": None if id_mlp is None else round(id_mlp, 4),
            "id_ceiling": None if ceil is None else round(ceil, 4),
            "id_need": round(need, 4),
            "nochange_ratio": (None if not len(chg_cat)
                               else round(1.0 - float(chg_cat.mean()), 4)),
            "margin": None if margin is None else round(margin, 6),
            "margin_win": None if margin_win is None else round(margin_win, 4),
            "sens": None if sens is None else round(sens, 6),
            "margin_win_diff": (None if margin_win_diff is None
                                else round(margin_win_diff, 4)),
            "sens_diff": None if sens_diff is None else round(sens_diff, 6),
            "same_action_ratio": (None if same_ratio is None
                                  else round(same_ratio, 4)),
            "l0_ok": l0,
            "pass": l0,
            "lift_pass": bool(lo > LIFT_CI_LO and above_random),
            "hit_model": hm, "hit_noop": hn}


def apply_ceiling(report: dict, ceiling_path: Path | None) -> dict:
    """按 ceiling 前置门排除「动作不可测」的世界，并重算总判。

    不可测世界（oracle_win ≤ 0.5 或 cos_da_db ≥ 0.99）不代表模型失败，而是
    评测口径对它无效——按方案 L1 的前置门规格应排除，而不是计为失败。
    门槛按可测世界数折算：need = ceil(3/5 × n_measurable)。
    """
    meas: dict = {}
    if ceiling_path is not None and Path(ceiling_path).exists():
        try:
            meas = (json.loads(Path(ceiling_path).read_text(encoding="utf-8"))
                    .get("worlds") or {})
        except Exception:                                  # noqa: BLE001
            meas = {}
    raw_pass = sum(1 for v in report["worlds"].values() if v.get("pass"))
    raw_n = len(report["worlds"])
    kept = {}
    for w, v in report["worlds"].items():
        info = meas.get(w)
        if info is not None and not info.get("measurable", True):
            v["excluded"] = True
            v["exclude_reason"] = info.get("reason") or "ceiling: not measurable"
        else:
            v["excluded"] = False
            kept[w] = v
    n_pass = sum(1 for v in kept.values() if v.get("pass"))
    n_w = len(kept)
    need = max(1, (3 * n_w + 4) // 5) if n_w else 1
    vd = report.setdefault("verdict", {})
    vd["n_pass_worlds_raw"] = raw_pass
    vd["n_worlds_raw"] = raw_n
    vd["n_pass_worlds"] = n_pass
    vd["n_worlds"] = n_w
    vd["excluded_worlds"] = [w for w, v in report["worlds"].items()
                             if v.get("excluded")]
    vd["need"] = need
    vd["ok"] = bool(n_pass >= need)
    vd["l0_ok"] = all(bool(v.get("l0_ok")) for v in kept.values()) if kept else False
    vd["gate_rule"] = (f">= {need}/{n_w} 可测世界（id_acc_mlp ≥ {ID_ACC_MIN}（上限不足时"
                       f" ≥ {ID_ACC_REL}×上限）且 margin_win_diff > {MARGIN_WIN_MIN} "
                       f"且 sens_diff > {SENS_MIN}）")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds",
                    default="dungeon,sokoban,minesweeper,hanoi,auction",
                    help="L0 的五世界默认集；sudoku4 已按界面超限移出（见 INTERFACE_EXCLUDED），"
                         "auction 补位（id_mlp 0.97 / lift 0.15）")
    ap.add_argument("--samples", type=int, default=512,
                    help="每个世界每种子生成的步数（≈检索样本数）")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--ceiling", default=str(ROOT / "training/trace/analysis"
                                            "/ceiling/ceiling.json"),
                    help="ceiling 前置门结果；不可测世界会被排除出总判")
    ap.add_argument("--out",
                    default=str(ROOT / "training/trace/analysis/shadow_multi"))
    ap.add_argument("--probe-hid", type=int, default=MLP_HIDDEN,
                    help="id_acc MLP 探针的隐层宽度（诊断用：区分'探针欠拟合'与'表征缺信息'）")
    ap.add_argument("--probe-epochs", type=int, default=MLP_EPOCHS,
                    help="id_acc MLP 探针的训练轮数")
    ap.add_argument("--readout", default="",
                    help="可选：夜班读出 W 的 JSON（64×64 平矩阵，或按世界分桶的 "
                         "blob/{\"W\":{world:64×64}}；分桶时只作用于同名世界）")
    args = ap.parse_args()

    readout_map: dict | None = None
    if args.readout:
        import json as _json
        with open(args.readout, "r", encoding="utf-8") as _f:
            blob = _json.load(_f)
        if isinstance(blob, dict) and "W" in blob:
            blob = blob["W"]
        if isinstance(blob, dict):
            readout_map = {str(k): np.asarray(v, dtype=np.float32).reshape(64, 64)
                           for k, v in blob.items()}
        else:
            readout_map = {"*": np.asarray(blob, dtype=np.float32).reshape(64, 64)}

    op = OnnxPredictor()
    if not op.available():
        print("SKIP | onnxruntime 或 trace_w.onnx 缺失")
        return 2
    sess = op.rt.session()

    worlds = [w.strip() for w in args.worlds.split(",") if w.strip()]
    report = {"onnx": str(op.path), "batch": BATCH, "shuffle": True,
              "gate": "L0'",
              "thresholds": {"next_top1": NEXT_TOP1_MIN,
                             "lift": NEXT_TOP1_LIFT,
                             "lift_ci_lo": LIFT_CI_LO,
                             "top1_random": round(RANDOM_TOP1, 6),
                             "id_acc": ID_ACC_MIN,
                             "id_acc_rel": ID_ACC_REL,
                             "margin_win": MARGIN_WIN_MIN,
                             "sens": SENS_MIN},
              "worlds": {}}

    def _mean(rows: list, key: str):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    all_hm, all_hn = [], []
    for w in worlds:
        # 分桶读出：只给同名世界挂 W；没有桶 = 不修正（跨世界不借矩阵）。
        ro = None
        if readout_map:
            ro = readout_map.get(w)
            if ro is None:
                ro = readout_map.get("*")
        per_seed = [_eval_world(w, args.samples, args.seed0 + i, sess,
                                args.probe_hid, args.probe_epochs,
                                readout=ro)
                    for i in range(args.seeds)]
        hm = np.concatenate([r.pop("hit_model") for r in per_seed]) \
            if per_seed else np.zeros(0, bool)
        hn = np.concatenate([r.pop("hit_noop") for r in per_seed]) \
            if per_seed else np.zeros(0, bool)
        ok = [r for r in per_seed if r["n"]]
        lo, hi = _bootstrap_lift(hm.astype(float), hn.astype(float))
        t1 = float(hm.mean()) if len(hm) else None
        n1 = float(hn.mean()) if len(hn) else None
        p1 = (float(np.mean([r["perm_top1"] for r in ok])) if ok else None)
        t1s = _mean(ok, "next_top1_state")
        p1s = _mean(ok, "perm_top1_state")
        above_random = t1 is not None and t1 > RANDOM_TOP1
        cp = _mean(ok, "cos_perm")
        pc = _mean(ok, "pair_cos")          # 历史字段，不再进门
        id_acc = _mean(ok, "id_acc")
        id_acc_mlp = _mean(ok, "id_acc_mlp")
        id_ceil = _mean(ok, "id_ceiling")
        margin = _mean(ok, "margin")
        margin_win = _mean(ok, "margin_win")
        sens = _mean(ok, "sens")
        margin_win_diff = _mean(ok, "margin_win_diff")
        sens_diff = _mean(ok, "sens_diff")
        same_ratio = _mean(ok, "same_action_ratio")
        id_primary = id_acc_mlp if id_acc_mlp is not None else id_acc
        need = id_need(id_ceil)
        l0_ok = bool(id_primary is not None and id_primary >= need
                     and margin_win_diff is not None
                     and margin_win_diff > MARGIN_WIN_MIN
                     and sens_diff is not None and sens_diff > SENS_MIN)
        report["worlds"][w] = {
            "seeds": per_seed,
            "n": int(len(hm)),
            "readout_bucket": bool(ro is not None),
            "next_top1": None if t1 is None else round(t1, 4),
            "top1_above_random": bool(above_random),
            "noop_top1": None if n1 is None else round(n1, 4),
            "perm_top1": None if p1 is None else round(p1, 4),
            "lift_history": None if t1 is None else round(t1 - n1, 4),
            "lift_ci": [round(lo, 4), round(hi, 4)],
            "lift_mean": (round(float(np.mean([r["lift_history"] for r in ok])), 4)
                          if ok else None),
            "perm_lift": None if (t1 is None or p1 is None) else round(t1 - p1, 4),
            "next_top1_state": None if t1s is None else round(t1s, 4),
            "perm_top1_state": None if p1s is None else round(p1s, 4),
            "perm_lift_state": (None if (t1s is None or p1s is None)
                                else round(t1s - p1s, 4)),
            "perm_lift_diff": _mean(ok, "perm_lift_diff"),
            "perm_lift_state_diff": _mean(ok, "perm_lift_state_diff"),
            "n_diff_perm": int(sum(r.get("n_diff_perm") or 0 for r in ok)),
            "cos_perm": None if cp is None else round(cp, 6),
            "pair_cos": None if pc is None else round(pc, 6),
            "id_acc": None if id_acc is None else round(id_acc, 4),
            "id_acc_mlp": None if id_acc_mlp is None else round(id_acc_mlp, 4),
            "id_ceiling": None if id_ceil is None else round(id_ceil, 4),
            "id_need": round(need, 4),
            "margin": None if margin is None else round(margin, 6),
            "margin_win": None if margin_win is None else round(margin_win, 4),
            "sens": None if sens is None else round(sens, 6),
            "margin_win_diff": (None if margin_win_diff is None
                                else round(margin_win_diff, 4)),
            "sens_diff": None if sens_diff is None else round(sens_diff, 6),
            "same_action_ratio": (None if same_ratio is None
                                  else round(same_ratio, 4)),
            "l0_ok": bool(l0_ok),
            "interface_excluded": w in INTERFACE_EXCLUDED,
            "n_pass": sum(1 for r in per_seed if r["pass"]),
            "n_seeds": len(per_seed),
            "pass": bool(l0_ok),
            "lift_pass": bool(lo > LIFT_CI_LO and above_random),
        }
        if len(hm):
            all_hm.append(hm); all_hn.append(hn)
        v = report["worlds"][w]
        print(f"[{w}] n={v['n']} next={v['next_top1']} noop={v['noop_top1']} "
              f"perm={v['perm_top1']} lift_history={v['lift_history']} "
              f"ci={v['lift_ci']} id_acc={v['id_acc']} "
              f"id_mlp={v['id_acc_mlp']} ceil={v['id_ceiling']} "
              f"need={v['id_need']} "
              f"state_next={v['next_top1_state']} "
              f"state_perm={v['perm_top1_state']} "
              f"state_perm_lift={v['perm_lift_state']} "
              f"state_perm_lift_diff={v['perm_lift_state_diff']} "
              f"margin={v['margin']} margin_win={v['margin_win']} "
              f"mw_diff={v['margin_win_diff']} sens={v['sens']} "
              f"sens_diff={v['sens_diff']} same={v['same_action_ratio']} "
              f"pair_cos={v['pair_cos']} "
              f"l0'={v['l0_ok']} pass={v['pass']} "
              f"lift_pass={v['lift_pass']} "
              f"({v['n_pass']}/{v['n_seeds']} seeds)", flush=True)

    n_pass_w = sum(1 for v in report["worlds"].values() if v["pass"])
    n_w = len(report["worlds"])
    report["verdict"] = {
        "n_pass_worlds": n_pass_w,
        "n_worlds": n_w,
        "gate": "L0'",
        "gate_rule": (f">=3/5 世界（id_acc_mlp ≥ {ID_ACC_MIN}（上限不足时 ≥ "
                      f"{ID_ACC_REL}×上限）且 margin_win_diff > {MARGIN_WIN_MIN} "
                      f"且 sens_diff > {SENS_MIN}）"),
        "ok": bool(n_pass_w >= 3),
        "l0_gate": (f"界面内世界 id_acc_mlp ≥ {ID_ACC_MIN}（或 ≥ {ID_ACC_REL}×上限）"
                    f" 且 margin_win_diff > {MARGIN_WIN_MIN} 且 sens_diff > "
                    f"{SENS_MIN}（pair_cos 仅作历史；界面超限世界不计入合取）"),
        "l0_ok": all(v.get("l0_ok") for k, v in report["worlds"].items()
                     if v.get("n") and k not in INTERFACE_EXCLUDED),
        "interface_excluded": {k: INTERFACE_EXCLUDED[k]
                               for k in report["worlds"] if k in INTERFACE_EXCLUDED},
    }
    if all_hm:
        lo, hi = _bootstrap_lift(np.concatenate(all_hm).astype(float),
                                 np.concatenate(all_hn).astype(float))
        report["verdict"]["pooled_lift_ci"] = [round(lo, 4), round(hi, 4)]

    apply_ceiling(report, Path(args.ceiling) if args.ceiling else None)
    vd = report["verdict"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "shadow_multi.json"
    f.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                 encoding="utf-8")
    print(f"\n总判（L0'）：{vd['n_pass_worlds']}/{vd['n_worlds']} 个可测世界"
          f"（需 ≥{vd['need']}；原始 {vd['n_pass_worlds_raw']}/"
          f"{vd['n_worlds_raw']}）→ {'PASS' if vd['ok'] else 'FAIL'}")
    if vd["excluded_worlds"]:
        print("已按 ceiling 排除：", ", ".join(vd["excluded_worlds"]))
    print("已写", f)
    return 0 if vd["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
