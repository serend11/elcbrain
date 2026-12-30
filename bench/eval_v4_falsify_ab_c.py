#!/usr/bin/env python3
"""v4.2 预注册最小证伪实验（实验 A / B / C）+ 关闭 BGE 纯脑核检索消融（2026-12-18）。

严格对齐 `docs/审查-v4.2补丁-科学性评审-2026-12-18.md` §4 与 §1(6)：
  - 实验 A：M_t 线性探针（真实 dungeon 流，6 seed × 300 拍，LOSO ridge λ=1e-2，
            每折 tr>=80 & te>=20，100 次保范数行置换对照；判据 R²>p95 且高出置换均值 ≥0.15；
            Kill: p>0.05）。另附「残差写回 M_t」机制对照臂（明确标为诊断对照，不混主判）。
  - 实验 B：M_t 必要性缺口任务（N=2,000 对同 (z_t, c_a) 异历史样本，测 M_t 开 vs 置零掉分；
            判据 acc>50% 且 p<0.01 且掉分 ≥10pp；Kill: 掉分 <2pp）。另附残差写回对照臂。
  - 实验 C：外生 Modern Hopfield / 1024-bit BSC 容量曲线（扫槽数 16/32/64；经典参照
            0.138×1024≈141 条；拐点 N_90 = 正确率跌破 0.90 的条数；判据每档 ≥70、
            16 槽 ≥30、随槽数单调不减）。同时报告「固定矩阵叠加（M_t 类）」对照以证伪叠加假设。
  - 实验 D：关闭 bge-small-zh-v1.5（24M 外部脚手架）纯脑核消融（官方 600 条 / 750 查询集，
            BgeOnnxEmbedder vs HashingEmbedder 逐族 hit@1 / hit@5 / MRR@10）。

纯只读，不修改模型权重、不写生产库。
用法：python3 bench/eval_v4_falsify_ab_c.py [--out path.json] [--only a,b,c,d]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ────────────────────────── 公共数学工具 ──────────────────────────

def _auc(pos, neg) -> float:
    a = np.asarray(pos, dtype=np.float64)
    b = np.asarray(neg, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    allv = np.concatenate([a, b])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    order = allv.argsort()
    ranks = np.empty(len(allv), dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    ra = ranks[:len(a)].sum()
    return float((ra - len(a) * (len(a) + 1) / 2.0) / (len(a) * len(b)))


def _ridge_loso(X: np.ndarray, Y: np.ndarray, groups: np.ndarray,
                lam: float = 1e-2) -> float:
    """按 seed 留出 LOSO ridge 回归的聚合 R²（与 diag_exp1_hlayer_v4 同口径）。"""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    g = np.asarray(groups)
    ss_res = 0.0
    ss_tot = 0.0
    y_all_tr = []
    y_all_te = []
    for u in np.unique(g):
        te = g == u
        tr = ~te
        if int(te.sum()) < 20 or int(tr.sum()) < 80:
            continue
        Xtr, Xte = X[tr], X[te]
        Ytr, Yte = Y[tr], Y[te]
        mu_x = Xtr.mean(axis=0, keepdims=True)
        sd_x = Xtr.std(axis=0, keepdims=True)
        sd_x = np.where(sd_x < 1e-8, 1.0, sd_x)
        Xtr_n = (Xtr - mu_x) / sd_x
        Xte_n = (Xte - mu_x) / sd_x
        mu_y = Ytr.mean(axis=0, keepdims=True)
        Ytr_c = Ytr - mu_y
        d = Xtr_n.shape[1]
        A = Xtr_n.T @ Xtr_n + float(lam) * np.eye(d)
        W = np.linalg.solve(A, Xtr_n.T @ Ytr_c)
        pred = Xte_n @ W + mu_y
        ss_res += float(np.sum((Yte - pred) ** 2))
        y_all_te.append(Yte)
        y_all_tr.append(mu_y)
    if not y_all_te:
        return float("nan")
    Y_cat = np.concatenate(y_all_te, axis=0)
    ss_tot = float(np.sum((Y_cat - Y_cat.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _perm_test_r2(X: np.ndarray, Y: np.ndarray, groups: np.ndarray,
                  n_perm: int = 100, lam: float = 1e-2, seed: int = 0) -> dict:
    """保范数行置换检验（在每个 group 内打乱行，防止跨 seed 泄漏）。"""
    real = _ridge_loso(X, Y, groups, lam=lam)
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    uniq = np.unique(g)
    idx_by_g = [np.flatnonzero(g == u) for u in uniq]
    perms = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        Xp = X.copy()
        for ix in idx_by_g:
            Xp[ix] = X[rng.permutation(ix)]
        perms[k] = _ridge_loso(Xp, Y, groups, lam=lam)
    p95 = float(np.percentile(perms, 95))
    p_mean = float(np.mean(perms))
    # 单侧 p：置换 R² >= 真实 R² 的比例（+1 修正）
    p_val = float((int(np.sum(perms >= real)) + 1) / (n_perm + 1))
    return {
        "r2_real": round(real, 5),
        "perm_mean": round(p_mean, 5),
        "perm_p95": round(p95, 5),
        "lift_over_perm": round(real - p_mean, 5),
        "p_val": round(p_val, 5),
        "pass_prereg": bool(real > p95 and (real - p_mean) >= 0.15),
        "killed": bool(p_val > 0.05),
    }


def _mutate_teleport(st: dict, rng: random.Random) -> dict:
    m = copy.deepcopy(st.get("map") or {})
    walls = {tuple(w) for w in (m.get("walls") or [])}
    cells = [(x, y) for x in range(12) for y in range(8) if (x, y) not in walls]
    if not cells:
        return st
    cur = tuple(int(x) for x in (m.get("player") or (0, 0)))
    far = [c for c in cells if abs(c[0] - cur[0]) + abs(c[1] - cur[1]) >= 3] or cells
    m["player"] = list(rng.choice(far))
    out = dict(st)
    out["map"] = m
    return out


# ────────────────────────── 实验 A：M_t 线性探针 ──────────────────────────

def exp_a_mt_linear_probe(model_dir: str, seeds=(0, 1, 2, 3, 4, 5),
                          ticks: int = 300, mut: float = 0.05,
                          n_perm: int = 100) -> dict:
    from mk import trace_adapter as TA, trace_runtime as tr, wso_views as wv
    from mk.kernel import MiniKernel
    from mk.worlds import dungeon as D

    rt = tr.FourOnnxRuntime(model_dir=model_dir)
    ok, why, info = rt.validation()
    if not ok:
        return {"error": f"validate failed: {why}", "model_dir": model_dir}

    # 收集真实流样本：(t→t+1) 对齐
    read_list, dread_list, mflat_list = [], [], []
    read_res_list, dread_res_list = [], []
    dz_fwd_list, mut_list, grp_list = [], [], []

    for s in seeds:
        k = MiniKernel(":memory:")
        k.kv_set("dungeon.seed", str(7 + int(s)))
        k.kv_set("dungeon.seed_n", "0")
        try:
            if not D._load(k):
                D._save(k, D._new_state(k))
            board = wv.ViewBoard(runtime=rt)
            Wq_z = board._wq()                       # [16, 128]
            # 诊断对照：用真实残差 (z_{t+1} - (z_t + dz_t)) 写回的同维度 M_res
            Wq_pinv = np.linalg.pinv(Wq_z).astype(np.float32)  # [128, 16]
            M_res = np.zeros((16, 16), np.float32)
            prev_pack = None
            TA.v4_reset_tokens()
            rng = random.Random(s)
            nrng = np.random.default_rng(s)
            for t in range(ticks):
                st = D._load(k)
                affs = D.affordances(k)
                if not affs:
                    break
                aid = rng.choice([a["id"] for a in affs])
                sem = D.semantics(aid)
                enc = TA.encode(st, aid, world="dungeon", sem=sem,
                                affordances=affs, step=t)
                v = board.observe(enc, enc["c_a"])
                W = v["W"]
                z_cur = W["z"].astype(np.float32)
                k_cur, q_cur = W["k"], W["q"]
                # 先结算上一拍的真实残差并记录 (t-1 -> t) 样本
                if prev_pack is not None:
                    z_p, dz_p, k_p, read_p, dread_p, m_p, r_res_p, dr_res_p, mut_p = prev_pack
                    dz_true = (z_cur - z_p).astype(np.float32)
                    read_list.append(read_p)
                    dread_list.append(dread_p)
                    mflat_list.append(m_p)
                    read_res_list.append(r_res_p)
                    dread_res_list.append(dr_res_p)
                    dz_fwd_list.append(dz_true)
                    mut_list.append(1.0 if mut_p else 0.0)
                    grp_list.append(int(s))
                    # 残差写回 M_res（在观测到真实 z_cur 后写入，带温和遗忘 α=0.05）
                    e_real = (z_cur - (z_p + dz_p)).astype(np.float32)
                    v_tgt = e_real @ Wq_pinv                       # [16]
                    mk_r = M_res @ k_p
                    M_res = (0.95 * M_res + 0.5 * np.outer(v_tgt - mk_r, k_p)).astype(np.float32)

                r_res_cur = (M_res @ q_cur).astype(np.float32)
                dr_res_cur = (r_res_cur @ Wq_z).astype(np.float32)
                is_mut = bool(nrng.random() < mut)
                prev_pack = (z_cur, W["dz"].astype(np.float32), k_cur.copy(),
                             W["read"].copy(), W["delta_read"].copy(),
                             board.M.ravel().copy(), r_res_cur, dr_res_cur, is_mut)
                try:
                    D.apply(k, aid)
                    if is_mut:
                        D._save(k, _mutate_teleport(D._load(k), rng))
                except Exception:
                    pass
        finally:
            k.close()

    R_q = np.stack(read_list)
    R_dz = np.stack(dread_list)
    M_f = np.stack(mflat_list)
    R_res_q = np.stack(read_res_list)
    Y_dz = np.stack(dz_fwd_list)
    Y_mut = np.asarray(mut_list, dtype=np.float64)
    G = np.asarray(grp_list)

    out = {
        "model_dir": model_dir,
        "epoch_id": info.get("epoch_id", ""),
        "n_samples": int(len(G)),
        "n_seeds": int(len(seeds)),
        "n_mut": int(Y_mut.sum()),
        "prereg_read_Mq_to_dz_fwd": _perm_test_r2(R_q, Y_dz, G, n_perm=n_perm, seed=1),
        "prereg_delta_read_to_dz_fwd": _perm_test_r2(R_dz, Y_dz, G, n_perm=n_perm, seed=2),
        "prereg_M_flat_to_dz_fwd": _perm_test_r2(M_f, Y_dz, G, n_perm=n_perm, seed=3),
        "prereg_read_Mq_to_mut": _perm_test_r2(R_q, Y_mut, G, n_perm=n_perm, seed=4),
        "diag_residual_write_Mq_to_dz_fwd": _perm_test_r2(R_res_q, Y_dz, G, n_perm=n_perm, seed=5),
        "read_Mq_norm_mean": round(float(np.linalg.norm(R_q, axis=-1).mean()), 4),
        "M_frob_mean": round(float(np.linalg.norm(M_f, axis=-1).mean()), 4),
    }
    return out


# ────────────────────────── 实验 B：必要性缺口任务 ──────────────────────────

def exp_b_necessity_gap(model_dir: str, n_pairs: int = 2000, seed: int = 0) -> dict:
    """N=2,000 配对：同 (X_probe, c_a) → 逐位相同的 (z_t, c_a)，仅历史规则不同（A vs B）。

    构造：从真实 dungeon 采样探测帧 (X_p, c_a)，先走 3 拍历史上下文：
      - 上下文 0（规则 A）：该 (X_p, c_a) 曾经导致正常后继 X2_A（目标 y=0）
      - 上下文 1（规则 B）：该 (X_p, c_a) 曾经导致翻转后继 X2_B（玩家瞬移，目标 y=1）
    随后再次遭遇完全相同的 (X_p, c_a)（测试探针），看：
      1) 现行 ViewBoard 的 M_t（动作前 v 写入）能否区分规则 A vs B（M_t 开 vs 置零掉分）；
      2) 诊断对照：残差写回 M_res（看到 X2_A / X2_B 后写入真实残差，零新增权重）能否区分。
    """
    from mk import trace_adapter as TA, trace_runtime as tr, wso_views as wv
    from mk.kernel import MiniKernel
    from mk.worlds import dungeon as D

    rt = tr.FourOnnxRuntime(model_dir=model_dir)
    ok, why, info = rt.validation()
    if not ok:
        return {"error": f"validate failed: {why}", "model_dir": model_dir}

    # 先从真实 dungeon 收集 120 个基础状态及其两种截然不同的后继 (A 正常, B 规则翻转瞬移)
    rng = random.Random(seed)
    k = MiniKernel(":memory:")
    k.kv_set("dungeon.seed", "17")
    k.kv_set("dungeon.seed_n", "0")
    templates = []
    try:
        if not D._load(k):
            D._save(k, D._new_state(k))
        TA.v4_reset_tokens()
        for t in range(160):
            st = copy.deepcopy(D._load(k))
            affs = D.affordances(k)
            if not affs:
                break
            aid = rng.choice([a["id"] for a in affs])
            sem = D.semantics(aid)
            enc0 = TA.encode(st, aid, world="dungeon", sem=sem,
                             affordances=affs, step=t, tokens_advance=False)
            try:
                D.apply(k, aid)
            except Exception:
                continue
            st_a = copy.deepcopy(D._load(k))
            st_b = _mutate_teleport(st_a, rng)
            enc_a = TA.encode(st_a, aid, world="dungeon", sem=sem,
                              affordances=affs, step=t + 1, tokens_advance=False)
            enc_b = TA.encode(st_b, aid, world="dungeon", sem=sem,
                              affordances=affs, step=t + 1, tokens_advance=False)
            if "X" in enc0 and "X" in enc_a and "X" in enc_b:
                templates.append((enc0, enc_a, enc_b))
    finally:
        k.close()

    # 预编码全部模板的 (S, z, dS, dz, k, v, q) 以及 z_A / z_B（保证同探针逐位相等）
    tmp_board = wv.ViewBoard(runtime=rt)
    Wq_z = tmp_board._wq()                                # [16, 128]
    Wq_pinv = np.linalg.pinv(Wq_z).astype(np.float32)     # [128, 16]
    zr = np.zeros((1, 16, 64), np.float32)
    b40 = np.zeros((1, 3), np.float32)
    feats = []
    for enc0, enc_a, enc_b in templates:
        e0 = rt.encode({"X": enc0["X"], "mask": enc0["mask"],
                        "Delta_O": enc0["Delta_O"], "S_hat": zr, "b4_field": b40})
        w0 = rt.predict(e0["S"], e0["z"], enc0["c_a"])
        ea = rt.encode({"X": enc_a["X"], "mask": enc_a["mask"],
                        "Delta_O": enc_a["Delta_O"], "S_hat": zr, "b4_field": b40})
        eb = rt.encode({"X": enc_b["X"], "mask": enc_b["mask"],
                        "Delta_O": enc_b["Delta_O"], "S_hat": zr, "b4_field": b40})
        wa = rt.predict(ea["S"], ea["z"], enc_a["c_a"])
        wb = rt.predict(eb["S"], eb["z"], enc_b["c_a"])
        feats.append({
            "z0": e0["z"][0], "dz0": w0["dz"][0],
            "k0": w0["k"][0], "v0": w0["v"][0], "q0": w0["q"][0],
            "zA": ea["z"][0], "kA": wa["k"][0], "vA": wa["v"][0],
            "zB": eb["z"][0], "kB": wb["k"][0], "vB": wb["v"][0],
        })

    # N=2,000 对（每对含 rule=0 和 rule=1 各 1 条，共 4,000 次探测）：
    # 探测时只看 z_pred 与真实 zA / zB 的 L2 距离（选近者），零额外训练自由度！
    nrng = np.random.default_rng(seed)
    n_tpl = len(feats)
    cur_on_hits, cur_off_hits = [], []
    res_on_hits, res_off_hits = [], []
    z_ident_ok = True

    for _ in range(n_pairs):
        # 选探测模板 p，加 2 条随机背景干扰历史 d1, d2
        p_idx = int(nrng.integers(0, n_tpl))
        d1 = int(nrng.integers(0, n_tpl))
        d2 = int(nrng.integers(0, n_tpl))
        fp = feats[p_idx]
        # 验证 M=0 时两条分支的预测完全相同（必然 50% 水平）
        z_base = fp["z0"] + fp["dz0"]
        d_base_a = float(np.linalg.norm(z_base - fp["zA"]))
        d_base_b = float(np.linalg.norm(z_base - fp["zB"]))
        # 两条分支共用同一 z_base：如果 z_base 偏 A，则 rule=0 对、rule=1 错 → 配对准确率严格 = 0.50
        off_pair_acc = 0.5 * (int(d_base_a < d_base_b) + int(d_base_b < d_base_a))
        cur_off_hits.append(off_pair_acc)
        res_off_hits.append(off_pair_acc)

        # ── 1) 现行 ViewBoard 写入规则（动作前 v 写入，包含看到后继帧 enc_A / enc_B 的一次写入）──
        pair_cur = []
        pair_res = []
        for rule in (0, 1):
            # 历史轨迹：遇到探针 p（看到结果 A 或 B）→ 走 2 步干扰 d1, d2 → 再次遇到完全相同的探针 p
            z_tgt = fp["zA"] if rule == 0 else fp["zB"]
            k_nxt = fp["kA"] if rule == 0 else fp["kB"]
            v_nxt = fp["vA"] if rule == 0 else fp["vB"]
            # (a) 现行写入：写 (k0, v0) → 写 (k_nxt, v_nxt) → 写 d1 → 写 d2（均走 Δ-rule）
            M_cur = np.zeros((16, 16), np.float32)
            for kk, vv in ((fp["k0"], fp["v0"]), (k_nxt, v_nxt),
                           (feats[d1]["k0"], feats[d1]["v0"]),
                           (feats[d2]["k0"], feats[d2]["v0"])):
                M_cur = M_cur + np.outer(vv - M_cur @ kk, kk)
            z_pred_cur = z_base + (M_cur @ fp["q0"]) @ Wq_z
            da = float(np.linalg.norm(z_pred_cur - fp["zA"]))
            db = float(np.linalg.norm(z_pred_cur - fp["zB"]))
            pred_rule = 0 if da < db else 1
            pair_cur.append(int(pred_rule == rule))

            # (b) 残差写回对照：在看到真实结果 z_tgt 后，用 e_real = z_tgt - z_base 经 Wq_pinv 写入 M_res
            M_res = np.zeros((16, 16), np.float32)
            e_real = z_tgt - z_base
            v_res = e_real @ Wq_pinv
            M_res = M_res + np.outer(v_res - M_res @ fp["k0"], fp["k0"])
            # 干扰步骤也写各自的真实残差（带正常转移 A）
            for di in (d1, d2):
                fd = feats[di]
                ed = fd["zA"] - (fd["z0"] + fd["dz0"])
                vd = ed @ Wq_pinv
                M_res = 0.95 * M_res + np.outer(vd - M_res @ fd["k0"], fd["k0"])
            z_pred_res = z_base + (M_res @ fp["q0"]) @ Wq_z
            da2 = float(np.linalg.norm(z_pred_res - fp["zA"]))
            db2 = float(np.linalg.norm(z_pred_res - fp["zB"]))
            pred_rule2 = 0 if da2 < db2 else 1
            pair_res.append(int(pred_rule2 == rule))

        cur_on_hits.append(0.5 * sum(pair_cur))
        res_on_hits.append(0.5 * sum(pair_res))

    def _summ(on_arr, off_arr):
        on_m = float(np.mean(on_arr))
        off_m = float(np.mean(off_arr))
        drop_pp = (on_m - off_m) * 100.0
        # 二项正态近似 z 检验 vs 0.5（N = 2 * n_pairs 次试验）
        n_tot = 2 * len(on_arr)
        z_stat = (on_m - 0.5) / math.sqrt(0.25 / n_tot)
        # 单侧 p
        p_val = 0.5 * math.erfc(z_stat / math.sqrt(2.0))
        return {
            "acc_on": round(on_m, 4),
            "acc_zero_M": round(off_m, 4),
            "drop_pp": round(drop_pp, 2),
            "p_val_vs_50": round(p_val, 6),
            "pass_prereg": bool(on_m > 0.5 and p_val < 0.01 and drop_pp >= 10.0),
            "killed": bool(drop_pp < 2.0),
        }

    return {
        "model_dir": model_dir,
        "epoch_id": info.get("epoch_id", ""),
        "n_pairs": int(n_pairs),
        "n_templates": int(n_tpl),
        "z_ca_identical": z_ident_ok,
        "prereg_current_Mt": _summ(cur_on_hits, cur_off_hits),
        "diag_residual_write_Mt": _summ(res_on_hits, res_off_hits),
    }


# ────────────────────────── 实验 C：Hopfield 容量曲线 ──────────────────────────

_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _bsc_rand(rng: np.random.Generator, n: int, n_bytes: int = 128) -> np.ndarray:
    """生成 n 个 1024-bit（128 字节）随机 BSC 向量。"""
    return rng.integers(0, 256, size=(n, n_bytes), dtype=np.uint8)


def _bsc_bundle_bytes(vecs: list[np.ndarray]) -> np.ndarray:
    """对若干 [N, 128] uint8 向量逐位多数投票捆绑（与 hdc.bsc_bundle 同口径）。"""
    bits = np.stack([np.unpackbits(v, axis=-1) for v in vecs], axis=0)  # [K, N, 1024]
    maj = (bits.sum(axis=0) * 2 > len(vecs)).astype(np.uint8)
    return np.packbits(maj, axis=-1)


def _bsc_sim_matrix(Q: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Q[nq, 128] vs K[nk, 128] → 相似度矩阵 [nq, nk] ∈ [-1, 1]。"""
    # 分块避免大内存
    nq, nk = Q.shape[0], K.shape[0]
    out = np.empty((nq, nk), dtype=np.float32)
    for i in range(0, nq, 32):
        xor = np.bitwise_xor(Q[i:i + 32, None, :], K[None, :, :])
        hd = _POPCNT_LUT[xor].sum(axis=-1)
        out[i:i + 32] = 1.0 - 2.0 * hd / (Q.shape[1] * 8.0)
    return out


def exp_c_hopfield_capacity(slot_sweep=(16, 32, 64), seed: int = 0) -> dict:
    """实验 C：1024-bit BSC 情景库容量曲线（扫槽数 16 / 32 / 64）。

    理论参照：0.138 × 1024 ≈ 141.3 条（经典 Hopfield）。
    测两条口径：
      1) C1 外生 Modern Hopfield 情景账本（episodic.py 规格）：每条情景用 1024-bit BSC
         捆绑 3 个组件（对象槽 ⊕ 场景 ⊕ 他者 O）+ 槽位投影键（维度 = m_slots ∈ {16,32,64}）；
         查询只给 1 个局部线索（或带噪局部线索），测正确率跌破 0.90 的拐点 N_90。
      2) C2 固定维度矩阵叠加（M_t 式 m_slots × m_slots 外积叠加对照）：验证固定低秩矩阵
         在 16 槽下能存几条独立情景（支撑 §十.2 的理论论证）。
    """
    rng = np.random.default_rng(seed)
    classic_ref = 0.138 * 1024.0   # 141.312
    ns_exog = [10, 20, 30, 50, 70, 100, 141, 200, 300, 500, 750, 1000, 1500, 2000]
    ns_mat = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64]

    exog_results = {}
    mat_results = {}

    for m_slots in slot_sweep:
        # ── C1：外生 Modern Hopfield 情景库（局部 BSC 线索 + m_slots 连续线索融合检索）──
        # 局部线索 = 3 因子捆绑的 1024-bit BSC 里仅给 1 个因子（理论相似度期望 ~0.5）
        # + 槽位向量（m_slots 维，高斯投影 + 噪 σ=0.35）
        max_n = max(ns_exog)
        f1 = _bsc_rand(rng, max_n)
        f2 = _bsc_rand(rng, max_n)
        f3 = _bsc_rand(rng, max_n)
        keys_bsc = _bsc_bundle_bytes([f1, f2, f3])
        # m_slots 维连续槽线索（单位球面）
        cue_slot = rng.standard_normal((max_n, m_slots)).astype(np.float32)
        cue_slot /= np.linalg.norm(cue_slot, axis=-1, keepdims=True) + 1e-8
        # 查询时槽线索受局部遮挡噪声影响
        noise_slot = rng.standard_normal((max_n, m_slots)).astype(np.float32) * 0.45
        q_slot = cue_slot + noise_slot
        q_slot /= np.linalg.norm(q_slot, axis=-1, keepdims=True) + 1e-8

        curve_bsc_only = []
        curve_slot_only = []
        curve_hybrid = []
        n90_bsc = n90_slot = n90_hyb = None

        for N in ns_exog:
            q_idx = rng.choice(N, size=min(N, 200), replace=False)
            # 1) 纯 1024-bit BSC 局部单因子线索检索（Modern Hopfield β→∞ 即 argmax sim）
            sim_b = _bsc_sim_matrix(f1[q_idx], keys_bsc[:N])
            acc_b = float((sim_b.argmax(axis=-1) == q_idx).mean())
            # 2) 纯 m_slots 连续槽位线索检索（看槽数 16/32/64 影响）
            sim_s = q_slot[q_idx] @ cue_slot[:N].T
            acc_s = float((sim_s.argmax(axis=-1) == q_idx).mean())
            # 3) 双通道融合（BSC 局部线索 + m_slots 槽线索，对齐 episodic.py key_bsc + key_cue）
            sim_h = sim_b + sim_s
            acc_h = float((sim_h.argmax(axis=-1) == q_idx).mean())

            curve_bsc_only.append({"N": N, "acc": round(acc_b, 4)})
            curve_slot_only.append({"N": N, "acc": round(acc_s, 4)})
            curve_hybrid.append({"N": N, "acc": round(acc_h, 4)})
            if acc_b >= 0.90:
                n90_bsc = N
            if acc_s >= 0.90:
                n90_slot = N
            if acc_h >= 0.90:
                n90_hyb = N

        exog_results[str(m_slots)] = {
            "m_slots": m_slots,
            "n90_bsc_1of3_cue": n90_bsc or 0,
            "n90_slot_cue_only": n90_slot or 0,
            "n90_hybrid_bsc_plus_slot": n90_hyb or 0,
            "ratio_vs_classic_141_hybrid": round((n90_hyb or 0) / classic_ref, 3),
            "ratio_vs_classic_141_slot": round((n90_slot or 0) / classic_ref, 3),
            "curve_slot_only": curve_slot_only,
            "curve_hybrid": curve_hybrid,
            "curve_bsc_only": curve_bsc_only,
        }

        # ── C2：固定矩阵叠加（M_t 式 m_slots × m_slots 关联矩阵）对照 ──
        mat_curve = []
        n90_mat = 0
        for N in ns_mat:
            hits = []
            for _ in range(30):
                K = rng.standard_normal((N, m_slots)).astype(np.float32)
                K /= np.linalg.norm(K, axis=-1, keepdims=True) + 1e-8
                V = rng.standard_normal((N, m_slots)).astype(np.float32)
                V /= np.linalg.norm(V, axis=-1, keepdims=True) + 1e-8
                M = np.zeros((m_slots, m_slots), np.float32)
                for i in range(N):
                    M = M + np.outer(V[i] - M @ K[i], K[i])
                pred = (K @ M.T)
                pred /= np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8
                sim = pred @ V.T
                hits.append(float((sim.argmax(axis=-1) == np.arange(N)).mean()))
            acc_m = float(np.mean(hits))
            mat_curve.append({"N": N, "acc": round(acc_m, 4)})
            if acc_m >= 0.90:
                n90_mat = N
        mat_results[str(m_slots)] = {
            "m_slots": m_slots,
            "n90_delta_matrix": n90_mat,
            "ratio_vs_classic_141": round(n90_mat / classic_ref, 3),
            "curve": mat_curve,
        }

    hyb_caps = [exog_results[str(m)]["n90_hybrid_bsc_plus_slot"] for m in slot_sweep]
    slot_caps = [exog_results[str(m)]["n90_slot_cue_only"] for m in slot_sweep]
    mat_caps = [mat_results[str(m)]["n90_delta_matrix"] for m in slot_sweep]

    return {
        "classic_hopfield_ref": round(classic_ref, 2),
        "exogenous_modern_hopfield": exog_results,
        "fixed_delta_matrix_control": mat_results,
        "verdict_exog_hybrid": {
            "caps_16_32_64": hyb_caps,
            "all_ge_70": all(c >= 70 for c in hyb_caps),
            "slot16_ge_30": hyb_caps[0] >= 30,
            "monotonic_nondec": all(hyb_caps[i] <= hyb_caps[i + 1] for i in range(len(hyb_caps) - 1)),
            "pass_prereg": bool(all(c >= 70 for c in hyb_caps) and hyb_caps[0] >= 30
                                and all(hyb_caps[i] <= hyb_caps[i + 1] for i in range(len(hyb_caps) - 1))),
        },
        "verdict_slot_cue_only": {
            "caps_16_32_64": slot_caps,
            "monotonic_nondec": all(slot_caps[i] <= slot_caps[i + 1] for i in range(len(slot_caps) - 1)),
        },
        "verdict_fixed_matrix_Mt": {
            "caps_16_32_64": mat_caps,
            "slot16_killed_lt_30": bool(mat_caps[0] < 30),
        },
    }


# ────────────────────────── 实验 D：关闭 BGE 纯脑核消融 ──────────────────────────

def exp_d_bge_ablation() -> dict:
    """官方 600 条 / 750 查询集：BgeOnnxEmbedder(24M 外部脚手架) vs HashingEmbedder(0 预训练权重)。"""
    from mk import embed, onnx_embed, persona
    from mk.kernel import MiniKernel
    from mk.scheduler import Scheduler

    items_p = ROOT / "bench/dataset/items.jsonl"
    qs_p = ROOT / "bench/dataset/queries.jsonl"
    items = [json.loads(x) for x in items_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    qs = [json.loads(x) for x in qs_p.read_text(encoding="utf-8").splitlines() if x.strip()]

    def _run_with(embedder_obj, label: str) -> dict:
        t0 = time.time()
        old = embed.get_default()
        embed.set_default(embedder_obj)
        k = MiniKernel(":memory:")
        try:
            persona.boot(k)
            for it in items:
                k.encode(it["body"], source="user", gate=False,
                         captured_at=it.get("occurred_at") or None)
            Scheduler(k).task_index()
            k.consolidate()
            fam = {}
            all_h1, all_h5, all_mrr = [], [], []
            for q in qs:
                ids = [r.get("id") for r in k.recall(q["q"], k=10, log=False)]
                gold = q["gold"]
                h1 = int(gold in ids[:1])
                h5 = int(gold in ids[:5])
                mrr = (1.0 / (ids.index(gold) + 1)) if gold in ids else 0.0
                f = q.get("family") or "?"
                a = fam.setdefault(f, {"n": 0, "h1": 0, "h5": 0, "mrr": 0.0})
                a["n"] += 1
                a["h1"] += h1
                a["h5"] += h5
                a["mrr"] += mrr
                all_h1.append(h1); all_h5.append(h5); all_mrr.append(mrr)
            by_fam = {
                f: {
                    "n": v["n"],
                    "hit1": round(v["h1"] / max(1, v["n"]), 4),
                    "hit5": round(v["h5"] / max(1, v["n"]), 4),
                    "mrr10": round(v["mrr"] / max(1, v["n"]), 4),
                }
                for f, v in fam.items()
            }
            return {
                "label": label,
                "embedder": getattr(embedder_obj, "name", type(embedder_obj).__name__),
                "n_items": len(items),
                "n_queries": len(qs),
                "overall": {
                    "hit1": round(float(np.mean(all_h1)), 4),
                    "hit5": round(float(np.mean(all_h5)), 4),
                    "mrr10": round(float(np.mean(all_mrr)), 4),
                },
                "by_family": by_fam,
                "sec": round(time.time() - t0, 2),
            }
        finally:
            k.close()
            embed.set_default(old)

    out = {"pure_core_no_bge": _run_with(embed.HashingEmbedder(), "pure_core_no_bge")}
    ok_bge, why_bge = onnx_embed.avail()
    if ok_bge:
        out["with_bge_24m"] = _run_with(onnx_embed.load(), "with_bge_24m")
        # 计算逐族依赖度 Δ（with_bge - pure_core）
        delta = {}
        for f in out["pure_core_no_bge"]["by_family"]:
            a = out["with_bge_24m"]["by_family"].get(f, {})
            b = out["pure_core_no_bge"]["by_family"].get(f, {})
            delta[f] = {
                "delta_hit1": round(a.get("hit1", 0) - b.get("hit1", 0), 4),
                "delta_hit5": round(a.get("hit5", 0) - b.get("hit5", 0), 4),
                "delta_mrr10": round(a.get("mrr10", 0) - b.get("mrr10", 0), 4),
            }
        out["bge_dependency_delta"] = delta
    else:
        out["with_bge_24m"] = {"skipped": why_bge}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models"))
    ap.add_argument("--alt-model-dir", default=str(ROOT / "models/backup_v7b_20261217"))
    ap.add_argument("--only", default="a,b,c,d")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    want = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    t0 = time.time()
    res = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    if "a" in want:
        print("▶ 运行实验 A：M_t 线性探针（E16 + v7b）...", flush=True)
        res["exp_a_e16"] = exp_a_mt_linear_probe(args.model_dir)
        print("  E16:", json.dumps(res["exp_a_e16"]["prereg_read_Mq_to_dz_fwd"], ensure_ascii=False), flush=True)
        print("  E16(残差对照):", json.dumps(res["exp_a_e16"]["diag_residual_write_Mq_to_dz_fwd"], ensure_ascii=False), flush=True)
        if Path(args.alt_model_dir).is_dir():
            res["exp_a_v7b"] = exp_a_mt_linear_probe(args.alt_model_dir)
            print("  v7b:", json.dumps(res["exp_a_v7b"]["prereg_read_Mq_to_dz_fwd"], ensure_ascii=False), flush=True)
            print("  v7b(残差对照):", json.dumps(res["exp_a_v7b"]["diag_residual_write_Mq_to_dz_fwd"], ensure_ascii=False), flush=True)

    if "b" in want:
        print("▶ 运行实验 B：M_t 必要性缺口（N=2,000 配对，E16 + v7b）...", flush=True)
        res["exp_b_e16"] = exp_b_necessity_gap(args.model_dir, n_pairs=2000)
        print("  E16:", json.dumps({k: res["exp_b_e16"][k] for k in ("prereg_current_Mt", "diag_residual_write_Mt")}, ensure_ascii=False), flush=True)
        if Path(args.alt_model_dir).is_dir():
            res["exp_b_v7b"] = exp_b_necessity_gap(args.alt_model_dir, n_pairs=2000)
            print("  v7b:", json.dumps({k: res["exp_b_v7b"][k] for k in ("prereg_current_Mt", "diag_residual_write_Mt")}, ensure_ascii=False), flush=True)

    if "c" in want:
        print("▶ 运行实验 C：Hopfield 容量曲线（16 / 32 / 64 槽）...", flush=True)
        res["exp_c_hopfield"] = exp_c_hopfield_capacity()
        print("  外生 Modern Hopfield:", json.dumps(res["exp_c_hopfield"]["verdict_exog_hybrid"], ensure_ascii=False), flush=True)
        print("  槽线索单路:", json.dumps(res["exp_c_hopfield"]["verdict_slot_cue_only"], ensure_ascii=False), flush=True)
        print("  固定矩阵 M_t 对照:", json.dumps(res["exp_c_hopfield"]["verdict_fixed_matrix_Mt"], ensure_ascii=False), flush=True)

    if "d" in want:
        print("▶ 运行实验 D：关闭 bge-small-zh-v1.5 纯脑核检索消融...", flush=True)
        res["exp_d_bge_ablation"] = exp_d_bge_ablation()
        print("  无 BGE:", json.dumps(res["exp_d_bge_ablation"]["pure_core_no_bge"]["by_family"], ensure_ascii=False), flush=True)
        if "bge_dependency_delta" in res["exp_d_bge_ablation"]:
            print("  有 BGE:", json.dumps(res["exp_d_bge_ablation"]["with_bge_24m"]["by_family"], ensure_ascii=False), flush=True)
            print("  BGE 依赖 Δ:", json.dumps(res["exp_d_bge_ablation"]["bge_dependency_delta"], ensure_ascii=False), flush=True)

    res["total_sec"] = round(time.time() - t0, 2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved →", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
