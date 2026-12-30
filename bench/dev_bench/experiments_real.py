"""真实决策链实验（v4_1_jepa §9C 补充 · 2026-12-17）：实验 1 在真实世界流上的口径。

玩具环境 `experiments.exp1_darknet_cancel` 用合成 z 流验证抵消门机制（10k 拍、
5% 突变、阈值可调）；本模块把同一套门放到**真实 dungeon 决策链**上：
  · z / σ 来自四 ONNX 活体视图板（ViewBoard.observe，单线程 ORT）
  · θ_cancel 来自板上在线滑窗分位（`e_t` p95，随机触发后自动适应）
  · 5% 突变 = 玩家被瞬移到远离当前格子的空地（规则突变的可观测代理）
记录真实指标（抵消率 / 突变召回 / 分离度），**不据此放水**：真实流表现如实报告。
"""
from __future__ import annotations

import copy
import random

import numpy as np


def _dungeon_cells(state: dict):
    m = state.get("map") or {}
    walls = {tuple(w) for w in (m.get("walls") or [])}
    r = int(m.get("round") or 1)
    # 地图边长随 round 增大；从 walls 反推（walls 覆盖边界）
    size = 8
    try:
        size = max(max(int(a) for a, _ in walls), max(int(b) for _, b in walls)) + 1
    except ValueError:
        pass
    return [(x, y) for x in range(size) for y in range(size)
            if (x, y) not in walls], walls


def _mutate_teleport(st: dict, rng: random.Random) -> dict:
    """规则突变代理：把玩家瞬移到远处空地（可观测的大状态跳）。"""
    cells, _ = _dungeon_cells(st)
    if not cells:
        return st
    m = copy.deepcopy(st.get("map") or {})
    cur = tuple(int(x) for x in (m.get("player") or (0, 0)))
    far = [c for c in cells if abs(c[0] - cur[0]) + abs(c[1] - cur[1]) >= 3]
    if not far:
        far = cells
    m["player"] = list(rng.choice(far))
    out = dict(st)
    out["map"] = m
    return out


def _roc_auc(pos, neg):
    if not pos or not neg:
        return None
    a = np.asarray(pos, dtype=np.float64)
    b = np.asarray(neg, dtype=np.float64)
    allv = np.concatenate([a, b])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    order = allv.argsort()
    ranks = np.empty(len(allv), dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, ranks)
    ra = ((sums / cnt)[inv])[:len(a)].sum()
    return round(float((ra - len(a) * (len(a) + 1) / 2.0) / (len(a) * len(b))), 4)


def _safe_auc(pos, neg) -> float:
    """ROC-AUC with degenerate single-class edge cases returning 0.5."""
    val = _roc_auc(pos, neg)
    return 0.5 if val is None else float(val)


def _recall_at_fpr07(pos, neg):
    if not pos or not neg:
        return None
    thr = float(np.quantile(np.asarray(neg, np.float64), 0.93))
    return round(float(np.mean(np.asarray(pos, np.float64) >= thr)), 4)


def _active_rows(enc: dict) -> np.ndarray:
    X = np.asarray(enc.get("X"), dtype=np.float32)
    if X.ndim == 3:
        X = X[0]
    m = enc.get("mask")
    if m is not None:
        mask = np.asarray(m, dtype=np.float32).reshape(-1) > 0.5
        if mask.shape[0] == X.shape[0]:
            return X[mask]
    return X


def _active_keys(enc: dict) -> tuple[set, str]:
    """Extract raw entity key set (v4_keys on valid mask rows; fallback to row tuples)."""
    raw_keys = enc.get("v4_keys")
    if raw_keys is not None:
        m = enc.get("mask")
        if m is not None:
            mask = np.asarray(m, dtype=np.float32).reshape(-1) > 0.5
            ks = {str(k) for i, k in enumerate(raw_keys)
                  if i < len(mask) and mask[i]}
        else:
            ks = {str(k) for k in raw_keys}
        return ks, "v4_keys"
    rows = _active_rows(enc)
    return {tuple(np.round(r, 6).tolist()) for r in rows}, "row_tuples"


def _trivial_frame_scores(enc_cur: dict, enc_prev: dict) -> tuple[float, float, float, str]:
    """Zero-parameter frame-diff baselines: (sym_chamfer, mean_x_l2, key_jaccard_dist, key_src)."""
    a = _active_rows(enc_cur)
    b = _active_rows(enc_prev)
    if a.size == 0 and b.size == 0:
        chamfer, mean_x = 0.0, 0.0
    elif a.size == 0 or b.size == 0:
        ne = a if b.size == 0 else b
        mu = ne.mean(axis=0)
        chamfer = float(np.linalg.norm(mu))
        mean_x = chamfer
    else:
        diff = a[:, None, :] - b[None, :, :]
        d = np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=-1)))
        chamfer = 0.5 * (float(d.min(axis=1).mean()) + float(d.min(axis=0).mean()))
        mean_x = float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)))
    ka, src = _active_keys(enc_cur)
    kb, _ = _active_keys(enc_prev)
    union = len(ka | kb)
    jacc = 0.0 if union == 0 else 1.0 - (len(ka & kb) / float(union))
    return chamfer, mean_x, jacc, src


def exp1_real_cancel(n_ticks: int = 300, mutation_rate: float = 0.05,
                     seed: int = 0) -> dict:
    """真实 dungeon 流（四 ONNX 活体板）上的抵消门指标（如实用诊断，不改阈值）。"""
    from mk.kernel import MiniKernel
    from mk.worlds import dungeon as D
    from mk import trace_adapter as TA, wso_views as wv

    k = MiniKernel(":memory:")
    k.kv_set("dungeon.seed", str(7 + int(seed)))
    k.kv_set("dungeon.seed_n", "0")
    try:
        if not D._load(k):
            D._save(k, D._new_state(k))
        board = wv.ViewBoard()
        TA.v4_reset_tokens()
        rng = random.Random(seed)
        nrng = np.random.default_rng(seed)
        regular = cancelled = mut = ignited = 0
        slot_cancelled = slot_ignited = 0
        et_reg, et_mut = [], []
        ets_reg, ets_mut = [], []
        ch_reg, ch_mut = [], []
        mx_reg, mx_mut = [], []
        kj_reg, kj_mut = [], []
        key_src = "v4_keys"
        thetas = []
        slot_thetas = []
        prev_mut = False          # 上一拍是否瞬移（lag1 归类用）
        prev_enc = None
        for t in range(int(n_ticks)):
            st = D._load(k)
            affs = D.affordances(k)
            if not affs:
                break
            aid = rng.choice([a["id"] for a in affs])
            sem = D.semantics(aid)
            enc = TA.encode(st, aid, world="dungeon", sem=sem,
                            affordances=affs, step=t)
            v = board.observe(enc, enc["c_a"])
            et = float(v["W"]["e_t"])
            th = float(v["W"]["theta_cancel"])
            ets = float(v["W"].get("e_t_slot", 0.0))
            ths = float(v["W"].get("theta_slot", 0.35))
            thetas.append(th)
            slot_thetas.append(ths)
            # lag1 对齐（2026-12-18 修正）：`observe` 算出的 e_t 是**上一拍** apply
            # 造成的 (t-1→t) 变化量；而 `is_mut` 是本拍尚未执行的突变决策。
            # 旧版直接拿本拍 is_mut 给该 e_t 归类 → 突变效应被错记到下一拍，
            # 导致 mutation_recall / cancel_rate 系统性失真。改用上一拍的标记归类。
            is_mut = bool(nrng.random() < float(mutation_rate))
            if t > 0 and prev_enc is not None:
                ch_d, mx_d, kj_d, key_src = _trivial_frame_scores(enc, prev_enc)
                if prev_mut:
                    mut += 1
                    et_mut.append(et)
                    ets_mut.append(ets)
                    ch_mut.append(ch_d)
                    mx_mut.append(mx_d)
                    kj_mut.append(kj_d)
                    ignited += 0 if et < th else 1
                    slot_ignited += 0 if ets < ths else 1
                else:
                    regular += 1
                    et_reg.append(et)
                    ets_reg.append(ets)
                    ch_reg.append(ch_d)
                    mx_reg.append(mx_d)
                    kj_reg.append(kj_d)
                    cancelled += 1 if et < th else 0
                    slot_cancelled += 1 if ets < ths else 0
            try:
                D.apply(k, aid)
                if is_mut:
                    st2 = D._load(k)
                    D._save(k, _mutate_teleport(st2, rng))
            except Exception:                              # noqa: BLE001
                pass
            prev_mut = is_mut
            prev_enc = enc

        return {"n_ticks": int(n_ticks), "regular": regular, "mutation": mut,
                "cancel_rate": round(cancelled / max(1, regular), 4),
                "mutation_recall": round(ignited / max(1, mut), 4),
                "e_t_regular_mean": round(float(np.mean(et_reg)), 4) if et_reg else None,
                "e_t_mutation_mean": round(float(np.mean(et_mut)), 4) if et_mut else None,
                "separation": round(float(np.mean(et_mut) - np.mean(et_reg)), 4)
                if (et_reg and et_mut) else None,
                "theta_final": round(float(thetas[-1]) if thetas else 0.0, 4),
                "z_auc": _roc_auc(et_mut, et_reg),
                "z_recall_at_fpr07": _recall_at_fpr07(et_mut, et_reg),
                "slot_cancel_rate": round(slot_cancelled / max(1, regular), 4),
                "slot_mutation_recall": round(slot_ignited / max(1, mut), 4),
                "slot_separation": round(float(np.mean(ets_mut) - np.mean(ets_reg)), 4)
                if (ets_reg and ets_mut) else None,
                "slot_auc": _roc_auc(ets_mut, ets_reg),
                "slot_recall_at_fpr07": _recall_at_fpr07(ets_mut, ets_reg),
                "slot_theta_final": round(float(slot_thetas[-1]) if slot_thetas else 0.0, 4),
                "trivial_chamfer_auc": _safe_auc(ch_mut, ch_reg),
                "trivial_mean_x_auc": _safe_auc(mx_mut, mx_reg),
                "trivial_key_jaccard_auc": _safe_auc(kj_mut, kj_reg),
                "trivial_key_source": key_src,
                "note": "真实链路诊断：并列报告旧 Δz(e_t)、新 ΔS(e_t_slot) 与零参数帧差基线（阈值均在线 p95）"}
    finally:
        k.close()


_OPP_DIR = {"n": "s", "s": "n", "e": "w", "w": "e"}


def exp1_implicit_ruleflip(n_ticks: int = 200, flip_rate: float = 0.05,
                           seed: int = 0) -> dict:
    """非瞬移隐式规则翻转基准：命令 move:d 时以 flip_rate 概率改为反向（或其它合法 1 格移动）。

    单步 ||ΔX|| 与正常移动同量级（1 格），用于区分动作条件世界模型惊讶与朴素帧差检测器。
    """
    from mk.kernel import MiniKernel
    from mk.worlds import dungeon as D
    from mk import trace_adapter as TA, wso_views as wv

    k = MiniKernel(":memory:")
    k.kv_set("dungeon.seed", str(17 + int(seed)))
    k.kv_set("dungeon.seed_n", "0")
    try:
        if not D._load(k):
            D._save(k, D._new_state(k))
        board = None
        model_loaded = False
        try:
            b = wv.ViewBoard()
            if b.available():
                board = b
                model_loaded = True
        except Exception:                                  # noqa: BLE001
            board = None
            model_loaded = False
        TA.v4_reset_tokens()
        rng = random.Random(seed)
        nrng = np.random.default_rng(seed)

        regular = cancelled = flips = ignited = 0
        slot_cancelled = slot_ignited = 0
        et_reg, et_flip = [], []
        ets_reg, ets_flip = [], []
        ch_reg, ch_flip = [], []
        mx_reg, mx_flip = [], []
        kj_reg, kj_flip = [], []
        key_src = "v4_keys"
        thetas, slot_thetas = [], []
        prev_flip = False
        prev_was_move = False
        prev_enc = None

        for t in range(int(n_ticks)):
            st = D._load(k)
            affs = D.affordances(k)
            if not affs:
                break
            move_ids = [a["id"] for a in affs if str(a.get("id", "")).startswith("move:")]
            aid = rng.choice(move_ids if move_ids else [a["id"] for a in affs])
            sem = D.semantics(aid)
            enc = TA.encode(st, aid, world="dungeon", sem=sem,
                            affordances=affs, step=t)
            et = ets = 0.0
            th = ths = 0.35
            if model_loaded and board is not None:
                v = board.observe(enc, enc["c_a"])
                et = float(v["W"]["e_t"])
                th = float(v["W"]["theta_cancel"])
                ets = float(v["W"].get("e_t_slot", 0.0))
                ths = float(v["W"].get("theta_slot", 0.35))
                thetas.append(th)
                slot_thetas.append(ths)

            if t > 0 and prev_enc is not None and prev_was_move:
                ch_d, mx_d, kj_d, key_src = _trivial_frame_scores(enc, prev_enc)
                if prev_flip:
                    flips += 1
                    ch_flip.append(ch_d)
                    mx_flip.append(mx_d)
                    kj_flip.append(kj_d)
                    if model_loaded:
                        et_flip.append(et)
                        ets_flip.append(ets)
                        ignited += 0 if et < th else 1
                        slot_ignited += 0 if ets < ths else 1
                else:
                    regular += 1
                    ch_reg.append(ch_d)
                    mx_reg.append(mx_d)
                    kj_reg.append(kj_d)
                    if model_loaded:
                        et_reg.append(et)
                        ets_reg.append(ets)
                        cancelled += 1 if et < th else 0
                        slot_cancelled += 1 if ets < ths else 0

            want_flip = bool(nrng.random() < float(flip_rate))
            exec_aid = aid
            did_flip = False
            was_move = str(aid).startswith("move:")
            if want_flip and was_move and len(move_ids) >= 2:
                d_cur = aid.split(":", 1)[1].lower()
                opp_id = f"move:{_OPP_DIR.get(d_cur, '')}"
                if opp_id in move_ids:
                    exec_aid = opp_id
                else:
                    exec_aid = rng.choice([m_id for m_id in move_ids if m_id != aid])
                did_flip = True
            try:
                D.apply(k, exec_aid)
            except Exception:                              # noqa: BLE001
                did_flip = False
                was_move = False
            prev_flip = did_flip
            prev_was_move = was_move
            prev_enc = enc

        return {
            "n_ticks": int(n_ticks),
            "model_loaded": model_loaded,
            "regular": regular,
            "flips": flips,
            "trivial_chamfer_auc": _safe_auc(ch_flip, ch_reg),
            "trivial_mean_x_auc": _safe_auc(mx_flip, mx_reg),
            "trivial_key_jaccard_auc": _safe_auc(kj_flip, kj_reg),
            "trivial_key_source": key_src,
            "chamfer_reg_mean": round(float(np.mean(ch_reg)), 4) if ch_reg else None,
            "chamfer_flip_mean": round(float(np.mean(ch_flip)), 4) if ch_flip else None,
            "mean_x_reg_mean": round(float(np.mean(mx_reg)), 4) if mx_reg else None,
            "mean_x_flip_mean": round(float(np.mean(mx_flip)), 4) if mx_flip else None,
            "cancel_rate": round(cancelled / max(1, regular), 4) if model_loaded else None,
            "flip_recall": round(ignited / max(1, flips), 4) if model_loaded else None,
            "e_t_regular_mean": round(float(np.mean(et_reg)), 4) if et_reg else None,
            "e_t_flip_mean": round(float(np.mean(et_flip)), 4) if et_flip else None,
            "z_auc": _safe_auc(et_flip, et_reg) if model_loaded else None,
            "z_recall_at_fpr07": _recall_at_fpr07(et_flip, et_reg) if model_loaded else None,
            "theta_final": round(float(thetas[-1]) if thetas else 0.0, 4) if model_loaded else None,
            "slot_cancel_rate": round(slot_cancelled / max(1, regular), 4) if model_loaded else None,
            "slot_flip_recall": round(slot_ignited / max(1, flips), 4) if model_loaded else None,
            "slot_auc": _safe_auc(ets_flip, ets_reg) if model_loaded else None,
            "slot_recall_at_fpr07": _recall_at_fpr07(ets_flip, ets_reg) if model_loaded else None,
            "slot_theta_final": round(float(slot_thetas[-1]) if slot_thetas else 0.0, 4) if model_loaded else None,
            "note": "非瞬移隐式规则翻转（move 反向/滑移，单步 1 格位移）：检验动作条件残差 e_t 与零参数帧差基线的分离度",
        }
    finally:
        k.close()


__all__ = ["exp1_real_cancel", "exp1_implicit_ruleflip"]
