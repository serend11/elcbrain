#!/usr/bin/env python3
"""TRACE 刀：动作可测性前置门（ceiling）——不改权重、不训练。

为什么要有这道门
----------------
  影子基准的 lift/id_acc 只有在「动作真的改变了 latent 里的东西」时才有意义。
  有的世界动作语义恒 0（arg 不区分方向）、有的世界动作后状态不变（Δ=0），
  这类世界里再好的 W 也拿不到分 —— 必须先把它们从刀的门里排除，而不是
  记成模型的失败。

口径
----
  对每个世界采 N 个真实状态；**在同一个状态上取两个不同的合法动作 a、b**
  （各自从同一份状态深拷贝出发 apply），得到 s2_a / s2_b。
  编码 s2_a / s2_b 时**必须复用 s 的 offset**（dungeon 窗口跟着 agent 走
  会让位移在编码里完全不可见，见 gen_multiverse_data._enc_state 的说明）。
  z / z2_a / z2_b 走 ONNX 的 `z` 输出（与动作语义无关，已实测），
  noop 的 `next` 与 z 同一次前向（noop = eff/sel/arg 全 0、avail 全 0）。

  cos_da_db     = mean cos(Δ_a, Δ_b)，Δ_x = z2_x − z（真值 delta 的动作敏感度）
  oracle_margin = mean[ cos(Δ_a, z2_a−z) − cos(Δ_a, z2_b−z) ]
  oracle_win    = 正确动作的 delta 更接近自己 z2 的比例
  oracle_lift   = 用**真值 z2** 做 in-batch 检索的 top1 − noop top1（oracle 上限）
  arg_cover     = 采样到的 arg 类别数 / 9
  coord_diff_ratio（仅 dungeon）= s 与 s2 的 agent 坐标不同的比例

判定：oracle_win > 0.5 且 cos_da_db < 0.99 → measurable，否则 measurable=false
      并写明原因（这类世界必须从刀的门里排除）。

运行：
  training/.venv311/bin/python tests/bench_ceiling.py \
      --worlds dungeon,sudoku4,sokoban,minesweeper,hanoi --n 64
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

# 复用影子基准的前向封装 / 归一化 / 检索口径，保证两处数字可比。
import bench_trace_shadow_multi as BSM               # noqa: E402

GEN = BSM.GEN
TA = BSM.TA
BATCH = BSM.BATCH

from mk.kernel import MiniKernel                    # noqa: E402

N_DEFAULT = 64
SEED_DEFAULT = 1000
ORACLE_WIN_MIN = 0.5
COS_DA_DB_MAX = 0.99
N_ARG_CLASSES = 9
AGENT_T = int(TA.TYPE_ID["agent"])


def _world_mod(world: str):
    """与 gen_multiverse_data.gen_world 同源的世界模块解析。"""
    mod = {"dungeon": GEN.dungeon, "memory_pair": GEN.MP,
           "gomoku": GEN.gomoku, "wordchain": GEN.wordchain}.get(world)
    if mod is None:
        mod = GEN.importlib.import_module(f"mk.worlds.{GEN.WREG.REGISTRY[world]}")
    return mod


def _init_state(mod, k) -> None:
    """与 gen_world 同纪律地开一局。"""
    try:
        mod._save(k, mod._new_state(k, seed=20261203))
    except TypeError:
        try:
            mod._save(k, mod._new_state(k))
        except Exception:
            pass
    except Exception:
        pass


def _sem_ids(mod, world: str, aid: str) -> tuple[int, int, int]:
    """动作 id → (eff, sel, arg)；与 gen_world 的取法逐行一致。"""
    try:
        sem_fn = getattr(mod, "semantics", None)
        sem = sem_fn(aid) if callable(sem_fn) else GEN.lookup(world, aid)
    except Exception:
        sem = GEN.lookup(world, aid)
    try:
        arg = int(round(float(getattr(sem, "arg1", 0.0) or 0.0)))
    except Exception:
        arg = 0
    arg = max(0, min(N_ARG_CLASSES - 1, arg))
    try:
        eff = int(GEN.EFFECT_ID.get(getattr(sem, "effect", "none"), 0))
        sel = int(GEN.SELECTOR_ID.get(getattr(sem, "selector", "none"), 0))
    except Exception:
        eff, sel = 0, 0
    return eff, sel, arg


def _agent_xy(enc: dict):
    """编码槽位里 agent 的坐标（dungeon 用；其它世界返回 None）。"""
    for row in TA.decode_slots(enc["s"], enc["m"]):
        if int(row[0]) == AGENT_T:
            return (int(row[1]), int(row[2]))
    return None


def _advance(mod, k, st0: dict, ids: list, rng) -> None:
    """把世界推进一拍（随机合法动作）；没有合法动作就重开一局。"""
    mod._save(k, copy.deepcopy(st0))
    if not ids:
        _init_state(mod, k)
        return
    try:
        mod.apply(k, ids[int(rng.integers(len(ids)))])
    except Exception:
        _init_state(mod, k)
        return
    if not (mod._load(k) or {}):
        _init_state(mod, k)


def _collect(world: str, n: int, seed: int) -> dict:
    """采 n 个状态，每个状态取两个不同合法动作 → (s, s2_a, s2_b) 编码三元组。"""
    mod = _world_mod(world)
    k = MiniKernel(":memory:")
    if world in ("gomoku", "wordchain"):
        k.kv_set(f"{world}.on", "1")
    _init_state(mod, k)
    rng = np.random.default_rng(seed)

    out = {"base": [], "a": [], "b": [], "args": [], "coord_diff": []}
    guard, max_guard = 0, 40 * n + 200
    while len(out["base"]) < n and guard < max_guard:
        guard += 1
        st0 = copy.deepcopy(mod._load(k) or {})
        if not st0:
            _init_state(mod, k)
            continue
        affs = mod.affordances(k) or []
        ids = [i for i in dict.fromkeys(str(a.get("id") or "") for a in affs) if i]
        if len(ids) < 2:
            _advance(mod, k, st0, ids, rng)
            continue

        i, j = rng.choice(len(ids), size=2, replace=False)
        aid_a, aid_b = ids[int(i)], ids[int(j)]
        enc_b = GEN._enc_state(world, st0, affs)
        if enc_b is None:
            _advance(mod, k, st0, ids, rng)
            continue
        offset = enc_b.get("offset")          # s2 必须复用同一个窗口原点

        pair = []
        for aid in (aid_a, aid_b):
            mod._save(k, copy.deepcopy(st0))
            try:
                mod.apply(k, aid)
                st_x = copy.deepcopy(mod._load(k) or {})
                enc_x = GEN._enc_state(world, st_x, [], offset=offset)
            except Exception:
                enc_x = None
            if enc_x is None:
                break
            pair.append((aid, enc_x))
        mod._save(k, copy.deepcopy(st0))      # 复位：下一拍仍从同一状态出发
        if len(pair) != 2:
            _advance(mod, k, st0, ids, rng)
            continue

        out["base"].append(enc_b)
        out["a"].append(pair[0][1])
        out["b"].append(pair[1][1])
        out["args"] += [_sem_ids(mod, world, aid_a)[2],
                        _sem_ids(mod, world, aid_b)[2]]
        if world == "dungeon":
            xy0 = _agent_xy(enc_b)
            for _, enc_x in pair:
                xy = _agent_xy(enc_x)
                out["coord_diff"].append(
                    bool(xy0 is not None and xy is not None and xy != xy0))
        _advance(mod, k, st0, ids, rng)
    return out


def _stack(rows: list, key: str) -> np.ndarray:
    return np.stack([np.asarray(r[key], np.float32) for r in rows])


def _eval_world(world: str, n: int, seed: int, sess) -> dict:
    col = _collect(world, n, seed)
    got = len(col["base"])
    if got < 2:
        return {"world": world, "n": got, "cos_da_db": None,
                "oracle_margin": None, "oracle_win": None,
                "oracle_top1": None, "noop_top1": None, "oracle_lift": None,
                "arg_cover": 0.0,
                "coord_diff_ratio": None if world != "dungeon" else 0.0,
                "zero_delta_ratio": None, "measurable": False,
                "reason": f"只采到 {got} 个可用状态（合法动作不足 2 个）"}

    gidv = GEN.GIDS.get(world, -1)
    szv = GEN.SIZES.get(world, 7)
    zero = np.zeros(got, np.int64)
    z_all, z2a_all, z2b_all, noop_all = [], [], [], []
    # 与影子基准同口径：固定种子打乱（相邻状态高度相似，负样本会失真）
    order = np.random.default_rng(seed).permutation(got)
    for i in range(0, got, BATCH):
        sl = slice(i, min(i + BATCH, got))
        idx = order[sl]
        base = [col["base"][t] for t in idx]
        sa = [col["a"][t] for t in idx]
        sb = [col["b"][t] for t in idx]
        b = len(idx)
        gid = np.full(b, gidv, np.int64)
        sz = np.full(b, szv, np.int64)
        avail = np.zeros((b, N_ARG_CLASSES), np.float32)
        # z 与 noop next 同一批前向（z 不吃动作语义，已实测）
        o0 = BSM._forward(sess, BSM._feed(
            _stack(base, "s"), _stack(base, "m"), _stack(base, "g"),
            gid, zero[:b], zero[:b], zero[:b], avail, sz))
        oa = BSM._forward(sess, BSM._feed(
            _stack(sa, "s"), _stack(sa, "m"), _stack(sa, "g"),
            gid, zero[:b], zero[:b], zero[:b], avail, sz))
        ob = BSM._forward(sess, BSM._feed(
            _stack(sb, "s"), _stack(sb, "m"), _stack(sb, "g"),
            gid, zero[:b], zero[:b], zero[:b], avail, sz))
        z_all.append(o0["z"])
        noop_all.append(o0["next"])
        z2a_all.append(oa["z"])
        z2b_all.append(ob["z"])

    z = np.concatenate(z_all)
    z2a = np.concatenate(z2a_all)
    z2b = np.concatenate(z2b_all)
    noop = np.concatenate(noop_all)

    da, db = z2a - z, z2b - z
    na, nb = BSM._norm(da), BSM._norm(db)
    cos_ab = (na * nb).sum(1)
    cos_aa = (na * na).sum(1)          # Δ=0 时为 0（不虚报 1）
    cos_da_db = float(cos_ab.mean())
    oracle_margin = float((cos_aa - cos_ab).mean())
    oracle_win = float((cos_aa > cos_ab).mean())
    oracle_top1 = float(BSM._top1_hits(z2a, z2a).mean())
    noop_top1 = float(BSM._top1_hits(noop, z2a).mean())
    zero_delta = float(((np.linalg.norm(da, axis=1) < 1e-8)
                        | (np.linalg.norm(db, axis=1) < 1e-8)).mean())
    arg_cover = len(set(col["args"])) / float(N_ARG_CLASSES)
    cdr = (float(np.mean(col["coord_diff"])) if col["coord_diff"] else None)

    measurable = bool(oracle_win > ORACLE_WIN_MIN and cos_da_db < COS_DA_DB_MAX)
    why = []
    if not (oracle_win > ORACLE_WIN_MIN):
        why.append(f"oracle_win={oracle_win:.4f} ≤ {ORACLE_WIN_MIN}"
                   f"（真值 delta 分不清动作，zero_delta={zero_delta:.4f}）")
    if not (cos_da_db < COS_DA_DB_MAX):
        why.append(f"cos_da_db={cos_da_db:.4f} ≥ {COS_DA_DB_MAX}"
                   "（两个动作的真值 delta 几乎同向）")
    return {"world": world, "n": int(got),
            "cos_da_db": round(cos_da_db, 6),
            "oracle_margin": round(oracle_margin, 6),
            "oracle_win": round(oracle_win, 4),
            "oracle_top1": round(oracle_top1, 4),
            "noop_top1": round(noop_top1, 4),
            "oracle_lift": round(oracle_top1 - noop_top1, 4),
            "arg_cover": round(arg_cover, 4),
            "coord_diff_ratio": None if cdr is None else round(cdr, 4),
            "zero_delta_ratio": round(zero_delta, 4),
            "measurable": measurable,
            "reason": "" if measurable else "；".join(why)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds",
                    default="dungeon,sudoku4,sokoban,minesweeper,hanoi")
    ap.add_argument("--n", type=int, default=N_DEFAULT,
                    help="每个世界采样的状态数（同一状态上取两个不同合法动作）")
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--out",
                    default=str(ROOT / "training/trace/analysis/ceiling"
                                / "ceiling.json"))
    args = ap.parse_args()

    op = BSM.OnnxPredictor()
    if not op.available():
        print("SKIP | onnxruntime 或 trace_w.onnx 缺失")
        return 2
    sess = op.rt.session()

    worlds = [w.strip() for w in args.worlds.split(",") if w.strip()]
    report = {"onnx": str(op.path), "n": args.n, "seed": args.seed,
              "thresholds": {"oracle_win_min": ORACLE_WIN_MIN,
                             "cos_da_db_max": COS_DA_DB_MAX},
              "worlds": {}}
    head = (f"{'world':<12}{'n':>5}{'cos_da_db':>11}{'oracle_win':>12}"
            f"{'oracle_lift':>13}{'arg_cover':>11}{'coord_diff':>12}"
            f"{'measurable':>12}")
    print(head)
    print("-" * len(head))
    for w in worlds:
        v = _eval_world(w, args.n, args.seed, sess)
        report["worlds"][w] = v
        print(f"{w:<12}{v['n']:>5}"
              f"{'None' if v['cos_da_db'] is None else format(v['cos_da_db'], '.4f'):>11}"
              f"{'None' if v['oracle_win'] is None else format(v['oracle_win'], '.4f'):>12}"
              f"{'None' if v['oracle_lift'] is None else format(v['oracle_lift'], '+.4f'):>13}"
              f"{format(v['arg_cover'], '.4f'):>11}"
              f"{'-' if v['coord_diff_ratio'] is None else format(v['coord_diff_ratio'], '.4f'):>12}"
              f"{str(v['measurable']):>12}", flush=True)
        if v["reason"]:
            print(f"    ↳ 排除原因：{v['reason']}", flush=True)

    ok = [w for w, v in report["worlds"].items() if v["measurable"]]
    bad = {w: v["reason"] for w, v in report["worlds"].items()
           if not v["measurable"]}
    report["verdict"] = {
        "gate": f"oracle_win > {ORACLE_WIN_MIN} 且 cos_da_db < {COS_DA_DB_MAX}",
        "measurable_worlds": ok,
        "excluded": bad,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n动作可测：{len(ok)}/{len(worlds)} → {ok}")
    if bad:
        print("必须排除：" + "、".join(bad))
    print("已写", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
