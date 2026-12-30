#!/usr/bin/env python3
"""跨世界 S 探针：四个生产游戏在真实大脑路径下，S（自我模型）的表现。

不接决策、零风险：只观测，不写任何开关、不改行为。回答三个问题：
  1. z 世界可分性——四个世界在 S 的 64 维表征里分不分得开；
  2. conf 分布——各世界 p_success 均值/离散度（确定型世界该高，
     对抗型世界看是否系统性高估）;
  3. 密集校准——dungeon / memory_pair / wordchain 有逐动作结果标签，
     算 Brier/ECE；gomoku 无逐步标签（落子必成），按整局胜负分层看 p。

"结合整体大脑"：内核是 MiniKernel 全栈（记忆/选择/情绪/热度的真实路径）；
dungeon / gomoku / wordchain 用世界自带 beat（生产玩法），memory_pair 走
mind_loop.decide → apply（生产翻牌路径）。gomoku / wordchain 的 on 默认 0，
本探针显式置 1（只在本探针的临时内核里，不碰生产 kv）。

运行：training/.venv311/bin/python tests/bench_s_cross_world.py [--steps N]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

import numpy as np                                  # noqa: E402

from mk.kernel import MiniKernel                    # noqa: E402
from mk import mind_loop                            # noqa: E402
from mk import s_adapter as SA                      # noqa: E402
from mk import trace_adapter as TA                  # noqa: E402
from mk.worlds import dungeon, gomoku, memory_pair as MP, wordchain  # noqa: E402
from world.action import lookup                     # noqa: E402
from world.schema import ACTION_ID, TYPE_ID         # noqa: E402

OUT_DIR = ROOT / "training" / "trace" / "analysis" / "s_cross_world"

WORLDS = ("dungeon", "memory_pair", "gomoku", "wordchain")


# ── 各世界的实体投影（只用于观测，不是生产编码）─────────────────

def _ents_memory_pair(st: dict) -> list:
    rows, cols = int(st["rows"]), int(st["cols"])
    matched = set(st.get("matched") or [])
    open_i = st.get("open", -1)
    ents = []
    for i in range(rows * cols):
        ents.append((TYPE_ID["tile"], i % cols, i // cols,
                     1.0 if i in matched else 0.0,
                     1.0 if i == open_i else 0.0, float(i)))
    return ents


def _ents_gomoku(st: dict) -> list:
    ents = []
    for r, row in enumerate(st.get("board") or []):
        for c, v in enumerate(row):
            if v:
                ents.append((TYPE_ID["piece"], c, r, float(v - 1), 0.0, 0.0))
    return ents


def _ents_wordchain(st: dict) -> list:
    ents = []
    for i, w in enumerate((st.get("chain") or [])[-12:]):
        ents.append((TYPE_ID["peg"], min(i, 6), 0.0,
                     float(len(str(w))), 0.0, float(i)))
    return ents


def _enc_generic(world: str, st: dict, sem, aid: str, affs: list) -> dict:
    """非 dungeon 世界 → S 的 7 路输入（与 s_adapter.encode 同构）。"""
    ents = {"memory_pair": _ents_memory_pair,
            "gomoku": _ents_gomoku,
            "wordchain": _ents_wordchain}[world](st)
    s0, m0 = TA.encode_entities(ents)
    verb = SA._EFFECT_VERB.get(getattr(sem, "effect", "none"), "wait")
    arg = max(0, min(8, int(round(float(getattr(sem, "arg1", 0.0) or 0.0)))))
    mask = np.zeros(9, dtype=np.float32)
    for a in affs or []:
        try:
            v = SA._EFFECT_VERB.get(getattr(lookup(world, a["id"]), "effect", "none"),
                                    "wait")
            mask[ACTION_ID[v]] = 1.0
        except Exception:
            pass
    return {"s": s0[None, ...], "m": m0[None, ...],
            "a": np.array([[ACTION_ID[verb], arg, 0]], dtype=np.int64),
            "avail": mask[None, :],
            "persp": np.zeros(1, dtype=np.int64),
            "gate": np.zeros((1, 1), dtype=np.float32),
            "sz": np.array([TA.WINDOW], dtype=np.int64)}


def _s_view(world: str, st: dict, sem, aid: str, affs: list) -> dict | None:
    try:
        if world == "dungeon":
            return SA.encode(st, sem, aid, affordances=affs)
        return _enc_generic(world, st, sem, aid, affs)
    except Exception:
        return None


# ── 结果标签 ────────────────────────────────────────────────

def _dungeon_y(base: str, b: dict, a: dict) -> int | None:
    try:
        if base == "move":
            return int(b["map"]["player"] != a["map"]["player"])
        if base == "pick":
            return int(a["gold"] > b["gold"])
        if base == "attack":
            return int(a["mhp"] < b["mhp"] or a["kills"] > b["kills"])
        if base == "rest":
            return int(a["hp"] > b["hp"])
        if base == "exit":
            return 1
    except Exception:
        return None
    return None


def _mp_y(b: dict, a: dict) -> int | None:
    try:
        if len(a["matched"]) > len(b["matched"]):
            return 1
        if a["lives"] < b["lives"]:
            return 0
        if a["open"] != b["open"] and a["open"] >= 0:
            return 1
        return 0
    except Exception:
        return None


def _wc_y(b: dict, a: dict) -> int | None:
    try:
        return int(len(a.get("chain") or []) > len(b.get("chain") or []))
    except Exception:
        return None


# ── 指标 ────────────────────────────────────────────────────

def _brier(pairs: list[tuple[float, int]]) -> float:
    return (sum((p - y) ** 2 for p, y in pairs) / len(pairs)) if pairs else -1.0


def _ece(pairs: list[tuple[float, int]], bins: int = 10) -> float:
    if not pairs:
        return -1.0
    tot = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        bucket = [xy for xy in pairs if lo <= xy[0] < hi or (i == bins - 1 and xy[0] == 1.0)]
        if not bucket:
            continue
        mp = sum(p for p, _ in bucket) / len(bucket)
        my = sum(y for _, y in bucket) / len(bucket)
        tot += len(bucket) / len(pairs) * abs(mp - my)
    return tot


def _stat(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    qs = sorted(xs)
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 4),
            "std": round(statistics.pstdev(xs), 4) if len(xs) > 1 else 0.0,
            "p10": round(qs[int(0.1 * (len(qs) - 1))], 4),
            "p50": round(qs[len(qs) // 2], 4),
            "p90": round(qs[int(0.9 * (len(qs) - 1))], 4)}


def _centroid_cos(zA: list, zB: list) -> float:
    a = np.asarray(zA, dtype=np.float64).mean(axis=0)
    b = np.asarray(zB, dtype=np.float64).mean(axis=0)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


# ── 主流程 ──────────────────────────────────────────────────

def run_world(world: str, steps: int, rt: SA.SRuntime) -> dict:
    mod = {"dungeon": dungeon, "memory_pair": MP,
           "gomoku": gomoku, "wordchain": wordchain}[world]
    k = MiniKernel(":memory:")
    if world in ("gomoku", "wordchain"):
        k.kv_set(f"{world}.on", "1")          # 生产默认 0；探针显式打开
    mod._save(k, mod._new_state(k))
    if world == "gomoku" and hasattr(mod, "_new_state"):
        try:                                   # 固定种子，可复查
            mod._save(k, mod._new_state(k, seed=20261203))
        except Exception:
            pass

    obs: list = []          # (p, y) 密集校准对
    zs: list = []           # z 向量（≤200 条）
    confs: list = []        # 全部 conf
    games: list = []        # gomoku 整局：(mean_conf, won)
    cur_game: list = []
    lat: list = []
    err = 0
    last_aid = ""

    for _ in range(steps):
        # 深拷贝：各世界的 _load 有状态缓冲，beat 原地改同一 dict，
        # 不拷贝的话 before/after 是同一对象，结果标签永远"没变化"。
        st_b = copy.deepcopy(mod._load(k) or {})
        affs = mod.affordances(k)
        if not affs:
            if world == "memory_pair":
                mod._save(k, mod._new_state(k))
                continue
            out = mod.beat(k)                       # 自带状态机的世界推进一拍
            if out.get("run_done"):
                if cur_game:
                    games.append((statistics.fmean(cur_game), bool(out.get("won"))))
                    cur_game = []
            continue
        # 大脑/世界选动作
        if world == "memory_pair":
            try:
                ml = mind_loop.decide(k, "memory_pair",
                                      observations=[{"kinds": ["memory_pair:stage1"]}],
                                      affordances=affs, last_aid=last_aid,
                                      mode="plan", stage=1)
                aid = ml.get("act")
            except Exception:
                aid = None
            if not isinstance(aid, str):
                plan = MP.plan(k)
                aid = (plan or {}).get("aid") or affs[0]["id"]
        else:
            out_prev = mod.beat(k)                  # 自带玩法的一拍
            aid = ((out_prev.get("act") or {}).get("id")) or ""
            if out_prev.get("run_done"):
                if cur_game:
                    games.append((statistics.fmean(cur_game), bool(out_prev.get("won"))))
                    cur_game = []
                st_b = mod._load(k) or st_b         # 新局开局，S 看新局面
                continue
        if not aid:
            continue
        last_aid = aid
        # memory_pair 生产路径是 decide → apply（beat 只报 stage）；
        # 这里必须在 S 观测之后真正执行动作，状态才会前进。
        if world == "memory_pair":
            try:
                mod.apply(k, aid)
            except Exception:
                continue
        try:
            sem = lookup(world, aid)
        except Exception:
            sem = None
        if sem is None:
            continue
        enc = _s_view(world, st_b, sem, aid, affs)
        if enc is None:
            err += 1
            continue
        t0 = time.perf_counter()
        got = rt.predict(enc)
        lat.append((time.perf_counter() - t0) * 1000.0)
        if got is None:
            err += 1
            continue
        confs.append(got["p_success"])
        if len(zs) < 200:
            zs.append(got["z"])
        # 实际结果
        st_a = mod._load(k) or {}
        if world == "dungeon":
            y = _dungeon_y(aid.split(":")[0], st_b, st_a)
        elif world == "memory_pair":
            y = _mp_y(st_b, st_a)
        elif world == "wordchain":
            y = _wc_y(st_b, st_a)
        else:
            y = None
        if y is not None:
            obs.append((got["p_success"], y))
        if world == "memory_pair" and y is not None:
            try:
                SA.log_sample(k, aid, got, 1.0 if y else -1.0)
            except Exception:
                pass
        if world == "gomoku":
            cur_game.append(got["p_success"])
        if world == "memory_pair" and not mod.affordances(k):
            mod._save(k, mod._new_state(k))

    # kernel 校准通路（证明 register/settle/calib 全链路可用）
    kernel_calib = None
    if world in ("dungeon", "memory_pair", "wordchain"):
        try:
            from mk import calib
            kernel_calib = {x: calib.run(k, category="s_world").get(x)
                            for x in ("n", "brier", "ece")}
        except Exception:
            kernel_calib = {"error": "calib failed"}

    out: dict = {"conf": _stat(confs), "z_n": len(zs),
                 "latency_ms_p50": round(statistics.median(lat), 2) if lat else None,
                 "err": err,
                 "dense": {"n": len(obs), "brier": round(_brier(obs), 4),
                           "ece": round(_ece(obs), 4),
                           "hit_rate": round(sum(y for _, y in obs) / len(obs), 4)
                           if obs else None,
                           "mean_p": round(statistics.fmean([p for p, _ in obs]), 4)
                           if obs else None},
                 "kernel_calib": kernel_calib}
    if world in ("gomoku", "wordchain") and games:
        won_c = [c for c, w in games if w]
        lost_c = [c for c, w in games if not w]
        out["games"] = {"n": len(games),
                        "won": len(won_c),
                        "conf_won": _stat(won_c),
                        "conf_lost": _stat(lost_c)}
    return {"metrics": out, "z": zs, "pairs": obs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=250)
    args = ap.parse_args()

    rt = SA.SRuntime()
    if not rt.available():
        print("SKIP | 缺 trace_s.onnx 或 onnxruntime（用 training/.venv311 跑）")
        return 2

    result: dict = {}
    zs_all: dict = {}
    for w in WORLDS:
        print(f"跑 {w} …", flush=True)
        r = run_world(w, args.steps, rt)
        result[w] = r["metrics"]
        zs_all[w] = r["z"]
        print(json.dumps(r["metrics"], ensure_ascii=False))

    # z 世界可分性（质心余弦，越低分得越开）
    sep = {}
    for i, a in enumerate(WORLDS):
        for b in WORLDS[i + 1:]:
            if zs_all[a] and zs_all[b]:
                sep[f"{a}|{b}"] = round(_centroid_cos(zs_all[a], zs_all[b]), 4)
    result["z_separation_centroid_cos"] = sep

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"s_cross_world_{time.strftime('%Y%m%d_%H%M')}.json"
    slim = {w: result[w] for w in result}
    out_path.write_text(json.dumps(slim, ensure_ascii=False, indent=1),
                        encoding="utf-8")

    print("=" * 64)
    print(f"{'世界':<14}{'n':>6}{'mean_p':>9}{'std':>8}{'hit%':>7}"
          f"{'Brier':>8}{'ECE':>8}")
    for w in WORLDS:
        m, d = result[w]["conf"], result[w]["dense"]
        print(f"{w:<14}{m.get('n', 0):>6}{m.get('mean', 0):>9}"
              f"{m.get('std', 0):>8}{(d.get('hit_rate') or 0) * 100:>7.1f}"
              f"{d.get('brier', -1):>8}{d.get('ece', -1):>8}")
    print(f"z 质心余弦（越低分得越开）: {json.dumps(sep, ensure_ascii=False)}")
    print(f"结果已写 {out_path}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
