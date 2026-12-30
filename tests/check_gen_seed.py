#!/usr/bin/env python3
"""T1/T2 自检：`gen_world` 的 seed 链是否真的换世界，以及模块级状态是否污染。

为什么要有这道自检
------------------
  L3（样本效率）的一切统计都建立在「不同 seed = 不同数据」上。之前 farm
  没有 `_new_state`（抛 AttributeError 被 `except Exception: pass` 吞掉）、
  hanoi 的扰动不进编码、sokoban 用全局 random，导致 5 个 seed 只有 1~3 份
  唯一数据；`_VAL/_LOOP` 还是模块级单键，同 seed 连调两次、跨世界顺序都会
  改变数据。这些都会把「5 seeds」的方差抹平成 0。

检查项（每个世界逐一，不抽样）
------------------------------
  a) 同 seed 连调两次（中间不手动 clear）→ 数据 hash 逐位相同；
  b) seeds 2000..2004 五次的数据 hash 唯一数 == 5；
  c) 单独 farm vs 先跑 hanoi 再 farm → hash 相同（跨世界顺序不变）。
  hash 覆盖 s/m/g/s2/m2/eff/sel/arg/aid（blake2b）。

退出码：全部通过 0；任何世界 <5 或 a/c 失败 → 1。

运行：
  training/.venv311/bin/python tests/check_gen_seed.py --quick
  training/.venv311/bin/python tests/check_gen_seed.py
  training/.venv311/bin/python tests/check_gen_seed.py --worlds farm,hanoi --n 60
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import traceback
from pathlib import Path

# seq_spot/cyoa 的编码里有 hash(str)，必须固定 PYTHONHASHSEED 才逐位可比。
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "trace" / "scripts"))

import numpy as np                                  # noqa: E402

import gen_multiverse_data as GEN                   # noqa: E402

SEEDS = (2000, 2001, 2002, 2003, 2004)
# 快检集合：T1 直接点名的三国 + 文本/决策类代表。
QUICK = ("farm", "hanoi", "sokoban", "auction", "cyoa", "twentyq")
# 慢世界（xiangqi_end 每步要跑残局求解）默认降步数，避免自检拖太久。
SLOW_N = {"xiangqi_end": 60}
FIELDS = ("s", "m", "g", "s2", "m2")


def _ensure_gid(world: str) -> None:
    """farm 等不在训练集 STEPS 的世界：在本进程内临时登记到 EXTRA_GIDS。

    gen_world 现在要求 gid 必须来自 GIDS 或 EXTRA_GIDS（都没有就抛错）；
    farm 是 L3 的真未见世界，自检必须能生成它。
    """
    if world in GEN.GIDS or world in GEN.EXTRA_GIDS:
        return
    used = set(GEN.GIDS.values()) | set(GEN.EXTRA_GIDS.values())
    GEN.EXTRA_GIDS[world] = (max(used) + 1) if used else 21


def _rows_hash(rows: list) -> str:
    """行数据 → blake2b；覆盖 s/m/g/s2/m2/eff/sel/arg/aid。"""
    h = hashlib.blake2b(digest_size=16)
    for r in rows:
        for key in FIELDS:
            a = r.get(key)
            if a is None:
                h.update(b"none")
                continue
            a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
            h.update(str(a.shape).encode("ascii"))
            h.update(a.tobytes())
        ints = np.asarray([r.get("eff", 0), r.get("sel", 0), r.get("arg", 0)],
                          dtype=np.int64)
        h.update(ints.tobytes())
        ab = str(r.get("aid", "")).encode("utf-8")
        h.update(len(ab).to_bytes(4, "little"))
        h.update(ab)
    return h.hexdigest()


def _run(world: str, n: int, seed: int) -> str:
    return _rows_hash(GEN.gen_world(world, n, seed=seed))


def _worlds(args) -> list:
    if args.worlds:
        out = [w.strip() for w in args.worlds.split(",") if w.strip()]
    elif args.quick:
        out = list(QUICK)
    else:
        # 全量：17 个训练世界 + 评测专用世界 + farm（L3 的真未见世界）。
        out = list(GEN.STEPS) + list(GEN.EXTRA_GIDS) + ["farm"]
    seen, uniq = set(), []
    for w in out:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    return uniq


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="", help="逗号分隔的世界列表")
    ap.add_argument("--quick", action="store_true",
                    help=f"快检集合：{','.join(QUICK)}")
    ap.add_argument("--n", type=int, default=200, help="每世界步数（默认 200）")
    args = ap.parse_args()

    worlds = _worlds(args)
    print(f"检查世界 {len(worlds)} 个，seeds={list(SEEDS)}，N={args.n}"
          f"（慢世界 {SLOW_N}）", flush=True)
    print(f"{'world':<14}{'unique':>8}{'same_seed':>11}{'order':>8}{'sec':>8}",
          flush=True)

    failures: list[str] = []
    tables: list[tuple[str, int]] = []
    for world in worlds:
        n = SLOW_N.get(world, args.n)
        t0 = time.time()
        try:
            _ensure_gid(world)
            # a) 同 seed 连调两次，中间不手动 clear（gen_world 自己 reset）
            h1 = _run(world, n, SEEDS[0])
            h2 = _run(world, n, SEEDS[0])
            same_seed = (h1 == h2)
            # b) 不同 seed 的唯一数据份数
            hashes = {s: _run(world, n, s) for s in SEEDS}
            unique = len(set(hashes.values()))
            # c) 世界顺序不变性：单独 farm vs 先跑 hanoi 再 farm
            order_ok = None
            if world == "farm":
                solo = hashes[SEEDS[0]]
                GEN.gen_world("hanoi", n, seed=SEEDS[0])
                after = _run("farm", n, SEEDS[0])
                order_ok = (solo == after)
        except Exception as e:                              # noqa: BLE001
            traceback.print_exc()
            failures.append(f"{world}: 运行异常 {type(e).__name__}: {e}")
            tables.append((world, 0))
            print(f"{world:<14}{0:>6}/5{'ERROR':>11}{'-':>8}"
                  f"{time.time()-t0:>8.1f}", flush=True)
            continue

        sec = time.time() - t0
        tables.append((world, unique))
        order_txt = ("-" if order_ok is None else ("OK" if order_ok else "FAIL"))
        print(f"{world:<14}{unique:>6}/5{same_seed!s:>11}{order_txt:>8}"
              f"{sec:>8.1f}", flush=True)
        if not same_seed:
            failures.append(f"{world}: 同 seed 两次数据不同")
        if unique < len(SEEDS):
            failures.append(f"{world}: 唯一 seed 数据 {unique}/{len(SEEDS)}")
        if order_ok is False:
            failures.append("farm: 先跑 hanoi 再 farm 与单独 farm 不同")

    print("\n唯一 seed 份数表（unique/5）：")
    for world, unique in tables:
        print(f"  {world:<14}{unique}/5")

    if failures:
        print("\nFAIL:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nPASS：所有世界 unique=5，同 seed 逐位相同，世界顺序不变。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
