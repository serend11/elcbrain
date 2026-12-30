#!/usr/bin/env python3
"""M1.3 · XFER-1 迁移台架（2026-12-01）。

要回答的两件事：
  1. 目标域（合成 sokoban）自己的转移表 T(s,a) 在**留出集**上，比「同一个
     T 里该状态最频繁的后继」这条频率基线好多少？
  2. 把源域（合成 dungeon）学到的「动作族 + 粗状态桶 → 后继分布」当先验
     搬到目标域，top-1 比在 4 个后继词上随机猜（0.25）好多少？
     这个比值就是 `TransferRatio`。

阴性对照：
  把目标域状态签名做一次**随机置换**（要求每个状态都换到另一个粗桶，
  否则不算换），源域先验与目标域 T 的对齐随之破坏；目标域 top-1 与迁移
  top-1 都应下降。不降就说明指标是假的。

数据全部现场合成，不读生产经历；`--db PATH` 只把派生表落到指定库，
并且只清理 `bench:dungeon` / `bench:sokoban` 两个世界（默认 `:memory:`）。
数据不足时如实打印 `INSUFFICIENT`，不伪造数字。

用法：
  python3 bench/xfer_bench.py
  python3 bench/xfer_bench.py --db /tmp/xfer_bench.db

退出码：跑完即 0；脚本错误 1。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                       # noqa: E402
from mk import transition as T                         # noqa: E402

SRC_WORLD = "bench:dungeon"
TGT_WORLD = "bench:sokoban"

# 6 个合成状态，按 g{0..5}；粗状态桶 = 序号 // 3（两桶，每桶三态）。
STATES = tuple(f"g{i}" for i in range(6))
VOCAB = ("c0", "c1", "c2", "c3")          # 共享的后继词表（粗位置类别）
SRC_ACTIONS = ("move:n", "move:s", "move:e", "move:w")
TGT_ACTIONS = ("move:n", "move:s", "move:e", "move:w", "place")

# 两域共享的动力学习惯：动作族 + 粗桶决定后继分布（不是逐格同一张表）。
# 每个动作在每个桶里都有一个 2/3 众数，留 1/3 偏差，避免迁移太完美。
DYN = {
    "move:n": ("c0", "c0", "c1", "c1", "c1", "c0"),
    "move:s": ("c2", "c2", "c3", "c3", "c3", "c2"),
    "move:e": ("c1", "c1", "c0", "c0", "c0", "c1"),
    "move:w": ("c3", "c3", "c2", "c2", "c2", "c3"),
    "place": ("c0", "c1", "c2", "c3", "c0", "c1"),
}

REPS = 12          # 每个 (state, action) 单元的总样本
TRAIN_PER_CELL = 8  # 前 8 条训练，后 4 条留出
BUCKET_SIZE = 3    # 3 个状态一个粗桶 → 两桶


def _row(world: str, i: int, action: str, n: int) -> dict:
    sig = STATES[i]
    return {"world": world, "activity": world, "stage": 1,
            "situation": sig, "action": action,
            "next_state": DYN[action][i], "reward": 0.0,
            "at": f"2026-12-01T00:00:{n:06d}Z"}


def _rows(world: str, actions) -> tuple[list[dict], list[dict]]:
    """按 (state, action) 单元生成，再逐单元切训练/留出。"""
    train: list[dict] = []
    test: list[dict] = []
    n = 0
    for i in range(len(STATES)):
        for action in actions:
            rows = []
            for _ in range(REPS):
                n += 1
                rows.append(_row(world, i, action, n))
            train.extend(rows[:TRAIN_PER_CELL])
            test.extend(rows[TRAIN_PER_CELL:])
    return train, test


def _state(world: str, sig: str) -> str:
    return T.state_key(world=world, activity=world, stage=1,
                       situation_sig=sig, resource_bucket=0)


def _bucket_of_sig(sig: str) -> int:
    try:
        return int(str(sig)[1:]) // BUCKET_SIZE
    except (TypeError, ValueError):
        return 0


def _bucket_of_key(key: str) -> int:
    """去掉 world 段：state_key = world|activity|s<stage>|sig|r<bucket>。"""
    parts = str(key).split("|")
    sig = parts[-2] if len(parts) >= 2 else ""
    return _bucket_of_sig(sig)


def _top(counter: Counter) -> str | None:
    items = [(str(x), int(c)) for x, c in counter.items() if int(c) > 0]
    if not items:
        return None
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    return items[0][0]


def _rate(ok: int, n: int) -> float:
    return (ok / n) if n else 0.0


def _build_prior(k) -> dict:
    """源域 T 按「动作族 + 粗状态桶」聚合后继计数（键已去 world 段）。"""
    prior: dict[tuple[str, int], Counter] = {}
    rows = k.db.execute(
        f"SELECT state_key, action, next_counts FROM {T.TABLE} WHERE world=?",
        (SRC_WORLD,)).fetchall()
    for r in rows:
        try:
            counts = json.loads(r["next_counts"] or "{}")
        except (TypeError, ValueError):
            counts = {}
        if not isinstance(counts, dict):
            continue
        key = (str(r["action"]), _bucket_of_key(r["state_key"]))
        c = prior.setdefault(key, Counter())
        for tok, n in counts.items():
            c[str(tok)] += int(n)
    return prior


def _derangement() -> tuple[list[int], int]:
    """随机置换状态索引，并要求每个状态都换到**另一个粗桶**（真换）。"""
    for seed in range(1000):
        rnd = random.Random(seed)
        perm = list(range(len(STATES)))
        rnd.shuffle(perm)
        if all(perm[i] // BUCKET_SIZE != i // BUCKET_SIZE
               for i in range(len(STATES))):
            return perm, seed
    return list(range(len(STATES) - 1, -1, -1)), -1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="XFER-1 跨域迁移台架")
    ap.add_argument("--db", default="",
                    help="派生表落库路径；默认 :memory:（只清理 bench 世界）")
    args = ap.parse_args(argv)

    src_train, _ = _rows(SRC_WORLD, SRC_ACTIONS)
    tgt_train, tgt_test = _rows(TGT_WORLD, TGT_ACTIONS)

    k = MiniKernel(args.db or ":memory:")
    try:
        T.stats(k)                                   # 确保派生表存在
        k.db.execute(
            f"DELETE FROM {T.TABLE} WHERE world IN (?,?)",
            (SRC_WORLD, TGT_WORLD))
        for row in src_train:
            T.update(k, row)
        for row in tgt_train:
            T.update(k, row)

        s_stats = T.stats(k, world=SRC_WORLD)
        t_stats = T.stats(k, world=TGT_WORLD)
        prior = _build_prior(k)

        print("XFER-1 · 跨域迁移台架（合成两域，不读生产经历）")
        print(f"  源域 {SRC_WORLD}: cells={s_stats['cells']} "
              f"transitions={s_stats['transitions']} "
              f"actions={s_stats['actions']}")
        print(f"  目标域 {TGT_WORLD}: cells={t_stats['cells']} "
              f"transitions={t_stats['transitions']} "
              f"actions={t_stats['actions']}")
        print(f"  目标留出集 n={len(tgt_test)}（每单元 "
              f"{REPS - TRAIN_PER_CELL} 条）")

        if len(tgt_test) < 20 or not prior:
            print("INSUFFICIENT：留出样本或源域先验不足，不做评估。")
            return 0

        # 频率基线：同一个 T 里，该状态出现最多的后继（不分动作）。
        freq_counts: dict[str, Counter] = {}
        for row in tgt_train:
            freq_counts.setdefault(row["situation"], Counter())[
                row["next_state"]] += 1

        model_ok = freq_ok = 0
        trans_ok = trans_n = 0
        for row in tgt_test:
            sig, action = row["situation"], row["action"]
            true_next = row["next_state"]
            pred = T.predict(k, _state(TGT_WORLD, sig), action)
            top = pred["dist"][0]["next"] if (pred.get("known")
                                              and pred.get("dist")) else None
            if top == true_next:
                model_ok += 1
            if _top(freq_counts.get(sig, Counter())) == true_next:
                freq_ok += 1
            tp = _top(prior.get((action, _bucket_of_sig(sig)), Counter()))
            if tp is not None:
                trans_n += 1
                if tp == true_next:
                    trans_ok += 1

        n = len(tgt_test)
        model_acc = _rate(model_ok, n)
        freq_acc = _rate(freq_ok, n)
        random_acc = 1.0 / len(VOCAB)
        trans_acc = _rate(trans_ok, trans_n)

        print("\n目标域留出集 top-1 next-state")
        print(f"  target   accuracy = {model_acc:.4f} ({model_ok}/{n})")
        print(f"  frequency baseline accuracy = {freq_acc:.4f} ({freq_ok}/{n})")
        print(f"  random baseline accuracy = {random_acc:.4f}")

        print("\n跨域迁移（源域 T：动作族 + 粗状态桶 → 后继先验）")
        print(f"  transfer accuracy = {trans_acc:.4f} "
              f"({trans_ok}/{trans_n})")
        ratio = (trans_acc / random_acc) if random_acc else 0.0
        print(f"  TransferRatio = {ratio:.4f}（迁移 / 随机基线）")
        print(f"  target/frequency = "
              f"{(model_acc / freq_acc) if freq_acc else 0.0:.4f}")

        # 阴性对照：目标域状态签名随机置换（粗桶必换）。
        perm, seed = _derangement()
        neg_model_ok = neg_trans_ok = neg_trans_n = 0
        for row in tgt_test:
            sig, action = row["situation"], row["action"]
            perm_sig = STATES[perm[int(sig[1:])]]
            true_next = row["next_state"]
            pred = T.predict(k, _state(TGT_WORLD, perm_sig), action)
            top = pred["dist"][0]["next"] if (pred.get("known")
                                              and pred.get("dist")) else None
            if top == true_next:
                neg_model_ok += 1
            tp = _top(prior.get((action, _bucket_of_sig(perm_sig)),
                                Counter()))
            if tp is not None:
                neg_trans_n += 1
                if tp == true_next:
                    neg_trans_ok += 1

        neg_model_acc = _rate(neg_model_ok, n)
        neg_trans_acc = _rate(neg_trans_ok, neg_trans_n)
        neg_ratio = (neg_trans_acc / random_acc) if random_acc else 0.0
        print(f"\n阴性对照（状态签名置换 seed={seed} "
              f"perm={perm}，每个状态都换粗桶）")
        print(f"  target   accuracy = {neg_model_acc:.4f} "
              f"（Δ {neg_model_acc - model_acc:+.4f}）")
        print(f"  transfer accuracy = {neg_trans_acc:.4f} "
              f"（Δ {neg_trans_acc - trans_acc:+.4f}）")
        print(f"  TransferRatio = {neg_ratio:.4f} "
              f"（Δ {neg_ratio - ratio:+.4f}）")
        dropped = neg_model_acc < model_acc and neg_trans_acc < trans_acc
        print(f"  指标下降 = {dropped}")
        return 0
    finally:
        k.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:                              # noqa: BLE001
        print(f"脚本错误：{type(e).__name__}: {e}")
        sys.exit(1)
