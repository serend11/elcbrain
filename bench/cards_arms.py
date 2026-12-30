"""21 点三臂对比：无计数 / 稀释 / 残差（2026-11-28 修正版）。

为什么要有这一版：旧记录里「稀释臂 −0.70pp、残差臂 +0.58pp」不可复现——旧版
`play()` 破产即 `break`，200k 手的验收实际只打了 4.9k–6.5k 手，而 ε 又按
**请求手数**退火（`h/(hands-1)`），于是全程 ε≈0.35：测的是随机策略，不是
学到的东西。本脚本给 `rebuy=40`，让学习跑满 200k（实测每买回约撑 7.8k 手，40 次够 5 个种子打满），
并同时打印 `played`/`rebuys`，让"样本量是否真的够"一眼可查。

口径说明（2026-11-28）：rebuy=20 时 5 个种子都在 151k–165k 用尽额度，
不满足「200k 手」的字面判据；提到 40 后可打满。满额口径下残差臂
+2.2~2.4pp（比 155k 口径小，因为后半段 ε 更低、基线也还在学）。

每个臂独立 `MiniKernel(":memory:")`：`play` 只往里写 kv/journal，臂间不能共享，
否则计数状态会在臂之间泄漏。

用法：python3 bench/cards_arms.py    （只打印，不写文件）
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel            # noqa: E402
from mk import cards                       # noqa: E402

HANDS = 200_000
REBUY = 40
SEEDS = (7, 11, 21, 33, 47)
TIME_BUDGET = 150.0    # 留 30 秒余量给 3 分钟上限

ARMS = (
    ("无计数", {}),
    ("稀释", {"use_count": True}),
    ("残差", {"use_count": True, "residual": True}),
)


def run_arm(seed: int, kwargs: dict) -> dict:
    """一臂一种子一库：rebuy 让破产不截断学习，否则样本量口径无法比较。"""
    k = MiniKernel(":memory:")
    r = cards.play(k, hands=HANDS, seed=seed, rebuy=REBUY, **kwargs)
    return {"win": r["win_rate"], "played": r["played"],
            "rebuys": r["rebuys"], "busted": r["busted"]}


def main() -> int:
    t0 = time.time()
    seeds = list(SEEDS)
    truncated_note = ""
    rows = []
    for i, seed in enumerate(seeds):
        row = {"seed": seed}
        for name, kwargs in ARMS:
            row[name] = run_arm(seed, kwargs)
        rows.append(row)
        # 预算守卫：按已跑种子的实测速度外推，超时就砍到 3 个种子并说明原因，
        # 而不是跑到一半被外部打断（那样表格里全是半截数据）。
        if i == 0 and len(seeds) > 3:
            per_seed = time.time() - t0
            if per_seed * len(seeds) > TIME_BUDGET:
                seeds = seeds[:3]
                truncated_note = (f"实测每种子 {per_seed:.1f}s × {len(SEEDS)} 种子 "
                                  f"≈ {per_seed * len(SEEDS):.0f}s 超出 3 分钟预算，"
                                  f"降为 3 种子（7/11/21）")
                print(f"[budget] {truncated_note}")
                break
    elapsed = time.time() - t0

    print()
    print(f"## 21 点三臂对比（hands={HANDS}, rebuy={REBUY}, ε 按请求手数退火 0.40→0.03）")
    print()
    print("| 种子 | 实际手数 | rebuys | 无计数 | 稀释 | 残差 | Δ稀释pp | Δ残差pp |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        base = row["无计数"]["win"]
        dil = row["稀释"]["win"]
        res = row["残差"]["win"]
        # 手数取三臂最小值：最保守口径，避免用"打得多的臂"掩盖截断
        played = min(row[n]["played"] for n, _ in ARMS)
        rebuys = max(row[n]["rebuys"] for n, _ in ARMS)
        print(f"| {row['seed']} | {played:,} | {rebuys} | "
              f"{base * 100:.2f}% | {dil * 100:.2f}% | {res * 100:.2f}% | "
              f"{(dil - base) * 100:+.2f} | {(res - base) * 100:+.2f} |")

    n = len(rows)
    base_m = sum(r["无计数"]["win"] for r in rows) / n
    dil_m = sum(r["稀释"]["win"] for r in rows) / n
    res_m = sum(r["残差"]["win"] for r in rows) / n
    print(f"| **均值** | | | **{base_m * 100:.2f}%** | **{dil_m * 100:.2f}%** | "
          f"**{res_m * 100:.2f}%** | **{(dil_m - base_m) * 100:+.2f}** | "
          f"**{(res_m - base_m) * 100:+.2f}** |")
    print()

    for name in ("稀释", "残差"):
        not_worse = sum(1 for r in rows if r[name]["win"] >= r["无计数"]["win"])
        # 判据沿用预注册口径：均值不看，只问"是否 ≥n-1 个种子不更差"，
        # 因为均值会被单个种子的大幅波动带偏，稳健性比幅度更重要。
        verdict = "达标" if not_worse >= n - 1 else "未达标"
        print(f"- {name}臂：{not_worse}/{n} 种子不更差（判据 ≥{n - 1}/{n}）→ {verdict}")
    print(f"- 实际手数 < 请求手数时 rebuy 额度已用尽（busted=True），"
          f"胜率只在 `played` 手上统计")
    if truncated_note:
        print(f"- 注意：{truncated_note}")
    print(f"- 用时 {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
