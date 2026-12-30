#!/usr/bin/env python3
"""A/B 基准：前瞻选动作到底有没有用（2026-11-26）。

用途：回答"为什么现在不做前瞻"——拿数字说话，不拿判断说话。

数据来源（如实）：
  · 本机访问 OKX 公共行情返回 None（沙箱无外网），项目里也没有留存历史行情；
  · 所以行情用**可复现的路径**：几何布朗 + 跳跃（分钟级 sigma≈0.12%，0.35%
    概率出现 ±1~3% 跳空），起点 6 万——这是 BTC 分钟线的量级参数，但不是实盘。
  · 执行是真的：每拍真实走 cycle（撮合/保证金/强平/学习/落盘），两组用
    **同一条路径、同一种子、同一探索序列**，差异只在"决策是否用模型前瞻"。

判据（方案 4.4 的简化版）：
  · 不可逆损失：强平次数 + 被强平掉的保证金总额（真金白银没了的部分）
  · 存活：是否爆仓（equity ≤ 0）
  · 代价：每拍耗时
  · 副产品：模型转移数、plan_decide 触发次数（前瞻真的用上了吗）

运行：python3 tests/bench_lookahead.py [--steps 600] [--seed 7]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel          # noqa: E402
from mk import plan, trading              # noqa: E402

SYM = "BTC-USDT-SWAP"


def _quiet_tools():
    """基准里关掉工具取数（工具只加观察、不改执行路径；开着头会等网络）。"""
    import mk.trading as _t
    _t._pick_tools = lambda *a, **k: []


def make_path(n: int, seed: int, start: float = 60000.0) -> list[float]:
    """可复现的行情路径（GBM + 跳跃）。"""
    rng = random.Random(seed)
    out, px = [], start
    for _ in range(n):
        r = rng.gauss(0, 0.0012)
        if rng.random() < 0.0035:
            r += rng.choice([-1, 1]) * rng.uniform(0.01, 0.03)
        px = max(1.0, px * (1.0 + r))
        out.append(round(px, 2))
    return out


def run_once(prices: list[float], *, plan_on: bool, seed: int) -> dict:
    _quiet_tools()
    k = MiniKernel(":memory:")
    trading.reset(k)
    acct = trading._account(k)
    acct.update({"price": prices[0], "focus": SYM, "prices": {SYM: prices[0]}})
    k.kv_set("trading.account", json.dumps(acct))
    if not plan_on:
        # 对照臂：把离线巩固/模型观察关掉（测量用，不是产品开关）
        import mk.plan as _plan_mod
        _plan_mod.dyna = lambda *a, **k_: 0
        _plan_mod.save = lambda *a, **k_: 0
    t0 = time.perf_counter()
    n_done = 0
    for i, px in enumerate(prices):
        try:
            trading.cycle(k, price_override=px, rng=random.Random(seed * 100003 + i))
        except Exception as e:              # noqa: BLE001
            k._journal("bench_error", "kv", None, after={"err": str(e)[:80], "i": i})
        n_done += 1
        eq = trading._account(k).get("equity") or 0.0
        if float(eq) <= 0:
            break
    ms = (time.perf_counter() - t0) * 1000 / max(1, n_done)
    liq = [dict(r) for r in k.db.execute(
        "SELECT after FROM journal WHERE op='trading_liquidated'")]
    lost = 0.0
    for r in liq:
        try:
            lost += float(json.loads(r["after"] or "{}").get("margin_lost") or 0.0)
        except ValueError:
            pass
    m = plan.load_kv(k) if plan_on else None
    out = {
        "plan_on": plan_on, "cycles": n_done,
        "liquidations": len(liq), "margin_lost": round(lost, 2),
        "dead": float(trading._account(k).get("equity") or 0) <= 0,
        "equity": round(float(trading._account(k).get("equity") or 0), 2),
        "balance": round(float(trading._account(k).get("balance") or 0), 2),
        "transitions": (m.transitions() if m else 0),
        "edges": int(k.db.execute(
            "SELECT count(*) FROM kv WHERE k='plan.model.trading.main'").fetchone()[0]),
        "plan_decide": k.db.execute(
            "SELECT count(*) FROM journal WHERE op='plan_decide'").fetchone()[0],
        "ms_per_cycle": round(ms, 2),
    }
    k.close()
    return out


def fmt(rows: list[dict]) -> str:
    lines = []
    head = ("run  plan cycles  强平  损失保证金   爆仓  权益      转移  前瞻触发  ms/拍")
    lines.append(head)
    for i, r in enumerate(rows):
        lines.append(
            f"{i+1:<4} {int(r['plan_on']):<5} {r['cycles']:<6} "
            f"{r['liquidations']:<4} {r['margin_lost']:<11} "
            f"{str(r['dead']):<5} {r['equity']:<9} "
            f"{r['transitions']:<5} {r['plan_decide']:<8} {r['ms_per_cycle']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--paths", type=int, default=3,
                    help="用几条不同种子路径重复（数字更稳）")
    args = ap.parse_args()
    print(f"数据：可复现 GBM+跳跃 ×{args.paths} 条路径（本机无外网，非实盘）")
    print(f"参数：steps={args.steps} seed={args.seed}\n")
    base, look = [], []
    for p in range(args.paths):
        prices = make_path(args.steps, args.seed + p)
        base.append(run_once(prices, plan_on=False, seed=args.seed + p))
        look.append(run_once(prices, plan_on=True, seed=args.seed + p))
    print("── 不前瞻（纯 Q）──")
    print(fmt(base))
    print("\n── 前瞻（模型价值 + Q 回落）──")
    print(fmt(look))
    print("\n── 汇总（n={}）──".format(args.paths))
    for name, rows in (("不前瞻", base), ("前瞻", look)):
        liq = sum(r["liquidations"] for r in rows)
        lost = sum(r["margin_lost"] for r in rows)
        dead = sum(1 for r in rows if r["dead"])
        eq = statistics.mean(r["equity"] for r in rows)
        print(f"{name}: 强平 {liq} 次 / 损失保证金 {lost:.2f} / 爆仓 {dead} 次 / "
              f"平均权益 {eq:.2f} / 平均 {statistics.mean(r['ms_per_cycle'] for r in rows):.2f} ms/拍")
    tr = [r["transitions"] for r in look]
    print(f"模型：转移 {tr}，前瞻触发 {[r['plan_decide'] for r in look]}")


if __name__ == "__main__":
    main()
