#!/usr/bin/env python3
"""M2.6 · 外部命题集 compose50 台架（2026-12-01）。

为什么要有它：
  `test_v231_proposition.py` 钉的是 API 契约（比较/因果/单位/表层），
  但题目由实现作者自己写，容易只测已经会的那条路。这个台架用一份
  独立 fixture `tests/fixtures/compose50.jsonl`（50 题，五类各 10：
  attr / compare / cause / reference / paraphrase）逐题跑
  `proposition.answer`，只按 `expect` 判对错。
  注意：fixture 是本轮（2026-12-01）新写的独立集，尚未经过外部作者盲写；
  它给出的是**可重复基线**，不是“外部集已通过”。

口径：
  · 每题一个内存 kernel（题目之间不共享经历，避免实体串味）；
  · `rows` 用 `experience.record` 写入（stream/seq 自动），题目可带
    `causal_edge`（因果题）；
  · 判据 = `refused` 相等 且 `contains` 全部命中回答文本；
  · 只打印 accuracy 与基线，**不设通过线**：这是外部集的体检读数，
    不是又一条必须满足的断言。

用法：
  python3 bench/eval_compose50.py
  python3 bench/eval_compose50.py --limit 10
  python3 bench/eval_compose50.py --kind compare

退出码：跑完即 0（accuracy 再低也是 0）；fixture 缺失 / JSON 坏 / 脚本
自身异常才 1。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                    # noqa: E402
from mk import experience                           # noqa: E402
from mk import proposition as P                     # noqa: E402

FIXTURE = os.path.join(ROOT, "tests", "fixtures", "compose50.jsonl")
KINDS = ("attr", "compare", "cause", "reference", "paraphrase")


def load_items(path: str) -> list[dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                item = json.loads(s)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{lineno} 不是合法 JSON：{e}")
            if not isinstance(item, dict) or not item.get("q"):
                raise SystemExit(f"{path}:{lineno} 缺 q 字段")
            item.setdefault("kind", "attr")
            item.setdefault("rows", [])
            item.setdefault("expect", {})
            items.append(item)
    return items


def run_item(item: dict) -> tuple[bool, str, list[str]]:
    """写经历 → 问一句 → 按 expect 判对；返回 (ok, text, 未命中的串)。"""
    k = MiniKernel(":memory:")
    try:
        for row in item.get("rows") or []:
            experience.record(k, **row)
        edge = item.get("causal_edge")
        edges = [edge] if isinstance(edge, dict) else None
        res = P.answer(k, item["q"], causal_edges=edges)
    finally:
        k.close()
    expect = item.get("expect") or {}
    text = str(res.get("text") or "")
    refused_ok = bool(res.get("refused")) == bool(expect.get("refused", False))
    missing = [s for s in (expect.get("contains") or []) if s not in text]
    return (refused_ok and not missing), text, missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="compose50 外部命题集台架")
    ap.add_argument("--limit", type=int, default=0,
                    help="只跑前 N 题（调试用，0=全部）")
    ap.add_argument("--kind", default="", choices=("",) + KINDS,
                    help="只跑某一类（调试用）")
    args = ap.parse_args(argv)

    if not os.path.exists(FIXTURE):
        print(f"缺少 fixture：{FIXTURE}")
        return 1
    items = load_items(FIXTURE)
    if args.kind:
        items = [x for x in items if x.get("kind") == args.kind]
    if args.limit and args.limit > 0:
        items = items[:args.limit]
    if not items:
        print("没有可跑的题（检查 --kind / --limit / fixture）。")
        return 1

    total = {"n": 0, "ok": 0}
    per = {kind: {"n": 0, "ok": 0} for kind in KINDS}
    refused_items = 0
    failures = []

    print(f"compose50 · {FIXTURE}")
    print(f"共 {len(items)} 题（题目自带 expect，不设通过线）\n")

    for item in items:
        kind = item.get("kind") if item.get("kind") in per else "attr"
        ok, text, missing = run_item(item)
        per[kind]["n"] += 1
        total["n"] += 1
        if ok:
            per[kind]["ok"] += 1
            total["ok"] += 1
        else:
            failures.append((item, text, missing))
        if (item.get("expect") or {}).get("refused"):
            refused_items += 1

    for kind in KINDS:
        n, ok = per[kind]["n"], per[kind]["ok"]
        if n:
            print(f"  {kind:<10} accuracy {ok}/{n} = {ok / n:.1%}")
        else:
            print(f"  {kind:<10} accuracy 0/0 = —（本类无题）")

    n, ok = total["n"], total["ok"]
    print(f"\n  总 accuracy {ok}/{n} = {ok / n:.1%}")

    # 基线：只作参考，不预设立场。两类常量答案各自的命中上限。
    always_answer = (n - refused_items) / n if n else 0.0
    always_refuse = refused_items / n if n else 0.0
    print("  基线（常量答案，不设通过线）："
          f"一律作答 {always_answer:.1%} · 一律拒答 {always_refuse:.1%}")

    if failures:
        print("\n未命中明细：")
        for item, text, missing in failures:
            print(f"  - {item.get('id')} [{item.get('kind')}] {item.get('q')}")
            print(f"    回答：{text}")
            print(f"    缺少：{missing or '（refused 与 expect 不一致）'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:                              # noqa: BLE001
        print(f"脚本错误：{type(e).__name__}: {e}")
        sys.exit(1)
