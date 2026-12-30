#!/usr/bin/env python3
"""v259 · A4 自建台账：用自己的对局把影子预测写进 prediction，再跑一次夜班对账。

背景：A4 之前只停在“诊断清楚”——真账本 prediction 0 行、世界开关关着，所以影子
没机会记录。这里在**临时账本**上自己打对局，让 shadow.predict_world / settle_world
真的写台账，然后跑一次夜班 SWS，验证 calib.table / surprise.report 有内容。

为什么跑 dungeon 而不是 gomoku：dungeon 的影子钩子接得最早、账本字段最全；
gomoku 的实体数（225）在 W 的 12 槽上限外，观察路径进不了评分（能力差异，
不是世界开关）。缺的不是接线，是“白天没人写台账”。

前置：models/trace_w.onnx 必须是**未降级**的（models/trace_eval.json ok=true），
否则 shadow 因 `_eval_ok` 拒绝登记。本测试会如实报告这一前置是否满足。

运行：training/.venv311/bin/python tests/test_v259_a4_selfledger.py
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel            # noqa: E402
from mk import sleep                        # noqa: E402
from mk.worlds import dungeon               # noqa: E402
# 四 ONNX 已进 models/（2026-12-16）：本套件测 v3/64d 旧链路（位置头台账 / 快权重快照 /
# 价值头 / 旧 S 头批前向），显式把 v4 bundle 目录指到不存在处，保持原口径（不是削弱断言）。
from mk import trace_runtime as _tr          # noqa: E402
import pathlib as _pl
_tr.V4_DIR = _pl.Path(ROOT) / 'tests' / 'fixtures' / '__legacy_no_v4__'


PASS, FAIL = [], []
STEPS = 320


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail else ""))


def _kv_on_keys(k):
    return [r["k"] for r in k.db.execute("SELECT k FROM kv WHERE k LIKE '%.on'")]


def test_self_ledger():
    k = MiniKernel(":memory:")
    k.kv_set("trace.predict", "1")
    k.kv_set("trace.predict_every", "1")      # 每步都登记，300 步能攒够对账样本
    # P3/M8（2026-12-03）：W 误差写 prediction 台账由 predictor.on 独立控制
    k.kv_set("predictor.on", "1")
    k.kv_set("dungeon.seed", "20261205")
    k.kv_set("dungeon.seed_n", "0")
    if not dungeon._load(k):
        dungeon._save(k, dungeon._new_state(k))

    rng = random.Random(7)
    ok_steps = 0
    for _ in range(STEPS * 3):
        affs = dungeon.affordances(k) or []
        cand = [a["id"] for a in affs
                if a.get("id") not in ("rest:here", "rest:spawn")]
        aid = rng.choice(cand or [a["id"] for a in affs] or ["rest:here"])
        r = dungeon.apply(k, aid)
        if r.get("ok"):
            ok_steps += 1
        if ok_steps >= STEPS:
            break

    check("自建对局跑够步数", ok_steps >= STEPS, ok_steps)
    n_pred = k.db.execute("SELECT COUNT(*) FROM prediction").fetchone()[0]
    n_settled = k.db.execute(
        "SELECT COUNT(*) FROM prediction WHERE status IN ('hit','miss')").fetchone()[0]
    check("影子写入了 prediction 台账", n_pred > 0, f"rows={n_pred}")
    check("台账里有已裁决样本（hit/miss）", n_settled >= 20,
          f"settled={n_settled}（calib 需要 ≥20）")
    if n_pred == 0:
        eval_path = os.path.join(ROOT, "models", "trace_eval.json")
        if os.path.exists(eval_path):
            ev = json.load(open(eval_path, encoding="utf-8"))
            print(f"  trace_eval: ok={ev.get('ok')} degraded={ev.get('degraded')} "
                  f"next_top1={ev.get('next_top1')} — 降级时 shadow 拒绝登记")
        k.close()
        return

    out = sleep.night_tick(k, 1)
    check("夜班有 calib 输出", isinstance(out.get("calib"), dict), out.get("calib"))
    check("夜班有 surprise 输出", isinstance(out.get("surprise"), dict),
          out.get("surprise"))
    check("kv calib.table 非空", bool(k.kv_get("calib.table")))
    check("kv surprise.report 非空", bool(k.kv_get("surprise.report")))
    ops = [r["op"] for r in k.db.execute(
        "SELECT op FROM journal ORDER BY rowid DESC LIMIT 40")]
    check("journal 有 calib_run", "calib_run" in ops, ops[:8])
    check("journal 有 surprise_reconcile", "surprise_reconcile" in ops, ops[:8])
    on_keys = _kv_on_keys(k)
    check("没有新增行为开关（*.on 只允许既有键）",
          all(x in ("ppr.on", "predictor.on", "surprise.on", "s.gate", "o.gate",
                    "gomoku.on", "dungeon.on", "s.record") for x in on_keys),
          on_keys)
    k.close()


if __name__ == "__main__":
    print("─── test_self_ledger ───")
    try:
        test_self_ledger()
    except Exception as e:                 # noqa: BLE001
        import traceback
        FAIL.append("test_self_ledger")
        print(f"ERROR | {e}")
        traceback.print_exc()
    print(f"\n{'=' * 56}")
    print(f"{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", "、".join(FAIL))
    sys.exit(1 if FAIL else 0)
