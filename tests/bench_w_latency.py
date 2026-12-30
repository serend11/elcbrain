#!/usr/bin/env python3
"""v276 · 延迟测量：ONNX 单步推理 + A 通路（trans_adjust）每拍开销。

回答两个问题
------------
1. **ONNX 单步前向是多少毫秒**——生产一拍只做一次前向，这个数是硬成本。
2. **A 通路（`mind.trans.sim=1`）每拍加多少**——上一轮 A/B 记录的是
   on 臂 73 ms/拍 vs off 30 ms/拍（≈2.3 倍）。本脚本独立复测，并对照生产节拍：
   `life.deliberation_delay` 在 dungeon 是 **0.4s（反射）– 8s（犹豫）**，
   所以 73ms 在最快反射档占 18%、典型 2s 档只占 3.7%。

不改任何生产代码；`run_arm` 来自 `tests/bench_trans_sim_ab.py`（同一套夹具）。

用法：
  training/.venv311/bin/python tests/bench_w_latency.py --beats 600
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "training/trace"))
sys.path.insert(0, str(ROOT / "training/trace/scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from mk.predictor import OnnxPredictor                 # noqa: E402
import bench_trace_shadow_multi as BSM                 # noqa: E402


def _feed_batch(b: int) -> dict:
    """合成的单批输入（形状与真实一致；数值不重要，延迟与数值无关）。"""
    from trace_p1.schema import FEAT
    np.random.seed(0)
    return BSM._feed(
        np.random.rand(b, 12, FEAT).astype(np.float32),
        (np.random.rand(b, 12) > 0.3).astype(np.float32),
        np.zeros((b, 3, 15, 15), np.float32),
        np.zeros(b, np.int64),
        np.zeros(b, np.int64), np.zeros(b, np.int64), np.zeros(b, np.int64),
        np.zeros((b, 9), np.float32),
        np.full(b, 7, np.int64))


def _time_forward(sess, batch: int, reps: int) -> dict:
    feed = _feed_batch(batch)
    sess.run(None, feed)                     # 预热（首次含图初始化）
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        sess.run(None, feed)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return {"batch": batch, "reps": reps,
            "median_ms": round(statistics.median(ts), 3),
            "p95_ms": round(ts[int(0.95 * (len(ts) - 1))], 3),
            "min_ms": round(ts[0], 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beats", type=int, default=600,
                    help="A 通路端到端测量的拍数（0=跳过）")
    ap.add_argument("--out", default=str(ROOT / "training/trace/analysis"
                                        "/latency/latency.json"))
    args = ap.parse_args()

    op = OnnxPredictor()
    if not op.available():
        print("SKIP | onnxruntime 或 trace_w.onnx 缺失")
        return 2
    sess = op.rt.session()

    rep = {"onnx": str(op.path), "forward": [
        _time_forward(sess, 1, 100),
        _time_forward(sess, 512, 20),
    ]}

    print("ONNX 前向（全头 + next + z）：")
    for r in rep["forward"]:
        print(f"  batch={r['batch']:<4} median={r['median_ms']:.3f} ms  "
              f"p95={r['p95_ms']:.3f} ms  min={r['min_ms']:.3f} ms")

    if args.beats > 0:
        import bench_trans_sim_ab as AB
        beat = {}
        for arm in ("off", "on"):
            r = AB.run_arm(arm, beats=args.beats, seed=AB.SEED if hasattr(AB, "SEED")
                           else 20261205)
            beat[arm] = {"ms": r.get("ms"), "ms_per_beat": r.get("ms_per_beat"),
                         "mean_return_per_beat": r.get("mean_return_per_beat"),
                         "stuck_rate": r.get("stuck_rate")}
            print(f"A 通路 {arm:<4} {beat[arm]['ms_per_beat']:.2f} ms/拍 "
                  f"（{args.beats} 拍共 {beat[arm]['ms']:.0f} ms）")
        rep["a_path"] = beat
        off = beat["off"]["ms_per_beat"] or 0.0
        on = beat["on"]["ms_per_beat"] or 0.0
        rep["overhead"] = {
            "ms_per_beat": round(on - off, 2),
            "ratio": round(on / off, 2) if off else None,
            # 生产节拍：dungeon 的 deliberation_delay = 0.4s（反射）– 8s（犹豫）
            "pct_of_reflex_400ms": round(100.0 * on / 400.0, 1),
            "pct_of_typical_2000ms": round(100.0 * on / 2000.0, 1),
            "pct_of_slow_8000ms": round(100.0 * on / 8000.0, 1),
        }
        print(f"  → A 通路开销 {rep['overhead']['ms_per_beat']:.1f} ms/拍，"
              f"占反射档(0.4s) {rep['overhead']['pct_of_reflex_400ms']}%，"
              f"占典型档(2s) {rep['overhead']['pct_of_typical_2000ms']}%")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n已写", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
