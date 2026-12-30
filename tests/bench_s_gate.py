#!/usr/bin/env python3
"""P4/M11 A/B：action-conditioned 成功头开/关，是否让 dungeon 变差。

两臂同 seed、同决策栈（dungeon.beat）；唯一差别是 `s.gate`。
判据：on 臂 gold/step ≥ off 臂 90%，且 exits 不少于 off 臂。
注意：dungeon 的动作失败率只有 ~1.3%，所以门控触发率很低；
本 A/B 主要证明“不劣化”，不是“显著提升”。

运行：python3 tests/bench_s_gate.py [--steps 400]
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel          # noqa: E402
from mk.worlds import dungeon             # noqa: E402
from mk import s_action as SACT           # noqa: E402
from mk import s_adapter as SA            # noqa: E402


def _fresh(k, seed: int) -> None:
    k.kv_set("dungeon.seed", str(seed))
    k.kv_set("dungeon.seed_n", "0")
    dungeon._save(k, dungeon._new_state(k))


def _arm(gate: bool, seed: int, steps: int) -> dict:
    k = MiniKernel(":memory:")
    k.kv_set("s.gate", "1" if gate else "0")
    _fresh(k, seed)
    for _ in range(steps):
        dungeon.beat(k)
    st = dungeon._load(k) or {}
    return {"gold": int(st.get("gold") or 0), "kills": int(st.get("kills") or 0),
            "runs": int(st.get("runs") or 0), "hp": int(st.get("hp") or 0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    if not SA.SRuntime().available() or not SACT.SActionHead().ok:
        print("SKIP | trace_s.onnx / trace_s_act.json 缺失")
        return 2

    off = _arm(False, args.seed, args.steps)
    on = _arm(True, args.seed, args.steps)
    gps_off = off["gold"] / max(1, args.steps)
    gps_on = on["gold"] / max(1, args.steps)
    ok = (gps_on >= 0.9 * gps_off) and (on["runs"] >= off["runs"])
    print("=" * 56)
    print(f"off: {off}  gold/step={gps_off:.4f}")
    print(f"on : {on}  gold/step={gps_on:.4f}")
    print(f"VERDICT = {'PASS（不劣化）' if ok else 'FAIL（保持 s.gate=0）'}")
    print("=" * 56)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
