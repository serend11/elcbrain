#!/usr/bin/env python3
"""遗迹学习 harness（B1）—— 固定种子、可复现的长跑标尺。

用法：
    python3 bench/dungeon_harness.py --beats 200 --seed 1
    python3 bench/dungeon_harness.py --beats 200 --seed 1 --no-emotion

输出 JSON：首金拍数、金币、局数、Q 键数、歇息占比、剩余血。
用途：B2–B5 的阴性对照——关掉情绪/关掉学习，指标必须变差或不变。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel       # noqa: E402
from mk.worlds import dungeon as DG    # noqa: E402


def run(beats: int = 200, seed: int = 1, emotion: bool = True,
        db: str = ":memory:", extra_kv: dict | None = None) -> dict:
    k = MiniKernel(db)
    k.kv_set("world.id", "dungeon")
    k.kv_set("emotion.on", "1" if emotion else "0")
    k.kv_set("dungeon.seed", str(seed))       # 每局地图可复现
    # 额外开关（2026-11-28，E2 候选场的开/关两臂）：缺省 None = 行为逐位同旧
    for kk, vv in (extra_kv or {}).items():
        k.kv_set(kk, str(vv))
    random.seed(seed)
    first_gold = None
    rest = 0
    acts = 0
    for i in range(1, beats + 1):
        try:
            DG.beat(k)
        except Exception as e:                              # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}", "beat": i}
        st = DG._load(k) or {}
        if first_gold is None and int(st.get("gold") or 0) > 0:
            first_gold = i
        try:
            d = json.loads(k.kv_get("dungeon.last_choice") or "{}")
        except Exception:
            d = {}
        picked = str(d.get("picked") or "")
        acts += 1
        rest += 1 if picked.startswith("rest") else 0
    st = DG._load(k) or {}
    q = DG._q(k)
    out = {"beats": beats, "seed": seed, "emotion": emotion,
           "first_gold_beat": first_gold,
           "gold": int(st.get("gold") or 0),
           "runs": int(st.get("runs") or 0),
           "q_keys": len(q),
           "rest_share": round(rest / max(1, acts), 3),
           "hp": st.get("hp")}
    k.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beats", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-emotion", action="store_true")
    a = ap.parse_args()
    print(json.dumps(run(a.beats, a.seed, not a.no_emotion),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
