#!/usr/bin/env python3
"""给任意 bench/评测脚本注入 kv 开关后原样运行（全关 vs 全开对照用）。

用法：
    python3 bench/run_with_switches.py bench/eval_dimensions_2026-11-28.py \
        "assoc.on=1,candidate.on=1,assoc.sleep=1"

做法：包一层 `MiniKernel.__init__`，每个新建内核（含内存库）落完 schema 后
立刻写这些 kv。脚本本身不改一行；不传第二个参数就是纯基线。
"""
from __future__ import annotations

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel       # noqa: E402

_KV = dict(p.split("=", 1) for p in (sys.argv[2] if len(sys.argv) > 2 else "").split(",") if "=" in p)
_orig = MiniKernel.__init__


def _init(self, *a, **kw):
    _orig(self, *a, **kw)
    for k, v in _KV.items():
        self.kv_set(k, v)


MiniKernel.__init__ = _init
script = os.path.join(ROOT, sys.argv[1]) if not os.path.isabs(sys.argv[1]) else sys.argv[1]
rest = sys.argv[3:]                    # 透传子命令，如 protocol_d6.py invariants
print(f"[run_with_switches] {script} kv={_KV} args={rest}")
sys.argv = [script] + rest
runpy.run_path(script, run_name="__main__")
