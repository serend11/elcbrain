#!/usr/bin/env python3
"""v260 · 快权重（刀2 低秩旁路）。

钉住：
  1. 冷启动 apply 恒等（n < MIN_N 零干扰）；
  2. 大量 update 后 ||A||_F ≤ W_MAX（单次异常经历不能把表征打飞）；
  3. 合成线性对 z_true = z_pred @ A0 上，update 让误差下降（LMS 真在学）；
  4. kv `fast_weight.on`=0 → of(k) 为 None；reset 后 n=0；
  5. encode_slots：合法槽位 → (1, 64)；超 12 槽 / 类型非法 → None。

运行：python3 tests/test_v260_fast_weight.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.mk import fast_weight as FW                          # noqa: E402
from core.mk import trace_adapter as TA                        # noqa: E402
# 四 ONNX 已进 models/（2026-12-16）：本套件测 64d 旧器官（v3），
# 显式把 v4 bundle 目录指到不存在处，保持原口径（不是削弱断言）。
from core.mk import trace_runtime as _tr                        # noqa: E402
_tr.V4_DIR = os.path.join(ROOT, 'tests', 'fixtures', '__legacy_no_v4__')



class _K:
    def __init__(self, kv=None):
        self.d = dict(kv or {})

    def kv_get(self, key, default=None):
        return self.d.get(key, default)

    def kv_set(self, key, val):
        self.d[key] = val


def case_cold_start_identity():
    fw = FW.FastWeight()
    rng = np.random.default_rng(1)
    z = rng.standard_normal((4, FW.ZDIM)).astype(np.float32)
    out = fw.apply(z)
    assert np.array_equal(out, z), "冷启动必须原样返回"
    assert fw.stats()["warm"] is False, fw.stats()


def case_frob_bounded():
    fw = FW.FastWeight()
    rng = np.random.default_rng(2)
    for _ in range(400):
        zp = rng.standard_normal((8, FW.ZDIM)).astype(np.float32)
        zt = zp + rng.standard_normal((8, FW.ZDIM)).astype(np.float32) * 3.0
        fw.update(zp, zt)
    frob = float(np.linalg.norm(fw.delta()))
    assert frob <= FW.W_MAX + 1e-4, f"||A||_F={frob} > W_MAX"
    assert fw.stats()["warm"], fw.stats()
    assert fw.stats()["n"] == 400 * 8, fw.stats()


def case_error_decreases():
    rng = np.random.default_rng(3)
    u0 = rng.standard_normal((FW.ZDIM, FW.RANK)).astype(np.float32)
    v0 = rng.standard_normal((FW.ZDIM, FW.RANK)).astype(np.float32)
    c0 = (u0 @ v0.T) / np.sqrt(FW.RANK) * 0.01    # 约 ||C||≈0.6，远小于 W_MAX
    a0 = np.eye(FW.ZDIM, dtype=np.float32) + c0
    probe = rng.standard_normal((32, FW.ZDIM)).astype(np.float32)
    target = probe @ a0

    fw = FW.FastWeight()
    err0 = float(np.linalg.norm(fw.apply(probe) - target, axis=1).mean())
    assert err0 > 0.1, err0                      # 冷启动确实有可学的偏差
    for _ in range(400):
        zp = rng.standard_normal((8, FW.ZDIM)).astype(np.float32)
        fw.update(zp, zp @ a0)
    err1 = float(np.linalg.norm(fw.apply(probe) - target, axis=1).mean())
    assert err1 < err0 * 0.95, f"误差没有下降：{err0:.4f} -> {err1:.4f}"



def case_apply_matches_delta():
    """读侧 apply 与蒸馏 delta 必须同向：apply(z)-z == z @ delta()。"""
    fw = FW.FastWeight()
    rng = np.random.default_rng(5)
    for _ in range(30):
        zp = rng.standard_normal((8, FW.ZDIM)).astype(np.float32)
        fw.update(zp, zp + rng.standard_normal((8, FW.ZDIM)).astype(np.float32) * 0.5)
    z = rng.standard_normal((4, FW.ZDIM)).astype(np.float32)
    lhs = fw.apply(z) - z
    rhs = z @ fw.delta()
    assert np.allclose(lhs, rhs, atol=1e-5), float(np.abs(lhs - rhs).max())

def case_kv_off_and_reset():
    # 2026-12-11 转正（fast_weight.on 已删）：遗留 fast_weight.on=0 不再返回 None
    assert FW.of(_K({"fast_weight.on": "0"})) is not None
    k = _K()
    fw = FW.of(k)
    assert fw is not None
    fw.update(np.ones((1, FW.ZDIM), np.float32),
              np.zeros((1, FW.ZDIM), np.float32))
    assert fw.n == 1
    FW.reset(k)
    fw2 = FW.of(k)
    assert fw2 is not fw and fw2.n == 0, "reset 后必须是全新的零样本快权重"


def case_encode_slots():
    assert TA.encode_slots([]) is None
    assert TA.encode_slots([[0, 1, 1, 0, 0, 0]] * (TA.MAX_ENT + 1)) is None
    assert TA.encode_slots([[len(TA.TYPES), 1, 1, 0, 0, 0]]) is None
    assert TA.encode_slots([["x", 1, 1, 0, 0, 0]]) is None

    from core.mk.predictor import OnnxPredictor
    if not OnnxPredictor().available():
        print("  (skip: onnxruntime 或 trace_w.onnx 缺失)")
        return
    slots = [[0, 3, 3, 0, 0, 0], [1, 2, 2, 0, 0, 0], [4, 4, 4, 0, 0, 0]]
    z = TA.encode_slots(slots)
    assert z is not None, "合法槽位必须能编码"
    assert z.shape == (1, FW.ZDIM), z.shape
    assert z.dtype == np.float32, z.dtype
    assert np.isfinite(z).all(), z


def main():
    tasks = [
        ("冷启动 apply 恒等", case_cold_start_identity),
        ("||A||_F ≤ W_MAX", case_frob_bounded),
        ("合成线性对误差下降", case_error_decreases),
        ("kv 关闭 / reset", case_kv_off_and_reset),
        ("encode_slots 形状与拒绝", case_encode_slots),
        ("apply 与 delta 同向", case_apply_matches_delta),
    ]
    ok, bad = [], []
    for name, fn in tasks:
        try:
            fn()
            ok.append(name)
            print(f"PASS | {name}")
        except Exception as e:                       # noqa: BLE001
            bad.append(name)
            print(f"FAIL | {name}: {e}")
    print(f"\n{'=' * 56}\n{len(ok)} passed, {len(bad)} failed")
    if bad:
        print("失败项：", "、".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
