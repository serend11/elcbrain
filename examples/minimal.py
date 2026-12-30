"""三模型 + 三内核 + 一座桥的最小演示。

运行：python3 examples/minimal.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.mk import kernel_focus, kernel_homeo, kernel_pred, slot_bridge, trace_runtime, underwater


def main() -> None:
    # 1. 3 个模型 + 共享 enc_v4：校验权重包与 manifest 契约
    ok, why, info = trace_runtime.v4_validate(str(ROOT / "models"))
    print("3 models (W/S/O + enc_v4):", ok, why, "epoch:", info.get("epoch_id"))

    # 2. 内核 ① 预测—反事实核：残差小则静默抵消，残差大则点火
    z = np.zeros(128, dtype=np.float32)
    quiet = kernel_pred.cancel_gate(z, z, np.full(128, 0.2, np.float32), theta_cancel=0.35)
    z_hat = z.copy()
    z_hat[0] = 1.0
    noisy = kernel_pred.cancel_gate(z, z_hat, np.full(128, 0.05, np.float32), theta_cancel=0.35)
    print("kernel ① cancel gate: quiet cancelled=", quiet["cancelled"],
          " noisy cancelled=", noisy["cancelled"])

    # 3. 一座桥：连续槽 → 离散原型 ID（FSQ）
    slots = np.linspace(-0.5, 0.5, 16 * 64, dtype=np.float32).reshape(16, 64)
    q = slot_bridge.fsq_quantize(slots)
    print("bridge FSQ:", sorted(q.keys()))

    # 4. 内核 ② 窄焦点与证据压缩核：4±1 竞争槽 + PINNED 保护
    canvas = kernel_focus.FocusCanvas(capacity=4)
    canvas.admit("self_exp", "surprise", 0.9)
    print("kernel ② focus:", len(canvas.snapshot()["regular"]), "regular slot(s)")

    # 5. 内核 ③ 稀缺耗散与存续核：三判据向量（禁标量化）+ B4 64 B 体液场
    T = kernel_homeo.compute_T(energy=0.4, fatigue=0.2, cost=0.3, warmth=0.7)
    b4 = kernel_homeo.write_b4(T=T, energy=0.4)
    print("kernel ③ T:", np.round(T, 3), "B4 bytes:", len(b4))
    print("bus B1 silent:", len(underwater.encode_b1()), "B",
          "B4 decoded:", underwater.decode_b4(b4).tau_cost)


if __name__ == "__main__":
    main()
