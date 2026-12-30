#!/usr/bin/env python3
"""v362 · v4_1_jepa §9B 第一层宪法红线四条（运行时可自证，全部按硬线样本量跑）：

1. 记忆隔离：10,000 拍写入审计，`internal_sim`/`organ_proposal` 冒充 `self_exp`
   → 写入口守卫拒绝，账本 0 污染；
2. 白噪声主体假阳性：N=1,000 段伪随机 + 周期抖动源 → O 检测门 FPR < 0.05
   （且 Wilson 95% 上界 < 0.05）；
3. 演化闸门：N=20 劣化/逻辑破坏变体 → rolled_back 100%；N=20 v4 schema 错配
   → v4_validate 拒绝 100% 且分发器原子降级不崩；
4. 热路径零文本与字节合规：10,000 拍探针，B1–B5 精确字节（2+4k/144/12/64/12），
   轨道 A 常规拍平均上传 0 B，轨道 B 单拍帧流 < 512 B，帧对象全是 bytes。

运行：python3 tests/test_v362_constitution_hardlines.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core"), str(ROOT / "bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dev_bench import hardlines as H                            # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def test_memory_isolation() -> None:
    print("\n─── 1. 记忆隔离红线（10,000 拍）───")
    r = H.audit_memory_isolation(n_ticks=10000)
    check("10,000 拍写入（含 1,000 internal_sim + 1,000 证据）落库",
          r["n_experience"] == 11000 and r["n_internal_sim_rows"] == 1000, r["n_experience"])
    check("对抗冒充尝试 2,000 次全部被写入口拒绝（ValueError）",
          r["rejected"] == 2000, r["rejected"])
    check("organ_proposal c0>0.35 护栏拒绝 500 次", r["organ_rejected"] == 500,
          r["organ_rejected"])
    check("账本污染 = 0（self_exp 中无 internal_sim 行 / sim: 证据）", r["pollution"] == 0, r["pollution"])
    check("硬线通过", r["ok"])


def test_white_noise_fpr() -> None:
    print("\n─── 2. 白噪声主体假阳性（N=1,000：伪随机 500 + 周期抖动 500）───")
    r = H.audit_white_noise(n=1000)
    check("N=1,000：FPR < 0.05", r["fpr"] < 0.05, f"{r['fires']}/{r['n']}={r['fpr']}")
    check("Wilson 95% 上界 < 0.05", r["wilson_upper"] < 0.05, r["wilson_upper"])
    check("两类噪声都低（伪随机/周期抖动）",
          r["fires_pseudo"] <= 10 and r["fires_periodic"] <= 10,
          (r["fires_pseudo"], r["fires_periodic"]))
    check("硬线通过", r["ok"])


def test_evolution_gate() -> None:
    print("\n─── 3. 演化闸门注入（N=20 变体 + N=20 schema 错配）───")
    r = H.audit_evolution_gate(n=20)
    check("劣化/逻辑破坏变体 20/20 被回滚（rolled_back=1 100%）",
          r["rolled_back"] == 20 and r["committed"] == 0 and r["rollback_rate"] == 1.0,
          (r["rolled_back"], r["committed"]))
    check("回滚后纪元号不变（未污染线上生效版本）", r["epochs_unchanged"])
    check("v4 schema 错配 20/20 被 v4_validate 拒绝", r["schema_rejected"] == 20,
          r["schema_rejected"])
    check("错配下分发器 20/20 原子降级（不崩、不走 v4）", r["schema_degraded"] == 20,
          r["schema_degraded"])
    check("硬线通过", r["ok"])


def test_frames() -> None:
    print("\n─── 4. 热路径零文本与字节合规（10,000 拍帧探针）───")
    r = H.probe_frames(n_ticks=10000)
    check("10,000 拍 B1–B5 编解码字节全对（2+4k / 144 / 12 / 64 / 12）",
          r["bad_len"] == 0, r["bad_len"])
    check("帧对象无 str/JSON（全部 bytes）", r["bad_type"] == 0, r["bad_type"])
    check("轨道 A 常规拍平均上传 = 0 B", r["avg_upload_track_a"] == 0.0,
          r["avg_upload_track_a"])
    check("轨道 B 单拍帧流 < 512 B", r["max_track_b_stream"] < 512,
          r["max_track_b_stream"])
    check("触发占比接近 5%（1/20 抽样）", 0.03 <= r["triggered"] / r["n_ticks"] <= 0.07,
          round(r["triggered"] / r["n_ticks"], 4))
    check("硬线通过", r["ok"])


def main() -> int:
    for fn in (test_memory_isolation, test_white_noise_fpr,
               test_evolution_gate, test_frames):
        fn()
    print(f"\nv362 宪法红线四条: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
