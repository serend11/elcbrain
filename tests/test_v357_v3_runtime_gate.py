#!/usr/bin/env python3
"""v357 · V3 运行时半边：O 主体检测门（CMI 置换检验）/ Context Gate 自生长 /
通道可靠度成长曲线 / 旧 O 头降影子 / voice 无 stance 残留。

钉住（SSOT §7 V3、§9 硬界）：
  1. `o_cmi_gate`：白噪声负对照 FPR < 0.05（95% CI 上界 < 0.05，maxT 族检验 + Bonferroni）；
     合成信号能检出（槽级 sig + 族 fired）；确定性可复现；
  2. `ContextGate`：初始 1 条未分化轨；双峰样本经 `slot_bridge.bimodal_split` 自发生成新轨；
     单峰负对照不劈裂；成长曲线记录；kv 续接；确定性；
  3. 通道可靠度成长曲线（既有 `observe_channel`）：初始 0.5 → 撞墙↑ / 屡落空↓；
  4. 旧 `trace_o_play` 降影子对照：`ORGAN_O_W=0`（不进打分，账本仍记录）；
  5. `voice.py` 无 `stance` 顺从覆盖参数残留。

运行：python3 tests/test_v357_v3_runtime_gate.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import context_gate as cg                              # noqa: E402
from mk import mind_loop                                       # noqa: E402
from mk import o_gate as og                                    # noqa: E402
from mk import transition_record as trec                       # noqa: E402
from mk.kernel import MiniKernel                               # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def _wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    ph = k / max(1, n)
    den = 1 + z * z / n
    return (ph + z * z / (2 * n) + z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5)) / den


def test_o_cmi_gate() -> None:
    print("\n─── 1. O 主体检测门：CMI 置换检验（白噪声 FPR / 检出功效）───")
    rng = np.random.default_rng(3)
    n = 80
    a = rng.integers(0, 4, n)
    b = rng.standard_normal((n, 16))
    b[:, 3] = a + 0.1 * rng.standard_normal(n)
    c_ctx = rng.standard_normal(n)
    r = og.o_cmi_gate(a, b, c_ctx, rng=np.random.default_rng(7))
    check("合成信号（槽3 位移依赖动作）：槽级 sig + 族 fired",
          bool(r["sig"][3]) and r["fired"] and int(np.sum(r["sig"])) == 1,
          (np.where(r["sig"])[0].tolist(), r["p_gate"]))
    r_again = og.o_cmi_gate(a, b, c_ctx, rng=np.random.default_rng(7))
    check("确定性（同 seed 逐位相同）",
          np.array_equal(r["cmi"], r_again["cmi"]) and r["p_gate"] == r_again["p_gate"])
    # 白噪声负对照：N=300 次纯独立（动作/ΔS/上下文都随机）→ 族 fired 率必须极低
    N, fires = 300, 0
    rng2 = np.random.default_rng(11)
    for i in range(N):
        rr = og.o_cmi_gate(rng2.integers(0, 4, n), rng2.standard_normal((n, 16)),
                           rng2.standard_normal(n), rng=np.random.default_rng(1000 + i))
        fires += 1 if rr["fired"] else 0
    up = _wilson_upper(fires, N)
    check("白噪声 FPR < 0.05 且 95% CI 上界 < 0.05",
          (fires / N) < 0.05 and up < 0.05,
          f"FPR={fires}/{N} upper={up:.4f}")


def test_context_gate_growth() -> None:
    print("\n─── 2. Context Gate 自生长：1 条未分化轨 → 双峰劈裂 → 成长曲线 ───")
    g = cg.ContextGate()
    check("Day-0 只有 1 条未分化轨（无四分类预装）", len(g.tracks) == 1)
    # 单峰负对照：同一簇反复出现 → 不劈裂
    g_uni = cg.ContextGate()
    rng = np.random.default_rng(0)
    for _ in range(40):
        g_uni.observe(0.5 + 0.02 * float(rng.standard_normal()),
                      0.5 + 0.02 * float(rng.standard_normal()))
    check("单峰负对照不劈裂（仍 1 轨）", len(g_uni.tracks) == 1 and g_uni.splits == 0)
    # 双峰：「事实预测落空但关系回暖」簇 + 常规簇
    for _ in range(30):
        g.observe(0.90, 0.90)          # 事实预测落空 + 关系通道回暖（新语境候选）
    for _ in range(30):
        g.observe(0.05, 0.10)          # 常规（事实准、关系冷）
    check("反复出现「落空+回暖」双峰模式 → 经槽桥双峰劈裂生出新轨",
          len(g.tracks) >= 2 and g.splits >= 1, (len(g.tracks), g.splits))
    curve_nt = [c["n_tracks"] for c in g.curve]
    check("成长曲线记录分轨数增长（1 → ≥2）",
          len(curve_nt) >= 2 and curve_nt[0] == 1 and max(curve_nt) >= 2, curve_nt[:6])
    i_a = g.assign(0.90, 0.90)
    i_b = g.assign(0.05, 0.10)
    check("劈裂后两簇分到不同语境轨", i_a != i_b, (i_a, i_b))
    st = g.to_state()
    g2 = cg.ContextGate.from_state(st)
    check("to_state/from_state 续接（轨数/劈裂数/曲线）",
          len(g2.tracks) == len(g.tracks) and g2.splits == g.splits
          and g2.ticks == g.ticks)
    k = MiniKernel(":memory:")
    cg.save_gate(k, g)
    g3 = cg.load_gate(k)
    check("kv 落盘续接", len(g3.tracks) == len(g.tracks) and g3.splits == g.splits)
    k.close()
    # 满轨上限：不再无限增长
    g_cap = cg.ContextGate(max_tracks=4)
    for _ in range(80):
        g_cap.observe(float(rng.uniform(0, 1)), float(rng.uniform(0, 1)))
    check("分轨数 ≤ max_tracks（不无限增长）", len(g_cap.tracks) <= 4)


def test_channel_reliability_curve() -> None:
    print("\n─── 3. 通道可靠度成长曲线（初始中性 0.5；撞墙↑ / 屡落空↓）───")
    k = MiniKernel(":memory:")
    check("初始中性 Beta(1,1)=0.5", abs(trec.channel_reliability(k, "user_claim") - 0.5) < 1e-9)
    curve_up = [trec.observe_channel(k, "user_claim", True) for _ in range(8)]
    check("真实撞墙（命中）→ 单调上升",
          all(b > a for a, b in zip(curve_up, curve_up[1:])) and curve_up[-1] > 0.8,
          round(curve_up[-1], 4))
    curve_dn = [trec.observe_channel(k, "raw_web", False) for _ in range(8)]
    check("屡落空（未命中）→ 单调下降",
          all(b < a for a, b in zip(curve_dn, curve_dn[1:])) and curve_dn[-1] < 0.2,
          round(curve_dn[-1], 4))
    check("两通道互不影响（各自成长）",
          trec.channel_reliability(k, "user_claim") > 0.8
          and trec.channel_reliability(k, "raw_web") < 0.2)
    k.close()


def test_old_o_shadow_and_voice() -> None:
    print("\n─── 4. 旧 O 头降影子对照 + voice 无 stance 残留 ───")
    check("ORGAN_O_W = 0（旧 trace_o_play 不进打分）", float(mind_loop.ORGAN_O_W) == 0.0)
    s = mind_loop.organ_adjust(0.5, "move:e", {"move:e": {"conf": 1.0, "effect": 1.0}},
                               {"move:e": 0.9}, {"move:e": 0.99},
                               0.0, 0.0, float(mind_loop.ORGAN_O_W))
    check("O 项权重 0 → 打分不变（影子）", abs(s - 0.5) < 1e-9, s)
    rec = mind_loop._selected_organs("move:e", {}, {"move:e": 0.3}, {"move:e": 0.8})
    check("账本仍记录 O 读数（影子对照只落账）", rec.get("o") == 0.8 and rec.get("w") == 0.3)
    src = (ROOT / "core/mk/voice.py").read_text(encoding="utf-8")
    check("voice.py 无 stance 顺从覆盖参数（无 `stance=` 参数/赋值）",
          re.search(r"\bstance\s*=", src) is None and '"agree"' not in src.split("add_judge")[0])


def main() -> int:
    for fn in (test_o_cmi_gate, test_context_gate_growth,
               test_channel_reliability_curve, test_old_o_shadow_and_voice):
        fn()
    print(f"\nv357 V3 运行时半边: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
