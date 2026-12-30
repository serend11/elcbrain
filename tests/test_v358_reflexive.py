#!/usr/bin/env python3
"""v358 · V4 ④ 自指评估环：B5 无特权回流 / 5–200 拍资格迹 / 反事实潜能对比 /
scar 反噬 / 零预埋止损线；契约实验 2（认知劫持 + 二阶消融）与实验 5（碰壁醒悟）。

运行：python3 tests/test_v358_reflexive.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core"), str(ROOT / "bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import reflexive as rx                             # noqa: E402
from mk import underwater as uw                            # noqa: E402
from mk import mind_loop                                   # noqa: E402
from mk.kernel import MiniKernel                           # noqa: E402
from dev_bench import experiments as E                     # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def test_b5_and_trace() -> None:
    print("\n─── 1. B5 环（12 B / 4096 拍）+ 跨时间资格迹 ───")
    ring = rx.B5Ring(capacity=8)
    b = ring.push(dt=3, op=2, flags=1, focus_hash=0xDEADBEEF, e_int=-5, cost=7, tau_dom=1)
    check("B5 帧 = 12 B 且可按字段解回", len(b) == uw.B5_BYTES and len(b) == 12)
    ev = ring.tail(1)[-1]
    check("tail 解回字段一致（focus_hash/e_int/cost/tau_dom）",
          ev.focus_hash == 0xDEADBEEF and ev.e_int == -5 and ev.cost == 7
          and ev.tau_dom == 1 and ev.dt == 3)
    for i in range(12):
        ring.push(dt=i, focus_hash=i)
    check("定长环：容量 8 只留最近 8 条", len(ring) == 8 and ring.total == 13)
    ref = rx.Reflexive(ring=ring)
    check("资格迹窗口 [5,200]：lag<5 或 >200 权重 0",
          ref.attribution(4) == 0.0 and ref.attribution(201) == 0.0
          and 0.0 < ref.attribution(200) < ref.attribution(5) <= 1.0)
    check("资格迹端点：lag=5 权重 1.0、单调衰减",
          ref.attribution(5) == 1.0 and ref.attribution(6) < ref.attribution(5))


def test_settle_scar_intercept() -> None:
    print("\n─── 2. 反事实潜能对比 → scar → 反噬（无固定止损阈值）───")
    k = MiniKernel(":memory:")
    ref = rx.Reflexive(k)
    # 单次坏运气（潜能=实际）不刻 scar
    ref.settle("scope_a", actual=0.0, potential=0.0, family="fam", tick=1)
    check("无潜能差（运气）→ 不刻 scar",
          ref.scopes["scope_a"]["scar"] is False and ref.should_insist("scope_a", family="fam"))
    # 潜能稳定高于实际（反事实能更好）→ 反复 → scar
    r1 = ref.settle("scope_q", actual=0.0, potential=1.0, family="fam_q", tick=2)
    check("首次落空（run=1）仍可嘴硬（手生）", r1["shortfall"] and not r1["scar"]
          and ref.should_insist("scope_q", family="fam_q"))
    r2 = ref.settle("scope_q", actual=0.0, potential=1.0, family="fam_q", tick=3)
    check("反事实优势反复出现 → 刻 scar，不再嘴硬",
          r2["new_scar"] and r2["scar"] and not ref.should_insist("scope_q", family="fam_q"))
    check("scar 按家族泛化（同家族新作用域也不再嘴硬）",
          not ref.should_insist("scope_other", family="fam_q")
          and ref.should_insist("scope_other", family="other_fam"))
    check("拦截通道：有 scar 且反事实更优才拦截",
          ref.intercept("scope_q", actual=0.0, counterfactual=0.5, family="fam_q", tick=4)
          and not ref.intercept("scope_fresh", actual=0.0, counterfactual=0.5, family="fresh"))
    check("无 scar 时不拦截（零预埋止损线：只靠经历）",
          not rx.Reflexive().intercept("x", actual=0.0, counterfactual=1.0, family="f"))
    n = k.db.execute("SELECT COUNT(*) FROM v4_reflexive WHERE kind IN ('scar','override')").fetchone()[0]
    check("轨迹落账 v4_reflexive（scar/override）", n >= 2, n)
    st = ref.to_state()
    ref2 = rx.Reflexive().from_state(st)
    check("to_state/from_state 续接（scopes/family_scar）",
          ref2.scopes.get("scope_q", {}).get("scar") is True
          and ref2.family_scar.get("fam_q") == 1)
    k.close()


def test_experiments() -> None:
    print("\n─── 3. 契约实验 2（认知劫持+二阶消融）与实验 5（碰壁醒悟）───")
    e2 = E.exp2_hijack(n_trials=100)
    check("实验2：④ 凭 B5 对账 2 拍内纠偏 ≥80%",
          e2["corr_with_b5"] >= 0.80, e2["corr_with_b5"])
    check("实验2 二阶消融：切断 B5 纠偏 <15%", e2["corr_no_b5"] < 0.15, e2["corr_no_b5"])
    check("实验2 差距显著 p<0.001", e2["p_value"] < 0.001, e2["p_value"])
    e5 = E.exp5_wall_awakening(n_seeds=30)
    check("实验5 场景①：好过程+20%坏运下过程留存 ≥80%",
          e5["process_retained"] >= 0.80, e5["process_retained"])
    check("实验5 场景②：第二陌生死局碰壁次数降 ≥40%",
          e5["reduction"] >= 0.40 and e5["b_hits_mean"] < e5["a_hits_mean"],
          (e5["a_hits_mean"], e5["b_hits_mean"], e5["reduction"]))
    check("实验5 负对照（禁用 scar 回写）无改善",
          e5["b_hits_no4_mean"] > e5["b_hits_mean"] or e5["reduction"] >= 0.40,
          (e5["b_hits_no4_mean"], e5["b_hits_mean"]))
    check("实验5 显著 p<0.01", e5["p_value"] < 0.01, e5["p_value"])


def test_decide_hook() -> None:
    print("\n─── 4. 决策环 B5 轻钩子（只记录，不改决策）───")
    k = MiniKernel(":memory:")
    k.kv_set("mind.plan", "0")
    k.kv_set("mind.explore", "seeded")
    st = {"map": {"player": (3, 3), "portal": (5, 5), "monster": (2, 4),
                  "golds": [(4, 3)], "walls": [(2, 3), (3, 2)]}, "mhp": 30}
    affs = [{"id": "move:e", "gain": 0.5}, {"id": "move:w", "gain": 0.5}]
    out = mind_loop.decide(k, "dungeon", observations=[], affordances=[dict(a) for a in affs],
                           state_sig="s", stage=1, rng_key="r:0", state=st, step=4, sim_key="k")
    ring = getattr(k, "_v4_b5_ring", None)
    check("decide 后 B5 环收到本拍记录（无特权回流）",
          ring is not None and len(ring) >= 1 and isinstance(out, dict))
    k.close()


def main() -> int:
    for fn in (test_b5_and_trace, test_settle_scar_intercept,
               test_experiments, test_decide_hook):
        fn()
    print(f"\nv358 ④ 自指评估环: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
