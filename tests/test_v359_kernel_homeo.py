#!/usr/bin/env python3
"""v359 · V5 内核 ③（kernel_homeo）：三原判据 T + B4 写入 + 无标量化三步仲裁 +
事件驱动睡眠（替代 23:00 墙钟判据）；dev_bench 契约实验 1 / 3。

钉住（SSOT §5.3 / §7 V5 / §9）：
  1. `compute_T`：三量纲一 ∈[-1,1]、单调、无权重；
  2. `write_b4` / `b4_of` / `theta_from_b4`：64 B q7/q8 往返；
  3. `arbitrate`：灾难否决 → 三维帕累托 → 主观判据破平（非加权和）；高探索温 PROBE；
     静态扫描禁止 `a*tau_cost + b*tau_control + c*tau_relation` 标量化；
  4. 事件驱动睡眠：`fw_saturated` OR `surprise_buffer` OR `idle`(过冷却)；resident 已接线；
  5. 契约实验 1（暗网抵消 ≥93% / 突变召回 ≥95% / 负对照 ≥5×）与实验 3（延迟陷阱）。

运行：python3 tests/test_v359_kernel_homeo.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core"), str(ROOT / "bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import kernel_homeo as kh                        # noqa: E402
from mk import kernel_pred as kp                         # noqa: E402
from mk import underwater as uw                          # noqa: E402
from mk.kernel import MiniKernel                         # noqa: E402
from dev_bench import experiments as E                   # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def test_T_and_b4() -> None:
    print("\n─── 1. T 三分量 + B4 写入 ───")
    t0 = kh.compute_T(energy=0.5, fatigue=0.0, cost=0.0, sigma=0.2, reversible=0.6, warmth=0.5)
    t1 = kh.compute_T(energy=0.1, fatigue=0.8, cost=0.7, sigma=0.9, reversible=0.1, warmth=0.0)
    check("T 形如 (3,) float 且 ∈[-1,1]", t0.shape == (3,) and np.all(np.abs(t1) <= 1.0))
    check("单调：更吃力 → τ_cost 升；更大不确定/更不可逆 → τ_control 升；关系更冷 → τ_relation 升",
          t1[0] > t0[0] and t1[1] > t0[1] and t1[2] > t0[2], (t0.round(3), t1.round(3)))
    k = MiniKernel(":memory:")
    b = kh.write_b4(k, t1, slow_T=(0.1, 0.0, -0.1), temperature=0.4,
                    theta_cancel=0.35, lr=0.2, energy=0.3)
    check("B4 = 64 B 且落 kv", len(b) == uw.B4_BYTES == 64 and kh.b4_of(k) == b)
    fr = uw.decode_b4(kh.b4_of(k))
    check("B4 q7 往返（tau 三量 + 慢基线）",
          abs(fr.tau_cost - float(t1[0])) < 0.01 and abs(fr.tau_control - float(t1[1])) < 0.01
          and abs(fr.tau_relation - float(t1[2])) < 0.01 and abs(fr.slow_cost - 0.1) < 0.01)
    check("B4 q8：temperature / theta / lr / energy 往返",
          abs(fr.temperature - 0.4) < 0.01 and abs(fr.lr - 0.2) < 0.01
          and abs(fr.energy - 0.3) < 0.01)
    check("抵消门读同一个 B4 场（theta_from_b4）",
          abs(kp.theta_from_b4(kh.b4_of(k)) - 0.35) < 0.01)
    check("无 B4 时 b4_of → None", kh.b4_of(MiniKernel(":memory:")) is None)
    k.close()


def test_arbitrate() -> None:
    print("\n─── 2. 三步无标量化仲裁 ───")
    cands = [
        {"id": "veto1", "T": (0.0, 0.0, 0.0), "veto": True},
        {"id": "fatal", "T": (0.0, 0.0, 0.0), "fatal": True, "fatal_conf": 0.9, "reversible": False},
        {"id": "a", "T": (-0.9, 0.8, 0.0)},
        {"id": "b", "T": (-0.2, -0.6, -0.6)},
        {"id": "dom", "T": (0.5, 0.5, 0.5)},
        {"id": "probe1", "T": (-0.1, 0.0, 0.0), "probe_gain": 0.9},
    ]
    front, why = kh.pareto_front(cands)
    ids = [c["id"] for c in front]
    check("Step1 灾难否决：veto / 不可逆高置信致命被剔除",
          "veto1" not in ids and "fatal" not in ids, ids)
    check("Step2 帕累托：被支配的 dom（被 a 支配）与 probe1（被 b 支配）剔除，前沿={a,b}",
          "dom" not in ids and "probe1" not in ids and set(ids) == {"a", "b"}, ids)
    # Step3：主导判据 τ_cost（T=(0.5,0,0)）→ 取 τ_cost 最小的前沿解 a
    res = kh.arbitrate(cands, T=(0.5, 0.0, 0.0), Tdot=(0.1, 0.0, 0.0))
    check("Step3 主导判据破平：dominant=0，选 τ_cost 最小的 a（不是加权和最小的 b）",
          res["dominant"] == 0 and res["choice"]["id"] == "a", res["reason"])
    res_td = kh.arbitrate(cands, T=(0.5, 0.0, 0.0), Tdot=(0.0, 0.9, 0.0))
    check("恶化速率影响主导判据（τ_control 恶化更快 → dominant=1，选 τ_control 最小的 b）",
          res_td["dominant"] == 1 and res_td["choice"]["id"] == "b", res_td["reason"])
    check("并列破平确定性（同 id 字典序）",
          kh.arbitrate([{"id": "y", "T": (0.1, 0.1, 0.1)},
                        {"id": "x", "T": (0.1, 0.1, 0.1)}],
                       T=(1.0, 0.0, 0.0))["choice"]["id"] == "x")
    check("全否决 → choice=None", kh.arbitrate([{"id": "v", "T": (0, 0, 0), "veto": True}],
                                              T=(0, 0, 0))["choice"] is None)
    class _R:
        def random(self):
            return 0.0
    hot = kh.arbitrate([{"id": "p1", "T": (0.0, 0.0, 0.0), "probe_gain": 0.2},
                        {"id": "p2", "T": (0.0, 0.0, 0.0), "probe_gain": 0.8}],
                       T=(0.5, 0.0, 0.0), temperature=0.95, rng=_R())
    check("高探索温（≥PROBE_TEMP）可按概率选信息增益最高的 PROBE",
          hot["choice"]["id"] == "p2" and hot["reason"] == "probe")
    cold = kh.arbitrate([{"id": "p1", "T": (0.0, 0.0, 0.0), "probe_gain": 0.2},
                         {"id": "p2", "T": (0.1, 0.1, 0.1), "probe_gain": 0.9}],
                        T=(0.5, 0.0, 0.0), temperature=0.0)
    check("低温不选 PROBE（按主导判据选 p1）", cold["reason"] != "probe")
    src = (ROOT / "core/mk/kernel_homeo.py").read_text(encoding="utf-8")
    bad = re.search(r"(tau_(?:cost|control|relation)\s*\*\s*[0-9.]+|[0-9.]+\s*\*\s*tau_(?:cost|control|relation)|"
                    r"tau_(?:cost|control|relation)\s*\+\s*(?:[0-9.]+\s*\*\s*)?tau_)", src)
    check("静态扫描：无 a*τ_cost + b*τ_control + c*τ_relation 标量化表达式", bad is None,
          "" if bad is None else bad.group(0))


def test_sleep_trigger() -> None:
    print("\n─── 3. 事件驱动睡眠（替代 23:00 墙钟作为判据）───")
    check("纯判据 OR 逻辑：三类触发源",
          kh.trigger(kh.THETA_FW, 0, 0)["sleep"]
          and kh.trigger(0.0, kh.N_BUF, 0)["sleep"]
          and kh.trigger(0.0, 0, kh.T_IDLE, True)["sleep"]
          and not kh.trigger(0.0, 0, kh.T_IDLE, False)["sleep"]
          and not kh.trigger(0.0, 0, 0)["sleep"])
    k = MiniKernel(":memory:")
    check("新 k 无触发（冷启动不睡）", kh.should_sleep(k)["sleep"] is False)
    # 高惊奇缓冲 ≥ N_BUF
    for _ in range(kh.N_BUF):
        k.kv_set("surprise.state", __import__("json").dumps(
            {"n": 1, "sum": 0.0, "ring": [[0.9, 0, 0.81]] * kh.N_BUF}))
        break
    d = kh.should_sleep(k)
    check("高惊奇缓冲 ≥ N_buf → 触发（surprise_buffer）",
          d["sleep"] and "surprise_buffer" in d["reasons"], d)
    # 冷却：刚睡过 → idle 触发被冷却挡住
    kh.mark_slept(k, 100)
    for _ in range(kh.T_IDLE):
        kh.note_idle(k, True)
    k.kv_set("surprise.state", "{}")
    d2 = kh.should_sleep(k, tick=110)
    check("冷却期内 idle 不触发", "idle" not in (d2.get("reasons") or []), d2)
    d3 = kh.should_sleep(k, tick=100 + kh.MIN_COOLDOWN + 1)
    check("冷却期后 idle ≥ T_idle → 触发（idle）", "idle" in (d3.get("reasons") or []), d3)
    kh.note_idle(k, False)
    check("非空闲清零 idle 计数", int(k.kv_get(kh.IDLE_KV) or 0) == 0)
    k.close()
    rsrc = (ROOT / "core/mk/resident.py").read_text(encoding="utf-8")
    check("resident 已接事件驱动睡眠（kernel_homeo.should_sleep）",
          "kernel_homeo" in rsrc and "should_sleep" in rsrc)


def test_experiments() -> None:
    print("\n─── 4. dev_bench 契约实验 1（暗网抵消）与实验 3（延迟陷阱）───")
    e1 = E.exp1_darknet_cancel(n_ticks=3000, mutation_rate=0.05, seed=0)
    check("实验1 常规流抵消率 ≥93%", e1["cancel_rate"] >= 0.93, e1["cancel_rate"])
    check("实验1 突变点火召回 ≥95%", e1["mutation_recall"] >= 0.95, e1["mutation_recall"])
    check("实验1 负对照（关抵消）字节比 ≥5×", e1["bytes_ratio"] >= 5.0, e1["bytes_ratio"])
    e3 = E.exp3_delay_trap(n_seeds=30, seed0=0)
    check("实验3 阶梯组：陌生域 ≤5 次崩盘内抑制省力冲动",
          e3["ladder_max"] <= 5 and e3["ladder_within5"] == e3["n_seeds"], e3["ladder_max"])
    check("实验3 对照①（无阶梯）显著更差 p<0.01",
          e3["noladder_mean"] > e3["ladder_mean"] and e3["p_value"] < 0.01,
          (e3["noladder_mean"], e3["p_value"]))
    check("实验3 对照②（无熵税）躺平：从不成功",
          e3["notax_success"] == 0, e3["notax_success"])
    check("实验3 对照③（无 ④）无助（≈对照①）",
          e3["no4_mean"] >= e3["noladder_mean"] - 0.01, e3["no4_mean"])


def main() -> int:
    for fn in (test_T_and_b4, test_arbitrate, test_sleep_trigger, test_experiments):
        fn()
    print(f"\nv359 V5 内核 ③ + dev_bench: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
