#!/usr/bin/env python3
"""v319 · Phase F2 脑干调质、工作空间前置、Predictor 统一与快权重快照（2026-12-11）。

钉住四件事（无网络、确定性阴性对照门控）：
  1. 工作空间前置：resident.beat 在 goal.tick 之前刷新 workspace.state，
     brain.beat 单拍不重复广播；cycle.Context.buffers 只读装配统一 WorkspaceFrame
     而不破坏广播节流；mind_loop / goal / voice 真正消费 WorkspaceFrame；
  2. 脑干标量调质 BrainGain：
       · 空内核基线严格中性（零行为漂移）；
       · 高疲劳在真实密转移世界通过 budget.plan_depth 压缩规划深度（相对静息态与 BrainGain.neutral()）；
       · 高 CORT + 负 valence 在多试次阴性对照门控下显著提升低暴露/可逆动作选择率；
       · 高 NE / 高 CORT 双向调节 action_circuit.arbitrate 超越门槛；
  3. mind_loop.precompute_organ_values 经由 predictor.OnnxPredictor.infer_encoded
     运行并记入 predictor.status()["stats"]；
  4. fast_weight 派生快照支持跨进程（one-shot）恢复，并在跨世界切换或超 TTL 时自动清零。

运行：python3 tests/test_v319_phase_f2.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))

from mk.kernel import MiniKernel                          # noqa: E402
from mk import (                                          # noqa: E402
    action_circuit,
    brain,
    bus,
    cycle,
    decision,
    fast_weight,
    goal,
    interoception,
    mind_loop,
    predictor,
    resident,
    transition,
    voice,
    workspace,
)
from mk.util import now                                   # noqa: E402
# 四 ONNX 已进 models/（2026-12-16）：本套件测 v3/64d 旧链路（位置头台账 / 快权重快照 /
# 价值头 / 旧 S 头批前向），显式把 v4 bundle 目录指到不存在处，保持原口径（不是削弱断言）。
from mk import trace_runtime as _tr                      # noqa: E402
import pathlib as _pl
_tr.V4_DIR = _pl.Path(ROOT) / 'tests' / 'fixtures' / '__legacy_no_v4__'


PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail else ""))


def test_workspace_front_loaded_and_consumed() -> None:
    k = MiniKernel(":memory:")
    k.kv_set("cycle.workspace_every", "100")
    seen_in_goal: dict = {}
    orig_tick = goal.tick

    def _spy_goal_tick(kk):
        seen_in_goal["ws_state"] = workspace.state(kk)
        return orig_tick(kk)

    goal.tick = _spy_goal_tick
    try:
        out = brain.beat(k, "day", 7)
    finally:
        goal.tick = orig_tick

    ws_before_goal = seen_in_goal.get("ws_state") or {}
    check("resident.beat 在 goal.tick 进入前已写 workspace.state",
          ws_before_goal.get("beat") == 7 and bool(ws_before_goal.get("items")),
          ws_before_goal)
    res_ws = out.get("workspace") or {}
    check("resident.beat 返回统一 workspace 摘要",
          res_ws.get("beat") == 7 and bool(res_ws.get("focus")),
          res_ws)
    check("拍首刷新后 beat.end 不重复广播 state.changed",
          bus.stats(k)["published"].get("state.changed", 0) == 1,
          bus.stats(k)["published"])

    # cycle.Context.buffers 在降频态下只读构造统一帧，不写 workspace.state 也不多发广播
    k2 = MiniKernel(":memory:")
    k2.kv_set("cycle.workspace_every", "100")
    k2.kv_set("goal.tick_n", "3")
    cx = cycle.Context(k2, "game")
    cx.tick = 5
    cx.buffers(k2)
    check("cycle.buffers 只读构造 4 槽 WorkspaceFrame 且保持节流不落库",
          bool(cx.frame.get("items")) and len(cx.frame["items"]) <= workspace.CAPACITY
          and bool(cx.frame.get("focus"))
          and workspace.state(k2) == {}
          and bus.stats(k2)["published"].get("state.changed", 0) == 0,
          (cx.frame, workspace.state(k2)))

    ml_out = mind_loop.decide(
        k2, "demo",
        observations=[{"kinds": ["obs:a"]}],
        affordances=[{"id": "a1", "kind": "move", "gain": 0.6}],
        workspace_frame=cx.frame,
    )
    check("mind_loop 消费统一 WorkspaceFrame 并记录 workspace_focus",
          ml_out.get("workspace_focus") == cx.frame.get("focus"),
          ml_out.get("workspace_focus"))

    k2.encode("我今天喜欢下五子棋", source="user")
    rep = voice.reply(k2, "我喜欢什么", workspace_frame=cx.frame)
    wf_read = voice.workspace_focus(k2, cx.frame)
    check("voice.reply 与 workspace_focus 读取同一帧",
          rep.get("workspace_focus") == cx.frame.get("focus")
          and wf_read.get("focus") == cx.frame.get("focus"),
          (rep.get("workspace_focus"), wf_read))

    # 只读防回归（v146 抓出的坑）：只设 world.id="gomoku" 时，build_frame / voice.reply 绝不迁移/改写 world.id 或 life.focus
    k3 = MiniKernel(":memory:")
    k3.kv_set("world.id", "gomoku")
    _ = workspace.build_frame(k3, phase="talk", tick_n=1)
    _ = voice.reply(k3, "你好")
    check("workspace.build_frame 与 voice.reply 全程只读（不改写 world.id / life.focus）",
          k3.kv_get("world.id") == "gomoku"
          and k3.kv_get("life.focus") is None
          and k3.kv_get("life.focus.since") is None,
          (k3.kv_get("world.id"), k3.kv_get("life.focus"), k3.kv_get("life.focus.since")))
    k3.close()
    k.close()
    k2.close()


def _seed_dense_world(k: MiniKernel, world: str = "densegain") -> str:
    def _sk(sig: str) -> str:
        return transition.state_key(world=world, activity=world, stage=1,
                                    situation_sig=sig, resource_bucket=0)

    s0 = _sk("s0")
    for i in range(8):
        for _ in range(10):
            transition.update(k, {
                "world": world, "activity": world, "stage": 1,
                "situation": f"s{i}", "action": "go",
                "next_state": _sk(f"s{i + 1}"),
                "reward": 1.0 if i == 1 else 0.0,
            })
    return s0


def test_brain_gain_baseline_and_fatigue_depth() -> None:
    k_empty = MiniKernel(":memory:")
    g0 = interoception.brain_gain(k_empty)
    check("空内核 BrainGain 基线严格中性（零行为漂移）",
          g0.plan_fatigue() == 0.0 and g0.risk_penalty() == 0.0
          and g0.arb_margin(0.10) == 0.10 and g0.explore_rate(12) == 12,
          g0.to_dict())
    k_empty.close()

    # 真实密转移世界 + 真实 budget.plan_depth：验证高疲劳压低规划深度，且 BrainGain.neutral() 可复现回退
    def _run_depth(*, body_fatigue: float, gain=None) -> int | None:
        kk = MiniKernel(":memory:")
        try:
            _seed_dense_world(kk, "densegain")
            kk.kv_set("body.state", json.dumps({"S": body_fatigue, "at": now()}))
            out = mind_loop.decide(
                kk, "densegain",
                observations=[{"kinds": ["x"]}],
                affordances=[{"id": "go:1", "kind": "move", "gain": 0.9},
                             {"id": "wait:1", "kind": "wait", "gain": 0.85}],
                state_sig="s0", stage=1, gain=gain,
            )
            return (out.get("transition_plan") or {}).get("depth")
        finally:
            kk.close()

    d_rest = _run_depth(body_fatigue=0.18)
    d_tired = _run_depth(body_fatigue=0.82)
    d_neg_ctrl = _run_depth(body_fatigue=0.82, gain=interoception.BrainGain.neutral())
    check("高疲劳经由 BrainGain 在密世界中压缩真实规划深度（阴性对照保持 base=3）",
          d_rest == 3 and d_tired is not None and d_tired < d_rest and d_neg_ctrl == d_rest,
          {"rested": d_rest, "tired": d_tired, "neg_ctrl": d_neg_ctrl})


def test_score_adjust_reads_float_reversible() -> None:
    """世界契约给的是 0..1 浮点（dungeon/farm 实测），不是 bool；两者都得罚。"""
    g = interoception.BrainGain(cort=1.0, valence=-1.0, fatigue=1.0, has_body=True)
    irrev = {"exposure": 0.0, "reversible": 0.0}      # 不可逆、零暴露（开箱/卖出）
    rev = {"exposure": 0.0, "reversible": 1.0}        # 完全可撤回
    check("浮点 reversible=0.0 的不可逆动作被罚（不再依赖 bool 身份比较）",
          g.score_adjust(1.0, irrev) < 0.9, g.score_adjust(1.0, irrev))
    check("浮点 reversible=1.0 的可撤回动作不被罚",
          g.score_adjust(1.0, rev) == 1.0, g.score_adjust(1.0, rev))
    check("bool 与浮点等价（False≡0.0 / True≡1.0）",
          g.score_adjust(1.0, {"exposure": 0.0, "reversible": False})
          == g.score_adjust(1.0, irrev)
          and g.score_adjust(1.0, {"exposure": 0.0, "reversible": True})
          == g.score_adjust(1.0, rev))


def test_brain_gain_risk_aversion_negative_control() -> None:
    affs = [
        {"id": "risky", "kind": "act", "gain": 0.85, "exposure": 0.90, "reversible": False},
        {"id": "safe", "kind": "act", "gain": 0.72, "exposure": 0.0, "reversible": True},
    ]

    def _safe_rate(gain_mode: str, n_trials: int = 30) -> float:
        safe_cnt = 0
        for i in range(n_trials):
            kk = MiniKernel(":memory:")
            try:
                kk.kv_set("mind.explore", "seeded")
                if gain_mode == "neutral":
                    g = interoception.BrainGain.neutral()
                elif gain_mode == "stressed_direct":
                    g = interoception.BrainGain(
                        da=0.30, ne=0.20, sht=0.50, cort=0.75,
                        fatigue=0.78, valence=-0.80, arousal=0.40,
                        energy=0.30, has_body=True, has_affect=True, has_mod=True,
                    )
                else:
                    kk.kv_set("body.state", json.dumps({"S": 0.78, "at": now()}))
                    kk._mood_update(dv=-0.80, reason="test_loss")
                    kk.mod_release("CORT", 0.75, reason="test_stress")
                    g = None
                out = mind_loop.decide(
                    kk, "riskworld",
                    observations=[{"kinds": ["obs:risk"]}],
                    affordances=[dict(x) for x in affs],
                    state_sig=f"sig{i}", rng_key=f"trial|{i}", gain=g,
                )
                if out.get("act") == "safe":
                    safe_cnt += 1
            finally:
                kk.close()
        return safe_cnt / float(n_trials)

    r_neutral = _safe_rate("neutral")
    r_stressed = _safe_rate("stressed_direct")
    r_live_state = _safe_rate("live_state")
    check("阴性对照：应激/负情绪价/疲劳显著提高安全选项比率（可复现 Δ≥0.50）",
          r_stressed - r_neutral >= 0.50 and r_live_state - r_neutral >= 0.50,
          {"neutral": r_neutral, "stressed_direct": r_stressed, "live_state": r_live_state})


def test_brain_gain_arbitration_margin() -> None:
    k = MiniKernel(":memory:")
    try:
        # 构造先验 bandit 校准 0.60、挑战者 w 校准 0.68（领先 0.08 < 默认 margin 0.10）
        for src, aid, n_ok, n_tot in (("bandit", "b1", 12, 20), ("w", "w1", 17, 25)):
            for step in range(1, n_tot + 1):
                decision.record(
                    k, world="arb", step=step, state_sig="s",
                    chosen=aid, source=src, value=0.65,
                    settle_reward=(1.0 if step <= n_ok else -1.0),
                )
        tr = decision.trust(k)
        props = [
            action_circuit.Proposal("bandit", "b1", 0.65),
            action_circuit.Proposal("w", "w1", 0.65),
        ]
        g_neu = interoception.BrainGain.neutral()
        g_high_ne = interoception.BrainGain(ne=0.85, has_mod=True)
        g_high_cort = interoception.BrainGain(cort=0.85, has_mod=True)

        w_neu = action_circuit.arbitrate(props, "plan", trust=tr, gain=g_neu)
        w_ne = action_circuit.arbitrate(props, "plan", trust=tr, gain=g_high_ne)
        check("高 NE 降低仲裁切臂门槛（领先 0.08 时挑战者翻盘，中性维持先验）",
              w_neu is not None and w_neu.source == "bandit"
              and w_ne is not None and w_ne.source == "w",
              (w_neu, w_ne))

        # 再测领先 ≈0.143（14/20=0.6429 vs 10/20=0.5000）：中性切臂给 w，高 CORT 保守留先验
        k2 = MiniKernel(":memory:")
        try:
            for src, aid, n_ok, n_tot in (("bandit", "b1", 10, 20), ("w", "w1", 14, 20)):
                for step in range(1, n_tot + 1):
                    decision.record(
                        k2, world="arb", step=step, state_sig="s",
                        chosen=aid, source=src, value=0.65,
                        settle_reward=(1.0 if step <= n_ok else -1.0),
                    )
            tr2 = decision.trust(k2)
            w2_neu = action_circuit.arbitrate(props, "plan", trust=tr2, gain=g_neu)
            w2_cort = action_circuit.arbitrate(props, "plan", trust=tr2, gain=g_high_cort)
            check("高 CORT 抬高仲裁门槛抑制切臂（领先 0.143 时中性切臂、高 CORT 保守留先验）",
                  w2_neu is not None and w2_neu.source == "w"
                  and w2_cort is not None and w2_cort.source == "bandit",
                  (w2_neu, w2_cort))
        finally:
            k2.close()
    finally:
        k.close()


def test_mind_loop_uses_onnx_predictor() -> None:
    """mind_loop.precompute_organ_values 必须走 OnnxPredictor.infer_encoded 并写入统计账本。"""
    k = MiniKernel(":memory:")
    calls: list[dict] = []

    class _FakeRt:
        path = predictor.MODEL_PATH

        def available(self):
            return True

        def prepare(self):
            return None

        def done_shift(self):
            return 0.0

        def infer(self, enc):
            calls.append({"action": enc.get("world")})
            return {
                "entities": [],
                "agent": None,
                "reward": 0.42,
                "done": 0.10,
                "confidence": 0.88,
                "next": np.zeros((1, fast_weight.ZDIM), dtype=np.float32),
            }, 1.2

    class _SpyPredictor(predictor.OnnxPredictor):
        def __init__(self):
            super().__init__()
            self.rt = _FakeRt()

    orig_cls = predictor.OnnxPredictor
    orig_n = int(predictor.status()["stats"]["n"])
    predictor.OnnxPredictor = _SpyPredictor
    from mk import latent_readout as _lr
    seen_readout: list[int] = []
    _orig_apply = _lr.apply_to_prediction
    _lr.apply_to_prediction = lambda *a, **kw: (seen_readout.append(1),
                                                _orig_apply(*a, **kw))[1]
    try:
        st = {
            "map": {"player": (3, 3), "portal": (5, 5), "monster": (2, 4),
                    "golds": [(4, 3)], "walls": [(2, 3), (3, 2)]},
            "mhp": 30,
        }
        affs = [{"id": "move:e", "kind": "move", "gain": 0.6}]
        _sval, wval, _oval = mind_loop.precompute_organ_values(k, "dungeon", st, affs)
    finally:
        predictor.OnnxPredictor = orig_cls
        _lr.apply_to_prediction = _orig_apply
        k.close()

    after_n = int(predictor.status()["stats"]["n"])
    check("precompute_organ_values 走 OnnxPredictor.infer_encoded 且计数 +1",
          len(calls) == 1 and wval.get("move:e") == 0.42 and after_n == orig_n + 1,
          {"calls": calls, "wval": wval, "before_n": orig_n, "after_n": after_n})
    check("候选预演不写读侧检索库（readout=False）",
          not seen_readout, {"apply_to_prediction_calls": len(seen_readout)})


def test_fast_weight_snapshot_roundtrip_and_isolation() -> None:
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "fw.db")
        k1 = MiniKernel(db_path)
        try:
            fw1 = fast_weight.of(k1)
            for _ in range(4):
                zp = rng.standard_normal((8, fast_weight.ZDIM)).astype(np.float32)
                fw1.update(zp, zp + 0.3 * rng.standard_normal((8, fast_weight.ZDIM)).astype(np.float32))
            saved = fast_weight.save_snapshot(k1, world="dungeon")
            probe_z = rng.standard_normal((2, fast_weight.ZDIM)).astype(np.float32)
            out1 = fw1.apply(probe_z)
            n1 = fw1.n
        finally:
            k1.close()

        # 同世界新进程（新 MiniKernel）应恢复快照与在线修正效应
        k2 = MiniKernel(db_path)
        try:
            fw2 = fast_weight.load_snapshot(k2, world="dungeon")
            check("fast_weight 派生快照可跨 MiniKernel 实例恢复（n 与 apply 保持一致）",
                  saved and fw2 is not None and fw2.n == n1
                  and fw2.stats()["warm"] is True
                  and np.allclose(fw2.apply(probe_z), out1, atol=5e-3),
                  {"saved": saved, "n1": n1, "n2": (fw2.n if fw2 else None)})
        finally:
            k2.close()

        # 切换到另一个世界 → 必须自动作废并清零，防止跨世界污染
        k3 = MiniKernel(db_path)
        try:
            fw_other = fast_weight.load_snapshot(k3, world="gomoku")
            check("跨世界加载自动清空 fast_weight 快照防污染",
                  fw_other is None and fast_weight.of(k3).n == 0
                  and (k3.kv_get(fast_weight.SNAPSHOT_KEY) or "") == "",
                  {"fw_other": fw_other, "kv": k3.kv_get(fast_weight.SNAPSHOT_KEY)})

            # 超 TTL → 自动清零
            fw_tmp = fast_weight.of(k3)
            fw_tmp.update(np.ones((2, fast_weight.ZDIM), np.float32),
                          np.zeros((2, fast_weight.ZDIM), np.float32))
            fast_weight.save_snapshot(k3, world="dungeon")
            raw = json.loads(k3.kv_get(fast_weight.SNAPSHOT_KEY))
            raw["at"] = time.time() - (fast_weight.SNAPSHOT_TTL_S + 60)
            k3.kv_set(fast_weight.SNAPSHOT_KEY, json.dumps(raw))
            fw_expired = fast_weight.load_snapshot(k3, world="dungeon")
            check("超过 TTL 的 fast_weight 快照自动失效清零",
                  fw_expired is None and fast_weight.of(k3).n == 0
                  and (k3.kv_get(fast_weight.SNAPSHOT_KEY) or "") == "",
                  fw_expired)
        finally:
            k3.close()


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"\n─── {name} ───")
            fn()
    print(f"\nv319 Phase F2: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
