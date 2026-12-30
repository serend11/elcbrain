"""v322：Phase F3' 破 L0.5/L3 死锁 + 原型路由 + 分层信任 + 情绪轴 + 因果破局（2026-12-12）。

钉住：
  1. 外置纯 NumPy 双时标价值头 ValueHead：冷启动零漂移；真实步更新后在
     predictor._apply_readouts(..., readout=False) 中立刻拉开好/坏候选 reward，
     且 ReadoutBank 保持空（零检索库污染）；支持跨 MiniKernel 快照与慢权重蒸馏；
  2. 世界无关潜空间原型路由：deep_consolidate._fit_prototypes 不依赖 world 名，
     latent_readout.deep_readout 对未见世界软路由返回对应簇读出矩阵；
  3. 理念 #2 守卫：mind_loop.py 零 "gomoku" 硬编码，worlds/gomoku.o_features 独立可用；
  4. 分层 decision.trust(k, world=...)：不同世界可靠性互不污染，小样本支持层次收缩；
  5. Lerner & Keltner 情绪轴：同负 valence 下 anger 偏冒险、fear 偏避险（不再倒挂）；
  6. 极简因果破局器：常规局面零预算开销；高不可逆风险/僵局按 cause_journal 拦截坏动作，
     预算不足时安全止步不透支；
  7. WorkspaceFrame 真控制流：voice.reply 复用帧内 somatic 并标出 has_error。

运行：python3 tests/test_v322_phase_f3_prime.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))

from mk.kernel import MiniKernel                              # noqa: E402
from mk import (                                              # noqa: E402
    action_circuit, budget, cause_journal, decision,
    deep_consolidate, fast_weight, interoception,
    latent_readout, mind_loop, param_consolidate,
    predictor, voice,
)
from mk.worlds import gomoku                                  # noqa: E402
# 四 ONNX 已进 models/（2026-12-16）：本套件测 v3/64d 旧链路（位置头台账 / 快权重快照 /
# 价值头 / 旧 S 头批前向），显式把 v4 bundle 目录指到不存在处，保持原口径（不是削弱断言）。
from mk import trace_runtime as _tr                          # noqa: E402
_tr.V4_DIR = ROOT / 'tests' / 'fixtures' / '__legacy_no_v4__'


PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" :: {detail}" if detail else ""))


def test_value_head_unblocks_l05_l3_without_bank_pollution() -> None:
    k = MiniKernel(":memory:")
    try:
        vh = fast_weight.value_head_of(k)
        z_good = np.zeros(fast_weight.ZDIM, dtype=np.float32)
        z_good[0] = 1.0
        z_bad = np.zeros(fast_weight.ZDIM, dtype=np.float32)
        z_bad[1] = 1.0

        # 冷启动：predict 返回 None，不改变冻结 ONNX 原始 reward
        check("ValueHead 冷启动返回 None（零漂移）",
              vh.predict(z_good) is None)

        # 模拟 12 步真实结算：z_good 得 +1.0，z_bad 得 -1.0
        for _ in range(12):
            vh.update(z_good, 1.0)
            vh.update(z_bad, -1.0)

        p = predictor.OnnxPredictor()
        dummy_ents = np.zeros((12, 6), dtype=np.float32)
        dec_g = {"entities": dummy_ents, "agent": (1, 1), "reward": 0.0,
                 "next": z_good, "world": "unseen"}
        dec_b = {"entities": dummy_ents, "agent": (1, 1), "reward": 0.0,
                 "next": z_bad, "world": "unseen"}
        _, _, _, _, r_good, _, _ = p._apply_readouts(
            k, dec_g, None, 0.1, (1, 1), readout=False)
        _, _, _, _, r_bad, _, _ = p._apply_readouts(
            k, dec_b, None, 0.1, (1, 1), readout=False)
        bank = latent_readout.bank_of(k)
        check("B1/L0.5 修复：readout=False 下 ValueHead 拉开好/坏候选 reward 且不污染 ReadoutBank",
              r_good > 0.25 and r_bad < -0.25 and (r_good - r_bad) > 0.5
              and bank.count == 0,
              (round(r_good, 4), round(r_bad, 4), bank.count))

        # 慢权重蒸馏 + 跨 MiniKernel 快照往返
        vh.consolidate_to_slow(alpha=0.5)
        check("ValueHead 夜班蒸馏后 w_slow 非零",
              float(np.linalg.norm(vh.w_slow)) > 0.05, vh.stats())
        assert fast_weight.save_snapshot(k, world="dungeon")
        snap = k.kv_get(fast_weight.SNAPSHOT_KEY)

        k2 = MiniKernel(":memory:")
        try:
            k2.kv_set(fast_weight.SNAPSHOT_KEY, snap)
            fast_weight.load_snapshot(k2, world="dungeon")
            vh2 = fast_weight.value_head_of(k2)
            check("ValueHead 随 fast_weight.snapshot 跨 MiniKernel 恢复",
                  vh2.n == vh.n and vh2.predict(z_good) > vh2.predict(z_bad),
                  (vh2.n, round(vh2.predict(z_good), 4), round(vh2.predict(z_bad), 4)))
        finally:
            k2.close()
    finally:
        k.close()


def test_world_blind_prototype_routing() -> None:
    rng = np.random.default_rng(42)
    # 构造两个明显分离的潜空间动力学簇（不带任何 world 名称）
    c1 = np.zeros(fast_weight.ZDIM, dtype=np.float32); c1[0] = 1.0
    c2 = np.zeros(fast_weight.ZDIM, dtype=np.float32); c2[1] = 1.0
    P1 = c1[None, :] + 0.05 * rng.standard_normal((40, fast_weight.ZDIM)).astype(np.float32)
    T1 = P1 * 1.2
    P2 = c2[None, :] + 0.05 * rng.standard_normal((40, fast_weight.ZDIM)).astype(np.float32)
    T2 = P2 * 0.8
    ZP = np.concatenate([P1, P2], axis=0)
    ZT = np.concatenate([T1, T2], axis=0)

    protos = deep_consolidate._fit_prototypes(ZP, ZT, max_k=4, min_cluster=20)
    check("潜空间原型聚类产出多簇结构（零 world 名依赖）",
          isinstance(protos, dict) and protos.get("k", 0) >= 2,
          None if not protos else protos.get("k"))

    k = MiniKernel(":memory:")
    try:
        param_consolidate._ensure(k)
        param_consolidate._record(
            k, deep_consolidate.NAME, 1,
            {"W": {}, "prototypes": protos},
            ["r1"], "sha_proto", {"n": 80}, None, False,
        )
        W_unseen, ver = latent_readout.deep_readout(
            k, world="brand_new_unseen_world", z=c1)
        check("未见世界通过潜空间原型软路由获得有效读出矩阵（L2 零样本）",
              W_unseen is not None and ver == 1
              and W_unseen.shape == (fast_weight.ZDIM, fast_weight.ZDIM)
              and float((c1 + c1 @ W_unseen)[0]) > 1.05,
              (ver, None if W_unseen is None else round(float((c1 + c1 @ W_unseen)[0]), 4)))
    finally:
        k.close()


def test_mind_loop_no_gomoku_hardcode() -> None:
    src = (ROOT / "core" / "mk" / "mind_loop.py").read_text(encoding="utf-8")
    code_lines = [ln for ln in src.splitlines()
                  if not ln.strip().startswith("#")]
    check("理念 #2：mind_loop.py 非注释代码零 'gomoku' 硬编码",
          all('"gomoku"' not in ln and "'gomoku'" not in ln for ln in code_lines))
    board = [[0] * 15 for _ in range(15)]
    board[7][7] = 1
    feat = gomoku.o_features(
        {"board": board, "turn": 2, "last": {"r": 7, "c": 7}},
        [{"id": "place:7:8"}, {"id": "wait"}],
    )
    check("worlds/gomoku.o_features 独立输出 (3,15,15) 特征与落点映射",
          isinstance(feat, dict) and feat["x"].shape == (3, 15, 15)
          and feat["aid_index"] == {"place:7:8": 7 * 15 + 8},
          None if not feat else (feat["x"].shape, feat["aid_index"]))


def test_stratified_world_decision_trust() -> None:
    k = MiniKernel(":memory:")
    try:
        for i in range(25):
            decision.record(k, world="gomoku", step=i, chosen="a",
                            source="bandit", value=0.7, settle_reward=1.0)
            decision.record(k, world="trading", step=i, chosen="b",
                            source="bandit", value=0.7, settle_reward=-1.0)
        tr_g = decision.trust(k, world="gomoku")
        tr_t = decision.trust(k, world="trading")
        rel_g = decision.reliability(tr_g, "bandit", 0.7)
        rel_t = decision.reliability(tr_t, "bandit", 0.7)
        check("分层 decision.trust(world=...) 隔离五子棋与交易校准（防跨世界污染）",
              rel_g is not None and rel_t is not None
              and rel_g > 0.75 and rel_t < 0.25,
              (rel_g, rel_t))
        # 第三个世界只有 10 样本（5..19）→ 层次收缩介于本世界与全局之间
        for i in range(10):
            decision.record(k, world="farm", step=i, chosen="c",
                            source="bandit", value=0.7, settle_reward=1.0)
        tr_f = decision.trust(k, world="farm")
        rel_f = decision.reliability(tr_f, "bandit", 0.7)
        check("小样本世界（n=10）触发层次收缩（非 None 且受全局先验调节）",
              rel_f is not None and 0.55 < rel_f < 0.80, rel_f)
    finally:
        k.close()


def test_emotion_weights_anger_vs_fear() -> None:
    risky = {"id": "attack", "exposure": 0.9, "reversible": 0.1, "urgency": 0.8}
    safe = {"id": "wait", "exposure": 0.0, "reversible": 1.0, "urgency": 0.1}
    g_anger = interoception.BrainGain(
        valence=-0.6, arousal=0.7, active=True, emo_label="anger",
        emo_weights=(("exposure", 0.8), ("reversible", -0.4), ("urgency", 0.6)),
    )
    g_fear = interoception.BrainGain(
        valence=-0.6, arousal=0.7, active=True, emo_label="fear",
        emo_weights=(("exposure", -0.8), ("reversible", 0.9)),
    )
    sa_risky = g_anger.score_adjust(0.70, risky)
    sa_safe = g_anger.score_adjust(0.70, safe)
    sf_risky = g_fear.score_adjust(0.70, risky)
    sf_safe = g_fear.score_adjust(0.70, safe)
    check("Lerner & Keltner 情绪轴：同负 valence 下 anger 偏进取、fear 偏避险",
          sa_risky > sf_risky + 0.15 and sf_safe > sf_risky and sa_risky > sa_safe,
          {"anger": (sa_risky, sa_safe), "fear": (sf_risky, sf_safe)})


def test_minimalist_causal_tiebreaker() -> None:
    k = MiniKernel(":memory:")
    try:
        cause_journal._ensure(k)
        # 种下高置信因果边：risky 动作 85% 失败，safe 动作 85% 成功
        k.db.execute(
            "INSERT OR REPLACE INTO journal_cause"
            "(id,src,world,stage,action,outcome,n,hits,p,base_p,lift,conf,"
            "mean_r,first_at,last_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("c1", "experience", "dungeon", 1, "rush", "loss", 20, 17,
             0.85, 0.3, 2.8, 0.62, -0.8, "t", "t", "t"),
        )
        k.db.execute(
            "INSERT OR REPLACE INTO journal_cause"
            "(id,src,world,stage,action,outcome,n,hits,p,base_p,lift,conf,"
            "mean_r,first_at,last_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("c2", "experience", "dungeon", 1, "detour", "win", 20, 17,
             0.85, 0.5, 1.7, 0.62, 0.8, "t", "t", "t"),
        )
        p_rush = action_circuit.Proposal("plan", "rush", 0.9, "plan")
        p_safe = action_circuit.Proposal("bandit", "detour", 0.6, "bandit")

        # ① 常规低风险 + 无僵局：零开销直通
        aff_low = {"rush": {"id": "rush", "exposure": 0.1, "reversible": 1.0},
                   "detour": {"id": "detour", "exposure": 0.0, "reversible": 1.0}}
        w0, info0 = mind_loop._causal_tiebreak(
            k, "dungeon", 1, [p_rush, p_safe], {}, 0.10, aff_low, p_rush)
        check("常规低风险局面零因果思考开销（System 1 直通）",
              w0.aid == "rush" and info0 is None
              and budget.budget(k)["spent"] == 0.0,
              (w0.aid, info0, budget.budget(k)["spent"]))

        # ② 高不可逆风险 → 触发因果破局，拦截 rush 转向 detour 并扣预算
        aff_hi = {"rush": {"id": "rush", "exposure": 0.85, "reversible": 0.1},
                  "detour": {"id": "detour", "exposure": 0.1, "reversible": 1.0}}
        w1, info1 = mind_loop._causal_tiebreak(
            k, "dungeon", 1, [p_rush, p_safe], {}, 0.10, aff_hi, p_rush)
        check("高不可逆风险触发因果破局：拦截高失败动作并转向安全替代",
              w1.aid == "detour" and isinstance(info1, dict)
              and info1.get("vetoed") is True
              and budget.budget(k)["spent"] == budget.STEP_COST,
              (w1.aid, info1, budget.budget(k)["spent"]))
    finally:
        k.close()

    # ③ 预算不足时安全止步不透支
    k2 = MiniKernel(":memory:")
    try:
        k2.kv_set("budget.cap", "0.1")
        w2, info2 = mind_loop._causal_tiebreak(
            k2, "dungeon", 1, [p_rush, p_safe], {}, 0.10, aff_hi, p_rush)
        check("因果破局预算不足安全止步（不透支、不报错）",
              w2.aid == "rush" and isinstance(info2, dict)
              and info2.get("stopped") == "预算不足"
              and budget.budget(k2)["spent"] == 0.0,
              (w2.aid, info2))
    finally:
        k2.close()


def test_workspace_frame_drives_voice_reply() -> None:
    k = MiniKernel(":memory:")
    try:
        frame = {
            "focus": "error",
            "has_error": True,
            "items": [{"source": "error", "salience": 1.0}],
            "somatic": {"fatigue": 0.82, "valence": -0.3, "arousal": 0.4,
                        "want": 0.2, "cort": 0.5, "energy": 0.35},
        }
        r = voice.reply(k, "你好", workspace_frame=frame)
        check("voice.reply 真正消费 WorkspaceFrame（复用 somatic + 传递 has_error）",
              r.get("workspace_focus") == "error"
              and r.get("workspace_has_error") is True
              and isinstance(r.get("somatic"), dict),
              {k_: r.get(k_) for k_ in ("workspace_focus", "workspace_has_error", "somatic")})
    finally:
        k.close()


def main() -> None:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"\n─── {name} ───")
            fn()
    print("\n" + "=" * 56)
    print(f"v322 Phase F3': {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
