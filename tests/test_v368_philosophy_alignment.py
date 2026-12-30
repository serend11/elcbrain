#!/usr/bin/env python3
"""v368 · 理念对齐收口验收（真实有限性 / 去情绪词表 / 三内核碰撞 / 外生情景 / 生态位 / 纯脑核 / Sally-Anne）。

钉住 2026-12-18 六项运行时对齐改动：
  1. 真实有限性：`mind_loop._real_energy_fatigue` 随 `body.state(k)` 真实变化，主链 `compute_T`
     无 `energy=0.5` 硬编码，`decide()` 实测单拍耗时写入 `_v4_last_cost_ms`；
  2. `emotion.py` 去中文情绪词表：8 张词表属性物理清零，情绪中文句不再触发伪标签，纯数值输入
     仍完整涌现全部基础情绪与差异化行为倾向；
  3. 三内核真碰撞：`e_t_slot` / `blindspot_alert` 写入 Ring 0 `FocusCanvas.pin()`，`S_t` 驱动
     `SlotBridge` 建原型与双峰软分裂，`_empowerment_gains` 经 `_homeo_arbitrate` 破平，
     `life.attention` 去 `0.35/0.15` 常量改走真实学习进步率 LP；
  4. 外生 Modern Hopfield 情景账本（v4.2 §十 实验 7）：常规抵消拍零刻录、10 条情景 1-线索
     补全 ≥85%、显著度排序与情绪峰值相关 ≥0.80、PTSD 反向门控、卡片只读不可篡改、
     `provenance="internal_sim" + flag="episodic"` 零 `self_exp` 污染、阻尼回响 `γ≤0.15`；
  5. 生态位外部人工物槽（`artifact_write/read/clear` 拼入 `X_t`）+ `c_a[48:50]` 宏步长
     保留位（`delta_t=1` 逐位全零）+ 纯脑核模式隔离 BGE 与 `voice.reply` 模板；
  6. `bench/dev_bench/sally_anne_teach.py`：Sally-Anne 假信念 50/50（零阶≤5% vs 一阶≥99%）
     与双向 `TEACH/ALIGN` 三臂对齐反馈（`v4_tokens` 零 NaN + `.npz` 导出）。

运行：python3 tests/test_v368_philosophy_alignment.py
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core"), str(ROOT / "bench")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import body as BD                                # noqa: E402
from mk import embed as EMB                              # noqa: E402
from mk import emotion as EMO                            # noqa: E402
from mk import episodic_hopfield as EH                   # noqa: E402
from mk import life as LIFE                              # noqa: E402
from mk import mind_loop as ML                           # noqa: E402
from mk import slot_bridge as SB                         # noqa: E402
from mk import trace_adapter as TA                       # noqa: E402
from mk import v4_tokens as TK                           # noqa: E402
from mk import voice as VC                               # noqa: E402
from mk import util as UTIL                              # noqa: E402
from mk import workspace as WS                           # noqa: E402
from mk.kernel import MiniKernel                         # noqa: E402
from mk.worlds import dungeon as D                       # noqa: E402
from dev_bench import sally_anne_teach as SAT            # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def _set_body_fatigue(k, s_val: float) -> None:
    k.kv_set("body.state", json.dumps({"S": float(s_val), "at": UTIL.now()}))


def _set_mood(k, *, valence: float = 0.05, arousal: float = 0.0, want: float = 0.0) -> None:
    k.kv_set("affect.state", json.dumps({
        "valence": float(valence), "arousal": float(arousal),
        "want": float(want), "at": UTIL.now(),
    }))


def test_real_scarcity_and_life_lp() -> None:
    print("\n─── 1. 真实有限性 & life.attention 真实 LP ───")
    src = (ROOT / "core" / "mk" / "mind_loop.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    hard_05 = [
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for kw in node.keywords
        if kw.arg == "energy" and isinstance(kw.value, ast.Constant)
        and kw.value.value == 0.5
    ]
    check("mind_loop.py 无 compute_T/write_b4(..., energy=0.5) 硬编码调用",
          not hard_05, hard_05)

    k = MiniKernel(":memory:")
    try:
        # 清醒态 vs 疲惫态，真实能量单调下降、疲劳上升
        _set_body_fatigue(k, 0.18)
        e_fresh, f_fresh = ML._real_energy_fatigue(k)
        _set_body_fatigue(k, 0.90)
        e_tired, f_tired = ML._real_energy_fatigue(k)
        check("_real_energy_fatigue 随 body.state(k) 睡压严格单调",
              e_fresh > e_tired and f_tired > f_fresh,
              f"fresh=({e_fresh},{f_fresh}) tired=({e_tired},{f_tired})")

        # decide() 实测单拍计算耗时并落 _v4_last_cost_ms
        if not D._load(k):
            D._save(k, D._new_state(k))
        affs = D.affordances(k)
        ML.decide(k, "dungeon", observations=[],
                  affordances=affs, state=D._load(k))
        cost_ms = float(getattr(k, "_v4_last_cost_ms", 0.0) or 0.0)
        check("decide() 实测记录 _v4_last_cost_ms > 0", cost_ms > 0.0, f"{cost_ms}ms")

        # life.py 不再硬编码 0.35 / 0.15 常量
        life_src = (ROOT / "core" / "mk" / "life.py").read_text(encoding="utf-8")
        check("life.py 无 0.35 if recreation else 0.15 硬编码",
              "0.35 if" not in life_src)
        att_lo = LIFE.attention(k)
        c_lo = [float(r["why"]["curiosity"]) for r in att_lo]
        _set_mood(k, want=0.60)
        att_hi = LIFE.attention(k)
        c_hi = [float(r["why"]["curiosity"]) for r in att_hi]
        check("life.attention 产出数值 curiosity 且随真实 want/LP 响应",
              bool(att_lo) and all(0.05 <= x <= 0.60 for x in c_lo)
              and max(c_hi) > max(c_lo),
              f"lo={c_lo[:2]} hi={c_hi[:2]}")
    finally:
        k.close()


def test_emotion_zero_lexicon() -> None:
    print("\n─── 2. emotion.py 去中文情绪词表 ───")
    removed = ("_AGENCY_SELF", "_AGENCY_OTHER", "_CTRL_LOW", "_CTRL_HIGH",
               "_CERT_HIGH", "_CERT_LOW", "_NOVEL", "_RELIEF")
    still = [a for a in removed if hasattr(EMO, a)]
    check("8 张旧中文情绪词表属性已物理清零", not still, still)

    k = MiniKernel(":memory:")
    try:
        # 强情绪中文文本（无数值扰动）→ 必须保持 neutral（零关键词偷渡）
        _set_mood(k, valence=0.0, arousal=0.0, want=0.0)
        txt_poison = "谢谢你！气死我了都是你的错，我太自责没办法，终于搞定了，打算明天赢！"
        d_txt = EMO.dims(k, text=txt_poison, cat="neutral")
        lab_txt = EMO.label_from(d_txt, text=txt_poison)
        check("纯中文情绪词输入不再触发伪情绪标签",
              lab_txt == "neutral" and d_txt["agency"] == 0.5 and d_txt["control"] == 0.5,
              (lab_txt, d_txt))

        # 纯数值输入：高掌控+他责+负效价 → anger；低掌控+负效价 → fear；relief cat → relief
        _set_mood(k, valence=-0.65, arousal=0.70, want=0.0)
        lab_ang = EMO.label_from(EMO.dims(k, cat="loss", agency=0.1, control=0.85, certainty=0.8))
        lab_fear = EMO.label_from(EMO.dims(k, cat="threat", agency=0.5, control=0.10, certainty=0.20))
        _set_mood(k, valence=0.55, arousal=0.25, want=0.0)
        lab_rel = EMO.label_from(EMO.dims(k, cat="relief"))
        check("纯数值状态正确涌现 anger / fear / relief",
              lab_ang == "anger" and lab_fear == "fear" and lab_rel == "relief",
              (lab_ang, lab_fear, lab_rel))
    finally:
        k.close()


def test_three_kernel_collision() -> None:
    print("\n─── 3. 三内核真碰撞（PINNED / 槽桥分裂 / Sylvester 赋权破平）───")
    k = MiniKernel(":memory:")
    try:
        rng = np.random.default_rng(7)
        z0 = rng.standard_normal(128).astype(np.float32)
        sig = np.full(128, 0.25, dtype=np.float32)
        board = SimpleNamespace(tick=20, theta_cancel=0.50)

        # 3a) e_t_slot 高惊奇 → Ring 0 PINNED
        S_a = np.zeros((16, 64), dtype=np.float32)
        S_a[0, :8] = 3.0
        views = {"W": {"z": z0, "sigma_hat": sig, "S": S_a,
                       "e_t_slot": 0.85, "theta_slot": 0.30, "z_next_hat": z0},
                 "rt": np.array([0.1], dtype=np.float32),
                 "affordances": [{"latency": 0.1}]}
        info1 = ML._v4_gate_after_observe(
            k, "dungeon", board, views, prev_pred_z=z0,
            enc={"c_a": np.zeros(64, dtype=np.float32)}, prev_sigma=sig)
        cv = WS.canvas_of(k)
        p1 = cv.pinned()
        check("ΔS 槽惊奇写入 Ring 0 FocusCanvas.pin()",
              info1 is not None and info1.get("pinned") == "slot_surprise"
              and p1 is not None and p1.label == "slot_surprise",
              info1.get("pinned") if info1 else None)
        check("S_t 写入 SlotBridge 原型码本并返回 B2 proto_ids",
              bool(info1 and info1.get("b2_proto_ids")),
              info1.get("b2_proto_ids") if info1 else None)

        # 3b) 盲区触发器（低 e_t + 高痛感）→ blindspot PINNED
        cv.resolve_pinned("PROBE", evidence={"verified": True})
        WS.save_canvas(k, cv)
        _set_body_fatigue(k, 0.96)
        k._v4_last_cost_ms = 50.0  # 触发高 tau_cost 痛感
        views_blind = {"W": {"z": z0, "sigma_hat": sig, "S": S_a,
                             "e_t_slot": 0.05, "theta_slot": 0.35, "z_next_hat": z0},
                       "rt": np.array([0.05], dtype=np.float32),
                       "affordances": [{"latency": 0.9}]}
        info_b = ML._v4_gate_after_observe(
            k, "dungeon", board, views_blind, prev_pred_z=z0,
            enc={"c_a": np.zeros(64, dtype=np.float32)}, prev_sigma=sig)
        cv2 = WS.canvas_of(k)
        p2 = cv2.pinned()
        check("低潜残差 + 高痛感 → blindspot 触发并置顶 PINNED",
              bool(info_b and info_b.get("blindspot") and info_b.get("pinned") == "blindspot"
                   and p2 is not None and p2.label == "blindspot"),
              info_b)

        # 3c) 双峰 S 槽流触发 SlotBridge 软分裂并落库 v4_prototype
        _set_body_fatigue(k, 0.18)
        k._v4_last_cost_ms = 2.0
        split_ev = None
        for i in range(14):
            S_bi = np.zeros((16, 64), dtype=np.float32)
            if i % 2 == 0:
                S_bi[0, 0:8] = 3.0 + rng.normal(0, 0.05, 8)
            else:
                S_bi[0, 8:16] = 3.0 + rng.normal(0, 0.05, 8)
            board.tick = 21 + i
            v_i = {"W": {"z": z0, "sigma_hat": sig, "S": S_bi,
                         "e_t_slot": 0.50, "theta_slot": 0.30, "z_next_hat": z0},
                   "rt": np.array([0.1], dtype=np.float32),
                   "affordances": [{"latency": 0.05}]}
            res_i = ML._v4_gate_after_observe(
                k, "dungeon", board, v_i, prev_pred_z=z0,
                enc={"c_a": np.zeros(64, dtype=np.float32)}, prev_sigma=sig)
            if res_i and res_i.get("slot_split"):
                split_ev = res_i["slot_split"]
                break
        book_reloaded = SB.load_book(k)
        check("16 槽双峰簇触发 SlotBridge 软分裂并持久化",
              split_ev is not None and len(book_reloaded.active_ids("ent")) >= 2,
              (split_ev, book_reloaded.active_ids("ent")))

        # 3d) Sylvester 赋权边际增益经 _homeo_arbitrate 打破平手僵局
        z_base = np.zeros(128, dtype=np.float32)
        z_far = np.zeros(128, dtype=np.float32)
        z_far[:16] = 4.0
        s_lo = np.full(128, 0.1, dtype=np.float32)
        k._v4_cand_ends = {
            "a_dup1": (z_base, s_lo),
            "a_dup2": (z_base + 1e-4, s_lo),
            "a_emp": (z_far, s_lo),
        }
        props = [
            SimpleNamespace(aid="a_dup1", score=0.500, source="w"),
            SimpleNamespace(aid="a_dup2", score=0.500, source="w"),
            SimpleNamespace(aid="a_emp", score=0.495, source="w"),
        ]
        gains = ML._empowerment_gains(k, props)
        check("_empowerment_gains 将高可控发散动作排最高",
              gains.get("a_emp", 0.0) == 1.0
              and gains.get("a_emp", 0.0) > gains.get("a_dup1", 1.0),
              gains)
        _set_mood(k, want=0.60)
        affs3 = [{"id": a, "latency": 0.05, "exposure": 0.05, "reversible": 1.0}
                 for a in ("a_dup1", "a_dup2", "a_emp")]
        out_d = {}
        w_new = ML._homeo_arbitrate(k, "dungeon", props, affs3, props[0], out_d)
        check("_homeo_arbitrate 平手僵局按 Sylvester 赋权选中 a_emp",
              w_new is not None and w_new.aid == "a_emp",
              (getattr(w_new, "aid", None), out_d.get("homeo")))
    finally:
        k.close()


def test_episodic_hopfield_exp7() -> None:
    print("\n─── 4. 外生 Modern Hopfield 情景账本（v4.2 §十 实验 7）───")
    led = EH.EpisodicHopfield(max_cards=64, beta=8.0, decay=0.001)

    # 4a) 选择性刻录：常规抵消拍零写入
    c_calm = led.maybe_record(
        e_t_slot=0.10, theta_slot=0.40, b4_snap=(0.1, 0.1, 0.0),
        slots_u16=(1, 2), bsc_tokens=("room:0", "obj:0"), t_tick=1)
    check("常规抵消拍零刻录（不刷盘）", c_calm is None and len(led) == 0)

    # 4b) 实验 7：10 段情景，1-of-3 局部线索模式补全 ≥85%
    cards = []
    for i in range(10):
        peak = 0.10 + 0.09 * i  # 0.10 .. 0.91 单调递增的情绪波峰
        c = led.record(
            bsc_tokens=(f"room:{i}", f"other:{i}", f"evt:{i}"),
            slots_u16=(i + 1,),
            b4_snap=(peak, 0.2 * peak, 0.0),
            salience=0.2 + 2.0 * peak,
            t_tick=10 + i,
            payload={"idx": i, "peak": round(peak, 3)},
        )
        cards.append(c)
    hits = 0
    for i in range(10):
        res = led.recall(cue_tokens=(f"other:{i}",), now_tick=30, top_k=1)
        if res and res[0]["card"].payload.get("idx") == i:
            hits += 1
    acc = hits / 10.0
    check("实验 7a：10 段情景 1-线索模式补全准确率 ≥ 85%", acc >= 0.85, f"{acc:.2f}")

    # 4c) 实验 7b：相同线索下，召回显著度排序与情绪峰值正相关 ≥ 0.80
    led_sal = EH.EpisodicHopfield(max_cards=32, beta=6.0, decay=0.0)
    peaks = [0.10 + 0.09 * i for i in range(10)]
    for i, pk in enumerate(peaks):
        led_sal.record(
            bsc_tokens=("shared_scene", f"tag:{i}"),
            b4_snap=(pk, 0.0, 0.0),
            salience=0.2 + 2.2 * pk,
            t_tick=10,
            payload={"idx": i, "peak": pk},
        )
    ranked = led_sal.recall(cue_tokens=("shared_scene",), now_tick=10, top_k=10, min_sim=0.05)
    got_peaks = [r["card"].payload["peak"] for r in ranked]
    got_scores = [r["score"] for r in ranked]
    corr = float(np.corrcoef(got_peaks, got_scores)[0, 1]) if len(got_peaks) >= 5 else 0.0
    check("实验 7b：召回排序与情绪波峰相关 ≥ 0.80",
          len(ranked) == 10 and corr >= 0.80, f"r={corr:.4f}")

    # 4d) PTSD 反向门控：急性危机压制普通怀旧，放行高相关避险预警
    led_ptsd = EH.EpisodicHopfield(max_cards=32)
    led_ptsd.record(bsc_tokens=("door:red", "warm_tea"),
                    b4_snap=(0.05, 0.0, 0.3), salience=2.5, t_tick=5,
                    payload={"kind": "nostalgia"})
    led_ptsd.record(bsc_tokens=("door:trap", "spike_warn"),
                    b4_snap=(0.88, 0.70, 0.0), salience=2.0, t_tick=6,
                    payload={"kind": "warning"})
    r_nost_crisis = led_ptsd.recall(
        cue_tokens=("door:red", "warm_tea"), now_tick=20,
        b4_now=(0.85, 0.2, 0.0), tau_cost_dot=0.35, top_k=2)
    r_warn_crisis = led_ptsd.recall(
        cue_tokens=("door:trap", "spike_warn"), now_tick=20,
        b4_now=(0.85, 0.2, 0.0), tau_cost_dot=0.35, top_k=2)
    check("PTSD 反向门控：急性危机压制怀旧、放行高危预警",
          len(r_nost_crisis) == 0 and len(r_warn_crisis) == 1
          and r_warn_crisis[0]["card"].payload["kind"] == "warning"
          and r_warn_crisis[0]["acute_filtered"] is True,
          (len(r_nost_crisis), len(r_warn_crisis)))

    # 4e) 防再巩固污染（frozen 不可变）+ 血缘钢印 + 阻尼情绪回响 γ≤0.15
    c0 = cards[0]
    check("EpisodeCard frozen 只读不可篡改",
          raises(lambda: setattr(c0, "salience", 99.0), (FrozenInstanceError, AttributeError)))
    check("provenance='internal_sim' + flag='episodic'（零 self_exp 污染）",
          c0.provenance == "internal_sim" and c0.flag == "episodic")
    echo_clamped = EH.EpisodicHopfield.emotional_echo(
        cards[-1], b4_now=(0.0, 0.0, 0.0), gamma_echo=0.90)
    check("阻尼情绪回响 γ 硬钳制 ≤ 0.15",
          abs(echo_clamped[0] - 0.15 * cards[-1].b4_snap[0]) < 1e-4,
          echo_clamped)

    # 4f) 入 Focus Canvas + kv 持久化往返
    k = MiniKernel(":memory:")
    try:
        cv = WS.canvas_of(k)
        m = led.recall(cue_tokens=("other:9",), now_tick=30, top_k=1)[0]
        adm = EH.EpisodicHopfield.admit_and_echo(cv, m, b4_now=(0.1, 0.0, 0.0))
        check("唤起情景以 internal_sim+episodic 入常规焦点槽",
              adm["admitted"] and adm["provenance"] == "internal_sim"
              and adm["flag"] == "episodic", adm)
        EH.save_ledger(k, led)
        k._v4_episodic = None
        led2 = EH.load_ledger(k)
        check("情景账本 kv 持久化往返无损", len(led2) == len(led), (len(led2), len(led)))
    finally:
        k.close()


def test_niche_artifact_macro_dt_and_pure_core() -> None:
    print("\n─── 5. 生态位人工物槽 + 宏步长 c_a[48:50] + 纯脑核模式 ───")
    # 5a) c_a[48:64] 兼容与宏步长
    ca1 = TK.encode_action(prim="move", effect="move", selector="self", delta_t=1)
    ca8 = TK.encode_action(prim="move", effect="move", selector="self", delta_t=8)
    check("delta_t=1 时 c_a[48:64] 逐位全零（100% 兼容旧权重）",
          bool(np.all(ca1[48:] == 0.0)))
    check("delta_t=8 时写入 c_a[48]=log2(8)/4=0.75, c_a[49]=1.0",
          abs(float(ca8[48]) - 0.75) < 1e-6 and abs(float(ca8[49]) - 1.0) < 1e-6,
          (float(ca8[48]), float(ca8[49])))

    # 5b) 外部人工物槽写入 → trace_adapter.encode 注入 X_t
    k = MiniKernel(":memory:")
    try:
        if not D._load(k):
            D._save(k, D._new_state(k))
        st = D._load(k)
        TA.v4_reset_tokens("dungeon")
        enc0 = TA.encode(st, "up", world="dungeon")
        n0 = int(enc0["X"].shape[1])

        TA.artifact_write(k, "dungeon", 0, (0.6, -0.3, 1.0), pos=(2.0, 3.0))
        TA.artifact_write(k, "dungeon", 2, (0.2, 0.8, 0.0), pos=(4.0, 1.0))
        arts = TA.artifact_read(k, "dungeon")
        enc1 = TA.encode(st, "up", world="dungeon", artifacts=arts)
        n1 = int(enc1["X"].shape[1])
        keys1 = enc1.get("v4_keys") or []
        check("外部人工物槽无缝注入 X_t 且零 NaN",
              n1 == n0 + 2 and "artifact:0" in keys1 and "artifact:2" in keys1
              and bool(np.all(np.isfinite(enc1["X"]))),
              f"N: {n0}→{n1}")
        check("越界槽号或 NaN 人工物被拒绝",
              raises(lambda: TA.artifact_write(k, "dungeon", 4, (0.0, 0.0, 0.0)), ValueError)
              and raises(lambda: TA.artifact_write(k, "dungeon", 1, (float("nan"), 0.0, 0.0)), ValueError))
        TA.artifact_clear(k, "dungeon")
        check("artifact_clear 清空外部槽", TA.artifact_read(k, "dungeon") == [])

        # 5c) 纯脑核模式隔离 BGE 与 voice.reply 模板
        prev_env = os.environ.get(EMB.PURE_CORE_ENV)
        try:
            os.environ[EMB.PURE_CORE_ENV] = "1"
            check("MK_PURE_CORE=1 → pure_core_on=True 且 get_default 走 HashingEmbedder",
                  EMB.pure_core_on() and isinstance(EMB.get_default(), EMB.HashingEmbedder),
                  type(EMB.get_default()).__name__)
            with tempfile.TemporaryDirectory() as td:
                dbp = Path(td) / "pure.db"
                k_a = MiniKernel(dbp)
                k_a.kv_set("embed.backend", "bge")
                k_a.close()
                # 即便库写着 embed.backend=bge，纯脑核下也绝不加载 BGE
                k_b = MiniKernel(dbp)
                st_b = k_b.embed_status()
                check("纯脑核模式拦截 embed.backend=bge 强制走 HashingEmbedder",
                      isinstance(k_b._embed, EMB.HashingEmbedder)
                      and st_b["pure_core"] is True
                      and st_b["backend"] == "hashing(pure_core)",
                      st_b)
                k_b.close()
        finally:
            if prev_env is None:
                os.environ.pop(EMB.PURE_CORE_ENV, None)
            else:
                os.environ[EMB.PURE_CORE_ENV] = prev_env

        # kv 级纯脑核开关 → voice.reply 绕开中文关键词模板
        k.kv_set(EMB.PURE_CORE_KV, "1")
        r_pc = VC.reply(k, "我有点难过，你能帮我看看吗？")
        check("kv[brain.pure_core]=1 → voice.reply 走 pure_core_recall 绕开模板",
              r_pc.get("kind") == "pure_core_recall" and r_pc.get("pure_core") is True,
              r_pc.get("kind"))
        k.kv_set(EMB.PURE_CORE_KV, "0")
        check("关闭 pure_core 开关后恢复常规状态", not EMB.pure_core_on(k))
    finally:
        k.close()


def test_sally_anne_and_teach_align() -> None:
    print("\n─── 6. Sally-Anne 潜空间错误信念 + 双向教学对齐 ───")
    sa = SAT.generate_sally_anne(120, seed=101)
    sa_rep = SAT.eval_sally_anne_baselines(sa)
    check("Sally-Anne 50/50 平衡，零阶假信念≤5%、一阶视角≥99%",
          sa_rep["ok"] and sa["sa_X"].shape == (120, 3, 6, TK.X_DIM)
          and bool(np.all(np.isfinite(sa["sa_X"]))),
          sa_rep)

    ta = SAT.generate_teach_align(90, seed=202)
    ta_rep = SAT.eval_teach_summary(ta)
    check("双向 TEACH/ALIGN 三臂反馈清晰且零 NaN",
          ta_rep["ok"] and bool(np.all(np.isfinite(ta["ta_X_pre"])))
          and bool(np.all(np.isfinite(ta["ta_X_post"]))),
          ta_rep)

    # CLI --out 导出 .npz 验证
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "sa_teach.npz"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench" / "dev_bench" / "sally_anne_teach.py"),
             "--n-sa", "60", "--n-teach", "45", "--out", str(out_p)],
            capture_output=True, text=True, check=False)
        ok_npz = proc.returncode == 0 and out_p.exists()
        keys_n = len(np.load(out_p).files) if ok_npz else 0
        check("CLI 导出压缩 .npz 供 TRAE Phase 4 消费",
              ok_npz and keys_n >= 18, f"rc={proc.returncode}, keys={keys_n}")


def main() -> int:
    test_real_scarcity_and_life_lp()
    test_emotion_zero_lexicon()
    test_three_kernel_collision()
    test_episodic_hopfield_exp7()
    test_niche_artifact_macro_dt_and_pure_core()
    test_sally_anne_and_teach_align()
    print(f"\n═══ v368 合计：{len(PASS)} passed, {len(FAIL)} failed ═══")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
