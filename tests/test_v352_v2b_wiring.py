#!/usr/bin/env python3
"""v352 · V2b' 补接线：P0-1 / P0-2 / P0-3 + P1（槽桥双通道/NARS 上限/容量）。

钉住：
  P0-1 OnnxPredictor 真正走 PredictorDispatcher；model_z_dim 与 resolve 同源；
       v4 激活 128d / 删除后回退 v3 64d；v4 坏 manifest 回退记 blackbox(journal)。
  P0-2 预测抵消门（读 B4 θ_cancel）→ B1 静默/脉冲；B3 9 原语最小执行器；
       动作出口 bind_action(OPEN) / 反馈 settle_action(只结算一次)。
  P0-3 workspace.gate 共用持久 Canvas；PINNED 在 journal 窗口过期后仍在，
       只能 PROBE(带实证) / SUSPEND 释放。
  P1   槽桥双通道（0x0001–0x7FFF / 0x8000–0xFFFF）、四信号 SUSPECT、scope_scar、
       不重复分裂；来源通道可靠度为空器官（初始中性 0.5，在线贝叶斯生长，
       不写死 self_exp=1.0 / user_claim≤0.25）；organ_proposal 安全上限 c0≤0.35；
       Focus 容量 clamp 3..5。

运行：python3 tests/test_v352_v2b_wiring.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))

from mk.kernel import MiniKernel                                     # noqa: E402
from mk import (fast_weight, kernel_focus as kf, kernel_pred as kp,  # noqa: E402
                latent_readout, predictor, slot_bridge as sb,
                trace_relational as trel, trace_runtime as tr,
                transition_record as trec, underwater as uw, workspace)

PASS, FAIL = [], []
FIX = ROOT / "tests/fixtures"
V4_TINY = FIX / "v4_tiny"


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" :: {detail}" if detail != "" else ""))


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def _enc(b=1):
    s = np.zeros((b, 12, 15), dtype=np.float32)
    s[:, 0, 0] = 0.5
    return {"s": s, "m": np.ones((b, 12), dtype=np.float32),
            "eff": np.zeros((b,), np.int64), "sel": np.zeros((b,), np.int64),
            "arg": np.zeros((b,), np.int64), "avail": np.ones((b, 9), np.float32),
            "sz": np.ones((b,), np.int64) * 7}


def _enc4(b=1, n=5):
    """四 ONNX 令牌帧（X/mask/Delta_O/S_hat/b4_field + c_a）。"""
    rng = np.random.default_rng(7)
    X = rng.standard_normal((b, n, 32)).astype(np.float32)
    mask = np.ones((b, n), np.float32)
    if n > 2:
        mask[:, -1] = 0.0
    enc = {"X": X, "mask": mask,
           "Delta_O": np.ones((b, n), np.float32),
           "S_hat": np.zeros((b, 16, 64), np.float32),
           "b4_field": np.zeros((b, 3), np.float32)}
    ca = np.zeros((b, 64), np.float32)
    ca[:, 0] = 1.0
    ca[:, 16] = 1.0
    enc["c_a"] = ca
    return enc, ca


# ───────────────────────── P0-1 ─────────────────────────

def test_p0_1_dispatcher_wired() -> None:
    print("\n─── P0-1 OnnxPredictor → Dispatcher（四 ONNX 激活 / 删除回退）───")
    old_dir = tr.V4_DIR
    tmp = Path(tempfile.mkdtemp())
    try:
        bundle = tmp / "bundle"
        shutil.copytree(V4_TINY, bundle)
        tr.V4_DIR = bundle

        check("四 ONNX 激活：model_z_dim==128 且 resolve 同源（impl=v4, z_dim=128）",
              tr.model_z_dim() == 128
              and tr.PredictorDispatcher().resolve()["impl"] == "v4"
              and tr.PredictorDispatcher().resolve()["z_dim"] == 128,
              tr.PredictorDispatcher().resolve()["impl"])
        k = MiniKernel(":memory:")
        p = predictor.OnnxPredictor()
        check("OnnxPredictor.available() 在四 ONNX 下为 True", p.available())
        enc, ca = _enc4(1)
        out = p.infer_encoded(enc, k=k, world="", readout=False)
        check("OnnxPredictor.infer_encoded 走 v4：next_latent 128d / 置信度在 [0,1]",
              out is not None
              and np.asarray(out["next_latent"]).reshape(-1).shape == (128,)
              and 0.0 <= float(out["confidence"]) <= 1.0,
              None if out is None else np.asarray(out["next_latent"]).shape)
        check("z 消费者与 resolve 一致（fast_weight / ReadoutBank = 128d）",
              fast_weight.of(k).zdim == 128
              and latent_readout.bank_of(k).zdim == 128)
        k.close()

        # 删除 v4 enc 模型 → 自动回退 v3（64d），同源
        (bundle / "enc_v4.onnx").unlink()
        check("删除 v4 模型后：model_z_dim==64 / resolve=v3(64d)",
              tr.model_z_dim() == 64
              and tr.PredictorDispatcher().resolve()["impl"] == "v3"
              and tr.PredictorDispatcher().resolve()["z_dim"] == 64)
        k2 = MiniKernel(":memory:")
        check("回退后 z 消费者回到 64d",
              fast_weight.of(k2).zdim == 64
              and latent_readout.bank_of(k2).zdim == 64)
        p2 = predictor.OnnxPredictor()
        check("回退后 OnnxPredictor 仍可用（v3 模型在）", p2.available())
        k2.close()
    finally:
        tr.V4_DIR = old_dir
        shutil.rmtree(tmp, ignore_errors=True)

    # 坏 manifest（sha 不符）→ 回退并记 blackbox(journal)
    import json
    tmp2 = Path(tempfile.mkdtemp())
    try:
        bundle = tmp2 / "bundle"
        shutil.copytree(V4_TINY, bundle)
        mp = bundle / "enc_v4.manifest.json"
        man = json.loads(mp.read_text(encoding="utf-8"))
        man["sha256"] = "0" * 64
        mp.write_text(json.dumps(man, ensure_ascii=False), encoding="utf-8")
        k3 = MiniKernel(":memory:")
        d = tr.PredictorDispatcher(model_dir=bundle)
        enc, ca = _enc4(1)
        r = d.infer(enc, c_a=ca, k=k3, world="wtest")
        nlog = k3.db.execute(
            "SELECT count(*) FROM journal WHERE op='predictor_fallback'"
        ).fetchone()[0]
        check("坏 v4 manifest → 回退且回退事件记入黑匣子(journal)",
              r["impl"] != "v4" and "sha256" in str(r.get("why"))
              and int(nlog) >= 1,
              (r.get("impl"), r.get("why"), int(nlog)))
        k3.close()
    finally:
        shutil.rmtree(tmp2, ignore_errors=True)


# ───────────────────────── P0-2 ─────────────────────────

def test_p0_2_cancel_gate() -> None:
    print("\n─── P0-2 预测抵消门（B4 θ_cancel → B1 静默/脉冲）───")
    b4 = uw.encode_b4(cancel_threshold=0.5)
    check("theta_from_b4 读回 q8 阈值 0.5", abs(kp.theta_from_b4(b4) - 0.5) < 1e-6)
    z = np.zeros(128, dtype=np.float32)
    sig = np.full(128, 0.5, dtype=np.float32)
    pulses = [(1, 2, 1), (2, 3, -2)]
    g0 = kp.cancel_gate(z, z.copy(), sig, b4=b4, pulses=pulses)
    check("e_t=0 < θ：原地抵消，B1 静默（0 B，不发脉冲）",
          g0["cancelled"] is True and g0["b1"] == b"" and g0["n_pulses"] == 0
          and g0["e_t"] == 0.0, g0)
    # 2026-12-17 量纲修正：e_t = 1 − exp(−‖diff‖/‖σ‖₂) ∈ [0,1)（见 kernel_pred.residual）
    z_far = z.copy()
    z_far[0] = 1.0                       # ‖diff‖=1, ‖σ‖₂=0.5*√128≈5.66 → e_t≈0.162 < 0.5
    g_small = kp.cancel_gate(z_far, z, sig, b4=b4, pulses=pulses)
    check("小残差（z 分数 0.177 → e_t=0.162 < θ=0.5）：仍抵消（静默）",
          g_small["cancelled"] is True and 0.15 < g_small["e_t"] < 0.18,
          g_small["e_t"])
    z_far = z.copy()
    z_far[:] = 4.0                       # ‖diff‖=4√128≈45.25 → z≈8 → e_t≈0.9997
    g1 = kp.cancel_gate(z_far, z, sig, b4=b4, pulses=pulses)
    dec = uw.decode_b1(g1["b1"]) if g1["b1"] else None
    check("e_t≈1.0 ≥ θ=0.5：点火，发 B1 稀疏脉冲（2 条，可 decode）",
          g1["cancelled"] is False and g1["n_pulses"] == 2
          and dec is not None and len(dec.pulses) == 2
          and len(g1["b1"]) == 2 + 4 * 2 and g1["e_t"] > 0.99,
          (g1["e_t"], g1["b1"]))
    check("残差形状不符/非有限值拒绝",
          raises(lambda: kp.residual(np.zeros(3), np.zeros(4), sig), ValueError)
          and raises(lambda: kp.residual(np.array([np.nan] * 128), z, sig), ValueError))


def test_p0_2_b3_executor() -> None:
    print("\n─── P0-2 B3 9 原语最小执行器 ───")
    B = uw.B3Instr
    prog = [
        B(opcode=uw.OP_FETCH, dst=1, imm=0x00F5),     # r1=245
        B(opcode=uw.OP_FETCH, dst=2, imm=3),          # r2=3
        B(opcode=uw.OP_PACK, dst=3, src_a=1, src_b=2),  # r3=245<<16|3
        B(opcode=uw.OP_UNPACK, dst=4, src_a=3, imm=0),  # hi=245
        B(opcode=uw.OP_UNPACK, dst=5, src_a=3, imm=1),  # lo=3
        B(opcode=uw.OP_DIFF, dst=6, src_a=1, src_b=2),  # 245^3=246
        B(opcode=uw.OP_ABSTRACT, dst=7, src_a=1),       # 245>>4=15
        B(opcode=uw.OP_SUBST, dst=8, src_a=0, src_b=2),  # a==0 → b=3
        B(opcode=uw.OP_SUBST, dst=9, src_a=1, src_b=2),  # a!=0 → a=245
        B(opcode=uw.OP_ROLLOUT, dst=10, src_a=1, imm=1),
        B(opcode=uw.OP_HALT),
        B(opcode=uw.OP_FETCH, dst=11, imm=99),        # HALT 后不执行
    ]
    r = kf.run_b3(prog, max_steps=20,
                  rollout_fn=lambda a, imm: (a + 1) & 0xFFFF)
    R = r["regs"]
    check("PACK/UNPACK/FETCH/DIFF/ABSTRACT/SUBST/ROLLOUT 纯代数结果正确",
          R.get(1) == 245 and R.get(2) == 3
          and R.get(3) == ((245 << 16) | 3)
          and R.get(4) == 245 and R.get(5) == 3
          and R.get(6) == (245 ^ 3) and R.get(7) == 15
          and R.get(8) == 3 and R.get(9) == 245 and R.get(10) == 246,
          R)
    check("HALT 生效（后续指令不执行，halted=True）",
          r["halted"] is True and 11 not in R and r["steps"] == 11, r)
    r2 = kf.run_b3(prog, max_steps=3, rollout_fn=lambda a, imm: a + 1)
    check("max_steps 有界（3 步即停）", r2["steps"] == 3 and not r2["halted"])
    check("RO 确定性：同输入两次结果相同",
          kf.run_b3(prog, max_steps=20, rollout_fn=lambda a, imm: a + 1) == r)
    c = kf.FocusCanvas()
    pin = [B(opcode=uw.OP_PIN, src_a=7, f=255, imm=1)]
    rp = kf.run_b3(pin, canvas=c)
    check("PIN 把槽钉入 FocusCanvas Ring 0（INHIBIT 物理拒绝）",
          rp["steps"] == 1 and c.pinned() is not None
          and c.pinned().source == "b3" and c.pinned().label == "7"
          and abs(c.pinned().salience - 1.0) < 1e-9
          and raises(lambda: c.inhibit(c.pinned().slot_id), kf.PinnedProtectionError))
    check("无 canvas 时 PIN 拒绝", raises(lambda: kf.run_b3(pin), ValueError))
    check("未知 opcode 拒绝",
          raises(lambda: kf.run_b3([B(opcode=0x7F)]), ValueError))


def test_p0_2_bind_and_settle() -> None:
    print("\n─── P0-2 动作出口 bind_action / 反馈 settle_action ───")
    k = MiniKernel(":memory:")
    z = np.linspace(-1, 1, 128).astype(np.float32)
    a = trel.action_sem(1, 2, 3, 4)
    zh = (z * 0.5).astype(np.float32)
    sg = np.full(128, 0.2, dtype=np.float32)
    cid = kp.bind_action(k, z, a, zh, sg)
    row = trec.get_command(k, cid)
    check("bind_action 登记 OPEN 且向量落盘一致",
          row is not None and row["status"] == "OPEN"
          and np.allclose(row["z_t"], z) and np.allclose(row["action_sem"], a),
          None if row is None else row["status"])
    check("pending 可见该 command",
          [c["command_id"] for c in trec.pending_commands(k)] == [cid])
    n1 = kp.settle_action(k, cid, b"fb")
    n2 = kp.settle_action(k, cid, b"again")
    row2 = trec.get_command(k, cid)
    check("延迟反馈按 command_id 归位且只结算一次",
          n1 == 1 and n2 == 0 and row2["status"] == "SETTLED"
          and row2["feedback"] == b"fb")
    k.close()


# ───────────────────────── P0-3 ─────────────────────────

def test_p0_3_persistent_canvas_pinned() -> None:
    print("\n─── P0-3 持久 Canvas：PINNED 只经 PROBE/SUSPEND 释放 ───")
    k = MiniKernel(":memory:")
    k.kv_set("workspace.capacity", "4")
    k._journal("organ_error", "kv", None, after={"organ": "x"})
    st = workspace.build_frame(k, phase="day", tick_n=1)
    check("error 进入 PINNED 且 frame.pinned='error'",
          st.get("pinned") == "error" and st["items"][0]["source"] == "error"
          and workspace.canvas_of(k).pinned() is not None, st.get("pinned"))
    # 让 journal 窗口里不再有 error（模拟 10 分钟窗口过期/条目消失）
    k.db.execute("DELETE FROM journal WHERE op='organ_error'")
    k.db.commit()
    st2 = workspace.build_frame(k, phase="day", tick_n=2)
    check("journal error 消失后 PINNED 仍在（未经过 PROBE/SUSPEND 不释放）",
          st2.get("pinned") == "error" and st2["items"][0]["source"] == "error"
          and workspace.canvas_of(k).pinned() is not None, st2.get("pinned"))
    check("INHIBIT 不能驱逐持久 PINNED",
          raises(lambda: workspace.canvas_of(k).inhibit(
              workspace.canvas_of(k).pinned().slot_id), kf.PinnedProtectionError))
    ok = workspace.resolve_pinned(k, "PROBE", evidence="probe:42")
    st3 = workspace.build_frame(k, phase="day", tick_n=3)
    check("PROBE 带实证释放 PINNED → 下一帧 pinned 为空",
          ok is True and st3.get("pinned") == ""
          and not any(x["source"] == "error" for x in st3["items"]), st3.get("pinned"))
    check("无 PINNED 时 PROBE 缺实证拒绝",
          raises(lambda: workspace.resolve_pinned(k, "PROBE"), kf.InvalidResolveError))

    # SUSPEND 路径
    k._journal("organ_error", "kv", None, after={"organ": "y"})
    st4 = workspace.build_frame(k, phase="day", tick_n=4)
    ev = workspace.resolve_pinned(k, "SUSPEND", e_int=-2, cost=3,
                                  tau_dom=uw.TAU_DOM_COST)
    k.db.execute("DELETE FROM journal WHERE op='organ_error'")
    k.db.commit()
    st5 = workspace.build_frame(k, phase="day", tick_n=5)
    check("SUSPEND 释放并返回 12 B B5Event，下一帧 pinned 为空",
          st4.get("pinned") == "error" and isinstance(ev, uw.B5Event)
          and len(uw.encode_b5(ev)) == 12 and st5.get("pinned") == "")

    # gate 共用持久 canvas：wm 槽（不在当前候选来源里）保留
    workspace.canvas_admit(k, "wm", "r1", 0.9, {"topic": "t"})
    workspace.build_frame(k, phase="day", tick_n=6)
    labels = [s.label for s in workspace.canvas_of(k).regular()]
    check("gate/build_frame 与持久 Canvas 共用（wm 槽保留）",
          "r1" in labels, labels)
    k.close()


# ───────────────────────── P1 ─────────────────────────

def test_p1_slot_bridge_dual_channel() -> None:
    print("\n─── P1 槽桥：双通道 / 四信号 SUSPECT / scope_scar / 不重复分裂 ───")
    rng = np.random.default_rng(5)
    c0 = rng.standard_normal(64).astype(np.float32)
    book = sb.PrototypeBook()
    e1 = book.add(c0, kind="ent")
    o1 = book.add(c0, kind="op")
    check("实体码本从 0x0001 起，算子码本从 0x8000 起（双通道）",
          e1 == sb.ENT_MIN and o1 == sb.OP_MIN
          and book.is_op_id(o1) and not book.is_op_id(e1)
          and book.active_ids("ent") == [e1]
          and book.active_ids("op") == [o1])
    check("分类过滤 assign：ent 通道不返回 op id，op 通道不返回 ent id",
          list(book.assign(np.stack([c0]), np.ones(1, bool), top_k=1, kind="ent")) == [e1]
          and list(book.assign(np.stack([c0]), np.ones(1, bool), top_k=1, kind="op")) == [o1])

    p1 = book.add(c0, kind="ent")
    p2 = book.add(c0, kind="ent")
    p3 = book.add(c0, kind="ent")
    p4 = book.add(c0, kind="ent")
    check("四信号独立触发：nars/feedback/mi/bimodal",
          book.suspect(p1, nars=(20, 0.66)) == ["nars_conflict"]
          and book.suspect(p2, o_feedback=0.80) == ["o_feedback"]
          and book.suspect(p3, high_precision_mi=0.15) == ["high_precision_mi"]
          and book.suspect(p4, residual_bimodal=True) == ["residual_bimodal"]
          and book.protos[p1]["state"] == "SUSPECT"
          and p1 not in book.active_ids())
    check("阈值以下不触发（阴性对照）",
          book.suspect(book.add(c0), nars=(19, 0.9)) == []
          and book.suspect(book.add(c0), o_feedback=0.5) == []
          and book.suspect(book.add(c0), high_precision_mi=0.05) == [])

    cbase = rng.standard_normal(64) * 0.05
    bim = np.vstack([rng.standard_normal((30, 64)) * 0.05 + cbase,
                     rng.standard_normal((30, 64)) * 0.05 + cbase + 0.5]
                    ).astype(np.float32)
    kids = book.split_if_bimodal(p1, bim, scope_scar="scope:old_zone")
    check("SUSPECT → 双峰软分裂：父 SPLIT + scope_scar，子 ACTIVE 继承 ent 通道",
          kids is not None and book.protos[p1]["state"] == "SPLIT"
          and book.protos[p1]["scope_scar"] == "scope:old_zone"
          and all(book.protos[k]["state"] == "ACTIVE"
                  and book.protos[k]["parent_id"] == p1
                  and book.protos[k]["kind"] == "ent" for k in kids)
          and all(sb.ENT_MIN <= k <= sb.ENT_MAX for k in kids))
    check("已 SPLIT 父再喂双峰样本不重复分裂",
          book.split_if_bimodal(p1, bim) is None)

    k = MiniKernel(":memory:")
    sb.save_book(k, book, at="2026-12-15T12:00:00+00:00")
    b2 = sb.load_book(k)
    check("scope_scar 落盘/重建保留，双通道计数器不串",
          b2.protos[p1]["scope_scar"] == "scope:old_zone"
          and b2.protos[p1]["state"] == "SPLIT"
          and sb.OP_MIN <= b2.add(c0, kind="op") <= sb.OP_MAX
          and sb.ENT_MIN <= b2.add(c0, kind="ent") <= sb.ENT_MAX)
    k.close()


def test_p1_channel_reliability() -> None:
    print("\n─── P1 来源通道可靠度（空器官：初始中性 0.5，在线贝叶斯生长）───")
    k = MiniKernel(":memory:")
    check("所有来源通道初始可靠度中性 0.5（不写死 self_exp=1.0 / user_claim=0.25）",
          all(abs(trec.channel_reliability(k, p) - 0.5) < 1e-9
              for p in trec.PROVENANCES),
          [round(trec.channel_reliability(k, p), 3) for p in trec.PROVENANCES])
    a0 = trec.add_evidence(k, claim_key="c0", provenance="user_claim", f=0.8, c=0.3)
    r0 = trec.list_evidence(k, claim_key="c0", provenance="user_claim")[0]
    check("add_evidence 未给 w0 时取通道当前可靠度（初始 0.5）",
          abs(float(r0["w0"]) - 0.5) < 1e-9, r0.get("w0"))
    # 真实撞墙来源反复命中 → 自己长高；屡落空来源反复失败 → 自己掉低
    for _ in range(5):
        trec.observe_channel(k, "self_exp", True)
    for _ in range(5):
        trec.observe_channel(k, "user_claim", False)
    w_self = trec.channel_reliability(k, "self_exp")
    w_user = trec.channel_reliability(k, "user_claim")
    check("在线贝叶斯：命中通道↑（>0.8）、落空通道↓（<0.2）",
          w_self > 0.8 and w_user < 0.2, (round(w_self, 3), round(w_user, 3)))
    # 新证据自动继承已长出的通道权重
    sid = trec.add_evidence(k, claim_key="s0", provenance="self_exp", f=1.0, c=0.9)
    row_s = [r for r in trec.list_evidence(k, claim_key="s0",
                                           provenance="self_exp") if r["id"] == sid][0]
    check("self_exp 新证据 w0 跟着通道可靠度长（不再是写死 1.0）",
          abs(float(row_s["w0"]) - w_self) < 1e-9, row_s.get("w0"))
    check("显式 w0 任意通道可在 [0,1] 指定（无来源折价上限）",
          trec.add_evidence(k, claim_key="x", provenance="user_claim",
                            f=0.8, c=0.3, w0=0.9) is not None
          and trec.add_evidence(k, claim_key="y", provenance="self_exp",
                                f=1.0, c=0.9, w0=0.4) is not None)
    check("w0 越界拒绝；organ_proposal 安全护栏 c0≤0.35 仍生效",
          raises(lambda: trec.add_evidence(k, claim_key="z", provenance="raw_web",
                                           f=0.5, c=0.5, w0=1.5), ValueError)
          and raises(lambda: trec.add_evidence(k, claim_key="o", provenance="organ_proposal",
                                               f=0.9, c=0.36), ValueError))
    check("organ_proposal c0=0.35 通过",
          trec.add_evidence(k, claim_key="o", provenance="organ_proposal",
                            f=0.9, c=0.35) is not None)
    k.close()


def test_p1_capacity_clamp() -> None:
    print("\n─── P1 Focus 容量 clamp 3..5 ───")
    check("FocusCanvas 允许 3..5；2/6 拒绝",
          kf.FocusCanvas(3).capacity == 3 and kf.FocusCanvas(5).capacity == 5
          and raises(lambda: kf.FocusCanvas(2), ValueError)
          and raises(lambda: kf.FocusCanvas(6), ValueError))
    k = MiniKernel(":memory:")
    k.kv_set("workspace.capacity", "8")
    st = workspace.build_frame(k, phase="day", tick_n=1,
                               extra_items=[{"source": f"s{i}", "label": "x",
                                             "salience": 0.1 * (i + 1),
                                             "detail": {}} for i in range(6)])
    check("workspace.capacity=8 被 clamp 到 5（frame 帧 ≤5）",
          st["capacity"] == 5 and len(st["items"]) <= 5, (st["capacity"], len(st["items"])))
    k.close()


def main() -> int:
    for fn in (test_p0_1_dispatcher_wired, test_p0_2_cancel_gate,
               test_p0_2_b3_executor, test_p0_2_bind_and_settle,
               test_p0_3_persistent_canvas_pinned,
               test_p1_slot_bridge_dual_channel, test_p1_channel_reliability,
               test_p1_capacity_clamp):
        fn()
    print(f"\nv352 V2b' 补接线（P0-1/P0-2/P0-3 + P1）: "
          f"{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
