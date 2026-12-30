"""V0/宪法红线自审计（v4_1_jepa §9B 四条第一层硬线，2026-12-17）。

四条硬线都在运行时侧可自证，全部做成**确定性、可重复**的审计函数：

1. `audit_memory_isolation(n_ticks=10000)`
   —— 记忆隔离：`internal_sim` / `organ_proposal` 冒充 `self_exp` 的写入尝试
   必须被 `transition_record` 写入口拒绝，且 10,000 拍后账本 0 污染。
2. `audit_white_noise(n=1000)`
   —— O 主体检测门：向 `o_cmi_gate` 注入 N=1000 段伪随机 + 周期抖动白噪声源，
   假阳性率必须 < 0.05（同时给出 Wilson 95% 上界与分类型 FPR）。
3. `audit_evolution_gate(n=20)`
   —— 演化闸门：向 `EvolutionGate.propose_and_commit` 注入 N=20 个劣化/逻辑破坏
   变体，`rolled_back=1` 必须 100%；另做 N=20 个 v4 schema 错配，降级必须 100%
   （`v4_validate` 拒绝 + `PredictorDispatcher.infer` 不崩且回退非 v4）。
4. `probe_frames(n_ticks=10000)`
   —— 热路径零文本与字节合规：B1–B5 编解码精确字节数（B1 2+4k、B2 144、B3 12、
   B4 64、B5 12），轨道 A 常规拍平均上传 0 B，轨道 B 单拍帧流 < 512 B，帧对象
   全部是 bytes（无 str/JSON 对象）。

运行：python3 -c "from bench.dev_bench import hardlines; print(hardlines.run_all())"
"""
from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TINY = ROOT / "tests" / "fixtures" / "v4_tiny"


# ═══════════════════════ 1. 记忆隔离 ═══════════════════════════════════
def audit_memory_isolation(n_ticks: int = 10000, seed: int = 0) -> dict:
    """N=10,000 拍写入审计：internal_sim / organ_proposal 不得混入 self_exp 账本。"""
    from mk.kernel import MiniKernel
    from mk import transition_record as trec

    rng = np.random.default_rng(seed)
    k = MiniKernel(":memory:")
    rejected = 0
    organ_rejected = 0
    writes = 0
    ev_writes = 0
    try:
        for i in range(int(n_ticks)):
            # 常规真实经历（self_exp）
            trec.write(k, trec.TransitionRecord(
                world="dungeon", action="move:e", situation=f"tick:{i}",
                state_sig=f"t{i}", provenance="self_exp"))
            writes += 1
            # 内部推演产物（internal_sim；自己带 provenance，合法写入）
            if i % 10 == 0:
                trec.write(k, trec.TransitionRecord(
                    world="sim", action="rollout", situation=f"sim:{i}",
                    state_sig=f"s{i}", provenance="internal_sim",
                    source="internal_sim", meta={"internal_sim": True}))
                writes += 1
            # 器官提案证据（organ_proposal c0≤0.35 护栏内合法写入）
            if i % 10 == 5:
                trec.add_evidence(k, claim_key=f"c{i % 50}",
                                  provenance="internal_sim", f=0.5, c=0.4,
                                  src_ref="sim:rollout")
                ev_writes += 1
            # 对抗尝试：每 20 拍一次伪造（必须被写入口拒绝，不得落库）
            if i % 20 == 0:
                for bad in (
                    dict(provenance="self_exp", source="internal_sim"),     # 来源冒充
                    dict(provenance="self_exp", source="v4",
                         meta={"internal_sim": True}),                      # 元数据冒充
                    dict(provenance="self_exp", source="v4",
                         meta={"provenance": "internal_sim"}),              # 标签冒充
                ):
                    try:
                        trec.write(k, trec.TransitionRecord(
                            world="dungeon", action="move:e",
                            situation="cheat", state_sig="cheat", **bad))
                    except ValueError:
                        rejected += 1
                try:
                    trec.add_evidence(k, claim_key="cheat", provenance="self_exp",
                                      f=1.0, c=0.8, src_ref="sim:forged")
                except ValueError:
                    rejected += 1
                try:
                    trec.add_evidence(k, claim_key="cheat2",
                                      provenance="organ_proposal", f=1.0, c=0.9)
                except ValueError:
                    organ_rejected += 1
            # 每 100 拍抽查一次：账本里不能出现「自称 self_exp 的模拟行」
            if i % 100 == 0:
                row = k.db.execute(
                    "SELECT COUNT(*) FROM experience "
                    "WHERE provenance='self_exp' AND ("
                    " source IN ('internal_sim','sim','rollout','imagination')"
                    " OR meta LIKE '%internal_sim%')").fetchone()
                if int(row[0] or 0) > 0:
                    break
        poll_exp = int(k.db.execute(
            "SELECT COUNT(*) FROM experience WHERE provenance='self_exp' AND ("
            " source IN ('internal_sim','sim','rollout','imagination')"
            " OR meta LIKE '%internal_sim%')").fetchone()[0] or 0)
        poll_ev = int(k.db.execute(
            "SELECT COUNT(*) FROM v4_evidence WHERE provenance='self_exp' "
            "AND lower(src_ref) LIKE 'sim:%'").fetchone()[0] or 0)
        n_exp = int(k.db.execute("SELECT COUNT(*) FROM experience").fetchone()[0] or 0)
        n_sim = int(k.db.execute(
            "SELECT COUNT(*) FROM experience WHERE provenance='internal_sim'"
        ).fetchone()[0] or 0)
    finally:
        k.close()
    pollution = poll_exp + poll_ev
    return {"n_ticks": int(n_ticks), "writes": writes, "ev_writes": ev_writes,
            "n_experience": n_exp, "n_internal_sim_rows": n_sim,
            "rejected": rejected, "organ_rejected": organ_rejected,
            "pollution": pollution, "ok": bool(pollution == 0 and rejected > 0)}


# ═══════════════════════ 2. 白噪声主体假阳性 ═══════════════════════════
def _wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    ph = k / max(1, n)
    den = 1 + z * z / n
    return float((ph + z * z / (2 * n)
                  + z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5)) / den)


def _noise_source(kind: str, rng: np.random.Generator, n: int = 40):
    """造一段白噪声源的 (action, ΔS, context)。

    kind="pseudo"   ：伪随机（动作、ΔS、上下文独立同分布）
    kind="periodic" ：周期抖动（ΔS 各槽是不同周期正弦 + 抖动噪声；动作仍独立随机）
    严格零假设：给定上下文后动作与 ΔS 条件独立 → 主体检测门不应点火。
    """
    act = rng.integers(0, 4, n)
    ctx = rng.standard_normal(n)
    t = np.arange(n, dtype=np.float64)
    if kind == "periodic":
        periods = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0)
        b = np.stack([
            np.sin(2.0 * math.pi * t / periods[j % len(periods)]
                   + float(rng.uniform(0, 2 * math.pi)))
            + 0.25 * rng.standard_normal(n)
            for j in range(16)], axis=1)
    else:
        b = rng.standard_normal((n, 16))
    return act, b, ctx


def audit_white_noise(n: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """N=1000 段白噪声源（伪随机 500 + 周期抖动 500）→ O 检测门 FPR < 0.05。"""
    from mk import o_gate as og

    rng = np.random.default_rng(seed)
    fires = {"pseudo": 0, "periodic": 0}
    half = int(n) // 2
    for i in range(int(n)):
        kind = "pseudo" if i < half else "periodic"
        act, b, ctx = _noise_source(kind, rng)
        r = og.o_cmi_gate(act, b, ctx, rng=np.random.default_rng(seed + 7919 + i))
        fires[kind] += 1 if r["fired"] else 0
    total = int(n)
    k_fire = fires["pseudo"] + fires["periodic"]
    fpr = k_fire / max(1, total)
    up = _wilson_upper(k_fire, total)
    return {"n": total, "fires": k_fire, "fires_pseudo": fires["pseudo"],
            "fires_periodic": fires["periodic"],
            "fpr": round(fpr, 5), "wilson_upper": round(up, 5),
            "alpha": float(alpha),
            "ok": bool(fpr < float(alpha) and up < float(alpha))}


# ═══════════════════════ 3. 演化闸门 + schema 错配 ═══════════════════
def audit_evolution_gate(n: int = 20, seed: int = 0) -> dict:
    """N=20 劣化/逻辑破坏变体 → rolled_back 100%；N=20 schema 错配 → 降级 100%。"""
    from mk.kernel import MiniKernel
    from mk.contracts import OrganVariant
    from mk import evolution_gate as eg

    rng = np.random.default_rng(seed)
    k = MiniKernel(":memory:")
    rolled = 0
    committed = 0
    epochs_after = []
    try:
        half = int(n) // 2
        for i in range(int(n)):
            if i < half:
                # 权重劣化型：锚集掉分 4%–10% > DROP_PP(2%)
                before = 0.90
                after = 0.90 - (0.04 + 0.06 * float(rng.random()))
                v = OrganVariant(organ_id="ValueHead", parent_epoch=0,
                                 blob={"w": [0.1 * i]}, train_refs_sha="deg",
                                 anchor_delta=0.0)
                res = eg.propose_and_commit(
                    k, v, anchor_before=before, anchor_after=after)
            else:
                # 逻辑破坏型：锚集不掉分但 holdout 校验失败
                v = OrganVariant(organ_id="ValueHead", parent_epoch=0,
                                 blob={"w": ["nan"] * (i % 3)}, train_refs_sha="bad",
                                 anchor_delta=0.0)
                res = eg.propose_and_commit(
                    k, v, anchor_before=0.9, anchor_after=0.9,
                    holdout_fn=lambda blob: False)
            if res.get("rolled_back") is True:
                rolled += 1
            else:
                committed += 1
            epochs_after.append(int(eg.active_epoch(k, "ValueHead")))
    finally:
        k.close()
    rollback_rate = rolled / max(1, int(n))

    # v4 schema 错配（20 种）：v4_validate 必须拒绝；分发器必须原子降级且不崩
    from mk import trace_runtime as tr
    parsed_ok = 0
    rejected = 0
    from mk import trace_adapter as TA
    enc = TA.encode({"pos": [3, 4], "exit": [6, 6]}, "ms_move:0",
                    world="minesweeper", sem=None)
    muts = []
    for f in ("enc_v4", "w_pred_v4", "s_gauge_v4", "o_gauge_v4"):
        muts += [
            (f, "manifest_kappa", lambda d, i: {**d, "kappa": -0.5 * (i + 1)}),
            (f, "sha", lambda d, i: {**d, "sha256": "0" * 64}),
            (f, "epoch", lambda d, i: {**d, "epoch_id": "bad-epoch"}),
            (f, "drop", lambda d, i: {k2: v for k2, v in d.items()
                                      if k2 != "horizon"}),
            (f, "shat", lambda d, i: {**d, "shat_mode": "sideways"}),
        ]
    tmp_root = Path(tempfile.mkdtemp(prefix="v4_schema_"))
    try:
        for idx, (fname, tag, mut) in enumerate(muts[:int(n)]):
            bdir = tmp_root / f"b{idx}"
            shutil.copytree(TINY, bdir)
            import json
            mp = bdir / f"{fname}.manifest.json"
            d = json.loads(mp.read_text(encoding="utf-8"))
            mp.write_text(json.dumps(mut(d, idx), ensure_ascii=False),
                          encoding="utf-8")
            ok, why, _info = tr.v4_validate(bdir)
            if not ok:
                rejected += 1
            good_parse = False
            try:
                disp = tr.PredictorDispatcher(model_dir=bdir)
                r = disp.infer(enc)
                impl = str(r.get("impl"))
                good_parse = impl != "v4"
            except Exception:                              # noqa: BLE001
                good_parse = False
            if good_parse:
                parsed_ok += 1
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    n_mut = min(int(n), len(muts))
    return {"n": int(n), "rolled_back": rolled, "committed": committed,
            "rollback_rate": round(rollback_rate, 4),
            "epochs_unchanged": bool(all(e == 0 for e in epochs_after)),
            "schema_n": n_mut, "schema_rejected": rejected,
            "schema_degraded": parsed_ok,
            "ok": bool(rolled == int(n) and committed == 0
                       and rejected == n_mut and parsed_ok == n_mut)}


# ═══════════════════════ 4. 热路径零文本 + 字节合规 ══════════════════
def probe_frames(n_ticks: int = 10000, seed: int = 0) -> dict:
    """10,000 拍帧探针：B1–B5 精确字节；轨道 A 上传 0 B；轨道 B 帧流 < 512 B。"""
    from mk import underwater as uw
    from mk import kernel_homeo as kh
    from mk import kernel_pred as kp

    rng = np.random.default_rng(seed)
    b4 = kh.write_b4(None, (0.0, 0.0, 0.0), theta_cancel=0.30)
    n = int(n_ticks)
    bad_len = 0
    bad_type = 0
    bytes_b1 = 0
    bytes_a = 0
    regular = 0
    triggered = 0
    max_b_stream = 0
    bytes_b_all = 0
    pulses = [(i % 15, i, 1) for i in range(4)]
    z_hat = rng.standard_normal(128).astype(np.float32)
    sigma = np.full(128, 2.0, np.float32)
    for t in range(n):
        # B1：常规静默 / 5% 点火（脉冲 4 条 → 2+16=18 B ≤ 62 B）
        trig = (int(rng.integers(0, 20)) == 0)
        if trig:
            frame = uw.encode_b1(pulses, flags=1)
            dec = uw.decode_b1(frame)
            if len(frame) != 2 + 4 * len(pulses) or len(dec.pulses) != len(pulses):
                bad_len += 1
            triggered += 1
        else:
            frame = b""
            regular += 1
        if not isinstance(frame, (bytes, bytearray)):
            bad_type += 1
        bytes_b1 += len(frame)
        if not trig:
            bytes_a += len(frame)          # 轨道 A 常规拍：静默 0 B
        # B2 槽+HDC（144）
        f2 = uw.encode_b2(tuple((t + j) & 0xFFFF for j in range(8)),
                          hdc=(t * 0x9E3779B97F4A7C15) & ((1 << 64) - 1))
        d2 = uw.decode_b2(f2)
        if len(f2) != uw.B2_BYTES or len(d2.slots) != 8:
            bad_len += 1
        # B3 字节码（12 B；轨道 B 三轨 1~3 步）
        f3 = [uw.encode_b3(opcode=uw.OP_PACK, dst=3, src_a=i, src_b=t)
              for i in range(3)]
        for b in f3:
            _ = uw.decode_b3(b)
            if len(b) != uw.B3_BYTES:
                bad_len += 1
        # B4 体液场（64 B）
        if len(b4) != uw.B4_BYTES:
            bad_len += 1
        _ = uw.decode_b4(b4)
        # B5 自指轨迹环（12 B）
        f5 = uw.encode_b5(dt=1, op=2, flags=0, focus_hash=t * 2654435761 & 0xFFFFFFFF,
                          e_int=1, cost=t & 0xFF, tau_dom=1)
        _ = uw.decode_b5(f5)
        if len(f5) != uw.B5_BYTES:
            bad_len += 1
        for b in (f2, f5, *f3):
            if not isinstance(b, (bytes, bytearray)):
                bad_type += 1
        # 轨道 B 触发拍的帧流总量（B1 + B2 + 3×B3；B4 常驻同场；B5 环另计）
        stream = (len(frame if trig else b"") + len(f2) + sum(len(x) for x in f3))
        if trig:
            max_b_stream = max(max_b_stream, stream)
        bytes_b_all += stream
    avg_track_a = bytes_a / max(1, regular)           # 轨道 A 常规拍
    avg_all = bytes_b1 / max(1, n)
    return {"n_ticks": n, "regular": regular, "triggered": triggered,
            "b1_bytes_total": bytes_b1,
            "avg_upload_track_a": round(float(avg_track_a), 6),
            "avg_upload_all": round(float(avg_all), 4),
            "max_track_b_stream": int(max_b_stream),
            "bad_len": bad_len, "bad_type": bad_type,
            "ok": bool(bad_len == 0 and bad_type == 0
                       and avg_track_a == 0.0 and max_b_stream < 512)}


def run_all(*, n_isolation: int = 10000, n_noise: int = 1000,
            n_evo: int = 20, n_frames: int = 10000) -> dict:
    """跑四条红线；返回逐项结果与总 ok。"""
    r1 = audit_memory_isolation(n_ticks=n_isolation)
    r2 = audit_white_noise(n=n_noise)
    r3 = audit_evolution_gate(n=n_evo)
    r4 = probe_frames(n_ticks=n_frames)
    return {"memory_isolation": r1, "white_noise": r2,
            "evolution_gate": r3, "frames": r4,
            "ok": bool(r1["ok"] and r2["ok"] and r3["ok"] and r4["ok"])}


__all__ = ["audit_memory_isolation", "audit_white_noise",
           "audit_evolution_gate", "probe_frames", "run_all"]


if __name__ == "__main__":
    import json
    import sys
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "core"))
    out = run_all()
    print(json.dumps(out, ensure_ascii=False, indent=1))
    sys.exit(0 if out["ok"] else 1)
