#!/usr/bin/env python3
"""v366 · release_v8（E16）入库核对 + manifest candidate 门（contract_pending 不激活）。

背景：训练侧 2026-12-17 交付 `training/trace/release_v8_e16full/`（E16 生产候选，
`epoch_id=e16-vreg-gauss-p2rel-20261217`；E14 备选、E13 判门 eligible=false）。本套件钉住
「装进 `models/` 的到底是什么、以及没装进来的东西为什么不会自己生效」：

  1. 入库核对：四 ONNX（FP32/INT8）与源目录逐字节一致，sha256 对 manifest 与
     `export_report_v4.json`；四 manifest 的 epoch/kappa/shat_mode/horizon 一致；
     `models/` 副本 `contract_pending=false`、源目录仍是 `true`（源未改）；
     `readout_proj_v5.npz` / `readout_next_v1.npz`（m0 冻结口径）可用；回退点
     `models/backup_v7b_20261217/`（epoch=v7b-p2swap4）在；
  2. candidate 门（契约 §4/§9.4）：`contract_pending=true` 的包**内容可校验但不激活**——
     `FourOnnxRuntime.validation()/available()/encode()`、`_resolve_impl`、
     `PredictorDispatcher.resolve()/infer()` 全部按 `contract_pending` 回退；改回 false 即恢复；
     只把一份 manifest 置 pending 也拦（any 语义）；
  3. 运行时：B4 恒等（b4_field 任意 vs 零）、INT8 z cosine ≥0.99、三轨预算
     （A p95 ≤10ms / B p95 ≤25ms，单线程 ORT）、真实 dungeon 短流 S/W 读数如实
     （p_reliable≈0 的 OOD 拒答、e_q50<e_q90、因果误差与 ‖dz‖ 同量级）。

运行：python3 tests/test_v366_release_v8_install.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk import readout_next as RN                                 # noqa: E402
from mk import trace_adapter as TA                                # noqa: E402
from mk import trace_runtime as tr                                # noqa: E402
from mk import wso_views as wv                                    # noqa: E402
from mk.kernel import MiniKernel                                  # noqa: E402
from mk.worlds import dungeon as D                                # noqa: E402

PASS, FAIL = [], []
SRC = ROOT / "training/trace/release_v8_e16full"
BAK = ROOT / "models/backup_v7b_20261217"
NAMES = ("enc_v4", "w_pred_v4", "s_gauge_v4", "o_gauge_v4")
EPOCH = "e16-vreg-gauss-p2rel-20261217"
BUNDLE_FILES = tuple(f"{n}{suf}" for n in NAMES
                     for suf in (".onnx", ".int8.onnx", ".manifest.json")) + (
    "readout_proj_v5.npz",)


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _man(d: Path, n: str) -> dict:
    return json.loads((d / f"{n}.manifest.json").read_text(encoding="utf-8"))


def _copy_bundle(dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for f in BUNDLE_FILES:
        shutil.copy(tr.V4_DIR / f, dst / f)
    return dst


def _set_pending(d: Path, names, val: bool) -> None:
    for n in names:
        p = d / f"{n}.manifest.json"
        m = json.loads(p.read_text(encoding="utf-8"))
        m["contract_pending"] = bool(val)
        p.write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tr._V4_CACHE.clear()


def _dungeon_enc(step: int = 0):
    k = MiniKernel(":memory:")
    k.kv_set("dungeon.seed", "7")
    k.kv_set("dungeon.seed_n", "0")
    if not D._load(k):
        D._save(k, D._new_state(k))
    st = D._load(k)
    affs = D.affordances(k)
    aid = next(a["id"] for a in affs if a["id"].startswith("move:"))
    enc = TA.encode(st, aid, world="dungeon", sem=D.semantics(aid),
                    affordances=affs, step=step)
    k.close()
    return enc


# ───────────────────────── 1. 入库核对 ─────────────────────────
def test_install_integrity() -> None:
    print("\n─── 1. release_v8 / E16 入库核对 ───")
    ok, why, info = tr.v4_validate()
    check("models/ 四 ONNX 校验通过（epoch=E16 / contract_pending=false）",
          ok and why == "ok" and info.get("epoch_id") == EPOCH
          and info.get("contract_pending") is False,
          (ok, why, info.get("epoch_id"), info.get("contract_pending")))
    check("默认解析口径：v4 / 128d",
          tr.active_model_version() == "v4" and tr.model_z_dim() == 128
          and tr.PredictorDispatcher().resolve()["impl"] == "v4")
    rep = json.loads((tr.V4_DIR / "export_report_v4.json").read_text(encoding="utf-8"))
    check("export_report_v4.json 同 epoch，B4 恒等 maxdiff=0、动态 N 通过",
          rep.get("epoch_id") == EPOCH and float(rep.get("b4_identity_maxdiff", 1.0)) == 0.0
          and bool(rep.get("dynamic_n_ok")), rep.get("epoch_id"))

    same_man = True
    for n in NAMES:
        mm, ms = _man(tr.V4_DIR, n), _man(SRC, n)
        fp_m, fp_s = tr.V4_DIR / f"{n}.onnx", SRC / f"{n}.onnx"
        i8_m, i8_s = tr.V4_DIR / f"{n}.int8.onnx", SRC / f"{n}.int8.onnx"
        r = rep["onnx"][f"{n}.onnx"]
        check(f"{n}: FP32 与源逐字节一致，sha 对 manifest 与 export_report",
              _sha(fp_m) == _sha(fp_s) == mm["sha256"] == r["sha256"]
              and fp_m.stat().st_size == r["bytes"])
        check(f"{n}: INT8 与源逐字节一致，sha 对 export_report",
              i8_m.exists() and _sha(i8_m) == _sha(i8_s) == r["int8_sha256"]
              and i8_m.stat().st_size == r["int8_bytes"])
        check(f"{n}: models 副本 contract_pending=false、源目录仍 true（源未改）",
              mm.get("contract_pending") is False and ms.get("contract_pending") is True)
        _skip = ("contract_pending", "known_gaps")
        same_man &= ({k: v for k, v in mm.items() if k not in _skip}
                     == {k: v for k, v in ms.items() if k not in _skip})
        check(f"{n}: manifest 除 contract_pending/known_gaps 外与源一致（params/IO/epoch 未动）",
              {k: v for k, v in mm.items() if k not in _skip}
              == {k: v for k, v in ms.items() if k not in _skip})
    rp = (info.get("runtime_params") or {})
    check("四文件 epoch / kappa / shat_mode / horizon 一致且合法",
          len({_man(tr.V4_DIR, n)["epoch_id"] for n in NAMES}) == 1
          and rp == {"kappa": 0.65, "shat_mode": "roll", "horizon": 32}, rp)

    with np.load(tr.V4_DIR / "readout_proj_v5.npz") as z:
        wq = np.asarray(z["Wq_z"], dtype=np.float32)
    check("readout_proj_v5.npz：Wq_z[16,128] 有限（零新增投影）",
          wq.shape == (16, 128) and bool(np.isfinite(wq).all()))

    r = RN.ReadoutNext()
    w = r.load()
    meta = {k: int(np.asarray(w[k]).reshape(-1)[0]) for k in w if k.startswith("meta_")}
    check("readout_next_v1.npz 可加载且 meta 维度与契约一致（d64/4头/16槽/z128/dtoken32）",
          r.available() and w is not None
          and meta.get("meta_d") == 64 and meta.get("meta_heads") == 4
          and meta.get("meta_m_slots") == 16 and meta.get("meta_z_dim") == 128
          and meta.get("meta_d_token") == 32, meta)
    rng = np.random.default_rng(7)
    X = rng.standard_normal((1, 6, 32)).astype(np.float32)
    S = rng.standard_normal((1, 16, 64)).astype(np.float32)
    zz = rng.standard_normal((1, 128)).astype(np.float32)
    out = r.forward(X, S, zz)
    check("readout_next 前向输出有限、概率∈[0,1]、形状对",
          out is not None and bool(np.isfinite(out["pos_next"]).all())
          and bool(np.all((out["present"] >= 0) & (out["present"] <= 1)))
          and out["pos_next"].shape == (6, 2))
    rrep_p = tr.V4_DIR / "readout_next_v1.report.json"
    if rrep_p.exists():
        rr = json.loads(rrep_p.read_text(encoding="utf-8"))
        check("readout_next 报告口径 = m0（契约冻结默认；m1/v2 不上线）",
              rr.get("delta_mode") == "m0" and rr.get("delta_kappa") == 0.65,
              (rr.get("delta_mode"), rr.get("delta_kappa"), rr.get("delta_warm")))

    if BAK.exists():
        bman = {n: _man(BAK, n) for n in NAMES}
        check("回退点 models/backup_v7b_20261217 在且为 v7b-p2swap4",
              all(m["epoch_id"] == "v7b-p2swap4" for m in bman.values())
              and all((BAK / f"{n}.onnx").exists() for n in NAMES),
              sorted({m["epoch_id"] for m in bman.values()}))
    else:
        check("回退点 models/backup_v7b_20261217 存在", False, "缺失")


# ───────────────────────── 2. candidate 门 ─────────────────────────
def test_candidate_gate() -> None:
    print("\n─── 2. candidate 门：contract_pending=true 内容可校验但不激活 ───")
    tmp = Path(tempfile.mkdtemp(prefix="v366_"))
    try:
        b = _copy_bundle(tmp / "bundle")
        enc = _dungeon_enc()
        rt0 = tr.FourOnnxRuntime(b)
        check("对照：未置 pending 的副本正常激活",
              rt0.validation()[0] and rt0.available()
              and tr.PredictorDispatcher(model_dir=b).resolve()["impl"] == "v4")

        _set_pending(b, NAMES, True)
        ok, why, info = tr.v4_validate(b)
        check("pending 包内容仍可校验（ok=True，info.contract_pending=True）",
              ok and why == "ok" and info.get("contract_pending") is True,
              (ok, why, info.get("contract_pending")))
        rtb = tr.FourOnnxRuntime(b)
        v = rtb.validation()
        check("FourOnnxRuntime.validation() → (False, contract_pending)",
              (not v[0]) and v[1] == "contract_pending", v[:2])
        check("FourOnnxRuntime.available()=False", not rtb.available())
        raised = ""
        try:
            rtb.encode(enc)
        except RuntimeError as e:                            # noqa: PERF203
            raised = str(e)
        check("encode() 直接拒绝（不静默跑 candidate）", "contract_pending" in raised, raised)
        impl, why2, _z = tr._resolve_impl(b)
        check("_resolve_impl 不选 v4，why=contract_pending",
              impl != "v4" and "contract_pending" in str(why2), (impl, why2))
        d = tr.PredictorDispatcher(model_dir=b)
        r = d.resolve()
        check("PredictorDispatcher.resolve() 回退（v3/z_det）",
              r["impl"] in ("v3", "z_det") and "contract_pending" in str(r["why"]),
              (r["impl"], r["why"]))
        ri = d.infer(enc)
        check("PredictorDispatcher.infer() 不走 v4（why 带 contract_pending）",
              ri["impl"] != "v4" and "contract_pending" in str(ri["why"]),
              (ri["impl"], ri["why"]))

        # 只把一份 manifest 置 pending → 同样拦（any 语义）
        _set_pending(b, NAMES, False)
        _set_pending(b, ("s_gauge_v4",), True)
        check("单文件 pending 也拦（any 语义）",
              tr._resolve_impl(b)[0] != "v4"
              and tr.FourOnnxRuntime(b).validation()[1] == "contract_pending")

        # 改回 false → 恢复
        _set_pending(b, NAMES, False)
        check("改回 false 即恢复激活（对照）",
              tr._resolve_impl(b)[0] == "v4"
              and tr.PredictorDispatcher(model_dir=b).resolve()["impl"] == "v4")
        tr._V4_CACHE.clear()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ───────────────────────── 3. 运行时口径 ─────────────────────────
def test_runtime_contracts() -> None:
    print("\n─── 3. 运行时：B4 恒等 / INT8 一致性 / 三轨预算 / 真实流读数 ───")
    rt = tr.FourOnnxRuntime()
    enc = _dungeon_enc()
    ca = enc["c_a"]
    base = rt.forward(enc, c_a=ca, with_so=False)
    rng = np.random.default_rng(11)
    enc_b4 = dict(enc)
    enc_b4["b4_field"] = rng.standard_normal((1, 3)).astype(np.float32)
    alt = rt.forward(enc_b4, c_a=ca, with_so=False)
    dmax = max(float(np.abs(base["z"] - alt["z"]).max()),
               float(np.abs(base["S"] - alt["S"]).max()))
    check("B4 恒等：b4_field 任意 vs 零 → S/z 逐位同（maxdiff<1e-6）", dmax < 1e-6, dmax)

    # INT8 与 FP32 一致性（契约 §7 门槛 cosine ≥0.99）
    sess = tr._v4_session(tr.V4_DIR / "enc_v4.int8.onnx")
    feed = {"X": np.asarray(enc["X"], np.float32),
            "mask": np.asarray(enc["mask"], np.float32),
            "S_hat": np.zeros((1, 16, 64), np.float32),
            "Delta_O": np.asarray(enc["Delta_O"], np.float32),
            "b4_field": np.zeros((1, 3), np.float32)}
    names = [o.name for o in sess.get_outputs()]
    raw = dict(zip(names, sess.run(None, feed)))
    z8 = np.asarray(raw["z"], np.float32).reshape(-1)
    zf = np.asarray(base["z"], np.float32).reshape(-1)
    cos = float(z8 @ zf / (np.linalg.norm(z8) * np.linalg.norm(zf) + 1e-9))
    check("INT8 enc z 与 FP32 的 cosine ≥ 0.99（契约 §7）", cos >= 0.99, round(cos, 5))

    # 三轨预算：轨道 A（enc+w）p95 ≤10ms；轨道 B（enc+3w+s+o）p95 ≤25ms
    rtz = np.zeros((1, 6), np.float32)
    for _ in range(20):                                      # 预热
        rt.forward(enc, c_a=ca, with_so=False)

    def _track_b():
        e = rt.encode(enc)
        w1 = rt.predict(e["S"], e["z"], ca)
        rt.predict(e["S"], e["z"], ca)
        rt.predict(e["S"], e["z"], ca)
        rt.s_gauge(e["S"], e["z"], w1["logvar"], ca, rtz)
        rt.o_gauge(e["S"], w1["dS"], ca)

    ta, tb = [], []
    for _ in range(200):
        t0 = time.perf_counter()
        rt.forward(enc, c_a=ca, with_so=False)
        ta.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        _track_b()
        tb.append((time.perf_counter() - t0) * 1000.0)
    a_p95 = float(np.percentile(ta, 95))
    b_p95 = float(np.percentile(tb, 95))
    check("轨道 A（enc+w_pred）p95 ≤ 10ms", a_p95 <= 10.0, round(a_p95, 3))
    check("轨道 B（enc+3×w+s+o）p95 ≤ 25ms", b_p95 <= 25.0, round(b_p95, 3))

    # 真实 dungeon 短流：S/W 读数如实（不伪造）
    k = MiniKernel(":memory:")
    k.kv_set("dungeon.seed", "7")
    k.kv_set("dungeon.seed_n", "0")
    if not D._load(k):
        D._save(k, D._new_state(k))
    board = wv.ViewBoard()
    TA.v4_reset_tokens()
    rows = []
    for t in range(20):
        st = D._load(k)
        affs = D.affordances(k)
        aid = sorted(a["id"] for a in affs)[t % max(1, len(affs))]
        e = TA.encode(st, aid, world="dungeon", sem=D.semantics(aid),
                      affordances=affs, step=t)
        rows.append(board.observe(e, e["c_a"]))
        try:
            D.apply(k, aid)
        except Exception:                                    # noqa: BLE001
            pass
    k.close()
    pr = float(np.mean([float(r["S"]["p_reliable"]) for r in rows[3:]]))
    q50 = float(np.mean([float(r["S"]["e_q50"]) for r in rows[3:]]))
    q90 = float(np.mean([float(r["S"]["e_q90"]) for r in rows[3:]]))
    res = float(np.mean([float(r["W"]["residual"]) for r in rows[4:]]))
    dzm = float(np.mean([float(np.linalg.norm(r["W"]["dz"])) for r in rows[4:]]))
    check("ViewBoard 报出的 epoch 是 E16（换 bundle 即换板）",
          rows[-1]["epoch_id"] == EPOCH, rows[-1]["epoch_id"])
    check("S：p_reliable 如实近 0（真实 dungeon 流 OOD 拒答，不伪造）", pr < 0.05, round(pr, 5))
    check("S：误差分位头有序（e_q50 < e_q90）", 0.0 < q50 < q90, (round(q50, 1), round(q90, 1)))
    check("W：因果误差与 ‖dz‖ 同量级（‖err‖/‖dz‖ < 1.5）",
          res / max(dzm, 1e-6) < 1.5, (round(res, 1), round(dzm, 1),
                                      round(res / max(dzm, 1e-6), 3)))
    check("W：抵消门 e_t ∈ [0,1) 且 θ 在 (0,1]",
          all(0.0 <= float(r["W"]["e_t"]) < 1.0 for r in rows[1:])
          and 0.0 < board.theta_cancel <= 0.99, round(board.theta_cancel, 4))


def main() -> int:
    for fn in (test_install_integrity, test_candidate_gate, test_runtime_contracts):
        fn()
    print(f"\nv366 release_v8 入库 + candidate 门: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
