#!/usr/bin/env python3
"""v356 · TRAE 交接两项：① κ/shat-mode/horizon 进 manifest 并由运行时读取；
② 下一拍实体/位置读出（readout_next_v1）接入 prediction 台账（契约 §9/§10）。

钉住：
  1. `v4_validate` 必填 kappa/shat_mode/horizon 且四文件一致；坏值/缺失/不一致 → 拒绝；
  2. `ViewBoard` 缺省参数读 manifest（不再用代码常量）；显式传参可覆盖；
  3. `ReadoutNext` 纯 numpy 前向：形状/范围/门控（p_move≤thr → dpos=0 → pos_next=cur）/确定性；
  4. v4 `OnnxPredictor.step` 在 payload 挂 `readout_next`（缺 X/缺文件 → 无）；
  5. `shadow.settle_world` → `_log_prediction` 走 `next_tick_entity`：prediction 台账有行、
     basis 是 §10.6 结构化断言、`p_move<=thr`（"下一拍不动"）也登记、命中/落空按真实下一拍裁决。

运行：python3 tests/test_v356_handoff_manifest_readout.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mk.kernel import MiniKernel                                  # noqa: E402
from mk import predictor as P                                     # noqa: E402
from mk import readout_next as RN                                 # noqa: E402
from mk import trace_runtime as tr                                # noqa: E402
from mk import wso_views as wv                                    # noqa: E402
from mk.worlds import dungeon as _dungeon                         # noqa: E402

PASS, FAIL = [], []
LEGACY = ROOT / "tests/fixtures/__legacy_no_v4__"


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail != "" else ""))


def _copy_bundle(dst: Path) -> Path:
    src = tr.V4_DIR
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("enc_v4.onnx", "w_pred_v4.onnx", "s_gauge_v4.onnx", "o_gauge_v4.onnx",
              "enc_v4.manifest.json", "w_pred_v4.manifest.json",
              "s_gauge_v4.manifest.json", "o_gauge_v4.manifest.json",
              "readout_proj_v5.npz"):
        shutil.copy(src / f, dst / f)
    return dst


def test_manifest_params() -> None:
    print("\n─── 1. manifest 承载 kappa/shat_mode/horizon ───")
    ok, why, info = tr.v4_validate()
    rp = (info or {}).get("runtime_params") or {}
    check("models/ 四 ONNX 校验通过且带 runtime_params",
          ok and rp.get("kappa") == 0.65 and rp.get("shat_mode") == "roll"
          and rp.get("horizon") == 32 and info.get("contract_pending") is False,
          (ok, why, rp))
    for n in ("enc_v4", "w_pred_v4", "s_gauge_v4", "o_gauge_v4"):
        d = json.loads((tr.V4_DIR / f"{n}.manifest.json").read_text())
        assert d["kappa"] == 0.65 and d["shat_mode"] == "roll" and d["horizon"] == 32
    check("四 manifest 字段一致（kappa/shat_mode/horizon）", True)

    b = wv.ViewBoard()
    check("ViewBoard 缺省参数来自 manifest（0.65 / roll / 32）",
          b.kappa == 0.65 and b.shat_mode == "roll" and b.horizon == 32)
    b2 = wv.ViewBoard(kappa=0.3, shat_mode="reset", horizon=16)
    check("显式传参可覆盖（消融/测试用）",
          b2.kappa == 0.3 and b2.shat_mode == "reset" and b2.horizon == 16)

    tmp = Path(tempfile.mkdtemp(prefix="v4b_tmp_"))
    try:
        bdir = _copy_bundle(tmp / "bundle")
        # (a) 缺 kappa
        m = json.loads((bdir / "enc_v4.manifest.json").read_text())
        m.pop("kappa", None)
        (bdir / "enc_v4.manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
        ok2, why2, _ = tr.v4_validate(bdir)
        check("manifest 缺 kappa → 拒绝（runtime_params）",
              (not ok2) and "runtime_params" in str(why2), why2)
        # (b) 四文件 kappa 不一致
        bdir2 = _copy_bundle(tmp / "bundle2")
        m = json.loads((bdir2 / "w_pred_v4.manifest.json").read_text())
        m["kappa"] = 0.5
        (bdir2 / "w_pred_v4.manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
        ok3, why3, _ = tr.v4_validate(bdir2)
        check("四文件 kappa 不一致 → 拒绝（runtime_params_mismatch）",
              (not ok3) and "mismatch" in str(why3), why3)
        # (c) 坏 shat_mode
        bdir3 = _copy_bundle(tmp / "bundle3")
        m = json.loads((bdir3 / "s_gauge_v4.manifest.json").read_text())
        m["shat_mode"] = "weird"
        (bdir3 / "s_gauge_v4.manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
        ok4, why4, _ = tr.v4_validate(bdir3)
        check("坏 shat_mode → 拒绝（manifest_shat_mode）", (not ok4) and "shat_mode" in str(why4), why4)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_readout_next() -> None:
    print("\n─── 2. ReadoutNext 纯 numpy 前向 ───")
    r = RN.ReadoutNext()
    check("readout_next_v1.npz 可加载（models/）", r.available() and r.load() is not None)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((1, 6, 32)).astype(np.float32)
    S = rng.standard_normal((1, 16, 64)).astype(np.float32)
    z = rng.standard_normal((1, 128)).astype(np.float32)
    out = r.forward(X, S, z)
    check("输出键齐全（present/move/dpos/pos_next/move_thr）",
          set(out) == {"present", "move", "dpos", "pos_next", "move_thr"})
    k = 6
    check("形状 (N)/(N)/(N,2)/(N,2) 且概率∈[0,1]",
          out["present"].shape == (k,) and out["move"].shape == (k,)
          and out["pos_next"].shape == (k, 2) and out["dpos"].shape == (k, 2)
          and bool(np.all((out["present"] >= 0) & (out["present"] <= 1)))
          and bool(np.all((out["move"] >= 0) & (out["move"] <= 1))))
    gate = out["move"] > out["move_thr"]
    check("门控：p_move≤thr 的行 dpos=0、pos_next=当前位；>thr 的行 pos_next=cur+dpos",
          bool(np.all(out["dpos"][~gate] == 0.0))
          and bool(np.allclose(out["pos_next"][~gate], X[0, :, :2][~gate]))
          and (not np.any(gate) or bool(np.allclose(
              out["pos_next"][gate], X[0, :, :2][gate] + out["dpos"][gate]))))
    out2 = r.forward(X, S, z)
    check("确定性（重复调用逐位相同）",
          np.array_equal(out["pos_next"], out2["pos_next"])
          and np.array_equal(out["move"], out2["move"]))
    bad = False
    try:
        r.forward(np.zeros((1, 5, 16), np.float32), S, z)
    except ValueError:
        bad = True
    check("X 维度不对 → ValueError", bad)
    rr = RN.ReadoutNext(path=LEGACY / "none.npz")
    check("文件缺失 → available False / forward None",
          (not rr.available()) and rr.forward(X, S, z) is None)


def test_step_payload_and_ledger() -> None:
    print("\n─── 3. step 的 readout_next 与 prediction 台账 ───")
    k = MiniKernel(":memory:")
    for key, val in (("trace.predict", "1"), ("trace.predict_every", "1"),
                     ("predictor.on", "1"), ("dungeon.seed", "7"),
                     ("dungeon.seed_n", "0")):
        k.kv_set(key, val)
    if not _dungeon._load(k):
        _dungeon._save(k, _dungeon._new_state(k))
    # 直接查 step 的 payload
    st = _dungeon._load(k)
    aid = next(a["id"] for a in _dungeon.affordances(k) if a["id"].startswith("move:"))
    p = P.OnnxPredictor()
    pred = p.step(k=k, state=st, action=aid, world="dungeon",
                  sem=_dungeon.semantics(aid))
    check("v4 Prediction.payload 带 readout_next",
          pred is not None and isinstance(pred.payload.get("readout_next"), dict))
    rn = (pred.payload or {}).get("readout_next") or {}
    check("readout_next 字段：keys/mask/present/move/pos_next/cur_pos/move_thr/d_thr",
          all(x in rn for x in ("keys", "mask", "present", "move", "pos_next",
                                "cur_pos", "move_thr", "d_thr"))
          and len(rn["keys"]) == len(rn["present"]) == len(rn["pos_next"]))
    # 多拍 apply → 台账（先预热一次 trace_step：首拍冷 import 可能超 20ms 预算被判降级）
    for _ in range(6):
        P.trace_step(state=st, action=aid, k=k, world="dungeon",
                     sem=_dungeon.semantics(aid))
    for _ in range(6):
        aid2 = next(a["id"] for a in _dungeon.affordances(k) if a["id"].startswith("move:"))
        _dungeon.apply(k, aid2)
    rows = k.db.execute(
        "SELECT status,category,claim,falsifier,confidence,basis FROM prediction "
        "ORDER BY rowid DESC").fetchall()
    check("prediction 台账出现 next_tick_entity 行（v4 台账恢复写侧）",
          len(rows) > 0 and all(r["category"] == "next_tick_entity" for r in rows),
          len(rows))
    check("全部已裁决（hit/miss）", all(r["status"] in ("hit", "miss") for r in rows))
    if not rows:
        check("prediction 行存在（预热后仍 0 行 → 直接判失败）", False)
        k.close(); return
    b0 = json.loads(rows[0]["basis"])[0]
    _ep = str((tr.v4_validate()[2] or {}).get("epoch_id") or "")
    check("basis = 契约 §10.6 结构化断言（kind/entity_key/pred_pos/pred_present/"
          "pred_move/move_thr/space/model/kappa/shat_mode）",
          b0.get("kind") == "next_tick_entity" and "entity_key" in b0
          and len(b0.get("pred_pos", [])) == 2 and "pred_present" in b0
          and "pred_move" in b0 and b0.get("move_thr") == 0.5
          and b0.get("space") == "normalized[-1,1]"
          and b0.get("model") == f"readout_next_v1 + {_ep}" and bool(_ep)
          and b0.get("kappa") == 0.65 and b0.get("shat_mode") == "roll", b0)
    check("claim/falsifier 为可证伪文本",
          "下一拍" in rows[0]["claim"] and "L∞" in rows[0]["falsifier"])
    still_rows = [r for r in rows if json.loads(r["basis"])[0].get("still")]
    check("「下一拍不动」（p_move≤thr）同样登记", len(still_rows) > 0, len(still_rows))
    # 缺 X / v4 关闭时不挂 readout_next
    old = tr.V4_DIR
    try:
        tr.V4_DIR = LEGACY
        check("v4 bundle 关掉 → ReadoutNext 不可用 / 不挂载",
              not RN.ReadoutNext().available())
        pred2 = P.OnnxPredictor().step(k=k, state=st, action=aid, world="dungeon",
                                       sem=_dungeon.semantics(aid))
        check("无 v4 时 payload 不出现 readout_next",
              pred2 is None or "readout_next" not in (pred2.payload or {}))
    finally:
        tr.V4_DIR = old
    k.close()


def main() -> int:
    for fn in (test_manifest_params, test_readout_next, test_step_payload_and_ledger):
        fn()
    print(f"\nv356 交接①manifest 参数 + ②readout_next 台账: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
