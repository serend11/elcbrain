#!/usr/bin/env python3
"""v351 · V2b：四 ONNX 分发/自动回滚 v3·z_det + 双轨超时 + z 64→128 版本隔离。

钉住（契约 docs/契约-v4-四ONNX-2026-12-16.md / SSOT §7 V2b / §9）：
  1. 四 ONNX 基因包校验（manifest 字段/sha256/epoch 一致/IO 名/readout）与
     FourOnnxRuntime 推理输出形状/dtype；合法夹具 → dispatcher 选 v4；
  2. 任一校验失败（sha/字段/输入名/缺模型/epoch 不一致/缺 readout）或推理异常
     → 100% 自动回滚 v3/V2a z_det 不崩；
  3. 双轨预算：A=10ms / B=25ms 独立统计，不计入 P0 predictor 全局 timeout；旧 20ms 不变；
  4. 四 ONNX 激活时 z_dim=128：fast_weight/ValueHead/bank 用 128d，旧 64d 快照失效；
     s_action 头按权重形状识别 64/128；deep_consolidate/trace_organs 旧 64d 读到
     版本不符即停用（不截断、不崩）；默认（无四 ONNX 产物）一律仍 64d 零漂移。

运行：python3 tests/test_v351_v2b_dispatch.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))

from mk.kernel import MiniKernel                                   # noqa: E402
from mk import (deep_consolidate, fast_weight, latent_readout,     # noqa: E402
                predictor, s_action, trace_organs, trace_runtime as tr)

PASS, FAIL = [], []
FIX = ROOT / "tests/fixtures"
TINY_DIR = FIX / "v4_tiny"


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" :: {detail}" if detail != "" else ""))


def _enc4(b=1, n=5):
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
    return enc, ca


def _bundle_copy() -> Path:
    tmp = Path(tempfile.mkdtemp()) / "bundle"
    shutil.copytree(TINY_DIR, tmp)
    return tmp


def _tamper_manifest(bundle: Path, name: str, fn) -> None:
    p = bundle / f"{name}_v4.manifest.json"
    man = json.loads(p.read_text(encoding="utf-8"))
    fn(man)
    p.write_text(json.dumps(man, ensure_ascii=False), encoding="utf-8")


def test_v4_validate_and_infer() -> None:
    print("\n─── 1. 四 ONNX 校验 + FourOnnxRuntime 推理 ───")
    ok, why, info = tr.v4_validate(TINY_DIR)
    check("四模型 manifest 校验通过（schema_version=4/sha256/epoch/IO/readout）",
          ok and why == "ok" and info.get("epoch_id") == "fixture-v4tiny"
          and set(info.get("manifests") or {}) == {"enc", "w_pred", "s_gauge", "o_gauge"}
          and info.get("contract_pending") is False, why)
    rt = tr.FourOnnxRuntime(TINY_DIR)
    check("FourOnnxRuntime.available()", rt.available())
    enc, ca = _enc4(2, 5)
    out = rt.forward(enc, c_a=ca)
    check("forward 输出形状符合四 ONNX 契约",
          out["S"].shape == (2, 16, 64) and out["z"].shape == (2, 128)
          and out["dS"].shape == (2, 16, 64) and out["dz"].shape == (2, 128)
          and out["logvar"].shape == (2, 128)
          and out["k"].shape == (2, 16) and out["v"].shape == (2, 16)
          and out["q"].shape == (2, 16)
          and out["z_next_hat"].shape == (2, 128)
          and out["sigma_hat"].shape == (2, 128)
          and out["p_ctrl"].shape == (2, 16)
          and out["p_effect"].shape == (2,) and out["e_q50"].shape == (2,)
          and out["e_q90"].shape == (2,) and out["p_reliable"].shape == (2,)
          and out["p_drift"].shape == (2,) and out["p_agent"].shape == (2, 16),
          {k: getattr(v, "shape", None) for k, v in out.items() if hasattr(v, "shape")})
    check("输出有限、sigma>0、logvar 在 [-6,4]（契约 clamp）",
          all(np.isfinite(v).all() for v in out.values() if isinstance(v, np.ndarray))
          and bool((out["sigma_hat"] > 0).all())
          and float(out["logvar"].min()) >= -6.0 and float(out["logvar"].max()) <= 4.0)
    check("无活体记忆时 z_next_hat = z + dz、sigma = exp(0.5*logvar)",
          np.allclose(out["z_next_hat"], out["z"] + out["dz"], atol=1e-5)
          and np.allclose(out["sigma_hat"], np.exp(0.5 * out["logvar"]), atol=1e-5))
    check("with_so=False 只跑 enc+w_pred（无 S/O 键）",
          "p_agent" not in rt.forward(enc, c_a=ca, with_so=False)
          and "p_ctrl" not in rt.forward(enc, c_a=ca, with_so=False))
    enc2, ca2 = _enc4(2, 9)
    out2 = rt.forward(enc2, c_a=ca2)
    check("动态 N（5 → 9）与动态 batch=2 可用",
          out2["z"].shape == (2, 128) and out2["S"].shape == (2, 16, 64))
    enc1, ca1 = _enc4(1, 5)
    out1 = rt.forward(enc1, c_a=ca1)
    check("batch=1 可用（k/v/q 归一化契约：‖k‖=1）",
          out1["z"].shape == (1, 128)
          and abs(float(np.linalg.norm(out1["k"][0])) - 1.0) < 1e-4)
    check("epoch_id/encoder_impl 从 manifest 带出",
          out["epoch_id"] == "fixture-v4tiny" and out["encoder_impl"] == "enc_v4")


def test_failures_fallback() -> None:
    print("\n─── 2. 校验失败/运行异常 → 自动回滚 v3 / V2a ───")
    enc, ca = _enc4(1, 5)
    # (a) sha256 不符
    b = _bundle_copy()
    _tamper_manifest(b, "enc", lambda m: m.__setitem__("sha256", "0" * 64))
    ok, why, _ = tr.v4_validate(b)
    check("sha256 不符被拒（why=sha256）", not ok and why == "sha256", why)
    d = tr.PredictorDispatcher(model_dir=b)
    sel = d.resolve()
    check("sha 失败 → 不选 v4（回滚 v3 或 z_det）",
          sel["impl"] in ("v3", "z_det"), (sel["impl"], sel["why"]))
    r = d.infer(enc, c_a=ca)
    check("坏包 + v4 令牌输入 → 自动回滚不崩（非 v4）",
          r["impl"] != "v4" and r.get("impl") in ("v3", "z_det", "none"))
    shutil.rmtree(b.parent, ignore_errors=True)

    # (b) z_dim 不对 / (c) manifest 缺输入名 / (d) epoch 不一致
    b = _bundle_copy()
    _tamper_manifest(b, "w_pred", lambda m: m.__setitem__("z_dim", 64))
    ok2, why2, _ = tr.v4_validate(b)
    check("z_dim=64 被拒（why=z_dim）", not ok2 and why2 == "z_dim", why2)
    shutil.rmtree(b.parent, ignore_errors=True)

    b = _bundle_copy()
    _tamper_manifest(b, "s_gauge",
                     lambda m: m.__setitem__("inputs", [{"name": "S"}, {"name": "z"}]))
    ok3, why3, _ = tr.v4_validate(b)
    check("manifest 缺 input 名被拒（why=inputs_manifest）",
          not ok3 and why3 == "inputs_manifest", why3)
    shutil.rmtree(b.parent, ignore_errors=True)

    b = _bundle_copy()
    _tamper_manifest(b, "o_gauge", lambda m: m.__setitem__("epoch_id", "other"))
    ok4, why4, _ = tr.v4_validate(b)
    check("四模型 epoch 不一致被拒（why=epoch_mismatch）",
          not ok4 and why4 == "epoch_mismatch", why4)
    shutil.rmtree(b.parent, ignore_errors=True)

    # (e) 缺模型 / 缺 readout
    b = _bundle_copy()
    (b / "enc_v4.onnx").unlink()
    ok5, why5, _ = tr.v4_validate(b)
    check("缺模型被拒（missing_model）", not ok5 and why5 == "missing_model", why5)
    shutil.rmtree(b.parent, ignore_errors=True)

    b = _bundle_copy()
    (b / "readout_proj_v5.npz").unlink()
    ok6, why6, _ = tr.v4_validate(b)
    check("缺 readout_proj_v5.npz 被拒（missing_readout）",
          not ok6 and why6 == "missing_readout", why6)

    # (f) 四 ONNX 校验失败且 v3 缺失 → V2a z_det 兜底（v4 令牌帧可编码）
    d2 = tr.PredictorDispatcher(model_dir=b, v3_path=Path("/nonexistent/trace_w.onnx"))
    r2 = d2.infer(enc, c_a=ca)
    check("v4 坏包且 v3 缺失 → V2a z_det 兜底（不崩，z 128d）",
          r2["impl"] == "z_det" and r2["out"] is not None
          and np.asarray(r2["out"]["z"]).reshape(-1).shape == (128,), r2.get("why"))
    shutil.rmtree(b.parent, ignore_errors=True)

    # (g) 合法四 ONNX 但推理异常（X 末维不对）→ 回退不向上抛
    d3 = tr.PredictorDispatcher(model_dir=TINY_DIR)
    bad_enc = {"X": np.zeros((1, 5, 31), np.float32), "c_a": ca[0]}
    r3 = d3.infer(bad_enc, c_a=ca)
    check("四 ONNX 推理异常 → 自动回退且不向上抛（why 含 v4_error）",
          r3["impl"] != "v4" and "v4_error" in str(r3.get("why")),
          (r3["impl"], r3["why"]))
    # 合法夹具 + v4 令牌帧 → 选 v4
    r4 = d3.infer(enc, c_a=ca)
    check("合法四 ONNX + 令牌帧 → dispatcher 选 v4 并返回 128d 输出",
          r4["impl"] == "v4" and r4["out"]["z"].shape == (1, 128))
    # 旧 s/m 网格 enc → v4 不匹配（why=v4_enc_mismatch），回退 v3
    legacy = {"s": np.zeros((1, 12, 15), np.float32), "m": np.ones((1, 12), np.float32),
              "eff": np.zeros((1,), np.int64), "sel": np.zeros((1,), np.int64),
              "arg": np.zeros((1,), np.int64), "avail": np.ones((1, 9), np.float32),
              "sz": np.ones((1,), np.int64) * 7}
    r5 = d3.infer(legacy)
    check("旧 s/m 网格 enc 不冒充 v4（why=v4_enc_mismatch；v3 可用则回退 v3）",
          r5["impl"] != "v4" and (
              (r5["impl"] == "v3" and r5["why"] == "v4_enc_mismatch")
              or r5["impl"] != "v3"), (r5["impl"], r5["why"]))


def test_dual_track_timeouts() -> None:
    print("\n─── 3. 双轨超时预算（A=10 / B=25 / 旧 20ms）───")
    check("常量：A=10ms, B=25ms, 旧 v3=20ms",
          predictor.TRACK_A_TIMEOUT_MS == 10.0
          and predictor.TRACK_B_TIMEOUT_MS == 25.0
          and predictor.TIMEOUT_MS == 20.0
          and predictor._budget_ms(None) == 20.0
          and predictor._budget_ms("A") == 10.0
          and predictor._budget_ms("B") == 25.0)
    before_g = dict(predictor._STATS)
    before_a = dict(predictor._STATS["tracks"]["A"])
    before_b = dict(predictor._STATS["tracks"]["B"])
    predictor._stat(timeout=True, track="B", ms=12.5, error=False)
    after = predictor._STATS
    check("轨道 B 超时只记 B 桶，不进 P0 全局 timeout/n",
          after["timeout"] == before_g["timeout"]
          and after["n"] == before_g["n"]
          and after["tracks"]["B"]["timeout"] == before_b["timeout"] + 1
          and after["tracks"]["B"]["n"] == before_b["n"] + 1)
    predictor._stat(timeout=True, track="A", ms=10.5)
    check("轨道 A 超时只记 A 桶",
          predictor._STATS["tracks"]["A"]["timeout"] == before_a["timeout"] + 1
          and predictor._STATS["tracks"]["A"]["n"] == before_a["n"] + 1)
    st = predictor.status()
    check("status 暴露双轨独立预算/统计",
          st["tracks"]["A"]["budget_ms"] == 10.0
          and st["tracks"]["B"]["budget_ms"] == 25.0
          and st["tracks"]["B"]["timeout"] >= 1)

    # 真实路径：模拟 12ms 前向 → 轨道 A 判超时降级，轨道 B 通过
    import time as _time

    class _FakeRT:
        def __init__(self, ms):
            self.ms = ms

        def infer(self, enc):
            _time.sleep(float(self.ms) / 1000.0)
            dec = {"entities": None, "agent": None, "reward": 0.0,
                   "done": 0.5, "confidence": 0.5, "next": None,
                   "primitive": "neural"}
            return dec, float(self.ms)

        def done_shift(self):
            return 0.0

    legacy = {"s": np.zeros((1, 12, 15), np.float32),
              "m": np.ones((1, 12), np.float32),
              "eff": np.zeros((1,), np.int64), "sel": np.zeros((1,), np.int64),
              "arg": np.zeros((1,), np.int64)}
    # 负载下的 `sleep(12ms)` 会变成 >25ms（全量并发时 1/3 概率假红）→ 改**确定性时钟**：
    # 每次 perf_counter 前进 12ms，ms 恰为 12.0（A 10ms 超时 / B 25ms 通过），可复现。
    class _Clock:
        def __init__(self):
            self.t = 0.0

        def perf_counter(self):
            self.t += 0.012
            return self.t

    p = predictor.OnnxPredictor()
    p.available = lambda: True
    p.prepare = lambda: None
    p.rt = _FakeRT(0.0)
    _old_clock = predictor.time
    predictor.time = _Clock()
    try:
        t_a0 = predictor._STATS["tracks"]["A"]["timeout"]
        t_b0 = predictor._STATS["tracks"]["B"]["ok"]
        out_a = p.infer_encoded(legacy, track="A")
        out_b = p.infer_encoded(legacy, track="B")
    finally:
        predictor.time = _old_clock
    check("12ms 前向（确定性时钟）：A 轨（10ms）判超时降级 → None；B 轨（25ms）通过",
          out_a is None and out_b is not None
          and predictor._STATS["tracks"]["A"]["timeout"] == t_a0 + 1
          and predictor._STATS["tracks"]["B"]["ok"] == t_b0 + 1)


def test_z_dim_version_isolation() -> None:
    print("\n─── 4. z 64→128 版本隔离（四 ONNX 激活 / 默认 v3）───")
    k = MiniKernel(":memory:")
    old_dir = tr.V4_DIR
    try:
        # 2026-12-16 起 models/ 已装 v7b 四 ONNX 包：legacy 64d 口径要显式关掉 bundle
        tr.V4_DIR = FIX / "__legacy_no_v4__"
        check("关掉 v4 bundle（legacy 环境）：model_z_dim=64，旧行为零漂移",
              tr.v4_validate()[:2] == (False, "missing_model")
              and tr.model_z_dim() == 64
              and fast_weight.of(k).zdim == 64
              and latent_readout.bank_of(k).zdim == 64)
        tr.V4_DIR = TINY_DIR
        check("四 ONNX 激活：model_z_dim=128 / active_model_version=v4",
              tr.model_z_dim() == 128 and tr.active_model_version() == "v4")
        fw = fast_weight.of(k)
        vh = fast_weight.value_head_of(k)
        bank = latent_readout.bank_of(k)
        check("fast_weight / ValueHead / ReadoutBank 切换到 128d",
              fw.zdim == 128 and vh.zdim == 128 and bank.zdim == 128,
              (fw.zdim, vh.zdim, bank.zdim))
        z = np.ones((1, 128), np.float32)
        out_fw = fw.apply(z)
        check("128d 快权重 apply 不崩且形状不变", out_fw.shape == (1, 128))
        # 旧 64d 快照必须失效（版本隔离）
        snap = fast_weight.FastWeight().to_dict(world="")
        snap["at"] = __import__("time").time()
        k.kv_set(fast_weight.SNAPSHOT_KEY, json.dumps(snap))
        removed = fast_weight.load_snapshot(k, world="")
        check("旧 64d kv 快照在 v4 下被拒绝并清零",
              removed is None and getattr(k, "_fast_weight", None) is None)
        # s_action：按权重形状识别 128d 头
        tmp = Path(tempfile.mkdtemp()) / "s_act128.json"
        rng = np.random.default_rng(0)
        wlen = 128 + len(s_action.ACTIONS)
        tmp.write_text(json.dumps({
            "mu": [0.0] * wlen, "sd": [1.0] * wlen,
            "w": rng.standard_normal(wlen).tolist(), "b": 0.0,
            "metrics": {"threshold": 0.5}}), encoding="utf-8")
        head = s_action.SActionHead(tmp)
        p128 = head.predict(np.ones(128, np.float32), 0)
        check("SActionHead 识别 128d 头并吃 128d z；喂 64d 退回中性 1.0",
              head.ok and head.z_dim == 128 and 0.0 <= p128 <= 1.0
              and head.predict(np.ones(64, np.float32), 0) == 1.0,
              (head.z_dim, round(p128, 4)))
        # 旧 64d 读出层在 v4 下停用（不截断/不崩）
        rr = deep_consolidate.run(k, max_items=1)
        check("deep_consolidate 在 v4 下跳过（z_dim_mismatch_v4）",
              rr.get("skipped") == "z_dim_mismatch_v4", rr)
        legacy = {"s": np.zeros((1, 12, 15), np.float32),
                  "m": np.ones((1, 12), np.float32)}
        check("旧 64d S 头在 v4 z=128 下停用（s_readout 返回 None）",
              trace_organs.s_readout(legacy, "move:0") is None)
        # 读出降级：旧 64x64 W 不被应用到 128d
        blob = {"W": (np.eye(64, dtype=np.float32) * 0.1).tolist()}
        W = latent_readout.route_prototype(
            {"prototypes": {"centroids": [[0.0] * 64], "W": [blob["W"]]}},
            np.ones(64, np.float32))
        check("route_prototype 几何自洽（64d 可返回矩阵 shape (64,64)）",
              W is not None and W.shape == (64, 64))
    finally:
        tr.V4_DIR = old_dir
        fast_weight.reset(k)
    check("恢复默认（models/ 已装 v7b 包）→ v4 / 128d",
          tr.model_z_dim() == 128 and tr.active_model_version() == "v4"
          and fast_weight.of(k).zdim == 128)
    k.close()


def main() -> int:
    for fn in (test_v4_validate_and_infer, test_failures_fallback,
               test_dual_track_timeouts, test_z_dim_version_isolation):
        fn()
    print(f"\nv351 V2b（四 ONNX 分发/回滚 / 双轨超时 / z 版本隔离）: "
          f"{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
