#!/usr/bin/env python3
"""v258 · 审查修复回归：世界嵌入零平面 / newcell 联合分布方向 / 夜班单次 calib / LOWO 配对。

四条都对应 2026-12-04 审查确认的问题：
  ① model._retina 对 gid<0 必须逐样本置零（不能映射成 world 0）；
  ② eval_placement.newcell_joint 的展平索引必须与 tgt=ty*sz+tx 同序（y 为行）；
  ③ sleep._reconcile 每夜只调用一次 calib.run；
  ④ bench_gate.lowo_summary 在“有/无 exante”混跑时不得因长度不一致崩溃。

运行：training/.venv311/bin/python tests/test_v258_review_fixes.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "training/trace"))
sys.path.insert(0, str(ROOT / "training/trace/scripts"))

import torch  # noqa: E402

from mk.kernel import MiniKernel            # noqa: E402
from mk import sleep, calib, surprise       # noqa: E402
from trace_p1.model import W                # noqa: E402
from eval_placement import newcell_joint    # noqa: E402
from bench_gate import lowo_summary         # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail else ""))


def test_retina_zero_plane():
    m = W(n_types=10).eval()
    with torch.no_grad():
        m.wemb.weight.copy_(torch.arange(24 * 8).reshape(24, 8).float())
    s = torch.zeros(2, 12, 15)
    s[:, :, 0] = 1.0
    s[:, :, 10] = 0.5
    mask = torch.ones(2, 12)
    g = torch.zeros(2, 3, 15, 15)
    ret = m._retina(s, mask, g, torch.tensor([0, -1]))
    e = ret[:, 3:, 0, 0]
    check("gid=-1 的嵌入为零平面", bool(torch.allclose(e[1], torch.zeros(8))), e[1].tolist())
    check("gid=0 的嵌入为 wemb(0)", torch.equal(e[0], m.wemb.weight[0]))
    # 全 -1 与槽位回退分支也必须一致
    e2 = m._retina(s, mask, g, torch.tensor([-1, -1]))[:, 3:, 0, 0]
    check("全 -1 时整批零平面", bool(torch.allclose(e2, torch.zeros(2, 8))))
    e3 = m._retina(s, mask, None, torch.tensor([0, -1]))[:, 3:, 0, 0]
    check("无 g 分支：gid=-1 零平面", bool(torch.allclose(e3[1], torch.zeros(8))))


def test_newcell_joint_order():
    szv = 4
    ax = torch.zeros(1, 29)
    ax[0, 2] = 10.0          # x = 2
    ay = torch.zeros(1, 29)
    ay[0, 1] = 10.0          # y = 1
    joint = newcell_joint(ax[:, :szv], ay[:, :szv])
    tgt = 1 * szv + 2        # ty*sz + tx
    check("newcell 联合分布索引与 tgt 同序", int(joint.argmax(-1)) == tgt,
          f"argmax={int(joint.argmax(-1))} tgt={tgt}")


def _seed_predictions(k, n=24):
    for i in range(n):
        k.db.execute(
            "INSERT INTO prediction(id,claim,category,basis,horizon,falsifier,"
            "confidence,status,settled_at,created_at) VALUES"
            "(?,?,?,'[]','2026-12-01','evidence',?,?,'2026-12-02','2026-11-30')",
            (f"p{i}", f"c{i}", "s_world", 0.8, "hit" if i % 2 else "miss"))


def test_night_calib_once():
    k = MiniKernel(":memory:")
    _seed_predictions(k)
    calls = {"run": 0, "surprise": 0}
    orig_run, orig_rec = calib.run, surprise.reconcile

    def run_once(_k):
        calls["run"] += 1
        return {"n": 24, "brier": 0.2, "ece": 0.05}

    def rec_once(_k):
        calls["surprise"] += 1
        return {"n": 24, "brier": 0.2, "ece": 0.05}

    calib.run, surprise.reconcile = run_once, rec_once
    try:
        out = sleep.night_tick(k, 1)
    finally:
        calib.run, surprise.reconcile = orig_run, orig_rec
    check("夜班 calib.run 只调用一次", calls["run"] == 1, calls)
    check("夜班 surprise.reconcile 只调用一次", calls["surprise"] == 1, calls)
    check("calib 结果仍写入输出", out.get("calib", {}).get("n") == 24, out.get("calib"))
    k.close()


def test_eval_gate_tied_to_model_sha():
    """degraded 裁决只能封锁它评估过的那份权重（换模型后旧裁决失效）。"""
    from mk import shadow as S
    from mk.trace_runtime import TraceRuntime, sha256

    rt = TraceRuntime()
    if not rt.path.exists():
        check("eval 裁决 sha 绑定（模型缺失跳过）", True)
        return
    orig = TraceRuntime.eval
    try:
        TraceRuntime.eval = lambda self: {"ok": False, "model_sha256": "deadbeef"}
        check("别的权重的 degraded 不封锁台账", S._eval_ok(None) is True)
        TraceRuntime.eval = lambda self: {"ok": False,
                                          "model_sha256": sha256(rt.path)}
        check("本权重的 degraded 封锁台账", S._eval_ok(None) is False)
        TraceRuntime.eval = lambda self: {}
        check("无裁决 → 信任（部署默认）", S._eval_ok(None) is True)
    finally:
        TraceRuntime.eval = orig


def test_lowo_mixed_reports():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for sd, has_e in ((0, True), (1, False)):
            d = root / "lowo0" / f"s{sd}"
            d.mkdir(parents=True)
            so = {"auc_5f": 0.8, "auc_8f": 0.83,
                  "lowo_held_out_auc_5f": 0.5 + 0.02 * sd,
                  "lowo_held_out_auc_8f": 0.6 + 0.02 * sd}
            if has_e:
                so.update({"auc_exante8": 0.81,
                           "lowo_held_out_auc_exante8": 0.62,
                           "auc_exante9": 0.82,
                           "lowo_held_out_auc_exante9": 0.63})
            (d / "report.json").write_text(
                json.dumps({"second_order": so}), encoding="utf-8")
        out = lowo_summary(root, n_seeds=2)
    check("混合有无 exante 的 report 不崩", out.get("n_runs") == 2, out.get("n_runs"))
    check("exante8 均值只统计有该字段的 run",
          out.get("held_out_within_exante8_mean") == 0.62,
          out.get("held_out_within_exante8_mean"))
    check("5f 均值仍是两次 run", out.get("held_out_within_5f_mean") == 0.51,
          out.get("held_out_within_5f_mean"))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"\n─── {name} ───")
            try:
                fn()
            except Exception as e:              # noqa: BLE001
                import traceback
                FAIL.append(name)
                print(f"ERROR | {name}: {e}")
                traceback.print_exc()
    print(f"\n{'=' * 56}")
    print(f"{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", "、".join(FAIL))
    sys.exit(1 if FAIL else 0)
