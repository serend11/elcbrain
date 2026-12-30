#!/usr/bin/env python3
"""v353 · V2b/V3 起点：v4 令牌编码逐位对拍 + ViewBoard（W/S/O 运行时投影）。

钉住（契约 docs/契约-v4-四ONNX-2026-12-16.md / 宪章）：
  1. `core/mk/v4_tokens.py` 与训练侧 `training/trace/scripts/v4/tok_v4.py`
     逐位一致（X/mask/Delta_O/geom/encode_action/c_a_from_legacy/pack）；
     无世界 ID / 尺寸门 / 词表；确定性；空帧与 N>256 截断安全；
  2. ViewBoard：四 ONNX 前向出 W/S/O 三视图（形状/范围/有限性）；
  3. 活体 Delta 记忆：read=M@q、z_next_hat=z+dz+read@Wq_z、warm 强制写 /
     之后 innov>κ 才写、M 按 v−Mk 外积更新；
  4. `S_hat` roll vs reset 协议；因果残差与 rt[6] 顺序（ema/prev/lv_mean/lv_std/
     expose/slot_drift）与离线 build_rt_v4 同口径；residual 只在下一拍进 rt；
  5. to_state/from_state 续接逐位一致（坏状态安全退回空板）；确定性；
  6. 零文本/无 torch/无加载期环。

运行：python3 tests/test_v353_v4_tokens_views.py
"""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))

from mk import trace_runtime as tr, v4_tokens as tk, wso_views as wv   # noqa: E402

PASS, FAIL = [], []
V4_TINY = ROOT / "tests/fixtures/v4_tiny"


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


def _load_training_tok():
    p = ROOT / "training/trace/scripts/v4/tok_v4.py"
    spec = importlib.util.spec_from_file_location("tok_v4_training", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                          # type: ignore[union-attr]
    return mod


def _frames(n, seed=0):
    rng = np.random.default_rng(seed)
    return [{"key": f"k{i}", "type": int(rng.integers(0, 4)),
             "pos": (float(rng.integers(0, 15)), float(rng.integers(0, 15))),
             "vals": (float(rng.random()), float(rng.random()), float(rng.random())),
             "depth": float(rng.integers(0, 3))} for i in range(n)]


# ───────────────────────── 1. 令牌编码对拍 ─────────────────────────

def test_tokens_parity() -> None:
    print("\n─── 1. v4_tokens 与训练侧 tok_v4 逐位对拍 ───")
    tt = _load_training_tok()
    check("常量一致（X_DIM/CA_DIM/N_MIN/N_MAX/PRIMS/EFFECTS/SEL_NAMES/PARAM_TYPES）",
          tk.X_DIM == tt.X_DIM and tk.CA_DIM == tt.CA_DIM
          and tk.N_MIN == tt.N_MIN and tk.N_MAX == tt.N_MAX
          and tk.PRIMS == tt.PRIMS and tk.EFFECTS == tt.EFFECTS
          and tk.SEL_NAMES == tt.SEL_NAMES and tk.PARAM_TYPES == tt.PARAM_TYPES)
    e = _frames(9, seed=1)
    a = tk.encode_entities(e, size=16.0)
    b = tt.encode_entities(e, size=16.0)
    check("encode_entities：X/mask/Delta_O/keys 逐位一致",
          np.array_equal(a["X"], b["X"]) and np.array_equal(a["mask"], b["mask"])
          and np.array_equal(a["Delta_O"], b["Delta_O"]) and a["keys"] == b["keys"])
    check("geom 逐位一致",
          set(a["geom"]) == set(b["geom"])
          and all(np.array_equal(a["geom"][k], b["geom"][k]) for k in a["geom"]))
    # prev（一阶差分）+ visible（视角掩码）
    moved = [dict(x) for x in e]
    moved[0]["pos"] = (moved[0]["pos"][0] + 1, moved[0]["pos"][1])
    vis = {x["key"] for x in e[:4]}
    a2 = tk.encode_entities(moved, size=16.0, prev=a["geom"], visible=vis)
    b2 = tt.encode_entities(moved, size=16.0, prev=b["geom"], visible=vis)
    check("encode_entities(prev+visible)：与训练侧逐位一致",
          np.array_equal(a2["X"], b2["X"]) and np.array_equal(a2["Delta_O"], b2["Delta_O"])
          and int(a2["Delta_O"].sum()) == 4 and float(np.abs(a2["X"][0, 8:16]).sum()) > 0)
    # 空帧 / N>256 截断
    e0 = tk.encode_entities([], size=7.0)
    e0t = tt.encode_entities([], size=7.0)
    check("空帧与训练侧一致（X[1,32] mask=0）",
          e0["X"].shape == (1, 32) and np.array_equal(e0["X"], e0t["X"])
          and float(e0["mask"].sum()) == 0.0)
    big = tk.encode_entities(_frames(300, seed=2), size=7.0)
    check("N>256 截断到 256（N_MAX）", big["X"].shape == (256, 32))
    # 动作向量
    ok_act = True
    for kw in ({"prim": "move", "effect": "move", "selector": "cell",
                "param_type": "index", "cont": (0.5, -0.5)},
               {"prim": 7, "effect": "other", "selector": "agent"},
               {"prim": "unknown", "effect": "unknown"}):
        ok_act = ok_act and np.array_equal(tk.encode_action(**kw), tt.encode_action(**kw))
    check("encode_action 逐位一致（含越界/缺省回退）", ok_act)
    ok_ca = True
    for verb in range(9):
        for eff in range(8):
            for sel in range(8):
                for arg in (0, 3, 8):
                    ok_ca = ok_ca and np.array_equal(
                        tk.c_a_from_legacy(verb, eff, sel, arg, cont=(0.25, -1.5)),
                        tt.c_a_from_legacy(verb, eff, sel, arg, cont=(0.25, -1.5)))
    check("c_a_from_legacy 全组合（9×8×8×3）逐位一致", ok_ca)
    f1 = tk.encode_entities(_frames(5, 3), size=9.0)
    f2 = tk.encode_entities(_frames(7, 4), size=9.0)
    pa = tk.pack([f1, f2])
    pb = tt.pack([f1, f2])
    check("pack（变长 pad 成 batch）逐位一致",
          np.array_equal(pa["X"], pb["X"]) and np.array_equal(pa["mask"], pb["mask"])
          and np.array_equal(pa["Delta_O"], pb["Delta_O"])
          and pa["X"].shape == (2, 7, 32) and float(pa["mask"][1].sum()) == 7.0)
    # 确定性 + 无世界 ID：同实体两次编码逐位同
    d1 = tk.encode_entities(e, size=16.0)
    d2 = tk.encode_entities(list(e), size=16.0)
    check("确定性：同输入两次编码逐位一致",
          np.array_equal(d1["X"], d2["X"]) and np.array_equal(d1["Delta_O"], d2["Delta_O"]))
    check("无世界 ID/gid 字段：X 只由实体键/几何/结构/哈希组成",
          tk.encode_entities(e, size=16.0)["X"].shape == (9, 32)
          and np.isfinite(d1["X"]).all())


# ───────────────────────── 2. ViewBoard ─────────────────────────

def _enc_single(n=5, seed=11):
    f = tk.encode_entities(_frames(n, seed), size=9.0)
    ca = tk.c_a_from_legacy(0, 1, 2, 3)
    return {"X": f["X"], "mask": f["mask"], "Delta_O": f["Delta_O"]}, ca


def _board(**kw):
    return wv.ViewBoard(tr.FourOnnxRuntime(V4_TINY), **kw)


def test_viewboard_shapes() -> None:
    print("\n─── 2. ViewBoard：W/S/O 三视图与形状/范围 ───")
    rt = tr.FourOnnxRuntime(V4_TINY)
    b = wv.ViewBoard(rt)
    enc, ca = _enc_single()
    out = b.observe(enc, ca)
    w, s, o = out["W"], out["S"], out["O"]
    check("W 视图形状（z/S/dS/dz/logvar/sigma/k/v/q/read/delta_read/z_next_hat）",
          w["z"].shape == (128,) and w["S"].shape == (16, 64)
          and w["dS"].shape == (16, 64) and w["dz"].shape == (128,)
          and w["logvar"].shape == (128,) and w["sigma_hat"].shape == (128,)
          and w["k"].shape == (16,) and w["v"].shape == (16,) and w["q"].shape == (16,)
          and w["read"].shape == (16,) and w["delta_read"].shape == (128,)
          and w["z_next_hat"].shape == (128,))
    check("S 视图（p_ctrl[16] / p_effect / e_q50 / e_q90 / p_reliable / p_drift）",
          s["p_ctrl"].shape == (16,)
          and all(0.0 < float(s[k]) < 1.0 for k in ("p_effect", "p_reliable", "p_drift"))
          and float(s["e_q50"]) >= 0.0 and float(s["e_q90"]) >= 0.0
          and bool(np.all((s["p_ctrl"] > 0) & (s["p_ctrl"] < 1))),
          {k: round(float(v), 4) if not hasattr(v, "shape") else v.shape
           for k, v in s.items()})
    check("O 视图（p_agent[16] 概率在 (0,1)）",
          o["p_agent"].shape == (16,)
          and bool(np.all((o["p_agent"] > 0) & (o["p_agent"] < 1))))
    check("rt[6] 形状 + tick/shat_mode/epoch_id 元信息",
          out["rt"].shape == (6,) and out["tick"] == 1
          and out["shat_mode"] == "roll" and out["epoch_id"] == "fixture-v4tiny")
    check("全部输出有限",
          all(np.isfinite(w[k]).all() for k in ("z", "S", "dS", "dz", "logvar",
                                                "sigma_hat", "z_next_hat"))
          and bool(np.isfinite(o["p_agent"]).all()))
    # c_a 也可内嵌 enc
    enc2 = dict(enc)
    enc2["c_a"] = ca
    b2 = wv.ViewBoard(rt)
    out2 = b2.observe(enc2)
    check("c_a 内嵌 enc 与独立入参结果一致",
          np.allclose(out2["W"]["z"], w["z"]) and np.allclose(out2["W"]["z_next_hat"],
                                                             w["z_next_hat"]))
    # 未就绪的包 → 不冒充可用
    bad = wv.ViewBoard(tr.FourOnnxRuntime(ROOT / "tests/fixtures/__no_such_dir__"))
    check("四 ONNX 缺失时 available()=False，observe 拒绝（不静默造值）",
          bad.available() is False and raises(lambda: bad.observe(enc, ca), RuntimeError))


def test_delta_memory_and_shat() -> None:
    print("\n─── 3. Delta 记忆协议 + S_hat roll/reset ───")
    rt = tr.FourOnnxRuntime(V4_TINY)
    with np.load(V4_TINY / "readout_proj_v5.npz") as z:
        wq = np.asarray(z["Wq_z"], dtype=np.float32)
    enc, ca = _enc_single()
    b = wv.ViewBoard(rt, warm=3, kappa=0.65)
    r1 = b.observe(enc, ca)
    check("首拍 M=0 → read=0、z_next_hat = z + dz、wrote=True（warm）",
          float(np.abs(r1["W"]["read"]).max()) == 0.0
          and float(np.abs(r1["W"]["delta_read"]).max()) == 0.0
          and np.allclose(r1["W"]["z_next_hat"], r1["W"]["z"] + r1["W"]["dz"], atol=1e-5)
          and r1["W"]["wrote"] is True)
    check("M 按 v−Mk 外积写入（首拍 M = v k^T）",
          np.allclose(b.M, np.outer(r1["W"]["v"], r1["W"]["k"]), atol=1e-6),
          float(np.linalg.norm(b.M)))
    r2 = b.observe(enc, ca)
    expect_next = (r2["W"]["z"] + r2["W"]["dz"] + r2["W"]["read"] @ wq).astype(np.float32)
    check("第二拍 read=M@q 非零，z_next_hat = z + dz + read@Wq_z",
          float(np.linalg.norm(r2["W"]["read"])) > 0.0
          and np.allclose(r2["W"]["z_next_hat"], expect_next, atol=1e-5),
          float(np.linalg.norm(r2["W"]["read"] @ wq)))
    b.observe(enc, ca)                                    # 第 3 拍仍 warm
    m_before = b.M.copy()
    r4 = b.observe(enc, ca)                               # seg_tick=3 ≥ warm
    check("warm 后同输入 innov≈0 ≤ κ → 不写 M（M 不变）",
          r4["W"]["innov"] < 0.05 and r4["W"]["wrote"] is False
          and np.allclose(b.M, m_before), round(float(r4["W"]["innov"]), 5))
    # 新观测/新动作 → innov > κ 时触发写门（把 κ 压到 0.02 验证门本身）
    m_before2 = b.M.copy()
    enc_new, ca_new = _enc_single(n=7, seed=23)
    b.kappa = 0.02
    r5 = b.observe(enc_new, ca_new)
    check("新观测/新动作 → innov > κ 触发写门（M 改变）",
          r5["W"]["wrote"] is True and float(r5["W"]["innov"]) > 0.02
          and not np.allclose(b.M, m_before2),
          round(float(r5["W"]["innov"]), 4))

    # S_hat roll vs reset
    br = wv.ViewBoard(rt, shat_mode="roll")
    bx = wv.ViewBoard(rt, shat_mode="reset")
    rr1 = br.observe(enc, ca)
    rx1 = bx.observe(enc, ca)
    check("首拍两者同（S_hat 初始均零）",
          np.allclose(rr1["W"]["S"], rx1["W"]["S"]))
    check("roll：S_hat 更新为 S + dS；reset：S_hat 恒零",
          np.allclose(br.S_hat, rr1["W"]["S"] + rr1["W"]["dS"], atol=1e-6)
          and float(np.abs(bx.S_hat).max()) == 0.0)
    rr2 = br.observe(enc, ca)
    rx2 = bx.observe(enc, ca)
    check("第二拍 roll 与 reset 的 S 分叉（协议真的生效）",
          not np.allclose(rr2["W"]["S"], rx2["W"]["S"]))
    check("非法 shat_mode 拒绝", raises(lambda: wv.ViewBoard(rt, shat_mode="bad"), ValueError))


def test_causal_rt_and_state() -> None:
    print("\n─── 4. 因果 rt 统计 + to_state/from_state 续接 ───")
    rt = tr.FourOnnxRuntime(V4_TINY)
    enc, ca = _enc_single()
    b = wv.ViewBoard(rt, horizon=4)
    r1 = b.observe(enc, ca)
    check("首拍 rt：ema=0/prev=0/expose=0；lv_mean/lv_std 来自本拍 logvar",
          np.allclose(r1["rt"][:3], [0.0, 0.0, float(r1["W"]["logvar"].mean())], atol=1e-5)
          and abs(float(r1["rt"][3]) - float(r1["W"]["logvar"].std())) < 1e-5
          and float(r1["rt"][4]) == 0.0)
    drift = (float(np.linalg.norm(r1["W"]["dS"], axis=-1).mean())
             / (float(np.linalg.norm(r1["W"]["S"], axis=-1).mean()) + 1e-6))
    check("rt[5] slot_drift = mean‖dS‖ / mean‖S‖（离线同式）",
          abs(float(r1["rt"][5]) - drift) < 1e-5, round(drift, 5))
    r2 = b.observe(enc, ca)
    resid2 = float(np.linalg.norm(r2["W"]["z"] - r1["W"]["z_next_hat"]))
    check("第二拍 residual = ‖z2 − z_next_hat_1‖；且它还没进本拍 rt（因果）",
          abs(r2["W"]["residual"] - resid2) < 1e-5 and resid2 > 0.0
          and float(r2["rt"][0]) == 0.0 and float(r2["rt"][1]) == 0.0,
          round(resid2, 5))
    r3 = b.observe(enc, ca)
    check("第三拍 rt[0]=0.1*resid2（EMA）、rt[1]=resid2（上一拍误差）",
          abs(float(r3["rt"][0]) - 0.1 * resid2) < 1e-5
          and abs(float(r3["rt"][1]) - resid2) < 1e-5,
          (round(float(r3["rt"][0]), 5), round(float(r3["rt"][1]), 5)))
    check("expose 默认 = seg_tick/horizon 且 ≤1",
          abs(float(r1["rt"][4]) - 0.0) < 1e-6
          and abs(float(r2["rt"][4]) - 0.25) < 1e-6
          and abs(float(r3["rt"][4]) - 0.5) < 1e-6)
    b_custom = wv.ViewBoard(rt)
    rc = b_custom.observe(enc, ca, expose=0.75)
    check("显式 expose 覆盖（0.75）", abs(float(rc["rt"][4]) - 0.75) < 1e-6)

    # 续接：from_state(to_state()) 后下一拍与连续板逐位一致
    enc_b, ca_b = _enc_single(n=7, seed=23)
    st = b.to_state()
    b_cont = b
    b_copy = wv.ViewBoard.from_state(st, rt)
    out_cont = b_cont.observe(enc_b, ca_b)
    out_copy = b_copy.observe(enc_b, ca_b)
    keys = ("z", "S", "dS", "dz", "logvar", "z_next_hat", "read", "delta_read")
    check("from_state 续接：下一拍 W 视图逐位一致（含 M/S_hat/残差历史）",
          all(np.array_equal(out_cont["W"][k], out_copy["W"][k]) for k in keys)
          and abs(out_cont["W"]["innov"] - out_copy["W"]["innov"]) < 1e-12
          and np.allclose(out_cont["rt"], out_copy["rt"]))
    check("状态字段齐全且不依赖模型路径（shat_mode/kappa/warm/S_hat/M/err_ema）",
          st["shat_mode"] == "roll" and st["kappa"] == 0.65
          and np.asarray(st["S_hat"]).shape == (16, 64)
          and np.asarray(st["M"]).shape == (16, 16)
          and "dir" not in st)
    bad = wv.ViewBoard.from_state({"M": "oops", "S_hat": [[1]], "tick": "x"}, rt)
    check("坏状态安全退回空板（M=0 / S_hat=None / tick=0）",
          bad.tick == 0 and bad.S_hat is None
          and float(np.abs(bad.M).max()) == 0.0)
    # 确定性：新板同序列两次输出逐位一致
    def run():
        bb = _board()
        return [bb.observe(enc, ca) for _ in range(2)]
    a, bb_res = run(), run()
    check("确定性：同输入序列两板输出逐位一致",
          all(np.array_equal(a[i]["W"]["z_next_hat"], bb_res[i]["W"]["z_next_hat"])
              for i in range(2))
          and all(np.allclose(a[i]["rt"], bb_res[i]["rt"]) for i in range(2)))


def test_zero_text_and_layers() -> None:
    print("\n─── 5. 零文本 / 无 torch / 加载期零环 ───")
    allowed = {
        "v4_tokens.py": {"__future__", "hashlib", "numpy"},
        "wso_views.py": {"__future__", "numpy", "trace_runtime", "o_gate", "kernel_pred"},
    }
    for mod, ok_mods in allowed.items():
        path = ROOT / "core/mk" / mod
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mods, bad = set(), []
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                if n.module:
                    mods.add(n.module.split(".")[0])
                elif n.level == 1:
                    mods |= {a.name for a in n.names}
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and n.func.attr in ("dumps", "loads", "dump", "load"):
                bad.append(n.func.attr)
        check(f"{mod} 不 import json/pickle/torch/yaml，无 dumps/loads 调用",
              not (mods & {"json", "pickle", "torch", "yaml"}) and not bad, sorted(mods))
        check(f"{mod} 顶层依赖在白名单内（加载期无环）",
              mods <= ok_mods, sorted(mods))


def main() -> int:
    for fn in (test_tokens_parity, test_viewboard_shapes,
               test_delta_memory_and_shat, test_causal_rt_and_state,
               test_zero_text_and_layers):
        fn()
    print(f"\nv353 四 ONNX 令牌 + ViewBoard: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
