#!/usr/bin/env python3
"""v262 · 快权重/夜班读出的运行时消费者（刀2 读侧 + 刀3 加载器 + L2-Init）。

钉住：
  1. 默认全关（kv 0）→ Prediction 与 payload **逐位同旧行为**；
  2. 修正为零（冷启动 / 无版本 / 零矩阵）→ 逐位不变，即使开关打开；
  3. 刀2：delta≠0 且 `fast_weight.apply=1` → entities/reward/done 真的变；
  4. 刀3：`deep_consolidate.apply=1` + 非零读出 → 预测变化；回滚后加载的是
     回滚前那一版；零矩阵/无版本 → 逐位不变；
  5. 可塑性再生：`reinit` / `l2init` / `off` 三条路各有断言。

运行：training/.venv311/bin/python tests/test_v262_readout.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from mk.kernel import MiniKernel                       # noqa: E402
from mk import deep_consolidate as dc                  # noqa: E402
from mk import fast_weight as FW                       # noqa: E402
from mk import latent_readout as LR                    # noqa: E402
from mk import param_consolidate as pcon               # noqa: E402
from mk import predictor as P                          # noqa: E402
# 四 ONNX 已进 models/（2026-12-16）：本套件测 64d 旧器官（v3），
# 显式把 v4 bundle 目录指到不存在处，保持原口径（不是削弱断言）。
from mk import trace_runtime as _tr                       # noqa: E402
_tr.V4_DIR = ROOT / 'tests' / 'fixtures' / '__legacy_no_v4__'

from mk.worlds import dungeon                          # noqa: E402

PASS, FAIL = [], []
DAY0 = 1_767_225_600                                  # 2026-01-01T00:00:00Z


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail else ""))


def _state() -> dict:
    walls = [(x, y) for x in range(12) for y in range(8)
             if x in (0, 11) or y in (0, 7)]
    return {"map": {"player": [5, 4], "walls": walls, "golds": [[4, 4]],
                    "monster": [7, 4], "portal": [9, 6]},
            "mhp": 30, "hp": 100, "gold": 0, "tick": 0, "runs": 0}


def _pred(k, aid="move:e"):
    # 冷启动前两次可能返回 None：`trace_step` 把首次导入/建会话的异常吞成降级。
    # 生产每拍都跑、且有 prepare() 预热，不受影响；测试里重试到稳定为止。
    for _ in range(3):
        p = P.trace_step(state=_state(), action=aid, k=k, world="dungeon",
                         sem=dungeon.semantics(aid))
        if p is not None:
            return p
    return None


def _same(a, b) -> bool:
    """两个 Prediction 是否逐位一致（含 payload 的键集合）。"""
    if a is None or b is None:
        return a is b
    if not np.array_equal(np.asarray(a.entities["entities"], np.float32),
                          np.asarray(b.entities["entities"], np.float32)):
        return False
    if tuple(a.entities["agent"] or ()) != tuple(b.entities["agent"] or ()):
        return False
    if a.reward != b.reward or a.done != b.done:
        return False
    if a.confidence != b.confidence or a.source != b.source:
        return False
    if set(a.payload) != set(b.payload):
        return False
    for key in ("primitive", "done_prob", "agent_world", "pred_cell", "offset"):
        if a.payload.get(key) != b.payload.get(key):
            return False
    return True


def _seed_bank(k, n=1):
    """塞 n 条"与模型自己的解码明显不同"的检索条目（latent 随机）。"""
    bank = LR.bank_of(k)
    rng = np.random.default_rng(7)
    ents = np.zeros((12, 6), dtype=np.float32)
    ents[0] = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]        # agent 在裁剪 (1,1)
    ents[1] = [1.0, 5.0, 5.0, 0.0, 0.0, 0.0]
    for i in range(n):
        bank.add(rng.standard_normal(LR.ZDIM).astype(np.float32),
                 ents + float(i), 0.75, 0.9, (1, 1))
    return bank, ents


def _warm_fw(k, n=40):
    fw = FW.of(k)
    rng = np.random.default_rng(3)
    for _ in range(n):
        zp = rng.standard_normal((8, FW.ZDIM)).astype(np.float32)
        fw.update(zp, zp + rng.standard_normal((8, FW.ZDIM)).astype(np.float32))
    return fw


def _record(k, ver, W, rolled=False):
    pcon._ensure(k)
    pcon._record(k, dc.NAME, ver, {"W": None if W is None else
                                   np.round(W, 5).tolist(), "n": 1},
                 ["r1"], "sha", {"anchor_before": 1.0, "anchor_after": 1.0},
                 ver - 1 or None, rolled)


def test_default_off_is_bit_identical():
    if not P.OnnxPredictor().available():
        print("  (skip: onnxruntime 或 trace_w.onnx 缺失)")
        return
    k = MiniKernel(":memory:")
    base = _pred(k)
    check("真模型在岗", base is not None and base.source == "trace-onnx",
          None if base is None else base.source)
    k.kv_set("fast_weight.apply", "1")
    k.kv_set("deep_consolidate.apply", "1")
    p2 = _pred(k)                       # 开关开，但冷启动 + 无版本 = 零修正
    check("开关开但修正为零 → 逐位不变", _same(base, p2))
    check("零修正时不写 latent_readout 键",
          "latent_readout" not in (p2.payload or {}), sorted(p2.payload or {}))
    k.close()


def test_fast_weight_apply_changes_prediction():
    if not P.OnnxPredictor().available():
        print("  (skip: onnxruntime 或 trace_w.onnx 缺失)")
        return
    k = MiniKernel(":memory:")
    base = _pred(k)
    _, ents = _seed_bank(k, 1)
    fw = _warm_fw(k)
    check("快权重已热身且 delta≠0", fw.stats()["warm"] and fw.delta().any(),
          fw.stats())
    k.kv_set("fast_weight.apply", "1")
    p = _pred(k)
    info = (p.payload or {}).get("latent_readout") or {}
    check("读侧介入", info.get("applied") is True, info)
    check("用的是快权重修正", info.get("fw") is True, info)
    check("entities 来自检索命中",
          np.array_equal(np.asarray(p.entities["entities"], np.float32), ents))
    check("reward/done 来自检索命中", p.reward == 0.75 and p.done is True,
          (p.reward, p.done))
    check("与旧行为不同", not _same(base, p))
    k.close()


def test_fast_weight_apply_off_keeps_old_behavior():
    if not P.OnnxPredictor().available():
        print("  (skip: onnxruntime 或 trace_w.onnx 缺失)")
        return
    k = MiniKernel(":memory:")
    _seed_bank(k, 1)
    _warm_fw(k)
    base = _pred(k)
    p = _pred(k)                        # 开关默认 0
    check("delta≠0 但开关关 → 逐位不变", _same(base, p))
    check("开关关时不写 latent_readout 键",
          "latent_readout" not in (p.payload or {}))
    k.close()


def test_deep_readout_loader():
    k = MiniKernel(":memory:")
    check("无版本 → (None, None)", LR.deep_readout(k) == (None, None))
    W1 = np.full((dc.ZDIM, dc.ZDIM), 0.02, dtype=np.float32)
    W2 = np.full((dc.ZDIM, dc.ZDIM), 0.05, dtype=np.float32)
    _record(k, 1, W1)
    got, ver = LR.deep_readout(k)
    check("有版本 → 读到 W", got is not None and ver == 1, ver)
    check("W 数值一致", np.allclose(got, W1, atol=1e-5))
    _record(k, 2, W2, rolled=True)      # 第 2 夜被锚集回滚
    got2, ver2 = LR.deep_readout(k)
    check("回滚后仍加载回滚前那版", ver2 == 1 and np.allclose(got2, W1, atol=1e-5),
          ver2)
    _record(k, 3, W2)                   # 新一版未回滚 → 缓存必须失效
    got3, ver3 = LR.deep_readout(k)
    check("换版后缓存失效", ver3 == 3 and np.allclose(got3, W2, atol=1e-5), ver3)
    _record(k, 4, np.zeros((dc.ZDIM, dc.ZDIM), np.float32))
    got4, ver4 = LR.deep_readout(k)
    check("零矩阵 → 无修正（版本号仍可查）", got4 is None and ver4 == 4,
          (None if got4 is None else "W", ver4))
    k.close()


def test_deep_apply_changes_prediction():
    if not P.OnnxPredictor().available():
        print("  (skip: onnxruntime 或 trace_w.onnx 缺失)")
        return
    k = MiniKernel(":memory:")
    base = _pred(k)
    _, ents = _seed_bank(k, 1)
    W = np.full((dc.ZDIM, dc.ZDIM), 0.02, dtype=np.float32)
    _record(k, 1, W)
    k.kv_set("deep_consolidate.apply", "1")
    p = _pred(k)
    info = (p.payload or {}).get("latent_readout") or {}
    check("刀3 读侧介入", info.get("applied") is True, info)
    check("记下生效版本号", info.get("deep_version") == 1, info)
    check("entities/reward/done 被替换",
          np.array_equal(np.asarray(p.entities["entities"], np.float32), ents)
          and p.reward == 0.75 and p.done is True, (p.reward, p.done))
    check("与旧行为不同", not _same(base, p))
    # 回滚一版后仍是 v1 的 W
    _record(k, 2, np.full((dc.ZDIM, dc.ZDIM), 0.5, np.float32), rolled=True)
    p2 = _pred(k)
    check("回滚后预测仍走 v1",
          (p2.payload or {}).get("latent_readout", {}).get("deep_version") == 1,
          (p2.payload or {}).get("latent_readout"))
    k.close()


def test_deep_apply_zero_matrix_is_identity():
    if not P.OnnxPredictor().available():
        print("  (skip: onnxruntime 或 trace_w.onnx 缺失)")
        return
    k = MiniKernel(":memory:")
    _seed_bank(k, 1)
    base = _pred(k)
    _record(k, 1, np.zeros((dc.ZDIM, dc.ZDIM), np.float32))
    k.kv_set("deep_consolidate.apply", "1")
    p = _pred(k)
    check("零矩阵 + 开关开 → 逐位不变", _same(base, p))
    k.close()


def test_readout_bank_ring():
    bank = LR.ReadoutBank(n=8)
    check("空库查询 → None", bank.query(np.zeros(LR.ZDIM, np.float32)) is None)
    rng = np.random.default_rng(1)
    for i in range(20):
        bank.add(rng.standard_normal(LR.ZDIM).astype(np.float32),
                 np.zeros((12, 6), np.float32), float(i), 0.5, (3, 3))
    check("环形库容量封顶", bank.count == 8, bank.stats())
    z = bank.Z[3].copy()
    hit = bank.query(z)
    check("top1 命中自己", hit is not None and hit["idx"] == 3
          and hit["cos"] > 0.999, None if hit is None else hit["cos"])


# ── 可塑性再生：reinit / l2init / off ──
def _seed_shadow(k, n=120):
    for i in range(n):
        x, y = i % 7, (i // 7) % 7
        nx, ny = (x + 1, y) if x < 6 else (0, min(6, y + 1))
        prev = [[0, x, y, 0, 0, 0], [1, (i + 1) % 7, i % 5, 0, 0, 0]]
        nxt = [[0, nx, ny, 0, 0, 0], [1, (i + 1) % 7, i % 5, 0, 0, 0]]
        k.db.execute(
            "INSERT OR REPLACE INTO shadow_prediction"
            "(id,prev_id,next_id,top3,source,prev_slots,next_slots,action,world,"
            "sem,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (f"s{i}", f"p{i}", f"n{i}", "[]", "w",
             json.dumps(prev), json.dumps(nxt), "move", "dungeon",
             json.dumps([1, 1, 2]),          # eff/sel/arg：夜班读 next 要用
             f"2026-01-01T00:00:{i % 60:02d}"))


def _W_of(k, ver):
    row = k.db.execute(
        "SELECT blob FROM param_version WHERE name=? AND version=?",
        (dc.NAME, str(ver))).fetchone()
    blob = json.loads(row["blob"]) if row else {}
    W = blob.get("W")
    if isinstance(W, dict):              # 2026-12-05 起按世界分桶
        W = W.get("dungeon")
    return None if W is None else np.asarray(W, dtype=np.float32)


def test_plasticity_l2init_shrinks():
    k = MiniKernel(":memory:")
    _seed_shadow(k, 320)          # ≥ MIN_FIT_SAMPLES（2026-12-05 加的样本量下限）
    orig = dc._anchor_hit
    # 这条只验可塑性路线：锚集门控会把第 2 夜判回滚，W 落不了盘就没法比数值，
    # 所以这里把门控钉平。
    dc._anchor_hit = lambda *a, **kw: 1.0
    try:
        out = dc.run(k, now_ts=DAY0)
        W_reinit = _W_of(k, out["version"])
        k.kv_set(dc.PLASTICITY_KEY, "l2init")
        out2 = dc.run(k, now_ts=DAY0 + 86_400)
        W_l2 = _W_of(k, out2["version"])
    finally:
        dc._anchor_hit = orig
    check("默认路线 = reinit", out.get("plasticity") == "reinit", out.get("plasticity"))
    check("默认 lambda = 0", out.get("l2init_lambda") == 0.0, out.get("l2init_lambda"))
    check("l2init 路线生效", out2.get("plasticity") == "l2init"
          and out2.get("l2init_lambda") == dc.L2INIT_LAMBDA, out2)
    check("两夜都落了 W", W_reinit is not None and W_l2 is not None)
    check("l2init 把读出向零收缩",
          W_l2 is not None and W_reinit is not None and np.allclose(
              W_l2, (1.0 - dc.L2INIT_LAMBDA) * W_reinit, atol=1e-4),
          None if W_l2 is None else float(np.linalg.norm(W_l2)))
    k.close()


def test_plasticity_off_no_reinit():
    k = MiniKernel(":memory:")
    _seed_shadow(k, 320)
    k.kv_set(dc.PLASTICITY_KEY, "off")
    out = None
    for i in range(7):
        out = dc.run(k, now_ts=DAY0 + i * 86_400)
    check("off 路线第 7 夜仍追踪效用", out.get("utility_tracked") is True, out)
    check("off 路线不重初始化", out.get("n_reinit") == 0, out.get("n_reinit"))
    check("off 路线记录在案", out.get("plasticity") == "off", out.get("plasticity"))
    k.close()


def test_plasticity_units():
    w = np.ones((dc.ZDIM, dc.ZDIM), dtype=np.float32)
    got = dc._l2init_shrink(w)
    check("L2-Init 收缩 1%", np.allclose(got, (1 - dc.L2INIT_LAMBDA) * w, atol=1e-6))
    init = np.full_like(w, 0.5)
    got2 = dc._l2init_shrink(w, init=init)
    check("L2-Init 向给定初始化收缩",
          np.allclose(got2, init + (1 - dc.L2INIT_LAMBDA) * (w - init), atol=1e-6))
    util = np.full(dc.ZDIM, 1.0, dtype=np.float32)
    util[:3] = 0.0
    w2, n = dc._reinit_dormant(w, util, dc.REINIT_FRAC,
                               np.random.default_rng(0))
    check("重初始化只动休眠单元", n >= 1 and np.allclose(w2[3:], w[3:]), n)
    check("重初始化后权重不再恒 1", not np.allclose(w2[:3], 1.0))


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
