#!/usr/bin/env python3
"""v283 · 生产侧 W 吐出共享 latent z，且与 S/O 训练同源。

背景：W 的 ONNX 图一直有 `z` 输出，但 `trace_runtime.infer` 的 `decode()` 从不
取它——所以生产侧的 W 至今没把 z 交给过任何器官，S/O 两个头因此无法接线。

本测试钉住三件事：
  1. `TraceRuntime.infer` 返回的 `dec["z"]` 存在、形状 (1, 64)、非全零；
  2. **器官不认世界**：编码结果里带什么 gid 都不影响输出（gid 恒 -1）；
  3. `predict_step` 的 `payload["z"]` 带 `z_gid == -1`，供 S/O 同源读取。

第 2 条是「一个整体」的硬约束：器官一旦按世界身份条件化，就退化成
按场景插拔的模块（2026-12-06 用户纠正）。

运行：training/.venv311/bin/python -m pytest tests/test_v283_z_export.py -q
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np                                    # noqa: E402
import pytest                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "core", ROOT / "core/mk", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mk import trace_adapter as ta                     # noqa: E402
from mk import trace_runtime as tr                    # noqa: E402
# 四 ONNX 已进 models/（2026-12-16）：本套件测 64d 旧器官（v3），
# 显式把 v4 bundle 目录指到不存在处，保持原口径（不是削弱断言）。
tr.V4_DIR = ROOT / 'tests' / 'fixtures' / '__legacy_no_v4__'



def _dungeon_state():
    """一个真实生产形状的 dungeon 局面（`dungeon._load(k)` 的返回结构）。

    `map` 要有 `player/portal/monster/golds/walls`——`encode_dungeon` 按这些
    键取实体；只给 grid 会让 n_kept 过低、过不了 `gate`。
    """
    return {"map": {"player": (3, 3), "portal": (5, 5), "monster": (2, 4),
                    "golds": [(4, 3), (1, 2), (6, 2)],
                    "walls": [(2, 3), (3, 2), (4, 4), (5, 4), (3, 5)]},
            "mhp": 30}


def _sem(aid: str):
    """动作语义。

    ⚠️ 必须用 `core.world.action`：仓库里 `world.action` 与 `core.world.action`
    是**两个独立模块对象**（实测 id 不同），各自维护 `_DECL`。dungeon 的声明
    在 `core.world.action`（14 vs 3 条）。用错那份会拿到 effect/selector
    全 none 的空语义——`gen_multiverse_data.py` 顶部已记录同一个坑。
    """
    import mk.worlds.dungeon  # noqa: F401  触发 declare
    from core.world.action import lookup
    return lookup("dungeon", aid)


def _encode(action="move:e"):
    st = _dungeon_state()
    return ta.encode(st, action, world="dungeon", sem=_sem(action))


@pytest.fixture(scope="module")
def runtime():
    rt = tr.TraceRuntime()
    if not rt.available():
        pytest.skip("trace_w.onnx 不可用（缺 onnxruntime 或 schema 不符）")
    return rt


def test_infer_returns_z(runtime):
    """生产侧 W 必须吐出 z——这是 S/O 接线的唯一入口。"""
    enc = _encode()
    dec, ms = runtime.infer(enc)
    assert "z" in dec, "infer() 没返回 z：S/O 无法接线"
    z = np.asarray(dec["z"], dtype=np.float32)
    assert z.shape == (1, 64), z.shape
    assert np.isfinite(z).all(), "z 里有 NaN/Inf"
    assert float(np.abs(z).max()) > 1e-6, "z 全零：等于没导出"
    assert dec.get("z_gid") is not None, "没记 z 用的 gid，无法核对同源"


def test_enc_gid_is_ignored(runtime):
    """编码结果里的 gid 必须被忽略——器官不认世界。

    同一实体状态只改 `enc["gid"]`（0/5/-1），W 的所有输出必须逐位相同。
    若这里不同，说明世界里身份仍会渗进预测，S/O 的共享 z 也随世界漂移。
    """
    import copy
    enc = _encode()
    outs = []
    for gid in (0, 5, -1):
        e = copy.deepcopy(enc)
        e["gid"] = np.array([gid], dtype=np.int64)
        d, _ = runtime.infer(e)
        outs.append(d)
    z0 = np.asarray(outs[0]["z"], np.float32)
    for d in outs[1:]:
        assert np.array_equal(z0, np.asarray(d["z"], np.float32)), \
            "enc 的 gid 还是会影响 z：器官仍在认世界"
        assert float(d["reward"]) == float(outs[0]["reward"])
        assert float(d["done"]) == float(outs[0]["done"])
    assert all(d["z_gid"] == -1 for d in outs)


def test_gid_minus_one_is_reproducible(runtime):
    """同一输入两次的 z 逐位相同（接线可复现）。"""
    enc = _encode()
    a, _ = runtime.infer(enc)
    b, _ = runtime.infer(enc)
    assert np.array_equal(np.asarray(a["z"], np.float32),
                          np.asarray(b["z"], np.float32))


def test_predict_step_payload_has_z():
    """predict_step 的 payload 要带 z 与 z_gid=-1，供 S/O 读。"""
    from mk import predictor
    p = predictor.OnnxPredictor()
    if not p.available():
        pytest.skip("ONNX 不可用")
    st = _dungeon_state()
    out = p.step(k=None, state=st, action="move:e", world="dungeon",
                 sem=_sem("move:e"))
    assert out is not None, "生产路径降级了：dungeon 应当可用"
    assert "z" in out.payload, "payload 没带 z"
    assert np.asarray(out.payload["z"], np.float32).shape == (1, 64)
    # S/O 训练时 W 走 gid=-1（零世界嵌入），所以 payload 的 z 必须是 -1 口径
    assert out.payload["z_gid"] == -1, "payload 的 z 必须用 gid=-1（S/O 同源）"


def test_z_is_action_independent():
    """z 是**状态**编码：`encode(s,m,g)` 不吃动作，所以同状态不同动作 z 相同。

    这是设计而非缺陷——动作信息在 W.forward 里经 action_embedding 进 trunk；
    S 头的动作信息来自 `avail` 与 `a`，也不来自 z。
    """
    from mk import predictor
    p = predictor.OnnxPredictor()
    if not p.available():
        pytest.skip("ONNX 不可用")
    st = _dungeon_state()
    zs = [np.asarray(p.step(k=None, state=st, action=a, world="dungeon",
                           sem=_sem(a)).payload["z"], np.float32)
          for a in ("move:n", "move:e", "pick", "attack")]
    for z in zs[1:]:
        assert np.array_equal(zs[0], z), "z 不该随动作变（encode 不吃动作）"


def test_w_outputs_use_no_world_id():
    """W 的 next/reward/done 与 z 都走 gid=-1：不认世界。

    `primitive`/`reward` 与 z 出自同一次前向；`z_gid` 必须恒为 -1。
    """
    from mk import predictor
    p = predictor.OnnxPredictor()
    if not p.available():
        pytest.skip("ONNX 不可用")
    st = _dungeon_state()
    out = p.step(k=None, state=st, action="attack", world="dungeon",
                 sem=_sem("attack"))
    assert out is not None
    assert out.payload["z_gid"] == -1
    assert out.payload["primitive"] == "toggle", \
        "attack 应解码成 toggle 原语（与 gid 无关）"


def test_infer_ignores_enc_gid(runtime):
    """`infer` 没有 gid 参数，也不读 enc["gid"]——只有 -1 一条口径。"""
    import inspect
    sig = inspect.signature(runtime.infer)
    assert "gid" not in sig.parameters, "gid 参数又回来了：器官在认世界"
    enc = _encode()
    d, _ = runtime.infer(enc)
    assert d["z_gid"] == -1
