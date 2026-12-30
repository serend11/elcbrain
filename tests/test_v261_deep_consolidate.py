#!/usr/bin/env python3
"""v261 · 刀3 夜班深训（deep_consolidate）五条验收。

判据：
  ① 没有 shadow_prediction 配对 → {"ok":True,"skipped":...}，不写版本记录（schema v44 起 param_version 由建库统管）；
  ② 同日第二次 → skipped already_consolidated_today，版本数不增；
  ③ 塞入合成 shadow_prediction(source='w') 行 → 真跑并写 param_version；
  ④ 锚集掉幅 > 2pp → rolled_back=True（回滚上一版）；
  ⑤ 第 7 夜触发效用追踪/重初始化路径（n_reinit >= 0）。
另加一条接线：夜班 SWS 拍必须产出 out["deep_consolidate"]。

运行：training/.venv311/bin/python tests/test_v261_deep_consolidate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

from mk.kernel import MiniKernel              # noqa: E402
from mk import deep_consolidate as dc         # noqa: E402
from mk import sleep                          # noqa: E402
# 四 ONNX 已进 models/（2026-12-16）：本套件测 64d 旧器官（v3），
# 显式把 v4 bundle 目录指到不存在处，保持原口径（不是削弱断言）。
from mk import trace_runtime as _tr            # noqa: E402
_tr.V4_DIR = ROOT / 'tests' / 'fixtures' / '__legacy_no_v4__'


PASS, FAIL = [], []
DAY0 = 1_767_225_600                          # 2026-01-01T00:00:00Z


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" :: {detail}" if detail else ""))


def _seed_shadow(k, n=360, source="w"):
    """合成 W 影子行：agent 向右/向下走，其余实体固定。

    n 必须 ≥ `deep_consolidate.MIN_FIT_SAMPLES`（300）；sem 列是夜班拟合的
    动作条件化输入（2026-12-05 起旧行没有 sem 一律跳过）。
    """
    for i in range(n):
        x, y = i % 7, (i // 7) % 7
        nx, ny = (x + 1, y) if x < 6 else (0, min(6, y + 1))
        prev = [[0, x, y, 0, 0, 0], [1, (i + 1) % 7, i % 5, 0, 0, 0]]
        nxt = [[0, nx, ny, 0, 0, 0], [1, (i + 1) % 7, i % 5, 0, 0, 0]]
        k.db.execute(
            "INSERT OR REPLACE INTO shadow_prediction"
            "(id,prev_id,next_id,top3,source,prev_slots,next_slots,action,world,"
            "sem,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (f"s{i}", f"p{i}", f"n{i}", "[]", source,
             json.dumps(prev), json.dumps(nxt), "move", "dungeon",
             json.dumps([1, 1, 0]),
             f"2026-01-01T00:00:{i % 60:02d}"))


def _n_versions(k):
    try:
        return k.db.execute(
            "SELECT count(*) FROM param_version WHERE name=?",
            (dc.NAME,)).fetchone()[0]
    except Exception:                              # noqa: BLE001
        return 0


def test_no_material_skipped():
    k = MiniKernel(":memory:")
    out = dc.run(k, now_ts=DAY0)
    check("无料 → ok=True", out.get("ok") is True, out)
    check("无料 → skipped", bool(out.get("skipped")), out.get("skipped"))
    check("无料不写版本记录", _n_versions(k) == 0 and k.kv_get(dc.LAST_KEY) is None, _n_versions(k))
    k.close()


def test_same_day_idempotent():
    k = MiniKernel(":memory:")
    _seed_shadow(k)
    out1 = dc.run(k, now_ts=DAY0)
    check("有料 → 不 skipped", out1.get("ok") is True and not out1.get("skipped"),
          {x: out1.get(x) for x in ("ok", "skipped", "n")})
    n1 = _n_versions(k)
    check("有料 → 写 param_version", n1 == 1, n1)
    out2 = dc.run(k, now_ts=DAY0 + 3600)
    check("同日第二次 skipped", out2.get("skipped") == "already_consolidated_today",
          out2.get("skipped"))
    check("同日第二次版本数不增", _n_versions(k) == n1, _n_versions(k))
    k.close()


def test_runs_and_records_blob():
    k = MiniKernel(":memory:")
    _seed_shadow(k)
    out = dc.run(k, now_ts=DAY0)
    check("跑通且返回 n", out.get("n") == 360, out.get("n"))
    row = k.db.execute(
        "SELECT version,blob,metrics,rolled_back FROM param_version "
        "WHERE name=? ORDER BY cast(version AS integer) DESC LIMIT 1",
        (dc.NAME,)).fetchone()
    blob = json.loads(row["blob"]) if row else {}
    metrics = json.loads(row["metrics"]) if row else {}
    W = (blob.get("W") or {}).get("dungeon")      # 2026-12-05 起按世界分桶
    check("param_version 有 W", isinstance(W, list) and len(W) == dc.ZDIM,
          None if W is None else len(W))
    check("W 是 64×64", isinstance(W, list) and len(W[0]) == dc.ZDIM,
          None if W is None else len(W[0]))
    check("metrics 记锚集前后", "anchor_before" in metrics and
          "anchor_after" in metrics, metrics)
    check("train_refs 可追溯", row is not None and
          k.db.execute("SELECT length(train_refs) FROM param_version "
                       "WHERE name=?", (dc.NAME,)).fetchone()[0] > 2)
    check("未回滚", row is not None and int(row["rolled_back"]) == 0,
          None if row is None else row["rolled_back"])
    k.close()


def test_anchor_drop_rolls_back():
    k = MiniKernel(":memory:")
    _seed_shadow(k)
    orig = dc._anchor_hit

    def fake(ZP, ZT, W):
        # 上一版（全零）判成 0.9，新版权重判成 0.4 → 掉 50pp
        return 0.9 if not np.any(W) else 0.4

    dc._anchor_hit = fake
    try:
        out = dc.run(k, now_ts=DAY0)
    finally:
        dc._anchor_hit = orig
    check("掉 >2pp → rolled_back", out.get("rolled_back") is True, out)
    check("回滚后 drop 被记录", (out.get("drop") or 0) > dc.DROP_PP, out.get("drop"))
    row = k.db.execute(
        "SELECT blob,rolled_back FROM param_version WHERE name=?", (dc.NAME,)
    ).fetchone()
    blob = json.loads(row["blob"]) if row else {}
    check("回滚版 blob 不落 W", not blob.get("W"), blob.get("W") is not None)
    check("回滚版 rolled_back=1", int(row["rolled_back"]) == 1 if row else False)
    k.close()


def test_seventh_night_tracks_utility():
    k = MiniKernel(":memory:")
    _seed_shadow(k)
    out = None
    for i in range(7):
        out = dc.run(k, now_ts=DAY0 + i * 86_400)
    check("第 7 夜计数 = 7", out.get("nights") == 7, out.get("nights"))
    check("第 7 夜触发效用追踪", out.get("utility_tracked") is True,
          out.get("utility_tracked"))
    check("n_reinit >= 0", (out.get("n_reinit") or 0) >= 0, out.get("n_reinit"))
    check("7 夜版本都留档（KEEP_VERSIONS=7）", _n_versions(k) == 7, _n_versions(k))
    k.close()


def test_sleep_wires_deep_consolidate():
    k = MiniKernel(":memory:")
    _seed_shadow(k)
    out = sleep.night_tick(k, 1)                    # tick 1 → SWS
    check("SWS 拍产出 deep_consolidate", isinstance(out.get("deep_consolidate"), dict),
          sorted(out))
    check("接线无 deep_consolidate_error", not out.get("deep_consolidate_error"),
          out.get("deep_consolidate_error"))
    k.close()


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
