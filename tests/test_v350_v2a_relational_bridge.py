#!/usr/bin/env python3
"""v350 · V2a：EncoderProtocol（z_det）+ 槽桥 + TransitionRecord + schema v45。

钉住（SSOT §7 V2a 闸门）：
  1. `EncoderProtocol` 返回字段/维度/dtype 与 golden 向量逐位一致（跨进程可复现）；
  2. 训练侧可直接 import 同一实现（纯 numpy，无 torch/core 环）；零文本扫描；
  3. FSQ 量化有界；双峰合成样本软分裂（父 SPLIT + 两 ACTIVE 子），单峰不分；
  4. 原型码本落 `v4_prototype` 可重建；B2 帧 144B 往返（u16[8]+1024-bit HDC）；
  5. schema v45 新表/新列存在；老库（v44）补表自愈；
  6. TransitionRecord 五档 provenance 守卫；v4_command OPEN→SETTLED 只结算一次。

运行：python3 tests/test_v350_v2a_relational_bridge.py
"""
from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))

from mk.kernel import MiniKernel, SCHEMA_VERSION                    # noqa: E402
from mk import slot_bridge as sb, trace_relational as tr            # noqa: E402
from mk import transition_record as trec, underwater as uw          # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail="") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" :: {detail}" if detail != "" else ""))


def test_golden_and_contract() -> None:
    print("\n─── 1. EncoderProtocol golden（跨进程逐位）───")
    gp = ROOT / "tests/golden/trace_relational_v1.json"
    g = json.loads(gp.read_text(encoding="utf-8"))
    g_check = dict(g)
    g_check.pop("sha256", None)
    import hashlib
    raw = json.dumps(g_check, ensure_ascii=False, separators=(",", ":")).encode()
    check("golden 文件哈希自洽",
          hashlib.sha256(raw).hexdigest() == g["sha256"])
    obs = {"entities": np.asarray(g["input"]["entities"], dtype=np.float32),
           "entity_mask": g["input"]["entity_mask"]}
    enc = tr.encode_relational(obs)
    check("encode 契约字段/维度/dtype",
          enc["z"].shape == (128,) and enc["z"].dtype == np.float32
          and enc["slots"].shape == (16, 64) and enc["slot_mask"].shape == (16,)
          and enc["slot_mask"].dtype == bool and enc["delta_hat"].shape == (128,)
          and enc["proto_ids"].shape == (8,) and enc["proto_ids"].dtype == np.uint16,
          {k: (v.shape, str(v.dtype)) for k, v in enc.items()})
    exp = g["expected"]
    ok = (np.allclose(enc["z"], exp["z"], atol=1e-6)
          and np.allclose(enc["slots"], exp["slots"], atol=1e-6)
          and np.array_equal(enc["slot_mask"], np.asarray(exp["slot_mask"], bool))
          and np.allclose(enc["delta_hat"], exp["delta_hat"], atol=1e-6)
          and np.array_equal(enc["proto_ids"].astype(int), np.asarray(exp["proto_ids"])))
    check("encode 输出与 golden 一致（z/slots/mask/delta/proto_ids）", ok)
    a = tr.action_sem(g["input"]["verb"], g["input"]["eff"],
                      g["input"]["sel"], g["input"]["arg"])
    st = tr.step_relational(enc["z"], a, enc["delta_hat"])
    check("step 输出与 golden 一致（z_next_hat/sigma_hat）",
          np.allclose(st["z_next_hat"], exp["z_next_hat"], atol=1e-6)
          and np.allclose(st["sigma_hat"], exp["sigma_hat"], atol=1e-6)
          and (st["sigma_hat"] > 0).all(),
          (float(st["sigma_hat"].min()), float(st["sigma_hat"].max())))
    check("action_sem 布局 = 9+7+6+9 one-hot + 1 零填充",
          a.shape == (32,) and abs(float(a.sum()) - 4.0) < 1e-6
          and a[2] == 1 and a[9 + 1] == 1 and a[9 + 7 + 3] == 1
          and a[9 + 7 + 6 + 4] == 1 and a[31] == 0.0)
    enc2 = tr.encode_relational(obs)
    check("同输入两次 encode 逐位一致",
          all(np.array_equal(enc[k], enc2[k]) for k in enc))
    base = tr.DeterministicRelationalEncoder()
    check("DeterministicRelationalEncoder(EncoderProtocol) 可替换协议",
          isinstance(base, tr.EncoderProtocol) and base.dim == 128
          and base.max_slots == 16 and base.encoder_impl == "z_det"
          and np.array_equal(base.encode(obs)["z"], enc["z"]))


def test_zero_text_and_no_torch() -> None:
    print("\n─── 2. 零文本白名单 + 训练侧可 import ───")
    for mod in ("trace_relational", "slot_bridge"):
        path = ROOT / "core/mk" / f"{mod}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mods, bad = set(), []
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                if n.module:
                    mods.add(n.module.split(".")[0])
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and n.func.attr in ("dumps", "loads", "dump", "load"):
                bad.append(n.func.attr)
        check(f"{mod} 无 json/pickle/yaml 与 dumps/loads",
              not (mods & {"json", "pickle", "yaml"}) and not bad, sorted(mods))
        check(f"{mod} 不 import torch（训练侧可直接 import 纯 numpy 实现）",
              "torch" not in mods, sorted(mods))


def test_slot_bridge() -> None:
    print("\n─── 3. 槽桥：FSQ / 双峰软分裂 / B2 ───")
    rng = np.random.default_rng(11)
    x = rng.standard_normal((16, 64)).astype(np.float32)
    mask = np.ones(16, bool); mask[10:] = False
    q = sb.fsq_quantize(x, mask)
    check("FSQ 码在 ±2 内且掩码外为 0",
          q["codes"].shape == (16, 64) and int(np.abs(q["codes"]).max()) <= 2
          and int(np.abs(q["codes"][10:]).sum()) == 0
          and float(np.abs(q["dequant"]).max()) <= 1.0)
    # 双峰合成：两个紧簇（距 0.5 vs 簇内 σ=0.05）
    c0 = rng.standard_normal(64) * 0.05
    c1 = c0 + 0.5
    bim = np.vstack([rng.standard_normal((30, 64)) * 0.05 + c0,
                     rng.standard_normal((30, 64)) * 0.05 + c1]).astype(np.float32)
    uni = rng.standard_normal((60, 64)).astype(np.float32)
    split = sb.bimodal_split(bim)
    check("双峰合成样本 2-means 软分裂成功（两质心分离）",
          split is not None and float(np.linalg.norm(split[0] - split[1])) > 0.2,
          None if split is None else round(float(np.linalg.norm(split[0] - split[1])), 3))
    check("单峰样本不分裂（阴性对照）", sb.bimodal_split(uni) is None)
    book = sb.PrototypeBook()
    pid = book.add(c0)
    kids = book.split_if_bimodal(pid, bim)
    check("分裂只把父标 SPLIT、加两个 ACTIVE 子原型挂 parent_id",
          kids is not None and book.protos[pid]["state"] == "SPLIT"
          and all(book.protos[k]["state"] == "ACTIVE"
                  and book.protos[k]["parent_id"] == pid for k in kids)
          and all(k in book.active_ids() for k in kids)
          and pid not in book.active_ids(),
          (pid, kids, book.protos[pid]["state"]))
    check("同一批单峰样本不再分裂（父已 SPLIT，不重复分裂）",
          book.split_if_bimodal(pid, uni) is None)
    frame = sb.b2_frame(x, mask, book=book)
    dec = uw.decode_b2(frame["b2"])
    check("B2 帧 144B，u16[8] 原型 ID 往返一致",
          len(frame["b2"]) == 144
          and tuple(int(v) for v in dec.slots) == tuple(int(v) for v in frame["proto_ids"])
          and list(frame["proto_ids"]).count(0) >= 1,
          list(frame["proto_ids"]))
    check("B2 HDC 1024-bit 往返一致",
          dec.hdc == frame["hdc"] and 0 <= dec.hdc < (1 << 1024))
    k = MiniKernel(":memory:")
    n = sb.save_book(k, book, at="2026-12-15T12:00:00+00:00")
    b2 = sb.load_book(k)
    check("原型码本落 v4_prototype 可重建（含 SPLIT 父与 parent_id）",
          n == len(book.protos) and len(b2.protos) == len(book.protos)
          and b2.protos[pid]["state"] == "SPLIT"
          and b2.protos[kids[0]]["parent_id"] == pid
          and np.allclose(b2.protos[pid]["centroid"], book.protos[pid]["centroid"]))
    k.close()


def test_schema_v45_and_migration() -> None:
    print("\n─── 4. schema v45 表/列与 v44→v45 迁移 ───")
    k = MiniKernel(":memory:")
    check("SCHEMA_VERSION == 45 且 kv 记 45",
          SCHEMA_VERSION == 45 and str(k.kv_get("schema_version")) == "45")
    for t in ("v4_prototype", "v4_evidence", "v4_scar", "v4_reflexive", "v4_command"):
        n = k.db.execute("SELECT count(*) FROM sqlite_master WHERE type='table' AND name=?",
                         (t,)).fetchone()[0]
        check(f"表 {t} 存在", n == 1)
    ecols = {r["name"] for r in k.db.execute("PRAGMA table_info(experience)")}
    check("experience v45 四列存在",
          {"command_id", "delay_ticks", "provenance", "telemetry"} <= ecols)
    pcols = {r["name"] for r in k.db.execute("PRAGMA table_info(param_version)")}
    check("param_version 锚集/CI 列存在", {"anchors", "holdout_ci"} <= pcols)
    k.close()

    # 老库模拟：删掉 v45 表并把版本改回 44 → 重新打开时自愈补表并升 45
    tmp = tempfile.mkdtemp()
    db = os.path.join(tmp, "old.db")
    k1 = MiniKernel(db)
    for t in ("v4_prototype", "v4_evidence", "v4_scar", "v4_reflexive", "v4_command"):
        k1.db.execute(f"DROP TABLE {t}")
    k1.kv_set("schema_version", "44")
    k1.close()
    k2 = MiniKernel(db)
    have = {r[0] for r in k2.db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'v4_%'")}
    check("v44 老库打开后自动补 5 张 v45 表（+通道可靠度表）并升版本",
          have == {"v4_prototype", "v4_evidence", "v4_scar", "v4_reflexive",
                   "v4_command", "v4_channel_reliability"}
          and str(k2.kv_get("schema_version")) == "45", sorted(have))
    k2.close()


def test_transition_record() -> None:
    print("\n─── 5. TransitionRecord + v4_command + v4_evidence ───")
    k = MiniKernel(":memory:")
    bad = False
    try:
        trec.write(k, trec.TransitionRecord(world="trading", action="buy",
                                            provenance="made_up"))
    except ValueError:
        bad = True
    check("非法 provenance 被拒", bad)
    try:
        trec.write(k, trec.TransitionRecord(world="trading", action="buy",
                                            delay_ticks=-1))
        bad = False
    except ValueError:
        bad = True
    check("负延迟被拒", bad)
    rec = trec.TransitionRecord(
        world="trading", action="buy", state_sig="s|0", next_state="s|1",
        reward=0.25, done=False, situation="open", command_id="c-1",
        delay_ticks=3, provenance="self_exp", telemetry=b"\x01\x02\x03")
    eid = trec.write(k, rec)
    row = trec.get(k, eid)
    check("写入 experience：原列 + v45 四列齐全",
          row is not None and row["world"] == "trading" and row["action"] == "buy"
          and row["next_state"] == "s|1" and abs(row["reward"] - 0.25) < 1e-9
          and row["command_id"] == "c-1" and row["delay_ticks"] == 3
          and row["provenance"] == "self_exp" and row["telemetry"] == b"\x01\x02\x03",
          row and {kk: row[kk] for kk in ("command_id", "delay_ticks", "provenance")})
    sim = trec.write(k, trec.TransitionRecord(
        world="trading", action="hold", provenance="internal_sim"))
    check("internal_sim 行保留自己 provenance（不冒充 self_exp）",
          trec.get(k, sim)["provenance"] == "internal_sim")
    trec.add_evidence(k, claim_key="buy->fill", provenance="raw_web", f=0.4, c=0.2)
    trec.add_evidence(k, claim_key="buy->fill", provenance="internal_sim", f=0.9, c=0.9)
    se = trec.list_evidence(k, claim_key="buy->fill", provenance="self_exp")
    check("v4_evidence 自证查询不含 internal_sim",
          se == [] and len(trec.list_evidence(k, claim_key="buy->fill")) == 2)
    z = np.linspace(-1, 1, 128).astype(np.float32)
    a = tr.action_sem(1, 2, 3, 4)
    cid = trec.open_command(k, z, a, z * 0.5, np.ones(128, np.float32) * 0.2)
    got = trec.get_command(k, cid)
    check("v4_command 登记：OPEN + 向量落盘可重建",
          got["status"] == "OPEN" and np.allclose(got["z_t"], z)
          and np.allclose(got["action_sem"], a)
          and np.allclose(got["sigma_hat"], 0.2))
    check("pending_commands 可见 OPEN 条目",
          [c["command_id"] for c in trec.pending_commands(k)] == [cid])
    n1 = trec.settle_command(k, cid, feedback=b"result")
    n2 = trec.settle_command(k, cid, feedback=b"again")
    got2 = trec.get_command(k, cid)
    check("延迟反馈按 command_id 归位且只结算一次",
          n1 == 1 and n2 == 0 and got2["status"] == "SETTLED"
          and got2["feedback"] == b"result" and bool(got2["settled_at"]))
    k.close()


def main() -> int:
    for fn in (test_golden_and_contract, test_zero_text_and_no_torch,
               test_slot_bridge, test_schema_v45_and_migration,
               test_transition_record):
        fn()
    print(f"\nv350 V2a（EncoderProtocol/槽桥/TransitionRecord/v45）: "
          f"{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
