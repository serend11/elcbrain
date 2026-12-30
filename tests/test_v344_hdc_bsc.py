#!/usr/bin/env python3
"""v344 · V0 HDC 1024-bit 二进制 BSC 增量（hdc.bsc_*）+ 旧 HRR 浮点 API 原封不动。

对齐：v4.1 §2.1 / §5.0 B2（u64[16] 1024-bit 打包 BSC，XOR 绑定 + POPCNT 相似度）。
钉住：
  1. 旧 API（atom/bind/unbind/bundle/cos/recover，DIM=2048 浮点 FFT）一条没动；
  2. bsc_atom 确定性 + 准正交；bsc_bind=XOR 自逆；bsc_bundle 多数（平票→0）；
  3. bsc_sim ∈ [-1,1]；与 underwater.B2 帧 1024-bit 互转无损；
  4. 越界/非法维度 raise，不静默。

运行：python3 tests/test_v344_hdc_bsc.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))

import numpy as np                                                    # noqa: E402

from mk import hdc                                                    # noqa: E402
from mk import underwater as uw                                       # noqa: E402

PASS, FAIL = [], []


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


TOKENS = ["客户", "项目", "甲", "乙", "丙", "丁", "role", "fill", "金额", "日期"]


def test_legacy_untouched() -> None:
    print("\n─── 旧 HRR API 原封不动 ───")
    check("DIM 仍为 2048（旧 HRR）", hdc.DIM == 2048)
    a = hdc.atom("客户")
    b = hdc.atom("甲")
    check("旧 atom 仍返回 2048 维单位向量", isinstance(a, np.ndarray)
          and a.shape == (2048,) and abs(float(np.linalg.norm(a)) - 1.0) < 1e-6)
    check("旧 bind/unbind 仍可逆（回环 cos > 0.5）",
          hdc.cos(hdc.unbind(hdc.bind(a, b), a), b) > 0.5)
    rec = hdc.recover([("客户", "甲"), ("项目", "乙")], "客户", ["甲", "乙", "丙"])
    check("旧 recover 仍能解出角色填充", rec["top"] == "甲", rec["top"])


def test_atom_orthogonality() -> None:
    print("\n─── bsc_atom：确定性 + 准正交 ───")
    check("bsc_atom 确定性（同 token 跨调用相同）",
          hdc.bsc_atom("客户") == hdc.bsc_atom("客户"))
    check("bsc_atom 不同 token 不同", hdc.bsc_atom("客户") != hdc.bsc_atom("甲"))
    check("bsc_atom 是 1024-bit 整数",
          all(0 <= hdc.bsc_atom(t) < (1 << 1024) for t in TOKENS)
          and isinstance(hdc.bsc_atom("客户"), int))
    sims = [abs(hdc.bsc_sim(hdc.bsc_atom(a), hdc.bsc_atom(b)))
            for i, a in enumerate(TOKENS) for b in TOKENS[i + 1:]]
    check("45 对 token 两两 |sim| < 0.15（准正交）", max(sims) < 0.15,
          round(max(sims), 3))
    check("bsc_sim(x,x)=1 / bsc_sim(x,~x)=-1",
          hdc.bsc_sim(a := hdc.bsc_atom("客户"), a) == 1.0
          and hdc.bsc_sim(a, a ^ ((1 << 1024) - 1)) == -1.0)


def test_bind() -> None:
    print("\n─── bsc_bind：XOR 自逆 ───")
    a, b = hdc.bsc_atom("客户"), hdc.bsc_atom("甲")
    ab = hdc.bsc_bind(a, b)
    check("bind = XOR", ab == (a ^ b))
    check("bind 自逆：bind(bind(a,b),a) == b", hdc.bsc_bind(ab, a) == b)
    check("bind 结果与两个成员都不相似",
          abs(hdc.bsc_sim(ab, a)) < 0.15 and abs(hdc.bsc_sim(ab, b)) < 0.15)
    check("bind 越界拒绝",
          raises(lambda: hdc.bsc_bind(a, 1 << 1024), ValueError)
          and raises(lambda: hdc.bsc_bind(-1, a), ValueError))


def test_bundle() -> None:
    print("\n─── bsc_bundle：逐位多数（平票→0）───")
    atoms = [hdc.bsc_atom(t) for t in TOKENS[:5]]
    bundled = hdc.bsc_bundle(atoms)
    member_sims = [hdc.bsc_sim(bundled, a) for a in atoms]
    outsider = hdc.bsc_sim(bundled, hdc.bsc_atom("外部词"))
    check("5 原子多数捆绑后与每个成员 sim > 0.20（理论 ≈0.375）",
          min(member_sims) > 0.20, [round(x, 3) for x in member_sims])
    check("与非成员不相似（|sim| < 0.15）", abs(outsider) < 0.15, round(outsider, 3))
    check("单个向量 bundle 返回自身", hdc.bsc_bundle([atoms[0]]) == atoms[0])
    check("两个不同向量平票→0（结果 = a & b）",
          hdc.bsc_bundle([atoms[0], atoms[1]]) == (atoms[0] & atoms[1]))
    check("两个相同向量 bundle = 自身", hdc.bsc_bundle([atoms[0], atoms[0]]) == atoms[0])
    check("空列表 / 越界拒绝",
          raises(lambda: hdc.bsc_bundle([]), ValueError)
          and raises(lambda: hdc.bsc_bundle([atoms[0], 1 << 1024]), ValueError))


def test_hamming_and_dims() -> None:
    print("\n─── hamming / 维度校验 ───")
    a = hdc.bsc_atom("客户")
    b = a ^ 0b1011
    check("bsc_hamming 计数正确", hdc.bsc_hamming(a, a) == 0 and hdc.bsc_hamming(a, b) == 3)
    check("bsc_sim 对称且 ∈ [-1,1]",
          hdc.bsc_sim(a, b) == hdc.bsc_sim(b, a)
          and -1.0 <= hdc.bsc_sim(a, b) <= 1.0)
    check("bsc_atom 非法维度拒绝（非 8 的倍数 / 过小）",
          raises(lambda: hdc.bsc_atom("x", dim=100), ValueError)
          and raises(lambda: hdc.bsc_atom("x", dim=4), ValueError))
    check("bsc_atom 支持 512-bit 短维（不同 dim 原子不同）",
          hdc.bsc_atom("客户", dim=512) != hdc.bsc_atom("客户", dim=1024)
          and hdc.bsc_atom("客户", dim=512) < (1 << 512))


def test_b2_interop() -> None:
    print("\n─── 与 underwater.B2 互转 ───")
    a = hdc.bsc_atom("客户")
    frame = uw.encode_b2([1, 2, 0x8001], a)
    dec = uw.decode_b2(frame)
    check("bsc_atom → B2 帧 → 解码后与原原子相同", dec.hdc == a)
    check("B2 帧解码原子再算 sim == 1.0", hdc.bsc_sim(dec.hdc, a) == 1.0)
    all_ones = (1 << 1024) - 1
    check("1024-bit 满值经 B2 往返无损", uw.decode_b2(uw.encode_b2([], all_ones)).hdc == all_ones)


def main() -> int:
    for fn in (test_legacy_untouched, test_atom_orthogonality, test_bind,
               test_bundle, test_hamming_and_dims, test_b2_interop):
        fn()
    print(f"\nv344 HDC 1024-bit BSC 增量: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("失败项：", FAIL)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
