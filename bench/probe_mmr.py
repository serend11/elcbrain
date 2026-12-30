"""脏检查：全链路 hit@5 低于纯向量，是不是 MMR 把正解挤出去的。

只读 /tmp/mk_bench.db（scripts/bench.py --rebuild 产出），不改任何生产代码。
跑法：python3 bench/probe_mmr.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

from mk.kernel import MiniKernel  # noqa: E402
from mk import retrieval as R  # noqa: E402
from mk import onnx_embed  # noqa: E402


def load_q(fam):
    p = Path(__file__).parent / "dataset" / "queries.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r for r in rows if r["family"] == fam]


def score(k, qs, kk=10):
    h1 = h5 = 0
    for it in qs:
        ids = [h["id"] for h in k.recall(it["q"], k=kk, log=False)]
        if ids[:1] == [it["gold"]]:
            h1 += 1
        if it["gold"] in ids[:5]:
            h5 += 1
    n = len(qs)
    return h1 / n, h5 / n


def main():
    ok, why = onnx_embed.avail()
    if not ok:
        raise SystemExit(f"语义后端不可用：{why}")
    k = MiniKernel("/tmp/mk_bench.db", embedder=onnx_embed.load())
    orig = R.RetrievalMixin._diversify

    for fam in ("改写", "模糊"):
        qs = load_q(fam)
        R.RetrievalMixin._diversify = orig
        on = score(k, qs)
        R.RetrievalMixin._diversify = lambda self, items, k_, lam=0.25: items[:k_]
        off = score(k, qs)
        R.RetrievalMixin._diversify = orig
        print(f"【{fam}】n={len(qs)}")
        print(f"  MMR 开  hit@1 {on[0]:.3f}  hit@5 {on[1]:.3f}")
        print(f"  MMR 关  hit@1 {off[0]:.3f}  hit@5 {off[1]:.3f}")
        print(f"  差      hit@1 {off[0] - on[0]:+.3f}  hit@5 {off[1] - on[1]:+.3f}")


if __name__ == "__main__":
    main()
