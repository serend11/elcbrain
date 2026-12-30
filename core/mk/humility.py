"""机制④ 领域级元置信（进新领域先谦虚）——唯一一个"不用重训就能上线"的人类机制。

人类的元认知有一层更高：对"这个领域我有没有把握"的判断，是从
「进过多少次新领域、每次头几步命中率多少」里学出来的。工程对应：

    conf' = w · conf + (1 − w) · base,   w = n / (n + k)

- n    = 该领域的暴露次数（这个世界我见过多少步）
- k    = 先验强度（伪计数，默认 50：见 50 步之前，先信先验一半）
- base = 全局基率（没见过的世界，先押"一般世界长什么样"）

性质（与人类对齐）：
1. n=0（完全陌生）→ conf' = base：没有任何证据时不装懂；
2. n→∞ → conf' = conf：见得多了，回到模型自己的判断；
3. 单调、连续、可解释，不改变主干、不按场景训练模型（只有两个全局标量）。

配套两条纪律（接住 v137）：
- 谦虚只能表达为"多验证、小步走"（probe），绝不能表达成"别动"（stop）；
- 密度门只裁剪置信，不动候选场的乐观初值（R-MAX），探索不被压扁。
"""
from __future__ import annotations

import math


class DomainHumility:
    """领域级元置信：按暴露次数向全局基率收缩。"""

    def __init__(self, k: float = 50.0, base: float | None = None):
        self.k = float(max(1e-6, k))
        self.base = None if base is None else float(base)

    def weight(self, n: float) -> float:
        """模型自己的置信的权重 w（0→全先验，1→全模型）。"""
        n = max(0.0, float(n))
        return n / (n + self.k)

    def adjust(self, conf: float, n: float, base: float | None = None) -> float:
        """收缩后的置信。base 缺省用构造时的全局基率。"""
        b = self.base if base is None else float(base)
        if b is None:
            return float(conf)
        w = self.weight(n)
        return w * float(conf) + (1.0 - w) * b

    def gate(self, conf: float, n: float, *, base: float | None = None,
             act: float = 0.6, probe: float = 0.25) -> str:
        """四档门控的"读法"：只影响做/问/查/停，不替大脑选动作。

        - act   ：置信够高 → 照常做
        - probe ：不确定 → 小步试探（**不是不动**）
        - ask   ：极不确定且可询问 → 问（有 O-talk 时才有意义）
        """
        c = self.adjust(conf, n, base)
        if c >= act:
            return "act"
        if c >= probe:
            return "probe"
        return "ask"


class DomainPriorTable:
    """领域类型先验表：训练世界的 z 质心 + 该世界基率。

    人不是押一个全局先验：进新场景会先判断"这像哪一类"，再取那一类的经验。
    工程对应：新输入的 z 找最近质心 → 用那个世界的基率做先验；表很小、可丢弃，
    随重训回流（新增世界 = 表加一行，不是加模型）。
    """

    def __init__(self, centroids, bases, names=None):
        import numpy as np
        self.centroids = np.asarray(centroids, dtype=np.float32)
        self.bases = [float(b) for b in bases]
        self.names = list(names or range(len(self.bases)))

    @classmethod
    def load(cls, path):
        import json
        d = json.loads(open(path, encoding="utf-8").read())
        if "rows" in d:                      # 训练脚本产出的格式
            return cls([r["centroid"] for r in d["rows"]],
                       [r["base"] for r in d["rows"]],
                       [r["name"] for r in d["rows"]])
        return cls(d["centroids"], d["bases"], d.get("names"))

    def save(self, path):
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"centroids": [[float(x) for x in c] for c in self.centroids],
                       "bases": self.bases, "names": self.names}, f,
                      ensure_ascii=False)

    def nearest(self, z):
        import numpy as np
        z = np.asarray(z, dtype=np.float32).reshape(-1)
        d = ((self.centroids - z) ** 2).sum(1)
        i = int(d.argmin())
        return i, self.names[i], self.bases[i], float(d[i] ** 0.5)

    def prior_for(self, z) -> float:
        return self.nearest(z)[2]

    def adjust(self, conf, z, n, k: float = 50.0) -> float:
        return DomainHumility(k=k).adjust(conf, n, self.prior_for(z))


class DomainStats:
    """按领域的在线计数（Beta 先锚定全局基率）——"见几次就校准"。

    人类进新游戏十把就知道这游戏难不难；不是重训，是先把先验换掉。
    先验 = (hits + s·base) / (hits + misses + s)，s 是先验强度（默认 8：
    大约 8 次观察后，经验开始压过先验）。
    """

    def __init__(self, global_base: float, strength: float = 8.0):
        self.base = float(global_base)
        self.str = float(max(1e-6, strength))
        self.hits = 0.0
        self.misses = 0.0

    def update(self, hit: bool) -> None:
        if hit:
            self.hits += 1.0
        else:
            self.misses += 1.0

    @property
    def n(self) -> float:
        return self.hits + self.misses

    def prior(self) -> float:
        return (self.hits + self.str * self.base) / (self.n + self.str)

    def adjust(self, conf: float, k: float = 50.0, n: float | None = None) -> float:
        return DomainHumility(k=k).adjust(
            conf, self.n if n is None else n, self.prior())


def online_curve(conf, y, global_base: float, strength: float = 8.0,
                 k: float = 50.0, checkpoints=(0, 5, 20, 100, 500)) -> dict:
    """按时间顺序在线收敛：第 k 步之后（含）的 ECE（因果，不看未来）。"""
    st = DomainStats(global_base, strength)
    preds = []
    for c, yy in zip(conf, y):
        preds.append(st.adjust(float(c), k=k))
        st.update(bool(yy))
    out = {}
    for cp in checkpoints:
        cp = int(cp)
        seg = preds[cp:] or preds[-1:]
        out[cp] = round(ece_from_p(seg, list(y)[cp:] or [y[-1]]), 4)
    return out


def ece_from_p(p, y, bins: int = 10) -> float:
    tot, N = 0.0, len(p)
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        idx = [j for j, v in enumerate(p) if lo <= v < hi or (i == bins - 1 and v == 1.0)]
        if idx:
            mp = sum(p[j] for j in idx) / len(idx)
            my = sum(float(y[j]) for j in idx) / len(idx)
            tot += len(idx) / N * abs(mp - my)
    return float(tot)


def ece_with_humility(conf, y, n, base, k: float = 50.0, bins: int = 10) -> float:
    """把一组 (conf, y, n) 按收缩后置信算 ECE（训练侧验收用，与运行时同一公式）。"""
    h = DomainHumility(k=k, base=base)
    p = [h.adjust(c, m) for c, m in zip(conf, n)]
    return ece_from_p(p, y, bins=bins)


def adaptation_curve_with_priors(conf, y, priors, k: float = 50.0,
                                 checkpoints=(0, 10, 50, 200, 1000)) -> dict:
    """按"每个样本自己的领域先验"算校准曲线（机制④的领域级版本）。"""
    out = {}
    for n in checkpoints:
        p = [DomainHumility(k=k).adjust(c, n, b) for c, b in zip(conf, priors)]
        out[int(n)] = round(ece_from_p(p, y), 4)
    return out


def adaptation_curve(conf, y, base, k: float = 50.0,
                     checkpoints=(0, 10, 50, 200, 1000)) -> dict:
    """一个"新世界"进入时的校准曲线：暴露 n 步后 ECE 是多少。

    这是"进新领域先谦虚、见几次就校准"的直接验收：
    n=0 应显著更差（只有先验）、随 n 增长应单调下降、n 大时回到模型水平。
    """
    out = {}
    for n in checkpoints:
        out[int(n)] = round(ece_with_humility(conf, y, [n] * len(conf), base, k=k), 4)
    return out


def _demo() -> None:  # pragma: no cover - 手工演示
    h = DomainHumility(k=50, base=0.26)
    for n in (0, 10, 50, 200, 1000):
        print(f"n={n:<5} conf=0.90 → {h.adjust(0.90, n):.3f}  gate={h.gate(0.90, n)}")


if __name__ == "__main__":  # pragma: no cover
    _demo()
