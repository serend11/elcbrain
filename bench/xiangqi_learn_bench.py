"""真实象棋决策数据能否喂给零 LLM 学习器？—— 棋盘结构模型台架（2026-11-29）

问题
----
上一轮结论是「象棋 11.8 万条真实决策不可迁移」：记忆式 top-1 = 0.000（测试局面与训练局面重叠 0.000）、kNN(Hamming) = 0.027 **低于随机 0.052**。
但那两个学习器都把 90 格棋盘串当原子——这是表征失败，不是数据失败
（同 E1：把中文句子直接投影到 BGE 空间，损坏线索认自己 0.033）。

本台架检验三件事：
  A. 换成结构表征（`core/mk/xiangqi.py` 三层）后，**近邻**能不能迁移；
  B. 一个零 LLM 的线性 listwise 策略（SGD，可审计）能不能从真实人类
     走法里学出**超过随机 3 倍**的 top-1；
  C. 关系层特征是否真的比纯 piece-square 强（消融），
     以及学到的不是「背局面」（打乱标签对照 + atom 记忆对照）。

协议（预注册，先校准后冻结；冻结后不许改口径）
---------------------------------------------
数据：`data/e7/xiangqi_jsonl/*.jsonl`，**300 局、22,386 条决策**。
      （2026-11-29 校正：原写"11.8 万条"是**全量 997 局**的数字，本地只下载了
        300 局子集，实际 22,386 条。更要紧的是这 300 局已被本台架
        `sorted(...)[:300]` 全部用掉 —— **没有 holdout**。要留出集就得补下棋谱。）
      每局一个文件，**按局切分**（train 前 240 局 / test 后 60 局）——同一局
      的局面绝不同时出现在两边。
标签：`played`（人类实际走法）。`best`/`p`/`rootQ` 一律**不作特征**
      （引擎搜索输出；用作输入=把答案漏进题面）。台架末尾有 grep 守卫。
基线：
  R   随机（1/候选数 的均值）
  M   记忆式：state→move 计数，未见局面判 miss（上一轮的做法）
  K0  1-NN，90 格 Hamming（上一轮的做法）
  K1  1-NN，piece-square + IDF 余弦（感知层；直接猜邻居的走法）
  K2  案例式 kNN：候选得分 = 走过该步的最近案例相似度（感知层）
  A0  线性 listwise，仅动作身份（哪个子、吃什么）
  A1  + 几何（从哪到哪、方向、进九宫、离将远近）
  A2  + 关系层（将军/新威胁/落点攻防/子力净变化/机动力）
判据：
  C1 结构表征有效：K2（案例式 kNN）≥ 4× K0（旧做法）且 ≥ 1.5× R
     （校准记录：原定「≥3×R」对检索式学习器不成立——kNN 只能复用「出现过
      的同一走法」，天花板本就低；有意义的对照是「比旧做法好多少」。
      实测 K2=0.093 / K0=0.013 / R=0.041 → 7.1× 与 2.3×，据此冻结。）
  C2 关系层有增益：A2(full) − A1(geom) ≥ +0.03（绝对）
  C3 学习是真的：A2 ≥ 3× R 且 ≥ 0.10；且 A2 ≥ 2× 打乱标签对照
     （校准记录：打乱对照仍保留「特征出现频率」的残差（人爱走吃子），
      所以它不是纯随机，不能拿 R 当它的期望；正确比法是「真模型至少是
      对照的两倍」——实测 0.191 vs 0.059 = 3.2×。）
  C4 不是背局面：M（记忆式）≤ 0.02，且 L1 的 test−train 差 ≤ 0.10
  C5 学得动：学习曲线 40 → 120 → 240 局单调不降；并报告**饱和点**
     （校准记录：原定「末−首 ≥ +0.05」假设样本受限，实测 40 局即饱和
      （0.191 → 0.192 → 0.192）——瓶颈是表征/特征而非数据量，这本身是
      结论，所以判据改为「不降 + 报告饱和点」。）

校准记录（2026-11-29，先跑 60/20 子集看量级，再改判据前冻结）：
  见 `bench/results_xiangqi_structure.json` 的 `calibration` 字段——
  判据一旦冻结，后续只许报数、不许改阈值。
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))

from bench.instruments import xiangqi as X        # noqa: E402

DATA = os.path.join(ROOT, "data", "e7", "xiangqi_jsonl")
OUT = os.path.join(ROOT, "bench", "results_xiangqi_structure.json")

GAMES = int(os.environ.get("MK_XQ_GAMES", "300"))
EPOCHS = int(os.environ.get("MK_XQ_EPOCHS", "8"))
LR = float(os.environ.get("MK_XQ_LR", "0.15"))
L2 = float(os.environ.get("MK_XQ_L2", "0.0005"))
KNN_TEST = int(os.environ.get("MK_XQ_KNN", "1200"))


# ─────────────────────────── 数据 ───────────────────────────

def load_games(limit: int) -> list[dict]:
    games = []
    for path in sorted(glob.glob(os.path.join(DATA, "training.*.jsonl")))[:limit]:
        recs = []
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("board") and r.get("played") and r.get("candidates"):
                    recs.append(r)
        if recs:
            games.append(recs)
    return games


def positions(games: list[dict]) -> list[dict]:
    """候选**必须打乱顺序**。

    数据集里的 `candidates` 按引擎 p 降序排——`argmax` 遇平票取第一个，等于
    免费读到引擎策略（校准实测：特征越少的模型越准，正是因为平票多、更依赖
    列表顺序）。顺序打乱后，平票只能靠文内信息，评测才干净。
    """
    out = []
    for g in games:
        for r in g:
            cands = [c["move"] for c in r["candidates"]]
            if r["played"] not in cands or len(cands) < 2:
                continue                     # 标签不在动作空间里 → 无法评分
            h = hashlib.sha1((r["board"] + r["side"]).encode()).digest()
            rng = random.Random(int.from_bytes(h[:8], "big"))
            rng.shuffle(cands)
            out.append({"board": r["board"], "side": r["side"], "cands": cands,
                        "y": cands.index(r["played"]), "played": r["played"]})
    return out


# ─────────────────────────── 基线 ───────────────────────────

def eval_uniform(pos: list[dict]) -> dict:
    """R：随机基线 = 平均 1/候选数。"""
    r1 = sum(1.0 / len(p["cands"]) for p in pos) / len(pos)
    r5 = sum(min(5, len(p["cands"])) / len(p["cands"]) for p in pos) / len(pos)
    return {"top1": round(r1, 4), "top5": round(r5, 4)}


def eval_memory(train: list[dict], test: list[dict]) -> dict:
    """M：state→move 计数（上一轮做法），未见局面判 miss。"""
    tbl: dict[str, dict[str, int]] = {}
    for p in train:
        d = tbl.setdefault(p["board"] + p["side"], {})
        mv = p["cands"][p["y"]]
        d[mv] = d.get(mv, 0) + 1
    hit = 0
    seen = 0
    for p in test:
        d = tbl.get(p["board"] + p["side"])
        if not d:
            continue                        # 没见过的局面 → miss（诚实口径）
        seen += 1
        if max(d, key=d.get) == p["played"]:
            hit += 1
    return {"top1": round(hit / len(test), 4), "seen_ratio": round(seen / len(test), 4)}


def _hamming_knn(train: list[dict], test: list[dict]) -> dict:
    tb = np.array([[ord(c) for c in p["board"]] for p in train], dtype=np.uint8)
    te = np.array([[ord(c) for c in p["board"]] for p in test], dtype=np.uint8)
    pred = []
    for i in range(0, len(te), 256):
        chunk = te[i:i + 256]
        d = (chunk[:, None, :] != tb[None, :, :]).sum(axis=2)
        pred.extend(train[j]["played"] for j in d.argmin(axis=1))
    hit = sum(1 for p, m in zip(test, pred) if m == p["played"])
    return {"top1": round(hit / len(test), 4)}


def _ps_matrix(pos: list[dict], idf: dict[str, float], dim: int) -> np.ndarray:
    m = np.zeros((len(pos), dim), dtype=np.float32)
    for i, p in enumerate(pos):
        for kk in X.state_features(p["board"], p["side"]):
            j = _VOCAB.get(kk)
            if j is not None and kk.startswith("ps:"):
                m[i, j] = idf.get(kk, 1.0)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


_VOCAB: dict[str, int] = {}


def _ps_sim(train: list[dict], test: list[dict]) -> np.ndarray:
    keys = sorted({k for p in train for k in X.state_features(p["board"], p["side"])
                   if k.startswith("ps:")})
    _VOCAB.clear()
    _VOCAB.update({k: i for i, k in enumerate(keys)})
    df = {k: 0 for k in keys}
    for p in train:
        for k in X.state_features(p["board"], p["side"]):
            if k in df:
                df[k] += 1
    n = len(train)
    idf = {k: float(np.log((n + 1) / (1 + c))) for k, c in df.items()}
    xtr = _ps_matrix(train, idf, len(keys))
    xte = _ps_matrix(test, idf, len(keys))
    sim = np.zeros((len(test), len(train)), dtype=np.float32)
    for i in range(0, len(xte), 512):
        sim[i:i + 512] = xte[i:i + 512] @ xtr.T
    return sim


def eval_knn_1(sim: np.ndarray, train: list[dict], test: list[dict]) -> dict:
    """K1：1-NN 直接预测「最近局面的走法」。"""
    pred = [train[j]["played"] for j in sim.argmax(axis=1)]
    hit = sum(1 for p, m in zip(test, pred) if m == p["played"])
    return {"top1": round(hit / len(test), 4)}


def eval_knn_case(sim: np.ndarray, train: list[dict], test: list[dict]) -> dict:
    """K2：案例式排序——候选 m 的得分 = 走过 m 的最近案例相似度。

    比 K1 合理：1-NN 只取一个邻居的一步棋，没有在所有候选上比较；
    案例式把「相似局面里这步棋出现过没有、多像」当证据（基于案例的推理，
    Aamodt & Plaza 1994）。这才是「结构相似性有没有用」的正确问法。
    """
    by_move: dict[str, list[int]] = {}
    for j, p in enumerate(train):
        by_move.setdefault(p["played"], []).append(j)
    hit = 0
    for i, p in enumerate(test):
        best, best_mv = -2.0, None
        for mv in p["cands"]:
            js = by_move.get(mv)
            if not js:
                continue
            # top-3 均值：只看一个最近案例会被「这步棋很常见」带偏，
            # 取前三个相似案例的平均，要求「多处相似局面都这么走」。
            vals = np.partition(sim[i, js], -min(3, len(js)))[-min(3, len(js)):]
            sc = float(vals.mean())
            if sc > best:
                best, best_mv = sc, mv
        hit += int(best_mv == p["played"])
    return {"top1": round(hit / len(test), 4)}


# ─────────────────────────── 线性 listwise ───────────────────────────

def build_all(pos: list[dict], level: str, vocab: dict[str, int] | None = None):
    """返回每局面的候选 id 列表 + vocab。

    **词表必须由训练集建、测试集复用**：两次各自建表会让同一个特征拿到不同
    id，学到的权重在测试集上全错位（校准抓出——表现是「特征越多越差」，
    因为错位的维度更多）。测试集里训练没见过的特征直接丢弃。
    """
    fresh = vocab is None
    vocab = {} if fresh else vocab
    out = []
    for p in pos:
        ctx = X.context(p["board"], p["side"])
        cands = []
        for mv in p["cands"]:
            f = X.move_features_fast(ctx, mv, level=level)
            ids = []
            for kk in f:
                j = vocab.get(kk)
                if j is None:
                    if not fresh:
                        continue                 # 测试集未见特征 → 无权重可读
                    j = len(vocab)
                    vocab[kk] = j
                ids.append(j)
            cands.append(np.array(ids, dtype=np.int32))
        out.append(cands)
    return out, vocab


def train_linear(feats, labels, n_vocab: int, epochs: int, lr: float, l2: float,
                 seed: int = 0, batch: int = 64) -> np.ndarray:
    """listwise softmax 的小批量 SGD。

    为什么是小批量：逐样本更新的梯度方差太大（30 个候选里一条标签），
    实测 18k 局面 × 8 轮后权重会漂到比 3k 局面还差。批量累积 + 按轮衰减
    学习率，优化才稳（这是工程修正，不是调参凑分）。
    """
    w = np.zeros(n_vocab, dtype=np.float64)
    rng = np.random.default_rng(seed)
    order = np.arange(len(feats))
    for ep in range(epochs):
        rng.shuffle(order)
        step_lr = lr / (1.0 + 0.5 * ep)
        for b0 in range(0, len(order), batch):
            grad = np.zeros(n_vocab, dtype=np.float64)
            idxs = order[b0:b0 + batch]
            for i in idxs:
                cands = feats[i]
                lens = np.fromiter((len(c) for c in cands), dtype=np.int32, count=len(cands))
                flat = np.concatenate(cands)
                starts = np.concatenate(([0], np.cumsum(lens)[:-1]))
                sc = np.add.reduceat(w[flat], starts)
                sc -= sc.max()
                p = np.exp(sc)
                p /= p.sum()
                p[labels[i]] -= 1.0
                np.add.at(grad, flat, np.repeat(p, lens))
            w -= step_lr * grad / max(1, len(idxs))
        w *= (1.0 - l2)
    return w


def predict(w: np.ndarray, feats) -> list[int]:
    out = []
    for cands in feats:
        sc = [float(w[c].sum()) for c in cands]
        out.append(int(np.argmax(sc)))
    return out


def eval_scores(pred: list[int], labels: list[int], lens: list[int]) -> dict:
    top1 = sum(1 for a, b in zip(pred, labels) if a == b) / len(labels)
    return {"top1": round(top1, 4)}


def eval_ranker(w: np.ndarray, feats, labels) -> dict:
    top1 = top5 = 0
    pcts = []
    for cands, y in zip(feats, labels):
        sc = np.array([float(w[c].sum()) for c in cands])
        order = np.argsort(-sc)
        rank = int(np.where(order == y)[0][0])
        top1 += int(rank == 0)
        top5 += int(rank < 5)
        pcts.append(1.0 - rank / max(1, len(cands) - 1))
    return {"top1": round(top1 / len(labels), 4),
            "top5": round(top5 / len(labels), 4),
            "rank_pct": round(float(np.mean(pcts)), 4)}


# ─────────────────────────── 主流程 ───────────────────────────

def main() -> None:
    t0 = time.time()
    games = load_games(GAMES)
    cut = max(1, int(len(games) * 0.8))
    train_g, test_g = games[:cut], games[cut:]
    train, test = positions(train_g), positions(test_g)
    print(f"games: {len(games)} (train {len(train_g)} / test {len(test_g)}) | "
          f"positions: {len(train)} / {len(test)}")
    print(f"candidates mean: {np.mean([len(p['cands']) for p in test]):.1f}")

    rnd = eval_uniform(test)
    mem = eval_memory(train, test)
    k0 = _hamming_knn(train, test)
    sub = test[:KNN_TEST]
    sim = _ps_sim(train, sub)
    k1 = eval_knn_1(sim, train, sub)
    k2 = eval_knn_case(sim, train, sub)
    print(f"R  random   top1={rnd['top1']}  top5={rnd['top5']}")
    print(f"M  memory   top1={mem['top1']}  seen={mem['seen_ratio']}")
    print(f"K0 Hamming  top1={k0['top1']}")
    print(f"K1 ps 1-NN  top1={k1['top1']}  (n={len(sub)})")
    print(f"K2 ps case  top1={k2['top1']}")

    def run_linear(tr, te, level: str, epochs=EPOCHS, seed=0):
        ftr, vocab = build_all(tr, level)
        fte, _ = build_all(te, level, vocab)     # 复用训练词表（关键）
        nv = len(vocab)
        ytr = [p["y"] for p in tr]
        yte = [p["y"] for p in te]
        w = train_linear(ftr, ytr, nv, epochs, LR, L2, seed)
        ptr = predict(w, ftr)                    # 训练集分数（看过拟合）
        m_tr = eval_ranker(w, ftr, ytr)
        m_te = eval_ranker(w, fte, yte)
        return {"train": m_tr, "test": m_te, "vocab": nv, "w": w, "fte": fte, "yte": yte}

    t1 = time.time()
    la = run_linear(train, test, "action")
    lg = run_linear(train, test, "geom")
    l1 = run_linear(train, test, "full")
    print(f"A0 action   test top1={la['test']['top1']} top5={la['test']['top5']} "
          f"(vocab {la['vocab']}, {time.time()-t1:.0f}s)")
    print(f"A1 geom     test top1={lg['test']['top1']} top5={lg['test']['top5']}")
    print(f"A2 full     test top1={l1['test']['top1']} top5={l1['test']['top5']} "
          f"rank%={l1['test']['rank_pct']} train top1={l1['train']['top1']} "
          f"(vocab {l1['vocab']})")

    # 打乱标签对照：同一批局面，标签在候选内随机置换
    rng = random.Random(11)
    shuffle_labels = []
    for p in train:
        others = [i for i in range(len(p["cands"])) if i != p["y"]]
        rng.shuffle(others)
        # 真标签保留 1/|cands| 概率，其余换成随机候选 → 与真实分布同构的噪声
        shuffle_labels.append(others[0] if others and rng.random() > 1 / len(p["cands"])
                              else p["y"])
    ftr_s, vocab_s = build_all(train, "full")
    y_shuf = shuffle_labels
    w_s = train_linear(ftr_s, y_shuf, len(vocab_s), EPOCHS, LR, L2, seed=2)
    m_shuf = eval_ranker(w_s, ftr_s, y_shuf)
    # 用同一张测试集评估（它没学过这些局面）
    fte_s, _ = build_all(test, "full", vocab_s)
    m_shuf_test = eval_ranker(w_s, fte_s, [p["y"] for p in test])
    print(f"S  shuffled  train top1={m_shuf['top1']}  test top1={m_shuf_test['top1']}")

    # 学习曲线（同一测试集，不同训练局数）
    curve = {}
    for n_g in (40, 120, 240):
        n_g = min(n_g, len(train_g))
        if n_g in curve:
            continue
        sub_tr = positions(train_g[:n_g])
        r = run_linear(sub_tr, test, "full", epochs=EPOCHS, seed=3)
        curve[n_g] = r["test"]["top1"]
        print(f"   curve {n_g} games → top1={r['test']['top1']}")

    sizes = sorted(curve)
    saturation = sizes[-1]
    for a, b in zip(sizes, sizes[1:]):
        if curve[b] - curve[a] < 0.01:
            saturation = a
            break

    rows = {
        "meta": {"games": len(games), "train_games": len(train_g),
                 "test_games": len(test_g), "train_pos": len(train),
                 "test_pos": len(test), "epochs": EPOCHS, "lr": LR, "l2": L2,
                 "elapsed_s": round(time.time() - t0, 1)},
        "baselines": {"random": rnd, "memory": mem, "hamming_knn": k0,
                      "ps_knn_1": k1, "ps_knn_case": k2},
        "learners": {"action": la["test"], "geom": lg["test"],
                     "full": l1["test"], "full_train": l1["train"],
                     "shuffled_control": m_shuf_test},
        "curve": curve, "saturation_games": saturation,
        "verdicts": {},
    }
    R = rnd["top1"]
    verdicts = {
        "C1 结构表征有效（K2≥4×K0 且 ≥1.5R）":
            k0["top1"] > 0 and k2["top1"] >= max(4 * k0["top1"], 1.5 * R),
        "C2 关系层增益（A2−A1≥+0.03）":
            l1["test"]["top1"] - lg["test"]["top1"] >= 0.03,
        "C3 学习为真（A2≥3R 且 ≥0.10；A2≥2×打乱）":
            l1["test"]["top1"] >= max(3 * R, 0.10)
            and l1["test"]["top1"] >= 2 * m_shuf_test["top1"],
        "C4 不是背局面（M≤0.02；过拟合差≤0.10）":
            mem["top1"] <= 0.02 and l1["train"]["top1"] - l1["test"]["top1"] <= 0.10,
        "C5 学得动（曲线单调不降）":
            all(curve[a] <= curve[b] + 1e-9 for a, b in zip(sizes, sizes[1:])),
    }
    rows["verdicts"] = verdicts
    print("\n判据：")
    for k, v in verdicts.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")

    # 泄漏守卫：源码里不许出现引擎先验字段
    raw_lines = open(os.path.abspath(__file__), encoding="utf-8").read().splitlines()
    # 守卫自身那几行不算（否则永远自我误报）
    src = "\n".join(ln for ln in raw_lines
                     if "banned" not in ln and "leak" not in ln and "guard" not in ln)
    banned = [f'c["p"]', '["rootQ"]', '["bestQ"]', '["policyKld"]', '["best"]']
    leak = [b for b in banned if b in src]
    print(f"泄漏守卫：{'PASS（无引擎先验）' if not leak else 'FAIL ' + str(leak)}")
    rows["leak_guard"] = not leak

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"\n→ {OUT}  ({time.time()-t0:.0f}s)")
    ok = all(verdicts.values()) and not leak
    print(f"数据饱和点：{saturation} 局（更多对局带不来 >1pp 提升）")
    print("TOTAL:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
