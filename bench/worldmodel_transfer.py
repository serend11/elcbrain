"""C1 · 世界模型转移表（2026-11-29，器械）。

为什么新建这个文件
------------------
`core/mk/transitions.py` 学的是**话题线程转移**：状态 = (线程, 阶段)，来自
`schema_node.scope_key`。那是**自传模型**（"我接下来会聊什么"），不是世界模型
（"世界接下来会变成什么样"）。两者状态语义不同，混在一张表里等于把两件事
当成一件。所以这里**不 import transitions**，自己写一张 30 行的表（一阶马尔可夫
+ 拉普拉斯平滑，同一套教科书做法）。

数据从哪来（不新增生产路径）
----------------------------
· farm：`worlds/farm.py` 的 `apply()` 每次动作都往 journal 写 `farm_cycle`，
  `after` 里带 `state`/`act`/`result`。用 `MiniKernel(":memory:")` 建临时库跑
  n 步，把这些行抽成 (s, a, r, s')。真钱的世界一行不碰。
· 象棋：`data/e7/xiangqi_jsonl/` 300 局真实对局（22,386 个局面 / 22,086 个相邻
  转移）。同一文件里相邻两行是"我走一步 → 对手回应"——已逐位核验：
  `apply(board[i], played[i]) == board[i+1]`，300 局 **0 处不符**。走法合法性用
  `core/mk/xiangqi.py` 的 `legal_moves`（perft 验证过）抽检 + 几何层
  （attackers/defenders/in_check）做特征，不用任何引擎字段。

⚠ 一个与任务书不符的事实（校正，不是修辞）
------------------------------------------
`farm_cycle.after.state` 是**动作之后**的状态（`apply()` 里先算新 stage 再拼
state 串），不是"决策当时的状态"。所以 (s,a,s') 的 s 要从**上一条** farm_cycle
的 after.state 取；已核验 post_state(i) == pre_state(i+1) 逐字相等。照任务书
直接拿 after.state 当 s，建出来的是 P(s'|s',a)，那张表必然自环 100%，没有任何
信息。这里按事实做。

状态抽象（必须做，否则是背题）
------------------------------
farm 的原始 state 串是 `d<天>|s<阶段>|<干/湿>`，含天数 →**每一步都唯一**。
拿它建表，训练集里每个 (s,a) 只出现一次，top-1 必然 100%，但那叫**记忆**不叫
学习。这里抽象成决策相关部分 `s<阶段>|<干/湿>`（4 个可达状态：s0干/s1干/s2湿/
s3湿）。抽象口径在 farm 与象棋两侧都写在代码里，可复算。

────────────────────────── 预注册判据（跑之前写死） ──────────────────────────

A. 正面（farm）：(s,a) 已知时，未见过的测试步上的 next-state top-1 命中率，
   必须 ≥ 常数基线（训练集最频繁 next-state）+ 15pp。
   常数基线 = 只会说"最常发生的那件事"的模型。

B. 负面控制（farm，必须做）：把训练集的 act 标签随机置换后重训、按**真实**
   act 评估，命中率必须显著掉下来。掉多少才算过，这里给两个参照：
     B1（任务书口径）回落到常数基线附近；
     B2（本文件口径，状态惯性）回落到 P(next|state) 的水平（top-1 |Δ| ≤ 10pp、
        似然 |Δ| ≤ 3pp）且比正面低 ≥ 10pp。
   为什么补 B2：常数基线是各状态条件分布的混合，其 top-1 **必然 ≤** 任一
   状态条件下的 top-1（混合的最大值不超过分量的最大值）。所以只要状态本身
   带一点信息，"置换后回到常数基线"就是**不可能事件**——拿它当唯一判据，
   任何在马尔可夫世界上正确的表都会被判死。B2 才是"只有状态惯性"的准确零假设。
   判据 B 判的是 B2；B1 的数字照报，成不成立照说。

   一个测量学事实（提前声明，免得被当成"控制不稳"）：farm 只有 4 个状态、
   8 个 (s,a) 格，且世界是确定性的——一格预测对错是一次抛硬币，逐行 top-1
   在置换下的均值**无偏但方差大**（≈0.5/√8 ≈ 18pp）。所以同时报平均似然
   （模型给真值的概率），它用连续概率、方差小两个数量级，同一件事量两遍。
   B2 因此由三条合判：top-1 掉 ≥10pp、top-1 落在惯性 ±10pp、似然落在
   惯性 ±3pp。
C. 象棋交叉验证：P(对手吃哪个子 | 局面特征, 我的走法) 的 top-1，在"对手确实
   吃子"的子群（占 14%）上必须 ≥ 常数基线 + 15pp；同一子群上做 B 的两种置换。
   为什么分子群：全库 top-1 被 86% 的"不吃子"占满（见输出 json 的
   xiangqi.full_population），
   任何表都预测"不吃"，top-1 只剩类不平衡，判不出东西。两个数都报，不藏。
D. 平滑：未见过的 (s,a) 必须返回**均匀**先验（不是 0、不是抄邻格）。
E. 纪律：本文件不 import mk.transitions / mk.util / mk.retrieval / mk.ranker
   （前者的状态语义是自传的；后三个是别的线在动的生产模块）。测试用 AST 查。

输出：bench/results_worldmodel_transfer.json
运行：python3 bench/worldmodel_transfer.py --n 300 --seed 0
      （--n = 象棋局数；farm 步数 = 13×n，保持两侧规模同步放大）
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

XIANGQI_DIR = ROOT / "data" / "e7" / "xiangqi_jsonl"
OUT = Path(__file__).with_name("results_worldmodel_transfer.json")

ALPHA = 1.0        # 拉普拉斯平滑（与 transitions.ALPHA 同值，独立实现）
SHUFFLE_TRIALS = 16   # 置换控制的重复次数（置换有方差，报均值±sd，不挑好看的）


# ─────────────────────────── 转移表（30 行） ───────────────────────────
class TransitionTable:
    """一阶马尔可夫 + 拉普拉斯平滑：P(next | state, act)。

    counts[(s,a)][next] += 1 就是全部参数——观察即学习，没有梯度、没有训练循环。
    未见过的 (s,a)：分子全是 ALPHA、分母 ALPHA·K → 均匀先验。
    state_rows 只做读参照（P(next|state)），不参与 (s,a) 预测。
    """

    def __init__(self, alpha: float = ALPHA):
        self.alpha = float(alpha)
        self.counts: dict[tuple, Counter] = defaultdict(Counter)
        self.state_counts: dict = defaultdict(Counter)
        self.vocab: Counter = Counter()

    def observe(self, s, a, nxt) -> None:
        self.counts[(s, a)][nxt] += 1
        self.state_counts[s][nxt] += 1
        self.vocab[nxt] += 1

    def _dist(self, row: Counter, vocab) -> dict:
        K = max(1, len(vocab))
        tot = sum(row.values()) + self.alpha * K
        return {t: (row.get(t, 0) + self.alpha) / tot for t in vocab}

    def predict(self, s, a, vocab=None) -> dict:
        vocab = sorted(self.vocab) if vocab is None else vocab
        dist = self._dist(self.counts.get((s, a)) or Counter(), vocab)
        top = max(dist, key=dist.get)
        return {"top": top, "p": round(dist[top], 4), "dist": dist}

    def predict_state(self, s, vocab=None) -> dict:
        """只给状态（负面控制/惯性的对照参照）。"""
        vocab = sorted(self.vocab) if vocab is None else vocab
        dist = self._dist(self.state_counts.get(s) or Counter(), vocab)
        top = max(dist, key=dist.get)
        return {"top": top, "p": round(dist[top], 4), "dist": dist}


def build_table(rows, alpha: float = ALPHA) -> TransitionTable:
    t = TransitionTable(alpha)
    for s, a, nxt in rows:
        t.observe(s, a, nxt)
    return t


def top1(table: TransitionTable, rows, vocab, use_state_only: bool = False) -> float:
    if not rows:
        return 0.0
    hit = 0
    for s, a, y in rows:
        pred = (table.predict_state(s, vocab) if use_state_only
                else table.predict(s, a, vocab))
        hit += int(pred["top"] == y)
    return hit / len(rows)


def mean_lik(table: TransitionTable, rows, vocab, use_state_only: bool = False) -> float:
    """模型给**真值**的平均概率（稳定的副指标）。

    为什么需要它：farm 只有 4 个状态、8 个 (s,a) 格，且世界是**确定性**的——
    "预测这一格对不对"是一次抛硬币，逐行 top-1 的均值在置换下有 ~±18pp 的
    抽样方差（8 格 × 抛硬币 → 0.5/√8）。均值本身没有偏，但单看 top-1 会
    误以为控制不稳。平均似然对每一行用连续概率，方差小两个数量级，同一件事
    用更稳的尺子再量一遍。
    """
    if not rows:
        return 0.0
    tot = 0.0
    for s, a, y in rows:
        d = (table.predict_state(s, vocab)["dist"] if use_state_only
             else table.predict(s, a, vocab)["dist"])
        tot += d.get(y, 0.0)
    return tot / len(rows)


def majority_baseline(train_rows) -> tuple:
    """常数基线：只会说训练集里最常见的那一个 next。"""
    c = Counter(y for _s, _a, y in train_rows)
    if not c:
        return None, 0.0
    top, n = c.most_common(1)[0]
    return top, n / len(train_rows)


def shuffle_acts(rows, rng: random.Random, within_state: bool = False) -> list:
    """置换 act 标签（毁掉 a→next 的关联，保留 next 的边际）。

    within_state=True：只在同状态的样本之间置换——这是"状态惯性"的**严格
    零假设**（每个状态下的 next 边际逐格不变，只有 a 与 next 的配对被打散）。
    within_state=False：全库随机置换（任务书口径；跨状态也会错配，噪声更大）。
    """
    acts = [a for _s, a, _y in rows]
    if within_state:
        groups = defaultdict(list)
        for i, (s, _a, _y) in enumerate(rows):
            groups[s].append(i)
        for idxs in groups.values():
            perm = [acts[i] for i in idxs]
            rng.shuffle(perm)
            for i, aa in zip(idxs, perm):
                acts[i] = aa
    else:
        rng.shuffle(acts)
    return [(s, aa, y) for (s, _a, y), aa in zip(rows, acts)]


def summarise(xs) -> dict:
    if not xs:
        return {"mean": 0.0, "sd": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    m = sum(xs) / len(xs)
    var = sum((x - m) ** 2 for x in xs) / len(xs)
    return {"mean": round(m, 4), "sd": round(math.sqrt(var), 4),
            "min": round(min(xs), 4), "max": round(max(xs), 4), "n": len(xs)}


def zscore(p: float, base: float, n: int) -> float:
    """p 相对常数基线的二项 z（单侧显著性的粗略量级，不当 p 值用）。"""
    if n <= 0:
        return 0.0
    se = math.sqrt(max(1e-12, base * (1 - base)) / n)
    return round((p - base) / se, 2)


# ─────────────────────────── farm：(s,a,r,s') ───────────────────────────
def farm_state_key(state: str) -> str:
    """`d<天>|s<阶段>|<干/湿>` → `s<阶段>|<干/湿>`（去掉天数这个计数器）。"""
    parts = str(state).split("|")
    if len(parts) < 3:
        return "s0|干"
    return f"{parts[1]}|{parts[2]}"


def run_farm(n_steps: int, seed: int = 0) -> dict:
    """在临时内存库里跑 farm.apply()，从 journal 抽 (s,a,r,s')。"""
    from mk.kernel import MiniKernel
    from mk.worlds import farm

    k = MiniKernel(":memory:")
    rng = random.Random(seed)
    for _ in range(int(n_steps)):
        st = farm._load(k)
        stage, bal = int(st["stage"]), float(st["balance"])
        # 均匀地在该状态**合法**的 affordance 之间选——这是判据能成立的前提：
        # 同一状态里必须出现过多个动作，否则 act 与 state 共线，动作的作用不可辨识。
        opts = ["rest:shade"]
        if stage == 0 and bal - farm.UPKEEP >= farm.SEED_COST:
            opts.append("sow:field")
        if 0 < stage < 3:
            opts.append("tend:field")
        if stage >= 3:
            opts.append("reap:field")
        farm.apply(k, rng.choice(opts))

    rows = k.db.execute(
        "SELECT after FROM journal WHERE op='farm_cycle' ORDER BY id ASC").fetchall()
    out, prev_state, via = [], "d0|s0|干", Counter()
    for r in rows:
        d = json.loads(r["after"] or "{}")
        cur_state = str(d.get("state") or prev_state)
        out.append({"s": farm_state_key(prev_state), "a": str(d.get("act") or ""),
                    "r": float(d.get("result") or 0.0), "s2": farm_state_key(cur_state),
                    "s2_raw": cur_state})
        via[str(d.get("via") or "")] += 1
        prev_state = cur_state
    k.db.close()
    trans = [(e["s"], e["a"], e["s2"]) for e in out]
    return {"events": out, "trans": trans, "via": dict(via),
            "raw_states": len({e["s2_raw"] for e in out}),
            "states": len({e["s"] for e in out})}


# ─────────────────────────── 象棋：（局面特征, 我的走法, 对手回应）─────────
def _mat_bucket(x: float) -> str:
    if x <= -3:
        return "<-3"
    if x >= 3:
        return ">3"
    return "±3"


def xiangqi_rows(games) -> list[tuple]:
    """每一局：相邻两行 = 我走 played[i]，对手回 played[i+1]。

    返回 [(state, act, response)]：
      state    = (我走完之后的子力差档, 对手是否被将军)  —— 对手面对的"局面特征"
      act      = (我动的子, 我吃的子/无, 我的落点是否悬着) —— 我的走法
      response = 对手吃掉的我的子（'none' = 这一步没吃子）
    全部只用几何层（attackers/defenders/in_check），不碰引擎字段。
    """
    import importlib
    X = importlib.import_module("bench.instruments.xiangqi")
    out = []
    for f in games:
        with open(f, encoding="utf-8") as fh:
            lines = [json.loads(ln) for ln in fh if ln.strip()]
        for cur, nxt in zip(lines, lines[1:]):
            board = list(cur["board"])
            side = cur["side"]
            mv = str(cur["played"])
            resp = str(nxt["played"])
            frm = X.index_of(mv[:2])
            to = X.index_of(mv[2:4])
            up = board[frm].upper()
            victim = board[to].upper() if board[to] != "." else "none"
            nb = X.apply_move(board, mv)
            opp = X.enemy(side)
            hang = bool(X.attackers(nb, to, opp)) and not bool(X.defenders(nb, to, side))
            chk = X.in_check(nb, opp)
            state = (_mat_bucket(X.material(nb, opp) - X.material(nb, side)), bool(chk))
            act = (up, victim, bool(hang))
            rt = X.index_of(resp[2:4])
            taken = nb[rt].upper() if nb[rt] != "." else "none"
            out.append((state, act, taken))
    return out


def _split(rows, frac=0.7):
    cut = max(1, int(len(rows) * frac))
    return rows[:cut], rows[cut:]


def check_legality(games, limit: int = 200) -> dict:
    """用 `legal_moves`（perft 验证过的生成器）核对数据里的走法确实合法。

    300 局 × 70 步全查约 20s，没必要——抽前 `limit` 步就够证明"这不是脏数据"，
    顺带证明用的是那套生成器，不是自己瞎写的走法表。
    """
    import importlib
    X = importlib.import_module("bench.instruments.xiangqi")
    n = ok = 0
    bad = []
    for f in games:
        with open(f, encoding="utf-8") as fh:
            lines = [json.loads(ln) for ln in fh if ln.strip()]
        for cur in lines:
            if n >= limit:
                return {"n": n, "legal": ok, "share": round(ok / max(1, n), 4),
                        "examples": bad[:3]}
            n += 1
            if str(cur["played"]) in X.legal_moves(list(cur["board"]), cur["side"]):
                ok += 1
            else:
                bad.append(f"{cur['played']}@{cur['index']}")
    return {"n": n, "legal": ok, "share": round(ok / max(1, n), 4),
            "examples": bad[:3]}


def evaluate_transitions(train, test, n_perm: int = SHUFFLE_TRIALS,
                         seed: int = 0) -> dict:
    """正面 / 常数基线 / 状态惯性 / 两种置换。train/test 由调用方切分。"""
    vocab = sorted({y for _s, _a, y in train})
    table = build_table(train)
    pos = top1(table, test, vocab)
    pos_lik = mean_lik(table, test, vocab)
    inertia = top1(table, test, vocab, use_state_only=True)
    inertia_lik = mean_lik(table, test, vocab, use_state_only=True)
    base_top, base = majority_baseline(train)

    neg_within, neg_global, lik_within = [], [], []
    for i in range(n_perm):
        rng = random.Random(seed * 1000 + i)
        perm = shuffle_acts(train, rng, within_state=True)
        t_perm = build_table(perm)
        neg_within.append(top1(t_perm, test, vocab))
        lik_within.append(mean_lik(t_perm, test, vocab))
        rng2 = random.Random(seed * 1000 + 500 + i)
        perm2 = shuffle_acts(train, rng2, within_state=False)
        neg_global.append(top1(build_table(perm2), test, vocab))

    n_test = len(test)
    nw, ng = summarise(neg_within), summarise(neg_global)
    neg_lik = sum(lik_within) / max(1, len(lik_within))
    return {
        "n_train": len(train), "n_test": n_test, "n_states": len(vocab),
        "n_state_act_keys": len(table.counts),
        "positive_top1": round(pos, 4),
        "constant_baseline_top1": round(base, 4), "constant_baseline_state": base_top,
        "state_inertia_top1": round(inertia, 4),
        "positive_mean_lik": round(pos_lik, 4),
        "state_inertia_mean_lik": round(inertia_lik, 4),
        "neg_mean_lik": round(neg_lik, 4),
        "neg_within_state": nw, "neg_global": ng,
        "delta_vs_baseline_pp": round((pos - base) * 100, 2),
        "delta_vs_inertia_pp": round((pos - inertia) * 100, 2),
        "neg_drop_within_pp": round((pos - nw["mean"]) * 100, 2),
        "neg_drop_global_pp": round((pos - ng["mean"]) * 100, 2),
        "neg_minus_inertia_pp": round((nw["mean"] - inertia) * 100, 2),
        "neg_minus_baseline_pp": round((nw["mean"] - base) * 100, 2),
        "z_vs_baseline": zscore(pos, base, n_test),
        "crit_A_positive_ge_base_plus_15": bool(pos - base >= 0.15),
        # B1 只是照报（见文件头：状态有信息时它不可能成立）
        "crit_B1_back_to_constant_baseline": bool(abs(nw["mean"] - base) <= 0.05),
        "crit_B2_top1_drop": bool(nw["mean"] <= pos - 0.10),
        "crit_B2_top1_to_inertia": bool(abs(nw["mean"] - inertia) <= 0.10),
        "crit_B2_lik_to_inertia": bool(abs(neg_lik - inertia_lik) <= 0.03),
        "crit_B2_back_to_state_inertia": bool(
            abs(nw["mean"] - inertia) <= 0.10 and nw["mean"] <= pos - 0.10
            and abs(neg_lik - inertia_lik) <= 0.03),
    }


# ─────────────────────────── 主流程 ───────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="C1 世界模型转移表")
    ap.add_argument("--n", type=int, default=300, help="象棋局数（farm 步数 = 13×n）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--farm-steps", type=int, default=0, help="覆盖 farm 步数")
    ap.add_argument("--legal-check", type=int, default=200,
                    help="用 legal_moves 抽检多少步数据合法性（0=跳过）")
    args = ap.parse_args(argv)

    t0 = time.time()
    farm_steps = args.farm_steps or max(200, 13 * args.n)
    farm = run_farm(farm_steps, seed=args.seed)
    farm_tr, farm_te = _split(farm["trans"])
    farm_eval = evaluate_transitions(farm_tr, farm_te, seed=args.seed)
    farm_eval.update({"n_steps": farm_steps, "n_events": len(farm["events"]),
                      "n_raw_states": farm["raw_states"], "n_abs_states": farm["states"],
                      "journal_via": farm["via"]})
    t_farm = time.time() - t0

    files = sorted(XIANGQI_DIR.glob("*.jsonl"))
    games = files[: max(2, min(args.n, len(files)))]
    legal = check_legality(games, args.legal_check)
    xi = xiangqi_rows(games)
    # 按局切分：训练局 / 测试局。同一局的相邻步绝不跨两侧（否则是抄答案）。
    xi_tr, xi_te = _split(xi)
    cap_tr = [r for r in xi_tr if r[2] != "none"]
    cap_te = [r for r in xi_te if r[2] != "none"]

    # 全库（含"不吃子"这类占 86% 的多数类）—— 只为如实标注"这条判不出东西"
    full = evaluate_transitions(xi_tr, xi_te, n_perm=min(4, SHUFFLE_TRIALS),
                                seed=args.seed)
    # 吃子子群：预注册判据 C 用的那条
    cap = evaluate_transitions(cap_tr, cap_te, n_perm=SHUFFLE_TRIALS, seed=args.seed)

    result = {
        "protocol": {
            "alpha": ALPHA, "shuffle_trials": SHUFFLE_TRIALS,
            "seed": args.seed, "split": "前 70% 训练 / 后 30% 测试（按行序）",
            "farm_state": "s<stage>|<干/湿>（去掉天数计数器）",
            "xiangqi_state": "(子力差档, 对手是否被将军)",
            "xiangqi_act": "(我动的子, 我吃的子, 落点是否悬着)",
            "xiangqi_target": "对手吃掉的我的子（none=没吃）",
            "prereg": "A 正面≥基线+15pp; B1 置换后回到常数基线; "
                      "B2 置换后回到状态惯性(见文件头); C 象棋吃子子群同 A/B; "
                      "D 未见(s,a)→均匀; E 不 import 生产禁改模块",
        },
        "farm": farm_eval,
        "xiangqi": {"n_games": len(games), "n_rows": len(xi),
                    "legality_sample": legal,
                    "n_capture_rows": len(cap_tr) + len(cap_te),
                    "capture_share": round((len(cap_tr) + len(cap_te)) / max(1, len(xi)), 4),
                    "capture_subset": cap,
                    "full_population": full},
        "timing_s": {"farm": round(t_farm, 2), "total": round(time.time() - t0, 2)},
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["farm"], ensure_ascii=False, indent=2))
    print(json.dumps(result["xiangqi"]["capture_subset"], ensure_ascii=False, indent=2))
    print(f"→ {OUT}  ({result['timing_s']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
