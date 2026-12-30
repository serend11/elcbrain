"""结构抽象、跨领域类比与「假设→演绎→检验」推理环（Phase C3，2026-12-12）。

在统一内部思维语言 `thought.py` 之上，零 LLM 实现四项高阶认知能力：
  1. 关系结构抽象（Gentner 1983 SMT）：`abstract_role_graph(t)` 把具体领域名词
     脱敏为规范角色槽位 `?v0, ?v1, ...`，保留关系算子与量级骨架，使零词面重叠
     的不同领域可比较同构性。
  2. 少样本 Stitch 关系压缩（Bowers 2023 / DreamCoder）：`stitch_compress(thoughts)`
     用纯符号 MDL 判据，从 2–4 个跨领域例子里抽出可复用的领域无关 `MacroConcept`。
  3. 跨领域结构类比迁移：`analogy_transfer(sources, target)` 匹配同构关系子图，
     把已知域 A 的因果结论映射为未知域 B 的**低置信可检验假设**（不冒充事实）。
  4. 「假设 → 演绎 → 检验」科学闭环（Gopnik 2012 / Pearl L2）：
     `propose_hypotheses` → `deduce_prediction` → `test_and_update`（贝叶斯更新，
     证实晋升教训、证伪标记 `refuted`）。
  5. D4' 复合器官提案校验器：`verify_organ_proposal(k, thought, provenance)` 守住
     「器官只提案、不直接落 raw、未验证最高降级为 conf≤0.35 假设」三条铁律。

约束：零 LLM、零新表（复用 kv `reasoning.macros` / `reasoning.hypotheses` + journal）。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from . import thought as TH
from .util import now

MACROS_KEY = "reasoning.macros"
HYPS_KEY = "reasoning.hypotheses"

MAX_MACROS = 32
MAX_HYPS = 32
ORGAN_MAX_CONF = 0.35      # D4' 铁律：外部器官未经验证的提案最高置信度上限


@dataclass(frozen=True)
class MacroConcept:
    """Stitch 压缩抽出的领域无关关系概念。"""
    mid: str
    pattern_sexpr: str
    support: int
    domains: tuple[str, ...]
    mdl_gain: float
    examples: tuple[str, ...] = ()
    at: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["domains"] = list(self.domains)
        d["examples"] = list(self.examples)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "MacroConcept":
        return cls(
            mid=str(d.get("mid") or ""),
            pattern_sexpr=str(d.get("pattern_sexpr") or ""),
            support=int(d.get("support") or 0),
            domains=tuple(str(x) for x in (d.get("domains") or ())),
            mdl_gain=float(d.get("mdl_gain") or 0.0),
            examples=tuple(str(x) for x in (d.get("examples") or ())),
            at=str(d.get("at") or ""),
        )


@dataclass(frozen=True)
class Hypothesis:
    """一条显式可证伪假设（支持「假设 → 演绎 → 检验」闭环）。"""
    hid: str
    thought: TH.Thought
    world: str
    action: str
    expected: Any
    conf: float = 0.35
    evidence_n: int = 0
    hits: int = 0
    status: str = "proposed"       # proposed | testing | confirmed | refuted
    source: str = "analogy"        # analogy | cause_journal | organ_proposal
    basis: tuple[str, ...] = ()
    at: str = ""
    # 先验置信（创建时的 conf）。没有它，Beta 更新会把"迁移来的弱先验"
    # 当成"掷过一枚硬币"，一次检验就翻盘（M5 对账在生产上抓到的真问题）。
    conf0: float | None = None

    def to_dict(self) -> dict:
        return {
            "hid": self.hid,
            "thought": self.thought.to_dict(),
            "world": self.world,
            "action": self.action,
            "expected": self.expected,
            "conf": round(float(self.conf), 4),
            "evidence_n": int(self.evidence_n),
            "hits": int(self.hits),
            "status": self.status,
            "source": self.source,
            "basis": list(self.basis),
            "at": self.at,
            # 没有显式先验时按**中性** 0.5 记，不能拿当前 conf 顶替：
            # 否则每次回写都把先验抬高一点，置信度会无限漂移（v335 抓到的）。
            "conf0": round(float(self.conf0 if self.conf0 is not None else 0.5), 4),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Hypothesis":
        return cls(
            hid=str(d.get("hid") or ""),
            thought=TH.Thought.from_dict(d.get("thought") or {}),
            world=str(d.get("world") or ""),
            action=str(d.get("action") or ""),
            expected=d.get("expected"),
            conf=float(d.get("conf", 0.35)),
            evidence_n=int(d.get("evidence_n") or 0),
            hits=int(d.get("hits") or 0),
            status=str(d.get("status") or "proposed"),
            source=str(d.get("source") or "analogy"),
            basis=tuple(str(b) for b in (d.get("basis") or ())),
            at=str(d.get("at") or ""),
            conf0=(float(d["conf0"]) if d.get("conf0") is not None else None),
        )


# ── 1. Gentner 关系结构抽象（去领域词面 → 角色槽位图）────────────────────
_STRUCT_TOKENS = {
    ">", "<", ">=", "<=", "=", "==", "!=", "<>",
    "high", "low", "loss", "win", "safe", "risk",
}


def abstract_role_graph(t: TH.Thought) -> tuple[TH.Thought, dict[str, str]]:
    """把具体实体名脱敏为规范角色变量 `?v0, ?v1, ...`，返回 `(抽象树, 实体→变量映射)`。

    保留结构算子（IF/AND/CMP/CAUSE/PREDICT 等）、比较符与数值阈值，
    使不同领域的同构关系结构映射为完全相同的规范骨架。
    """
    var_map: dict[str, str] = {}

    def _norm(node: Any) -> Any:
        if isinstance(node, TH.Thought):
            if node.op == "ATOM" and node.args:
                name = str(node.args[0])
                if name.lower() in _STRUCT_TOKENS:
                    return TH.Thought(op="ATOM", args=(name.lower(),), conf=node.conf)
                if name not in var_map:
                    var_map[name] = f"?v{len(var_map)}"
                rest = tuple(_norm(a) for a in node.args[1:])
                return TH.Thought(op="ATOM", args=(var_map[name],) + rest, conf=node.conf)
            return TH.Thought(
                op=node.op,
                args=tuple(_norm(a) for a in node.args),
                conf=node.conf,
            )
        if isinstance(node, (int, float)):
            # 数值粗化为量级桶，避免 0.72 vs 0.75 阻断跨领域同构
            fv = float(node)
            if abs(fv) <= 1.0:
                return round(fv * 5.0) / 5.0
            return round(fv, 1)
        if isinstance(node, str):
            if node in _STRUCT_TOKENS:
                return node
            if node not in var_map:
                var_map[node] = f"?v{len(var_map)}"
            return var_map[node]
        return node

    return _norm(t), var_map


def _iter_subthoughts(t: TH.Thought) -> list[TH.Thought]:
    out = [t]
    for a in t.args:
        if isinstance(a, TH.Thought):
            out.extend(_iter_subthoughts(a))
    return out


def _tree_size(t: Any) -> int:
    if isinstance(t, TH.Thought):
        return 1 + sum(_tree_size(a) for a in t.args)
    return 1


# ── 2. Stitch 少样本关系压缩（纯符号 MDL）────────────────────────────────
_OPS = {"SEQ", "AND", "OR", "NOT", "ATOM", "CMP", "CAUSE", "TIME", "IF",
        "QUESTION", "HYPOTHESIS", "GOAL", "PROP", "BECAUSE", "STEP",
        "PREDICT", "ACT", "OUTCOME", "FORALL", "EXISTS"}


def _has_literal(pat: str) -> bool:
    """模式里有没有**字面量**（动作名/结果词等），还是纯角色变量。

    结构抽象的代价：`ATOM(action, move:e)` 抽象后变成 `(ATOM ?v0 ?v1)`，
    这样的"宏"没有语义，占着 reasoning.macros 会被别的模块当真。
    """
    import re as _re
    for tok in _re.findall(r"[^\s()\[\]{},\"]+", pat or ""):
        t = tok.strip("'\"")
        if not t or t in _OPS:
            continue
        if _re.fullmatch(r"\?v\d+", t):
            continue
        if t in (":", "true", "false", "None"):
            continue
        return True
    return False


def stitch_compress(
    thoughts: list[tuple[str, TH.Thought]],
    *,
    min_support: int = 2,
    min_nodes: int = 3,
    abstract: bool = True,
) -> list[MacroConcept]:
    """在嵌套 Thought 树上执行 Stitch 式 MDL 压缩。

    入参：`[(domain, Thought), ...]`
    只要某个非平凡关系子图（节点数 ≥ min_nodes）出现 ≥ min_support 次且
    MDL 增益 `support * (size - 1) - (size + 1) > 0`，即抽成领域无关 `MacroConcept`。
    """
    buckets: dict[str, dict[str, Any]] = {}
    for dom, root in thoughts:
        seen_in_root: set[str] = set()
        for sub in _iter_subthoughts(root):
            sz = _tree_size(sub)
            if sz < min_nodes:
                continue
            if abstract:
                abs_t, _ = abstract_role_graph(sub)
                pat = TH.to_sexpr(abs_t)
            else:
                # 技能宏必须保留具体动作名：把 move:e 抽象成 ?v1 之后，
                # "手法"就没了，只剩"做过三步"。
                pat = TH.to_sexpr(sub)
            if pat in seen_in_root:
                continue
            seen_in_root.add(pat)
            b = buckets.setdefault(pat, {
                "size": sz, "support": 0, "domains": set(), "examples": [],
            })
            b["support"] += 1
            b["domains"].add(str(dom or "unknown"))
            ex = TH.to_sexpr(sub)
            if len(b["examples"]) < 4 and ex not in b["examples"]:
                b["examples"].append(ex)

    macros: list[MacroConcept] = []
    ts = now()
    for pat, info in buckets.items():
        sup = int(info["support"])
        sz = int(info["size"])
        if sup < min_support:
            continue
        mdl_gain = float(sup * (sz - 1) - (sz + 1))
        if mdl_gain <= 0:
            continue
        if not _has_literal(pat):
            # 全是 ?v0/?v1 的模式 = "原子×N"，压缩得再好也是空壳。
            # 生产实测（12-12 夜班）：4 个宏里 3 个是 (ATOM ?v0 ?v1) 串，
            # 还有一个把 QUESTION 模板当成了宏。宁缺毋滥。
            continue
        mid = "M_" + hashlib.sha1(pat.encode("utf-8")).hexdigest()[:10]
        macros.append(MacroConcept(
            mid=mid,
            pattern_sexpr=pat,
            support=sup,
            domains=tuple(sorted(info["domains"])),
            mdl_gain=round(mdl_gain, 2),
            examples=tuple(info["examples"]),
            at=ts,
        ))
    macros.sort(key=lambda m: (-len(m.domains), -m.mdl_gain, -m.support, m.mid))
    return macros[:MAX_MACROS]


def stitch_from_traj(k, world: str, *, min_support: int = 2,
                     max_len: int = 4, limit: int = 6) -> list[MacroConcept]:
    """从**真实动作轨迹**里压出技能宏（人是从做过的动作序列里抽技能的）。

    为什么不用 thought.stream：那边是"想法"，且生产实测 24 条全是同一个 AND 形状，
    压出来全是空壳。`game.traj.{world}` 是真实动作序列（move:e → pick:gold …），
    重复出现的子序列才是"可复用的手法"。
    """
    import json as _json
    try:
        traj = _json.loads(k.kv_get(f"game.traj.{world}") or "[]")
    except Exception:                                      # noqa: BLE001
        return []
    acts = [str(t.get("act") or "") for t in traj if isinstance(t, dict)]
    acts = [a for a in acts if a]
    if len(acts) < min_support * 2:
        return []
    pairs: list[tuple[str, TH.Thought]] = []
    for n in range(2, max(2, int(max_len)) + 1):
        for i in range(len(acts) - n + 1):
            win = acts[i:i + n]
            pairs.append((str(world), TH.compose(
                "SEQ", *[TH.atom("act", a) for a in win],
                basis=(f"traj:{world}:{i}",), conf=0.5)))
    macros = stitch_compress(pairs, min_support=min_support, min_nodes=2,
                             abstract=False)
    # 技能是**序列**，不是"这个动作做过很多次"。单原子（support 高、mdl 大）
    # 会把真正的组合压下去，所以这里只留 SEQ。
    macros = [m for m in macros if "(SEQ" in m.pattern_sexpr]
    if macros:
        try:
            prev = _json.loads(k.kv_get(MACROS_KEY) or "[]")
        except Exception:                                  # noqa: BLE001
            prev = []
        seen = {m.get("mid") for m in prev if isinstance(m, dict)}
        merged = list(prev) + [m.to_dict() for m in macros if m.mid not in seen]
        try:
            k.kv_set(MACROS_KEY, _json.dumps(merged[-MAX_MACROS:], ensure_ascii=False))
        except Exception:                                  # noqa: BLE001
            pass
    return macros[:limit]


# ── 3. 跨领域结构类比迁移（Gentner SMT）──────────────────────────────────
def analogy_transfer(
    source_rules: list[tuple[str, TH.Thought]],
    target_premise: TH.Thought,
    *,
    target_world: str = "",
    target_action: str = "",
) -> Hypothesis | None:
    """把已知域 A 的条件/因果规则 `(IF/CAUSE premise consequence)` 经结构同构迁移到目标域 B。

    绝不把类比结果当事实，而是产出一条 `conf <= 0.35` 的可检验 `Hypothesis`。
    """
    tgt_abs, tgt_map = abstract_role_graph(target_premise)
    tgt_sexpr = TH.to_sexpr(tgt_abs)
    inv_tgt = {v: k for k, v in tgt_map.items()}

    for src_dom, rule in source_rules:
        if rule.op not in ("IF", "CAUSE") or len(rule.args) < 2:
            continue
        if not isinstance(rule.args[0], TH.Thought):
            continue
        src_prem_abs, src_map = abstract_role_graph(rule.args[0])
        if TH.to_sexpr(src_prem_abs) != tgt_sexpr:
            continue
        # 同构命中！构造源变量 → 目标实体的结构映射表
        transfer_map: dict[str, str] = {}
        for src_ent, var_name in src_map.items():
            if var_name in inv_tgt:
                transfer_map[src_ent] = inv_tgt[var_name]
        conseq = rule.args[1]
        mapped_conseq = (
            TH.substitute(conseq, transfer_map)
            if isinstance(conseq, TH.Thought) else conseq
        )
        hyp_thought = TH.compose(
            "HYPOTHESIS", target_premise, mapped_conseq,
            basis=rule.basis + (f"analogy:{src_dom}->{target_world}",),
            conf=min(0.35, round(float(rule.conf) * 0.5, 4)),
        )
        hid = "H_" + hashlib.sha1(
            f"{target_world}|{target_action}|{TH.to_sexpr(hyp_thought)}".encode("utf-8")
        ).hexdigest()[:10]
        # ATOM(name, value) 的 args=(name, value)：可证伪的是**值**不是键名。
        # 原来取 args[0] 得到的是 "outcome" 这个键，导致 expected 永远对不上观测
        # （v330 实测：假设一出生就注定被证伪）。
        exp_val = mapped_conseq
        if isinstance(mapped_conseq, TH.Thought) and mapped_conseq.args:
            exp_val = (mapped_conseq.args[1] if len(mapped_conseq.args) >= 2
                       else mapped_conseq.args[0])
        return Hypothesis(
            hid=hid,
            thought=hyp_thought,
            world=str(target_world),
            action=str(target_action),
            expected=exp_val,
            conf=hyp_thought.conf,
            evidence_n=0,
            hits=0,
            status="proposed",
            source="analogy",
            basis=hyp_thought.basis,
            at=now(),
        )
    return None


# 只允许迁移"有代价的结论"；过程性结果（moved/spectate/ok）跨域迁出来是空话。
TRANSFERABLE_OUTCOMES = ("win", "loss")   # 用 canon_outcome 归一后的写法


def review_episode_steps(k, world: str, episode: str, *, top: int = 3) -> dict:
    """一局结束的**步骤级复盘**：哪几步真正改变了走向。

    为什么需要：一局的输赢现在被整体归因给"某一动作"，一局 20 步，赢了你不知道
    是哪步赢的——那是混淆。这里把误差最大的几步挑出来，写成一条可反查的
    `(BECAUSE (SEQ (STEP n act) …) (OUTCOME …))`，归因落在步上，不是全局。
    """
    ep = str(episode or "")
    if not ep:
        return {"skipped": "no_episode"}
    try:
        rows = k.db.execute(
            "SELECT step, chosen, reward FROM decision_log "
            "WHERE world=? AND episode=? AND settled_at IS NOT NULL "
            "ORDER BY step ASC", (str(world), ep)).fetchall()
    except Exception as e:                                 # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:100]}
    if len(rows) < 2:
        return {"skipped": "too_few_steps", "n": len(rows)}
    rw = [float(r["reward"] or 0.0) for r in rows]
    mean = sum(rw) / len(rw)
    scored = sorted(
        ({"step": int(r["step"]), "action": str(r["chosen"] or ""),
          "reward": float(r["reward"] or 0.0),
          "dev": round(abs(float(r["reward"] or 0.0) - mean), 4)}
         for r in rows),
        key=lambda x: -x["dev"])[:max(1, int(top))]
    scored.sort(key=lambda x: x["step"])
    outcome = "win" if sum(rw) > 0 else "loss"
    try:
        t = TH.compose(
            "BECAUSE",
            TH.compose("SEQ", *[TH.atom("step", str(x["step"]),
                                        marks=(("dev", x["dev"]),))
                                for x in scored]),
            TH.atom("outcome", outcome),
            basis=(f"episode:{ep}",), conf=0.5)
        TH.push_stream(k, t)
        k._journal("postmortem_steps", "kv", None,
                   after={"world": world, "episode": ep, "outcome": outcome,
                          "steps": scored, "n_steps": len(rows),
                          "sexpr": TH.to_sexpr(t)[:160]})
    except Exception as e:                                 # noqa: BLE001
        k._journal("postmortem_steps_error", "kv", None,
                   after={"err": f"{type(e).__name__}: {e}"[:120]})
        return {"error": "write"}
    return {"world": world, "episode": ep, "outcome": outcome,
            "key_steps": scored, "n_steps": len(rows)}


def propose_from_analogy(
    k,
    *,
    source_world: str,
    target_world: str,
    kind_of,
    target_actions: list[str],
    limit: int = 2,
    min_hits: int = 5,
    min_conf: float = 0.50,
    sig_of=None,
) -> list[Hypothesis]:
    """跨域迁移的生产入口：把源世界的强因果边**按世界无关的动作类型**迁到目标世界。

    为什么必须带 `kind`：`analogy_transfer` 的结构匹配会先把实体抽象成角色变量，
    裸的 `ATOM(action, wait:board)` 和 `ATOM(action, house)` 抽象完是同一个形状，
    于是"任意动作→任意结果"都能匹配上——那是错用旧经验，不是迁移。
    所以前提里带上世界无关的 `kind`（commit_resource / probe / withdraw / wait），
    只在同类动作之间迁；`kind_of(action)` 由调用方按该世界 `affordances()` 提供。

    产物一律是 `conf <= 0.35` 的假设（`analogy_transfer` 自己封顶），要过干预检验
    才能晋升——迁移是**先验**，不是事实。
    """
    out: list[Hypothesis] = []
    try:
        rows = k.db.execute(
            "SELECT action, outcome, conf, hits FROM journal_cause "
            "WHERE world=? AND hits>=? AND conf>=? "
            "ORDER BY conf DESC, hits DESC LIMIT ?",
            (str(source_world), int(min_hits), float(min_conf), max(1, int(limit)) * 3)
        ).fetchall()
    except Exception:                                      # noqa: BLE001
        return out

    # 按世界无关类型归并源边：**闸门在这里做**，不指望 analogy_transfer 的结构匹配
    # 去分辨类型——它会把实体名抽象成角色变量，kind 一起被抹掉（v330 实测：
    # look 会匹配上 bet 的规则）。同类里取 conf 最高的一条做代表。
    by_kind: dict[str, tuple[str, str, float]] = {}
    for r in rows:
        src_act = str(r["action"] or "")
        if canon_outcome(r["outcome"]) not in TRANSFERABLE_OUTCOMES:
            # "moved/spectate/ok" 这类**过程性结果**不该跨域迁：
            # 生产实测把 dungeon 的 move→moved 迁成 farm 的 tend:field→moved，
            # 结构合法、语义空转。只迁有输赢后果的结论。
            continue
        kind = str(kind_of(src_act) or "")
        if not kind:
            continue                      # 说不清是什么类动作 → 不迁（宁缺毋滥）
        cur = by_kind.get(kind)
        if cur is None or float(r["conf"]) > cur[2]:
            by_kind[kind] = (src_act, str(r["outcome"] or ""), float(r["conf"]))
    if not by_kind:
        return out

    for tgt_act in target_actions:
        if len(out) >= max(1, int(limit)):
            break
        kind = str(kind_of(tgt_act) or "")
        src = by_kind.get(kind)
        if src is None:
            continue
        src_act, src_out, src_conf = src
        if sig_of is not None:
            # 关系签名（Gentner 的"系统性约束"）：只按动作大类迁还是太粗，
            # 加一层"高暴露/低暴露 + 可逆/不可逆"的分档——同样的 cause 只在
            # 同档动作之间才算同构。
            try:
                if str(sig_of(src_act) or "") != str(sig_of(tgt_act) or ""):
                    continue
            except Exception:                              # noqa: BLE001
                pass
        rule = TH.compose(
            "CAUSE",
            TH.atom(kind, src_act),
            TH.atom("outcome", src_out),
            basis=(f"journal_cause:{source_world}:{src_act}->{src_out}",),
            conf=src_conf,
        )
        hyp = analogy_transfer(
            [(str(source_world), rule)], TH.atom(kind, tgt_act),
            target_world=str(target_world), target_action=str(tgt_act))
        if hyp is None:
            continue
        out.append(register_hypothesis(k, hyp))
    return out


# ── 4. 假设 → 演绎 → 检验 科学闭环 ───────────────────────────────────────
def _load_hyps(k) -> list[Hypothesis]:
    try:
        arr = json.loads(k.kv_get(HYPS_KEY) or "[]")
        if not isinstance(arr, list):
            return []
        return [Hypothesis.from_dict(x) for x in arr if isinstance(x, dict)]
    except Exception:                                      # noqa: BLE001
        return []


def _save_hyps(k, hyps: list[Hypothesis]) -> None:
    try:
        k.kv_set(HYPS_KEY, json.dumps([h.to_dict() for h in hyps[:MAX_HYPS]],
                                      ensure_ascii=False))
    except Exception:                                      # noqa: BLE001
        pass


def register_hypothesis(k, hyp: Hypothesis) -> Hypothesis:
    # 创建即钉住先验：迁移/相关性给的 0.35 与"掷硬币 0.5"必须能被区分。
    if hyp.conf0 is None:
        hyp = Hypothesis(hid=hyp.hid, thought=hyp.thought, world=hyp.world,
                         action=hyp.action, expected=hyp.expected, conf=hyp.conf,
                         evidence_n=hyp.evidence_n, hits=hyp.hits,
                         status=hyp.status, source=hyp.source, basis=hyp.basis,
                         at=hyp.at, conf0=float(hyp.conf))
    hyps = [h for h in _load_hyps(k) if h.hid != hyp.hid]
    hyps.insert(0, hyp)
    _save_hyps(k, hyps)
    try:
        k._journal("hypothesis_proposed", "kv", hyp.hid,
                   after={"world": hyp.world, "action": hyp.action,
                          "expected": str(hyp.expected)[:40],
                          "conf": hyp.conf, "source": hyp.source})
    except Exception:                                      # noqa: BLE001
        pass
    return hyp


def open_hypotheses(k, *, limit: int = 5) -> list[Hypothesis]:
    return [h for h in _load_hyps(k) if h.status in ("proposed", "testing")][:max(1, int(limit))]


def deduce_prediction(hyp: Hypothesis, env: dict[str, Any]) -> dict:
    """演绎步：在当前环境量 `env` 上直接求值假设的 `Thought`，产出可证伪预测。"""
    val = TH.eval_thought(hyp.thought, env)
    return {
        "hid": hyp.hid,
        "triggered": val is not None,
        "predicted": val,
        "expected": hyp.expected,
        "conf": hyp.conf,
    }


# 结果词表不统一是真实存在的：cause_journal._cat_exp 给 "lose"，_sign 给 "loss"。
# 直接字符串相等会让"loss 类假设"永远对不上观测 → 永远被证伪（v329 实测抓出）。
_OUTCOME_CANON = {
    "lose": "loss", "loss": "loss", "lost": "loss", "loses": "loss", "失败": "loss",
    "win": "win", "wins": "win", "won": "win", "胜": "win", "赢": "win",
    "draw": "draw", "flat": "draw", "平": "draw", "draws": "draw",
}


def canon_outcome(v: Any) -> str:
    """把结果值归一到一个口径（比较用；不改存量数据）。"""
    s = str(v).strip().lower()
    return _OUTCOME_CANON.get(s, s)


def test_and_update(k, hid: str, observed_outcome: Any) -> dict:
    """检验步：拿真实实验结果更新假设置信度（贝叶斯更新；证实晋升、证伪标 refuted）。"""
    hyps = _load_hyps(k)
    target = next((h for h in hyps if h.hid == hid), None)
    if target is None:
        return {"ok": False, "reason": "not_found", "hid": hid}

    matched = canon_outcome(observed_outcome) == canon_outcome(target.expected)
    n_new = target.evidence_n + 1
    hits_new = target.hits + (1 if matched else 0)
    # 先验按"等效 2 次观测"折算：conf0=0.5 时退化为标准 Beta(1,1)。
    # 迁移来的 0.35 会被保留成 0.7 条等效命中，而不是被当成 1:1 硬币。
    c0 = float(target.conf0 if target.conf0 is not None else 0.5)
    conf_new = round((hits_new + 2.0 * c0) / (n_new + 2.0), 4)
    status_new = "testing"
    lesson_rid = None
    if n_new >= 3 and conf_new >= 0.72:
        status_new = "confirmed"
        try:
            lesson_rid = k.encode(
                f"实验证实假设[{target.world}:{target.action}]：{TH.compile_to_text(target.thought)}",
                gate=False, source="reflection",
            )
            k.add_judge(lesson_rid, "agree", f"假设检验通过 ({hits_new}/{n_new})")
        except Exception:                                  # noqa: BLE001
            lesson_rid = None
    elif n_new >= 2 and conf_new <= 0.25:
        status_new = "refuted"

    updated = Hypothesis(
        hid=target.hid, thought=target.thought, world=target.world,
        action=target.action, expected=target.expected,
        conf=conf_new, evidence_n=n_new, hits=hits_new,
        status=status_new, source=target.source, basis=target.basis, at=now(),
        conf0=c0,
    )
    _save_hyps(k, [updated if h.hid == hid else h for h in hyps])
    try:
        k._journal("hypothesis_tested", "kv", hid,
                   after={"matched": matched, "hits": hits_new, "n": n_new,
                          "conf": conf_new, "status": status_new,
                          "lesson_rid": lesson_rid})
    except Exception:                                      # noqa: BLE001
        pass
    return {
        "ok": True, "hid": hid, "matched": matched,
        "hits": hits_new, "n": n_new, "conf": conf_new,
        "status": status_new, "lesson_rid": lesson_rid,
    }


def propose_from_cause_journal(k, *, limit: int = 3) -> list[Hypothesis]:
    """把 `journal_cause` 里的高置信相关性边转为待干预验证的显式假设（L1 → L2）。"""
    out: list[Hypothesis] = []
    try:
        row = k.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='journal_cause'"
        ).fetchone()
        if row is None:
            return []
        rows = k.db.execute(
            "SELECT action, outcome, conf, hits FROM journal_cause "
            "WHERE hits >= 3 AND conf >= 0.40 ORDER BY conf DESC, hits DESC LIMIT ?",
            (limit,)).fetchall()
    except Exception:                                      # noqa: BLE001
        return []
    for r in rows:
        act = str(r["action"] or "")
        oc = str(r["outcome"] or "")
        t_h = TH.compose(
            "HYPOTHESIS", TH.atom("action", act), TH.atom(oc),
            basis=(f"journal_cause:{act}->{oc}",),
            conf=min(0.45, round(float(r["conf"]) * 0.6, 4)),
        )
        hid = "H_" + hashlib.sha1(f"cj|{act}|{oc}".encode("utf-8")).hexdigest()[:10]
        h = Hypothesis(
            hid=hid, thought=t_h, world="", action=act, expected=oc,
            conf=t_h.conf, status="proposed", source="cause_journal",
            basis=t_h.basis, at=now(),
        )
        out.append(register_hypothesis(k, h))
    return out


# ── 4.5 主动检验（Pearl L2）：为了让假设被检验，**故意**去执行它 ──────────
INTERV_KEY = "reasoning.intervention"
INTERV_AT_KEY = "reasoning.interv_at"


def maybe_intervene(k, world: str, mod, *, max_age_h: float = 24.0,
                    min_gap_min: float = 30.0, max_evidence: int = 6) -> dict | None:
    """挑一条本世界的假设，返回**该故意执行的动作**（没有就 None）。

    为什么需要它：`test_and_update` 原来没有任何生产调用方——脑会提案、不会做实验。
    这里把"检验"变成一次真实干预：挑一个合法动作去执行，等这一局结束再把输赢喂回去。
    代价是偶尔会为了学习走一步"不那么优"的动作，所以有三道闸：只挑同类世界的
    待检验假设、至少间隔 `min_gap_min` 分钟、每条假设最多吃到 `max_evidence` 条证据。
    """
    try:
        from .util import now as _now
        last = str(k.kv_get(INTERV_AT_KEY) or "")
        if last:
            from datetime import datetime, timezone
            gap = (datetime.now(timezone.utc)
                   - datetime.fromisoformat(last)).total_seconds() / 60.0
            if gap < float(min_gap_min):
                return None
    except Exception:                                      # noqa: BLE001
        pass
    try:
        fn = getattr(mod, "affordances", None)
        ids = {str(a.get("id")) for a in (fn(k) if callable(fn) else []) or []
               if a.get("id")}
    except Exception:                                      # noqa: BLE001
        return None
    if not ids:
        return None
    from datetime import datetime, timezone
    t_now = datetime.now(timezone.utc)
    best = None
    for h in _load_hyps(k):
        if h.world != str(world) or h.status not in ("proposed", "testing"):
            continue
        if h.action not in ids or h.evidence_n >= int(max_evidence):
            continue
        if canon_outcome(h.expected) not in TRANSFERABLE_OUTCOMES:
            # 一局结束只能给出 win/lose；"moved/ok/spectate" 这类步骤级结论
            # 用一局的输赢去判它，会把"没对上"当成"证伪"——那是污染信念，不是检验。
            continue
        try:
            age_h = (t_now - datetime.fromisoformat(h.at)).total_seconds() / 3600.0
        except Exception:                                  # noqa: BLE001
            age_h = 0.0
        if age_h > float(max_age_h):
            continue
        if best is None or age_h > best[0]:
            best = (age_h, h)
    if best is None:
        return None
    h = best[1]
    plan = {"hid": h.hid, "world": str(world), "action": h.action,
            "expected": str(h.expected), "age_h": round(best[0], 2),
            "episode": str(k.kv_get(f"game.episode.{world}") or ""),
            "at": _now()}
    try:
        import json as _json
        k.kv_set(INTERV_KEY, _json.dumps(plan, ensure_ascii=False))
        k.kv_set(INTERV_AT_KEY, plan["at"])
    except Exception:                                      # noqa: BLE001
        pass
    return plan


def observe_episode(k, world: str, r: dict) -> dict | None:
    """一局结束（run_done）时把输赢喂回假设；不是本局干预的就不动。"""
    try:
        if not isinstance(r, dict) or not r.get("run_done"):
            return None
        raw = str(k.kv_get(INTERV_KEY) or "")
        if not raw:
            return None
        import json as _json
        plan = _json.loads(raw)
        if str(plan.get("world")) != str(world):
            return None
        if "won" not in r:            # 世界没给胜负 → 不知道就不记
            k.kv_set(INTERV_KEY, "")
            k._journal("hyp_intervention_skipped", "kv", None,
                       after={"hid": plan.get("hid"), "why": "no_won"})
            return None
        outcome = "win" if r.get("won") else "loss"
        res = test_and_update(k, str(plan.get("hid")), outcome)
        k.kv_set(INTERV_KEY, "")
        k._journal("hyp_intervention_result", "kv", None,
                   after={"hid": plan.get("hid"), "action": plan.get("action"),
                          "outcome": outcome, "status": res.get("status"),
                          "conf": res.get("conf")})
        return res
    except Exception as e:                                 # noqa: BLE001
        try:
            k._journal("hyp_intervention_error", "kv", None,
                       after={"error": f"{type(e).__name__}: {e}"[:120]})
        except Exception:                                  # noqa: BLE001
            pass
        return None


SIMS_KEY = "reasoning.sims"
SIM_STATS_KEY = "reasoning.sim_stats"


def simulate(k, world: str, aids: list[str], *, branch: int = 3,
             max_depth: int = 3) -> dict:
    """结构替换反事实（M3）：用**有出处的历史前提**推"如果再做一次会怎样"。

    纪律：
      · 前提必须来自 `thought.recall`（有 basis、链深受限）——检索不到就是 UNKNOWN；
      · 前提允许链深 ≤3（`recall` 的口径），但**只做一步** rollout（branch<=3）；
        深搜要的样本量本仓撑不起，先证明"一步反事实"有增量。
      · 结果**先预注册**（写 `reasoning.sims` 带时间戳 + journal），再等现实对账，
        不许事后补写（那是解释器，不是推演）。
    """
    out: dict = {"sims": [], "unknown": []}
    try:
        from . import thought as _th
    except Exception:                                      # noqa: BLE001
        return out
    for aid in list(aids)[:max(1, int(branch))]:
        pre = [_t for _t in _th.recall(k, str(aid), limit=1, max_depth=int(max_depth))]
        if not pre:
            out["unknown"].append(str(aid))
            continue
        t = pre[0]
        def _find_predict(node, depth=1):
            """在 depth<=max_depth 内找第一个 PREDICT 原子的数值。"""
            if not isinstance(node, _th.Thought) or depth > int(max_depth):
                return None
            # 原子是 (ATOM, "PREDICT", 值)：op 永远是 "ATOM"，名字在 args[0]
            if (node.op == "ATOM" and node.args
                    and str(node.args[0]).upper() == "PREDICT"):
                v = node.args[1] if len(node.args) > 1 else node.args[0]
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    return float(v)
                return None
            for child in (node.args or ()):
                got = _find_predict(child, depth + 1)
                if got is not None:
                    return got
            return None

        pred_p = None
        try:
            v = _find_predict(t)
            if v is not None:
                pred_p = max(0.0, min(1.0, 0.5 + 0.5 * float(v)))
        except Exception:                                  # noqa: BLE001
            pred_p = None
        if pred_p is None:
            out["unknown"].append(str(aid))
            continue
        sim = {"aid": str(aid), "world": str(world), "pred_p": round(pred_p, 4),
               "at": now(), "basis": list(t.basis)[:3],
               "sexpr": _th.to_sexpr(t)[:120]}
        out["sims"].append(sim)
        try:
            arr = json.loads(k.kv_get(SIMS_KEY) or "[]")
        except Exception:                                  # noqa: BLE001
            arr = []
        arr.append(sim)
        try:
            k.kv_set(SIMS_KEY, json.dumps(arr[-64:], ensure_ascii=False))
            k._journal("sim_registered", "kv", None,
                       after={"world": world, "aid": sim["aid"],
                              "pred_p": sim["pred_p"]})
        except Exception:                                  # noqa: BLE001
            pass
    return out


def sim_bonus(k, world: str, aids: list[str], *, cap: float = 0.08) -> dict:
    """因果闸门（M4）：只在**三条同时满足**时给有界偏置；默认关。

    三条：① 闸门开着（`mind.sim.gate=1`，默认 0）；② 推演对过账且比基线好
    （n>=3 且 gain>=0.02）；③ 该动作有预注册的模拟。任缺一条 → 空表（零影响）。
    """
    if str(k.kv_get("mind.sim.gate") or "0") != "1":
        return {}
    try:
        stats = json.loads(k.kv_get(SIM_STATS_KEY) or "{}")
        if int(stats.get("n") or 0) < 3 or float(stats.get("gain") or 0) < 0.02:
            return {}
        sims = {str(s.get("aid")): s for s in
                json.loads(k.kv_get(SIMS_KEY) or "[]")
                if isinstance(s, dict) and str(s.get("world")) == str(world)}
    except Exception:                                      # noqa: BLE001
        return {}
    out: dict = {}
    for aid in aids:
        s = sims.get(str(aid))
        if not s:
            continue
        p = float(s.get("pred_p") or 0.5)
        out[str(aid)] = round(max(-cap, min(cap, cap * (p - 0.5) / 0.5)), 4)
    return out


def sim_gate_decision(before: dict, bonus: dict) -> dict:
    """闸门是否生效：**要求改变 argmax**（而不是"TV≥0.05"）。

    为什么改判据（2026-12-13 实测）：只有 2–3 个候选、偏置又限定 ±0.08 时，
    softmax 的总变差上限约 0.016 —— TV≥0.05 在数学上到不了，写死它等于永远关闸。
    所以运行期判据换成"这一步的选择是否真的被改了"，TV 只作诊断量记录。
    """
    after = {a: float(v) + float(bonus.get(a, 0.0)) for a, v in before.items()}
    if not before:
        return {"apply": False, "tv": 0.0}
    a0 = max(before, key=lambda a: before[a])
    a1 = max(after, key=lambda a: after[a])
    return {"apply": a0 != a1, "tv": tv_distance(before, after),
            "argmax_before": a0, "argmax_after": a1}


def tv_distance(before: dict, after: dict) -> float:
    """两个打分向量归一后的总变差（用于判断"闸门是否真的改变了选择分布"）。"""
    import math as _m

    def _softmax(d: dict) -> dict:
        if not d:
            return {}
        m = max(d.values())
        ex = {k: _m.exp(float(v) - m) for k, v in d.items()}
        z = sum(ex.values()) or 1.0
        return {k: v / z for k, v in ex.items()}

    a, b = _softmax(before), _softmax(after)
    keys = set(a) | set(b)
    return round(0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys), 6)


def settle_sims(k, *, min_n: int = 3) -> dict:
    """推演对账：把已登记的模拟和真实结果比 Brier（预注册之后发生的才算）。"""
    from datetime import datetime
    try:
        arr = json.loads(k.kv_get(SIMS_KEY) or "[]")
    except Exception:                                      # noqa: BLE001
        arr = []
    if not arr:
        return {"n": 0, "brier": None, "baseline": 0.25, "gain": 0.0}
    pairs = []
    for sim in arr:
        try:
            _sw = str(sim.get("world") or "")
            _aid = str(sim.get("aid") or "")
            _at = sim.get("at") or ""
            if _sw == "goal" and _aid.startswith("goal:"):
                rows = k.db.execute(
                    "SELECT reward FROM decision_log WHERE world='goal' AND chosen IN (?, ?) "
                    "AND settled_at IS NOT NULL AND reward IS NOT NULL AND at>=?",
                    (_aid, _aid[5:], _at)).fetchall()
            elif _sw == "life" and _aid.startswith("life:"):
                _bare = _aid[5:]
                rows = k.db.execute(
                    "SELECT reward FROM decision_log WHERE ((world='life' AND chosen IN (?, ?)) OR world=?) "
                    "AND settled_at IS NOT NULL AND reward IS NOT NULL AND at>=?",
                    (_aid, _bare, _bare, _at)).fetchall()
            else:
                rows = k.db.execute(
                    "SELECT reward FROM decision_log WHERE world=? AND chosen=? "
                    "AND settled_at IS NOT NULL AND reward IS NOT NULL AND at>=?",
                    (_sw, _aid, _at)).fetchall()
        except Exception:                                  # noqa: BLE001
            rows = []
        for r in rows:
            pairs.append((float(sim["pred_p"]), 1.0 if float(r["reward"] or 0) > 0 else 0.0))
    if len(pairs) < int(min_n):
        return {"n": len(pairs), "brier": None, "baseline": 0.25, "gain": 0.0}
    brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs)
    base = sum((0.5 - y) ** 2 for _p, y in pairs) / len(pairs)
    out = {"n": len(pairs), "brier": round(brier, 4),
           "baseline": round(base, 4), "gain": round(base - brier, 4)}
    try:
        k.kv_set(SIM_STATS_KEY, json.dumps(out, ensure_ascii=False))
    except Exception:                                      # noqa: BLE001
        pass
    return out


BASIS_PREFIXES = ("cand:", "state:", "intent:", "raw:", "journal_cause:", "episode:",
                   "traj:", "analogy:", "user_correction", "body.state",
                   "mind.last_cands", "shadow:", "decision:")


def repair_priors(k) -> dict:
    """用审计账本修复被抹平的先验：只处理"从没检验过 + 没有 conf0"的假设。

    为什么需要：2026-12-13 凌晨有一个中间版本，`reconcile` 把 Beta 当成
    (hits+1)/(n+2) 回写，n=0 时算出 0.5，于是迁移来的 0.35/0.45 全被抹成
    "掷硬币"。**账本是 append-only 的**，`hypothesis_proposed` 里还留着原值，
    所以能照原样修回来（这正是要留账的理由）。
    """
    out: dict = {"fixed": [], "kept": 0}
    hyps = _load_hyps(k)
    changed = False
    patched: list[Hypothesis] = []
    for h in hyps:
        if h.evidence_n != 0:
            # 检验过的先验已经被证据改写过，不能照创建时的值回填
            patched.append(h)
            out["kept"] += 1
            continue
        try:
            row = k.db.execute(
                "SELECT after FROM journal WHERE op='hypothesis_proposed' "
                "AND row_id=? ORDER BY id ASC LIMIT 1", (h.hid,)).fetchone()
            conf = float(json.loads(row["after"] or "{}").get("conf"))
        except Exception:                                  # noqa: BLE001
            patched.append(h)
            out["kept"] += 1
            continue
        if abs(conf - float(h.conf)) < 1e-9:
            patched.append(h)
            out["kept"] += 1
            continue
        patched.append(Hypothesis(
            hid=h.hid, thought=h.thought, world=h.world, action=h.action,
            expected=h.expected, conf=conf, evidence_n=h.evidence_n, hits=h.hits,
            status=h.status, source=h.source, basis=h.basis, at=h.at, conf0=conf))
        out["fixed"].append({"hid": h.hid, "was": h.conf, "now": conf})
        changed = True
    if changed:
        _save_hyps(k, patched)
    return out


def reconcile(k, *, stream_limit: int = 60, max_miss: int = 5) -> dict:
    """对账校准（M5）：信念库自己跟自己对账，而不是等外部来抓错。

    三件事：
      1. **Beta 自洽**：conf 必须等于 (hits+1)/(n+2)。不等说明有人手改了 conf
         却没走 test_and_update —— 那是"心口不一"，要先抓出来。
      2. **连败必退**：证据 >=5 且一次未中，状态必须是 refuted（不能挂着 proposed）。
      3. **依据可解析**：思绪流里的 basis token 必须落在已知前缀上；
         比例 <1 说明有推演产物无法反查（研究简报：依据不可反查 = 不可对账）。
    """
    out: dict = {"beta_mismatch": [], "refuted_fixed": 0,
                 "basis_tokens": 0, "basis_ok": 0, "basis_ratio": 1.0}
    hyps = _load_hyps(k)
    changed = False
    patched: list[Hypothesis] = []
    for h in hyps:
        c0 = float(h.conf0 if h.conf0 is not None else 0.5)
        beta = round((h.hits + 2.0 * c0) / (h.evidence_n + 2.0), 4)
        if h.evidence_n > 0 and abs(beta - float(h.conf)) > 1e-3:
            out["beta_mismatch"].append({"hid": h.hid, "conf": h.conf, "beta": beta})
            h = Hypothesis(hid=h.hid, thought=h.thought, world=h.world, action=h.action,
                           expected=h.expected, conf=beta, evidence_n=h.evidence_n,
                           hits=h.hits, status=h.status, source=h.source,
                           basis=h.basis, at=h.at, conf0=h.conf0)
            changed = True
        if h.evidence_n >= int(max_miss) and h.hits == 0 and h.status not in ("refuted",):
            h = Hypothesis(hid=h.hid, thought=h.thought, world=h.world, action=h.action,
                           expected=h.expected, conf=h.conf, evidence_n=h.evidence_n,
                           hits=h.hits, status="refuted", source=h.source,
                           basis=h.basis, at=h.at, conf0=h.conf0)
            out["refuted_fixed"] += 1
            changed = True
        patched.append(h)
    if changed:
        _save_hyps(k, patched)
    try:
        toks = [b for t in TH.recent_stream(k, limit=int(stream_limit)) for b in t.basis]
    except Exception:                                      # noqa: BLE001
        toks = []
    out["basis_tokens"] = len(toks)
    out["basis_ok"] = sum(1 for b in toks if str(b).startswith(BASIS_PREFIXES))
    if toks:
        out["basis_ratio"] = round(out["basis_ok"] / len(toks), 4)
    return out


def expire_stale(k, *, max_age_h: float = 24.0) -> dict:
    """过期的假设标 stale（不再参与干预选型，也不假装它有结论）。"""
    from datetime import datetime, timezone
    t_now = datetime.now(timezone.utc)
    hyps = _load_hyps(k)
    changed = 0
    out = []
    for h in hyps:
        if h.status in ("confirmed", "refuted", "stale"):
            out.append(h)
            continue
        try:
            age_h = (t_now - datetime.fromisoformat(h.at)).total_seconds() / 3600.0
        except Exception:                                  # noqa: BLE001
            age_h = 0.0
        if age_h > float(max_age_h):
            out.append(Hypothesis(
                hid=h.hid, thought=h.thought, world=h.world, action=h.action,
                expected=h.expected, conf=h.conf, evidence_n=h.evidence_n,
                hits=h.hits, status="stale", source=h.source, basis=h.basis,
                at=h.at, conf0=h.conf0))
            changed += 1
        else:
            out.append(h)
    if changed:
        _save_hyps(k, out)
    return {"stale": changed, "total": len(out)}


# ── 5. D4' 复合器官提案校验器（脑零 LLM、器官只提案、不落 raw）────────────
def verify_organ_proposal(
    k,
    proposal: TH.Thought,
    *,
    provenance_tier: str = "organ",
    world: str = "",
    action: str = "",
) -> dict:
    """D4' 复合架构校验闸门。

    三条铁律：
      1. 外部/器官提案永远不能直接写 `raw`（必须经脑检验，本函数只做审计与降级）；
      2. 若 `proposal` 带有明确反证（在 `judge` 里已有 `disagree` 的同 `basis`）→ 拒绝；
      3. 未经模拟器证实的外部提案最高只能以 `conf <= 0.35` 的 `Hypothesis` 登记，
         交由脑后续通过实验或检索验证。
    """
    if not isinstance(proposal, TH.Thought):
        return {"accepted": False, "verdict": "invalid_type", "raw_written": False}

    # 检查是否存在已有反证
    for b in proposal.basis:
        try:
            row = k.db.execute(
                "SELECT stance FROM judge WHERE raw_id=? AND valid_until IS NULL "
                "ORDER BY id DESC LIMIT 1", (b,)).fetchone()
            if row and row["stance"] == "disagree":
                return {
                    "accepted": False, "verdict": "contradicted_by_judge",
                    "basis": b, "raw_written": False,
                }
        except Exception:                                  # noqa: BLE001
            pass

    capped_conf = min(ORGAN_MAX_CONF, max(0.05, float(proposal.conf)))
    exp_val = (
        proposal.args[1].args[0]
        if len(proposal.args) >= 2 and isinstance(proposal.args[1], TH.Thought) and proposal.args[1].args
        else (proposal.args[-1] if proposal.args else None)
    )
    hid = "H_" + hashlib.sha1(
        f"organ|{provenance_tier}|{TH.to_sexpr(proposal)}".encode("utf-8")
    ).hexdigest()[:10]
    hyp = Hypothesis(
        hid=hid,
        thought=TH.Thought(
            op=proposal.op, args=proposal.args, marks=proposal.marks,
            basis=proposal.basis + (f"tier:{provenance_tier}",),
            conf=capped_conf, at=now(),
        ),
        world=str(world), action=str(action), expected=exp_val,
        conf=capped_conf, status="proposed", source="organ_proposal",
        basis=proposal.basis + (f"tier:{provenance_tier}",), at=now(),
    )
    register_hypothesis(k, hyp)
    return {
        "accepted": True,
        "verdict": "downgraded_to_hypothesis",
        "hid": hyp.hid,
        "conf": capped_conf,
        "raw_written": False,
    }


def night_consolidate(k) -> dict:
    """夜班推理巩固：在最近 Thought 流上做 Stitch 压缩，并把高置信因果边转成假设。"""
    stream = TH.recent_stream(k, limit=24)
    pairs = [("stream", t) for t in stream]
    macros = stitch_compress(pairs, min_support=2)
    if macros:
        try:
            k.kv_set(MACROS_KEY, json.dumps([m.to_dict() for m in macros], ensure_ascii=False))
        except Exception:                                  # noqa: BLE001
            pass
    hyps = propose_from_cause_journal(k, limit=3)
    return {"macros": len(macros), "hypotheses_proposed": len(hyps)}
