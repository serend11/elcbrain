"""统一内部思维语言（Phase C2 · Mentalese / Language of Thought，2026-12-12）。

把仓内原本割裂的两层雏形合二为一：
  - `scene_frame.py`（机器母语层：空间表征 + 躯体标记 marks + basis）
  - `proposition.py`（强类型命题本体：Entity / Predicate / Role / Unit / Literal / Prop）

核心原则（沿用 scene_frame 铁律）：**思考不编译，出口才编译。**
内部思考全部在嵌套的 `Thought`（强类型 S-表达式树）上进行组合、替换、
求值、压缩与反事实推演；无需像人类自然语言，只有走到出口时才经
`compile_to_text()` 编译成可读中文，并全程保留可反查 `basis`。

文献：
  - Fodor (1975) / Fodor & Pylyshyn (1988)：系统性与组合性需要复合表征（Mentalese）
  - Levelt (1989)：概念器（preverbal message）与形式器分离
  - Kosslyn：非语言结构化表征 + Damasio 躯体标记（marks）

约束：零 LLM、零新表（流式缓存走 kv `thought.stream` + journal 审计）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .util import now

STREAM_KEY = "thought.stream"
MAX_STREAM = 24

VALID_OPS = (
    "ATOM", "PROP", "AND", "OR", "NOT", "IF", "CMP",
    "CAUSE", "SEQ", "PREDICT", "QUESTION", "GOAL", "HYPOTHESIS", "MACRO",
)


@dataclass(frozen=True)
class Thought:
    """一条可嵌套组合的内部思维表达式。"""
    op: str
    args: tuple[Any, ...] = ()
    marks: tuple[tuple[str, float], ...] = ()
    basis: tuple[str, ...] = ()
    conf: float = 0.5
    at: str = ""

    def marks_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.marks}

    def to_dict(self) -> dict:
        def _enc(x: Any) -> Any:
            if isinstance(x, Thought):
                return {"__thought__": True, **x.to_dict()}
            if isinstance(x, tuple):
                return [_enc(i) for i in x]
            if isinstance(x, dict):
                return {str(k): _enc(v) for k, v in x.items()}
            return x

        return {
            "op": self.op,
            "args": [_enc(a) for a in self.args],
            "marks": self.marks_dict(),
            "basis": list(self.basis),
            "conf": round(float(self.conf), 4),
            "at": self.at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Thought":
        def _dec(x: Any) -> Any:
            if isinstance(x, dict) and x.get("__thought__"):
                return cls.from_dict(x)
            if isinstance(x, list):
                return tuple(_dec(i) for i in x)
            if isinstance(x, dict):
                return {str(k): _dec(v) for k, v in x.items()}
            return x

        mk = d.get("marks") or {}
        if isinstance(mk, dict):
            mk_t = tuple(sorted((str(k), round(float(v), 4)) for k, v in mk.items()))
        else:
            mk_t = ()
        return cls(
            op=str(d.get("op") or "ATOM"),
            args=tuple(_dec(a) for a in (d.get("args") or ())),
            marks=mk_t,
            basis=tuple(str(b) for b in (d.get("basis") or ())),
            conf=float(d.get("conf", 0.5)),
            at=str(d.get("at") or ""),
        )


def _norm_marks(marks: dict[str, float] | tuple | None) -> tuple[tuple[str, float], ...]:
    if not marks:
        return ()
    if isinstance(marks, dict):
        return tuple(sorted((str(k), round(float(v), 4)) for k, v in marks.items()))
    return tuple(marks)


def atom(name: str, value: Any = None, *, basis: tuple[str, ...] = (),
         conf: float = 0.8, marks: dict | None = None) -> Thought:
    """构造原子思绪。"""
    args = (str(name),) if value is None else (str(name), value)
    return Thought(op="ATOM", args=args, marks=_norm_marks(marks),
                   basis=tuple(basis), conf=float(conf), at=now())


def compose(op: str, *children: Any, marks: dict[str, float] | None = None,
            basis: tuple[str, ...] = (), conf: float | None = None) -> Thought:
    """把若干子思绪或字面量组合成新的复合思绪（自动聚合 basis 与置信度）。"""
    op_u = str(op or "AND").upper()
    merged_basis: list[str] = list(basis)
    child_confs: list[float] = []
    merged_marks: dict[str, float] = {}
    for ch in children:
        if isinstance(ch, Thought):
            for b in ch.basis:
                if b and b not in merged_basis:
                    merged_basis.append(b)
            child_confs.append(float(ch.conf))
            for mk_k, mk_v in ch.marks:
                merged_marks.setdefault(mk_k, mk_v)
    if marks:
        merged_marks.update({str(k): float(v) for k, v in marks.items()})
    eff_conf = (float(conf) if conf is not None
                else (min(child_confs) if child_confs else 0.5))
    return Thought(
        op=op_u,
        args=tuple(children),
        marks=_norm_marks(merged_marks),
        basis=tuple(merged_basis[:16]),
        conf=round(max(0.0, min(1.0, eff_conf)), 4),
        at=now(),
    )


def substitute(t: Thought, mapping: dict[str, Any]) -> Thought:
    """结构角色替换（Fodor 系统性：aRb → bRa，零自然语言编译）。"""
    def _sub(x: Any) -> Any:
        if isinstance(x, Thought):
            return substitute(x, mapping)
        if isinstance(x, str) and x in mapping:
            return mapping[x]
        if isinstance(x, dict):
            return {k: _sub(v) for k, v in x.items()}
        if isinstance(x, tuple):
            return tuple(_sub(i) for i in x)
        return x

    return Thought(
        op=t.op,
        args=tuple(_sub(a) for a in t.args),
        marks=t.marks,
        basis=t.basis,
        conf=t.conf,
        at=t.at,
    )


def eval_thought(t: Any, env: dict[str, Any] | None = None) -> Any:
    """纯函数组合求值器：在内部语言上直接执行逻辑/比较/条件推演。"""
    env = env or {}
    if not isinstance(t, Thought):
        if isinstance(t, str) and t in env:
            return env[t]
        return t

    op = t.op
    if op == "ATOM":
        if len(t.args) == 1:
            key = t.args[0]
            return env.get(key, key)
        if len(t.args) >= 2:
            key = t.args[0]
            return env.get(key, t.args[1])
        return None
    if op == "NOT":
        return not bool(eval_thought(t.args[0], env)) if t.args else True
    if op == "AND":
        return all(bool(eval_thought(a, env)) for a in t.args)
    if op == "OR":
        return any(bool(eval_thought(a, env)) for a in t.args)
    if op == "CMP" and len(t.args) >= 3:
        sym = str(t.args[0])
        lhs = eval_thought(t.args[1], env)
        rhs = eval_thought(t.args[2], env)
        try:
            lv, rv = float(lhs), float(rhs)
        except (TypeError, ValueError):
            lv, rv = str(lhs), str(rhs)
        if sym == ">":
            return lv > rv
        if sym == "<":
            return lv < rv
        if sym == ">=":
            return lv >= rv
        if sym == "<=":
            return lv <= rv
        if sym in ("=", "=="):
            return lv == rv
        if sym in ("!=", "<>"):
            return lv != rv
        return False
    if op == "IF" and len(t.args) >= 2:
        cond = bool(eval_thought(t.args[0], env))
        if cond:
            return eval_thought(t.args[1], env)
        return eval_thought(t.args[2], env) if len(t.args) >= 3 else None
    if op in ("CAUSE", "PREDICT", "HYPOTHESIS"):
        if len(t.args) >= 2:
            cond = bool(eval_thought(t.args[0], env))
            return eval_thought(t.args[1], env) if cond else None
        return eval_thought(t.args[0], env) if t.args else None
    return tuple(eval_thought(a, env) for a in t.args)


def to_sexpr(t: Any) -> str:
    """序列化为紧凑的内部机器语言（S-表达式，非人类自然语言）。"""
    if isinstance(t, Thought):
        inner = " ".join(to_sexpr(a) for a in t.args)
        return f"({t.op} {inner})" if inner else f"({t.op})"
    if isinstance(t, dict):
        pairs = " ".join(f":{k} {to_sexpr(v)}" for k, v in sorted(t.items()))
        return "{" + pairs + "}"
    if isinstance(t, float):
        return f"{t:.3g}"
    if isinstance(t, str):
        return f'"{t}"' if (" " in t or not t) else t
    return str(t)


def compile_to_text(t: Thought) -> str:
    """出口编译器（Levelt 形式器最小入口）：仅在对外说话时把 Thought 编译成中文。"""
    op = t.op
    if op == "GOAL" and t.args:
        target = t.args[0]
        drive = t.args[1] if len(t.args) > 1 else ""
        return f"目标：{target}（动因：{drive}）" if drive else f"目标：{target}"
    if op == "QUESTION" and t.args:
        kind = t.args[0]
        subj = t.args[1] if len(t.args) > 1 else ""
        return f"待弄清[{kind}]：{subj}"
    if op == "HYPOTHESIS" and len(t.args) >= 2:
        return f"假设：若 {to_sexpr(t.args[0])} 则 {to_sexpr(t.args[1])}（把握 {t.conf:.2f}）"
    if op == "CAUSE" and len(t.args) >= 2:
        return f"因果：{to_sexpr(t.args[0])} → {to_sexpr(t.args[1])}（把握 {t.conf:.2f}）"
    return to_sexpr(t)


def from_scene_frame(frame: dict | None) -> Thought | None:
    """桥接 scene_frame 机器母语帧 → 统一 Thought 树。"""
    if not isinstance(frame, dict):
        return None
    marks = {}
    raw_m = frame.get("marks") or {}
    for k_m in ("fatigue", "alertness", "valence", "arousal"):
        if k_m in raw_m and raw_m[k_m] is not None:
            try:
                marks[k_m] = float(raw_m[k_m])
            except (TypeError, ValueError):
                pass
    ents = [atom("entity", str(e)) for e in (frame.get("entities") or [])[:6]]
    rels = [atom("rel", str(r)) for r in (frame.get("relations") or [])[:4]]
    basis = tuple(str(b) for b in (frame.get("basis") or ())[:8])
    return compose("SEQ", *(ents + rels), marks=marks, basis=basis, conf=0.7)


def from_proposition(prop) -> Thought:
    """桥接 proposition.Prop → 统一 Thought 树。"""
    v = prop.view() if hasattr(prop, "view") else dict(prop)
    pred = str(v.get("predicate") or "fact")
    ent = str(v.get("entity") or "")
    val = v.get("value")
    unit = str(v.get("unit") or "")
    basis = tuple(str(b) for b in (v.get("evidence") or ()))
    conf = float(v.get("confidence") or 0.5)
    return Thought(
        op="PROP",
        args=(pred, ent, val, unit),
        basis=basis,
        conf=round(conf, 4),
        at=str(v.get("at") or now()),
    )


def from_question(q) -> Thought:
    """桥接 curiosity.Question → 统一 Thought 树。"""
    return Thought(
        op="QUESTION",
        args=(str(q.kind), str(q.subject), dict(q.slots)),
        basis=tuple(q.basis),
        conf=round(max(0.1, min(0.95, 0.5 + float(q.lp))), 4),
        at=str(q.at or now()),
    )


def push_stream(k, t: Thought) -> list[dict]:
    """把一条内部思绪压入流式工作台（kv `thought.stream`），留痕可审计。"""
    try:
        arr = json.loads(k.kv_get(STREAM_KEY) or "[]")
        if not isinstance(arr, list):
            arr = []
    except Exception:                                      # noqa: BLE001
        arr = []
    rec = t.to_dict()
    rec["sexpr"] = to_sexpr(t)
    arr.append(rec)
    arr = arr[-MAX_STREAM:]
    try:
        k.kv_set(STREAM_KEY, json.dumps(arr, ensure_ascii=False))
    except Exception:                                      # noqa: BLE001
        pass
    return arr


def recent_stream(k, limit: int = 8) -> list[Thought]:
    try:
        arr = json.loads(k.kv_get(STREAM_KEY) or "[]")
        if not isinstance(arr, list):
            return []
        return [Thought.from_dict(x) for x in arr[-max(1, int(limit)):]
                if isinstance(x, dict)]
    except Exception:                                      # noqa: BLE001
        return []


CAND_KEY = "mind.last_cands"


def publish_cands(k, world: str, cands: list[dict], *, limit: int = 3) -> list[dict]:
    """统一写 `mind.last_cands`：过滤非法项、按 aid 去重留高分、按分降序取 top-k。

    空列表不覆盖已有有效候选；缺失 predicted 严禁编造 0.5（保持 None）。
    """
    best_by_aid: dict[str, dict] = {}
    for c in (cands or ()):
        if not isinstance(c, dict):
            continue
        aid = str(c.get("aid") or "").strip()
        if not aid:
            continue
        try:
            score = round(float(c.get("score") if c.get("score") is not None else 0.0), 4)
        except (TypeError, ValueError):
            score = 0.0
        p = c.get("predicted")
        pred = (round(float(p), 4)
                if isinstance(p, (int, float)) and not isinstance(p, bool)
                else None)
        item = {
            "aid": aid,
            "score": score,
            "source": str(c.get("source") or ""),
            "world": str(c.get("world") or world or ""),
            "predicted": pred,
        }
        prev = best_by_aid.get(aid)
        if prev is None or item["score"] > prev["score"]:
            best_by_aid[aid] = item
    if not best_by_aid:
        return []
    out = sorted(best_by_aid.values(), key=lambda x: (-x["score"], x["aid"]))[:max(1, int(limit))]
    try:
        k.kv_set(CAND_KEY, json.dumps(out, ensure_ascii=False))
    except Exception:                                      # noqa: BLE001
        pass
    return out


def _last_cands(k) -> list[dict]:
    """取本拍候选（mind_loop.decide 写的）。没有就空表——**不编造候选**。"""
    try:
        arr = json.loads(k.kv_get(CAND_KEY) or "[]")
        return [c for c in arr if isinstance(c, dict) and c.get("aid")][:3]
    except Exception:                                      # noqa: BLE001
        return []


def _cand_thought(c: dict, sig: str) -> Thought | None:
    """候选条件化思绪（M1）：每条都绑定具体 aid，且**不编置信度**。

    没有读数就不写 PREDICT——写 `conf=0.5` 等于说"我不知道但看起来一样"，那正是
    固定模板伪推演的症状（形状熵=0、MDL 压出来是空壳）。
    """
    aid = str(c.get("aid") or "")
    if not aid:
        return None
    basis = (f"cand:{aid}", "mind.last_cands",
             f"state:{(sig or '')[:12]}")
    pred = c.get("predicted")
    if isinstance(pred, bool) or not isinstance(pred, (int, float)):
        # 只有"考虑过这个动作"这一件事实可言
        return atom("CONSIDER", aid, basis=basis, conf=0.5)
    p = max(-1.0, min(1.0, float(pred)))
    return compose(
        "IF",
        atom("ACT", aid, basis=basis),
        atom("PREDICT", round(p, 3), basis=basis),
        basis=basis, conf=round(0.5 + 0.5 * abs(p), 3),
    )


def tree_depth(t: Thought | None, _d: int = 1) -> int:
    """结构深度（只数 Thought 子节点）。"""
    if not isinstance(t, Thought):
        return 0
    kids = [a for a in (t.args or ()) if isinstance(a, Thought)]
    return _d if not kids else max(tree_depth(a, _d + 1) for a in kids)


def recall(k, needle: str, *, limit: int = 8, max_depth: int = 3) -> list[Thought]:
    """前提读回（M2）：按 needle 在思绪流里找相关的 Thought。

    三条纪律：
      · 检索不到就返回空表 —— 调用方必须把它当 **UNKNOWN**，不许编；
      · 只返回**有依据**的思绪（basis 非空），没有出处的记忆不可用作前提；
      · 链深 ≤ `max_depth` —— 前提本身必须是"已消化"的，不能是层层套娃。
    """
    nd = str(needle or "").strip()
    if not nd:
        return []
    out: list[Thought] = []
    try:
        arr = json.loads(k.kv_get(STREAM_KEY) or "[]")
    except Exception:                                      # noqa: BLE001
        return []
    for x in reversed(arr if isinstance(arr, list) else []):
        if not isinstance(x, dict):
            continue
        try:
            t = Thought.from_dict(x)
        except Exception:                                  # noqa: BLE001
            continue
        if not t.basis or nd not in to_sexpr(t):
            continue
        if tree_depth(t) > int(max_depth):
            continue
        out.append(t)
        if len(out) >= max(1, int(limit)):
            break
    return out


def recall_probe(k, needles: list[str]) -> dict:
    """探针召回：给一批关键词，报命中率（用于体检，不进决策）。"""
    hits = sum(1 for n in needles if recall(k, n, limit=1))
    return {"probes": len(needles), "hits": hits,
            "rate": round(hits / max(1, len(needles)), 3)}


def think_step(k, *, max_cands: int = 2) -> dict:
    """一次无自然语言编译的内部组合思考（供 idle.think / resident 调用）。

    自动汇合当前 scene_frame、最优先结构化问题 Question、与最近一条因果边，
    在内部组合成复合 Thought 压入 `thought.stream`。

    M1（2026-12-13）：额外生成**候选条件化**思绪——每条绑定一个具体 aid，
    这样流里才有"如果做 A 会怎样"这种可被替换、可被对账的东西；
    没有读数就不写 PREDICT（禁编造 conf=0.5）。
    """
    parts: list[Thought] = []
    n_cand = 0
    try:
        sig = str(k.kv_get("world.sig") or k.kv_get("world.id") or "")
        for c in _last_cands(k)[:max(0, int(max_cands))]:
            t_c = _cand_thought(c, sig)
            if t_c is not None:
                parts.append(t_c)
                n_cand += 1
    except Exception:                                      # noqa: BLE001
        n_cand = 0
    try:
        from . import scene_frame as _sf
        sf = _sf.build(k)
        tf = from_scene_frame(sf)
        if tf is not None and tf.args:
            parts.append(tf)
    except Exception:                                      # noqa: BLE001
        pass
    try:
        from . import curiosity as _cur
        q = _cur.top_question(k)
        if q is not None:
            parts.append(from_question(q))
    except Exception:                                      # noqa: BLE001
        pass
    if not parts:
        return {"produced": False, "sexpr": ""}
    t = parts[0] if len(parts) == 1 else compose("AND", *parts)
    push_stream(k, t)
    try:
        k._journal("thought_step", "kv", t.op,
                   after={"sexpr": to_sexpr(t)[:140], "n_parts": len(parts),
                          "conf": t.conf})
    except Exception:                                      # noqa: BLE001
        pass
    return {"produced": True, "op": t.op, "sexpr": to_sexpr(t), "conf": t.conf,
            "n_cand": n_cand}
