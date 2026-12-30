"""语言系统（D 包，2026-11-27）—— 不调用任何大模型，让他的话是「编」出来的。

方案：docs/审查-架构演进与阶段一二深审-2026-11-27.md §4.4（L0 + L1）。

五条设计原则（§4.4.1）在这里怎么落地：
  1. 意义先于措辞 —— 先把一条记忆拆成「命题」（谁/做了什么/对象/数量/时间），
     措辞在出口才编译。
  2. 形式可以新，内容不可以新 —— 骨架与连接可以是没见过的组合，但每个内容
     片段都必须能在依据原文里找到（`monitor` 的第 1、5 条不变式）。
  3. 天生的只有过程，没有词表 —— 骨架不是手写的，是从他自己的记忆里按
     「同一位置反复出现的字」归纳出来的；功能字也由语料文档频率决定，
     `lexicon.STOP_CHARS` 只作种子（已有资产，不新增 DNA）。
  4. 沉默是默认 —— 本模块不做主动开口；它只负责「把已定要说的事换个说法」。
     换不出来就退回逐字引用，绝不自由生成。
  5. 听懂自己说的话 —— 生成后重新解析一遍（往返一致），不一致就弃用。

为什么不做小模型自由生成：它决定内容，会破坏诚实门（§4.4.6 对比表）。
n-gram 只做**流畅度打分**，从不生成。

存储：复用 `schema_node`（零新表），`scope_key='cxn:<骨架>'`，
slots 里放形式/槽位/填充分布/情绪画像/支持度。

开关：`lang.reword`（默认 0）。关着时 `reword()` 原样返回，输出逐字节同旧。
"""
from __future__ import annotations

import json
import re
from collections import Counter

from .util import now, sha16, tokenize
from . import lexicon

# （lang.reword 总开关已转正（2026-11-29 清点）：换说法无条件。）
MINE_KEY = "lang.cxn_mined_at"  # 上次挖掘时间
FUNC_KEY = "lang.func_df"       # 功能字文档频率（可重算，放 kv）
MAX_CXN = 240                   # 构式库上限（高频优先，库不用大）
MIN_SUPPORT = 2                 # 骨架至少被几处独立使用才算「见过的形式」
MIN_SLOTS = 2                   # 至少两个槽才叫构式（一个槽是模板）
MAX_CLAUSE = 40                 # 小句长度上限（太长不是构式，是一段话）
PPL_FACTOR = 1.8                # 生成句困惑度 ≤ 原句 × 1.8（与 frames_lang 同）
MAX_TRIES = 3                   # 最多试几个骨架，然后放弃（诚实兜底）
SLOT_MATCH_MIN = 0.45           # 槽的类型相似度门槛（与 concept.SIM_IN 一致）

# 推断必须带的情态标记（§4.4.6：推断永不裸陈述）。
# 这不是词表 DNA——它是**认识状态的表层编码**，五条不变式第 2 条要求它有。
MODALS = ("我猜", "说不定", "也许", "大概", "可能", "要是", "应该是")

# 回复里的固定前缀（模板痕迹），换说法时要剥掉——它们不是内容。
_LEAD_RE = re.compile(r"^(我记得|我记着|记过|有记录说|记录里是)[:：，,]?\s*")
_SENT_RE = re.compile(r"[^，。！？；\n]+[，。！？；]?")


def on(k) -> bool:
    """换说法（2026-11-29 转正：lang.reword 已删）。"""
    return True


# ── 功能字：从语料归纳，不写词表 ────────────────────────────
def func_chars(k, *, refresh: bool = False) -> set[str]:
    """功能字集合。**两条来源分开记，不混为一谈**（2026-11-27，用户质询后改）。

    ① `dist`：纯分布判据——文档频率高 **且** 后继字多样 **且** 与最常见
       后继的结合力低。这是从他自己的语料里归纳的，不写任何字。
    ② `seed`：项目**既有**的 36 字虚词表（`lexicon.STOP_CHARS`，来自
       embed.stop_chars）。这是既有资产，我**没有往里面加过一个字**；
       它在这里只是冷启动的兜底。

    为什么要兜底：在他的 685 条语料上实测，纯分布判据判不出「的」
    （结合力 0.43）和「了」（0.69），只能判出 8 个字（不/个/么/你/在/天/
    是/有）。语料不够，这是方案 §4.4.13 写的冷启动风险，不是可以靠
    调参绕过去的。

    来源与比例写进 kv（`lang.func_src`）与 journal，**可审计**：
    等喂够了人话，`dist` 会自己长起来，`seed` 的占比会掉下去。
    """
    if not refresh:
        raw = k.kv_get(FUNC_KEY)
        if raw:
            try:
                return set(json.loads(raw))
            except (ValueError, TypeError):
                pass
    rows = k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL LIMIT 800").fetchall()
    n = len(rows) or 1
    df: Counter = Counter()
    occ: Counter = Counter()
    nxt: dict[str, set] = {}
    big: Counter = Counter()
    for r in rows:
        b = r["body"] or ""
        for ch in set(b):
            if "\u4e00" <= ch <= "\u9fff":
                df[ch] += 1
        for i, ch in enumerate(b[:-1]):
            if "\u4e00" <= ch <= "\u9fff":
                occ[ch] += 1
                nxt.setdefault(ch, set()).add(b[i + 1])
                big[b[i:i + 2]] += 1
    th_df = max(3, int(n * 0.05))
    dist: set[str] = set()
    for ch, c in df.items():
        if c < th_df:
            continue
        d = len(nxt.get(ch, ()))
        o = occ.get(ch, 0)
        if d < 6 or not o:
            continue
        top = max((big.get(ch + x, 0) for x in nxt.get(ch, ())), default=0)
        if top / o < 0.25:          # 接什么都行 → 虚字；只接固定搭配 → 词的一部分
            dist.add(ch)
    seed = set(lexicon.STOP_CHARS) - dist
    got = dist | set(lexicon.STOP_CHARS)
    try:
        k.kv_set(FUNC_KEY, json.dumps(sorted(got), ensure_ascii=False))
        k.kv_set("lang.func_src", json.dumps(
            {"dist": len(dist), "seed": len(seed), "n": n,
             "dist_chars": "".join(sorted(dist))[:40]}, ensure_ascii=False))
        k._journal("lang_func", "kv", None,
                   after={"dist": len(dist), "seed": len(seed),
                          "corpus": n})
    except Exception:
        pass
    return got


# ── 骨架：句子 → (骨架, 内容片段) ──────────────────────────
def skeleton(text: str, func: set[str]) -> tuple[str, list[str]]:
    """把句子拆成「骨架 + 内容片段」。

    连续的非功能字片段 = 一个内容槽；功能字原样留在骨架里。
    例：「我给车买了一个灯」→ 骨架「{0}」+ 片段「我给车买了一个灯」？
    不——「我」「了」「一」「个」是功能字，所以骨架是
    「{0}了{1}」还是别的，完全取决于语料里这些字的文档频率。
    这正是要的：骨架是**他的语料**长出来的，不是我写的。
    """
    out: list[str] = []
    fills: list[str] = []
    buf = ""
    t = text or ""
    for idx, ch in enumerate(t):
        nxt_ch = t[idx + 1] if idx + 1 < len(t) else ""
        # 数字与拉丁字母是**内容**，不是功能字：它们必须成为槽，
        # 否则「128 元的灯」和「200 元的雨刷」会是两个骨架，永远合不起来。
        if ch.isdigit() or ("a" <= ch.lower() <= "z"):
            buf += ch
            continue
        # 正负号与小数点属于数字（"-10x" 是一个整体；丢了负号意思就反了）
        if ch in "-+." and nxt_ch.isdigit():
            buf += ch
            continue
        if ch in ".%" and buf and buf[-1].isdigit():
            buf += ch          # 小数/百分号不断开（"1.75" "50%" 是一个数量）
            continue
        if ch == " " and buf and buf[-1].isdigit():
            continue                      # 数字后面的空格不切断（"128 元"）
        is_func = ch in func or not ("\u4e00" <= ch <= "\u9fff")
        if is_func:
            if buf:
                out.append("{%d}" % len(fills))
                fills.append(buf)
                buf = ""
            out.append(ch)
        else:
            buf += ch
    if buf:
        out.append("{%d}" % len(fills))
        fills.append(buf)
    return "".join(out), fills


def _clauses(body: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.findall(body or "")
            if 3 <= len(s.strip()) <= MAX_CLAUSE]


# ── 构式库（schema_node，零新表）────────────────────────────
def _save_cxn(k, form: str, fills_list: list[list[str]],
              members: list[str], uses: int | None = None) -> str | None:
    """构式入库：scope_key='cxn:<骨架>'。

    support 用**使用次数**（同一段话里出现两次也是两次用法），
    members 仍记 raw id——两者一个是频次、一个是证据，别混。
    """
    scope = f"cxn:{form}"
    sid = sha16(scope)
    arity = form.count("{")
    # 每个槽的填充分布（只留前 12 个，防爆）
    slots = []
    for i in range(arity):
        pool = [f[i] for f in fills_list if len(f) > i]
        slots.append({"i": i, "n": len(pool), "ex": pool[:12]})
    doc = {"form": form, "arity": arity, "slots": slots,
           "kind": "cxn", "affect": _affect_of(k, members)}
    support = int(uses if uses is not None else len(fills_list))
    conf = min(0.95, 0.4 + 0.12 * support)
    t = now()
    try:
        row = k.db.execute("SELECT id FROM schema_node WHERE id=?", (sid,)).fetchone()
        payload = (json.dumps(doc, ensure_ascii=False),
                   json.dumps(members[:40], ensure_ascii=False), support, conf, t, sid)
        if row:
            k.db.execute(
                "UPDATE schema_node SET slots=?, members=?, support=?, confidence=?, "
                "updated_at=? WHERE id=?", payload)
        else:
            k.db.execute(
                "INSERT INTO schema_node(id,scope_key,slots,members,support,counter,"
                "confidence,created_at,updated_at) VALUES(?,?,?,?,?,0,?,?,?)",
                (sid, scope, payload[0], payload[1], support, conf, t, t))
        return sid
    except Exception:
        return None


def _affect_of(k, members: list[str]) -> dict:
    """构式的情绪画像：这些句子被写下时的平均效价/唤醒（他学到的语感）。"""
    if not members:
        return {"v": 0.0, "a": 0.0}
    try:
        q = ",".join("?" * min(len(members), 40))
        # valence 在独立表 `engram_state`（raw 表从来没有 engram_state 列）——
        # 旧 SQL `SELECT arousal, engram_state FROM raw` 必然抛 OperationalError，
        # 被下面的 except 吞掉 → 情绪画像恒为空 → 情绪选材排序恒无效
        # （2026-12-06 查出）。
        ids = tuple(members[:40])
        rows = k.db.execute(
            f"SELECT arousal FROM raw WHERE id IN ({q})", ids).fetchall()
        vrows = k.db.execute(
            f"SELECT valence FROM engram_state WHERE raw_id IN ({q})",
            ids).fetchall()
        vs = [float(r["valence"]) for r in vrows
              if r["valence"] is not None]
        as_ = [float(r["arousal"]) for r in rows
               if r["arousal"] is not None]
        return {"v": round(sum(vs) / len(vs), 3) if vs else 0.0,
                "a": round(sum(as_) / len(as_), 3) if as_ else 0.0}
    except Exception:
        return {"v": 0.0, "a": 0.0}


def mine(k, *, limit: int = 800, min_support: int = MIN_SUPPORT) -> dict:
    """从自己的记忆里挖构式（骨架）。幂等：同一骨架只更新支持度。"""
    func = func_chars(k, refresh=True)
    rows = k.db.execute(
        "SELECT id, body FROM raw WHERE deleted_at IS NULL "
        "ORDER BY captured_at DESC LIMIT ?", (limit,)).fetchall()
    groups: dict[str, dict] = {}
    for r in rows:
        for cl in _clauses(r["body"] or ""):
            form, fills = skeleton(cl, func)
            if form.count("{") < MIN_SLOTS:
                continue
            g = groups.setdefault(form, {"fills": [], "members": []})
            if len(g["fills"]) < 40:
                g["fills"].append(fills)
            if r["id"] not in g["members"]:
                g["members"].append(r["id"])
    kept = {f: v for f, v in groups.items() if len(v["fills"]) >= min_support}
    ordered = sorted(kept.items(), key=lambda kv: (-len(kv[1]["members"]), kv[0]))
    stored = 0
    for form, v in ordered[:MAX_CXN]:
        if _save_cxn(k, form, v["fills"], v["members"], uses=len(v["fills"])):
            stored += 1
    k.kv_set(MINE_KEY, now())
    k._journal("lang_mine", "schema_node", None,
               after={"cxn": stored, "pool": len(kept), "clauses": len(groups)})
    return {"cxn": stored, "pool": len(kept), "forms": len(groups)}


def cxns(k, *, limit: int = MAX_CXN, semi: bool = False) -> list[dict]:
    """构式列表。semi=False（默认）只给具体构式——换说法路径逐位同旧；
    semi=True 额外含半图式（A3 晋升产物，{人} 层）。"""
    out = []
    for r in k.db.execute(
            "SELECT id, scope_key, slots, members, support, counter, confidence "
            "FROM schema_node WHERE scope_key LIKE 'cxn:%' "
            "ORDER BY support DESC LIMIT ?", (limit,)):
        try:
            doc = json.loads(r["slots"] or "{}")
            members = json.loads(r["members"] or "[]")
        except (ValueError, TypeError):
            continue
        kind = str(doc.get("kind") or "cxn")
        if kind == "cxn_semi" and not semi:
            continue
        out.append({"id": r["id"], "form": doc.get("form"),
                    "arity": doc.get("arity") or 0,
                    "slots": doc.get("slots") or [],
                    "affect": doc.get("affect") or {},
                    "support": int(r["support"] or 0),
                    "counter": int(r["counter"] or 0),
                    "confidence": float(r["confidence"] or 0),
                    "kind": kind,
                    "mode": doc.get("mode"),
                    "promoted_from": doc.get("promoted_from") or [],
                    "members": members})
    return out


# ── 抽象阶梯晋升（A3，2026-11-28）─────────────────────────
# 依据：Gentner 1983 结构映射——抽象是"保留关系、替换实体"；
# Tomasello 2003 用法建构——具体构式够多后，共同的骨架自己浮出来。
# 这里做**可检验的最小一步**：代词位（我/你/他/我们…）泛化成 {人} 变量，
# ≥3 个具体构式共享同一骨架才合并；support 取和；子项标 promoted_to。
PROMOTE_MIN = 3            # 至少几个具体构式共享骨架
_PRONOUNS = ("我们", "你们", "他们", "她们", "我", "你", "他", "她", "它")


def promote_on(k) -> bool:
    """构式晋升（2026-11-29 转正：lang.promote 已删，无条件生效）。"""
    return True


def _norm_form(form: str) -> str:
    """把代词位换成 {人} 变量（保留其余固定字与既有槽）。"""
    out = form or ""
    for p in _PRONOUNS:
        out = out.replace(p, "{人}")
    return out


def _cxn_tokens(form: str) -> list[str]:
    """形态 → token 序列：占位符 `{0}` 算一个 token，其余按字符。"""
    out, i = [], 0
    s = form or ""
    while i < len(s):
        if s[i] == "{":
            j = s.find("}", i)
            if j > i:
                out.append(s[i:j + 1])
                i = j + 1
                continue
        out.append(s[i])
        i += 1
    return out


def _promote_mdl(k) -> dict:
    """库学习（A3 升级，2026-11-28）：**压缩判据**替代计数阈值。

    ## 依据

    - Stitch（Bowers et al. 2023）：syntax-free 压缩——在字符串/项序列上
      找抽象，接受条件是"这个抽象**自己付得起定义成本**"：
      `gain = Σ_occurrences (len(片段) − 1) − (len(片段) + 定义开销)`。
    - DreamCoder（Ellis et al., PLDI 2021）：库学习 = 对解过的程序做
      压缩式重构；新组合子必须让全库描述长度下降。
    - MDL（Rissanen 1978）：模型复杂度要算进描述长度——"多一个抽象"
      不是免费午餐。
    - 诚实边界：这是 Stitch 的**子串近似**（不做分支/递归重构）；
      判据是真算的，保证只接受正收益项。

    与 count 模式的关系：`lang.promote.mode=count`（默认）保持旧行为；
    `=mdl` 走本函数（2026-11-29 转正：闸已删，无条件生效）。
    """
    # （lang.promote 闸已转正删除，2026-11-29：构式晋升无条件——
    #  夜班 lang_consolidate 一直在调它，闸关着时晋升恒 0 是死配置。）
    mode = str(k.kv_get("lang.promote.mode") or "count")
    if mode != "mdl":
        return _promote_count(k)

    rows = []
    for r in k.db.execute(
            "SELECT id, slots, members, support FROM schema_node "
            "WHERE scope_key LIKE 'cxn:%'"):
        try:
            doc = json.loads(r["slots"] or "{}")
        except (ValueError, TypeError):
            continue
        if str(doc.get("kind") or "cxn") != "cxn":
            continue                      # 只从具体构式里学
        form = str(doc.get("form") or "")
        if not form:
            continue
        toks = _cxn_tokens(form)
        if len(toks) < 4:
            continue
        rows.append({"id": r["id"], "form": form, "tok": toks,
                     "support": max(1, int(r["support"] or 1)),
                     "members": json.loads(r["members"] or "[]")})
    if len(rows) < 3:
        return {"groups": 0, "promoted": 0, "why": "具体构式不足 3 条"}

    MIN_SUB = 4                # 子串最短 4 token：过短的引用省不了长度
    MIN_OCC = 3                # 至少 3 次出现才可能付得起定义成本
    DEF_OVERHEAD = 3           # 定义开销（引用表等）
    ROUNDS = 3

    dl_before = sum(len(r["tok"]) * r["support"] for r in rows)
    accepted: list[dict] = []
    blocked: list[tuple] = []          # 已抽象过的子串（避免重复）
    # 幂等：已有的半图式（count 或 mdl 产生）整体封进 blocked——
    # 否则第二次运行会退而求其次接受"更短的子串"，永远在学习。
    try:
        for r in k.db.execute(
                "SELECT slots FROM schema_node WHERE scope_key LIKE 'cxn:%'"):
            try:
                d = json.loads(r["slots"] or "{}")
            except (ValueError, TypeError):
                continue
            if str(d.get("kind") or "cxn") == "cxn_semi":
                f = str(d.get("form") or "")
                if f:
                    blocked.append(tuple(_cxn_tokens(f)))
    except Exception:
        pass
    total_gain = 0

    for _round in range(ROUNDS):
        occ: dict[tuple, list] = {}
        for r in rows:
            t = r["tok"]
            for L in range(len(t) - 1, MIN_SUB - 1, -1):
                for s in range(0, len(t) - L + 1):
                    sub = tuple(t[s:s + L])
                    if all(x.startswith("{") for x in sub):
                        continue
                    occ.setdefault(sub, []).append((r, s))
        best = None
        for sub, hits in occ.items():
            if len(hits) < MIN_OCC:
                continue
            if any(sub in b or b in sub for b in blocked):
                continue
            if any(x.startswith("{") for x in sub) and len(sub) < 5:
                continue
            weight = sum(r["support"] for r, _s in hits)
            gain = weight * (len(sub) - 1) - (len(sub) + DEF_OVERHEAD)
            if best is None or gain > best[0]:
                best = (gain, sub, hits, weight)
        if best is None or best[0] <= 0:
            break
        gain, sub, hits, weight = best
        # 规范形态：子串里的占位符保持原样；生成 scope_key
        g_form = "".join(sub)
        sid = sha16(f"cxn:{g_form}")
        if k.db.execute("SELECT 1 FROM schema_node WHERE id=?", (sid,)).fetchone():
            blocked.append(sub)
            continue
        arity = sum(1 for x in sub if x.startswith("{"))
        doc = {"form": g_form, "arity": arity,
               "slots": [{"i": i, "n": 0, "ex": []} for i in range(arity)],
               "kind": "cxn_semi", "mode": "mdl",
               "gain": round(gain, 2),
               "promoted_from": sorted({r["id"] for r, _s in hits})}
        members: list = []
        for r, _s in hits:
            for m in r["members"]:
                if m not in members:
                    members.append(m)
        t = now()
        try:
            k.db.execute(
                "INSERT INTO schema_node(id,scope_key,slots,members,support,"
                "counter,confidence,created_at,updated_at) "
                "VALUES(?,?,?,?,?,0,?,?,?)",
                (sid, f"cxn:{g_form}", json.dumps(doc, ensure_ascii=False),
                 json.dumps(members[:40], ensure_ascii=False),
                 int(max(3, round(weight))), 0.6, t, t))
        except Exception as e:                              # noqa: BLE001
            try:
                k._journal("lang_promote_err", "kv", None,
                           after={"err": f"{type(e).__name__}: {e}"[:80]})
            except Exception:
                pass
            break
        accepted.append({"form": g_form, "gain": round(gain, 2),
                         "occ": len(hits)})
        blocked.append(sub)
        total_gain += gain

    dl_after = dl_before - total_gain
    if accepted:
        try:
            k._journal("lang_promote_mdl", "schema_node", None,
                       after={"rounds": len(accepted),
                              "accepted": [a["form"] for a in accepted][:5],
                              "dl_before": dl_before,
                              "dl_after": round(dl_after, 1),
                              "gain": round(total_gain, 1)})
        except Exception:
            pass
    return {"groups": len(accepted), "promoted": len(accepted),
            "mode": "mdl", "dl_before": dl_before,
            "dl_after": round(dl_after, 1),
            "accepted": accepted}


def promote(k) -> dict:
    """抽象阶梯（分派）：mode=count（默认，旧行为）/ mdl（压缩判据）。

    返回 {"groups", "promoted"}。开关 lang.promote 默认 0（关闭时不动库）。
    """
    if not promote_on(k):
        return {"skipped": "lang.promote=off"}
    if str(k.kv_get("lang.promote.mode") or "count") == "mdl":
        return _promote_mdl(k)
    return _promote_count(k)


def _promote_count(k) -> dict:
    rows = []
    for r in k.db.execute(
            "SELECT id, scope_key, slots, members, support, confidence "
            "FROM schema_node WHERE scope_key LIKE 'cxn:%'"):
        try:
            doc = json.loads(r["slots"] or "{}")
        except (ValueError, TypeError):
            continue
        if str(doc.get("kind") or "cxn") != "cxn":
            continue                     # 已是半图式/别的 kind 不再参与
        form = str(doc.get("form") or "")
        if not form or "{人}" in form:
            continue
        rows.append({"id": r["id"], "form": form, "doc": doc,
                     "members": json.loads(r["members"] or "[]"),
                     "support": int(r["support"] or 0),
                     "confidence": float(r["confidence"] or 0)})
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(_norm_form(r["form"]), []).append(r)
    promoted, n_groups = 0, 0
    for form, rs in groups.items():
        if len(rs) < PROMOTE_MIN:
            continue
        # 已是半图式的（无代词可泛化）不重复晋升
        if form == rs[0]["form"]:
            continue
        n_groups += 1
        sid = sha16(f"cxn:{form}")
        exists = k.db.execute(
            "SELECT id FROM schema_node WHERE id=?", (sid,)).fetchone()
        if exists:
            continue
        support = sum(r["support"] for r in rs)
        conf = min(0.95, 0.4 + 0.12 * support)
        arity = form.count("{")
        slots = [{"i": i, "n": 0, "ex": []} for i in range(arity)]
        # {人} 槽的候选就是这些代词（可解释、可测试）
        for s in slots:
            if form.split("{")[s["i"] + 1].startswith("人}"):
                s["ex"] = list(_PRONOUNS)
                s["n"] = len(s["ex"])
        members: list = []
        for r in rs:
            for m in r["members"]:
                if m not in members:
                    members.append(m)
        doc = {"form": form, "arity": arity, "slots": slots,
               "kind": "cxn_semi", "affect": {"v": 0.0, "a": 0.0},
               "promoted_from": [r["id"] for r in rs]}
        t = now()
        try:
            k.db.execute(
                "INSERT INTO schema_node(id,scope_key,slots,members,support,"
                "counter,confidence,created_at,updated_at) "
                "VALUES(?,?,?,?,?,0,?,?,?)",
                (sid, f"cxn:{form}", json.dumps(doc, ensure_ascii=False),
                 json.dumps(members[:40], ensure_ascii=False), support, conf, t, t))
        except Exception:
            continue
        # 子项标记 promoted_to（可追溯；不删子项——具体例子仍有用）
        for r in rs:
            try:
                d = dict(r["doc"])
                d["promoted_to"] = sid
                k.db.execute(
                    "UPDATE schema_node SET slots=?, updated_at=? WHERE id=?",
                    (json.dumps(d, ensure_ascii=False), t, r["id"]))
            except Exception:
                pass
        promoted += 1
    if n_groups:
        try:
            k._journal("lang_promote", "schema_node", None,
                       after={"groups": n_groups, "promoted": promoted})
        except Exception:
            pass
    return {"groups": n_groups, "promoted": promoted}


# ── 命题与监控（五条不变式）────────────────────────────────
def prop_of(text: str, func: set[str], *, raw_id: str | None = None,
            epistemic: str = "recall") -> dict:
    """一句话 → 命题：内容片段 + 骨架 + 认识状态 + 依据。"""
    form, fills = skeleton(text, func)
    return {"form": form, "fills": fills, "raw_id": raw_id,
            "epistemic": epistemic, "text": text}


def _content_set(text: str, func: set[str]) -> set[str]:
    _, f = skeleton(text, func)
    return {x for x in f if len(x) >= 2}


def monitor(k, cand: str, prop: dict, func: set[str], *,
            src_ppl: float | None = None) -> dict:
    """五条不变式（§4.4.11）。任一不过 → 返回 {"ok": False, "why": ...}。

    1. 每个内容片段都能在依据原文里找到（依据对齐）；
    2. 认识状态与表层标记一致（推断必须带情态标记）；
    3. 往返解析等于命题（重新拆骨架，片段集合相同）；
    4. 困惑度在门内；
    5. 没有依据里不存在的谓词（第 1 条已经覆盖内容侧，这里查长度与空句）。
    """
    if not cand or not cand.strip():
        return {"ok": False, "why": "empty"}
    base = _content_set(prop.get("text") or "", func)
    got = _content_set(cand, func)
    if not got:
        return {"ok": False, "why": "no_content"}
    # 1 & 5：内容片段必须是依据原文里出现过的
    extra = {g for g in got if not any(g in b or b in g for b in base)}
    if extra:
        return {"ok": False, "why": "content_not_in_basis", "extra": sorted(extra)[:3]}
    # 2：推断必须带情态标记
    if prop.get("epistemic") == "infer" and not any(m in cand for m in MODALS):
        return {"ok": False, "why": "infer_without_modal"}
    # 3：往返一致（重新解析后片段集合不缩水）
    if len(got) < len(base) - 0:
        return {"ok": False, "why": "roundtrip_lost",
                "lost": sorted(base - got)[:3]}
    # 3b：**内容字符**不许丢、不许多。功能字可以变——那正是「换说法」
    # （「给车买了灯」→「灯是给车买的」会丢「了」、加「是」，语义没变）。
    # 但内容片段里的字一个都不能少：实测踩过两次——「多仓」的「多」被丢、
    # 负号被丢导致「-10x」变「10x」，意思正好反了。
    base_content = {ch for f in base for ch in f}
    got_content = {ch for f in got for ch in f}
    missing = base_content - got_content
    if missing:
        return {"ok": False, "why": "content_chars_lost",
                "missing": "".join(sorted(missing))[:6]}
    extra = {ch for ch in (got_content - base_content)
             if ch.isdigit() or not ("\u4e00" <= ch <= "\u9fff")}
    if extra:
        return {"ok": False, "why": "symbol_added",
                "extra": "".join(sorted(extra))[:6]}
    # 4：流畅度（n-gram 只打分，不生成）
    if src_ppl:
        try:
            from . import langmodel as _lm
            p = float(_lm.perplexity(k, [cand]))
            if p > src_ppl * PPL_FACTOR:
                return {"ok": False, "why": "ppl", "ppl": round(p, 1)}
        except Exception:
            pass
    return {"ok": True, "why": "pass"}


def _ppl_of(k, text: str) -> float | None:
    try:
        from . import langmodel as _lm
        return float(_lm.perplexity(k, [text]))
    except Exception:
        return None


# ── 换说法（L1 的主入口）──────────────────────────────────
def _strip_lead(text: str) -> tuple[str, str]:
    """剥掉模板前缀，返回 (前缀, 正文)。前缀会原样保留回去。"""
    m = _LEAD_RE.match(text or "")
    if not m:
        return "", text or ""
    return m.group(0), (text or "")[m.end():]


def _fill(form: str, fills: list[str]) -> str | None:
    """把片段按原序填进骨架；槽位不够或不匹配就放弃。"""
    need = form.count("{")
    if need != len(fills):
        return None
    out = form
    for i, f in enumerate(fills):
        out = out.replace("{%d}" % i, f, 1)
    return out if "{" not in out else None


# ── 槽的语义类型与角色对应（角色归纳的轻量版，§4.4.6）────────
def _type_sim(a: str, b: str) -> float:
    """两个片段有多"同类型"。不查词典，只看形状。

    数字槽只装数字（frames_lang 单位门的推广），**而且量级要接近**——
    「10 倍」和「58608 的价格」都是数字，但它们不是同一个角色。
    只判"是数字"会生出「58608 倍」这种句子（实测踩过）。
    """
    if not a or not b:
        return 0.0
    da = any(ch.isdigit() for ch in a)
    db = any(ch.isdigit() for ch in b)
    if da != db:
        return 0.0
    if da and db:
        ma = re.search(r"\d+(?:\.\d+)?", a)
        mb = re.search(r"\d+(?:\.\d+)?", b)
        if not ma or not mb:
            return 0.0
        try:
            va, vb = float(ma.group()), float(mb.group())
        except ValueError:
            return 0.0
        if va == 0 or vb == 0:
            return 0.0
        ratio = max(abs(va), abs(vb)) / min(abs(va), abs(vb))
        if ratio > 20:              # 差两个数量级以上：不是同一个槽
            return 0.0
        # 单位/量词也要相容（"元" vs "USDT" 都是钱，"倍"不是）
        ua = re.sub(r"[\d.\s]", "", a)
        ub = re.sub(r"[\d.\s]", "", b)
        if ua and ub and not (set(ua) & set(ub)):
            return 0.0
        return 1.0
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _slot_sim(one: str, slot: dict) -> float:
    """一个片段与一个槽（它见过的填充项）的相似度：取最好的那个。"""
    ex = slot.get("ex") or []
    return max((_type_sim(one, x) for x in ex[:8]), default=0.0)


def _best_order(fills: list[str], slots: list[dict]) -> tuple[dict, float] | None:
    """求「片段 → 槽位」的对应，使总相似度最大（贪心，规模 ≤ 6）。

    这就是「角色归纳」的可算版本：不写「施事/受事」，而是问
    「这个槽以前装过的东西，和我要装的这个，是不是一类」。
    """
    n = len(slots)
    if n != len(fills) or n == 0:
        return None
    pairs = []
    for i, f in enumerate(fills):
        for j, s in enumerate(slots):
            pairs.append((_slot_sim(f, s), i, j))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_i, used_j, order, total = set(), set(), {}, 0.0
    weakest = 1.0
    for sim, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        order[j] = i
        total += sim
        weakest = min(weakest, sim)
    if len(order) != n:
        return None
    # 每一个配对都要过关，不能"平均分够就硬塞"——否则会把「杠杆」塞进
    # 「于」槽，生成「杠杆于 10」这种句子（实测踩过）。
    if weakest < SLOT_MATCH_MIN:
        return None
    return order, total / n


def _apply_order(form: str, fills: list[str], order: dict) -> str | None:
    out = form
    for j, i in order.items():
        out = out.replace("{%d}" % j, fills[i], 1)
    return out if "{" not in out else None


def _pick_lead(k, lead: str, body: str) -> str:
    """换说法时，把模板前缀换成一个**从语料里学到**的开场白。

    只在他确实学过（≥2 次）时才换；没学过就保持原前缀——不编口头禅。
    选择用内容散列，同一句话每次换到同一个开场白，不做无谓抖动。
    """
    if not lead:
        return lead
    ops = [o for o in openers(k) if len(o) >= 2 and o not in lead]
    if not ops:
        return lead
    h = sum(ord(c) for c in (body or "")[:8])
    return ops[h % len(ops)] + "，"


def reword(k, r: dict, question: str = "") -> dict:
    """把一条已定的回答换个说法（只换形式，不换内容）。

    只处理 recall 类（有依据、内容是记忆里的东西）。
    换不出来就**原样返回**——这就是「空构式库 → 100% 逐字兜底」。
    """
    if not on(k) or not isinstance(r, dict):
        return r
    if r.get("kind") not in ("recall", "compose"):
        return r
    if not r.get("basis"):
        return r
    reply = r.get("reply") or ""
    lead, body = _strip_lead(reply)
    if len(body) < 6:
        return r

    func = func_chars(k)
    prop = prop_of(body, func, raw_id=str((r["basis"][0] or {}).get("id") or ""),
                   epistemic="recall")
    if len(prop["fills"]) < 2:
        return r

    src_ppl = None          # 惰性：只有真要生成时才跑 n-gram（延迟余量很小）
    tries = 0
    _bad = bad_forms(k)
    for c in select_order(k, cxns(k, limit=120)):
        if tries >= MAX_TRIES:
            break
        if c["arity"] != len(prop["fills"]):
            continue
        if c["form"] in _bad:
            continue          # 被纠正过 ≥3 次：这条形式不再用
        if c["form"] == prop["form"]:
            continue                  # 同一骨架换不出新形式，只会得到原句
        got = _best_order(prop["fills"], c["slots"])
        if not got:
            continue
        order, score = got
        if score < SLOT_MATCH_MIN:    # 类型对不上就不硬塞（宁可不说）
            continue
        cand = _apply_order(c["form"], prop["fills"], order)
        if not cand or cand == body:
            continue
        if cand in body or body in cand:      # 必须不是原文的子串
            continue
        tries += 1
        if src_ppl is None:
            src_ppl = _ppl_of(k, body)
        v = monitor(k, cand, prop, func, src_ppl=src_ppl)
        if not v.get("ok"):
            continue
        v["slot_match"] = round(score, 2)
        out = dict(r)
        out["reply"] = _pick_lead(k, lead, cand) + cand
        out["style"] = "reworded"
        out["cxn"] = c["id"]
        try:
            k.kv_set("voice.last_cxn", c["id"])   # 纠正的锚（形式层 recast）
        except Exception:
            pass
        out["monitor"] = v
        try:
            k._journal("lang_reword", "schema_node", c["id"],
                       after={"from": body[:40], "to": cand[:40],
                              "raw": prop["raw_id"], "q": (question or "")[:30],
                              "slot_match": round(score, 2)})
        except Exception:
            pass
        return out
    return r


# ── 纠正回路（方案 §4.4.9）：形式错 → 降构式价值 + 存一对 ──
FIX_KEY = "lang.fix_pairs"
DEMOTE_FACTOR = 0.8        # 每次被纠正，把握 ×0.8
DEMOTE_SKIP = 3            # 被纠正 ≥3 次的构式不再用

# ── 言后价值（方案 §4.4.9 对称侧）：用了且没被纠正 → 升把握 ──
# 依据：Tomasello 2003《Constructing a Language》用法建构——形式被成功使用
# （未被纠正）即被强化；与上面的 recast 降级构成**对称回路**。降级看预测
# 误差，升值看「无误差」——老师没接话纠正，就是默许这个形式可用。
ACCEPT_FACTOR = 1.1        # 每次被默许，把握 ×1.1
ACCEPT_CAP = 1.0           # 升到 1.0 封顶（不虚报「绝对确定」以上）
ACCEPT_KEY = "lang.accept_pending"   # 刚用过、等下一轮反应结算的构式 id
ACCEPT_MAX = 20            # pending 最多 20 条（够覆盖一轮对话即可）


def _demote(k, form: str) -> int:
    """被纠正的构式降把握（counter+1，confidence×0.8）。返回影响行数。"""
    sid = sha16(f"cxn:{form}")
    try:
        # 注意必须用 rowcount：sqlite 的 changes() 是**全局**计数器，
        # UPDATE 没命中时不重置，会把上一次的行数报成本次的（2026-11-27 实测）。
        cur = k.db.execute(
            "UPDATE schema_node SET counter=counter+1, "
            "confidence=confidence*?, updated_at=? WHERE id=?",
            (DEMOTE_FACTOR, now(), sid))
        return int(cur.rowcount or 0)
    except Exception:
        return 0


def correct_pair(k, wrong: str, right: str, cxn_id: str | None = None) -> dict:
    """老师纠正了形式：存一对（错骨架，对的说法），并降对应构式的价值。

    只动**形式层**，不动记忆原文——事实归 `concept.correct`，这里是构式。
    这就是方案 §4.4.9「形式错：降构式价值 + 存一对」的入口。

    cxn_id：reword 成功时记下的那个构式（`voice.last_cxn`）——纠正它**最准**，
    因为它就是刚刚被用错的那条。没有 id 才退回去按骨架找。
    """
    demoted = 0
    if cxn_id:
        try:
            cur = k.db.execute(
                "UPDATE schema_node SET counter=counter+1, "
                "confidence=confidence*?, updated_at=? WHERE id=?",
                (DEMOTE_FACTOR, now(), cxn_id))
            demoted = int(cur.rowcount or 0)
        except Exception:
            demoted = 0
    func = func_chars(k)
    skel_w, _ = skeleton(wrong or "", func)
    if not demoted:
        demoted = _demote(k, skel_w)
    pairs = []
    try:
        pairs = json.loads(k.kv_get(FIX_KEY) or "[]")
    except (ValueError, TypeError):
        pairs = []
    pairs.append({"wrong": skel_w[:60], "right": (right or "")[:60],
                  "at": now()})
    k.kv_set(FIX_KEY, json.dumps(pairs[-100:], ensure_ascii=False))
    k._journal("lang_fix", "kv", None,
               after={"wrong": skel_w[:40], "right": (right or "")[:40],
                      "demoted": demoted})
    return {"demoted": demoted, "pairs": len(pairs)}


def bad_forms(k) -> set[str]:
    """被纠正过 ≥ DEMOTE_SKIP 次的骨架——reword 不再用它们。"""
    got = set()
    try:
        for r in k.db.execute(
                "SELECT scope_key FROM schema_node WHERE scope_key LIKE 'cxn:%' "
                "AND counter >= ?", (DEMOTE_SKIP,)):
            got.add(r["scope_key"][4:])
    except Exception:
        pass
    return got


# ── 言后价值：形式被用了、老师没纠正 → 下一轮结算时升值 ────────
def note_used(k, cxn_id: str) -> None:
    """记下「刚刚用过哪条构式」，等下一轮老师的反应来结算。

    只登记，不改 confidence——反应还没到，此刻升值就是提前给自己发奖。
    老师纠正 → `settle(corrected=True)` 清空（降级交给 correct_pair）；
    老师没纠正 → `settle(False)` 才真的 ×1.1。

    2026-11-29 转正（lang.reword 已删）：登记无条件。
    """
    try:
        try:
            pending = json.loads(k.kv_get(ACCEPT_KEY) or "[]")
        except (ValueError, TypeError):
            pending = []
        if not isinstance(pending, list):
            pending = []
        pending.append({"id": str(cxn_id), "at": now()})
        k.kv_set(ACCEPT_KEY, json.dumps(pending[-ACCEPT_MAX:], ensure_ascii=False))
    except Exception as e:      # 新路径不静默吞：留痕后放行（说话不能因记账挂掉）
        try:
            k._journal("lang_accept_err", "kv", None,
                       after={"where": "note_used", "err": str(e)[:80]})
        except Exception:
            pass


def settle(k, corrected: bool) -> dict:
    """结算上一轮用过的构式：老师没纠正 → 升值；纠正 → 清空（不重复降级）。

    返回 {"promoted": n, "capped": c}。capped 是这次真正顶到 ACCEPT_CAP
    的条数——与 promoted 分开报，避免把「封顶」说成「又涨了一截」。

    2026-11-29 转正（lang.reword 已删）：结算无条件。
    """
    try:
        try:
            pending = json.loads(k.kv_get(ACCEPT_KEY) or "[]")
        except (ValueError, TypeError):
            pending = []
        if not isinstance(pending, list):
            pending = []
        # 同一构式一轮里可能用多次，只结算一次（重复升会放大成倍奖励）
        ids = list(dict.fromkeys(str(p.get("id", "")) for p in pending
                                 if isinstance(p, dict) and p.get("id")))
        promoted = capped = 0
        if not corrected:
            for cid in ids:
                cur = k.db.execute(
                    "UPDATE schema_node SET confidence=MIN(?, confidence*?), "
                    "updated_at=? WHERE id=?",
                    (ACCEPT_CAP, ACCEPT_FACTOR, now(), cid))
                if int(cur.rowcount or 0):
                    promoted += 1
                    row = k.db.execute(
                        "SELECT confidence FROM schema_node WHERE id=?",
                        (cid,)).fetchone()
                    if row and float(row["confidence"]) >= ACCEPT_CAP - 1e-9:
                        capped += 1
        k.kv_set(ACCEPT_KEY, "[]")      # 结算过就清空：纠正与默许都只作用于一轮
        if ids and not corrected:
            k._journal("lang_accept", "kv", None,
                       after={"n": promoted, "capped": capped})
        return {"promoted": promoted, "capped": capped}
    except Exception as e:      # 同上：记一笔，不把新路径的错悄悄咽掉
        try:
            k._journal("lang_accept_err", "kv", None,
                       after={"where": "settle", "err": str(e)[:80]})
        except Exception:
            pass
        return {"promoted": 0, "capped": 0}



# ── 结算时激活（2026-11-27 讨论）：教训成形在经历时，不在阅读时 ──
# 人脑机制（索引理论 + 预测误差）：书读时只建索引；**事件结算时**，
# 情境线索激活海马索引 → 把书里那句话捞出来 → 大预测误差被消除 →
# 联结被强化。这是「学到技巧」的真实时刻。这里实现它的系统版。
LINK_KEY = "lang.link_done"
DOM_KEY = "lang.domain_sig"


def domain_signature(k, *, refresh: bool = False) -> set[str]:
    """他自己的生活域签名字（**分布学的，不是词表**）。

    他高产产出的记录里，某些字出现极密（交易域：市/仓/倍/损/盈…）。
    这些字的 DF 高、且不在虚字表里 → 它们标记「这是他生活的哪个域」。
    联想的判定从「字面像」放宽为「同一个生活域」——因为书讲道理、
    事件讲结果，词面常常零重叠（实测：「止损是买保险」vs「多仓亏损」），
    但它们显然属于同一个域，人脑也是这么联想的。
    """
    if not refresh:
        try:
            raw = k.kv_get(DOM_KEY)
            if raw:
                return set(json.loads(raw))
        except (ValueError, TypeError):
            pass
    # 书摘（body 以《开头）**不是他的生活产出**，不算进域签名——
    # 不然书名里的字会污染签名（实测：《测试书》让「测」「书」进了签名）。
    rows = k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL AND source='self' "
        "AND body NOT LIKE '《%' LIMIT 800").fetchall()
    n = len(rows) or 1
    df: dict[str, int] = {}
    for r in rows:
        seen = set(r["body"] or "")
        for ch in seen:
            if "\u4e00" <= ch <= "\u9fff":
                df[ch] = df.get(ch, 0) + 1
    func = func_chars(k)
    # 阈值 0.3：出现在 30% 以上记录里的汉字 = 域特征；虚字排除
    sig = {ch for ch, c in df.items() if c >= n * 0.3 and ch not in func}
    try:
        k.kv_set(DOM_KEY, json.dumps(sorted(sig), ensure_ascii=False))
    except Exception:
        pass
    return sig


def _quote_head(body: str) -> str:
    """书摘显示头：剥掉《书名》前缀，取前 30 字。"""
    t = (body or "").strip()
    if t.startswith("《"):
        end = t.find("》")
        if end >= 0:
            t = t[end + 1:].strip()
    return t[:30]


def check_assoc(k, event_body: str, event_id: str, *, max_terms: int = 4) -> dict | None:
    """结算事件 → 检索书里的相关观点 → 写一条 link 记忆。

    link 是**推断命题**（方案 §4.4.6）：带情态标记（「可能」）、
    双依据（书摘 raw + 事件 raw，依据 id 进 journal）。同一对来源只连一次。
    """
    if not event_body or not event_id:
        return None
    # 不能只取前 4 个：bigram 按出现顺序，「沉市/市里/里我」这类碎片排在
    # 前面，真正有意义的「多仓/亏损」被截掉（2026-11-27 实测 None 的根因）。
    terms = [t for t in lexicon.content_terms(event_body, weak=False)
             if len(t) >= 2][:max(6, max_terms * 3)]
    if not terms:
        return None
    try:
        done = set(json.loads(k.kv_get(LINK_KEY) or "[]"))
    except (ValueError, TypeError):
        done = set()
    # **按事件去重**：一次结算只连一条书——否则第二次调用会挑第二本书摘
    # 再写一条（实测：同一事件写出了两条不同 link）。
    if event_id in done:
        return None
    sig = domain_signature(k)
    ev_sig = {ch for ch in event_body if ch in sig}
    best = None
    if len(ev_sig) >= 2:
        # 同域的书摘都可联想，按域重合字数排序（域匹配放宽词面匹配）
        try:
            qrows = k.db.execute(
                "SELECT id, body FROM raw WHERE deleted_at IS NULL "
                "AND body LIKE '《%' ORDER BY id DESC LIMIT 60").fetchall()
        except Exception:
            qrows = []
        for r in qrows:
            q_sig = {ch for ch in r["body"] if ch in sig}
            shared = len(ev_sig & q_sig)
            if shared >= 2 and (best is None or shared > best[0]):
                best = (shared, dict(r))
    if not best:
        # 二跳（自我参照效应，2026-11-27）：书讲道理、事件讲结果，词面常常
        # 零重叠（实测：「止损是买保险」vs「多仓亏损」一个词都对不上）。
        # 人脑的中转站是**自己的经历**——事件先激活旧经历，经历再激活书。
        try:
            # 多词 OR：只用 2 个碎片词（「沉市」「41」）捞不到真正的桥——
            # 「SOL 的止损被打到」那条才是事件→书的中间节点（实测踩过）。
            ors = " OR ".join("body LIKE ?" for _ in terms[:6])
            mids = k.db.execute(
                "SELECT id, body FROM raw WHERE deleted_at IS NULL "
                "AND source='self' AND body NOT LIKE '《%' "
                f"AND ({ors}) ORDER BY id DESC LIMIT 4",
                tuple(f"%{t}%" for t in terms[:6])).fetchall()
        except Exception:
            mids = []
        for m in mids:
            m_terms = [x for x in lexicon.content_terms(m["body"], weak=False)
                       if len(x) >= 2][:max_terms]
            for t in m_terms:
                try:
                    rows = k.db.execute(
                        "SELECT id, body FROM raw WHERE deleted_at IS NULL "
                        "AND body LIKE '《%' AND body LIKE ? "
                        "ORDER BY id DESC LIMIT 2", (f"%{t}%",)).fetchall()
                except Exception:
                    rows = []
                for r in rows:
                    key = f"{r['id']}:{event_id}"
                    if key in done:
                        continue
                    if best is None or best[0] < 1:
                        best = (1, dict(r))
                if best:
                    break
            if best:
                break
    if not best:
        return None
    shared, quote = best
    body = (f"读到「{_quote_head(quote['body'])}」——"
            f"这可能正说的是我刚经历的：{event_body[:40]}")
    try:
        lid = k.encode(body, source="self", gate=False)
    except Exception:
        return None
    done.add(event_id)
    try:
        k.kv_set(LINK_KEY, json.dumps(sorted(done)[-300:], ensure_ascii=False))
    except Exception:
        pass
    k._journal("lang_link", "raw", lid,
               after={"quote_id": quote["id"], "event_id": event_id,
                      "shared_terms": shared})
    # 联想成立时顺带激活教训候选（同一次事件、同一个道理）
    try:
        activate_lessons(k, event_body)
    except Exception:
        pass
    return {"link_id": lid, "quote_id": quote["id"], "shared": shared}


# ── 教训候选（lang.lessons，2026-11-27）────────────────────
# 书里的「应该/别/千万」句 → 候选教训。**不直接进目标栈**：
# 教训在人脑里成形于经历时（§结算时激活），这里只负责收集与激活计数。
# 激活 ≥2 次的教训才算「学到的技巧」，供 voice 引用（RR E3 的素材）。
LESSONS_KEY = "lang.lessons"
_LESSON_MARKS = ("应该", "别", "不要", "千万", "记住", "最重要",
                 "第一件事", "先想", "一定要")
_LESSON_MIN = 8
_LESSON_MAX = 60


def harvest_lessons(k, *, limit: int = 300) -> dict:
    """从书摘里收「应该」类句子为教训候选。幂等（按文本去重）。"""
    try:
        lessons = json.loads(k.kv_get(LESSONS_KEY) or "[]")
    except (ValueError, TypeError):
        lessons = []
    seen = {l.get("text") for l in lessons}
    added = 0
    try:
        rows = k.db.execute(
            "SELECT id, body FROM raw WHERE deleted_at IS NULL "
            "AND body LIKE '《%' ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    except Exception:
        rows = []
    for r in rows:
        body = r["body"] or ""
        t = body[body.find("》") + 1:].strip() if body.startswith("《") else body
        if not (_LESSON_MIN <= len(t) <= _LESSON_MAX):
            continue
        if not any(m in t for m in _LESSON_MARKS):
            continue
        if t in seen:
            continue
        lessons.append({"text": t, "from_raw": r["id"], "hits": 0,
                        "activated_at": None})
        seen.add(t)
        added += 1
    try:
        k.kv_set(LESSONS_KEY, json.dumps(lessons[-200:], ensure_ascii=False))
    except Exception:
        pass
    k._journal("lessons_harvest", "kv", None,
               after={"added": added, "total": len(lessons)})
    return {"added": added, "total": len(lessons)}


def activate_lessons(k, event_body: str) -> list:
    """结算事件激活候选教训：教训与事件的词重合 → hits+1。

    **证伪器**（2026-11-28 补齐）：每次激活同时记下当时的结算结果——
    亏损结算 = 违反证据（lost_when_hit+1）、盈利 = 遵守证据（won_when_hit+1）。
    教训从「一句话」变成「可核对的数据」：这条教训激活 3 次、
    其中 2 次是亏损结算——违反率摆在那里，谁都能查。
    """
    terms = {t for t in lexicon.content_terms(event_body, weak=False)
             if len(t) >= 2}
    if not terms:
        return []
    # 结算方向：亏损（违反教训的典型情境）还是盈利
    lost = "亏损" in (event_body or "")
    won = "盈利" in (event_body or "")
    try:
        lessons = json.loads(k.kv_get(LESSONS_KEY) or "[]")
    except (ValueError, TypeError):
        lessons = []
    sig = domain_signature(k)
    ev_sig = {ch for ch in (event_body or "") if ch in sig}
    hit = []
    for l in lessons:
        lw = set(lexicon.content_terms(l.get("text") or "", weak=False))
        # 词面重合（强）或域重合（弱）：教训是道理、复盘是操作，词面常断——
        # 「千万不要重仓」的复盘里只会写「平仓 100%…多仓（10 倍）」，没有
        # 「重仓」二字。同域即激活，否则教训在真实场景永不触发（实测踩过）。
        l_sig = {ch for ch in (l.get("text") or "") if ch in sig}
        if (lw & terms) or (l_sig & ev_sig):
            l["hits"] = int(l.get("hits") or 0) + 1
            l["activated_at"] = now()
            if lost:
                l["lost_when_hit"] = int(l.get("lost_when_hit") or 0) + 1
            if won:
                l["won_when_hit"] = int(l.get("won_when_hit") or 0) + 1
            hit.append(l)
            k._journal("lesson_activated", "kv", None,
                       after={"text": (l.get("text") or "")[:40],
                              "hits": l["hits"],
                              "lost": l.get("lost_when_hit", 0),
                              "won": l.get("won_when_hit", 0)})
    if hit:
        try:
            k.kv_set(LESSONS_KEY, json.dumps(lessons[-200:], ensure_ascii=False))
        except Exception:
            pass
    return hit


def activated_lessons(k, *, min_hits: int = 2) -> list:
    """被事件激活过 ≥min_hits 次的教训——「学到的技巧」的素材。"""
    try:
        lessons = json.loads(k.kv_get(LESSONS_KEY) or "[]")
    except (ValueError, TypeError):
        return []
    return [l for l in lessons if int(l.get("hits") or 0) >= min_hits]


# ── L0：每条回复的观测（先量再改）──────────────────────────
# ── 开场白：从他自己的话里学，不写词表 ─────────────────────
OPENER_KEY = "lang.openers"


def openers(k, *, refresh: bool = False) -> list[str]:
    """从语料里学「开场白」：句首 1–3 字 + 标点，出现在 ≥2 条记忆里才算。

    方案 §4.4.10：「口癖 = 高价值的开场白，会自发出现，且可被检视」。
    今天 voice 里有两个手写开场白（§3.3 的 F4），这里让分布从语料长出来——
    语料里没有就不换（宁可保持原样，也不编一个没见过的口头禅）。
    """
    if not refresh:
        raw = k.kv_get(OPENER_KEY)
        if raw:
            try:
                return list(json.loads(raw))
            except (ValueError, TypeError):
                pass
    rows = k.db.execute(
        "SELECT body FROM raw WHERE deleted_at IS NULL AND source='user' "
        "ORDER BY captured_at DESC LIMIT 400").fetchall()
    cnt: Counter = Counter()
    for r in rows:
        b = (r["body"] or "").strip()
        m = re.match(r"^([\u4e00-\u9fff]{1,3})[，,：:。！？\s]", b)
        if m:
            cnt[m.group(1)] += 1
    got = [w for w, c in cnt.most_common(10) if c >= 2]
    try:
        k.kv_set(OPENER_KEY, json.dumps(got, ensure_ascii=False))
    except Exception:
        pass
    return got


# ── 情绪 → 语言（§4.4.7 的通道 1/2/3）─────────────────────
AFFECT_SWITCH = "lang.affect"


def affect_on(k) -> bool:
    return str(k.kv_get(AFFECT_SWITCH) or "0") == "1"


# ── B5（2026-11-28）：展示规则与效价选材先验 ─────────────────
# 依据：Ekman 1972 展示规则（display rules）——场合要求压下真实情绪的表达；
# Goffman 1959 印象管理。Barrett 2017 情绪建构——情绪影响"取用哪段素材"，
# 但不该改写记录本身。所以这里只改语气与**候选顺序**，一个事实字都不动。
MASK_SWITCH = "speech.mask"
SELECT_SWITCH = "lang.select"

_MASK_MAP = (("太好了", "还行"), ("真棒", "不错"), ("太糟了", "不太好"),
             ("糟透了", "不太顺"), ("高兴极了", "还算平稳"),
             ("气死了", "有点不顺"), ("！！", "。"), ("!!", "。"),
             ("哈哈", "嗯"))


def mask_on(k) -> bool:
    return str(k.kv_get(MASK_SWITCH) or "0") == "1"


def neutralize(text: str) -> str:
    """展示规则：把强评价词/感叹降成中性说法（事实不变）。"""
    out = text or ""
    for a, b in _MASK_MAP:
        out = out.replace(a, b)
    out = re.sub(r"([。！？])\1+", r"\1", out)
    return out


def select_order(k, cands: list) -> list:
    """效价选材先验：高效价优先语感偏亮的构式。只排序，不过滤。

    开关 lang.select 默认 0（关闭时原序返回——换说法逐位同旧）。
    """
    if str(k.kv_get(SELECT_SWITCH) or "0") != "1":
        return cands
    try:
        mv = float((k.mood() or {}).get("valence") or 0.0)
        return sorted(
            cands,
            key=lambda c: abs(float((c.get("affect") or {}).get("v") or 0.0) - mv))
    except Exception:
        return cands


def affect_shape(k, r: dict, mood: dict | None = None) -> dict:
    """让**同一件事**在不同状态下说法不同——不改内容，只改小句与标点。

    对应方案 §4.4.7 的表：
      · 唤醒高 → 小句更短、更多感叹（旧的 `_style` 用「截断」，会丢内容，这里
        改成**拆句**：一个逗号变句号，字一个不少）；
      · 唤醒低 + 效价负 → 话尾拖尾（省略号），句数变少；
      · 效价只影响选材与极性，不在这里动（那属于 L4 的选材先验）。

    这是「变短」不是「截断」——A6 的教训：自我类回答被砍成同一句，
    正是因为用截断冒充情绪。这里零内容损失，所以可以放心开。
    """
    if not affect_on(k) or not isinstance(r, dict):
        return r
    if r.get("kind") not in ("recall", "compose", "none", "count", "order",
                             "market", "money", "books", "self"):
        return r
    text = (r.get("reply") or "").strip()
    if len(text) < 10:
        return r
    m = mood if mood is not None else k.mood()
    try:
        v = float(m.get("valence") or 0.0)
        a = float(m.get("arousal") or 0.0)
    except (TypeError, ValueError):
        return r
    body = text.rstrip("。！？…")
    tail = text[len(body):]
    if a >= 0.55 and v >= -0.25:
        # 高唤醒 + 非负：兴奋 → 拆句 + 感叹。**零内容损失**。
        parts = [p for p in re.split(r"[，,]", body) if p.strip()]
        if len(parts) >= 2:
            body = "。".join(parts)
        out_text = body + "！"
        tag = "arousal_high"
        why = "高唤醒：拆成短句、句末感叹；内容一个不丢"
    elif a >= 0.55 and v < -0.25:
        # 高唤醒 + 负效价：焦虑/愤怒 → **短陈述**，句号收尾，不感叹。
        # 这一档 2026-11-27 实测补上：他上线时正是 a=0.729 / v=-0.497，
        # 旧规则两头都不沾，情绪对语言完全没作用。方案 §4.4.7「愤怒 → 短陈述」。
        parts = [p for p in re.split(r"[，,]", body) if p.strip()]
        if len(parts) >= 2:
            body = "。".join(parts[:2])
        out_text = body + "。"
        tag = "tense"
        why = "焦虑/愤怒：短陈述，句号收尾；省掉尾段，核心事实保留"
    elif a <= 0.30 and v <= -0.20:
        # 低唤醒 + 负效价：话短，尾段省略。**有内容省略**（这是设计，不是 bug）：
        # 低落的人不会把所有细节讲完；核心事实留在第一段，依据仍在 basis 里可查。
        parts = [p for p in re.split(r"[，,]", body) if p.strip()]
        if len(parts) >= 3:
            body = "，".join(parts[:2])
        out_text = body + "……"
        tag = "flat_low"
        why = "低落：话短，尾段省略；核心事实保留，依据仍可查"
    else:
        return r
    if out_text == text:
        return r
    out = dict(r)
    out["reply"] = out_text
    out["affect"] = {"felt": {"v": round(v, 3), "a": round(a, 3)},
                     "expressed": tag, "mask": 0.0, "why": why}
    return out


# ── 措辞用的极性（只用于组织回答，不参与理解）──────────────
# 为什么需要：问「你开心吗」和「你难过吗」，不能给同一句回答。
# 要知道「开心」是正向、「难过」是负向，才能答「说不上开心」/「是，有点难过」。
# 这张表**只在这一处使用**，不参与任何识别、检索或判断——
# 它是措辞层的工具，不是语言能力的 DNA（方案 §4.4.1 原则 3 的边界）。
POS_WORDS = ("开心", "高兴", "快乐", "舒服", "轻松", "满足", "兴奋")
NEG_WORDS = ("难过", "伤心", "焦虑", "害怕", "压力", "孤独", "委屈",
             "烦", "紧张", "失落", "沮丧", "生气", "痛苦", "累")


def word_polarity(word: str) -> int:
    """+1 正向 / -1 负向 / 0 不知道。"""
    w = word or ""
    if any(x in w for x in POS_WORDS):
        return 1
    if any(x in w for x in NEG_WORDS):
        return -1
    return 0


def observe(k, question: str, r: dict, *, ms: float | None = None) -> None:
    """记一条 lang_reply：路由、模板指纹、是否逐字、依据数、时延。

    L0 的目的：让「固定开场白占比」「第 3 次起逐字重放率」这些指标
    可以被**算出来**，而不是靠读代码猜。
    """
    if not isinstance(r, dict):
        return
    try:
        reply = r.get("reply") or ""
        func = func_chars(k)
        form, fills = skeleton(reply[:60], func)
        k._journal("lang_reply", "kv", None, after={
            "kind": r.get("kind") or "",
            "route": r.get("route") or r.get("kind") or "",
            "form": form[:60],
            "slots": len(fills),
            "len": len(reply),
            "basis": len(r.get("basis") or []),
            "cached": bool(r.get("cached")),
            "reworded": r.get("style") == "reworded",
            "ms": round(ms, 1) if ms else None,
            "q": (question or "")[:24],
        })
    except Exception:
        pass
