"""读书与说话之间缺的那一段（2026-11-26）。

设计立场（与 frames_lang 同一条原则）：
  **句子是新的，成分全有据。**

  · ingest：书按句入库——他"读一句是一句"，每句带书名出处。
    此前一本书 3700 字作为一整条记忆吞进去，构式挖掘和检索都吃不到句级
    材料——读了等于没读。现在逐句入库（encode 的 duplicate 门会自然去重）。
  · weave：回答时取相关的几句、各取**一个短片段**（逐字来自书句，不改写），
    用连接词缝成一句新话。缝的方式是新的——这就是组句；片段有出处。
  · 零 LLM、零伪造：取不到书句就返回 None，调用方降级逐条引用。
"""
from __future__ import annotations

import os
import re
from collections import Counter

def _default_books_dir() -> str:
    """环境变量优先；没有就看看服务器目录；再没有用仓库自带的那几本。

    为什么要有仓库回落：本机跑测试/演练时 <BRAIN_HOME>/books 不存在，
    写死绝对路径等于永远读不到书——自举就从"没书"开始。
    """
    env = os.environ.get("BOOKS_DIR")
    if env:
        return env
    if os.path.isdir("<BRAIN_HOME>/books"):
        return "<BRAIN_HOME>/books"
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, "deploy", "books")


BOOKS_DIR = _default_books_dir()
MAX_INGEST = 80          # 一次最多吞多少句（防一次读爆记忆）
MIN_SENT = 8             # 太短的句不成材料
MAX_SENT = 70
PIECE_MAX = 24           # 编织片段上限（字）
GAP_TOP = 40             # 缺口按"书里前 40 个概念"算，value = 缺口/40


def shelf() -> list[dict]:
    out = []
    try:
        for fn in sorted(os.listdir(BOOKS_DIR)):
            if not fn.endswith(".md"):
                continue
            path = os.path.join(BOOKS_DIR, fn)
            text = open(path, encoding="utf-8").read()
            lines = text.splitlines()
            title = lines[0].lstrip("# ").strip() if lines else fn[:-3]
            out.append({"id": fn[:-3], "title": title, "text": text})
    except Exception:
        pass
    return out


def _clean_line(ln: str) -> str:
    ln = re.sub(r"\*+", "", ln)          # 加粗标记
    ln = re.sub(r"^\s*[-*]\s*", "", ln)  # 列表符
    return ln.strip()


def split_sentences(text: str) -> list[str]:
    sents = []
    title_line = None
    for i, para in enumerate(text.splitlines()):
        if para.lstrip().startswith("#"):
            if i == 0:
                title_line = para.lstrip().lstrip("#").strip()
            continue                       # 标题不进句库
        para = _clean_line(para)
        if not para:
            continue
        for s in re.split(r"(?<=[。！？；])", para):
            s = s.strip()
            if MIN_SENT <= len(s) <= MAX_SENT and s != title_line:
                sents.append(s)
    return sents[:MAX_INGEST]


def has_read(k, title: str) -> bool:
    """这本书他翻过没有（库里有没有它的句级材料）。"""
    return _has_read(k, title)


def _has_read(k, title: str) -> bool:
    try:
        row = k.db.execute(
            "SELECT 1 FROM raw WHERE deleted_at IS NULL AND body LIKE ? LIMIT 1",
            (f"《{title}%",)).fetchone()
        return bool(row)
    except Exception:
        return False


def ingest(k, book_id: str) -> dict | None:
    """一本书按句入库。返回 {title, new, total, sentences}；没这本书返回 None。"""
    book = None
    for b in shelf():
        if b["id"] == book_id:
            book = b
            break
    if not book:
        return None
    sents = split_sentences(book["text"])
    ids = []
    try:
        before = k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL AND body LIKE ?",
            (f"《{book['title']}%",)).fetchone()[0]
    except Exception:
        before = 0
    for s in sents:
        body = f"《{book['title']}》{s}"
        try:
            rid = k.encode(body, source="self", gate=False, voice="quoted")
            if rid:
                ids.append(rid)
        except Exception:
            pass
    try:
        after = k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL AND body LIKE ?",
            (f"《{book['title']}%",)).fetchone()[0]
    except Exception:
        after = before
    new = max(0, after - before)          # 真新增：重读=0（encode 去重）
    # 通用语义经验（2026-12-06，用户要求）：读书也是一种"场景"，学到的东西
    # 要能换个场景用。此前读 100 本书，经验账本一条都不记——只有游戏有经验。
    # 记到世界无关的语义键 `read|book` 上：读到新东西=有用（True），
    # 全是重复=没学到（False）。
    try:
        from . import semantic as _sem
        _sem.record(k, _sem.cog_key("read", "book"), new > 0)
    except Exception:                                      # noqa: BLE001
        pass
    # A2 因果对（2026-11-28）：入库时把**相邻句**的显式因果/转折存成边——
    # 「为什么不熬夜」的答案在两句话的关系里，单句扫描看不到。
    # 开关 cause.on 默认 0；关闭时这一步不存在（逐位同旧）。
    _edges = None
    try:
        from . import cause_pairs as _cp
        if new > 0:
            _edges = _cp.mine_book(k, book["title"], sents)
    except Exception as _e:                                  # noqa: BLE001
        try:
            k._journal("cause_mine_err", "kv", None,
                       after={"err": f"{type(_e).__name__}: {_e}"[:80]})
        except Exception:
            pass
    try:
        k._journal("book_ingest", "kv", None,
                   after={"book": book["title"], "sentences": len(sents),
                          "new": new})
    except Exception:
        pass
    # 读后想一想（2026-11-27）：以前「读=存」，书里的词和他做过的事
    # 从不见面。现在读完必须留三样东西：主题词、读后感、gap——
    # 全是形式层与账本的对照，不是假装理解了文义。
    _ref = None
    if new > 0 and ids:
        try:
            _ref = reflect(k, book["title"], ids)
        except Exception:
            _ref = None
    return {"id": book["id"], "title": book["title"],
            "new": new, "total": len(sents), "ids": ids,
            "reflection": _ref, "causal_edges": _edges}


def reflect(k, title: str, ids: list) -> dict | None:
    """读后想一想（形式层，不是假装理解文义）。

    三样产物，全部可核对：
      · themes   —— 全书内容词 top（他「看到最多」的词）
      · read_note —— 读后感记忆（source='self'，与他的生活域对照）
      · gaps     —— 书里高频、但他的经历里**从未出现**过的词
                    （好奇心的目标，喂给 choose_by_gap 选下一本书）

    gap 的判定是诚实的：只在「他自己的全部记录里搜不到」时才算没碰过。
    """
    try:
        from . import lang as _lang
        from . import lexicon as _lx
        from collections import Counter as _C
        rows = []
        for rid in (ids or [])[:200]:
            r = k.db.execute("SELECT body FROM raw WHERE id=?",
                             (str(rid),)).fetchone()
            if r and r["body"]:
                b_ = r["body"]
                # 剥《书名》前缀：不然书名里的字霸占主题词（实测「测试/试书」）
                if b_.startswith("《"):
                    e_ = b_.find("》")
                    if e_ >= 0:
                        b_ = b_[e_ + 1:]
                rows.append(b_)
        if len(rows) < 3:
            return None
        text = " ".join(rows)
        terms = [t for t in _lx.content_terms(text, weak=False)
                 if len(t) >= 2 and not t.isdigit()]
        if not terms:
            return None
        cnt = _C(terms)
        top = [w for w, _ in cnt.most_common(12)]

        def _pick(ws, n):
            """相邻 bigram 共享字（止损/损不）不重复展示。"""
            out = []
            for w in ws:
                if all(not (set(w) & set(x)) for x in out):
                    out.append(w)
                if len(out) >= n:
                    break
            return out

        themes = _pick(top, 3)
        # 关键句：内容词最多的一句——引用原句比罗列碎片更能说明「读了什么」
        key_line = ""
        if rows:
            best_r = max(rows, key=lambda r: len(_lx.content_terms(r)))
            key_line = best_r[:44]
        # 与他生活的重合：域签名（lang 的分布归纳，不写词表）
        sig = _lang.domain_signature(k)
        rel = _pick([w for w in top if any(ch in sig for ch in w)], 2)
        rel_set = set(rel)
        # gap 与 rel 互斥：同一个词不能既「有关」又「没碰过」（实测自相矛盾）
        gaps = []
        for w in top:
            if w in rel_set:
                continue
            n = k.db.execute(
                "SELECT count(*) FROM raw WHERE deleted_at IS NULL "
                "AND body NOT LIKE '《%' AND body LIKE ? LIMIT 1",
                (f"%{w}%",)).fetchone()[0]
            if not n:
                gaps.append(w)
            if len(gaps) >= 2:
                break
        gaps = _pick(gaps, 2)
        rel_txt = ("、".join(rel) if rel
                   else "这本书的内容和我做过的事还接不上")
        gap_txt = ("、".join(gaps) if gaps else "——书里的词我都碰过")
        # 读后自问自答（2026-11-28 补齐）：对每个相关主题词**反查自己的经历**
        # ——「书里说 X，我自己做过类似的事吗？」命中就写出对照（双来源），
        # 没命中就进 gap。这就是理解检查的问答环节。
        quiz = []
        for w in rel:
            try:
                m = k.db.execute(
                    "SELECT id, body FROM raw WHERE deleted_at IS NULL "
                    "AND source='self' AND body NOT LIKE '《%' "
                    "AND body NOT LIKE '读完《%' AND body LIKE ? "
                    "ORDER BY id DESC LIMIT 1", (f"%{w}%",)).fetchone()
            except Exception:
                m = None
            if m:
                m_ = m["body"][:36]
                quiz.append(f"「{w}」——我自己经历过：{m_}。")
                k._journal("reading_quiz", "raw", m["id"],
                           after={"term": w, "book": title, "answer": "hit"})
            else:
                quiz.append(f"「{w}」——我自己还没经历过，记下了。")
                k._journal("reading_quiz", "kv", None,
                           after={"term": w, "book": title, "answer": "gap"})
        quiz_txt = " ".join(quiz[:2])
        note = (f"读完《{title}》：主要讲{themes[0] if themes else '……'}这类事。"
                f"最记得的一句：「{key_line}」。"
                f"和我有关的：{rel_txt}。还没碰过的：{gap_txt}。"
                f"自问自答：{quiz_txt}")
        rid = k.encode(note, source="self", gate=False)
        k._journal("book_reflect", "kv", None,
                   after={"book": title, "themes": top[:6],
                          "gaps": gaps[:4], "note_id": rid})
        return {"themes": top[:6], "gaps": gaps[:4], "note_id": rid}
    except Exception:
        return None


def ensure_seeded(k, *, max_books: int = 1) -> dict:
    """书架非空、库里还没有任何书句时，自己翻开第一本（自举的一环）。

    幂等：只要库里出现任何《 开头的句子就什么都不做——夜班每晚跑也不会
    把书架重复吞一遍。没人下指令时，这一步让"他去读书"不需要被安排。
    """
    books = shelf()
    if not books:
        return {"skipped": "书架空"}
    try:
        n = k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL AND body LIKE '《%'"
        ).fetchone()[0]
    except Exception as e:                                  # noqa: BLE001
        return {"skipped": f"查询失败：{str(e)[:40]}"}
    if n:
        return {"skipped": "库里已有书句"}
    done = []
    for b in books[:max(1, int(max_books))]:
        r = ingest(k, b["id"])
        if r and r.get("new"):
            done.append(r["title"])
    if not done:
        return {"skipped": "没有可入库的新句"}
    return {"ingested": len(done), "book": done[0], "books": done}


def read_fresh(k) -> dict | None:
    """他自己选：先按知识缺口翻，其次没读过的那本，都读过就重翻最早的。

    缺口是通用机制（信息缺口理论）：身份立起来之后，"我还缺什么"由
    「书里有、记忆里没有的概念」定义——换任何书/任何领域都成立。
    """
    books = shelf()
    if not books:
        return None
    try:
        bid = choose_by_gap(k)
    except Exception:
        bid = None
    if bid:
        return ingest(k, bid)
    for b in books:                       # 没读过的优先
        if not _has_read(k, b["title"]):
            return ingest(k, b["id"])
    return ingest(k, books[0]["id"])      # 都读过：重读第一本


def _concept_counts(text: str) -> Counter:
    """中文 2-4 字滑窗 + 英文整词，过 lexicon 的 STOP/WEAK 过滤。

    为什么不用 tokenize 的 bigram：缺口要的是"概念"（止损、期望值、概率），
    bigram 只有两字，抓不到三字行业词；2-4 字滑窗是零词典下最诚实的近似。
    """
    from . import lexicon as lex
    from .util import CJK, SEG
    out: Counter = Counter()
    for seg in SEG.findall(text or ""):
        if not CJK.match(seg):
            w = seg.lower()
            if len(w) >= 3 and lex.is_content(w):
                out[w] += 1
            continue
        L = len(seg)
        for n in (2, 3, 4):
            for i in range(L - n + 1):
                t = seg[i:i + n]
                if not lex.is_content(t):
                    continue
                if t in lex.STOP_TERMS or t in lex.WEAK_TERMS:
                    continue
                # 首尾贴停用字 = 切词残片（"的速""于排"），不是概念
                if t[0] in lex.STOP_CHARS or t[-1] in lex.STOP_CHARS:
                    continue
                out[t] += 1
    return out


def _memory_count(k) -> Counter:
    """他自己**经历过**的概念频次（不含书里的句子、不含读后感）。

    2026-12-10 线上实测（P0③）：`gap()` 在生产恒为 None，微目标 learn 因此
    永不生成。根因是这里把书句也当成了他的记忆——`ingest` 逐句入库，书里
    出现的每个词都能在 raw 里数到，于是「书里有、记忆里没有」永远为空。
    读一句不等于弄懂：书句是**材料**，不是他的经历。读后感同理，它把书里
    的词又复述了一遍。只有他自己写下的话（含「我把「X」弄明白一点」）才算。
    """
    try:
        rows = k.db.execute(
            "SELECT body FROM raw WHERE deleted_at IS NULL "
            "AND body NOT LIKE '《%' AND body NOT LIKE '读完《%'").fetchall()
    except Exception:
        return Counter()
    out: Counter = Counter()
    for r in rows:
        out.update(_concept_counts(r["body"] or ""))
    return out


def gap(k, limit: int = 8, book: str | None = None) -> dict | None:
    """以谋生活动为锚的"我还缺什么"。

    1) 谋生节点不存在 → None（身份未立，谈不上缺口）
    2) 每本书的正文切概念（2-4 字滑窗，过 STOP/WEAK），取该书前 GAP_TOP
    3) 记忆里的概念 = 他自己的记录（不含书句/读后感，见 `_memory_count`）
    4) 该书的缺口 = 书里高频而记忆里频次为 0 或极低的概念
    5) value = 该书缺口数 / min(GAP_TOP, 该书概念数)；选缺口占比最高的书

    为什么按书算而不跨书聚合（2026-12-10 修）：跨书聚合时，红警/交易这类
    他天天在用的词会顶满前 40，西游/寓言里真正没碰过的概念被挤出去——
    实测聚合口径 value=0.275（低于 0.35 的门），而按书算每本 0.45~0.80。
    "还缺什么"是对**一本书**说的，分母也该是这本书。

    返回 {"book_id","book_title","concept","value","missing":[top5]}；
    书架空/没有缺口 → None。`book` 给定只算这一本（"我正在读的这本还缺什么"）。
    """
    try:
        from . import self_model
        if self_model.livelihood(k) is None:
            return None                   # 身份未立，不硬造缺口
    except Exception:
        return None
    books = shelf()
    if book:
        books = [b for b in books if b["id"] == book]
    if not books:
        return None
    try:
        mem = _memory_count(k)
        best = None
        best_key = (-1.0, -1)
        for b in books:
            cc = _concept_counts(b["text"])
            cand = [t for t, _ in cc.most_common()][:GAP_TOP]
            if not cand:
                continue
            # "极低" = 0，或不到书里频次的 1/10（只在别处顺带见过不算掌握）
            missing = [t for t in cand
                       if mem.get(t, 0) == 0
                       or mem.get(t, 0) <= max(1, cc[t] // 10)]
            if not missing:
                continue
            value = min(1.0, len(missing) / min(GAP_TOP, len(cand)))
            key = (round(value, 6), len(missing))
            if key > best_key:
                best, best_key = (b, missing, value), key
        if best is None:
            return None
        b, missing, value = best
        # 优先挑"从没碰过"的（mem=0）；只在他处顺带见过的放后面——
        # 否则高频词会因为他学了两三次还没过阈值而被反复追着学。
        concept = next((t for t in missing if mem.get(t, 0) == 0), missing[0])
        return {"book_id": b["id"], "book_title": b["title"],
                "concept": concept, "value": round(value, 3),
                "missing": missing[:max(1, min(5, limit))],
                "n_missing": len(missing)}
    except Exception:
        return None


def choose_by_gap(k) -> str | None:
    """read_fresh 的选书偏好：缺口指向的书没读过 → 先读它；否则 None。"""
    try:
        g = gap(k)
    except Exception:
        return None
    if not g or not g.get("book_id"):
        return None
    if _has_read(k, g["book_title"]):
        return None                       # 读过了：沿用原顺序（换一本）
    return g["book_id"]


def _piece(sentence: str) -> str:
    """从书句里取一个短片段（逐字，不改写）：第一小句；太短就整句截断。"""
    body = re.sub(r"^《[^》]+》", "", sentence or "").strip()
    for part in re.split(r"[，。；！？、]", body):
        part = part.strip(" \"'“”「」『』—…")
        if len(part) >= 6:
            return part[:PIECE_MAX]
    return body[:PIECE_MAX] if body else ""


def pick(k, query: str, n: int = 3, book: str | None = None) -> list[dict]:
    """与 query 最相关的书句（embedding 检索自然命中）。

    先一本一句（广度）；不够 n 句再从同书补——读后感要能连说几句。"""
    try:
        # 深池：记忆库每小时新增上百条，16 条太浅——书句会被日常流水挤出去
        rows = k.recall(query or "书", k=max(80, n * 20), log=False)
    except Exception:
        return []
    import re as _re
    _DROP = {"什么", "怎么", "哪个", "哪些", "多少", "说说", "自己", "关系",
             "的话", "我的", "你的", "还是", "重要", "讲究", "觉得", "到底",
             "应该", "如何", "之间", "这个", "那个", "一个", "可以", "知道"}
    _qs = {t for t in _re.findall(r"[\u4e00-\u9fff]{2}", query or "")
           if t not in _DROP}
    cand = []
    for r in rows:
        m = re.match(r"^《([^》]+)》(.+)$", (r.get("body") or ""))
        if m and len(m.group(2)) >= MIN_SENT:
            if book and book not in m.group(1):
                continue                  # 指定了书就别混别本
            sent = m.group(2)
            hit = sum(1 for t in _qs if t in sent)         # 问什么挑什么
            cand.append({"id": r.get("id"), "book": m.group(1),
                         "sentence": sent, "kw": hit,
                         "score": round(float(r.get("score") or 0) + 0.1 * hit, 4)})
    # 有命中关键词的句子优先（仍按分数排），避免"问止损答记录"
    if any(c.get("kw") for c in cand):
        cand = [c for c in cand if c.get("kw")]   # 只答问到的；凑不够宁可不组句

    out, seen_books, seen_ids = [], set(), set()
    for c in cand:                        # 第一遍：一本一句
        if c["book"] in seen_books:
            continue
        seen_books.add(c["book"]); seen_ids.add(c["id"])
        out.append(c)
        if len(out) >= n:
            return out
    for c in cand:                        # 第二遍：同书补足
        if c["id"] in seen_ids:
            continue
        seen_ids.add(c["id"])
        out.append(c)
        if len(out) >= n:
            break
    return out


def _pick_from_hits(hits: list[dict], n: int) -> list[dict]:
    picked, seen_books, seen_ids = [], set(), set()
    for h in hits:                        # 一本一句优先
        m = re.match(r"^《([^》]+)》(.+)$", h.get("body") or "")
        if m and m.group(1) not in seen_books:
            seen_books.add(m.group(1)); seen_ids.add(h.get("id"))
            picked.append({"id": h.get("id"), "book": m.group(1),
                           "sentence": m.group(2)})
        if len(picked) >= n:
            return picked
    for h in hits:                        # 同书补足
        m = re.match(r"^《([^》]+)》(.+)$", h.get("body") or "")
        if m and h.get("id") not in seen_ids:
            seen_ids.add(h.get("id"))
            picked.append({"id": h.get("id"), "book": m.group(1),
                           "sentence": m.group(2)})
        if len(picked) >= n:
            break
    return picked


def match_title(k, text: str) -> str | None:
    """问句里提到了书架上的哪本书。

    书名是**图书馆的词汇**，不是心智的（2026-11-26 收口）：voice 以前把
    几个书名写死在分支里，其中一个还带世界词——现在统一来这里问。
    """
    t = text or ""
    if not t:
        return None
    for b in shelf():
        title = str(b.get("title") or "")
        if not title:
            continue
        bare = title.split("（")[0].strip()
        for cand in (title, bare):
            if cand and cand in t:
                return cand
    return None


def weave(k, query: str, hits: list[dict] | None = None,
          max_pieces: int = 3, book: str | None = None) -> dict | None:
    """把相关的书句缝成一句新话。句子是新的，片段全有据。

    hits 给定时直接用（省一次检索）；否则自己挑。
    取不到书句 → None（调用方降级）。
    """
    if hits:
        picked = _pick_from_hits(hits, max_pieces)
        if book:
            picked = [p for p in picked if book in p["book"]]
    else:
        picked = pick(k, query, max_pieces, book=book)
    if not picked:
        return None
    pieces = []
    for p in picked:
        piece = _piece(p["sentence"])
        if piece and piece not in pieces:
            pieces.append(piece)
    if len(pieces) < 2:
        return None                        # 一片不成"组句"
    say = "；".join(pieces[:max_pieces]) + "。"
    return {"say": say,
            "basis": [{"id": p["id"], "book": p["book"]} for p in picked],
            "books": [p["book"] for p in picked]}
