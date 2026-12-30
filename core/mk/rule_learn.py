"""从名字到会下（2026-12-06）—— 上网找规则 → 编译成卡 → 验证 → 可以下。

这是用户命题的最小闭环：
    只告诉他“这是围棋”，不注入任何规则；
    他自己去网上找规则、读、编译成可执行的规则卡，然后真的下起来。

分工
----
- 找：web_browse.search / fetch（真浏览器/维基；测试可注入假搜索）；
- 编译：rule_compile（文本 → 规则卡，通用语义槽）；
- 验证：rule_engine.verify_card（提子/禁自杀/停着/计分探针）；
- 存：rule_card（kv 里的数据，不是围棋代码）；
- 下：worlds/rulecard + game_loop + mind_loop（通用认知层）。

纪律
----
- 不写死任何具体游戏；查询词由名字生成，规则由文本抽取；
- 抽不全就不激活（`missing` 非空/验证失败），如实说“不敢下”；
- 预算：每天最多 `rulecard.learn.daily` 次（默认 4），不无限爬。
"""
from __future__ import annotations

from .util import now
from . import rule_card, rule_compile, rule_engine, web_browse

LEARN_DAY_KEY = "rulecard.learn.count.{day}"
DEFAULT_DAILY = 4


def _queries(name: str) -> list[str]:
    return [f"{name} 规则", f"{name} rules", f"{name} 玩法"]


def _ruleish(title: str) -> int:
    """标题越像“规则页”越先读（0 最好）。"""
    t = str(title or "").lower()
    if any(x in t for x in ("规则", "規則", "rules", "rule", "玩法")):
        return 0
    return 1


def _budget_ok(k) -> tuple[bool, int, int]:
    day = now()[:10]
    try:
        used = int(k.kv_get(LEARN_DAY_KEY.format(day=day)) or 0)
    except (TypeError, ValueError):
        used = 0
    try:
        limit = int(k.kv_get("rulecard.learn.daily") or DEFAULT_DAILY)
    except (TypeError, ValueError):
        limit = DEFAULT_DAILY
    return used < limit, used, limit


def _bump(k) -> None:
    day = now()[:10]
    try:
        used = int(k.kv_get(LEARN_DAY_KEY.format(day=day)) or 0)
    except (TypeError, ValueError):
        used = 0
    k.kv_set(LEARN_DAY_KEY.format(day=day), str(used + 1))


def _reply_card(card: dict) -> str:
    from . import rule_compile as rc
    return rc.explain(card)


def _default_search(k, q: str, limit: int = 3, lang: str | None = None):
    """优先真浏览器（维基 API 常对 urllib 限流），失败再回 urllib。"""
    return web_browse.search_browser_first(k, q, limit=limit, lang=lang)


def _default_fetch(url: str) -> str:
    """真浏览器优先；失败再走 urllib/API。"""
    return web_browse.fetch_browser_first(url, timeout=25)


def learn_game(k, name: str, *, queries: list[str] | None = None,
               search_fn=None, fetch_fn=None, max_pages: int = 3,
               force: bool = False) -> dict:
    """名字 → 上网找 → 编译 → 验证 → 存卡/激活。"""
    name = str(name or "").strip()
    if not name:
        return {"ok": False, "stage": "name",
                "reply": "要学哪个游戏？给我一个名字就行。"}
    known = rule_card.get_card(k, name)
    if known is not None and not force:
        bad = rule_card.validate(known)
        ver = (known.get("verify") or {})
        if not bad and ver.get("ok") is True:
            rule_card.activate(k, name)
            return {"ok": True, "stage": "known", "card": known,
                    "reply": f"我会下{name}了：{_reply_card(known)}。"
                             f"要下就说「下{name}」。"}

    ok, used, limit = _budget_ok(k)
    if not ok:
        return {"ok": False, "stage": "budget",
                "reply": f"今天已经上网学了 {used}/{limit} 次，明天再学。"}

    qs = [str(q) for q in (queries or _queries(name)) if str(q).strip()][:3]
    texts, urls, tried, seen = [], [], [], set()
    searcher = search_fn or _default_search
    fetcher = fetch_fn or _default_fetch
    per_q: list[list[dict]] = []
    for q in qs[:3]:
        tried.append(q)
        try:
            results = searcher(k, q, limit=3)
        except Exception as e:                          # noqa: BLE001
            results = []
            k._journal("rule_learn_err", "kv", None,
                       after={"q": q, "err": f"{type(e).__name__}: {e}"[:120]})
        if not results and search_fn is None and any(
                "\u4e00" <= ch <= "\u9fa5" for ch in name):
            try:                                        # 中文名 → 英文规则页
                results = _default_search(k, f"{name} rules", limit=3,
                                          lang="en")
            except Exception:                           # noqa: BLE001
                results = []
        per_q.append(sorted(results or [],
                            key=lambda r: _ruleish(r.get("title"))))
    # 中文名：额外用英文搜一次 "rules"（维基的 Rules of Go 这类页面更全）。
    if search_fn is None and any("\u4e00" <= ch <= "\u9fa5" for ch in name):
        try:
            en = _default_search(k, f"{name} rules", limit=3, lang="en")
            if en:
                per_q.insert(0, sorted(en,
                                       key=lambda r: _ruleish(r.get("title"))))
        except Exception:                               # noqa: BLE001
            pass
    # 交错取：先每个查询的第一条，再第二条——避免第一个查询占满名额。
    ordered: list[dict] = []
    for rank in range(3):
        for lst in per_q:
            if rank < len(lst):
                ordered.append(lst[rank])
    for r in ordered:
        if len(texts) >= max(2, min(3, int(max_pages))):
            break
        url = str((r or {}).get("url") or "")
        if not url or url in seen:
            continue
        seen.add(url)
        try:
            txt = fetcher(url) or ""
        except Exception:                               # noqa: BLE001
            txt = ""
        raw = txt.strip()
        # 错误页/限流页不是规则：统一走 web_browse.is_error_page 拦截；
        # 真网络抓取还需满足最小正文长度（注入 fetch_fn 保留短离线语料）。
        if web_browse.is_error_page(raw) or (
                fetch_fn is None and (
                    len(raw) < 200 or raw[:40].lower().startswith("error"))):
            if fetch_fn is None:
                web_browse.record_external_visit(
                    k, goal=f"rule:{name}", query=qs[0], url=url,
                    title=str((r or {}).get("title") or name),
                    status="unreachable", chars=0)
            continue
        if fetch_fn is None:
            web_browse.record_external_visit(
                k, goal=f"rule:{name}", query=qs[0], url=url,
                title=str((r or {}).get("title") or name),
                status="ok", chars=len(raw))
        # 编译要完整句子，不先做相关性裁剪（规则句往往不含查询词）
        texts.append(raw[:20000])
        urls.append(url)
    if not texts:
        _bump(k)
        # 查不到也是经验（"这次上网白跑了"）——只记好结果会让语义账本
        # 系统性高估"上网查资料"的用处。
        try:
            from . import semantic as _sem
            _sem.record(k, _sem.cog_key("search", "web"), False)
        except Exception:                                   # noqa: BLE001
            pass
        return {"ok": False, "stage": "search", "queries": tried,
                "reply": f"我搜了「{name}」，但没打开能读的页面。"
                         f"可以再给我一句规则，或者稍后再试。"}

    text = "\n".join(texts)
    card = rule_compile.compile_rules(name, text, sources=urls, queries=tried)
    # 多来源互相矛盾（2026-12-06）：一页说禁自杀、另一页说允许自杀 —— 这就是
    # 他"自己发现不懂"的时刻。每页单独编译，只在**核心槽**上找冲突，
    # 冲突的槽进 `missing`（不敢当作已知），并把分歧原文记进卡里。
    if len(texts) >= 2:
        try:
            from . import rule_review
            conflict = rule_review.find_conflicts(
                [rule_compile.compile_rules(name, t) for t in texts])
        except Exception:                                   # noqa: BLE001
            conflict = {}
        if conflict:
            card["missing"] = sorted(set(card.get("missing") or [])
                                     | set(conflict))
            card["conflicts"] = conflict
    card = rule_card.save_card(k, card)
    verify = rule_engine.verify_card(card)
    card["verify"] = verify
    card = rule_card.save_card(k, card)
    bad = rule_card.validate(card)
    playable = (not bad) and bool(verify.get("ok"))
    if playable:
        rule_card.activate(k, name)
    try:
        k.encode(
            f"我上网查了{name}的规则（{('、'.join(urls[:2])) or '网页'}）："
            f"{rule_compile.explain(card)}。"
            + ("" if playable else f" 还有没抽全的：{'、'.join(card['missing'])}。"),
            source="web", gate=False)
    except Exception:                                   # noqa: BLE001
        pass
    _bump(k)
    # 通用语义经验（2026-12-06）：上网查资料也是一种场景，学到的东西要能
    # 换个场景用。记到世界无关的语义键 `search|web`：查到能用的规则=有用。
    try:
        from . import semantic as _sem
        _sem.record(k, _sem.cog_key("search", "web"), playable)
    except Exception:                                   # noqa: BLE001
        pass
    try:
        k._journal("rule_learn", "kv", None, after={
            "name": name, "urls": urls[:4], "queries": tried,
            "confidence": card["confidence"], "missing": card["missing"],
            "playable": playable, "verify": verify.get("ok"),
            "failed": verify.get("failed")})
    except Exception:                                   # noqa: BLE001
        pass
    if playable:
        reply = (f"我自己上网查到了{name}的规则：{_reply_card(card)}。"
                 f"来源：{urls[0] if urls else '网页'}。要下就说「下{name}」。")
    elif card.get("conflicts"):
        # 来源打架：如实说"我读到两种说法"，不挑一个当事实
        parts = []
        for slot, vals in list(card["conflicts"].items())[:3]:
            parts.append(f"{slot}={'/'.join(str(v) for v in vals)}")
        reply = (f"我读了{name}的{len(texts)}个页面，但它们说法不一"
                 f"（{'；'.join(parts)}）——这条我没搞懂，不敢下。"
                 f"你能告诉我哪个对吗？或者我换个来源再查。")
    else:
        missing = "、".join(card["missing"][:5]) or "关键规则"
        reply = (f"我读了{name}的页面，但关键规则没抽全（缺：{missing}），"
                 f"现在不敢下——再给我一段规则，或者换个来源。")
    return {"ok": playable, "stage": "playable" if playable else "partial",
            "card": card, "verify": verify, "urls": urls,
            "queries": tried, "reply": reply}


def play(k, name: str | None = None, *, max_plies: int = 40) -> dict:
    """按已学的卡下最多 N 手（自对弈，双方都由同一个大脑决定）。

    走生产真实路径：game_loop → mind_loop → rulecard.apply。
    """
    nm = str(name or rule_card.active_name(k) or "").strip()
    if not nm or rule_card.get_card(k, nm) is None:
        return {"ok": False, "reply": f"我还没学会{nm or '这个游戏'}。"}
    if not rule_card.activate(k, nm):
        return {"ok": False, "reply": f"激活{nm}失败。"}
    from . import cycle, game_loop
    try:
        cx = cycle.Context(k, "game")
    except Exception:                                   # noqa: BLE001
        cx = None
    moves, last = [], {}
    for _ in range(max(1, int(max_plies))):
        try:
            r = game_loop._tick(k, game="rulecard", cx=cx)
        except Exception as e:                          # noqa: BLE001
            return {"ok": False, "reply": f"下到一半出错：{e}"[:160],
                    "moves": moves}
        if r.get("skipped"):
            return {"ok": False, "reply": f"没下起来：{r['skipped']}",
                    "moves": moves}
        moves.append(str(r.get("act") or ""))
        last = r
        if r.get("run_done"):
            break
    done = bool(last.get("run_done"))
    won = last.get("won") if done else None
    tail = "；".join(moves[-10:])
    if done:
        sc = last.get("game_score") or {}
        try:
            black = sc.get(1, sc.get("1"))
            white = sc.get(2, sc.get("2"))
        except AttributeError:
            black = white = None
        if black is not None and white is not None:
            reply = (f"自对弈结束（{len(moves)} 手）：黑 {black} / 白 {white}。"
                     f"最近着法：{tail}")
        else:
            reply = (f"自对弈结束（{len(moves)} 手）。最近着法：{tail}")
    else:
        reply = f"先下到这里（{len(moves)} 手）：{tail}"
    return {"ok": True, "moves": moves, "done": done, "won": won,
            "last": last, "reply": reply}
