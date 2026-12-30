"""上网学配方/技能（2026-12-06）—— “缺什么就查什么，查完变成步骤”。

分工
----
- 找：minecraft.wiki（真浏览器 API；`web_knowledge.wiki_page`）或注入的
  `fetch_fn`（离线测试）；将来可换 SearXNG/攻略站。
- 读：解析 wiki 的 `Crafting |A1=... |Output=...` 模板——这是**通用配方
  语法**，不是木镐专用。
- 存：`skill_card`（JSON）。
- 验证：至少有材料 + 产出 + 工作台；抽不到就 `missing`，身体不许盲做。
"""
from __future__ import annotations

import re

from . import skill_card, web_browse

_TEMPLATE = re.compile(
    r"[Cc]rafting\s*\|(.*?)(?=\n\s*\n|\n\s*[Cc]rafting\b|\n\s*==|\Z)", re.S)
_KV = re.compile(r"([A-Za-z][A-Za-z0-9]*)\s*=\s*([^|\n]+)")
_GRID = re.compile(r"^[A-C][1-3]$")
_META = {"output", "type", "head", "foot", "shapeless", "fixed",
         "ignoreusage", "amount", "name", "link", "description",
         "nottainted", "tainted"}
DAILY_KEY = "skill.learn.count.{day}"
DEFAULT_DAILY = 8
GUIDE_KEY = "guide.cards"             # {topic: {steps, source, at}}
GUIDE_DAY = "guide.learn.count.{day}"
GUIDE_DAILY = 4
# 攻略里的词 → 动作倾向（只加一点 gain，不决定行为）
_ACTION_WORDS = {
    "mc_chop": ("砍树", "砍木头", "木头", "树"),
    "mc_dig": ("挖矿", "挖石头", "矿石", "镐", "石头"),
    "mc_explore": ("探索", "走", "找", "看看"),
    "mc_chat": ("聊天", "玩家", "说话", "回应"),
}


def _budget_ok(k) -> bool:
    from .util import now as _now
    day = _now()[:10]
    try:
        used = int(k.kv_get(DAILY_KEY.format(day=day)) or 0)
        limit = int(k.kv_get("skill.learn.daily") or DEFAULT_DAILY)
    except (TypeError, ValueError):
        return True
    return used < limit


def _bump(k) -> None:
    from .util import now as _now
    day = _now()[:10]
    try:
        used = int(k.kv_get(DAILY_KEY.format(day=day)) or 0)
    except (TypeError, ValueError):
        used = 0
    k.kv_set(DAILY_KEY.format(day=day), str(used + 1))


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").replace("[[", "")
                  .replace("]]", "").strip())


def _out_parts(raw: str) -> tuple[str, int]:
    s = _clean(raw)
    # 一个模板可能一次列多种木头：`Oak Planks,4; Spruce Planks,4; ...`
    first = s.split(";")[0].strip()
    parts = [p.strip() for p in first.split(",")]
    name = parts[0]
    count = 1
    for p in parts[1:]:
        try:
            count = max(1, int(float(p)))
            break
        except (TypeError, ValueError):
            continue
    return name, count


def parse_crafting_templates(text: str) -> list[dict]:
    """从 wikitext 里抽出所有配方（材料、网格、产出、工作台）。"""
    out = []
    for m in _TEMPLATE.finditer(str(text or "")):
        body = m.group(1)
        pairs = _KV.findall(body)
        if not pairs:
            continue
        # 无序配方：`|Matching Log; Matching Stem; ...`（无等号）
        shapeless_input = ""
        mm = re.search(r"(?:^|\|)\s*(?:Matching|Inputs?)\b\s*([^|\n]+)",
                       body, flags=re.I)
        if mm:
            shapeless_input = mm.group(1).split(";")[0].strip()
        grid, meta = {}, {}
        for key, val in pairs:
            k = key.strip()
            v = _clean(val)
            if not v:
                continue
            if _GRID.match(k):
                grid[k] = v
            elif k.lower() in ("matching", "input", "inputs"):
                # `Matching Log; Matching Stem; ...`：多种输入等价，取第一类
                shapeless_input = v.split(";")[0].strip()
            else:
                meta[k.lower()] = v
        output_raw = meta.get("output") or ""
        if not output_raw:
            continue
        if not grid and shapeless_input:
            grid = {"B2": shapeless_input}       # 无序配方：占一格，随身合成
        if not grid:
            continue
        name, count = _out_parts(output_raw)
        if not name:
            continue
        ing: dict[str, int] = {}
        for pos in sorted(grid):
            nm = grid[pos]
            ing[nm] = ing.get(nm, 0) + 1
        # 2×2 以内 → 随身合成；超了才需要工作台（按占用格子的包围盒判断，
        # 不是按模板摆放位置——模板会把 2×2 配方摆在 B2/B3 等任意角落）。
        rows = {int(p[1]) for p in grid}
        cols = {p[0] for p in grid}
        station = ("crafting_table"
                   if (max(rows) - min(rows) + 1) > 2
                   or (len(cols) > 2) else "inventory")
        out.append({
            "output": {"name": name, "item": skill_card.item_key(name),
                       "count": count},
            "ingredients": [{"name": n, "count": c} for n, c in ing.items()],
            "grid": grid,
            "station": station,
            "shapeless": bool(meta.get("shapeless")),
        })
    return out


def _card_from_recipe(recipe: dict, *, page: str, url: str) -> dict:
    c = skill_card.blank(recipe["output"]["item"], recipe["output"]["name"])
    c["output"] = {"item": recipe["output"]["item"],
                   "count": recipe["output"]["count"]}
    c["ingredients"] = recipe["ingredients"]
    c["grid"] = recipe["grid"]
    c["station"] = recipe["station"]
    c["steps"] = [{"act": "craft", "item": recipe["output"]["item"],
                   "count": recipe["output"]["count"],
                   "station": recipe["station"]}]
    c["source"] = {"page": page, "url": url}
    slots = 3 if recipe["ingredients"] else 0
    c["confidence"] = 1.0 if (slots and c["output"]["item"]) else 0.5
    missing = []
    if not recipe["ingredients"]:
        missing.append("ingredients")
    if not c["output"]["item"]:
        missing.append("output")
    c["missing"] = missing
    return skill_card.normalize(c)


def _ings_text(ings) -> str:
    return "、".join(f"{x.get('count', 1)}×{x.get('name', '')}" for x in ings)


def _match_recipe(recipes: list[dict], key: str) -> dict | None:
    return next((r for r in recipes
                 if skill_card.item_key(r["output"]["name"]) == key), None)


def learn_recipe(k, page: str, *, item: str | None = None,
                 fetch_fn=None, force: bool = False) -> dict:
    """查一个配方页 → 配方卡。page 如 `Wooden_Pickaxe`。"""
    page = str(page or "").strip()
    key = skill_card.item_key(item or page)
    if not page:
        return {"ok": False, "stage": "page", "reply": "要查哪个配方？"}
    known = skill_card.get_card(k, key)
    if known is not None and not force and not skill_card.validate(known):
        return {"ok": True, "stage": "known", "card": known,
                "reply": f"我已经会做{known['title']}了：材料 "
                         f"{_ings_text(known['ingredients'])}。"}
    if fetch_fn is None and not force and not _budget_ok(k):
        return {"ok": False, "stage": "budget",
                "reply": "今天上网学配方的次数用完了，明天再学。"}
    texts: list[str] = []
    url = f"https://minecraft.wiki/w/{page}"
    try:
        if fetch_fn is not None:
            texts = [fetch_fn(page) or ""]
        else:
            from .web_knowledge import wiki_page, wiki_page_section
            full = wiki_page(page, 12000) or ""
            # 大页面（Planks 等）整页 JSON 会被浏览器截断成非法 JSON，
            # 分节取；配方通常在 Obtaining/Crafting 小节。
            if full and not full.lstrip().startswith('{"parse"'):
                texts.append(full)
            if not _match_recipe(parse_crafting_templates("\n".join(texts)),
                                 key):
                for sec in range(1, 9):
                    part = wiki_page_section(page, sec, 6000) or ""
                    if part:
                        texts.append(part)
                    if _match_recipe(
                            parse_crafting_templates("\n".join(texts)), key):
                        break
    except Exception as e:                                  # noqa: BLE001
        k._journal("guide_learn_err", "kv", None,
                   after={"page": page, "err": f"{type(e).__name__}: {e}"[:120]})
    if fetch_fn is None and not force:
        _bump(k)
    text = "\n".join(x for x in texts if x)
    if web_browse.is_error_page(text):
        text = ""
    if not text.strip():
        if fetch_fn is None:
            web_browse.record_external_visit(
                k, goal=f"recipe:{page}", query=page, url=url,
                title=page, status="unreachable", chars=0)
        return {"ok": False, "stage": "fetch",
                "reply": f"我打不开 {page} 的配方页，先不敢猜。"}
    if fetch_fn is None:
        web_browse.record_external_visit(
            k, goal=f"recipe:{page}", query=page, url=url,
            title=page, status="ok", chars=len(text))
    recipes = parse_crafting_templates(text)
    if not recipes:
        return {"ok": False, "stage": "parse",
                "reply": f"页面读到了，但没找到可执行的配方表（{page}）。"}
    pick = _match_recipe(recipes, key)
    if pick is None and item is None:
        pick = recipes[0]
    if pick is None:
        return {"ok": False, "stage": "parse",
                "reply": f"页面里没找到「{key}」的配方（可能叫别的名字）。"}
    card = _card_from_recipe(pick, page=page, url=url)
    card = skill_card.save_card(k, card)
    bad = skill_card.validate(card)
    try:
        k._journal("skill_learn", "kv", None, after={
            "page": page, "item": card["item"], "station": card["station"],
            "ingredients": card["ingredients"], "output": card["output"],
            "ok": not bad})
    except Exception:                                       # noqa: BLE001
        pass
    if bad:
        return {"ok": False, "stage": "partial", "card": card,
                "reply": f"配方没抽全（{'、'.join(bad)}），先不敢做。"}
    return {"ok": True, "stage": "playable", "card": card,
            "reply": (f"我从 minecraft.wiki 学到了{card['title']}："
                      f"{_ings_text(card['ingredients'])}"
                      f" → {card['output']['count']}×{card['title']}"
                      f"（{'工作台' if card['station'] == 'crafting_table' else '随身合成'}）。")}


# ── 非配方类攻略：找攻略 → 提炼步骤 → 只加动作倾向 ─────────────
def _guides(k) -> dict:
    try:
        import json
        d = json.loads(k.kv_get(GUIDE_KEY) or "{}")
        return d if isinstance(d, dict) else {}
    except Exception:                                       # noqa: BLE001
        return {}


def _guide_budget(k) -> bool:
    from .util import now as _now
    day = _now()[:10]
    try:
        used = int(k.kv_get(GUIDE_DAY.format(day=day)) or 0)
        limit = int(k.kv_get("guide.learn.daily") or GUIDE_DAILY)
    except (TypeError, ValueError):
        return True
    return used < limit


def _guide_bump(k) -> None:
    from .util import now as _now
    day = _now()[:10]
    try:
        used = int(k.kv_get(GUIDE_DAY.format(day=day)) or 0)
    except (TypeError, ValueError):
        used = 0
    k.kv_set(GUIDE_DAY.format(day=day), str(used + 1))


def _search_web(k, q: str, limit: int = 3):
    return web_browse.search_browser_first(k, q, limit=limit)


def _fetch_web(url: str) -> str:
    return web_browse.fetch_browser_first(url, timeout=20)


def _steps_from_text(text: str, topic: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?；;])\s*|\n+", str(text or ""))
    out, seen = [], set()
    for s in parts:
        s = re.sub(r"\s+", " ", s).strip(" -·\t")
        if not (8 <= len(s) <= 160) or s in seen:
            continue
        if not any(w in s for w in ("先", "然后", "需要", "做", "挖", "砍",
                                    "放", "合成", "找", "带", "准备", "注意")):
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= 10:
            break
    if not out:
        try:
            out = web_browse.relevant(text, topic, 8)
        except Exception:                                   # noqa: BLE001
            out = []
    return out


def learn_guide(k, topic: str, *, search_fn=None, fetch_fn=None,
                force: bool = False) -> dict:
    """找一份攻略 → 提炼步骤 → 存卡 + 记忆；只给行为一点倾向，不写规则。"""
    topic = str(topic or "").strip()
    if not topic:
        return {"ok": False, "stage": "topic", "reply": "想查哪个攻略？"}
    guides = _guides(k)
    if topic in guides and not force:
        g = guides[topic]
        return {"ok": True, "stage": "known", "guide": g,
                "reply": f"我查过{topic}的攻略：{('；'.join(g.get('steps') or [])[:220])}"}
    if search_fn is None and not force and not _guide_budget(k):
        return {"ok": False, "stage": "budget",
                "reply": "今天查攻略的次数用完了，明天再查。"}
    # 检索词是**通用**的（2026-12-07）：此前写死「我的世界 {topic} 攻略」，
    # 主题换成「围棋」就会搜偏——这是"针对单一场景"的硬编码，违反
    # 「游戏只是一个场景，读书/上网/玩游戏都能学到东西」。查什么就搜什么。
    queries = [f"{topic} 是什么", f"{topic} 入门 怎么学", f"{topic} 指南"]
    texts, urls, tried = [], [], []
    for q in queries[:2]:
        tried.append(q)
        try:
            results = (search_fn or _search_web)(k, q, limit=3)
        except Exception as e:                              # noqa: BLE001
            results = []
            k._journal("guide_learn_err", "kv", None,
                       after={"q": q, "err": f"{type(e).__name__}: {e}"[:120]})
        for r in (results or [])[:2]:
            url = str((r or {}).get("url") or "")
            if not url:
                continue
            try:
                txt = (fetch_fn or _fetch_web)(url) or ""
            except Exception:                               # noqa: BLE001
                txt = ""
            # 错误页/限流页统一拦截；长度门槛只对真实网络生效。
            if web_browse.is_error_page(txt) or (
                    fetch_fn is None and len(txt.strip()) < 200):
                if fetch_fn is None:
                    web_browse.record_external_visit(
                        k, goal=f"guide:{topic}", query=q, url=url,
                        title=str((r or {}).get("title") or topic),
                        status="unreachable", chars=0)
                continue
            if not txt.strip():
                continue
            if fetch_fn is None:
                web_browse.record_external_visit(
                    k, goal=f"guide:{topic}", query=q, url=url,
                    title=str((r or {}).get("title") or topic),
                    status="ok", chars=len(txt))
            texts.append(txt[:16000])
            urls.append(url)
            if len(texts) >= 2:
                break
        if len(texts) >= 2:
            break
    if search_fn is None and not force:
        _guide_bump(k)
    if not texts:
        # 通用语义经验（2026-12-06）：查攻略也是"上网"这个场景，学到的东西
        # 要能换个场景用。查不到就如实记为"这次没用"（只记好结果会让账本
        # 系统性高估上网的用处）。
        try:
            from . import semantic as _sem
            _sem.record(k, _sem.cog_key("search", "web"), False)
        except Exception:                                   # noqa: BLE001
            pass
        return {"ok": False, "stage": "search", "queries": tried,
                "reply": f"我搜了「{topic}」，但没打开能读的页面。"}
    steps = _steps_from_text("\n".join(texts), topic)
    if not steps:
        try:
            from . import semantic as _sem
            _sem.record(k, _sem.cog_key("search", "web"), False)
        except Exception:                                   # noqa: BLE001
            pass
        return {"ok": False, "stage": "parse", "queries": tried,
                "reply": f"页面读到了，但没提炼出可执行的步骤（{topic}）。"}
    try:
        from . import semantic as _sem
        _sem.record(k, _sem.cog_key("search", "web"), True)
    except Exception:                                       # noqa: BLE001
        pass
    guide = {"topic": topic, "steps": steps[:10], "urls": urls[:4],
             "queries": tried, "confidence": 0.6, "at": _now_iso()}
    guides[topic] = guide
    import json
    k.kv_set(GUIDE_KEY, json.dumps(guides, ensure_ascii=False))
    try:
        # 记忆文案不带场景名（2026-12-07）：此前固定写「方块世界攻略（topic）」，
        # 查围棋也会被记成"方块世界"的攻略——场景只是学习发生的地方之一。
        # 仍以「攻略」开头：mind_loop.tutorial_boost 按这个词判"读过攻略"。
        k.encode("攻略（" + topic + "）：" + "；".join(steps[:10]),
                 source="web", gate=False)
    except Exception:                                       # noqa: BLE001
        pass
    try:
        k._journal("guide_learn", "kv", None,
                   after={"topic": topic, "urls": urls[:4],
                          "steps": steps[:6]})
    except Exception:                                       # noqa: BLE001
        pass
    show = "；".join(steps[:3])
    return {"ok": True, "stage": "playable", "guide": guide,
            "reply": (f"我查到了{topic}的攻略：{show}。"
                      f"来源：{urls[0] if urls else '网页'}")}


def _now_iso() -> str:
    from .util import now as _now
    return _now()


def guide_boost(k, aid: str) -> float:
    """攻略词 → 该动作的 gain 小加成（最多 +0.2，不决定行为）。"""
    words = _ACTION_WORDS.get(str(aid or ""))
    if not words:
        return 0.0
    text = " ".join(" ".join(g.get("steps") or [])
                    for g in _guides(k).values())
    if not text:
        return 0.0
    hit = sum(1 for w in words if w in text)
    return round(min(0.2, 0.05 * hit), 3)
