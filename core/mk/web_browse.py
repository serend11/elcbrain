"""像人一样上网（2026-12-01）—— 有目的、有预算、有出处的阅读。

设计原则（用户 2026-12-01 拍板）：
  · 人上网不是爬虫：带着问题/好奇心搜，挑 1–3 个来源，读个大概，
    记住"我在哪读的"，打不开就换，累了就停。
  · 上网是**经历**，但经历的是"阅读"：`source='web'`、`voice='quoted'`，
    不是亲历、不是身份。网页内容永远不能直接写 identity/DNA。
  · 低频率、浏览器式：默认每天 8 页，单次最多 2 页，只 GET，不登录、
    不绕付费墙、不跟安全验证硬碰。

三层记忆：
  1. `experience(type='web.visit')`：一次阅读经历（目标/查询/URL/标题/
     站点/耗时/读到多少/是否成功）。
  2. `web_claim`：从正文抽出的句子级 claim，带 URL/站点/可信度/时间；
     可被取代，不覆盖历史。
  3. `source_trust`：站点可信度，随多源一致/用户纠正升降。

第一版搜索后端：Wikipedia API（zh 优先，en 兜底）——无 key、可访问、
有明确出处。SearXNG/搜索 API 留接口，后接。

零 LLM、零外部 API key；开关 `web.browse.on` 默认 0（关闭时一行不写）。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from html import unescape
from html.parser import HTMLParser

from .util import now, strip_web_noise, tokenize

SWITCH = "web.browse.on"
SEARCH_BACKEND = "web.search.backend"      # wiki（默认）| searxng
SEARX_ENDPOINT = "web.search.endpoint"
DAILY_KEY = "web.browse.count.{day}"
SEQ_KEY = "web.browse.seq.{day}"
DEFAULT_DAILY = 8
MAX_PAGES = 2
MAX_CHARS = 12000
EXCERPT = 1000

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36")
BROWSER = "/opt/harness/web/web_lookup.js"     # 服务器上的真 Chromium 感官
WIKI_API = "https://{lang}.wikipedia.org/w/api.php"

# 网页模板行：短行且含这些词 → 不是正文（与 util.NOISE_WORDS 同口径）
_BOILER = ("跳转到内容", "主菜单", "创建账号", "登录", "目录", "编辑",
           "查看历史", "隐私", "条款", "参考資料", "参考资料", "外部链接",
           "外部連結", "导航", "導航", "搜尋", "保存", "外观", "外觀",
           "资助维基", "資助維基", "语言", "語言", "帮助", "說明")

# 错误页（429/限流/服务故障）：**读不到就是读不到，绝不把错误页当知识**。
# 生产实测（2026-12-06）：维基 429 页面的报错正文被抽成 claim 写进了
# web_claim（"Too many requests - contact noc@wikimedia.org..."），记忆被污染。
_ERROR_PAGE = ("too many requests", "wikimedia status", "request served via",
               "varnish xid", "upstream caches", "if you report this error",
               "contact noc@wikimedia.org", "our servers are currently",
               "rate limit exceeded", "service unavailable")


def _is_error_page(text: str) -> bool:
    """这段文本是错误页而不是正文吗？

    单个特征词可能出现在真文章里（比如讲 HTTP 429 的条目），所以要求
    ≥3 个特征，或「≥2 个特征 + 短页面」（真文章不会这么短还满屏报错）。
    """
    s = (text or "").strip().lower()
    if not s:
        return False
    hits = sum(1 for w in _ERROR_PAGE if w in s)
    if hits >= 3:
        return True
    return hits >= 2 and len(s) < 4000


def is_error_page(text: str) -> bool:
    """公开错误/限流页拦截谓词，供所有联网学习模块复用。"""
    return _is_error_page(text)


def on(k) -> bool:
    """默认关闭：先离线验收，再显式开。"""
    raw = k.kv_get(SWITCH)
    if raw is None or str(raw).strip() == "":
        return False
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


def _ensure(k) -> None:
    if getattr(k, "_web_ready", False):
        return
    k.db.execute(
        "CREATE TABLE IF NOT EXISTS web_claim ("
        " id TEXT PRIMARY KEY, visit_id TEXT DEFAULT '',"
        " claim TEXT NOT NULL, url TEXT DEFAULT '', domain TEXT DEFAULT '',"
        " confidence REAL DEFAULT 0.5, trust REAL DEFAULT 0.5,"
        " at TEXT DEFAULT '', superseded_by TEXT DEFAULT '')")
    k.db.execute(
        "CREATE TABLE IF NOT EXISTS source_trust ("
        " domain TEXT PRIMARY KEY, trust REAL NOT NULL DEFAULT 0.5,"
        " n INTEGER NOT NULL DEFAULT 0, corrections INTEGER NOT NULL DEFAULT 0,"
        " last_at TEXT DEFAULT '')")
    k.db.execute(
        "CREATE INDEX IF NOT EXISTS ix_web_claim_url ON web_claim(url)")
    k.db.execute(
        "CREATE INDEX IF NOT EXISTS ix_web_claim_domain ON web_claim(domain)")
    k.db.commit()
    k._web_ready = True


# ───────────────────────── 搜索 ─────────────────────────
def _http_json(url: str, timeout: int = 15):
    """JSON GET；urllib 被限流/拦时退回真浏览器（服务器实测 403 Too Many Reqs）。

    429 是**短时密集请求**触发的限流（实测：同进程连发 3 条全 429，
    间隔 25 秒后 5 个游戏全部命中）——所以先短退避重试，再退真浏览器。
    不做无限重试：一次浏览里最多退避 2 次，避免一拍卡住。
    """
    last = None
    for wait in (0, 3, 8):
        if wait:
            time.sleep(wait)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8", errors="ignore"))
        except Exception as e:                             # noqa: BLE001
            last = e
            if not _is_throttle(e):
                break
    try:
        text = _browser_text(url, timeout=timeout)
        if text:
            return json.loads(text)
    except Exception:                                      # noqa: BLE001
        pass
    raise last if last else RuntimeError("http_json failed")


def _is_throttle(e) -> bool:
    """限流类错误（429 / Too Many Requests / automated）→ 值得退避重试。"""
    s = f"{type(e).__name__}: {e}".lower()
    return ("429" in s or "too many" in s or "automated" in s
            or "rate limit" in s or "ratelimit" in s)


def _wiki_search(query: str, limit: int, lang: str) -> list[dict]:
    qs = urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": query,
        "format": "json", "utf8": "1", "srlimit": max(1, int(limit))})
    data = _http_json(f"https://{lang}.wikipedia.org/w/api.php?{qs}")
    out = []
    for x in ((data.get("query") or {}).get("search") or [])[:limit]:
        title = x.get("title") or ""
        if not title:
            continue
        out.append({
            "title": title,
            "url": ("https://" + lang + ".wikipedia.org/wiki/"
                    + urllib.parse.quote(title.replace(" ", "_"))),
            "snippet": _strip_html(x.get("snippet") or "")[:200],
            "domain": f"{lang}.wikipedia.org", "source": "wikipedia"})
    return out


def search(k, query: str, limit: int = MAX_PAGES,
           lang: str | None = None) -> list[dict]:
    """搜索：默认 Wikipedia（zh→en 兜底）；searxng 留接口。"""
    q = (query or "").strip()
    if not q:
        return []
    backend = str(k.kv_get(SEARCH_BACKEND) or "wiki").strip().lower()
    if backend == "searxng":
        ep = str(k.kv_get(SEARX_ENDPOINT) or "").rstrip("/")
        if ep:
            try:
                qs = urllib.parse.urlencode({"q": q, "format": "json"})
                data = _http_json(f"{ep}/search?{qs}")
                return [{"title": x.get("title") or "",
                         "url": x.get("url") or "",
                         "snippet": (x.get("content") or "")[:200],
                         "domain": urllib.parse.urlparse(
                             x.get("url") or "").netloc,
                         "source": "searxng"}
                        for x in (data.get("results") or [])[:limit]
                        if x.get("url")]
            except Exception:
                pass
    for lg in ([lang] if lang else ["zh", "en"]):
        try:
            got = _wiki_search(q, limit, lg)
            if got:
                return got
        except Exception:
            continue
    return []


# ───────────────────────── 抓取 ─────────────────────────
class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.skip += 1
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "tr", "td"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def _strip_html(html: str) -> str:
    p = _Text()
    try:
        p.feed(html or "")
    except Exception:
        return re.sub(r"<[^>]+>", " ", unescape(html or ""))
    text = unescape("".join(p.out))
    lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip()
             for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _is_wiki(url: str) -> bool:
    host = urllib.parse.urlparse(url).netloc
    return host.endswith(".wikipedia.org") and "/wiki/" in url


def _wiki_text(url: str, timeout: int = 15) -> str:
    path = urllib.parse.urlparse(url).path
    title = urllib.parse.unquote(path.split("/wiki/", 1)[1])
    lang = urllib.parse.urlparse(url).netloc.split(".")[0]
    # 首选 extracts：纯正文，不含目录/导航（parse.text 会把目录标题也带进来）。
    qs = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": "1",
        "exlimit": "1", "titles": title, "format": "json",
        "redirects": "1", "utf8": "1"})
    try:
        data = _http_json(f"https://{lang}.wikipedia.org/w/api.php?{qs}",
                          timeout=timeout)
        pages = (data.get("query") or {}).get("pages") or {}
        for page in pages.values():
            text = str(page.get("extract") or "").strip()
            if text and not _is_error_page(text):
                return text
    except Exception:
        pass
    # 兜底：parse.text + 去标签
    qs = urllib.parse.urlencode({
        "action": "parse", "page": title, "prop": "text",
        "format": "json", "redirects": "1", "utf8": "1"})
    data = _http_json(f"https://{lang}.wikipedia.org/w/api.php?{qs}",
                      timeout=timeout)
    html = ((data.get("parse") or {}).get("text") or {}).get("*") or ""
    text = _strip_html(html)
    # 429/服务错误页会被 parse 当正文返回——必须识别并丢弃。
    return "" if _is_error_page(text) else text


_ROBOTS: dict[str, bool] = {}


def _robots_ok(url: str) -> bool:
    """只读 GET 的礼貌检查；读不到 robots.txt 不阻塞（页面可能也读不到）。"""
    p = urllib.parse.urlparse(url)
    if not p.scheme or not p.netloc:
        return False
    host = f"{p.scheme}://{p.netloc}"
    if host in _ROBOTS:
        return _ROBOTS[host]
    try:
        req = urllib.request.Request(host + "/robots.txt",
                                     headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=5) as r:
            body = r.read().decode("utf-8", errors="ignore")
        ok = True
        for line in body.splitlines():
            if line.strip().lower().startswith("disallow:"):
                path = line.split(":", 1)[1].strip()
                if path and path != "/" and p.path.startswith(path):
                    ok = False
                    break
                if path == "/":
                    ok = False
                    break
    except Exception:
        ok = True
    _ROBOTS[host] = ok
    return ok


def _browser_text(url: str, timeout: int = 20) -> str:
    if not os.path.exists(BROWSER):
        return ""
    try:
        out = subprocess.run(
            ["node", BROWSER, url, str(int(timeout * 1000))],
            capture_output=True, text=True, timeout=timeout + 10,
            cwd="/opt/harness")
        data = json.loads((out.stdout or "").strip() or "{}")
        return str(data.get("text") or "")
    except Exception:
        return ""


def _http_text(url: str, timeout: int = 20) -> str:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        ctype = (r.headers.get("Content-Type") or "").lower()
        if "html" in ctype or raw[:200].lstrip().startswith(b"<"):
            return _strip_html(raw.decode("utf-8", errors="ignore"))
        return raw.decode("utf-8", errors="ignore")
    except Exception:
        return ""


def browser_fetch(url: str, timeout: int = 20, max_chars: int = 20000) -> str:
    """真浏览器打开页面并取正文（urllib 被限流/被反爬时的主通道）。"""
    try:
        txt = _browser_text(url, timeout=timeout)
    except Exception:                                      # noqa: BLE001
        return ""
    return strip_web_noise(str(txt or ""))[:max_chars]


def browser_search(query: str, limit: int = 3, lang: str = "zh") -> list[dict]:
    """用真浏览器打开维基搜索 API 并解析 JSON——urllib 被限流时的兜底。"""
    q = (query or "").strip()
    if not q:
        return []
    qs = urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": q,
        "srlimit": int(max(1, min(8, limit))), "format": "json"})
    url = f"https://{lang}.wikipedia.org/w/api.php?{qs}"
    txt = _browser_text(url, timeout=30)
    try:
        d = json.loads(txt)
    except Exception:                                      # noqa: BLE001
        return []
    out = []
    for x in ((d.get("query") or {}).get("search") or [])[:limit]:
        title = str(x.get("title") or "")
        if not title:
            continue
        out.append({
            "title": title,
            "url": f"https://{lang}.wikipedia.org/wiki/"
                   f"{urllib.parse.quote(title.replace(' ', '_'))}",
            "snippet": re.sub(r"<[^>]+>", "", str(x.get("snippet") or ""))[:200],
            "domain": f"{lang}.wikipedia.org", "source": "browser"})
    return out


def search_any(k, query: str, limit: int = 3, lang: str | None = None) -> list[dict]:
    """搜索：先走 API/urllib；失败再用真浏览器（同一个维基 API，不同通道）。"""
    q = (query or "").strip()
    if not q:
        return []
    try:
        got = search(k, q, limit=limit, lang=lang) if lang else search(k, q, limit=limit)
    except Exception:                                      # noqa: BLE001
        got = []
    if got:
        return got
    for lg in ([lang] if lang else ["zh", "en"]):
        try:
            got = browser_search(q, limit=limit, lang=lg)
        except Exception:                                  # noqa: BLE001
            got = []
        if got:
            return got
    return []


def fetch(url: str, timeout: int = 20) -> str:
    """读一个页面：Wikipedia 走 API，其余走真浏览器；失败就空。"""
    url = (url or "").strip()
    if not url:
        return ""
    if _is_wiki(url):
        try:
            text = _wiki_text(url, timeout=timeout)
            if text:
                return "" if _is_error_page(text) else text[:MAX_CHARS]
        except Exception:
            pass
    if not _robots_ok(url):
        return ""
    text = _browser_text(url, timeout=timeout) or _http_text(url, timeout=timeout)
    text = strip_web_noise(text)[:MAX_CHARS]
    # 限流/故障页也是 200 HTML——不能当正文喂给抽取层。
    return "" if _is_error_page(text) else text


def search_browser_first(k, q: str, limit: int = 3,
                         lang: str | None = None) -> list[dict]:
    """真浏览器优先检索（维基 API 常对 urllib 限流），失败再走 search_any。"""
    got = []
    try:
        got = browser_search(q, limit=limit, lang=lang or "zh")
    except Exception:                                      # noqa: BLE001
        got = []
    if not got and lang is None:
        try:
            got = browser_search(q, limit=limit, lang="en")
        except Exception:                                  # noqa: BLE001
            got = []
    if not got:
        try:
            got = search_any(k, q, limit=limit, lang=lang)
        except Exception:                                  # noqa: BLE001
            got = []
    return got


def fetch_browser_first(url: str, *, timeout: int = 25,
                        min_chars: int = 200) -> str:
    """真浏览器优先抓正文；不足门槛回退 fetch()，错误/限流页一律返空。"""
    txt = ""
    try:
        txt = browser_fetch(url, timeout=timeout) or ""
    except Exception:                                      # noqa: BLE001
        txt = ""
    if is_error_page(txt):
        txt = ""
    if len(str(txt).strip()) < min_chars:
        try:
            fallback = fetch(url, timeout=timeout) or ""
        except Exception:                                  # noqa: BLE001
            fallback = ""
        if fallback and not is_error_page(fallback):
            txt = fallback
    return "" if is_error_page(txt) else str(txt or "")


# ───────────────────────── 抽取 ─────────────────────────
def _boiler(s: str) -> bool:
    if len(s) > 80:
        return False
    if any(w in s for w in _BOILER):
        return True
    # 短行且以章节/导航词开头 → 目录标题，不是正文
    return bool(len(s) <= 30 and re.match(
        r"^(开关|開關|目录|目錄|导航|導航|语言|語言|参考|參考|外部|参见|參見|"
        r"已知|事件|机制|機制|时间尺度|時間尺度|相关|相關|参见|參見)", s))


def sentences(text: str) -> list[str]:
    text = strip_web_noise(text or "")
    parts = re.split(r"(?<=[。！？!?；;])\s*|\n+", text)
    out, seen = [], set()
    for p in parts:
        s = p.strip()
        if not (12 <= len(s) <= 300) or _boiler(s) or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def relevant(text: str, query: str, limit: int = 5) -> list[str]:
    sents = sentences(text)
    if not sents:
        return []
    toks = set(tokenize(query))
    scored = []
    for i, s in enumerate(sents):
        overlap = len(toks & set(tokenize(s)))
        scored.append((overlap, -i, s))
    scored.sort(reverse=True)
    best = scored[0][0] if scored else 0
    # 只留"和最佳句同量级"的句子：定义句 3 个命中、目录句 1 个 → 丢掉目录句。
    floor = max(1, best // 2) if best else 0
    picked = [s for score, _neg, s in scored
              if score >= floor and score > 0][:limit]
    if not picked:
        picked = sents[:limit]
    # 保持原文顺序，读起来像人
    order = {s: i for i, s in enumerate(sents)}
    return sorted(picked, key=lambda s: order.get(s, 0))


# ───────────────────────── 记忆三层 ─────────────────────────
def _trust(k, domain: str) -> float:
    _ensure(k)
    row = k.db.execute(
        "SELECT trust FROM source_trust WHERE domain=?", (domain,)).fetchone()
    if row is not None:
        return float(row["trust"] or 0.5)
    base = 0.8 if domain.endswith(".wikipedia.org") else 0.5
    k.db.execute(
        "INSERT OR IGNORE INTO source_trust(domain,trust,n,last_at)"
        " VALUES(?,?,?,?)", (domain, base, 0, now()))
    return base


def _bump_trust(k, domain: str, delta: float = 0.0) -> float:
    _ensure(k)
    cur = _trust(k, domain)
    new = max(0.0, min(1.0, cur + float(delta)))
    k.db.execute(
        "UPDATE source_trust SET trust=?, n=n+1, last_at=? WHERE domain=?",
        (round(new, 4), now(), domain))
    return round(new, 4)


def _claim_id(url: str, claim: str) -> str:
    return "wcl_" + hashlib.sha256(
        f"{url}|{claim}".encode("utf-8")).hexdigest()[:16]


def _record_visit(k, *, goal: str, query: str, title: str, url: str,
                  domain: str, status: str, text: str,
                  claims: list[dict], trust: float) -> str:
    from . import experience
    day = now()[:10]
    seq = int(k.kv_get(SEQ_KEY.format(day=day)) or 0) + 1
    k.kv_set(SEQ_KEY.format(day=day), str(seq))
    excerpt = (text or "")[:EXCERPT]
    vid = experience.record(
        k, activity="web", action="read",
        outcome=title[:80], situation=domain[:80],
        observation=str(goal or "")[:300], mode="web",
        why=f"query={query[:80]}", stream=f"web:{day}", seq=seq,
        type="web.visit", episode=f"web:{day}", step=seq,
        world="web", source="web",
        action_args={"query": query[:200], "url": url[:500]},
        language=excerpt,
        meta={"title": title[:200], "domain": domain, "status": status,
              "chars": len(text or ""), "claims": len(claims),
              "trust": trust},
        body={"web": True}, social={"others": []}, settled_at=now())
    if status == "ok" and excerpt:
        # 开卷记忆：进 raw，但标记"读到的"，不是亲历。
        try:
            k.encode(
                f"我在网上读到（{title}｜{url}）：{excerpt[:800]}",
                source="web", voice="quoted", gate=False)
        except Exception:
            pass
    if claims:
        _ensure(k)
        for c in claims:
            cid = _claim_id(url, c["claim"])
            k.db.execute(
                "INSERT OR IGNORE INTO web_claim"
                "(id,visit_id,claim,url,domain,confidence,trust,at)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (cid, vid, c["claim"][:500], url[:500], domain,
                 round(float(trust), 4), round(float(trust), 4), now()))
        k.db.commit()
    _bump_trust(k, domain)
    return vid


def record_external_visit(k, *, goal: str, query: str, url: str,
                          title: str = "", status: str = "ok",
                          chars: int = 0) -> None:
    """把外部联网模块（rule/guide/wiki）的访问统一记入 web 预算、经历与站点信誉。"""
    try:
        from . import experience
        day = now()[:10]
        domain = urllib.parse.urlparse(url or "").netloc or "web"
        trust = _bump_trust(k, domain)
        used = int(k.kv_get(DAILY_KEY.format(day=day)) or 0) + 1
        k.kv_set(DAILY_KEY.format(day=day), str(used))
        seq = int(k.kv_get(SEQ_KEY.format(day=day)) or 0) + 1
        k.kv_set(SEQ_KEY.format(day=day), str(seq))
        experience.record(
            k, activity="web", action="read",
            outcome=str(title or url)[:80], situation=domain[:80],
            observation=str(goal or "")[:300], mode="web",
            why=f"query={str(query or '')[:80]}", stream=f"web:{day}", seq=seq,
            type="web.visit", episode=f"web:{day}", step=seq,
            world="web", source="web",
            action_args={"query": str(query or "")[:200], "url": str(url or "")[:500]},
            meta={"title": str(title or "")[:200], "domain": domain,
                  "status": status, "chars": int(chars or 0), "trust": trust},
            body={"web": True}, social={"others": []}, settled_at=now())
    except Exception:                                      # noqa: BLE001
        pass


def browse(k, goal: str, query: str | None = None,
           max_pages: int = MAX_PAGES, *, search_fn=None,
           fetch_fn=None, force: bool = False) -> dict:
    """一次像人的浏览：搜 → 挑 1–3 个 → 读 → 记经历/claims → 停。"""
    if not force and not on(k):
        return {"ok": False, "skipped": "web.browse.on=0"}
    day = now()[:10]
    limit = int(k.kv_get("web.browse.daily") or DEFAULT_DAILY)
    used = int(k.kv_get(DAILY_KEY.format(day=day)) or 0)
    if used >= limit:
        return {"ok": False, "skipped": "daily_budget", "used": used,
                "limit": limit}
    q = (query or goal or "").strip()
    if not q:
        return {"ok": False, "skipped": "empty_query"}
    try:
        results = (search_fn or search_any)(k, q, limit=max_pages)
    except Exception as e:                                  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:120],
                "query": q}
    if not results:
        return {"ok": False, "refused": "no_results", "query": q}
    visits, claims = [], []
    for res in results[:max_pages]:
        url = str(res.get("url") or "")
        if not url:
            continue
        title = str(res.get("title") or url)
        domain = str(res.get("domain") or
                     urllib.parse.urlparse(url).netloc)
        trust = _trust(k, domain)
        try:
            text = (fetch_fn or fetch)(url) or ""
        except Exception:
            text = ""
        # 最后一道闸：不管文本从哪条通道来，错误页一律当"读不到"。
        if text and _is_error_page(text):
            text = ""
        if not text:
            vid = _record_visit(k, goal=goal, query=q, title=title,
                                url=url, domain=domain, status="unreachable",
                                text="", claims=[], trust=trust)
            visits.append({"id": vid, "title": title, "url": url,
                           "domain": domain, "status": "unreachable"})
            continue
        picked = relevant(text, q, limit=5)
        page_claims = [{"claim": s, "url": url, "title": title,
                        "domain": domain, "trust": trust} for s in picked]
        # 只存"读到的要点"，不把整页导航/版权塞进记忆（像人只记大概意思）。
        gist = "\n".join(picked) if picked else text[:EXCERPT]
        vid = _record_visit(k, goal=goal, query=q, title=title, url=url,
                            domain=domain, status="ok", text=gist,
                            claims=page_claims, trust=trust)
        visits.append({"id": vid, "title": title, "url": url,
                       "domain": domain, "status": "ok",
                       "claims": len(page_claims)})
        claims.extend(page_claims)
    k.kv_set(DAILY_KEY.format(day=day), str(used + max(1, len(visits))))
    ok = any(v["status"] == "ok" for v in visits)
    return {"ok": ok, "query": q, "visits": visits, "claims": claims,
            "refused": False if ok else "unreachable"}


def answer(k, query: str, max_pages: int = MAX_PAGES, *,
           search_fn=None, fetch_fn=None, force: bool = False) -> dict:
    """带出处回答；只读网页，不生成网页里没有的事实。"""
    br = browse(k, query, query=query, max_pages=max_pages,
                search_fn=search_fn, fetch_fn=fetch_fn, force=force)
    if not br.get("ok"):
        extra = {x: br[x] for x in ("skipped", "error", "query")
                 if x in br}
        if "refused" in br:
            extra["reason"] = br["refused"]
        return {"ok": False, "refused": True, "basis": [], "claims": [],
                "reply": "我查了，但没读到能回答的内容。这个我不编。",
                **extra}
    claims = br.get("claims") or []
    seen, parts = set(), []
    for c in claims:
        if c["claim"] in seen:
            continue
        seen.add(c["claim"])
        parts.append(f"{c['claim']}（{c['title']}，{c['url']}）")
        if len(parts) >= 2:
            break
    reply = ("我读到：" + "；".join(parts)
             + "。这只是我读到的，不是我亲历的。")
    basis = [{"id": v["id"], "url": v["url"], "title": v["title"]}
             for v in br.get("visits") or [] if v.get("status") == "ok"]
    return {"ok": True, "refused": False, "reply": reply,
            "basis": basis, "claims": claims, "query": query}


def status(k) -> dict:
    try:
        if not on(k):
            return {"on": False, "used_today": 0, "claims": 0, "sources": []}
        _ensure(k)
        day = now()[:10]
        used = int(k.kv_get(DAILY_KEY.format(day=day)) or 0)
        rows = [dict(r) for r in k.db.execute(
            "SELECT domain,trust,n,corrections FROM source_trust"
            " ORDER BY trust DESC LIMIT 10")]
        n_claim = k.db.execute(
            "SELECT count(*) FROM web_claim").fetchone()[0]
        return {"on": on(k), "used_today": used,
                "daily": int(k.kv_get("web.browse.daily") or DEFAULT_DAILY),
                "claims": int(n_claim), "sources": rows}
    except Exception as e:                                  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:120]}


if __name__ == "__main__":
    import sys
    from .kernel import MiniKernel
    q = " ".join(sys.argv[1:]).strip() or "潮汐锁定"
    k = MiniKernel(os.environ.get("MK_DB") or "memory.db")
    got = search(k, q, limit=3)
    print(json.dumps(got, ensure_ascii=False, indent=2))
    if got:
        text = fetch(got[0]["url"])
        print(f"\n--- {got[0]['title']} ({len(text)} chars) ---")
        print("\n".join(relevant(text, q, limit=3))[:1200])
    k.close()
