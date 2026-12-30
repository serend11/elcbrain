"""他的"上网学"通道（2026-11-29）—— 生活在互联网的机器人第一次自己查资料。

背景：26 条攻略此前是**人注入**的。人玩新游戏是自己上网查 wiki——
他生活在互联网上，也应该自己上网学。这是 MineDojo"互联网知识库"
思想的个人版：知识从网络来，进他的记忆（source='web'），课程随之获得。

通道：minecraft.wiki 的 MediaWiki API（无 Cloudflare 拦截，纯 HTTP 可达；
浏览器通道 /opt/harness/web/web_lookup.js 保留用于复杂页面）。
DNA 合规：查什么由**课程缺口**驱动（他要学什么才查什么）——查询行为是
身体能力（像 walk/dig 一样的原语"浏览"），不是刻的策略。
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36")
WIKI_API = "https://minecraft.wiki/api.php"


def wiki_page(page: str, limit: int = 1200) -> str | None:
    """抓 minecraft.wiki 页面原文（wikitext），失败返回 None。

    走**无头浏览器通道**（harness 的 web_lookup.js，真实 Chromium 内核）：
    Python urllib 的 TLS 指纹会被 Cloudflare 一眼识别为 bot（2026-11-29
    服务器实测：curl 与浏览器都能过，urllib 被拦）——这就是 harness
    "网页感官"存在的意义：他上网用的是真浏览器，和人一样。"""
    url = (f"{WIKI_API}?action=parse&page={urllib.parse.quote(page)}"
           f"&format=json&prop=wikitext&redirects=1")
    return _fetch_wikitext(url, limit)


def wiki_page_section(page: str, section: int, limit: int = 6000) -> str | None:
    """按小节抓 wikitext——大页面（如 Planks）整页 JSON 会超过浏览器截断，
    分节取才能解析；配方通常在“Obtaining/Crafting”小节。"""
    url = (f"{WIKI_API}?action=parse&page={urllib.parse.quote(page)}"
           f"&format=json&prop=wikitext&section={int(section)}&redirects=1")
    return _fetch_wikitext(url, limit)


def _fetch_wikitext(url: str, limit: int) -> str | None:
    try:
        from . import web_browse
        body = (web_browse._browser_text(url, timeout=90) or "").strip()
        if not body:
            return None
        # api.php 返回的 JSON 被浏览器渲染成文本，二次解析取 wikitext
        try:
            d = json.loads(body)
            wt = (d.get("parse") or {}).get("wikitext", {}).get("*") or ""
        except json.JSONDecodeError:
            wt = body
        if web_browse.is_error_page(wt):
            return None
        # 去不掉模板标记只影响可读性；配方解析靠原文
        for junk in ("{{About", "{{Infobox"):
            if wt.startswith(junk):
                wt = wt[wt.find("}}") + 2:]
        wt = wt.replace("[[", "").replace("]]", "").replace("{{", "") \
               .replace("}}", "")
        cleaned = wt.strip()[:limit]
        return None if (not cleaned or web_browse.is_error_page(cleaned)) else cleaned
    except Exception:
        return None


def learn(k, page: str, summary: str) -> dict | None:
    """上网学：查页面 → encode 进记忆（source='web'）。幂等按标题查重。"""
    from . import web_browse
    dup = k.db.execute(
        "SELECT 1 FROM raw WHERE body LIKE ? AND source='web' AND deleted_at IS NULL",
        (f"%{summary}%",)).fetchone()
    if dup:
        return {"skipped": "已学过", "page": page}
    text = wiki_page(page)
    url = f"https://minecraft.wiki/w/{urllib.parse.quote(page)}"
    if not text:
        web_browse.record_external_visit(
            k, goal=f"wiki:{page}", query=summary, url=url,
            title=page, status="unreachable", chars=0)
        return None
    body = f"我在网上查了 {page}（minecraft.wiki）：{summary}。要点：{text}"
    k.encode(body, gate=False, source="web", voice="quoted")
    web_browse.record_external_visit(
        k, goal=f"wiki:{page}", query=summary, url=url,
        title=page, status="ok", chars=len(text))
    k._journal("web_learn", "kv", None,
               after={"page": page, "chars": len(body)})
    return {"ok": True, "page": page, "chars": len(body)}


def market_info(k, inst: str = "BTC-USDT") -> dict | None:
    """市场行情查取（交易主训练场的外部信息源，2026-11-29）。

    OKX 公开 ticker（他生计所在的交易所，API 无反爬）。
    查到的现价 encode 进记忆（source='web'）——他的市场判断**召回这条
    记忆**形成，不是硬编码策略（DNA 纪律：外部信息是信息，不是规则）。"""
    url = f"https://www.okx.com/api/v5/market/ticker?instId={inst}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.loads(r.read().decode("utf-8"))
        tick = (d.get("data") or [{}])[0]
        last = tick.get("last")
        if not last:
            return None
        body = (f"我在网上看到行情：{inst} 现价 {last}（24h 高 {tick.get('high24h')}，"
                f"低 {tick.get('low24h')}，成交量 {tick.get('vol24h')}）。"
                f"这只是当下看到的事实，趋势判断由我自己形成。")
        dup = k.db.execute(
            "SELECT 1 FROM raw WHERE body LIKE ? AND source='web' "
            "AND deleted_at IS NULL", (f"%现价 {last}%",)).fetchone()
        if dup:
            return {"skipped": "同一行情已记录"}
        k.encode(body, gate=False, source="web")
        k._journal("market_web", "kv", None,
                   after={"inst": inst, "last": last})
        return {"ok": True, "inst": inst, "last": last, "chars": len(body)}
    except Exception as e:
        return {"error": str(e)[:120]}
