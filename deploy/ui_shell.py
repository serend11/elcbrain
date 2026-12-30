"""统一界面外壳（2026-11-26）。

四个页面（监督台 / 他的交易台 / 他的书 / 与他说话）此前各写各的样式：
监督台是裸 HTML、书库另一个宽度、对话是气泡页——切换页面像换了四个应用。
这里把「交易台」那套设计抽成公共外壳，所有页面共用同一份 CSS 与导航。

只做样式与结构，不含任何业务逻辑。
"""

TOKENS = """
:root{--ink:#1f2328;--muted:#6b7280;--line:#e6e8eb;--bg:#f6f7f9;--card:#ffffff;
--up:#c0392b;--down:#1e8449;--accent:#1a5fb4;
--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
"""

BASE = """
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{background:var(--bg);color:var(--ink);font-size:14px;line-height:1.55;
 font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Helvetica Neue",Arial,sans-serif;
 -webkit-font-smoothing:antialiased}
.wrap{max-width:1100px;margin:0 auto;padding:16px 16px 64px}
nav{display:flex;gap:6px;flex-wrap:wrap;font-size:13px;margin:0 0 16px}
nav a{color:#3b4553;text-decoration:none;padding:5px 11px;border-radius:999px;
 border:1px solid var(--line);background:#fff}
nav a.on{background:#22272e;border-color:#22272e;color:#fff}
header{display:flex;align-items:baseline;justify-content:space-between;gap:10px;flex-wrap:wrap}
h1{font-size:20px;margin:0 0 2px}
.sub{color:var(--muted);font-size:12px}
section{margin-top:24px}
h2{font-size:13px;margin:0 0 8px;letter-spacing:.04em;color:#3b4553}
h2 span{color:var(--muted);font-weight:400;font-size:11px;margin-left:6px;letter-spacing:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:11px 13px}
.tablewrap{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid #f1f2f4;vertical-align:top}
th{color:var(--muted);font-weight:500;font-size:11px;background:#fbfbfc;white-space:nowrap}
tr:last-child td{border-bottom:0}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
.up{color:var(--up)}.down{color:var(--down)}.flat{color:var(--muted)}
.empty{padding:18px 14px;color:var(--muted);text-align:center;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:10px}
.k{color:var(--muted);font-size:11px;letter-spacing:.02em}
.v{font-family:var(--mono);font-size:19px;font-weight:600;margin-top:2px;letter-spacing:-.01em}
.v small{font-size:11px;color:var(--muted);font-weight:400;margin-left:3px;font-family:inherit}
.v.sec{font-size:14px;font-weight:500}
a{color:var(--accent)}
code{background:#f2f3f5;border-radius:5px;padding:1px 5px;font-size:12px;font-family:var(--mono)}
pre{background:#fbfbfc;border:1px solid var(--line);border-radius:10px;padding:10px;
 overflow:auto;font-size:12px;margin:8px 0 0;font-family:var(--mono)}
button.refresh{font-size:12px;border:1px solid var(--line);background:#fff;border-radius:999px;
 padding:5px 12px;color:#3b4553;cursor:pointer}
@media (max-width:640px){
 .wrap{padding:12px 12px 48px}
 h1{font-size:18px}
 .grid{grid-template-columns:repeat(2,minmax(0,1fr))}
 .v{font-size:16px}
 th,td{padding:6px 7px}
}
"""

ITEMS = [("/", "监督台"), ("/trader", "他的交易台"),
         ("/game", "他的游戏"), ("/tasks", "给他派活"),
         ("/books", "他的书"), ("/chat", "与他说话")]


def header(active: str, title: str, sub: str = "", right: str = "") -> str:
    links = "".join(
        '<a href="%s"%s target="_top">%s</a>' % (h, ' class="on"' if h == active else "", t)
        for h, t in ITEMS)
    sub_html = ('<div class="sub">%s</div>' % sub) if sub else ""
    return ('<nav>%s</nav>\n<header><div><h1>%s</h1>%s</div>%s</header>'
            % (links, title, sub_html, right or ""))


def page(title: str, active: str, body: str, sub: str = "",
         extra_css: str = "", right: str = "") -> str:
    # 预取另外三个页面：切页时不用等网络（HTML 只有几 KB）
    pre = "".join('<link rel="prefetch" href="%s">' % h
                  for h, _ in ITEMS if h != active)
    head = ('<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
            '<link rel="icon" href="data:,">' + pre + '\n'
            '<title>' + title + '</title><style>' + TOKENS + BASE + extra_css
            + '</style></head><body>\n<div class="wrap">'
            + header(active, title.split(" \u00b7 ")[0], sub, right) + '\n'
            + body + '\n</div></body></html>')
    return head
