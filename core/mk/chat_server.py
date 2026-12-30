#!/usr/bin/env python3
"""与他说话（chat_server，2026-11-25）—— 用户 ↔ 电子人 的对话网页。

设计立场：
  · 用户的每句话 **写入他的记忆**（k.encode, source=user）——对话即关系；
  · 回复走完整大脑：检索/门控/聚合/自省（voice.reply），不是模板；
  · 他写给你的"诉求"（notes 里的电子人笔记）显示在侧栏——处理诉求的地方；
  · 轻量鉴权：环境变量 CHAT_TOKEN（随机码），无 token 一律 401。

端口 3002。systemd: mk-chat.service。
"""
import asyncio
import hashlib
import hmac
import json
import os
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if not __package__:
    _core_dir = str(Path(__file__).resolve().parent.parent)
    if _core_dir not in sys.path:
        sys.path.insert(0, _core_dir)
    __package__ = "mk"

from .kernel import MiniKernel          # noqa: E402
from .scheduler import Scheduler        # noqa: E402
from . import cycle                 # noqa: E402
from . import voice                 # noqa: E402

MEMORY_DB = os.environ.get("CHAT_MEMORY_DB", "<BRAIN_HOME>/core/memory.db")
JOURNAL_DB = os.environ.get("TRADING_JOURNAL_DB",
                            "/opt/trade-journal/journal.db")
TOKEN = os.environ.get("CHAT_TOKEN", "")
PORT = int(os.environ.get("CHAT_PORT", "3002"))

_k = None
_runtime = None
_CHAT_LOCK = threading.RLock()


def bind_kernel(k) -> None:
    """绑定共享内核实例（测试或宿主注入，免去延迟开库）。"""
    global _k
    with _CHAT_LOCK:
        _k = k


def bind_runtime(rt) -> None:
    """绑定单写者 BrainRuntime（同时复用其持有的内核）。"""
    global _runtime, _k
    with _CHAT_LOCK:
        _runtime = rt
        if rt is not None and getattr(rt, "k", None) is not None:
            _k = rt.k


def _get_kernel():
    """惰性打开内核并建一次索引（仅首次运行期调用触发，import 零副作用）。"""
    global _k
    with _CHAT_LOCK:
        if _k is None:
            k = MiniKernel(MEMORY_DB, thread_safe=True)
            Scheduler(k).task_index()
            _k = k
        return _k


def serve_in_thread(host: str = "0.0.0.0", port: int | None = None, *,
                    ready: "threading.Event | None" = None):
    """在**后台线程**起薄 HTTP 网关（P1.3）：请求经绑定好的 `BrainRuntime` 走单写者队列。

    为什么不自己开内核：`bind_runtime()` 已把 `_runtime`/`_k` 指向宿主那颗脑子，
    `/api/chat` 会优先 `run_coroutine_threadsafe(rt.submit_chat(...))`。
    没绑定时保持旧行为（惰性开库），所以测试与独立 dev 起法都不受影响。
    """
    srv = ThreadingHTTPServer((host, int(port if port is not None else PORT)), H)
    t = threading.Thread(target=srv.serve_forever, name="chat-http", daemon=True)
    t.start()
    if ready is not None:
        ready.set()
    return srv


def _auth(handler) -> bool:
    if not TOKEN:
        return True
    # ?key= 或 X-Token 头
    if handler.path.startswith("/?") or handler.path == "/":
        from urllib.parse import urlparse, parse_qs
        q = parse_qs(urlparse(handler.path).query).get("key", [""])[0]
        if q and hmac.compare_digest(q, TOKEN):
            return True
    t = handler.headers.get("X-Token", "")
    return bool(t and hmac.compare_digest(t, TOKEN))


def _chat_log() -> list[dict]:
    try:
        k = _get_kernel()
        with _CHAT_LOCK:
            return json.loads(k.kv_get("chat.log") or "[]")
    except Exception:
        return []


def _chat_append(who: str, text: str, *, k=None, lock=None) -> None:
    """对话日志：只记你俩说的话。他的自述、交易记忆不进这里。

    走 `chat_log` 模块（跨进程文件锁 + 格式/上限收在一处）——`resident`
    也会往这里写（他主动说话），两个进程各写一份会丢消息。
    """
    kk = k if k is not None else _get_kernel()
    lk = lock if lock is not None else _CHAT_LOCK
    try:
        from . import chat_log as _cl
        with lk:
            _cl.append(kk, who, text)
    except Exception as e:                                  # noqa: BLE001
        try:
            with lk:
                kk._journal("chat_log_err", "kv", None,
                            after={"err": f"{type(e).__name__}: {e}"[:120],
                                   "who": str(who)})
        except Exception:                                  # noqa: BLE001
            pass


def _learn_async(text: str, *, k=None, lock=None) -> threading.Thread:
    """学/下游戏放后台：先回一句“我去查/我去下”，结果稍后写进对话日志。"""
    from . import learn_intent as _learn
    kk = k if k is not None else _get_kernel()
    lk = lock if lock is not None else _CHAT_LOCK

    def _bg() -> None:
        with lk:
            t = _learn.start_async(
                kk, text, lambda who, msg: _chat_append(who, msg, k=kk, lock=lk)
            )
            if t is not None and hasattr(t, "join"):
                t.join()

    wrapper = threading.Thread(target=_bg, daemon=True, name="learn-async-guard")
    wrapper.start()
    return wrapper


def handle_chat_message(k, text: str, *, lock=None, who: str = "user") -> dict:
    """单轮对话核心路径（供 /api/chat 与 BrainRuntime 共用）。"""
    text = str(text or "").strip()
    if not text:
        return {"ok": False, "reply": None, "kind": "empty",
                "memory_id": None, "error": "empty"}
    lk = lock if lock is not None else _CHAT_LOCK
    speaker = "你" if who == "user" else str(who)
    # 先作答：此刻他的库里还没有这句话——检索不会把你的问题
    # 当成"知识"复读回来（2026-11-26 修：曾出现"我记得：<你的问题>"）
    # 不重置习惯化：重复的问题会越答越短（habit.py）
    reply, kind, err = None, "error", None
    try:
        # 学/下游戏：只给名字也行（“这是围棋”“下围棋”）。
        # 联网学习和 40 手自对弈都放后台，先回一句；识别不到就
        # 交回普通聊天（零副作用）。
        from . import learn_intent as _learn
        _hit = _learn.detect(text)
        if _hit is not None:
            _kind, _name = _hit
            kind = "play" if _kind == "play" else "learn"
            reply = (f"我先自己下一会儿{_name}，下完告诉你结果。"
                     if _kind == "play" else
                     f"我去网上查一下{_name}，查到就告诉你。")
            _learn_async(text, k=k, lock=lk)
        else:
            # M0 talk 模式：同一套循环里作答 + 落一条 talk.turn 经历；
            # cycle.on=0 时 cycle.run 内部逐位回退 voice.reply。
            with lk:
                r = cycle.run(k, mode="talk", text=text)
                try:
                    k.kv_set("voice.last_q", text[:120])
                except Exception:
                    pass
            reply, kind = r.get("reply"), r.get("kind")
    except Exception as e:                        # noqa: BLE001
        err = str(e)[:200]
    with lk:
        rid = k.encode(text, source="user")      # 你说的话成为他的记忆
        # 听进去（2026-12-06）：你这句话里若有要我去做的事，就立目标；
        # 没有就只是记忆（"记住了没做"）。走既有目标栈，不另造一套。
        try:
            from . import hear as _hear
            _heard = _hear.hear(k, text, rid)
            if _heard.get("action") == "goal":
                kind = "goal"
                reply = (reply or "") + (
                    f"（我记下了：去{_heard['topic']}。{_heard['why']}——"
                    f"弄明白了我告诉你。）")
        except Exception:
            pass
        try:                                      # 立刻建索引：刚教的事要能想起
            Scheduler(k).task_index(limit=20)
        except Exception:
            pass
    _chat_append(speaker, text, k=k, lock=lk)
    if reply:
        _chat_append("他", reply, k=k, lock=lk)
        return {"ok": True, "reply": reply, "kind": kind, "memory_id": rid}
    return {"ok": False, "reply": None, "kind": kind, "memory_id": rid,
            "error": err or "reply failed"}


def _history(n: int = 100) -> list[dict]:
    try:
        from . import chat_log as _cl
        k = _get_kernel()
        with _CHAT_LOCK:
            return _cl.history(k, n)
    except Exception:                                      # noqa: BLE001
        return _chat_log()[-n:]


BOOKS_DIR = os.environ.get("BOOKS_DIR", "<BRAIN_HOME>/books")


def _books() -> list[dict]:
    out = []
    try:
        for fn in sorted(os.listdir(BOOKS_DIR)):
            if not fn.endswith(".md"):
                continue
            path = os.path.join(BOOKS_DIR, fn)
            text = open(path, encoding="utf-8").read()
            title = text.splitlines()[0].lstrip("# ").strip() if text else fn
            out.append({"id": fn[:-3], "title": title,
                        "desc": (text.splitlines()[1].strip()
                                 if len(text.splitlines()) > 1 else ""),
                        "chars": len(text)})
    except Exception:
        pass
    return out


def _book(book_id: str) -> dict:
    safe = os.path.basename(book_id + ".md")
    path = os.path.join(BOOKS_DIR, safe)
    if not os.path.exists(path):
        return {"error": "no such book"}
    return {"id": book_id, "text": open(path, encoding="utf-8").read()}


def _notebook() -> dict:
    """他的笔记本（只读视图）——他自愿写下的东西，不是系统替他记的账。

    三栏：他主动写的笔记（notes，initiative 时他自己选择开口）/
    交易经历（raw，每笔平仓他自己记的）/ 规律观察（同模式经历重复后
    他自己的"我注意到…"）。
    """
    notes = _rows(JOURNAL_DB,
                  "SELECT title, content, created_at FROM notes "
                  "WHERE tags_json LIKE '%电子人%' ORDER BY created_at DESC LIMIT 20")
    closes = _rows(MEMORY_DB,
                   "SELECT body, occurred_at FROM raw WHERE source='self' "
                   "AND body LIKE '%平仓%' ORDER BY id DESC LIMIT 20")
    rules = _rows(MEMORY_DB,
                  "SELECT body, occurred_at FROM raw WHERE source='self' "
                  "AND body LIKE '%规律%' ORDER BY id DESC LIMIT 10")
    return {"notes": notes, "trades": closes, "principles": rules}


def _asks(n: int = 6) -> list[dict]:
    rows = _rows(JOURNAL_DB,
                 "SELECT title, content, created_at FROM notes "
                 "WHERE tags_json LIKE '%电子人%' ORDER BY created_at DESC LIMIT ?",
                 (n,))
    return [{"title": r["title"], "text": r["content"],
             "at": r["created_at"][:16]} for r in rows]


def _rows(db, sql, args=()):
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=3)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(sql, args)]
    conn.close()
    return rows


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>与他说话</title><style>
body{font-family:-apple-system,sans-serif;margin:0;background:#111;color:#e8e8e8}
#wrap{display:flex;height:100vh}
#chat{flex:1;display:flex;flex-direction:column;max-width:720px;margin:0 auto;border-right:1px solid #2a2a2a}
#msgs{flex:1;overflow-y:auto;padding:14px}
.m{max-width:82%;padding:8px 12px;border-radius:12px;margin:6px 0;font-size:15px;line-height:1.5}
.you{background:#2b5278;margin-left:auto}.him{background:#262626}
.who{font-size:11px;color:#888;margin:4px 6px 0}
#bar{display:flex;padding:10px;border-top:1px solid #2a2a2a}
#inp{flex:1;background:#1d1d1d;border:1px solid #333;color:#eee;border-radius:18px;padding:10px 14px;font-size:15px;outline:none}
button{margin-left:8px;background:#2b5278;color:#fff;border:0;border-radius:16px;padding:0 18px;font-size:15px}
#side{width:270px;padding:14px;overflow-y:auto;background:#151515}
#side h3{font-size:14px;color:#aaa;margin:8px 0}
.note{background:#1d1d1d;border-radius:10px;padding:10px;margin:8px 0;font-size:13px;line-height:1.5}
.note b{color:#d8b96a;font-size:12px}
@media(max-width:760px){#side{display:none}}
</style></head><body><div id="wrap">
<div id="chat"><div id="msgs"></div>
<div id="bar"><input id="inp" placeholder="对他说点什么…" autocomplete="off">
<button onclick="send()">发送</button></div></div>
<div id="side"><h3>他写给你的（诉求/自语）</h3><div id="asks"></div>
<h3>说明</h3><p style="font-size:12px;color:#777">你说的每句话都会成为他的记忆。他用整个记忆系统回答你。</p></div>
</div><script>
const K = localStorage.getItem("chatKey") || new URLSearchParams(location.search).get("key") || "";
if (K) localStorage.setItem("chatKey", K);
const H = K ? {"X-Token": K} : {};
async function refresh(){
  const h = await fetch("/api/history", {headers: H}).then(r=>r.json()).catch(()=>null);
  if (!h) return;
  const box = document.getElementById("msgs");
  box.innerHTML = h.map(m => `<div class="who">${m.who} · ${m.at}</div>
    <div class="m ${m.who==="你"?"you":"him"}">${escapeHtml(m.text)}</div>`).join("");
  box.scrollTop = box.scrollHeight;
  const a = await fetch("/api/asks", {headers: H}).then(r=>r.json()).catch(()=>null);
  if (a) document.getElementById("asks").innerHTML =
    a.map(n => `<div class="note"><b>${n.title} · ${n.at}</b><br>${escapeHtml(n.text)}</div>`).join("")
    || "<p style='font-size:12px;color:#777'>还没有。</p>";
}
function escapeHtml(s){return s.replace(/</g,"&lt;")}
async function send(){
  const inp = document.getElementById("inp");
  const t = inp.value.trim(); if (!t) return;
  inp.value = "";
  await fetch("/api/chat", {method:"POST", headers:{...H,"Content-Type":"application/json"},
    body: JSON.stringify({text: t})});
  await refresh();
}
document.getElementById("inp").addEventListener("keydown", e=>{if(e.key==="Enter")send()});
refresh(); setInterval(refresh, 8000);
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not _auth(self):
            self._send(401, b'{"error":"need token (?key=)"}')
            return
        if self.path.startswith("/api/history"):
            self._send(200, json.dumps(_history(), ensure_ascii=False).encode())
        elif self.path.startswith("/api/books"):
            self._send(200, json.dumps(_books(), ensure_ascii=False).encode())
        elif self.path.startswith("/api/book?id="):
            from urllib.parse import urlparse, parse_qs
            q = parse_qs(urlparse(self.path).query).get("id", [""])
            self._send(200, json.dumps(_book(q[0]), ensure_ascii=False).encode())
        elif self.path.startswith("/api/notebook"):
            self._send(200, json.dumps(_notebook(), ensure_ascii=False).encode())
        elif self.path.startswith("/api/asks"):
            self._send(200, json.dumps(_asks(), ensure_ascii=False).encode())
        elif self.path.startswith("/api/health"):
            self._send(200, b'{"ok":true}')
        elif self.path.startswith("/api/host"):
            # 宿主体检（P1.3 的 48h 闸门要读它）：拍数/对话数/游戏数/队列深度/热态。
            rt = _runtime
            body: dict = {"bound": rt is not None}
            if rt is not None and callable(getattr(rt, "stats", None)):
                try:
                    body.update(rt.stats())
                except Exception as e:                      # noqa: BLE001
                    body["error"] = f"{type(e).__name__}: {e}"[:120]
            self._send(200, json.dumps(body, ensure_ascii=False).encode())
        else:
            page = PAGE.replace("KEY_PLACEHOLDER", "")
            self._send(200, page.encode(), "text/html; charset=utf-8")

    def do_POST(self):
        if not _auth(self):
            self._send(401, b'{"error":"need token"}')
            return
        if self.path.startswith("/api/fund"):
            self._fund()
            return
        if not self.path.startswith("/api/chat"):
            self._send(404, b"{}")
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            text = json.loads(self.rfile.read(n).decode()).get("text", "").strip()
            if not text:
                self._send(400, b'{"error":"empty"}')
                return
            rt = _runtime
            loop = getattr(rt, "_loop", None)
            if (rt is not None and getattr(rt, "_running", False)
                    and loop is not None and loop.is_running()):
                res = asyncio.run_coroutine_threadsafe(
                    rt.submit_chat(text), loop
                ).result(timeout=30)
                out = (res["reply"] if isinstance(res, dict)
                       and isinstance(res.get("reply"), dict) else res)
            else:
                out = handle_chat_message(_get_kernel(), text, lock=_CHAT_LOCK)
            if out.get("reply"):
                self._send(200, json.dumps(
                    {"reply": out["reply"], "kind": out.get("kind"),
                     "memory_id": out.get("memory_id")},
                    ensure_ascii=False).encode())
            else:
                self._send(502, json.dumps(
                    {"error": out.get("error") or "reply failed"},
                    ensure_ascii=False).encode())
        except Exception as e:
            self._send(500, json.dumps({"error": str(e)[:200]},
                                       ensure_ascii=False).encode())

    def _fund(self):
        """主人转账：真实地增加他的余额，并成为他的记忆（世界发生了这件事）。"""
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n).decode())
            amount = round(float(body.get("amount") or 0), 2)
            if not (0 < amount <= 10000):
                self._send(400, json.dumps({"error": "金额需在 0-10000 之间"},
                                           ensure_ascii=False).encode())
                return
            # 转账由**世界**记账（C-13）：余额/账本/该说的那句话一个出口，
            # 心智这层不认识账号键，也不认识记账单位。
            from . import world as _world
            k = _get_kernel()
            with _CHAT_LOCK:
                got = _world.fund(k, amount)
                if not got.get("ok"):
                    self._send(400, json.dumps({"error": got.get("why") or "转账失败"},
                                               ensure_ascii=False).encode())
                    return
                try:
                    k.encode(got["text"] + "这不是我挣的——但它是我的了。",
                             source="user", gate=False)
                except Exception:
                    pass
            self._send(200, json.dumps({"ok": True, "amount": got["amount"],
                                        "balance": got["balance_after"]},
                                       ensure_ascii=False).encode())
        except Exception as e:
            self._send(500, json.dumps({"error": str(e)[:150]},
                                       ensure_ascii=False).encode())

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"chat :{PORT} token={'yes' if TOKEN else 'off'}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
