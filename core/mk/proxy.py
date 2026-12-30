"""
本地采集代理 —— 让所有 agent 的对话自动进记忆库。

为什么是代理，不是插件：
  OpenAI 的记忆只覆盖 ChatGPT，Anthropic 的只覆盖 Claude。
  **跨模型的连续记忆，只能由用户自己持有。**
  几乎所有 agent 工具都支持改 base_url，所以一个本地转发点就够了 ——
  不需要为每个产品写一个插件。

它做什么：
  收下请求 → 原样转发给上游 → 把回复原样返回 → 顺手记一笔。
  记的是 (谁问的, 问了什么, 谁答的, 答了什么, 什么时候)。

它绝不做什么（这几条比功能重要）：
  · 不阻塞：记录失败只写 stderr，转发照常。记忆坏了不能让人没法干活。
  · 不存密钥：Authorization 只在内存里透传，不落库、不打日志。
  · 不改写：body 一个字不动地转发；记的是原始文本，不是摘要。
  · 不猜测：分不清 user/assistant 就跳过，不硬塞。

用法：
    mk proxy --upstream https://api.openai.com --agent claude-code --port 8787
    # 然后让 agent 指向 http://127.0.0.1:8787/v1
    #   export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
    #   export ANTHROPIC_BASE_URL=http://127.0.0.1:8787

voice 的取值（见 schema.sql）：
    用户发的  → self    （我写的）
    模型回的  → other   （别人说的）
    工具调用  → other，且 source 带 /tool 后缀
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

# 这些头不能转发（hop-by-hop），也不能记
_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
        "te", "trailers", "transfer-encoding", "upgrade", "host",
        "content-length", "accept-encoding"}

# 低于这个长度的消息不入库：'ok'、'继续'、'yes' 只会稀释检索
MIN_CHARS_DEFAULT = 12


def _log(msg: str):
    sys.stderr.write(f"[proxy] {msg}\n")
    sys.stderr.flush()


class Recorder:
    """把一轮对话写进记忆库。线程安全（一个锁，写入串行化）。"""

    def __init__(self, db_path: str, agent: str, min_chars: int = MIN_CHARS_DEFAULT,
                 record_tools: bool = False, user_only: bool = False,
                 inject_memory: bool = False):
        from mk.kernel import MiniKernel
        self.k = MiniKernel(db_path, thread_safe=True)
        self.agent = agent or "unknown"
        self.min_chars = min_chars
        self.record_tools = record_tools
        self.user_only = user_only
        self.inject_memory = inject_memory   # 小人 v0：对话带着记忆上下文
        self.lock = threading.Lock()
        self.n = 0
        self.skipped = 0

    def _put(self, text: str, voice: str, at: str, suffix: str = ""):
        text = (text or "").strip()
        if len(text) < self.min_chars:
            self.skipped += 1
            return
        try:
            with self.lock:
                self.k.encode(text, source=f"agent:{self.agent}{suffix}",
                              occurred_at=at, voice=voice)
                self.n += 1
        except Exception as e:                      # 记录失败绝不能影响转发
            _log(f"记录失败（已忽略）: {type(e).__name__}: {e}")

    def user(self, text: str):
        self._put(text, "self", None)

    def assistant(self, text: str, at: str | None = None):
        if self.user_only:
            return
        self._put(text, "other", at)

    def tool(self, name: str, args):
        if not self.record_tools:
            return
        brief = json.dumps(args, ensure_ascii=False)[:300] if args else ""
        self._put(f"[tool] {name} {brief}", "other", None, suffix="/tool")

    def close(self):
        try:
            self.k.close()
        except Exception:
            pass


# ---------------------------------------------------------------- 报文解析
def _last_user(messages) -> str:
    for m in reversed(messages or []):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):        # 多段 content
                return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            return ""
    return ""


def _assistant_text(obj: dict) -> str:
    try:
        msg = obj["choices"][0].get("message") or {}
        c = msg.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    except (KeyError, IndexError, TypeError):
        pass
    # Anthropic 风格
    try:
        return " ".join(b.get("text", "") for b in obj.get("content", [])
                        if isinstance(b, dict) and b.get("type") == "text")
    except (AttributeError, TypeError):
        return ""


def _sse_text(buf: str) -> str:
    """从 SSE 流里把增量拼回完整回复。只认 OpenAI 的 delta 形状。"""
    out = []
    for line in buf.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        for ch in obj.get("choices") or []:
            d = ch.get("delta") or {}
            if isinstance(d.get("content"), str):
                out.append(d["content"])
    return "".join(out)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    rec: Recorder = None
    upstream: str = ""
    timeout: float = 300.0

    def log_message(self, *a):          # 关掉默认访问日志，太吵
        pass

    # -------------------------------------------------------------- 转发
    def _target(self):
        u = urlsplit(self.upstream)
        base_path = u.path.rstrip("/")
        path = self.path
        if base_path and path.startswith(base_path):
            path = path[len(base_path):]
        return u.scheme, u.hostname, u.port, base_path + path

    def _run(self):
        n = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(n) if n else b""

        req_json = None
        if body:
            try:
                req_json = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError):
                req_json = None

        # 小人 v0（#18）：把与最后一条用户消息相关的记忆注入 system——
        # 对话从"无状态的转发"变成"带着记忆说话"。措辞保全：记忆引用原话。
        if (self.rec.inject_memory and req_json
                and isinstance(req_json.get("messages"), list)
                and "/chat/completions" in self.path):
            try:
                user_msg = next((m.get("content") for m in reversed(req_json["messages"])
                                 if m.get("role") == "user" and m.get("content")), "")
                if isinstance(user_msg, str) and user_msg.strip():
                    hits = self.rec.k.recall(user_msg, k=3, log=False)
                    if hits:
                        ctx = "\n".join(f"- {x['body'][:120]}" for x in hits)
                        req_json["messages"] = ([{"role": "system", "content":
                                                  f"[记忆上下文——你之前知道的]\n{ctx}"}]
                                                + req_json["messages"])
                        body = json.dumps(req_json, ensure_ascii=False).encode("utf-8")
            except Exception:
                pass

        scheme, host, port, path = self._target()
        headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP}
        headers["Host"] = host

        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = cls(host, port=port, timeout=self.timeout)
        try:
            conn.request(self.command, path, body=body, headers=headers)
            resp = conn.getresponse()
        except Exception as e:
            _log(f"上游不可达: {type(e).__name__}: {e}")
            self.send_error(502, "upstream unreachable")
            conn.close()
            return

        ctype = resp.getheader("Content-Type", "")
        streaming = "event-stream" in ctype

        # 非流式先整块读完：HTTP/1.1 必须有准确的 Content-Length，
        # 否则客户端会一直等下一个包。流式则用 chunked 边收边发。
        body_out = b"" if streaming else resp.read()

        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() in _HOP:
                continue
            self.send_header(k, v)
        if streaming:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", str(len(body_out)))
        self.end_headers()

        chunks = []
        try:
            if streaming:
                while True:
                    data = resp.read(8192)
                    if not data:
                        break
                    chunks.append(data)
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                chunks.append(body_out)
                self.wfile.write(body_out)
                self.wfile.flush()
        except Exception as e:
            _log(f"回传中断: {type(e).__name__}")
        finally:
            conn.close()

        # ---- 记录（在响应发完之后，失败也不影响已发出的内容）
        try:
            raw = b"".join(chunks)
            if req_json:
                self.rec.user(_last_user(req_json.get("messages")))
            if streaming:
                self.rec.assistant(_sse_text(raw.decode("utf-8", "ignore")))
            elif raw:
                try:
                    self.rec.assistant(_assistant_text(json.loads(raw)))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    pass
        except Exception as e:
            _log(f"解析失败（已忽略）: {type(e).__name__}: {e}")

    do_POST = _run
    do_GET = _run
    do_PUT = _run
    do_DELETE = _run


def make_server(db: str, upstream: str, agent: str, host: str = "127.0.0.1",
                port: int = 8787, min_chars: int = MIN_CHARS_DEFAULT,
                record_tools: bool = False, user_only: bool = False,
                inject_memory: bool = False):
    """建好但还没开始 serve —— 测试用它拿真实端口，不用 sleep。"""
    if not upstream:
        raise SystemExit("需要 --upstream（例：https://api.openai.com）")
    rec = Recorder(db, agent, min_chars, record_tools, user_only, inject_memory)
    # 每个 server 一个 Handler 子类，而不是改类属性 —— 否则同一个进程里
    # 跑两个代理（测试里很常见）会互相覆盖 rec/upstream。
    handler = type("BoundHandler", (Handler,), {"rec": rec, "upstream": upstream})
    srv = ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    srv.recorder = rec                      # 供调用方读计数
    return srv


def serve(db: str, upstream: str, agent: str, host: str = "127.0.0.1",
          port: int = 8787, min_chars: int = MIN_CHARS_DEFAULT,
          record_tools: bool = False, user_only: bool = False):
    srv = make_server(db, upstream, agent, host, port, min_chars, record_tools, user_only)
    rec = srv.recorder
    port = srv.server_address[1]
    print(f"采集代理已启动 → http://{host}:{port}")
    print(f"  上游    {upstream}")
    print(f"  记入    {db}（source=agent:{agent}）")
    print(f"  过滤    短于 {min_chars} 字的消息不入库"
          + ("，只记用户" if user_only else ""))
    print()
    print("  让 agent 指过来：")
    print(f"    export OPENAI_BASE_URL=http://{host}:{port}/v1")
    print(f"    export ANTHROPIC_BASE_URL=http://{host}:{port}")
    print("  Ctrl-C 停止。")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print(f"\n共记录 {rec.n} 条，过滤 {rec.skipped} 条。")
    finally:
        rec.close()
        srv.server_close()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="mk proxy", description="跨 agent 采集代理")
    p.add_argument("--db", default=os.environ.get("MINIKERNEL_DB", "memory.db"))
    p.add_argument("--upstream", default=os.environ.get("MK_UPSTREAM", ""),
                   help="上游 base_url，例 https://api.openai.com")
    p.add_argument("--agent", default=os.environ.get("MK_AGENT", "unknown"),
                   help="这一路是谁（记进 source=agent:<name>）")
    p.add_argument("--host", default="127.0.0.1",
                   help="默认只听本机；改成 0.0.0.0 会暴露到局域网，别随便改")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--min-chars", dest="min_chars", type=int, default=MIN_CHARS_DEFAULT)
    p.add_argument("--record-tools", action="store_true", help="连工具调用一起记")
    p.add_argument("--user-only", action="store_true", help="只记我问的，不记它答的")
    a = p.parse_args(argv)
    serve(a.db, a.upstream, a.agent, a.host, a.port, a.min_chars,
          a.record_tools, a.user_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
