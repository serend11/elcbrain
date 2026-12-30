"""V1 收尾 · `workspace.state` 紧凑二进制编解码（2026-12-17）。

背景：`workspace.state` 每拍写 kv（热键），此前是 `json.dumps` 文本；V1 工程债
「workspace.state JSON 持久化」在此改为一套**自描述标签二进制**（无 json、
无 eval），zlib 压缩后 base85 文本落 kv（kv.v 是 TEXT，base85 比 hex 省 1/4）。

兼容：`decode_state` 遇到非 `WS1:` 前缀的旧值按 JSON 读回（旧库不断）。
本模块纯标准库（zlib/base64/struct），无加载期环。
"""
from __future__ import annotations

import base64
import json
import struct
import zlib
from typing import Any

PREFIX = "WS1:"

_T_NONE = 0
_T_FALSE = 1
_T_TRUE = 2
_T_INT = 3
_T_FLOAT = 4
_T_STR = 5
_T_BYTES = 6
_T_LIST = 7
_T_DICT = 8


def _w_varint(buf: bytearray, n: int) -> None:
    n = int(n)
    if n < 0:
        raise ValueError("varint must be >= 0")
    while n >= 0x80:
        buf.append((n & 0x7F) | 0x80)
        n >>= 7
    buf.append(n & 0x7F)


def _r_varint(b: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    out = 0
    while True:
        if pos >= len(b):
            raise ValueError("truncated varint")
        c = b[pos]
        pos += 1
        out |= (c & 0x7F) << shift
        if not (c & 0x80):
            return out, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


def _enc(obj: Any, buf: bytearray) -> None:
    if obj is None:
        buf.append(_T_NONE)
    elif obj is True:
        buf.append(_T_TRUE)
    elif obj is False:
        buf.append(_T_FALSE)
    elif isinstance(obj, int) and not isinstance(obj, bool):
        # 大整数 zigzag 走 str 兜底（workspace 里只有拍号/计数这种小整数）
        if -(1 << 62) <= obj <= (1 << 62):
            buf.append(_T_INT)
            _w_varint(buf, (obj << 1) ^ (obj >> 63))
        else:
            buf.append(_T_STR)
            raw = str(obj).encode("utf-8")
            _w_varint(buf, len(raw))
            buf += raw
    elif isinstance(obj, float):
        buf.append(_T_FLOAT)
        buf += struct.pack("<d", float(obj))
    elif isinstance(obj, str):
        buf.append(_T_STR)
        raw = obj.encode("utf-8")
        _w_varint(buf, len(raw))
        buf += raw
    elif isinstance(obj, (bytes, bytearray, memoryview)):
        buf.append(_T_BYTES)
        raw = bytes(obj)
        _w_varint(buf, len(raw))
        buf += raw
    elif isinstance(obj, (list, tuple)):
        buf.append(_T_LIST)
        _w_varint(buf, len(obj))
        for x in obj:
            _enc(x, buf)
    elif isinstance(obj, dict):
        buf.append(_T_DICT)
        _w_varint(buf, len(obj))
        for kk, vv in obj.items():
            _enc(str(kk), buf)
            _enc(vv, buf)
    else:
        # 兜底：不可编码对象按其文本形式保存（不静默丢字段）
        buf.append(_T_STR)
        raw = str(obj).encode("utf-8")
        _w_varint(buf, len(raw))
        buf += raw


def _dec(b: bytes, pos: int) -> tuple[Any, int]:
    if pos >= len(b):
        raise ValueError("truncated state")
    tag = b[pos]
    pos += 1
    if tag == _T_NONE:
        return None, pos
    if tag == _T_FALSE:
        return False, pos
    if tag == _T_TRUE:
        return True, pos
    if tag == _T_INT:
        u, pos = _r_varint(b, pos)
        return (u >> 1) ^ -(u & 1), pos
    if tag == _T_FLOAT:
        if pos + 8 > len(b):
            raise ValueError("truncated float")
        (v,) = struct.unpack_from("<d", b, pos)
        return float(v), pos + 8
    if tag == _T_STR:
        n, pos = _r_varint(b, pos)
        if pos + n > len(b):
            raise ValueError("truncated str")
        return b[pos:pos + n].decode("utf-8"), pos + n
    if tag == _T_BYTES:
        n, pos = _r_varint(b, pos)
        if pos + n > len(b):
            raise ValueError("truncated bytes")
        return b[pos:pos + n], pos + n
    if tag == _T_LIST:
        n, pos = _r_varint(b, pos)
        out = []
        for _ in range(n):
            v, pos = _dec(b, pos)
            out.append(v)
        return out, pos
    if tag == _T_DICT:
        n, pos = _r_varint(b, pos)
        out = {}
        for _ in range(n):
            k, pos = _dec(b, pos)
            v, pos = _dec(b, pos)
            out[str(k)] = v
        return out, pos
    raise ValueError(f"unknown tag {tag}")


def encode_state(state: dict) -> str:
    """dict → `WS1:<base85(zlib(tag-binary))>`（确定性）。"""
    buf = bytearray()
    _enc(state if isinstance(state, dict) else {}, buf)
    raw = zlib.compress(bytes(buf), level=6)
    return PREFIX + base64.b85encode(raw).decode("ascii")


def decode_state(text: Any) -> dict:
    """`WS1:` 二进制优先；旧 JSON 值兼容读回；坏数据 → {}。"""
    if not text:
        return {}
    s = str(text)
    try:
        if s.startswith(PREFIX):
            raw = base64.b85decode(s[len(PREFIX):].encode("ascii"))
            blob = zlib.decompress(raw)
            out, pos = _dec(blob, 0)
            if pos != len(blob) or not isinstance(out, dict):
                return {}
            return out
        v = json.loads(s)
        return v if isinstance(v, dict) else {}
    except Exception:                                      # noqa: BLE001
        return {}


__all__ = ["PREFIX", "encode_state", "decode_state"]
