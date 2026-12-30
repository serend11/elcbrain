"""
加密 —— 只保护**离开这台机器的副本**，不保护活库。

先把威胁模型说清楚，否则加密只是仪式感：

| 威胁 | 谁来防 |
|---|---|
| 备份被网盘同步走 / U 盘丢了 / 发给继承人 | **本模块** |
| 硬盘被拆、整机被拿走 | 磁盘加密（FileVault / LUKS），不是这里 |
| 有人能登录你的账户 | 防不住。他能在进程里读到密钥 |
| 未来的你反悔，想销毁某一年 | 销毁那把私钥（crypto-shredding）|

**为什么活库不加密**：FTS5 要在明文上建倒排索引，SQLite 也没有原生列加密
（那是 SQLCipher 的活）。把密文塞进 `raw.body` 等于放弃检索 ——
而这个系统存在的理由就是检索。所以边界划在这里：库靠磁盘加密，副本靠这里。

构造：X25519 + HKDF-SHA256 + ChaCha20-Poly1305，也就是 ECIES。
**这是标准件组合，不是自创协议 —— 但它不是 age 格式，不互通。**
要严格的 age 兼容，用 age 命令行；这里要的是"零外部二进制 + 一个文件一把钥匙"。

文件格式（二进制，头 56 字节，其余是密文）：

    magic    4B   "MKE1"
    fp       8B   收件人公钥指纹（用来在解密时给出"钥匙不对"而不是"认证失败"）
    eph     32B   临时公钥（每次加密新生成，绝不重用）
    nonce   12B   ChaCha20-Poly1305 的随机 nonce
    ct       …    密文 + 16B tag

AAD = 前 56 字节的头部。于是改指纹、换临时公钥、动 nonce 都会导致认证失败 ——
头部也是被保护的，不只是内容。

密钥文件是纯文本，方便抄、方便放进保险箱：

    MK-KEY-1
    <私钥 base64>
    <公钥 base64>

私钥文件权限强制 0600，加载时会检查；松了就拒绝。
"""
from __future__ import annotations

import base64
import os
import secrets
from pathlib import Path

MAGIC = b"MKE1"
HEADER_LEN = 4 + 8 + 32 + 12
INFO = b"mk-envelope-v1"
KEY_HEADER = "MK-KEY-1"
DEFAULT_KEYDIR = Path(os.environ.get("MK_KEYDIR") or (Path.home() / ".mk" / "keys"))


class MissingDependency(RuntimeError):
    pass


def _need():
    try:
        from cryptography.hazmat.primitives.asymmetric.x25519 import (
            X25519PrivateKey, X25519PublicKey)
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
        return dict(X25519PrivateKey=X25519PrivateKey, X25519PublicKey=X25519PublicKey,
                    hashes=hashes, serialization=serialization,
                    ChaCha20Poly1305=ChaCha20Poly1305, HKDF=HKDF)
    except ImportError as e:
        raise MissingDependency(
            f"缺依赖 {getattr(e, 'name', 'cryptography')}："
            f"pip install cryptography（加密副本需要它，其余功能不需要）") from e


def avail() -> tuple[bool, str]:
    try:
        _need()
        return True, "可用"
    except MissingDependency as e:
        return False, str(e)


# ---------------------------------------------------------------- 密钥
def keydir() -> Path:
    return DEFAULT_KEYDIR


def _b64e(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def _b64d(s: str) -> bytes:
    return base64.b64decode(s.strip())


def fingerprint(pub_b64: str) -> str:
    import hashlib
    return hashlib.sha256(_b64d(pub_b64)).hexdigest()[:16]


def keygen(name: str = "default", directory: Path | None = None) -> dict:
    """生成一对 X25519 密钥。私钥落地，公钥可以随便给。"""
    d = _need()
    directory = Path(directory) if directory else keydir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.key"
    if path.exists():
        raise FileExistsError(f"密钥已存在：{path}（不覆盖，避免把唯一能解开的钥匙弄丢）")

    priv = d["X25519PrivateKey"].generate()
    priv_raw = priv.private_bytes(
        encoding=d["serialization"].Encoding.Raw,
        format=d["serialization"].PrivateFormat.Raw,
        encryption_algorithm=d["serialization"].NoEncryption())
    pub_raw = priv.public_key().public_bytes(
        encoding=d["serialization"].Encoding.Raw,
        format=d["serialization"].PublicFormat.Raw)

    path.write_text(f"{KEY_HEADER}\n{_b64e(priv_raw)}\n{_b64e(pub_raw)}\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return {"name": name, "path": str(path), "pub": _b64e(pub_raw),
            "fp": fingerprint(_b64e(pub_raw))}


def shred_key(name: str, directory: Path | None = None) -> bool:
    """销毁一把私钥 —— crypto-shredding 的字面实现。

    用这把钥加密过的内容（私环 private.enc）从此永久不可读：
    不是"忘记密码"，是**世界上不再存在能解开它的钥匙**。
    删除不可逆 —— 调用方必须先拿到用户的显式确认。
    """
    directory = directory or keydir()
    path = directory / f"{name}.key"
    if not path.exists():
        return False
    path.unlink()
    return True


def load_key(name_or_path: str, directory: Path | None = None):
    """按名字或路径加载私钥。权限松了直接拒绝 —— 加密的价值一半在操作卫生。"""
    d = _need()
    p = Path(name_or_path)
    if not p.exists():
        base = Path(directory) if directory else keydir()
        p = base / f"{name_or_path}.key"
    if not p.exists():
        raise FileNotFoundError(f"找不到私钥：{p}（用 mk keygen 生成）")

    mode = p.stat().st_mode & 0o777
    if mode & 0o077:
        raise PermissionError(
            f"私钥权限过松（{oct(mode)}）：{p}\n  chmod 600 {p}")

    lines = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(lines) < 2 or lines[0].strip() != KEY_HEADER:
        raise ValueError(f"不是有效的密钥文件：{p}")
    return d["X25519PrivateKey"].from_private_bytes(_b64d(lines[1]))


def pub_of(name_or_path: str, directory: Path | None = None) -> str:
    d = _need()
    p = Path(name_or_path)
    if not p.exists():
        base = Path(directory) if directory else keydir()
        p = base / f"{name_or_path}.key"
    if p.exists():
        lines = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        if len(lines) >= 3:
            return lines[2].strip()
    # 也可能直接给的就是公钥本身
    try:
        raw = _b64d(name_or_path)
        if len(raw) == 32:
            return name_or_path.strip()
    except Exception:
        pass
    raise ValueError(f"既不是密钥文件也不是有效公钥：{name_or_path}")


def list_keys(directory: Path | None = None) -> list[dict]:
    base = Path(directory) if directory else keydir()
    if not base.exists():
        return []
    out = []
    for p in sorted(base.glob("*.key")):
        try:
            lines = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
            pub = lines[2].strip() if len(lines) >= 3 else ""
            out.append({"name": p.stem, "path": str(p), "pub": pub,
                        "fp": fingerprint(pub) if pub else "",
                        "mode": oct(p.stat().st_mode & 0o777)})
        except OSError:
            continue
    return out


# ---------------------------------------------------------------- 信封
def encrypt_bytes(data: bytes, pub_b64: str, kf: dict | None = None) -> bytes:
    d = kf or _need()
    rpub = d["X25519PublicKey"].from_public_bytes(_b64d(pub_b64))
    eph = d["X25519PrivateKey"].generate()
    eph_pub = eph.public_key().public_bytes(
        encoding=d["serialization"].Encoding.Raw,
        format=d["serialization"].PublicFormat.Raw)

    shared = eph.exchange(rpub)
    key = d["HKDF"](algorithm=d["hashes"].SHA256(), length=32, salt=None,
                    info=INFO).derive(shared)

    # 头部存**可读的前 8 个十六进制字符**，不是二进制指纹：
    # 出错时能直接拿去和 `mk keygen --list` 的 fp 对照。
    fp = fingerprint(pub_b64)[:8].encode("ascii")
    nonce = secrets.token_bytes(12)
    header = MAGIC + fp + eph_pub + nonce
    ct = d["ChaCha20Poly1305"](key).encrypt(nonce, data, header)
    return header + ct


def decrypt_bytes(blob: bytes, priv, kf: dict | None = None) -> bytes:
    d = kf or _need()
    if len(blob) < HEADER_LEN + 16:
        raise ValueError("不是有效的加密文件（太短）")
    if blob[:4] != MAGIC:
        raise ValueError(f"不是有效的加密文件（magic={blob[:4]!r}）")
    fp = blob[4:12]
    eph_pub = blob[12:44]
    nonce = blob[44:56]
    header, ct = blob[:HEADER_LEN], blob[HEADER_LEN:]

    my_pub = priv.public_key().public_bytes(
        encoding=d["serialization"].Encoding.Raw,
        format=d["serialization"].PublicFormat.Raw)
    import hashlib
    if hashlib.sha256(my_pub).hexdigest()[:8].encode("ascii") != fp:
        raise ValueError("这把钥匙不是给这份文件用的（指纹不符）")

    shared = priv.exchange(d["X25519PublicKey"].from_public_bytes(eph_pub))
    key = d["HKDF"](algorithm=d["hashes"].SHA256(), length=32, salt=None,
                    info=INFO).derive(shared)
    return d["ChaCha20Poly1305"](key).decrypt(nonce, ct, header)


def encrypt_file(src: str | Path, dst: str | Path, pub_b64: str) -> int:
    data = Path(src).read_bytes()
    blob = encrypt_bytes(data, pub_b64)
    Path(dst).write_bytes(blob)
    return len(blob)


def decrypt_file(src: str | Path, dst: str | Path | None, priv) -> bytes:
    data = decrypt_bytes(Path(src).read_bytes(), priv)
    if dst:
        Path(dst).write_bytes(data)
    return data
