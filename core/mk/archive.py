"""
分卷副本 —— 把"不可重建的那一层"从 SQLite 里搬出来一份。

为什么需要这个文件：
  文档里写着 raw 是"不可重建层"，但它原本只存在于一个 SQLite 文件里，
  而仓库里没有导出、没有备份。SQLite 主库默认没有页校验和（只有 WAL 帧有），
  一次坏扇区或断电可能静默损坏 —— 损坏的恰好是唯一不能重建的那层。
  索引丢了无所谓，raw 丢了就全丢了。

为什么是 NDJSON 而不是 .db 的拷贝：
  · **人类可读**。二十年后 `zcat | grep` 就能读，不需要 SQLite，
    更不需要我们这个项目的代码。
  · **可分卷**。按月切，一年 12 个文件；坏一个只丢一个月。
  · **可加密**。`age -e` 一个文本文件，比加密一个二进制页表简单得多。
  · **可增量**。追加新事件即可，不需要每次重写全量。

分卷边界的四个用途是同一个：
    一个月 = 一个副本文件 = 一个加密单位 = 一个摘要单元 = 一个继承单位

三种事件（都是只追加、永不改写的那层）：
    {"t":"raw",   ...}   原文
    {"t":"judge", ...}   判断（修订是追加新行，不是 UPDATE）
    {"t":"note",  ...}   你在某条上写下的批注

派生物（heat / idx_chunk / digest / edge）不进副本 —— 它们能从这三个事件
全量重算。这正是 `mk restore` 能成立的原因。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

MANIFEST = "manifest.json"
VERSION = 1


def _month_of(ts: str | None) -> str:
    return (ts or "")[:7] or "0000-00"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------- 导出
def _events(k, since_export: bool = False):
    """把三层不可变数据摊平成 (month, line) 序列。"""
    for r in k.db.execute(
            "SELECT id,sha,body,occurred_at,captured_at,source,voice,deleted_at "
            "FROM raw ORDER BY captured_at, id"):
        yield _month_of(r["captured_at"]), {
            "t": "raw", "id": r["id"], "sha": r["sha"], "body": r["body"],
            "occurred_at": r["occurred_at"], "captured_at": r["captured_at"],
            "source": r["source"], "voice": r["voice"], "deleted_at": r["deleted_at"],
        }
    for r in k.db.execute(
            "SELECT id,raw_id,at,stance,reason,author,supersedes,valid_from,valid_until "
            "FROM judge ORDER BY at, id"):
        yield _month_of(r["at"]), {
            "t": "judge", "id": r["id"], "raw_id": r["raw_id"], "at": r["at"],
            "stance": r["stance"], "reason": r["reason"], "author": r["author"],
            "supersedes": r["supersedes"], "valid_from": r["valid_from"],
            "valid_until": r["valid_until"],
        }
    try:
        for r in k.db.execute("SELECT id,raw_id,at,text,author FROM note ORDER BY at, id"):
            yield _month_of(r["at"]), {
                "t": "note", "id": r["id"], "raw_id": r["raw_id"], "at": r["at"],
                "text": r["text"], "author": r["author"],
            }
    except Exception:
        pass


def _known_keys(path: Path) -> set[tuple[str, str]]:
    """已有文件里的事件键，用于增量追加时去重（幂等）。"""
    seen = set()
    if not path.exists():
        return seen
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "t" in o and "id" in o:
                # raw.id 是 sha 前缀（16 位十六进制），judge/note 是自增整数：
                # 一律按字符串比，别假定它是数字。
                seen.add((o["t"], str(o["id"])))
    return seen


def export(k, out_dir: str | Path, full: bool = False,
           encrypt_to: str | None = None) -> dict:
    """按月写分卷。默认增量（只追加没见过的事件），full=True 重写。

    encrypt_to = 收件人公钥（或密钥名）时，写 `.ndjson.mke` 而不是明文，
    并且每次全量重写（整文件 AEAD 不支持追加）。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[dict]] = {}
    for month, ev in _events(k):
        buckets.setdefault(month, []).append(ev)

    added = rewritten = 0
    files: dict[str, dict] = {}
    pub = None
    if encrypt_to:
        from . import crypto
        pub = crypto.pub_of(encrypt_to)
        suffix = ".ndjson.mke"
    else:
        suffix = ".ndjson"

    for month, evs in sorted(buckets.items()):
        path = out / f"{month}{suffix}"
        if encrypt_to:
            # 整文件 AEAD 不支持追加，所以加密模式每次全量重写。
            # 分卷本来就小（10 万条约 18MB/12 卷），这个代价可以接受。
            plain = ("\n".join(json.dumps(e, ensure_ascii=False) for e in evs) + "\n").encode()
            path.write_bytes(crypto.encrypt_bytes(plain, pub))
            rewritten += 1
            added += len(evs)
            digest = hashlib.sha256(plain).hexdigest()
            body_lines = plain.decode("utf-8").splitlines()
        else:
            if full or not path.exists():
                payload = [json.dumps(e, ensure_ascii=False) for e in evs]
                path.write_text("\n".join(payload) + "\n", encoding="utf-8")
                rewritten += 1
                added += len(evs)
            else:
                seen = _known_keys(path)
                fresh = [e for e in evs if (e["t"], str(e["id"])) not in seen]
                if fresh:
                    with open(path, "a", encoding="utf-8") as f:
                        for e in fresh:
                            f.write(json.dumps(e, ensure_ascii=False) + "\n")
                    added += len(fresh)
            digest = _sha256(path)
            body_lines = path.read_text(encoding="utf-8").splitlines()

        # 统计这一卷（加密卷统计的是明文行数）
        n = {"raw": 0, "judge": 0, "note": 0}
        for line in body_lines:
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            n[o.get("t", "raw")] = n.get(o.get("t", "raw"), 0) + 1
        files[path.name] = {"sha256": digest, "bytes": path.stat().st_size, **n,
                            "lines": sum(n.values()),
                            "enc": bool(encrypt_to)}

    # 清理 full 模式下多余的旧卷（属于"重塑副本"，不是删记忆）
    if full:
        keep = {f"{m}{suffix}" for m in buckets}
        for p in list(out.glob("*.ndjson")) + list(out.glob("*.ndjson.mke")):
            if p.name not in keep:
                p.unlink()

    counts = {t: k.db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
              for t in ("raw", "judge")}
    try:
        counts["note"] = k.db.execute("SELECT count(*) FROM note").fetchone()[0]
    except Exception:
        counts["note"] = 0

    manifest = {
        "version": VERSION,
        "at": k.kv_get("export.at") or None,
        "schema": k.kv_get("schema_version"),
        "embed": {"name": getattr(k._embed, "name", "custom"),
                  "dim": getattr(k._embed, "dim", 0)},
        "counts": counts,
        "enc": bool(encrypt_to),
        "fp": (crypto.fingerprint(pub) if encrypt_to else None),
        "files": files,
    }
    from .util import now
    manifest["at"] = now()
    (out / MANIFEST).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    k.kv_set("export.at", manifest["at"])
    return {"dir": str(out), "added": added, "files": len(files),
            "rewritten": rewritten, "counts": counts,
            "enc": bool(encrypt_to), "fp": manifest["fp"]}


# ---------------------------------------------------------------- 明文读取
def _plain_bytes(path: Path, key) -> bytes:
    """读出一卷的明文。加密卷需要私钥；解不开就报"认证失败"，不是抛栈。"""
    if not path.name.endswith(".mke"):
        return path.read_bytes()
    from . import crypto
    if key is None:
        raise PermissionError(f"{path.name} 是加密的，需要 --key <密钥名>")
    try:
        return crypto.decrypt_file(path, None, key)
    except ValueError:
        # 指纹不符 —— crypto 已经给了"这把钥匙不是给这份文件用的"
        raise
    except Exception as e:
        # 指纹对得上但 tag 验不过：密文被动过
        raise ValueError(f"{path.name} 解密失败 —— 密文被改过或损坏") from e


def _read_plain(path: Path, key) -> list[str]:
    return _plain_bytes(path, key).decode("utf-8").splitlines()


def _digest_plain(path: Path, key) -> str:
    """哈希算在**明文**上 —— 密文每次加密都不同，拿它做校验没有意义。"""
    return hashlib.sha256(_plain_bytes(path, key)).hexdigest()


# ---------------------------------------------------------------- 校验
def verify(k, out_dir: str | Path, key=None) -> dict:
    """核对副本与库。返回 problems 列表，空 = 一致。

    检查四件事，每一件都对应一种真实的丢失方式：
      1. 卷被改过（sha 不符）—— 静默损坏 / 手工编辑
      2. 卷缺失或多余 —— 备份目录被误删 / 混进了别的库
      3. 条数对不上 —— 有的事件没被导出（最危险：以为备了其实没备）
      4. judge.supersedes 指向不存在的行 —— 修订链断了
    """
    out = Path(out_dir)
    problems: list[str] = []
    if not out.exists():
        return {"ok": False, "problems": [f"目录不存在：{out}"], "files": 0}

    mpath = out / MANIFEST
    if not mpath.exists():
        return {"ok": False, "problems": [f"缺 {MANIFEST}：这份副本没被 export 过"],
                "files": 0}
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    on_disk = {p.name for p in list(out.glob("*.ndjson")) + list(out.glob("*.ndjson.mke"))}
    in_manifest = set(manifest.get("files", {}))
    for name in sorted(in_manifest - on_disk):
        problems.append(f"缺文件：{name}")
    for name in sorted(on_disk - in_manifest):
        problems.append(f"多出未登记的文件：{name}（可能是别的库的副本）")

    per_month: dict[str, dict[str, int]] = {}
    total = {"raw": 0, "judge": 0, "note": 0}
    for name in sorted(in_manifest & on_disk):
        path = out / name
        meta = manifest["files"][name]
        cnt = {"raw": 0, "judge": 0, "note": 0}
        try:
            data = _plain_bytes(path, key)
        except PermissionError as e:
            problems.append(str(e))
            return {"ok": False, "problems": problems, "files": len(on_disk),
                    "encrypted": True}
        except ValueError as e:
            problems.append(f"认证失败：{e}")
            per_month[name[:7]] = cnt
            continue
        if hashlib.sha256(data).hexdigest() != meta.get("sha256"):
            problems.append(f"内容被改过：{name}")
        for line in data.decode("utf-8", "replace").splitlines():
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(f"解析失败：{name}（{e}）")
                continue
            t = o.get("t", "raw")
            cnt[t] = cnt.get(t, 0) + 1
        per_month[name[:7]] = cnt
        for t in total:
            total[t] += cnt.get(t, 0)

    db_counts = {t: k.db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                 for t in ("raw", "judge")}
    try:
        db_counts["note"] = k.db.execute("SELECT count(*) FROM note").fetchone()[0]
    except Exception:
        db_counts["note"] = 0
    for t, n in db_counts.items():
        if total.get(t, 0) != n:
            problems.append(f"{t} 条数不一致：库 {n} 条，副本 {total.get(t, 0)} 条")

    # 修订链完整性
    bad = k.db.execute(
        "SELECT count(*) FROM judge j WHERE j.supersedes IS NOT NULL "
        "AND NOT EXISTS (SELECT 1 FROM judge p WHERE p.id=j.supersedes)").fetchone()[0]
    if bad:
        problems.append(f"judge.supersedes 指向不存在的行：{bad} 处")

    # 分月对齐（能定位到是哪一卷少了）
    db_month = {r[0]: r[1] for r in k.db.execute(
        "SELECT substr(captured_at,1,7), count(*) FROM raw GROUP BY 1")}
    for month, cnt in per_month.items():
        if cnt.get("raw", 0) != db_month.get(month, 0):
            problems.append(f"{month} 的 raw 条数不一致：库 {db_month.get(month, 0)}，"
                            f"副本 {cnt.get('raw', 0)}")

    return {"ok": not problems, "problems": problems,
            "files": len(on_disk), "counts": total, "db_counts": db_counts,
            "at": manifest.get("at")}


# ---------------------------------------------------------------- 恢复
def restore(out_dir: str | Path, db_path: str | Path, rebuild: bool = True,
            key=None) -> dict:
    """从分卷副本重建一个库。派生物全部重新生成 —— 这就是"索引可丢弃"的证明。"""
    out = Path(out_dir)
    files = sorted(list(out.glob("*.ndjson")) + list(out.glob("*.ndjson.mke")))
    if not files:
        raise SystemExit(f"{out} 里没有 .ndjson / .ndjson.mke 分卷")

    from .kernel import MiniKernel
    k = MiniKernel(db_path)
    raw_n = judge_n = note_n = 0
    for path in files:
        for line in _read_plain(path, key):
                if not line.strip():
                    continue
                e = json.loads(line)
                t = e.get("t", "raw")
                if t == "raw":
                    k.db.execute(
                        "INSERT OR IGNORE INTO raw(id,sha,body,occurred_at,captured_at,"
                        "source,voice,deleted_at) VALUES(?,?,?,?,?,?,?,?)",
                        (e["id"], e["sha"], e["body"], e.get("occurred_at"),
                         e["captured_at"], e.get("source", "user"),
                         e.get("voice", "self"), e.get("deleted_at")))
                    raw_n += 1
                elif t == "judge":
                    k.db.execute(
                        "INSERT OR IGNORE INTO judge(id,raw_id,at,stance,reason,author,"
                        "supersedes,valid_from,valid_until) VALUES(?,?,?,?,?,?,?,?,?)",
                        (e["id"], e["raw_id"], e["at"], e["stance"], e.get("reason"),
                         e.get("author", "user"), e.get("supersedes"),
                         e.get("valid_from", e["at"]), e.get("valid_until")))
                    judge_n += 1
                elif t == "note":
                    try:
                        k.db.execute(
                            "INSERT OR IGNORE INTO note(id,raw_id,at,text,author) "
                            "VALUES(?,?,?,?,?)",
                            (e["id"], e["raw_id"], e["at"], e["text"],
                             e.get("author", "user")))
                        note_n += 1
                    except Exception:
                        pass
    res = {"raw": raw_n, "judge": judge_n, "note": note_n, "rebuilt": False}
    if rebuild:
        r = k.rebuild_index()
        res["rebuilt"] = True
        res["chunks"] = r["chunks"]
    k.close()
    return res
