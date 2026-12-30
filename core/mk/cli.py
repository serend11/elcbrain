"""minikernel CLI —— 编辑器降级成派生物，这就是那个"派生物"的最小形态。

v2 加了三个命令，都围绕同一件事：**判断的履历**。
  mk judge     记一条判断（可修订）
  mk timeline  看一条记忆被判断过几次、改口在哪
  mk asof      看某一时刻你相信什么
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from mk import __version__
from mk.kernel import MiniKernel, SCHEMA_VERSION
from mk.scheduler import Scheduler

DEFAULT_DB = os.environ.get("MINIKERNEL_DB", "memory.db")

# 两个后端对应的相似度门槛。不能共用一个数：
# 哈希的无关文档最高约 0.30（碰撞噪声），BGE 的相关文档 0.45–0.66、
# 无关文档 0.27–0.40 —— 用 0.30 会把噪声全部放进排名。
MIN_SIM = {"hashing": "0.30", "bge": "0.42"}


def _cmd_embed(a) -> int:
    """查看 / 切换向量后端。用裸连接，绕开 MiniKernel 的后端解析。"""
    from mk import onnx_embed

    path = a.db or DEFAULT_DB
    ok, why = onnx_embed.avail()

    if not a.use:
        backend = "hashing"
        cur_name = cur_dim = chosen = None
        if Path(path).exists():
            import sqlite3
            try:
                c = sqlite3.connect(path)
                kv = dict(c.execute("SELECT k, v FROM kv").fetchall())
                c.close()
                backend = kv.get("embed.backend") or "hashing"
                cur_name, cur_dim = kv.get("embed.name"), kv.get("embed.dim")
                chosen = kv.get("embed.chosen")
            except sqlite3.OperationalError:
                pass
        print(f"库里记录的后端: {backend}")
        print(f"索引当前是:     {cur_name or '（未建）'}" + (f" dim={cur_dim}" if cur_dim else ""))
        print(f"语义模型:       {'可用' if ok else '不可用'} —— {why}")
        print(f"最低相似度:     {MIN_SIM.get(backend, '?')}")
        if backend == "hashing" and ok and not chosen:
            print()
            print("⚠ 现在的检索只做**字面匹配**。语义模型就在本机，但没启用 ——")
            print("  换个说法（「成本上涨」查「材料涨价了」）会查不到。")
            print("  启用：mk embed --use bge --rebuild")
        elif backend == "hashing" and chosen == "hashing":
            print("\n（你显式选过 hashing，这是有意的：零依赖、确定性。）")
        return 0

    if a.use == "bge" and not ok:
        print(f"不能切到 bge：{why}", file=sys.stderr)
        print(f"  依赖: pip install onnxruntime tokenizers", file=sys.stderr)
        print(f"  模型: 放到 {onnx_embed.model_dir()}/"
              f"（需要 {onnx_embed.MODEL_FILE} 和 {onnx_embed.TOKENIZER_FILE}）",
              file=sys.stderr)
        return 2

    import sqlite3
    # 不能只写 kv 就完事：那样会造出一个"有 kv、没有 raw"的半成品库，
    # 下次打开时迁移会 ALTER 一个不存在的表。库不存在就先正常初始化一遍。
    needs_init = True
    if Path(path).exists():
        try:
            c0 = sqlite3.connect(path)
            needs_init = c0.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='raw'").fetchone() is None
            c0.close()
        except sqlite3.OperationalError:
            needs_init = True
    if needs_init:
        from mk.embed import HashingEmbedder
        MiniKernel(path, embedder=HashingEmbedder()).close()

    c = sqlite3.connect(path)
    c.execute("CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT)")
    for k, v in (("embed.backend", a.use), ("vec.min_sim", MIN_SIM[a.use]),
                 ("digest.min_sim", MIN_SIM[a.use]),
                 ("conflict.min_sim", "0.50" if a.use == "bge" else "0.40"),
                 ("embed.chosen", a.use)):
        c.execute("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, v))
    c.commit()
    c.close()
    print(f"已切到 {a.use}（vec.min_sim={MIN_SIM[a.use]}）。")

    if not a.rebuild:
        print("维度变了，必须重建索引：mk embed --use %s --rebuild" % a.use)
        return 0

    k = MiniKernel(path)
    r = k.rebuild_index()
    print(f"重建完成：{r['docs']} 条原文 → {r['chunks']} 块向量，"
          f"边 {r['edges']} 条，{r['seconds']}s")
    k.close()
    return 0


def fmt(r: dict, i: int) -> str:
    heat = "·" * int((r["heat"] or 0) * 10)
    src = r["source"]
    ts = (r["occurred_at"] or r["captured_at"] or "")[:16].replace("T", " ")
    body = r["body"].replace("\n", " ")[:160]
    tags = []
    if r.get("cold"):
        tags.append("冷层")
    # 来源标记：亲历的不标（默认），只有"不是我自己经历的"才需要提醒。
    # 这是来源监控的界面层 —— 不改排序，改的是你该给它多少信任。
    voice = r.get("voice") or "self"
    if voice == "quoted":
        tags.append("听说")
    elif voice == "other":
        tags.append("转述")
    if r.get("routes"):
        tags.append("+".join(r["routes"]))
    if r.get("merged"):
        tags.append(f"合并{len(r['merged'])}条")
    tail = ("  [" + " ".join(tags) + "]") if tags else ""
    line = f"{i:>2}. [{r['id']}] {ts}  ({src}) {heat}{tail}\n    {body}"
    for j in (r.get("judges") or []):
        line += f"\n    └ {j['stance']}: {j.get('reason') or ''}"
    return line


_NO_WARN = {"encode", "embed", "export", "verify", "restore", "journal", "sql",
            "index", "rebuild", "consolidate", "tick", "chain", "keygen"}


def _warn_if_degraded(k, cmd: str) -> None:
    """在检索类命令上提醒"你正在用词形后端"。

    走 stderr，不污染管道输出（`mk recall x | grep ...` 照常）。
    只在**没选过**后端时提示——选过 hashing 就是决定，不该再唠叨。
    """
    if cmd in _NO_WARN:
        return
    st = k.embed_status()
    if not st["degraded"]:
        return
    print(f"提示：{st['hint']}", file=sys.stderr)


ROUTE_ZH = {"fts": "全文", "vec": "语义", "near": "邻近", "digest": "摘要",
           "ppr": "联想", "alias": "别名", "graph": "图路", "recent": "近期",
           "followup": "追问", "unindexed": "未索引兜底"}


def explain_line(x: dict, meta: dict, k) -> str:
    """把一条结果为什么被想起串成一句话（五层证据的正面输出）。

    层级全来自既有机制：路由命中 → 联想路径 → 你的判断履历 →
    置信度 → 时间线索/别名 → 当时的调质状态。措辞如实，不夸大。"""
    parts = []
    rs = [ROUTE_ZH.get(r, r) for r in sorted(x.get("routes") or [])]
    if rs:
        parts.append("经" + "+".join(rs))
    paths = (meta or {}).get("ppr_paths") or {}
    via = paths.get(x["id"])
    if via:
        row = k.db.execute("SELECT body FROM raw WHERE id=?", (via,)).fetchone()
        if row:
            parts.append(f"沿「{row['body'][:16]}」联想而来")
    n_j = k.db.execute("SELECT count(*) FROM judge WHERE raw_id=?",
                       (x["id"],)).fetchone()[0]
    if n_j:
        parts.append(f"你判断过 {n_j} 次")
    cert = (meta or {}).get("certainty") or {}
    if cert.get("level"):
        parts.append(f"置信度 {cert['level']}")
    tm = (meta or {}).get("time") or {}
    if tm.get("cue"):
        parts.append(f"时间线索「{tm['cue']}」已硬过滤" if not tm.get("future")
                     else f"时间线索「{tm['cue']}」→ 前瞻")
    names = ("多巴胺", "去甲", "血清素", "乙酰胆碱", "皮质醇")
    hot = [(n, v) for n, v in zip(names, k.mod_state()["levels"].values())
           if v >= 0.3]
    if hot:
        parts.append("当前" + "、".join(f"{n}偏高" for n, _ in hot))
    al = (meta or {}).get("alias")
    if al:
        parts.append("别名关联 " + "、".join(al))
    return "  ↳ 依据：" + ("；".join(parts) if parts else "唯一命中（无补充证据）")


DATE_IN_NAME = __import__("re").compile(r"(20\d{2})-(\d{1,2})-(\d{1,2})")


def parse_import(path: str) -> tuple[list[dict], str]:
    """把用户带来的文件/目录解析成 [(body, occurred_at)]。

    三种形态，自动识别：
      · .json       —— 通用列表导出（微信/QQ/备忘录导出），键名按
                       msg/text/content/body 取正文，time/timestamp/
                       createTime/date 取时间；也认我们自己 export 的格式
      · 目录        —— 走 *.md/*.txt，**文件名里的日期**就是发生时间
                       （"2025-03-14 会议纪要.md"），内容按空行切段
      · .txt 单文件 —— 同上按段切
    """
    p_ = __import__("pathlib").Path(path)
    items: list[dict] = []

    def _para(text: str, at: str | None) -> int:
        n = 0
        for seg in __import__("re").split(r"\n\s*\n", text):
            seg = seg.strip()
            if len(seg) >= 2:
                items.append({"body": seg, "occurred_at": at})
                n += 1
        return n

    if p_.is_dir():
        # 真实用户的导出必然是多层文件夹（"我的导出/微信/…/chat.json"）——
        # 只扫顶层会让第一次导入只剩几个零散文件（真实用户实测踩中）。
        files = sorted([f for f in p_.rglob("*")
                        if f.is_file() and f.suffix.lower() in (".md", ".txt", ".json")])
        n_json = 0
        for f in files:
            if f.suffix.lower() == ".json":
                sub, _ = parse_import(str(f))   # 目录里的 JSON 递归走同一解析
                items.extend(sub)
                n_json += 1
                continue
            m = DATE_IN_NAME.search(f.name)
            at = (f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
                  "T09:00:00+00:00") if m else None
            _para(f.read_text(encoding="utf-8", errors="ignore"), at)
        kind = f"目录（{len(files) - n_json} 个文件 + {n_json} 个 JSON）"
    elif p_.suffix.lower() == ".json":
        data = json.loads(p_.read_text(encoding="utf-8", errors="ignore"))
        records = data.get("memories") if isinstance(data, dict) else data
        if isinstance(data, dict) and not isinstance(records, list):
            # 真实微信导出工具的形态：{"MsgList": [...]}——找到第一个
            # "列表全是字典"的值就是记录集，不猜死键名。
            records = next((v for v in data.values()
                            if isinstance(v, list) and v
                            and all(isinstance(x, dict) for x in v)), None)
        if not isinstance(records, list):
            raise ValueError(
                f"{p_.name}: 没认出记录列表（需要 JSON 数组，或含 "
                "memories/MsgList 之类的列表键）")
        import datetime as _dtm
        for r in records:
            if not isinstance(r, dict):
                continue
            body = next((r[k_] for k_ in ("msg", "text", "content", "body",
                                          "Msg", "message")
                         if r.get(k_)), "")
            at = next((r[k_] for k_ in ("time", "timestamp", "createTime",
                                        "CreateTime", "create_time", "date",
                                        "occurred_at")
                       if r.get(k_) is not None), None)
            # Unix 时间戳（10 位秒 / 13 位毫秒）→ ISO：字符串比较才能活
            if at is not None:
                try:
                    n = float(at)
                    at = _dtm.datetime.fromtimestamp(
                        n / (1000 if n > 1e11 else 1),
                        _dtm.timezone.utc).isoformat(timespec="seconds")
                except (TypeError, ValueError, OverflowError, OSError):
                    pass
            if body:
                items.append({"body": str(body), "occurred_at": at})
        kind = "JSON 导出"
    else:
        _para(p_.read_text(encoding="utf-8", errors="ignore"), None)
        kind = "文本文件"
    return items, kind


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="mk",
        description=f"mk-memory v{__version__} (schema v{SCHEMA_VERSION})",
    )
    p.add_argument(
        "-V", "--version",
        action="version",
        version=f"mk-memory {__version__} (schema v{SCHEMA_VERSION})",
    )
    p.add_argument("--db", default=DEFAULT_DB)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("encode", help="写入（不等索引）")
    e.add_argument("text", nargs="?")
    e.add_argument("--file", "-f")
    e.add_argument("--source", default="user")
    e.add_argument("--occurred-at", dest="occurred_at")
    e.add_argument("--voice", choices=["self", "quoted", "other"], default="self",
                   help="谁在说话：我经历的 / 我读到的 / 别人说的")

    r = sub.add_parser("recall", help="检索（三路召回 + 图扩展）")
    r.add_argument("q")
    r.add_argument("-k", type=int, default=5)
    r.add_argument("--since")
    r.add_argument("--until")
    r.add_argument("--as-of", dest="as_of")
    r.add_argument("--stance", choices=["agree", "disagree", "unsure", "pin"])
    r.add_argument("--time-field", choices=["auto", "captured", "occurred"],
                   default="auto")
    r.add_argument("--cold", action="store_true", help="热层不够时也翻冷层（默认就会）")
    r.add_argument("--explain", action="store_true",
                   help="每条结果附证据链（为什么想起它）")
    r.add_argument("--context", action="store_true",
                   help="连那天相邻的事件一起带出来（情景上下文）")
    r.add_argument("--with-context", dest="with_context", action="store_true",
                   help="按当下情境重排（阶段6）：同一句话在不同局面下想起不同的")
    r.add_argument("--emotional", action="store_true",
                   help="按情态重排（阶段10）：心情差时更容易想起同类的事")

    us = sub.add_parser("use", help="真实反馈：这条我用了（排序器唯一的真实标签）")
    us.add_argument("id")
    us.add_argument("--query", "-q", help="当时搜的是什么；默认取最近一次检索")
    us.add_argument("--wrong", action="store_true", help="标成误命中：不是这条")
    us.add_argument("--note", default="")

    ju = sub.add_parser("judge", help="记一条判断（可修订）")
    ju.add_argument("id")
    ju.add_argument("stance", choices=["agree", "disagree", "unsure", "pin"])
    ju.add_argument("reason", nargs="?", default="")
    ju.add_argument("--supersedes", type=int, default=None)
    ju.add_argument("--author", default="user")

    tl = sub.add_parser("timeline", help="一条记忆的判断履历")
    tl.add_argument("id")

    ao = sub.add_parser("asof", help="某一时刻我相信什么")
    ao.add_argument("at")
    ao.add_argument("--stance", choices=["agree", "disagree", "unsure", "pin"])
    ao.add_argument("-k", type=int, default=20)

    rs = sub.add_parser("resurface", help="主动浮现（该被想起的几条）")
    rs.add_argument("-n", type=int, default=3)

    dg = sub.add_parser("digest", help="查看摘要树")
    dg.add_argument("--level", type=int, default=None)
    dg.add_argument("-n", type=int, default=10)

    sub.add_parser("index", help="建索引（异步 worker 干的活）")
    sub.add_parser("rebuild", help="丢弃并重建全部索引")
    sub.add_parser("consolidate", help="跑一次巩固")
    sub.add_parser("tick", help="跑所有到期的任务")
    sub.add_parser("stats", help="统计")
    sub.add_parser("health", help="索引健康度")
    sub.add_parser("mood", help="当前情态（内部状态，不是给用户看的仪表盘）")

    exm = sub.add_parser("exam", help="自我考试：各域掌握度 + 年级 + 学习进度（发育蓝图）")
    exm.add_argument("--json", action="store_true")
    exm.add_argument("--redescribe", action="store_true", help="考完做 E3 重描述出规则卡")
    exm.add_argument("--practice", action="store_true", help="考完按 Learning Progress 练一次")

    cs = sub.add_parser("cause", help="因果检验：行动-结果列联表 + 安慰剂反证（Pearl L1）")
    cs.add_argument("--json", action="store_true")
    cs.add_argument("--window", type=float, default=72.0, help="结果窗口（小时）")
    cs.add_argument("--do", metavar="ACT", default=None,
                    help="登记干预预测（自然实验，Pearl L2）")

    cj = sub.add_parser("cause-journal",
                        help="journal 因果边：动作→结果的统计因果图（lift/conf）")
    cj.add_argument("--json", action="store_true")
    cj.add_argument("--mine", action="store_true", help="重算全表（幂等）")
    cj.add_argument("--world", default=None)
    cj.add_argument("--action", default=None)
    cj.add_argument("--days", type=float, default=None, help="只取最近 N 天（默认全量）")
    cj.add_argument("--min-hits", type=int, default=2)
    cj.add_argument("--limit", type=int, default=20)

    lm = sub.add_parser("lm", help="n-gram 语言模型：训练+阶数扫描+校准（困惑度接管校准）")
    lm.add_argument("--holdout", type=float, default=0.3, help="留出比例（按时间，后 N 训练）")
    lm.add_argument("--json", action="store_true")

    mw = sub.add_parser("mood-why", help="情绪归因：为什么沉（有记录说原因，没记录不编）")
    mw.add_argument("--days", type=float, default=7)
    mw.add_argument("--json", action="store_true")

    so = sub.add_parser("social", help="把一句评价内化（谁说的/什么类/改了情绪）")
    so.add_argument("text")
    so.add_argument("--who", default="user")
    so.add_argument("--json", action="store_true")

    pr = sub.add_parser("promise", help="承诺：我答应了什么（撤销必须留理由）")
    pr.add_argument("--make", metavar="内容", default=None)
    pr.add_argument("--to", default="self")
    pr.add_argument("--due", default=None)
    pr.add_argument("--done", metavar="ID", default=None)
    pr.add_argument("--drop", metavar="ID", default=None)
    pr.add_argument("--reason", default=None)
    pr.add_argument("--json", action="store_true")

    st = sub.add_parser("story", help="自传体叙事：把记忆排成章节（我是谁的故事线）")
    st.add_argument("--json", action="store_true")

    bp = sub.add_parser("bpe", help="BPE 子词：从库语料学词级单元（压缩率/样例）")
    bp.add_argument("--merges", type=int, default=200)
    bp.add_argument("--json", action="store_true")

    be = sub.add_parser("bpe-encode", help="用 BPE 规则切分一段文本")
    be.add_argument("text")
    be.add_argument("--json", action="store_true")

    rn = sub.add_parser("rnn", help="微型 RNN：隐状态自发词类（路径③，语义雏形）")
    rn.add_argument("--texts", type=int, default=40)
    rn.add_argument("--hidden", type=int, default=24)
    rn.add_argument("--epochs", type=int, default=2)
    rn.add_argument("--json", action="store_true")

    hd = sub.add_parser("hd", help="HDC：把 role=填充 编码成结构向量再解绑恢复（路径②）")
    hd.add_argument("pairs", help='至少一对 role=填充，空格分隔，如 "客户=甲 项目=乙"')
    hd.add_argument("--json", action="store_true")

    lmn = sub.add_parser("lm-next", help="下一个 token 的概率分布（context 给前文）")
    lmn.add_argument("context", help="前文（一句话/几个词）")
    lmn.add_argument("--top", type=int, default=5)
    lmn.add_argument("--json", action="store_true")

    pri = sub.add_parser("primitive", help="结构原语：跨图式复用的有序片段（组合性证据）")
    pri.add_argument("--json", action="store_true")

    cmp_ = sub.add_parser("compose", help="跨图式组合：A 的骨架 + B 的槽位值（造的，不写库）")
    cmp_.add_argument("a", help="骨架来源图式")
    cmp_.add_argument("b", help="值来源图式")
    cmp_.add_argument("--json", action="store_true")

    trf = sub.add_parser("transfer", help="少样本迁移：用命中原语的来源图式给新文本补全（建议非事实）")
    trf.add_argument("text", help="新域的一段文字")
    trf.add_argument("--json", action="store_true")

    why = sub.add_parser("why", help="反事实推演：如果没做 X 会怎样（模型推演，非事实）")
    why.add_argument("act", nargs="?", default=None, help="行为（决定:对象），省略取最强候选")
    why.add_argument("--json", action="store_true")

    bod = sub.add_parser("body", help="身体向量：睡眠压力 / 昼夜警觉 / 合成警觉（双过程模型）")
    bod.add_argument("--json", action="store_true")

    rst = sub.add_parser("rest", help="睡一觉（Process S 按 τ_s 放电，写回并进 journal）")
    rst.add_argument("--hours", type=float, default=8.0)
    rst.add_argument("--quality", type=float, default=1.0, help="睡眠质量 0..1（浅睡放电慢）")
    rst.add_argument("--json", action="store_true")
    sub.add_parser("journal", help="审计日志").add_argument("-n", type=int, default=20)

    sv2 = sub.add_parser("serve", help="本地 Web 桥（桥接层在 bridge/）")
    sv2.add_argument("--host", default="127.0.0.1")
    sv2.add_argument("--port", type=int, default=4174)

    mc = sub.add_parser("mcp", help="MCP 服务（stdio）")
    mc.add_argument("--install", metavar="CLIENT",
                    help="一键接入：cursor / claude / qoder / trae / codex")
    mc.add_argument("--detect", action="store_true")

    em = sub.add_parser("embed", help="查看/切换向量后端（哈希 ↔ 本地语义模型）")
    em.add_argument("--use", choices=["bge", "hashing"],
                    help="切换后端；切换后必须 rebuild（维度变了）")
    em.add_argument("--rebuild", action="store_true", help="切换后立刻重建索引")

    px = sub.add_parser("proxy", help="跨 agent 采集代理（把对话记进记忆库）")
    px.add_argument("--upstream", default=os.environ.get("MK_UPSTREAM", ""),
                    help="上游 base_url，例 https://api.openai.com")
    px.add_argument("--agent", default=os.environ.get("MK_AGENT", "unknown"),
                    help="这一路是谁（记进 source=agent:<name>）")
    px.add_argument("--host", default="127.0.0.1", help="默认只听本机")
    px.add_argument("--port", type=int, default=8787)
    px.add_argument("--min-chars", dest="min_chars", type=int, default=12)
    px.add_argument("--record-tools", action="store_true")
    px.add_argument("--user-only", action="store_true")

    ex = sub.add_parser("export", help="导出分卷副本（按月，人类可读的 NDJSON）")
    ex.add_argument("--dir", required=True, help="副本目录")
    ex.add_argument("--full", action="store_true", help="重写全部，而不是增量追加")
    ex.add_argument("--encrypt-to", dest="encrypt_to", default=None, metavar="密钥名|公钥",
                    help="加密副本（写 .ndjson.mke）；需要 pip install cryptography")

    vf = sub.add_parser("verify", help="核对副本与库是否一致")
    vf.add_argument("--dir", required=True)
    vf.add_argument("--key", default=None, help="副本加密时需要的私钥名")

    rs = sub.add_parser("restore", help="从分卷副本重建一个库")
    rs.add_argument("--dir", required=True)
    rs.add_argument("--to", required=True, help="目标库路径（不存在则新建）")
    rs.add_argument("--no-rebuild", dest="no_rebuild", action="store_true",
                    help="只灌原文，不重建索引")
    rs.add_argument("--key", default=None, help="副本加密时需要的私钥名")

    kg = sub.add_parser("keygen", help="生成加密密钥对（私钥 0600，公钥可外发）")
    kg.add_argument("--name", default="default")
    kg.add_argument("--dir", default=None, help="密钥目录，默认 ~/.mk/keys")
    kg.add_argument("--list", action="store_true", help="列出已有密钥，不生成")

    br = sub.add_parser("brief", help="会话简报（路由不是内容；字节预算内三段）")
    br.add_argument("--save", action="store_true", help="生成并存入 kv，供会话层读取")
    br.add_argument("--cached", action="store_true", help="读缓存（版本号校验，过期/不匹配则重生成）")

    wm = sub.add_parser("wm", help="工作记忆：此刻在想什么（4 槽，30 分钟过期）")
    wm.add_argument("--clear", action="store_true")

    it = sub.add_parser("intend", help="前瞻记忆：登记一件将来要做的事")
    it.add_argument("what")
    it.add_argument("--due", default=None, help="时间触发，如 2026-11-25 或 2026-11-25T09:00")
    it.add_argument("--on", dest="on_topic", default=None, help="话题触发：再聊到这个就提醒")
    it.add_argument("--from", dest="raw_id", default=None, help="由哪条记忆引出")

    ils = sub.add_parser("intents", help="列出前瞻记忆")
    ils.add_argument("--all", action="store_true", help="含已完成")
    ils.add_argument("--due", action="store_true", help="只看已到期的")

    dn = sub.add_parser("done", help="把一条前瞻记忆标记为完成")
    dn.add_argument("id", type=int)

    asr = sub.add_parser("assess", help="元认知：我有多确定能找到（不知道就说不确定）")
    asr.add_argument("q")
    asr.add_argument("-k", type=int, default=5)

    xp = sub.add_parser("expunge", help="全库物理擦除（不可逆；碑还在，字没了）")
    xp.add_argument("--yes", action="store_true")

    sh3 = sub.add_parser("shred", help="销毁一把私钥（crypto-shredding）：它加密过的私环永久不可读")
    sh3.add_argument("--key", required=True, help="要销毁的密钥名")
    sh3.add_argument("--yes", action="store_true", help="跳过确认（脚本用）")

    scm = sub.add_parser("schemas", help="图式：列出候选簇（同类事件 ≥3）与已登记图式")
    scm.add_argument("--build", action="store_true",
                     help="把够格的候选簇**一步登记**（同类 ≥3 条、共同元素 ≥2）")
    sb = sub.add_parser("schema-build", help="从候选簇登记图式（人确认后执行）")
    sb.add_argument("cluster", type=int, help="候选簇编号（见 schemas 输出）")
    sb.add_argument("--days", type=int, default=90)

    ab = sub.add_parser("abstract", help="抽象（阶段0）：从同类条目抽公共槽位结构")
    ab.add_argument("--scope", default=None,
                    help="抽取范围词（如 星火）；不给则全批聚类，每簇一个")
    ab.add_argument("--check", action="store_true",
                    help="只看信息量与触发状态，不写表")
    ab.add_argument("--json", action="store_true", help="机器可读输出")

    st = sub.add_parser("step", help="预演（阶段1）：推演接下来最可能发生什么")
    st.add_argument("--context", action="append", default=None,
                    help="当下情境（可多次；不给则用库里最近三条）")
    st.add_argument("--candidates", default=None,
                    help="候选用 | 分隔（评测/三选一）；不给则自己生成")
    st.add_argument("--action", default=None, help="打算做什么（可选，影响打分）")
    st.add_argument("-k", type=int, default=3)
    st.add_argument("--json", action="store_true", help="机器可读输出")

    pol = sub.add_parser("policy", help="策略学习：看哪档「怎么想」更管用")
    pol.add_argument("--stats", action="store_true")
    pol.add_argument("--settle", action="store_true", help="结算 7 天前的运行")
    pol.add_argument("--json", action="store_true")

    spl = sub.add_parser("split", help="结构学习：把图式按区分词一分为二")
    spl.add_argument("scope", help="图式的 scope_key（如 星火）")
    spl.add_argument("--json", action="store_true")

    mrg = sub.add_parser("merge", help="结构学习：把两个同构图式归并成一个")
    mrg.add_argument("a", nargs="?", default=None, help="图式 A（省略则自动扫全库）")
    mrg.add_argument("b", nargs="?", default=None, help="图式 B（只给 A 则自动找搭档）")
    mrg.add_argument("--json", action="store_true")

    gen = sub.add_parser("schema-gen", help="从图式造新实例（多槽重采样，不写库）")
    gen.add_argument("scope", help="图式的 scope_key（如 星火）")
    gen.add_argument("--n", type=int, default=1)
    gen.add_argument("--seed", type=int, default=None, help="固定种子（可复现）")
    gen.add_argument("--json", action="store_true")

    shp = sub.add_parser("shadow", help="影子预测：让数据流自己产生误差信号")
    shp.add_argument("--stats", action="store_true", help="只看统计")
    shp.add_argument("--limit", type=int, default=40)
    shp.add_argument("--json", action="store_true")

    agp = sub.add_parser("agenda", help="议程：现在最该想哪一件")
    agp.add_argument("--json", action="store_true")
    thp = sub.add_parser("think", help="只为议程第一名想一次（预算不足就不想）")
    thp.add_argument("--json", action="store_true")
    gnp = sub.add_parser("generate", help="组合生成：用图式槽位造出库里没有的实例")
    gnp.add_argument("-n", type=int, default=3)
    gnp.add_argument("--json", action="store_true")

    sy = sub.add_parser("say", help="说话：跟它说一句（不给则让它主动开口）")
    sy.add_argument("text", nargs="?", default=None, help="要说的话；不给则看它想不想说")
    sy.add_argument("--json", action="store_true", help="机器可读输出")

    pr = sub.add_parser("predict", help="预测与对账（阶段2）：登记 / 裁决 / 统计")
    pr.add_argument("claim", nargs="?", default=None, help="预测内容（不给则列出未结）")
    pr.add_argument("--horizon", default=None, help="何时能知道对错（ISO 时间，必填）")
    pr.add_argument("--falsifier", default=None, help="怎么算错（必填）")
    pr.add_argument("--confidence", type=float, default=0.6)
    pr.add_argument("--category", default="", help="分类别统计用（项目/家庭/健康…）")
    pr.add_argument("--basis", default="", help="依据 id，逗号分隔")
    pr.add_argument("--settle", default=None, metavar="ID", help="裁决一条预测")
    pr.add_argument("--outcome", choices=["hit", "miss", "void"])
    pr.add_argument("--note", default="")
    pr.add_argument("--stats", action="store_true", help="分类命中率 + 校准")
    pr.add_argument("--list", action="store_true", help="未结预测")
    pr.add_argument("--all", action="store_true", help="配合 --list：含已裁决")
    pr.add_argument("--json", action="store_true", help="机器可读输出")

    tn = sub.add_parser("tension", help="显著性（阶段3）：现在该不该想，为什么")
    tn.add_argument("--json", action="store_true")

    rc = sub.add_parser("recombine", help="空闲重组（阶段3）：生成发散候选（有 TTL）")
    rc.add_argument("--n", type=int, default=10, help="扫描后最多看几个")
    rc.add_argument("--keep", type=int, default=5, help="落库几个（默认 5）")
    rc.add_argument("--json", action="store_true")

    hy = sub.add_parser("hypotheses", help="发散候选：列表 / 统计")
    hy.add_argument("--all", action="store_true", help="含已裁决")
    hy.add_argument("--stats", action="store_true", help="采纳率/拒绝率")
    hy.add_argument("--json", action="store_true")

    h1 = sub.add_parser("hypothesis", help="裁决一个候选（accept/reject，拒绝也要理由）")
    h1.add_argument("id")
    g = h1.add_mutually_exclusive_group(required=True)
    g.add_argument("--accept", action="store_true")
    g.add_argument("--reject", action="store_true")
    h1.add_argument("--note", default="")

    cx = sub.add_parser("context", help="当下情境（阶段6）：推入 / 查看 / 衰减 / 清空")
    cx.add_argument("--push", default=None, metavar="KEY",
                    help="推入一条情境（如 project:星火 / person:张伟 / topic:预算）")
    cx.add_argument("--from-text", dest="from_text", default=None,
                    help="从一段文本推（人名 → person:；命中 schema → topic:）")
    cx.add_argument("--weight", type=float, default=0.6)
    cx.add_argument("--source", default="manual")
    cx.add_argument("--decay", action="store_true", help="立刻按半衰 6h 折算一次")
    cx.add_argument("--clear", action="store_true", help="清空（留痕）")
    cx.add_argument("--all", action="store_true", help="含已归零的槽")
    cx.add_argument("--json", action="store_true")

    rcx = sub.add_parser("reconstruct", help="重构式回忆（阶段7）：索引往 schema 拉，raw 不动")
    rcx.add_argument("--id", default=None, metavar="RAW_ID", help="对这条做一次重构")
    rcx.add_argument("--due", action="store_true", help="列出该重构的（取用 ≥5 次）")
    rcx.add_argument("--traces", action="store_true", help="看重构痕迹（before/after diff）")
    rcx.add_argument("--raw", default=None, metavar="RAW_ID", help="配合 --traces：只看这条")
    rcx.add_argument("--json", action="store_true")

    idl = sub.add_parser("idle", help="空闲三模式（阶段8）：发散 / 整理 / 反刍")
    idl.add_argument("--minutes", type=int, default=10)
    idl.add_argument("--modes", default=None, help="逗号分隔：diverge,consolidate,ruminate")
    idl.add_argument("--ruminate", default=None, metavar="CLUSTER",
                     help="对某个簇反刍一次（同簇 ≤3 次止损）")
    idl.add_argument("--runs", action="store_true", help="看运行账本")
    idl.add_argument("--stats", action="store_true")
    idl.add_argument("--json", action="store_true")

    bdg = sub.add_parser("budget", help="认知预算（阶段9）：今日余额 / 扣费 / 该多想几步")
    bdg.add_argument("--charge", default=None, metavar="ACTION",
                     help="扣一笔：recall / simulate / diverge / ruminate")
    bdg.add_argument("--cost", type=float, default=1.0)
    bdg.add_argument("--plan", nargs=2, type=float, default=None,
                     metavar=("UNCERTAINTY", "CONSEQUENCE"), help="该多想几步（0..1）")
    bdg.add_argument("--fatigue", type=float, default=0.0)
    bdg.add_argument("--day", default=None, help="指定日期（默认今天）")
    bdg.add_argument("--json", action="store_true")

    emo = sub.add_parser("emotion", help="情绪接回（阶段10）：材料→情态 / 开口阈值")
    emo.add_argument("--absorb", type=int, default=None, metavar="DAYS",
                     help="把最近 N 天的材料评价写回情态")
    emo.add_argument("--speak", type=float, default=None, metavar="URGE",
                     help="有这个冲动（0..1）会不会开口")
    emo.add_argument("--recall", default=None, metavar="QUERY",
                     help="按情态做一次一致性回忆")
    emo.add_argument("--json", action="store_true")

    slc = sub.add_parser("decide", help="选择（阶段11）：Go/NoGo + 互斥 + 冷却")
    slc.add_argument("--option", action="append", default=None, metavar="ACTION:VALUE:CONFLICT[:GROUP]",
                     help="候选，可多次；如 --option 约客户聊:0.5:0.05:客户")
    slc.add_argument("--history", action="store_true")
    slc.add_argument("--json", action="store_true")

    per = sub.add_parser("person", help="他人模型（阶段12/G5）：他会怎么反应")
    per.add_argument("--build", default=None, metavar="NAME", help="重建某人的模型")
    per.add_argument("--advise", default=None, metavar="NAME", help="该不该跟他提")
    per.add_argument("--topic", default=None)
    per.add_argument("--list", action="store_true")
    per.add_argument("--json", action="store_true")

    dcp = sub.add_parser("decouple", help="情绪脱钩（G3）：旧事的电荷降一点，内容保留")
    dcp.add_argument("--rounds", type=int, default=1, help="跑几轮（每轮 +0.15，上限 0.8）")
    dcp.add_argument("--json", action="store_true")

    im = sub.add_parser("import", help="批量导入已有记忆（JSON 导出 / Markdown 目录 / txt）")
    im.add_argument("path", help="文件或目录")
    im.add_argument("--source", default="import", help="来源标记（默认 import）")
    im.add_argument("--no-index", action="store_true", help="导入后不自动建索引")

    tr = sub.add_parser("train", help="训练排序器：从库自己的错题里学权重")
    tr.add_argument("--items", type=int, default=300, help="最多用多少条造题")
    tr.add_argument("--probes", type=int, default=60, help="留出集最多多少条")
    tr.add_argument("--epochs", type=int, default=400)
    tr.add_argument("--apply", action="store_true",
                    help="训练后直接上线（默认只在影子模式记录，不改序）")

    rk = sub.add_parser("rank", help="排序器：状态 / 权重 / 影子对照 / 开关")
    rk.add_argument("--mode", choices=["off", "shadow", "on"],
                    help="off=用常量权重  shadow=只记录不改序  on=真的重排")
    rk.add_argument("--diff", action="store_true", help="跑一条查询，看它会怎么改序")
    rk.add_argument("query", nargs="?", help="配合 --diff 的查询")

    cv = sub.add_parser("curve", help="能力曲线：库变大时检索是更准还是更糊")
    cv.add_argument("--probes", type=int, default=30)
    cv.add_argument("--buckets", type=int, default=4)

    dm = sub.add_parser("daemon", help="常驻调度：定时跑 tick（衰减/摘要/重放/浮现）")
    dm.add_argument("--interval", type=float, default=300, help="tick 间隔秒数（默认 300）")
    dm.add_argument("--max-ticks", type=int, default=None)

    dl = sub.add_parser("daily", help="今天该对你说的话（一年前/冷层/改口/矛盾/前瞻）")

    al = sub.add_parser("alias", help="别名：老张 = 张伟（显式 1.0 参与检索；规则 0.6 只做候选）")
    al.add_argument("pair", nargs="*", help="别名 正名（声明）")
    al.add_argument("--list", action="store_true")
    al.add_argument("--confirm", nargs=2, metavar=("别名", "正名"),
                    help="把规则候选升级为显式")

    sp = sub.add_parser("supersede", help="事实覆盖：新事实取代旧事实（人确认后执行）")
    sp.add_argument("old", help="被取代的旧条目 id")
    sp.add_argument("--by", dest="by", required=True, help="取代它的新条目 id")
    sp.add_argument("--reason", default="", help="一句话理由（进审计链）")

    sv = sub.add_parser("visibility", help="标注一条记忆的公开面（private/public）")
    sv.add_argument("id")
    sv.add_argument("vis", choices=["private", "legacy", "engraved"])

    sl = sub.add_parser("seal", help="封存年度信物：公开面（明文）+ 私面（加密给传承人）")
    sl.add_argument("--year", required=True, help="封存哪一年，如 2026")
    sl.add_argument("--to", dest="to_key", default=None, help="传承人密钥名|公钥（legacy 环加密）")
    sl.add_argument("--owner", dest="owner_key", default=None,
                    help="主人遗嘱钥（private 环加密；销毁此钥=私环永久不可读）")
    sl.add_argument("--dir", default="信物", help="信物输出目录（默认 信物/）")

    rp = sub.add_parser("replay", help="序列重放（SWR）：把最近的先后练成直路")
    rp.add_argument("--days", type=int, default=1, help="重放最近几天（默认 1）")
    rp.add_argument("--rate", type=float, default=0.3,
                    help="每次回放走完剩余差距的比例（默认 0.3）")

    cf = sub.add_parser("conflict", help="理解：找出立场相反但内容相近的条目对")
    # 0.40 是按哈希后端校准的：说同一件事正反两面，词形相似度约 0.44。
    # 换成语义后端后可以调高，那时的相似度分布整体上移。
    cf.add_argument("--min-sim", dest="min_sim", type=float, default=None,
                    help="默认取 kv 的 conflict.min_sim（随后端标定）")
    cf.add_argument("--limit", type=int, default=20)

    sub.add_parser("flips", help="理解：我在哪些事上改过口")

    ch = sub.add_parser("chain", help="校验审计哈希链（防篡改），输出根哈希")
    ch.add_argument("--anchor", metavar="FILE", help="把当前根哈希追加到库外文件")
    ch.add_argument("--check-anchor", dest="check_anchor", metavar="FILE",
                    help="对照锚定文件，检查是否被改写")

    f = sub.add_parser("forget", help="主动遗忘（墓碑）")
    f.add_argument("id")
    f.add_argument("--reason", default="manual")

    ua = sub.add_parser("unarchive", help="把冷层条目拉回热层")
    ua.add_argument("id")

    s = sub.add_parser("sql", help="只读 SQL（调试用）")
    s.add_argument("query")

    a = p.parse_args(argv)

    # embed 必须在建内核之前处理：如果 kv 里记着 bge 而模型坏了，
    # MiniKernel() 会在初始化时抛错 —— 那条用来救场的命令自己就跑不起来了。
    if a.cmd == "serve":
        import subprocess
        from pathlib import Path as _P
        launcher = _P(__file__).resolve().parent.parent.parent / "bridge" / "serve.py"
        return subprocess.call([sys.executable, str(launcher),
                                "--db", os.path.abspath(a.db),
                                "--host", a.host, "--port", str(a.port)])

    if a.cmd == "mcp":
        import subprocess
        from pathlib import Path as _P
        launcher = _P(__file__).resolve().parent.parent.parent / "bridge" / "mcp_stdio.py"
        if a.detect or a.install:
            sys.path.insert(0, str(_P(__file__).resolve().parent.parent.parent / "bridge"))
            import mcp as mcp_mod
            if a.detect:
                found = mcp_mod.detect_clients()
                for name, path in found.items():
                    print(f"  {name}: {path}")
                return 0
            return 0 if mcp_mod.install(a.install) else 1
        return subprocess.call([sys.executable, str(launcher), "--db",
                                os.path.abspath(a.db)])

    if a.cmd == "embed":
        return _cmd_embed(a)

    if a.cmd == "proxy":
        from mk.proxy import serve
        serve(a.db, a.upstream, a.agent, a.host, a.port, a.min_chars,
              a.record_tools, a.user_only)
        return 0

    # restore 也走裸路径：它建的是另一个库，不该先打开当前库
    if a.cmd == "keygen":
        from mk import crypto
        ok, why = crypto.avail()
        if not ok:
            print(f"错误: {why}", file=sys.stderr)
            return 2
        if a.list:
            rows = crypto.list_keys(Path(a.dir) if a.dir else None)
            if not rows:
                print(f"（{crypto.keydir()} 里没有密钥）")
            for r in rows:
                print(f"  {r['name']:<16} {r['fp']}  {r['mode']}  {r['path']}")
            return 0
        try:
            r = crypto.keygen(a.name, Path(a.dir) if a.dir else None)
        except FileExistsError as e:
            print(f"错误: {e}", file=sys.stderr)
            return 2
        print(f"已生成密钥 {r['name']}（{r['fp']}）")
        print(f"  私钥  {r['path']}   ← 只此一份，丢了就解不开，别放进 Git")
        print(f"  公钥  {r['pub']}")
        print()
        print("  加密副本：mk export --dir 备份/ --encrypt-to " + r["name"])
        print("  解密恢复：mk restore --dir 备份/ --to 新库.db --key " + r["name"])
        return 0

    if a.cmd == "restore":
        from mk.archive import restore
        key = None
        if a.key:
            from mk import crypto
            key = crypto.load_key(a.key)
        r = restore(a.dir, a.to, rebuild=not a.no_rebuild, key=key)
        print(f"恢复完成：raw {r['raw']} 条、judge {r['judge']} 条、note {r['note']} 条")
        if r["rebuilt"]:
            print(f"  索引已重建：{r['chunks']} 块")
        print(f"  库：{a.to}")
        return 0

    try:
        k = MiniKernel(a.db)
    except RuntimeError as e:
        # 后端不可用是可恢复的用户态错误，不该甩一屏 traceback
        print(f"错误: {e}", file=sys.stderr)
        return 2

    _warn_if_degraded(k, a.cmd)
    sch = Scheduler(k)

    if a.cmd == "encode":
        body = a.text
        if a.file:
            body = Path(a.file).read_text(encoding="utf-8")
        if not body:
            print("需要 text 或 --file", file=sys.stderr)
            return 2
        rid = k.encode(body, source=a.source, occurred_at=a.occurred_at, voice=a.voice)
        # 记忆的时间不该在未来——未来的事属于前瞻记忆（mk intend）。
        # 但"预填模板"是合法场景，所以只警告不钳制。
        # 绝对不能写 `from .util import`：CLI 的主要用法是
        # `python3 core/mk/cli.py encode ...`（脚本，不是包），相对导入会
        # ImportError。测试全绿是因为测试走 main()（import 上下文）。
        from mk.util import _dt as _pdt
        if a.occurred_at:
            try:
                if _pdt(a.occurred_at) > _pdt(__import__("datetime")
                                              .datetime.now(__import__("datetime")
                                                            .timezone.utc) +
                                              __import__("datetime").timedelta(hours=24)):
                    print("  ⚠ 这条的发生时间在未来——记忆的时间不该超前。"
                          "若是计划，用 mk intend 登记；若是预填模板，忽略本提示。")
            except Exception:
                pass
        vis = getattr(a, "visibility", None)
        if vis:
            k.set_visibility(rid, vis)
        print(rid)
        # 事实覆盖的"发现"归系统、"确认"归人（判断归人原则）
        hints = k.supersede_candidates(rid)
        if hints:
            print("  ⚠ 这可能是旧记忆的更新（日期变了）：")
            for h in hints:
                print(f"    [{h['id']}] {h['body']}"
                      f"（{h['captured_at']}，原日期 {h['old_date']}）")
            print(f"    确认覆盖：mk supersede {hints[0]['id']} --by {rid}")
        return 0

    if a.cmd == "recall":
        if getattr(a, "emotional", False):
            from mk import emotion_loop as el
            rows = el.valenced_recall(k, a.q, n=a.k)
        elif getattr(a, "with_context", False):
            from mk import context as context_mod
            rows = context_mod.contextual_recall(k, a.q, n=a.k)
        else:
            rows = k.recall(a.q, k=a.k, since=a.since, until=a.until, as_of=a.as_of,
                            stance=a.stance, time_field=a.time_field, context=a.context)
        meta = getattr(k, "_last_meta", {}) or {}
        # 时间线索的"未来"分支：未来的事还没发生，查记忆表必然是错的——
        # 它们在 intent 表里（前瞻记忆）。这是时间解析器与前瞻记忆的连接点。
        tm = meta.get("time") or {}
        if tm.get("future"):
            cues = k.intents("open", limit=50)
            hits = [x for x in cues
                    if x.get("due_at") or (x.get("on_topic") and x["on_topic"] in a.q)]
            if hits:
                print(f"「{tm['cue']}」是将来——这不在记忆里，在前瞻记忆里：")
                for x in hits[:5]:
                    due = f"（{x['due_at'][:10]} 到期）" if x.get("due_at") else ""
                    print(f"  · {x['what']}{due}")
                return 0
            print(f"「{tm['cue']}」是将来——前瞻记忆里没有安排。"
                  f"用 mk intend 登记一件。")
            return 0
        for it_ in meta.get("intents") or []:
            print(f"⚑ 提醒：{it_['what']}" +
                  (f"（到期 {it_['due_at'][:16]}）" if it_["due_at"] else ""))
        if not rows:
            # 降级链（报告缺陷 5）：0 条时要说明"没有"还是"没找到"，
            # 以及都试过了什么——不能只甩一个空列表。
            tried = ((meta.get("certainty") or {}).get("why")
                     or "字面/语义/摘要/扩散四路都试过")
            n_db = k.db.execute(
                "SELECT count(*) FROM raw WHERE deleted_at IS NULL "
                "AND valid_until IS NULL").fetchone()[0]
            if n_db == 0:
                print("库里还没有任何记忆。用 mk encode 写几条，或 mk import 导入。")
                return 0
            from datetime import datetime, timedelta, timezone
            cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat(
                timespec="seconds")
            # 兜底不能走 recall("")：空查询在内核里是早退路径，永远返回空。
            # 直接查最近的条目，说的才是真话。
            recent = k.db.execute(
                "SELECT id,body,captured_at FROM raw WHERE deleted_at IS NULL "
                "AND valid_until IS NULL AND captured_at >= ? "
                "ORDER BY captured_at DESC LIMIT 5", (cutoff,)).fetchall()
            if recent:
                print(f"没找到与「{a.q}」相关的（{tried}）。这是最近 7 天的：")
                for x in recent:
                    print(f"  [{x['id'][:8]}] {x['captured_at'][:10]}  {x['body'][:40]}")
            else:
                print(f"近 7 天没有新记忆，库里 {n_db} 条也没有匹配「{a.q}」的。")
            return 0
        for i, x in enumerate(rows, 1):
            line = fmt(x, i)
            if x.get("snippet"):
                line += f"\n      ↳ 结论/末行：{x['snippet']}"
            print(line)
            if a.explain:
                print(explain_line(x, meta, k))
        cert = meta.get("certainty")
        if cert and cert["level"] in ("low", "none") and rows:
            print(f"\n（把握不大：{cert['why']}。说清楚一点，或者换个词再问。）")
        if meta.get("alias"):
            print(f"（别名关联：{ '、'.join(meta['alias']) } —— 标注「可能与上述称呼指同一人」）")
        if meta.get("followup"):
            print(f"（按追问处理：补上了上文「{meta['followup']}」）")
        return 0

    if a.cmd == "use":
        q = a.query
        src = "--query"
        if not q:
            q = k.kv_get("recall.last_query") or ""
            src = "上次检索"
        if not k.record_feedback(a.id, "wrong" if a.wrong else "used", q, a.note):
            print(f"没找到这条记忆：{a.id}")
            return 1
        st = k.feedback_stats()
        print(f"已记下：{'这条不对' if a.wrong else '这条我用了'}"
              + (f"（查询「{q}」取自{src}）" if q else "（没有查询词）"))
        if not q:
            print("  没有查询词 → 只能当全局正例，构不成成对样本。")
            print("  下次带上 --query \"当时搜的词\"。")
        print(f"  累计：used {st.get('used', 0)} / wrong {st.get('wrong', 0)}"
              f"（带查询词 {st['with_query']} 条）")
        print("  攒够 5 条后重训：mk train（真实样本的权重是合成样本的 3 倍）")
        return 0

    if a.cmd == "judge":
        nid = k.add_judge(a.id, a.stance, a.reason, author=a.author,
                          supersedes=a.supersedes)
        print(f"judge #{nid} recorded")
        return 0

    if a.cmd == "timeline":
        t = k.timeline(a.id)
        if not t:
            print("没有这条记忆", file=sys.stderr)
            return 1
        r0 = t["raw"]
        print(f"[{r0['id']}] {r0['body'].strip()[:120]}")
        print(f"记于 {r0['captured_at'][:16]}  判断 {t['judgements']} 次  改口 {t['revisions']} 次"
              + ("  已遗忘" if r0["deleted_at"] else ""))
        print("-" * 60)
        for ev in t["events"]:
            ts = ev["at"][:16].replace("T", " ")
            if ev["kind"] == "judge":
                mark = "改口" if ev["supersedes"] else "判断"
                end = f" → 止于 {ev['valid_until'][:16]}" if ev["valid_until"] else " → 至今"
                print(f"{ts}  {mark}  {ev['stance']:<9} {ev['reason'] or ''}{end}")
            else:
                print(f"{ts}  批注  {ev['text']}")
        return 0

    if a.cmd == "asof":
        rows = k.beliefs(a.at, stance=a.stance, k=a.k)
        if not rows:
            print("（那时没有有效判断）")
        for r in rows:
            cur = "" if r["current"] else "（已改口）"
            print(f"{r['at'][:10]}  {r['stance']:<9}{cur}  {r['body'].replace(chr(10),' ')[:80]}")
            if r["reason"]:
                print(f"            └ {r['reason']}")
        return 0

    if a.cmd == "resurface":
        rows = k.resurface(a.n)
        if not rows:
            print("（没有可浮现的条目）")
        for x in rows:
            print(f"[{x['id']}] {x['captured_at'][:10]}  heat={x['heat']}\n    "
                  f"{x['body'].replace(chr(10), ' ')[:150]}")
        return 0

    if a.cmd == "digest":
        rows = k.digests(level=a.level, limit=a.n)
        if not rows:
            print("（还没有摘要，先跑 consolidate）")
        for d in rows:
            print(f"\n=== {d['period']}  L{d['level']} {d['kind']}  "
                  f"sources={len(d['sources'])} ===\n{d['body']}")
        return 0

    if a.cmd == "index":
        n = sch.task_index(limit=10000)
        print(f"indexed {n} task(s)")
        return 0

    if a.cmd == "rebuild":
        print(json.dumps(k.rebuild_index(), ensure_ascii=False))
        return 0

    if a.cmd == "consolidate":
        print(json.dumps(k.consolidate(), ensure_ascii=False))
        return 0

    if a.cmd == "tick":
        for x in sch.tick():
            print(json.dumps(x, ensure_ascii=False, default=str))
        return 0

    if a.cmd == "stats":
        print(json.dumps(k.stats(), ensure_ascii=False, indent=2))
        return 0

    if a.cmd == "mood":
        m = k.mood()
        label = "修复模式" if m["repair"] else "常规"
        print(f"valence={m['valence']:+.3f}  arousal={m['arousal']:.3f}  [{label}]")
        return 0

    if a.cmd == "cause":
        from mk import cause
        if a.do:
            r = cause.do(k, a.do, window_h=a.window)
            print(json.dumps(r, ensure_ascii=False) if a.json else
                  (f"没登：{r['skipped']}" if r.get("skipped") else
                   f"已登记干预实验：{r['claim']}（证据可反查，用户真的做了才算数）"))
            return 0
        r = cause.scan(k, window_h=a.window)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        elif r.get("skipped"):
            print(f"没检：{r['skipped']}")
        else:
            print(f"检验 {len(r['pairs'])} 对（行为 {r['treatments']} × "
                  f"结果 {r['outcomes']}），候选因果 {r['candidates']} 个：")
            for p in r["pairs"][:6]:
                # 「有对但 0 候选」时 ate/placebo_ate 不存在（真实语料评测踩到：
                # 个人博客的行为×结果组合太少，做不了因果检验）。缺数字就直说。
                if "ate" in p:
                    print(f"  [{p['verdict']}] {p['act']} → {p['outcome']}  "
                          f"效应 {p['ate']:+.2f}（安慰剂 {p['placebo_ate']:.2f}，"
                          f"{p['n_with']} 窗）")
                else:
                    print(f"  [{p['verdict']}] {p['act']} → {p['outcome']}  "
                          f"（样本不足，无法估计效应；{p['n_with']} 窗）")
        return 0

    if a.cmd == "cause-journal":
        from mk import cause_journal as cj
        if a.mine:
            r = cj.mine(k, days=a.days, min_hits=a.min_hits)
            print(json.dumps(r, ensure_ascii=False) if a.json else
                  f"已重算因果边：{r['edges']} 条（{r['contexts']} 个动作上下文，"
                  f"覆盖 {r['cells']} 个结果格）")
            return 0
        if a.world and a.action:
            r = cj.explain(k, a.world, a.action)
            if a.json:
                print(json.dumps(r, ensure_ascii=False))
                return 0
            print(f"{a.world}/{a.action}：共 {r['n']} 次观测")
            for o in r["outcomes"][:a.limit]:
                print(f"  → {o['outcome']}  p={o['p']}  基线={o['base_p']}  "
                      f"lift={o['lift']}  conf={o['conf']}  ({o['hits']}次·{o['src']})")
            return 0
        if a.world or a.action:
            rows = cj.edges(k, world=a.world, action=a.action,
                            min_hits=a.min_hits, limit=a.limit)
            if a.json:
                print(json.dumps(rows, ensure_ascii=False))
                return 0
            print(f"{len(rows)} 条边：")
            for e in rows:
                print(f"  [{e['src']}] {e['world']}/{e['stage']} {e['action']} → "
                      f"{e['outcome']}  p={e['p']} lift={e['lift']} "
                      f"conf={e['conf']} ({e['hits']}/{e['n']})")
            return 0
        st = cj.stats(k)
        if a.json:
            print(json.dumps(st, ensure_ascii=False))
            return 0
        print(f"因果边 {st['edges']} 条 / 动作上下文 {st['contexts']} 个；"
              f"支持度分层 {st['by_support']}")
        print(f"  按来源：{st['by_src']}")
        print(f"  按世界：{st['by_world']}")
        print("  最强边（lift>1）：")
        for e in st["top"][:a.limit]:
            print(f"    [{e['src']}] {e['world']}/{e['stage']} {e['action']} → "
                  f"{e['outcome']}  p={e['p']} lift={e['lift']} "
                  f"conf={e['conf']} ({e['hits']}/{e['n']})")
        return 0

    from mk import cli_cmds as _cli_cmds
    _extra_rc = _cli_cmds.dispatch_extra(a, k, parse_import)
    if _extra_rc is not None:
        return _extra_rc

    return 0


if __name__ == "__main__":
    sys.exit(main())
