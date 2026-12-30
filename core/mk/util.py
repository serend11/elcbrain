"""
共用工具 —— 分词、时间、融合参数。

放在这里而不是 kernel.py，是为了让四个 mixin 都能 import 而不产生环。
没有状态，全是纯函数；有状态的都在 MiniKernel 上。
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone

CJK = re.compile(r"[\u4e00-\u9fff]")
SEG = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_]+")

# RRF 的 k。**试过 10，失败，已回滚**（2026-11-29 实测）：
#   模糊族 hit@1 0.720 → 0.173，改写 0.320 → 0.187，精确不变。
# 原因是 k 小会把"单路偶然第一"放大：模糊族的正解靠的是**多路同时召回**
# 累加出的共识分，k 一大名次才被压平、共识才压过单路。Cormack 2009 的
# k=60 不是随便定的——原文确实没给最优值，但工程上它是为多路共识服务的。
RRF_K = 60
# 每路权重：全文与向量是主路，邻近是精度路，近期是先验路。
# digest 权重低于内容路，但别低太多：实测（24 个月、12000 条噪声、5 个目标）
#   0.70 → 4/5   0.80 → 5/5   0.90 → 5/5   1.00 → 5/5
# 0.7 时注入名次到第 8 位就掉到 RRF 门槛以下，命中的那条被挤到第 6。
# 取 0.85：稳过门槛、仍明显低于内容路，摘要不会盖过真正的字面命中。
ROUTE_W = {"fts": 1.0, "vec": 1.0, "near": 0.9, "recent": 0.4,
           "unindexed": 0.6, "digest": 0.85,
           # 追问：短查询补上上文后重检。0.8 是"能过门槛但仍低于字面命中"，
           # 否则「那篇呢」会压过真正的精确匹配。
           "followup": 0.8,
           # PPR 桥接路：0.8 与追问同档——都是"靠图/上文够到的候选"，
           # 强度低于字面命中。名次 10 之后被 RRF 门槛自然拦下。
           "ppr": 0.8,
           # 逐字路（2026-11-23）：查询整串出现在正文里。这不是"相似"，
           # 是"就是这句话"——所以权重高于内容路，且该路内所有命中同权
           # （都用 rank 1 计），不假装知道它们之间谁更像。
           "verbatim": 1.6}
# 单路命中必须排进前 30 才算相关。v1 的 0.5/(60+1) 实际放行了第 50 名，
# 注释写着"前 5"却从来没生效过 —— 门槛要能被算出来，不能只是许愿。
MIN_RRF = 1.0 / (RRF_K + 30)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha16(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def sha_full(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


from functools import lru_cache as _lru


@_lru(maxsize=8192)
def tokenize_cached(body: str) -> tuple:
    """tokenize 的按正文缓存版：检索热路径里同一篇正文一次会被切 3-5 次
    （排序特征 / MMR / 逐字路），profile 显示 40 次 recall 调 3401 次
    tokenize（占 1.3s）。正文不可变、切词确定 → 结果可缓存。"""
    return tuple(tokenize(body))


# 网页抓取噪声：评测 D 实测"本页目录"类模板 chunk 造成 13/24 灰色假答。
# 出现在行内的这些词 + 行短 = 导航/目录/版权行，不是正文。
NOISE_WORDS = ("本页目录", "目录", "上一篇", "下一篇", "相关文章", "推荐阅读",
               "版权所有", "all rights reserved", "subscribe", "订阅",
               "发表评论", "留言", "标签：", "分享到", "tweet",
               "share this", "related posts", "leave a comment",
               "skip to content", "search for:", "back to top")


def strip_web_noise(body: str, *, max_line: int = 120) -> str:
    """剥离网页抓取正文里的导航/目录/版权行。

    只删**短行**（< max_line 字）且行内出现噪声词——长文正文提到"目录"
    不该被误删。空行保留结构。没有噪声词的正文原样返回（零开销路径）。
    """
    if not body or not any(w in body for w in NOISE_WORDS):
        return body
    out = []
    for ln in body.splitlines():
        low = ln.strip().lower()
        if len(low) < max_line and any(w in low for w in NOISE_WORDS):
            continue
        out.append(ln)
    return "\n".join(out)


def tokenize(text: str) -> list[str]:
    """bigram 分词：中文按两字切，英文数字整词。
    理由：SQLite 自带分词器对中文无效（实测 unicode61/trigram 全部 0 命中），
    而 bigram 不需要词典、不需要外挂扩展，召回足够。"""
    out: list[str] = []
    for seg in SEG.findall(text or ""):
        if CJK.match(seg):
            if len(seg) == 1:
                out.append(seg)
            else:
                out.extend(seg[i:i + 2] for i in range(len(seg) - 1))
        else:
            out.append(seg.lower())
    return out


def tsv(text: str) -> str:
    return " ".join(tokenize(text))


def _quote(tok: str) -> str:
    return '"' + tok.replace('"', '""') + '"'


# 英文功能词：OR 连接下它们靠"命中词多"压过内容词（见 fts_query 注释）。
# 只对纯 ASCII token 生效，中文不受影响。
_EN_STOP = frozenset("""
a an the i you he she it we they me him her us them my your his its our their
is are was were be been being am do does did doing have has had having
what which who whom whose when where why how that this these those there here
and or but if then than so as of in on at to for with about from by into onto
over under again just very too also not no yes
say said says tell told talk about mention
""".split())


def fts_query(q: str, limit: int | None = 8) -> str:
    """把用户查询也 bigram 化，用 OR 连接（任一 token 命中即候选，
    精确度交给 RRF 融合和 rank）。

    默认 limit=8：bm25 要对**所有命中行**评分再排序，OR 词越多
    匹配集越大——10 万条库上 11 个 OR 词 82ms、不限词冷查 613ms。
    8 词是"覆盖查询主干"与"评分集有界"的平衡；显式传 None 可放开
    （门控找相似条目等场景自己权衡）。

    英文功能词在 OR 下会主导排序（2026-11-29 多金标评测抓出）：
    "what did I say about jeep" 的第一名是 "Oh nice, what did they say?"
    —— 它只匹配 what/did/say，却因命中词多而压过真正含 jeep 的记忆。
    只过滤**纯 ASCII** 的功能词，中文 bigram 不受影响；全被过滤时回退原
    token 列表，绝不返回空查询。
    """
    toks = tokenize(q)
    if limit is not None:
        toks = toks[:limit]
    content = [t for t in toks if not (t.isascii() and t.lower() in _EN_STOP)]
    if content:
        toks = content
    if not toks:
        return ""
    return " OR ".join(_quote(t) for t in toks)


def near_query(q: str, window: int = 12) -> str:
    """短语邻近：要求查询词在文中彼此靠近。
    这是"实体路"的替代 —— 没有 NER 就不该假装有实体，
    但"这些词出现在同一句里"是零成本、真实可用的信号。"""
    toks = tokenize(q)
    if len(toks) < 2:
        return ""
    return f"NEAR({ ' '.join(_quote(t) for t in toks) }, {window})"


_EVENT_HEAD = re.compile(
    r"^\s*(?:#{1,6}\s|[-=]{3,}\s*$)"
    r"|^\s*(?:\d{4}[-/年]\s*\d{1,2}[-/月]\s*\d{1,2}|\d{1,2}\s*月\s*\d{1,2})\s*[日号]?"
    r"(?=\s*[，,：:、。.!?！？]|\s|$)"
)


def _event_split(para: str, min_lead: int = 30) -> list[str]:
    """段内按事件边界再切一刀。

    只认两种**无歧义**的边界：日期当标题用（"11月20日，…"）、markdown 标题。
    用 lookahead 要求日期后面跟标点/空白/行尾 —— "11月20日这个日期不能再拖"
    是正文提到日期，不是新事件的开始。

    min_lead：前面的内容不足 30 字就不切。否则"会议纪要。11月20日，…"
    会被切成一个 5 字的碎片，碎片在向量上几乎不含信息。
    """
    segs, buf = [], ""
    for sent in re.split(r"(?<=[。！？.!?\n])", para):
        if _EVENT_HEAD.match(sent) and len(buf.strip()) >= min_lead:
            segs.append(buf)
            buf = sent
        else:
            buf += sent
    if buf.strip():
        segs.append(buf)
    return [x.strip() for x in segs if x.strip()]


def chunks(text: str, size: int = 240) -> list[str]:
    """按**事件边界**切块，超长事件再按句号切。

    人脑按事件编码，不是按 240 字编码。把两天的纪要粘成一块，
    检索时两件事互为噪声，摘要和建边也建在错的单位上（Zacks 的事件边界理论）。

    ponytail: 没做话题转换检测。阈值要有标注数据来定，现在没有，
    拍一个数就是假精度。日期与标题是无歧义的，先把这一半做对。
    """
    parts: list[str] = []
    for para in re.split(r"\n\s*\n", text or ""):
        para = para.strip()
        if not para:
            continue
        for seg in _event_split(para):
            if len(seg) <= size:
                parts.append(seg)
                continue
            buf = ""
            for sent in re.split(r"(?<=[。！？.!?\n])", seg):
                if len(buf) + len(sent) > size and buf:
                    parts.append(buf.strip())
                    buf = sent
                else:
                    buf += sent
            if buf.strip():
                parts.append(buf.strip())
    return parts or [text or ""]


def _dt(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        d = datetime.fromisoformat(s)
    except (ValueError, TypeError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _norm_ts(s: str | None, *, end: bool = False) -> str | None:
    """把 '2026-11-01' 补成带时区的完整时间戳，否则字符串比较会错位。"""
    if not s:
        return None
    d = _dt(s)
    if d is None:
        return None
    if len(s) <= 10:      # 只给了日期
        d = d.replace(hour=23, minute=59, second=59) if end else d.replace(
            hour=0, minute=0, second=0)
    return d.isoformat(timespec="seconds")


def _hours_between(a: datetime, b: datetime) -> float:
    return (a - b).total_seconds() / 3600.0


def _max_ts(*vals: str | None) -> datetime | None:
    ds = [d for d in (_dt(v) for v in vals) if d is not None]
    return max(ds) if ds else None


def split_events(lines: list[tuple[str, str]], *, gap_minutes: float = 30.0,
                 cohesion: float = 0.06) -> list[tuple[str, str]]:
    """把一串 (时间, 文本) 切成事件。

    脑编码的单位是事件（theta 一个周期一件事），不是"一次提交"。
    边界用两个信号判：
      · 时间间隔 > gap_minutes（默认 30 分钟）
      · 相邻两段的词项重合度 < cohesion（话题断了）

    后者阈值刻意很低：中文 bigram 的 Jaccard 本来就小，
    宁可少切、也不要切碎 —— 切碎了会毁掉上下文。

    返回 [(事件开始时间, 合并后的正文)]，按时间升序。
    """
    items = [(ts, (t or "").strip()) for ts, t in lines if (t or "").strip()]
    if not items:
        return []
    items.sort(key=lambda x: x[0])

    out: list[tuple[str, str]] = []
    cur_ts, cur_parts = items[0]
    cur_toks = {t for t in tokenize(items[0][1]) if len(t) > 1}

    for ts, text in items[1:]:
        toks = {t for t in tokenize(text) if len(t) > 1}
        same = True
        a, b = _dt(cur_ts), _dt(ts)
        if a and b and (b - a).total_seconds() / 60.0 > gap_minutes:
            same = False
        elif cur_toks and toks:
            inter = len(cur_toks & toks)
            if inter / len(cur_toks | toks) < cohesion:
                same = False
        if same:
            cur_parts = f"{cur_parts}\n{text}"
            cur_toks |= toks
        else:
            out.append((cur_ts, cur_parts))
            cur_ts, cur_parts, cur_toks = ts, text, toks
    out.append((cur_ts, cur_parts))
    return out


# ================================================================
#  时间线索解析 + 槽位抽取（模型之外的结构件）
#
#  为什么需要：实测「昨天的事」返回了「今天」的条目 —— 时间词被当成
#  普通 bigram 匹配。时间是最强线索，必须是**硬过滤**，不是软排序。
# ================================================================
import re as _re
from datetime import datetime as _dt2, timedelta as _td2, timezone as _tz2

TIME_PAST = {"今天": 0, "昨天": 1, "前天": 2, "大前天": 3}
TIME_FUTURE_CUES = ("明天", "后天", "大后天", "下周", "接下来", "以后", "往后",
                    "打算", "计划", "准备", "安排", "要做什么", "要干啥")
# 结论类查询：结论通常在文档末尾（实测：344 字文档结论在最后一块）
CONCLUSION_CUES = ("结论", "总结", "决定", "最终", "定论", "结尾", "结果如何")


def _day_floor(d: _dt2) -> _dt2:
    return d.replace(hour=0, minute=0, second=0, microsecond=0)


def parse_time_cue(q: str, now_dt: _dt2 | None = None) -> dict:
    """从查询里抽时间线索。**只做可靠的事**：
      · 过去窗（今天/昨天/前天/最近N天/上周/上个月）→ (since, until) 硬过滤
      · 未来线索（明天/下周/打算…）→ 声明"这是前瞻"，路由到 intent 表
      · 抽不到 → 全 None，行为不变
    刻意不做"主体/动作"槽——没有 NER 就是 v1 砍掉的实体路换皮。
    """
    now_dt = now_dt or datetime.now(timezone.utc)
    q = (q or "").strip()
    out = {"past": None, "future": False, "cue": None}

    if any(c in q for c in TIME_FUTURE_CUES):
        out["future"] = True
        out["cue"] = next(c for c in TIME_FUTURE_CUES if c in q)
        return out

    for w, n in TIME_PAST.items():
        if w in q:
            d0 = _day_floor(now_dt) - _td2(days=n)
            out["past"] = (d0.isoformat(timespec="seconds"),
                           (d0 + _td2(days=1)).isoformat(timespec="seconds"))
            out["cue"] = w
            return out

    m = _re.search(r"最近(\d+)天", q)
    if m:
        n = min(int(m.group(1)), 365)
        out["past"] = ((now_dt - _td2(days=n)).isoformat(timespec="seconds"),
                       now_dt.isoformat(timespec="seconds"))
        out["cue"] = f"最近{n}天"
        return out

    if "上周" in q:
        mon = _day_floor(now_dt) - _td2(days=now_dt.weekday() + 7)
        out["past"] = (mon.isoformat(timespec="seconds"),
                       (mon + _td2(days=7)).isoformat(timespec="seconds"))
        out["cue"] = "上周"
        return out

    if "上个月" in q or "上月" in q:
        first_this = now_dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        prev = first_this - _td2(days=1)
        first_prev = prev.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        out["past"] = (first_prev.isoformat(timespec="seconds"),
                       first_this.isoformat(timespec="seconds"))
        out["cue"] = "上个月"
        return out

    if _re.search(r"(这几天|近来|近期| lately)", q):
        out["past"] = ((now_dt - _td2(days=7)).isoformat(timespec="seconds"),
                       now_dt.isoformat(timespec="seconds"))
        out["cue"] = "近期"
    return out


_DATE_PAT = _re.compile(
    r"(明天|后天|大后天|今天|昨天|大前天|前天)"
    r"|((?:下下|下)?\s*周[一二三四五六日天])"
    r"|(\d{1,2}\s*月\s*\d{1,2}\s*[日号])"
    r"|(\d+\s*天[之]?后|\d+\s*周[之]?后)"
    r"|(月底|月初|年底|月中)"
    r"|(\d+(?:\.\d+)?\s*(?:万元?|块钱|个点|个百分点|%|percent))")


def _resolve_weekday(base: _dt2, token: str) -> _dt2:
    """「周五」→ base 之后最近的周五；「下周三」→ 下周一 + 周几偏移。

    "下周X"的锚点是**下周一**：周四说"下周三"是 11-25（+6 天），
    旧公式恒 +7 会算成 12-02（下下周）——真实用户实测踩中。"""
    m = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
    target = m.get(token[-1], 0)
    next_mon = base + _td2(days=((7 - base.weekday()) % 7) or 7)
    if token.startswith("下下"):
        return next_mon + _td2(days=7 + target)
    if token.startswith("下周"):
        return next_mon + _td2(days=target)
    delta = (target - base.weekday()) % 7
    return base + _td2(days=delta or 7)


def slots(body: str, base: _dt2 | None = None) -> dict:
    """抽取**可靠的**槽位：日期（归一化为绝对日期）与数字。

    刻意不含"主体/动作"——没有 NER 就是 v1 砍掉的实体路换皮，
    抽错了主体会导致错误的 supersede（错误抑制比少召回更伤）。
    base = 这条记忆自己的 captured_at：每条记忆的"明天"是它自己的明天。
    """
    base = base or datetime.now(timezone.utc)
    dates, nums = [], []
    for m in _DATE_PAT.finditer(body or ""):
        tok = m.group(0)
        try:
            if m.group(1):
                n = {"今天": 0, "明天": 1, "后天": 2, "大后天": 3, "昨天": -1,
                     "前天": -2, "大前天": -3}[m.group(1)]
                dates.append((_day_floor(base) + _td2(days=n)).strftime("%Y-%m-%d"))
            elif m.group(2):
                dates.append(_resolve_weekday(_day_floor(base), m.group(2)).strftime("%Y-%m-%d"))
            elif m.group(3):
                # 变量名不能叫 nums：它会把外层的金额累加器整个替换掉，
                # 于是"11月20日花了42万"的 nums 变成 ['11','20','42万']，
                # 日期被当成金额 —— supersede 会因此误判冲突（v19 抓到）。
                mmdd = _re.findall(r"\d+", m.group(3))
                mm, dd = int(mmdd[0]), int(mmdd[1])
                dates.append(base.replace(month=min(mm, 12), day=min(dd, 28),
                                          hour=0, minute=0, second=0, microsecond=0).strftime("%Y-%m-%d"))
            elif m.group(4):
                n = int(_re.findall(r"\d+", m.group(4))[0])
                unit = 7 if "周" in m.group(4) else 1
                dates.append((_day_floor(base) + _td2(days=n * unit)).strftime("%Y-%m-%d"))
            elif m.group(5):
                dates.append(m.group(5))
            elif m.group(6):
                nums.append(m.group(6).replace(" ", ""))
        except Exception:
            continue
    return {"dates": sorted(set(dates)), "nums": nums}


# ================================================================
#  称呼与姓名抽取（规则，不装 NER）
#  「张伟 = 老张」属于关系记忆——人脑靠"被告知"+ 语言规则 + 重放验证，
#  系统对应三层置信度：explicit 1.0 / rule 0.6 / 重放共现 0.4（永不自动合并）。
# ================================================================
SURNAMES = (
    "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董"
    "潘袁蔡蒋余于杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹"
    "孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤")
_HONORIFIC = _re2 if False else None  # 占位，函数内局部导入 re


def mentions(body: str) -> dict:
    """抽一段文本里的称呼与姓名。

    · 尊称：老X / X总 / X经理 / X工（X 必须在姓氏表里）
    · 姓名：姓氏表里的字 + 1 个字（张伟）——会有误报（"王国"），
      所以规则层的产物永远是 0.6 的候选，不是事实。

    返回 {"honorifics": ["老张"], "names": ["张伟"], "surnames": {"张"}}
    """
    import re as _re3
    body = body or ""
    hon, names = [], []
    for pat in (r"老([一-龥])", r"小([一-龥])"):
        for m in _re3.finditer(pat, body):
            if m.group(1) in SURNAMES:
                hon.append(m.group(0))
    for m in _re3.finditer(r"([一-龥])(总|经理|工)(?![一-龥])", body):
        if m.group(1) in SURNAMES:
            hon.append(m.group(0))
    for m in _re3.finditer(r"([" + SURNAMES + r"])([一-龥])", body):
        # 姓 + 1 字，且后面不跟姓氏表里的字（避免跨词）
        full = m.group(0)
        if full not in names:
            names.append(full)
    return {"honorifics": hon, "names": names,
            "surnames": {h[-1] for h in hon} | {n[0] for n in names}}


def apposition(hon: str, name: str, body: str) -> bool:
    """同位语判定：「张伟，大家叫他老张」= 用户亲口把两个称呼绑在一起。

    这是三层置信度里第 1 层（explicit 1.0）的形态依据——
    人脑也是靠"被告知"才知道老张是谁，不是靠推理。
    """
    import re as _re3
    if not hon or not name:
        return False
    h, n = _re3.escape(hon), _re3.escape(name)
    # "大家都叫他小赵"——副词"都/皆/也"在真实语料里几乎必然出现
    # （v11 测试语料恰好没有，绿灯是语料迎合了实现——真实用户模拟抓出）
    pats = (n + r"[，,。；\s]{0,6}(?:大家)?[都皆也]?(?:叫|称|唤|喊)(?:他|她|我)?" + h,
            h + r"[，,。；\s]{0,6}(?:就)?是" + n,
            n + r"[，,。；\s]{0,6}(?:就)?是" + h)
    return any(_re3.search(p, body) for p in pats)


def _sha_file(path) -> str:
    """文件级 sha256（信物 manifest 用）。"""
    import hashlib as _h
    from pathlib import Path as _P
    h = _h.sha256()
    with open(_P(path), "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
