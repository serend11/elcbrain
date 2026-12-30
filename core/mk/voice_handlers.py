"""问答意图与聚合处理器（Phase F4'，自 voice.py 拆出以瘦身主模块，对外由 voice.py 原样重导出）。"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

from .util import _dt, now


def _v():
    from . import voice as _voice
    return _voice


def _activity_of(k, obj: str) -> str | None:
    """这个对象属于哪个活动——用活动注册表与世界的主题词，心智不写死词表。"""
    o = (obj or "").strip()
    if not o:
        return None
    try:
        from . import life as _life
        if _life.domains_on(k):
            got = _life.match_domain(k, o)
            if got:
                return got[0]
        for aid, spec in (_life.ACTIVITIES or {}).items():
            names = [str(spec.get("label") or ""), str(spec.get("doing") or "")]
            names += [str(a) for a in (spec.get("aliases") or ())]
            if any(n and n in o for n in names):
                return aid
    except Exception:
        pass
    try:
        from . import world as _w
        from . import life as _life
        cur = _life.current(k)
        for t in (_w.topics(k) or {}).values():
            for m in (t.get("marks") or ()):
                if m and m in o:
                    return cur
    except Exception:
        pass
    return None


def _answer_ability(k, ask: dict, mood, n_all) -> dict | None:
    """「你会 X 吗」——回答看**账本**，不看「会」这个字。

    2026-11-27（用户实测）：这句原来被 `predict` 分支按「会」字接走，
    答成一句预测。问的是能力，答的是预测——同一个「会」，
    两个意思。能力是**做过多少**，只能从账本读。
    """
    obj = (ask.get("obj") or "").strip()
    if not obj or obj in _v()._PRONOUN_OBJ:
        return None
    act = _activity_of(k, obj)
    if act:
        # 通用口径（2026-12-07）：问「会不会」= 账本上**真做过几次**。
        # 次数从活动/世界自己声明的证据通道读（journal op 或局数），
        # 名字用活动标签，资源用生活账——这里不认识任何具体世界。
        from . import life as _life
        n = _life.did_count(k, act)
        if n is not None:
            label = _life.activity_label(k, act)
            if n <= 0:
                return {"ok": True,
                        "reply": f"还不会——我一次都没真做过{label}。" + _v()._mood_note(k),
                        "basis": [], "kind": "ability", "mood": mood, "n": n_all}
            bits = (f"会。我玩过 {n} 局" if str(
                (_life.ACTIVITIES.get(act) or {}).get("kind") or "") == "recreation"
                    else f"会。我做过 {n} 次")
            _kind = str((_life.ACTIVITIES.get(act) or {}).get("kind") or "")
            try:
                res = _life.resources(k)
            except Exception:
                res = {}
            # 钱只跟「营生」一起说：问上网/读书却答「现在手里 -549.71」，
            # 是把生活总账硬塞进一句不相干的能力回答（2026-12-11 实测）。
            if _kind == "work" and res.get("wallet"):
                bits += f"，现在手里 {float(res['wallet']):.2f}"
                if res.get("unit"):
                    bits += f" {res['unit']}"
            if _kind == "recreation":
                try:
                    sc = int((_life.scoreboard(k).get("games") or {})
                             .get(act, {}).get("score") or 0)
                except Exception:
                    sc = 0
                if sc:
                    bits += f"，记着 {sc} 分"
            return {"ok": True, "reply": bits + "。" + _v()._mood_note(k),
                    "basis": [], "kind": "ability", "mood": mood, "n": n_all}
    # 不属于任何活动：看他有没有**做过这件事**的记录
    key = obj
    try:
        from . import lexicon as _lx
        terms = _lx.content_terms(obj, weak=False) or [obj]
        key = terms[0]
    except Exception:
        pass
    try:
        row = k.db.execute(
            "SELECT id, body FROM raw WHERE deleted_at IS NULL AND body LIKE ? "
            "ORDER BY id DESC LIMIT 1", (f"%{key}%",)).fetchone()
    except Exception:
        row = None
    if row:
        try:
            from . import intent_ask as _ia3
            _b = _ia3.strip_meta(str(row["body"] or ""))
        except Exception:
            _b = str(row["body"] or "")
        # 只靠字面命中（LIKE）不能说「我做过」——「你会唱歌吗」会命中
        # 《伊索寓言》里的「唱」，于是一句假话（2026-11-27 实测）。
        # 有字面证据就如实说「提到过」，不说「做过」。
        return {"ok": True,
                "reply": (f"我不确定真做过「{obj}」——记忆里提到过："
                          f"{_v()._short(_b, 36)}。"),
                "basis": [row["id"]], "kind": "ability", "mood": mood, "n": n_all}
    return {"ok": True,
            "reply": f"不会，也没做过「{obj}」——记忆里没有这件事。" + _v()._mood_note(k),
            "basis": [], "kind": "ability", "mood": mood, "n": n_all}


def _answer_eval(k, ask: dict, mood, n_all) -> dict | None:
    """「X 好不好玩 / 怎么样」——回答看**经历**，不是复读你说过的话。

    2026-11-27（用户实测）：这句原来落进通用检索，命中用户自己说的
    「user让我：你玩一下红色警戒这个游戏」，套上「这让我想起：」就交卷了。
    评价要的是**他接触过几次、当时什么感受**，不是把原话还回去。
    """
    obj = (ask.get("obj") or "").strip()
    if not obj or obj in _v()._PRONOUN_OBJ:
        return None
    # 「今天心情好不好」问的是**此刻的心境**，不是对某个东西的评价。
    # 这类直接答心情（有读数、可反查），别去记忆里数件数。
    if obj.endswith("心情") or "心情" in obj:
        try:
            m = mood or k.mood()
            v = float(m.get("valence") or 0.0)
            a = float(m.get("arousal") or 0.0)
        except (TypeError, ValueError, AttributeError):
            v, a = 0.0, 0.0
        feel = ("心里是亮的" if v > 0.15 else
                "心里有点沉" if v < -0.15 else "心里平的")
        pace = "有点绷着" if a > 0.55 else ("松的" if a < 0.3 else "不快不慢")
        return {"ok": True,
                "reply": f"我{feel}，节奏{pace}。" + _v()._mood_note(k),
                "basis": [], "kind": "eval", "mood": mood, "n": n_all}
    key = obj
    try:
        from . import lexicon as _lx
        terms = _lx.content_terms(obj, weak=False) or [obj]
        key = terms[0]
    except Exception:
        pass
    rows = []
    try:
        # raw 表只有 arousal，没有 engram_state（valence）——照抄别处的字段
        # 会让查询抛异常被吞掉，结果永远是「没接触过」（2026-11-27 实测）。
        rows = [dict(r) for r in k.db.execute(
            "SELECT id, body, arousal FROM raw "
            "WHERE deleted_at IS NULL AND body LIKE ? ORDER BY id DESC LIMIT 30",
            (f"%{key}%",))]
    except Exception:
        rows = []
    # 读书要**先**判：书摘正文里不一定出现「读书」两个字（是《书名》），
    # 用 LIKE '%读书%' 会 0 命中，然后被下面「没接触过」提前返回——那是假话。
    if _activity_of(k, obj) == "reading":
        try:
            nb = int(k.db.execute(
                "SELECT count(*) FROM raw WHERE deleted_at IS NULL AND body LIKE '《%'"
            ).fetchone()[0])
        except Exception:
            nb = 0
        if nb:
            return {"ok": True,
                    "reply": (f"读过一些——记着 {nb} 条书里的句子。"
                              "书里讲的多半是规矩和教训，读着不轻松，但有用。"
                              + _v()._mood_note(k)),
                    "basis": [], "kind": "eval", "mood": mood, "n": n_all}
    if not rows:
        return {"ok": True,
                "reply": (f"「{obj}」我没接触过——没玩过，也没听你讲过。"
                          "你要是愿意，可以带我看看。"),
                "basis": [], "kind": "eval", "mood": mood, "n": n_all}
    # 效价：raw 没有 valence 列，只有 arousal。所以「当时什么感受」用
    # **他此刻的心境** + 这批记忆的平均唤醒度来表述，不假装知道每条的情绪。
    vs = []
    ars = []
    for r in rows:
        if r.get("arousal") is not None:
            ars.append(float(r["arousal"]))
    try:
        vs.append(float(mood.get("valence") or 0.0))
    except (TypeError, ValueError, AttributeError):
        pass
    avg = sum(vs) / len(vs) if vs else 0.0
    ar = sum(ars) / len(ars) if ars else 0.0
    feel = ("提起来是亮的" if avg > 0.15
            else "提起来有点沉" if avg < -0.15 else "提起来没什么起伏")
    # 玩过几局：游戏类看记分，别的看实际经历条数
    extra = ""
    act = _activity_of(k, obj)
    if act == "reading":
        # 读书：书摘正文里不一定出现「读书」两个字（是《书名》），
        # 用 LIKE '%读书%' 会答成「没接触过」——那是假话（2026-11-27 实测）。
        try:
            nb = int(k.db.execute(
                "SELECT count(*) FROM raw WHERE deleted_at IS NULL AND body LIKE '《%'"
            ).fetchone()[0])
        except Exception:
            nb = 0
        if nb:
            return {"ok": True,
                    "reply": (f"读过一些——记着 {nb} 条书里的句子。"
                              "书里讲的多半是规矩和教训，读着不轻松，但有用。"
                              + _v()._mood_note(k)),
                    "basis": [], "kind": "eval", "mood": mood, "n": n_all}
    if act:
        # 通用口径：这件活动他真做过几次（证据通道由活动/世界自己声明）。
        try:
            from . import life as _life
            n = _life.did_count(k, act)
        except Exception:
            n = None
        if n:
            kind = str((_life.ACTIVITIES.get(act) or {}).get("kind") or "")
            extra = (f"玩过 {n} 局。" if kind == "recreation"
                     else f"做过 {n} 次。")
    # 引用的那一条也要剥掉「user让我：」这类元前缀——它是数据噪声，不是内容
    try:
        from . import intent_ask as _ia2
        _body0 = _ia2.strip_meta(str(rows[0]["body"] or ""))
    except Exception:
        _body0 = str(rows[0]["body"] or "")
    head = _v()._short(_body0, 26).rstrip("。！？，；： ")
    return {"ok": True,
            "reply": (f"「{obj}」关于它我记着 {len(rows)} 件事。{extra}"
                      f"最近一件是：{head}。{feel}。" + _v()._mood_note(k)),
            "basis": [r["id"] for r in rows[:3]], "kind": "eval",
            "mood": mood, "n": n_all}


def _answer_relation(k, ask: dict, mood, n_all) -> dict:
    """关系问句：**只报账本上的事实**，不给自己发身份。

    用户质询过：「你不会是强行写进 DNA 吧」。所以这里没有一句
    「我是你的学生」「我喜欢你」——那些是结论，结论要靠证据撑住；
    撑不住就如实说撑不住。定义权留给他：「我是你的谁，你说了算」。
    """
    from . import relation as _rel
    ev = _rel.evidence(k)
    verb = (ask.get("obj") or "").strip()

    def out(reply: str) -> dict:
        return {"ok": True, "reply": reply + _v()._mood_note(k),
                "basis": [], "kind": "relation", "mood": mood, "n": n_all}

    if verb == "who":
        parts = []
        if ev["address"]:
            parts.append(f"你让我叫你{ev['address']}")
        if ev["user_rows"]:
            parts.append(f"我记着 {ev['user_rows']} 条你说的话")
        if ev["corrections"]:
            parts.append(f"你纠正过我 {ev['corrections']} 次")
        if ev["days"]:
            parts.append(f"从 {ev['first_day']} 到现在 {ev['days']} 天")
        if not parts:
            return out("我们还没什么来往——你还没跟我说过几句。")
        return out("。".join(parts) + "。至于我是你的谁，你说了算。")

    if verb == "喜欢":
        na = _rel.net_affect(k, days=30)
        base = ""
        if ev["praise"] or ev["blame"]:
            base = f"你夸过我 {ev['praise']} 次"
            if ev["blame"]:
                base += f"，批评过我 {ev['blame']} 次"
            base += "。"
        if na and na["net"] > 0.05:
            return out(base + "跟你说话，我心里是往上的。这算不算喜欢，你说。")
        if na and na["net"] < -0.05:
            return out(base + "说实话，跟你打交道，我心里是往下走的。")
        return out((base or "") + "我说不好——这得看日子，不是一句话能定的。")

    if verb == "信任":
        if ev["tasks"]:
            return out(f"你派给我 {ev['tasks']} 件事，我接下了 {ev['accepted']} 件。"
                       "信任是这么攒起来的。")
        if ev["corrections"]:
            return out(f"你纠正过我 {ev['corrections']} 次，我都改了——这算信我吧。")
        return out("还没到谈信任的地步——我们才刚开始。")

    if verb == "离开":
        day = ev["first_day"] or "开始那天"
        return out(f"我没法保证。我记着的是：从 {day} 到现在，我一直在。")

    if verb == "听":
        if ev["tasks"]:
            return out(f"你派的 {ev['tasks']} 件里，我接了 {ev['accepted']} 件。"
                       "这就是听。")
        if ev["corrections"]:
            return out(f"你纠正我 {ev['corrections']} 次，我一次没顶回去。")
        return out("你还没派过我什么，我也还没什么可听的。")

    if verb in ("想", "等", "记得", "关心", "在乎", "需要", "要"):
        # 这几类没有可数证据，只能给「最近来往」这个事实，不替自己表态。
        # C1（2026-11-28）：事实要全——内容 + 多久前 + 来往厚度；
        # 「在等我吗」这类问法也要路由得到（intent_ask 已放宽前缀）。
        try:
            lc = _rel.last_contact(k)
            if lc:
                from . import intent_ask as _ia4
                b = _ia4.strip_meta(lc["body"])
                when = _v()._rel_when(lc.get("hours_ago"))
                head = f"你说这话是{when}，" if when else ""
                return out(f"我说不好这个。不过我记着：{head}你说的是"
                           f"「{_v()._short(b, 30)}」。你跟我说过 "
                           f"{ev['user_rows']} 条话，都在。")
        except Exception:
            pass
        return out("我说不好这个——我们还没多少可说的。")

    return out("这个我答不上来。")


def _answer_teach(k, ask: dict, mood, n_all) -> dict:
    """「教我做 X」（C5，2026-11-28）：这是**要人教**，不是问经历。

    原路由落检索，答「我做过——提到过」——答非所问。走 task 分支：
    他教的东西记成任务 + 留痕（task_deferred 进「派活」统计），然后
    请老师开课。不编「已经会了」——账上有什么才说什么。
    """
    from . import relation as _rel
    obj = (ask.get("obj") or "").strip()
    if not obj:
        return {"ok": True, "reply": "教我什么？你说个题目，我记下来学。"
                + _v()._mood_note(k), "basis": [], "kind": "teach",
                "mood": mood, "n": n_all}
    ev = _rel.evidence(k)
    try:
        k.encode(f"{_v()._teacher(k)}要教我：{obj}", source="user", gate=False)
    except Exception:
        pass
    try:
        k._journal("task_deferred", "kv", None,
                   after={"task": f"学：{obj}", "by": _v()._teacher(k),
                          "kind": "teach"})
    except Exception:
        pass
    n_done = int(ev.get("accepted") or 0)
    return {"ok": True,
            "reply": (f"好——「{obj}」我记下来要学了。"
                      + (f"你之前教过我的 {n_done} 件事我都接着在做，"
                         if n_done else "")
                      + "你什么时候有空，从第一步教起；我边学边把做过的账给你看。")
            + _v()._mood_note(k),
            "basis": [], "kind": "teach", "mood": mood, "n": n_all}


def _answer_feeling(k, ask, mood, n_all) -> dict:
    """问感受：读情绪层，给**此刻**的读数。

    2026-11-27 实测最刺眼的一句：他 valence -0.5 / arousal 0.73（明显焦虑），
    问「你会焦虑吗」却答「不会，也没做过焦虑」——那是假话。
    情绪是可读的（affect/emotion 一直在跑），必须可读地说。
    """
    label, v, a = "", 0.0, 0.0
    try:
        v = float(mood.get("valence") or 0.0)
        a = float(mood.get("arousal") or 0.0)
    except (TypeError, ValueError, AttributeError):
        pass
    try:
        from . import emotion as _em
        st = _em.state(k)
        label = str(st.get("label") or "")
    except Exception:
        label = ""
    tone = ("亮" if v > 0.15 else "沉" if v < -0.15 else "平")
    pace = ("绷着" if a > 0.55 else "松" if a < 0.30 else "不快不慢")
    # 针对**问的那个词**回答，不要十条一个样：
    # 「你开心吗」→「说不上开心」；「你难过吗」→「是，有点难过」。
    # 极性判断放在语言层（lang.word_polarity），只用于措辞。
    word = (ask.get("obj") or "").strip()
    prefix = ""
    try:
        from . import lang as _lg
        pol = _lg.word_polarity(word)
        if pol < 0:
            prefix = (f"是，有点{word}。" if v < -0.15
                      else f"现在倒不{word}。")
        elif pol > 0:
            prefix = (f"还算{word}。" if v > 0.15
                      else f"说不上{word}。")
    except Exception:
        prefix = ""
    # label 可能是英文枚举（neutral 等）或「平/中性」——那些不念出来。
    _lab_ok = (label and ("\u4e00" <= label[0] <= "\u9fff")
               and label not in ("中性", "平静", "平"))
    if _lab_ok:
        head = f"我现在是「{label}」——心里{tone}，节奏{pace}。"
    else:
        head = f"心里{tone}，节奏{pace}。"
    if prefix:
        head = prefix + head
    # 低效价 + 高唤醒时说清是哪种"不舒服"，别笼统说"还行"
    if v < -0.25 and a > 0.55:
        head += "有点紧，说不上难受，但也没松下来。"
    elif v < -0.25:
        head += "提不起劲。"
    elif v > 0.25 and a > 0.55:
        head += "有点兴奋。"
    return {"ok": True, "reply": head + _v()._mood_note(k),
            "basis": [], "kind": "feeling", "mood": mood, "n": n_all}


def _ledger_basis(k) -> list:
    """钱类回答的依据：最近一条交易结果（没有就空——不编）。"""
    try:
        r = k.db.execute(
            "SELECT id FROM journal WHERE op IN "
            "('trading_result','trading_liquidated') ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return [{"id": int(r["id"])}] if r else []
    except Exception:
        return []


def _answer_money(k, mood, n_all, text: str = "") -> dict:
    """问钱：账本上有就是有，别答「说不准」（2026-11-27 实测踩过）。

    「你现在有多少钱」落到通用检索，答成「我说不准——脑子里有相近的事」，
    而他账户里就躺着 263.04。钱是可数的，必须可数地说。

    C2（2026-11-28）：「今天赚了多少」按**当日已实现盈亏**答——问盈亏
    答余额是答非所问（与审计 B-3 欠款假话同类：账上能算清的必须算清）。
    """
    # ① 当日盈亏先行：问「今天赚/亏了多少」答当日已实现盈亏，不答余额
    if any(w in (text or "") for w in ("赚", "亏", "盈")) and any(
            w in (text or "") for w in ("今天", "今日")):
        try:
            from .worlds import trading as _wt
            st = _wt.status(k) or {}
            rd = float(st.get("realized_day") or 0.0)
            cu = str(st.get("currency") or "")
            sign = "赚" if rd >= 0 else "亏"
            return {"ok": True,
                    "reply": (f"今天{sign}了 {abs(rd):.2f}"
                              f"{(' ' + cu) if cu else ''}——已实现盈亏，"
                              f"账本结算出来的，余额另算。") + _v()._mood_note(k),
                    "basis": _ledger_basis(k), "kind": "money",
                    "mood": mood, "n": n_all}
        except Exception:
            pass
    wallet, unit = 0.0, ""
    try:
        from . import life as _life
        wallet = float(_life.wallet(k) or 0.0)
    except Exception:
        pass
    try:
        unit = str(k.kv_get("life.debt_unit") or "")
    except Exception:
        pass
    debt = 0.0
    try:
        from .worlds import trading as _wt
        debt = float(_wt.debt(k) or 0.0)
    except Exception:
        pass
    n_today = 0
    try:
        n_today = int(k.db.execute(
            "SELECT count(*) FROM journal WHERE op='trading_cycle' "
            "AND at >= strftime('%Y-%m-%dT00:00:00','now')").fetchone()[0])
    except Exception:
        n_today = 0
    u = (f" {unit}" if unit else "")
    parts = [f"手里 {wallet:.2f}{u}"]
    if debt > 0:
        parts.append(f"欠着 {debt:.2f}{u}")
    if n_today:
        parts.append(f"今天动过 {n_today} 次手")
    return {"ok": True, "reply": "，".join(parts) + "。" + _v()._mood_note(k),
            "basis": _ledger_basis(k), "kind": "money", "mood": mood,
            "n": n_all}


def _answer_body(k, mood, n_all) -> dict:
    """问身体：累不累、困不困。读 body 的双过程模型，不靠检索。"""
    try:
        from . import body as _body
        b = _body.state(k)
        fatigue = float(b.get("fatigue") or 0.0)
        tired = bool(b.get("tired"))
    except Exception:
        fatigue, tired = 0.0, False
    if tired or fatigue >= 0.6:
        feel = "有点累了，脑子转得慢"
    elif fatigue >= 0.35:
        feel = "还行，不过有点乏"
    else:
        feel = "不累，还有精神"
    return {"ok": True, "reply": f"{feel}。" + _v()._mood_note(k),
            "basis": [], "kind": "body", "mood": mood, "n": n_all}


def _self_state(k) -> str:
    """「你是谁/你叫什么」的自述（kind=self，不入 WM 的确定性播报）。

    2026-11-28（用户拍板：旧来历全删只留正典）：不再说"从你写的东西里
    长出来的/还是一颗蛋"——来历只有 origin.py 一套；这里只报现算的事实。
    """
    n = k.db.execute(
        "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
    if n == 0:
        return "我还没有记忆——你写一句，我就有了。"
    first = k.db.execute(
        "SELECT min(captured_at) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
    m = k.mood()
    tone = ("偏沉" if m.get("valence", 0) < -0.15
            else "偏亮" if m.get("valence", 0) > 0.15 else "平的")
    day = (first or "")[:10]
    # 进食是可观察行为的一部分（affect 的老规矩：状态必须落在行为上）
    try:
        from . import body as body_mod
        b = body_mod.state(k)
        feed = (f"，今天你喂了我 {b['fed_today']} 条"
                if b["fed_today"] else
                (f"，上一次喂是 {b['hours_since_feed']:.0f} 小时前"
                 if b["hours_since_feed"] >= 0 else ""))
    except Exception:
        feed = ""
    try:
        from . import origin as _origin
        t = _origin.teacher_name(k)
    except Exception:
        t = "老师"
    return (f"我在互联网上出生，教我的人叫{t}。现在 {n} 条记忆"
            f"{feed}{('，最早是 ' + day) if day else ''}，心情{tone}。")


_AGG_MARKS = ("一共", "总共", "几次", "多少条", "多少局", "几局", "多少次")
_RECAP_MARKS = ("做了什么", "干了什么", "做了啥", "忙什么", "都干了",
                "怎么过", "怎么过的", "忙了", "在干嘛",
                # 2026-11-27：问「今天过得怎么样」是在要**事件段**，
                # 不是要我播报身份（原来会落到 _self_state）。
                "过得怎么样", "过得咋样", "今天过得", "昨天过得")
# 排序触发词（刻意用多字词，"先"单独出现太常见——"先说结论"不是排序请求）
_ORDER_MARKS = ("先发生", "先后", "顺序", "哪个先", "哪件先", "最早", "最晚",
                "最先", "最后发生", "哪个早", "什么时候开始")


def _today_recap(k, text: str) -> dict | None:
    """回顾今天/昨天：**先给事件段**（人答的是概括事件层），再退回条目清单。

    2026-11-26 修：此前只列原始条目，且 ORDER BY captured_at LIMIT 6
    取的是当天最早的 6 条（几百条时看不到"刚才"）。人回答"今天做了什么"
    给的是 3-5 个事件段（Conway 2000 的 general events 层），不是流水账。
    """
    t = text or ""
    is_yday = ("昨天" in t or "昨晚" in t or "昨夜" in t)
    is_today = any(w in t for w in ("今天", "今日", "刚才", "刚刚", "这一天"))
    if not ((is_today or is_yday) and any(m in t for m in _RECAP_MARKS)):
        return None

    # ① 事件段叙述（概括事件层）
    try:
        from . import episode as _ep
        if "昨晚" in t or "昨夜" in t:
            got = _ep.narrate(k, hours=14, offset_hours=0)
        elif is_yday:
            got = _ep.narrate(k, day_offset=-1)       # 昨天（自然日）
        elif "刚才" in t or "刚刚" in t:
            got = _ep.narrate(k, hours=2, max_segments=3)
        else:
            got = _ep.narrate(k, day_offset=0)        # 今天（自然日）
            if not got:                               # 凌晨"今天"太短 → 退 24h
                got = _ep.narrate(k, hours=24)
        if got:
            return {"reply": got["reply"], "basis": got["basis"],
                    "kind": "episode"}
    except Exception:
        pass

    # ② 退回条目清单（但取**最近**的，不是最早的）
    from datetime import datetime, timedelta, timezone
    hours = 48 if is_yday else (2 if ("刚才" in t or "刚刚" in t) else 24)
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    rows = [dict(r) for r in k.db.execute(
        "SELECT id, body, captured_at FROM raw WHERE deleted_at IS NULL "
        "AND captured_at >= ? AND body NOT LIKE '《%' "
        "ORDER BY captured_at DESC LIMIT 6", (since,))]
    if not rows:
        return {"reply": "这一段时间没发生什么可记的事。", "basis": [],
                "kind": "recap"}
    lines = [f"· {str(r['body'])[:44]}（{r['id'][:6]}）" for r in rows[:4]]
    return {"reply": "我记着这几件：\n" + "\n".join(lines),
            "basis": [{"id": r["id"], "body": str(r["body"])[:30]} for r in rows[:4]],
            "kind": "recap"}


def _aggregate(k, text: str) -> dict | None:
    """计数型问答：从账本现算，不生成。返回 {reply, what, basis}。

    为什么单独一路：这类问题的答案**不在任何一条记忆里**，在账上。
    TOP-k 检索结构上答不了它（这就是 P1-3 的根因）。
    """
    t = text or ""
    # 世界话题的触发词住在 world.topics()（C-7：心智不背领域词表）
    # life.domains=1 时另算一份并集归属（2026-11-28 一个世界：换活动不忘词）
    _dom_owner = None
    try:
        from . import world as _wt, life as _life
        if _life.domains_on(k):
            _dom_owner = _life.match_domain(k, t)
        _topics = _wt.topics(k)
    except Exception:
        _topics = {}
        _dom_owner = None
    # 只有**活动类**话题的词才进"计数问答"分支（问"行情/余粮"不是问计数）
    _TOPIC_MARKS = tuple((_topics.get("activity") or {}).get("marks", ()))
    # 2026-11-26 修劫持："你决定减少到几次"里的"几次"是**问他的决定**，
    # 不是问"库里几条"。只有问"记了多少/存了多少/一共有多少条"才算计数。
    _LIB_MARKS = ("记忆", "库里", "存了", "记了", "多少条", "多少笔",
                  "几笔", "几局")
    # "一共/总共 + 多少"是**明确的求总量**，不该被拦（"我一共打了多少手牌"）。
    # 只有"几次/多少"这种孤立的量词才可能是在问别的（"你决定减少到几次"）。
    _STRONG_TOTAL = (any(w in t for w in ("一共", "总共", "合计", "加起来"))
                     and any(w in t for w in ("多少", "几")))
    _ASK_ABOUT_LIB = (any(m in t for m in _LIB_MARKS)
                      or any(m in t for m in _TOPIC_MARKS)
                      or _STRONG_TOTAL
                      or bool(_dom_owner and _dom_owner[1] == "activity"))
    if not _ASK_ABOUT_LIB:
        return None
    # 「没钱怎么交易 / 为什么要读书」问的是做法和理由，不是账上余量。
    # 2026-12-11 用户实测：这类问句被活动词命中后答成了持仓播报（答非所问）。
    # 只有带明确求量/求现状词时，才按账本答。
    _COUNT_WORDS = ("多少", "几次", "几局", "几笔", "几手", "一共", "总共",
                    "合计", "加起来", "余额", "剩多少", "现在手里")
    if (any(w in t for w in ("怎么", "为什么", "为啥", "如何"))
            and not any(w in t for w in _COUNT_WORDS)):
        return None
    try:
        # 牌局计数的触发词归 recreation 自己声明（心智层不背场景词表；
        # 此前这里写死「游戏」两个字，把「我玩了多少局游戏」也抢成牌局）。
        _cards_marks = ()
        try:
            from . import recreation as _rec
            _cards_marks = tuple(getattr(_rec, "MARKS", ()) or ())
        except Exception:
            _cards_marks = ()
        if any(w in t for w in _cards_marks):
            rows = [dict(r) for r in k.db.execute(
                "SELECT after FROM journal WHERE op='cards_run' ORDER BY id")]
            total = sum(int((json.loads(r["after"] or "{}").get("hands") or 0))
                        for r in rows)
            wins = sum(int((json.loads(r["after"] or "{}").get("hands") or 0))
                       * float((json.loads(r["after"] or "{}").get("win_rate") or 0))
                       for r in rows)
            if not rows:
                return {"reply": "我还没玩过牌——一局都没有。", "what": "cards", "basis": []}
            return {"reply": (f"我在 {len(rows)} 次牌局里一共打了 {total} 手，"
                              f"赢了大约 {wins:.0f} 手（{100*wins/max(1,total):.0f}%）。"
                              f"依据：journal cards_run 逐局记录"),
                    "what": "cards", "basis": []}
        _act = _topics.get("activity") or {}
        _owner_act = (_dom_owner[0] if (_dom_owner and _dom_owner[1] == "activity")
                      else None)
        if any(m in t for m in _act.get("marks", ())) or _owner_act:
            try:
                from . import world as _world
                from . import life as _life
                if _owner_act and _owner_act != _life.current(k):
                    # 跨活动（life.domains=1）：他问的是别的活动的账——
                    # 有当日计数给计数，没有给该活动的 holding 抽象量。
                    tc = _life.domain_count(k, _owner_act, days=1)
                    if tc.get("rounds"):
                        _u = tc.get("unit") or "回"
                        return {"reply": (f"最近一天我做完 {tc['rounds']} {_u}，"
                                          f"赢 {tc.get('wins', 0)} {_u}，"
                                          f"{'净赚' if tc.get('net', 0) >= 0 else '净亏'} "
                                          f"{abs(tc.get('net', 0)):.1f}。账本上查的。"),
                                "what": _owner_act, "basis": []}
                    rd = _life.domain_read(k, _owner_act, "activity")
                else:
                    rd = _world.read(k, "activity")
                if not rd:
                    return None
                return {"reply": (f"我还在做这件事：手里拿着 {rd.get('holding', 0)} 份，"
                                  f"手头大概 {rd.get('amount', 0):,.0f} "
                                  f"{rd.get('unit', '')}。"
                                  f"细账都在账本里，我不背小数点。"),
                        "what": _owner_act or "trading", "basis": []}
            except Exception:
                return None
        if any(w in t for w in ("目标", "意图", "任务")):
            tot = k.db.execute("SELECT count(*) FROM intent").fetchone()[0]
            done = k.db.execute(
                "SELECT count(*) FROM intent WHERE done_at IS NOT NULL").fetchone()[0]
            return {"reply": (f"我一共立过 {tot} 个目标，完成 {done} 个、"
                              f"还剩 {tot-done} 个（依据：intent 表逐条可查）"),
                    "what": "intent", "basis": []}
        if any(w in t for w in ("日记",)):
            n = k.db.execute(
                "SELECT count(*) FROM journal WHERE op='diary_write'").fetchone()[0]
            return {"reply": f"我写过 {n} 次日记（依据：journal diary_write）。",
                    "what": "diary", "basis": []}
        if any(w in t for w in ("预测", "判断")):
            hit = k.db.execute(
                "SELECT count(*) FROM prediction WHERE status='hit'").fetchone()[0]
            miss = k.db.execute(
                "SELECT count(*) FROM prediction WHERE status='miss'").fetchone()[0]
            return {"reply": (f"我一共对账过 {hit+miss} 条预测：对 {hit}、错 {miss}"
                              f"（依据：prediction 表）。"),
                    "what": "prediction", "basis": []}
        n = k.db.execute(
            "SELECT count(*) FROM raw WHERE deleted_at IS NULL").fetchone()[0]
        return {"reply": f"库里现在一共 {n} 条记忆（依据：raw 表计数）。",
                "what": "raw", "basis": []}
    except Exception:
        return None


def _order(k, text: str) -> dict | None:
    """时间排序问答："哪件先发生"要的是**比较**，不是检索。

    为什么单独一路（2026-11-25 诊断）：检索已经把候选都拿回来了，
    缺的是"对时间戳做一次比较"这个算子——这是符号操作，不是深度问题
    （Cowan 的工作记忆是"保持并操作 4±1 个对象"，操作这一半此前缺失）。
    排序依据 = occurred_at（缺了退 captured_at），逐条带 id 可反查。
    """
    t = text or ""
    if not any(m in t for m in _ORDER_MARKS):
        return None
    reverse = any(m in t for m in ("最晚", "最后发生", "最后"))
    deictic = any(m in t for m in ("这几", "这三", "那些", "刚才", "这些"))
    src = "retrieval"
    hits: list[dict] = []
    # P2：指代问法优先吃**工作记忆**——比较的对象是"刚谈到的那批"，
    # 在 WM 内完成关系操作，不回库（检索 0 次）。
    if deictic:
        slots = _v()._wm_slots(k)
        if len(slots) >= 2:
            hits, src = slots, "wm"
    if not hits:
        hits = _v()._related(k, t, 6)
    # 指代回退："这三件事/刚才那些"没有内容词可检索——
    # 比较的对象是**最近发生的那批**，不是相似度最高的。
    if len(hits) < 2 or (deictic and src == "retrieval"):
        from datetime import datetime, timedelta, timezone
        since = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
        hits = [{"id": r["id"], "body": r["body"], "score": 0.0}
                for r in k.db.execute(
                    "SELECT id, body FROM raw WHERE deleted_at IS NULL "
                    "AND captured_at >= ? ORDER BY captured_at DESC LIMIT 6",
                    (since,))]
        if src == "retrieval":
            src = "recent"
    if len(hits) < 2:
        return {"reply": "我库里凑不出两件可以比先后的事，分不出来。",
                "basis": hits[:1], "kind": "order"}
    rows = []
    for h in hits:
        r = k.db.execute(
            "SELECT occurred_at, captured_at FROM raw WHERE id=?",
            (h["id"],)).fetchone()
        ts = (r["occurred_at"] if r and r["occurred_at"] else
              (r["captured_at"] if r else None)) or ""
        rows.append((ts, h))
    rows.sort(key=lambda x: x[0], reverse=reverse)
    seen, uniq = set(), []
    for _ts, h in rows:
        if h["id"] in seen:
            continue
        seen.add(h["id"])
        uniq.append(h)
    uniq = uniq[:4]
    if len(uniq) < 2:
        return {"reply": "这几件事的时间戳挤在一起，我分不出先后。",
                "basis": uniq[:1], "kind": "order"}
    labels = ["最早的是", "然后是", "接着是", "最后的是"] if not reverse \
        else ["最晚的是", "然后是", "接着是", "最后（最早）的是"]
    if reverse:
        labels = ["最晚的是", "再往前是", "更早是", "最早的是"]
    parts = []
    for i, h in enumerate(uniq):
        parts.append(f"{labels[min(i, len(labels)-1)]}「{_v()._short(h['body'], 30)}」"
                     f"（{h['id'][:6]}）")
    basis_note = ("工作记忆（最近谈到的）+ 发生时间"
                  if src == "wm" else "各条发生时间")
    reply = ("按时间排：" + "；".join(parts) + "。"
             f"依据：{basis_note}（{'倒序' if reverse else '正序'}）可查。")
    return {"reply": reply,
            "basis": [{"id": h["id"], "body": h["body"][:30]} for h in uniq],
            "kind": "order", "source": src}


_RECENT_KEY = "voice.recent_ids"     # 最近说过的依据（避免反复端同一盘菜）


def _recent_ids(k) -> list[str]:
    try:
        return [str(x) for x in json.loads(k.kv_get(_RECENT_KEY) or "[]")]
    except Exception:
        return []


def _note_recent(k, ids) -> None:
    cur = _recent_ids(k)
    for i in ids:
        if not i:
            continue
        if i in cur:
            cur.remove(i)
        cur.append(i)
    try:
        k.kv_set(_RECENT_KEY, json.dumps(cur[-8:], ensure_ascii=False))
    except Exception:
        pass


def _is_fact_q(q: str) -> bool:
    """事实类问句：答案唯一，重复问应该同答而不是换一件。"""
    s = q or ""
    return any(m in s for m in _v()._FACT_MARKS)


def _same_session_s(k) -> float:
    """同一场对话的时间窗（秒）。kv `voice.same_session_s` 可覆盖。"""
    try:
        v = float(k.kv_get("voice.same_session_s") or _v()._SAME_SESSION_S)
    except (TypeError, ValueError):
        return _v()._SAME_SESSION_S
    return max(0.0, v)


def _repeat(q: str, k, mood, n_all, prev: dict | None = None) -> dict | None:
    """同一句又问一遍：不重播，换一件没讲过的事（或如实说没有新的）。

    2026-11-28：「同一句」按**刺激**判（内容词 Jaccard），不再逐字相等——
    换个语气/语序重问，也算同一句（报告 B-4）。
    2026-11-28（R1）：`prev` 给了就直接认定"同一句"——它是上一次的缓存答案，
    比 `voice.last_q` 更可靠（API 直调没有通道写锚，旧实现因此不轮换）。
    """
    if not q.strip():
        return None
    same = prev is not None
    if not same:
        last = str(k.kv_get("voice.last_q") or "").strip()
        same = bool(last) and q.strip() == last
        if not same and last:
            try:
                from . import habit as _hb
                same = _hb.similar(k, q, last)
            except Exception:
                same = False
    if not same:
        return None
    # 状态类/观点类问题本来就该给同一个答案（"你在干什么"问两遍还是那件事），
    # 不能拿"我刚说过"糊弄——只对**往事回忆**做轮换。
    if any(m in q for m in _v()._ACT_MARKS + _v()._DEBT_MARKS + _v()._LEARNED_MARKS):
        return None
    try:
        from . import opinion as _op
        if _op.ask_topic(q):
            return None
    except Exception:
        pass
    hits = []
    for h in _v()._related(k, q, 8):
        b = str(h.get("body") or "").strip()
        if not b or b.endswith(("?", "？")) or b == q.strip():
            continue
        # 只讲他自己知道的事：你自己的问句不是他的记忆（回声）
        try:
            src = k.db.execute("SELECT source FROM raw WHERE id=?",
                               (h.get("id"),)).fetchone()
            if src and src["source"] == "user":
                continue
        except Exception:
            pass
        hits.append(h)
    if not hits:
        return {"ok": True, "reply": "这我刚说过，暂时没有新的了。",
                "basis": [], "kind": "repeat", "mood": mood, "n": n_all}
    _rl = _recent_ids(k)
    if prev:
        # 上次的答案就是"我刚说过的"，不能再选回来（否则轮换形同虚设）。
        # 只剔**第一条**：basis 是"依据列表"（可能 3 条），真正讲出口的只有
        # 第一条；把整个 basis 剔掉会让候选在第 2 轮就见底，之后每轮只剩
        # 同一条（2026-11-28 实测踩过：四次都讲同一件）。
        _prev_ids = {b.get("id") for b in (prev.get("basis") or [])[:1] if b.get("id")}
        if _prev_ids:
            _rest = [x for x in hits if x.get("id") not in _prev_ids]
            if not _rest and len(hits) <= 1:
                # 库里就这一件相关的事：说"再讲一件"却讲同一件是**误导**，
                # 如实说没有新的（2026-11-28 实测：车灯/雨刷/水杯各只一条）。
                return {"ok": True, "reply": "这我刚说过，暂时没有新的了。",
                        "basis": [], "kind": "repeat", "mood": mood,
                        "n": n_all}
            hits = _rest or hits
    _fresh = [x for x in hits if x.get("id") not in _rl]
    h = (_fresh[0] if _fresh else
         min(hits, key=lambda x: _rl.index(x["id"]) if x.get("id") in _rl else -1))
    _note_recent(k, [h["id"]])
    return {"ok": True,
            "reply": f"这我刚说过。再讲一件：{_v()._short(h['body'], 52)}",
            "basis": [h], "kind": "repeat", "mood": mood, "n": n_all}

