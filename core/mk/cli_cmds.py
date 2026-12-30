"""CLI 扩展子命令分派（Phase F4'，自 cli.py 拆出以瘦身主入口，行为逐位不变）。"""
from __future__ import annotations

import json
import sys

from mk.scheduler import Scheduler


def dispatch_extra(a, k, parse_import):
    """分派 mood-why .. sql 全部扩展子命令；未命中返回 None。"""
    if a.cmd == "mood-why":
        from mk import sense
        r = sense.why(k, days=a.days)
        print(json.dumps(r, ensure_ascii=False) if a.json else
              (f"没记：{r['skipped']}" if r.get("skipped") else
               f"净 {r['net']:+.2f}（升 {r['up']} / 降 {r['down']}，{r['n']} 次）：" +
               "；".join(f"{x['why']}（{x['dv']:+.2f}，{x['n']} 次）"
                        for x in r["reasons"])))
        return 0

    if a.cmd == "social":
        from mk import sense
        r = sense.evaluate(k, a.text, who=a.who)
        print(json.dumps(r, ensure_ascii=False) if a.json else
              f"{r['who']} 的评价被判为 {r['kind']}（情绪 {r['dv']:+.2f}）")
        return 0

    if a.cmd == "promise":
        from mk import promise as pr_mod
        if a.make:
            r = pr_mod.make(k, a.make, to_who=a.to, due_at=a.due)
            print(json.dumps(r, ensure_ascii=False) if a.json else
                  f"记下了：{r['what']}（对 {r['to_who']}"
                  + (f"，{r['due_at']} 到期" if r["due_at"] else "") + "）")
            return 0
        if a.done:
            pr_mod.complete(k, a.done)
            print(f"兑现了：{a.done}")
            return 0
        if a.drop:
            if not a.reason:
                print("不行：撤销承诺必须给 --reason（不许悄悄消失）")
                return 2
            pr_mod.drop(k, a.drop, a.reason)
            print(f"撤下了：{a.drop}（理由已记）")
            return 0
        rows = pr_mod.list_open(k)
        if a.json:
            print(json.dumps(rows, ensure_ascii=False))
        elif not rows:
            print("没有未兑现的承诺。")
        else:
            for r in rows:
                who = "" if r["to_who"] == "self" else f" → {r['to_who']}"
                due = f"（{r['due_at'][:16]}）" if r["due_at"] else ""
                print(f"  {r['id']}  {r['what']}{who}{due}")
            for d in pr_mod.due(k):
                print(f"  逾期：{d['what']}")
        return 0

    if a.cmd == "story":
        from mk import self_story
        r = self_story.rebuild(k)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        elif r.get("skipped"):
            print(f"没讲：{r['skipped']}")
        else:
            print(f"共 {len(r['chapters'])} 章：")
            for c in r["chapters"]:
                print(f"  {c['summary']}")
            for t_ in r["turning"]:
                print(f"  [转折] {t_['at'][:10]} {t_['kind']}"
                      + (f" {t_.get('from')} → {t_.get('to')}"
                         if t_.get("kind") == "topic_shift" else
                         f" Δ{t_.get('dv'):+.2f}"))
        return 0

    if a.cmd == "bpe":
        from mk import tokenizer as tk
        r = tk.train(k, merges=a.merges)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        elif r.get("skipped"):
            print(f"没训：{r['skipped']}")
        else:
            enc = tk.encoder(k)
            sample = k.db.execute(
                "SELECT body FROM raw WHERE deleted_at IS NULL LIMIT 1").fetchone()
            print(f"合并 {r['merges']} 条规则；{r['tokens_before']} → "
                  f"{r['tokens_after']} tokens（压缩 {r['compression']}×），"
                  f"词表 {r['vocab']}")
            if sample:
                toks = enc(sample["body"][:40])
                print("  样例:", " / ".join(toks[:8]))
        return 0

    if a.cmd == "bpe-encode":
        from mk import tokenizer as tk
        toks = tk.encode(k, a.text)
        print(json.dumps({"tokens": toks, "n": len(toks)},
                         ensure_ascii=False) if a.json else
              f"{len(toks)} 个单元：" + " / ".join(toks))
        return 0

    if a.cmd == "rnn":
        from mk import rnn as rnn_mod
        r = rnn_mod.train_on_kernel(k, max_texts=a.texts, hidden=a.hidden,
                                    epochs=a.epochs, unit="bpe")
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        elif r.get("skipped"):
            print(f"没训：{r['skipped']}")
        else:
            print(f"训练 {r['sentences']} 句 / 词表 {r['vocab']}；"
                  f"loss {r['losses'][0]} → {r['losses'][-1]}")
            for c_, ws in r["clusters"].items():
                print(f"  簇 {c_}: {' '.join(ws[:8])}")
            print("（真实语料没有词类标签——只报簇样例，不报纯度）")
        return 0

    if a.cmd == "hd":
        from mk import hdc
        pairs = []
        for tok in (a.pairs or "").split():
            if "=" in tok:
                r, f = tok.split("=", 1)
                if r and f:
                    pairs.append((r, f))
        if not pairs:
            print("要给至少一对 role=填充，如：mk hd \"客户=甲 项目=乙\"")
            return 0
        rec = hdc.encode(pairs)
        cands = sorted({v for _, v in pairs})
        rows = []
        for r, f in pairs:
            got = hdc.query(rec, r, cands, top=3)
            rows.append({"role": r, "original": f,
                         "top": [(t, round(s, 3)) for t, s in got],
                         "ok": bool(got) and got[0][0] == f})
        print(json.dumps(rows, ensure_ascii=False) if a.json else
              f"编码 {len(pairs)} 对（D={hdc.DIM}）：\n" +
              "\n".join(f"  {x['role']} → {x['top'][0][0]}"
                        f"（cos {x['top'][0][1]:.2f}，原值 {x['original']} "
                        f"{'✓' if x['ok'] else '✗'}）" for x in rows))
        return 0

    if a.cmd == "lm":
        from mk import langmodel
        r = langmodel.report(k, holdout_frac=a.holdout)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        elif r.get("skipped"):
            print(f"没训：{r['skipped']}")
        else:
            t = r["trained"]
            print(f"训练 {t['texts']} 条 / {t['tokens']} tokens / 词表 {t['vocab']}")
            print(f"留出 {r['test_texts']} 条；PPL 按阶：", r["tune"]["ppl"],
                  f"→ 选 {r['tune']['best']} 阶")
            c = r["calibration"]
            if c.get("skipped"):
                print(f"校准：{c['skipped']}")
            else:
                print(f"top1 命中 {c['hit_rate']:.1%}，平均置信 {c['mean_conf']:.1%}，"
                      f"ECE {c['ece']:.3f}（过度自信 {c['overconf']:+.1%}）")
                for b in c["buckets"]:
                    print(f"  {b['bucket']}: n={b['n']:<4} 置信 {b['conf']:.2f} "
                          f"实际 {b['acc']:.2f}")
        return 0

    if a.cmd == "lm-next":
        from mk import langmodel
        m = langmodel.load(k) if k.db.execute(
            "SELECT count(*) FROM ngram").fetchone()[0] else None
        if m is None:
            print("还没训练：先跑 mk lm")
            return 0
        toks = __import__("mk.util", fromlist=["tokenize"]).tokenize(a.context)
        d = m.dist(toks, top=a.top)
        print(json.dumps([{"tok": t, "p": round(p, 4)} for t, p in d],
                         ensure_ascii=False) if a.json else
              "\n".join(f"{t}\t{p:.3f}" for t, p in d))
        return 0

    if a.cmd == "primitive":
        from mk import compose as comp
        r = comp.extract(k)
        print(json.dumps(r, ensure_ascii=False) if a.json else
              (f"没挖：{r['skipped']}" if r.get("skipped") else
               f"结构原语 {r['primitives']} 条：" +
               "，".join(f"{x['key']}（{x['df']} 个图式）" for x in r["top"])))
        return 0

    if a.cmd == "compose":
        from mk import compose as comp
        r = comp.compose(k, a.a, a.b)
        print(json.dumps(r, ensure_ascii=False) if a.json else
              (f"没拼：{r['skipped']}" if r.get("skipped") else
               f"[造的] {r['claim']}\n  {r['why']}；"
               f"换了 {'，'.join(r['swaps'])}；可信 {r['plausibility']:.2f}"))
        return 0

    if a.cmd == "transfer":
        from mk import compose as comp
        r = comp.transfer(k, a.text)
        print(json.dumps(r, ensure_ascii=False) if a.json else
              (f"没迁：{r['skipped']}" if r.get("skipped") else
               f"先验（{r['why']}）：\n  还缺 " + "、".join(r["missing_fixed"]) +
               (f"\n  可填：" + "，".join(f"{c}:{'/'.join(vs[:3])}"
                                          for c, vs in r["var"].items())
                if r["var"] else "")))
        return 0

    if a.cmd == "why":
        from mk import cause
        r = cause.counterfactual(k, a.act)
        print(json.dumps(r, ensure_ascii=False) if a.json else
              (f"没推：{r['skipped']}" if r.get("skipped") else r["narrative"]))
        return 0

    if a.cmd == "exam":
        from mk import exam
        r = exam.report(k)
        cards = []
        if a.redescribe:
            cards = exam.redescribe(k).get("cards") or []
        if a.practice:
            sug = exam.curriculum(k)
            if sug:
                exam.practice(k, sug["domain"])
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        else:
            print(f"年级「{r['grade']}」：")
            for d, x in r["domains"].items():
                lp = "—" if x.get("lp") is None else f"{x['lp']:+.2f}"
                sc = "缺考" if x.get("score") is None else f"{x['score']:.0%}"
                print(f"  {d:<12} {sc}（样本 {x['samples']}，进度 {lp}）")
            if r.get("note"):
                print(f"  {r['note']}")
            if cards:
                for c_ in cards:
                    print(f"  [规则卡] {c_}")
        return 0

    if a.cmd == "body":
        from mk import body
        b = body.state(k)
        if a.json:
            print(json.dumps(b, ensure_ascii=False))
        else:
            tag = "（困了：少想闲事）" if body.tired(k) else ""
            print(f"睡眠压力 {b['fatigue']:.3f}  昼夜警觉 {b['circadian']:.3f}  "
                  f"合成警觉 {b['alertness']:.3f}  来源 {b['source']}{tag}")
        return 0

    if a.cmd == "rest":
        from mk import body
        r = body.rest(k, hours=a.hours, quality=a.quality)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        elif r.get("skipped"):
            print(f"没睡：{r['skipped']}")
        else:
            print(f"睡了 {r['hours']} 小时（质量 {r['quality']}）："
                  f"睡眠压力 {r['before']:.3f} → {r['after']:.3f}")
        return 0

    if a.cmd == "brief":
        if a.cached:
            text = k.brief_cached()
            if text is None:
                text = k.brief()
                k.brief_save(text)
                print("（缓存不存在或已过期，重新生成）")
        elif a.save:
            text = k.brief()
            k.brief_save(text)
        else:
            text = k.brief()
        print(text)
        return 0

    if a.cmd == "shred":
        fp = None
        try:
            fp = crypto.fingerprint(crypto.pub_of(a.key))
        except Exception:
            pass
        print(f"即将销毁密钥「{a.key}」（{fp or '指纹未知'}）。")
        print("用这把钥加密过的所有私环（private.enc）将**永久不可读**——")
        print("这是'有些记忆带进坟墓'的字面实现，不可逆。")
        if not a.yes:
            ans = input("输入 SHRED 确认：")
            if ans.strip() != "SHRED":
                print("已取消")
                return 1
        ok = crypto.shred_key(a.key)
        if ok:
            k._journal("shred", "kv", a.key, after={"note": "private rings orphaned"})
            print(f"已销毁「{a.key}」。它加密过的私环从此永久沉寂。")
        else:
            print("没找到这把钥。")
        return 0

    if a.cmd == "schemas":
        if a.build:
            from mk import abstraction
            r = abstraction.register_candidates(k, days=90)
            if r["registered"]:
                for x in r["registered"]:
                    print(f"已登记 簇[{x['cluster']}] → 「{x['topic']}」（{x['sources']} 条来源）")
            else:
                print("没有够格的新候选可登记。")
            if r["skipped"]:
                print(f"跳过 {len(r['skipped'])} 个（已登记或样本不足）")
        cands = k.schema_candidates(days=90)
        deg = k.kv_get("schema.degraded")
        if deg:
            print(f"（图式归纳降级：{deg}）")
        rows = k.db.execute(
            "SELECT period,body FROM digest WHERE kind='schema' "
            "AND superseded_at IS NULL").fetchall()
        if rows:
            print("已登记图式：")
            for r in rows:
                print(f"  · {r['period']}  {r['body'].splitlines()[0]}")
        if not cands:
            print("（暂无候选簇——同类事件 ≥3 条才会浮现）")
            return 0
        print("候选簇（mk schema-build <编号> 登记为图式）：")
        for c in cands:
            print(f"  [{c['cluster']}] {c['count']} 条 | 共同元素：{'、'.join(c['common'][:4])}")
            if c["sequence"]:
                print(f"      步骤：{' → '.join(c['sequence'][0])}")
            for b in c["bodies"][:3]:
                print(f"      · {b}")
        return 0

    if a.cmd == "schema-build":
        cands = k.schema_candidates(days=a.days)
        c = next((x for x in cands if x["cluster"] == a.cluster), None)
        if not c:
            print("没有这个候选簇（跑 mk schemas 看列表）")
            return 1
        topic = "、".join(c["common"][:2]) or f"簇{a.cluster}"
        schema = {"topic": topic, "steps": (c["sequence"][0] if c["sequence"] else []),
                  "common": c["common"], "variants": [], "version": 1}
        sid = k.register_schema(topic, schema, c["sources"])
        print(f"图式已登记 [digest {sid}]：{topic}")
        print(f"  步骤：{' → '.join(schema['steps']) or '（序列不足，仅共同元素）'}")
        print(f"  来源 {len(c['sources'])} 条；此后符合此图式的新事件会快编码。")
        return 0

    if a.cmd == "abstract":
        from mk import abstraction
        g = abstraction.info_gain(k, a.scope)
        if a.check:
            out = {"info_gain": g,
                   "threshold": k.kv_get("abstract.min_gain", "6.0"),
                   "on": "转正（2026-11-29：abstract.on 已删，由 info_gain 判据决定）",
                   "schemas": k.db.execute(
                       "SELECT count(*) FROM schema_node").fetchone()[0]}
            print(json.dumps(out, ensure_ascii=False) if a.json else
                  f"信息量 {g} / 阈值 {out['threshold']}（on={out['on']}）"
                  f"；已有 schema {out['schemas']} 个")
            return 0
        r = abstraction.abstract(k, a.scope, force=True)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
            return 0
        if r.get("skipped"):
            print(f"没抽：{r['skipped']}")
            return 0
        for s in r["schemas"]:
            row = k.db.execute("SELECT slots FROM schema_node WHERE id=?",
                               (s["id"],)).fetchone()
            fixed = list(json.loads(row["slots"]).get("fixed") or {})[:6]
            print(f"schema {s['scope']}  支撑 {s['support']}  反例 {s['counter']}"
                  f"  {'更新' if s['updated'] else '新建'}  骨架：{'、'.join(fixed)}")
        reg = r.get("registered") or {}
        print(f"本次覆盖率 {r['coverage']}（{r['rows']} 条）"
              f"  已登记覆盖 {reg.get('ratio', 0.0)}（{reg.get('schemas', 0)} 个图式）"
              f"  信息量 {r['info_gain']}")
        return 0

    if a.cmd == "policy":
        from mk import policy
        if a.settle:
            r = policy.settle(k)
            print(json.dumps(r, ensure_ascii=False) if a.json else
                  f"结算 {r['settled']} 条")
        else:
            st = policy.stats(k)
            if a.json:
                print(json.dumps(st, ensure_ascii=False))
            else:
                for x in st["arms"]:
                    print(f"  {x['arm']}  抽 {x['pulls']} 次  "
                          f"均值 {x['mean'] if x['mean'] is not None else '—'}  "
                          f"累计奖励 {x['reward']}")
                print(f"当前最好：{st['best'] or '还没数据'}  未结算 {st['open']} 条")
        return 0

    if a.cmd == "split":
        from mk import abstraction
        r = abstraction.split(k, a.scope)
        print(json.dumps(r, ensure_ascii=False) if a.json else
              (f"没分：{r['skipped']}" if r.get("skipped") else
               f"按「{r['token']}」分成 {r['parent']}（{r['parent_support']} 条）与 "
               f"{r['child']}（{r['child_support']} 条），差异 {r['contrast']}"))
        return 0

    if a.cmd == "merge":
        from mk import abstraction
        r = abstraction.merge(k, a.a, a.b)
        print(json.dumps(r, ensure_ascii=False) if a.json else
              (f"没合：{r['skipped']}" if r.get("skipped") else
               f"合并 {r['merged'][0]} + {r['merged'][1]} → {r['kept']}"
               f"（吸收 {r['absorbed']}，{r['support']} 条，重叠 {r['similarity']}）"))
        return 0

    if a.cmd == "schema-gen":
        from mk import abstraction
        r = abstraction.generate(k, a.scope, n=max(1, a.n), seed=a.seed)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        elif r.get("skipped"):
            print(f"没造：{r['skipped']}")
        else:
            for c in r["created"]:
                print(f"[造的] {c['claim']}  "
                      f"（{'，'.join(c['swap']) or '原样'}，"
                      f"可信 {c['plausibility']:.2f}，新颖 {c['novelty']:.2f}）"
                      f"  依据 图式 {c['schema_id'][:8]}")
            if not r["created"]:
                print("没造出来：候选都被'已在库里'或评估器滤掉了")
        return 0

    if a.cmd == "shadow":
        from mk import shadow as sh
        r = sh.stats(k) if a.stats else sh.run(k, limit=a.limit)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        elif a.stats:
            print(f"样本 {r['samples']}  命中率 {r['hit_rate']:.0%}  "
                  f"平均 RPE {r['mean_rpe']:+.3f}  边 {r['edges']} 条，"
                  f"平均 trust {r['mean_trust']}")
        else:
            print(f"登记 {r.get('registered', 0)} 条，归因 {r.get('credited', 0)} 条，"
                  f"平均 RPE {r.get('mean_rpe')}，命中率 {r.get('hit_rate')}"
                  if not r.get("skipped") else f"没跑：{r['skipped']}")
        return 0

    if a.cmd == "agenda":
        from mk import agenda as ag
        rows = ag.items(k, limit=8)
        print(json.dumps(rows, ensure_ascii=False) if a.json else
              ("\n".join(f"{r['gain']:.2f}  {r['kind']:<10} {r['why']}" for r in rows)
               or "议程空：没有值得想的，或 24h 内都想过了"))
        return 0

    if a.cmd == "think":
        from mk import idle
        r = idle.think(k)
        print(json.dumps(r, ensure_ascii=False) if a.json else
              (f"没想：{r['skipped']}" if r.get("skipped") else
               f"{r.get('agenda', {}).get('kind', '?')}：{r.get('agenda', {}).get('why', '')}\n"
               f"模式 {r.get('mode')}  产出 {r.get('produced', 0)}  "
               f"深度 {r.get('depth')}  花费 {r.get('cost')}"))
        return 0

    if a.cmd == "generate":
        from mk import divergent
        r = divergent.generate(k, n=a.n)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        elif r.get("skipped"):
            print(f"没生成：{r['skipped']}")
        else:
            print(f"扫了 {r['scanned']} 条，留 {r['kept']} 个"
                  f"（宽度 {r['breadth']}，平均可信度 {r['avg_plausibility']}）")
            for c in r["created"]:
                print(f"  {c['score']:.2f} {c['claim']}  [{c['replace']}]")
        return 0

    if a.cmd == "say":
        from mk import voice
        if a.text:
            r = voice.reply(k, a.text)
            print(json.dumps(r, ensure_ascii=False) if a.json else r["reply"])
            if not a.json and r["basis"]:
                print(f"  （依据 {len(r['basis'])} 条："
                      f"{'、'.join(x['id'][:6] for x in r['basis'])}）")
        else:
            r = voice.initiative(k)
            print(json.dumps(r, ensure_ascii=False) if a.json else
                  (r.get("say") or "（它现在没什么要说的）"))
        return 0

    if a.cmd == "step":
        from mk import worldmodel
        cands = [c.strip() for c in a.candidates.split("|")] if a.candidates else None
        r = worldmodel.step(k, state=a.context, action=a.action,
                          candidates=cands, topk=a.k)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
            return 0
        if r.get("skipped"):
            print(f"推不了：{r['skipped']}")
            return 0
        print("接下来最可能：")
        for n in r["next"]:
            print(f"  {n['p']:.2f}  {n['body']}")
        b = r["basis"]
        print(f"  （依据：相似情境 {len(b['analogs'])} 个、后继 {len(b['successors'])} 条"
              f"{'、图式 ' + str(len(b['schemas'])) + ' 个' if b['schemas'] else ''}）")
        return 0

    if a.cmd == "predict":
        from mk import predict as pm
        try:
            if a.settle:
                if not a.outcome:
                    print("裁决必须给 --outcome hit|miss|void")
                    return 1
                r = pm.settle(k, a.settle, a.outcome, a.note)
                print(json.dumps(r, ensure_ascii=False) if a.json else
                      f"已裁决 {r['id']} → {r['outcome']}（RPE {r['rpe']:+.2f}）")
                return 0
            if a.stats:
                s = pm.stats(k)
                if a.json:
                    print(json.dumps(s, ensure_ascii=False))
                    return 0
                if not s["by_category"]:
                    print("（还没有预测）")
                    return 0
                print("分类别（命中率只在已裁决上算，void 不算命中）：")
                for cat, c in sorted(s["by_category"].items()):
                    hr = "—" if c["hit_rate"] is None else f"{c['hit_rate']:.0%}"
                    print(f"  {cat}: 命中 {c['hit']} / 失误 {c['miss']} / "
                          f"作废 {c['void']} / 未结 {c['open']} → {hr}")
                cal = s["calibration"]
                if cal["ece"] is not None:
                    print(f"校准 ECE {cal['ece']}（已裁决 {cal['n']} 条）：")
                    for b in cal["buckets"]:
                        if b["n"]:
                            print(f"  说 {b['range']} 的那批：实际 {b['hit_rate']:.0%}"
                                  f"（n={b['n']}）")
                elif cal["n"]:
                    print(f"（已裁决 {cal['n']} 条，少于 5 条不报 ECE —— 小样本是噪音）")
                return 0
            if a.list or not a.claim:
                rows = pm.list_all(k) if a.all else pm.list_open(k)
                if not rows:
                    print("（没有未结预测）")
                    return 0
                for r in rows:
                    print(f"  [{r['status']}] {r['id']}  {r['claim'][:40]}"
                          f"  截止 {r['horizon'][:10]}  信心 {r['confidence']:.2f}")
                return 0
            basis = [x.strip() for x in (a.basis or "").split(",") if x.strip()]
            r = pm.register(k, a.claim, a.horizon, a.falsifier,
                            confidence=a.confidence, basis=basis, category=a.category)
            print(json.dumps(r, ensure_ascii=False) if a.json else
                  f"已登记 [{r['id']}] {r['claim'][:40]}  截止 {r['horizon'][:10]}"
                  f"  信心 {r['confidence']:.2f}")
            return 0
        except ValueError as e:
            print(f"没成：{e}")
            return 1

    if a.cmd == "emotion":
        from mk import emotion_loop as el
        if a.absorb is not None:
            r = el.absorb(k, days=a.absorb)
            print(json.dumps(r, ensure_ascii=False) if a.json else
                  (f"没吸收：{r['skipped']}" if r.get("skipped") else
                   f"吸收 {r['n']} 条（均价 {r['mean_tone']:+.2f}）："
                   f"情态 {r['valence_before']:+.2f} → {r['valence_after']:+.2f}"))
            return 0
        if a.speak is not None:
            ok = el.want_to_speak(k, a.speak)
            print(json.dumps({"speak": ok, "threshold": el.speak_threshold(k)},
                             ensure_ascii=False) if a.json else
                  (f"会开口（阈值 {el.speak_threshold(k)}）" if ok else
                   f"不会开口（阈值 {el.speak_threshold(k)}）"))
            return 0
        if a.recall:
            rows = el.valenced_recall(k, a.recall, n=5)
            if a.json:
                print(json.dumps(rows, ensure_ascii=False))
                return 0
            for r in rows:
                print(f"  {r.get('tone', 0):+.0f}  {r['body'][:50]}")
            return 0
        s = el.stats(k)
        print(json.dumps(s, ensure_ascii=False) if a.json else
              f"情态 {s['valence']:+.2f}（唤醒 {s['arousal']:.2f}"
              f"{'，修复模式' if s['repair'] else ''}）\n"
              f"近 7 天负性占比 {s['negative_share_7d']:.0%}（{s['n_7d']} 条）\n"
              f"开口阈值 {s['speak_threshold']}")
        return 0

    if a.cmd == "decide":
        from mk import selection
        if a.history:
            rows = selection.history(k)
            if a.json:
                print(json.dumps(rows, ensure_ascii=False))
                return 0
            for r in rows:
                print(f"  {r['at'][:16]}  {r['outcome']:<7} {r['action']}  "
                      f"{(r['group_key'] or '')}")
            return 0
        try:
            opts = []
            for raw in (a.option or []):
                parts = raw.split(":")
                if len(parts) < 3:
                    raise ValueError(f"候选格式要 action:value:conflict[:group]：{raw}")
                opts.append({"action": parts[0], "value": float(parts[1]),
                             "conflict": float(parts[2]),
                             "group": parts[3] if len(parts) > 3 else None})
            r = selection.decide(k, opts)
        except ValueError as e:
            print(f"没成：{e}")
            return 1
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
            return 0
        if not r["chosen"]:
            print("全被否决 —— 宁可不做。")
        else:
            print(f"选：{r['chosen']['action']}（分 {r['chosen']['score']}）")
        for v in r["vetoed"]:
            print(f"  否决 {v['action']}：{v['why']}")
        return 0

    if a.cmd == "decouple":
        from mk import emotion_loop as el
        r = el.decouple(k, rounds=a.rounds)
        print(json.dumps(r, ensure_ascii=False) if a.json else
              f"脱钩 {r['updated']} 条（平均 detach {r['mean_detach']}，"
              f"上限 {r['max_detach']}）")
        return 0

    if a.cmd == "person":
        from mk import person
        try:
            if a.build:
                m = person.build(k, a.build)
                print(json.dumps(m, ensure_ascii=False) if a.json else
                      f"{m['name']}：支撑 {m['based_on']} 条，置信 {m['confidence']:.2f}\n"
                      f"  在意：{'、'.join(list(m['traits']['在意'])[:6]) or '—'}\n"
                      f"  忌讳：{'、'.join(list(m['traits']['忌讳'])[:6]) or '—'}")
                return 0
            if a.advise:
                if not a.topic:
                    print("要 --topic（例如 --advise 张伟 --topic 预算）")
                    return 1
                r = person.advise(k, a.advise, a.topic)
                print(json.dumps(r, ensure_ascii=False) if a.json else
                      f"{r['name']} × {a.topic} → {r['verdict']}（置信 {r['confidence']:.2f}）"
                      f"\n  {r['why']}")
                return 0
            rows = person.models(k)
            if a.json:
                print(json.dumps(rows, ensure_ascii=False))
                return 0
            if not rows:
                print("（还没有他人模型；用 mk person --build 姓名）")
                return 0
            for r in rows:
                print(f"  {r['name']}  置信 {r['confidence']:.2f}  支撑 {r['based_on']} 条")
            return 0
        except ValueError as e:
            print(f"没成：{e}")
            return 1

    if a.cmd == "idle":
        from mk import idle
        if a.ruminate:
            r = idle.ruminate(k, a.ruminate)
            print(json.dumps(r, ensure_ascii=False) if a.json else
                  (f"[{r['cluster']}] " + ("止损：" if r["stopped"] else "想了一次：")
                   + r["stop_reason"]))
            return 0
        if a.runs:
            rows = idle.runs(k)
            if a.json:
                print(json.dumps(rows, ensure_ascii=False))
                return 0
            for r in rows:
                print(f"  {r['at'][:16]}  {r['mode']:<11} 产出 {r['produced']}  "
                      f"{r['seconds']}s  {(r['cluster'] or '')[:18]}  {r['stop_reason'][:30]}")
            return 0
        if a.stats:
            s = idle.stats(k)
            print(json.dumps(s, ensure_ascii=False) if a.json else
                  "\n".join(f"  {m}: {v['runs']} 次 / 产出 {v['produced']}"
                            for m, v in s["by_mode"].items()) or "（没有空闲记录）")
            return 0
        modes = tuple(x.strip() for x in a.modes.split(",")) if a.modes else idle.MODES
        r = idle.run(k, minutes=a.minutes, modes=modes)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
            return 0
        for m in r["modes"]:
            print(f"  {m['mode']:<11} 产出 {m.get('produced', 0)}  {m.get('stop', '')[:40]}")
        return 0

    if a.cmd == "budget":
        from mk import budget as budget_mod
        try:
            if a.plan:
                p = budget_mod.plan_depth(k, a.plan[0], a.plan[1],
                                          fatigue=a.fatigue, day=a.day)
                if a.json:
                    print(json.dumps(p, ensure_ascii=False))
                    return 0
                print(f"想 {p['depth']} 步（成本 {p['cost']}，余额 {p['remaining']}）："
                      f"{p['why']}")
                if not p["allowed"]:
                    print("  ⚠ 预算不够，连一步都跑不了")
                return 0
            if a.charge:
                r = budget_mod.charge(k, a.charge, a.cost, day=a.day)
                print(json.dumps(r, ensure_ascii=False) if a.json else
                      (f"扣费 {r['cost']}（{r['action']}）→ 今日已用 {r['spent']}/{r['cap']}"
                       if r["ok"] else f"没扣：{r['reason']}"))
                return 0
            b = budget_mod.budget(k, a.day)
            if a.json:
                print(json.dumps(b, ensure_ascii=False))
                return 0
            print(f"{b['day']}：已用 {b['spent']}/{b['cap']}，余 {b['remaining']}")
            for act, v in sorted(b["breakdown"].items()):
                print(f"  {act}: {v}")
            return 0
        except ValueError as e:
            print(f"没成：{e}")
            return 1

    if a.cmd == "tension":
        from mk import salience
        t = salience.tension(k)
        if a.json:
            print(json.dumps(t, ensure_ascii=False))
            return 0
        print(f"张力 {t['tension']}（阈值 {t['threshold']}）· 主因：{t['focus']}")
        d = t["detail"]
        print(f"  冲突 {d['conflict']} · 未结目标 {d['intent']} · "
              f"预测 {d['hit']} 中 / {d['miss']} 错 · 沉默 {d['silence_days']} 天")
        return 0

    if a.cmd == "recombine":
        from mk import recombine
        r = recombine.generate(k, n=a.n, keep=a.keep)
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
            return 0
        if r.get("skipped"):
            print(f"没想：{r['skipped']}")
            return 0
        print(f"扫描 {r['scanned']} 对，留下 {r['kept']} 个候选（7 天有效）：")
        for c in r["created"]:
            print(f"  [{c['id']}] {c['score']:.2f}  {c['claim'][:64]}")
        gm = r["graph"]
        print(f"  图：节点 {gm['nodes']} · 边 {gm['edges']} · "
              f"平均路径 {gm['avg_path']} · 聚类系数 {gm['clustering']}")
        return 0

    if a.cmd == "hypotheses":
        from mk import recombine
        s = recombine.stats(k)
        if a.json:
            print(json.dumps(s, ensure_ascii=False))
            return 0
        if a.stats:
            print(f"候选 {s['counts']['candidate']} · 采纳 {s['counts']['accepted']} · "
                  f"拒绝 {s['counts']['rejected']} · 过期 {s['counts']['expired']}")
            if s["judged"]:
                print(f"采纳率 {s['adoption']:.0%} · 拒绝率 {s['rejection']:.0%}"
                      f"（已裁决 {s['judged']} 条）")
            else:
                print("（还没有裁决）")
            return 0
        q = ("SELECT * FROM hypothesis" if a.all else
             "SELECT * FROM hypothesis WHERE status='candidate'")
        rows = k.db.execute(q + " ORDER BY score DESC, id").fetchall()
        if not rows:
            print("（没有候选；跑 mk recombine）")
            return 0
        for r in rows:
            print(f"  [{r['status'][:8]}] {r['id']}  {r['score']:.2f}  {r['claim'][:60]}")
        return 0

    if a.cmd == "hypothesis":
        from mk import recombine
        try:
            r = recombine.settle_hypothesis(
                k, a.id, "accepted" if a.accept else "rejected", a.note)
        except ValueError as e:
            print(f"没成：{e}")
            return 1
        print(f"{r['id']} → {r['status']}")
        s = recombine.stats(k)
        if s["judged"]:
            print(f"采纳率 {s['adoption']:.0%} · 拒绝率 {s['rejection']:.0%}")
        return 0

    if a.cmd == "context":
        from mk import context as context_mod
        try:
            if a.clear:
                n = context_mod.clear(k)
                print(f"清空 {n} 个情境槽（已留痕）")
                return 0
            if a.decay:
                n = context_mod.decay(k)
                print(f"已按半衰 {context_mod.HALF_LIFE_H}h 折算；归零 {n} 个")
                return 0
            if a.push:
                r = context_mod.push(k, a.push, a.weight, a.source)
                print(json.dumps(r, ensure_ascii=False) if a.json else
                      f"当下：{r['key']}  weight {r['weight']}")
                return 0
            if a.from_text:
                rs = context_mod.push_text(k, a.from_text, a.weight, a.source)
                print(json.dumps(rs, ensure_ascii=False) if a.json else
                      ("推入：" + "、".join(f"{x['key']}({x['weight']})" for x in rs)
                       if rs else "没认出人/结构（先跑 mk abstract 才有 topic）"))
                return 0
            rows = context_mod.slots(k, only_active=not a.all)
            if a.json:
                print(json.dumps(rows, ensure_ascii=False))
                return 0
            if not rows:
                print("（当下没有活跃情境）")
                return 0
            for r in rows:
                print(f"  {r['key']}  {r['weight']:.3f}  {r['source']}  {r['updated_at'][:16]}")
            return 0
        except ValueError as e:
            print(f"没成：{e}")
            return 1

    if a.cmd == "reconstruct":
        from mk import reconstruct as rc
        try:
            if a.traces:
                rows = rc.traces(k, a.raw)
                if a.json:
                    print(json.dumps(rows, ensure_ascii=False))
                    return 0
                if not rows:
                    print("（还没有重构痕迹）")
                    return 0
                for r in rows:
                    d = json.loads(r["delta"])
                    print(f"  {r['at'][:16]}  {r['raw_id'][:8]}  {r['mode']}  "
                          f"细节 -{d['detail_loss']:.0%}  结构保留 {d['core_gain']:.0%}")
                    print(f"    before: {r['before'][:56]}")
                    print(f"    after : {r['after'][:56]}")
                return 0
            if a.id:
                r = rc.reconstruct(k, a.id, force=True)   # 手动 = 显式意图
                print(json.dumps(r, ensure_ascii=False) if a.json else
                      (f"没动：{r['skipped']}" if r.get("skipped") else
                       f"重构 {r['raw_id'][:8]}：细节 -{r['detail_loss']:.0%}，"
                       f"结构保留 {r['core_gain']:.0%}\n  丢掉：{r['dropped']}"))
                return 0
            rows = rc.due(k)
            if a.json:
                print(json.dumps(rows, ensure_ascii=False))
                return 0
            if not rows:
                print("（没有该重构的：需要被取用 ≥5 次且有可丢的细节句）")
                return 0
            for r in rows:
                print(f"  {r['id'][:8]}  取用 {r['ac']} 次  已丢细节 "
                      f"{rc.used_loss(k, r['id']):.0%}  {r['body'][:40]}")
            return 0
        except ValueError as e:
            print(f"没成：{e}")
            return 1

    if a.cmd == "import":
        try:
            items, kind = parse_import(a.path)
        except ValueError as e:
            print(f"导入失败：{e}")
            print("支持的形态：JSON 数组 / Markdown、txt 目录 / 单个 txt。")
            return 1
        if not items:
            print(f"{kind}里没有可导入的内容")
            return 1
        print(f"解析 {kind}：{len(items)} 段，开始写入……")
        r = k.import_items(items, source=a.source)
        print(f"入库 {r['stored']} 条，重复跳过 {r['skipped']} 条（sha 去重）。")
        if not a.no_index and r["stored"]:
            print("建索引中……")
            n = Scheduler(k).task_index()
            print(f"索引完成（{n} 条）。现在 mk daily 和 mk recall 都有货了。")
        elif a.no_index:
            print("跳过索引——稍后跑 mk index。")
        return 0

    if a.cmd == "train":
        from mk import ranker
        r = ranker.train(k, max_items=a.items, probes=a.probes, epochs=a.epochs)
        if not r["ok"]:
            print(f"没训练：{r['why']}")
            return 1
        ev = r["eval"]
        print(f"造题 {r['pairs']} 对（留出 {ev['base']['n']} 条，未参与训练）")
        if r.get("real_pairs"):
            print(f"  其中真实反馈 {r['real_pairs']} 对"
                  f"（来自 {r['real_queries']} 个你真搜过的查询，权重 ×3）")
        print(f"损失 {r['fit']['loss_first']} → {r['fit']['loss_last']}"
              f"（{r['fit']['epochs']} 轮）")
        b, l = ev["base"], ev["learn"]
        print(f"  基线    hit@1 {b['hit@1']:.3f}   hit@5 {b['hit@5']:.3f}   MRR {b['mrr']:.3f}")
        print(f"  学习后  hit@1 {l['hit@1']:.3f}   hit@5 {l['hit@5']:.3f}   MRR {l['mrr']:.3f}")
        up, down = ev["moved"]["up"], ev["moved"]["down"]
        print(f"  重排    {up} 条上升 / {down} 条下降 / {ev['moved']['same']} 条不动")
        if not r["enough"]:
            print("  · 留出集不足 20 条，不下结论；权重已保存，但不上线。")
        elif r["promoted"]:
            print("  · 留出集上确实更好 → 已进影子模式（不改序，只记录）。")
            print("    看它想怎么改：mk rank --diff \"某个查询\"")
            print("    确认无误后上线：mk rank --mode on")
        else:
            print("  · 留出集上没有更好 → 权重已存但不上线（常量权重继续用）。")
        print("  学到的（按影响排序）：")
        ws = sorted(r["weights"].items(), key=lambda x: -abs(x[1]))[:6]
        for name, v in ws:
            print(f"    {name:<10} {v:+.3f}")
        if a.apply:
            k.kv_set("rank.mode", "on")
            print("  已按 --apply 上线（rank.mode=on）。")
        return 0

    if a.cmd == "rank":
        from mk import ranker
        if a.mode:
            k.kv_set("rank.mode", a.mode)
            print(f"排序器模式：{a.mode}"
                  + {"off": "（用常量权重，和以前完全一样）",
                     "shadow": "（只记录不改序）",
                     "on": "（真的重排）"}[a.mode])
            return 0
        rk = ranker.load(k)
        st = k.feedback_stats()
        print(f"模式：{ranker.mode(k)}   权重：{'有' if rk else '没有（先跑 mk train）'}")
        print(f"真实反馈：used {st.get('used', 0)} / wrong {st.get('wrong', 0)}"
              f"（带查询词 {st['with_query']} 条 —— 这些才进得了训练）")
        if rk:
            m = rk.meta
            print(f"训练时间：{m.get('trained_at', '?')}   样本：{m.get('pairs', '?')} 对")
            e = m.get("eval") or {}
            if e:
                print(f"留出集：基线 hit@1 {e['base']['hit@1']:.3f} → "
                      f"学习后 {e['learn']['hit@1']:.3f}")
            ws = sorted(zip(ranker.FEATURES, rk.w), key=lambda x: -abs(x[1]))[:8]
            print("权重（标准化后，正=往前推）：")
            for name, v in ws:
                print(f"  {name:<10} {v:+.3f}")
        if a.diff:
            if not a.query:
                print("用法：mk rank --diff \"查询\"")
                return 2
            hits = k.recall(a.query, k=8, log=False, capture=True)
            feats = getattr(k, "_last_feats", {}) or {}
            if not hits:
                print("这条查询没有召回任何东西。")
                return 0
            scored = [(h["score"] * (rk.gain(feats[h["id"]])
                                     if (rk and h["id"] in feats) else 1.0), h)
                      for h in hits]
            base = [h["id"] for h in hits]
            new = [h["id"] for _, h in sorted(scored, key=lambda x: -x[0])]
            body = {h["id"]: h["body"][:40] for h in hits}
            print("\n它会怎么改（左=基线，右=学习后）：")
            for i in range(min(5, len(base))):
                mark = "=" if base[i] == new[i] else "≠"
                print(f" {mark} {i+1}. {body[base[i]]:<42} | {body.get(new[i], '')}")
            print(f"\n前 5 条里变了 {sum(1 for i in range(min(5, len(base))) if base[i] != new[i])} 处")
        return 0

    if a.cmd == "curve":
        from mk import ranker
        rows = ranker.curve(k, probes=a.probes, buckets=a.buckets)
        if not rows:
            print("库太小（或没有时间信息），画不出曲线。")
            return 1
        print(f"{'语料':>6} {'时间点':>12} {'入池':>7} {'命中@10':>8} {'基线hit@1':>9} "
              f"{'学习后':>7} {'基线MRR':>8} {'学习MRR':>8}")
        print("-" * 76)
        for r in rows:
            print(f"{r['corpus']:>6} {r['cut'][:10]:>12} "
                  f"{r['in_cand']}/{r['n']:<5} {r['base']['found']:>4}/{r['n']:<3} "
                  f"{r['base']['hit@1']:>9.3f} {r['learn']['hit@1']:>7.3f} "
                  f"{r['base']['mrr']:>8.3f} {r['learn']['mrr']:>8.3f}")
        print("\n读法：")
        print("  · 基线随语料变大而下降 = 干扰在吃掉收益（越是真实日记越明显）")
        print("  · 学习后高于基线 = 排序器在对冲干扰")
        print("  · 入池很高但命中很低 = 瓶颈不在排序，在打分差距（目标召回了却排不进来）")
        print("  · 入池本身掉下去 = 瓶颈在候选生成（目标压根没被召回），排序器无能为力")
        return 0

    if a.cmd == "daemon":
        import time as _time
        print(f"调度守护启动：每 {a.interval}s 跑一次 tick（Ctrl-C 退出）")
        ticks = 0
        while a.max_ticks is None or ticks < a.max_ticks:
            for r in s.tick():
                if r["result"]:
                    print(f"  [{r['task']}] {r['result']}")
            ticks += 1
            _time.sleep(a.interval)
        return 0

    if a.cmd == "expunge":
        n = k.db.execute("SELECT count(*) FROM raw").fetchone()[0]
        print(f"即将物理擦除 {n} 条记忆与全部索引/摘要/边。")
        print("审计链保留（碑还在，字没了）。此操作**不可逆**。")
        if not a.yes:
            ans = input("输入 EXPUNGE 确认：")
            if ans.strip() != "EXPUNGE":
                print("已取消")
                return 1
        r = k.expunge_all()
        print(f"已擦除：{sum(v for v in r['wiped'].values() if isinstance(v, int))} 行。")
        print("  审计链保留。若曾 seal，年度信物的副本不受影响。")
        return 0

    if a.cmd == "daily":
        d = k.daily()
        print(f"—— {d['date']} ——")
        if not d["sections"]:
            print("今天没有要说的。记忆还在积累。")
            return 0
        for sec in d["sections"]:
            print(f"\n【{sec['kind']}】")
            for x in sec["items"]:
                at = f"  ({x.get('at')})" if x.get("at") else ""
                print(f"  · {x['text']}{at}  [{x['id'][:8]}]")
        return 0

    if a.cmd == "alias":
        if a.confirm:
            v, c = a.confirm
            ok = k.add_alias_name(v, c, source="explicit", confidence=1.0)
            print("已确认（1.0，参与检索扩展）" if ok else "没有这条候选（或已是显式）")
            return 0
        if a.list:
            rows = k.db.execute(
                "SELECT variant,canonical,confidence,source FROM alias_names "
                "ORDER BY source, variant").fetchall()
            if not rows:
                print("（没有别名）")
            for r in rows:
                mark = "✓参与检索" if r["source"] == "explicit" else "?候选（--confirm 确认）"
                print(f"  {r['variant']} = {r['canonical']}  [{r['source']} {r['confidence']}] {mark}")
            return 0
        if len(a.pair) != 2:
            print("用法：mk alias 别名 正名；或 --list / --confirm 别名 正名", file=sys.stderr)
            return 2
        ok = k.add_alias_name(a.pair[0], a.pair[1], source="explicit", confidence=1.0)
        print("已登记（1.0）：查这个称呼会同时带出另一个称呼的记忆。" if ok else "已存在/无效")
        return 0

    if a.cmd == "supersede":
        ok = k.supersede(a.old, a.by, reason=a.reason)
        if ok:
            print(f"已覆盖：[{a.old}] 退场（asof 过去仍可见），由 [{a.by}] 接替")
            print("  可逆：清掉 valid_until 即复活。审计链已记录。")
        else:
            print("没找到这条（或已被覆盖过）")
        return 0

    if a.cmd == "visibility":
        print("已标注" if k.set_visibility(a.id, a.vis) else "没找到这条")
        return 0

    if a.cmd == "seal":
        r = k.seal_year(a.year, successor_key=a.to_key, owner_key=a.owner_key,
                        out_dir=a.dir)
        m = r["manifest"]
        rings = m["rings"]
        print(f"年度信物 [{a.year}] 已封存：{r['dir']}")
        print(f"  该年 {m['entries']} 条记忆 → "
              f"篆刻环 {rings['engraved']} / 传承环 {rings['legacy']} / 私环 {rings['private']}")
        if m["successor_fp"]:
            print(f"  传承人指纹：{m['successor_fp'][:16]}…")
        if m["owner_fp"]:
            print(f"  主人遗嘱钥指纹：{m['owner_fp'][:16]}…（销毁此钥=私环永久不可读）")
        print(f"  承诺哈希（可铭刻）：engraved={m['sha256']['engraved'][:16]}…")
        print("  主信物不受影响：记忆库继续生长。")
        return 0

    if a.cmd == "replay":
        r = k.replay(days=a.days, rate=a.rate)
        if r.get("skipped"):
            print(f"今天已经重放过（每日幂等）：{r}")
            return 0
        print(f"重放 {r['pairs']} 对相邻序列，强化 {r['strengthened']} 条边")
        print("  练过的路变成直路：下次检索，中间条目会被更快带出来。")
        return 0

    if a.cmd == "wm":
        if a.clear:
            print(f"已清空 {k.wm_clear()} 个槽")
            return 0
        st = k.wm_state()
        print(f"工作记忆 {len(st['slots'])}/{st['capacity']} 槽"
              + (f"   当前主题：{st['topic']}" if st["topic"] else "   （空的）"))
        for s_ in st["slots"]:
            body = (s_.get("body") or "")[:50]
            print(f"  [{s_['slot']}] {s_['at'][:19]}  {(body or '（空槽）')}")
            if s_["topic"]:
                print(f"      线索：{s_['topic']}")
        return 0

    if a.cmd == "intend":
        try:
            iid = k.intend(a.what, due_at=a.due, on_topic=a.on_topic, raw_id=a.raw_id)
        except ValueError as e:
            print(f"错误: {e}", file=sys.stderr)
            return 2
        trig = []
        if a.due:
            trig.append(f"到期 {a.due}")
        if a.on_topic:
            trig.append(f"话题「{a.on_topic}」")
        print(f"已登记 #{iid}（{' / '.join(trig)}）：{a.what}")
        return 0

    if a.cmd == "intents":
        rows = k.intents_due() if a.due else k.intents("all" if a.all else "open")
        if not rows:
            print("（没有）")
        for r in rows:
            mark = "✓" if r["done_at"] else ("×" if r["cancelled_at"] else "·")
            trig = []
            if r["due_at"]:
                trig.append(f"到期 {r['due_at'][:16]}")
            if r["on_topic"]:
                trig.append(f"话题「{r['on_topic']}」")
            print(f" {mark} #{r['id']:<3} {' / '.join(trig) or '(无触发器)':<28} {r['what']}")
        return 0

    if a.cmd == "done":
        print("已完成" if k.intent_done(a.id) else "没找到这条（或已完成）")
        return 0

    if a.cmd == "assess":
        r = k.assess(a.q, k=a.k)
        icon = {"high": "确定", "medium": "大概", "low": "不确定", "none": "没有"}[r["level"]]
        print(f"{icon}（{r['score']:.2f}）—— {r['why']}")
        for x in r["items"]:
            print(f"  {x['confidence']:.2f}  [{'/'.join(x['routes'])}]  {x['body']}")
        return 0

    if a.cmd == "conflict":
        rows = k.conflicts(min_sim=a.min_sim, limit=a.limit)
        if not rows:
            print("没有发现不一致的条目对。")
            return 0
        print(f"发现 {len(rows)} 对：\n")
        for r in rows:
            tag = "自相矛盾" if r["kind"] == "self" else "待确认"
            print(f"  [{tag}] 相似度 {r['similarity']} —— {r['why']}")
            print(f"   · [{r['a_id']}] {r['a']}")
            print(f"   · [{r['b_id']}] {r['b']}")
            print()
        return 0

    if a.cmd == "flips":
        rows = k.flip_stats()
        if not rows:
            print("（没有改过口的条目）")
        for r in rows:
            path = " → ".join(x["stance"] for x in r["chain"])
            print(f"  {r['count']} 次  {r['raw_id']}  {path}   {r['body']}")
            for x in r["chain"]:
                if x["reason"]:
                    print(f"        {x['at'][:10]} {x['stance']:<9} {x['reason']}")
        return 0

    if a.cmd == "chain":
        from mk import integrity
        v = integrity.verify_chain(k)
        b = integrity.verify_bodies(k)
        print(f"链长 {v['count']} 条   根哈希 {v['root'][:16]}…")
        print(f"审计：{'完整' if v['ok'] else v['reason']}")
        print(f"正文：{b['checked']} 条，" +
              ("全部与指纹相符" if b["ok"] else f"有 {len(b['bad'])} 条被改过：{b['bad']}"))
        if a.anchor:
            r = integrity.anchor(k, a.anchor, note=a.cmd)
            print(f"已锚定到 {r['path']}（{r['count']} 条 / {r['root'][:16]}…）")
            print("  这个文件要在库外面留一份：网盘、git、或抄在纸上。")
        if a.check_anchor:
            r = integrity.verify_anchor(k, a.check_anchor)
            print(f"锚定核对：{'通过' if r['ok'] else '失败'} —— {r['reason']}")
            if not r["ok"]:
                return 1
        return 0 if (v["ok"] and b["ok"]) else 1

    if a.cmd == "export":
        from mk.archive import export
        r = export(k, a.dir, full=a.full, encrypt_to=a.encrypt_to)
        print(f"已写入 {a.dir}：{r['files']} 个分卷，新增 {r['added']} 条事件"
              + (f"，重写 {r['rewritten']} 个" if r["rewritten"] else "")
              + (f"，已加密（收件人 {r['fp']}）" if r.get("enc") else ""))
        c = r["counts"]
        print(f"  库内：raw {c['raw']} / judge {c['judge']} / note {c['note']}")
        return 0

    if a.cmd == "verify":
        from mk.archive import verify
        key = None
        if a.key:
            from mk import crypto
            key = crypto.load_key(a.key)
        r = verify(k, a.dir, key=key)
        if r["ok"]:
            print(f"一致：{r['files']} 个分卷，raw {r['counts']['raw']} / "
                  f"judge {r['counts']['judge']}（快照 {r['at']}）")
            return 0
        print(f"发现 {len(r['problems'])} 处问题：")
        for p in r["problems"]:
            print(f"  · {p}")
        return 1

    if a.cmd == "health":
        print(json.dumps(k.index_health(), ensure_ascii=False, indent=2))
        return 0

    if a.cmd == "journal":
        for r in k.db.execute(
                "SELECT id,at,op,tbl,row_id,after FROM journal ORDER BY id DESC LIMIT ?", (a.n,)):
            print(f"{r['id']:>4} {r['at'][:19]} {r['op']:<12} {r['tbl']:<10} "
                  f"{str(r['row_id'] or ''):<18} {(r['after'] or '')[:70]}")
        return 0

    if a.cmd == "forget":
        ok = k.forget(a.id, reason=a.reason)
        print("forgotten (tombstoned)" if ok else "not found / already forgotten")
        return 0 if ok else 1

    if a.cmd == "unarchive":
        ok = k.unarchive(a.id)
        print("unarchived" if ok else "not archived / not found")
        return 0 if ok else 1

    if a.cmd == "sql":
        q = a.query.strip()
        if not q.lower().startswith("select"):
            print("只允许 SELECT", file=sys.stderr)
            return 2
        cur = k.db.execute(q)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
        print(" | ".join(cols))
        print("-" * 60)
        for r in rows[:200]:
            print(" | ".join("" if v is None else str(v)[:60] for v in r))
        return 0

    return None
