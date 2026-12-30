#!/usr/bin/env python3
"""人生剧本（端到端验收）—— 一个内容到他脑海里经历了什么。

十个维度逐个过：记忆摄入/保持、情绪、自主性、好奇心、思维（议程）、
创意、自我概念、语言（含诚实门）、游戏世界模型技能学习、教训闭环。
每个环节独立 try，任何异常都进 issues（不吞）——发现即修。
修改前后对比的锚点：
  · FTS 停用词修复：同义改写查询应命中（修复前 hash 后端 0.080）
  · A4 遗忘曲线：7 天模拟后 access 分组的保持率应分化（修复前全表统一衰减无分化）
  · 教训闭环：影子预测落空应产生 lessons>0（修复前 rpe 只考核不回流）
用法：python3 bench/life_rehearsal.py [--n 1] [--out /tmp/rehearsal.json]
"""
from __future__ import annotations
import argparse, json, os, sys, tempfile
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))
from mk.kernel import MiniKernel            # noqa: E402
from mk.scheduler import Scheduler          # noqa: E402
from mk import embed as embed_mod           # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1, help="取第 n 个 MSC 对话当新资料")
    ap.add_argument("--out", default="/tmp/rehearsal.json")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    tbl = pq.read_table(ROOT / "data" / "e7" / "msc" / "test.parquet").to_pylist()
    # 取与评测（前 20 个 dialogue）不同的区间
    dids = sorted({int(r["dialoug_id"]) for r in tbl})
    did = dids[min(100 + a.n, len(dids) - 1)]
    rows = [r for r in tbl if int(r["dialoug_id"]) == did]
    rows.sort(key=lambda r: int(r["session_id"]))
    script = [(int(r["session_id"]), i, (t or "").strip())
              for r in rows for i, t in enumerate(r["dialogue"] or []) if (t or "").strip()]
    print(f"学习资料：MSC dialogue#{did}，{len(script)} 轮、"
          f"{len({s for s,_,_ in script})} 场会话（真实互联网用户日常对话）")

    R: dict = {"issues": [], "did": did}
    db = tempfile.mktemp(suffix=".db")
    try:
        k = MiniKernel(db)
        s = Scheduler(k)

        # ── 1 记忆摄入：gate 判定分布 ──
        gate = Counter()
        for sid, ti, text in script:
            try:
                res = k.encode(text, occurred_at=None, gate=True, source="msc")
                gate["written"] += 1
            except Exception as e:
                gate["error"] += 1
                R["issues"].append(f"encode 失败: {type(e).__name__}: {e}"[:100])
        s.task_index(limit=len(script) * 2)
        k.consolidate()
        R["ingest"] = {"turns": len(script), "raw_rows": k.db.execute(
            "SELECT COUNT(*) c FROM raw WHERE deleted_at IS NULL").fetchone()["c"]}
        print(f"① 摄入：{len(script)} 轮 → {R['ingest']['raw_rows']} 条记忆"
              f"（gate 去重后）")

        # ── 2 即时记忆：内容词查询 ──
        # 内容词从资料里提取（此前硬编码 jeep/gym 是 dialogue#0-20 的词，
        # 对 dialogue#101 是测试错误——关键词必须来自被学习的内容本身）
        from mk.util import tokenize as _tk
        wc: Counter = Counter()
        for sid, ti, text in script:
            for w in set(_tk(text)):
                if len(w) >= 4:
                    wc[w] += 1
        kws = [w for w, _ in wc.most_common(4)]
        R["kws"] = kws
        print(f"② 资料内容词：{kws}")
        hits = {}
        for kw in kws:
            # log=True：真实使用路径，命中被热身（access/stability 生效）——
            # 这是保持率分化（A4）的前提；log=False 是评测协议，不塑形。
            ids = [r["id"] for r in k.recall(f"what did I say about {kw}",
                                             k=5, log=True)]
            hits[kw] = sum(1 for r in k.db.execute(
                f"SELECT body FROM raw WHERE id IN ({','.join('?'*len(ids) or '?')})",
                ids or [""]) if kw.lower() in (r["body"] or "").lower())
        R["recall_immediate"] = hits
        print(f"② 即时记忆（4 个内容词，前5条中的命中数）：{hits}")

        # ── 3 情绪：表扬 → 情绪事件 ──
        try:
            from mk import affect
            before = k.mood() if hasattr(k, "mood") else {}
            rep = k.encode("主人说：这周你把账目整理得非常好，辛苦了。", gate=False,
                           source="user")
            from mk import sense
            if hasattr(sense, "appraise"):
                sense.appraise(k, rep, "这周你把账目整理得非常好，辛苦了。")
            after = k.mood() if hasattr(k, "mood") else {}
            R["emotion"] = {"before": before, "after": after}
            print(f"③ 情绪：表扬后 mood 变化 "
                  f"{json.dumps({'b': before, 'a': after}, ensure_ascii=False)[:160]}")
        except Exception as e:
            R["issues"].append(f"情绪环节: {type(e).__name__}: {e}"[:120])
            print("③ 情绪：接口异常（已记录）")

        # ── 4 自主性：无输入 5 拍 ──
        acts = Counter()
        for _ in range(5):
            try:
                t = __import__("mk.goal", fromlist=["tick"]).tick(k)
                acts[t.get("action") or ("empty" if t.get("stack_empty") else "?")] += 1
            except Exception as e:
                acts["error"] += 1
                R["issues"].append(f"goal.tick: {type(e).__name__}: {e}"[:100])
        R["autonomy"] = dict(acts)
        print(f"④ 自主性（无输入 5 拍动作分布）：{dict(acts)}")

        # ── 5 好奇心 ──
        try:
            from mk import drive as _drive
            R["curiosity"] = _drive.drive(k)
            print(f"⑤ 好奇心：drive={R['curiosity'].get('drive')} "
                  f"info_gap={R['curiosity'].get('info_gap')} "
                  f"focus={R['curiosity'].get('focus')}")
        except Exception as e:
            R["issues"].append(f"drive: {type(e).__name__}: {e}"[:100])

        # ── 6 思维（议程）──
        try:
            from mk import agenda
            top = agenda.top(k)   # 签名 def top(k) -> dict | None
            top = (top or {}).get("items") if isinstance(top, dict) else top
            R["agenda"] = [str(x.get("kind") if isinstance(x, dict) else x)
                           for x in (top[:3] if isinstance(top, list) else [])]
            print(f"⑥ 议程最想的三件事：{R['agenda']}")
        except Exception as e:
            R["issues"].append(f"agenda: {type(e).__name__}: {e}"[:100])

        # ── 7 创意 ──
        try:
            from mk import divergent
            R["creative_breadth"] = divergent.breadth(k)
            print(f"⑦ 创意广度（可组合的开放概念对）：{R['creative_breadth']}")
        except Exception as e:
            R["issues"].append(f"divergent: {type(e).__name__}: {e}"[:100])

        # ── 8 语言 + 诚实门 ──
        try:
            from mk import voice
            replies = {}
            for tag, q in (("记得的", "jeep 是什么情况？"),
                           ("没记过的", "我有没有讲过独角兽？"),
                           ("自我状态", "你今天感觉怎么样？")):
                r = voice.reply(k, q)
                # reply() 的契约键是 reply（docstring：返回 {reply, basis, kind, mood, n}）
                replies[tag] = {"reply": (r.get("reply") or "")[:60],
                                "kind": r.get("kind")}
            R["language"] = replies
            for tag, r in replies.items():
                print(f"⑧ 语言[{tag}] kind={r['kind']}：{r['reply']}")
        except Exception as e:
            R["issues"].append(f"voice: {type(e).__name__}: {e}"[:120])

        # ── 9 游戏世界：技能学习（前后对比）──
        try:
            from mk.worlds import dungeon
            from mk import life
            k.kv_set("world.id", "dungeon")
            before_state = dungeon._load(k)
            for _ in range(20):
                life.wake(k)
            after_state = dungeon._load(k)
            qs_before = k.db.execute(
                "SELECT COUNT(*) c FROM kv WHERE k LIKE '%dungeon%'").fetchone()["c"]
            R["game"] = {"turns": 20,
                         "gold_before": (before_state or {}).get("gold"),
                         "gold_after": (after_state or {}).get("gold"),
                         "kills_after": (after_state or {}).get("kills"),
                         "hp_after": (after_state or {}).get("hp"),
                         "q_rows": k.db.execute(
                             "SELECT COUNT(*) c FROM kv WHERE k='dungeon.q'"
                         ).fetchone()["c"]}
            print(f"⑨ 游戏（dungeon 20 拍）：gold {(before_state or {}).get('gold')}"
                  f" → {(after_state or {}).get('gold')}, kills="
                  f"{(after_state or {}).get('kills')}, hp="
                  f"{(after_state or {}).get('hp')}, Q表行={R['game']['q_rows']}")
        except Exception as e:
            R["issues"].append(f"游戏: {type(e).__name__}: {e}"[:120])

        # ── 10 教训闭环 ──
        try:
            from mk import shadow
            r = shadow.run(k, limit=10)
            R["shadow"] = {kk: r.get(kk) for kk in
                           ("registered", "lessons", "mean_rpe", "hit_rate")}
            print(f"⑩ 教训闭环：registered={R['shadow']['registered']} "
                  f"lessons={R['shadow']['lessons']} "
                  f"mean_rpe={R['shadow']['mean_rpe']}")
        except Exception as e:
            R["issues"].append(f"shadow: {type(e).__name__}: {e}"[:120])

        # ── 11 自我概念 ──
        try:
            from mk import self_model as sm
            snap = sm.snapshot(k)
            R["self_concept"] = {"persons": len(snap.get("persons") or []),
                                 "promises": len(snap.get("promises") or []),
                                 "traits": len(snap.get("traits") or []),
                                 "values": len(snap.get("values") or [])}
            print(f"⑪ 自我概念：persons={R['self_concept']['persons']} "
                  f"promises={R['self_concept']['promises']} "
                  f"traits={R['self_concept']['traits']}")
        except Exception as e:
            R["issues"].append(f"self_model: {type(e).__name__}: {e}"[:120])

        # ── 12 7 天模拟 + 保持率分化（A4 修改前后对比的核心）──
        try:
            # 把全部记忆回拨 7 天
            k.db.execute(
                "UPDATE raw SET captured_at=datetime(captured_at,'-7 days'),"
                "occurred_at=datetime(coalesce(occurred_at,captured_at),'-7 days')")
            k.db.execute(
                "UPDATE heat SET last_decay_at=datetime(last_decay_at,'-7 days') "
                "WHERE last_decay_at IS NOT NULL")
            k.consolidate()
            hits7 = {}
            for kw in kws:
                ids = [r["id"] for r in k.recall(f"what did I say about {kw}",
                                                 k=5, log=True)]
                hits7[kw] = sum(1 for r in k.db.execute(
                    f"SELECT body FROM raw WHERE id IN ({','.join('?'*len(ids) or '?')})",
                    ids or [""]) if kw.lower() in (r["body"] or "").lower())
            # 被读过（热身过）的记忆 stability 更长 → 7 天后仍可召回
            grp = k.db.execute(
                "SELECT CASE WHEN access_count>=1 THEN 'read' ELSE 'unread' END g, "
                "COUNT(*) c, AVG(stability) st FROM heat GROUP BY g").fetchall()
            R["retain_7d"] = {"immediate": hits, "after_7d": hits7,
                              "heat_groups": [dict(x) for x in grp]}
            print(f"⑫ 7 天后即时记忆：{hits7}（此前 {hits}）| heat 分组 "
                  f"{[dict(x) for x in grp]}")
        except Exception as e:
            R["issues"].append(f"保持率: {type(e).__name__}: {e}"[:120])

        k.close()
    finally:
        for suf in ("", "-wal", "-shm"):
            try:
                os.unlink(db + suf)
            except FileNotFoundError:
                pass

    print("\n════ 发现的问题 ════")
    for i, x in enumerate(R["issues"], 1):
        print(f"  {i}. {x}")
    if not R["issues"]:
        print("  （无）")
    Path(a.out).write_text(json.dumps(R, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
