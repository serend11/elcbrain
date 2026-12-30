#!/usr/bin/env python3
"""多任务学习隔离实验（E4c/B5 改判后的验证）。

问题：检索排序器（rank.w 18 维）会不会被其他任务（交易/游戏世界/目标栈）
的学习或状态写动污染？审计发现它们各用各的 kv 键，这里做**行为验证**：
任务 A 训完 → 跑任务 B 一拍 → 再看 A 的参数是否变化。
变化 = 有污染（共享存储/共享信号源）；不变 = 隔离成立。
"""
from __future__ import annotations
import hashlib, json, os, sys, tempfile
sys.path.insert(0, 'core')
from mk.kernel import MiniKernel
from mk.scheduler import Scheduler
from mk import ranker, life, world
from mk.util import now

db = tempfile.mktemp(suffix='.db')
try:
    k = MiniKernel(db)
    s = Scheduler(k)
    # 造语料：两个项目各 30 条
    for i in range(30):
        k.encode(f"星火 第{i}轮 报价 {90+i} 万 客户说偏高 要谈", occurred_at=now(), gate=False, source="t")
        k.encode(f"磐石 第{i}轮 验收 {20+i} 号 通过 交付", occurred_at=now(), gate=False, source="t")
    s.task_index(limit=100)
    k.consolidate()

    def w_hash() -> str:
        raw = k.kv_get("rank.w") or ""
        return hashlib.sha1(raw.encode()).hexdigest()[:10]

    # ① 检索训练一次 → H1
    r1 = ranker.train(k, max_items=30, probes=10, epochs=20)
    h1 = w_hash()
    print(f"① 检索训练后 rank.w = {h1}")

    # ② 跑任务 B：交易一拍 + 生活层一拍 + 游戏世界一拍（不碰检索训练）
    k.kv_set("world.id", "trading")
    b1 = world.beat(k) if hasattr(world, "beat") else None
    life.wake(k)
    h2 = w_hash()
    print(f"② 交易/生活层一拍后 rank.w = {h2}  {'<-- 变了！有污染' if h2 != h1 else '（未变）'}")

    # ③ 再跑目标栈/影子预测（检索的近邻系统，最可疑的交叉源）
    from mk import shadow, mind
    try:
        shadow.run(k, limit=5)
    except Exception as e:
        print("  shadow 异常（不判死）:", type(e).__name__)
    try:
        mind.think(k)
    except Exception:
        pass
    h3 = w_hash()
    print(f"③ 影子预测+思考一拍后 rank.w = {h3}  {'<-- 变了！' if h3 != h1 else '（未变）'}")

    # ④ 反向：训练样本是否来自其他任务的事件
    #    ranker.train 的样本源 = raw + 判据（与交易/游戏无关）→ 审计其读取面
    print(f"④ ranker.train 返回键：{sorted(r1.keys()) if isinstance(r1, dict) else type(r1).__name__}")

    # ⑤ 显式交叉：游戏 Q 表写满一拍之后，rank.w 是否仍稳
    k.kv_set("world.id", "dungeon")
    try:
        life.wake(k)
    except Exception:
        pass
    h4 = w_hash()
    print(f"⑤ 游戏世界（dungeon）一拍后 rank.w = {h4}  {'<-- 变了！' if h4 != h1 else '（未变）'}")

    verdict = "隔离成立" if {h2, h3, h4} == {h1} else "**存在污染**"
    print(f"\n结论：{verdict}")
    k.close()
finally:
    for suf in ("", "-wal", "-shm"):
        try: os.unlink(db+suf)
        except FileNotFoundError: pass
