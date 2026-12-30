"""13 个新世界的动作语义声明（effect × selector）——类比迁移的地基。

W/S 只认 (effect, selector, arg)，不认动作 id（TRACE §2）。这些世界此前的动作
一律落到 (none, none)，等于把"这动作会怎么改变世界"这条关系结构丢了；
补上声明后，新世界的动作与旧世界共享同一套语义，迁移才有依据。
纯声明、幂等、不改变任何世界的行为。
"""
from __future__ import annotations

try:
    from world.action import declare          # core/ 在 sys.path 上（正常运行）
except ImportError:                           # 测试里以 core.* 导入
    from core.world.action import declare     # type: ignore

# 移动类：改变 agent 位置（方向选择）
declare("minesweeper", "ms_move", "translate", "dir")
declare("sokoban", "sk_move", "translate", "dir")
declare("xiangqi_end", "mv", "translate", "coord")
declare("hanoi", "mv", "translate", "coord")

# 放置/填空类：把某个值放进某个位置（单元选择）
declare("sudoku4", "fill", "place", "cell")
declare("game24", "expr", "place", "cell")
declare("cyoa", "choice", "place", "cell")
declare("timeline", "pick", "place", "cell")

# 选择/翻转类：对某个单元做二值改变
declare("seq_spot", "sq_spot", "toggle", "cell")
declare("prisoner", "move", "toggle", "attr_any")

# 归类类：按属性把对象放进桶
declare("concept_sort", "cs_bucket", "place", "attr_any")

# 询问类：不改变世界，只取信息
declare("twentyq", "q", "none", "attr_any")

# 竞价类：出价（数值选择）与弃权
declare("auction", "bid", "place", "coord")
declare("auction", "pass", "none", "none")
