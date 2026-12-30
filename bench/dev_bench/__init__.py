"""V5 · 发育摇篮基准（dev_bench）：无免费静止 + 延迟阶梯 + 世界变异器（确定性玩具环境）。

非生产运行时；只给契约实验 1/3 与 ④ 实验 2/5 提供可复现的探针环境与基线。
"""
from .env import DelayTrapEnv          # noqa: F401
from .experiments import (             # noqa: F401
    exp1_darknet_cancel, exp2_hijack, exp3_delay_trap, exp5_wall_awakening,
)

__all__ = ["DelayTrapEnv", "exp1_darknet_cancel", "exp2_hijack",
           "exp3_delay_trap", "exp5_wall_awakening"]
