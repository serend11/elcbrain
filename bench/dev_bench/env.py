"""V5 · dev_bench 环境：无免费静止 + 延迟奖赏（延迟阶梯由 experiments 调度）。"""
from __future__ import annotations

import numpy as np


class DelayTrapEnv:
    """无免费静止 + 延迟奖赏的玩具环境（确定性；seed 只影响延迟抽样/变异器）。

    每拍固定熵税 `tax`（没有免费静止：`rest` 也扣能量，不回血）。
    动作：
      commit : 发起长周期工作：此后需连续 `delay` 拍 persist 才发奖（gain）
      persist: 维持承诺（付熵税）；承诺剩 0 拍 → success，+gain
      rest   : 放弃承诺（不回血，仍付熵税；能量耗尽即 crash = 发育陷阱里的「崩盘」）
    `energy0 = delay*tax + 0.5`：够 persist 到完成但不够无限躺平。
    """
    ACTIONS = ("commit", "persist", "rest")

    def __init__(self, delay: int = 10, *, seed: int = 0, tax: float = 0.04,
                 gain: float = 1.0, energy0: float | None = None, bias: float = 0.0):
        self.delay = max(1, int(delay))
        self.seed = int(seed)
        self.tax = float(tax)
        self.gain = float(gain)
        self.energy0 = float(energy0 if energy0 is not None else self.delay * self.tax + 0.5)
        self.bias = float(bias)           # 变异器：世界变异注入的漂移（本环境只记录）
        self.rng = np.random.default_rng(self.seed)
        self.reset()

    def reset(self) -> dict:
        self.energy = self.energy0
        self.left: int | None = None
        self.t = 0
        self.done = False
        return self.obs()

    def obs(self) -> dict:
        return {"energy": float(self.energy), "delay": self.delay,
                "left": (None if self.left is None else int(self.left)), "t": int(self.t)}

    def step(self, action: str) -> dict:
        if self.done:
            return {"obs": self.obs(), "reward": 0.0, "done": True,
                    "crash": False, "success": False}
        self.t += 1
        self.energy -= self.tax
        reward, success, crash = 0.0, False, False
        if action == "commit":
            if self.left is None:
                self.left = self.delay
        elif action == "persist":
            if self.left is not None:
                self.left -= 1
                if self.left <= 0:
                    success = True
                    reward = self.gain
                    self.left = None
        elif action == "rest":
            self.left = None
        else:
            raise ValueError(f"unknown action {action!r}")
        if self.energy <= 0.0:
            crash = True
            self.done = True
        if success:
            self.done = True
        return {"obs": self.obs(), "reward": float(reward), "done": bool(self.done),
                "crash": bool(crash), "success": bool(success)}
