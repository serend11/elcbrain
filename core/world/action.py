"""动作语义：把"动作字符串"翻译成环境无关的 (效果, 选择器, 参数)。

TRACE 的结论是：W 不认动作 id，只认 (effect, selector, arg)。
因此游戏/身体要接入预测器官，必须先把动作声明成语义——否则新动作永远零样本失败。

两层来源：
- 合成世界（core/world/games.py）：直接读 `Game.describe(act)`；
- 生产世界（core/mk/worlds/*）：用 `declare()` 注册前缀，`lookup()` 解析参数。
"""
from __future__ import annotations

from dataclasses import dataclass

from .schema import EFFECT_ID, SELECTOR_ID


@dataclass(frozen=True)
class ActionSem:
    """一个动作的声明式语义。name 只用于记录，不参与预测。"""

    name: str
    effect: str = "none"
    selector: str = "none"
    arg1: float = 0.0
    arg2: float = 0.0

    def ids(self) -> tuple[int, int]:
        return EFFECT_ID[self.effect], SELECTOR_ID[self.selector]

    def as_tuple(self) -> tuple[int, int, float, float]:
        e, s = self.ids()
        return e, s, self.arg1, self.arg2


# (world, 动作前缀) -> (effect, selector)
_DECL: dict[tuple[str, str], tuple[str, str]] = {}

_INV_EFFECT = {v: k for k, v in EFFECT_ID.items()}
_INV_SELECTOR = {v: k for k, v in SELECTOR_ID.items()}


def declare(world: str, prefix: str, effect: str, selector: str) -> None:
    """生产世界注册自己的动作语义（幂等）。"""
    if effect not in EFFECT_ID:
        raise ValueError(f"未知效果 {effect}")
    if selector not in SELECTOR_ID:
        raise ValueError(f"未知选择器 {selector}")
    _DECL[(world, prefix)] = (effect, selector)


def declared(world: str, prefix: str) -> bool:
    return (world, prefix) in _DECL


def _nums(parts: list[str]) -> list[float]:
    out = []
    for p in parts:
        try:
            out.append(float(p))
        except (TypeError, ValueError):
            continue
    return out


def lookup(world: str, aid: str) -> ActionSem:
    """按 `前缀:参数:参数` 解析；未注册的前缀返回 none/none，不猜。"""
    parts = str(aid).split(":")
    base = parts[0]
    effect, selector = _DECL.get((world, base), ("none", "none"))
    nums = _nums(parts[1:])
    return ActionSem(name=str(aid), effect=effect, selector=selector,
                     arg1=nums[0] if nums else 0.0,
                     arg2=nums[1] if len(nums) > 1 else 0.0)


def from_game(game, act) -> ActionSem:
    """合成世界：直接读环境自己声明的 describe()。"""
    e, s = game.describe(act)
    return ActionSem(name=f"{getattr(game, 'name', 'game')}:{act}",
                     effect=_INV_EFFECT[e], selector=_INV_SELECTOR[s])
