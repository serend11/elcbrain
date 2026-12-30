"""棋谜/益智世界公共契约默认基类（Phase F3' / 减脂瘦身，2026-12-12）。

为什么需要：
  24 个世界里约 14 个纯益智/博弈世界没有交易金库、没有复杂归因与多参数复盘，
  此前在每个文件末尾复制粘贴 15–20 个空壳桩函数（~500–1,600 行），反而复制出
  签名与返回类型漂移（例如 `trade_count` 返回 int 0 而契约要求 dict、`fund` 缺
  `ok=False`、`attribution` 签名不对齐）。

本模块提供严格对齐 `worlds/__init__.py` 契约的公共默认实现；世界模块只写自己
真正独特的物理规则、状态读写、affordances / apply / plan / render_svg，剩余
通用接口由 `install_puzzle_defaults(globals(), ...)` 一次性安装（已有自定义实现
的同名符号绝不覆盖）。
"""
from __future__ import annotations


def default_outcomes(k, limit: int = 20) -> list[dict]:
    return []


def default_event_text(op: str, d: dict) -> str:
    return str((d or {}).get("result") or op)


def default_events(k, since_id: int = 0, limit: int = 20) -> list[dict]:
    return []


def default_event_feel(k, jid: int) -> dict | None:
    return None


def default_event_params(d: dict) -> dict:
    return {}


def default_event_result(d: dict) -> str:
    return str((d or {}).get("result") or "")


def default_activity_events(k, limit: int = 10) -> list[dict]:
    return []


def default_attribution(k, min_events: int = 6, min_bucket: int = 2) -> dict:
    """对齐 worlds/__init__.py 契约：留痕不足时 say=None（不编）。"""
    return {"n": 0, "say": None, "factors": [], "basis": []}


def default_trade_count(k, days: int = 7) -> dict:
    """对齐 worlds/__init__.py 契约：返回 dict（无交易记录为空 dict）。"""
    return {}


def default_decision_params() -> dict:
    return {}


def default_param_units() -> dict:
    return {}


def default_param_format(name: str, v) -> str:
    return str(v)


def default_param_label(name: str) -> str:
    return str(name)


def default_action_values(k, state: str = "") -> dict:
    return {}


def default_param_values(k, state: str = "", name: str = "") -> dict:
    return {}


def default_param_values_all(k, name: str = "") -> dict:
    return {}


def default_origin_story(k) -> list[tuple[str, int]]:
    from .. import origin as _origin
    return _origin.seeds(k)


def install_puzzle_defaults(
    ns: dict,
    *,
    world_id: str,
    label_cn: str,
    review_note: str | None = None,
    fund_why: str | None = None,
) -> None:
    """向世界模块命名空间安装缺失的契约默认实现（不覆盖已有自定义函数）。"""
    _review_txt = review_note or f"{label_cn}复盘：见 stages.{world_id}"
    _fund_txt = fund_why or f"{label_cn}里没有转账"

    def _review(k) -> dict:
        return {"note": _review_txt}

    def _fund(k, amount: float, kind: str = "gift") -> dict:
        return {"ok": False, "why": _fund_txt, "amount": amount,
                "note": _fund_txt, "received": 0}

    def _label(activity: str) -> str:
        return label_cn

    defaults = {
        "outcomes": default_outcomes,
        "event_text": default_event_text,
        "events": default_events,
        "event_feel": default_event_feel,
        "event_params": default_event_params,
        "event_result": default_event_result,
        "activity_events": default_activity_events,
        "review": _review,
        "attribution": default_attribution,
        "trade_count": default_trade_count,
        "decision_params": default_decision_params,
        "param_units": default_param_units,
        "param_format": default_param_format,
        "param_label": default_param_label,
        "label": _label,
        "action_values": default_action_values,
        "param_values": default_param_values,
        "param_values_all": default_param_values_all,
        "fund": _fund,
        "origin_story": default_origin_story,
    }
    for name, fn in defaults.items():
        if name not in ns:
            ns[name] = fn
