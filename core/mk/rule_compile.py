"""规则文本 → 规则卡（2026-12-06）——“听规则”的机器对应物。

原则
----
- **不写死任何具体游戏**：只认“棋盘大小 / 落子 / 提子 / 自杀 / 停着 /
  打劫 / 计分 / 贴目”这些通用语义槽；围棋、黑白棋共用同一套抽取器。
- 抽不到就留默认并写进 `missing`，由 rule_engine.verify_card 和实际对局
  去修正——不猜、不假装知道。
- 纯函数：输入文本，输出卡；不读库、不联网（联网由 rule_learn 负责）。
"""
from __future__ import annotations

import re

from . import rule_card


def _clean(text: str) -> str:
    t = str(text or "")
    t = re.sub(r"<[^>]{1,80}>", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def _first(patterns, text: str):
    for pat in patterns:
        m = re.search(pat, text, flags=re.I)
        if m:
            return m
    return None


def _board_size(text: str) -> tuple[int, int] | None:
    """从“19路 / 19×19 / 纵横各19条 / 19x19 board”里取棋盘边长。"""
    patterns = [
        r"纵横各\s*(\d{1,2})\s*[条道线]",
        r"(\d{1,2})\s*[路道]\s*(?:棋盘|棋|盘)",
        r"(\d{1,2})\s*[×xX*]\s*(\d{1,2})\s*(?:的)?\s*(?:棋盘|board|grid)",
        r"(?:棋盘|board)[^0-9]{0,6}(\d{1,2})\s*[×xX*]\s*(\d{1,2})",
        r"\b(\d{1,2})\s*(?:by|×|x)\s*(\d{1,2})\b",
        r"(\d{1,2})\s*[×xX*]\s*(\d{1,2})",
        r"(\d{1,2})\s*[路道]\s*[棋盘]?",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.I)
        if not m:
            continue
        nums = [int(g) for g in m.groups() if g and str(g).isdigit()]
        if not nums:
            continue
        if len(nums) >= 2:
            return nums[0], nums[1]
        return nums[0], nums[0]
    return None


def compile_rules(name: str, text: str, *,
                  sources: list[str] | None = None,
                  queries: list[str] | None = None,
                  default_size: int = 9) -> dict:
    """把一段（或多段拼接的）规则文本编译成规则卡。"""
    t = _clean(text)
    card = rule_card.blank(name, rows=default_size, cols=default_size)
    found: set[str] = set()

    size = _board_size(t)
    if size:
        card["board"]["rows"], card["board"]["cols"] = size
        found.add("board_size")

    # 落子位置：交叉点 / 格子
    if re.search(r"交叉点|intersection", t, re.I):
        card["board"]["points"] = "intersection"
        found.add("points")
    elif re.search(r"格子|方格|cell", t, re.I):
        card["board"]["points"] = "cell"
        found.add("points")

    # 两人
    if re.search(r"双方|两人|两名|黑白|two players|black and white", t, re.I):
        card["players"] = 2
        found.add("players")

    # 放置类着法
    if re.search(r"落子|放置|下在|place|drop", t, re.I):
        card["move"]["type"] = "place"
        found.add("move")

    # 提子：无气 / 气尽 / 包围 / liberties / capture
    if re.search(r"无气|气尽|没有气|没气|提子|提取|提掉|吃掉|包围|liberties|captur", t, re.I):
        card["move"]["capture"] = "group_no_liberties"
        found.add("capture")
    elif re.search(r"不提子|不吃了|no capture", t, re.I):
        card["move"]["capture"] = "none"
        found.add("capture")

    # 自杀
    if re.search(r"(不能|禁止|不得|不允许)\s*自杀"
                 r"|no suicide"
                 r"|prohibit(?:ing|ion of)?\s+suicide"
                 r"|suicide\s+(?:is\s+)?(?:illegal|forbidden|not allowed|disallowed|prohibited)"
                 r"|(?:cannot|can not|may not|must not)\s+(?:play\s+)?suicide", t, re.I):
        card["move"]["suicide"] = False
        found.add("suicide")
    elif re.search(r"允许自杀|可以自杀"
                   r"|allow(?:s|ed)?\s+suicide"
                   r"|suicide\s+(?:is\s+)?(?:legal|allowed)", t, re.I):
        card["move"]["suicide"] = True
        found.add("suicide")

    # 停着 / 弃权
    if re.search(r"停着|虚着|弃权|停一手|pass", t, re.I):
        card["move"]["pass"] = True
        found.add("pass")

    # 打劫
    if re.search(r"打劫|劫争|劫|ko\b", t, re.I):
        card["move"]["ko"] = "simple"
        found.add("ko")

    # 终局
    if re.search(r"连续.{0,4}(停着|弃权|pass)|双方.{0,4}(停着|弃权)"
                 r"|two\s+(?:consecutive\s+)?passes|both\s+players\s+pass"
                 r"|consecutive\s+passes", t, re.I):
        card["terminal"]["two_passes"] = True
        found.add("terminal")

    # 计分
    if re.search(r"数子|计地|占地|围地|围住的?空点|地多者胜|area", t, re.I):
        card["score"]["type"] = "area"
        found.add("score")
    elif re.search(r"数目|目数|territory", t, re.I):
        card["score"]["type"] = "territory"
        found.add("score")
    elif re.search(r"提子多|吃子多|capture.{0,6}win", t, re.I):
        card["score"]["type"] = "capture"
        found.add("score")

    # 贴目
    m = re.search(r"(?:贴目|贴子|komi)\s*(?:为|是|:)?\s*([0-9]+(?:\.[0-9]+)?)",
                  t, re.I)
    if m:
        card["score"]["komi"] = float(m.group(1))
        found.add("komi")

    # 棋盘（满）终局是通用兜底
    card["terminal"]["board_full"] = True

    slots = ("board_size", "points", "players", "move", "capture",
             "suicide", "pass", "ko", "terminal", "score")
    card["confidence"] = round(len(found & set(slots)) / len(slots), 3)
    card["missing"] = [s for s in slots if s not in found]
    card["source"] = {
        "urls": [str(u) for u in (sources or []) if u][:8],
        "queries": [str(q) for q in (queries or []) if q][:8],
        "chars": len(t),
        "learned_at": "",
    }
    return rule_card.normalize(card)


def explain(card: dict) -> str:
    """把卡翻回一句人话（给聊天回复/审计看）。"""
    c = rule_card.normalize(card)
    b = c["board"]
    mv = c["move"]
    sc = c["score"]
    cap = {"group_no_liberties": "无气提子", "none": "不提子"}.get(
        mv["capture"], mv["capture"])
    scoring = {"area": "数子/围空", "territory": "数目", "capture": "提子数",
               "none": "不计分"}.get(sc["type"], sc["type"])
    return (f"{c['name']}：{b['rows']}×{b['cols']}，"
            f"{'交叉点' if b['points'] == 'intersection' else '格子'}落子，"
            f"{cap}，{'禁自杀' if not mv['suicide'] else '允许自杀'}，"
            f"{'可停着' if mv['pass'] else '不能停着'}，"
            f"{'打劫' if mv['ko'] != 'none' else '无劫'}，"
            f"{scoring}" + (f"，贴目 {sc['komi']}" if sc['komi'] else ""))
