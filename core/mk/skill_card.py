"""技能/配方卡（2026-12-06）—— 和规则卡同一种思路：知识是数据。

为什么需要
----------
规则卡解决“棋怎么下”；这张卡解决“东西怎么做/技能怎么做”。
从网上读到的配方（材料、数量、工作台、产出）存成 JSON，身体（MC 桥）
照着执行；不把任何具体配方写进代码。

卡长这样
--------
{
  "item": "wooden_pickaxe", "title": "Wooden Pickaxe",
  "output": {"item": "wooden_pickaxe", "count": 1},
  "ingredients": [{"name": "Any Planks", "count": 3,
                   "any_of": ["oak_planks", ...]},
                  {"name": "Stick", "count": 2}],
  "grid": {"A1": "Any Planks", ...},
  "station": "crafting_table" | "inventory",
  "steps": [{"act": "craft", "item": "wooden_pickaxe", "count": 1}],
  "source": {"page": "Wooden_Pickaxe", "url": "..."},
  "confidence": 0..1, "missing": []
}
"""
from __future__ import annotations

import json

from .util import now

CARDS_KEY = "skill.cards"          # {item_key: card}
ACTIVE_KEY = "skill.active"        # 最近学的技能（诊断/审计用）

# 百科里的“Any X”是标签，不是具体物品；身体侧按类别求和。
TAG_ANY = {
    "any planks": ["oak_planks", "spruce_planks", "birch_planks",
                   "jungle_planks", "acacia_planks", "dark_oak_planks"],
    "any log": ["oak_log", "spruce_log", "birch_log", "jungle_log",
                "acacia_log", "dark_oak_log"],
    "any wood": ["oak_wood", "spruce_wood", "birch_wood", "jungle_wood",
                 "acacia_wood", "dark_oak_wood"],
    "any wool": ["white_wool", "orange_wool", "magenta_wool", "light_blue_wool",
                 "yellow_wool", "lime_wool", "pink_wool", "gray_wool",
                 "light_gray_wool", "cyan_wool", "purple_wool", "blue_wool",
                 "brown_wool", "green_wool", "red_wool", "black_wool"],
    "any stone": ["stone", "cobblestone", "andesite", "diorite", "granite"],
    "any coal": ["coal", "charcoal"],
}


def normalize_name(name: str) -> str:
    s = str(name or "").strip().lower()
    s = s.replace("minecraft:", "").replace("'", "")
    return s


def item_key(name: str) -> str:
    return normalize_name(name).replace(" ", "_")


def tag_items(name: str) -> list[str]:
    n = normalize_name(name)
    # 百科的无序配方用 `Matching Log; Matching Stem; ...` 表示等价输入
    if n.startswith("matching "):
        rest = n[len("matching "):]
        if "planks" in rest:
            n = "any planks"
        elif "log" in rest or "stem" in rest:
            n = "any log"
        elif "wood" in rest or "hyphae" in rest:
            n = "any wood"
    if n in ("log", "stem", "stripped log", "stripped stem"):
        n = "any log"
    elif n in ("wood", "hyphae", "stripped wood", "stripped hyphae"):
        n = "any wood"
    elif n in ("planks", "wood planks"):
        n = "any planks"
    return list(TAG_ANY.get(n, []))


def blank(item: str = "", title: str = "") -> dict:
    return {
        "version": 1,
        "item": item_key(item),
        "title": str(title or item),
        "output": {"item": item_key(item), "count": 1},
        "ingredients": [],
        "grid": {},
        "station": "inventory",
        "steps": [],
        "source": {"page": "", "url": ""},
        "confidence": 0.0,
        "missing": [],
        "at": "",
    }


def normalize(card: dict) -> dict:
    out = blank(str(card.get("item") or card.get("title") or ""),
                str(card.get("title") or ""))
    out.update({k: v for k, v in (card or {}).items() if v is not None})
    out["item"] = item_key(out.get("item") or "")
    out["title"] = str(out.get("title") or out["item"])
    o = dict(out.get("output") or {})
    o["item"] = item_key(o.get("item") or out["item"])
    try:
        o["count"] = max(1, int(o.get("count") or 1))
    except (TypeError, ValueError):
        o["count"] = 1
    out["output"] = o
    ings = []
    for x in out.get("ingredients") or []:
        if not isinstance(x, dict):
            continue
        name = str(x.get("name") or "").strip()
        if not name:
            continue
        try:
            cnt = max(1, int(x.get("count") or 1))
        except (TypeError, ValueError):
            cnt = 1
        ings.append({"name": name, "count": cnt,
                     "any_of": tag_items(name) or (x.get("any_of") or [])})
    out["ingredients"] = ings
    out["grid"] = {str(k): str(v) for k, v in (out.get("grid") or {}).items()
                   if str(v).strip()}
    out["station"] = str(out.get("station") or "inventory")
    out["steps"] = [x for x in (out.get("steps") or []) if isinstance(x, dict)]
    src = dict(out.get("source") or {})
    out["source"] = src
    try:
        out["confidence"] = max(0.0, min(1.0, float(out.get("confidence") or 0)))
    except (TypeError, ValueError):
        out["confidence"] = 0.0
    out["missing"] = [str(x) for x in (out.get("missing") or []) if str(x)]
    return out


def validate(card: dict) -> list[str]:
    c = normalize(card)
    bad = []
    if not c["item"]:
        bad.append("缺物品名")
    if not c["ingredients"]:
        bad.append("缺材料")
    if "output" in c.get("missing", []):
        bad.append("缺产出")
    if c["station"] not in ("inventory", "crafting_table", "furnace"):
        bad.append(f"未知工作台 {c['station']}")
    return bad


def _cards(k) -> dict:
    try:
        d = json.loads(k.kv_get(CARDS_KEY) or "{}")
        return d if isinstance(d, dict) else {}
    except Exception:                                      # noqa: BLE001
        return {}


def save_card(k, card: dict) -> dict:
    c = normalize(card)
    if not c.get("at"):
        c["at"] = now()
    cards = _cards(k)
    cards[c["item"]] = c
    k.kv_set(CARDS_KEY, json.dumps(cards, ensure_ascii=False))
    k.kv_set(ACTIVE_KEY, c["item"])
    return c


def get_card(k, item: str) -> dict | None:
    c = _cards(k).get(item_key(item))
    return normalize(c) if isinstance(c, dict) else None


def all_cards(k) -> dict:
    return {name: normalize(c) for name, c in _cards(k).items()
            if isinstance(c, dict)}
