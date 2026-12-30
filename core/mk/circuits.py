"""回路清单（2026-11-30，C6）—— 声明「哪些分支并行、哪些阶段串行」。

这张表是**审计用**的，不是执行引擎：执行仍由各器官/世界完成。
  · parallel：同一阶段内相互独立的分支（只读或各写副本）；
  · join：并行汇合方式（rrf / argmax / concat / all）；
  · serial：有依赖/共享写入的阶段；
  · owner：谁负责执行；
  · writes：这条回路允许写的共享存储（单写者审计用）；
  · probes：分支是否还活着的静态探针 (module, attr) / ("kernel", attr)。

死分支判定分两类：
  · 静态：声明的 probe 找不到可调用对象 → dead_branches；
  · 运行期：retrieval 的 routes 统计累计为 0 → dead_branches（有检索之后才判）。
"""
from __future__ import annotations

CIRCUITS = {
    "memory_retrieval": {
        "parallel": ["fts", "vec", "near", "graph", "digest"],
        # 只有 fts 是无条件路；vec/near/graph/digest 受后端/查询/数据条件
        # 影响，未调用不等于死分支（trace 里仍可看到调用次数）。
        "required": ["fts"],
        "join": "rrf",
        "serial": ["rerank", "mmr"],
        "owner": "retrieval",
        "writes": [],
        "budget_ms": 30,
        "probes": {},
    },
    "action_select": {
        "parallel": ["plan", "bandit", "skill"],
        "join": "argmax",
        "serial": ["execute", "outcome", "credit"],
        "owner": "mind_loop",
        "writes": ["journal", "kv"],
        "budget_ms": 50,
        "probes": {
            "plan": ("mind_loop", "decide"),
            "bandit": ("mind_loop", "decide"),
            "skill": ("skill", "propose"),
            "arbitrate": ("action_circuit", "arbitrate"),
        },
    },
    "affect": {
        "parallel": ["body", "affect", "modulators"],
        "join": "somatic",
        "serial": ["interoception"],
        "owner": "interoception",
        "writes": [],
        "budget_ms": 10,
        "probes": {
            "body": ("body", "state"),
            "affect": ("kernel", "mood"),
            "modulators": ("kernel", "mod_state"),
        },
    },
    "workspace": {
        "parallel": ["error", "body", "goal", "game", "activity", "sleep"],
        "join": "top_k",
        "serial": ["broadcast"],
        "owner": "workspace",
        "writes": ["kv"],
        "budget_ms": 20,
        "probes": {"tick": ("workspace", "tick")},
    },
    "sleep": {
        "parallel": ["consolidate", "replay", "renorm",
                     "slow_cortex", "recombine", "abstraction"],
        "join": "phase",
        "serial": ["sws", "rem"],
        "owner": "sleep",
        "writes": ["raw", "idx_edge", "idx_term_weight"],
        "budget_ms": 500,
        "probes": {
            "consolidate": ("kernel", "consolidate"),
            "replay": ("kernel", "replay"),
            "renorm": ("kernel", "renorm"),
            "slow_cortex": ("slow_cortex", "distill"),
            "recombine": ("recombine", "generate"),
            "abstraction": ("abstraction", "abstract"),
        },
    },
    "game_outcome": {
        "parallel": ["adaptive", "stages", "skill", "strategy", "autonomy"],
        "join": "all",
        "serial": ["settle", "encode_episode"],
        "owner": "game_loop",
        "writes": ["raw", "journal", "kv"],
        "budget_ms": 80,
        "probes": {
            "adaptive": ("adaptive", "report"),
            "stages": ("stages", "report"),
            "skill": ("skill", "on_result"),
            "strategy": ("strategy", "on_result"),
            "autonomy": ("autonomy", "on_event"),
        },
    },
}

# 事件目录：不在目录里的事件 = 孤儿事件（brain.status 会报）。
EVENTS = {
    "beat.end": {"circuit": None, "desc": "常驻一拍结束"},
    "game.result": {"circuit": "game_outcome", "desc": "一局游戏结束（胜/负/步数/轨迹）"},
    "state.changed": {"circuit": "affect", "desc": "工作空间状态变化（摘要）"},
    "sleep.phase": {"circuit": "sleep", "desc": "睡眠相位切换"},
    "memory.recalled": {"circuit": "memory_retrieval", "desc": "一次检索的回路 trace"},
}


def circuit(name: str) -> dict | None:
    return CIRCUITS.get(str(name))


def names() -> list[str]:
    return sorted(CIRCUITS)


def branches(name: str) -> list[str]:
    c = CIRCUITS.get(str(name)) or {}
    return list(c.get("parallel") or [])
