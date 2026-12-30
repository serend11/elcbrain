"""外生 Modern Hopfield 情景索引账本（v4.2 §十 · 2026-12-18）。

严格对齐 `docs/v4_1_jepa.md` §十 与实验 C 实证结论（固定 16×16 矩阵容量仅 8 条，
1024-bit 外生 Modern Hopfield 混合线索容量达 1500–2000 条）：
  1. 选择性刻录：常规抵消拍（e_t_slot < θ 且 B4 平静且无槽边界切换）零写入；
     仅在惊奇骤升 / B4 张力波峰 / 槽边界切换时用 1024-bit BSC 捆绑刻录只读卡片；
  2. 触景模式补全：Modern Hopfield 能量竞争
       score_k = exp(β·sim_k) · salience_k · exp(-λ·Δt_k)
     支持 1-of-K 局部 BSC 线索 + 可选 128d 潜线索混合寻址；
  3. 两条反效果硬锁：
     · PTSD 反向门控：急性危机（tau_cost_dot 高或 tau_cost 极高）压制普通怀旧，
       仅放行高相关避险预警记忆；
     · 防再巩固污染：卡片冻结只读（frozen=True），永不覆写历史事实；新经历叠层追加；
  4. 入焦点与阻尼 B4 情绪回响：
     · 严格打钢印 `provenance="internal_sim"` + `flag="episodic"`（合规于
       `contracts.PROVENANCE_TIERS`，0% 污染 `self_exp`）；
     · ΔB4_echo = γ · (B4_snap - B4_now)，0 < γ ≤ 0.15。

零 PyTorch、零情绪词表、不复用旧词表分段器 `episode.py`。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

from . import contracts as _ct
from . import hdc as _hdc

KV_KEY = "v4.episodic_hopfield"
EPISODIC_PROVENANCE = "internal_sim"
EPISODIC_FLAG = "episodic"
MAX_CARDS = 2000
DEFAULT_BETA = 8.0
DEFAULT_DECAY = 0.002
DEFAULT_GAMMA_ECHO = 0.10
MAX_GAMMA_ECHO = 0.15


def make_bsc_key(tokens) -> int:
    """将若干无语义符号原子（槽 ID / 主体 ID / 事件标签）捆绑为 1024-bit BSC 键。"""
    atoms = [_hdc.bsc_atom(str(t)) for t in (tokens or ()) if str(t)]
    if not atoms:
        return 0
    return int(_hdc.bsc_bundle(atoms))


def _unit_vec(v) -> tuple[float, ...]:
    if v is None:
        return ()
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return ()
    n = float(np.linalg.norm(arr))
    if n <= 1e-8:
        return ()
    return tuple(round(float(x / n), 5) for x in arr)


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


@dataclass(frozen=True)
class EpisodeCard:
    """只读情景卡片（frozen=True：物理禁止召回时篡改历史事实）。"""
    ep_id: str
    key_bsc: int
    slots_u16: tuple[int, ...]
    b4_snap: tuple[float, float, float]
    salience: float
    t_tick: int
    key_cue: tuple[float, ...] = ()
    payload: dict = field(default_factory=dict)
    provenance: str = EPISODIC_PROVENANCE
    flag: str = EPISODIC_FLAG

    def __post_init__(self) -> None:
        if self.provenance != EPISODIC_PROVENANCE or self.provenance not in _ct.PROVENANCE_TIERS:
            raise ValueError(f"episodic card provenance must be {EPISODIC_PROVENANCE!r}")
        if self.flag != EPISODIC_FLAG:
            raise ValueError(f"episodic card flag must be {EPISODIC_FLAG!r}")


class EpisodicHopfield:
    """外生 Modern Hopfield 情景账本（纯 NumPy + stdlib）。"""

    def __init__(self, *, max_cards: int = MAX_CARDS,
                 beta: float = DEFAULT_BETA, decay: float = DEFAULT_DECAY):
        self.max_cards = max(8, int(max_cards))
        self.beta = float(beta)
        self.decay = max(0.0, float(decay))
        self._cards: list[EpisodeCard] = []
        self._last_slots: tuple[int, ...] = ()
        self._seq = 0

    def __len__(self) -> int:
        return len(self._cards)

    @property
    def cards(self) -> tuple[EpisodeCard, ...]:
        return tuple(self._cards)

    # ── 第 1 步：选择性刻录 ──────────────────────────────────────
    def record(
        self,
        *,
        bsc_tokens=(),
        key_bsc: int | None = None,
        key_cue=None,
        slots_u16=(),
        b4_snap=(0.0, 0.0, 0.0),
        salience: float = 0.5,
        t_tick: int = 0,
        payload: dict | None = None,
    ) -> EpisodeCard:
        """显式刻录一条不可变情景卡片（叠层追加，永不覆盖旧卡）。"""
        kb = int(key_bsc) if key_bsc is not None else make_bsc_key(bsc_tokens)
        if kb == 0 and slots_u16:
            kb = make_bsc_key([f"proto:{int(s)}" for s in slots_u16 if int(s) > 0])
        slots = tuple(int(s) & 0xFFFF for s in (slots_u16 or ()) if int(s) > 0)[:8]
        b4_t = tuple(_clamp(float(x), -1.0, 1.0)
                     for x in (tuple(b4_snap) + (0.0, 0.0, 0.0))[:3])
        sal = _clamp(float(salience), 0.05, 5.0)
        self._seq += 1
        h = hashlib.sha1(f"{self._seq}|{t_tick}|{kb & 0xFFFFFFFF}".encode("utf-8")).hexdigest()[:10]
        card = EpisodeCard(
            ep_id=f"ep:{h}",
            key_bsc=kb,
            slots_u16=slots,
            b4_snap=b4_t,
            salience=round(sal, 4),
            t_tick=int(t_tick),
            key_cue=_unit_vec(key_cue),
            payload=dict(payload) if isinstance(payload, dict) else {},
        )
        self._cards.append(card)
        self._last_slots = slots
        if len(self._cards) > self.max_cards:
            # 淘汰最旧且显著度最低的一条，保留人生里程碑/高痛感伤疤
            victim = min(range(len(self._cards)),
                         key=lambda i: (self._cards[i].salience, self._cards[i].t_tick))
            del self._cards[victim]
        return card

    def maybe_record(
        self,
        *,
        e_t_slot: float,
        theta_slot: float,
        b4_snap=(0.0, 0.0, 0.0),
        slots_u16=(),
        bsc_tokens=(),
        key_cue=None,
        t_tick: int = 0,
        payload: dict | None = None,
        b4_peak_thresh: float = 0.55,
    ) -> EpisodeCard | None:
        """事件边界门控刻录：常规抵消拍零写入；仅惊奇/B4波峰/槽切换落盘。"""
        slots = tuple(int(s) & 0xFFFF for s in (slots_u16 or ()) if int(s) > 0)[:8]
        b4_t = tuple(float(x) for x in (tuple(b4_snap) + (0.0, 0.0, 0.0))[:3])
        b4_peak = max(abs(b4_t[0]), abs(b4_t[1]), abs(b4_t[2]))
        surprise = float(e_t_slot) >= max(1e-6, float(theta_slot)) and float(e_t_slot) > 0.0
        slot_switch = False
        if self._last_slots and slots:
            s_prev, s_cur = set(self._last_slots), set(slots)
            jacc = len(s_prev & s_cur) / max(1, len(s_prev | s_cur))
            slot_switch = jacc < 0.5
        self._last_slots = slots
        if not (surprise or b4_peak >= float(b4_peak_thresh) or slot_switch):
            return None
        excess = max(0.0, float(e_t_slot) - float(theta_slot))
        sal = _clamp(0.25 + 1.2 * excess + 0.9 * b4_peak + (0.25 if slot_switch else 0.0),
                     0.1, 3.0)
        toks = list(bsc_tokens or ()) + [f"proto:{s}" for s in slots]
        return self.record(
            bsc_tokens=toks,
            key_cue=key_cue,
            slots_u16=slots,
            b4_snap=b4_t,
            salience=sal,
            t_tick=t_tick,
            payload=payload,
        )

    # ── 第 2 步：Modern Hopfield 触景模式补全 + PTSD 反向门控 ────
    def recall(
        self,
        *,
        cue_tokens=(),
        cue_bsc: int | None = None,
        cue_vec=None,
        now_tick: int = 0,
        b4_now=(0.0, 0.0, 0.0),
        tau_cost_dot: float = 0.0,
        top_k: int = 1,
        min_sim: float = 0.12,
        use_salience: bool = True,
    ) -> list[dict]:
        """Modern Hopfield 能量竞争召回（支持局部线索模式补全 + 危机反劫持门）。"""
        if not self._cards:
            return []
        q_bsc = int(cue_bsc) if cue_bsc is not None else make_bsc_key(cue_tokens)
        q_vec_t = _unit_vec(cue_vec)
        q_arr = np.asarray(q_vec_t, dtype=np.float32) if q_vec_t else None
        if q_bsc == 0 and q_arr is None:
            return []

        b4_cur = tuple(float(x) for x in (tuple(b4_now) + (0.0, 0.0, 0.0))[:3])
        # PTSD 反向门控：急性危机（tau_cost 飙升或高危）压制普通怀旧，仅放行高相关避险预警
        acute_crisis = (float(tau_cost_dot) >= 0.25) or (b4_cur[0] >= 0.80)

        sims = []
        raw_weights = []
        kept = []
        for c in self._cards:
            s_bsc = max(0.0, _hdc.bsc_sim(q_bsc, c.key_bsc)) if (q_bsc and c.key_bsc) else None
            s_vec = None
            if q_arr is not None and c.key_cue and len(c.key_cue) == q_arr.size:
                c_arr = np.asarray(c.key_cue, dtype=np.float32)
                s_vec = max(0.0, float(np.dot(q_arr, c_arr)))
            if s_bsc is not None and s_vec is not None:
                sim = 0.70 * s_bsc + 0.30 * s_vec
            elif s_bsc is not None:
                sim = s_bsc
            elif s_vec is not None:
                sim = s_vec
            else:
                continue
            if sim < float(min_sim):
                continue
            if acute_crisis:
                # 急性危机：只允许高相关（sim≥0.40）且当年也是高代价预警的记忆抢跑
                if sim < 0.40 or c.b4_snap[0] < 0.45:
                    continue
            dt = max(0, int(now_tick) - int(c.t_tick))
            decay_f = math.exp(-self.decay * dt)
            sal_f = float(c.salience) if use_salience else 1.0
            sims.append(sim)
            raw_weights.append(math.exp(self.beta * sim) * sal_f * decay_f)
            kept.append((c, sim, decay_f))

        if not kept:
            return []
        z_norm = sum(raw_weights) or 1.0
        scored = []
        for (c, sim, dec), w in zip(kept, raw_weights):
            prob = w / z_norm
            # 保留能量竞争分（排序用）与归一化注意权重
            scored.append({
                "card": c,
                "ep_id": c.ep_id,
                "sim": round(float(sim), 4),
                "prob": round(float(prob), 4),
                "score": round(float(sim * (c.salience if use_salience else 1.0) * dec), 4),
                "provenance": EPISODIC_PROVENANCE,
                "flag": EPISODIC_FLAG,
                "acute_filtered": acute_crisis,
            })
        scored.sort(key=lambda r: (-r["prob"], -r["score"], r["ep_id"]))
        return scored[:max(1, int(top_k))]

    # ── 第 3 步：入焦点 + 阻尼 B4 情绪回响 ──────────────────────
    @staticmethod
    def emotional_echo(
        card: EpisodeCard,
        b4_now=(0.0, 0.0, 0.0),
        *,
        gamma_echo: float = DEFAULT_GAMMA_ECHO,
    ) -> tuple[float, float, float]:
        """阻尼 B4 情绪回响：ΔB4_echo = γ · (B4_snap - B4_now)，0 < γ ≤ 0.15。"""
        g = _clamp(float(gamma_echo), 0.0, MAX_GAMMA_ECHO)
        cur = tuple(float(x) for x in (tuple(b4_now) + (0.0, 0.0, 0.0))[:3])
        return tuple(round(g * (float(s) - float(c)), 5)
                     for s, c in zip(card.b4_snap, cur))

    @classmethod
    def admit_and_echo(
        cls,
        canvas,
        match: dict,
        *,
        b4_now=(0.0, 0.0, 0.0),
        gamma_echo: float = DEFAULT_GAMMA_ECHO,
    ) -> dict:
        """将唤起卡片以 `provenance=internal_sim + flag=episodic` 送入常规焦点槽并算回响。"""
        card: EpisodeCard = match["card"]
        sal = _clamp(float(match.get("score") or 0.35), 0.05, 0.85)
        detail = {
            "provenance": EPISODIC_PROVENANCE,
            "flag": EPISODIC_FLAG,
            "ep_id": card.ep_id,
            "sim": float(match.get("sim") or 0.0),
            "slots_u16": list(card.slots_u16),
            "payload": dict(card.payload),
        }
        slot = canvas.admit("episodic", card.ep_id, sal, detail) if canvas is not None else None
        echo = cls.emotional_echo(card, b4_now=b4_now, gamma_echo=gamma_echo)
        return {
            "admitted": slot is not None,
            "slot_id": slot.slot_id if slot is not None else None,
            "ep_id": card.ep_id,
            "provenance": EPISODIC_PROVENANCE,
            "flag": EPISODIC_FLAG,
            "b4_echo": echo,
        }

    # ── 持久化（纯 dict / kv，独立于 BlackboxWriter）────────────
    def to_state(self) -> dict:
        return {
            "max_cards": self.max_cards,
            "beta": self.beta,
            "decay": self.decay,
            "seq": self._seq,
            "last_slots": list(self._last_slots),
            "cards": [
                {
                    "ep_id": c.ep_id,
                    "key_bsc": format(int(c.key_bsc), "0256x"),
                    "slots_u16": list(c.slots_u16),
                    "b4_snap": list(c.b4_snap),
                    "salience": c.salience,
                    "t_tick": c.t_tick,
                    "key_cue": list(c.key_cue),
                    "payload": dict(c.payload),
                }
                for c in self._cards
            ],
        }

    @classmethod
    def from_state(cls, state: dict | None) -> "EpisodicHopfield":
        st = state if isinstance(state, dict) else {}
        led = cls(
            max_cards=int(st.get("max_cards") or MAX_CARDS),
            beta=float(st.get("beta") or DEFAULT_BETA),
            decay=float(st.get("decay") or DEFAULT_DECAY),
        )
        led._seq = max(0, int(st.get("seq") or 0))
        led._last_slots = tuple(int(x) for x in (st.get("last_slots") or ()))
        for row in (st.get("cards") or ()):
            if not isinstance(row, dict) or not row.get("ep_id"):
                continue
            try:
                kb = int(str(row.get("key_bsc") or "0"), 16)
                b4s = tuple(float(x) for x in (list(row.get("b4_snap") or []) + [0.0, 0.0, 0.0])[:3])
                led._cards.append(EpisodeCard(
                    ep_id=str(row["ep_id"]),
                    key_bsc=kb,
                    slots_u16=tuple(int(x) for x in (row.get("slots_u16") or ())),
                    b4_snap=b4s,
                    salience=float(row.get("salience") or 0.5),
                    t_tick=int(row.get("t_tick") or 0),
                    key_cue=tuple(float(x) for x in (row.get("key_cue") or ())),
                    payload=dict(row.get("payload") or {}),
                ))
            except Exception:                              # noqa: BLE001
                continue
        return led


def load_ledger(k) -> EpisodicHopfield:
    led = getattr(k, "_v4_episodic", None)
    if isinstance(led, EpisodicHopfield):
        return led
    try:
        st = json.loads(k.kv_get(KV_KEY) or "null")
    except Exception:                                      # noqa: BLE001
        st = None
    led = EpisodicHopfield.from_state(st if isinstance(st, dict) else None)
    try:
        setattr(k, "_v4_episodic", led)
    except Exception:                                      # noqa: BLE001
        pass
    return led


def save_ledger(k, led: EpisodicHopfield) -> bool:
    try:
        k.kv_set(KV_KEY, json.dumps(led.to_state(), ensure_ascii=False))
        return True
    except Exception:                                      # noqa: BLE001
        return False


__all__ = [
    "KV_KEY", "EPISODIC_PROVENANCE", "EPISODIC_FLAG", "MAX_CARDS",
    "DEFAULT_BETA", "DEFAULT_DECAY", "DEFAULT_GAMMA_ECHO", "MAX_GAMMA_ECHO",
    "make_bsc_key", "EpisodeCard", "EpisodicHopfield", "load_ledger", "save_ledger",
]
