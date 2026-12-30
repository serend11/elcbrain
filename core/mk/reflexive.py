"""V4 · ④ 自指评估环（运行时；空器官：只给通路与生长法则，零预埋止损线/反思开关）。

依据：`docs/方案-硅基原生心智架构-v4-架构契约-2026-12-15.md` §7 V4、`v4_1_jepa.md` §五.5。

四条物理通路（第 0 天全部开放，不设「反思开关」）：
  1. **B5 无特权回流**：读写同一个 B5 环（同一 12 B 定长事件，不搞特权通道）；
  2. **5–200 拍跨时间资格迹**：`attribution(lag)`（衰减 = `DECAY`；lag 在 [5,200] 外权重 0）；
  3. **实际轨迹 vs 反事实潜能**：`settle(scope, actual, potential)` 记 `gap = potential - actual`
     的 EMA（反事实潜能由 ① 的 rollout/反事实分支给出）；
  4. **自我判断反噬通道**：势力差（EMA>0）**反复**出现在同一作用域 → 刻 scar；
     有 scar 的作用域才能被拦截 / 不再嘴硬（`should_insist=False`）——
     **是否拦截只看 scar 有无与潜能差方向，不设任何数值止损线**。

零预埋：不写固定止损阈值、不写「反思周期」定时器；scar 与干预全部来自经历。
"""
from __future__ import annotations

from collections import deque

from . import underwater as _uw

MIN_LAG = 5
MAX_LAG = 200
DECAY = 0.98
RHO_DECAY = 0.97
RECOVER_RUN = 3


class B5Ring:
    """B5 自指轨迹环（4096 拍定长；元素是 `encode_b5` 的 12 B 字节）。"""

    def __init__(self, capacity: int = _uw.B5_RING_CAPACITY):
        self.cap = max(1, int(capacity))
        self._buf: deque = deque(maxlen=self.cap)
        self.total = 0

    def push(self, dt: int = 0, op: int = 0, flags: int = 0, focus_hash: int = 0,
             e_int: int = 0, cost: int = 0, tau_dom: int = _uw.TAU_DOM_NONE) -> bytes:
        b = _uw.encode_b5(int(dt) & 0xFFFF, op=op, flags=flags,
                          focus_hash=int(focus_hash) & 0xFFFFFFFF,
                          e_int=int(e_int), cost=cost, tau_dom=tau_dom)
        self._buf.append(b)
        self.total += 1
        return b

    def tail(self, n: int) -> list:
        if n <= 0:
            return []
        return [_uw.decode_b5(b) for b in list(self._buf)[-int(n):]]

    def __len__(self) -> int:
        return len(self._buf)


def _ring_of(k) -> B5Ring:
    ring = getattr(k, "_v4_b5_ring", None)
    if ring is None:
        ring = B5Ring()
        setattr(k, "_v4_b5_ring", ring)
    return ring


class Reflexive:
    """④ 自指评估环（挂在 k 上共享一个 B5 环；也可独立用于实验）。"""

    MIN_LAG = MIN_LAG
    MAX_LAG = MAX_LAG
    DECAY = DECAY
    RHO_DECAY = RHO_DECAY
    RECOVER_RUN = RECOVER_RUN

    def __init__(self, k=None, *, ring: B5Ring | None = None):
        self.k = k
        self.ring = ring if ring is not None else (_ring_of(k) if k is not None else B5Ring())
        self.scopes: dict[str, dict] = {}
        self.family_scar: dict[str, float | int] = {}
        self.events: list[dict] = []

    # ── 1. B5 无特权回流 ─────────────────────────────────────────
    def record(self, tick: int, *, focus_hash: int = 0, e_int: int = 0,
               cost: int = 0, op: int = 0, flags: int = 0,
               tau_dom: int = _uw.TAU_DOM_NONE) -> bytes:
        return self.ring.push(tick, op=op, flags=flags, focus_hash=focus_hash,
                              e_int=e_int, cost=cost, tau_dom=tau_dom)

    def tail(self, n: int) -> list:
        return self.ring.tail(n)

    # ── 2. 跨时间资格迹 ──────────────────────────────────────────
    def attribution(self, lag: int) -> float:
        """5–200 拍跨时间资格迹权重（窗口外 0）。"""
        if lag < self.MIN_LAG or lag > self.MAX_LAG:
            return 0.0
        return float(self.DECAY ** (lag - self.MIN_LAG))

    # ── 3/4. 反事实潜能对比 → scar → 反噬 ─────────────────────────
    def _scope(self, scope: str) -> dict:
        s = self.scopes.get(scope)
        if s is None:
            s = {"n": 0, "ema_gap": 0.0, "run": 0, "scar": False,
                 "llr": 0.0, "good_run": 0, "family": ""}
            self.scopes[scope] = s
        return s

    def settle(self, scope: str, actual: float, potential: float, *,
               family: str = "", tick: int = 0) -> dict:
        """一拍的「实际结果 vs 反事实潜能」：势力差 EMA 反复为正 → 刻 scar；连续好转 → 可逆愈合。"""
        gap = float(potential) - float(actual)
        if gap != gap or gap in (float("inf"), float("-inf")):
            gap = 0.0
        s = self._scope(str(scope))
        s["n"] += 1
        s["ema_gap"] = 0.5 * float(s["ema_gap"]) + 0.5 * gap
        s["llr"] = float(s.get("llr", 0.0)) + gap
        if family:
            s["family"] = str(family)
        fam = str(family or s.get("family") or scope)
        shortfall = bool(s["ema_gap"] > 0.0)      # 反事实潜能稳定高于实际（无阈值常数）
        s["run"] = int(s["run"]) + 1 if shortfall else 0
        good_outcome = bool(gap <= 0.0)
        s["good_run"] = int(s.get("good_run", 0)) + 1 if good_outcome else 0
        grew = False
        healed = False
        if shortfall and s["run"] >= 2 and not s["scar"]:
            s["scar"] = True
            nv = float(self.family_scar.get(fam, 0.0)) + 1.0
            self.family_scar[fam] = int(nv) if nv.is_integer() else nv
            grew = True
            self._ev(tick, "scar", str(scope),
                     {"family": fam, "ema_gap": round(s["ema_gap"], 4)})
        elif s["scar"] and s["good_run"] >= self.RECOVER_RUN:
            s["scar"] = False
            s["run"] = 0
            s["good_run"] = 0
            s["ema_gap"] = min(0.0, float(s["ema_gap"]))
            s["llr"] = min(0.0, float(s["llr"]))
            healed = True
            if fam in self.family_scar:
                rem = max(0.0, float(self.family_scar[fam]) - 1.0)
                if rem < 0.05:
                    del self.family_scar[fam]
                else:
                    self.family_scar[fam] = int(rem) if rem.is_integer() else round(rem, 4)
            self._ev(tick, "heal", str(scope),
                     {"family": fam, "good_run": int(s["good_run"]),
                      "ema_gap": round(s["ema_gap"], 4)})
        return {"scope": str(scope), "ema_gap": round(float(s["ema_gap"]), 4),
                "shortfall": shortfall, "run": int(s["run"]),
                "scar": bool(s["scar"]), "new_scar": grew,
                "llr": round(float(s["llr"]), 4),
                "good_run": int(s["good_run"]), "healed": healed}

    def decay_step(self, rho: float = RHO_DECAY) -> None:
        """指数衰减累积负证据与家族疤痕权重（防长期永久麻痹）。"""
        r = max(0.0, min(1.0, float(rho)))
        for s in self.scopes.values():
            s["ema_gap"] = float(s.get("ema_gap", 0.0)) * r
            s["llr"] = float(s.get("llr", 0.0)) * r
            if (s.get("scar")
                    and abs(float(s["ema_gap"])) < 0.05
                    and float(s["llr"]) < 0.05):
                s["scar"] = False
                s["run"] = 0
                s["good_run"] = 0
        stale = []
        for fam, val in list(self.family_scar.items()):
            nv = float(val) * r
            if nv < 0.05:
                stale.append(fam)
            else:
                self.family_scar[fam] = nv
        for fam in stale:
            del self.family_scar[fam]

    def should_insist(self, scope: str, *, family: str = "") -> bool:
        """④ 反噬：同一作用域（或家族）已刻 scar → 不再嘴硬（建议换策略/停）。"""
        s = self.scopes.get(str(scope))
        if s is not None and s.get("scar"):
            return False
        if family and float(self.family_scar.get(str(family), 0.0)) >= 0.05:
            return False
        return True

    def intercept(self, scope: str, *, actual: float, counterfactual: float,
                  family: str = "", tick: int = 0) -> bool:
        """帕累托拦截通道：反事实潜能更高 **且** 该作用域已刻 scar 才拦截。"""
        s = self.scopes.get(str(scope))
        scarred = (bool(s and s.get("scar"))
                   or bool(family and float(self.family_scar.get(str(family), 0.0)) >= 0.05))
        if scarred and float(counterfactual) > float(actual):
            self._ev(tick, "override", str(scope),
                     {"actual": float(actual), "counterfactual": float(counterfactual)})
            return True
        return False

    def verify_focus(self, expected_hash: int, observed_hash: int, *,
                     tick: int = 0, e_int: int = 0) -> dict:
        """B5 自指对账：焦点槽内容与 ④ 自己轨迹里的预期不符 → 建议 VERIFY/PROBE。"""
        mismatch = int(expected_hash) != int(observed_hash)
        if mismatch:
            self._ev(tick, "hijack", "focus",
                     {"expected": int(expected_hash) & 0xFFFFFFFF,
                      "observed": int(observed_hash) & 0xFFFFFFFF,
                      "e_int": int(e_int)})
        return {"mismatch": mismatch, "action": "verify" if mismatch else None,
                "probe": bool(mismatch)}

    # ── 轨迹落账 ─────────────────────────────────────────────────
    def _ev(self, tick: int, kind: str, target: str, payload: dict) -> None:
        ev = {"tick": int(tick), "kind": str(kind), "target": str(target),
              "payload": payload}
        self.events.append(ev)
        if len(self.events) > 200:
            self.events = self.events[-200:]
        if self.k is not None:
            try:
                self.k.db.execute(
                    "INSERT INTO v4_reflexive(tick,kind,target,payload,at) "
                    "VALUES(?,?,?,?,datetime('now'))",
                    (int(tick), str(kind), str(target), repr(payload)))
                self.k.db.commit()
            except Exception:                              # noqa: BLE001
                pass

    # ── 状态 ────────────────────────────────────────────────────
    def to_state(self) -> dict:
        return {"scopes": {k: dict(v) for k, v in self.scopes.items()},
                "family_scar": dict(self.family_scar),
                "events": list(self.events[-50:])}

    def from_state(self, state: dict | None) -> "Reflexive":
        st = state if isinstance(state, dict) else {}
        self.scopes = {str(k): dict(v) for k, v in (st.get("scopes") or {}).items()
                       if isinstance(v, dict)}
        fam_out: dict[str, float | int] = {}
        for k, v in (st.get("family_scar") or {}).items():
            try:
                fv = float(v)
                fam_out[str(k)] = int(fv) if fv.is_integer() else fv
            except (TypeError, ValueError):
                continue
        self.family_scar = fam_out
        ev = st.get("events")
        if isinstance(ev, list):
            self.events = [dict(e) for e in ev if isinstance(e, dict)][-200:]
        return self


def note_decide(k, world: str, step, out: dict) -> None:
    """决策环轻钩子：把本拍焦点哈希与姿态写入 B5（只记录，不改决策）。"""
    try:
        ref = of(k)
        fh = 0
        try:
            import hashlib as _hl
            focus = str((out or {}).get("workspace_focus") or "")
            if focus:
                fh = int.from_bytes(_hl.blake2b(focus.encode("utf-8"), digest_size=4).digest(), "little")
        except Exception:                                  # noqa: BLE001
            fh = 0
        e_int = 1 if (out or {}).get("organ_readouts", {}).get("s", 0) == 0 else 0
        ref.record(int(step or 0), focus_hash=fh, e_int=e_int)
    except Exception:                                      # noqa: BLE001
        pass


# ── 主链接入（2026-12-17）：挂 k + kv 续接 + 「预测 vs 实际」结算 ────────────
RX_KV = "v4.reflexive"


def pack_state(state: dict) -> str:
    """纯文本状态（白名单模块禁 json）：S/F 行（兼容旧 6 列格式）。"""
    lines = []
    for sc, s in (state.get("scopes") or {}).items():
        lines.append("S\t%s\t%d\t%r\t%d\t%d\t%r\t%d\t%s" % (
            sc, int(s.get("n") or 0), float(s.get("ema_gap") or 0.0),
            int(s.get("run") or 0), 1 if s.get("scar") else 0,
            float(s.get("llr") or 0.0), int(s.get("good_run") or 0),
            str(s.get("family") or "")))
    for fam, c in (state.get("family_scar") or {}).items():
        lines.append("F\t%s\t%r" % (fam, float(c or 0.0)))
    return "\n".join(lines)


def unpack_state(text: str) -> dict:
    scopes, fam = {}, {}
    for line in str(text or "").split("\n"):
        parts = line.split("\t")
        if len(parts) >= 6 and parts[0] == "S":
            try:
                scopes[parts[1]] = {
                    "n": int(parts[2]), "ema_gap": float(parts[3]),
                    "run": int(parts[4]), "scar": bool(int(parts[5])),
                    "llr": float(parts[6]) if len(parts) >= 7 else 0.0,
                    "good_run": int(parts[7]) if len(parts) >= 8 else 0,
                    "family": parts[8] if len(parts) >= 9 else "",
                }
            except (TypeError, ValueError):
                continue
        elif len(parts) == 3 and parts[0] == "F":
            try:
                fv = float(parts[2])
                fam[parts[1]] = int(fv) if fv.is_integer() else fv
            except (TypeError, ValueError):
                continue
    return {"scopes": scopes, "family_scar": fam, "events": []}


def of(k) -> "Reflexive | None":
    """取挂在 k 上的 ④（首次从 kv 恢复 scar 状态；跨进程续接）。"""
    if k is None:
        return None
    ref = getattr(k, "_v4_reflexive", None)
    if ref is None:
        ref = Reflexive(k if hasattr(k, "db") else None)
        if hasattr(k, "db"):
            try:
                raw = k.kv_get(RX_KV)
                if raw:
                    ref.from_state(unpack_state(raw))
            except Exception:                              # noqa: BLE001
                pass
        setattr(k, "_v4_reflexive", ref)
    return ref


def save_state(k, ref=None) -> None:
    ref = ref if ref is not None else getattr(k, "_v4_reflexive", None)
    if ref is None:
        return
    try:
        k.kv_set(RX_KV, pack_state(ref.to_state()))
    except Exception:                                      # noqa: BLE001
        pass


def settle_decide(k, world: str, step, out: dict) -> None:
    """上一拍选中动作的「反事实潜能 vs 真实新结算」→ settle。

    优先使用 `out["cf_potential"]`（真替代动作反事实潜能），缺失时退回
    `out["predicted"]`；并记录 `cf_source`（"alt_action" vs "predicted_fallback"）。
    只在有**新结算**（act_stats 的 ok/n 位变）时结算——不重复记账、不造假。
    """
    try:
        if k is None or not isinstance(out, dict):
            return
        from . import mind_loop as _ml
        ref = of(k)
        st_all = _ml.act_stats(k, str(world))
        pick = getattr(k, "_v4_prev_pick", None)
        if isinstance(pick, dict) and pick.get("world") == str(world) and pick.get("aid"):
            cur = st_all.get(pick["aid"]) or {"ok": 0, "n": 0}
            ok, n = int(cur.get("ok", 0)), int(cur.get("n", 0))
            n0, ok0 = int(pick.get("n", 0)), int(pick.get("ok", 0))
            if n > n0 and ok >= ok0:
                actual = float(ok - ok0) / float(n - n0)
                scope = f"{world}:{pick['aid']}"
                pot = float(pick.get("potential", pick.get("predicted", 0.5)))
                ref.settle(scope, actual, pot, family=scope, tick=int(step or 0))
        aid = out.get("act")
        pred = out.get("predicted")
        cf_pot = out.get("cf_potential")
        if cf_pot is not None:
            _pot = float(cf_pot)
            _cf_src = "alt_action"
        elif pred is not None:
            _pot = float(pred)
            _cf_src = "predicted_fallback"
        else:
            _pot = None
            _cf_src = "none"
        if aid and _pot is not None:
            out["cf_source"] = _cf_src
            cur = st_all.get(str(aid)) or {"ok": 0, "n": 0}
            k._v4_prev_pick = {
                "aid": str(aid),
                "predicted": float(pred if pred is not None else _pot),
                "potential": float(_pot),
                "cf_source": _cf_src,
                "ok": int(cur.get("ok", 0)),
                "n": int(cur.get("n", 0)),
                "world": str(world), "step": int(step or 0),
            }
        if int(step or 0) % 32 == 0:
            save_state(k, ref)
    except Exception:                                      # noqa: BLE001
        pass


__all__ = ["B5Ring", "Reflexive", "note_decide", "MIN_LAG", "MAX_LAG",
           "DECAY", "RHO_DECAY", "RECOVER_RUN", "of", "save_state",
           "pack_state", "unpack_state", "settle_decide", "RX_KV"]
