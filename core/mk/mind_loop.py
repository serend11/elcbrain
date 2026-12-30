"""通用认知循环（mind loop）—— 与游戏无关的那一层。

为什么存在（2026-11-29，文明6思想实验的结论）：
    用户问"为什么他不能像人一样通用探索"。答案：感知/动作/决策全写死了
    MC 语义（findBlocks/setControlState/血低撤退），换游戏就又瞎又瘫又失忆。
    人不是这样——感觉皮层与运动皮层是**通用的**（任何感官输入都变成同一种
    神经模式，任何动作都是同一种放电输出），特定身体/环境由外周适配。换
    游戏、换工具，通用认知层不变，学的只是"这具身体的原语→结果"映射。

三层边界（承接 DNA 纪律，01fa668）：
    小脑 = 身体适配层的运动协调（pathfinder 等，每身体一个，合法）
    本能 = 身体上报的"坏事件"护栏（语义由身体定义，认知层只响应信号）
    大脑 = 本文件——图鉴/新异/成功率/攻略召回/探索率，零游戏语义

协议（每个身体适配器必须提供两个翻译，认知层不认识任何具体游戏）：
    观测 observation = {"world": 名字, "kinds": [观测类型串], "t": ISO 时间}
        —— 认知层不知道"dirt"，只知道"类型串见过没有"（图鉴按 (world,类型) 记）
    原语 affordance = {"id": 身体自定义 id, "kind": 类别, "gain": 感知增益,
                       "why": 一句话} —— 认知层不知道"dig"，只知道"动作 i 的历史"

通用循环 decide()（每拍，纯函数；身体侧负责执行与结果回流）：
    1. 图鉴/新异：观测类型 vs 见过的 → 好奇水位
    2. 成绩单：动作成功率（bandit：新动作乐观 0.6，成败驱动倾向）
    3. 攻略召回加成：动作 → 检索词（由身体给出映射）→ 命中攻略 +0.25
    4. 打分选优 + 探索率（30% 换次优）+ 连续同动作 ≥4 强制换（无聊多样）
    5. 护栏信号优先级最高（身体说"现在危险"，认知层直接选身体的退路）

迁移计划（下一轮，不在本会话动 MC 闭环）：
    minecraft.py 收缩为**适配器**（桥↔协议翻译 + MC 语义标注），
    决策全部改调本文件的 decide()——行为逐位不变，测试护航。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import secrets
import time as _time

from .util import _dt, now


def _load(k, key: str, default) -> dict:
    try:
        return json.loads(k.kv_get(key) or "") or default
    except Exception:
        return dict(default)


# ── 图鉴与新异 ──────────────────────────────────────────────
def seen_types(k, world: str) -> set:
    return set((k.kv_get(f"mind.seen.{world}") or "").split(",")) - {""}


def update_novelty(k, world: str, kinds: list[str]) -> list[str]:
    """返回这拍出现的新类型（并累积图鉴）。好奇心的数据源。"""
    seen = seen_types(k, world)
    fresh = [t for t in kinds if t and t not in seen]
    if fresh:
        k.kv_set(f"mind.seen.{world}", ",".join(sorted(seen | set(fresh))))
    return fresh


# ── 探索随机源 ────────────────────────────────────────────
# 生产默认用 OS 噪声（secrets）：同一个人同一局面不会逐位重复——这是
# "自由选择"，也是人脑的真实（神经噪声）；实验/审计用 `mind.explore=seeded`
# 把种子固定到 (world, episode|step)，让整条决策链可逐位复查。
EXPLORE_SWITCH = "mind.explore"
SEEDED_MODES = ("seeded", "seed", "deterministic")


def explore_rng(k, world: str, state_sig: str | None = None,
                rng_key: str | None = None):
    """返回 None（生产噪声）或独立 Random（实验种子）。

    种子只从输入派生，且用独立 Random 实例——**不消耗全局 random**，
    世界播种（game_loop._seed_tick）与决策探索分账，互不扰动。
    """
    mode = str(k.kv_get(EXPLORE_SWITCH) or "noise").strip().lower()
    if mode not in SEEDED_MODES:
        return None
    key = f"{world}|{rng_key or state_sig or ''}"
    seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)
    return random.Random(seed)


# ── 成绩单（bandit）────────────────────────────────────────
def act_stats(k, world: str) -> dict:
    return _load(k, f"mind.stats.{world}", {})


def feature_key(world: str, aff: dict) -> str:
    """动作的"特征族"键：同族动作共享经验，避免按不透明 action id 过拟合。

    只用身体给的字段（kind / id 前缀 / gain 分桶），不含具体坐标；
    因此"place:3:4"与"place:7:7"会共享"落子"这一族的成功率。
    """
    aid = str((aff or {}).get("id") or "")
    family = aid.split(":", 1)[0]
    kind = str((aff or {}).get("kind") or "")
    try:
        gain = float((aff or {}).get("gain", 0.5) or 0.5)
    except (TypeError, ValueError):
        gain = 0.5
    bucket = round(gain * 4) / 4.0
    return f"{world}|{kind}|{family}|{bucket:g}"


def feature_stats(k, world: str) -> dict:
    return _load(k, f"mind.fstats.{world}", {})


def record_result(k, world: str, act_id: str, ok: bool,
                  fkey: str | None = None,
                  sem_key: str | None = None) -> None:
    """记一次动作结果：世界层账本 + **语义层账本**（跨场景可迁移的那本）。

    sem_key（`semantic.key_of` 给出的 `effect|selector`）：同一个语义在别的
    场景也成立，所以另记一本世界无关的账；它只作为**先验**参与打分
    （见 `semantic.fuse`），本世界的真实成败仍只写世界层账本。
    """
    st = act_stats(k, world)
    a = st.setdefault(act_id, {"ok": 0, "n": 0})
    a["n"] += 1
    if ok:
        a["ok"] += 1
    k.kv_set(f"mind.stats.{world}", json.dumps(st, ensure_ascii=False))
    if fkey:
        fs = feature_stats(k, world)
        f = fs.setdefault(fkey, {"ok": 0, "n": 0})
        f["n"] += 1
        if ok:
            f["ok"] += 1
        k.kv_set(f"mind.fstats.{world}", json.dumps(fs, ensure_ascii=False))
    if sem_key:
        # 语义层只在**有后果证据**时才记（世界给了 signal/delta/终局）；
        # `ok`（动作执行成功）几乎恒真，拿它当跨场景经验会让所有候选同偏移。
        # 语义层由调用方（game_loop）在拿到 result 之后写，见 semantic.useful。
        pass


def sem_key_of(k, world: str, aid: str, sem_for=None) -> str | None:
    """动作 id → 世界无关的语义键（`effect|selector`）；没声明语义返回 None。

    语义由**身体**声明（`world.semantics(aid)`），认知层不认具体游戏。
    """
    fn = sem_for if callable(sem_for) else None
    if fn is None:
        try:
            from .worlds import REGISTRY
            from . import world as _w
            mod = (_w.load(world) if world in REGISTRY else None)
            fn = getattr(mod, "semantics", None) if mod is not None else None
        except Exception:                                   # noqa: BLE001
            fn = None
    if not callable(fn):
        return None
    try:
        from . import semantic as _sem
        return _sem.key_of(fn(aid))
    except Exception:                                       # noqa: BLE001
        return None


# ── 攻略召回加成 ───────────────────────────────────────────
def tutorial_boost(k, world: str, act_id: str, query: str | None) -> float:
    """动作在攻略里说过 → +0.25。攻略是记忆（他读过的），不是代码里的倾向。"""
    if not query:
        return 0.0
    try:
        r = k.recall(query, k=1, log=False)
        if r and "攻略" in (r[0].get("body") or "")[:20]:
            return 0.25   # 各游戏攻略开头不同（MC 是"方块世界攻略·…"），用包含式
        return 0.0
    except Exception:
        return 0.0


# ── 通用决策 ───────────────────────────────────────────────
EXPLORE_RATE = 12      # 好奇/无聊：12% 概率换次优动作（30% 在导航场景造成绕路震荡，2026-11-30 实测调优）
REPEAT_LIMIT = 4       # 连续同动作 ≥4 拍强制换

# ── 刀6b：EFE 四量接进 bandit（β=0 逐位同旧行为）─────────────
EFE_BETA_DEFAULT = 0.0
EFE_LAMBDA = 0.5
EFE_MU = 0.2           # 必须非 0：efe.py 默认 LAMBDA_LAT=0 会关掉时间成本

# ── 刀A：transition 符号键相似度价值 ─────────────────────────────
# 2026-12-05 转正：预注册 A/B（2000 拍 × 3 臂，seed 20261205）四条判据全过
#   C1 留出 corr 0.7450 > 0.15；C2 MSE 比 0.4296 ≤ 0.8；
#   C3 回报/拍 on 0.0111 ≥ off −0.000875（胜局 8 vs 0）；
#   C4 stuck on 0.0 ≤ off 0.0（歇息率 0.046，与 off 的 0.036 同量级）。
# 5 种子复验 C1/C2/C3 5/5 稳；C4 4/5（seed 20261208 stuck 0.006 vs 0.001，
# 见 tests/bench_trans_sim_seeds.py）。kv 显式写 "0" 仍逐位回到旧行为。
TRANS_SIM_DEFAULT = 1.0
TRANS_VALUE_MID = 0.5     # 中性价值：加进打分时不产生偏移
# 无读数候选的探索激励（R-MAX 式乐观初值，Brafman & Tennenholtz 2002）。
# 量级取 0.05：未探索 = 0.55，压得过"已探索但无收益/收益微小"的读数
# （实测 away ≈0.42–0.48、歇息在 no-op 修好后 ≈0.41），压不过真正有收益的
# 动作（靠近目标 ≈0.60–0.66）。太大（0.1）会让大脑在冻结账本上大量选
# 没有读数的动作 → 冻结臂 MSE 比 0.9211 > 0.8；0.05 实测 0.7779。
# 见 trans_adjust 的说明。
TRANS_EXPLORE_BONUS = 0.05


def efe_adjust(score: float, aff: dict, beta: float,
               *, lp_factor: float = 1.0) -> float:
    """bandit 分数按 EFE 四量调整（可选接入学习进步率 lp_factor）；beta=0 原样返回（守卫）。"""
    if not beta:
        return score
    try:
        from . import efe as _efe
        return round(score * (1.0 + float(beta) * _efe.score(
            aff, lam=EFE_LAMBDA, mu=EFE_MU, lp_factor=lp_factor)), 3)
    except Exception:
        return score


def trans_adjust(score: float, aid: str, tval: dict, w: float,
                 *, unexplored=None, bonus: float = 0.0) -> float:
    """transition 相似度价值项；w=0 或该动作无读数 → 原样返回（守卫）。

    中性价值 0.5 加 0 —— 账本空/无相似键时这一项不改变任何分数。

    unexplored/bonus（2026-12-05）：**没有读数不等于"中性"**。账本里查不到
    的 (s,a) 是"还不知道"，不是"价值 0.5"；若把它当中性，任何只有微小正
    读数的动作（如"原地不动"）都会压过所有还没试过的动作 —— 实测歇息率
    3.6%→32.9%、stuck 0→0.137（判据 C4 FAIL）。按 R-MAX 的乐观初值给
    `bonus`（未探索 > 中性 > 已探索且无收益），bonus=0（默认）时逐位同旧行为。
    """
    if not w:
        return score
    if aid in tval:
        return round(score + float(w) * (float(tval[aid]) - TRANS_VALUE_MID), 3)
    if bonus and unexplored and aid in unexplored:
        return round(score + float(w) * float(bonus), 3)
    return score


# ── W/S/O 三头接入决策（2026-12-06）──────────────────────────
# 三个器官各提供一个**与动作无关的中性锚**上的偏移量。三头常驻、没有开关：
#   S  → 「我有多大把握选它」（verb_p）与「它会不会改变局面」（effect）
#   W  → 「它预计带来多少奖励」（reward）
#   O  → 「落子模型有多看好它」（棋盘落点先验；非棋盘世界没有输入，自然不参与）
ORGAN_VALUE_MID = 0.5          # S 的中性锚
ORGAN_W_MID = 0.0              # W 的中性锚（奖励本来以 0 为中）
ORGAN_O_MID = 0.0              # O 的读数是非负先验，0 = 没有偏好
# 权重是模块常量，**不是开关**：读数缺失 → 该项自动不参与（中性）；
# 模型文件缺失 → 读数全空 → 决策退回原打分。不要把它们接回 kv。
# S/W 自 P1⑤（2026-12-10）起**只出价、不修饰**：同一器官若既乘加权项又出价，
# 就是同一判断表达两次（双计）。ORGAN_S_W 保留给 organ_adjust 的纯函数契约
# 与测试使用，生产调用点传 0。
ORGAN_S_W = 0.20
ORGAN_W_W = 0.10
ORGAN_O_W = 0.00               # V3：旧 trace_o_play 降影子对照（只落账，不进打分）
# S 的置信口径（2026-12-17，空器官宪章）：**无硬阈值门**。S_CONF_MIN 已删——
# 「没把握」不再等于「闭嘴」，而是 conf 连续收缩出价/偏移：conf=0 → 中性 0.5
# （不出挑），conf=1 → 原读数（概率原样暴露，怎么用留给仲裁与可靠度账本）。
S_CONF_FLOOR = 0.0              # 仅保留退化判据：全部候选 conf=0 → 无信息不发价


def s_proposal(s_val: dict) -> tuple[str, float, str] | None:
    """S 的独立出价：挑「最想选」的候选，返回 (动作, 预计成功率, 理由)。

    分数与 W 同尺度（0..1，预计成功率）：base = effect（v4 s_gauge 无 verb_p 头，
    不伪造；旧读数有 verb_p 时取 (verb_p+effect)/2）；score = base · conf
    （读数 × 自评可信度，连续无阈值）。全部候选 conf=0 → None（退化情形）。
    """
    ok = {aid: r for aid, r in (s_val or {}).items()
          if isinstance(r, dict) and ("effect" in r or "verb_p" in r)}
    if not ok:
        return None

    def _base(r: dict) -> float:
        ef = float(r.get("effect", ORGAN_VALUE_MID))
        vp = r.get("verb_p")
        return (0.5 * (float(vp) + ef)) if vp is not None else ef

    def _score(r: dict) -> float:
        # 读数 × 自评可信度（连续、无阈值）：conf 低 → 出价自然小，抢不过别人
        c = max(0.0, min(1.0, float(r.get("conf") or 0.0)))
        return _base(r) * c

    if max(float(r.get("conf") or 0.0) for r in ok.values()) <= 1e-6:
        return None
    try:
        aid, r = max(ok.items(), key=lambda kv: (_score(kv[1]), str(kv[0])))
        score = round(max(0.0, min(1.0, _score(r))), 3)
        conf = float(r.get("conf") or 0.0)
        base = _base(r)
    except (TypeError, ValueError):
        return None
    return str(aid), score, f"s:base={base:.3f} conf={conf:.3f}"


def organ_adjust(score: float, aid: str, sval: dict, wval: dict, oval: dict,
                 ws: float, ww: float, wo: float) -> float:
    """W/S/O 三头的价值项；该动作无读数 → 原样返回（守卫）。

    每一项都是「读数 − 中性锚」再乘权重，与 trans_adjust 同构。读数缺失的
    器官不参与（不是当 0 处理）——否则「器官不可用」会被误读成「器官反对」。
    权重由调用方传常量（ORGAN_*_W），不是开关；这里保留参数只为让它保持纯函数。

    S 用 `verb_p`（「我会选它的概率」）而非 `conf`：`conf` 头只吃
    `trunk([z, persp, avail])`，**不吃动作 a**（self_model.py:66），所以同一
    局面下所有候选的 conf 恒等 → 对排序零贡献。`verb_p` 是 masked softmax
    后该动作 verb 的概率，才随动作变（v287 探针实测：move 0.158 / pick 0）。

    `conf`（自评「读数靠不靠谱」）现在连续收缩本项偏移：conf=0 → 0 偏移、
    conf=1 → 满偏移；不再有硬门限（S_CONF_MIN 已删，空器官宪章）。
    """
    if not (ws or ww or wo):
        return score
    out = float(score)
    if ws and aid in sval:
        r = sval[aid]
        # 无硬门：conf 连续收缩（v4 无 verb_p → vp 缺省不计该项，不伪造）
        _conf = max(0.0, min(1.0, float(r.get("conf") or 0.0)))
        _vp = r.get("verb_p")
        _adj = ((float(_vp) - ORGAN_VALUE_MID) if _vp is not None else 0.0) \
            + (float(r.get("effect", ORGAN_VALUE_MID)) - ORGAN_VALUE_MID)
        out += float(ws) * _conf * _adj
    if ww and aid in wval:
        out += float(ww) * (float(wval[aid]) - ORGAN_W_MID)
    if wo and aid in oval:
        out += float(wo) * (float(oval[aid]) - ORGAN_O_MID)
    return round(out, 3)


_V4_BOARD_KV = "v4.viewboard"
_V4_BOARD_SAVE_EVERY = 32


def _v4_board(k):
    """四 ONNX 在岗时的活体视图板（Delta 记忆 / S_hat / 因果 rt；kv 续接）。

    换 epoch（换 bundle）即换新板：旧状态不续。bundle 不在岗 → None（调用方不读 S/O）。
    """
    try:
        from . import trace_runtime as _tr, wso_views as _wv
        rt = _tr.FourOnnxRuntime()
        ok, _why, info = rt.validation()
        if not ok:
            return None
        epoch = str(info.get("epoch_id") or "")
        board = getattr(k, "_v4_board", None)
        if board is not None and getattr(board, "epoch_id", "") == epoch:
            return board
        st = None
        try:
            raw = k.kv_get(_V4_BOARD_KV)
            st = json.loads(raw) if raw else None
        except Exception:                                  # noqa: BLE001
            st = None
        if isinstance(st, dict) and str(st.get("epoch_id") or "") == epoch:
            board = _wv.ViewBoard.from_state(st, rt)
        else:
            board = _wv.ViewBoard(rt)
        board.epoch_id = epoch
        setattr(k, "_v4_board", board)
        return board
    except Exception:                                      # noqa: BLE001
        return None


def _v4_board_save(k, board) -> None:
    try:
        k.kv_set(_V4_BOARD_KV, json.dumps(board.to_state()))
    except Exception:                                      # noqa: BLE001
        pass


def _real_energy_fatigue(k, gain=None) -> tuple[float, float]:
    """从真实 body.state(k) 与 BrainGain 读入能量与疲劳（消灭硬编码 energy=0.5）。"""
    fat = 0.0
    energy = 0.82                   # 刚睡醒基线 1 - body.S_MIN(0.18)
    try:
        from . import body as _body
        bs = _body.state(k) or {}
        if "fatigue" in bs:
            fat = max(0.0, min(1.0, float(bs["fatigue"])))
            alert = max(0.0, min(1.0, float(bs.get("alertness", 1.0 - fat))))
            energy = max(0.05, min(1.0, 0.5 * (1.0 - fat) + 0.5 * alert))
    except Exception:                                      # noqa: BLE001
        pass
    if gain is not None and hasattr(gain, "plan_fatigue"):
        try:
            gfat = max(0.0, min(1.0, float(gain.plan_fatigue())))
            fat = max(fat, gfat)
            energy = min(energy, max(0.05, 1.0 - gfat))
        except Exception:                                  # noqa: BLE001
            pass
    return round(energy, 4), round(fat, 4)


def _v4_slot_book(k):
    """获取或从 v4_prototype 加载槽桥原型码本（缓存于 k._v4_slot_book）。"""
    book = getattr(k, "_v4_slot_book", None)
    if book is not None:
        return book
    from . import slot_bridge as _sb
    book = _sb.load_book(k)
    try:
        setattr(k, "_v4_slot_book", book)
    except Exception:                                      # noqa: BLE001
        pass
    return book


def _per_world_map(k, attr: str) -> dict:
    """Per-world dict container stored on `k` to prevent cross-world state leakage."""
    m = getattr(k, attr, None)
    if not isinstance(m, dict):
        m = {}
        try:
            setattr(k, attr, m)
        except Exception:                                  # noqa: BLE001
            pass
    return m


def _v4_gate_after_observe(k, world, board, views, prev_pred_z, enc,
                           prev_sigma=None, prev_S=None) -> dict | None:
    """V2b' 抵消门 + V5 真实有限性 B4 场 + 三内核碰撞（PINNED/槽桥/外生情景）+ 异步绑定。"""
    try:
        import numpy as np
        from . import kernel_homeo as _kh, kernel_pred as _kp
        w = views.get("W") or {}
        z = np.asarray(w.get("z"), dtype=np.float32).reshape(-1)
        sigma = np.asarray(w.get("sigma_hat"), dtype=np.float32).reshape(-1)
        if z.size == 0:
            return None
        info: dict = {}
        theta_hat = float(getattr(board, "theta_cancel", 0.35) or 0.35)
        e_t_slot = float(w.get("e_t_slot") or 0.0)
        theta_slot = float(w.get("theta_slot") or 0.35)
        # (a) 真实有限性 B4 场：真实 body 能量/疲劳 + 真实算力耗时压力 + 候选延迟
        b4 = None
        T = (0.0, 0.0, 0.0)
        tau_cost_dot = 0.0
        try:
            _rt = views.get("rt")
            _gain_k = views.get("gain")
            _energy, _fat = _real_energy_fatigue(k, _gain_k)
            _cost = 0.0
            try:
                _affs = views.get("affordances") or []
                if _affs:
                    _lats = [float(a.get("latency", 0.0) or 0.0) for a in _affs]
                    _cost = sum(_lats) / len(_lats)
            except Exception:                              # noqa: BLE001
                _cost = 0.0
            # 叠入真实单拍计算耗散（对标轨道 B 25ms 预算红线）
            _dt_ms = float(getattr(k, "_v4_last_cost_ms", 0.0) or 0.0)
            if _dt_ms > 0.0:
                _cost = min(1.0, max(_cost, _dt_ms / 25.0))
            T = _kh.compute_T(
                energy=_energy, fatigue=_fat, cost=_cost,
                sigma=float(_rt[0]) if _rt is not None and len(_rt) else 0.0,
                reversible=0.5, warmth=_homeo_warm(k))
            _tc_map = _per_world_map(k, "_v4_prev_tau_cost")
            _wkey = str(world)
            prev_tc = _tc_map.get(_wkey)
            if prev_tc is not None:
                tau_cost_dot = float(T[0]) - float(prev_tc)
            _tc_map[_wkey] = float(T[0])
            b4 = _kh.write_b4(k, T, energy=_energy, theta_cancel=theta_hat)
            info["energy"] = _energy
            info["fatigue"] = _fat
        except Exception:                                  # noqa: BLE001
            b4 = None
        # (b) 预测抵消门：Δz 残差 + ΔS 槽突变 + v4.2 §十二 #4 盲区警报 → Ring 0 PINNED
        e_t_val = 0.0
        th_val = theta_hat
        if prev_pred_z is not None and prev_pred_z.shape == z.shape:
            try:
                old = k.kv_get("v4.command.open") or ""
                if old:
                    try:
                        _kp.settle_action(k, str(old), None)
                    except Exception:                  # noqa: BLE001
                        pass
                    k.kv_set("v4.command.open", "")
                sc = sigma
                if prev_sigma is not None:
                    sc = np.asarray(prev_sigma, dtype=np.float32).reshape(-1)
                    if sc.shape != sigma.shape:
                        sc = sigma
                _pulses = ()
                try:
                    _S_cur = w.get("S")
                    if _S_cur is not None and prev_S is not None:
                        _pulses = _kp.top_slot_pulses(_S_cur, prev_S, max_pulses=4)
                except Exception:                      # noqa: BLE001
                    _pulses = ()
                gate = _kp.cancel_gate(
                    z, prev_pred_z, sc, b4=b4,
                    theta_cancel=(None if b4 is not None else theta_hat),
                    pulses=_pulses)
                e_t_val = float(gate["e_t"])
                th_val = float(gate["theta"])
                info.update({"e_t": round(e_t_val, 4),
                             "theta": round(th_val, 4),
                             "cancelled": bool(gate["cancelled"])})
            except Exception:                              # noqa: BLE001
                pass
        pain = max(0.0, float(T[0]), float(T[1]))
        blind = bool(prev_pred_z is not None
                     and _kp.blindspot_alert(e_t_val, th_val, pain))
        slot_surp = bool(getattr(board, "tick", 0) >= 16
                         and e_t_slot >= max(1e-6, theta_slot)
                         and e_t_slot > 0.0)
        info.update({"e_t_slot": round(e_t_slot, 4),
                     "theta_slot": round(theta_slot, 4),
                     "slot_surprise": slot_surp,
                     "blindspot": blind})
        if blind or slot_surp:
            try:
                from . import workspace as _ws_pin
                _cv = _ws_pin.canvas_of(k)
                _plab = "blindspot" if blind else "slot_surprise"
                _pdet = {"world": str(world), "e_t": round(e_t_val, 4),
                         "e_t_slot": round(e_t_slot, 4), "pain": round(pain, 4)}
                try:
                    _cv.pin("kernel_pred", _plab,
                            max(0.8, min(1.0, max(e_t_slot, pain))), _pdet)
                    info["pinned"] = _plab
                except Exception:                          # Ring 0 已有未消解 PINNED
                    _cv.admit("kernel_pred", _plab,
                              max(0.7, min(0.95, max(e_t_slot, pain))), _pdet)
                _ws_pin.save_canvas(k, _cv)
            except Exception:                              # noqa: BLE001
                pass
        # (c) 16 槽 S_t → 槽桥 PrototypeBook（B2 离散码 + 双峰招魂软分裂）
        proto_ids: list[int] = []
        try:
            S_cur = w.get("S")
            if S_cur is not None:
                S_arr = np.asarray(S_cur, dtype=np.float32).reshape(-1, 64)
                from . import slot_bridge as _sb
                book = _v4_slot_book(k)
                dom_idx = int(np.argmax(np.linalg.norm(S_arr, axis=1)))
                dom_vec = S_arr[dom_idx]
                if not book.active_ids("ent"):
                    book.add(dom_vec, kind="ent")
                    _sb.save_book(k, book)
                b2 = _sb.b2_frame(S_arr, book=book, kind="ent")
                proto_ids = [int(x) for x in b2["proto_ids"] if int(x) > 0]
                info["b2_proto_ids"] = proto_ids
                if proto_ids:
                    top_pid = proto_ids[0]
                    buf = getattr(k, "_v4_slot_buf", None)
                    if not isinstance(buf, dict):
                        buf = {}
                        setattr(k, "_v4_slot_buf", buf)
                    arrs = buf.setdefault(top_pid, [])
                    arrs.append(dom_vec.copy())
                    if len(arrs) > 24:
                        del arrs[:-24]
                    if (len(arrs) >= 2 * _sb.BIMODAL_MIN_CLUSTER
                            and (slot_surp or blind or len(arrs) >= 12)):
                        sp = book.split_if_bimodal(
                            top_pid, np.stack(arrs, axis=0),
                            scope_scar="blindspot" if blind else "slot_surprise")
                        if sp is not None:
                            buf.pop(top_pid, None)
                            _sb.save_book(k, book)
                            info["slot_split"] = {"parent": top_pid, "children": list(sp)}
        except Exception:                                  # noqa: BLE001
            pass
        # (d) 外生 Modern Hopfield 情景账本：选择性刻录 + 触景模式补全入焦点 + 阻尼 B4 回响
        try:
            from . import episodic_hopfield as _eh, workspace as _ws_ep
            led = _eh.load_ledger(k)
            cur_tick = int(getattr(board, "tick", 0) or 0)
            toks = [f"w:{world}"] + [f"proto:{p}" for p in proto_ids[:4]]
            rec_card = led.maybe_record(
                e_t_slot=e_t_slot, theta_slot=theta_slot, b4_snap=T,
                slots_u16=proto_ids, bsc_tokens=toks, key_cue=z,
                t_tick=cur_tick,
                payload={"world": str(world), "e_t_slot": round(e_t_slot, 4)})
            if rec_card is not None:
                info["episodic_recorded"] = rec_card.ep_id
                _eh.save_ledger(k, led)
            matches = led.recall(
                cue_tokens=toks, cue_vec=z, now_tick=cur_tick,
                b4_now=T, tau_cost_dot=tau_cost_dot, top_k=2)
            past = [m for m in matches if m["card"].t_tick < cur_tick]
            if past:
                _cv2 = _ws_ep.canvas_of(k)
                adm = _eh.EpisodicHopfield.admit_and_echo(_cv2, past[0], b4_now=T)
                _ws_ep.save_canvas(k, _cv2)
                info["episodic_recalled"] = {"ep_id": adm["ep_id"],
                                             "provenance": adm["provenance"],
                                             "b4_echo": list(adm["b4_echo"])}
                # 阻尼情绪回响注入 B4（仅温和偏移，受 γ≤0.15 约束）
                echo = adm["b4_echo"]
                if b4 is not None and any(abs(x) > 1e-5 for x in echo):
                    T_echo = tuple(max(-1.0, min(1.0, float(a) + float(b)))
                                   for a, b in zip(T, echo))
                    _kh.write_b4(k, T_echo, energy=info.get("energy", 0.5),
                                 theta_cancel=theta_hat)
        except Exception:                                  # noqa: BLE001
            pass
        # (e) 异步因果绑定：本拍动作登记 v4_command（z_t / c_a[:32] / z_hat / σ）
        try:
            ca = np.asarray(enc.get("c_a"), dtype=np.float32).reshape(-1)
            zh = np.asarray(w.get("z_next_hat"), dtype=np.float32).reshape(-1)
            if ca.size >= 32 and zh.size == z.size:
                cid = _kp.bind_action(k, z, ca[:32], zh, sigma)
                k.kv_set("v4.command.open", str(cid))
                info["command_id"] = str(cid)
        except Exception:                                  # noqa: BLE001
            pass
        return info or None
    except Exception:                                      # noqa: BLE001
        return None


def _o_detect_of(k) -> dict | None:
    """当前 O 主体检测门读数（`ViewBoard.o_cmi` + `ViewBoard.o_agency`；未攒够窗/无板 → None）。

    只作**决策记录/下游裁决的观测字段**（`out["o_detect"]`）：O 门输出的是
    状态级逐槽 `p_agent`（哪些槽像有策略的主体），**不是候选动作级读数**，
    因此不能拿来给动作打分（那会是伪造的区分度）。它可用来决定「是否值得
    跑 O 的视角/语用推理」，由调用方按需消费。
    """
    try:
        board = _v4_board(k)
        if board is None:
            return None
        oc = getattr(board, "o_cmi", None)
        oa = getattr(board, "o_agency", None)
        has_c = isinstance(oc, dict)
        has_a = isinstance(oa, dict)
        if not has_c and not has_a:
            return None
        c_fired = bool(oc.get("fired")) if has_c else False
        a_fired = bool(oa.get("fired")) if has_a else False
        c_p = float(oc.get("p_gate", 1.0)) if has_c else 1.0
        a_p = float(oa.get("p_gate", 1.0)) if has_a else 1.0
        c_sig = [int(x) for x in (oc.get("sig") or [])] if has_c else []
        a_slots = [int(x) for x in (oa.get("slots") or [])] if has_a else []
        out = {
            "fired": bool(c_fired or a_fired),
            "p_gate": float(min(c_p, a_p)),
            "sig": sorted(set(c_sig) | set(a_slots)),
            "tick": int(max(
                int(oc.get("tick") or 0) if has_c else 0,
                int(oa.get("tick") or 0) if has_a else 0,
            )),
        }
        if has_a:
            out["o_agency"] = {
                "fired": a_fired,
                "p_gate": a_p,
                "slots": a_slots,
                "tick": int(oa.get("tick") or 0),
            }
        return out
    except Exception:                                      # noqa: BLE001
        return None


WANT_MAX_DW = 0.02              # 单拍探索欲漂移上限（软饱和，非开关）


def _want_from_gate(k, board, gate, out) -> dict | None:
    """`want`（探索欲）的**数值生产端**：由预测抵消门的在线惊奇比率驱动。

    ratio = e_t / θ_cancel（θ 是板上在线自适应分位，非写死阈值）：
      ratio > 1（预测误差超过抵消门 → 世界比预期更不可测）→ want 上浮；
      ratio < 1（预测被抵消 → 一切符合预期）→ want 缓慢回落。
    `dw = 0.02 · tanh(ratio − 1)`：连续、有界、无死区阈值、无文本/词表来源；
    只读取运行时真实残差与板上 θ，数据天然来自主干。冷启动（offset 滑窗
    未满 32 拍，θ 未校准）不动作。
    """
    try:
        if not isinstance(gate, dict) or "e_t" not in gate or "theta" not in gate:
            return None
        ring = getattr(board, "_et_ring", None) if board is not None else None
        if not isinstance(ring, list) or len(ring) < 32:
            return None
        e = float(gate["e_t"])
        th = max(float(gate["theta"]), 1e-6)
        ratio = e / th
        dw = round(float(WANT_MAX_DW) * math.tanh(ratio - 1.0), 5)
        if abs(dw) < 1e-5:
            return None
        k._mood_update(dw=dw, reason="预测误差比率")
        sig = {"ratio": round(ratio, 4), "dw": dw,
               "e_t": round(e, 4), "theta": round(th, 4)}
        if isinstance(out, dict):
            out["want_signal"] = sig
        return sig
    except Exception:                                      # noqa: BLE001
        return None


def _commit_organ_board(k, world, state, aid, affordances) -> dict | None:
    """按「选中的动作」推进一拍活体视图板；每 `_V4_BOARD_SAVE_EVERY` 拍落一次 kv。

    `ponytail:` 落盘是抽样（崩溃最多丢 31 拍 Delta 记忆）；要逐拍落盘得把
    S_hat/M 压成二进制，别用 JSON。
    """
    try:
        if not isinstance(state, dict) or not state or not aid:
            return
        from . import trace_adapter as _ta
        if not _ta.supports(world):
            return
        board = _v4_board(k)
        if board is None:
            return
        sem = None
        try:
            from .worlds import REGISTRY
            from . import world as _w
            mod = (_w.load(world) if world in REGISTRY else None)
            fn = getattr(mod, "semantics", None) if mod is not None else None
            sem = fn(str(aid)) if callable(fn) else None
        except Exception:                                  # noqa: BLE001
            sem = None
        # 只读编码：tracker 已由本拍 precompute 推进，这里不重复推进；若存在外部人工物槽则自动注入 X_t
        _arts = _ta.artifact_read(k, str(world)) or None
        enc = _ta.encode(state, str(aid), world=str(world), sem=sem,
                         affordances=affordances, tokens_advance=False,
                         artifacts=_arts)
        if "X" not in enc:
            return None
        try:
            _np = __import__("numpy")
            # 与因果 rt / 训练 err 同口径：纯 W 预测 z+dz（不含 Delta read）
            _pw = getattr(board, "_prev_w_z", None)
            prev_pred = (None if _pw is None
                         else _np.asarray(_pw, dtype=_np.float32).copy())
            _ps = getattr(board, "_prev_w_sigma", None)
            prev_sig = (None if _ps is None
                        else _np.asarray(_ps, dtype=_np.float32).copy())
            _pS = getattr(board, "_prev_S", None)
            prev_S = (None if _pS is None
                      else _np.asarray(_pS, dtype=_np.float32).copy())
        except Exception:                                  # noqa: BLE001
            prev_pred, prev_sig, prev_S = None, None, None
        # B4 场回流（2026-12-18 修正）：上一拍 `_v4_gate_after_observe` 写的 B4 场
        # 此前只传给 cancel_gate，从未喂回 encoder。而 `_as_frame` 在缺 `b4_field`
        # 时回退全零 → 运行期 `EncoderV4.b4_gain` 永远吃 0 输入，离线练活的权重
        # 在部署时完全不起作用。这里把场解码成 [1,3] 塞进 enc。
        try:
            import numpy as _np2
            from . import kernel_homeo as _kh2
            from . import underwater as _uw2
            _raw = _kh2.b4_of(k)
            if _raw is not None:
                _bf = _uw2.decode_b4(_raw)
                # 值域对齐（2026-12-18）：离线 `b4_tri` 训的是 [0,1]，而 B4 场
                # 存的是 `compute_T` 的 [-1,1]。旧版直接塞 [-1,1] 会让
                # `EncoderV4.b4_gain` 在部署时看到与训练不同的分布。
                _b4v = _np2.asarray(
                    [_bf.tau_cost, _bf.tau_control, _bf.tau_relation], _np2.float32)
                enc["b4_field"] = _np2.clip((_b4v + 1.0) * 0.5, 0.0, 1.0).reshape(1, 3)
        except Exception:                                  # noqa: BLE001
            pass
        views = board.observe(enc, enc["c_a"])
        gate = _v4_gate_after_observe(k, world, board, views, prev_pred, enc,
                                      prev_sig, prev_S=prev_S)
        if board.tick % _V4_BOARD_SAVE_EVERY == 0:
            _v4_board_save(k, board)
        return gate
    except Exception:                                      # noqa: BLE001
        return None


def precompute_organ_values(k, world, state, affordances,
                            *, episode: str | None = None,
                            step=None) -> tuple:
    """在 parallel.map 之外预算每个候选的 W/S/O 读数（`_score` 是纯函数）。

    三头**常驻**：没有开关，也没有「哪些世界才问」的白名单。世界只决定
    「状态能不能被投影成实体」（`trace_adapter.supports`）——不能投影就返回
    空 dict，`organ_adjust` 自动中性（不把「不可用」当「反对」）。

    返回 (sval, wval, oval) 三个 dict：aid → 读数。
    """
    sval: dict = {}
    wval: dict = {}
    oval: dict = {}
    try:
        from . import trace_adapter as ta
        from . import trace_organs as organs
    except Exception:                                      # noqa: BLE001
        return sval, wval, oval
    if not ta.supports(world) or not isinstance(state, dict) or not state:
        return sval, wval, oval
    try:
        # 换 episode → v4 令牌一阶差分重新起算（prev=None，与训练同口径）
        if episode:
            ta.v4_note_episode(str(world), str(episode))
    except Exception:                                      # noqa: BLE001
        pass
    try:
        from .worlds import REGISTRY
        from . import world as _w
        mod = (_w.load(world) if world in REGISTRY else None)
        semantics = getattr(mod, "semantics", None) if mod is not None else None
    except Exception:                                      # noqa: BLE001
        semantics = None
    # 世界没声明动作语义时用 None（= 动作条件退化），但不因此把器官关掉：
    # 状态读数（S 的 verb_p/effect）仍然有效，这是能力差异不是开关。
    sem_fn = semantics if callable(semantics) else (lambda _aid: None)

    try:
        from . import predictor as _pred
        onnx_pred = _pred.OnnxPredictor()
        w_on = bool(onnx_pred.available())
    except Exception:                                      # noqa: BLE001
        onnx_pred, w_on = None, False

    aids: list[str] = []
    encs: list[dict] = []
    for c in affordances:
        aid = str(c.get("id") or "")
        if not aid:
            continue
        try:
            sem = sem_fn(aid)
            enc = ta.encode(state, aid, world=str(world), sem=sem,
                            affordances=affordances, step=step)
            ok, _why = ta.gate(str(world), enc["stats"]["n_kept"],
                               (int(enc["sz"][0]), int(enc["sz"][0])))
            if not ok:
                continue
            aids.append(aid)
            encs.append(enc)
        except Exception:                                  # noqa: BLE001
            continue

    if encs:
        w_results: list = []
        try:
            if hasattr(organs, "s_readout_batch"):
                s_results = organs.s_readout_batch(encs, aids)
            else:
                s_results = [organs.s_readout(enc, aid) for aid, enc in zip(aids, encs)]
        except Exception:                                  # noqa: BLE001
            s_results = [None] * len(encs)
        for aid, r in zip(aids, s_results):
            if r is not None:
                # verb_p（我会选它的概率）随动作变；conf 只吃 z+avail，
                # 同一局面下所有候选恒等，对排序零贡献（不进价值项）。
                sval[aid] = {"verb_p": r["verb_p"],
                             "effect": r["effect"],
                             "conf": r["conf"]}
        if w_on and onnx_pred is not None:
            try:
                if hasattr(onnx_pred, "infer_encoded_batch"):
                    w_results = onnx_pred.infer_encoded_batch(
                        encs, k=k, world=str(world), actions=aids, readout=False)
                else:
                    w_results = []
                    for aid, enc in zip(aids, encs):
                        try:
                            w_results.append(onnx_pred.infer_encoded(
                                enc, k=k, world=str(world), action=aid, readout=False))
                        except Exception:                  # noqa: BLE001
                            w_results.append(None)
                for aid, wres in zip(aids, w_results):
                    if wres is not None:
                        wval[aid] = float(wres.get("reward") or 0.0)
            except Exception:                              # noqa: BLE001
                pass
        # V3（2026-12-16）：四 ONNX 在岗时 S/O 读数改由活体视图板出（同源 s_gauge/o_gauge）。
        # 复用上面 W 前向的 dec（不重复 enc/w_pred），**只读、不推进活体状态**；
        # 推进只在选定动作后由 `_commit_organ_board` 做一次。概率原样暴露（宪章），
        # `verb_p` 不在 v4 契约里 → 不给（消费方按中性 0.5 处理）。
        board = _v4_board(k)
        _cand_ends: dict = {}
        if board is not None and w_results:
            for aid, enc, wres in zip(aids, encs, w_results):
                dec = wres.get("dec") if isinstance(wres, dict) else None
                if not isinstance(dec, dict) or dec.get("z") is None:
                    continue
                try:
                    # 缓存每个候选的 W 前滚终点 (z+dz, sigma) 供内核 ③ Sylvester 赋权使用
                    _z0 = dec.get("z")
                    _dz0 = dec.get("dz")
                    _lv0 = dec.get("logvar")
                    if _z0 is not None and _dz0 is not None:
                        import numpy as _np_e
                        _ze = (_np_e.asarray(_z0, _np_e.float32).reshape(-1)
                               + _np_e.asarray(_dz0, _np_e.float32).reshape(-1))
                        _se = (_np_e.exp(0.5 * _np_e.asarray(_lv0, _np_e.float32).reshape(-1))
                               if _lv0 is not None else None)
                        _cand_ends[str(aid)] = (_ze, _se)
                except Exception:                          # noqa: BLE001
                    pass
                try:
                    v = board.s_o_from_dec(dec, enc["c_a"])
                except Exception:                          # noqa: BLE001
                    continue
                sv, ov = v["S"], v["O"]
                sval[aid] = {"effect": float(sv["p_effect"]),
                             "conf": float(sv["p_reliable"]),
                             "e_q50": float(sv["e_q50"]),
                             "e_q90": float(sv["e_q90"]),
                             "p_drift": float(sv["p_drift"]),
                             "p_ctrl": [float(x) for x in sv["p_ctrl"]],
                             "p_agent": [float(x) for x in ov["p_agent"]]}
        try:
            setattr(k, "_v4_cand_ends", _cand_ends)
        except Exception:                                  # noqa: BLE001
            pass
    # O 博弈头（Phase F3'）：经由世界适配器可选契约 `o_features(state, affordances)`
    # 提取棋盘特征，彻底移除认知层对具体游戏名的硬编码（守理念 #2）。
    try:
        from .worlds import REGISTRY as _WREG
        from . import world as _wmod
        _mod_o = _wmod.load(str(world)) if str(world) in _WREG else None
        _ofn = getattr(_mod_o, "o_features", None) if _mod_o is not None else None
        if callable(_ofn):
            feat = _ofn(state, affordances)
            if isinstance(feat, dict) and feat.get("x") is not None:
                r = organs.oplay_readout(feat["x"], feat["avail"])
                probs = r.get("probs") if isinstance(r, dict) else None
                if probs is not None:
                    for aid, idx in (feat.get("aid_index") or {}).items():
                        if 0 <= int(idx) < len(probs):
                            oval[str(aid)] = float(probs[int(idx)])
    except Exception:                                  # noqa: BLE001
        pass
    return sval, wval, oval


def precompute_trans_values(k, world, state_sig, stage, affordances,
                            *, top: int = 5, sim_key: str | None = None) -> dict:
    """在 parallel.map 之外预计算每个候选的 transition 相似度价值。

    `_score` 是纯函数（拿不到 k/state），所以查表必须在这里做；
    返回 {aid: value}，空账本/无相似键的候选不出现在字典里（中性值不加不减）。

    sim_key（世界给的结构化局面键）非空时，相似度改在结构化键上比，并且
    **字段值不同的 cell 一律剔除**（决定后果的字段不能被高相似度混进来
    平均）；为空则完全走老口径，逐位不变。
    """
    if not state_sig:
        return {}
    try:
        from . import transition as _tr
        # 与写侧同一口径：结构化键优先；md5 局面签名一次性 → 粗粒度键。
        # 不一致的话读到的键永远不是写进去的那一格（2026-12-10）。
        _sig = _tr.state_sig_of(sim_key=sim_key, state_sig=state_sig)
        sk = _tr.state_key(world=world, activity=world,
                           stage=int(stage or 0),
                           situation_sig=_sig)
        sim_state = (_tr.state_key(world=world, activity=world,
                                   stage=int(stage or 0),
                                   situation_sig=str(sim_key))
                     if sim_key else None)
        # 只查**当前世界**的 cell：生产库 14 万条经历，全表扫描 × 每个候选
        # 会把一拍拖到分钟级（2026-12-06 规则卡世界实测 240s 超时）。
        rows = _tr.cells(k, world=world)
    except Exception:                                       # noqa: BLE001
        return {}
    out = {}
    deadline = _time.perf_counter() + 0.15     # 一拍最多 150ms 给相似度查表
    for c in affordances:
        aid = str(c.get("id") or "")
        if not aid:
            continue
        if _time.perf_counter() > deadline:
            break
        try:
            v = _tr.value(k, sk, aid, top=top, rows=rows,
                          sim_state=sim_state,
                          field_strict=bool(sim_state))
        except Exception:                                   # noqa: BLE001
            continue
        if v.get("source") != "none":
            out[aid] = float(v.get("value") or TRANS_VALUE_MID)
    return out


def _selected_organs(aid: str, sval: dict, wval: dict, oval: dict) -> dict:
    """选中动作的三头读数（账本用）；没有读数 → 空 dict（不加键）。"""
    rec = {}
    if aid in sval:
        rec["s"] = sval[aid]
    if aid in wval:
        rec["w"] = wval[aid]
    if aid in oval:
        rec["o"] = oval[aid]
    return rec


def _coach_of(proposals) -> dict | None:
    """取 plan 提案作为教练参照（只记账，不参与仲裁）。"""
    for p in proposals:
        if getattr(p, "source", "") == "plan":
            return {"aid": p.aid, "score": p.score}
    return None


def _arbitration_list(proposals, coach_on: bool):
    """教练模式下把 plan 从仲裁列表里拿掉；其它模式原样返回。"""
    if not coach_on:
        return proposals
    return [p for p in proposals if getattr(p, "source", "") != "plan"]


_BAD_CAUSAL_OUTCOMES = ("loss", "bad", "fail", "mine", "blocked", "dead")


def _causal_fail_risk(k, world: str, aid: str, stage: int) -> tuple[float, float]:
    """从 cause_journal 查某动作在高置信边上的坏结果概率 (fail_p, conf)。"""
    from . import cause_journal as _cj
    outs = _cj.predict(k, str(world or ""), str(aid or ""), stage=stage)
    best_p, best_c = 0.0, 0.0
    for o in outs:
        out_name = str(o.get("outcome") or "").lower()
        if any(tag in out_name for tag in _BAD_CAUSAL_OUTCOMES):
            p = float(o.get("p") or 0.0)
            c = float(o.get("conf") or 0.0)
            if c >= 0.35 and p > best_p:
                best_p, best_c = p, c
    return best_p, best_c


def _causal_tiebreak(k, world: str, stage: int, proposals: list,
                     trust: dict, eff_margin: float,
                     aff_by_id: dict, winner) -> tuple[object, dict | None]:
    """Phase F3' 极简因果破局器（替代厚重的 think_trace 虚拟机）：

    仅在「仲裁僵局（top-2 校准差 < margin）」或「高不可逆风险
    （exposure >= 0.6 或 reversible <= 0.2）」时启动；受 budget.charge 严格限流，
    按 cause_journal 拦截高置信高失败率选项并转向更安全替代。常规局面零开销直通。
    """
    if winner is None or len(proposals) < 2:
        return winner, None
    # 判定是否触发（System 1 常规低风险强优势局面零开销直通）
    win_aff = aff_by_id.get(winner.aid) or {}
    exp = float(win_aff.get("exposure") or 0.0)
    rev_raw = win_aff.get("reversible")
    rev = 1.0 if rev_raw is None else (
        1.0 if rev_raw is True else (0.0 if rev_raw is False else float(rev_raw)))
    high_risk = exp >= 0.6 or rev <= 0.2
    in_tie = False
    if trust:
        from . import decision as _dec
        rels = sorted(
            (r for p in proposals
             if (r := _dec.reliability(trust, p.source, p.score)) is not None),
            reverse=True,
        )
        if len(rels) >= 2 and (rels[0] - rels[1]) < float(eff_margin):
            in_tie = True
    if not (high_risk or in_tie):
        return winner, None
    alts = [p for p in proposals if p and p.aid != winner.aid]
    if not alts:
        return winner, None
    from . import budget as _bg
    ch = _bg.charge(k, "think:causal", _bg.STEP_COST)
    if not ch.get("ok"):
        return winner, {"triggered": True, "reason": "high_risk" if high_risk else "tie",
                        "stopped": "预算不足", "vetoed": False}
    try:
        wp, wc = _causal_fail_risk(k, world, winner.aid, stage)
    except Exception:                                      # noqa: BLE001
        return winner, None
    if wp < 0.65 or wc < 0.35:
        return winner, {"triggered": True, "reason": "high_risk" if high_risk else "tie",
                        "checked": winner.aid, "fail_p": round(wp, 3), "vetoed": False}
    best_alt, best_ap = None, wp
    for ap in alts:
        try:
            p_alt, _ = _causal_fail_risk(k, world, ap.aid, stage)
        except Exception:                                  # noqa: BLE001
            p_alt = wp
        if p_alt < best_ap:
            best_ap, best_alt = p_alt, ap
    if best_alt is not None and (wp - best_ap) >= 0.25:
        return best_alt, {
            "triggered": True,
            "reason": "high_risk" if high_risk else "tie",
            "vetoed": True,
            "from_aid": winner.aid, "from_fail_p": round(wp, 3),
            "to_aid": best_alt.aid, "to_fail_p": round(best_ap, 3),
        }
    return winner, {"triggered": True, "reason": "high_risk" if high_risk else "tie",
                    "checked": winner.aid, "fail_p": round(wp, 3), "vetoed": False}


def should_explore(proposals, trust: dict | None, n: int,
                   every: int = 20) -> bool:
    """这一拍要不要让挑战者上一次（纯函数，便于直接断言）。

    每 every 拍一次机会。门槛只看「有没有还没攒够样本的来源」：
      · 有 → 放行。它必须拿到第一拍，否则可靠性永远无从谈起；
      · 全攒够了 → 只有已有来源的校准值 ≥0.35 才探索
        （明知都差还去试是浪费，不是探索）。
    生产实测（2026-12-08 扫雷）：先验来源 bandit 全败、校准≈0.08，
    W 一直无样本——此前门槛写成「已有样本来源校准≥0.35」，于是 W 永远
    拿不到第一拍，成了死锁。
    """
    if not proposals or int(n or 0) % max(1, int(every)) != 0:
        return False
    from . import decision as _dec
    try:
        unproven = [p for p in proposals
                    if int(((trust or {}).get(p.source) or {}).get("n") or 0)
                    < _dec.MIN_TRUST_N]
        if unproven:
            return True
        cands = [(_dec.reliability(trust, p.source, p.score), p)
                 for p in proposals]
        cands = [(r, p) for r, p in cands if r is not None]
        return bool(cands) and max(r for r, _p in cands) >= 0.35
    except Exception:                                       # noqa: BLE001
        return False


def filter_vetoed(k, world: str, proposals: list, *, hours: float = 24.0,
                  long_days: float = 7.0) -> tuple:
    """用户纠正的**短期+长期避让**：被点名"这一步不对"的动作，24h/7d 内不参选。

    为什么不用"假设"来做这件事：`judge` 按 raw_id 存（说法/教训），候选按 aid 走，
    中间没有映射；而"这步不对"是**局面判断**，写成 `action→loss` 再用一局输赢
    去检验必然混淆。所以短期用可撤销的 veto，长期在夜班升级为 long veto。
    """
    from .util import sha16
    from datetime import datetime, timezone
    t = datetime.now(timezone.utc)
    kept, dropped = [], []
    for p in proposals:
        aid = str(getattr(p, "aid", "") or "")
        if not aid:
            kept.append(p)
            continue
        h = sha16(world + "|" + aid)
        fresh = False
        for kv_key, ttl_h in ((f"action.veto.{h}", float(hours)),
                              (f"action.veto.long.{h}", float(long_days) * 24.0)):
            raw = str(k.kv_get(kv_key) or "")
            if not raw:
                continue
            try:
                dt = datetime.fromisoformat(raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                age_h = (t - dt).total_seconds() / 3600.0
                if age_h < ttl_h:
                    fresh = True
                    break
            except Exception:                              # noqa: BLE001
                continue
        (dropped if fresh else kept).append(p)
    return kept, dropped


# ── V3/V4/V5 主链接线（2026-12-17）：三判据仲裁 / ④ 反噬过滤 / 通道暖度 ──
HOMEOP_GAP = 0.075          # 僵局判据（与 `_pre_arbitrate_think` 同一阈值：分差 < 0.075）


def _homeo_warm(k) -> float:
    """关系暖度 = 五来源通道可靠度的均值（空器官：初始 0.5 → τ_relation=0）。"""
    try:
        from . import transition_record as _trec
        rel = [float(_trec.channel_reliability(k, c)) for c in _trec.PROVENANCES]
        return sum(rel) / max(1, len(rel))
    except Exception:                                      # noqa: BLE001
        return 0.5


def _aff_rev(aff: dict) -> float:
    r = aff.get("reversible", 1.0)
    if isinstance(r, bool):
        return 1.0 if r else 0.0
    try:
        return float(r) if r is not None else 1.0
    except (TypeError, ValueError):
        return 1.0


def _empowerment_gains(k, proposals) -> dict[str, float]:
    """用内核 ③ Sylvester m×m 格拉姆赋权计算各候选动作的边际可控空间增益。"""
    ends = getattr(k, "_v4_cand_ends", None)
    if not isinstance(ends, dict) or len(ends) < 2:
        return {}
    try:
        import numpy as np
        from . import kernel_homeo as _kh
        aids = [str(p.aid) for p in proposals if str(p.aid) in ends]
        if len(aids) < 2:
            return {}
        Z = np.stack([ends[a][0] for a in aids], axis=0)
        has_sig = all(ends[a][1] is not None for a in aids)
        S = np.stack([ends[a][1] for a in aids], axis=0) if has_sig else None
        full = _kh.empowerment(Z, S)
        raw: dict[str, float] = {}
        if len(aids) >= 3:
            for i, a in enumerate(aids):
                keep = [j for j in range(len(aids)) if j != i]
                without = _kh.empowerment(Z[keep], S[keep] if S is not None else None)
                raw[a] = max(0.0, float(full - without))
        else:
            # 2 候选时按终点清晰度（低不确定度 + 相对均值的可控分离）比较
            mean_z = Z.mean(axis=0)
            for i, a in enumerate(aids):
                sep = float(np.linalg.norm(Z[i] - mean_z))
                sig_p = float(np.mean(S[i])) if S is not None else 1.0
                raw[a] = sep / max(1e-4, sig_p)
        hi = max(raw.values()) if raw else 0.0
        if hi <= 1e-9:
            return {}
        return {a: round(v / hi, 4) for a, v in raw.items()}
    except Exception:                                      # noqa: BLE001
        return {}


def _homeo_cands(proposals, affordances, warm: float, *,
                 energy: float = 0.82, fatigue: float = 0.0,
                 emp_gains: dict | None = None) -> list:
    """候选 → T 三元组（真实身体能量/疲劳 + affordance + Sylvester 赋权增益）。"""
    try:
        from . import kernel_homeo as _kh
    except Exception:                                      # noqa: BLE001
        return []
    by_id = {str(c.get("id") or ""): c for c in (affordances or [])}
    eg = emp_gains or {}
    out_c = []
    for p in proposals:
        aid = str(p.aid)
        aff = by_id.get(aid) or {}
        try:
            T = _kh.compute_T(
                energy=float(energy), fatigue=float(fatigue),
                cost=float(aff.get("latency", 0.0) or 0.0),
                sigma=float(aff.get("exposure", 0.0) or 0.0),
                reversible=_aff_rev(aff), warmth=float(warm))
            T_l = [float(x) for x in T]
        except Exception:                                  # noqa: BLE001
            T_l = [0.0, 0.0, 0.0]
        pg = float(aff.get("info_gain", 0.0) or 0.0)
        if pg <= 0.0 and aid in eg:
            pg = float(eg[aid])
        cand = {"id": aid, "T": T_l, "prefer": float(p.score),
                "probe_gain": pg}
        if bool(aff.get("veto")):
            cand["veto"] = True
        if bool(aff.get("fatal")) and not bool(_aff_rev(aff) >= 0.5):
            cand["fatal"] = True
            cand["fatal_conf"] = float(aff.get("fatal_conf", 0.6) or 0.0)
        out_c.append(cand)
    return out_c


def _homeo_arbitrate(k, world, proposals, affordances, winner, out, views=None):
    """V5 内核 ③ 接主链：灾难否决 + 僵局三维帕累托 / Sylvester 赋权破平。"""
    try:
        if not proposals or winner is None:
            return None
        from . import kernel_homeo as _kh
        warm = _homeo_warm(k)
        _gv = views.get("gain") if isinstance(views, dict) else None
        _energy, _gfat = _real_energy_fatigue(k, _gv)
        emp_gains = _empowerment_gains(k, proposals)
        cands = _homeo_cands(proposals, affordances, warm,
                             energy=_energy, fatigue=_gfat, emp_gains=emp_gains)
        if not cands:
            return None
        vetoed = [c["id"] for c in cands if _kh._disaster_veto(c)]
        ranked = sorted(proposals, key=lambda p: (-float(p.score), str(p.aid)))
        gap = (abs(float(ranked[0].score) - float(ranked[1].score))
               if len(ranked) >= 2 else float("inf"))
        wkey = str(world)
        _gcost = 0.0
        try:
            if affordances:
                _lats = [float(a.get("latency", 0.0) or 0.0) for a in affordances]
                _gcost = sum(_lats) / len(_lats)
        except Exception:                                  # noqa: BLE001
            _gcost = 0.0
        _dt_ms = float(getattr(k, "_v4_last_cost_ms", 0.0) or 0.0)
        if _dt_ms > 0.0:
            _gcost = min(1.0, max(_gcost, _dt_ms / 25.0))
        _grev = 1.0
        try:
            if affordances:
                _revs = [_aff_rev(a) for a in affordances]
                _grev = sum(_revs) / len(_revs)
        except Exception:                                  # noqa: BLE001
            _grev = 1.0
        gT = _kh.compute_T(energy=_energy, fatigue=_gfat, cost=_gcost, sigma=0.0,
                           reversible=_grev, warmth=warm)
        # Update per-world _v4_prev_T on every decide tick so Tdot stays a true 1-step derivative.
        _t_map = _per_world_map(k, "_v4_prev_T")
        _tdot = None
        _prev_T = _t_map.get(wkey)
        if _prev_T is not None:
            try:
                _tdot = tuple(float(a) - float(b) for a, b in zip(gT, _prev_T))
            except Exception:                              # noqa: BLE001
                _tdot = None
        _t_map[wkey] = tuple(float(x) for x in gT)
        if not vetoed and gap >= HOMEOP_GAP:
            return None
        # 有真实 W 赋权增益且探索欲高时，允许僵局走 PROBE/最高赋权破平
        # 注：affect.WANT_CAP=0.6，arbitrate(rng=None) 触发 PROBE 需 temperature>0.75
        _temp = 0.0
        if emp_gains:
            try:
                _want = float((k.mood() or {}).get("want") or 0.0)
                if _want > 0.25:
                    _temp = min(0.95, 0.55 + 0.65 * _want)
            except Exception:                              # noqa: BLE001
                _temp = 0.0
        _d_map = _per_world_map(k, "_v4_prev_dom")
        _prev_dom = _d_map.get(wkey)
        res = _kh.arbitrate(cands, T=gT, Tdot=_tdot, temperature=_temp,
                            prefer={c["id"]: c["prefer"] for c in cands},
                            prev_dom=_prev_dom, hysteresis=0.05)
        if res.get("dominant") is not None:
            _d_map[wkey] = int(res["dominant"])
        rec = {"trigger": "veto" if vetoed else "stalemate",
               "gap": (None if gap == float("inf") else round(float(gap), 4)),
               "energy": _energy, "fatigue": _gfat,
               "vetoed": vetoed,
               "front": [c["id"] for c in res.get("front") or []],
               "dominant": res.get("dominant"),
               "reason": res.get("reason"), "from": str(winner.aid)}
        if emp_gains:
            rec["empowerment"] = emp_gains
        out["homeo"] = rec
        ch = res.get("choice")
        if isinstance(ch, dict) and str(ch.get("id")) != str(winner.aid):
            pick = next((p for p in proposals
                         if str(p.aid) == str(ch.get("id"))), None)
            if pick is not None:
                rec["to"] = str(pick.aid)
                return pick
        return None
    except Exception:                                      # noqa: BLE001
        return None


def _reflexive_filter(k, world, proposals, out):
    """V4 ④ 接主链读端：有 scar 的作用域不再嘴硬（从候选剔除；保留至少 1 个）。"""
    try:
        from . import reflexive as _rx
        ref = _rx.of(k)
        if ref is None or not (ref.scopes or ref.family_scar):
            return proposals
        kept, blocked = [], []
        for p in proposals:
            aid = str(p.aid)
            scope = f"{world}:{aid}"
            if ref.should_insist(scope, family=scope):
                kept.append(p)
            else:
                blocked.append(aid)
        if kept and blocked:
            out["reflexive_block"] = blocked
            return kept
        return proposals
    except Exception:                                      # noqa: BLE001
        return proposals


def _context_gate_step(k, step, out) -> dict | None:
    """V3 Context Gate 挂主链：每拍喂 (fact_err, warmth)；劈裂/成长曲线落 kv。"""
    try:
        from . import context_gate as _cg
        gate = _cg.load_gate(k)
        sr = (out or {}).get("success_rate") or {}
        if sr.get("n"):
            fe = 1.0 - float(sr.get("ok") or 0.0) / float(sr.get("n") or 1.0)
        else:
            fe = 0.5
        fe = max(0.0, min(1.0, float(fe)))
        warm = _homeo_warm(k)
        res = gate.observe(fe, warm)
        if int(step or 0) % 32 == 0:
            _cg.save_gate(k, gate)
        return {"tracks": len(gate.tracks), "splits": int(gate.splits),
                "assign": int(res.get("assign", 0)), "grew": bool(res.get("grew"))}
    except Exception:                                      # noqa: BLE001
        return None


def _reflexive_verify(k, pre, winner, out) -> dict | None:
    """V4 ④ 的 VERIFY 拦截接推演主环：推演认定的焦点键 vs 实际胜者 —— 不一致即记劫持。

    `_pre_arbitrate_think` 的 think_trace 第一步 `key` 是它「以为该看的东西」；
    `winner.aid` 是仲裁真正选中的动作。两者哈希不一致 → `reflexive.verify_focus`
    记 hijack 事件（落 v4_reflexive），并给 `out["reflexive_verify"]`（suggest=verify/probe）。
    只记录不篡改决策（拦截本身由 `_reflexive_filter` 的 scar 通道做）。
    """
    try:
        if not isinstance(pre, dict) or winner is None:
            return None
        steps = pre.get("steps") or []
        if not steps or not isinstance(steps[0], dict):
            return None
        exp_key = str(steps[0].get("key") or "")
        obs_key = str(getattr(winner, "aid", "") or "")
        if not exp_key or not obs_key or exp_key == obs_key:
            return None
        from . import reflexive as _rx
        import hashlib as _hl
        eh = int.from_bytes(_hl.blake2b(exp_key.encode("utf-8"), digest_size=4).digest(), "little")
        oh = int.from_bytes(_hl.blake2b(obs_key.encode("utf-8"), digest_size=4).digest(), "little")
        ref = _rx.of(k)
        if ref is None:
            return None
        r = ref.verify_focus(eh, oh, tick=0, e_int=0)
        if r.get("mismatch"):
            return {"expected": exp_key, "observed": obs_key,
                    "action": r.get("action"), "probe": bool(r.get("probe"))}
        return None
    except Exception:                                      # noqa: BLE001
        return None


def _pre_arbitrate_think(k, world: str, proposals, *, stage=0,
                         has_error: bool = False) -> dict | None:
    """V1：仲裁前的少步推演（僵局 / 工作空间报错触发；budget/惊讶门控；无开关）。

    触发（对应契约"僵局或高不确定/高不可逆风险"）：
      · has_error（工作空间有 error 异常）→ surprise = 1.0；
      · 否则前两名分差 gap < 0.075（margin 0.10 的 3/4）→ surprise = 1 - gap/0.10 ≥ 0.25；
      · 都不是 → 不想（如实空转）。
    再由 `think_trace.gate` 的预算深度门决定想 1..3 步；trace 落 journal 且
    被 `out["pre_think"]` 摘要；**不动 proposal 分数**（只推演，不越权）。
    """
    try:
        if not proposals:
            return None
        ranked = sorted(proposals, key=lambda p: (-float(p.score), str(p.aid)))
        if has_error:
            surprise = 1.0
        else:
            if len(ranked) < 2:
                return None
            gap = abs(float(ranked[0].score) - float(ranked[1].score))
            surprise = max(0.0, 1.0 - gap / 0.10)
            if surprise < 0.25:
                return None
        from . import think_trace as _tt
        q_next = float(ranked[1].score) if len(ranked) >= 2 else None
        steps = _tt.build_decision_steps(
            k, str(world or ""), ranked[0].aid, q_pick=float(ranked[0].score),
            q_next=q_next, stage=stage)
        tr = _tt.run(k, steps, world=str(world or ""), surprise=surprise,
                     efe=0.0, uncertainty=min(1.0, surprise), consequence=0.5)
        return tr if tr.get("started") else None
    except Exception:                                       # noqa: BLE001
        return None


def _cf_potential(proposals, chosen_aid: str, w_val: dict | None) -> float | None:
    """Best alternative (non-chosen) candidate score/estimate for ④ counterfactual settle."""
    alts = [p for p in (proposals or ()) if str(getattr(p, "aid", "")) != str(chosen_aid)]
    if not alts:
        return None
    wv = w_val or {}
    w_alts = []
    for p in alts:
        raw_w = wv.get(str(p.aid))
        if raw_w is None:
            continue
        try:
            fw = float(raw_w)
            if math.isfinite(fw):
                w_alts.append((fw, p))
        except (TypeError, ValueError):
            continue
    if w_alts:
        best_w, _best_p = max(w_alts, key=lambda item: item[0])
        return round(0.5 + 0.5 * math.tanh(best_w), 4)
    best_alt = max(alts, key=lambda p: float(getattr(p, "score", 0.0)))
    sc = float(getattr(best_alt, "score", 0.0))
    if not math.isfinite(sc):
        return None
    return round(max(0.0, min(1.0, sc)), 4)


def _decide(k, world: str, *, observations: list[dict],
           affordances: list[dict], tutor_queries: dict[str, str] | None = None,
           guard_action: dict | None = None,
           last_aid: str | None = None, repeat: int = 0,
           mode: str = "plan", state_sig: str | None = None,
           stage: int = 0, rng_key: str | None = None,
           state: dict | None = None, sem_for=None,
           sim_key: str | None = None, episode: str = "",
           step: int = 0, workspace_frame: dict | None = None,
           gain=None) -> dict:
    """通用认知循环的一拍。返回 {"aid", "score", "why", "novelty", ...}。

    observations: 身体翻译来的观测流（每条含 "kinds" 类型串列表）
    affordances:  身体给的候选（gain 来自身体自己的感知增益）
    tutor_queries: act_id → 攻略检索词（映射是身体给的，检索在本层做）
    guard_action: 身体的护栏信号（如"濒死撤退"）——优先级最高，认知层只执行
    last_aid / repeat: 上拍动作与连拍计数（无聊多样用）
    sim_key: 世界给的结构化局面键（可空）；只影响刀A 的相似度读侧口径
    state / sem_for: 兼容旧调用方保留；刀5 删除后决策**不再读 W**，两者不参与打分
    workspace_frame / gain: Phase F2 统一工作空间帧与脑干标量调质增益
    """
    out: dict = {"world": world}
    _ws_frame = workspace_frame
    if _ws_frame is None:
        try:
            from . import workspace as _ws
            _ws_frame = _ws.current_frame(k)
        except Exception:                                  # noqa: BLE001
            _ws_frame = {}
    _ws_err = bool((_ws_frame or {}).get("has_error"))
    if isinstance(_ws_frame, dict) and _ws_frame.get("items"):
        out["workspace_focus"] = str(_ws_frame.get("focus") or "")

    _gain = gain
    if _gain is None:
        try:
            from . import interoception as _intero
            _gain = _intero.brain_gain(k)
        except Exception:                                  # noqa: BLE001
            _gain = None
    if _gain is not None and hasattr(_gain, "to_dict"):
        out["brain_gain"] = _gain.to_dict()

    def _audit(props: list) -> None:
        """决策账本：把这一拍真正读到的东西记下来（只写不读）。"""
        try:
            from . import decision as _dec
            _chosen = out.get("act")
            if isinstance(_chosen, dict):
                _chosen = _chosen.get("id") or _chosen.get("aid") or ""
            _dec.record(
                k, world=world, stage=stage, episode=episode,
                step=int(step or 0),
                state_sig=str(state_sig or ""), chosen=str(_chosen or ""),
                source=str(out.get("decider") or ""),
                value=out.get("score"),
                proposals=[{"source": p.source, "aid": p.aid,
                            "score": p.score} for p in props],
                organs=out.get("organs"))
        except Exception as e:                              # noqa: BLE001
            out["decision_log_error"] = f"{type(e).__name__}: {e}"[:120]

    # ① 图鉴/新异
    kinds: list[str] = []
    for ob in observations:
        kinds += ob.get("kinds") or []
    novelty = update_novelty(k, world, kinds)
    out["novelty"] = novelty
    # ①.5 知识缺口（2026-12-06）：他自己发现"我不懂这个"。
    # 探测器常驻、只入队不改变行为；缺口由学习通道按预算消费。
    try:
        from . import gap as _gap
        _gap.tick(k)
        if novelty:
            _gap.from_novelty(k, world, novelty)
    except Exception:                                       # noqa: BLE001
        pass

    # ② 护栏：身体的"坏事件"信号优先（语义是身体给的，认知层只响应）
    if guard_action:
        out["act"] = guard_action
        out["why"] = "guard"
        out["decider"] = "guard"
        _audit([])
        return out

    # ②.4 多路提案：skill / plan / bandit 各自出价，最后串行仲裁。
    # 默认 mode 的优先级与旧行为逐位一致（plan>bandit；skill>plan>bandit）。
    from . import action_circuit as _ac
    out["mode"] = str(mode or "plan")
    ids = {c.get("id") for c in affordances}
    proposals: list = []
    # 刀6b / 刀6a 的开关：默认全 0，逐位同旧行为。
    try:
        efe_beta = float(k.kv_get("mind.efe.beta") or EFE_BETA_DEFAULT)
    except (TypeError, ValueError):
        efe_beta = EFE_BETA_DEFAULT
    try:
        coach_on = str(k.kv_get("mind.plan.coach") or "0") == "1"
    except Exception:                                   # noqa: BLE001
        coach_on = False
    try:
        trans_sim = float(k.kv_get("mind.trans.sim") or TRANS_SIM_DEFAULT)
    except (TypeError, ValueError):
        trans_sim = TRANS_SIM_DEFAULT
    # W/S/O 三头（2026-12-06）：常驻参与，没有开关。权重是模块常量，
    # 读数在扇出前预算好（`_score` 是纯函数）；器官不可用 → 空读数 → 中性。

    if out["mode"] == "skill" and state_sig:
        try:
            from . import skill as _skill
            sp = _skill.propose(k, world, state_sig)
            prop = _ac.from_skill(sp, ids)
            if prop:
                proposals.append(prop)
            elif sp:
                out["skill_rejected"] = {"aid": sp.get("aid"),
                                         "why": "not_in_affordances"}
        except Exception as e:                          # noqa: BLE001
            out["skill_error"] = f"{type(e).__name__}: {e}"[:120]

    # ②.5 世界提供的模型化搜索（2026-11-30）：有 plan() 就用它。
    # 搜索算法在 core/search.py（通用层），局面规则在游戏世界（身体层）；
    # 认知层不认识任何棋规。开关 mind.plan 默认 1，关掉逐位退回 bandit。
    _has_skill = any(p.source == "skill" for p in proposals)
    try:
        if (not _has_skill and out["mode"] != "bandit"
                and str(k.kv_get("mind.plan") or "1") != "0"):
            from .worlds import REGISTRY
            from . import world as _w
            mod = (_w.load(world) if world in REGISTRY else None)
            fn = getattr(mod, "plan", None) if mod is not None else None
            if callable(fn):
                budget = int(k.kv_get("mind.plan.budget") or 20000)
                p = fn(k, budget=budget) or None
                prop = _ac.from_plan(p, ids)
                if prop:
                    proposals.append(prop)
                elif p:
                    out["plan_rejected"] = {"aid": p.get("aid"),
                                            "why": "not_in_affordances"}
    except Exception as e:                                  # noqa: BLE001
        out["plan_error"] = f"{type(e).__name__}: {e}"[:120]

    out["proposals"] = [{"source": p.source, "aid": p.aid,
                         "score": p.score} for p in proposals]
    if coach_on:
        _coach = _coach_of(proposals)
        if _coach:
            out["coach"] = _coach          # 教练参照：只落库，不参与仲裁
        # 注意：bandit 分支之后还有一次最终仲裁，必须在这里把 plan 移除，
        # 否则它会在第二次仲裁里重新赢回来（coach 模式实测踩到）。
        proposals = _arbitration_list(proposals, coach_on)
    # W/S/O 三头（常驻，无开关）：读数在仲裁**之前**预算好。
    # 即使 plan/skill/transition 按优先级先赢，也要有读数落账——
    # 「器官在场」不是「只在该路径上才算」；不可投影/模型缺失 → 空 → 中性。
    s_val, w_val, o_val = precompute_organ_values(
        k, world, state, affordances, episode=episode, step=step)
    # 诊断计数用独立键——不能与「选中动作的读数」共用 `organs`，
    # 否则账本会记到计数而不是读数（v287 实测踩到）。
    out["organ_readouts"] = {"s": len(s_val), "w": len(w_val),
                             "o": len(o_val)}
    # W 只提案（2026-12-08）：W 的读数不再乘 0.10 加进 bandit 分数——
    # 那是「冻结读数当修饰项」，不改变仲裁读到的数。现在它作为独立来源
    # 出价（分数 = 0.5 + 0.5·tanh(reward)），由可靠性仲裁决定要不要听。
    # 权重仍然冻结：这里只读出价，不回写任何 W 权重。
    if w_val:
        try:
            _wa, _wv = max(w_val.items(), key=lambda kv: float(kv[1]))
            proposals.append(_ac.Proposal(
                "w", str(_wa),
                round(0.5 + 0.5 * math.tanh(float(_wv)), 3),
                f"w:reward={float(_wv):+.3f}"))
            out["w_proposal"] = {"aid": str(_wa), "reward": float(_wv)}
        except (TypeError, ValueError):
            pass
    # S 与 W 进同一仲裁（P1⑤，2026-12-10）：S 以前只是乘在 bandit 分数上的
    # 常数项（对排序零贡献）。现在它作为**独立来源**出价：预计成功率 =
    # 0.5+0.5·((verb_p−0.5)+(effect−0.5))，与 W 同尺度、同账本；conf 低于
    # conf=0（零置信）才不出价；其余按 conf 连续收缩（无硬门限）。它不在 `_order` 先验里，
    # 冷启动只能靠每 20 拍的挑战者名额上台——先验不因新增器官而重排。
    _sp = s_proposal(s_val)
    if _sp:
        _sa, _sscore, _swhy = _sp
        proposals.append(_ac.Proposal("s", _sa, _sscore, _swhy))
        out["s_proposal"] = {"aid": _sa,
                             "verb_p": float((s_val.get(_sa) or {})
                                             .get("verb_p") or 0.0),
                             "conf": float((s_val.get(_sa) or {})
                                           .get("conf") or 0.0)}

    # ③ 候选打分：纯函数扇出（拿不到 DB），结果按 affordance 顺序回填。
    stats = act_stats(k, world)
    # 语义层先验（2026-12-06）：把"我在别的场景见过这类动作"融进本世界账本。
    # 本世界没经验 → 读数就是语义先验（面对陌生场景先找类似记忆）；
    # 本世界经验多 → 先验被 n 淹没。共轭融合，没有开关。
    try:
        from . import semantic as _sem
        _sem_keys = {str(c.get("id") or ""): sem_key_of(k, world, c.get("id"),
                                                        sem_for)
                     for c in affordances}
        stats = _sem.fuse(k, stats, _sem_keys, affordances)
        out["sem_prior"] = {aid: sk for aid, sk in _sem_keys.items() if sk}
    except Exception:                                       # noqa: BLE001
        out["sem_prior"] = {}
    fstats = feature_stats(k, world)
    use_feat = str(k.kv_get("mind.features") or "1") != "0"
    _total = sum(int(v.get("n") or 0) for v in fstats.values())
    _tut = {c["id"]: tutorial_boost(k, world, c["id"],
                                    (tutor_queries or {}).get(c["id"]))
            for c in affordances}
    # 刀A：transition 的相似度价值同理（查表要 k/state），扇出前一次算好。
    t_val = {}
    t_fresh: set = set()
    if trans_sim > 0:
        t_val = precompute_trans_values(k, world, state_sig, stage,
                                        affordances, sim_key=sim_key)
        if t_val:
            # 查不到读数的候选 = "还不知道"，不是"中性 0.5"：给探索激励
            # （未探索 > 中性 > 已探索且无收益）。账本完全没有读数时不加
            # （全体同偏移，排序不变，分数也保持逐位同旧）。
            t_fresh = {str(c.get("id") or "") for c in affordances
                       if c.get("id") and str(c.get("id")) not in t_val}
    # W/S/O 读数已在仲裁前预算好（三头常驻）；`_score` 直接读上面的字典。
    try:
        from . import curiosity as _cur
        _lp_factor = float(
            _cur.learning_progress(k, f"world:{world}").get("lp_factor") or 1.0)
    except Exception:                                   # noqa: BLE001
        _lp_factor = 1.0
    # V1（断轴突）：candidate.Field.w 的在线消费——仅当本世界已有落盘的候选场
    # 且线性读出被 TD 历史支持得住（`_readout` 非 None）时，给"表格里没经验"
    # 的动作一个有依据的先验；没有场 / 不支持 → 仍用常数 0.6（逐位同旧）。
    _cand_prior: dict[str, float] = {}
    try:
        if state_sig:
            from . import candidate as _cand
            _cf = _cand.load(k, world)
            if _cf is not None:
                for _c in affordances:
                    _aid = str(_c.get("id") or "")
                    if not _aid:
                        continue
                    _cv = _cf._readout(str(state_sig), _aid)
                    if _cv is not None:
                        _cand_prior[_aid] = max(
                            0.0, min(1.0, 0.5 + 0.5 * math.tanh(float(_cv))))
                if _cand_prior:
                    out["candidate_prior"] = len(_cand_prior)
    except Exception:                                   # noqa: BLE001
        _cand_prior = {}

    def _score(c):
        hist = stats.get(c["id"], {"ok": 0, "n": 0})
        sr_act = (hist["ok"] / hist["n"] if hist["n"]
                  else _cand_prior.get(c["id"], 0.6))
        fk = feature_key(world, c)
        fh = fstats.get(fk) or {"ok": 0, "n": 0}
        # 同族经验（≥2 次）才参与；UCB1 置信上界让冷门族也有被再试的机会
        # （Auer 2002；不做完整 LinUCB，特征族已经足够防止按 id 过拟合）。
        if use_feat and fh["n"] >= 2:
            _mean = fh["ok"] / fh["n"]
            _bonus = math.sqrt(2.0 * math.log(max(2, _total)) / fh["n"])
            sr_feat = min(1.0, _mean + _bonus)
        else:
            sr_feat = sr_act
        sr = 0.6 * sr_act + 0.4 * sr_feat
        # gain 缺省 0.5（中性）：旧协议的 affordances 可能没写 gain——
        # 没有信息的动作给中性分，靠成功率/攻略加成区分（通用协议兜底）
        score = round((c.get("gain", 0.5) + _tut.get(c["id"], 0.0))
                      * (0.5 + 0.5 * sr), 3)
        score = efe_adjust(score, c, efe_beta, lp_factor=_lp_factor)  # 刀6b+C1：四量+LP接打分
        score = trans_adjust(score, str(c.get("id") or ""),  # 刀A：相似度价值
                             t_val, trans_sim, unexplored=t_fresh,
                             bonus=TRANS_EXPLORE_BONUS)
        score = organ_adjust(score, str(c.get("id") or ""),  # 三头（W/S 走提案）
                             s_val, w_val, o_val,
                             0.0, 0.0, ORGAN_O_W)
        if _gain is not None and hasattr(_gain, "score_adjust"):
            score = _gain.score_adjust(score, c, workspace_error=_ws_err)
        return fk, score

    from . import parallel as _parallel
    _res = _parallel.map(k, _score, affordances,
                         name="mind-score", timeout_ms=40)
    if not _res["ok"]:
        # 打分分支异常/超时：整段顺序重算，保证行为不因并行而改变。
        out["parallel_score_error"] = [
            r["error"] for r in _res["results"] if not r["ok"]][:3]
        _res = _parallel.map(k, _score, affordances,
                             name="mind-score", sequential=True)
    best = None
    for c, r in zip(affordances, _res["results"]):
        if r["ok"] and r["value"] is not None:
            c["_fk"], c["score"] = r["value"]
        else:
            c["_fk"] = feature_key(world, c)
            c["score"] = 0.0
        if best is None or c["score"] > best["score"]:
            best = c
    if best is not None and best["score"] > 0:
        proposals.append(_ac.from_bandit(best))

    # ②.7 学到的转移模型（M2，2026-12-01）：从经历账本学 T(s,a)，只在
    # **有把握且预期价值为正**时出价；低置信/未知 cell 一律让给 bandit。
    # 新库没有 `wm_transition` 行时这里恒为 None，行为与旧版逐位一致。
    # 开关 `mind.transition` 默认 1，=0 时整段跳过（消融对照）。
    if state_sig and str(k.kv_get("mind.transition") or "1") != "0":
        try:
            from . import transition as _tr
            _sk = _tr.state_key(
                world=world, activity=world, stage=int(stage or 0),
                situation_sig=_tr.state_sig_of(sim_key=sim_key,
                                               state_sig=state_sig))
            _fam_aid: dict[str, str] = {}
            _bandit: dict[str, float] = {}
            for c in affordances:
                _fam = _tr.action_family(c.get("id") or "", c.get("args"))
                if not _fam:
                    continue
                _fam_aid.setdefault(_fam, str(c.get("id") or ""))
                _bandit[_fam] = max(_bandit.get(_fam, float("-inf")),
                                    float(c.get("score") or 0.0))
            if _fam_aid:
                # P2⑧ 有界模拟补强（2026-12-11 转正：mind.bounded_sim 已删，无条件启用）：
                # depth 接 budget.plan_depth（clamp4），只有**密转移世界**才多步深搜；
                # 非密世界保持 depth=2 / 不剪枝。惊讶剪枝阈值一并透传给 plan。
                _depth, _smax, _dense = 2, None, None
                try:
                    # 密转移判据要扫全表，世界表可达 10 万 cell（生产实测），
                    # 每拍扫一遍太贵 → 按世界缓存 120s，判据本身仍是纯读。
                    _dobj = {}
                    try:
                        _dobj = json.loads(k.kv_get("mind.dense_cache") or "{}")
                    except Exception:                   # noqa: BLE001
                        _dobj = {}
                    if not isinstance(_dobj, dict):
                        _dobj = {}
                    _ent = _dobj.get(str(world)) or {}
                    if (_ent and (_time.time() - float(_ent.get("at", 0) or 0))
                            < 120.0):
                        _dense = _ent.get("v")
                    else:
                        _dense = _tr.dense(k, world=world)
                        _dobj[str(world)] = {"at": _time.time(), "v": _dense}
                        k.kv_set("mind.dense_cache",
                                 json.dumps(_dobj, ensure_ascii=False))
                except Exception:                       # noqa: BLE001
                    _dense = None
                if _dense and _dense.get("dense"):
                    from . import budget as _bg
                    # 根不确定性 = 1 − 最高分动作族的转移置信；
                    # 后果 = 可选动作里最大的期望分（stakes）。
                    _unc = 0.5
                    try:
                        _tf = (max(_bandit, key=lambda x: _bandit[x])
                               if _bandit else None)
                        if _tf:
                            _pr = _tr.predict(k, _sk, _tf)
                            _unc = max(0.0, min(
                                1.0, 1.0 - float(
                                    _pr.get("confidence") or 0.0)))
                    except Exception:                   # noqa: BLE001
                        _unc = 0.5
                    try:
                        _conseq = max(
                            [float(c.get("score") or 0.0)
                             for c in affordances] or [0.5])
                    except Exception:                   # noqa: BLE001
                        _conseq = 0.5
                    _pf = (float(_gain.plan_fatigue())
                           if (_gain is not None and hasattr(_gain, "plan_fatigue"))
                           else 0.0)
                    _depth = min(4, max(1, int(
                        _bg.plan_depth(k, _unc, _conseq, fatigue=_pf)["depth"])))
                    _smax_raw = k.kv_get("mind.plan_surprise_max")
                    if _smax_raw in (None, ""):
                        # 无显式阈值 → 取该世界真实惊讶分布的 p90 作默认：
                        # "按预测误差剪枝"就剪掉本世界最不稳的那 ~10% 转移；
                        # 固定 1.0 在生产密集世界里永不触发（顶端仅 ~1.05）。
                        _smax = float(
                            (_dense or {}).get("surprise_p90") or 0.0)
                    else:
                        _smax = float(_smax_raw)
                # 非密世界：**保持旧的 depth=2、不剪枝**（稀疏世界零变化）。
                # timeout_s=None：只按节点预算截断。墙钟超时会让同一局面
                # 在负载高时给出不同决策——确定性优先（60 节点本身很小）。
                _pl = _tr.plan(k, _sk, list(_fam_aid), depth=_depth,
                               breadth=3, budget_nodes=60, bandit=_bandit,
                               timeout_s=None, surprise_max=_smax)
                if (_pl.get("fallback") == "model"
                        and _pl.get("action") in _fam_aid
                        and float(_pl.get("value") or 0.0) > 0):
                    proposals.append(_ac.from_transition({
                        "aid": _fam_aid[_pl["action"]],
                        "score": _pl.get("value"),
                        "why": (f"transition {_pl['action']} "
                                f"conf={_pl.get('confidence')}"),
                        "nodes": _pl.get("nodes"),
                        "plan": _pl.get("plan")}))
                    out["transition_plan"] = {
                        "state": _sk, "plan": _pl.get("plan"),
                        "value": _pl.get("value"),
                        "confidence": _pl.get("confidence"),
                        "depth": _pl.get("depth"),
                        "pruned": _pl.get("pruned"),
                        "dense": (_dense or {}).get("dense")}
        except Exception as e:                          # noqa: BLE001
            out["transition_error"] = f"{type(e).__name__}: {e}"[:120]

    # 用户纠正的短期避让（Phase U1 移至 6 路提案汇总之后）：所有来源都被点名避让。
    _vet_ids: set[str] = set()
    try:
        proposals, _vet = filter_vetoed(k, world, proposals)
        if _vet:
            out["vetoed"] = [str(getattr(p, "aid", "")) for p in _vet]
            _vet_ids = {str(getattr(p, "aid", "")) for p in _vet if getattr(p, "aid", "")}
    except Exception:                                      # noqa: BLE001
        _vet_ids = set()
    if best is not None and str(best.get("id") or "") in _vet_ids \
            and not any(p.source == "bandit" for p in proposals):
        _b_alt = max(
            (c for c in affordances
             if str(c.get("id") or "") not in _vet_ids and float(c.get("score") or 0.0) > 0),
            key=lambda c: float(c.get("score") or 0.0),
            default=None,
        )
        if _b_alt is not None:
            best = _b_alt
            proposals.append(_ac.from_bandit(best))
    # M4 因果闸门（默认关）：全部候选汇总过滤后，推演对过账才给**有界**偏置。
    try:
        from dataclasses import replace as _dc_replace
        from . import reasoning as _rsn4
        _bon = _rsn4.sim_bonus(k, world, [str(p.aid) for p in proposals])
        if _bon:
            _before: dict[str, float] = {}
            for p in proposals:
                _aid = str(p.aid)
                _sc = float(p.score)
                if _aid not in _before or _sc > _before[_aid]:
                    _before[_aid] = _sc
            _dec4 = _rsn4.sim_gate_decision(_before, _bon)
            if _dec4["apply"]:
                proposals = [
                    _dc_replace(
                        p,
                        score=round(float(p.score) + float(_bon.get(str(p.aid), 0.0)), 4),
                    )
                    for p in proposals
                ]
                out["sim_gate"] = {"applied": _dec4, "bonus": _bon}
            else:
                out["sim_gate"] = {"skipped": "argmax_same", **_dec4}
    except Exception:                                      # noqa: BLE001
        pass
    # M1（Phase U1 正位）：全部提案与 w_val 就绪后统一写入 mind.last_cands，供 think_step 消费。
    try:
        from . import thought as _th
        _cv = [{"aid": str(p.aid), "score": round(float(p.score), 4),
                "source": str(p.source),
                "predicted": (w_val or {}).get(str(p.aid))}
               for p in proposals]
        _th.publish_cands(k, str(world or ""), _cv)
    except Exception:                                      # noqa: BLE001
        pass

    out["proposals"] = [{"source": p.source, "aid": p.aid,
                         "score": p.score} for p in proposals]
    # 可靠性账本（Phase F3' 按 world 分层缓存，避免跨世界校准污染）。
    _trust = {}
    try:
        from . import decision as _dec
        _tkey = f"decision.trust.cache.{world}"
        _cached = k.kv_get(_tkey) or ""
        _obj = json.loads(_cached) if _cached else None
        if _obj and (_dt(now()) - _dt(str(_obj.get("at") or ""))).total_seconds() < 120:
            _trust = _obj.get("data") or {}
        else:
            _trust = _dec.trust(k, world=str(world or ""))
            k.kv_set(_tkey,
                     json.dumps({"at": now(), "data": _trust},
                                ensure_ascii=False))
    except Exception as e:                                  # noqa: BLE001
        out["decision_trust_error"] = f"{type(e).__name__}: {e}"[:120]
    try:
        _dn = int(k.kv_get("decision.n") or 0) + 1
    except (TypeError, ValueError):
        _dn = 1
    k.kv_set("decision.n", str(_dn))
    # 每 20 拍让挑战者上一次，否则先验来源永远赢、其它来源永远攒不到结算。
    # 判定见 should_explore（含生产实测的死锁修复）。
    _explore = should_explore(proposals, _trust, _dn)
    _arb_margin = (float(_gain.arb_margin(0.10))
                   if (_gain is not None and hasattr(_gain, "arb_margin"))
                   else 0.10)
    out["arbitration"] = {"explore": bool(_explore), "n": _dn,
                          "margin": _arb_margin,
                          "trusted": sorted(_trust)}
    # V1：推演前置到仲裁之前（僵局才想；只推演不改分）。
    _pre = _pre_arbitrate_think(k, world, proposals, stage=stage,
                                has_error=_ws_err)
    if _pre:
        out["pre_think"] = {"executed": _pre.get("executed"),
                            "depth": _pre.get("depth"),
                            "summary": _pre.get("summary")}
    proposals = _reflexive_filter(k, world, proposals, out)
    winner = _ac.arbitrate(proposals, out["mode"],
                           trust=_trust, explore=_explore, gain=_gain)
    # Phase F3' 极简因果破局：仅在僵局或高不可逆风险时按预算查 cause_journal
    if winner is not None and len(proposals) >= 2:
        _aff_map = {str(c.get("id") or ""): c for c in affordances}
        winner, _ctb = _causal_tiebreak(
            k, str(world or ""), int(stage or 0), proposals, _trust,
            _arb_margin, _aff_map, winner,
        )
        if _ctb is not None:
            out["causal_tiebreak"] = _ctb
    if winner is not None:
        _hw = _homeo_arbitrate(k, world, proposals, affordances, winner, out,
                               views={"gain": _gain})
        if _hw is not None:
            winner = _hw
        _rv = _reflexive_verify(k, _pre, winner, out)
        if _rv is not None:
            out["reflexive_verify"] = _rv
    if winner is None:
        out["skipped"] = "没有值得做的事（如实空转）"
        _audit(proposals)
        return out
    chosen = next(c for c in affordances if c.get("id") == winner.aid)
    out["act"] = winner.aid
    out["score"] = winner.score
    out["why"] = winner.why
    out["decider"] = winner.source
    out["feature_key"] = chosen.get("_fk") or feature_key(world, chosen)
    # 三头读数落账：只记**选中动作**的读数（账本是事实源，S/O 重训要靠它）。
    # 器官不可用/世界不可投影时 s_val/w_val/o_val 全空 → 不加键，老调用方逐位不变。
    rec = _selected_organs(str(winner.aid or ""), s_val, w_val, o_val)
    if rec:
        out["organs"] = rec
        # P1①（2026-12-10）：Predicted 用 W 的真读数（0.5+0.5·tanh(reward)），
        # 让经历账本里的 surprise 是"模型错在哪"，而不是成功率账本的常数。
        try:
            if rec.get("w") is not None:
                out["predicted"] = round(
                    0.5 + 0.5 * math.tanh(float(rec["w"])), 4)
        except (TypeError, ValueError):
            pass
    try:
        _cfp = _cf_potential(proposals, str(out.get("act") or winner.aid), w_val)
        if _cfp is not None:
            out["cf_potential"] = _cfp
    except (TypeError, ValueError):
        pass
    if winner.source == "plan":
        out["plan"] = {"nodes": winner.meta.get("nodes"),
                       "why": winner.why}
        _audit(proposals)
        return out
    if winner.source == "transition":
        out["transition"] = winner.meta
        out["success_rate"] = act_stats(k, world).get(
            out["act"], {"ok": 0, "n": 0})
        _audit(proposals)
        return out
    if winner.source == "skill":
        _audit(proposals)
        return out
    if winner.source in ("w", "s"):
        _audit(proposals)
        return out

    # ④ 探索率 + 多样性（只作用于 bandit 胜出的拍，机制不含具体策略）
    ranked = sorted(
        (c for c in affordances if str(c.get("id") or "") not in _vet_ids),
        key=lambda c: -c["score"],
    )
    # 撞墙信号带 :blocked 后缀（game_loop 写的）；比较时剥掉，
    # 否则 repeat=99 永远对不上，强制换向不会触发。
    _last_base = (str(last_aid)[:-len(":blocked")]
                  if isinstance(last_aid, str) and last_aid.endswith(":blocked")
                  else last_aid)
    chosen_repeat = repeat + 1 if _last_base == best["id"] else 0
    # 随机源：生产 secrets（像人），实验 episode|step 种子（可逐位复现）。
    _rng = explore_rng(k, world, state_sig, rng_key)
    _roll = (_rng.randrange(100) if _rng is not None
             else secrets.randbelow(100))
    _exp_rate = (int(_gain.explore_rate(EXPLORE_RATE))
                 if (_gain is not None and hasattr(_gain, "explore_rate"))
                 else EXPLORE_RATE)
    if (_roll < _exp_rate or chosen_repeat >= REPEAT_LIMIT) \
            and len(ranked) > 1:
        alt = (_rng.choice(ranked[1:]) if _rng is not None
               else secrets.choice(ranked[1:]))
        if alt["score"] > 0:
            best = alt
            chosen_repeat = 0
            out["act"] = best["id"]
            out["score"] = best["score"]
            out["why"] = best.get("why")
            out["feature_key"] = best.get("_fk")
            alt_rec = _selected_organs(str(out["act"]), s_val, w_val, o_val)
            if alt_rec:
                out["organs"] = alt_rec
                if alt_rec.get("w") is not None:
                    try:
                        out["predicted"] = round(
                            0.5 + 0.5 * math.tanh(float(alt_rec["w"])), 4)
                    except (TypeError, ValueError):
                        out.pop("predicted", None)
                else:
                    out.pop("predicted", None)
            else:
                out.pop("organs", None)
                out.pop("predicted", None)
            try:
                _cfp = _cf_potential(proposals, str(out["act"]), w_val)
                if _cfp is not None:
                    out["cf_potential"] = _cfp
                else:
                    out.pop("cf_potential", None)
            except (TypeError, ValueError):
                out.pop("cf_potential", None)
    out["repeat"] = chosen_repeat
    out["success_rate"] = act_stats(k, world).get(out["act"], {"ok": 0, "n": 0})
    # 反复撞墙 → 缺口（"我不懂怎么做这件事"）。用**本世界真实账本**判断，
    # 不用融合后的（语义先验不该被算作"我试过"）。
    try:
        from . import gap as _gap
        _gap.from_failures(k, world, act_stats(k, world))
    except Exception:                                       # noqa: BLE001
        pass
    _audit(proposals)
    return out


def decide(k, world: str, **kwargs) -> dict:
    """通用认知循环的一拍（对外入口）。

    薄壳：跑 `_decide`（参数全是关键字，原样透传），记录真实单拍耗时供内核 ③
    真实有限性核算，然后按**选中的动作**推进四 ONNX 活体视图板。
    """
    _t0 = _time.perf_counter()
    out = _decide(k, world, **kwargs)
    try:
        setattr(k, "_v4_last_cost_ms", round((_time.perf_counter() - _t0) * 1000.0, 3))
    except Exception:                                      # noqa: BLE001
        pass
    try:
        _g = _commit_organ_board(k, world, kwargs.get("state"),
                                 (out or {}).get("act") if isinstance(out, dict) else None,
                                 kwargs.get("affordances"))
        if isinstance(out, dict) and isinstance(_g, dict) and _g:
            out["v4_gate"] = _g
        if isinstance(out, dict) and isinstance(_g, dict):
            _want_from_gate(k, _v4_board(k), _g, out)
        if isinstance(out, dict):
            _od = _o_detect_of(k)
            if _od is not None:
                out["o_detect"] = _od
    except Exception:                                      # noqa: BLE001
        pass
    try:
        if isinstance(out, dict):
            from . import reflexive as _rx
            _rx.note_decide(k, world, kwargs.get("step"), out)
            _rx.settle_decide(k, world, kwargs.get("step"), out)
    except Exception:                                      # noqa: BLE001
        pass
    try:
        _cgw = _context_gate_step(k, kwargs.get("step"), out)
        if isinstance(out, dict) and _cgw:
            out["context_gate"] = _cgw
    except Exception:                                      # noqa: BLE001
        pass
    return out
