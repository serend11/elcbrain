"""分支叙事（cyoa）—— 文本/博弈类游戏（2026-11-30）。

玩法：内置 5 篇短篇分支故事树（迷宫探险/生意谈判/旧友重逢/暴雨末班车/
神秘包裹），每棵 12-20 个节点、每节点 2-3 个选项。动作 = `choice:<n>`
选分支；走到好结局 = 成功，坏结局 = 失败。
难度：关数升 → 故事更长（选树偏向长篇）、陷阱选项更多（高关时选"陷阱"
选项立即坏结局，不再绕路）。故事树硬编码；规矩：物理在这里，策略不在
这里——选哪个分支，由他的决策层。
"""
from __future__ import annotations

import hashlib as _hl
import json
import random

from ..util import now

CURRENCY = "经验"
TOPICS = {  # dict 契约（v146 教训：tuple 会被 domains() 拆成垃圾键值对）
    "cyoa_run": {"kind": "activity", "label": "分支叙事", "marks": ()},
}

STATE_KEY = "cyoa.state"
TRAP_STAGE = 6            # 第 6 关起：陷阱选项不再绕路，直接坏结局

# ───────────────────── 故事树（硬编码，自写短篇） ─────────────────────
# 节点：{"t": 正文, "o": [(选项, 下一节点[, 陷阱]), ...]} 或 {"t":…, "end": "good"|"bad"}
STORIES = [
    {
        "id": "maze", "title": "雾中迷宫", "trap_end": {
            "t": "你抄了近路，雾忽然变浓——脚下是空的。坠落的瞬间你想：贪快的人最先消失。",
            "end": "bad"},
        "nodes": {
            "s": {"t": "你站在一座雾气弥漫的石迷宫入口，手里一盏快熄的油灯。守门人说：里面只有一条生路。",
                  "o": [("点亮油灯走进正门", "a1"), ("先在外墙绕一圈找裂缝", "c1", True), ("把油灯留在门口摸黑进去", "b1")]},
            "a1": {"t": "灯火照出一条下坡廊道，墙上刻着前人留下的箭头——有的朝左，有的被划掉了。",
                   "o": [("跟着没被划掉的箭头走", "a2"), ("偏要跟被划掉的箭头", "x1", True)]},
            "b1": {"t": "黑暗里你用手贴墙前行。指尖数到第七块砖时，墙后传来水流声。",
                   "o": [("朝水声方向摸过去", "a2"), ("原地等眼睛适应黑暗", "b2")]},
            "c1": {"t": "外墙果然有道裂缝，仅容一人侧身。钻进去，还是继续找正门，或者先敲一敲听听回声？",
                   "o": [("侧身钻进裂缝", "s"), ("放弃裂缝，走正门", "s"), ("先敲敲裂缝听回声", "c1b")]},
            "c1b": {"t": "回声空洞而深——裂缝后面是个大空腔。空腔意味着空间，也意味着迷路。",
                    "o": [("赌一把钻进去", "s"), ("太冒险，回正门", "s")]},
            "a2": {"t": "水声尽头是一间蓄水池，池底沉着半枚铜钥匙，箭头指向池中央的台阶。池边刻着一行小字。",
                   "o": [("先读池边的石刻", "a2b"), ("蹚水下去捞钥匙", "a3"), ("不碰水，沿台阶向上", "a4")]},
            "a2b": {"t": "石刻写着：「退者得钥，急者得训。」字迹被水汽洇开，像是很久以前留下的忠告。",
                    "o": [("照石刻说的，退三步再捞", "a3"), ("偏不信，直接捞", "a3")]},
            "b2": {"t": "黑暗渐渐退成灰蒙。你发现头顶有条天然天窗，光柱落在一架锈梯上。",
                   "o": [("爬梯上去看天窗", "a4"), ("继续贴墙走", "a2")]},
            "a3": {"t": "钥匙捞到了，台阶顶端一扇铜锁门应声而开。门后是迷宫中心——一座点满长明灯的圆厅。",
                   "o": [("走进圆厅", "good")]},
            "a4": {"t": "天窗上方是迷宫的第二层回廊。回廊尽头有一扇虚掩的光门，门缝里透出干净的晨光。",
                   "o": [("推开门走进晨光", "good")]},
            "x1": {"t": "被划掉的箭头把 you 引进一条死巷，巷底石板松动，下面是深坑。",
                   "o": [("退回岔口重来", "a1")]},
            "good": {"t": "光门外是迷宫真正的出口。你回头看了一眼雾——它安静下来，像承认了你的路。", "end": "good"},
        },
    },
    {
        "id": "deal", "title": "生意谈判", "trap_end": {
            "t": "你急着压价，对方当场起身：'那就不用谈了。'茶还温着，合同已经凉了。",
            "end": "bad"},
        "nodes": {
            "s": {"t": "你替老铺去谈一笔茶叶供货。对方是出了名的精明，茶馆里已备好两把椅子。",
                  "o": [("先请对方尝我们今年的新茶", "a1"), ("开门见山直接问最低价", "b1", True), ("先聊行情再入正题", "c1")]},
            "a1": {"t": "新茶入口，对方的眉梢松了半分：'今年的火候比去年稳。'——这半分就是门缝。",
                   "o": [("顺势报一个留有余地的价", "a2"), ("趁机把数量也抬上去", "a3")]},
            "b1": {"t": "'最低价'三个字让空气冷下来。对方笑了笑：'那你先说你的最高价。'",
                   "o": [("报最高价，等他还手", "a2"), ("退回来先聊行情", "c1")]},
            "c1": {"t": "行情聊到第三巡，对方自己提了句：'今年雨水多，好茶金贵。'他在替涨价铺路。",
                   "o": [("接话：金贵，所以我们只要中档", "a2"), ("反驳：雨水多恰恰出好茶", "a3", True), ("问对方今年最担心什么", "c1b")]},
            "c1b": {"t": "对方顿了一下：'最怕断供。中秋前要是接不上货，我这三家分店都得空柜。'——软肋自己走出来了。",
                    "o": [("承诺优先供货，换价格空间", "a2"), ("把这点当筹码狠狠压价", "a3", True)]},
            "a2": {"t": "你报的价比心理底线高三成，对方摇头但不走人。他开始挑包装的毛病。",
                   "o": [("包装让步，价格不动", "a4"), ("价格让半成，换现款结账", "a4"), ("送一份老铺珍藏的茶样作添头", "a2b")]},
            "a2b": {"t": "添头不是降价，是心意。对方把茶样凑近闻了闻，眉头松开：'这单可以按你说的来。'",
                    "o": [("趁热把合同推过去", "a4")]},
            "a3": {"t": "数量抬上去，对方眼睛亮了：量大可以谈，但要求账期六十天。",
                   "o": [("账期砍到三十天，价让半成", "a4"), ("答应六十天账期", "b2", True)]},
            "a4": {"t": "让步换来让步。对方伸出手：'按这个来，明年还是你。'纸笔已经推到你面前。",
                   "o": [("签约", "good")]},
            "b2": {"t": "六十天账期压得老铺现金断流——单子签了，铺子却周转不动。",
                   "o": [("硬着头皮去筹钱", "b3")]},
            "b3": {"t": "筹来的钱付了利息，这一单白忙。谈判赢的是面子，输的是里子。", "end": "bad"},
            "good": {"t": "合同落笔。你把茶卡收进怀里，走出茶馆时雨刚好停了。", "end": "good"},
        },
    },
    {
        "id": "friend", "title": "旧友重逢", "trap_end": {
            "t": "你把当年那笔旧账当众抖了出来。他沉默良久：'原来你一直记着。'十年就这样散在风里。",
            "end": "bad"},
        "nodes": {
            "s": {"t": "巷口的旧书店，你撞见十年未见的老友。他手里那本诗集，正是当年你送他的那本。",
                  "o": [("先笑着打招呼", "a1"), ("假装没看见，先观察他", "b1"), ("直接问：这些年你去哪了", "c1")]},
            "a1": {"t": "他愣了两秒，然后用力捶了你肩膀一下：'你一点没变。'——变没变，聊三句就知道。",
                   "o": [("问他现在做什么", "a2"), ("先聊当年书店的旧事", "a3")]},
            "b1": {"t": "他翻书的手指停在某一页，像在等什么。等待的人，往往先开口。",
                   "o": [("等他先开口", "a2"), ("越等越尴尬，转身走", "b2", True), ("把当年那枚旧书签递给他", "b1b")]},
            "b1b": {"t": "书签是他当年夹在书里的那枚，边角磨得发亮。他眼眶红了一下：'你居然一直留着。'",
                    "o": [("说：我也一直想你", "a2"), ("什么都别说，笑一笑就好", "a3")]},
            "c1": {"t": "'去哪了'太重，他笑容淡了些：'说来话长。'但门没有关死。",
                   "o": [("换个轻一点的话题", "a3"), ("追问到底", "c2", True)]},
            "a2": {"t": "他在隔壁城市做修复旧书的活儿——'把破了的书救回来'。说这话时他眼睛是亮的。",
                   "o": [("请他修复你家里那本旧字典", "a4"), ("聊到打烊，交换了电话", "a4")]},
            "a3": {"t": "旧事聊开了：当年在这里下过的棋、赊过账的汽水。他笑出声，店老板都探头。",
                   "o": [("提议下次一起吃个饭", "a4"), ("问他还记不记得那次吵架", "c2", True)]},
            "a4": {"t": "电话、饭局、修好的字典——十年像一页被小心抚平的折痕。你们约在下周。",
                   "o": [("告别，把重逢收好", "good"), ("把书店角落那副旧棋盘摆出来", "a4b")]},
            "a4b": {"t": "棋盘落了薄灰。当年你们在这里下过无数盘残局，谁都没下完过。",
                    "o": [("摆一盘残局，下次接着下", "good"), ("把棋盘送给他", "good")]},
            "c2": {"t": "旧账翻出来，气氛降到冰点。他合上书：'我还有事。'",
                   "o": [("追出去解释", "b3"), ("目送他走远", "b3")]},
            "b3": {"t": "解释没能追回那个背影。有些重逢只有一次机会，你把它用在了翻旧账上。", "end": "bad"},
            "good": {"t": "走出巷口时你回头看了一眼：书店的灯还亮着，像十年前一样。", "end": "good"},
        },
    },
    {
        "id": "train", "title": "暴雨末班车", "trap_end": {
            "t": "你跳上那趟来历不明的车。车窗外的雨越下越急，而报站的名字——没有一个你认识。末班车坐错了，就没有下一班。",
            "end": "bad"},
        "nodes": {
            "s": {"t": "暴雨夜，站台广播说末班车十一点整。你的表显示 23:07，而车还没来。",
                  "o": [("问站台工作人员", "a1"), ("看时刻表自己找答案", "a2"), ("看到有车就上", "b1", True), ("先给家里打个电话报个平安", "a0")]},
            "a0": {"t": "电话占线——暴雨夜人人都想在回家前说一句话。你收起手机，心反而定了一些。",
                   "o": [("挂了电话专心等车", "a2"), ("顺手查查手机上的时刻表", "a2")]},
            "a1": {"t": "工作人员打着哈欠：'暴雨，晚点二十分钟，急什么。'他把'急什么'说得像人生的答案。",
                   "o": [("在长椅上安心等", "a3"), ("再确认一遍是不是这个站台", "a2"), ("跟他讨一杯热水暖暖手", "a1b")]},
            "a1b": {"t": "热水下肚，他多说了句：'换站台今晚一般不广播——广播机被雷劈了，你可长点心。'",
                    "o": [("心里有数了，去核对时刻表", "a2"), ("道了谢，安心等", "a3")]},
            "a2": {"t": "时刻表被雨水洇了一角，但能看清：末班车改停 3 号站台，这一站是 1 号。",
                   "o": [("立刻去 3 号站台", "a3"), ("广播又没提换站台，先等", "a3")]},
            "a3": {"t": "3 号站台的灯忽明忽暗。远处轨道传来低鸣，车灯在雨幕里像两枚暖色的萤火。",
                   "o": [("站在黄线内准备上车", "a4"), ("退到黄线外站定", "a4")]},
            "a4": {"t": "车停稳，车门打开，暖风扑面。司机从后视镜里看了你一眼，像在核对什么。",
                   "o": [("上车找座", "good2"), ("上车前回头看一眼站牌", "a4b")]},
            "a4b": {"t": "你回头确认：头顶的电子牌确实写着「3」。这一眼只花了两秒，却买下了整夜的安稳。",
                    "o": [("放心上车", "good2")]},
            "good2": {"t": "车准时出发。雨点追着车窗跑，而你靠着椅背，知道这趟末班车会把你送回家。", "end": "good"},
            "b1": {"t": "那不是末班车，是进库的空车。门一关，站台在雨里越退越远。",
                   "o": [("拍门求司机停车", "b2")]},
            "b2": {"t": "空车不载客，也不停站。你在车库里坐到了天亮，错过了一切。",
                   "o": [("认栽走回城里", "b3")]},
            "b3": {"t": "天亮了，但这一夜已经浪费。暴雨教会你：没有核实的'快'，是最慢的路。", "end": "bad"},
        },
    },
    {
        "id": "parcel", "title": "神秘包裹", "trap_end": {
            "t": "你拆开了不署名的包裹。里面什么都没有——除了你的名字，被人用红笔写了第三遍。有些门敲开就关不上了。",
            "end": "bad"},
        "nodes": {
            "s": {"t": "门口放着一个无署名的包裹，寄件地址是空的，只有你的名字写得很工整。",
                  "o": [("先查包裹上的物流单号", "a1"), ("直接拆开", "b1", True), ("先问问邻居有没有看到", "c1"), ("对着光照一照看影子", "a1b")]},
            "a1b": {"t": "光下影子有棱有角——像一本书，又像不止一本。你的心跳快了半拍。",
                    "o": [("心里有数了，直接拆", "a3"), ("还是按规矩查单号", "a1")]},
            "a1": {"t": "单号显示：三天前从本市寄出，揽收点是——你常去的那家旧书店。",
                   "o": [("去书店问店主", "a2"), ("现在拆开", "a3")]},
            "b1": {"t": "拆开的瞬间你愣住：一沓泛黄的照片，全是你小时候在这条街上的背影。",
                   "o": [("翻照片背面找线索", "a2"), ("把照片收好，暂不动", "c1"), ("拍照发给懂行的朋友", "b1b")]},
            "b1b": {"t": "朋友回消息：'相纸是二十年前的，冲印店早就绝迹了。这不是恶作剧。'",
                    "o": [("翻照片背面找线索", "a2"), ("按拍摄角度把照片排一排", "a2")]},
            "c1": {"t": "邻居说：'傍晚见过邮车，也见过一个戴帽子的老人在你门口站了很久。'",
                   "o": [("照单号查源头", "a1"), ("傍晚在门口等那个老人", "a4")]},
            "a2": {"t": "店主推了推眼镜：'老主顾托我寄的。他说，你会记得这本字典的最后一页。'",
                   "o": [("回家翻字典最后一页", "a3"), ("问店主老主顾是谁", "a4"), ("当场给老主顾写一封回信", "a2b")]},
            "a2b": {"t": "回信你只写了一句：「我出发了。」店主看了看，把它压在了柜台玻璃下。",
                    "o": [("回家翻字典最后一页", "a3"), ("留着等回信的回信", "a4")]},
            "a3": {"t": "字典最后一页夹着一张字条，是你自己十年前的笔迹：'给未来的我：别忘了为什么出发。'",
                   "o": [("把字条重新夹好，笑了笑", "good")]},
            "a4": {"t": "傍晚，戴帽子的老人果然来了。他摘下帽子——是当年教你要耐心的人。",
                   "o": [("请老人进屋喝茶", "good"), ("陪老人在街角走一段夜路", "a4b")]},
            "a4b": {"t": "老人在街角的旧邮筒前停下：'当年你就是在这里，把那封信寄给自己的。'",
                    "o": [("在邮筒前站一会儿", "good"), ("伸手摸了摸邮筒", "good")]},
            "good": {"t": "包裹不是谜，是一封迟到十年的信。你把它放在了书架最顺手的那一格。", "end": "good"},
        },
    },
]


def _story_by_stage(stage: int) -> dict:
    """难度：低关偏短篇，高关偏长篇（按节点数排序加权抽取）。"""
    ranked = sorted(STORIES, key=lambda s: len(s["nodes"]))
    if stage <= 3:
        pool = ranked[:3]
    elif stage <= 9:
        pool = ranked[1:4]
    else:
        pool = ranked[2:]
    return random.choice(pool)


def _new_state(k) -> dict:
    from ..stages import attempt, state, stage_params
    st = state(k, "cyoa")
    mul = (st.get("params") or {}).get("mul") or stage_params(
        k, "cyoa", st["stage"], st["round"])["mul"]
    story = _story_by_stage(st["stage"])
    return {"story": story["id"], "node": "s", "trap_hard": (
        st["stage"] >= TRAP_STAGE or mul >= 1.6),
        "steps": 0, "stage": st["stage"], "round": st["round"], "at": now()}


def _tree(st: dict) -> dict:
    sid = st["story"]
    for s in STORIES:
        if s["id"] == sid:
            return s
    return STORIES[0]


def _load(k):
    try:
        return json.loads(k.kv_get(STATE_KEY) or "null")
    except Exception:
        return None


def _save(k, st: dict) -> None:
    st["at"] = now()
    k.kv_set(STATE_KEY, json.dumps(st, ensure_ascii=False))


def on(k) -> bool:
    raw = k.kv_get("cyoa.on")
    return raw is None or str(raw).strip().lower() not in ("0", "false", "off", "no")


def beat(k) -> dict:
    if not on(k):
        return {"skipped": "cyoa.off"}
    return {"ok": True, "stage": (_load(k) or {}).get("stage")}


def _node(st: dict) -> dict:
    return _tree(st)["nodes"].get(st["node"]) or _tree(st)["nodes"]["s"]


def _finish(k, st: dict, won: bool, result: str) -> dict:
    from ..stages import attempt, report
    rep = report(k, "cyoa", won)
    for _ in range(8):
        st2 = _new_state(k)
        sig = _hl.md5(json.dumps([st2["story"], st2["node"], st2["trap_hard"]],
                                 sort_keys=True).encode()).hexdigest()
        if attempt(k, "cyoa", sig)["sig_ok"]:
            break
    _save(k, st2)
    return {"ok": True, "affordance": "choice", "result": result,
            "won": won, "run_done": True, "stage": rep["stage"],
            "wins": rep["wins"], "fails": rep["fails"]}


def apply(k, aid: str, **_ignored) -> dict:
    st = _load(k)
    if not st:
        _save(k, _new_state(k))
        st = _load(k)
    base, _, arg = aid.partition(":")
    if base != "choice":
        return {"ok": False, "why": f"未知动作 {aid}"}
    node = _node(st)
    opts = node.get("o") or []
    try:
        idx = int(arg)
    except ValueError:
        return {"ok": False, "why": "选项编号不对"}
    if not (0 <= idx < len(opts)):
        return {"ok": False, "why": "没有这个选项"}
    opt = opts[idx]
    label = opt[0]
    st["steps"] += 1
    # 陷阱选项：低关绕路（去第三段），高关直接坏结局
    if len(opt) > 2 and opt[2] and st.get("trap_hard"):
        return _finish(k, st, False, f"你选了「{label}」——{_tree(st)['trap_end']['t']}")
    nxt = opt[1]
    tn = _tree(st)["nodes"].get(nxt)
    if not tn:
        return _finish(k, st, False, "故事走进了没有页码的一页（坏结局）")
    st["node"] = nxt
    if tn.get("end"):
        won = tn["end"] == "good"
        return _finish(k, st, won, f"你选了「{label}」。{tn['t']}")
    _save(k, st)
    return {"ok": True, "affordance": aid,
            "result": f"你选了「{label}」。{tn['t']}", "node": nxt, "steps": st["steps"]}


def affordances(k) -> list[dict]:
    st = _load(k)
    if not st:
        return []
    node = _node(st)
    return [{"id": f"choice:{i}", "kind": "选择", "gain": 0.5,
             "why": opt[0]} for i, opt in enumerate(node.get("o") or [])]


PLAN_DEPTH = 2            # 只看当前节点往下 2 步（浅层，不预读更远结局）


class _PlanBudget(Exception):
    """内部信号：节点预算耗尽（只在 _plan 内捕获）。"""


def _plan_err(k, where: str, e) -> None:
    """规划异常留痕（不吞：journal 里能看见 cyoa_plan_error）。"""
    try:
        k._journal("cyoa_plan_error", "kv", None,
                   after={"where": str(where)[:60],
                          "err": f"{type(e).__name__}: {e}"[:200]})
    except Exception:
        pass


def plan(k, *, budget: int = 20000) -> dict | None:
    """在当前已展开的分支树里做浅层搜索，选一条通向好结局/高收益的选项。

    好结局 +1、坏结局 -1（trap_hard 时的陷阱选项立即坏结局，也算 -1）、
    未知 0；取最大者。只看 PLAN_DEPTH 步，不预读更远结局。aid 一定来自
    affordances()。没有局面 / 预算耗尽 → None。不修改状态。
    """
    try:
        return _plan(k, int(budget))
    except _PlanBudget:
        return None
    except Exception as e:                                  # noqa: BLE001
        _plan_err(k, "plan", e)
        return None


def _plan(k, budget: int) -> dict | None:
    if budget <= 0:
        return None
    st = _load(k)
    if not st:
        return None
    affs = affordances(k)
    aid_set = {a["id"] for a in affs}
    tree = _tree(st)
    opts = _node(st).get("o") or []
    if not opts:
        return None
    nodes = [1]                      # 根节点本身也要看一眼
    if nodes[0] > budget:
        return None

    def _value(node_key: str, depth: int) -> float:
        nodes[0] += 1
        if nodes[0] > budget:
            raise _PlanBudget()
        n = tree["nodes"].get(node_key)
        if not n:
            return -1.0              # 指向不存在的页 = 坏结局
        if n.get("end"):
            return 1.0 if n["end"] == "good" else -1.0
        if depth <= 0:
            return 0.0               # 尚未走到的分支不给分（不偷看）
        vals = []
        for opt in n.get("o") or []:
            if len(opt) > 2 and opt[2] and st.get("trap_hard"):
                vals.append(-1.0)    # 陷阱 = 立即坏结局
            else:
                vals.append(_value(opt[1], depth - 1))
        return max(vals) if vals else -1.0

    scored = []
    for i, opt in enumerate(opts):
        aid = f"choice:{i}"
        if aid not in aid_set:
            continue
        if len(opt) > 2 and opt[2] and st.get("trap_hard"):
            val = -1.0
        else:
            val = _value(opt[1], PLAN_DEPTH - 1)
        scored.append((val, i, aid))
    if not scored:
        return None
    val, _i, aid = max(scored, key=lambda t: (t[0], -t[1]))
    if val >= 1.0:
        tag = "search:good-end"
    elif val <= -1.0:
        tag = "search:only-risky"
    else:
        tag = "search:shallow"
    return {"aid": aid, "score": round(float(val), 3),
            "why": f"{tag}(d{PLAN_DEPTH},{nodes[0]}节点)",
            "nodes": int(nodes[0])}


def status(k) -> dict:
    st = _load(k) or {}
    node = _node(st) if st else {}
    return {"stage": st.get("stage"), "story": st.get("story"),
            "node": st.get("node"), "steps": st.get("steps"),
            "text": node.get("t", ""),
            "options": [o[0] for o in (node.get("o") or [])],
            "trap_hard": st.get("trap_hard")}


def current_activity(k) -> str:
    st = _load(k) or {}
    return f"在读《{_tree(st)['title'] if st else '分支叙事'}》第 {st.get('stage', 1)} 关"


def decision_ops() -> list[str]:
    return ["choice:0", "choice:1", "choice:2"]


_ACT_LABELS = {"choice": "选分支"}


def act_label(act: str) -> str:
    return _ACT_LABELS.get(str(act).split(":", 1)[0], str(act))


def render_svg(st: dict) -> str:
    """信息面板式画面：当前节点文本 + 选项列表。"""
    node = _node(st) if st else {}
    text = (node.get("t") or "")
    opts = [o[0] for o in (node.get("o") or [])]
    story = _tree(st)["title"] if st else ""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 240" '
             'width="420" height="240">']
    parts.append('<rect width="100%" height="100%" fill="#12141c"/>')
    parts.append(f'<text x="16" y="28" font-size="14" fill="#8fd3ff">《{story}》'
                 f'（第 {st.get("stage", 1)} 关）</text>')
    y = 56
    for line in _wrap(text, 26):
        parts.append(f'<text x="16" y="{y}" font-size="12" fill="#e8e8f0">{line}</text>')
        y += 18
    y += 8
    for i, o in enumerate(opts):
        parts.append(f'<rect x="14" y="{y - 13}" width="392" height="20" '
                     f'fill="#1e2230" rx="4"/>')
        parts.append(f'<text x="24" y="{y}" font-size="12" fill="#ffd479">'
                     f'{i}. {o}</text>')
        y += 24
    parts.append("</svg>")
    return "".join(parts)


def _wrap(s: str, width: int) -> list[str]:
    out, cur = [], ""
    for ch in s:
        cur += ch
        if len(cur) >= width:
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out or [""]


from ._base import install_puzzle_defaults as _install_defaults
_install_defaults(globals(), world_id='cyoa', label_cn='分支叙事')
