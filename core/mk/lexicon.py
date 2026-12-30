"""共用词表 —— 停用词、泛词、内容词判定。

为什么单独一层：抽象（`_structure_map`）、自传（章节主题）、因果（对象槽）、
出口（可答性）各自都有一份"什么词不算信息"的判断。实测在真实语料上，
四份实现同时抽到「一个 / 可以 / 这个 / 没有」——不是某一处写错，
而是**每处都在用单字停用表判词级虚词**。四份实现必然漂移，所以收成一份。

三层，越往下越严：

  STOP_CHARS   单字虚词（的/了/在…）。与向量路（`embed.stop_chars()`）
               **共用同一份**——改这里会改变 embedding，必须一起回归。
  STOP_TERMS   词级虚词 / 指代 / 空壳名词（一个/可以/没有/我们/东西/原因…）。
               结构抽取（抽象骨架、自传主题、因果对象）一律过滤。
  WEAK_TERMS   泛词（喜欢/朋友/工作/公司/今年…）。它们在语料里到处都是，
               **不能单独证明"这条结果能回答这个问题"**——出口闸门专用。

刻意不做：词性标注。没有标注数据就没有真词性，硬判是假精度；
这份表只回答"这个词有没有信息量"，不回答"它是什么词"。
"""
from __future__ import annotations

from .embed import stop_chars as _embed_stop_chars
from .util import tokenize

# 与向量路共用（不要在这里另抄一份：两套停用字会让"内容词"在检索和
# 结构抽取里含义不同）。
STOP_CHARS: frozenset[str] = frozenset(_embed_stop_chars())

# 词级虚词 / 指代 / 空壳名词。bigram 分词没有词典，这些就是"已知无信息"的整词。
STOP_TERMS: frozenset[str] = frozenset("""
一个 一些 一点 一下 一切 一种 这个 那个 这些 那些 这样 那样 这种 那种
什么 怎么 怎样 为什么 如何 哪些 哪个 哪里 多少 几个 是不是 有没有
可以 可能 应该 需要 必须 没有 不是 就是 还是 已经 因为 所以 但是 而且
然后 如果 虽然 不过 只是 只要 只有 还有 以及 关于 对于 由于 因此 于是
同时 另外 例如 比如 其实 确实 当然 也许 或许 一定 一直 一般 一样
自己 我们 你们 他们 她们 大家 别人 人家 有人 人们
东西 事情 问题 时候 地方 方面 情况 关系 内容 原因 结果 过程 方式 方法
意思 感觉 想法 说法 做法 样子 部分 整体 数量 程度 时间 日子
全部 所有 一切 部分 左右 上下
本身 哪怕 不太 完全 来说 似乎 出来 起来 所谓 任何 容易 并不 并没 甚至
觉得 感觉 知道 认为 发现 开始 继续 希望 进行 出现 发生 存在 属于
通过 使用 直接 并且 或者
重要 非常 比较 特别 很多 不少 许多 有些 更多 最好 好的 真的 其实
最后 目前 现在 今天 昨天 明天 去年 今年 明年 当时 后来 之前 之后
读者 样的 是一 的了 这是 那是 也是 都是 不能 不会 不要 不过
""".split())

# 泛词：有信息，但太常见，单独命中说明不了"能回答"。
# 出口闸门用它：命中泛词只算"话题相近"，不算"有据"。
WEAK_TERMS: frozenset[str] = frozenset("""
喜欢 最喜 欢的 爱好 讨厌 了解 分享 介绍 推荐 讨论 选择 决定
朋友 好友 同事 客户 公司 单位 工作 上班 职业 行业 业务 项目 产品
大学 学校 中学 小学 老师 学生 同学 专业 课程
生活 人生 社会 世界 国家 城市 地方 经济 投资 市场 价格 价值
文章 博客 网站 内容 信息 数据 系统 功能 服务
今年 去年 明年 今年 最近 现在 以前 以后 未来 过去
很多 一些 非常 比较 特别 重要 主要 基本 一般 普通 简单 复杂
""".split())


# 英文虚词（跨语言评测 2026-11-24）：英文语料上 fixed/主题槽被这些占满。
EN_STOP_TERMS: frozenset[str] = frozenset("""
the a an and or but if then than of to in on at by for with from as into
about over under after before between out up down off above below
is are was were be been being am do does did doing have has had having
will would shall should can could may might must not no nor so too very
i me my mine myself you your yours he him his she her hers it its we us
our ours they them their theirs this that these those there here
what which who whom whose when where why how all any both each few more
most other some such only own same just now also because while during
""".split())

# 西语虚词（评测 E：microsiervos 语料骨架被 el/la/de 占住）。
ES_STOP_TERMS: frozenset[str] = frozenset(
    "el la los las un una unos unas y o pero si de del al en con por para "
    "que se su sus es son era fue ser estar están muy más como cuando donde "
    "quien cual cuales este esta estos estas eso lo les nos mi mis tu tus"
    .split())

# 日文功能词（ytyaru/hitode909 评测）：没有它们，日语骨架/主题全被假名占住。
JA_STOP_TERMS: frozenset[str] = frozenset("""
する した して ない あり ある おり こと もの たち ため よう とき ところ
から まで けど けども でも です ます でした ました なので それで
それ これ あの この その どの こんな そんな あんな こちら そちら
また なお および おいて ついて において について より など
でき できる れる られ させ だっ でし まし
""".split())


def is_stop_char(c: str) -> bool:
    return c in STOP_CHARS


def is_content(t: str, *, short: bool = False) -> bool:
    """这个词有没有信息量。

    short=True 允许单字（金额槽的「5」「万」——抽象层需要，出口不需要）。
    2026-11-24：补英文/日文虚词表——三代理跨语评测发现英文语料的
    fixed 槽被 the/a/in/is 占据、日语被 する/こと 占据（都是同一类病：
    词表只认中文）。
    """
    if not t or t.isspace():
        return False
    if not short and len(t) < 2:
        return False
    if all(c in STOP_CHARS for c in t):
        return False
    lt = t.lower()
    if (lt in EN_STOP_TERMS or lt in ES_STOP_TERMS
            or t in JA_STOP_TERMS):
        return False
    return t not in STOP_TERMS


def is_specific(t: str) -> bool:
    """有信息量且不是泛词 —— 能单独当"有据"的证据。"""
    return is_content(t) and t not in WEAK_TERMS and not t.isdigit()


def content_terms(text: str, *, weak: bool = True) -> list[str]:
    """内容词序列（去重保序）。weak=False 时连泛词一起滤掉。"""
    out: list[str] = []
    for t in tokenize(text):
        if not is_content(t):
            continue
        if not weak and t in WEAK_TERMS:
            continue
        if t not in out:
            out.append(t)
    return out
