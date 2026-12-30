"""
本地语义 encoder —— BGE-small-zh-v1.5，INT8 ONNX，纯 CPU。

为什么单独一个文件：
  默认后端（embed.HashingEmbedder）抓的是词形，「疲惫」找不到「加班到十一点」。
  语义必须来自一个训练过的模型，而那意味着两个外部依赖：
      onnxruntime  (~20MB)  —— 推理
      tokenizers   (~3MB)   —— 分词
  它们都是可选的：没有装、或者模型文件不在，这个模块只是 import 不了其中的
  具体实现，内核照旧用哈希后端跑。约束 2（索引可丢弃）让这种切换是安全的 ——
  换 embedder 只需 `mk rebuild`。

为什么不是 sentence-transformers：
  它会连带装 torch（2GB+），为了一个 23MB 的模型。这个项目不需要自动求导。

BGE 的三个必踩的坑（都在这实现里）：
  1. 检索时查询要加指令前缀，文档不加。漏了明显掉分 —— 所以接口是
     `__call__`（文档）+ `embed_query`（查询）两个，不是一个大一统函数。
  2. 池化用 CLS（第 0 个 token），不是 mean pooling。
  3. 输出必须 L2 归一化，否则点积不是余弦。

用法：
    from mk import embed, onnx_embed
    e = onnx_embed.load()            # 模型不在会抛错，不静默降级
    embed.set_default(e)
    # 或者持久化：mk embed --use bge    （写 kv，之后每次打开都生效）
    # 然后 mk rebuild —— 512 维和老的 1024 维对不上
"""
from __future__ import annotations

import os
from pathlib import Path

# 模型默认放仓库根的 models/ 下。可被环境变量覆盖，方便把大文件放到别处。
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "models" / "bge-small-zh-v1.5"
ENV_DIR = "MK_MODEL_DIR"

# BGE 中文检索指令。BAAI 官方推荐的原句，别改写。
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

MODEL_FILE = "model_quantized.onnx"
TOKENIZER_FILE = "tokenizer.json"


class MissingDependency(RuntimeError):
    pass


def model_dir() -> Path:
    return Path(os.environ.get(ENV_DIR) or DEFAULT_DIR)


def avail() -> tuple[bool, str]:
    """返回 (能不能用, 说明)。给 CLI 和 health 用，不抛异常。"""
    d = model_dir()
    missing = [f for f in (MODEL_FILE, TOKENIZER_FILE) if not (d / f).exists()]
    if missing:
        return False, f"模型文件缺失：{d}/{'、'.join(missing)}"
    try:
        import onnxruntime  # noqa: F401
        import tokenizers    # noqa: F401
    except ImportError as e:
        return False, f"缺依赖 {e.name}：pip install onnxruntime tokenizers"
    return True, f"可用（{d}）"


class BgeOnnxEmbedder:
    """BGE-small-zh-v1.5。懒加载：构造时只记路径，第一次调用才读模型。"""

    name = "bge-small-zh-v1.5-int8"
    dim = 512

    def __init__(self, directory: str | Path | None = None, max_len: int = 512,
                 threads: int = 0, instruction: bool = False):
        self.dir = Path(directory) if directory else model_dir()
        self.max_len = max_len
        self.threads = threads
        # 默认不加检索指令。BGE 官方说的是「短查询 → 长段落」时才需要；
        # 本项目的条目是 20–50 字、查询是几个词，属于短对短。实测（4 组查询）：
        #     带前缀   疲惫 +0.036 / 排水 +0.313 / 母亲 +0.186 / 报价 +0.270
        #     不带前缀 疲惫 +0.085 / 排水 +0.293 / 母亲 +0.176 / 报价 +0.263
        # 命中相似度全面更高、间隔在弱项上翻倍，所以默认关掉。
        # 换成 bge-base/large 或开始拿长文档当查询时，再打开这个开关。
        self.instruction = instruction
        if directory is not None and Path(directory).name != "bge-small-zh-v1.5":
            self.name = Path(directory).name   # 多语换件后 stats 能看出是谁
        self._sess = None
        self._tok = None
        self._inputs: list[str] = []

    # ---------------------------------------------------------------- 加载
    def _load(self):
        if self._sess is not None:
            return
        ok, why = avail() if self.dir == model_dir() else self._avail_local()
        if not ok:
            raise MissingDependency(why)

        import onnxruntime as ort
        from tokenizers import Tokenizer

        so = ort.SessionOptions()
        # CPU 推理：默认吃满所有核会拖慢同时进行的 SQLite 写入，限制一下。
        so.intra_op_num_threads = self.threads or max(2, (os.cpu_count() or 4) // 2)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._sess = ort.InferenceSession(
            str(self.dir / MODEL_FILE), sess_options=so, providers=["CPUExecutionProvider"])
        self._inputs = [i.name for i in self._sess.get_inputs()]
        self._tok = Tokenizer.from_file(str(self.dir / TOKENIZER_FILE))
        self._tok.enable_truncation(max_length=self.max_len)
        # D（路线 Phase D）：dim 从模型实际输出读——bge-m3 这类多语模型
        # 是 1024 维，硬编码 512 会让换模型直接炸。目录名即模型名。
        if self.name == "bge-small-zh-v1.5-int8" and self.dir.name != "bge-small-zh-v1.5":
            self.name = self.dir.name

    def _avail_local(self) -> tuple[bool, str]:
        missing = [f for f in (MODEL_FILE, TOKENIZER_FILE) if not (self.dir / f).exists()]
        if missing:
            return False, f"模型文件缺失：{self.dir}/{'、'.join(missing)}"
        try:
            import onnxruntime  # noqa: F401
            import tokenizers    # noqa: F401
        except ImportError as e:
            return False, f"缺依赖 {e.name}：pip install onnxruntime tokenizers"
        return True, ""

    @property
    def ready(self) -> bool:
        try:
            self._load()
            return True
        except MissingDependency:
            return False

    # ---------------------------------------------------------------- 推理
    def _encode(self, text: str) -> list[float]:
        self._load()
        import numpy as np

        enc = self._tok.encode(text or "")
        ids = enc.ids[: self.max_len]
        if not ids:                       # 空串：BGE 的 tokenizer 会给出 [CLS][SEP]
            ids = [101, 102]
        feed_ids = np.array([ids], dtype=np.int64)
        feed_mask = np.ones_like(feed_ids)
        feed = {"input_ids": feed_ids, "attention_mask": feed_mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(feed_ids)

        out = self._sess.run(None, {k: v for k, v in feed.items() if k in self._inputs})
        # 输出顺序按导出脚本可能是 (last_hidden_state, pooler_output)，
        # 用形状判断而不是猜位置：[1, seq, dim] 才是我们要的。
        hidden = next((o for o in out if o.ndim == 3), out[0])
        self.dim = int(hidden.shape[-1])  # 换模型（bge-m3=1024）不必改代码
        cls = hidden[0, 0]                # CLS pooling
        n = float(np.linalg.norm(cls))
        if n == 0.0:
            return [0.0] * self.dim
        return (cls / n).astype(np.float32).tolist()

    def __call__(self, text: str) -> list[float]:
        """文档侧：不加前缀。"""
        return self._encode(text)

    def embed_query(self, text: str) -> list[float]:
        """查询侧。默认和文档侧同分布（见 __init__ 里的实测）。

        保留这个方法是为了让接口支持非对称模型 —— 换成需要指令的模型时，
        `instruction=True` 即可，检索路径不用改。
        """
        return self._encode(QUERY_PREFIX + (text or "") if self.instruction else (text or ""))

    def __repr__(self) -> str:
        state = "loaded" if self._sess is not None else "lazy"
        return f"<BgeOnnxEmbedder {self.name} dim={self.dim} {state} {self.dir}>"


def load(directory: str | Path | None = None) -> BgeOnnxEmbedder:
    """构造并试跑一次，早失败早报错（而不是等到写了一半才炸）。"""
    e = BgeOnnxEmbedder(directory)
    e._load()
    v = e("测试")
    if len(v) != e.dim:
        raise MissingDependency(f"模型维度不是 {e.dim}，实际 {len(v)}；检查是否换了权重")
    return e
