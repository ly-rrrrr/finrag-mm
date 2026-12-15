"""测试替身：确定性的 Embedding / Rerank / VLM / 生成，不发真实请求。"""

import hashlib
import json
import math
from types import SimpleNamespace

from app.core.config import get_settings
from app.services import llm


def fake_vector(text: str) -> list[float]:
    """字符二元组哈希到固定维度，文本越相似向量越接近。"""
    dim = get_settings().embedding_dim
    vec = [0.0] * dim
    t = text.lower()
    for i in range(len(t) - 1):
        h = int(hashlib.md5(t[i : i + 2].encode()).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class _Stream:
    def __init__(self, pieces: list[str]):
        self._events = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=p))], usage=None)
            for p in pieces
        ]
        self._events.append(
            SimpleNamespace(
                choices=[], usage=SimpleNamespace(prompt_tokens=100, completion_tokens=len(pieces))
            )
        )

    def __aiter__(self):
        self._it = iter(self._events)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None


class FakeLLM:
    def __init__(self):
        self.caption_calls = 0
        self.context_calls = 0
        self.embed_calls = 0
        self.chat_requests: list[dict] = []
        self.answer_pieces = ["根据资料，", "2024年营业收入为", "3,375亿元[1]。"]
        self.rerank_error: Exception | None = None
        self.rerank_models: list[str | None] = []
        self.rerank_scale = 1.0  # 调低可模拟"检索没把握"，触发自适应补检
        self.refine_queries = ["招商银行 不良贷款率", "招商银行 营业收入"]

    # —— Worker 侧 ——
    def caption_image(self, image: bytes, mime: str = "image/png", context: str | None = None) -> str:
        self.caption_calls += 1
        return "柱状图：2020-2024 年营业收入趋势，2024 年为 3,375 亿元"

    def contextualize(self, title: str, heading: str, content: str) -> str:
        self.context_calls += 1
        if "不良贷款" in content:
            return f"{title} 的资产质量情况，含不良贷款率、拨备覆盖率表格"
        return f"{title}：{heading or '正文'}"

    def embed(self, texts: list[str], task: str = "retrieval.passage") -> list[list[float]]:
        self.embed_calls += 1
        return [fake_vector(t) for t in texts]

    # —— API 侧 ——
    async def aembed_query(self, text: str) -> list[float]:
        return fake_vector(text)

    async def arerank(
        self, query: str, documents: list[str], top_n: int, model: str | None = None
    ) -> list[tuple[int, float]]:
        self.rerank_models.append(model)
        if self.rerank_error:
            raise self.rerank_error
        q = set(query)
        scored = [(i, self.rerank_scale * len(q & set(d)) / (len(q) or 1)) for i, d in enumerate(documents)]
        return sorted(scored, key=lambda x: -x[1])[:top_n]

    def async_client(self):
        fake = self

        class _Completions:
            async def create(self, **kwargs):
                fake.chat_requests.append(kwargs)
                if kwargs.get("stream"):
                    return _Stream(fake.answer_pieces)
                prompt = kwargs["messages"][-1]["content"]
                if "检索查询" in prompt:
                    msg = SimpleNamespace(
                        content=json.dumps({"queries": fake.refine_queries}, ensure_ascii=False)
                    )
                else:
                    msg = SimpleNamespace(content="2024年招商银行的净利润是多少？")
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    def install(self, monkeypatch) -> None:
        for name in ("caption_image", "contextualize", "embed", "aembed_query", "arerank", "async_client"):
            monkeypatch.setattr(llm, name, getattr(self, name))
